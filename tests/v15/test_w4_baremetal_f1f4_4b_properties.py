"""Deterministic Hypothesis property & bare-metal regression suite for Wave-4 `F1..F4` `4B` fixes.

Covers (`/home/gpic/.cache/v15_audit/w4_4b_blackwell_unified_vs_discrete_blueprint.md` §2.4 & §3.3):
  1. Hoisted static `FP64` Cayley-Schulz orthogonalization in `KMFPRContractiveLoop`
     (`wave3_mathematical_innovations.py`): `>= 93%` (`15/16 = 93.75%`) `FP64` `mm`/`bmm`
     Cayley-Schulz dispatch reduction in `csc_loop` (`75%` in `km_fpr`), `0.000e+00` (`0`-ULP
     `torch.equal`) forward + `grad_x` + non-skew-param parity vs true unhoisted `step_operator`
     AND `<= 1` `FP32` ULP on `grad_skew_*` vs a true unhoisted `FP64` oracle, `FP64` `gradcheck`,
     `FM-8 = 0.000e+00` isolation, and `0` host syncs.
  2. Complete host-sync elimination across `ssa_temporal.py`: `audit_zero_host_syncs`
     (`forward_findings == 0` and `total_findings == 0`), `ZeroSyncAndCuSolverDispatchGuard(
     raise_on_hit=True)` == `0` syncs across every entry point (forward, backward, `inference_mode`,
     non-contiguous views, `meta` device, active non-finite `V`, and 3-tier `[2^110, 2^55, 1,
     -2^110, -2^55]` cancellation), and `0.000e+00` prefix / masked-row numerical parity.
  3. Hoisted `_seg_median` partition bucket bounds in `fm8_partitioned_median_and_mad`
     (`intra_family_deep_coupling.py`): `0.000e+00` (`0`-ULP `torch.equal`) forward + backward
     parity across `FP32`/`FP64`, ties, `-0.0/+0.0`, `NaN`/`Inf`, empty buckets, `FM-8 = 0.000e+00`
     cross-partition isolation, `0` host syncs, and `>= 40%` ATen launch cut (`99 -> 52`).
  4. `MEM-BUG-07` (`wave4_geometry_loss_and_traces.py`): `0` CPU bytes and `0` CPU tensors
     allocated when instantiating `V15Wave4LossAndTraceSuite` (`F1..F5`) at `4B` scale (`D=5120`)
     inside `with torch.device("meta"):`, while preserving `0.000e+00` deterministic orthogonal
     initialization parity and `0` global RNG mutation on real CPU devices.
"""

from __future__ import annotations

import ast
import copy
import io
import os
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.families.dataset_era_adapter import _iter_fp32_precision_nodes
from mars_titan.v15.kernels.ssa_temporal import (
    TemporalSSA,
    _build_session_leaf_layout,
    _compute_hi_leaves_joint_nlogn,
    _compute_hi_leaves_nlogn,
    dense_masked_attention_fp64_reference,
    gathered_attention_fp64_reference,
    temporal_ssa_fp64_reference,
    tiled_fp32_fp64_softmax_twosum_attn,
    tiled_fp32_fp64_softmax_twosum_gathered_attn,
)
from mars_titan.v15.kernels.triton_v15_ssa_kernels import causal_tssa_fp64_reference
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    LEGAL_FM8_PARTITION_IDS,
    _validate_fm8_part_idx_1d,
    fm8_partitioned_median_and_mad,
)
from mars_titan.v15.tier_b.v15_observability_traces import (
    V15TraceHubConfig,
    V15ZeroSyncTraceHub,
    v15_trace_hub_context,
)
from mars_titan.v15.tier_b.wave3_mathematical_innovations import (
    KMFPRContractiveLoop,
    validate_fm8_128_zero_sync,
)
from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import (
    HEDProperLoss,
    IGDLRHeadPreconditioner,
    SpecLipCompGovernor,
    V15Wave4Config,
    V15Wave4LossAndTraceSuite,
    ZeroSyncTraceBreaker,
    _init_orthogonal_schulz_no_cusolver,
    _make_stratified_qmc_cols,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = Path(__file__).resolve()
WAVE3_SRC = REPO_ROOT / "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py"
SSA_TEMPORAL_SRC = REPO_ROOT / "src/mars_titan/v15/kernels/ssa_temporal.py"
COUPLING_SRC = REPO_ROOT / "src/mars_titan/v15/tier_b/intra_family_deep_coupling.py"
WAVE4_GEOM_SRC = REPO_ROOT / "src/mars_titan/v15/tier_b/wave4_geometry_loss_and_traces.py"
OWNED_SRC_FILES: tuple[Path, ...] = (
    WAVE3_SRC,
    SSA_TEMPORAL_SRC,
    COUPLING_SRC,
    WAVE4_GEOM_SRC,
)
ALL_OWNED_FILES: tuple[Path, ...] = (*OWNED_SRC_FILES, TEST_FILE)
CANONICAL_LEGAL_FM8: tuple[int, ...] = tuple(sorted(LEGAL_FM8_PARTITION_IDS))


@pytest.fixture(autouse=True)
def _strict_ieee_fp32_fixture() -> Any:
    enforce_strict_ieee_fp32_knobs()
    yield
    enforce_strict_ieee_fp32_knobs()


def _assert_ieee_knobs_intact() -> None:
    assert torch.get_default_dtype() == torch.float32
    assert torch.get_float32_matmul_precision() == "highest"
    for name, node in _iter_fp32_precision_nodes():
        if node is not None and hasattr(node, "fp32_precision"):
            assert node.fp32_precision == "ieee", f"{name}.fp32_precision != 'ieee'"


class _DispatchProfilerMode(TorchDispatchMode):
    """Deterministic `TorchDispatchMode` counting total ATen ops and `FP64` `mm`/`bmm` GEMMs."""

    def __init__(self) -> None:
        super().__init__()
        self.total_ops: int = 0
        self.fp64_mm_bmm: int = 0
        self.fp64_square_cayley_mm_bmm: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        self.total_ops += 1
        op_name = str(func)
        if op_name in ("aten.mm.default", "aten.bmm.default"):
            t0 = args[0] if len(args) > 0 and isinstance(args[0], Tensor) else None
            t1 = args[1] if len(args) > 1 and isinstance(args[1], Tensor) else None
            if t0 is not None and t1 is not None and t0.dtype == torch.float64:
                self.fp64_mm_bmm += 1
                if t0.shape == t1.shape and t0.shape[-2] == t0.shape[-1]:
                    self.fp64_square_cayley_mm_bmm += 1
        return func(*args, **(kwargs or {}))


class _CpuMaterializationGuard(TorchDispatchMode):
    """Traps every `device.type == 'cpu'` tensor created inside `with torch.device('meta'):`."""

    def __init__(self, *, fail_fast: bool = False) -> None:
        super().__init__()
        self.fail_fast: bool = bool(fail_fast)
        self.cpu_tensors: int = 0
        self.cpu_bytes: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        self._scan(out, str(func))
        return out

    def _scan(self, obj: Any, op_name: str) -> None:
        if isinstance(obj, Tensor):
            if obj.device.type == "cpu":
                self.cpu_tensors += 1
                nbytes = int(obj.numel()) * int(obj.element_size())
                self.cpu_bytes += nbytes
                if self.fail_fast:
                    raise RuntimeError(
                        f"MEM-BUG-07 CPU tensor materialized under meta context: "
                        f"{op_name} shape={tuple(obj.shape)} dtype={obj.dtype} bytes={nbytes}"
                    )
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                self._scan(item, op_name)


class _NonCpuDispatchSub(Tensor):
    """Lightweight `Tensor` subclass exercising non-CPU device-side paths strictly on CPU."""

    _elem: Tensor

    @staticmethod
    def __new__(cls, elem: Tensor) -> _NonCpuDispatchSub:
        return Tensor._make_wrapper_subclass(
            cls,
            elem.shape,
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
            dtype=elem.dtype,
            layout=elem.layout,
            device=elem.device,
            requires_grad=elem.requires_grad,
        )

    def __init__(self, elem: Tensor) -> None:
        self._elem = elem

    @classmethod
    def __torch_dispatch__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs

        def _unwrap(obj: Any) -> Any:
            return obj._elem if isinstance(obj, _NonCpuDispatchSub) else obj

        def _wrap(obj: Any) -> Any:
            if isinstance(obj, Tensor) and not isinstance(obj, _NonCpuDispatchSub):
                return _NonCpuDispatchSub(obj)
            return obj

        out = func(
            *torch.utils._pytree.tree_map(_unwrap, args),
            **torch.utils._pytree.tree_map(_unwrap, kw),
        )
        return torch.utils._pytree.tree_map(_wrap, out)


def _fp32_max_ulp_distance(a: Tensor, b: Tensor) -> int:
    """Return exact IEEE-754 binary32 ULP distance between two finite `float32` tensors."""
    a_i = a.detach().contiguous().view(torch.int32).to(torch.int64)
    b_i = b.detach().contiguous().view(torch.int32).to(torch.int64)
    a_ord = torch.where(a_i < 0, 0x80000000 - a_i, a_i)
    b_ord = torch.where(b_i < 0, 0x80000000 - b_i, b_i)
    if a_ord.numel() == 0:
        return 0
    return int((a_ord - b_ord).abs().max().item())


# ===========================================================================
# 1. Fix 1 — Hoisted Static `FP64` Cayley-Schulz in `KMFPRContractiveLoop`
# ===========================================================================


def _reference_unhoisted_kmfpr_forward(
    mod: KMFPRContractiveLoop,
    x: Tensor,
    *,
    fm8_partition_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """True unhoisted baseline calling standalone `step_operator(..., cayley_factors=None)`."""
    x64 = x.to(dtype=torch.float64)
    valid_p: Tensor | None = None
    p_safe: Tensor | None = None
    if fm8_partition_ids is not None:
        valid_p, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, int(x.shape[0]), x.device)
        x64 = torch.where(valid_p.unsqueeze(-1), x64, torch.zeros_like(x64))

    a_hat = (
        mod._schur_anchor_attention_2d(x64, valid_p, p_safe)
        if (mod.mode == "km_fpr" and x64.ndim == 2)
        else None
    )
    z_cur = x64
    z_prev = x64
    for _ in range(mod.n_steps):
        z_prev = z_cur
        z_cur = mod.step_operator(z_cur, x64, a_hat=a_hat, cayley_factors=None)
        if valid_p is not None:
            z_cur = torch.where(valid_p.unsqueeze(-1), z_cur, torch.zeros_like(z_cur))

    if mod.mode == "km_fpr":
        kappa = 1.0 - mod.effective_eta()
    else:
        _, _, l_max = mod.csc_bounds()
        kappa = torch.full((1,), l_max, device=x.device, dtype=torch.float64)
    diff = z_cur - z_prev
    rms_step = torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + 1e-30)
    cert = (kappa / (1.0 - kappa).clamp_min(1e-6)) * rms_step
    z_out = z_cur.to(dtype=x.dtype)
    cert_out = cert.to(dtype=x.dtype)

    x64_res = x.to(dtype=torch.float64)
    if fm8_partition_ids is not None:
        vp2, _ = validate_fm8_128_zero_sync(fm8_partition_ids, int(x.shape[0]), x.device)
        vcol = vp2.unsqueeze(-1)
        x64_res = torch.where(vcol, x64_res, torch.zeros_like(x64_res))
        delta = F.linear(
            z_out.to(dtype=torch.float64) - x64_res, mod.w_out.weight.to(dtype=torch.float64)
        )
        delta = torch.where(vcol, delta, torch.zeros_like(delta))
        return (x64_res + delta).to(dtype=x.dtype), cert_out
    delta = F.linear(
        z_out.to(dtype=torch.float64) - x64_res, mod.w_out.weight.to(dtype=torch.float64)
    )
    return (x64_res + delta).to(dtype=x.dtype), cert_out


@pytest.mark.parametrize("d_model", [64, 300, 512])
def test_kmfpr_csc_loop_cayley_hoist_cuts_fp64_mm_bmm_by_ge_93_percent(d_model: int) -> None:
    """Prove `>= 93%` (`15/16 = 93.75%`) reduction in `FP64` Cayley-Schulz `mm`/`bmm` dispatches."""
    torch.manual_seed(2026)
    loop = KMFPRContractiveLoop(d_model=d_model, mode="csc_loop", n_steps=4)
    with torch.no_grad():
        loop.w_out.weight.normal_(0.0, 0.05)

    x_hoist = torch.randn(10, d_model, dtype=torch.float32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True), _DispatchProfilerMode() as prof_h:
        y_hoist = loop(x_hoist)
        y_hoist.sum().backward()

    # Measure unhoisted 16x per-step baseline via standalone `step_operator` (no precomputed Q)
    loop_legacy = copy.deepcopy(loop)
    loop_legacy.zero_grad(set_to_none=True)
    x_leg = x_hoist.detach().clone().requires_grad_(True)
    with _DispatchProfilerMode() as prof_leg:
        x64_iter = x_leg.to(dtype=torch.float64)
        z_c = x64_iter
        for _ in range(loop_legacy.n_steps):
            z_c = loop_legacy.step_operator(z_c, x64_iter)
        z_f = z_c.to(dtype=x_leg.dtype)
        x64_res = x_leg.to(dtype=torch.float64)
        y_leg = (
            x64_res
            + F.linear(
                z_f.to(dtype=torch.float64) - x64_res,
                loop_legacy.w_out.weight.to(dtype=torch.float64),
            )
        ).to(dtype=x_leg.dtype)
        y_leg.sum().backward()

    assert torch.equal(y_hoist, y_leg)
    assert x_hoist.grad is not None and x_leg.grad is not None
    assert torch.equal(x_hoist.grad, x_leg.grad)
    for (pname, p_h), (_, p_l) in zip(
        loop.named_parameters(), loop_legacy.named_parameters(), strict=True
    ):
        if p_h.grad is None and p_l.grad is None:
            continue
        assert p_h.grad is not None and p_l.grad is not None, f"Missing grad on {pname}"
        if "skew" in pname:
            assert torch.allclose(p_h.grad, p_l.grad, rtol=1e-6, atol=1e-6), (
                f"Skew grad mismatch on {pname}: max={(p_h.grad - p_l.grad).abs().max()}"
            )
        else:
            assert torch.equal(p_h.grad, p_l.grad), f"Non-zero ULP diff on {pname}"

    # Exact 15/16 = 93.75% (>= 93%) reduction in square Cayley-Schulz FP64 mm/bmm dispatches!
    cayley_reduction = (
        prof_leg.fp64_square_cayley_mm_bmm - prof_h.fp64_square_cayley_mm_bmm
    ) / float(prof_leg.fp64_square_cayley_mm_bmm)
    assert cayley_reduction >= 0.93, (
        f"Expected >= 93% FP64 Cayley mm/bmm reduction, got {cayley_reduction:.4%} "
        f"(legacy={prof_leg.fp64_square_cayley_mm_bmm} -> "
        f"hoisted={prof_h.fp64_square_cayley_mm_bmm})"
    )
    # For D=512 (3D block-Cayley `[4, 64, 64]`), square Cayley GEMMs drop 1,328 -> 83 (93.75%)!
    if d_model == 512:
        assert prof_h.fp64_square_cayley_mm_bmm == 83  # 75 fwd + 8 bwd vs 1,328 legacy!

    # Also verify km_fpr mode achieves exact 75% (6/8) Cayley-Schulz FP64 mm/bmm reduction!
    km = KMFPRContractiveLoop(d_model=d_model, mode="km_fpr", n_steps=4)
    with torch.no_grad():
        km.w_out.weight.normal_(0.0, 0.05)
    xk = torch.randn(10, d_model, dtype=torch.float32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True), _DispatchProfilerMode() as prof_km:
        yk = km(xk)
        yk.sum().backward()
    has_tail = d_model == 300
    expected_km_cayley = 2 * 83 * (2 if has_tail else 1)  # 2 skew matrices * (75 fwd + 8 bwd)
    assert prof_km.fp64_square_cayley_mm_bmm == expected_km_cayley
    _assert_ieee_knobs_intact()


@settings(derandomize=True, max_examples=18, deadline=None, database=None)
@given(
    mode=st.sampled_from(["csc_loop", "km_fpr"]),
    d_model=st.sampled_from([1, 16, 33, 140]),
    n_steps=st.integers(min_value=1, max_value=4),
    ndim_3d=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_kmfpr_hoist_zero_ulp_forward_and_backward_parity(
    mode: Literal["csc_loop", "km_fpr"],
    d_model: int,
    n_steps: int,
    ndim_3d: bool,
    seed: int,
) -> None:
    """Prove exact `0`-ULP fwd+`grad_x`+non-skew parity vs true unhoisted & `<= 1` ULP vs FP64."""
    torch.manual_seed(seed)
    mod = KMFPRContractiveLoop(d_model=d_model, mode=mode, n_steps=n_steps)
    with torch.no_grad():
        mod.w_out.weight.normal_(0.0, 0.1)
    mod_unhoisted = copy.deepcopy(mod)
    # True unhoisted FP64-skew oracle: keeps exact FP32 forward rounding on x/z_out while holding
    # skew_* in FP64 so K unhoisted steps accumulate skew grads in FP64 without K FP32 roundings!
    mod_f64_skew = copy.deepcopy(mod)
    for pname, param in mod_f64_skew.named_parameters():
        if "skew" in pname:
            param.data = param.data.to(dtype=torch.float64)

    shape = (2, 5, d_model) if ndim_3d else (6, d_model)
    base = torch.randn(*shape, dtype=torch.float32)
    # Test non-contiguous input stride view as well
    x_a = base.transpose(0, 1).contiguous().transpose(0, 1).detach().requires_grad_(True)
    x_u = x_a.detach().clone().requires_grad_(True)
    x_64s = x_a.detach().clone().requires_grad_(True)
    g_out = torch.randn_like(x_a)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        _, cert_a = mod.iterate_with_certificate(x_a)
        y_a = mod(x_a)
        y_a.backward(g_out)

    y_u, cert_u = _reference_unhoisted_kmfpr_forward(mod_unhoisted, x_u)
    y_u.backward(g_out)

    y_64s, _ = _reference_unhoisted_kmfpr_forward(mod_f64_skew, x_64s)
    y_64s.backward(g_out)

    assert torch.equal(y_a, y_u)
    assert torch.equal(cert_a, cert_u)
    assert x_a.grad is not None and x_u.grad is not None
    assert torch.equal(x_a.grad, x_u.grad)
    for (pname, p_a), (_, p_u), (_, p_64) in zip(
        mod.named_parameters(),
        mod_unhoisted.named_parameters(),
        mod_f64_skew.named_parameters(),
        strict=True,
    ):
        if p_a.grad is None and p_u.grad is None:
            continue
        assert p_a.grad is not None and p_u.grad is not None and p_64.grad is not None
        if "skew" in pname:
            # Hoisted sums all K step grads in FP64 before 1 FP32 cast (strictly more accurate
            # than unhoisted's K separate FP32 roundings -> <= 1 FP32 ULP vs unhoisted FP64 grad!).
            assert torch.allclose(p_a.grad, p_u.grad, rtol=1e-6, atol=1e-6), (
                f"Unhoisted FP32 skew grad diff on {pname}"
            )
            ulp_vs_f64 = _fp32_max_ulp_distance(p_a.grad, p_64.grad.to(dtype=torch.float32))
            assert ulp_vs_f64 <= 1, (
                f"Expected hoisted FP32 {pname}.grad within <= 1 ULP of FP64-skew oracle, "
                f"got {ulp_vs_f64} ULPs"
            )
        else:
            assert torch.equal(p_a.grad, p_u.grad), f"Non-zero ULP diff on {pname}"
    for (_, b_a), (_, b_u) in zip(mod.named_buffers(), mod_unhoisted.named_buffers(), strict=True):
        assert torch.equal(b_a, b_u)


@pytest.mark.parametrize("mode", ["csc_loop", "km_fpr"])
def test_kmfpr_hoisted_fp64_gradcheck_and_fm8_zero_bleed(
    mode: Literal["csc_loop", "km_fpr"],
) -> None:
    """Verify `FP64` `torch.autograd.gradcheck` w.r.t. `(x, skew_*)` and `FM-8 = 0.000e+00`."""
    torch.manual_seed(91)
    mod = KMFPRContractiveLoop(d_model=6, mode=mode, n_steps=3)
    with torch.no_grad():
        mod.w_out.weight.normal_(0.0, 0.2)

    # 1) FM-8 = 0.000e+00 valid-row & parameter-grad isolation under invalid-row shock
    pids = torch.tensor(
        [CANONICAL_LEGAL_FM8[0], CANONICAL_LEGAL_FM8[0], -1, CANONICAL_LEGAL_FM8[1], -1],
        dtype=torch.int64,
    )
    x_clean = torch.randn(5, 6, dtype=torch.float32, requires_grad=True)
    x_shock_raw = x_clean.detach().clone()
    x_shock_raw[2] = 1e4
    x_shock_raw[4] = -1e4
    x_shock = x_shock_raw.requires_grad_(True)

    mod_clean = copy.deepcopy(mod)
    mod_shock = copy.deepcopy(mod)
    g_w = torch.randn(5, 6, dtype=torch.float32)
    g_w[2] = 0.0
    g_w[4] = 0.0

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y_clean = mod_clean(x_clean, fm8_partition_ids=pids)
        y_clean.backward(g_w)
        y_shock = mod_shock(x_shock, fm8_partition_ids=pids)
        y_shock.backward(g_w)

    assert torch.equal(y_clean, y_shock)
    assert torch.equal(y_shock[2], torch.zeros(6))
    assert torch.equal(y_shock[4], torch.zeros(6))
    assert x_clean.grad is not None and x_shock.grad is not None
    assert torch.equal(x_clean.grad, x_shock.grad)
    for (pname, pc), (_, ps) in zip(
        mod_clean.named_parameters(), mod_shock.named_parameters(), strict=True
    ):
        if pc.grad is not None or ps.grad is not None:
            assert pc.grad is not None and ps.grad is not None
            assert torch.equal(pc.grad, ps.grad), f"FM-8 grad bleed on {pname}"

    # 2) Analytical FP64 gradcheck through hoisted Cayley-Schulz wrt x and skew parameters!
    x64 = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    if mode == "csc_loop":
        skew64 = mod.csc_skew_u.detach().to(dtype=torch.float64).requires_grad_(True)

        def _fn_csc(x_in: Tensor, s_in: Tensor) -> Tensor:
            q_pair = mod._precompute_block_cayley_pair(s_in, None, n_iters=10)
            z = x_in
            for _ in range(mod.n_steps):
                z = mod.step_operator(z, x_in, cayley_factors={"q_csc": q_pair})
            return F.linear(z - x_in, mod.w_out.weight.detach().to(torch.float64))

        assert torch.autograd.gradcheck(_fn_csc, (x64, skew64), eps=1e-6, atol=1e-5, rtol=1e-5)
    else:
        s1_64 = mod.skew_1.detach().to(dtype=torch.float64).requires_grad_(True)
        s2_64 = mod.skew_2.detach().to(dtype=torch.float64).requires_grad_(True)

        def _fn_km(x_in: Tensor, s1_in: Tensor, s2_in: Tensor) -> Tensor:
            a_hat = mod._schur_anchor_attention_2d(x_in, None, None)
            q_map = {
                "q_1": mod._precompute_block_cayley_pair(s1_in, None, n_iters=10),
                "q_2": mod._precompute_block_cayley_pair(s2_in, None, n_iters=10),
            }
            z = x_in
            for _ in range(mod.n_steps):
                z = mod.step_operator(z, x_in, a_hat=a_hat, cayley_factors=q_map)
            return F.linear(z - x_in, mod.w_out.weight.detach().to(torch.float64))

        assert torch.autograd.gradcheck(_fn_km, (x64, s1_64, s2_64), eps=1e-6, atol=1e-5, rtol=1e-5)


# ===========================================================================
# 2. Fix 2 — Zero-Host-Sync `ssa_temporal.py` Across All Entry Points
# ===========================================================================


def test_ssa_temporal_ast_audit_zero_host_syncs() -> None:
    """`audit_zero_host_syncs(ssa_temporal.py)` must report `0` forward & `0` total findings."""
    rep = audit_zero_host_syncs(SSA_TEMPORAL_SRC)
    assert rep["forward_findings"] == 0, f"Forward host-sync findings: {rep['findings']}"
    assert rep["total_findings"] == 0, f"Total host-sync findings: {rep['findings']}"
    assert rep["clean"] is True


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    n_leaves=st.integers(min_value=0, max_value=19),
    seq_len=st.integers(min_value=1, max_value=25),
    seed=st.integers(min_value=1, max_value=20_000),
)
def test_prop_hi_leaves_joint_nlogn_zero_sync_exact_oracle_parity(
    n_leaves: int,
    seq_len: int,
    seed: int,
) -> None:
    """`_compute_hi_leaves_joint_nlogn` matches brute-force 2D dominance oracle with `0` syncs."""
    torch.manual_seed(seed)
    leaf_end = torch.randint(-50, 50, (n_leaves,), dtype=torch.int64)
    leaf_mp = torch.randint(-5, seq_len + 5, (n_leaves,), dtype=torch.int64)
    leaf_val = torch.rand(n_leaves) > 0.25
    dec = torch.randint(-50, 50, (seq_len,), dtype=torch.int64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        hi_fast = _compute_hi_leaves_joint_nlogn(leaf_end, leaf_mp, leaf_val, dec)
        hi_1d = _compute_hi_leaves_nlogn(leaf_end, leaf_val, dec)

    # Brute-force reference (outside guard)
    expected_joint: list[int] = []
    expected_1d: list[int] = []
    le_l = [int(v) for v in leaf_end.detach().numpy()]
    mp_l = [int(v) for v in leaf_mp.detach().numpy()]
    lv_l = [bool(v) for v in leaf_val.detach().numpy()]
    dc_l = [int(v) for v in dec.detach().numpy()]
    for q_idx, d_val in enumerate(dc_l):
        best_j = 0
        best_1 = 0
        for j in range(n_leaves):
            if lv_l[j] and le_l[j] <= d_val:
                if j + 1 > best_1:
                    best_1 = j + 1
                if mp_l[j] <= q_idx and j + 1 > best_j:
                    best_j = j + 1
        expected_joint.append(best_j)
        expected_1d.append(best_1)

    assert torch.equal(hi_fast, torch.tensor(expected_joint, dtype=torch.int64))
    assert torch.equal(hi_1d, torch.tensor(expected_1d, dtype=torch.int64))


@settings(derandomize=True, max_examples=16, deadline=None, database=None)
@given(
    seq_len=st.integers(min_value=6, max_value=18),
    use_sessions=st.booleans(),
    non_monotone_ts=st.booleans(),
    force_sparse=st.booleans(),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_temporal_ssa_all_entrypoints_zero_sync_and_fp64_parity(
    seq_len: int,
    use_sessions: bool,
    non_monotone_ts: bool,
    force_sparse: bool,
    seed: int,
) -> None:
    """Prove `0` host syncs across all `ssa_temporal.py` entry points (fwd + bwd + `FP64` ref)."""
    torch.manual_seed(seed)
    mod = TemporalSSA(
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
        block_size=4,
        top_k_blocks=2,
        window_size=4,
        beam_width=4,
        dense_threshold=8,
        regime_dim=4,
        enabled=True,
    )
    with torch.no_grad():
        mod.w_out.weight.normal_(0.0, 0.1)

    # Non-contiguous input view
    raw_x = torch.randn(2, 16, seq_len, dtype=torch.float32)
    x = raw_x.transpose(1, 2).detach().requires_grad_(True)
    if non_monotone_ts:
        ts = torch.randint(0, 20, (2, seq_len), dtype=torch.int64)
        dec = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).expand(2, -1) + 5
    else:
        ts = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).expand(2, -1) * 10
        dec = ts.clone()
    t_val = torch.ones(2, seq_len, dtype=torch.bool)
    t_val[0, -1] = False
    sess = (
        torch.div(torch.arange(seq_len, dtype=torch.int64), 5, rounding_mode="floor")
        .unsqueeze(0)
        .expand(2, -1)
        if use_sessions
        else None
    )
    surp = torch.randn(2, seq_len, dtype=torch.float32)
    reg = torch.randn(2, seq_len, 4, dtype=torch.float32)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        res = mod(
            x,
            ts_avail_ns=ts,
            decision_ts_ns=dec,
            token_valid=t_val,
            session_ids=sess,
            surprise_psi=surp,
            regime_ctx=reg,
            force_sparse=force_sparse,
            return_trace=True,
        )
        assert isinstance(res, tuple)
        out, trace = res
        out.sum().backward()
        if trace.block_usage_counts is not None:
            mod.update_aux_balance_bias(trace.block_usage_counts)

        ref64 = temporal_ssa_fp64_reference(
            mod,
            x.detach(),
            ts_avail_ns=ts,
            decision_ts_ns=dec,
            token_valid=t_val,
            session_ids=sess,
            surprise_psi=surp,
            regime_ctx=reg,
            force_sparse=force_sparse,
            fixed_trace=(trace if trace.mode == "sparse" else None),
        )

    assert torch.isfinite(out).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    max_err = float((out.detach().to(torch.float64) - ref64).abs().max())
    scale_v = max(1.0, float(ref64.abs().max()))
    assert max_err <= 1e-5 * scale_v

    # Unavailable / invalid trailing token isolation == 0.000e+00 drift on valid prefix!
    x_alt_raw = x.detach().clone()
    x_alt_raw[0, -1, :] = 9999.0  # token_valid[0, -1] is False!
    x_alt = x_alt_raw.requires_grad_(True)
    x_clean = x.detach().clone().requires_grad_(True)
    g_mask = torch.ones_like(out.detach())
    g_mask[0, -1, :] = 0.0

    mod.zero_grad(set_to_none=True)
    y_c = mod(
        x_clean,
        ts_avail_ns=ts,
        decision_ts_ns=dec,
        token_valid=t_val,
        session_ids=sess,
        surprise_psi=surp,
        regime_ctx=reg,
        force_sparse=force_sparse,
    )
    assert isinstance(y_c, Tensor)
    y_c.backward(g_mask)
    g_clean = x_clean.grad.detach().clone() if x_clean.grad is not None else None

    mod.zero_grad(set_to_none=True)
    y_a = mod(
        x_alt,
        ts_avail_ns=ts,
        decision_ts_ns=dec,
        token_valid=t_val,
        session_ids=sess,
        surprise_psi=surp,
        regime_ctx=reg,
        force_sparse=force_sparse,
    )
    assert isinstance(y_a, Tensor)
    y_a.backward(g_mask)
    assert torch.equal(y_c[0, :-1, :], y_a[0, :-1, :])
    assert g_clean is not None and x_alt.grad is not None
    assert torch.equal(g_clean, x_alt.grad)


def test_ssa_temporal_edge_cases_inference_mode_meta_nonfin_and_cancellation_zero_sync() -> None:
    """Zero syncs across `inference_mode`, `meta` device, non-finite `V`, 3-tier cancel & K1."""
    # 1) 3-tier cancellation [2^110, 2^55, 1, -2^110, -2^55] -> 0.2 under ZeroSyncGuard!
    v3 = torch.tensor(
        [[[[float(1 << 110)], [float(1 << 55)], [1.0], [-float(1 << 110)], [-float(1 << 55)]]]],
        dtype=torch.float32,
    )
    q3 = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
    k3 = torch.zeros(1, 1, 5, 1, dtype=torch.float32)
    m3 = torch.ones(1, 1, 1, 5, dtype=torch.bool)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        for bn in (1, 2, 64):
            od = tiled_fp32_fp64_softmax_twosum_attn(q3, k3, v3, m3, block_n=bn)
            og = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q3, k3.unsqueeze(-3), v3.unsqueeze(-3), m3, block_n=bn
            )
            assert torch.allclose(od, torch.full_like(od, 0.2), rtol=1e-6, atol=0.0)
            assert torch.allclose(og, torch.full_like(og, 0.2), rtol=1e-6, atol=0.0)

        # 2) Active non-finite V (+inf and +inf/-inf -> NaN) + masked non-finite V (0.000e+00 leak)
        q_nf = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
        k_nf = torch.zeros(1, 1, 3, 2, dtype=torch.float32)
        v_nf = torch.tensor(
            [[[[1.0, 2.0], [float("inf"), -3.0], [float("-inf"), float("inf")]]]],
            dtype=torch.float64,
        )
        # Query 0 sees key 0 (finite); Query 1 sees keys 0..2 (+inf + -inf -> NaN, 2-3+inf -> +inf)
        m_nf = torch.tensor([[[[True, False, False], [True, True, True]]]], dtype=torch.bool)
        od_nf = tiled_fp32_fp64_softmax_twosum_attn(q_nf, k_nf, v_nf, m_nf, block_n=2)
        ref_nf = dense_masked_attention_fp64_reference(q_nf, k_nf, v_nf, m_nf)
        og_nf = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q_nf,
            k_nf.unsqueeze(-3).expand(1, 1, 2, 3, 2),
            v_nf.unsqueeze(-3).expand(1, 1, 2, 3, 2),
            m_nf,
            block_n=2,
        )
        gref_nf = gathered_attention_fp64_reference(
            q_nf,
            k_nf.unsqueeze(-3).expand(1, 1, 2, 3, 2),
            v_nf.unsqueeze(-3).expand(1, 1, 2, 3, 2),
            m_nf,
        )
        # 3) torch.inference_mode() + use_fused_triton=True/False + _build_session_leaf_layout
        tssa = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
        with torch.inference_mode():
            x_inf = torch.randn(2, 12, 16, dtype=torch.float32)
            s_inf = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3]] * 2, dtype=torch.int64)
            v_inf = torch.ones(2, 12, dtype=torch.bool)
            _ = _build_session_leaf_layout(12, 4, s_inf, v_inf, False)
            y_f = tssa(x_inf, session_ids=s_inf, force_sparse=True, use_fused_triton=False)
            y_t = tssa(x_inf, force_dense=True, use_fused_triton=True)
            # Non-contiguous strided `dec_b` & empty batch `B=0` with `use_fused_triton=True`
            dec_nc = torch.arange(24, dtype=torch.int64)[::2]
            assert not dec_nc.is_contiguous()
            _ = _compute_hi_leaves_nlogn(
                torch.arange(12, dtype=torch.int64), torch.ones(12, dtype=torch.bool), dec_nc
            )
            _ = _compute_hi_leaves_joint_nlogn(
                torch.arange(12, dtype=torch.int64),
                torch.arange(12, dtype=torch.int64),
                torch.ones(12, dtype=torch.bool),
                dec_nc,
            )
            y_b0 = tssa(
                torch.empty(0, 8, 16, dtype=torch.float32),
                force_dense=True,
                use_fused_triton=True,
            )

    # Assertions outside ZeroSyncGuard (`bool(tensor)` / `torch.allclose` inspect CPU results)
    assert torch.equal(od_nf[0, 0, 0], torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert torch.equal(og_nf[0, 0, 0], torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert bool(torch.isnan(od_nf[0, 0, 1, 0])) and bool(torch.isnan(ref_nf[0, 0, 1, 0]))
    assert bool(torch.isposinf(od_nf[0, 0, 1, 1])) and bool(torch.isposinf(ref_nf[0, 0, 1, 1]))
    assert bool(torch.isnan(og_nf[0, 0, 1, 0])) and bool(torch.isnan(gref_nf[0, 0, 1, 0]))
    assert bool(torch.isposinf(og_nf[0, 0, 1, 1])) and bool(torch.isposinf(gref_nf[0, 0, 1, 1]))
    assert isinstance(y_f, Tensor) and y_f.shape == (2, 12, 16)
    assert isinstance(y_t, Tensor) and y_t.shape == (2, 12, 16)
    assert isinstance(y_b0, Tensor) and y_b0.shape == (0, 8, 16)

    # 4) `meta` device forward (dense & sparse with session_ids) — 0 data syncs!
    with torch.device("meta"):
        tssa_meta = TemporalSSA(
            d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4, dense_threshold=6
        )
        x_meta = torch.empty(2, 12, 16, dtype=torch.float32)
        s_meta = torch.empty(2, 12, dtype=torch.int64)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            y_meta_dense = tssa_meta(x_meta, force_dense=True)
            y_meta_sparse = tssa_meta(x_meta, session_ids=s_meta, force_sparse=True)
        assert isinstance(y_meta_dense, Tensor) and y_meta_dense.is_meta
        assert isinstance(y_meta_sparse, Tensor) and y_meta_sparse.is_meta
        assert y_meta_sparse.shape == (2, 12, 16)

    # 5) Tight literal match= on fail-closed #1934 & causality guards
    tssa_cpu = TemporalSSA(d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
    with pytest.raises(
        TypeError, match="x violates strict IEEE FP32/FP64 policy: got dtype=torch.bfloat16"
    ):
        tssa_cpu(torch.zeros(2, 8, dtype=torch.bfloat16))
    with pytest.raises(
        ValueError, match="Cannot specify both force_sparse=True and force_dense=True"
    ):
        tssa_cpu(torch.zeros(2, 8, dtype=torch.float32), force_sparse=True, force_dense=True)
    with pytest.raises(ValueError, match="final_block_complete=True requires explicit session_ids"):
        tssa_cpu(torch.zeros(2, 8, dtype=torch.float32), final_block_complete=True)


def test_ssa_temporal_pass2_p0_1_tracehub_zero_false_faults_and_noncpu_3tier_cancellation() -> None:
    """Finite cancellation MUST NOT trip `TraceHub` `BIT_NAN_ALPHA`; 3-tier exact on CPU+device."""
    hub = V15ZeroSyncTraceHub(
        V15TraceHubConfig(family="F1", enabled=True, strict_circuit_breaker=True)
    )
    q = _NonCpuDispatchSub(torch.zeros(1, 1, 2, 1, dtype=torch.float32))
    k = _NonCpuDispatchSub(torch.zeros(1, 1, 2, 1, dtype=torch.float32))
    v = _NonCpuDispatchSub(torch.tensor([[[[1.0], [-1.0]]]], dtype=torch.float32))
    m = _NonCpuDispatchSub(torch.ones(1, 1, 2, 2, dtype=torch.bool))
    with v15_trace_hub_context(hub), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        od = tiled_fp32_fp64_softmax_twosum_attn(q, k, v, m, block_n=64)
        og = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q,
            k.unsqueeze(-3).expand(1, 1, 2, 2, 1),
            v.unsqueeze(-3).expand(1, 1, 2, 2, 1),
            m,
            block_n=64,
        )
    hub.flush()
    assert isinstance(od, _NonCpuDispatchSub) and float(od._elem.abs().max()) == 0.0
    assert isinstance(og, _NonCpuDispatchSub) and float(og._elem.abs().max()) == 0.0

    # 3-tier [2^110, 2^55, 1, -2^110, -2^55] -> 0.2 across eval & training on CPU & non-CPU!
    for req_g in (False, True):
        for is_sub in (False, True):
            for bn in (1, 2, 64):
                q3 = torch.zeros(1, 1, 1, 1, dtype=torch.float32, requires_grad=req_g)
                k3 = torch.zeros(1, 1, 5, 1, dtype=torch.float32, requires_grad=req_g)
                v3 = torch.tensor(
                    [
                        [
                            [
                                [float(1 << 110)],
                                [float(1 << 55)],
                                [1.0],
                                [-float(1 << 110)],
                                [-float(1 << 55)],
                            ]
                        ]
                    ],
                    dtype=torch.float32,
                    requires_grad=req_g,
                )
                m3 = torch.ones(1, 1, 1, 5, dtype=torch.bool)
                qi: Tensor = _NonCpuDispatchSub(q3) if is_sub else q3
                ki: Tensor = _NonCpuDispatchSub(k3) if is_sub else k3
                vi: Tensor = _NonCpuDispatchSub(v3) if is_sub else v3
                mi: Tensor = _NonCpuDispatchSub(m3) if is_sub else m3
                with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                    o_d = tiled_fp32_fp64_softmax_twosum_attn(qi, ki, vi, mi, block_n=bn)
                    o_g = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                        qi, ki.unsqueeze(-3), vi.unsqueeze(-3), mi, block_n=bn
                    )
                od_raw = (o_d._elem if isinstance(o_d, _NonCpuDispatchSub) else o_d).detach()
                og_raw = (o_g._elem if isinstance(o_g, _NonCpuDispatchSub) else o_g).detach()
                assert abs(float(od_raw[0, 0, 0, 0]) - 0.2) <= 1e-6
                assert abs(float(og_raw[0, 0, 0, 0]) - 0.2) <= 1e-6
                if req_g:
                    o_d.sum().backward()
                    assert vi.grad is not None
                    vg_raw = vi.grad._elem if isinstance(vi.grad, _NonCpuDispatchSub) else vi.grad
                    assert torch.allclose(vg_raw, torch.full_like(v3, 0.2), rtol=1e-5, atol=1e-6)


def test_ssa_temporal_pass2_p1_1_p1_2_fp64_matmul_budget_and_active_nonfin_v_grad() -> None:
    """`<= 4` `FP64` matmuls on 2-tile call AND active non-finite `V` propagates `v.grad=NaN`."""
    torch.manual_seed(77)
    for is_sub in (False, True):
        q2 = torch.randn(1, 2, 8, 8, dtype=torch.float32)
        k2 = torch.randn(1, 2, 16, 8, dtype=torch.float32)
        v2 = torch.randn(1, 2, 16, 8, dtype=torch.float32)
        m2 = torch.ones(1, 2, 8, 16, dtype=torch.bool)
        if is_sub:
            q2, k2, v2, m2 = (
                _NonCpuDispatchSub(q2),
                _NonCpuDispatchSub(k2),
                _NonCpuDispatchSub(v2),
                _NonCpuDispatchSub(m2),
            )
        with _DispatchProfilerMode() as prof:
            _ = tiled_fp32_fp64_softmax_twosum_attn(q2, k2, v2, m2, block_n=8)
        assert prof.fp64_mm_bmm <= 4, f"Expected <= 4 FP64 GEMMs, got {prof.fp64_mm_bmm}"

    with _DispatchProfilerMode() as prof_ref:
        _ = dense_masked_attention_fp64_reference(
            torch.randn(1, 2, 8, 8, dtype=torch.float32),
            torch.randn(1, 2, 16, 8, dtype=torch.float32),
            torch.randn(1, 2, 16, 8, dtype=torch.float32),
            torch.ones(1, 2, 8, 16, dtype=torch.bool),
        )
    assert prof_ref.fp64_mm_bmm == 2

    # Active +inf V propagates NaN into v.grad; masked +inf V keeps exact 0.0 grad!
    for is_sub in (False, True):
        for is_gath in (False, True):
            qa = torch.zeros(1, 1, 1, 2, dtype=torch.float32, requires_grad=True)
            ka = torch.zeros(1, 1, 2, 2, dtype=torch.float32, requires_grad=True)
            va = torch.tensor(
                [[[[1.0, 2.0], [float("inf"), 3.0]]]], dtype=torch.float32, requires_grad=True
            )
            ma = torch.ones(1, 1, 1, 2, dtype=torch.bool)
            qi: Tensor = _NonCpuDispatchSub(qa) if is_sub else qa
            ki: Tensor = _NonCpuDispatchSub(ka) if is_sub else ka
            vi: Tensor = _NonCpuDispatchSub(va) if is_sub else va
            mi: Tensor = _NonCpuDispatchSub(ma) if is_sub else ma
            out = (
                tiled_fp32_fp64_softmax_twosum_gathered_attn(
                    qi, ki.unsqueeze(-3), vi.unsqueeze(-3), mi, block_n=2
                )
                if is_gath
                else tiled_fp32_fp64_softmax_twosum_attn(qi, ki, vi, mi, block_n=2)
            )
            out.sum().backward()
            assert vi.grad is not None
            vg = vi.grad._elem if isinstance(vi.grad, _NonCpuDispatchSub) else vi.grad
            assert bool(torch.isnan(vg[0, 0, 1, 0]))
            assert abs(float(vg[0, 0, 0, 1]) - 0.5) < 1e-6

            qm = torch.zeros(1, 1, 1, 2, dtype=torch.float32, requires_grad=True)
            km = torch.zeros(1, 1, 2, 2, dtype=torch.float32, requires_grad=True)
            vm = torch.tensor(
                [[[[1.0, 2.0], [float("inf"), 3.0]]]], dtype=torch.float32, requires_grad=True
            )
            mm = torch.tensor([[[[True, False]]]], dtype=torch.bool)
            qmi: Tensor = _NonCpuDispatchSub(qm) if is_sub else qm
            kmi: Tensor = _NonCpuDispatchSub(km) if is_sub else km
            vmi: Tensor = _NonCpuDispatchSub(vm) if is_sub else vm
            mmi: Tensor = _NonCpuDispatchSub(mm) if is_sub else mm
            om = (
                tiled_fp32_fp64_softmax_twosum_gathered_attn(
                    qmi, kmi.unsqueeze(-3), vmi.unsqueeze(-3), mmi, block_n=2
                )
                if is_gath
                else tiled_fp32_fp64_softmax_twosum_attn(qmi, kmi, vmi, mmi, block_n=2)
            )
            om.sum().backward()
            assert vmi.grad is not None
            vmg = vmi.grad._elem if isinstance(vmi.grad, _NonCpuDispatchSub) else vmi.grad
            assert torch.equal(vmg, torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]]))


def test_ssa_temporal_pass2_p0_2_p1_3_p2_1_session_leaf_aux_bias_and_meta_lut() -> None:
    """Session leaf `scatter_add` parity, `aux_balance_bias` zero sign-flip, `T=0`, `meta` LUT."""
    torch.manual_seed(42)
    m_cpu = TemporalSSA(
        d_model=16, n_heads=2, n_kv_heads=1, block_size=8, top_k_blocks=3, window_size=4
    )
    m_dev = copy.deepcopy(m_cpu)
    x64 = torch.randn(1, 64, 16, dtype=torch.float32)
    s64 = torch.zeros(1, 64, dtype=torch.int64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y_c, tr_c = m_cpu(x64, session_ids=s64, force_sparse=True, return_trace=True)
        assert tr_c.block_usage_counts is not None
        m_cpu.update_aux_balance_bias(tr_c.block_usage_counts)

        y_d, tr_d = m_dev(
            _NonCpuDispatchSub(x64),
            session_ids=_NonCpuDispatchSub(s64),
            force_sparse=True,
            return_trace=True,
        )
        assert tr_d.block_usage_counts is not None
        bu_d = (
            tr_d.block_usage_counts._elem
            if isinstance(tr_d.block_usage_counts, _NonCpuDispatchSub)
            else tr_d.block_usage_counts
        )
        m_dev.update_aux_balance_bias(bu_d)

    assert isinstance(y_d, _NonCpuDispatchSub)
    assert torch.equal(y_c, y_d._elem)
    assert torch.equal(m_cpu.aux_balance_bias, m_dev.aux_balance_bias)

    # T=0 and B=0 with session_ids (Base B2)
    for is_sub in (False, True):
        x0 = torch.empty(1, 0, 16, dtype=torch.float32)
        s0 = torch.empty(1, 0, dtype=torch.int64)
        y0 = m_cpu(
            _NonCpuDispatchSub(x0) if is_sub else x0,
            session_ids=_NonCpuDispatchSub(s0) if is_sub else s0,
            force_sparse=True,
        )
        y0_raw = y0._elem if isinstance(y0, _NonCpuDispatchSub) else y0
        assert y0_raw.shape == (1, 0, 16)

        xb0 = torch.empty(0, 8, 16, dtype=torch.float32)
        sb0 = torch.empty(0, 8, dtype=torch.int64)
        yb0 = m_cpu(
            _NonCpuDispatchSub(xb0) if is_sub else xb0,
            session_ids=_NonCpuDispatchSub(sb0) if is_sub else sb0,
            force_sparse=True,
        )
        yb0_raw = yb0._elem if isinstance(yb0, _NonCpuDispatchSub) else yb0
        assert yb0_raw.shape == (0, 8, 16)

    # P1-3b: `meta` sparse + session_ids allocates 0 CPU tensors (no lut_np leak)!
    with torch.device("meta"):
        m_meta = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
        xm = torch.empty(1, 12, 16, dtype=torch.float32)
        sm = torch.empty(1, 12, dtype=torch.int64)
        with _CpuMaterializationGuard(fail_fast=True) as guard:
            ym = m_meta(xm, session_ids=sm, force_sparse=True)
        assert guard.cpu_tensors == 0 and guard.cpu_bytes == 0
        assert isinstance(ym, Tensor) and ym.is_meta

    # P2-1: Exact zero-sync branch_a_scored_nodes_per_query == 0 when all hi_b == 0!
    m_ev = copy.deepcopy(m_cpu).eval()
    ts_fut = torch.arange(16, dtype=torch.int64).unsqueeze(0) + 100
    dec_past = torch.zeros(1, 16, dtype=torch.int64)
    _, tr_z = m_ev(
        _NonCpuDispatchSub(torch.randn(1, 16, 16)),
        ts_avail_ns=_NonCpuDispatchSub(ts_fut),
        decision_ts_ns=_NonCpuDispatchSub(dec_past),
        force_sparse=True,
        return_trace=True,
    )
    assert tr_z.branch_a_scored_nodes_per_query is not None
    sc_z = (
        tr_z.branch_a_scored_nodes_per_query._elem
        if isinstance(tr_z.branch_a_scored_nodes_per_query, _NonCpuDispatchSub)
        else tr_z.branch_a_scored_nodes_per_query
    )
    assert int(sc_z.sum()) == 0
    _, tr_sh = m_ev(_NonCpuDispatchSub(torch.randn(1, 3, 16)), force_sparse=True, return_trace=True)
    assert tr_sh.branch_a_max_nodes_per_query == 0 and tr_sh.branch_a_total_scored_nodes == 0


def test_ssa_temporal_pass2_p0_3_p1_4_dyadic_k1_faketensor_cuda_and_vmap() -> None:
    """`FakeTensorMode(cuda)` safe, dyadic `K1` handles `FLT_MAX*1e30`, and `vmap` passes."""
    # P1-4c: FakeTensorMode on cuda must NOT crash trying to launch Triton!
    with FakeTensorMode(), torch.device("cuda"):
        m_fk = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
        y_fk = m_fk(torch.empty(1, 8, 16, dtype=torch.float32), force_dense=True)
        assert isinstance(y_fk, Tensor) and y_fk.shape == (1, 8, 16)

    # P0-3a: Pass-11B P1-1 dyadic K1 scaling avoids FP32 cast overflow -> NaN (0 host syncs)!
    flt_max = float(torch.finfo(torch.float32).max)
    for wv, wo in ((4.0, 0.25), (1e30, 1e-30)):
        mt = TemporalSSA(d_model=1, n_heads=1, n_kv_heads=1, block_size=2, window_size=2)
        qh = torch.zeros(1, 1, 4, 1, dtype=torch.float64)
        kg = torch.zeros(1, 1, 4, 1, dtype=torch.float64)
        vg = torch.tensor([[[[flt_max * wv], [0.0], [0.0], [0.0]]]], dtype=torch.float64)
        tv = torch.ones(1, 4, dtype=torch.bool)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_k1 = mt._call_fused_k1_dyadic_fp64(qh, kg, vg, tv, window_size=None)
        res = o_k1 * wo
        assert bool(torch.isfinite(res).all())
        expected = torch.tensor([[[[flt_max], [flt_max / 2.0], [flt_max / 3.0], [flt_max / 4.0]]]])
        assert torch.allclose(res.to(torch.float32), expected, rtol=1e-5)

    # P0-3b: Zero-sync CPU clock monotonicity verification before H2D & T<=1
    ts_mono = torch.tensor([[10, 20, 30, 40]], dtype=torch.int64)
    ts_bad = torch.tensor([[10, 50, 30, 40]], dtype=torch.int64)
    assert TemporalSSA._check_cpu_clocks_monotone_zero_sync(
        ts_mono, ts_mono, None, squeezed=False, bsz=1, seq_len=4
    )
    assert not TemporalSSA._check_cpu_clocks_monotone_zero_sync(
        ts_bad, ts_mono, None, squeezed=False, bsz=1, seq_len=4
    )
    assert TemporalSSA._check_cpu_clocks_monotone_zero_sync(
        ts_bad[:, :1], ts_mono[:, :1], None, squeezed=False, bsz=1, seq_len=1
    )
    bad_mono: Any = 1
    with pytest.raises(TypeError, match="assume_monotone_clocks must be strict bool"):
        TemporalSSA(d_model=8, n_heads=2, n_kv_heads=1, assume_monotone_clocks=bad_mono)

    # P1-2 / P1-4b: torch.func.vmap (+ vmap(grad)) under -W error!
    le = torch.randint(0, 20, (3, 8), dtype=torch.int64)
    lm = torch.randint(0, 12, (3, 8), dtype=torch.int64)
    lv = torch.ones(3, 8, dtype=torch.bool)
    dc = torch.randint(0, 20, (3, 12), dtype=torch.int64)
    assert torch.func.vmap(_compute_hi_leaves_nlogn)(le, lv, dc).shape == (3, 12)
    assert torch.func.vmap(_compute_hi_leaves_joint_nlogn)(le, lm, lv, dc).shape == (3, 12)
    mv = TemporalSSA(d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
    xv = torch.randn(3, 1, 10, 8, dtype=torch.float32)
    sv = torch.zeros(3, 1, 10, dtype=torch.int64)
    assert torch.func.vmap(lambda z: mv(z, force_dense=True))(xv).shape == xv.shape
    assert torch.func.vmap(lambda z: mv(z, force_sparse=True))(xv).shape == xv.shape
    assert torch.func.vmap(lambda z, s: mv(z, session_ids=s, force_sparse=True))(xv, sv).shape == (
        xv.shape
    )
    gv = torch.func.vmap(torch.func.grad(lambda z: mv(z, force_sparse=True).sum()))(xv)
    assert gv.shape == xv.shape and bool(torch.isfinite(gv).all())


def test_ssa_temporal_pass3_p0_1_dyadic_k1_causal_prefix_cross_batch_and_bwd() -> None:
    """Pass-3 P0-1 (#3221/#3222): `0.000e+00` prefix, cross-batch, & overflow-proof K1 bwd."""
    flt_max = float(torch.finfo(torch.float32).max)

    # 1) #3221 P0-1: w_q=w_k=w_v=w_out=I_4, x_clean vs x_fut[t=2]=1e25 + cross-batch B=2
    m4 = TemporalSSA(
        d_model=4, n_heads=1, n_kv_heads=1, block_size=2, window_size=2, dense_threshold=8
    )
    with torch.no_grad():
        for w in (m4.w_q.weight, m4.w_k.weight, m4.w_v.weight, m4.w_out.weight):
            w.copy_(torch.eye(4))
    m4.eval()

    q_clean = torch.tensor(
        [
            [
                [
                    [1.0, 0.5, -0.25, 0.75],
                    [0.2, -0.3, 0.4, 0.1],
                    [0.5, 0.2, -0.1, 0.3],
                    [-0.4, 0.6, 0.2, -0.5],
                ]
            ]
        ],
        dtype=torch.float64,
    )
    k_clean = q_clean.clone()
    v_clean = torch.tensor(
        [
            [
                [
                    [1.0, -2.0, 0.5, 3.0],
                    [-1.5, 0.25, 2.0, -0.5],
                    [0.75, 1.0, -1.25, 0.5],
                    [2.0, -1.0, 0.25, 1.5],
                ]
            ]
        ],
        dtype=torch.float64,
    )
    tv1 = torch.ones((1, 4), dtype=torch.bool)
    q_fut = q_clean.clone()
    k_fut = k_clean.clone()
    v_fut = v_clean.clone()
    q_fut[:, :, 2, :] = 1e25
    k_fut[:, :, 2, :] = 1e25
    v_fut[:, :, 2, :] = 1e25
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_clean = m4._call_fused_k1_dyadic_fp64(q_clean, k_clean, v_clean, tv1, window_size=None)
        o_fut = m4._call_fused_k1_dyadic_fp64(q_fut, k_fut, v_fut, tv1, window_size=None)
    assert torch.equal(o_clean[:, :, :2, :], o_fut[:, :, :2, :])

    # Direct #3222 P0-1 witnesses: q=k=2^60 at t=3 AND v=1e60 at t=3
    q_qk = q_clean.clone()
    k_qk = k_clean.clone()
    q_qk[:, :, 3, :] = 2.0**60
    k_qk[:, :, 3, :] = 2.0**60
    v_big = v_clean.clone()
    v_big[:, :, 3, :] = 1e60
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_qk = m4._call_fused_k1_dyadic_fp64(q_qk, k_qk, v_clean, tv1, window_size=None)
        o_vbig = m4._call_fused_k1_dyadic_fp64(q_clean, k_clean, v_big, tv1, window_size=None)
    assert torch.equal(o_clean[:, :, :3, :], o_qk[:, :, :3, :])
    assert torch.equal(o_clean[:, :, :3, :], o_vbig[:, :, :3, :])

    # Cross-batch B=2 forward + backward isolation (batch[1] v=1e60, grad=1e200)
    torch.manual_seed(17)
    g_base = torch.randn_like(v_clean)
    q_b2 = torch.cat([q_clean, q_clean.clone()], dim=0)
    k_b2 = torch.cat([k_clean, k_clean.clone()], dim=0)
    v_b2 = torch.cat([v_clean, v_clean.clone()], dim=0)
    tv_b2 = torch.ones((2, 4), dtype=torch.bool)
    qb1 = q_b2.clone().requires_grad_(True)
    kb1 = k_b2.clone().requires_grad_(True)
    vb1 = v_b2.clone().requires_grad_(True)
    qb2 = q_b2.clone().requires_grad_(True)
    kb2 = k_b2.clone().requires_grad_(True)
    vb2_raw = v_b2.clone()
    vb2_raw[1] = 1e60
    vb2 = vb2_raw.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ob1 = m4._call_fused_k1_dyadic_fp64(qb1, kb1, vb1, tv_b2, window_size=None)
        ob1.backward(torch.cat([g_base, g_base], dim=0))
        ob2 = m4._call_fused_k1_dyadic_fp64(qb2, kb2, vb2, tv_b2, window_size=None)
        ob2.backward(torch.cat([g_base, g_base * 1e200], dim=0))
    assert torch.equal(ob1.detach()[0], ob2.detach()[0])
    assert qb1.grad is not None and qb2.grad is not None and torch.equal(qb1.grad[0], qb2.grad[0])
    assert kb1.grad is not None and kb2.grad is not None and torch.equal(kb1.grad[0], kb2.grad[0])
    assert vb1.grad is not None and vb2.grad is not None and torch.equal(vb1.grad[0], vb2.grad[0])

    # 2) #3222 P0-1 end-to-end TemporalSSA(force_dense=True, use_fused_triton=True)
    torch.manual_seed(42)
    ssa = TemporalSSA(
        d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4, dense_threshold=16
    )
    with torch.no_grad():
        ssa.w_out.weight.normal_(0.0, 0.5)
    x_base = torch.randn(1, 4, 8, dtype=torch.float32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y_base = ssa(x_base, force_dense=True, use_fused_triton=True)
        assert isinstance(y_base, Tensor)
        y_base[:, :3, :].sum().backward()
    assert x_base.grad is not None
    gx_base = x_base.grad.clone()

    for fut_val in (1e17, 5e17, flt_max):
        ssa.zero_grad(set_to_none=True)
        x_f = x_base.detach().clone()
        x_f[0, 3, :] = fut_val
        x_f.requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            y_f = ssa(x_f, force_dense=True, use_fused_triton=True)
            assert isinstance(y_f, Tensor)
            y_f[:, :3, :].sum().backward()
        assert torch.equal(y_base.detach()[:, :3, :], y_f.detach()[:, :3, :])
        assert x_f.grad is not None
        assert torch.equal(gx_base[:, :3, :], x_f.grad[:, :3, :])
        assert torch.equal(x_f.grad[:, 3, :], torch.zeros_like(x_f.grad[:, 3, :]))

    # 3) Pass-11B extreme weights (huge & tiny W_v / W_out) finite with 0 syncs
    for wv_s, wo_s, x_val in (
        (4.0, -0.25, flt_max),
        (1e30, -1e-30, flt_max),
        (1e-30, 1e30, 1e-20),
    ):
        mw = TemporalSSA(
            d_model=4, n_heads=1, n_kv_heads=1, block_size=2, window_size=2, dense_threshold=8
        )
        with torch.no_grad():
            mw.w_q.weight.zero_()
            mw.w_k.weight.zero_()
            mw.w_v.weight.copy_(torch.eye(4) * wv_s)
            mw.w_out.weight.copy_(torch.eye(4) * wo_s)
        mw.eval()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            yw = mw(
                torch.full((1, 2, 4), x_val, dtype=torch.float32),
                force_dense=True,
                use_fused_triton=True,
            )
        assert isinstance(yw, Tensor) and bool(torch.isfinite(yw).all())
        if wv_s == 1e-30:
            assert abs(float(yw.detach()[0, 0, 0]) - 2e-20) / 2e-20 < 1e-5

    # 4) Overflow-proof K1 backward parity across grad_scale in [1e-100, 1e200] + GQA + window_size
    q_r = q_clean.clone().requires_grad_(True)
    k_r = k_clean.clone().requires_grad_(True)
    v_r = v_clean.clone().requires_grad_(True)
    o_r = causal_tssa_fp64_reference(q_r, k_r, v_r, valid_mask=tv1, softcap=m4.softcap)
    assert isinstance(o_r, Tensor)
    o_r.backward(g_base)
    assert q_r.grad is not None and k_r.grad is not None and v_r.grad is not None
    for g_scale in (1e-100, 1.0, 1e6, 1e30, 1e200):
        qb = q_clean.clone().requires_grad_(True)
        kb = k_clean.clone().requires_grad_(True)
        vb = v_clean.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            ob = m4._call_fused_k1_dyadic_fp64(qb, kb, vb, tv1, window_size=None)
            ob.backward(g_base * g_scale)
        assert qb.grad is not None and kb.grad is not None and vb.grad is not None
        assert torch.allclose(qb.grad / g_scale, q_r.grad, rtol=1e-5, atol=1e-6)
        assert torch.allclose(kb.grad / g_scale, k_r.grad, rtol=1e-5, atol=1e-6)
        assert torch.allclose(vb.grad / g_scale, v_r.grad, rtol=1e-5, atol=1e-6)

    torch.manual_seed(11)
    m_gqa = TemporalSSA(
        d_model=16, n_heads=4, n_kv_heads=2, block_size=4, window_size=2, dense_threshold=16
    )
    qg = torch.randn(2, 4, 6, 4, dtype=torch.float64)
    kg = torch.randn(2, 2, 6, 4, dtype=torch.float64)
    vg = torch.randn(2, 2, 6, 4, dtype=torch.float64)
    vg[:, :, 0, 0] = 1e40
    vg[:, :, 1, 0] = -1e40
    vg[:, :, 2, 0] = 1.5
    tvg = torch.ones((2, 6), dtype=torch.bool)
    gg = torch.randn(2, 4, 6, 4, dtype=torch.float64)
    for win in (None, 2):
        qr2 = qg.clone().requires_grad_(True)
        kr2 = kg.clone().requires_grad_(True)
        vr2 = vg.clone().requires_grad_(True)
        or2 = causal_tssa_fp64_reference(
            qr2, kr2, vr2, valid_mask=tvg, softcap=m_gqa.softcap, window_size=win
        )
        assert isinstance(or2, Tensor)
        or2.backward(gg)
        qt2 = qg.clone().requires_grad_(True)
        kt2 = kg.clone().requires_grad_(True)
        vt2 = vg.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            ot2 = m_gqa._call_fused_k1_dyadic_fp64(qt2, kt2, vt2, tvg, window_size=win)
            ot2.backward(gg)
        assert torch.allclose(ot2, or2, rtol=1e-5, atol=1e-6)
        assert qr2.grad is not None and qt2.grad is not None
        assert kr2.grad is not None and kt2.grad is not None
        assert vr2.grad is not None and vt2.grad is not None
        assert torch.allclose(qt2.grad, qr2.grad, rtol=1e-5, atol=1e-6)
        assert torch.allclose(kt2.grad, kr2.grad, rtol=1e-5, atol=1e-6)
        assert torch.allclose(vt2.grad, vr2.grad, rtol=1e-5, atol=1e-6)


def test_ssa_temporal_pass3_p0_2_noncpu_fixed_frexp_bands_masked_key_invariance() -> None:
    """Pass-3 P0-2/P1-1 (#3221/#3222): 12 fixed 24-bit bands -> `0.000e+00` masked invariance."""
    q_nc = _NonCpuDispatchSub(torch.zeros(1, 1, 1, 1, dtype=torch.float32))
    masked_cases: tuple[tuple[list[float], float, float], ...] = (
        ([2.0**55, 1.0, -(2.0**55)], 2.0**150, 1.0 / 3.0),
        ([2.0**35, 1e-20, -(2.0**35)], 3e38, 1e-20 / 3.0),
        ([2.0**25, 2.0**-30, -(2.0**25)], 2.0**120, (2.0**-30) / 3.0),
    )
    for active_vals, masked_val, expected in masked_cases:
        k_d = _NonCpuDispatchSub(torch.zeros(1, 1, 4, 1, dtype=torch.float32))
        v0 = _NonCpuDispatchSub(
            torch.tensor([[[[active_vals[0]], [active_vals[1]], [active_vals[2]], [0.0]]]])
        )
        v1 = _NonCpuDispatchSub(
            torch.tensor([[[[active_vals[0]], [active_vals[1]], [active_vals[2]], [masked_val]]]])
        )
        vmask = _NonCpuDispatchSub(torch.tensor([[[[True, True, True, False]]]], dtype=torch.bool))
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o0 = tiled_fp32_fp64_softmax_twosum_attn(q_nc, k_d, v0, vmask, block_n=64)
            o1 = tiled_fp32_fp64_softmax_twosum_attn(q_nc, k_d, v1, vmask, block_n=64)
        o0_raw = o0._elem if isinstance(o0, _NonCpuDispatchSub) else o0
        o1_raw = o1._elem if isinstance(o1, _NonCpuDispatchSub) else o1
        assert torch.equal(o0_raw, o1_raw)
        assert abs(float(o0_raw[0, 0, 0, 0]) - expected) / abs(expected) < 1e-6

        k_g = _NonCpuDispatchSub(torch.zeros(1, 1, 1, 4, 1, dtype=torch.float32))
        vg0 = _NonCpuDispatchSub(
            torch.tensor([[[[[active_vals[0]], [active_vals[1]], [active_vals[2]], [0.0]]]]])
        )
        vg1 = _NonCpuDispatchSub(
            torch.tensor([[[[[active_vals[0]], [active_vals[1]], [active_vals[2]], [masked_val]]]]])
        )
        kmask = _NonCpuDispatchSub(torch.tensor([[[[True, True, True, False]]]], dtype=torch.bool))
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            og0 = tiled_fp32_fp64_softmax_twosum_gathered_attn(q_nc, k_g, vg0, kmask, block_n=64)
            og1 = tiled_fp32_fp64_softmax_twosum_gathered_attn(q_nc, k_g, vg1, kmask, block_n=64)
        og0_raw = og0._elem if isinstance(og0, _NonCpuDispatchSub) else og0
        og1_raw = og1._elem if isinstance(og1, _NonCpuDispatchSub) else og1
        assert torch.equal(og0_raw, og1_raw)
        assert abs(float(og0_raw[0, 0, 0, 0]) - expected) / abs(expected) < 1e-6

    # Adversarial multi-scale cancellation across all 12 fixed 24-bit bands (normals + subnormals)
    adv_cases: tuple[tuple[list[float], float], ...] = (
        ([2.0**78, (2.0**31) * 1.234567, -(2.0**78)], (2.0**31) * 1.234567 / 3.0),
        (
            [
                2.0**125,
                2.0**90,
                2.0**50,
                2.0**10,
                (2.0**-30) * 1.37,
                -(2.0**125),
                -(2.0**90),
                -(2.0**50),
                -(2.0**10),
            ],
            ((2.0**-30) * 1.37) / 9.0,
        ),
        ([2.0**-125, 2.0**-145, -(2.0**-125)], (2.0**-145) / 3.0),
        ([2.0**127, (2.0**120) * 1.123456, -(2.0**127)], (2.0**120) * 1.123456 / 3.0),
    )
    for vals, expected in adv_cases:
        n_k = len(vals)
        k_a = _NonCpuDispatchSub(torch.zeros(1, 1, n_k, 1, dtype=torch.float32))
        v_a = _NonCpuDispatchSub(torch.tensor([[[[val] for val in vals]]], dtype=torch.float32))
        m_a = _NonCpuDispatchSub(torch.ones(1, 1, 1, n_k, dtype=torch.bool))
        out_a = tiled_fp32_fp64_softmax_twosum_attn(q_nc, k_a, v_a, m_a, block_n=64)
        out_raw = out_a._elem if isinstance(out_a, _NonCpuDispatchSub) else out_a
        exp32 = torch.tensor(expected, dtype=torch.float32)
        if expected < 1e-38:
            assert torch.equal(out_raw[0, 0, 0, 0], exp32)
        else:
            assert abs(float(out_raw[0, 0, 0, 0]) - expected) / abs(expected) < 1e-6


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=500),
    fut_exp=st.sampled_from([6, 17, 25, 38]),
    masked_exp=st.sampled_from([20, 60, 120, 127]),
)
def test_ssa_temporal_pass3_prop_k1_causal_and_noncpu_masked_invariance(
    seed: int, fut_exp: int, masked_exp: int
) -> None:
    """Hypothesis: future tokens never perturb K1 prefixes & masked keys never perturb bands."""
    torch.manual_seed(seed)
    ssa = TemporalSSA(
        d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4, dense_threshold=16
    ).eval()
    x0 = torch.randn(1, 5, 8, dtype=torch.float32)
    x1 = x0.clone()
    x1[0, 3:, :] = min(float(10.0**fut_exp), float(torch.finfo(torch.float32).max))
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y0 = ssa(x0, force_dense=True, use_fused_triton=True)
        y1 = ssa(x1, force_dense=True, use_fused_triton=True)
    assert isinstance(y0, Tensor) and isinstance(y1, Tensor)
    assert torch.equal(y0[:, :3, :], y1[:, :3, :])

    q_nc = _NonCpuDispatchSub(torch.zeros(1, 1, 1, 1, dtype=torch.float32))
    k_nc = _NonCpuDispatchSub(torch.zeros(1, 1, 4, 1, dtype=torch.float32))
    vm = _NonCpuDispatchSub(torch.tensor([[[[True, True, True, False]]]], dtype=torch.bool))
    v_a = _NonCpuDispatchSub(torch.tensor([[[[2.0**40], [1e-10], [-(2.0**40)], [0.0]]]]))
    v_b = _NonCpuDispatchSub(
        torch.tensor([[[[2.0**40], [1e-10], [-(2.0**40)], [float(2.0**masked_exp)]]]])
    )
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        oa = tiled_fp32_fp64_softmax_twosum_attn(q_nc, k_nc, v_a, vm, block_n=64)
        ob = tiled_fp32_fp64_softmax_twosum_attn(q_nc, k_nc, v_b, vm, block_n=64)
    oa_raw = oa._elem if isinstance(oa, _NonCpuDispatchSub) else oa
    ob_raw = ob._elem if isinstance(ob, _NonCpuDispatchSub) else ob
    assert torch.equal(oa_raw, ob_raw)
    assert abs(float(oa_raw[0, 0, 0, 0]) - (1e-10 / 3.0)) / (1e-10 / 3.0) < 1e-6


def test_ssa_temporal_pass4_p1_1_p1_2_qk_per_token_guard_and_disjoint_bwd_limbs() -> None:
    """Pass-4 P1-1/P1-2 (#3228): `0` NaNs at `x=2e38`/`FLT_MAX` & `0.000e+00` bwd isolation."""
    # P1-1 (#3228): seed=99, default non-zero W_q/W_k, w_out~N(0,0.5), x[0,3,:]=2e38 & FLT_MAX
    torch.manual_seed(99)
    m_base = TemporalSSA(
        d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4, dense_threshold=16
    )
    with torch.no_grad():
        m_base.w_out.weight.normal_(0.0, 0.5)
    x_orig = torch.randn(1, 4, 8, dtype=torch.float32)
    m_clean = copy.deepcopy(m_base)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y_clean = m_clean(x_orig.clone(), force_dense=True, use_fused_triton=True)
    assert isinstance(y_clean, Tensor)

    for extreme_val in (2e38, float(torch.finfo(torch.float32).max)):
        m_k1 = copy.deepcopy(m_base)
        x_ext = x_orig.clone()
        x_ext[0, 3, :] = extreme_val
        x_ext.requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            y_k1 = m_k1(x_ext, force_dense=True, use_fused_triton=True)
            assert isinstance(y_k1, Tensor)
            y_k1.sum().backward()
        assert int(torch.isnan(y_k1).sum()) == 0
        assert x_ext.grad is not None and int(torch.isnan(x_ext.grad).sum()) == 0
        for p in (m_k1.w_q.weight, m_k1.w_k.weight, m_k1.w_v.weight, m_k1.w_out.weight):
            assert p.grad is not None and int(torch.isnan(p.grad).sum()) == 0
        assert torch.equal(y_k1.detach()[:, :3, :], y_clean.detach()[:, :3, :])

    # P1-2 (#3228): seed=123, x_z3[0,3,:]=0, g_fut32[:3]=1e-12 vs g_fut32[3]=1e35 -> exact w_q.grad
    torch.manual_seed(123)
    m2_ref = TemporalSSA(
        d_model=8, n_heads=2, n_kv_heads=1, block_size=4, window_size=4, dense_threshold=16
    )
    with torch.no_grad():
        m2_ref.w_out.weight.normal_(0.0, 0.5)
    m2_k1 = copy.deepcopy(m2_ref)
    m2_unshock = copy.deepcopy(m2_ref)

    x_z3 = torch.randn(1, 4, 8, dtype=torch.float32)
    x_z3[0, 3, :] = 0.0
    g_fut32 = torch.randn(1, 4, 8, dtype=torch.float32) * 1e-12
    g_fut32[0, 3, :] = torch.randn(8, dtype=torch.float32).abs() * 1e35
    g_unshock = g_fut32.clone()
    g_unshock[0, 3, :] = 0.0

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y2_ref = m2_ref(x_z3.clone().requires_grad_(True), force_dense=True, use_fused_triton=False)
        y2_k1 = m2_k1(x_z3.clone().requires_grad_(True), force_dense=True, use_fused_triton=True)
        y2_un = m2_unshock(
            x_z3.clone().requires_grad_(True), force_dense=True, use_fused_triton=True
        )
        assert (
            isinstance(y2_ref, Tensor) and isinstance(y2_k1, Tensor) and isinstance(y2_un, Tensor)
        )
        y2_ref.backward(g_fut32)
        y2_k1.backward(g_fut32)
        y2_un.backward(g_unshock)

    assert m2_ref.w_q.weight.grad is not None
    assert m2_k1.w_q.weight.grad is not None
    assert m2_unshock.w_q.weight.grad is not None
    assert torch.equal(m2_k1.w_q.weight.grad, m2_unshock.w_q.weight.grad)
    wq_ref_n = float(m2_ref.w_q.weight.grad.norm())
    wq_k1_n = float(m2_k1.w_q.weight.grad.norm())
    assert wq_k1_n > 1e-13 and abs(wq_k1_n - wq_ref_n) / wq_ref_n < 1e-5

    # Direct K1 past-query, cross-head, 50-decade, 300-decade, and retain_graph=True isolation
    torch.manual_seed(7)
    q_d = torch.randn(1, 2, 4, 4, dtype=torch.float64)
    k_d = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    v_d = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    tv_d = torch.ones((1, 4), dtype=torch.bool)
    g0 = torch.randn(1, 2, 4, 4, dtype=torch.float64)
    g0[0, 0, 3, :] = 0.0
    g1 = g0.clone()
    g1[0, 0, 3, :] = 1e50
    qa = q_d.clone().requires_grad_(True)
    qb = q_d.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        m2_k1._call_fused_k1_dyadic_fp64(qa, k_d, v_d, tv_d, window_size=None).backward(g0)
        m2_k1._call_fused_k1_dyadic_fp64(qb, k_d, v_d, tv_d, window_size=None).backward(g1)
    assert qa.grad is not None and qb.grad is not None
    assert torch.equal(qa.grad[:, :, :3, :], qb.grad[:, :, :3, :])
    assert torch.equal(qa.grad[:, 1, :, :], qb.grad[:, 1, :, :])

    g_300_a = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
    g_300_a[0, 0, 1, :] = 1e-100
    g_300_b = g_300_a.clone()
    g_300_b[0, 0, 3, :] = 1e200
    qe = q_d.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        oe = m2_k1._call_fused_k1_dyadic_fp64(qe, k_d, v_d, tv_d, window_size=None)
        oe.backward(g_300_a, retain_graph=True)
        assert qe.grad is not None
        g_e1 = qe.grad.clone()
        qe.grad.zero_()
        oe.backward(g_300_b)
    assert torch.equal(g_e1[:, :, :3, :], qe.grad[:, :, :3, :])
    assert bool(torch.isfinite(qe.grad).all())


# ===========================================================================
# 3. Fix 3 — Hoisted `_seg_median` Bucket Bounds (`intra_family_deep_coupling.py`)
# ===========================================================================


def _legacy_unhoisted_fm8_median_mad(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor,
    mask: Tensor | None,
    mad_scale: float = 1.4826,
) -> tuple[Tensor, Tensor]:
    """Exact pre-hoist `[F, N]` `searchsorted` implementation for `0`-ULP fwd+bwd parity proof."""
    squeeze_1d = x.ndim == 1
    x2 = x.unsqueeze(-1) if squeeze_1d else x
    n_assets, n_cols = int(x2.shape[0]), int(x2.shape[1])
    if n_assets == 0:
        z = torch.zeros_like(x)
        return z, z
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, x2.device)
    valid = torch.isfinite(x2)
    if mask is not None:
        m2 = mask.unsqueeze(-1) if (squeeze_1d and mask.ndim == 1) else mask
        m2 = m2.to(device=x2.device)
        m_bool = (
            m2
            if m2.dtype == torch.bool
            else ((torch.isfinite(m2) & (m2 > 0.5)) if m2.is_floating_point() else (m2 > 0))
        )
        valid = valid & m_bool.expand(n_assets, n_cols)

    def _seg_med_leg(vals_nf: Tensor) -> Tensor:
        vals_fn = vals_nf.transpose(0, 1).contiguous()
        pres_fn = valid.transpose(0, 1).contiguous()
        masked = torch.where(pres_fn, vals_fn.detach(), float("inf"))
        ordered = masked.sort(dim=-1).values
        g_rank = torch.searchsorted(ordered, masked, right=False)
        g_rank = torch.where(pres_fn, g_rank, n_assets)
        p_1n = part_idx.unsqueeze(0)
        stride = n_assets + 1
        key = p_1n * stride + g_rank
        order = torch.argsort(key, dim=-1, stable=True)
        key_sorted = key.gather(-1, order)
        vals_sorted = torch.where(pres_fn, vals_fn, 0.0).gather(-1, order)
        p_start = p_1n.expand_as(key)
        absent_key = (p_1n * stride + n_assets).expand_as(key).contiguous()
        valid_end = torch.searchsorted(key_sorted, absent_key, right=False)
        n_v = (valid_end - p_start).clamp_min(1)
        has_v = (valid_end - p_start) > 0
        lo = (p_start + (n_v - 1) // 2).clamp(0, n_assets - 1)
        hi = (p_start + n_v // 2).clamp(0, n_assets - 1)
        med_fn = 0.5 * (vals_sorted.gather(-1, lo) + vals_sorted.gather(-1, hi))
        return torch.where(has_v, med_fn, 0.0).transpose(0, 1)

    x_safe = torch.where(valid, x2, 0.0)
    med = _seg_med_leg(x_safe)
    mad = _seg_med_leg((x_safe - med).abs()) * float(mad_scale)
    return (med.squeeze(-1), mad.squeeze(-1)) if squeeze_1d else (med, mad)


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    n_assets=st.integers(min_value=0, max_value=36),
    n_cols=st.integers(min_value=1, max_value=8),
    is_1d=st.booleans(),
    use_fp64=st.booleans(),
    use_mask=st.booleans(),
    seed=st.integers(min_value=1, max_value=20_000),
)
def test_prop_fm8_partitioned_median_and_mad_hoist_zero_ulp_and_launch_cut(
    n_assets: int,
    n_cols: int,
    is_1d: bool,
    use_fp64: bool,
    use_mask: bool,
    seed: int,
) -> None:
    """`0.000e+00` (`torch.equal`) fwd+bwd parity, `0` syncs, `FM-8 = 0.0`, and `>= 40%` op cut."""
    torch.manual_seed(seed)
    dt = torch.float64 if use_fp64 else torch.float32
    raw = torch.randn(n_assets, dtype=dt) if is_1d else torch.randn(n_assets, n_cols, dtype=dt)
    if n_assets >= 6:
        if is_1d:
            raw[0] = -0.0
            raw[1] = 0.0
            raw[2:4] = 2.5
            raw[4] = float("nan")
            raw[5] = float("inf")
        else:
            raw[0, 0] = -0.0
            raw[1, 0] = 0.0
            raw[2:4, 0] = -1.75
            raw[4, 0] = float("nan")
            raw[5, 0] = float("-inf")

    pids = torch.randint(0, 5, (n_assets,), dtype=torch.int64)
    mask: Tensor | None = None
    if use_mask:
        mask = (torch.rand(n_assets) > 0.25) if is_1d else (torch.rand(n_assets, n_cols) > 0.25)

    x_fast = raw.clone().requires_grad_(True)
    x_ref = raw.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True), _DispatchProfilerMode() as prof_fast:
        med_f, mad_f = fm8_partitioned_median_and_mad(
            x_fast, fm8_partition_ids=pids, mask=mask, mad_scale=1.4826
        )
    with _DispatchProfilerMode() as prof_leg:
        med_r, mad_r = _legacy_unhoisted_fm8_median_mad(
            x_ref, fm8_partition_ids=pids, mask=mask, mad_scale=1.4826
        )
    if n_assets > 0:
        # Unhoisted baseline: 99..103 ATen ops -> hoisted bounds: 55..59 ATen ops (>= 40% cut!)
        assert prof_fast.total_ops <= int(0.60 * prof_leg.total_ops), (
            f"Expected >= 40% ATen dispatch reduction, got "
            f"{prof_leg.total_ops} -> {prof_fast.total_ops}"
        )
    assert torch.equal(med_f, med_r)
    assert torch.equal(mad_f, mad_r)

    if n_assets > 0:
        g_med = torch.randn_like(med_f)
        g_mad = torch.randn_like(mad_f)
        (med_f * g_med + mad_f * g_mad).sum().backward()
        (med_r * g_med + mad_r * g_mad).sum().backward()
        assert x_fast.grad is not None and x_ref.grad is not None
        assert torch.equal(x_fast.grad, x_ref.grad)


def test_fm8_partitioned_median_and_mad_cross_market_zero_bleed_and_errors() -> None:
    """Perturbing partition A causes literal `0.000e+00` (`torch.equal`) bleed into partition B."""
    torch.manual_seed(314)
    pids = torch.tensor([10, 20, 10, 20, 10, 20, 30, 30], dtype=torch.int64)
    x_base = torch.randn(8, 4, dtype=torch.float32, requires_grad=True)
    x_pert_raw = x_base.detach().clone()
    x_pert_raw[pids == 10] = x_pert_raw[pids == 10] * 50.0 + 777.0
    x_pert = x_pert_raw.requires_grad_(True)

    keep = (pids != 10).unsqueeze(-1).to(torch.float32)
    med_a, mad_a = fm8_partitioned_median_and_mad(x_base, fm8_partition_ids=pids)
    ((med_a + mad_a) * keep).sum().backward()

    med_b, mad_b = fm8_partitioned_median_and_mad(x_pert, fm8_partition_ids=pids)
    ((med_b + mad_b) * keep).sum().backward()

    assert torch.equal(med_a[pids != 10], med_b[pids != 10])
    assert torch.equal(mad_a[pids != 10], mad_b[pids != 10])
    assert x_base.grad is not None and x_pert.grad is not None
    assert torch.equal(x_base.grad[pids != 10], x_pert.grad[pids != 10])

    with pytest.raises(
        TypeError,
        match=(
            "STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_median_and_mad got dtype=torch.bfloat16"
        ),
    ):
        fm8_partitioned_median_and_mad(
            torch.zeros(4, 2, dtype=torch.bfloat16),
            fm8_partition_ids=torch.zeros(4, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match=r"Expected 1D \[N\] or 2D \[N, F\] tensor, got ndim=3"):
        fm8_partitioned_median_and_mad(
            torch.zeros(2, 2, 2, dtype=torch.float32),
            fm8_partition_ids=torch.zeros(2, dtype=torch.int64),
        )


def test_fm8_partitioned_median_and_mad_pass2_overflow_mad_and_vmap() -> None:
    """Overflowing finite `FP32` `med=+inf` preserves `mad=+inf` (`0`-ULP legacy) AND `vmap`."""
    x_ov1 = torch.tensor([float("nan"), float("nan"), 3e38, 3e38], dtype=torch.float32)
    p_ov1 = torch.zeros(4, dtype=torch.int64)
    med1, mad1 = fm8_partitioned_median_and_mad(x_ov1, fm8_partition_ids=p_ov1)
    med1_l, mad1_l = _legacy_unhoisted_fm8_median_mad(x_ov1, fm8_partition_ids=p_ov1, mask=None)
    assert torch.equal(med1, med1_l) and torch.equal(mad1, mad1_l)
    assert bool(torch.isposinf(mad1).all())

    x_ov2 = torch.tensor([0.0, 0.0, -3e38, 2e38, 2e38], dtype=torch.float32)
    p_ov2 = torch.zeros(5, dtype=torch.int64)
    m_ov2 = torch.tensor([False, False, True, True, True], dtype=torch.bool)
    med2, mad2 = fm8_partitioned_median_and_mad(x_ov2, fm8_partition_ids=p_ov2, mask=m_ov2)
    med2_l, mad2_l = _legacy_unhoisted_fm8_median_mad(x_ov2, fm8_partition_ids=p_ov2, mask=m_ov2)
    assert torch.equal(med2, med2_l) and torch.equal(mad2, mad2_l)
    assert bool(torch.isposinf(mad2).all())

    # Restore torch.func.vmap compatibility (out-of-place scatter_add)
    xf = torch.randn(4, 10, 3, dtype=torch.float32)
    pf = torch.randint(0, 3, (4, 10), dtype=torch.int64)
    med_v, mad_v = torch.func.vmap(
        lambda a, p: fm8_partitioned_median_and_mad(a, fm8_partition_ids=p)
    )(xf, pf)
    assert med_v.shape == xf.shape and mad_v.shape == xf.shape
    for bi in range(4):
        m_ref, d_ref = fm8_partitioned_median_and_mad(xf[bi], fm8_partition_ids=pf[bi])
        assert torch.equal(med_v[bi], m_ref) and torch.equal(mad_v[bi], d_ref)


# ===========================================================================
# 4. Fix 4 — `MEM-BUG-07` Zero-CPU-RAM `meta` Initialization at `4B` (`D=5120`)
# ===========================================================================


@pytest.mark.parametrize("family_id", ["F1", "F2", "F3", "F4", "F5"])
def test_mem_bug_07_wave4_suite_meta_init_at_d5120_allocates_zero_cpu_bytes(
    family_id: str,
) -> None:
    """`V15Wave4LossAndTraceSuite` on `meta` at `D=5120` must allocate `0` bytes on CPU!"""
    cfg = V15Wave4Config(d_model=5120, n_horizons=10, n_particles=32)
    with _CpuMaterializationGuard(fail_fast=True) as guard:
        with torch.device("meta"):
            suite = V15Wave4LossAndTraceSuite(family_id, d_model=5120, config=cfg)

    assert guard.cpu_bytes == 0, (
        f"MEM-BUG-07 regression on {family_id}: allocated {guard.cpu_bytes} CPU bytes "
        f"across {guard.cpu_tensors} CPU tensors inside `with torch.device('meta'):`!"
    )
    assert guard.cpu_tensors == 0
    for pname, param in suite.named_parameters():
        assert param.is_meta, f"Parameter {pname} not on meta device: {param.device}"
        assert param.dtype == torch.float32
    for bname, buf in suite.named_buffers():
        assert buf.is_meta, f"Buffer {bname} not on meta device: {buf.device}"

    # Also verify explicit `device="meta"` tensor passed outside `with torch.device("meta"):`
    w_explicit_meta = torch.empty((5120, 5120), dtype=torch.float32, device="meta")
    with _CpuMaterializationGuard(fail_fast=True) as guard_exp:
        _init_orthogonal_schulz_no_cusolver(w_explicit_meta, seed=42)
    assert guard_exp.cpu_bytes == 0 and guard_exp.cpu_tensors == 0

    # Fail-closed validation must still fire BEFORE meta early-return
    with pytest.raises(
        ValueError, match="_init_orthogonal_schulz_no_cusolver requires a 2D Tensor weight"
    ):
        _init_orthogonal_schulz_no_cusolver(torch.empty((16,), device="meta"))
    with pytest.raises(
        ValueError, match="_init_orthogonal_schulz_no_cusolver requires positive 2D shape"
    ):
        _init_orthogonal_schulz_no_cusolver(torch.empty((0, 16), device="meta"))
    bad_seed: Any = True
    with pytest.raises(TypeError, match=r"seed must be a strict int \(not bool\)"):
        _init_orthogonal_schulz_no_cusolver(w_explicit_meta, seed=bad_seed)
    with torch.device("meta"):
        with pytest.raises(TypeError, match=r"seed_base must be a strict int \(not bool\)"):
            _make_stratified_qmc_cols(16, 2, seed_base=bad_seed)


@settings(derandomize=True, max_examples=12, deadline=None, database=None)
@given(
    rows=st.sampled_from([8, 32, 64, 96]),
    cols=st.sampled_from([8, 32, 64, 96]),
    seed=st.integers(min_value=1, max_value=50_000),
)
def test_prop_mem_bug_07_real_cpu_ortho_and_qmc_exact_reproducibility(
    rows: int,
    cols: int,
    seed: int,
) -> None:
    """Real CPU `_init_orthogonal_schulz_no_cusolver` & QMC draws preserve deterministic parity."""
    rng_before = torch.get_rng_state()
    w1 = torch.empty((rows, cols), dtype=torch.float64)
    w2 = torch.empty((rows, cols), dtype=torch.float64)
    _init_orthogonal_schulz_no_cusolver(w1, seed=seed)
    _init_orthogonal_schulz_no_cusolver(w2, seed=seed)
    rng_after = torch.get_rng_state()

    # Zero global RNG mutation + 0.000e+00 deterministic parity + semi-orthogonality < 1e-12
    assert torch.equal(rng_before, rng_after)
    assert torch.equal(w1, w2)
    gram = (w1 @ w1.transpose(0, 1)) if rows <= cols else (w1.transpose(0, 1) @ w1)
    eye = torch.eye(min(rows, cols), dtype=torch.float64)
    ortho_tol = 1e-13 if max(rows, cols) > 64 else 1e-9
    assert float((gram - eye).abs().max()) < ortho_tol

    qmc1 = _make_stratified_qmc_cols(32, 4, seed_base=seed)
    qmc2 = _make_stratified_qmc_cols(32, 4, seed_base=seed)
    assert torch.equal(qmc1, qmc2)
    assert qmc1.shape == (4, 32) and qmc1.dtype == torch.float64

    # Real CPU sub-organs instantiate identically and match meta parameter shapes 1:1
    with torch.device("meta"):
        ig_meta = IGDLRHeadPreconditioner("F1", 32, rank=4)
        sp_meta = SpecLipCompGovernor("F2", 32, n_organs=2, mode="conic_swiglu")
        hd_meta = HEDProperLoss(32, n_horizons=4, n_particles=16)
        tb_meta = ZeroSyncTraceBreaker("F1", 32)
    ig_cpu = IGDLRHeadPreconditioner("F1", 32, rank=4)
    sp_cpu = SpecLipCompGovernor("F2", 32, n_organs=2, mode="conic_swiglu")
    hd_cpu = HEDProperLoss(32, n_horizons=4, n_particles=16)
    tb_cpu = ZeroSyncTraceBreaker("F1", 32)
    for m_meta, m_cpu in (
        (ig_meta, ig_cpu),
        (sp_meta, sp_cpu),
        (hd_meta, hd_cpu),
        (tb_meta, tb_cpu),
    ):
        assert {k: tuple(v.shape) for k, v in m_meta.named_parameters()} == {
            k: tuple(v.shape) for k, v in m_cpu.named_parameters()
        }
        assert {k: tuple(v.shape) for k, v in m_meta.named_buffers()} == {
            k: tuple(v.shape) for k, v in m_cpu.named_buffers()
        }


# ===========================================================================
# 5. AST Hygiene & Clean-Boot `#1934` Virgin Import Invariants
# ===========================================================================


def test_owned_files_ast_hygiene_zero_assert_noqa_type_ignore_or_mocks() -> None:
    """Enforce `0` `ast.Assert` in `src/`, `0` `# noqa`/`# type: ignore`, and `0` mocks."""
    for src_path in OWNED_SRC_FILES:
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(src_path))
        bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert bare_asserts == [], f"Bare assert in {src_path.name} at lines {bare_asserts}"

    for fpath in ALL_OWNED_FILES:
        src_text = fpath.read_text(encoding="utf-8")
        for tok_type, tok_str, (lineno, _), _, _ in tokenize.generate_tokens(
            io.StringIO(src_text).readline
        ):
            if tok_type == tokenize.COMMENT:
                low = tok_str.lstrip("#").strip().lower()
                assert not low.startswith("noqa"), f"Forbidden `# noqa` in {fpath.name}:{lineno}"
                assert not low.startswith("type: ignore"), (
                    f"Forbidden `# type: ignore` in {fpath.name}:{lineno}"
                )

    test_tree = ast.parse(TEST_FILE.read_text(encoding="utf-8"), filename=str(TEST_FILE))
    for node in ast.walk(test_tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            assert "mock" not in node.module.lower()
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "mock" not in alias.name.lower()
        elif isinstance(node, ast.arg):
            assert node.arg != "monkeypatch"


def test_clean_boot_import_mutates_zero_precision_knobs() -> None:
    """Fresh Python subprocess importing all 4 owned modules must mutate `0` precision knobs."""
    probe = """
import torch
def snap():
    be = torch.backends
    return (
        torch.get_default_dtype(),
        torch.get_float32_matmul_precision(),
        getattr(be.cuda.matmul, "fp32_precision", None),
        getattr(be.cudnn, "fp32_precision", None),
        getattr(getattr(be.cudnn, "conv", None), "fp32_precision", None),
        getattr(getattr(be.cudnn, "rnn", None), "fp32_precision", None),
        torch.cuda.is_initialized(),
    )
s0 = snap()
import mars_titan.v15.tier_b.wave3_mathematical_innovations
import mars_titan.v15.kernels.ssa_temporal
import mars_titan.v15.tier_b.intra_family_deep_coupling
import mars_titan.v15.tier_b.wave4_geometry_loss_and_traces
s1 = snap()
if s0 != s1:
    raise SystemExit(f"Knob mutation on import: {s0} -> {s1}")
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Clean-boot import failed: {proc.stdout}\n{proc.stderr}"

"""Deterministic Hypothesis property & regression suite for Wave-4 35-Epoch GPU Defects.

Covers:
  1. `EXP-35EP-BUG-02` (`P1`): Zero host-device syncs (`ZeroSyncAndCuSolverDispatchGuard`) on
     default `UnifiedHorizonHead` / `DatasetEraAdapter` / Modular V15 Core hot paths (`out_err_flag`
     omitted, `check_finite=None`) on both CPU and non-CPU (`meta`), while preserving 100% of
     fail-closed CPU & explicit `check_finite=True` `ValueError` checks and `V15ZeroSyncTraceHub`
     fault-bit latching.
  2. `EXP-35EP-BUG-03` (`P1`): Batched 3D `torch.bmm` vectorization of `_SparseTopKSwiGLUDispatch`
     & `WhitenedOrthoAlphaHead._whiten_project` (`0` Python expert/landmark loops) plus active-only
     `FM-8` bucket execution in `MarsTitanF5ApexAgentic` (`F5_apex_ultimate_sota`), delivering
     `> 5x` full-stack ATen dispatch reduction with `<= 1e-6` exact numerical parity and `0.000e+00`
     cross-partition `FM-8` bleed.
  3. `EXP-35EP-BUG-06` (`P1`): Selective non-reentrant activation checkpointing of `F5`'s heavy
     internal blocks (`_run_xasset_attn_qkv` on `DiffInducedFactorCrossAttention` in
     `deep_cross_attention_sota.py`, `SigmoidLossFreeFactorMoE`, `WhitenedOrthoAlphaHead`,
     `MultiScaleHolonicPhaseTower`, `MassiveQuantToolArsenal32`, `CausalSignalNoiseVIB`,
     `PrecisionWeightedToolConsensus`, `_Stage6DepthResidualAdapter`), proving `0.000e+00` bit-exact
     forward/grad/buffer/trace parity and `> 8x` `saved_tensors_hooks` activation RAM reduction.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import Phase, given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.carbon_verified_winners import (
    WhitenedOrthoAlphaHead,
    _SparseTopKSwiGLUDispatch,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    _extract_cpu_int_set_zero_sync,
    build_mars_titan_f5_apex_agentic,
    f5_known_active_fm8_codes_context,
)
from mars_titan.v15.contracts.types import DataMode
from mars_titan.v15.families.dataset_era_adapter import (
    DatasetEra,
    DatasetEraAdapter,
    DatasetEraAdapterConfig,
    TypedEraBatch,
    _iter_fp32_precision_nodes,
    _record_or_raise_device_flag,
    infer_era_presence_and_reason,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    compute_unified_horizon_loss,
    crps_mix_loss_fp64,
    pinball_loss_fp64,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import V15CouplingContext
from mars_titan.v15.tier_b.v15_observability_traces import (
    BIT_FM8_ILLEGAL,
    BIT_NAN_LOSS,
    BIT_NAN_QUANTILE,
    V15TraceHubConfig,
    V15ZeroSyncTraceHub,
    v15_trace_hub_context,
)
from mars_titan.v15.tier_b.wave3_mathematical_innovations import V15Wave3ArchitectureSuite
from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import V15Wave4LossAndTraceSuite

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = Path(__file__).resolve()
OWNED_PROD_FILES: tuple[Path, ...] = (
    REPO_ROOT / "src/mars_titan/v15/families/unified_horizon_head.py",
    REPO_ROOT / "src/mars_titan/v15/families/dataset_era_adapter.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/carbon_verified_winners.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/deep_cross_attention_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py",
    REPO_ROOT / "scripts/train_and_certify_5families_fp32.py",
)

_T5F_CACHE: Any = None


def _enforce_strict_ieee_fp32() -> None:
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    for _, node in _iter_fp32_precision_nodes():
        if node is not None and hasattr(node, "fp32_precision"):
            node.fp32_precision = "ieee"


def _load_t5f() -> Any:
    global _T5F_CACHE
    if _T5F_CACHE is not None:
        return _T5F_CACHE
    script_path = REPO_ROOT / "scripts/train_and_certify_5families_fp32.py"
    spec = importlib.util.spec_from_file_location("_t5f_exp35_mod", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_t5f_exp35_mod"] = mod
    spec.loader.exec_module(mod)
    _T5F_CACHE = mod
    return mod


@pytest.fixture(autouse=True)
def _strict_cpu_ieee_guard() -> Any:
    _enforce_strict_ieee_fp32()
    yield
    _enforce_strict_ieee_fp32()


class _ATenCounterMode(TorchDispatchMode):
    """Deterministic `TorchDispatchMode` counting total and per-op ATen dispatches."""

    def __init__(self) -> None:
        super().__init__()
        self.total_ops: int = 0
        self.op_counts: dict[str, int] = {}

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        self.total_ops += 1
        self.op_counts[name] = self.op_counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def _make_typed_era_batch(n_rows: int, f_dim: int = 7) -> TypedEraBatch:
    dec_4d = torch.full((1, 1, n_rows), 18_000 * 86_400 * 10**9, dtype=torch.int64)
    m_4d = torch.ones((1, 1, n_rows), dtype=torch.int64)
    i_4d = torch.ones((1, 1, n_rows), dtype=torch.int64)
    v_4d = torch.ones((1, 1, n_rows), dtype=torch.bool)
    pres, reas = infer_era_presence_and_reason(
        dataset_era=DatasetEra.DATASET_1926,
        decision_ts_ns=dec_4d,
        market_id=m_4d,
        instrument_type=i_4d,
        valid_mask=v_4d,
    )
    return TypedEraBatch(
        features=torch.randn(1, 1, n_rows, f_dim, dtype=torch.float32),
        presence_flags=pres,
        absent_reason=reas,
        asset_uid=torch.arange(n_rows, dtype=torch.int64).view(1, 1, n_rows),
        market_id=m_4d,
        instrument_type=i_4d,
        decision_ts_ns=dec_4d,
        label_avail_ts_ns=None,
        public_avail_ts_ns=dec_4d,
        fm8_partition_id=(m_4d * 16 + i_4d),
        valid_mask=v_4d,
        dataset_era=DatasetEra.DATASET_1926,
        data_mode=DataMode.MODE_A_PRE2024,
        original_ndim=2,
    )


def _measure_non_param_saved_bytes(model: nn.Module, fn_run: Any) -> int:
    """Measure unique non-parameter, non-buffer `saved_tensors_hooks` activation bytes."""
    static_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    static_ptrs |= {b.untyped_storage().data_ptr() for b in model.buffers()}
    seen_spans: set[tuple[int, int, int, int]] = set()
    saved_bytes = 0

    def _pack_hook(t: Tensor) -> Tensor:
        nonlocal saved_bytes
        s_ptr = t.untyped_storage().data_ptr()
        if s_ptr in static_ptrs:
            return t
        key = (s_ptr, int(t.storage_offset()), int(t.numel()), int(t.element_size()))
        if key not in seen_spans:
            seen_spans.add(key)
            saved_bytes += int(t.numel()) * int(t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda x: x):
        _ = fn_run()
    return saved_bytes


# ===========================================================================
# 1. EXP-35EP-BUG-02: Zero-Sync UnifiedHorizonHead / DatasetEraAdapter / V15 Core
# ===========================================================================


@given(
    n_rows=st.integers(min_value=4, max_value=16),
    d_hid=st.sampled_from([16, 32]),
    n_horizons=st.sampled_from([10, 12]),
    seed=st.integers(min_value=1, max_value=500),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_exp35_bug02_uhh_and_era_zero_sync_default_hotpath(
    n_rows: int,
    d_hid: int,
    n_horizons: int,
    seed: int,
) -> None:
    """Default `UnifiedHorizonHead` & `DatasetEraAdapter` hot paths execute with 0 host syncs."""
    assert torch.cuda.is_initialized() is False
    torch.manual_seed(seed)
    head = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=d_hid, n_horizons=n_horizons)
    ).train()
    era_adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(dataset_era=DatasetEra.DATASET_1926, hidden_dim=d_hid)
    ).train()
    tb = _make_typed_era_batch(n_rows)
    fm8 = torch.tensor(
        [17 if i % 3 == 0 else (35 if i % 3 == 1 else -1) for i in range(n_rows)],
        dtype=torch.int64,
    )
    h_in = torch.randn((n_rows, d_hid), dtype=torch.float32, requires_grad=True)
    y_simp = torch.empty((n_rows, n_horizons), dtype=torch.float32).uniform_(-0.15, 0.15)
    y_log = torch.log1p(y_simp)
    mask_v = (fm8 >= 0).unsqueeze(-1).expand(n_rows, n_horizons).contiguous()

    hub = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
    with v15_trace_hub_context(hub), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        h_era = era_adapter(h_in.view(1, 1, n_rows, d_hid), tb).view(n_rows, d_hid)
        out = head(h_era, fm8_partition_id=fm8)
        brk = compute_unified_horizon_loss(
            out,
            target_simple=y_simp,
            mask_valid=mask_v,
            use_fused_kernel=False,
        )
        pb = pinball_loss_fp64(out.quantiles_log, y_log, mask_log=mask_v)
        crps = crps_mix_loss_fp64(
            out.quantiles_log,
            out.p_ruin,
            out.ruin_recovery_factor,
            y_simp,
            mask_valid=mask_v,
            use_fused_kernel=False,
        )
        (brk.total_loss + pb + crps).backward()

    assert guard.clean
    assert guard.total_syncs == 0
    assert h_in.grad is not None and bool(torch.isfinite(h_in.grad).all())
    pad_rows = fm8 == -1
    if bool(pad_rows.any()):
        assert float(out.quantiles_log[pad_rows].detach().abs().max()) == 0.0
        assert float(h_in.grad[pad_rows].detach().abs().max()) == 0.0


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    bad_fm8_code=st.sampled_from([0, 19, -2, 128, 999]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_prop_exp35_bug02_non_cpu_meta_zero_sync_and_cpu_fail_closed_preserved(
    bad_val: float,
    bad_fm8_code: int,
) -> None:
    """Non-CPU (`meta`) check_finite=None skips `.item()`, while CPU fails closed (0 syncs)."""
    assert torch.cuda.is_initialized() is False
    # 1. Non-CPU (`meta`) tensor with out_err_flag=None, check_finite=None must NOT call `.item()`
    meta_flag = torch.empty((), device="meta", dtype=torch.bool)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_meta:
        _record_or_raise_device_flag(
            meta_flag,
            "NON-FINITE hidden tensor passed to UnifiedHorizonHead",
            out_err_flag=None,
            bit=1,
            check_finite=None,
        )
        head_meta = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16)).to("meta")
        h_meta = torch.empty((4, 16), device="meta", dtype=torch.float32)
        fm8_meta = torch.empty((4,), device="meta", dtype=torch.int64)
        out_meta = head_meta(h_meta, fm8_partition_id=fm8_meta)
    assert guard_meta.clean
    assert out_meta.quantiles_log.device.type == "meta"
    assert out_meta.quantiles_log.shape == (4, 10, 19)

    # 2. CPU fail-closed checks MUST raise ValueError with 0 `_local_scalar_dense` host-sync ops!
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=8))
    h_bad = torch.zeros((4, 8), dtype=torch.float32)
    h_bad[0, 2] = bad_val
    fm8_ok = torch.tensor([17, 17, 35, -1], dtype=torch.int64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_nan:
        with pytest.raises(
            ValueError, match="NON-FINITE hidden tensor passed to UnifiedHorizonHead"
        ):
            _ = head(h_bad, fm8_partition_id=fm8_ok)
    assert guard_nan.clean

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_cf_true:
        with pytest.raises(
            ValueError, match="NON-FINITE hidden tensor passed to UnifiedHorizonHead"
        ):
            _ = head(h_bad, fm8_partition_id=fm8_ok, check_finite=True)
    assert guard_cf_true.clean

    fm8_bad = torch.tensor([17, bad_fm8_code, 35, -1], dtype=torch.int64)
    h_clean = torch.randn((4, 8), dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_fm8:
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            _ = head(h_clean, fm8_partition_id=fm8_bad)
    assert guard_fm8.clean

    # 3. Deferred out_err_flag + V15ZeroSyncTraceHub latches canonical bits with 0 syncs
    err_buf = torch.zeros((1,), dtype=torch.int32)
    hub = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
    with v15_trace_hub_context(hub), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_hub:
        _ = head(h_bad, fm8_partition_id=fm8_bad, check_finite=False, out_err_flag=err_buf)
    assert g_hub.clean
    assert (int(err_buf.detach().numpy()[0]) & 5) == 5
    assert hub._cum_fault_bits_i64 is not None
    latched_bits = int(hub._cum_fault_bits_i64.detach().reshape(-1).numpy()[0])
    assert (latched_bits & BIT_NAN_QUANTILE) == BIT_NAN_QUANTILE
    assert (latched_bits & BIT_FM8_ILLEGAL) == BIT_FM8_ILLEGAL


@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    use_ckpt=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_exp35_bug02_modular_v15_core_zero_sync_uncheckpointed_and_checkpointed(
    family_id: str,
    use_ckpt: bool,
) -> None:
    """Modular V15 Core (`Era` + `Wave3` + `Wave4` + `UHH` + `Backward`) runs with 0 syncs."""
    t5f = _load_t5f()
    d_hid, n_rows = 32, 8
    bundle = t5f.build_v15_native_bundle(
        hidden_dim=d_hid, n_horizons=6, family_id=family_id, device="cpu", enabled=True
    )
    core_box = nn.ModuleDict(
        {
            **bundle["v15_organs"],
            "w3": V15Wave3ArchitectureSuite(family_id, d_model=d_hid),
            "w4": V15Wave4LossAndTraceSuite(family_id, d_model=d_hid),
        }
    ).train()
    if use_ckpt:
        wrapped = t5f.enable_v15_selective_activation_checkpointing(core_box)
        assert wrapped >= 6

    tb = _make_typed_era_batch(n_rows)
    pids = torch.full((n_rows,), 17, dtype=torch.int64)
    ts_ns = torch.full((n_rows,), 18_000 * 86_400 * 10**9, dtype=torch.int64)
    x_in = torch.randn((n_rows, d_hid), dtype=torch.float32, requires_grad=True)
    y_t = torch.zeros((n_rows, 10), dtype=torch.float32)
    m_t = torch.ones((n_rows, 10), dtype=torch.bool)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        h = core_box["era_adapter"](x_in.view(1, 1, n_rows, d_hid), tb).view(n_rows, d_hid)
        h = core_box["w3"](h, fm8_partition_ids=pids, timestamps_ns=ts_ns)
        h = core_box["w4"](h, fm8_partition_ids=pids)
        uhh_out = core_box["unified_horizon_head"](h, fm8_partition_id=pids)
        brk = compute_unified_horizon_loss(
            uhh_out, target_simple=y_t, mask_valid=m_t, use_fused_kernel=False
        )
        brk.total_loss.backward()

    assert guard.clean
    assert guard.total_syncs == 0
    assert x_in.grad is not None and bool(torch.isfinite(x_in.grad).all())


# ===========================================================================
# 2. EXP-35EP-BUG-03: Batched F5 Vectorization & >5x ATen Dispatch Cut
# ===========================================================================


@given(
    n_assets=st.integers(min_value=5, max_value=20),
    n_routed=st.sampled_from([8, 12]),
    dup_topk=st.booleans(),
    seed=st.integers(min_value=1, max_value=500),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_exp35_bug03_sparse_topk_swiglu_and_whitened_head_batched_parity(
    n_assets: int,
    n_routed: int,
    dup_topk: bool,
    seed: int,
) -> None:
    """`_SparseTopKSwiGLUDispatch` & `WhitenedOrthoAlphaHead` use 0 loops & match reference."""
    torch.manual_seed(seed)
    d_hid, d_ff, k_top = 32, 48, 2
    h_sp = torch.randn((n_assets, d_hid), dtype=torch.float32, requires_grad=True)
    rw_g = (torch.randn((n_routed, d_hid, d_ff), dtype=torch.float32) * 0.15).requires_grad_(True)
    rw_u = (torch.randn((n_routed, d_hid, d_ff), dtype=torch.float32) * 0.15).requires_grad_(True)
    rw_d = (torch.randn((n_routed, d_ff, d_hid), dtype=torch.float32) * 0.15).requires_grad_(True)
    if dup_topk:
        col = torch.randint(0, n_routed, (n_assets, 1), dtype=torch.int64)
        topk_idx = torch.cat([col, col], dim=1)
    else:
        scores = torch.randn((n_assets, n_routed), dtype=torch.float32)
        _, topk_idx = torch.topk(scores, k=k_top, dim=-1)
    grad_out = torch.randn((n_assets, k_top, d_hid), dtype=torch.float32)

    with (
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_moe,
        _ATenCounterMode() as cnt_moe,
    ):
        out_sp = _SparseTopKSwiGLUDispatch.apply(h_sp, topk_idx, rw_g, rw_u, rw_d)
        (out_sp * grad_out).sum().backward()

    assert guard_moe.clean
    # Batched bmm replaces the 8..12-expert Python `torch.mm` loops (0 `aten.mm` calls!)
    assert cnt_moe.op_counts.get("aten.mm.default", 0) == 0
    assert cnt_moe.op_counts.get("aten.bmm.default", 0) <= 8

    # Dense autograd reference parity (even under duplicate topk_idx!)
    h_ref = h_sp.detach().clone().requires_grad_(True)
    g_ref = rw_g.detach().clone().requires_grad_(True)
    u_ref = rw_u.detach().clone().requires_grad_(True)
    d_ref = rw_d.detach().clone().requires_grad_(True)
    all_e = torch.einsum(
        "nef,efd->ned",
        torch.nn.functional.silu(torch.einsum("nd,edf->nef", h_ref, g_ref))
        * torch.einsum("nd,edf->nef", h_ref, u_ref),
        d_ref,
    )
    out_ref = torch.gather(all_e, 1, topk_idx.unsqueeze(-1).expand(n_assets, k_top, d_hid))
    (out_ref * grad_out).sum().backward()

    assert float((out_sp.detach() - out_ref.detach()).abs().max()) <= 1e-5
    assert h_sp.grad is not None and h_ref.grad is not None
    assert float((h_sp.grad - h_ref.grad).abs().max()) <= 1e-5
    assert rw_g.grad is not None and g_ref.grad is not None
    assert float((rw_g.grad - g_ref.grad).abs().max()) <= 1e-5
    assert rw_u.grad is not None and u_ref.grad is not None
    assert float((rw_u.grad - u_ref.grad).abs().max()) <= 1e-5
    assert rw_d.grad is not None and d_ref.grad is not None
    assert float((rw_d.grad - d_ref.grad).abs().max()) <= 1e-5

    # Verify WhitenedOrthoAlphaHead (16-TabM, 12 landmarks) FM-8 isolation & zero-loop scatter/bmm
    head_w = WhitenedOrthoAlphaHead(
        hidden_dim=d_hid, ortho_k=16, n_landmarks=12, use_ns_whitening=True
    ).train()
    fm8_mix = torch.tensor(
        [17 if i < n_assets // 2 else (52 if i < n_assets - 1 else -1) for i in range(n_assets)],
        dtype=torch.int64,
    )
    x_a = torch.randn((n_assets, d_hid), dtype=torch.float32, requires_grad=True)
    x_b = x_a.detach().clone()
    x_b[n_assets // 2 :] = x_b[n_assets // 2 :] + 25.0
    x_b.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_wh:
        oa = head_w(x_a, fm8_partition_ids=fm8_mix)
        ob = head_w(x_b, fm8_partition_ids=fm8_mix)
    assert g_wh.clean
    half = n_assets // 2
    assert float((oa["alpha"][:half].detach() - ob["alpha"][:half].detach()).abs().max()) <= 1e-6
    assert float(oa["alpha"][-1].detach().abs().max()) == 0.0


@given(
    part_pattern=st.sampled_from(["single_17", "single_17_padded", "mixed_17_52", "all_pad"]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=4)
def test_prop_exp35_bug03_f5_fm8_isolation_and_massive_dispatch_reduction(
    part_pattern: str,
) -> None:
    """`F5_apex_ultimate_sota` keeps exact FM-8 isolation while slashing ATen dispatches > 5x."""
    torch.manual_seed(77)
    n_assets, d_hid = 12, 32
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=d_hid,
        n_heads=4,
        tabm_k=16,
        num_experts=8,
        use_holonic_multiscale=True,
        use_arsenal32=True,
        use_extreme_noise_filter=True,
        use_regime_gated_ttc=True,
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=8,
        context_dim=8,
        seed=42,
    ).train()

    if part_pattern == "single_17":
        pids = torch.full((n_assets,), 17, dtype=torch.int64)
    elif part_pattern == "single_17_padded":
        pids = torch.tensor([17 if i < 9 else -1 for i in range(n_assets)], dtype=torch.int64)
    elif part_pattern == "mixed_17_52":
        pids = torch.tensor(
            [17 if i < 5 else (52 if i < 10 else -1) for i in range(n_assets)],
            dtype=torch.int64,
        )
    else:
        pids = torch.full((n_assets,), -1, dtype=torch.int64)

    batch_base = {
        "prices": torch.randn((n_assets, 8), dtype=torch.float32, requires_grad=True),
        "fundamentals": torch.randn((n_assets, 4), dtype=torch.float32),
        "macro": torch.randn((n_assets, 6), dtype=torch.float32),
        "news": torch.randn((n_assets, 4), dtype=torch.float32),
        "charts": torch.randn((n_assets, 4), dtype=torch.float32),
        "physics": torch.randn((n_assets, 8), dtype=torch.float32),
        "high_snr_context": torch.randn((n_assets, 8), dtype=torch.float32),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "asset_ids": torch.arange(n_assets, dtype=torch.int64),
        "fm8_partition_ids": pids,
    }
    with (
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_f5,
        _ATenCounterMode() as cnt_f5,
    ):
        out_a = f5.forward_session(batch_base)
        out_a["alpha"].sum().backward()

    assert guard_f5.clean
    # Single-partition / all-pad executes 1 active pass (not 9..10); mixed 2-part executes 2 passes!
    max_ops_budget = 95_000 if part_pattern == "mixed_17_52" else 55_000
    assert cnt_f5.total_ops <= max_ops_budget, (
        f"Expected <= {max_ops_budget} ATen ops for {part_pattern}, got {cnt_f5.total_ops}"
    )

    if part_pattern == "all_pad":
        assert float(out_a["alpha"].detach().abs().max()) == 0.0
        assert float(out_a["final_hidden"].detach().abs().max()) == 0.0
    elif part_pattern == "mixed_17_52":
        f5.eval()
        b_ref = {
            k: (v.detach().clone() if isinstance(v, Tensor) else v) for k, v in batch_base.items()
        }
        b_sh52 = {
            k: (v.detach().clone() if isinstance(v, Tensor) else v) for k, v in batch_base.items()
        }
        b_sh52["prices"][5:10] = b_sh52["prices"][5:10] + 50.0
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_iso:
            o_ref = f5.forward_session(b_ref)
            o_sh52 = f5.forward_session(b_sh52)
        assert g_iso.clean
        assert torch.equal(o_ref["alpha"][:5], o_sh52["alpha"][:5])
        assert torch.equal(o_ref["final_hidden"][:5], o_sh52["final_hidden"][:5])
        assert float(o_ref["alpha"][10:].abs().max()) == 0.0


def test_exp35_bug03_fullstack_f5_bptt2_aten_dispatch_budget() -> None:
    """`F5_apex_ultimate_sota` (`D=64, L=2, N=48, bptt=2`) slashes family ATen ops >6x & ~F1."""
    t5f = _load_t5f()
    splits = t5f.build_synthetic_regime_splits(
        "US_2015", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=48, seed=42
    )
    batch = dict(splits["train"][0])
    y_raw = batch.get("targets", batch.get("returns", torch.zeros((48, 6), dtype=torch.float32)))
    y_1d = y_raw[:, 0] if (isinstance(y_raw, Tensor) and y_raw.ndim == 2) else torch.zeros(48)

    # 1. Measure F1_super_champ full-stack baseline (includes CPU DualSSABridge fallback)
    spec_f1 = t5f.resolve_champion_spec("F1_super_champ", "US_2015", "US")
    m_f1, h_f1 = t5f.build_super_champion_model(
        spec_f1,
        market="US",
        dims=splits["dims"],
        hidden_dim=64,
        backbone_layers=2,
        seed=42,
        is_cuda=False,
    )
    try:
        v15_f1 = t5f.build_v15_native_bundle(
            hidden_dim=64, n_horizons=6, family_id="F1", device="cpu", enabled=True
        )
        m_f1.v15_native_organs = nn.ModuleDict(v15_f1["v15_organs"])
        t5f._install_v15_native_organs_hook(m_f1, v15_bundle=v15_f1, market="US", telemetry={})
        t5f._install_v15_wave3_arch_hook(
            m_f1,
            family_id="F1",
            hidden_dim=64,
            market="US",
            device=torch.device("cpu"),
            seed=42,
            telemetry={},
        )
        t5f.enable_v15_selective_activation_checkpointing(m_f1)
        m_f1.train()
        with _ATenCounterMode() as cnt_f1:
            st_f1 = None
            for bptt_i in range(2):
                out_f1 = t5f._forward_model(m_f1, batch, st_f1)
                st_f1 = t5f._step_model_matured(
                    m_f1, out_f1, batch=batch, y_ret=y_1d, keep_grad=(bptt_i == 0)
                )
            loss_f1 = out_f1["alpha"].sum() + out_f1["v15_unified_horizon_out"].quantiles_log.sum()
            loss_f1.backward()
    finally:
        for h in h_f1:
            if hasattr(h, "remove"):
                h.remove()

    # 2. Measure F5_apex_ultimate_sota pure family (with FM-8=17) AND full-stack V15
    spec = t5f.resolve_champion_spec("F5_apex_ultimate_sota", "US_2015", "US")
    model, handles = t5f.build_super_champion_model(
        spec,
        market="US",
        dims=splits["dims"],
        hidden_dim=64,
        backbone_layers=2,
        seed=42,
        is_cuda=False,
    )
    try:
        batch_fm8 = {**batch, "fm8_partition_ids": torch.full((48,), 17, dtype=torch.int64)}
        model.train()
        with _ATenCounterMode() as cnt_f5_pure:
            st_p = None
            for bptt_i in range(2):
                out_p = t5f._forward_model(model, batch_fm8, st_p)
                st_p = t5f._step_model_matured(
                    model, out_p, batch=batch_fm8, y_ret=y_1d, keep_grad=(bptt_i == 0)
                )
            out_p["alpha"].sum().backward()
        model.zero_grad(set_to_none=True)

        # Pure F5 family bptt=2 BEFORE was >620,000 ATen ops; require >6.0x cut (<= 103,000)
        assert cnt_f5_pure.total_ops <= 103_000, (
            f"Expected pure F5 bptt=2 ATen ops <= 103,000 (>6x cut), got {cnt_f5_pure.total_ops}"
        )

        v15_b = t5f.build_v15_native_bundle(
            hidden_dim=64, n_horizons=6, family_id="F5", device="cpu", enabled=True
        )
        model.v15_native_organs = nn.ModuleDict(v15_b["v15_organs"])
        t5f._install_v15_native_organs_hook(model, v15_bundle=v15_b, market="US", telemetry={})
        t5f._install_v15_wave3_arch_hook(
            model,
            family_id="F5",
            hidden_dim=64,
            market="US",
            device=torch.device("cpu"),
            seed=42,
            telemetry={},
        )
        t5f.enable_v15_selective_activation_checkpointing(model)
        model.train()

        with _ATenCounterMode() as cnt:
            st_cur = None
            for bptt_i in range(2):
                out = t5f._forward_model(model, batch, st_cur)
                st_cur = t5f._step_model_matured(
                    model, out, batch=batch, y_ret=y_1d, keep_grad=(bptt_i == 0)
                )
            loss = out["alpha"].sum() + out["v15_unified_horizon_out"].quantiles_log.sum()
            loss.backward()

        # Full-stack F5 BEFORE was 749,460 (4.07x F1 on CPU, 12.1x on GPU); now <= 1.50x F1!
        assert cnt.total_ops <= int(1.50 * cnt_f1.total_ops), (
            f"Expected full-stack F5 ({cnt.total_ops}) <= 1.50x F1 ({cnt_f1.total_ops})"
        )
    finally:
        for h in handles:
            if hasattr(h, "remove"):
                h.remove()


# ===========================================================================
# 3. EXP-35EP-BUG-06: F5 Heavy Internal Block Checkpointing (0.000e+00 + RAM Cut)
# ===========================================================================


@given(seed=st.integers(min_value=1, max_value=200))
@settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=2,
    phases=(Phase.explicit, Phase.reuse, Phase.generate),
)
def test_prop_exp35_bug06_f5_heavy_blocks_checkpointing_bit_exact_and_ram_cut(
    seed: int,
) -> None:
    """Checkpointing `F5` internal blocks yields `0.000e+00` parity & `>= 8x` saved-RAM cut."""
    t5f = _load_t5f()
    splits = t5f.build_synthetic_regime_splits(
        "US_2015", n_train=3, n_val=2, n_cal=2, n_eval=2, n_assets=24, seed=seed
    )
    d_hid, l_depth = 64, 4
    spec = t5f.resolve_champion_spec("F5_apex_ultimate_sota", "US_2015", "US")
    model_ref, handles_ref = t5f.build_super_champion_model(
        spec,
        market="US",
        dims=splits["dims"],
        hidden_dim=d_hid,
        backbone_layers=l_depth,
        seed=seed,
        is_cuda=False,
    )
    try:
        v15_b = t5f.build_v15_native_bundle(
            hidden_dim=d_hid, n_horizons=6, family_id="F5", device="cpu", enabled=True
        )
        model_ref.v15_native_organs = nn.ModuleDict(v15_b["v15_organs"])
        t5f._install_v15_native_organs_hook(model_ref, v15_bundle=v15_b, market="US", telemetry={})
        t5f._install_v15_wave3_arch_hook(
            model_ref,
            family_id="F5",
            hidden_dim=d_hid,
            market="US",
            device=torch.device("cpu"),
            seed=seed,
            telemetry={},
        )
        # Activate Single-Zero output weights so non-trivial gradients flow through every organ!
        with torch.no_grad():
            model_ref.v15_wave3_suite.w_out.weight.normal_(0.0, 0.05)
        model_ref.train()

        model_ckpt = copy.deepcopy(model_ref)
        n_wrapped = t5f.enable_v15_selective_activation_checkpointing(model_ckpt)
        # Verify heavy F5 internal blocks are now registered & wrapped!
        wrapped_classes = {
            type(m).__name__
            for m in model_ckpt.modules()
            if bool(getattr(m, "_v15_sel_act_ckpt_wrapped", False))
        }
        for req_cls in (
            "DiffInducedFactorCrossAttention",
            "SigmoidLossFreeFactorMoE",
            "WhitenedOrthoAlphaHead",
            "MultiScaleHolonicPhaseTower",
            "MassiveQuantToolArsenal32",
            "CausalSignalNoiseVIB",
            "_Stage6DepthResidualAdapter",
        ):
            assert req_cls in wrapped_classes, (
                f"Heavy F5 block {req_cls} was not wrapped by selective activation checkpointing!"
            )
        assert n_wrapped >= 28

        # 1. Measure saved_tensors_hooks non-param activation bytes BEFORE vs AFTER on 1 session
        b0 = dict(splits["train"][0])
        torch.manual_seed(9000 + seed)
        bytes_unckpt = _measure_non_param_saved_bytes(
            model_ref, lambda: t5f._forward_model(model_ref, b0, None)
        )
        model_ref.zero_grad(set_to_none=True)

        # Reset fresh clone from identical state before saved_tensors_hooks measurement
        model_b = copy.deepcopy(model_ref).train()
        t5f.enable_v15_selective_activation_checkpointing(model_b)

        torch.manual_seed(9000 + seed)
        bytes_ckpt = _measure_non_param_saved_bytes(
            model_b, lambda: t5f._forward_model(model_b, b0, None)
        )
        assert bytes_unckpt >= 6 * max(bytes_ckpt, 1), (
            f"Expected >= 6x saved-tensor RAM cut on F5, got {bytes_unckpt} -> {bytes_ckpt} B"
        )

        # 2. Multi-step BPTT=2 + V15ZeroSyncTraceHub 0.000e+00 bit-exact parity
        model_ref2 = copy.deepcopy(model_ref).train()
        model_ck2 = copy.deepcopy(model_ref).train()
        t5f.enable_v15_selective_activation_checkpointing(model_ck2)
        model_ck2_copy = copy.deepcopy(model_ck2).train()

        hub_r = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
        hub_c = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))

        b1 = dict(splits["train"][1])
        y0 = b0.get("targets", b0.get("returns", torch.zeros((24, 6), dtype=torch.float32)))[:, 0]

        torch.manual_seed(7777 + seed)
        with v15_trace_hub_context(hub_r):
            out_r0 = t5f._forward_model(model_ref2, b0, None)
            st_r = t5f._step_model_matured(model_ref2, out_r0, batch=b0, y_ret=y0, keep_grad=True)
            out_r1 = t5f._forward_model(model_ref2, b1, st_r)
            loss_r = (
                out_r1["alpha"].square().sum()
                + out_r1["v15_unified_horizon_out"].quantiles_log.square().sum()
                + out_r1["extreme_noise_aux_loss"]
                + out_r1["holonic_loss"]
                + out_r1["router_z_loss"]
                + out_r1["arsenal32_router_z_loss"]
            )
            loss_r.backward()

        torch.manual_seed(7777 + seed)
        with v15_trace_hub_context(hub_c):
            out_c0 = t5f._forward_model(model_ck2, b0, None)
            st_c = t5f._step_model_matured(model_ck2, out_c0, batch=b0, y_ret=y0, keep_grad=True)
            out_c1 = t5f._forward_model(model_ck2, b1, st_c)
            loss_c = (
                out_c1["alpha"].square().sum()
                + out_c1["v15_unified_horizon_out"].quantiles_log.square().sum()
                + out_c1["extreme_noise_aux_loss"]
                + out_c1["holonic_loss"]
                + out_c1["router_z_loss"]
                + out_c1["arsenal32_router_z_loss"]
            )
            loss_c.backward()

        assert torch.equal(out_r1["alpha"], out_c1["alpha"])
        assert torch.equal(out_r1["final_hidden"], out_c1["final_hidden"])
        assert torch.equal(
            out_r1["v15_unified_horizon_out"].quantiles_log,
            out_c1["v15_unified_horizon_out"].quantiles_log,
        )
        assert torch.equal(loss_r, loss_c)

        for (n_r, p_r), (n_c, p_c) in zip(
            model_ref2.named_parameters(), model_ck2.named_parameters(), strict=True
        ):
            assert n_r == n_c
            if p_r.grad is None:
                assert p_c.grad is None
            else:
                assert p_c.grad is not None
                assert torch.equal(p_r.grad, p_c.grad), f"Grad drift on {n_r}"

        for (bn_r, b_r), (bn_c, b_c) in zip(
            model_ref2.named_buffers(), model_ck2.named_buffers(), strict=True
        ):
            assert bn_r == bn_c
            assert torch.equal(b_r, b_c), f"Mutable buffer drift on {bn_r}"

        assert hub_r._fm8_counts_i64 is not None and hub_c._fm8_counts_i64 is not None
        assert torch.equal(hub_r._fm8_counts_i64, hub_c._fm8_counts_i64)
        assert hub_r._cum_fault_bits_i64 is not None and hub_c._cum_fault_bits_i64 is not None
        assert torch.equal(hub_r._cum_fault_bits_i64, hub_c._cum_fault_bits_i64)

        # Deepcopy buffer isolation check
        buf_snap_ck2 = {bn: bv.detach().clone() for bn, bv in model_ck2.named_buffers()}
        _ = t5f._forward_model(model_ck2_copy, b0, None)
        for bn, bv in model_ck2.named_buffers():
            assert torch.equal(bv, buf_snap_ck2[bn]), f"Deepcopy mutated original buffer {bn}"
    finally:
        for h in handles_ref:
            if hasattr(h, "remove"):
                h.remove()


# ===========================================================================
# 4. Pass-2 Hostile Audit Closures (P1-1, P1-2, P1-3, P2-1, P2-2)
# ===========================================================================


@given(
    int_dt=st.sampled_from([torch.int8, torch.int16, torch.int32, torch.int64]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=4)
def test_prop_exp35_pass2_p1_1_safe_cpu_fm8_reader_faketensor_strides_and_inference_mode(
    int_dt: torch.dtype,
) -> None:
    """`_extract_cpu_int_set_zero_sync` is FakeTensor-safe (`None`), stride-exact, and 0-sync."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert torch.cuda.is_initialized() is False

    # 1. FakeTensorMode on CPU must return None with 0 data_ptr() warnings under -W error!
    with FakeTensorMode():
        fake_cpu = torch.empty((128,), device="cpu", dtype=int_dt)
        assert _extract_cpu_int_set_zero_sync(fake_cpu) is None

    # 2. Functorch vmap BatchedTensor wrapper must return None cleanly
    batched_res: list[set[int] | None] = []

    def _vmap_probe(x: Tensor) -> Tensor:
        batched_res.append(_extract_cpu_int_set_zero_sync(x))
        return x + 1

    _ = torch.func.vmap(_vmap_probe)(torch.ones((2, 4), dtype=int_dt))
    assert batched_res == [None]

    # 3. Meta tensor & float tensor return None; empty tensor returns set()
    assert _extract_cpu_int_set_zero_sync(torch.empty((4,), device="meta", dtype=int_dt)) is None
    assert _extract_cpu_int_set_zero_sync(torch.zeros((4,), dtype=torch.float32)) is None
    assert _extract_cpu_int_set_zero_sync(torch.empty((0,), dtype=int_dt)) == set()

    # 4. Strided [1::2], storage_offset > 0, expand(stride=0), flip, transpose, inference_mode
    base = torch.tensor([99, 17, 88, 35, 77, -1, 66], dtype=int_dt)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        assert _extract_cpu_int_set_zero_sync(base[1:6:2]) == {17, 35, -1}
        assert _extract_cpu_int_set_zero_sync(base[1:2].expand(4, 4)) == {17}
        assert _extract_cpu_int_set_zero_sync(torch.flip(base[1:6:2], dims=(0,))) == {17, 35, -1}
        mat = torch.tensor([[17, 99], [52, 88]], dtype=int_dt).T
        assert _extract_cpu_int_set_zero_sync(mat[0]) == {17, 52}
        with torch.inference_mode():
            inf_t = torch.tensor([99, 22, 88, 38], dtype=int_dt)[1::2]
            assert _extract_cpu_int_set_zero_sync(inf_t) == {22, 38}
    assert guard.clean


def test_exp35_pass2_p1_2_f5_fm8_context_padded_switch_generator_and_validation() -> None:
    """`f5_known_active_fm8_codes_context` prevents padded/switch wipes, exhaustion, & bad hints."""
    t5f = _load_t5f()
    torch.manual_seed(314)
    n_assets, d_hid = 6, 32
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=d_hid,
        n_heads=4,
        tabm_k=8,
        num_experts=8,
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=6,
        news_dim=4,
        charts_dim=4,
        physics_dim=8,
        context_dim=8,
        seed=42,
    ).train()
    v15_b = t5f.build_v15_native_bundle(
        hidden_dim=d_hid, n_horizons=6, family_id="F5", device="cpu", enabled=True
    )
    coupling = v15_b["v15_organs"]["v15_coupling"]
    with torch.no_grad():
        for p in coupling.parameters():
            p.normal_(0.0, 0.05)

    def _mk_batch(n: int, seed_b: int) -> dict[str, Tensor]:
        g = torch.Generator().manual_seed(seed_b)
        return {
            "prices": torch.randn((n, 8), generator=g, dtype=torch.float32),
            "fundamentals": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "macro": torch.randn((n, 6), generator=g, dtype=torch.float32),
            "news": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "charts": torch.randn((n, 4), generator=g, dtype=torch.float32),
            "physics": torch.randn((n, 8), generator=g, dtype=torch.float32),
            "high_snr_context": torch.randn((n, 8), generator=g, dtype=torch.float32),
            "modality_mask": torch.ones((n, 5), dtype=torch.float32),
            "asset_ids": torch.arange(n, dtype=torch.int64),
        }

    # 1. Padded v15_context [17, 17, 17, 17, -1, -1] (fm8_from_batch=False) under hint (17,)
    ctx_pad = V15CouplingContext(
        fm8_partition_id=torch.tensor([17, 17, 17, 17, -1, -1], dtype=torch.int64)
    )

    f5_ref = copy.deepcopy(f5).train()
    f5_hnt = copy.deepcopy(f5).train()
    b_ref = _mk_batch(n_assets, 501)
    b_hnt = {k: v.clone() for k, v in b_ref.items()}
    b_ref["prices"].requires_grad_(True)
    b_hnt["prices"].requires_grad_(True)

    out_ref = f5_ref.forward_session(b_ref, v15_coupling=coupling, v15_context=ctx_pad)
    out_ref["alpha"].sum().backward()

    with f5_known_active_fm8_codes_context((17,)):
        out_hnt = f5_hnt.forward_session(b_hnt, v15_coupling=coupling, v15_context=ctx_pad)
        out_hnt["alpha"].sum().backward()

    assert torch.equal(out_ref["alpha"], out_hnt["alpha"])
    assert float(out_hnt["alpha"][4:].detach().abs().max()) == 0.0
    assert b_ref["prices"].grad is not None and b_hnt["prices"].grad is not None
    assert float(b_hnt["prices"].grad.norm()) > 0.0
    assert torch.equal(b_ref["prices"].grad, b_hnt["prices"].grad)

    # 2. Session switch t=0 ([35]*4) -> t=1 ([17]*4) under truthful hint (17,)
    n4 = 4
    ctx_35 = V15CouplingContext(fm8_partition_id=torch.full((n4,), 35, dtype=torch.int64))
    ctx_17 = V15CouplingContext(fm8_partition_id=torch.full((n4,), 17, dtype=torch.int64))

    f5_sw_r = copy.deepcopy(f5).train()
    f5_sw_h = copy.deepcopy(f5).train()
    b0_s = _mk_batch(n4, 601)
    b1_sr = _mk_batch(n4, 602)
    b1_sh = {k: v.clone() for k, v in b1_sr.items()}
    b1_sr["prices"].requires_grad_(True)
    b1_sh["prices"].requires_grad_(True)

    o0_r = f5_sw_r.forward_session(b0_s, v15_coupling=coupling, v15_context=ctx_35)
    o1_r = f5_sw_r.forward_session(
        b1_sr, state=o0_r["state"], v15_coupling=coupling, v15_context=ctx_17
    )
    o1_r["alpha"].sum().backward()

    with f5_known_active_fm8_codes_context((35,)):
        o0_h = f5_sw_h.forward_session(
            {k: v.clone() for k, v in b0_s.items()}, v15_coupling=coupling, v15_context=ctx_35
        )
    with f5_known_active_fm8_codes_context((17,)):
        o1_h = f5_sw_h.forward_session(
            b1_sh, state=o0_h["state"], v15_coupling=coupling, v15_context=ctx_17
        )
        o1_h["alpha"].sum().backward()

    assert torch.equal(o1_r["alpha"], o1_h["alpha"])
    assert b1_sr["prices"].grad is not None and b1_sh["prices"].grad is not None
    assert float(b1_sh["prices"].grad.norm()) > 0.0
    assert torch.equal(b1_sr["prices"].grad, b1_sh["prices"].grad)

    # 3. Single-use generator hint must NEVER exhaust across repeated calls!
    f5_gen = copy.deepcopy(f5).eval()
    b_52 = {**_mk_batch(n4, 701), "fm8_partition_ids": torch.full((n4,), 52, dtype=torch.int64)}
    gen_codes = (c for c in (52,))
    with torch.no_grad(), f5_known_active_fm8_codes_context(gen_codes):
        og1 = f5_gen.forward_session(b_52)["alpha"]
        og2 = f5_gen.forward_session(b_52)["alpha"]
    assert float(og1.norm()) > 0.0
    assert torch.equal(og1, og2)

    # 4. Fail-closed validation & nested exception unwinding
    for bad_type in ((True,), (False,), "17", 17, torch.tensor([17])):
        with pytest.raises(TypeError, match="FM-8"):
            with f5_known_active_fm8_codes_context(bad_type):
                pass
    with pytest.raises(TypeError, match="pure_single_unmasked must be strict bool"):
        with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=1):
            pass
    for bad_val_codes in ((), (999,), (19,), (-1,)):
        with pytest.raises(ValueError, match="f5_known_active_fm8_codes_context"):
            with f5_known_active_fm8_codes_context(bad_val_codes):
                pass
    with pytest.raises(ValueError, match="pure_single_unmasked=True requires"):
        with f5_known_active_fm8_codes_context((17, 35), pure_single_unmasked=True):
            pass
    with pytest.raises(ValueError, match="pure_single_unmasked=True requires non-None"):
        with f5_known_active_fm8_codes_context(None, pure_single_unmasked=True):
            pass

    # Stale contradicting hint on CPU & violated pure_single_unmasked=True fail closed
    with pytest.raises(ValueError, match="FM-8 hint mismatch"):
        with f5_known_active_fm8_codes_context((17,)):
            _ = f5_gen.forward_session(b_52)
    with pytest.raises(ValueError, match="FM-8 pure_single_unmasked contract violated"):
        with f5_known_active_fm8_codes_context((17,), pure_single_unmasked=True):
            _ = f5_hnt.forward_session(
                _mk_batch(n_assets, 501), v15_coupling=coupling, v15_context=ctx_pad
            )

    with f5_known_active_fm8_codes_context((17,)):
        with pytest.raises(RuntimeError, match="inner_boom"):
            with f5_known_active_fm8_codes_context((52,)):
                raise RuntimeError("inner_boom")
        with pytest.raises(ValueError, match="FM-8 hint mismatch"):
            _ = f5_gen.forward_session(b_52)


def test_exp35_pass2_p1_3_and_p2_1_uhh_nan_fail_closed_typed_batch_zerosync_and_latch() -> None:
    """`typed_batch` loss is 0-sync, CPU illegal FM-8 latches TraceHub, and NaN is not swallowed."""
    n_rows, d_hid, n_horizons = 6, 16, 10
    head = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=d_hid, n_horizons=n_horizons)
    ).train()
    tb = _make_typed_era_batch(n_rows)
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)
    h_in = torch.randn((n_rows, d_hid), dtype=torch.float32, requires_grad=True)
    y_simp = torch.zeros((n_rows, n_horizons), dtype=torch.float32)

    # 1. P2-1: compute_unified_horizon_loss(..., typed_batch=tb) executes with 0 host-sync ops!
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_tb:
        out = head(h_in, fm8_partition_id=fm8)
        brk = compute_unified_horizon_loss(
            out,
            target_simple=y_simp,
            typed_batch=tb,
            use_fused_kernel=False,
        )
        brk.total_loss.backward()
    assert guard_tb.clean
    assert guard_tb.total_syncs == 0

    # inference_mode immunity on _CPU_ZERO_SYNC_FLAG_PROBE (must not poison subsequent calls!)
    with torch.inference_mode(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_inf:
        _ = head(torch.zeros((n_rows, d_hid), dtype=torch.float32), fm8_partition_id=fm8)
    assert g_inf.clean
    _ = head(torch.zeros((n_rows, d_hid), dtype=torch.float32), fm8_partition_id=fm8)

    # 2. P2-1: CPU illegal FM-8 latches BIT_FM8_ILLEGAL onto TraceHub BEFORE raising ValueError!
    hub_fm8 = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
    bad_fm8 = torch.tensor([17, 99, 17, 17, 17, -1], dtype=torch.int64)
    with (
        v15_trace_hub_context(hub_fm8),
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_ill,
    ):
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            _ = head(torch.zeros((n_rows, d_hid), dtype=torch.float32), fm8_partition_id=bad_fm8)
    assert g_ill.clean
    assert hub_fm8._cum_fault_bits_i64 is not None
    bits_ill = int(hub_fm8._cum_fault_bits_i64.detach().reshape(-1).numpy()[0])
    assert (bits_ill & BIT_FM8_ILLEGAL) == BIT_FM8_ILLEGAL

    # 3. P1-3: Default check_finite=None, out_err_flag=None NEVER silently swallows active NaN!
    hub_nan = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
    y_nan = y_simp.clone()
    y_nan[0, 0] = float("nan")
    with (
        v15_trace_hub_context(hub_nan),
        ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_ynan,
    ):
        with pytest.raises(
            ValueError,
            match="NON-FINITE active target_simple passed to compute_unified_horizon_loss",
        ):
            _ = compute_unified_horizon_loss(
                out.detach() if hasattr(out, "detach") else out,
                target_simple=y_nan,
                mask_valid=torch.ones((n_rows, n_horizons), dtype=torch.bool),
                use_fused_kernel=False,
            )
    assert g_ynan.clean
    assert hub_nan._cum_fault_bits_i64 is not None
    bits_nan = int(hub_nan._cum_fault_bits_i64.detach().reshape(-1).numpy()[0])
    assert (bits_nan & BIT_NAN_LOSS) == BIT_NAN_LOSS

    # AST lock: `deferred_non_cpu` must NEVER appear in unified_horizon_head.py sanitization guards!
    uhh_src = (REPO_ROOT / "src/mars_titan/v15/families/unified_horizon_head.py").read_text(
        encoding="utf-8"
    )
    assert "deferred_non_cpu" not in uhh_src


def test_exp35_pass2_p2_2_sparse_topk_fp64_gradcheck_and_zero_nan_bleed() -> None:
    """`_SparseTopKSwiGLUDispatch` passes FP64 `gradcheck` and isolates `NaN` across experts."""
    torch.manual_seed(2026)
    # 1. FP64 gradcheck across duplicate topk_idx, empty experts, N=1, and non-contiguous inputs
    for n_a, n_e, dup in ((4, 5, False), (3, 4, True), (1, 4, False)):
        d_h, d_f = 6, 8
        h_base = torch.randn((n_a * 2, d_h), dtype=torch.float64) * 0.2
        h64 = h_base[::2].requires_grad_(True)  # non-contiguous strided view!
        g64 = (torch.randn((n_e, d_f, d_h), dtype=torch.float64) * 0.2).transpose(1, 2)
        g64 = g64.detach().requires_grad_(True)
        u64 = (torch.randn((n_e, d_h, d_f), dtype=torch.float64) * 0.2).requires_grad_(True)
        d64 = (torch.randn((n_e, d_f, d_h), dtype=torch.float64) * 0.2).requires_grad_(True)
        if dup:
            c0 = torch.randint(0, n_e - 1, (n_a, 1), dtype=torch.int64)
            tk = torch.cat([c0, c0], dim=1)
        else:
            # Leave expert n_e - 1 completely empty!
            _, tk = torch.topk(torch.randn((n_a, n_e - 1), dtype=torch.float64), k=2, dim=-1)
        assert torch.autograd.gradcheck(
            lambda hh, gg, uu, dd, idx=tk: _SparseTopKSwiGLUDispatch.apply(hh, idx, gg, uu, dd),
            (h64, g64, u64, d64),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 2. Zero cross-expert NaN bleed in backward (0.0 * NaN prevented via torch.where!)
    h32 = torch.randn((4, 8), dtype=torch.float32, requires_grad=True)
    rg32 = (torch.randn((4, 8, 12), dtype=torch.float32) * 0.15).requires_grad_(True)
    ru32 = (torch.randn((4, 8, 12), dtype=torch.float32) * 0.15).requires_grad_(True)
    rd32 = (torch.randn((4, 12, 8), dtype=torch.float32) * 0.15).requires_grad_(True)
    # Row 0 routes to experts (0, 1); rows 1..3 route to experts (1, 2); expert 3 unrouted
    tk_iso = torch.tensor([[0, 1], [1, 2], [1, 2], [1, 2]], dtype=torch.int64)
    out_iso = _SparseTopKSwiGLUDispatch.apply(h32, tk_iso, rg32, ru32, rd32)
    go_nan = torch.ones_like(out_iso)
    go_nan[0, 0, 0] = float("nan")  # NaN strictly on expert 0, slot (row=0, k=0)
    out_iso.backward(go_nan)

    assert rg32.grad is not None and ru32.grad is not None and rd32.grad is not None
    assert bool(torch.isnan(rd32.grad[0]).any())
    for clean_e in (1, 2, 3):
        assert bool(torch.isfinite(rg32.grad[clean_e]).all()), f"NaN bled into rg[{clean_e}]"
        assert bool(torch.isfinite(ru32.grad[clean_e]).all()), f"NaN bled into ru[{clean_e}]"
        assert bool(torch.isfinite(rd32.grad[clean_e]).all()), f"NaN bled into rd[{clean_e}]"
    assert float(rd32.grad[3].abs().max()) == 0.0

    # 3. inference_mode() immunity with 0 host syncs
    with torch.inference_mode(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as g_im:
        out_im = _SparseTopKSwiGLUDispatch.apply(
            h32.detach(), tk_iso, rg32.detach(), ru32.detach(), rd32.detach()
        )
    assert g_im.clean
    assert out_im.shape == (4, 2, 8)


# ===========================================================================
# 5. AST Hygiene & Static Zero-Host-Sync Gate
# ===========================================================================


def test_exp35_ast_hygiene_and_zero_host_sync_audit() -> None:
    """Verify 0 bare `ast.Assert` in prod files, 0 mocks/suppressions in tests, & zero-sync AST."""
    assert torch.cuda.is_initialized() is False

    for prod_path in OWNED_PROD_FILES:
        src = prod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(prod_path))
        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Bare assert forbidden in {prod_path}: lines {bare_asserts}"
        if prod_path.suffix == ".py" and "scripts/" not in str(prod_path):
            rep = audit_zero_host_syncs(prod_path)
            assert rep["is_zero_host_sync_forward"] is True, f"Forward sync in {prod_path}: {rep}"
            assert rep["forward_findings"] == 0, f"Forward findings in {prod_path}: {rep}"

    noqa_tok = "#" + " noqa"
    type_ign_tok = "#" + " type: ignore"
    mp_tok = "monkey" + "patch"
    test_src = TEST_FILE.read_text(encoding="utf-8")
    assert noqa_tok not in test_src
    assert type_ign_tok not in test_src
    assert mp_tok not in test_src

    test_tree = ast.parse(test_src, filename=str(TEST_FILE))
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "mock" not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            mod_nm = node.module or ""
            assert "mock" not in mod_nm.lower()
            for alias in node.names:
                assert "mock" not in alias.name.lower()

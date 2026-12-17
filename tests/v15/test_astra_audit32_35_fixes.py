"""Red-Green regression suite for GPT-6.3 Astra Turn-1 AUDIT-32 & AUDIT-35 fixes.

Covers:
  - AUDIT-32 (`src/mars_titan/models/mmarrs/omni_5family_grand_synthesis_sota.py`):
    Scale-invariant FP64 Frobenius clipping in `_clip_frob` so extreme finite FP32/FP64
    matrices (e.g. `2**70`, `3e38`, `1e308`) project accurately onto the `w_max` Frobenius
    ball instead of overflowing to `0.0`, with 0-ULP identity inside the ball, smooth
    `gradcheck`-verified derivatives (including zero and max-entry ties), and 0 host syncs.
  - AUDIT-35 (`src/mars_titan/v15/families/adapter_registry.py`):
    Zero-sync finiteness enforcement in `PanelAlignedKwarg.__post_init__` and
    `_validate_and_unwrap_panel_aligned` (invoked by `_unwrap_panel_aligned_tree`,
    `_slice_asset_tree`, `_slice_panel_tree`, and `_gather_prefix_tree`) via canonical
    `_record_or_raise_device_flag` + `_is_cuda_capturing`, preserving fail-closed NaN/Inf
    rejection on CPU (including post-init in-place mutation) with 0 `.item()` host syncs.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mars_titan.models.mmarrs import omni_5family_grand_synthesis_sota as omni_mod
from mars_titan.profiling.extreme_function_profiler import (
    ExtremeFunctionProfiler,
    ExtremeProfilerConfig,
    HiddenSyncGuard,
    scan_file_for_hidden_syncs,
)
from mars_titan.v15.families import adapter_registry as ar
from mars_titan.v15.tier_b.v15_observability_traces import (
    BIT_NAN_ALPHA,
    V15TraceHubConfig,
    V15ZeroSyncTraceHub,
    v15_trace_hub_context,
)


def _find_clip_frob_class() -> type:
    return next(
        cls
        for cls in vars(omni_mod).values()
        if isinstance(cls, type) and "_clip_frob" in vars(cls)
    )


# ---------------------------------------------------------------------------
# AUDIT-32: Scale-Invariant FP64 Frobenius Clipping
# ---------------------------------------------------------------------------


def test_audit32_frobenius_clip_preserves_direction_on_extreme_fp32_and_fp64() -> None:
    """Exact Astra T32 counterexample (`2**70`) plus extreme FP32/FP64/tiny scales."""
    cls = _find_clip_frob_class()

    # Exact Astra Turn-1 T32 witness: previously overflowed (2**70)^2 in FP32 -> returned 0.0!
    w_t32 = torch.tensor([[2.0**70]], dtype=torch.float32)
    res_t32 = cls._clip_frob(SimpleNamespace(w_max=1.0), w_t32)
    assert res_t32.dtype == torch.float32
    assert float(res_t32.item()) == 1.0

    # Multi-element extreme FP32 near FLT_MAX (1.8e38^2 + 2.4e38^2 = 9e76 >> FLT_MAX!)
    w_big32 = torch.tensor([[1.8e38, -2.4e38]], dtype=torch.float32)
    res_big32 = cls._clip_frob(SimpleNamespace(w_max=1.0), w_big32)
    assert res_big32.dtype == torch.float32
    torch.testing.assert_close(
        res_big32,
        torch.tensor([[0.6, -0.8]], dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    # Extreme FP64 near DBL_MAX (m * norm_u would overflow FP64 if unscaled!)
    w_big64 = torch.tensor([[1.0e308, 1.0e308]], dtype=torch.float64)
    res_big64 = cls._clip_frob(SimpleNamespace(w_max=1.0), w_big64)
    assert res_big64.dtype == torch.float64
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    torch.testing.assert_close(
        res_big64,
        torch.tensor([[inv_sqrt2, inv_sqrt2]], dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Tiny scale below 1e-12: clips accurately instead of being drowned by clamp_min(1e-12)
    w_tiny = torch.tensor([[3.0e-30, 4.0e-30]], dtype=torch.float32)
    res_tiny = cls._clip_frob(SimpleNamespace(w_max=1.0e-30), w_tiny)
    assert res_tiny.dtype == torch.float32
    torch.testing.assert_close(
        res_tiny,
        torch.tensor([[0.6e-30, 0.8e-30]], dtype=torch.float32),
        rtol=1e-6,
        atol=0.0,
    )


def test_audit32_frobenius_clip_identity_edge_cases_and_gradcheck() -> None:
    """Verify 0-ULP interior identity, empty/zero/NaN/Inf handling, and exact FP64 gradcheck."""
    cls = _find_clip_frob_class()

    # Interior (||w||_F <= w_max): literal 0-ULP bit-exact identity
    w_in = torch.tensor([[0.3, -0.4], [0.1, 0.2]], dtype=torch.float32)
    res_in = cls._clip_frob(SimpleNamespace(w_max=1.0), w_in)
    assert torch.equal(res_in, w_in)

    # Empty & zero & w_max=0
    w_empty = torch.empty((0, 4), dtype=torch.float32)
    assert torch.equal(cls._clip_frob(SimpleNamespace(w_max=1.0), w_empty), w_empty)
    w_zero = torch.zeros((2, 2), dtype=torch.float32, requires_grad=True)
    out_zero = cls._clip_frob(SimpleNamespace(w_max=1.0), w_zero)
    out_zero.sum().backward()
    assert torch.equal(out_zero.detach(), torch.zeros_like(w_zero))
    assert w_zero.grad is not None and torch.equal(w_zero.grad, torch.ones_like(w_zero))

    w_pos = torch.tensor([[0.5, -0.5]], dtype=torch.float32)
    assert torch.equal(cls._clip_frob(SimpleNamespace(w_max=0.0), w_pos), torch.zeros_like(w_pos))

    # Non-finite inputs must propagate non-finiteness rather than collapsing silently to 0
    w_nan = torch.tensor([[float("nan"), 2.0]], dtype=torch.float32)
    assert torch.isnan(cls._clip_frob(SimpleNamespace(w_max=1.0), w_nan)).any()
    w_inf = torch.tensor([[1.0, float("inf")]], dtype=torch.float32)
    assert not torch.isfinite(cls._clip_frob(SimpleNamespace(w_max=1.0), w_inf)).all()

    # Exact FP64 gradcheck: interior, exterior, and max-entry tie (|w_0| == |w_1|)
    for init_vals in ([[0.2, 0.3]], [[2.0, 3.0]], [[2.0, -2.0]]):
        w_gc = torch.tensor(init_vals, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda x: cls._clip_frob(SimpleNamespace(w_max=1.0), x),
            (w_gc,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )


def test_audit32_frobenius_clip_zero_sync_static_and_dynamic() -> None:
    """Verify `_clip_frob` introduces 0 static and 0 dynamic host syncs."""
    cls = _find_clip_frob_class()
    src_lines, start_line = inspect.getsourcelines(cls._clip_frob)
    end_line = start_line + len(src_lines) - 1
    omni_path = Path(omni_mod.__file__)
    clip_findings = [
        f for f in scan_file_for_hidden_syncs(omni_path) if start_line <= f.line <= end_line
    ]
    assert clip_findings == [], f"Unexpected static sync findings in _clip_frob: {clip_findings}"

    w = torch.tensor([[2.0**70, -(2.0**69)]], dtype=torch.float32)

    def _forbidden_item(self: torch.Tensor) -> float:
        raise AssertionError("Forbidden Tensor.item() host sync inside _clip_frob")

    with patch.object(torch.Tensor, "item", _forbidden_item):
        out = cls._clip_frob(SimpleNamespace(w_max=1.0), w)
    assert out.shape == w.shape
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# AUDIT-35: Zero-Sync PanelAlignedKwarg Validation & Unwrapping
# ---------------------------------------------------------------------------


def test_audit35_panel_aligned_zero_static_and_dynamic_syncs() -> None:
    """Confirm 0 `.item()` syncs statically AND dynamically across init/unwrap/slice/gather."""
    ar_path = Path(ar.__file__)
    init_lines, init_start = inspect.getsourcelines(ar.PanelAlignedKwarg)
    val_lines, val_start = inspect.getsourcelines(ar._validate_and_unwrap_panel_aligned)
    slice_lines, slice_start = inspect.getsourcelines(ar._slice_panel_tree)
    gather_lines, gather_start = inspect.getsourcelines(ar._gather_prefix_tree)
    ranges = [
        (init_start, init_start + len(init_lines) - 1),
        (val_start, val_start + len(val_lines) - 1),
        (slice_start, slice_start + len(slice_lines) - 1),
        (gather_start, gather_start + len(gather_lines) - 1),
    ]
    all_findings = scan_file_for_hidden_syncs(ar_path)
    bad_findings = [f for f in all_findings if any(lo <= f.line <= hi for lo, hi in ranges)]
    assert bad_findings == [], f"Unexpected static sync findings: {bad_findings}"

    # Hard-ban Tensor.item() AND run under ExtremeFunctionProfiler HiddenSyncGuard!
    x = torch.randn((1, 2, 2, 4), dtype=torch.float32)
    col_idx = torch.tensor([0, 1], dtype=torch.long)
    flat_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    prof = ExtremeFunctionProfiler(
        ExtremeProfilerConfig(
            mode="extreme",
            detect_hidden_syncs=True,
            flag_cpu_sync_ops_as_cuda_risk=True,
        )
    )

    def _forbidden_item(self: torch.Tensor) -> float:
        raise AssertionError("Forbidden Tensor.item() host sync in PanelAlignedKwarg path")

    with (
        HiddenSyncGuard(prof),
        prof.span("audit35_panel_aligned_hotpath", subsystem="forward"),
        patch.object(torch.Tensor, "item", _forbidden_item),
    ):
        pak = ar.PanelAlignedKwarg(x)
        unwrapped = ar._validate_and_unwrap_panel_aligned(pak, b=1, t=2, n=2, invariant_cols=True)
        unwrapped_tree = ar._unwrap_panel_aligned_tree(
            {"bias": pak}, b=1, t=2, n=2, invariant_cols=True
        )
        sliced_asset = ar._slice_asset_tree(
            ar.PanelAlignedKwarg(torch.randn((1, 1, 2, 4), dtype=torch.float32)),
            col_idx,
            2,
            strict_kwargs=True,
        )
        sliced_panel = ar._slice_panel_tree(
            pak, col_idx, b=1, t=2, n=2, orig_ndim=4, invariant_cols=True
        )
        gathered = ar._gather_prefix_tree(
            pak,
            b=1,
            t=2,
            n=2,
            orig_ndim=4,
            invariant_cols=True,
            b_idx=0,
            t_len=2,
            elig_col_t=col_idx,
            src_flat_t=flat_idx,
            dst_flat_t=flat_idx,
            k_el=2,
        )

    assert len(prof._sync_events) == 0, f"Detected hidden sync events: {prof._sync_events}"
    assert torch.equal(unwrapped, x)
    assert torch.equal(unwrapped_tree["bias"], x)
    assert sliced_asset.shape == (1, 1, 2, 4)
    assert torch.equal(sliced_panel, x)
    assert torch.equal(gathered, x)


def test_audit35_panel_aligned_preserves_fail_closed_cpu_and_deferred_capture_latch() -> None:
    """Non-finite payloads fail closed on CPU with 0 `.item()` syncs & latch bits in capture."""

    def _forbidden_item(self: torch.Tensor) -> float:
        raise AssertionError("Forbidden Tensor.item() host sync during fail-closed check")

    with patch.object(torch.Tensor, "item", _forbidden_item):
        # 1. Init rejects NaN, +Inf, -Inf, and complex NaN on CPU with 0 `.item()` syncs
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="NON-FINITE PanelAlignedKwarg"):
                ar.PanelAlignedKwarg(torch.full((1, 2, 2, 4), bad_val, dtype=torch.float32))
        bad_complex = torch.complex(
            torch.ones((1, 2, 2, 2), dtype=torch.float32),
            torch.full((1, 2, 2, 2), float("nan"), dtype=torch.float32),
        )
        with pytest.raises(ValueError, match="NON-FINITE PanelAlignedKwarg"):
            ar.PanelAlignedKwarg(bad_complex)

        # 2. Reduced precision still fails closed
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            ar.PanelAlignedKwarg(torch.zeros((1, 2, 2, 4), dtype=torch.bfloat16))

        # 3. Post-init in-place NaN mutation fails closed on CPU unwrap with 0 `.item()` syncs
        mut_t = torch.zeros((1, 2, 2, 4), dtype=torch.float32)
        pak_mut = ar.PanelAlignedKwarg(mut_t)
        mut_t[0, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="NON-FINITE PanelAlignedKwarg"):
            ar._validate_and_unwrap_panel_aligned(pak_mut, b=1, t=2, n=2, invariant_cols=True)

        # 4. Zero-sync deferred error latch via out_err_flag (0 `.item()` syncs, sets bit 1)
        err_flag = torch.zeros((1,), dtype=torch.int32)
        out_mut = ar._validate_and_unwrap_panel_aligned(
            pak_mut, b=1, t=2, n=2, invariant_cols=True, out_err_flag=err_flag
        )
        assert out_mut is mut_t

        # 5. Simulated CUDA Graph capture suppresses eager sync EVEN IF check_finite=True
        #    and latches BIT_NAN_ALPHA into V15ZeroSyncTraceHub with 0 `.item()` syncs!
        hub = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device="cpu")
        with (
            v15_trace_hub_context(hub),
            patch.object(ar, "_is_cuda_capturing", return_value=True),
        ):
            out_cap = ar._validate_and_unwrap_panel_aligned(
                pak_mut, b=1, t=2, n=2, invariant_cols=True, check_finite=True
            )
            assert out_cap is mut_t

    assert int(err_flag.item()) == 1
    assert hub._step_fault_bits_i64 is not None
    assert bool(int(hub._step_fault_bits_i64.item()) & BIT_NAN_ALPHA)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph T35")
def test_audit35_panel_aligned_cuda_graph_capture_replay() -> None:
    """Exact Astra Turn-1 T35: `_validate_and_unwrap_panel_aligned` captures in CUDAGraph."""
    x = torch.ones((1, 2, 2, 4), dtype=torch.float32, device="cuda")
    pak = ar.PanelAlignedKwarg(x)
    col_idx = torch.tensor([0, 1], dtype=torch.long, device="cuda")

    # Warmup
    _ = ar._validate_and_unwrap_panel_aligned(pak, b=1, t=2, n=2, invariant_cols=True)
    _ = ar._slice_panel_tree(pak, col_idx, b=1, t=2, n=2, orig_ndim=4, invariant_cols=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_u = ar._validate_and_unwrap_panel_aligned(pak, b=1, t=2, n=2, invariant_cols=True)
        out_s = ar._slice_panel_tree(pak, col_idx, b=1, t=2, n=2, orig_ndim=4, invariant_cols=True)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_u, x)
    assert torch.equal(out_s, x)

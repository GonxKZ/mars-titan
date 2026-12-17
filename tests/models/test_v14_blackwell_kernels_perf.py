"""Comprehensive strict-IEEE-FP32 parity, lazy-prefetch, and Blackwell perf tests (V14).

Covers all 5 deliverables for Blackwell `sm_120` (RTX PRO 6000) & `sm_121` (DGX GB10):
  1. Lazy `AsyncSessionPrefetcher` / `iter_sessions_h2d` streaming (zero `list(sessions)` RAM dump).
  2. Zero-copy 2D-strided `hw_pt1_huber_update` (`fused_pt1_huber_gate_update`) across broadcast
     patterns (`[N, 1]`, `[1, D]`, scalar, `[N, D]`, 3D `[B, T, D]`, non-contiguous views).
  3. Multi-row CTA + register-recompute `h_hat` + split-N Kahan `dgamma` `k4_rmsnorm_silu_gate`
     with bucketed `n_rows_bucket` autotune keys and strict FP32 vs FP64 parity (`max_abs < 1e-5`).
  4. Tiled `k6_rmsnorm_fp32` up to `dim <= 8192` covering V14 `physics_dim=2,135` & TabM
     `in_norm (dim=4,318)` natively in Triton (proving zero PyTorch fallback via `KernelMonitor`).
  5. Fused L2-aware `bk_zscore_clip` (`fused_cross_sectional_zscore_clip`) for narrow & wide V14
     (`F=2,135`) tensors across `N in {810, 4158, 5500, 9854}` on both 1-launch and 2-launch paths.
  6. `native/CMakeLists.txt` explicit Blackwell SASS targets (`89-real;120-real;121-real`).
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from mars_titan.models.mmarrs import blackwell_fp32_kernels_v2 as bkv2
from mars_titan.models.mmarrs import blackwell_kernels as bk
from mars_titan.models.mmarrs import hardware_blackwell as hw
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.training.campaign_v13 import kernel_gate as kg

_HAS_CUDA_TRITON = bool(torch.cuda.is_available() and bkv2._HAS_TRITON and bk._HAS_TRITON)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _enforce_strict_fp32() -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False


def _cuda_dev() -> torch.device:
    if not _HAS_CUDA_TRITON:
        pytest.skip("CUDA + Triton required")
    _enforce_strict_fp32()
    return torch.device("cuda:0")


# ---------------------------------------------------------------------------
# 1. Lazy AsyncSessionPrefetcher & iter_sessions_h2d streaming tests
# ---------------------------------------------------------------------------


class _LazyReiterableSessions:
    """Re-iterable session container without `__len__`, mimicking PrefetchSessions."""

    def __init__(self, n_items: int, shape: tuple[int, int] = (32, 16)) -> None:
        self.n_items = n_items
        self.shape = shape
        self.produced = 0
        self.iter_calls = 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.iter_calls += 1
        for i in range(self.n_items):
            self.produced += 1
            yield {
                "x": torch.full(self.shape, float(i + 1), dtype=torch.float32),
                "day_int": 20200101 + i,
            }


def test_async_session_prefetcher_lazy_cpu_never_materializes_generator() -> None:
    """`AsyncSessionPrefetcher` streams lazily on CPU without calling `list(sessions)`."""
    produced = 0

    def _gen() -> Iterator[dict[str, Any]]:
        nonlocal produced
        for i in range(500):
            produced += 1
            if produced > 4:
                raise AssertionError(f"Generator eagerly materialized! produced={produced}")
            yield {"x": torch.full((16, 8), float(i), dtype=torch.float32), "idx": i}

    prefetcher = hw.AsyncSessionPrefetcher(_gen(), torch.device("cpu"))
    # __init__ MUST NOT touch the generator at all
    assert produced == 0

    it = iter(prefetcher)
    b0 = next(it)
    assert produced == 1 and b0["idx"] == 0 and float(b0["x"][0, 0]) == 0.0
    b1 = next(it)
    assert produced == 2 and b1["idx"] == 1 and float(b1["x"][0, 0]) == 1.0
    it.close()
    assert produced == 2


def test_async_session_prefetcher_empty_and_reiterable_cpu() -> None:
    """Handles empty iterables cleanly and supports multiple passes over re-iterable sources."""
    empty_p = hw.AsyncSessionPrefetcher(iter(()), torch.device("cpu"))
    assert list(empty_p) == []

    src = _LazyReiterableSessions(n_items=5, shape=(8, 4))
    p = hw.AsyncSessionPrefetcher(src, torch.device("cpu"))
    assert src.produced == 0
    first_pass = list(p)
    second_pass = list(p)
    assert len(first_pass) == 5 and len(second_pass) == 5
    assert src.iter_calls == 2 and src.produced == 10
    for i, (a, b) in enumerate(zip(first_pass, second_pass, strict=True)):
        assert a["day_int"] == 20200101 + i
        assert torch.equal(a["x"], b["x"])


@pytest.mark.cuda
@pytest.mark.parametrize("use_pinned", [True, False])
def test_async_session_prefetcher_lazy_cuda_double_buffered(use_pinned: bool) -> None:
    """On CUDA, `AsyncSessionPrefetcher` streams with lookahead <= 1 (never eager `list()`)."""
    dev = _cuda_dev()
    produced = 0

    def _gen() -> Iterator[dict[str, Any]]:
        nonlocal produced
        for i in range(500):
            produced += 1
            if produced > 5:
                raise AssertionError(f"Generator eagerly materialized on CUDA! produced={produced}")
            # Variable N_t across sessions exercises monotonic 1.25x pinned slab growth
            n_rows = 32 + i * 17
            yield {
                "x": torch.full((n_rows, 64), float(i + 1), dtype=torch.float32),
                "meta": f"day_{i}",
            }

    prefetcher = hw.AsyncSessionPrefetcher(_gen(), dev, use_pinned=use_pinned)
    assert produced == 0

    it = iter(prefetcher)
    out = list(itertools.islice(it, 3))
    # With double-buffered lookahead=1, consuming 3 items pulls at most 4 items (never 500!)
    assert 3 <= produced <= 4
    it.close()
    assert produced <= 4

    for i, batch in enumerate(out):
        assert batch["x"].is_cuda
        assert batch["x"].shape == (32 + i * 17, 64)
        assert batch["meta"] == f"day_{i}"
        expected = torch.full((32 + i * 17, 64), float(i + 1), device=dev, dtype=torch.float32)
        assert torch.equal(batch["x"], expected)

    # Empty generator on CUDA must not fail
    assert list(hw.iter_sessions_h2d(iter(()), dev, use_pinned=use_pinned)) == []

    # Re-iterable custom iterable streams full contents accurately across 2 epochs
    src = _LazyReiterableSessions(n_items=6, shape=(64, 32))
    assert src.produced == 0
    for _epoch in range(2):
        got = list(hw.iter_sessions_h2d(src, dev, use_pinned=use_pinned))
        assert len(got) == 6
        for i, b in enumerate(got):
            assert b["x"].is_cuda and b["day_int"] == 20200101 + i
            assert float(b["x"][0, 0].item()) == float(i + 1)
    assert src.iter_calls == 2 and src.produced == 12


# ---------------------------------------------------------------------------
# 2. hw_pt1_huber_update zero-copy strided Triton kernel parity tests
# ---------------------------------------------------------------------------


def test_pt1_gate_2d_strided_zero_copy_views() -> None:
    """`_pt1_gate_2d_strided` avoids `.expand_as().contiguous()` copies on all common shapes."""
    n, d = 4158, 384
    for gate, want_strides in (
        (torch.randn(n, 1), (1, 0)),
        (torch.randn(1, d), (0, 1)),
        (torch.tensor(0.25), (0, 0)),
        (torch.randn(n, d), (d, 1)),
    ):
        base, sn, sd = hw._pt1_gate_2d_strided(gate, (n, d), n, d)
        assert base.data_ptr() == gate.data_ptr(), "Unexpected tensor copy!"
        assert (sn, sd) == want_strides


@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape,gate_mode",
    [
        ((810, 256), "row"),
        ((4158, 384), "row"),
        ((5500, 512), "row"),
        ((9854, 512), "row"),
        ((4158, 1024), "col"),
        ((810, 384), "scalar"),
        ((810, 256), "full"),
        ((17, 13, 64), "row3d"),
        ((257, 333), "noncontig"),
    ],
)
def test_cuda_hw_pt1_huber_update_fp32_fp64_parity_and_zero_sync(
    shape: tuple[int, ...], gate_mode: str
) -> None:
    """`hw_pt1_huber_update` matches FP64/FP32 PyTorch ref `< 1e-5` with 0 syncs."""
    dev = _cuda_dev()
    torch.manual_seed(101)
    if gate_mode == "noncontig":
        s = torch.randn(shape[0] * 2, shape[1] * 2, device=dev)[::2, ::2]
        m = torch.randn(shape[0] * 2, shape[1] * 2, device=dev)[::2, ::2]
        e = torch.randn(shape[0] * 2, shape[1] * 2, device=dev)[::2, ::2] * 2.5
        a = torch.sigmoid(torch.randn(shape[0] * 2, 1, device=dev))[::2, :] * 0.5
        et = torch.sigmoid(torch.randn(1, shape[1] * 2, device=dev))[:, ::2] * 0.5
        th = torch.tensor(0.2, device=dev)
    else:
        s = torch.randn(shape, device=dev, dtype=torch.float32)
        m = torch.randn(shape, device=dev, dtype=torch.float32)
        e = torch.randn(shape, device=dev, dtype=torch.float32) * 2.5
        if gate_mode == "row":
            a = torch.sigmoid(torch.randn(shape[0], 1, device=dev)) * 0.5
            et = torch.sigmoid(torch.randn(shape[0], 1, device=dev)) * 0.5
            th = torch.sigmoid(torch.randn(shape[0], 1, device=dev)) * 0.5
        elif gate_mode == "col":
            a = torch.sigmoid(torch.randn(1, shape[1], device=dev)) * 0.5
            et = torch.sigmoid(torch.randn(1, shape[1], device=dev)) * 0.5
            th = torch.sigmoid(torch.randn(1, shape[1], device=dev)) * 0.5
        elif gate_mode == "scalar":
            a = torch.tensor(0.15, device=dev)
            et = torch.tensor(0.75, device=dev)
            th = torch.tensor(0.10, device=dev)
        elif gate_mode == "row3d":
            a = torch.sigmoid(torch.randn(shape[0], shape[1], 1, device=dev)) * 0.5
            et = torch.sigmoid(torch.randn(shape[0], shape[1], 1, device=dev)) * 0.5
            th = torch.sigmoid(torch.randn(1, 1, shape[2], device=dev)) * 0.5
        else:
            a = torch.sigmoid(torch.randn(shape, device=dev)) * 0.5
            et = torch.sigmoid(torch.randn(shape, device=dev)) * 0.5
            th = torch.sigmoid(torch.randn(shape, device=dev)) * 0.5

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        s_tri, m_tri = hw.fused_pt1_huber_gate_update(
            s, m, e, a, et, th, huber_delta=1.0, use_triton=True
        )
    assert guard.total_syncs == 0
    s_ref64, m_ref64 = hw.fused_pt1_huber_gate_update(
        s.double(),
        m.double(),
        e.double(),
        a.double(),
        et.double(),
        th.double(),
        huber_delta=1.0,
        use_triton=False,
    )
    assert float((s_tri.double() - s_ref64).abs().max().item()) < 1e-5
    assert float((m_tri.double() - m_ref64).abs().max().item()) < 1e-5

    # Also verify FP64 Triton exactness (< 1e-12) on small shapes
    if s.numel() <= 300_000:
        s_tri64, m_tri64 = hw.fused_pt1_huber_gate_update(
            s.double(),
            m.double(),
            e.double(),
            a.double(),
            et.double(),
            th.double(),
            huber_delta=1.0,
            use_triton=True,
        )
        assert float((s_tri64 - s_ref64).abs().max().item()) < 1e-12
        assert float((m_tri64 - m_ref64).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# 3. k4_rmsnorm_silu_gate multi-row CTA + reg recompute + split-N Kahan dgamma
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize(
    "n_rows,dim",
    [
        (810, 256),
        (4158, 384),
        (4158, 1024),
        (5500, 1024),
        (9854, 1024),
        (257, 769),
    ],
)
def test_cuda_k4_rmsnorm_silu_gate_v14_parity_determinism_and_no_hhat(
    n_rows: int, dim: int
) -> None:
    """`k4` fwd + bwd matches FP64 `< 1e-5`, skips `h_hat` HBM write, 0 syncs, deterministic."""
    dev = _cuda_dev()
    # Autotune keys must include n_rows bucketing alongside dim
    assert "n_rows_bucket" in bkv2._rmsnorm_silu_gate_fwd_autotuned.keys
    assert "dim" in bkv2._rmsnorm_silu_gate_fwd_autotuned.keys
    assert "n_rows_bucket" in bkv2._rmsnorm_silu_gate_bwd_autotuned.keys

    torch.manual_seed(202 + n_rows + dim)
    g = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)
    u = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)
    gam = torch.randn(dim, device=dev, dtype=torch.float32)
    dy = torch.randn(n_rows, dim, device=dev, dtype=torch.float32) / (float(n_rows) ** 0.5)

    # Verify h_hat is NOT materialized in HBM (register recompute saves 33% HBM + VRAM)
    _, h_hat_saved, rstd_saved = bkv2._launch_rmsnorm_silu_gate_fwd(
        g, u, gam, eps=1e-6, save_bwd=True, use_triton=True
    )
    assert h_hat_saved.numel() == 0 and rstd_saved.shape == (n_rows,)

    # FP64 ground truth
    g64 = g.double().requires_grad_(True)
    u64 = u.double().requires_grad_(True)
    gam64 = gam.double().requires_grad_(True)
    h64 = torch.nn.functional.silu(g64) * u64
    y64 = h64 * torch.rsqrt((h64 * h64).mean(dim=-1, keepdim=True) + 1e-6) * gam64
    y64.backward(dy.double())

    def _run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gi = g.detach().clone().requires_grad_(True)
        ui = u.detach().clone().requires_grad_(True)
        gami = gam.detach().clone().requires_grad_(True)
        y = bkv2.fused_rmsnorm_silu_gate(gi, ui, gami, eps=1e-6, use_triton=True)
        y.backward(dy)
        assert gi.grad is not None and ui.grad is not None and gami.grad is not None
        return y.detach(), gi.grad, ui.grad, gami.grad

    # Warmup autotune once before ZeroSync guard
    _run()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        y1, dg1, du1, dgam1 = _run()
    assert guard.total_syncs == 0
    y2, dg2, du2, dgam2 = _run()

    # Exact bit-for-bit determinism across runs
    assert torch.equal(y1, y2)
    assert torch.equal(dg1, dg2)
    assert torch.equal(du1, du2)
    assert torch.equal(dgam1, dgam2)

    assert g64.grad is not None and u64.grad is not None and gam64.grad is not None
    assert float((y1.double() - y64.detach()).abs().max().item()) < 1e-5
    assert float((dg1.double() - g64.grad).abs().max().item()) < 1e-5
    assert float((du1.double() - u64.grad).abs().max().item()) < 1e-5
    assert float((dgam1.double() - gam64.grad).abs().max().item()) < 1e-5

    # Also verify gate-only requires_grad (kernel_gate pattern, need_dup=False, need_dgamma=False)
    gi_only = g.detach().clone().requires_grad_(True)
    y_only = bkv2.fused_rmsnorm_silu_gate(gi_only, u, gam, eps=1e-6, use_triton=True)
    y_only.backward(dy)
    assert gi_only.grad is not None
    assert float((gi_only.grad.double() - g64.grad).abs().max().item()) < 1e-5


@pytest.mark.cuda
@pytest.mark.parametrize("n_rows,dim", [(1, 1), (17, 1), (1, 16)])
def test_cuda_k4_rmsnorm_silu_gate_unit_dim_and_unit_row_regression(n_rows: int, dim: int) -> None:
    """Regression #994: Triton 3.x `constexpr(1)` on `dim==1` / `n_rows==1` must not crash."""
    dev = _cuda_dev()
    torch.manual_seed(994 + n_rows * 31 + dim)
    g = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)
    u = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)
    gam = torch.randn(dim, device=dev, dtype=torch.float32)
    dy = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)

    g64 = g.double().requires_grad_(True)
    u64 = u.double().requires_grad_(True)
    gam64 = gam.double().requires_grad_(True)
    h64 = torch.nn.functional.silu(g64) * u64
    y64 = h64 * torch.rsqrt((h64 * h64).mean(dim=-1, keepdim=True) + 1e-6) * gam64
    y64.backward(dy.double())

    gi = g.clone().requires_grad_(True)
    ui = u.clone().requires_grad_(True)
    gami = gam.clone().requires_grad_(True)
    yt = bkv2.fused_rmsnorm_silu_gate(gi, ui, gami, eps=1e-6, use_triton=True)
    yt.backward(dy)

    assert gi.grad is not None and ui.grad is not None and gami.grad is not None
    assert g64.grad is not None and u64.grad is not None and gam64.grad is not None
    assert float((yt.detach().double() - y64.detach()).abs().max().item()) < 1e-5
    assert float((gi.grad.double() - g64.grad).abs().max().item()) < 1e-5
    assert float((ui.grad.double() - u64.grad).abs().max().item()) < 1e-5
    assert float((gami.grad.double() - gam64.grad).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. k6_rmsnorm_fp32 extended up to dim <= 8192 (V14 TabM in_norm D=4,318)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize(
    "n_rows,dim",
    [
        (810, 256),
        (4158, 384),
        (4158, 1024),
        (4158, 2135),
        (4158, 4318),
        (5500, 4318),
        (9854, 4318),
        (128, 8192),
    ],
)
def test_cuda_k6_rmsnorm_fp32_wide_v14_parity_and_native_triton_launch(
    n_rows: int, dim: int
) -> None:
    """`k6` runs natively on Triton up to `dim=8192` (incl. `D=2135, 4318`) with `< 1e-5` parity."""
    dev = _cuda_dev()
    torch.manual_seed(303 + n_rows + dim)
    x = torch.randn(n_rows, dim, device=dev, dtype=torch.float32)
    gam = torch.randn(dim, device=dev, dtype=torch.float32)
    dy = torch.randn(n_rows, dim, device=dev, dtype=torch.float32) / (float(n_rows) ** 0.5)

    x64 = x.double().requires_grad_(True)
    gam64 = gam.double().requires_grad_(True)
    y64 = x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-6) * gam64
    y64.backward(dy.double())

    monitor = kg.KernelMonitor()
    with monitor, ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        xi = x.detach().clone().requires_grad_(True)
        gami = gam.detach().clone().requires_grad_(True)
        y = bkv2.fused_rmsnorm_fp32(xi, gami, eps=1e-6, use_triton=True)
        y.backward(dy)

    assert guard.total_syncs == 0
    # Proves zero PyTorch fallback even at D=2135, 4318, 8192!
    assert monitor.launches("k6_rmsnorm_fp32") >= 2
    assert xi.grad is not None and gami.grad is not None
    assert x64.grad is not None and gam64.grad is not None
    assert float((y.double() - y64.detach()).abs().max().item()) < 1e-5
    assert float((xi.grad.double() - x64.grad).abs().max().item()) < 1e-5
    assert float((gami.grad.double() - gam64.grad).abs().max().item()) < 1e-5


@pytest.mark.cuda
def test_cuda_k6_rmsnorm_tiled_adversarial_overflow_and_nan_safety() -> None:
    """Tiled `k6` (`dim=4318`) remains overflow-proof & NaN-safe matching FP64 reference."""
    dev = _cuda_dev()
    dim = 4318
    x = torch.randn(16, dim, device=dev, dtype=torch.float32)
    x[0, :] = 0.0
    x[1, :] = 1e30
    x[2, :] = -1e30
    x[3, 5] = float("nan")
    x[4, 2500] = float("inf")
    x[5, 4317] = -1e25
    gam = torch.randn(dim, device=dev, dtype=torch.float32)
    dy = torch.randn(16, dim, device=dev, dtype=torch.float32) * 0.1

    xi = x.clone().requires_grad_(True)
    gi = gam.clone().requires_grad_(True)
    y_tri = bkv2.fused_rmsnorm_fp32(xi, gi, eps=1e-6, use_triton=True)
    y_tri.backward(dy)

    xr = x.clone().requires_grad_(True)
    gr = gam.clone().requires_grad_(True)
    y_ref = bkv2.fused_rmsnorm_fp32(xr, gr, eps=1e-6, use_triton=False)
    y_ref.backward(dy)

    assert torch.isfinite(y_tri).all()
    assert xi.grad is not None and torch.isfinite(xi.grad).all()
    assert gi.grad is not None and torch.isfinite(gi.grad).all()
    assert xr.grad is not None and gr.grad is not None
    assert float((y_tri.detach() - y_ref.detach()).abs().max().item()) < 1e-5
    assert float((xi.grad - xr.grad).abs().max().item()) < 1e-5
    assert float((gi.grad - gr.grad).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 5. bk_zscore_clip L2-aware + wide V14 (F=2,135) tests
# ---------------------------------------------------------------------------


def test_zscore_split_params_avoids_over_splitting_l2_and_wide_v14() -> None:
    """L2-resident small tensors use 1-launch; 4158x256 caps splits <= 8; wide V14 fits GB10."""
    # Small <= 2 MiB or N <= 1024: strictly 1 launch on BOTH sm_121 and sm_120
    assert bk._zscore_split_params(810, 256, torch.float32, sm_count=48)[2] == 1
    assert bk._zscore_split_params(810, 256, torch.float32, sm_count=188)[2] == 1
    # Medium L2-resident (<= 32 MiB): capped at <= 8 splits (2 fused launches, no merge launch)
    assert bk._zscore_split_params(4158, 256, torch.float32, sm_count=48)[2] <= 8
    assert bk._zscore_split_params(4158, 256, torch.float32, sm_count=188)[2] <= 8
    # Wide V14 F=2135 (67 tiles >= 48 SMs on GB10 -> 1 launch; 3 fused splits on sm_120 188 SMs)
    assert bk._zscore_split_params(4158, 2135, torch.float32, sm_count=48)[2] == 1
    assert bk._zscore_split_params(9854, 2135, torch.float32, sm_count=48)[2] == 1
    assert bk._zscore_split_params(9854, 2135, torch.float32, sm_count=188)[2] == 3


@pytest.mark.cuda
@pytest.mark.parametrize(
    "n_rows,n_cols",
    [
        (810, 256),
        (4158, 256),
        (4158, 384),
        (4158, 1024),
        (4158, 2135),
        (5500, 2135),
        (9854, 2135),
    ],
)
def test_cuda_bk_zscore_clip_v14_parity_zero_sync_and_split_path(n_rows: int, n_cols: int) -> None:
    """`bk_zscore_clip` matches FP64 ref `< 1e-5` across V14 shapes & both 1-launch/2-launch."""
    dev = _cuda_dev()
    torch.manual_seed(404 + n_rows + n_cols)
    x = torch.randn(n_rows, n_cols, device=dev, dtype=torch.float32)
    x.view(-1)[0] = 500.0
    x.view(-1)[-1] = -500.0
    dy = torch.randn(n_rows, n_cols, device=dev, dtype=torch.float32)

    x64 = x.double().requires_grad_(True)
    mean64 = x64.mean(dim=0, keepdim=True)
    cent64 = x64 - mean64
    var64 = (cent64 * cent64).mean(dim=0, keepdim=True)
    y64 = torch.clamp(cent64 * torch.rsqrt(var64 + 1e-6), min=-8.0, max=8.0)
    y64.backward(dy.double())

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        xi = x.detach().clone().requires_grad_(True)
        y_tri = bk.fused_cross_sectional_zscore_clip(xi, 8.0, 1e-6, use_triton=True)
        y_tri.backward(dy)
    assert guard.total_syncs == 0
    assert xi.grad is not None and x64.grad is not None
    assert float((y_tri.detach().double() - y64.detach()).abs().max().item()) < 1e-5
    assert float((xi.grad.double() - x64.grad).abs().max().item()) < 1e-5

    # Exercise fused 2-launch split+merge_apply path explicitly on wide V14 (simulating sm_120 188)
    if n_rows == 9854 and n_cols == 2135:
        prev = bk._ZSCORE_DEVICE_SM_CACHE.get(0)
        try:
            bk._ZSCORE_DEVICE_SM_CACHE[0] = 188
            xs = x.detach().clone().requires_grad_(True)
            ys = bk.fused_cross_sectional_zscore_clip(xs, 8.0, 1e-6, use_triton=True)
            ys.backward(dy)
            assert xs.grad is not None
            assert float((ys.detach().double() - y64.detach()).abs().max().item()) < 1e-5
            assert float((xs.grad.double() - x64.grad).abs().max().item()) < 1e-5
        finally:
            if prev is None:
                bk._ZSCORE_DEVICE_SM_CACHE.pop(0, None)
            else:
                bk._ZSCORE_DEVICE_SM_CACHE[0] = prev


@pytest.mark.cuda
def test_cuda_bk_zscore_clip_fp64_cancellation_resistance() -> None:
    """FP64 Triton Welford avoids catastrophic cancellation on `1e7 + 1e-2 * N(0,1)`."""
    dev = _cuda_dev()
    torch.manual_seed(505)
    x = torch.full((256, 64), 1.0e7, device=dev, dtype=torch.float64) + (
        torch.randn(256, 64, device=dev, dtype=torch.float64) * 1.0e-2
    )
    y_tri = bk.fused_cross_sectional_zscore_clip(x, 8.0, 1e-12, use_triton=True)
    y_ref = bk.fused_cross_sectional_zscore_clip(x, 8.0, 1e-12, use_triton=False)
    assert torch.isfinite(y_tri).all()
    # Condition number of z-score for mean=1e7, std=1e-2 is 1e9: 1 ULP of 1e7 (~1.86e-9) / 1e-2
    # gives ~2e-7 floor across different FP64 summation trees (vs O(1)/NaN for naive E[x^2]-E[x]^2).
    assert float((y_tri - y_ref).abs().max().item()) < 2e-6


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(1, 1), (1, 16), (1, 256), (17, 1)])
def test_cuda_bk_zscore_clip_unit_row_and_unit_col_regression(shape: tuple[int, int]) -> None:
    """Regression #994: Triton 3.x `constexpr(1)` on `n_rows==1` / `n_cols==1` fwd+bwd."""
    dev = _cuda_dev()
    torch.manual_seed(996 + shape[0] * 17 + shape[1])
    x = torch.randn(shape, device=dev, dtype=torch.float32)
    dy = torch.randn(shape, device=dev, dtype=torch.float32)

    xi = x.clone().requires_grad_(True)
    yt = bk.fused_cross_sectional_zscore_clip(xi, 8.0, 1e-6, use_triton=True)
    yt.backward(dy)

    xr = x.clone().requires_grad_(True)
    yr = bk.fused_cross_sectional_zscore_clip(xr, 8.0, 1e-6, use_triton=False)
    yr.backward(dy)

    assert xi.grad is not None and xr.grad is not None
    assert float((yt.detach() - yr.detach()).abs().max().item()) < 1e-5
    assert float((xi.grad - xr.grad).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 6. native/CMakeLists.txt + H100 sm_90 Hopper profile dispatch checks
# ---------------------------------------------------------------------------


def test_native_cmakelists_declares_blackwell_sm120_and_sm121_arches() -> None:
    """`native/CMakeLists.txt` declares Blackwell-only `100-real;120-real;121-real` strict FP32."""
    cmake_path = _REPO_ROOT / "native" / "CMakeLists.txt"
    text = cmake_path.read_text(encoding="utf-8")
    code = "\n".join(ln.split("#", 1)[0] for ln in text.splitlines())
    assert 'set(CMAKE_CUDA_ARCHITECTURES "100-real;120-real;121-real"' in code
    assert "90-real" not in code
    assert "89-real" not in code
    assert "--ftz=false" in code
    assert "--prec-div=true" in code
    assert "--prec-sqrt=true" in code
    assert 'MATCHES "^(native|all|all-major)$"' in code


def test_h100_sm90_hopper_profile_dispatch_and_zscore_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`H100_SM90` never falls back to `GENERIC_CUDA`; tunes `num_stages=3`, `227 KB` & 132 SMs."""
    spec = bkv2.CARBON_HARDWARE_PROFILES["H100_SM90"]
    assert spec.arch_tag == "sm_90"
    assert spec.compute_capability == (9, 0)
    assert spec.sm_count == 132
    assert spec.max_dynamic_smem_bytes == 227 * 1024
    assert spec.l2_cache_mb == 50.0
    assert spec.bandwidth_gbs == 3350.0
    assert spec.fp32_ieee_tflops == 67.0

    # Mocked CUDA H100 device auto-detects H100_SM90 (never GENERIC_CUDA!)
    class _FakeH100Props:
        major = 9
        minor = 0
        name = "NVIDIA H100 80GB HBM3"
        multi_processor_count = 132

    monkeypatch.delenv("CARBON_BLACKWELL_PROFILE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: _FakeH100Props())
    assert bkv2.detect_carbon_hardware_profile(torch.device("cuda:0")) == "H100_SM90"

    disp = bkv2.DualBlackwellHardwareDispatcher(profile="H100_SM90")
    assert disp.is_h100 is True
    assert disp.is_rtx_pro_6000 is False
    assert disp.is_gb10 is False

    c1 = disp.select_scan_config(key_dim=64, val_dim=64, dtype=torch.float32)
    c2 = disp.select_rotor_config(n_modalities=5, dim=1024, dtype=torch.float32)
    c2_w = disp.select_rotor_config(n_modalities=5, dim=1536, dtype=torch.float32)
    c3 = disp.select_xsec_loss_config(n_assets=4158, dtype=torch.float32)
    c4 = disp.select_rmsnorm_silu_gate_config(dim=1024, dtype=torch.float32)
    c4_w = disp.select_rmsnorm_silu_gate_config(dim=1536, dtype=torch.float32)
    c5 = disp.select_birkhoff_attnres_mix_config(n_streams=4, dim=1536, dtype=torch.float32)
    for cfg in (c1, c2, c2_w, c3, c4, c4_w, c5):
        assert cfg.profile_name == "H100_SM90"
        assert cfg.num_stages == 3
        assert cfg.wave_cta_multiple == 132
        assert cfg.estimated_smem_bytes <= 227 * 1024
    assert c2_w.num_warps == 16 and c4_w.num_warps == 16 and c5.num_warps == 16

    # Environment setup sets sm_90 / 9.0 / 90 cleanly
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.delenv("CMAKE_CUDA_ARCHITECTURES", raising=False)
    res = bkv2.configure_dual_blackwell_fidelity(
        "strict_fp32", profile="H100_SM90", deterministic=False, apply_env=True
    )
    assert res["profile"] == "H100_SM90" and res["allow_tf32"] is False
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert os.environ["CMAKE_CUDA_ARCHITECTURES"] == "90"

    # bk_zscore_clip split geometry saturates 132-SM H100 without 6-launch overhead
    assert bk._zscore_split_params(810, 256, torch.float32, sm_count=132)[2] == 1
    assert bk._zscore_split_params(4158, 256, torch.float32, sm_count=132)[2] <= 8
    assert bk._zscore_split_params(4158, 2135, torch.float32, sm_count=132)[2] == 2
    assert bk._zscore_split_params(9854, 2135, torch.float32, sm_count=132)[2] == 2


# ---------------------------------------------------------------------------
# 7. Real measured GPU microbenchmark speedup regression gate (strict FP32)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_cuda_blackwell_v14_kernel_speedups_strict_fp32() -> None:
    """Verifies every optimized V14 Blackwell kernel beats PyTorch strict-FP32 reference."""
    import triton

    dev = _cuda_dev()

    def _med(fn: Any) -> float:
        return float(triton.testing.do_bench(fn, warmup=20, rep=60, return_mode="median"))

    # 1) hw_pt1_huber_update (4158x512)
    n, d = 4158, 512
    s = torch.randn(n, d, device=dev)
    m = torch.randn(n, d, device=dev)
    e = torch.randn(n, d, device=dev) * 2.0
    a = torch.sigmoid(torch.randn(n, 1, device=dev)) * 0.5
    et = torch.sigmoid(torch.randn(n, 1, device=dev)) * 0.5
    th = torch.sigmoid(torch.randn(n, 1, device=dev)) * 0.5
    t_pt1_ref = _med(lambda: hw.fused_pt1_huber_gate_update(s, m, e, a, et, th, use_triton=False))
    t_pt1_tri = _med(lambda: hw.fused_pt1_huber_gate_update(s, m, e, a, et, th, use_triton=True))
    assert t_pt1_ref / t_pt1_tri >= 1.5, f"hw_pt1 speedup too low: {t_pt1_ref / t_pt1_tri:.2f}x"

    # 2) k4_rmsnorm_silu_gate fwd+bwd (4158x1024)
    g4 = torch.randn(4158, 1024, device=dev)
    u4 = torch.randn(4158, 1024, device=dev)
    w4 = torch.randn(1024, device=dev)
    dy4 = torch.randn(4158, 1024, device=dev) / (4158.0**0.5)

    def _run_k4(ut: bool) -> None:
        gi = g4.detach().requires_grad_(True)
        ui = u4.detach().requires_grad_(True)
        wi = w4.detach().requires_grad_(True)
        bkv2.fused_rmsnorm_silu_gate(gi, ui, wi, eps=1e-6, use_triton=ut).backward(dy4)

    for _ in range(2):
        _run_k4(True)
    t_k4_ref = _med(lambda: _run_k4(False))
    t_k4_tri = _med(lambda: _run_k4(True))
    assert t_k4_ref / t_k4_tri >= 2.0, f"k4 speedup too low: {t_k4_ref / t_k4_tri:.2f}x"

    # 3) k6_rmsnorm_fp32 wide TabM D=4318 fwd+bwd (4158x4318)
    x6 = torch.randn(4158, 4318, device=dev)
    w6 = torch.randn(4318, device=dev)
    dy6 = torch.randn(4158, 4318, device=dev) / (4158.0**0.5)

    def _run_k6(ut: bool) -> None:
        xi = x6.detach().requires_grad_(True)
        wi = w6.detach().requires_grad_(True)
        bkv2.fused_rmsnorm_fp32(xi, wi, eps=1e-6, use_triton=ut).backward(dy6)

    t_k6_ref = _med(lambda: _run_k6(False))
    t_k6_tri = _med(lambda: _run_k6(True))
    assert t_k6_ref / t_k6_tri >= 3.0, f"k6 D=4318 speedup too low: {t_k6_ref / t_k6_tri:.2f}x"

    # 4) bk_zscore_clip wide V14 F=2135 fwd+bwd (4158x2135)
    xz = torch.randn(4158, 2135, device=dev)
    dyz = torch.randn(4158, 2135, device=dev)

    def _run_z(ut: bool) -> None:
        xi = xz.detach().requires_grad_(True)
        bk.fused_cross_sectional_zscore_clip(xi, 8.0, 1e-6, use_triton=ut).backward(dyz)

    t_z_ref = _med(lambda: _run_z(False))
    t_z_tri = _med(lambda: _run_z(True))
    assert t_z_ref / t_z_tri >= 1.8, f"bk_zscore_clip speedup too low: {t_z_ref / t_z_tri:.2f}x"

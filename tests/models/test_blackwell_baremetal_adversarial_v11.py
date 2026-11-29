"""Adversarial, Differential, Property-Based, Fuzz & Leak Tests for Bare-Metal Blackwell Stack.

Verifies across CPU and live CUDA Blackwell (`sm_120` RTX PRO 6000 / Colab G4 & `sm_121` DGX GB10):
  1. Differential exactness (CPU FP64 reference vs eager/Triton FP32 & FP64 fwd+bwd + `gradcheck`):
     - `k6_fused_rmsnorm_fp32` (`fused_rmsnorm_fp32`, `FusedRMSNormFP32V2`)
     - `k5_fused_birkhoff_attnres_mix` wired inside `IntermediateDepthAggregator`
     - `deterministic_median` (1D, 2D, 3D, negative dims, `keepdim=True/False`, NaN propagation)
     - `ForeachCautiousOrthoAdamW` batched OrthoGrad + Cautious + CautiousWD + NaN rollback
  2. Property-based shape/stride sweeps (prime/odd/edge `N`, `D=16..2048`, non-contiguous).
  3. Adversarial fuzzing (`NaN`, `±Inf`, `±1e20`, `±1e30`, all-zeros, ties, empty `N=0`).
  4. Zero host-device syncs & zero hidden `cuSOLVER` syncs (`ZeroSyncAndCuSolverDispatchGuard`).
  5. Zero CUDA determinism warnings under `use_deterministic_algorithms(True, warn_only=True)`.
  6. Zero GPU VRAM leaks across 25 repeated train+backward+optimizer iterations.
  7. Dual-Blackwell + Google Colab G4 profile & env invariants (`sm_120`, `colab_g4`, `sm_121`).
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
    FusedRMSNormFP32V2,
    deterministic_median,
    fused_birkhoff_attnres_mix,
    fused_rmsnorm_fp32,
    fused_rmsnorm_silu_gate,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ForeachCautiousOrthoAdamW,
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.intermediate_depth_compute_sota import (
    IntermediateDepthAggregator,
    _RMSNormFP32,
)
from mars_titan.ops.blackwell_fp32_profile import (
    DEFAULT_CUDA_ALLOCATOR_CONF,
    build_blackwell_profile,
)

DEVICES: list[torch.device] = [torch.device("cpu")]
if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda:0"))


def _ref_rmsnorm_fp64(
    x: torch.Tensor, gamma: torch.Tensor | None, eps: float = 1e-6
) -> torch.Tensor:
    xf = torch.where(torch.isfinite(x.double()), x.double(), torch.zeros_like(x.double()))
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    xs = xf / scale
    eps_s = (float(eps) / scale) / scale
    rms = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + eps_s)
    y = xs * rms
    if gamma is not None:
        y = y * gamma.double()
    return y


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
@pytest.mark.parametrize(
    "shape",
    [(0, 64), (1, 16), (3, 33), (17, 128), (63, 256), (127, 512), (31, 1024), (5, 7, 128)],
)
@pytest.mark.parametrize("with_gamma", [True, False])
def test_differential_k6_rmsnorm_fp32_fwd_bwd_property(
    device: torch.device, shape: tuple[int, ...], with_gamma: bool
) -> None:
    torch.manual_seed(1234)
    dim = shape[-1]
    x_ref = torch.randn(shape, dtype=torch.float64, device=device, requires_grad=True)
    g_ref = (
        torch.randn(dim, dtype=torch.float64, device=device, requires_grad=True)
        if with_gamma
        else None
    )
    x_c = x_ref.detach().float().requires_grad_(True)
    g_c = g_ref.detach().float().requires_grad_(True) if g_ref is not None else None
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    y_ref = _ref_rmsnorm_fp64(x_ref, g_ref, eps=1e-6)
    y_c = fused_rmsnorm_fp32(x_c, g_c, eps=1e-6, use_triton=True)

    assert y_c.shape == shape
    assert torch.isfinite(y_c).all()
    if y_c.numel() > 0:
        assert (y_c.double() - y_ref).abs().max().item() <= 2e-5
        (y_ref * dy.double()).sum().backward()
        (y_c * dy).sum().backward()
        assert x_c.grad is not None and torch.isfinite(x_c.grad).all()
        assert (x_c.grad.double() - x_ref.grad).abs().max().item() <= 5e-5
        if g_c is not None and g_ref is not None:
            assert g_c.grad is not None and torch.isfinite(g_c.grad).all()
            assert (g_c.grad.double() - g_ref.grad).abs().max().item() <= 1e-4


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_gradcheck_k6_rmsnorm_fp64(device: torch.device) -> None:
    torch.manual_seed(7)
    x = torch.randn(5, 19, dtype=torch.float64, device=device, requires_grad=True)
    g = torch.randn(19, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: fused_rmsnorm_fp32(a, b, eps=1e-6, use_triton=True),
        (x, g),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradgradcheck(
        lambda a, b: fused_rmsnorm_fp32(a, b, eps=1e-6, use_triton=True),
        (x, g),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_fuzz_k6_rmsnorm_and_birkhoff_adversarial_inputs(device: torch.device) -> None:
    rng = torch.Generator(device="cpu").manual_seed(2026)
    norm_mod = FusedRMSNormFP32V2(64).to(device)
    agg = IntermediateDepthAggregator(hidden_dim=64, sinkhorn_iters=6).to(device)

    adversarial_cases = [
        torch.zeros(11, 64, device=device),
        torch.full((11, 64), 1e20, device=device),
        torch.full((11, 64), -1e30, device=device),
        torch.full((11, 64), float("nan"), device=device),
        torch.full((11, 64), float("inf"), device=device),
        torch.full((11, 64), float("-inf"), device=device),
    ]
    # Add 24 randomized mixed-corruption fuzz tensors (including non-contiguous slices)
    for _ in range(24):
        n_rows = int(torch.randint(1, 65, (1,), generator=rng).item())
        base = torch.randn((n_rows * 2, 128), generator=rng).to(device)
        t = base[::2, ::2]  # non-contiguous strided view!
        if n_rows >= 3:
            t = t.clone()
            t[0, 0] = float("nan")
            t[1, 3] = float("inf")
            t[2, 5] = -1e25
        adversarial_cases.append(t)

    for t in adversarial_cases:
        x = t.detach().clone().requires_grad_(True)
        y = norm_mod(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        norm_mod.zero_grad(set_to_none=True)

        # Also fuzz IntermediateDepthAggregator (wires k5 + k6 on CUDA!)
        s_in = [t.detach().clone().requires_grad_(True) for _ in range(3)]
        h_agg, dw, p_mat = agg.forward_with_birkhoff(s_in, h_final=s_in[-1])
        assert torch.isfinite(h_agg).all()
        assert torch.isfinite(dw).all()
        assert torch.isfinite(p_mat).all()
        # Doubly stochastic check on Birkhoff polytope
        assert (p_mat.sum(dim=-1) - 1.0).abs().max().item() < 1e-3
        assert (p_mat.sum(dim=-2) - 1.0).abs().max().item() < 1e-3
        h_agg.sum().backward()
        for s_t in s_in:
            assert s_t.grad is not None and torch.isfinite(s_t.grad).all()
        agg.zero_grad(set_to_none=True)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_differential_intermediate_depth_aggregator_cpu_vs_device(device: torch.device) -> None:
    torch.manual_seed(99)
    agg_cpu = IntermediateDepthAggregator(hidden_dim=128, sinkhorn_iters=6).eval()
    agg_dev = IntermediateDepthAggregator(hidden_dim=128, sinkhorn_iters=6).to(device).eval()
    agg_dev.load_state_dict(agg_cpu.state_dict())

    xs_cpu = [torch.randn(37, 128) for _ in range(4)]
    xs_dev = [x.to(device).detach().requires_grad_(True) for x in xs_cpu]
    xs_cpu_g = [x.detach().requires_grad_(True) for x in xs_cpu]

    h_c, w_c, p_c = agg_cpu.forward_with_birkhoff(xs_cpu_g, h_final=xs_cpu_g[-1])
    h_d, w_d, p_d = agg_dev.forward_with_birkhoff(xs_dev, h_final=xs_dev[-1])

    assert (h_d.cpu() - h_c).abs().max().item() <= 2e-5
    assert (w_d.cpu() - w_c).abs().max().item() <= 2e-5
    assert (p_d.cpu() - p_c).abs().max().item() <= 2e-5

    dy = torch.randn_like(h_c)
    (h_c * dy).sum().backward()
    (h_d * dy.to(device)).sum().backward()
    for gc, gd in zip(xs_cpu_g, xs_dev, strict=True):
        assert gc.grad is not None and gd.grad is not None
        assert (gd.grad.cpu() - gc.grad).abs().max().item() <= 5e-5


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_differential_deterministic_median_zero_warnings_and_nan_parity(
    device: torch.device,
) -> None:
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        rng = torch.Generator(device="cpu").manual_seed(777)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # 1D, 2D, 3D, ties, odd & even sizes, non-contiguous slices
            for shape, dims in (
                ((1,), [None, 0]),
                ((2,), [None, 0]),
                ((127,), [None, 0]),
                ((64, 33), [None, 0, 1, -1, -2]),
                ((4, 37, 16), [None, 0, 1, 2, -2]),
            ):
                x = torch.randn(shape, generator=rng).to(device)
                for d in dims:
                    for kd in (False, True) if d is not None else (False,):
                        got = deterministic_median(x, dim=d, keepdim=kd)
                        ref = (
                            x.cpu().median()
                            if d is None
                            else x.cpu().median(dim=d, keepdim=kd).values
                        )
                        assert got.shape == ref.shape
                        assert (got.cpu() - ref).abs().max().item() == 0.0

            # Exact NaN propagation parity
            x_nan = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, 6.0]], device=device)
            got_n = deterministic_median(x_nan, dim=1)
            assert torch.isnan(got_n[0]).item()
            assert float(got_n[1].item()) == 5.0
            assert torch.isnan(deterministic_median(x_nan)).item()

            # Ties test
            x_tie = torch.tensor([3.0, 1.0, 1.0, 2.0], device=device)
            assert float(deterministic_median(x_tie).item()) == 1.0

            det_warns = [w for w in caught if "median" in str(w.message).lower()]
            assert det_warns == [], f"Unexpected CUDA median determinism warnings: {det_warns}"
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=True)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_foreach_cautious_ortho_adamw_exactness_and_nan_rollback(device: torch.device) -> None:
    torch.manual_seed(314)
    m = nn.Sequential(
        nn.Linear(32, 64),
        nn.SiLU(),
        nn.Linear(64, 16),
    ).to(device)
    opt = ForeachCautiousOrthoAdamW.from_mup(
        m,
        base_width=32,
        width=64,
        base_lr=1e-3,
        weight_decay=1e-2,
        use_orthograd=True,
        use_cautious=True,
        cautious_wd=True,
        agc_clip_factor=0.05,
        scale_wd_mup=True,
        scale_eps_mup=True,
    )
    x = torch.randn(19, 32, device=device)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = m(x).pow(2).mean()
        loss.backward()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            opt.step()
        for p in m.parameters():
            assert torch.isfinite(p).all()

    # Adversarial NaN grad injection -> bit-exact rollback of params & optimizer moments!
    snap_p = [p.detach().clone() for p in m.parameters()]
    snap_m = [opt.state[p]["exp_avg"].detach().clone() for p in m.parameters()]
    snap_v = [opt.state[p]["exp_avg_sq"].detach().clone() for p in m.parameters()]
    opt.zero_grad(set_to_none=True)
    m(x).pow(2).mean().backward()
    next(m.parameters()).grad.data[0, 0] = float("nan")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        opt.step()
    for p, sp, sm, sv in zip(m.parameters(), snap_p, snap_m, snap_v, strict=True):
        assert torch.equal(p.detach(), sp)
        assert torch.equal(opt.state[p]["exp_avg"], sm)
        assert torch.equal(opt.state[p]["exp_avg_sq"], sv)


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_zero_sync_and_zero_memory_leak_loop(device: torch.device) -> None:
    torch.manual_seed(42)
    agg = IntermediateDepthAggregator(hidden_dim=128, sinkhorn_iters=6).to(device)
    norm = _RMSNormFP32(128).to(device)
    opt = ForeachCautiousOrthoAdamW.from_mup(
        nn.ModuleList([agg, norm]),
        base_width=128,
        width=128,
        use_orthograd=True,
        use_cautious=True,
        cautious_wd=True,
    )
    xs = [torch.randn(128, 128, device=device) for _ in range(3)]

    # Warmup 3 steps (JIT + allocator warmup)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        h, _, _ = agg.forward_with_birkhoff([norm(x) for x in xs], h_final=norm(xs[-1]))
        h.pow(2).mean().backward()
        opt.step()

    mem_before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            h, _, _ = agg.forward_with_birkhoff([norm(x) for x in xs], h_final=norm(xs[-1]))
            loss = h.pow(2).mean()
        loss.backward()
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        mem_after = torch.cuda.memory_allocated(device)
        delta_mb = (mem_after - mem_before) / (1024.0**2)
        assert delta_mb < 1.0, f"Detected GPU VRAM leak over 25 iterations: +{delta_mb:.2f} MB"


def test_dual_blackwell_and_colab_g4_profiles_and_env() -> None:
    p_g4 = build_blackwell_profile("colab_g4", precision="fp32_strict")
    p_6000 = build_blackwell_profile("rtx_pro_6000", precision="fp32_strict")
    p_gb10 = build_blackwell_profile("dgx_gb10", precision="fp32_strict")
    assert p_g4.target == "sm_120"
    assert p_g4.allocator_conf == DEFAULT_CUDA_ALLOCATOR_CONF
    assert p_g4 == p_6000
    env_g4 = p_g4.env_dict()
    assert env_g4["TORCH_CUDA_ARCH_LIST"] == "12.0"
    assert env_g4["CMAKE_CUDA_ARCHITECTURES"] == "120"
    assert env_g4["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert env_g4["OMP_WAIT_POLICY"] == "PASSIVE"
    assert env_g4["OPENBLAS_NUM_THREADS"] == "4"
    assert env_g4["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
    assert env_g4["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "1"
    assert env_g4["NVIDIA_TF32_OVERRIDE"] == "0"

    assert p_gb10.target == "sm_121"
    assert p_gb10.mps_enabled is False
    env_gb10 = p_gb10.env_dict()
    assert env_gb10["TORCH_CUDA_ARCH_LIST"] == "12.1"
    assert env_gb10["OMP_WAIT_POLICY"] == "PASSIVE"
    assert "expandable_segments:True" in env_gb10["PYTORCH_CUDA_ALLOC_CONF"]

    with pytest.raises(ValueError, match="reduce-overhead"):
        build_blackwell_profile("colab_g4", compile_mode="reduce-overhead", compile_dynamic=True)

    # Verify compile-safe k4/k5/k6 smoke on CPU/CUDA (0 Dynamo breaks if supported)
    dev = DEVICES[-1]
    x = torch.randn(32, 64, device=dev)
    g = torch.ones(64, device=dev)
    y6 = fused_rmsnorm_fp32(x, g)
    y4 = fused_rmsnorm_silu_gate(x, x, g)
    p_m = torch.full((32, 4, 4), 0.25, device=dev)
    rw = torch.full((4,), 0.25, device=dev)
    y5 = fused_birkhoff_attnres_mix(
        x.unsqueeze(1).expand(32, 4, 64).contiguous(),
        p_m,
        rw,
        anchor=x,
        stream_gamma=g,
        out_gamma=g,
    )
    for y in (y4, y5, y6):
        assert y.shape == x.shape and torch.isfinite(y).all()



# ---------------------------------------------------------------------------
# Wave-11.6 Bare-Metal Deep Frontier Tests: K7, K8 & Transversal K6 Wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (7, 13), (37, 128), (5, 19, 257), (257, 1024)])
@pytest.mark.parametrize("alpha", [1.0, 1.41421356])
@pytest.mark.parametrize("has_gamma", [True, False])
def test_k7_residual_add_rmsnorm_differential_fp64_and_backward(
    shape: tuple[int, ...], alpha: float, has_gamma: bool
) -> None:
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        fused_residual_add_rmsnorm_fp32,
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    dim = shape[-1]
    for dev in devices:
        g_gen = torch.Generator(device="cpu").manual_seed(101 + dim)
        x_f64 = torch.randn(shape, generator=g_gen, dtype=torch.float64)
        r_f64 = torch.randn(shape, generator=g_gen, dtype=torch.float64)
        gam_f64 = (
            torch.randn(dim, generator=g_gen, dtype=torch.float64) + 1.0 if has_gamma else None
        )
        dy_f64 = torch.randn(shape, generator=g_gen, dtype=torch.float64)
        dh_f64 = torch.randn(shape, generator=g_gen, dtype=torch.float64)

        x_ref = x_f64.clone().requires_grad_(True)
        r_ref = r_f64.clone().requires_grad_(True)
        g_ref = gam_f64.clone().requires_grad_(True) if gam_f64 is not None else None
        h_ref = alpha * x_ref + r_ref
        y_ref = h_ref * torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + 1e-6)
        if g_ref is not None:
            y_ref = y_ref * g_ref
        (y_ref * dy_f64 + h_ref * dh_f64).sum().backward()

        x_d = x_f64.to(device=dev, dtype=torch.float32).detach().requires_grad_(True)
        r_d = r_f64.to(device=dev, dtype=torch.float32).detach().requires_grad_(True)
        g_d = (
            gam_f64.to(device=dev, dtype=torch.float32).detach().requires_grad_(True)
            if gam_f64 is not None
            else None
        )
        y_d, h_d = fused_residual_add_rmsnorm_fp32(
            x_d, r_d, g_d, alpha=alpha, eps=1e-6, return_residual=True
        )
        loss_d = (
            y_d * dy_f64.to(device=dev, dtype=torch.float32)
            + h_d * dh_f64.to(device=dev, dtype=torch.float32)
        ).sum()
        loss_d.backward()

        assert torch.allclose(y_d.cpu().double(), y_ref.detach(), atol=2e-5, rtol=2e-5)
        assert torch.allclose(h_d.cpu().double(), h_ref.detach(), atol=2e-5, rtol=2e-5)
        assert x_d.grad is not None and x_ref.grad is not None
        assert r_d.grad is not None and r_ref.grad is not None
        assert torch.allclose(x_d.grad.cpu().double(), x_ref.grad, atol=5e-5, rtol=5e-5)
        assert torch.allclose(r_d.grad.cpu().double(), r_ref.grad, atol=5e-5, rtol=5e-5)
        if g_d is not None and g_ref is not None:
            assert g_d.grad is not None and g_ref.grad is not None
            assert torch.allclose(g_d.grad.cpu().double(), g_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
def test_k7_residual_add_rmsnorm_gradcheck_and_gradgradcheck() -> None:
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        fused_residual_add_rmsnorm_fp32,
    )

    g = torch.Generator().manual_seed(777)
    x = torch.randn(4, 7, generator=g, dtype=torch.float64, requires_grad=True)
    r = torch.randn(4, 7, generator=g, dtype=torch.float64, requires_grad=True)
    gam = (torch.randn(7, generator=g, dtype=torch.float64) + 1.0).requires_grad_(True)

    def _fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = fused_residual_add_rmsnorm_fp32(
            a, b, c, alpha=1.25, eps=1e-5, return_residual=True, use_triton=False
        )
        assert isinstance(out, tuple)
        return out

    assert torch.autograd.gradcheck(_fn, (x, r, gam), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradgradcheck(_fn, (x, r, gam), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_k7_residual_add_rmsnorm_adversarial_extreme_fuzz() -> None:
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        FusedResidualAddRMSNormV2,
        fused_residual_add_rmsnorm_fp32,
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        x = torch.tensor(
            [[1e30, -1e30, float("nan"), float("inf"), float("-inf"), 0.0, 1e-30]],
            device=dev,
            dtype=torch.float32,
            requires_grad=True,
        )
        r = torch.tensor(
            [[1e30, 0.0, 1.0, -1.0, float("nan"), 0.0, -1e-30]],
            device=dev,
            dtype=torch.float32,
            requires_grad=True,
        )
        mod = FusedResidualAddRMSNormV2(7, alpha=1.5).to(dev)
        y, h = mod(x, r, return_residual=True)
        assert torch.isfinite(y).all() and torch.isfinite(h).all()
        (y.sum() + h.sum()).backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert r.grad is not None and torch.isfinite(r.grad).all()
        assert mod.weight.grad is not None and torch.isfinite(mod.weight.grad).all()
        empty = torch.empty(0, 7, device=dev, dtype=torch.float32)
        ye = fused_residual_add_rmsnorm_fp32(empty, empty, mod.weight.detach())
        assert isinstance(ye, torch.Tensor) and ye.shape == (0, 7)


@pytest.mark.parametrize("n_elems", [1, 31, 127, 4096, 4097, 16384, 65539])
@pytest.mark.parametrize("use_cautious", [True, False])
@pytest.mark.parametrize("cautious_wd", [True, False])
@pytest.mark.cuda
def test_k8_fused_cautious_adamw_differential_and_rollback(
    n_elems: int, use_cautious: bool, cautious_wd: bool
) -> None:
    from mars_titan.models.mmarrs.blackwell_fp32_kernels_v2 import (
        _cautious_adamw_step_ref,
        fused_cautious_adamw_step,
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        gen = torch.Generator(device="cpu").manual_seed(2026 + n_elems)
        w0 = torch.randn(n_elems, generator=gen, dtype=torch.float32).to(dev)
        g0 = torch.randn(n_elems, generator=gen, dtype=torch.float32).to(dev)
        m0 = (0.1 * torch.randn(n_elems, generator=gen, dtype=torch.float32)).to(dev)
        v0 = (0.05 * torch.rand(n_elems, generator=gen, dtype=torch.float32) + 1e-4).to(dev)

        lr_t = torch.tensor(3e-4, device=dev, dtype=torch.float32)
        bc1_inv = torch.tensor(1.0 / (1.0 - 0.9**3), device=dev, dtype=torch.float32)
        bc2_inv_sqrt = torch.tensor(1.0 / ((1.0 - 0.95**3) ** 0.5), device=dev, dtype=torch.float32)
        g_ok = torch.tensor(1.0, device=dev, dtype=torch.float32)

        w_r, m_r, v_r = w0.clone(), m0.clone(), v0.clone()
        w_k, m_k, v_k = w0.clone(), m0.clone(), v0.clone()
        _cautious_adamw_step_ref(
            w_r,
            g0,
            m_r,
            v_r,
            lr_t=lr_t,
            bc1_inv=bc1_inv,
            bc2_inv_sqrt=bc2_inv_sqrt,
            g_ok_f=g_ok,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            wd=1e-2,
            use_cautious=use_cautious,
            cautious_wd=cautious_wd,
            max_cautious_scale=3.0,
        )
        fused_cautious_adamw_step(
            w_k,
            g0,
            m_k,
            v_k,
            lr_t=lr_t,
            bc1_inv=bc1_inv,
            bc2_inv_sqrt=bc2_inv_sqrt,
            g_ok_f=g_ok,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            wd=1e-2,
            use_cautious=use_cautious,
            cautious_wd=cautious_wd,
            max_cautious_scale=3.0,
        )
        assert torch.allclose(w_k, w_r, atol=2e-6, rtol=2e-6)
        assert torch.allclose(m_k, m_r, atol=2e-6, rtol=2e-6)
        assert torch.allclose(v_k, v_r, atol=2e-6, rtol=2e-6)

        # Bit-exact rollback on poisoned NaN/Inf gradient when g_ok_f == 0
        g_bad = g0.clone()
        g_bad[0] = float("nan")
        if n_elems > 1:
            g_bad[-1] = float("inf")
        w_rb, m_rb, v_rb = w0.clone(), m0.clone(), v0.clone()
        fused_cautious_adamw_step(
            w_rb,
            g_bad,
            m_rb,
            v_rb,
            lr_t=lr_t,
            bc1_inv=bc1_inv,
            bc2_inv_sqrt=bc2_inv_sqrt,
            g_ok_f=torch.tensor(0.0, device=dev, dtype=torch.float32),
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            wd=1e-2,
            use_cautious=use_cautious,
            cautious_wd=cautious_wd,
            max_cautious_scale=3.0,
        )
        assert torch.equal(w_rb, w0)
        assert torch.equal(m_rb, m0)
        assert torch.equal(v_rb, v0)


def test_transversal_k6_k7_k8_wiring_modules_and_optimizer() -> None:
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW
    from mars_titan.models.mmarrs.dl_training_sota import DeepNormResidual, RMSNormSOTA
    from mars_titan.models.mmarrs.mor_loom_pc import _RMSNorm as MoRRMSNorm
    from mars_titan.models.mmarrs.wave6_frontier_innovations_sota import _Wave6RMSNorm

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 64),
        RMSNormSOTA(64),
        _Wave6RMSNorm(64),
        MoRRMSNorm(64),
    ).to(dev)
    dn = DeepNormResidual(64, num_layers=4, norm_kind="rmsnorm").to(dev)
    opt = ForeachCautiousOrthoAdamW(
        list(model.parameters()) + list(dn.parameters()),
        lr=1e-3,
        weight_decay=1e-2,
        use_orthograd=True,
        use_cautious=True,
        cautious_wd=True,
    )
    x = torch.randn(37, 64, device=dev, dtype=torch.float32)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        h = model(x)
        y = dn(x, h)
        y.pow(2).mean().backward()
        opt.step()
    assert torch.isfinite(y).all()
    for p in list(model.parameters()) + list(dn.parameters()):
        assert torch.isfinite(p).all()

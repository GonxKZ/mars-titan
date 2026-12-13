"""Strict FP32 parity & Experiment A1 adversarial suite for F2 SO(2) retraction (`SO2-01`).

Covers:
  - Seed 2252 `1024x128` (`preserve_radius=False/True`, with/without `delta`) vs FP64 oracle.
  - Full Experiment A1 adversarial grid: `h=2^-80` (non-radial & radial `g`), nearly-radial `g`,
    `|d|/|h| in [1, 3, 10, 34, 64, 100]`, collinear cancellation `r_c^2 ~= r_h * d_par`,
    `h=0`, extreme scales `1e-30..1e30`, and odd trailing dimension `D=129`.
  - Offline CPU-only Triton PTX audit confirming `0` PTX `.ftz` and `0` PTX `.approx`
    (eliminating `rsqrt.approx.ftz.f64`) on both `sm_120` and `sm_100`.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
    _f2_so2_retract_bwd_kernel,
    _f2_so2_retract_fwd_kernel,
    f2_so2_retract_fp64_reference,
    fused_f2_so2_retract_fp32,
)
from mars_titan.v15.kernels.triton_v15_ssa_kernels import enforce_strict_ieee_fp32

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    _HAS_TRITON = True
except Exception:
    triton = None
    GPUTarget = None
    ASTSource = None
    _HAS_TRITON = False

_BACKENDS: list[tuple[str, str]] = [("cpu", "cpu")]
if torch.cuda.is_available() and _HAS_TRITON:
    _BACKENDS.append(("cuda", "triton"))


@pytest.fixture(autouse=True)
def _strict_fp32() -> Any:
    enforce_strict_ieee_fp32()
    yield
    enforce_strict_ieee_fp32()


def _assert_close_fp64(
    actual: Tensor,
    expected64: Tensor,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    label: str = "tensor",
) -> None:
    assert actual.dtype == torch.float32, f"{label}: expected float32, got {actual.dtype}"
    a64 = actual.detach().to(device="cpu", dtype=torch.float64)
    e64 = expected64.detach().to(device="cpu", dtype=torch.float64)
    assert bool(torch.isfinite(a64).all().item()), f"{label}: non-finite values"
    diff = (a64 - e64).abs()
    bound = atol + rtol * e64.abs()
    max_excess = float((diff - bound).max().item()) if diff.numel() > 0 else 0.0
    assert max_excess <= 0.0, (
        f"{label}: max_abs={float(diff.max().item()):.3e}, max_excess={max_excess:.3e}"
    )


def _check_fwd_bwd_parity(
    h_cpu: Tensor,
    d_cpu: Tensor | None,
    g_cpu: Tensor,
    *,
    preserve_radius: bool,
    dev_str: str,
    backend: str,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    tag: str = "",
) -> None:
    h_ref = h_cpu.detach().to(dtype=torch.float64).requires_grad_(True)
    d_ref = (
        d_cpu.detach().to(dtype=torch.float64).requires_grad_(True) if d_cpu is not None else None
    )
    y_ref = f2_so2_retract_fp64_reference(h_ref, d_ref, preserve_radius=preserve_radius)
    (y_ref * g_cpu.to(dtype=torch.float64)).sum().backward()

    h_t = h_cpu.detach().to(device=dev_str, dtype=torch.float32).requires_grad_(True)
    d_t = (
        d_cpu.detach().to(device=dev_str, dtype=torch.float32).requires_grad_(True)
        if d_cpu is not None
        else None
    )
    y_t = fused_f2_so2_retract_fp32(
        h_t, d_t, preserve_radius=preserve_radius, backend=backend, check_finite=True
    )
    (y_t * g_cpu.to(device=dev_str, dtype=torch.float32)).sum().backward()

    _assert_close_fp64(y_t, y_ref, rtol=rtol, atol=atol, label=f"{tag}.out")
    assert h_t.grad is not None and h_ref.grad is not None
    _assert_close_fp64(h_t.grad, h_ref.grad, rtol=rtol, atol=atol, label=f"{tag}.dh")
    if d_t is not None and d_ref is not None:
        assert d_t.grad is not None and d_ref.grad is not None
        _assert_close_fp64(d_t.grad, d_ref.grad, rtol=rtol, atol=atol, label=f"{tag}.dd")


@pytest.mark.parametrize("dev_str,backend", _BACKENDS)
@pytest.mark.parametrize("preserve_radius", [False, True])
@pytest.mark.parametrize("has_delta", [True, False])
def test_so2_seed_2252_1024x128_strict_parity(
    dev_str: str, backend: str, preserve_radius: bool, has_delta: bool
) -> None:
    """Locks the exact failing `seed=2252` `1024x128` case with intact `1e-5` tolerances."""
    gen = torch.Generator().manual_seed(2252)
    h = torch.randn((1024, 128), generator=gen, dtype=torch.float32)
    d = torch.randn((1024, 128), generator=gen, dtype=torch.float32) if has_delta else None
    g = torch.randn((1024, 128), generator=gen, dtype=torch.float32)
    _check_fwd_bwd_parity(
        h,
        d,
        g,
        preserve_radius=preserve_radius,
        dev_str=dev_str,
        backend=backend,
        tag=f"seed2252_pr{preserve_radius}_d{has_delta}",
    )


@pytest.mark.parametrize("dev_str,backend", _BACKENDS)
@pytest.mark.parametrize("preserve_radius", [False, True])
def test_so2_exp_a1_adversarial_grid(
    dev_str: str, backend: str, preserve_radius: bool
) -> None:
    """Experiment A1 adversarial grid: h=2^-80, nearly-radial g, |d|/|h| in [1,100], cancel."""
    # 1. h = 2^-80 (unscaled h^2 underflows in FP32; dyadic scaling MUST stay exact!)
    h_tiny = torch.tensor([[2.0**-80, 2.0**-80], [2.0**-80, -3.0 * 2.0**-81]], dtype=torch.float32)
    d_tiny = torch.tensor(
        [[2.0**-78, -2.0**-79], [2.0**-77, 2.0**-78]], dtype=torch.float32
    )
    g_tiny = torch.tensor([[1.0, 0.5], [-0.7, 1.3]], dtype=torch.float32)
    _check_fwd_bwd_parity(
        h_tiny,
        d_tiny,
        g_tiny,
        preserve_radius=preserve_radius,
        dev_str=dev_str,
        backend=backend,
        tag="h_2m80",
    )

    # 2. Nearly radial upstream gradient g = y + eps * y_perp (Kahan 2-FMA g_tang test)
    h_rad = torch.tensor([[1.0, 0.0], [0.6, 0.8], [-0.3, 0.4]], dtype=torch.float32)
    d_rad = torch.tensor([[0.5, 1.0], [-0.2, 0.9], [0.8, -0.5]], dtype=torch.float32)
    y_rad = f2_so2_retract_fp64_reference(
        h_rad.double(), d_rad.double(), preserve_radius=False
    ).float()
    y_perp = torch.stack([-y_rad[:, 1], y_rad[:, 0]], dim=-1)
    for eps in (0.0, 1e-6, 1e-4, 1e-2):
        g_rad = y_rad + eps * y_perp
        _check_fwd_bwd_parity(
            h_rad,
            d_rad,
            g_rad,
            preserve_radius=preserve_radius,
            dev_str=dev_str,
            backend=backend,
            tag=f"radial_eps_{eps}",
        )

    # 3. |d|/|h| sweep across [1, 3, 10, 34, 64, 100]
    gen = torch.Generator().manual_seed(9101)
    base_h = torch.randn((32, 16), generator=gen, dtype=torch.float32)
    base_d = torch.randn((32, 16), generator=gen, dtype=torch.float32)
    base_g = torch.randn((32, 16), generator=gen, dtype=torch.float32)
    for ratio in (1.0, 3.0, 10.0, 34.0, 64.0, 100.0):
        _check_fwd_bwd_parity(
            base_h / ratio,
            base_d,
            base_g,
            preserve_radius=preserve_radius,
            dev_str=dev_str,
            backend=backend,
            tag=f"ratio_{ratio}",
        )

    # 4. Exact 1D scalar cancellation r_c^2 ~= r_h * d_par (collinear d ~= h) + h=0 + odd D=129
    h_col = torch.tensor(
        [[1.0, 0.0], [0.0, 0.0], [1e-30, -2e-30], [1e30, 2e30]], dtype=torch.float32
    )
    d_col = torch.tensor(
        [[1.0 - 1e-4, 1e-5], [0.5, -0.5], [-1e-30, 3e-30], [-2e30, 1e30]], dtype=torch.float32
    )
    g_col = torch.tensor(
        [[0.3, 1.1], [0.7, -0.2], [0.5, -0.8], [0.4, -0.6]], dtype=torch.float32
    )
    _check_fwd_bwd_parity(
        h_col,
        d_col,
        g_col,
        preserve_radius=preserve_radius,
        dev_str=dev_str,
        backend=backend,
        tag="collinear_extreme",
    )

    h_odd = torch.randn((16, 129), generator=gen, dtype=torch.float32)
    d_odd = torch.randn((16, 129), generator=gen, dtype=torch.float32)
    g_odd = torch.randn((16, 129), generator=gen, dtype=torch.float32)
    _check_fwd_bwd_parity(
        h_odd,
        d_odd,
        g_odd,
        preserve_radius=preserve_radius,
        dev_str=dev_str,
        backend=backend,
        tag="odd_129",
    )


@pytest.mark.skipif(not _HAS_TRITON, reason="Triton required for offline PTX gate")
@pytest.mark.parametrize("arch", [120, 100])
@pytest.mark.parametrize("preserve_radius", [False, True])
def test_so2_offline_ptx_zero_ftz_and_zero_approx(arch: int, preserve_radius: bool) -> None:
    """CPU-only offline PTX gate: _f2_so2_retract_{fwd,bwd} emit ZERO .ftz and ZERO .approx."""
    target = GPUTarget("cuda", arch, 32)
    c_fwd = triton.compile(
        ASTSource(
            fn=_f2_so2_retract_fwd_kernel.fn,
            signature={"h_ptr": "*fp32", "d_ptr": "*fp32", "out_ptr": "*fp32", "N_PAIRS": "i32"},
            constexprs={"HAS_DELTA": True, "PRESERVE_RADIUS": preserve_radius, "BLOCK_P": 256},
        ),
        target=target,
        options={"enable_reflect_ftz": False},
    )
    c_bwd = triton.compile(
        ASTSource(
            fn=_f2_so2_retract_bwd_kernel.fn,
            signature={
                "h_ptr": "*fp32",
                "d_ptr": "*fp32",
                "g_ptr": "*fp32",
                "gh_ptr": "*fp32",
                "gd_ptr": "*fp32",
                "N_PAIRS": "i32",
            },
            constexprs={
                "HAS_DELTA": True,
                "PRESERVE_RADIUS": preserve_radius,
                "NEED_GD": True,
                "BLOCK_P": 256,
            },
        ),
        target=target,
        options={"enable_reflect_ftz": False},
    )
    for label, comp in (("fwd", c_fwd), ("bwd", c_bwd)):
        ptx = comp.asm["ptx"]
        ftz_hits = [ln.strip() for ln in ptx.splitlines() if ".ftz" in ln]
        approx_hits = [ln.strip() for ln in ptx.splitlines() if ".approx" in ln]
        assert ftz_hits == [], (
            f"SO(2) {label} sm_{arch} pr={preserve_radius} PTX .ftz: {ftz_hits[:5]}"
        )
        assert approx_hits == [], (
            f"SO(2) {label} sm_{arch} pr={preserve_radius} PTX .approx: {approx_hits[:5]}"
        )

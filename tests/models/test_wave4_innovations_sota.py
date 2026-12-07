"""TDD test suite for Wave-4 Geometry-Driven SOTA Innovations (`wave4_innovations_sota.py`).

Tests all 3 geometry-triggered innovations and their matched controls (`#286`, `#288`, `#293`):
  1. `ManifoldHyperConnectionLoop` & `log_sinkhorn_doubly_stochastic` (`mHC` Birkhoff polytope
     multi-stream contractive loop breaking live `mean_adjacent_cka > 0.995` stagnation),
     with `identity_res_control` and `unconstrained_control` matched controls.
  2. `ScheduleFreeMuonOptimizer` (`SF-Muon`: Schedule-Free Polyak `x_t`/`y_t` + batched `bmm`
     NS-5 orthogonalization on 2D/3D hidden weights + cautious WD + `muP` group parity) AND
     `PeriodicASAMController` (0-sync scale-invariant Adaptive SAM every `k` steps with exact
     bit-for-bit weight restoration on NaN/Inf gradients).
  3. `NonlinearHolographicReadoutAdapter` (near-identity zero/1e-2 gated `SwiGLU + RMSNorm +
     LayerScale` residual readout unlocking F2's `3-4x` `IB_rbf >> IB_lin` gap) with
     `identity_control`.
  4. Global Blackwell/Dynamo contracts: `audit_zero_host_syncs == 0`, 0 `torch.tensor(` outside
     `__init__`, runtime `.item()/.cpu()/.tolist()/.numpy()` ban, FP64 parity, BF16 autocast,
     and `torch.compile(mode="default", dynamic=True)`.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import math
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_training_sota import (
    RMSNormSOTA,
    apply_mup_init_and_param_groups,
)
from mars_titan.models.mmarrs.loss_geometry_probe import compute_linear_cka
from mars_titan.models.mmarrs.wave4_innovations_sota import (
    ManifoldHyperConnectionLoop,
    NonlinearHolographicReadoutAdapter,
    PeriodicASAMController,
    ScheduleFreeMuonOptimizer,
    log_sinkhorn_doubly_stochastic,
)

_SRC_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "wave4_innovations_sota.py"
)


@contextlib.contextmanager
def _forbid_runtime_host_syncs() -> Iterator[None]:
    """Runtime monkeypatch banning `.item()`, `.cpu()`, `.tolist()`, and `.numpy()` on Tensors."""
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    orig_numpy = torch.Tensor.numpy

    def _fail(name: str):
        def _blocked(self, *args, **kwargs):
            raise AssertionError(f"Forbidden runtime host-sync call: Tensor.{name}()")

        return _blocked

    torch.Tensor.item = _fail("item")  # type: ignore[method-assign]
    torch.Tensor.cpu = _fail("cpu")  # type: ignore[method-assign]
    torch.Tensor.tolist = _fail("tolist")  # type: ignore[method-assign]
    torch.Tensor.numpy = _fail("numpy")  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]


def _fp64_reference_log_sinkhorn(raw_logits: torch.Tensor, *, iters: int = 10) -> torch.Tensor:
    """Exact double-precision CPU reference for log-domain Sinkhorn-Knopp projection."""
    lp = raw_logits.detach().to(dtype=torch.float64)
    lp = lp - lp.amax(dim=(-2, -1), keepdim=True)
    for _ in range(iters):
        lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        lp = lp - torch.logsumexp(lp, dim=-2, keepdim=True)
    return torch.exp(lp)


def _spearman_corr_torch(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().reshape(-1).double()
    bf = b.detach().reshape(-1).double()
    ra = torch.argsort(torch.argsort(af)).double()
    rb = torch.argsort(torch.argsort(bf)).double()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = torch.linalg.vector_norm(ra) * torch.linalg.vector_norm(rb)
    if float(denom) < 1e-12:
        return 0.0
    return float(torch.dot(ra, rb) / denom)


# ---------------------------------------------------------------------------
# 1. ManifoldHyperConnectionLoop (mHC — DeepSeek arXiv:2512.24880)
# ---------------------------------------------------------------------------


def test_log_sinkhorn_doubly_stochastic_accuracy_spectral_norm_fp64_and_adversarial() -> None:
    """Sinkhorn hits <1e-5 row/col sum error, ||H||_2 <= 1+1e-5, FP64 parity & adversarial range."""
    torch.manual_seed(17)

    # 1) Single [4, 4] and batched [16, 4, 4] logits at iters=10 (and wide logits at iters=20)
    cases = [((4, 4), 0.5, 10), ((16, 4, 4), 0.5, 10), ((16, 4, 4), 1.0, 20)]
    for shape, scale, n_iters in cases:
        raw_64 = torch.randn(shape, dtype=torch.float64) * scale
        ref_64 = _fp64_reference_log_sinkhorn(raw_64, iters=n_iters)

        raw_32 = raw_64.float().requires_grad_(True)
        h_32 = log_sinkhorn_doubly_stochastic(raw_32, iters=n_iters)
        assert h_32.shape == shape
        assert h_32.dtype == torch.float32
        assert torch.isfinite(h_32).all()
        assert float(h_32.detach().min()) >= 0.0

        row_err = float((h_32.detach().sum(dim=-1) - 1.0).abs().max())
        col_err = float((h_32.detach().sum(dim=-2) - 1.0).abs().max())
        assert row_err < 1e-5, f"Row sum error {row_err:.2e} >= 1e-5"
        assert col_err < 1e-5, f"Col sum error {col_err:.2e} >= 1e-5"

        svals = torch.linalg.svdvals(h_32.detach())
        assert float(svals.max()) <= 1.0 + 1e-5, f"Spectral norm {float(svals.max())} > 1"

        # FP64 reference parity (write-numerically-stable-kernel)
        assert torch.allclose(h_32.detach().double(), ref_64, rtol=1e-5, atol=1e-6)

        # Clean finite backward pass
        (h_32.pow(2).sum()).backward()
        assert raw_32.grad is not None and torch.isfinite(raw_32.grad).all()

        # BF16 autocast precision: still matches FP64 within BF16 tolerance
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_bf16 = log_sinkhorn_doubly_stochastic(raw_64.bfloat16(), iters=n_iters)
        assert torch.isfinite(h_bf16).all()
        assert torch.allclose(h_bf16.double(), ref_64, rtol=5e-2, atol=2e-2)

    # 2) Adversarial inputs: huge positive/negative, tiny, identical constants, last-pos max
    adv_cases = [
        torch.full((4, 4), 500.0, dtype=torch.float32),
        torch.full((4, 4), -500.0, dtype=torch.float32),
        torch.full((4, 4), 1e-5, dtype=torch.float32),
        torch.tensor(
            [
                [-300.0, -300.0, -300.0, 300.0],
                [-300.0, -300.0, 300.0, -300.0],
                [-300.0, 300.0, -300.0, -300.0],
                [300.0, -300.0, -300.0, -300.0],
            ],
            dtype=torch.float32,
        ),
    ]
    for raw_adv in adv_cases:
        raw_adv = raw_adv.clone().requires_grad_(True)
        h_adv = log_sinkhorn_doubly_stochastic(raw_adv, iters=10)
        assert torch.isfinite(h_adv).all()
        assert float((h_adv.detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5
        assert float((h_adv.detach().sum(dim=-2) - 1.0).abs().max()) < 1e-5
        assert float(torch.linalg.svdvals(h_adv.detach()).max()) <= 1.0 + 1e-5
        h_adv.sum().backward()
        assert raw_adv.grad is not None and torch.isfinite(raw_adv.grad).all()

    # Identical logits produce exact uniform doubly stochastic matrix 1/4
    h_unif = log_sinkhorn_doubly_stochastic(torch.full((4, 4), 42.0), iters=10)
    assert torch.allclose(h_unif, torch.full((4, 4), 0.25), atol=1e-6)

    # #296 P1-2: NaN/Inf logits are sanitized (finite doubly-stochastic output & finite grads)
    raw_nan = torch.randn(4, 4, dtype=torch.float32) * 0.5
    raw_nan[1, 2] = float("nan")
    raw_nan[3, 0] = float("inf")
    raw_nan = raw_nan.requires_grad_(True)
    h_nan = log_sinkhorn_doubly_stochastic(raw_nan, iters=10)
    assert torch.isfinite(h_nan).all()
    assert float((h_nan.detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5
    assert float((h_nan.detach().sum(dim=-2) - 1.0).abs().max()) < 1e-5
    h_nan.pow(2).sum().backward()
    assert raw_nan.grad is not None and torch.isfinite(raw_nan.grad).all()
    assert float(raw_nan.grad[1, 2]) == 0.0

    # #296 P1-2: N=0 empty batch safety & trained-scale N(0, 2..5) Birkhoff convergence in mHC
    empty_l = torch.empty(0, 4, 4, dtype=torch.float32)
    assert log_sinkhorn_doubly_stochastic(empty_l, iters=10).shape == (0, 4, 4)

    for dyn in (True, False):
        mhc_e = ManifoldHyperConnectionLoop(32, n_streams=4, dynamic_routing=dyn)
        h_empty = torch.empty(0, 32, dtype=torch.float32)
        out_e, diag_e = mhc_e(h_empty, lambda u: u, n_steps=3)
        assert out_e.shape == (0, 32)
        assert torch.isfinite(diag_e["h_res_row_err"]).all()

    mhc_large = ManifoldHyperConnectionLoop(32, n_streams=4, dynamic_routing=False)
    for std in (2.0, 5.0):
        with torch.no_grad():
            mhc_large.raw_H_res.copy_(torch.randn(4, 4) * std)
        h_r, _, _ = mhc_large.compute_routing()
        assert float((h_r.detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5
        assert float((h_r.detach().sum(dim=-2) - 1.0).abs().max()) < 1e-5
        assert float(torch.linalg.svdvals(h_r.detach()).max()) <= 1.0 + 1e-5


def test_mhc_loop_k12_composition_stability_vs_unconstrained_and_identity_controls() -> None:
    """Verify K=12 stability vs unconstrained explosion, contractive H_post & matched controls."""
    torch.manual_seed(23)
    dim = 32
    n_assets = 48
    n_streams = 4

    # Invalid contractive alpha_post > 0.90 or conflicting controls must raise ValueError
    with pytest.raises(ValueError):
        ManifoldHyperConnectionLoop(dim, n_streams=n_streams, alpha_post=0.95)
    with pytest.raises(ValueError):
        ManifoldHyperConnectionLoop(
            dim, n_streams=n_streams, identity_res_control=True, unconstrained_control=True
        )

    mhc = ManifoldHyperConnectionLoop(
        dim, n_streams=n_streams, sinkhorn_iters=10, alpha_post=0.85, dynamic_routing=False
    )
    mhc_id = ManifoldHyperConnectionLoop(
        dim,
        n_streams=n_streams,
        sinkhorn_iters=10,
        alpha_post=0.85,
        identity_res_control=True,
        dynamic_routing=False,
    )
    mhc_unc = ManifoldHyperConnectionLoop(
        dim,
        n_streams=n_streams,
        sinkhorn_iters=10,
        alpha_post=0.85,
        unconstrained_control=True,
        dynamic_routing=False,
    )

    # Share identical raw_H_res with spectral norm > 1.6 across mhc and mhc_unc!
    raw_unstable = torch.eye(n_streams) * 1.45 + torch.full((n_streams, n_streams), 0.15)
    with torch.no_grad():
        mhc.raw_H_res.copy_(raw_unstable)
        mhc_unc.raw_H_res.copy_(raw_unstable)

    # 1) Check expand/collapse init properties (non-collapsed streams, mean-preserving readout)
    h0 = torch.randn(n_assets, dim)
    x0 = mhc.expand(h0)
    assert x0.shape == (n_assets, n_streams, dim)
    # Streams must NOT start identically collapsed
    s0 = x0[:, 0, :].reshape(-1)
    s1 = x0[:, 1, :].reshape(-1)
    assert not torch.allclose(s0, s1, atol=1e-4)
    # Deterministic expand & near-identity collapse at init
    x0_repeat = mhc.expand(h0)
    assert torch.equal(x0, x0_repeat)
    h_rt = mhc.collapse(x0)
    assert torch.allclose(h_rt, h0, atol=1e-5)

    # 2) Verify H_res / H_pre / H_post mathematical invariants across all 3 modes
    h_res, h_pre, h_post = mhc.compute_routing(x0)
    h_res_d, h_pre_d, h_post_d = h_res.detach(), h_pre.detach(), h_post.detach()
    assert float((h_res_d.sum(dim=-1) - 1.0).abs().max()) < 1e-5
    assert float((h_res_d.sum(dim=-2) - 1.0).abs().max()) < 1e-5
    assert float(torch.linalg.svdvals(h_res_d).max()) <= 1.0 + 1e-5
    assert float((h_pre_d.sum(dim=-1) - 1.0).abs().max()) < 1e-6
    assert float(h_pre_d.min()) >= 0.0
    assert float(h_post_d.min()) >= 0.0 and float(h_post_d.max()) <= 0.85 + 1e-6

    h_res_id, _, _ = mhc_id.compute_routing(x0)
    assert torch.equal(h_res_id, torch.eye(n_streams))
    # Dynamic routing + identity_res_control compatibility check
    mhc_id_dyn = ManifoldHyperConnectionLoop(
        dim, n_streams=n_streams, identity_res_control=True, dynamic_routing=True
    )
    x_id_dyn, _ = mhc_id_dyn.step(mhc_id_dyn.expand(h0), lambda u: u * 0.1)
    assert x_id_dyn.shape == x0.shape and torch.isfinite(x_id_dyn).all()

    h_res_unc, _, _ = mhc_unc.compute_routing(x0)
    assert torch.allclose(h_res_unc, raw_unstable, atol=1e-6)

    # 3) K=12 composition stability: pure transport (F_k = 0) AND bounded nonlinear F_k
    zero_fn = lambda u: torch.zeros_like(u)  # noqa: E731
    x_mhc = x0.clone()
    x_id = mhc_id.expand(h0)
    x_unc = mhc_unc.expand(h0)
    h_res_pow_mhc = torch.eye(n_streams)
    h_res_pow_unc = torch.eye(n_streams)
    for _ in range(12):
        x_mhc, _ = mhc.step(x_mhc, zero_fn)
        x_id, _ = mhc_id.step(x_id, zero_fn)
        x_unc, _ = mhc_unc.step(x_unc, zero_fn)
        h_res_pow_mhc = h_res @ h_res_pow_mhc
        h_res_pow_unc = h_res_unc @ h_res_pow_unc

    norm_0 = float(x0.detach().norm())
    norm_mhc_12 = float(x_mhc.detach().norm())
    norm_id_12 = float(x_id.detach().norm())
    norm_unc_12 = float(x_unc.detach().norm())

    # Birkhoff polytope is closed under composition -> ||H_res^12||_2 == 1.0, zero explosion!
    assert float(torch.linalg.svdvals(h_res_pow_mhc.detach()).max()) <= 1.0 + 1e-5
    assert norm_mhc_12 <= norm_0 * (1.0 + 1e-4)
    assert math.isclose(norm_id_12, float(mhc_id.expand(h0).detach().norm()), rel_tol=1e-5)
    # Unconstrained HC explodes exponentially over K=12 steps (> 100x)!
    assert float(torch.linalg.svdvals(h_res_pow_unc.detach()).max()) > 100.0
    assert norm_unc_12 > norm_0 * 50.0

    # With a nonzero bounded block F_k over K=12 steps: mHC stays well-bounded vs unconstrained
    block = nn.Sequential(RMSNormSOTA(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
    with torch.no_grad():
        for m in block.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)
    out_mhc, _ = mhc(h0, block, n_steps=12)
    out_unc, _ = mhc_unc(h0, block, n_steps=12)
    assert torch.isfinite(out_mhc).all()
    assert float(out_mhc.detach().norm()) < float(h0.detach().norm()) * 15.0
    assert float(out_unc.detach().norm()) > float(out_mhc.detach().norm()) * 10.0


def test_mhc_loop_breaks_stagnant_cka_below_099_while_bounded() -> None:
    """mHC drops mean_adjacent_cka cleanly below 0.99 on a looped block vs stagnant 1-stream."""
    torch.manual_seed(31)
    n_assets, dim = 128, 64
    h0 = torch.randn(n_assets, dim)

    # Synthetic weight-tied transform F_k
    w1 = nn.Linear(dim, dim, bias=False)
    w2 = nn.Linear(dim, dim, bias=False)
    norm = RMSNormSOTA(dim)
    with torch.no_grad():
        nn.init.orthogonal_(w1.weight, gain=1.2)
        nn.init.orthogonal_(w2.weight, gain=1.2)

    def block_fn(u: torch.Tensor) -> torch.Tensor:
        return w2(torch.nn.functional.silu(w1(norm(u))))

    # 1) Old 1-stream damped tanh Banach loop (simulating F2/F3/F4 stagnation > 0.99)
    z = h0.clone()
    traj_banach = [z]
    for _ in range(4):
        delta = 0.90 * torch.tanh(0.25 * block_fn(z))
        z = 0.90 * 0.85 * z + 0.10 * 0.85 * h0 + 0.15 * delta
        traj_banach.append(z)
    cka_banach = [
        compute_linear_cka(traj_banach[k], traj_banach[k + 1]) for k in range(len(traj_banach) - 1)
    ]
    mean_cka_banach = sum(cka_banach) / len(cka_banach)
    assert mean_cka_banach > 0.99, f"Expected stagnant Banach CKA > 0.99, got {mean_cka_banach:.5f}"

    # 2) mHC multi-stream contractive loop: breaks stagnation cleanly below 0.99 while bounded!
    mhc = ManifoldHyperConnectionLoop(dim, n_streams=4, sinkhorn_iters=10, alpha_post=0.85)
    h_out, diag = mhc(h0, block_fn, n_steps=4, return_trajectory=True)
    traj_mhc = diag["trajectory"]
    assert isinstance(traj_mhc, list) and len(traj_mhc) == 5

    cka_mhc = [compute_linear_cka(traj_mhc[k], traj_mhc[k + 1]) for k in range(len(traj_mhc) - 1)]
    mean_cka_mhc = sum(cka_mhc) / len(cka_mhc)
    assert mean_cka_mhc < 0.99, f"Expected mHC mean_adjacent_cka < 0.99, got {mean_cka_mhc:.5f}"
    assert mean_cka_mhc < mean_cka_banach - 0.01
    assert torch.isfinite(h_out).all()
    assert float(h_out.detach().norm()) < float(h0.detach().norm()) * 8.0


def test_mhc_loop_bf16_autocast_compile_dynamic_and_zero_runtime_syncs() -> None:
    """mHC is BF16-safe, torch.compile(default, dynamic=True) clean, and 0 runtime host-syncs."""
    torch.manual_seed(41)
    dim = 32

    class _WrappedMHCLoop(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mhc = ManifoldHyperConnectionLoop(dim, n_streams=4, sinkhorn_iters=10)
            self.norm = RMSNormSOTA(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            out, _ = self.mhc(
                h,
                lambda u: self.fc2(torch.nn.functional.silu(self.fc1(self.norm(u)))),
                n_steps=3,
            )
            return out

    mod = _WrappedMHCLoop()
    # Runtime zero-sync check + BF16 autocast forward/backward
    with _forbid_runtime_host_syncs():
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_bf = torch.randn(36, dim, dtype=torch.bfloat16, requires_grad=True)
            y_bf = mod(h_bf)
            loss_bf = y_bf.float().pow(2).mean()
        loss_bf.backward()
    assert torch.isfinite(y_bf).all()
    assert h_bf.grad is not None and torch.isfinite(h_bf.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())

    # torch.compile(mode="default", dynamic=True) across changing asset counts N
    compiled = torch.compile(_WrappedMHCLoop(), mode="default", dynamic=True)
    for n_assets in (20, 36):
        h = torch.randn(n_assets, dim, requires_grad=True)
        out = compiled(h)
        assert out.shape == (n_assets, dim) and torch.isfinite(out).all()
        out.pow(2).mean().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


# ---------------------------------------------------------------------------
# 2. ScheduleFreeMuonOptimizer (SF-Muon) + PeriodicASAMController
# ---------------------------------------------------------------------------


class _HybridMoEToyNet(nn.Module):
    """Toy network covering 2D hidden, 3D MoE experts, 1D norm/bias, router, embed & alpha_head."""

    def __init__(self, width: int = 32, in_dim: int = 16) -> None:
        super().__init__()
        self.enc_prices = nn.Linear(in_dim, width)
        self.embed = nn.Embedding(8, width)
        self.hidden_proj = nn.Linear(width, width, bias=False)
        self.routed_w1 = nn.Parameter(torch.randn(4, width, width) / math.sqrt(width))
        self.routed_w2 = nn.Parameter(torch.randn(4, width, width) / math.sqrt(width))
        self.router_proj = nn.Linear(width, 4)
        self.norm = RMSNormSOTA(width)
        self.alpha_head = nn.Linear(width, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = torch.arange(x.shape[0], device=x.device) % 8
        h = torch.nn.functional.silu(self.enc_prices(x) + self.embed(idx))
        h = h + torch.nn.functional.silu(self.hidden_proj(h))
        gates = torch.softmax(self.router_proj(h), dim=-1)  # [N, 4]
        e1 = torch.nn.functional.silu(torch.einsum("nd,edk->nek", h, self.routed_w1))
        e2 = torch.einsum("nek,ekd->ned", e1, self.routed_w2)
        h = h + torch.einsum("ne,ned->nd", gates, e2)
        return self.alpha_head(self.norm(h))


def test_sf_muon_eval_train_idempotency_2d_3d_moe_and_eval_guard() -> None:
    """SF-Muon routes 2D/3D hidden to NS-5, 1D/router/embed/head to SF-AdamW, exact eval/train."""
    torch.manual_seed(53)
    model = _HybridMoEToyNet(width=24, in_dim=12)
    opt = ScheduleFreeMuonOptimizer(
        model,
        lr=2e-2,
        weight_decay=1e-3,
        warmup_steps=2,
        cautious_weight_decay=True,
    )

    # Verify parameter partitioning: hidden_proj & 3D MoE routed_w1/w2 are Muon;
    # 1D norm/bias, router_proj, embed, alpha_head are SF-AdamW!
    p_is_muon: dict[int, bool] = {}
    for g in opt.param_groups:
        for p in g["params"]:
            p_is_muon[id(p)] = bool(g.get("use_muon", False))

    assert p_is_muon[id(model.hidden_proj.weight)] is True
    assert p_is_muon[id(model.routed_w1)] is True
    assert p_is_muon[id(model.routed_w2)] is True
    assert p_is_muon[id(model.router_proj.weight)] is False
    assert p_is_muon[id(model.embed.weight)] is False
    assert p_is_muon[id(model.alpha_head.weight)] is False
    assert p_is_muon[id(model.norm.weight)] is False

    x = torch.randn(32, 12)
    y = torch.stack([x[:, 0] - 0.5 * x[:, 1], 0.4 * x[:, 2] + x[:, 3]], dim=-1)

    init_loss = float(torch.nn.functional.mse_loss(model(x), y).detach())
    with _forbid_runtime_host_syncs():
        for _ in range(15):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()

    # Exact train()/eval() idempotency & Polyak iterate parity
    y_train_snap = [p.detach().clone() for p in model.parameters()]
    opt.train()  # idempotent no-op when already in train
    for s, p in zip(y_train_snap, model.parameters(), strict=True):
        assert torch.equal(s, p.detach())

    with _forbid_runtime_host_syncs():
        opt.eval()
    x_eval_snap = [p.detach().clone() for p in model.parameters()]
    opt.eval()  # idempotent no-op when already in eval
    for s, p in zip(x_eval_snap, model.parameters(), strict=True):
        assert torch.equal(s, p.detach())

    # Polyak x_t differs from y_t on BOTH Muon and AdamW params and lowers loss cleanly
    assert any(not torch.allclose(a, b) for a, b in zip(y_train_snap, x_eval_snap, strict=True))
    assert not torch.allclose(
        y_train_snap[list(model.parameters()).index(model.routed_w1)],
        x_eval_snap[list(model.parameters()).index(model.routed_w1)],
    )
    eval_loss = float(torch.nn.functional.mse_loss(model(x), y).detach())
    assert eval_loss < init_loss * 0.5

    # Calling step() while in eval() MUST raise RuntimeError
    torch.nn.functional.mse_loss(model(x), y).backward()
    with pytest.raises(RuntimeError, match="eval"):
        opt.step()

    # Switching back to train() restores exact y_t (within FP32 lerp tolerance)
    with _forbid_runtime_host_syncs():
        opt.train()
    for s, p in zip(y_train_snap, model.parameters(), strict=True):
        assert torch.allclose(s, p.detach(), atol=1e-6, rtol=1e-6)

    # State dict roundtrip & BF16 parameter safety
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert all(torch.isfinite(p).all() for p in model.parameters())

    net_bf = _HybridMoEToyNet(width=16, in_dim=8).to(dtype=torch.bfloat16)
    opt_bf = ScheduleFreeMuonOptimizer(net_bf, lr=1e-2, weight_decay=1e-3, warmup_steps=1)
    x_bf = torch.randn(16, 8, dtype=torch.bfloat16)
    y_bf = torch.randn(16, 2, dtype=torch.bfloat16)
    for _ in range(4):
        opt_bf.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(net_bf(x_bf), y_bf).backward()
        opt_bf.step()
    opt_bf.eval()
    opt_bf.train()
    assert all(p.dtype == torch.bfloat16 and torch.isfinite(p).all() for p in net_bf.parameters())


def test_sf_muon_cautious_weight_decay_opposite_sign_zero_preservation() -> None:
    """Cautious WD applies exact 0.0 decay when g*y < 0 on BOTH Muon 2D and SF-AdamW 1D."""
    # 1) Diagonal 2D Muon parameter + 1D AdamW parameter with opposite signs (g * y < 0)
    w_init = torch.diag(torch.tensor([2.0, -3.0, 1.5, -2.5], dtype=torch.float32))
    b_init = torch.tensor([2.0, -3.0, 1.5, -2.5], dtype=torch.float32)
    # Strictly opposite signs: g * y < 0 everywhere on diagonal / 1D
    g_w_opp = torch.diag(torch.tensor([-0.5, 0.4, -0.3, 0.2], dtype=torch.float32))
    g_b_opp = torch.tensor([-0.5, 0.4, -0.3, 0.2], dtype=torch.float32)

    def _run_one(wd: float, cautious: bool, g_w: torch.Tensor, g_b: torch.Tensor):
        w = nn.Parameter(w_init.clone())
        b = nn.Parameter(b_init.clone())
        opt = ScheduleFreeMuonOptimizer(
            [
                {"params": [w], "lr": 1e-2, "weight_decay": wd, "use_muon": True},
                {"params": [b], "lr": 1e-2, "weight_decay": wd, "use_muon": False},
            ],
            cautious_weight_decay=cautious,
            warmup_steps=0,
        )
        w.grad = g_w.clone()
        b.grad = g_b.clone()
        opt.step()
        return w.detach().clone(), b.detach().clone()

    w_zero, b_zero = _run_one(0.0, False, g_w_opp, g_b_opp)
    w_caut, b_caut = _run_one(5.0, True, g_w_opp, g_b_opp)
    w_std, b_std = _run_one(5.0, False, g_w_opp, g_b_opp)

    # Opposite-sign coordinates: cautious WD MUST match wd=0.0 BIT-EXACTLY (0.0 decay)!
    assert torch.equal(w_caut, w_zero)
    assert torch.equal(b_caut, b_zero)
    # Standard WD differs materially on opposite-sign coordinates
    assert float((w_std - w_zero).abs().max()) > 0.05
    assert float((b_std - b_zero).abs().max()) > 0.05

    # Same-sign coordinates (g * y > 0): cautious WD MUST match standard WD BIT-EXACTLY!
    g_w_same = -g_w_opp
    g_b_same = -g_b_opp
    w_caut_s, b_caut_s = _run_one(5.0, True, g_w_same, g_b_same)
    w_std_s, b_std_s = _run_one(5.0, False, g_w_same, g_b_same)
    assert torch.equal(w_caut_s, w_std_s)
    assert torch.equal(b_caut_s, b_std_s)


def test_sf_muon_mup_param_groups_respect_and_ill_conditioned_quadratic() -> None:
    """SF-Muon respects exact muP per-group LRs and beats plain AdamW on ill-conditioned quad."""
    torch.manual_seed(67)
    base_width, width, base_lr = 16, 32, 4e-4
    scaled_lr = base_lr * (base_width / width)

    model = _HybridMoEToyNet(width=width, in_dim=12)
    mup_groups = apply_mup_init_and_param_groups(
        model, base_width=base_width, width=width, base_lr=base_lr, weight_decay=1e-2
    )
    opt = ScheduleFreeMuonOptimizer(mup_groups, warmup_steps=2, cautious_weight_decay=True)

    p_to_group = {id(p): g for g in opt.param_groups for p in g["params"]}
    # Hidden 2D & 3D MoE automatically get Muon + exact muP scaled LR
    assert p_to_group[id(model.hidden_proj.weight)]["use_muon"] is True
    assert math.isclose(p_to_group[id(model.hidden_proj.weight)]["lr"], scaled_lr, rel_tol=1e-9)
    assert p_to_group[id(model.routed_w1)]["use_muon"] is True
    assert math.isclose(p_to_group[id(model.routed_w1)]["lr"], scaled_lr, rel_tol=1e-9)
    # Readout keeps SF-AdamW + exact muP scaled LR
    assert p_to_group[id(model.alpha_head.weight)]["use_muon"] is False
    assert math.isclose(p_to_group[id(model.alpha_head.weight)]["lr"], scaled_lr, rel_tol=1e-9)
    # Input encoder, router, norm keep SF-AdamW + exact 1.0x base_lr
    assert p_to_group[id(model.enc_prices.weight)]["use_muon"] is False
    assert math.isclose(p_to_group[id(model.enc_prices.weight)]["lr"], base_lr, rel_tol=1e-9)
    assert p_to_group[id(model.router_proj.weight)]["use_muon"] is False
    assert math.isclose(p_to_group[id(model.router_proj.weight)]["lr"], base_lr, rel_tol=1e-9)
    assert p_to_group[id(model.norm.weight)]["weight_decay"] == 0.0

    # Ill-conditioned rotated matrix quadratic: 0.5 * ||(W - W*) @ Q @ diag(s) @ Q^T||_F^2
    # where condition number kappa(A^T A) = (s_max / s_min)^2 = 1e4 in a rotated basis Q!
    d = 16
    q_mat, _ = torch.linalg.qr(torch.randn(d, d))
    s_vals = torch.logspace(-1.0, 1.0, d)
    a_mat = q_mat @ torch.diag(s_vals) @ q_mat.T
    w_star = torch.randn(d, d) * 0.25
    w0 = torch.zeros(d, d)

    def _quad_loss(w_p: torch.Tensor) -> torch.Tensor:
        diff = (w_p - w_star) @ a_mat
        return 0.5 * diff.pow(2).sum()

    w_sfm = nn.Parameter(w0.clone())
    w_adam = nn.Parameter(w0.clone())
    opt_sfm = ScheduleFreeMuonOptimizer(
        [{"params": [w_sfm], "lr": 1e-1, "weight_decay": 0.0, "use_muon": True}],
        warmup_steps=5,
    )
    opt_adam = torch.optim.AdamW([w_adam], lr=1e-1, weight_decay=0.0)

    for _ in range(150):
        opt_sfm.zero_grad(set_to_none=True)
        _quad_loss(w_sfm).backward()
        opt_sfm.step()

        opt_adam.zero_grad(set_to_none=True)
        _quad_loss(w_adam).backward()
        opt_adam.step()

    opt_sfm.eval()
    err_sfm = float((w_sfm.detach() - w_star).norm())
    err_adam = float((w_adam.detach() - w_star).norm())
    loss_sfm = float(_quad_loss(w_sfm.detach()))
    loss_adam = float(_quad_loss(w_adam.detach()))
    assert err_sfm < err_adam * 0.35, f"SF-Muon err {err_sfm:.4f} not << AdamW {err_adam:.4f}"
    assert loss_sfm < loss_adam * 0.1, f"SF-Muon loss {loss_sfm:.4e} not << AdamW {loss_adam:.4e}"


def test_periodic_asam_trigger_schedule_sharpness_flattening_nan_restore_and_zero_sync() -> None:
    """PeriodicASAM triggers strictly on t%k==0, flattens sharpness, restores NaN grads, 0 sync."""
    torch.manual_seed(71)

    # 1) Strict trigger schedule on t % k == 0 (k=4 -> steps {0, 4, 8} out of 0..11)
    p_sched = nn.Parameter(torch.tensor([1.0, -1.0]))
    opt_sched = torch.optim.SGD([p_sched], lr=1e-2)
    ctrl_sched = PeriodicASAMController(opt_sched, rho=0.05, period_k=4, eta=1e-2)

    triggered_steps: list[int] = []
    closure_calls: list[int] = []

    with _forbid_runtime_host_syncs():
        for t in range(12):
            opt_sched.zero_grad(set_to_none=True)
            (0.5 * p_sched.pow(2).sum()).backward()

            def _closure(step_i: int = t) -> torch.Tensor:
                closure_calls.append(step_i)
                opt_sched.zero_grad(set_to_none=True)
                loss_c = 0.5 * p_sched.pow(2).sum()
                loss_c.backward()
                return loss_c

            _, did_asam = ctrl_sched.step(_closure)
            if did_asam:
                triggered_steps.append(t)

    assert triggered_steps == [0, 4, 8]
    assert closure_calls == [0, 4, 8]
    assert ctrl_sched.step_count == 12
    assert ctrl_sched.asam_steps == 3
    assert ctrl_sched.regular_steps == 9

    # 2) Sharpness flattening on synthetic sharp-vs-flat 2D basin (y ~ 1.0 non-zero scale):
    #    f_t(x, y) = 0.5 * exp(-2.5 * x) * (y - 1.0 - delta_t)^2 + 0.02 * (x + 1.0)^2
    #    Curvature along y is exp(-2.5 * x): SHARP for x < 0, FLAT for x > 0!
    def _basin_loss(xy: torch.Tensor, delta_y: float) -> torch.Tensor:
        x_v, y_v = xy[0], xy[1]
        curv = torch.exp((-2.5 * x_v).clamp(-8.0, 8.0))
        return 0.5 * curv * (y_v - 1.0 - delta_y).pow(2) + 0.02 * (x_v + 1.0).pow(2)

    def _sharpness_proxy(xy: torch.Tensor) -> float:
        # Exact Hessian eigenvalue along the valley wall y: exp(-2.5 * x)
        return float(torch.exp(-2.5 * xy[0].detach()))

    xy_base = nn.Parameter(torch.tensor([-0.6, 1.25], dtype=torch.float32))
    xy_asam = nn.Parameter(xy_base.detach().clone())

    opt_base = torch.optim.SGD([xy_base], lr=0.03)
    opt_asam = torch.optim.SGD([xy_asam], lr=0.03)
    ctrl_asam = PeriodicASAMController(opt_asam, rho=0.25, period_k=4, eta=0.05)

    for t in range(200):
        delta_y = 0.10 if (t % 2 == 0) else -0.10
        opt_base.zero_grad(set_to_none=True)
        _basin_loss(xy_base, delta_y).backward()
        opt_base.step()

        opt_asam.zero_grad(set_to_none=True)
        _basin_loss(xy_asam, delta_y).backward()

        def _basin_closure(dy: float = delta_y) -> torch.Tensor:
            opt_asam.zero_grad(set_to_none=True)
            loss_c = _basin_loss(xy_asam, dy)
            loss_c.backward()
            return loss_c

        ctrl_asam.step(_basin_closure)

    sharp_base = _sharpness_proxy(xy_base)
    sharp_asam = _sharpness_proxy(xy_asam)
    assert sharp_asam < sharp_base * 0.75, (
        f"Expected PeriodicASAM sharpness ({sharp_asam:.3f}) < 0.75 * base ({sharp_base:.3f})"
    )

    # 3) Exact weight & state restoration on NaN/Inf gradients (with SF-Muon!) + 0 host-syncs
    net = _HybridMoEToyNet(width=16, in_dim=8)
    sf_opt = ScheduleFreeMuonOptimizer(net, lr=1e-2, weight_decay=1e-2, warmup_steps=1)
    ctrl_sf = PeriodicASAMController(sf_opt, rho=0.05, period_k=2, eta=1e-2)
    x_in = torch.randn(16, 8)
    y_in = torch.randn(16, 2)

    # Warm up 2 clean steps so SF-Muon state (x, z, exp_avg_sq) is populated
    with _forbid_runtime_host_syncs():
        for _ in range(2):
            sf_opt.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(net(x_in), y_in).backward()

            def _clean_closure() -> torch.Tensor:
                sf_opt.zero_grad(set_to_none=True)
                loss_c = torch.nn.functional.mse_loss(net(x_in), y_in)
                loss_c.backward()
                return loss_c

            ctrl_sf.step(_clean_closure)

    # Step 2 (2 % 2 == 0 -> ASAM step): inject NaN into first-step gradient
    snap_before_nan1 = [p.detach().clone() for p in net.parameters()]
    state_x_before = {
        id(p): copy.deepcopy(sf_opt.state[p]["x"])
        for p in net.parameters()
        if "x" in sf_opt.state[p]
    }
    sf_opt.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(net(x_in), y_in).backward()
    assert net.hidden_proj.weight.grad is not None
    net.hidden_proj.weight.grad[0, 0] = float("nan")

    with _forbid_runtime_host_syncs():
        ctrl_sf.step(_clean_closure)

    for before, p in zip(snap_before_nan1, net.parameters(), strict=True):
        assert torch.equal(before, p.detach()), "NaN first-step grad must restore exact weights!"
    for p in net.parameters():
        if id(p) in state_x_before:
            assert torch.equal(sf_opt.state[p]["x"], state_x_before[id(p)])
    assert ctrl_sf.last_found_inf is not None and bool(ctrl_sf.last_found_inf)

    # Step 3 (non-ASAM step): inject Inf gradient -> STILL restores exact weights!
    snap_before_inf = [p.detach().clone() for p in net.parameters()]
    sf_opt.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(net(x_in), y_in).backward()
    net.alpha_head.weight.grad[0, 0] = float("inf")
    with _forbid_runtime_host_syncs():
        ctrl_sf.step(_clean_closure)
    for before, p in zip(snap_before_inf, net.parameters(), strict=True):
        assert torch.equal(before, p.detach()), "Inf non-ASAM grad must restore exact weights!"

    # Step 4 (4 % 2 == 0 -> ASAM step): clean grad 1, NaN in second-step closure grad!
    snap_before_nan2 = [p.detach().clone() for p in net.parameters()]
    sf_opt.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(net(x_in), y_in).backward()

    def _nan2_closure() -> torch.Tensor:
        sf_opt.zero_grad(set_to_none=True)
        loss_c = torch.nn.functional.mse_loss(net(x_in), y_in)
        loss_c.backward()
        assert net.routed_w1.grad is not None
        net.routed_w1.grad[0, 0, 0] = float("nan")
        return loss_c

    with _forbid_runtime_host_syncs():
        ctrl_sf.step(_nan2_closure)

    for before, p in zip(snap_before_nan2, net.parameters(), strict=True):
        assert torch.equal(before, p.detach()), "NaN second-step grad must restore exact weights!"
    assert ctrl_sf.last_found_inf is not None and bool(ctrl_sf.last_found_inf)

    # Verify step-0 NaN restoration BEFORE optimizer state is initialized
    p_s0 = nn.Parameter(torch.tensor([1.5, -2.0], dtype=torch.float32))
    opt_s0 = ScheduleFreeMuonOptimizer([p_s0], lr=1e-1, weight_decay=0.5, warmup_steps=0)
    ctrl_s0 = PeriodicASAMController(opt_s0, rho=0.05, period_k=2, eta=1e-2)
    snap_s0 = p_s0.detach().clone()
    p_s0.grad = torch.tensor([float("nan"), 0.5])

    def _s0_closure() -> torch.Tensor:
        opt_s0.zero_grad(set_to_none=True)
        loss_s0 = 0.5 * p_s0.pow(2).sum()
        loss_s0.backward()
        return loss_s0

    with _forbid_runtime_host_syncs():
        ctrl_s0.step(_s0_closure)
    assert torch.equal(p_s0.detach(), snap_s0)
    assert torch.equal(opt_s0.state[p_s0]["x"], snap_s0)
    assert torch.equal(opt_s0.state[p_s0]["z"], snap_s0)

    # Verify SF-Muon train()/eval() parity remained intact after NaN/Inf recovery!
    assert all(g.get("train_mode", True) for g in sf_opt.param_groups)
    sf_opt.eval()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    sf_opt.train()
    for before, p in zip(snap_before_nan2, net.parameters(), strict=True):
        assert torch.allclose(before, p.detach(), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 3. NonlinearHolographicReadoutAdapter (F2 IB_rbf >> IB_lin gap)
# ---------------------------------------------------------------------------


def test_nonlinear_readout_adapter_near_identity_init_param_budget_and_identity_control() -> None:
    """Near-identity at init (<0.05 rel diff), <1.5% params, identity_control, FP64 parity."""
    torch.manual_seed(83)
    dim = 128
    adapter = NonlinearHolographicReadoutAdapter(dim, gamma_init=1e-2)
    adapter_zero = NonlinearHolographicReadoutAdapter(dim, gamma_init=0.0)
    adapter_id = NonlinearHolographicReadoutAdapter(dim, identity_control=True)

    # Parameter budget: <1.5% of a 3M-param F2 backbone (< 45,000 params for D=128)
    n_params = sum(p.numel() for p in adapter.parameters())
    assert n_params < 45_000, f"Expected lightweight adapter <45k params at D=128, got {n_params}"

    # Near-identity at init: ||out - h|| / ||h|| < 0.05
    h = torch.randn(128, dim)
    out = adapter(h)
    assert out.shape == h.shape
    rel_diff = float((out.detach() - h).norm() / h.norm().clamp_min(1e-8))
    assert rel_diff < 0.05, f"Expected near-identity rel diff < 0.05, got {rel_diff:.5f}"

    # Exact zero-init option: bit-exact identity at step 0, with live non-zero gamma.grad!
    out_z = adapter_zero(h)
    assert torch.equal(out_z, h)
    (out_z * torch.randn_like(h)).sum().backward()
    assert adapter_zero.layer_scale.gamma.grad is not None
    assert float(adapter_zero.layer_scale.gamma.grad.abs().sum()) > 1e-6

    # Matched identity control returns h unchanged
    out_id = adapter_id(h)
    assert torch.equal(out_id, h)

    # FP64 reference parity + adversarial scales (1e-4 .. 1e4)
    a64 = copy.deepcopy(adapter).double()
    h_adv_64 = torch.cat(
        [
            torch.randn(16, dim, dtype=torch.float64),
            torch.randn(8, dim, dtype=torch.float64) * 1e3,
            torch.randn(8, dim, dtype=torch.float64) * 1e-4,
            torch.full((4, dim), 7.5, dtype=torch.float64),
        ],
        dim=0,
    )
    ref_64 = a64(h_adv_64)
    out_32 = adapter(h_adv_64.float())
    assert torch.isfinite(out_32).all()
    assert torch.allclose(out_32.double(), ref_64, rtol=1e-4, atol=1e-4)


def test_nonlinear_readout_adapter_unlocks_xor_and_quadratic_radial_ic() -> None:
    """Strictly unlocks nonlinear XOR + quadratic-radial latent IC where linear head gets ~0."""
    torch.manual_seed(97)
    dim = 32
    n_train, n_test = 1024, 512

    def _make_holographic_batch(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Normalized latent mimicking F2's holographic representation where linear readout fails
        raw = torch.randn(n, dim)
        h = raw / (raw.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
        # Pure nonlinear XOR + quadratic-radial subspace contrast (zero linear correlation with h!)
        y = 1.5 * (h[:, 0] * h[:, 1]) + 0.8 * (
            (h[:, 2].pow(2) + h[:, 3].pow(2)) - (h[:, 4].pow(2) + h[:, 5].pow(2))
        )
        return h, y.unsqueeze(-1)

    h_tr, y_tr = _make_holographic_batch(n_train)
    h_te, y_te = _make_holographic_batch(n_test)

    # Baseline: identity_control=True + linear alpha_head
    base_adapter = NonlinearHolographicReadoutAdapter(dim, identity_control=True)
    base_head = nn.Linear(dim, 1)
    opt_base = torch.optim.AdamW(
        list(base_adapter.parameters()) + list(base_head.parameters()), lr=1e-2, weight_decay=1e-4
    )

    # Wave-4 treatment: NonlinearHolographicReadoutAdapter + linear alpha_head
    nl_adapter = NonlinearHolographicReadoutAdapter(dim, gamma_init=1e-2)
    nl_head = nn.Linear(dim, 1)
    opt_nl = torch.optim.AdamW(
        list(nl_adapter.parameters()) + list(nl_head.parameters()), lr=1e-2, weight_decay=1e-4
    )

    for _ in range(250):
        opt_base.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(base_head(base_adapter(h_tr)), y_tr).backward()
        opt_base.step()

        opt_nl.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(nl_head(nl_adapter(h_tr)), y_tr).backward()
        opt_nl.step()

    with torch.no_grad():
        ic_base = _spearman_corr_torch(base_head(base_adapter(h_te)), y_te)
        ic_nl = _spearman_corr_torch(nl_head(nl_adapter(h_te)), y_te)

    assert abs(ic_base) < 0.15, f"Expected linear-only baseline IC ~0.0, got {ic_base:.4f}"
    assert ic_nl > 0.70, f"Expected NonlinearHolographicReadoutAdapter IC > 0.70, got {ic_nl:.4f}"
    assert ic_nl > ic_base + 0.55


def test_nonlinear_readout_adapter_bf16_compile_dynamic_nan_safety_and_zero_syncs() -> None:
    """Adapter passes BF16 autocast, torch.compile(default, dynamic=True), NaN-safety, 0 syncs."""
    torch.manual_seed(109)
    dim = 32
    adapter = NonlinearHolographicReadoutAdapter(dim, gamma_init=1e-2)

    # 1) BF16 autocast + runtime host-sync ban
    with _forbid_runtime_host_syncs():
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_bf = torch.randn(40, dim, dtype=torch.bfloat16, requires_grad=True)
            out_bf = adapter(h_bf)
            loss_bf = out_bf.float().pow(2).mean()
        loss_bf.backward()
    assert torch.isfinite(out_bf).all()
    assert h_bf.grad is not None and torch.isfinite(h_bf.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())

    # 2) NaN & Inf input safety: finite output AND zero NaN backward grad leak!
    adapter.zero_grad(set_to_none=True)
    h_bad = torch.randn(24, dim)
    h_bad[0, 3] = float("nan")
    h_bad[1, 7] = float("inf")
    h_bad[2, 0] = float("-inf")
    h_bad = h_bad.requires_grad_(True)
    out_bad = adapter(h_bad)
    assert torch.isfinite(out_bad).all()
    out_bad.pow(2).mean().backward()
    assert h_bad.grad is not None and torch.isfinite(h_bad.grad).all()
    assert float(h_bad.grad[0, 3]) == 0.0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())

    # 3) torch.compile(mode="default", dynamic=True) across changing N
    compiled = torch.compile(
        NonlinearHolographicReadoutAdapter(dim, gamma_init=1e-2), mode="default", dynamic=True
    )
    for n_assets in (16, 48):
        h = torch.randn(n_assets, dim, requires_grad=True)
        out = compiled(h)
        assert out.shape == (n_assets, dim) and torch.isfinite(out).all()
        out.sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


# ---------------------------------------------------------------------------
# 4. #296 Adversarial Regressions: ASAM Eq.7 Scale-Invariance, 0-Sync NaN Step
#    Rollback, router_lr_scale in from_mup, and mHC Non-Muon Classification
# ---------------------------------------------------------------------------


def test_p0_1_periodic_asam_exact_kwon_eq7_scale_invariance() -> None:
    """#296 P0-1: exact Kwon et al. Eq. 7 pert = rho*(|w|+eta)^2*g/||(|w|+eta)*g||_2 invariance."""
    w0 = torch.tensor([0.02, -0.5, 1.2, -3.0], dtype=torch.float64)
    g0 = torch.tensor([0.8, -0.3, 0.2, 0.1], dtype=torch.float64)

    rel_perts: list[torch.Tensor] = []
    for scale_c in (1.0, 10.0, 100.0):
        w = nn.Parameter((w0 * scale_c).clone())
        opt = torch.optim.SGD([w], lr=1e-2)
        ctrl = PeriodicASAMController(opt, rho=0.05, period_k=1, eta=0.0)
        w.grad = (g0 / scale_c).clone()
        assert ctrl.first_step(zero_grad=False) is True
        pert = w.detach() - (w0 * scale_c)
        rel_perts.append(pert / (w0 * scale_c))

    assert torch.allclose(rel_perts[0], rel_perts[1], atol=1e-6, rtol=1e-5)
    assert torch.allclose(rel_perts[0], rel_perts[2], atol=1e-6, rtol=1e-5)


def test_p0_2_sf_muon_nan_rollback_preserves_exact_step_weight_sum_and_zero_clones() -> None:
    """#296 P0-2: 3 NaN steps leave step=0, weight_sum=0.0, and 1st clean step matches fresh opt."""
    torch.manual_seed(296)
    base_net = _HybridMoEToyNet(width=16, in_dim=8)
    net_nan = copy.deepcopy(base_net)
    net_clean = copy.deepcopy(base_net)

    opt_nan = ScheduleFreeMuonOptimizer(
        net_nan, lr=2e-2, weight_decay=1e-2, warmup_steps=4, cautious_weight_decay=True
    )
    opt_clean = ScheduleFreeMuonOptimizer(
        net_clean, lr=2e-2, weight_decay=1e-2, warmup_steps=4, cautious_weight_decay=True
    )
    ctrl_nan = PeriodicASAMController(opt_nan, rho=0.05, period_k=4, eta=1e-2)
    assert ctrl_nan._supports_native_found_inf is True

    x = torch.randn(16, 8)
    y = torch.randn(16, 2)

    # Run 3 consecutive NaN steps (t=0 ASAM, t=1 regular, t=2 regular!)
    for _ in range(3):
        opt_nan.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(net_nan(x), y).backward()
        assert net_nan.hidden_proj.weight.grad is not None
        net_nan.hidden_proj.weight.grad[0, 0] = float("nan")

        def _nan_closure() -> torch.Tensor:
            opt_nan.zero_grad(set_to_none=True)
            loss_c = torch.nn.functional.mse_loss(net_nan(x), y)
            loss_c.backward()
            return loss_c

        with _forbid_runtime_host_syncs():
            ctrl_nan.step(_nan_closure)

    # Verify exact step==0 and weight_sum==0.0 on EVERY parameter after 3 NaN steps
    for p in net_nan.parameters():
        st = opt_nan.state[p]
        assert int(st["step"].item()) == 0
        assert float(st["weight_sum"].item()) == 0.0

    # First real clean step (t=3, regular step -> direct SF-Muon step!) MUST match fresh opt_clean!
    opt_nan.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(net_nan(x), y).backward()
    with _forbid_runtime_host_syncs():
        ctrl_nan.step(None)

    opt_clean.zero_grad(set_to_none=True)
    torch.nn.functional.mse_loss(net_clean(x), y).backward()
    opt_clean.step()

    max_diff = max(
        float((pn.detach() - pc.detach()).abs().max())
        for pn, pc in zip(net_nan.parameters(), net_clean.parameters(), strict=True)
    )
    assert max_diff < 1e-6, f"3 NaN steps drifted 1st clean step by {max_diff:.2e}"
    opt_nan.eval()
    opt_clean.eval()
    max_x_diff = max(
        float((pn.detach() - pc.detach()).abs().max())
        for pn, pc in zip(net_nan.parameters(), net_clean.parameters(), strict=True)
    )
    assert max_x_diff < 1e-6, f"Polyak x_t drifted after 3 NaN steps by {max_x_diff:.2e}"


def test_p1_1_from_mup_router_lr_scale_and_mhc_non_muon_classification() -> None:
    """#296 P1-1: from_mup applies router_lr_scale & keeps ALL mHC params out of Muon NS-5."""

    class _Wave4CompositeNet(nn.Module):
        def __init__(self, width: int = 32) -> None:
            super().__init__()
            self.enc_prices = nn.Linear(12, width)
            self.hidden_fc = nn.Linear(width, width, bias=False)
            self.mhc = ManifoldHyperConnectionLoop(width, n_streams=4, dynamic_routing=True)
            self.nl_adapter = NonlinearHolographicReadoutAdapter(width, gamma_init=1e-2)
            self.router_gate = nn.Linear(width, 4)
            self.alpha_head = nn.Linear(width, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.nn.functional.silu(self.enc_prices(x))
            h, _ = self.mhc(h, lambda u: torch.nn.functional.silu(self.hidden_fc(u)), n_steps=2)
            return self.alpha_head(self.nl_adapter(h)) + 0.0 * self.router_gate(h).sum()

    net_mup = _Wave4CompositeNet(width=32)
    opt_mup = ScheduleFreeMuonOptimizer.from_mup(
        net_mup, base_width=16, width=32, base_lr=1e-3, weight_decay=1e-2, router_lr_scale=0.1
    )
    net_std = _Wave4CompositeNet(width=32)
    opt_std = ScheduleFreeMuonOptimizer(net_std, lr=1e-3, weight_decay=1e-2, router_lr_scale=0.1)

    for label, net, opt in (("from_mup", net_mup, opt_mup), ("direct", net_std, opt_std)):
        p_map = {id(p): g for g in opt.param_groups for p in g["params"]}

        # Router LR scale = 0.1 must be respected in BOTH modes!
        assert math.isclose(p_map[id(net.router_gate.weight)]["lr"], 1e-4, rel_tol=1e-9), (
            f"{label}: router_gate LR ignored router_lr_scale"
        )
        assert p_map[id(net.router_gate.weight)]["use_muon"] is False

        # ALL mHC parameters MUST stay out of Muon NS-5; expand phase & bias must have wd == 0!
        for name, p in net.mhc.named_parameters():
            grp = p_map[id(p)]
            assert grp["use_muon"] is False, f"{label}: mhc.{name} misrouted into Muon NS-5!"
        assert p_map[id(net.mhc.expand_phase)]["weight_decay"] == 0.0
        assert p_map[id(net.mhc.expand_bias)]["weight_decay"] == 0.0
        assert math.isclose(p_map[id(net.mhc.raw_H_res)]["lr"], 1e-4, rel_tol=1e-9)
        assert net.mhc.router_proj is not None
        assert math.isclose(p_map[id(net.mhc.router_proj.weight)]["lr"], 1e-4, rel_tol=1e-9)

        # True hidden 2D matrices (hidden_fc & SwiGLU FFN) DO enter Muon NS-5!
        assert p_map[id(net.hidden_fc.weight)]["use_muon"] is True
        assert p_map[id(net.nl_adapter.ffn.w_gate.weight)]["use_muon"] is True
        assert p_map[id(net.nl_adapter.layer_scale.gamma)]["use_muon"] is False
        assert p_map[id(net.nl_adapter.layer_scale.gamma)]["weight_decay"] == 0.0


def test_p1_verifier_mhc_nan_inf_row_isolation_zero_backward_leak() -> None:
    """#297 Supplemental P1: NaN/±Inf rows never leak NaN into mHC param grads or h.grad."""
    torch.manual_seed(297)
    dim = 16
    for dyn in (True, False):
        mhc = ManifoldHyperConnectionLoop(dim, n_streams=4, dynamic_routing=dyn)
        block = nn.Sequential(RMSNormSOTA(dim), nn.Linear(dim, dim), nn.SiLU())
        h_raw = torch.randn(4, dim)
        h_raw[0, 2] = float("nan")
        h_raw[1, 3] = float("inf")
        h_raw[1, 5] = float("-inf")
        h = h_raw.clone().requires_grad_(True)

        out, _ = mhc(h, block, n_steps=3)
        assert torch.isfinite(out).all()
        # Loss strictly on finite rows [2:] -> zero NaN in h.grad AND zero NaN in ALL mHC grads!
        out[2:].pow(2).sum().backward()

        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert torch.all(h.grad[:2] == 0.0)
        for name, p in mhc.named_parameters():
            assert p.grad is not None, f"Missing grad on mhc.{name} (dyn={dyn})"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on mhc.{name} (dyn={dyn})"
        for name, p in block.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Non-finite grad on block.{name} (dyn={dyn})"
            )

        # Also test full-batch backward (including corrupted rows) & direct step() NaN input
        mhc.zero_grad(set_to_none=True)
        h2 = h_raw.clone().requires_grad_(True)
        out2, _ = mhc(h2, block, n_steps=2)
        out2.pow(2).sum().backward()
        assert h2.grad is not None and torch.isfinite(h2.grad).all()
        assert float(h2.grad[0, 2]) == 0.0 and float(h2.grad[1, 3]) == 0.0
        for name, p in mhc.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Non-finite full-loss grad on mhc.{name} (dyn={dyn})"
            )


# ---------------------------------------------------------------------------
# 5. Global Blackwell / Dynamo Static Gates (0 Host-Syncs & 0 Runtime torch.tensor)
# ---------------------------------------------------------------------------


def test_wave4_static_zero_host_syncs_and_no_runtime_torch_tensor() -> None:
    """Verify `audit_zero_host_syncs == 0` and 0 `torch.tensor(` outside `__init__`."""
    assert _SRC_PATH.is_file()
    audit = audit_zero_host_syncs(_SRC_PATH)
    assert audit["files_scanned"] == 1
    assert audit["forward_findings"] == 0, f"Forward host-syncs: {audit['findings']}"
    assert audit["total_findings"] == 0, f"Host-syncs found: {audit['findings']}"
    assert audit["clean"] is True
    assert audit["is_zero_host_sync_forward"] is True

    tree = ast.parse(_SRC_PATH.read_text(encoding="utf-8"), filename=str(_SRC_PATH))
    bad_calls: list[tuple[str, int]] = []

    class _TensorCallVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                cur = self.fn_stack[-1] if self.fn_stack else "<module>"
                if cur != "__init__":
                    bad_calls.append((cur, int(node.lineno)))
            self.generic_visit(node)

    _TensorCallVisitor().visit(tree)
    assert bad_calls == [], f"Found torch.tensor() outside __init__: {bad_calls}"

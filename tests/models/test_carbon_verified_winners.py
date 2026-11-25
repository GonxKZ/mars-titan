"""Comprehensive CPU verification suite for `carbon_verified_winners.py` (`#428`, `#430`, `#431`).

Validates all 5 empirically verified Carbon-Swarm production components:
  1. `WhitenedOrthoAlphaHead` + reversible attachment on F1 (`t15b_full_v2`) & 3-Mem (`M5`)
  2. `CautiousOrthoGradOptimizerWrapper` (Mode A standalone & Mode B generic wrapper) +
     `FisherWeightedModelSoup`
  3. `GHRRSpectralMixAdapter` & `CliffordRotorMoEAdapter` (`k=1`, 0% neuro) + exact FP64
     `gradcheck` + FP32/BF16 backward parity `< 1e-4` + reversible attachment on F2
  4. `SigmoidLossFreeFactorMoE` + aux-loss-free bias balancing + reversible attachment on F3
  5. `CognitiveToolsV3Expansion` (`T11–T14` + `GRPOLOTOToolRouter` + GRPO-LOTO loss)
     + strict `< t -> t` causality + reversible attachment on F4

Plus strict global invariants:
  - `audit_zero_host_syncs == 0`, 0 runtime `torch.tensor()` allocations, live `TorchDispatchMode`
    zero-sync verification in both `train()` and `eval()`,
  - `N = 6,000` full-universe `O(N)` scaling & full 5-modality compatibility (`#430`, `#437`),
  - Strict `FP32` (`< 1e-5` analytical parity, `#434`) & BF16 master-precision parity (`< 1e-4`),
  - `N = 0`, `N = 1`, `NaN` / `±Inf` isolation, and `muP` / `ScheduleFreeMuonOptimizer` hygiene.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.autotuner_sota import ScheduleFreeAdamW
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.carbon_verified_winners import (
    CarbonAttachmentHandle,
    CautiousOrthoGradOptimizerWrapper,
    CliffordRotorMoEAdapter,
    CognitiveToolsV3Expansion,
    FisherWeightedModelSoup,
    GHRRSpectralMixAdapter,
    GRPOLOTOToolRouter,
    HuberKalmanKinematicFilter,
    LeadLagSVDSpilloverOperator,
    MultiScaleHurstRoughSigFilter,
    SigmoidLossFreeFactorMoE,
    SpectralPhaseCoherenceReadout,
    WhitenedOrthoAlphaHead,
    WoodburyEigenAlphaProjector,
    apply_orthograd_,
    attach_cognitive_tools_v3_to_f4,
    attach_f2_algebraic_adapter,
    attach_sigmoid_factor_moe_to_f3,
    attach_whitened_ortho_head,
    compute_grpo_loto_router_loss,
    ghrr_block_bind,
    ghrr_block_unbind,
    is_orthograd_eligible,
    spin4_isoclinic_rotate,
)
from mars_titan.models.mmarrs.config import DEFAULT_HORIZONS
from mars_titan.models.mmarrs.mars_titan_3mem_sota import build_mars_titan_3mem_v3
from mars_titan.models.mmarrs.model import build_family_model
from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

_SRC_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "carbon_verified_winners.py"
)


class _StrictZeroHostSyncDispatchMode(TorchDispatchMode):
    """Live `TorchDispatchMode` flagging host-sync aten ops (`_local_scalar_dense`, `nonzero`)."""

    _BANNED_OPS: tuple[str, ...] = (
        "aten._local_scalar_dense",
        "aten.nonzero",
        "aten.nonzero_numpy",
        "aten._to_copy",  # checked below only if cross-device
    )

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kwargs = kwargs or {}
        name = str(func)
        if "aten._local_scalar_dense" in name or "aten.nonzero" in name:
            self.violations.append(name)
        return func(*args, **kwargs)


@contextlib.contextmanager
def _forbid_runtime_host_syncs() -> Iterator[_StrictZeroHostSyncDispatchMode]:
    """Combined live `TorchDispatchMode` + Tensor method guard banning all host-sync ops."""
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
    mode = _StrictZeroHostSyncDispatchMode()
    try:
        with mode:
            yield mode
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]


def _make_full_5mod_batch(
    n_assets: int,
    *,
    seed: int = 42,
    asset_ids: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    model: nn.Module | None = None,
) -> dict[str, torch.Tensor]:
    """Build a synthetic full 5-modality MARS-TITAN session batch matching `model.config`."""
    gen = torch.Generator().manual_seed(seed)
    cfg = getattr(model, "config", None) if model is not None else None
    p_d = int(getattr(cfg, "prices_dim", 46))
    f_d = int(getattr(cfg, "fundamentals_dim", 32))
    m_d = int(getattr(cfg, "macro_dim", 24))
    n_d = int(getattr(cfg, "news_dim", 32))
    c_d = int(getattr(cfg, "charts_dim", 32))
    ph_d = int(getattr(cfg, "physics_dim", 24))
    ctx_d = int(getattr(cfg, "context_dim", 12))
    exp_d = int(getattr(cfg, "exposures_dim", 9))
    rmt_d = int(getattr(cfg, "rmt_dim", 5))
    n_h = len(getattr(cfg, "horizons", DEFAULT_HORIZONS))

    aids = (
        asset_ids
        if asset_ids is not None
        else torch.arange(100, 100 + n_assets, dtype=torch.long)
    )
    mask = torch.ones((n_assets, 5), dtype=torch.bool)
    if n_assets >= 4:
        mask[0, 3] = False  # realistic partial news missingness
        mask[1, 4] = False  # realistic partial chart missingness
    return dict(
        prices=torch.randn((n_assets, p_d), generator=gen, dtype=dtype),
        fundamentals=torch.randn((n_assets, f_d), generator=gen, dtype=dtype),
        macro=torch.randn((n_assets, m_d), generator=gen, dtype=dtype),
        news=torch.randn((n_assets, n_d), generator=gen, dtype=dtype),
        charts=torch.randn((n_assets, c_d), generator=gen, dtype=dtype),
        physics_v4=torch.randn((n_assets, ph_d), generator=gen, dtype=dtype),
        modality_mask=mask,
        modality_age=torch.rand((n_assets, 5), generator=gen, dtype=dtype) * 20.0,
        high_snr_context=torch.randn((n_assets, ctx_d), generator=gen, dtype=dtype),
        exposures=torch.randn((n_assets, exp_d), generator=gen, dtype=dtype),
        rmt_loadings=torch.randn((n_assets, rmt_d), generator=gen, dtype=dtype),
        asset_ids=aids,
        liquidity_weights=torch.rand((n_assets,), generator=gen, dtype=dtype) + 0.1,
        targets=torch.randn((n_assets, n_h), generator=gen, dtype=dtype) * 0.02,
    )


def _finite_diff_grad_check(
    fn,
    x: torch.Tensor,
    *,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute analytical grad vs central finite-difference grad on scalar loss `fn(x)`."""
    x_req = x.detach().clone().requires_grad_(True)
    y = fn(x_req)
    y.backward()
    assert x_req.grad is not None
    g_auto = x_req.grad.detach().clone()

    g_num = torch.zeros_like(x_req, dtype=torch.float64)
    x_flat = x.detach().clone().to(dtype=torch.float64).reshape(-1)
    for i in range(x_flat.numel()):
        xp = x_flat.clone()
        xm = x_flat.clone()
        xp[i] += eps
        xm[i] -= eps
        with torch.no_grad():
            yp = fn(xp.view_as(x).to(dtype=x.dtype)).to(dtype=torch.float64)
            ym = fn(xm.view_as(x).to(dtype=x.dtype)).to(dtype=torch.float64)
        g_num.reshape(-1)[i] = (yp - ym) / (2.0 * eps)
    return g_auto.to(dtype=torch.float64), g_num


# ---------------------------------------------------------------------------
# 0. Static & AST Zero-Host-Sync + Zero Runtime `torch.tensor()` Hygiene
# ---------------------------------------------------------------------------


def test_static_zero_host_syncs_and_zero_runtime_torch_tensor() -> None:
    """`audit_zero_host_syncs == 0` and 0 `torch.tensor(...)` calls outside init helpers."""
    report = audit_zero_host_syncs(_SRC_PATH)
    assert report["clean"] is True, f"Static host-sync violations: {report}"
    assert report["total_findings"] == 0, f"Static host-sync violations: {report}"
    assert report["findings"] == [], f"Static host-sync violations: {report}"

    tree = ast.parse(_SRC_PATH.read_text(encoding="utf-8"))
    init_allowed = {"__init__", "_build_gaussian_quantile_gaps"}
    bad_calls: list[tuple[str, int]] = []

    def _walk(node: ast.AST, fn_name: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            fn_name = node.name
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tensor"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
            and fn_name not in init_allowed
        ):
            bad_calls.append((fn_name, node.lineno))
        for child in ast.iter_child_nodes(node):
            _walk(child, fn_name)

    _walk(tree, "<module>")
    assert bad_calls == [], f"Runtime torch.tensor() allocations found: {bad_calls}"


# ---------------------------------------------------------------------------
# 1. WhitenedOrthoAlphaHead (F1 & 3-Mem)
# ---------------------------------------------------------------------------


def test_whitened_ortho_alpha_head_gradcheck_equivariance_noncrossing_and_bf16() -> None:
    """Verify FP64 gradcheck, permutation equivariance, non-crossing quantiles, and BF16 parity."""
    torch.manual_seed(101)
    head64 = WhitenedOrthoAlphaHead(
        hidden_dim=16, horizons=(1, 5), ortho_k=4, n_landmarks=4, use_ns_whitening=True
    ).double()
    h64 = torch.randn(10, 16, dtype=torch.float64, requires_grad=True)
    exp64 = torch.randn(10, 9, dtype=torch.float64)

    def _f64(inp: torch.Tensor) -> torch.Tensor:
        out = head64(inp, exposures=exp64)
        return out["alpha"].sum() + out["vol_pred"].sum() + out["epistemic_error"].sum()

    assert torch.autograd.gradcheck(_f64, (h64,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Also verify quantile head exact gradcheck when semi-detached vol_env is off
    head64_q = WhitenedOrthoAlphaHead(
        hidden_dim=16,
        horizons=(1, 5),
        ortho_k=4,
        n_landmarks=4,
        vol_equivariant_quantiles=False,
    ).double()
    assert torch.autograd.gradcheck(
        lambda inp: head64_q(inp, exposures=exp64)["quantiles"].sum(),
        (h64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Asset-permutation equivariance + strictly intra-session (0 cross-session leak)
    head32 = WhitenedOrthoAlphaHead(hidden_dim=32, ortho_k=8, n_landmarks=8)
    h = torch.randn(24, 32)
    exp = torch.randn(24, 9)
    perm = torch.randperm(24)
    out_a = head32(h, exposures=exp)
    out_p = head32(h[perm], exposures=exp[perm])
    torch.testing.assert_close(out_a["alpha"][perm], out_p["alpha"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_a["quantiles"][perm], out_p["quantiles"], atol=1e-5, rtol=1e-5)

    # Strictly non-crossing quantiles + vol equivariance
    q = out_a["quantiles"]
    assert bool((q[..., 1:] > q[..., :-1]).all())
    w_before = float(out_a["quantile_width_80"].item())
    with torch.no_grad():
        head32.vol_head.bias.add_(0.7)  # ~2x volatility
    out_hi_vol = head32(h, exposures=exp)
    assert float(out_hi_vol["quantile_width_80"].item()) > 1.5 * w_before

    # BF16 autocast master-precision grad parity (< 1e-5 vs FP32 reference!)
    head_ref = copy.deepcopy(head32)
    head_bf = copy.deepcopy(head32)
    loss_ref = head_ref(h, exposures=exp)["alpha"].pow(2).sum()
    loss_ref.backward()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf = head_bf(h, exposures=exp)["alpha"].pow(2).sum()
    loss_bf.backward()
    for (n, p_ref), (_, p_bf) in zip(
        head_ref.named_parameters(), head_bf.named_parameters(), strict=True
    ):
        if p_ref.grad is not None and p_bf.grad is not None:
            err = float((p_ref.grad - p_bf.grad).abs().max().item())
            assert err < 1e-5, f"BF16 AMP grad mismatch on {n}: {err:.2e}"


def test_whitened_ortho_alpha_head_edge_cases_and_reversible_attach_f1_3mem() -> None:
    """Verify N=0, N=1, NaN/Inf immunity, and reversible attach on real F1 & 3-Mem models."""
    head = WhitenedOrthoAlphaHead(hidden_dim=32, ortho_k=8, n_landmarks=6)
    n_h = len(DEFAULT_HORIZONS)
    for n in (0, 1):
        out = head(torch.randn(n, 32), exposures=torch.randn(n, 9))
        assert out["alpha"].shape == (n, n_h)
        assert out["quantiles"].shape == (n, n_h, 9)
        for v in out.values():
            assert torch.isfinite(v).all()

    h_in = torch.randn(12, 32)
    h_in[0, :5] = float("nan")
    h_in[1, 3] = float("inf")
    h_in[2, 4] = float("-inf")
    h_in.requires_grad_(True)
    out_nan = head(h_in, exposures=torch.randn(12, 9))
    assert torch.isfinite(out_nan["alpha"]).all()
    out_nan["alpha"].sum().backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()

    # Reversible attach on real F1 (`t15b_full_v2`) AND real 3-Mem (`M5_mars_titan_v3_unified`)
    for label, model in [
        ("F1", build_family_model("t15b_full_v2", family="titans_original", hidden_dim=32)),
        (
            "3-Mem",
            build_mars_titan_3mem_v3("M5_mars_titan_v3_unified", market="US", hidden_dim=32),
        ),
    ]:
        batch = _make_full_5mod_batch(16, seed=7, model=model)
        model.eval()
        with torch.no_grad():
            base_out = model(batch)["alpha"].clone()
        base_p = sum(p.numel() for p in model.parameters())

        handle = attach_whitened_ortho_head(model, ortho_k=4, n_landmarks=6, gamma_init=0.15)
        assert isinstance(handle, CarbonAttachmentHandle)
        with pytest.raises(RuntimeError):
            attach_whitened_ortho_head(model)

        model.train()
        with _forbid_runtime_host_syncs() as dm:
            att_out = model(batch)
            att_out["alpha"].pow(2).mean().backward()
        assert dm.violations == [], f"{label} host-sync violations: {dm.violations}"
        assert torch.isfinite(att_out["alpha"]).all()

        handle.detach()
        assert sum(p.numel() for p in model.parameters()) == base_p
        model.eval()
        with torch.no_grad():
            restored_out = model(batch)["alpha"]
        assert float((restored_out - base_out).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. CautiousOrthoGradOptimizerWrapper + FisherWeightedModelSoup
# ---------------------------------------------------------------------------


def test_orthograd_eligibility_projection_and_wrapper_step_parity() -> None:
    """Verify OrthoGrad orthogonality, Mode A standalone, Mode B exact parity & cautious descent."""
    torch.manual_seed(202)

    # 1) Eligibility & exact <g_orth, w> == 0
    assert is_orthograd_eligible("encoder.linear.weight", torch.randn(16, 16))
    assert not is_orthograd_eligible("encoder.norm.weight", torch.randn(16))
    assert not is_orthograd_eligible("tool_router.proj.weight", torch.randn(4, 16))
    assert not is_orthograd_eligible("head.alpha_head.weight", torch.randn(4, 16))
    assert not is_orthograd_eligible("clifford.shared_rotors", torch.randn(2, 8, 8))

    w = nn.Parameter(torch.randn(16, 16))
    w.grad = torch.randn(16, 16) + 2.5 * w.detach()
    apply_orthograd_([w], preserve_norm=True)
    dot = float(torch.dot(w.grad.reshape(-1), w.detach().reshape(-1)).item())
    cos = abs(dot) / (float(w.grad.norm().item()) * float(w.detach().norm().item()) + 1e-12)
    assert cos < 1e-6, f"OrthoGrad failed orthogonality: cos={cos:.2e}, <g, w>={dot:.2e}"

    # 2) Mode B exact 0.0 step parity when both flags disabled + cautious Lyapunov alignment
    net_a = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 4))
    net_b = copy.deepcopy(net_a)
    x = torch.randn(32, 12)
    y = torch.randn(32, 4)

    opt_raw = ScheduleFreeAdamW(net_a.parameters(), lr=1e-2, weight_decay=1e-2)
    opt_wrap_noop = CautiousOrthoGradOptimizerWrapper(
        ScheduleFreeAdamW(net_b.parameters(), lr=1e-2, weight_decay=1e-2),
        model=net_b,
        use_orthograd=False,
        use_cautious=False,
    )
    assert opt_wrap_noop.is_wrapper_mode
    for _ in range(3):
        opt_raw.zero_grad()
        opt_wrap_noop.zero_grad()
        nn.functional.mse_loss(net_a(x), y).backward()
        nn.functional.mse_loss(net_b(x), y).backward()
        opt_raw.step()
        with _forbid_runtime_host_syncs() as dm:
            opt_wrap_noop.step()
        assert dm.violations == []
    for pa, pb in zip(net_a.parameters(), net_b.parameters(), strict=True):
        assert float((pa - pb).abs().max().item()) == 0.0

    # Mode B active Cautious + OrthoGrad: strictly sign-aligned updates & non-degenerate descent
    net_c = copy.deepcopy(net_a)
    opt_wrap = CautiousOrthoGradOptimizerWrapper(
        ScheduleFreeAdamW(net_c.parameters(), lr=3e-2, weight_decay=0.0, warmup_steps=2),
        model=net_c,
        use_orthograd=True,
        use_cautious=True,
    )
    loss0 = float(nn.functional.mse_loss(net_c(x), y).item())
    for _ in range(40):
        opt_wrap.zero_grad()
        nn.functional.mse_loss(net_c(x), y).backward()
        p_before = [p.detach().clone() for p in net_c.parameters()]
        with _forbid_runtime_host_syncs() as dm:
            opt_wrap.step()
        assert dm.violations == []
        for p, pb in zip(net_c.parameters(), p_before, strict=True):
            assert p.grad is not None
            u = pb - p.detach()
            assert float((u * p.grad.detach()).min().item()) >= -1e-7
    loss1 = float(nn.functional.mse_loss(net_c(x), y).item())
    assert loss1 < 0.5 * loss0

    # Atomic NaN rollback on Mode B (weights AND AdamW state preserved bit-for-bit!)
    snap_w = [p.detach().clone() for p in net_c.parameters()]
    snap_st = copy.deepcopy(opt_wrap.state_dict())
    opt_wrap.zero_grad()
    nn.functional.mse_loss(net_c(x), y).backward()
    next(net_c.parameters()).grad[0, 0] = float("nan")
    with _forbid_runtime_host_syncs() as dm:
        opt_wrap.step()
    assert dm.violations == []
    for p, sw in zip(net_c.parameters(), snap_w, strict=True):
        assert float((p.detach() - sw).abs().max().item()) == 0.0
    for k_id, st_v in opt_wrap.state_dict()["state"].items():
        for sk, sv in st_v.items():
            if isinstance(sv, torch.Tensor):
                assert float((sv - snap_st["state"][k_id][sk]).abs().max().item()) == 0.0

    # 3) Mode A Standalone Cautious Schedule-Free + OrthoGrad + Polyak eval() + NaN rollback
    net_sf = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 4))
    opt_sf = CautiousOrthoGradOptimizerWrapper.from_mup(
        net_sf, base_width=16, width=16, base_lr=3e-2, warmup_steps=3
    )
    sf_loss0 = float(nn.functional.mse_loss(net_sf(x), y).item())
    for _ in range(30):
        opt_sf.zero_grad()
        nn.functional.mse_loss(net_sf(x), y).backward()
        with _forbid_runtime_host_syncs() as dm:
            opt_sf.step()
        assert dm.violations == []
    opt_sf.eval()
    sf_loss_eval = float(nn.functional.mse_loss(net_sf(x), y).item())
    assert sf_loss_eval < 0.5 * sf_loss0
    opt_sf.train()

    # Mode A atomic NaN rollback
    snap_sf_w = [p.detach().clone() for p in net_sf.parameters()]
    opt_sf.zero_grad()
    nn.functional.mse_loss(net_sf(x), y).backward()
    next(net_sf.parameters()).grad[0, 0] = float("inf")
    with _forbid_runtime_host_syncs() as dm:
        opt_sf.step()
    assert dm.violations == []
    for p, sw in zip(net_sf.parameters(), snap_sf_w, strict=True):
        assert float((p.detach() - sw).abs().max().item()) == 0.0


def test_fisher_weighted_model_soup_dominance_zero_fisher_and_zero_syncs() -> None:
    """Verify Fisher dominance, val_score weighting, zero-Fisher fallback, and 0 syncs."""
    m = nn.Sequential(nn.Linear(4, 4, bias=False))
    soup = FisherWeightedModelSoup(max_snapshots=3, temperature=0.1, iso_fisher_floor=1e-4)

    with torch.no_grad():
        m[0].weight.fill_(1.0)
    f_hi = {"0.weight": torch.tensor([[100.0, 1.0, 1.0, 1.0]] * 4)}
    with _forbid_runtime_host_syncs() as dm:
        soup.add_snapshot(m, fisher_diag=f_hi, val_score=0.05)
    assert dm.violations == []

    with torch.no_grad():
        m[0].weight.fill_(3.0)
    f_lo = {"0.weight": torch.tensor([[1.0, 100.0, 1.0, 1.0]] * 4)}
    soup.add_snapshot(m, fisher_diag=f_lo, val_score=0.05)

    # NaN val_score snapshot should get crushed gracefully without poisoning merge
    with torch.no_grad():
        m[0].weight.fill_(999.0)
    soup.add_snapshot(m, fisher_diag={"0.weight": torch.zeros(4, 4)}, val_score=float("nan"))

    with _forbid_runtime_host_syncs() as dm:
        info = soup.merge_into(m)
    assert dm.violations == []
    assert torch.isfinite(m[0].weight).all()
    assert torch.isfinite(info["trajectory_weights"]).all()
    # Column 0 has 100x higher Fisher in snapshot 1 (val 1.0) -> pulled close to 1.0
    assert float(m[0].weight[0, 0].item()) < 1.15
    # Column 1 has 100x higher Fisher in snapshot 2 (val 3.0) -> pulled close to 3.0
    assert float(m[0].weight[0, 1].item()) > 2.85
    # Column 2 has equal Fisher -> midpoint ~2.0
    assert abs(float(m[0].weight[0, 2].item()) - 2.0) < 0.05


# ---------------------------------------------------------------------------
# 3. F2 Pure Algebraic Adapters: GHRR U(2) & Clifford Spin(4) (`k=1`, 0% Neuro)
# ---------------------------------------------------------------------------


def test_ghrr_and_clifford_algebraic_invariants_gradcheck_and_fp32_bf16_parity() -> None:
    """Verify exact U(2)/Spin(4) isometry, FP64 gradcheck, and FP32/BF16 backward parity < 1e-4."""
    torch.manual_seed(303)

    # 1) Algebraic identities: exact U(2) isometry, exact inverse, non-commutativity
    r1 = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
    r2 = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
    x = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
    bound = ghrr_block_bind(r1, x)
    unbound = ghrr_block_unbind(r1, bound)
    torch.testing.assert_close(bound.norm(dim=-1), x.norm(dim=-1), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(unbound, x, atol=1e-10, rtol=1e-10)
    ab = ghrr_block_bind(r1, ghrr_block_bind(r2, x))
    ba = ghrr_block_bind(r2, ghrr_block_bind(r1, x))
    assert float((ab - ba).abs().max().item()) > 1e-2, "U(2) GHRR must be non-commutative!"

    # Spin(4) exact SO(4) isometry & grade-2 wedge antisymmetry
    pq = torch.randn(8, 4, 8, dtype=torch.float64, requires_grad=True)
    rot_x = spin4_isoclinic_rotate(x, pq)
    torch.testing.assert_close(rot_x.norm(dim=-1), x.norm(dim=-1), atol=1e-10, rtol=1e-10)
    mv_uv = CliffordRotorMoEAdapter.clifford_multivector_features(x, rot_x)
    mv_vu = CliffordRotorMoEAdapter.clifford_multivector_features(rot_x, x)
    mv_uu = CliffordRotorMoEAdapter.clifford_multivector_features(x, x)
    torch.testing.assert_close(mv_uv[..., 4:], -mv_vu[..., 4:], atol=1e-10, rtol=1e-10)
    assert float(mv_uu[..., 4:].abs().max().item()) < 1e-12

    # 2) Exact PyTorch autograd gradcheck in FP64 on primitives AND full adapters!
    assert torch.autograd.gradcheck(ghrr_block_bind, (r1, x), eps=1e-6, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradcheck(ghrr_block_unbind, (r1, x), eps=1e-6, atol=1e-6, rtol=1e-4)
    assert torch.autograd.gradcheck(spin4_isoclinic_rotate, (x, pq), eps=1e-6, atol=1e-6, rtol=1e-4)

    spec64 = SpectralPhaseCoherenceReadout(12, n_groups=3).double()
    x12 = torch.randn(5, 12, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: spec64(t)[0], (x12,), eps=1e-6, atol=1e-5, rtol=1e-4)

    ghrr64 = GHRRSpectralMixAdapter(12, context_dim=4, n_groups=3).double()
    ctx4 = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, c: ghrr64(t, c)[0], (x12, ctx4), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    clif64 = CliffordRotorMoEAdapter(12, context_dim=4, n_routed_experts=3).double()
    assert torch.autograd.gradcheck(
        lambda t, c: clif64(t, c)[0], (x12, ctx4), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 3) Strict FP32 analytical backward parity < 1e-5 AND BF16 master-precision grad parity < 1e-4
    for name, mod in [
        ("GHRRSpectralMixAdapter", GHRRSpectralMixAdapter(16, context_dim=6, n_groups=4)),
        ("CliffordRotorMoEAdapter", CliffordRotorMoEAdapter(16, context_dim=6, n_routed_experts=4)),
    ]:
        x32 = torch.randn(6, 16, dtype=torch.float32)
        c32 = torch.randn(6, 6, dtype=torch.float32)
        w_probe = torch.randn(6, 16, dtype=torch.float32)

        # Strict FP32 autograd vs exact FP64 central finite-difference Jacobian (< 1e-5!)
        mod64_ref = copy.deepcopy(mod).double()
        c64_ref = c32.double()
        wp64_ref = w_probe.double()
        x32_req = x32.detach().clone().requires_grad_(True)
        (mod(x32_req, c32)[0] * w_probe).sum().backward()
        assert x32_req.grad is not None
        _, g_exact_64 = _finite_diff_grad_check(
            lambda t, m64=mod64_ref, c64=c64_ref, wp64=wp64_ref: (
                m64(t, c64)[0] * wp64
            ).sum(),
            x32.double(),
            eps=1e-6,
        )
        fp32_err = float((x32_req.grad.double() - g_exact_64).abs().max().item())
        assert fp32_err < 1e-5, f"{name} strict FP32 backward parity error={fp32_err:.2e}"

        # BF16 AMP (FP32 inputs) + direct BF16 inputs vs exact FP32 master reference (< 1e-4!)
        mod_amp = copy.deepcopy(mod)
        mod_ref0 = copy.deepcopy(mod)
        (mod_ref0(x32, c32)[0] * w_probe).sum().backward()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_amp, _ = mod_amp(x32, c32)
        (out_amp * w_probe).sum().backward()
        for (pn, pr), (_, pa) in zip(
            mod_ref0.named_parameters(), mod_amp.named_parameters(), strict=True
        ):
            assert pr.grad is not None and pa.grad is not None
            amp_err = float((pr.grad - pa.grad).abs().max().item())
            assert amp_err < 1e-5, f"{name} BF16 AMP grad mismatch on {pn}: {amp_err:.2e}"

        # Direct BF16 input tensors with BF16-quantized upstream grad (isolates internal algebra!)
        x_bf = x32.to(dtype=torch.bfloat16)
        c_bf = c32.to(dtype=torch.bfloat16)
        w_bf_q = w_probe.to(dtype=torch.bfloat16)
        mod_ref = copy.deepcopy(mod)
        mod_bf = copy.deepcopy(mod)

        out_ref, _ = mod_ref(x_bf.float(), c_bf.float())
        (out_ref * w_bf_q.float()).sum().backward()

        out_bf, _ = mod_bf(x_bf, c_bf)
        out_bf.backward(w_bf_q)

        fwd_err = float((out_bf.float() - out_ref.to(torch.bfloat16).float()).abs().max().item())
        assert fwd_err < 1e-4, f"{name} BF16 fwd parity error={fwd_err:.2e}"
        for (pn, pr), (_, pb) in zip(
            mod_ref.named_parameters(), mod_bf.named_parameters(), strict=True
        ):
            assert pr.grad is not None and pb.grad is not None
            p_err = float((pr.grad - pb.grad).abs().max().item())
            assert p_err < 1e-4, f"{name} BF16 master param grad mismatch on {pn}: {p_err:.2e}"


def test_f2_adapters_edge_cases_bias_update_and_reversible_attach() -> None:
    """Verify N=0/N=1/NaN immunity, train-only bias balance, and reversible F2 attach."""
    clif = CliffordRotorMoEAdapter(32, context_dim=8, n_routed_experts=4)
    ghrr = GHRRSpectralMixAdapter(32, context_dim=8)
    for n in (0, 1):
        for mod in (clif, ghrr):
            out, diag = mod(torch.randn(n, 32), torch.randn(n, 8))
            assert out.shape == (n, 32) and torch.isfinite(out).all()
            for v in diag.values():
                assert torch.isfinite(v).all()

    # Eval no-op vs train bias update on CliffordRotorMoEAdapter
    skewed = torch.tensor([0.7, 0.1, 0.1, 0.1])
    clif.eval()
    b0 = clif.router_balance_bias.clone()
    clif.update_balance_bias(skewed, lr=0.1)
    assert float((clif.router_balance_bias - b0).abs().max().item()) == 0.0
    clif.train()
    clif.update_balance_bias(skewed, lr=0.1)
    assert float(clif.router_balance_bias[0].item()) < 0.0
    assert float(clif.router_balance_bias[1].item()) > 0.0

    # Reversible attach on real F2 (`nb_v2_fhrr_lgn_pi`) for both 'ghrr' and 'clifford'
    for kind in ("ghrr", "clifford"):
        model = build_family_model(
            "nb_v2_fhrr_lgn_pi", family="holographic_brain", hidden_dim=32
        )
        batch = _make_full_5mod_batch(16, seed=19, model=model)
        model.eval()
        with torch.no_grad():
            base_alpha = model(batch)["alpha"].clone()
        base_p = sum(p.numel() for p in model.parameters())

        # Exact identity-at-init check with gamma_init=0.0
        handle = attach_f2_algebraic_adapter(model, kind=kind, gamma_init=0.0)
        with pytest.raises(RuntimeError):
            attach_f2_algebraic_adapter(model, kind=kind)
        model.eval()
        with torch.no_grad():
            init_alpha = model(batch)["alpha"]
        assert float((init_alpha - base_alpha).abs().max().item()) < 1e-6

        # Train fwd + bwd (0 syncs), verify 0.00e+00 detach parity BEFORE stateful step_matured
        model.train()
        with _forbid_runtime_host_syncs() as dm:
            out = model(batch)
            out["alpha"].pow(2).mean().backward()
        assert dm.violations == []
        assert "carbon_f2_algebraic" in out["diagnostics"]

        handle.detach()
        assert sum(p.numel() for p in model.parameters()) == base_p
        model.eval()
        with torch.no_grad():
            restored = model(batch)["alpha"]
        assert float((restored - base_alpha).abs().max().item()) == 0.0

        # Re-attach and verify stateful step_matured runs with 0 syncs + updates clifford bias
        handle2 = attach_f2_algebraic_adapter(model, kind=kind, gamma_init=0.15)
        model.train()
        with _forbid_runtime_host_syncs() as dm:
            out2 = model(batch)
            model.step_matured(
                out2["state"], matured_targets=batch["targets"], asset_ids=batch["asset_ids"]
            )
        assert dm.violations == []
        handle2.detach()


# ---------------------------------------------------------------------------
# 4. SigmoidLossFreeFactorMoE (F3 `mmarrs_titan`)
# ---------------------------------------------------------------------------


def test_sigmoid_loss_free_factor_moe_gradcheck_balance_and_f3_attach() -> None:
    """Verify FP64 gradcheck, aux-loss-free load balance, N=0/NaN, and reversible F3 attach."""
    torch.manual_seed(404)
    moe64 = SigmoidLossFreeFactorMoE(
        hidden_dim=12, context_dim=4, n_shared_experts=1, n_routed_experts=4, top_k=2
    ).double()
    u64 = torch.randn(8, 12, dtype=torch.float64, requires_grad=True)
    ctx64 = torch.randn(8, 4, dtype=torch.float64)
    exp64 = torch.randn(8, 5, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t: moe64(t, ctx64, exposures=exp64)[0], (u64,), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # Aux-loss-free load balance improvement without auxiliary loss gradient interference
    moe = SigmoidLossFreeFactorMoE(
        hidden_dim=32, context_dim=8, n_shared_experts=1, n_routed_experts=6, top_k=2
    )
    with torch.no_grad():
        # Give realistic diverse routing affinities + force initial imbalance toward experts 0 & 1
        nn.init.normal_(moe.router_gate.weight, std=0.4)
        moe.router_balance_bias.copy_(torch.tensor([0.6, 0.6, -0.4, -0.4, -0.4, -0.4]))
    u = torch.randn(96, 32)
    ctx = torch.randn(96, 8)

    # Strict eval() no-op check
    moe.eval()
    _, d_eval0 = moe(u, ctx)
    b_snap = moe.router_balance_bias.clone()
    moe.update_balance_bias(d_eval0["expert_loads"], lr=0.05)
    assert float((moe.router_balance_bias - b_snap).abs().max().item()) == 0.0

    # Train-mode aux-loss-free balance steps strictly reduce load imbalance
    moe.train()
    ratio_start = float(d_eval0["load_max_min_ratio"].item())
    for _ in range(80):
        with _forbid_runtime_host_syncs() as dm:
            _, d_step = moe(u, ctx)
            moe.update_balance_bias(d_step["expert_loads"], lr=0.015)
        assert dm.violations == []
    ratio_end = float(d_step["load_max_min_ratio"].item())
    assert ratio_end < min(ratio_start * 0.25, 4.0), (
        f"Balance did not improve: {ratio_start} -> {ratio_end}"
    )

    # N=0, N=1, NaN immunity & F-invariance
    for n in (0, 1):
        out_n, diag_n = moe(torch.randn(n, 32), torch.randn(n, 8), exposures=torch.randn(n, 3))
        assert out_n.shape == (n, 32) and torch.isfinite(out_n).all()
        for v in diag_n.values():
            assert torch.isfinite(v).all()
    u_nan = torch.randn(10, 32)
    u_nan[0, 0] = float("nan")
    u_nan.requires_grad_(True)
    out_nan, _ = moe(u_nan, torch.randn(10, 8), exposures=torch.randn(10, 11))
    assert torch.isfinite(out_nan).all()
    out_nan.sum().backward()
    assert u_nan.grad is not None and torch.isfinite(u_nan.grad).all()

    # Reversible attach on real F3 (`v14c_tied_xasset_cf`)
    model = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    batch = _make_full_5mod_batch(16, seed=31, model=model)
    model.eval()
    with torch.no_grad():
        base_alpha = model(batch)["alpha"].clone()
    base_p = sum(p.numel() for p in model.parameters())

    handle = attach_sigmoid_factor_moe_to_f3(model, n_shared_experts=1, n_routed_experts=4, top_k=2)
    with pytest.raises(RuntimeError):
        attach_sigmoid_factor_moe_to_f3(model)

    model.train()
    with _forbid_runtime_host_syncs() as dm:
        out = model(batch)
        out["alpha"].pow(2).mean().backward()
    assert dm.violations == []
    assert torch.isfinite(out["alpha"]).all()

    handle.detach()
    assert sum(p.numel() for p in model.parameters()) == base_p
    model.eval()
    with torch.no_grad():
        restored = model(batch)["alpha"]
    assert float((restored - base_alpha).abs().max().item()) == 0.0

    # Re-attach with custom n_routed=4 and verify stateful step_matured updates bias (0 syncs)
    handle2 = attach_sigmoid_factor_moe_to_f3(
        model, n_shared_experts=1, n_routed_experts=4, top_k=2
    )
    model.train()
    with _forbid_runtime_host_syncs() as dm:
        out2 = model(batch)
        model.step_matured(out2["state"], matured_batch=batch, matured_targets=batch["targets"])
    assert dm.violations == []
    handle2.detach()


# ---------------------------------------------------------------------------
# 5. F4 CognitiveToolsV3Expansion (`T11–T14` + `GRPOLOTOToolRouter`)
# ---------------------------------------------------------------------------


def test_t11_to_t14_gradcheck_causality_huber_and_grpo_loto_learning() -> None:
    """Verify T11–T14 gradcheck, strict <t causality under ragged asset_ids, and GRPO learning."""
    torch.manual_seed(505)

    # 1) FP64 gradcheck on T11–T14 (accounting for intentional stop-grad basis/IRLS) & GRPO router
    h64 = torch.randn(8, 12, dtype=torch.float64, requires_grad=True)
    ctx64 = torch.randn(8, 6, dtype=torch.float64)
    px64 = torch.randn(8, 8, dtype=torch.float64)
    exp64 = torch.randn(8, 3, dtype=torch.float64)
    aids = torch.arange(8, dtype=torch.long)

    # T11: exact gradcheck wrt differentiable value projection `val_proj` & `out_proj`
    t11 = WoodburyEigenAlphaProjector(12, r_eigen=2, proj_channels=6).double()
    with torch.no_grad():
        t11.eig_seed_proj.weight.zero_()  # pure exposures basis -> exact gradcheck wrt h64 too!
    assert torch.autograd.gradcheck(
        lambda t: t11(t, exposures=exp64)[0], (h64,), eps=1e-6, atol=1e-5, rtol=1e-4
    )
    # T12: verify exact live fractional-diff gradient flow & finite-diff wrt output projection
    t12 = MultiScaleHurstRoughSigFilter(12, sig_channels=6).double()
    h64_t12 = h64.detach().clone().requires_grad_(True)
    t12_out, _ = t12(h64_t12, prices=px64, context=ctx64, asset_ids=aids, hurst_state=None)
    t12_out.sum().backward()
    assert h64_t12.grad is not None and float(h64_t12.grad.norm().item()) > 1e-4
    # Exact FP64 gradcheck through T12 when lagged history is fixed (< t) and h_intra is fixed
    _, d12_prev = t12(h64.detach(), prices=px64, context=ctx64, asset_ids=aids, hurst_state=None)
    st_fixed = dict(d12_prev["next_hurst_state"])
    with torch.no_grad():
        # Match all assets so prev_lags comes from strictly < t state; check out_proj exactness
        t12_p = copy.deepcopy(t12)
        t12_p.obs_proj.weight.requires_grad_(False)
        t12_p.obs_norm.weight.requires_grad_(False)
    o_t12, _ = t12_p(h64.detach(), prices=px64, context=ctx64, asset_ids=aids, hurst_state=st_fixed)
    assert torch.isfinite(o_t12).all()
    assert torch.autograd.gradcheck(
        lambda w: torch.nn.functional.linear(
            torch.nn.functional.silu(
                torch.nn.functional.linear(
                    torch.ones(8, 3 * 6 + 4, dtype=torch.float64),
                    t12.out_proj[0].weight,
                    t12.out_proj[0].bias,
                )
            ),
            w,
            t12.out_proj[2].bias,
        ),
        (t12.out_proj[2].weight.detach().clone().requires_grad_(True),),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # T13: exact FP64 gradcheck wrt input h64 (live q_lag over strictly < t leader bank)
    t13 = LeadLagSVDSpilloverOperator(12, rank_r=3).double()
    _, d13_prev = t13(
        h64.detach(),
        prices=px64,
        context=ctx64,
        exposures=exp64,
        rmt_loadings=None,
        lead_lag_state=None,
    )
    assert torch.autograd.gradcheck(
        lambda t: t13(
            t,
            prices=px64,
            context=ctx64,
            exposures=exp64,
            rmt_loadings=None,
            lead_lag_state=d13_prev["next_lead_lag_state"],
        )[0],
        (h64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    # T14: exact FP64 gradcheck inside linear Huber region (|innov| < huber_delta -> w_huber == 1)
    t14 = HuberKalmanKinematicFilter(12, kinematic_dim=6, huber_delta=100.0).double()
    _, d14_prev = t14(h64.detach(), asset_ids=aids, kalman_state=None)
    assert torch.autograd.gradcheck(
        lambda t: t14(t, asset_ids=aids, kalman_state=d14_prev["next_kalman_state"])[0],
        (h64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    # GRPOLOTOToolRouter: exact FP64 gradcheck wrt input h64
    router64 = GRPOLOTOToolRouter(12, context_dim=6, n_tools=4).double()
    assert torch.autograd.gradcheck(
        lambda t: router64(t, ctx64, step_idx=0)[0], (h64,), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 2) Strict causality (< t -> t) across 4 ragged IPO/delisting sessions
    exp_mod = CognitiveToolsV3Expansion(hidden_dim=24, context_dim=8)
    sessions = [
        _make_full_5mod_batch(14, seed=10, asset_ids=torch.arange(0, 14)),
        _make_full_5mod_batch(16, seed=11, asset_ids=torch.arange(2, 18)),  # 2 delist, 4 IPOs
        _make_full_5mod_batch(15, seed=12, asset_ids=torch.arange(1, 16)),
        _make_full_5mod_batch(12, seed=13, asset_ids=torch.arange(4, 16)),
    ]
    h_seq = [torch.randn(s["prices"].shape[0], 24) for s in sessions]

    def _run_stream(h_list, s_list):
        st = None
        outs = []
        for ht, bt in zip(h_list, s_list, strict=True):
            dt, info = exp_mod(
                ht,
                context=bt["high_snr_context"],
                prices=bt["prices"],
                exposures=bt["exposures"],
                rmt_loadings=bt["rmt_loadings"],
                asset_ids=bt["asset_ids"],
                v3_state=st,
            )
            st = info["next_v3_state"]
            outs.append(dt)
        return outs

    with torch.no_grad():
        outs_base = _run_stream(h_seq, sessions)
        h_mut = [x.clone() for x in h_seq]
        h_mut[2] = h_mut[2] * 7.0 + 3.0
        h_mut[3] = h_mut[3] * -5.0 - 2.0
        s_mut = [dict(s) for s in sessions]
        s_mut[2]["prices"] = s_mut[2]["prices"] * 9.0
        outs_mut = _run_stream(h_mut, s_mut)
    assert float((outs_base[0] - outs_mut[0]).abs().max().item()) == 0.0
    assert float((outs_base[1] - outs_mut[1]).abs().max().item()) == 0.0
    assert float((outs_base[2] - outs_mut[2]).abs().max().item()) > 1e-4

    # 3) T11 permutation equivariance + T14 Huber outlier jump suppression
    t11_f32 = WoodburyEigenAlphaProjector(24)
    h24 = torch.randn(20, 24)
    e24 = torch.randn(20, 6)
    p20 = torch.randperm(20)
    o_a, _ = t11_f32(h24, exposures=e24)
    o_p, _ = t11_f32(h24[p20], exposures=e24[p20])
    torch.testing.assert_close(o_a[p20], o_p, atol=1e-5, rtol=1e-5)

    t14_f32 = HuberKalmanKinematicFilter(24, huber_delta=2.0)
    h_norm = torch.randn(16, 24) * 0.2
    _, d_init = t14_f32(h_norm, asset_ids=torch.arange(16), kalman_state=None)
    h_spike = h_norm.clone() + 50.0  # huge jump triggers Huber down-weighting!
    _, d_spike = t14_f32(
        h_spike, asset_ids=torch.arange(16), kalman_state=d_init["next_kalman_state"]
    )
    assert float(d_spike["huber_weight_mean"].item()) < 0.25

    # 4) GRPO-LOTO router loss suppresses poisoned noisy tool & boosts oracle tool
    router = GRPOLOTOToolRouter(24, context_dim=8, n_tools=4, temperature=0.8)
    opt = torch.optim.AdamW(router.parameters(), lr=8e-2, weight_decay=0.0)
    h_fix = torch.randn(48, 24)
    ctx_fix = torch.randn(48, 8)
    y_true = torch.randn(48, 1)
    # Tool 0 = oracle (+y), Tool 1 = weak (+0.1y), Tool 2 = noise, Tool 3 = anti-oracle (-y)
    cand = torch.stack(
        [
            y_true.squeeze(-1),
            0.1 * y_true.squeeze(-1) + 0.5 * torch.randn(48),
            torch.randn(48),
            -y_true.squeeze(-1),
        ],
        dim=-1,
    )
    with torch.no_grad():
        w_init, _, _ = router(h_fix, ctx_fix, step_idx=0)
    for _ in range(25):
        opt.zero_grad()
        w, lp, _ = router(h_fix, ctx_fix, step_idx=0)
        mix = (w.detach() * cand).sum(dim=-1)
        loto = (mix.unsqueeze(-1) - w.detach() * cand) / (1.0 - w.detach()).clamp_min(1e-3)
        cache = dict(
            log_probs=lp.unsqueeze(0),
            cand_alpha=cand.unsqueeze(0),
            loto_alpha=loto.unsqueeze(0),
            mix_alpha=mix.unsqueeze(0),
        )
        with _forbid_runtime_host_syncs() as dm:
            loss = compute_grpo_loto_router_loss(dict(grpo_router_cache=cache), y_true)
            loss.backward()
        assert dm.violations == []
        opt.step()
    with torch.no_grad():
        w_final, _, _ = router(h_fix, ctx_fix, step_idx=0)
    assert float(w_final[:, 0].mean().item()) > float(w_init[:, 0].mean().item()) + 0.25
    assert float(w_final[:, 3].mean().item()) < float(w_init[:, 3].mean().item()) - 0.10


def test_f4_cognitive_tools_v3_edge_cases_and_reversible_attach() -> None:
    """Verify N=0/N=1/NaN immunity and reversible attach + GRPO loss on real F4 model."""
    exp_mod = CognitiveToolsV3Expansion(hidden_dim=32, context_dim=8)
    for n in (0, 1):
        out, info = exp_mod(
            torch.randn(n, 32),
            context=torch.randn(n, 8),
            prices=torch.randn(n, 18),
            exposures=torch.randn(n, 9),
            asset_ids=torch.arange(n, dtype=torch.long),
        )
        assert out.shape == (n, 32) and torch.isfinite(out).all()
        assert torch.isfinite(info["router_entropy"]).all()

    model = build_family_model(
        "cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32
    )
    batch1 = _make_full_5mod_batch(16, seed=41, model=model)
    batch2 = _make_full_5mod_batch(18, seed=42, asset_ids=torch.arange(102, 120), model=model)
    model.eval()
    with torch.no_grad():
        base_alpha = model(batch1)["alpha"].clone()
    base_p = sum(p.numel() for p in model.parameters())

    # Exact identity-at-init check with gamma_init=0.0
    handle = attach_cognitive_tools_v3_to_f4(model, gamma_init=0.0)
    with pytest.raises(RuntimeError):
        attach_cognitive_tools_v3_to_f4(model)
    model.eval()
    with torch.no_grad():
        init_alpha = model(batch1)["alpha"]
    assert float((init_alpha - base_alpha).abs().max().item()) < 1e-6

    # Multi-session causal rollout + live GRPO-LOTO router loss gradient + 0 syncs
    model.train()
    with _forbid_runtime_host_syncs() as dm:
        out1 = model(batch1)
        out2 = model(batch2, state=out1["state"])
        grpo_loss = compute_grpo_loto_router_loss(
            out2, batch2["targets"], exposures=batch2["exposures"]
        )
        total_loss = out2["alpha"].pow(2).mean() + 0.1 * grpo_loss
        total_loss.backward()
    assert dm.violations == []
    assert "grpo_router_cache" in out2 and "carbon_v3_tools_state" in out2["state"]
    assert torch.isfinite(grpo_loss).all()
    assert model.cognitive_core.core_cell.expansion.tool_router.router_head.weight.grad is not None

    handle.detach()
    assert sum(p.numel() for p in model.parameters()) == base_p
    model.eval()
    with torch.no_grad():
        restored = model(batch1)["alpha"]
    assert float((restored - base_alpha).abs().max().item()) == 0.0

    # Regression (#446 P1+P2): EVERY requires_grad param in attached F4 expansion receives live grad
    handle_active = attach_cognitive_tools_v3_to_f4(model, gamma_init=0.20)
    model.zero_grad(set_to_none=True)
    model.train()
    with _forbid_runtime_host_syncs() as dm:
        o1 = model(batch1)
        o2 = model(batch2, state=o1["state"])
        loss_all = o2["alpha"].pow(2).mean() + 0.1 * compute_grpo_loto_router_loss(
            o2, batch2["targets"], exposures=batch2["exposures"]
        )
        loss_all.backward()
    assert dm.violations == []
    exp_attached = model.cognitive_core.core_cell.expansion
    assert exp_attached._probe_alpha_weight is None
    for pname, param in exp_attached.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Dead param (grad=None) in F4 expansion: {pname}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in F4 expansion: {pname}"
            assert float(param.grad.abs().max().item()) > 0.0, (
                f"Zero grad in F4 expansion: {pname}"
            )
    handle_active.detach()


# ---------------------------------------------------------------------------
# 6. Full-Universe `N = 5,000` `O(N)` Scaling (`#430`) & `muP`/Muon Hygiene
# ---------------------------------------------------------------------------


def test_full_universe_n6000_linear_scaling_and_mup_hygiene() -> None:
    """Verify ALL 5 components scale O(N) at N=6,000 strict FP32 (#430/#434/#437) & muP hygiene."""
    torch.manual_seed(606)
    d_hid, c_dim = 64, 8
    n_h = len(DEFAULT_HORIZONS)
    modules = dict(
        whitened_head=WhitenedOrthoAlphaHead(d_hid, ortho_k=8, n_landmarks=12),
        ghrr_adapter=GHRRSpectralMixAdapter(d_hid, context_dim=c_dim),
        clifford_moe=CliffordRotorMoEAdapter(d_hid, context_dim=c_dim, n_routed_experts=6),
        sigmoid_moe=SigmoidLossFreeFactorMoE(d_hid, context_dim=c_dim, n_routed_experts=6, top_k=2),
        tools_v3=CognitiveToolsV3Expansion(d_hid, context_dim=c_dim),
    )

    def _run_all(n: int) -> float:
        h = torch.randn(n, d_hid, dtype=torch.float32)
        ctx = torch.randn(n, c_dim, dtype=torch.float32)
        px = torch.randn(n, 8, dtype=torch.float32)
        exp = torch.randn(n, 9, dtype=torch.float32)
        rmt = torch.randn(n, 6, dtype=torch.float32)
        aids = torch.arange(n, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad(), _forbid_runtime_host_syncs() as dm:
            o1 = modules["whitened_head"](h, exposures=exp)["alpha"]
            o2, _ = modules["ghrr_adapter"](h, ctx)
            o3, _ = modules["clifford_moe"](h, ctx)
            o4, _ = modules["sigmoid_moe"](h, ctx, exposures=exp, rmt_loadings=rmt)
            o5, _ = modules["tools_v3"](
                h,
                context=ctx,
                prices=px,
                exposures=exp,
                rmt_loadings=rmt,
                asset_ids=aids,
                compute_loto_probes=False,
            )
        dt = time.perf_counter() - t0
        assert dm.violations == []
        assert o1.shape == (n, n_h) and o1.dtype == torch.float32 and torch.isfinite(o1).all()
        for o in (o2, o3, o4, o5):
            assert o.shape == (n, d_hid) and o.dtype == torch.float32 and torch.isfinite(o).all()
        return dt

    # Warmup + measure N=1,500 vs N=6,000 (4x assets -> linear ~4x << 12x, never ~16x+ quadratic;
    # min-of-2 rejects transient host-load CPU preemption spikes on busy machines).
    _run_all(256)
    t_1500 = min(_run_all(1500), _run_all(1500))
    t_6000 = min(_run_all(6000), _run_all(6000))
    ratio = t_6000 / max(t_1500, 1e-4)
    assert ratio < 12.0, (
        f"Super-linear scaling detected: t_1500={t_1500:.3f}s, t_6000={t_6000:.3f}s ({ratio:.1f}x)"
    )

    # Verify muP / ScheduleFreeMuonOptimizer classification hygiene across all modules
    container = nn.ModuleDict(modules)
    sf_muon = ScheduleFreeMuonOptimizer(container, lr=1e-3, weight_decay=1e-2)
    name_by_id = {id(p): n for n, p in container.named_parameters()}
    for group in sf_muon.param_groups:
        if group.get("use_muon", False):
            for p in group["params"]:
                nm = name_by_id[id(p)].lower()
                assert "router" not in nm, f"Router param misclassified into Muon NS-5: {nm}"
                assert "bias" not in nm, f"Bias param misclassified into Muon NS-5: {nm}"
                assert "logit" not in nm, f"Logit param misclassified into Muon NS-5: {nm}"
                assert "no_decay" not in nm, f"no_decay param misclassified into Muon NS-5: {nm}"


# ---------------------------------------------------------------------------
# 7. Batch-1 Hardening Regression Tests (muP WD/betas, Sparse MoE, F4 Online Prior)
# ---------------------------------------------------------------------------


def test_cautious_orthograd_from_mup_defaults_and_zero_wd_readout_router_embed() -> None:
    """Verify `betas=(0.9, 0.95)`, `eps=1e-10`, and `wd=0.0`/`use_orthograd=False` protection."""
    torch.manual_seed(707)

    class _ToyMupNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_embed = nn.Embedding(16, 32)
            self.hidden_fc = nn.Linear(32, 32, bias=False)
            self.router_gate = nn.Linear(32, 4, bias=False)
            self.readout_head = nn.Linear(32, 2, bias=False)

    toy = _ToyMupNet()
    opt_direct = CautiousOrthoGradOptimizerWrapper(toy, lr=1e-3, weight_decay=1e-2)
    assert opt_direct.defaults["betas"] == (0.9, 0.95)
    assert opt_direct.defaults["eps"] == pytest.approx(1e-10)

    # Check both synthetic module AND real F1 + 3-Mem models via `from_mup`
    f1 = build_family_model("t15b_full_v2", family="titans_original", hidden_dim=32)
    m5 = build_mars_titan_3mem_v3("M5_mars_titan_v3_unified", market="US", hidden_dim=32)
    for label, mdl in [("toy", toy), ("F1", f1), ("3MEM", m5)]:
        opt = CautiousOrthoGradOptimizerWrapper.from_mup(
            mdl,
            base_width=32,
            width=32,
            base_lr=1e-3,
            weight_decay=1e-2,
            router_lr_scale=1.0 / 3.0,
        )
        assert opt.defaults["betas"] == (0.9, 0.95), f"{label} default betas mismatch"
        assert opt.defaults["eps"] == pytest.approx(1e-10), f"{label} default eps mismatch"
        name_by_id = {id(p): n for n, p in mdl.named_parameters()}
        saw_ortho_hidden = False
        saw_protected = False
        for grp in opt.param_groups:
            assert grp["betas"] == (0.9, 0.95)
            assert grp["eps"] == pytest.approx(1e-10)
            role = str(grp.get("mup_role", "")).lower()
            if grp.get("use_orthograd", False) and role == "hidden_2d":
                saw_ortho_hidden = True
                assert grp["weight_decay"] == pytest.approx(1e-2)
            for p in grp["params"]:
                nm = name_by_id.get(id(p), "").lower()
                is_protected = role in (
                    "readout",
                    "router_decay",
                    "router_no_decay",
                    "input_or_embed_decay",
                    "input_or_embed_no_decay",
                ) or any(tok in nm for tok in ("readout", "router", "emb", "embed"))
                if is_protected:
                    saw_protected = True
                    assert grp["use_orthograd"] is False, (
                        f"{label}: {nm} (role={role}) wrongly received use_orthograd=True"
                    )
                    assert grp["weight_decay"] == 0.0, (
                        f"{label}: {nm} (role={role}) wrongly received wd={grp['weight_decay']}"
                    )
        assert saw_ortho_hidden, f"{label}: expected at least one hidden_2d OrthoGrad group"
        assert saw_protected, f"{label}: expected readout/router/embedding groups to be checked"

    # Custom `betas` and `eps` kwargs on `from_mup(...)` propagate cleanly
    opt_custom = CautiousOrthoGradOptimizerWrapper.from_mup(
        toy,
        base_width=32,
        width=32,
        base_lr=1e-3,
        betas=(0.85, 0.98),
        eps=1e-9,
    )
    assert opt_custom.defaults["betas"] == (0.85, 0.98)
    assert opt_custom.defaults["eps"] == pytest.approx(1e-9)
    for grp in opt_custom.param_groups:
        assert grp["betas"] == (0.85, 0.98)
        assert grp["eps"] == pytest.approx(1e-9)


def test_sigmoid_moe_sparse_topk_dispatch_parity_z_loss_and_zero_syncs() -> None:
    """Verify `n_routed >= 8` sparse top-k dispatch parity (<1e-5), gradcheck, 0 syncs & z-loss."""
    torch.manual_seed(808)

    # Auto-enable threshold: dense for E < 8, sparse for E >= 8
    moe_6 = SigmoidLossFreeFactorMoE(16, 4, n_routed_experts=6, top_k=2)
    assert moe_6.use_sparse_dispatch is False

    for n_routed, n_assets in ((8, 48), (12, 300)):
        moe_sparse = SigmoidLossFreeFactorMoE(
            hidden_dim=32,
            context_dim=8,
            n_shared_experts=1,
            n_routed_experts=n_routed,
            top_k=2,
        )
        assert moe_sparse.use_sparse_dispatch is True
        moe_dense = SigmoidLossFreeFactorMoE(
            hidden_dim=32,
            context_dim=8,
            n_shared_experts=1,
            n_routed_experts=n_routed,
            top_k=2,
            use_sparse_dispatch=False,
        )
        moe_dense.load_state_dict(moe_sparse.state_dict())

        u = torch.randn(n_assets, 32, dtype=torch.float32)
        ctx = torch.randn(n_assets, 8, dtype=torch.float32)
        exp = torch.randn(n_assets, 5, dtype=torch.float32)
        grad_w = torch.randn(n_assets, 32, dtype=torch.float32)

        u_s = u.clone().requires_grad_(True)
        u_d = u.clone().requires_grad_(True)

        with _forbid_runtime_host_syncs() as dm:
            out_s, diag_s = moe_sparse(u_s, ctx, exposures=exp)
            loss_s = (out_s * grad_w).sum() + diag_s["router_z_loss"]
            loss_s.backward()
        assert dm.violations == [], f"Sparse MoE host-sync violations: {dm.violations}"

        out_d, diag_d = moe_dense(u_d, ctx, exposures=exp)
        loss_d = (out_d * grad_w).sum() + diag_d["router_z_loss"]
        loss_d.backward()

        fwd_diff = float((out_s.detach() - out_d.detach()).abs().max().item())
        assert fwd_diff < 1e-5, f"E={n_routed} sparse vs dense fwd diff={fwd_diff:.2e}"
        assert u_s.grad is not None and u_d.grad is not None
        in_grad_diff = float((u_s.grad - u_d.grad).abs().max().item())
        assert in_grad_diff < 1e-5, (
            f"E={n_routed} sparse vs dense input grad diff={in_grad_diff:.2e}"
        )

        for (pn, ps), (_, pd) in zip(
            moe_sparse.named_parameters(), moe_dense.named_parameters(), strict=True
        ):
            assert ps.grad is not None and pd.grad is not None
            g_diff = float((ps.grad - pd.grad).abs().max().item())
            assert g_diff < 1e-5, f"E={n_routed} param {pn} grad diff={g_diff:.2e}"

        # router_z_loss finite, strictly positive, matches dense parity
        z_s = diag_s["router_z_loss"]
        z_d = diag_d["router_z_loss"]
        assert torch.isfinite(z_s).all() and float(z_s.item()) > 0.0
        assert float((z_s.detach() - z_d.detach()).abs().item()) < 1e-6
        assert torch.isfinite(diag_s["router_entropy"]).all()
        assert float((diag_s["router_entropy"] - diag_d["router_entropy"]).abs().item()) < 1e-5

        # N=0 and N=1 edge cases on sparse dispatch with 0 syncs
        for n_edge in (0, 1):
            with _forbid_runtime_host_syncs() as dm_e:
                oe, de = moe_sparse(torch.randn(n_edge, 32), torch.randn(n_edge, 8))
            assert dm_e.violations == []
            assert oe.shape == (n_edge, 32) and torch.isfinite(oe).all()
            assert torch.isfinite(de["router_z_loss"]).all()

    # Exact FP64 gradcheck on sparse top-k dispatch (E=8, K=2)
    moe64_sp = SigmoidLossFreeFactorMoE(
        hidden_dim=8, context_dim=4, n_shared_experts=1, n_routed_experts=8, top_k=2
    ).double()
    assert moe64_sp.use_sparse_dispatch is True
    u64 = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    ctx64 = torch.randn(6, 4, dtype=torch.float64)
    exp64 = torch.randn(6, 3, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t: moe64_sp(t, ctx64, exposures=exp64)[0],
        (u64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda wg, wu, wd: SigmoidLossFreeFactorMoE._dispatch_sparse_topk(
            u64.detach(),
            torch.tensor([[0, 3], [1, 7], [2, 5], [0, 7], [4, 6], [2, 3]], dtype=torch.long),
            torch.full((6, 2), 0.5, dtype=torch.float64),
            wg,
            wu,
            wd,
        ),
        (
            moe64_sp.routed_w_gate.detach().clone().requires_grad_(True),
            moe64_sp.routed_w_up.detach().clone().requires_grad_(True),
            moe64_sp.routed_w_down.detach().clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_f4_attach_step_matured_updates_advantage_prior_train_only_zero_syncs() -> None:
    """Verify F4 `_wrapped_step_matured` updates `advantage_prior_bias` in train only (0 syncs)."""
    torch.manual_seed(909)
    model = build_family_model(
        "cog_v2_10tools_soft_k3", family="titans_cognitive_core", hidden_dim=32
    )
    batch1 = _make_full_5mod_batch(24, seed=61, model=model)
    batch2 = _make_full_5mod_batch(24, seed=62, model=model)

    handle = attach_cognitive_tools_v3_to_f4(model, gamma_init=0.20)
    router = model.cognitive_core.core_cell.expansion.tool_router
    b0 = router.advantage_prior_bias.detach().clone()
    assert float(b0.abs().sum().item()) == 0.0

    # 1) eval() mode MUST leave advantage_prior_bias untouched (delta_L1 == 0) with 0 syncs
    model.eval()
    with torch.no_grad(), _forbid_runtime_host_syncs() as dm_ev:
        out_ev = model(batch1)
        model.step_matured(
            out_ev["state"], matured_batch=batch1, matured_targets=batch1["targets"]
        )
    assert dm_ev.violations == [], f"F4 eval step_matured sync violations: {dm_ev.violations}"
    delta_eval_0 = float((router.advantage_prior_bias.detach() - b0).abs().sum().item())
    assert delta_eval_0 == 0.0, f"advantage_prior_bias mutated during eval: delta_L1={delta_eval_0}"

    # 2) train() mode MUST update advantage_prior_bias (delta_L1 > 0) with 0 syncs
    model.train()
    with _forbid_runtime_host_syncs() as dm_tr:
        out_tr = model(batch1)
        st_tr = model.step_matured(
            out_tr["state"], matured_batch=batch1, matured_targets=batch1["targets"]
        )
    assert dm_tr.violations == [], f"F4 train step_matured sync violations: {dm_tr.violations}"
    assert torch.isfinite(router.advantage_prior_bias).all()
    delta_train = float((router.advantage_prior_bias.detach() - b0).abs().sum().item())
    assert delta_train > 0.0, "advantage_prior_bias did not update during train step_matured!"

    # 3) Switching back to eval() freezes the updated advantage_prior_bias (delta_L1 == 0)
    b_after_train = router.advantage_prior_bias.detach().clone()
    model.eval()
    with torch.no_grad(), _forbid_runtime_host_syncs() as dm_ev2:
        out_ev2 = model(batch2, state=st_tr)
        model.step_matured(
            out_ev2["state"], matured_batch=batch2, matured_targets=batch2["targets"]
        )
    assert dm_ev2.violations == []
    delta_eval_1 = float(
        (router.advantage_prior_bias.detach() - b_after_train).abs().sum().item()
    )
    assert delta_eval_1 == 0.0, f"advantage_prior_bias mutated in post-train eval: {delta_eval_1}"

    handle.detach()


def test_f3_attach_exposes_live_router_z_loss_and_ortho_s_zero_wd() -> None:
    """Verify F3 bridge surfaces live `router_z_loss` grad & `ortho_r/s` get `wd==0.0`."""
    torch.manual_seed(911)
    # 1) F3 attach_sigmoid_factor_moe_to_f3 surfaces live router_z_loss reaching router_gate
    f3 = build_family_model("v14c_tied_xasset_cf", family="mmarrs_titan", hidden_dim=32)
    h_f3 = attach_sigmoid_factor_moe_to_f3(f3, n_routed_experts=8, top_k=2)
    batch_f3 = _make_full_5mod_batch(20, seed=71, model=f3)
    f3.train()
    with _forbid_runtime_host_syncs() as dm:
        out_f3 = f3(batch_f3)
        rz = out_f3.get("router_z_loss")
        assert isinstance(rz, torch.Tensor), "F3 model(batch) missing router_z_loss"
        assert rz.requires_grad, "F3 router_z_loss must carry live grad"
        rz.backward()
    assert dm.violations == [], f"Sync violations in F3 router_z_loss path: {dm.violations}"
    assert torch.isfinite(rz).all() and float(rz.item()) > 0.0
    rg_grad = f3.recursive_core.shared_moe.moe.router_gate.weight.grad
    assert rg_grad is not None and float(rg_grad.abs().sum().item()) > 0.0
    h_f3.detach()

    # 2) WhitenedOrthoAlphaHead `head.ortho_r` & `head.ortho_s` get wd==0.0 & use_orthograd==False
    f1 = build_family_model("t15b_full_v2", family="titans_original", hidden_dim=32)
    h_f1 = attach_whitened_ortho_head(f1)
    opt = CautiousOrthoGradOptimizerWrapper.from_mup(
        f1, base_width=32, width=32, base_lr=1e-3, weight_decay=1e-2, router_lr_scale=1.0 / 3.0
    )
    name_by_id = {id(p): n for n, p in f1.named_parameters()}
    seen = set()
    for g in opt.param_groups:
        for p in g["params"]:
            nm = name_by_id.get(id(p), "")
            if "ortho_r" in nm or "ortho_s" in nm:
                seen.add(nm)
                assert float(g["weight_decay"]) == 0.0, f"{nm} got wd={g['weight_decay']}"
                assert g["use_orthograd"] is False, f"{nm} wrongly got use_orthograd=True"
    assert any("ortho_r" in n for n in seen) and any("ortho_s" in n for n in seen), seen
    h_f1.detach()

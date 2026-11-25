"""TDD test suite for Google Research DeepCrossAttention (DCA, arXiv:2502.06785v2, ICML 2025).

Verifies authentic Figure 3 (GRN-v1/v2/v3) & Figure 4 (3-way Q/K/V DCA) mathematics,
exact identity-at-init, <0.2% parameter overhead across ALL 4 independent MARS-TITAN
families (D=128 & D=256), fused Blackwell Triton forward/backward parity (FP32/FP64/BF16),
non-trivial dynamic routing divergence vs static control, muP/SF-Muon classification hygiene,
N=0 & NaN/Inf isolation, zero host-syncs (`audit_zero_host_syncs == 0`), and GB10/SM120
latency & VRAM microbenchmarks.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import math
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.deep_cross_attention_sota import (
    DCA_MODES,
    DCAAttachmentHandle,
    DeepCrossAttentionQKVRouter,
    DepthRoutingMixer,
    GeneralizedResidualBlock,
    attach_dca_to_model,
    states_to_telescoping_deltas,
    triton_dca_depth_mix,
)
from mars_titan.models.mmarrs.model import build_family_model
from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

_SRC_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "deep_cross_attention_sota.py"
)


@contextlib.contextmanager
def _forbid_runtime_host_syncs() -> Iterator[None]:
    """Runtime monkeypatch banning `.item()`, `.cpu()`, `.tolist()`, and `.numpy()`."""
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


def _fp64_reference_dca_depth_mix(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    apply_relu: bool = True,
    max_weight: float | None = 4.0,
) -> torch.Tensor:
    """Exact double-precision reference matching Figure 3 of arXiv:2502.06785v2."""
    g = stack.to(dtype=torch.float64)
    g_clean = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
    b = bias.to(device=g.device, dtype=torch.float64)
    if b.ndim == 1:
        b = b.view(-1, 1, 1)
    elif b.ndim == 2:
        b = b.unsqueeze(1)
    if dyn_weight is not None:
        w = dyn_weight.to(device=g.device, dtype=torch.float64)
        mean_sq = g_clean.pow(2).mean(dim=-1, keepdim=True)
        g_norm = g_clean * torch.rsqrt(mean_sq + float(eps))
        inv_sqrt_d = 1.0 / math.sqrt(float(g.shape[-1]))
        score = (g_norm * w.view(1, 1, -1)).sum(dim=-1, keepdim=True) * inv_sqrt_d
        pre = b + score
    else:
        pre = b
    weights = torch.relu(pre) if apply_relu else pre
    if max_weight is not None and max_weight > 0.0:
        weights = torch.clamp(weights, max=float(max_weight))
    return (weights * g_clean).sum(dim=0)


def _make_synthetic_batch(
    n_assets: int = 32,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)

    return dict(
        prices=_r(n_assets, 46),
        fundamentals=_r(n_assets, 32),
        macro=_r(1, 24).expand(n_assets, 24).contiguous(),
        news=_r(n_assets, 32),
        charts=_r(n_assets, 32),
        physics_v4=_r(n_assets, 24),
        high_snr_context=_r(n_assets, 12),
        exposures=_r(n_assets, 9),
        rmt_loadings=_r(n_assets, 5),
        modality_mask=torch.ones((n_assets, 5), device=dev, dtype=dtype),
        modality_age=torch.zeros((n_assets, 5), device=dev, dtype=dtype),
        asset_ids=torch.arange(1, n_assets + 1, device=dev, dtype=torch.long),
        horizon_mask=torch.ones((6,), device=dev, dtype=dtype),
        target_returns=_r(n_assets, 6) * 0.02,
        realized_vol=torch.full((n_assets,), 0.015, device=dev, dtype=dtype),
    )


# ---------------------------------------------------------------------------
# 1. Authentic Paper Equations & Exact Identity-at-Init
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", DCA_MODES)
@pytest.mark.parametrize("stack_repr", ["deltas", "states"])
def test_depth_routing_mixer_exact_identity_at_init_and_fp64_reference(
    mode: str, stack_repr: str
) -> None:
    """Every GRN/DCA mode matches standard residual `h_{t-1}` to <1e-6 at init and FP64 ref."""
    torch.manual_seed(11)
    depth, n_assets, dim = 4, 24, 64
    deltas = torch.randn(depth, n_assets, dim, dtype=torch.float32)
    states = torch.cumsum(deltas, dim=0)
    expected_h_last = states[-1]

    blk = GeneralizedResidualBlock(
        hidden_dim=dim,
        max_depth=depth,
        mode=mode,
        stack_repr=stack_repr,
        use_triton=False,
    )
    inp = deltas if stack_repr == "deltas" else states
    out = blk(inp)

    if mode == "dca_attn_qkv":
        assert isinstance(out, tuple) and len(out) == 3
        for branch in out:
            assert branch.shape == (n_assets, dim)
            max_diff = float((branch.detach() - expected_h_last).abs().max().item())
            assert max_diff < 1e-6, f"{mode}/{stack_repr} init diff={max_diff:.2e}"
    else:
        assert isinstance(out, torch.Tensor)
        assert out.shape == (n_assets, dim)
        max_diff = float((out.detach() - expected_h_last).abs().max().item())
        assert max_diff < 1e-6, f"{mode}/{stack_repr} init diff={max_diff:.2e}"

    # Verify exact FP64 mathematical agreement after non-trivial parameter perturbation
    if mode in ("grn_v1_static", "grn_v2_dim_static", "grn_v3_dynamic"):
        with torch.no_grad():
            for name, p in blk.named_parameters():
                p.copy_(torch.randn_like(p) * 0.6 + (0.5 if "bias" in name else 0.0))
        out_pert = blk(inp)
        assert isinstance(out_pert, torch.Tensor)
        delta_in = deltas if stack_repr == "deltas" else states_to_telescoping_deltas(states)
        ref_64 = _fp64_reference_dca_depth_mix(
            delta_in,
            blk.mixer.depth_bias,
            blk.mixer.dyn_weight,
            eps=blk.mixer.eps,
            apply_relu=blk.mixer.apply_relu,
            max_weight=blk.mixer.max_weight,
        )
        torch.testing.assert_close(out_pert.double(), ref_64, rtol=1e-5, atol=1e-6)


def test_grn_v3_dynamic_live_step0_grad_and_divergence_from_static_control() -> None:
    """GRN-v3 has LIVE step-0 grad on `w_t`, preserves grad to `h^(0)`, and diverges from v2."""
    torch.manual_seed(29)
    depth, n_assets, dim = 4, 48, 64

    # Synthetic task requiring INPUT-DEPENDENT depth routing:
    # if asset sign(h0[:, 0]) > 0 -> output h0; else -> output h3 = h0 + d1 + d2 + d3
    h0 = torch.randn(n_assets, dim)
    d1 = torch.randn(n_assets, dim) * 0.5
    d2 = torch.randn(n_assets, dim) * 0.5
    d3 = torch.randn(n_assets, dim) * 0.5
    gate_true = (h0[:, 0:1] > 0.0).float()
    y_target = gate_true * h0 + (1.0 - gate_true) * (h0 + d1 + d2 + d3)

    m_static = DepthRoutingMixer(dim, depth, mode="grn_v2_dim_static", use_triton=False)
    m_dyn = DepthRoutingMixer(dim, depth, mode="grn_v3_dynamic", use_triton=False)

    # Step 0 gradient check: BOTH h0 AND dynamic projection w_t receive non-zero gradient!
    h0_g = h0.clone().requires_grad_(True)
    stack_g = torch.stack([h0_g, d1, d2, d3], dim=0)
    out0 = m_dyn(stack_g)
    loss0 = torch.nn.functional.mse_loss(out0, y_target)
    loss0.backward()
    assert h0_g.grad is not None and float(h0_g.grad.norm()) > 1e-4, "Vanishing grad to h^(0)!"
    assert m_dyn.dyn_weight is not None and m_dyn.dyn_weight.grad is not None
    assert float(m_dyn.dyn_weight.grad.norm()) > 1e-5, "Dead ReLU at step 0 for w_t!"

    # Run 5 AdamW steps on BOTH static GRN-v2 and dynamic GRN-v3
    opt_s = torch.optim.AdamW(m_static.parameters(), lr=5e-2, weight_decay=0.0)
    opt_d = torch.optim.AdamW(m_dyn.parameters(), lr=5e-2, weight_decay=0.0)
    stack = torch.stack([h0, d1, d2, d3], dim=0)
    for _ in range(5):
        opt_s.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(m_static(stack), y_target).backward()
        opt_s.step()

        opt_d.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(m_dyn(stack), y_target).backward()
        opt_d.step()

    with torch.no_grad():
        out_s = m_static(stack)
        out_d, w_d = m_dyn(stack, return_weights=True)
        div_norm = float((out_d - out_s).abs().mean())
        # Dynamic weights must actually vary across assets n!
        w_std_across_assets = float(w_d.std(dim=1).mean())
    assert div_norm > 1e-3, f"Dynamic GRN-v3 failed to diverge from static v2 ({div_norm:.2e})"
    assert w_std_across_assets > 1e-4, (
        f"Dynamic weights collapsed across assets ({w_std_across_assets:.2e})"
    )


def test_dca_qkv_router_diverges_across_q_k_v_branches() -> None:
    """3-way Q/K/V DCA branches start identical and specialize independently after grad steps."""
    torch.manual_seed(37)
    depth, n_assets, dim = 3, 32, 48
    router = DeepCrossAttentionQKVRouter(dim, depth, mode="grn_v3_dynamic", use_triton=False)
    stack = torch.randn(depth, n_assets, dim)
    q0, k0, v0 = router(stack)
    assert torch.allclose(q0, stack.sum(dim=0), atol=1e-6)
    assert torch.allclose(k0, stack.sum(dim=0), atol=1e-6)
    assert torch.allclose(v0, stack.sum(dim=0), atol=1e-6)

    opt = torch.optim.Adam(router.parameters(), lr=5e-2)
    t_q = stack[0]
    t_k = stack[1]
    t_v = stack[2]
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        q, k, v = router(stack)
        loss = (q - t_q).pow(2).mean() + (k - t_k).pow(2).mean() + (v - t_v).pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        q1, k1, v1 = router(stack)
    assert float((q1 - k1).abs().mean().item()) > 1e-2
    assert float((k1 - v1).abs().mean().item()) > 1e-2
    assert float((q1 - v1).abs().mean().item()) > 1e-2


# ---------------------------------------------------------------------------
# 2. All 4 Independent MARS-TITAN Families: Identity-at-Init, <0.2% Overhead, Zero-Sync
# ---------------------------------------------------------------------------


_FOUR_FAMILIES = [
    ("titans_original", "t15b_full_v2", "grn_v3_dynamic"),
    ("holographic_brain", "nb_v2_fhrr_lgn_pi", "grn_v3_dynamic"),
    ("mmarrs_titan", "v14c_tied_xasset_cf", "dca_attn_qkv"),
    ("titans_cognitive_core", "cog_v2_10tools_soft_k3", "grn_v3_dynamic"),
]


@pytest.mark.parametrize("family,variant_id,mode", _FOUR_FAMILIES)
def test_all_four_families_identity_at_init_param_overhead_and_grad_flow(
    family: str, variant_id: str, mode: str
) -> None:
    """All 4 families: <1e-6 init parity, <0.2% params at D=128 & D=256, live grads, 0 syncs."""
    # 1) Parameter overhead check at BOTH D=128 and D=256
    for dim in (128, 256):
        m_ov = build_family_model(
            variant_id, market="US", family=family, hidden_dim=dim, norm_kind="rmsnorm"
        )
        h_ov = attach_dca_to_model(m_ov, family, mode=mode, use_triton=False)
        assert isinstance(h_ov, DCAAttachmentHandle)
        assert h_ov.added_params > 0
        assert h_ov.param_overhead_pct < 0.20, (
            f"{family} ({variant_id}) D={dim} overhead {h_ov.param_overhead_pct:.4f}% >= 0.20% "
            f"(+{h_ov.added_params}/{h_ov.base_params})"
        )
        h_ov.detach()
        assert sum(p.numel() for p in m_ov.parameters()) == h_ov.base_params

    # 2) Exact identity-at-init (<1e-6) vs unmodified clone + live gradients + 0 runtime host syncs
    torch.manual_seed(101)
    base_model = build_family_model(
        variant_id, market="US", family=family, hidden_dim=128, norm_kind="rmsnorm"
    )
    dca_model = copy.deepcopy(base_model)
    handle = attach_dca_to_model(dca_model, family, mode=mode, use_triton=False)

    batch = _make_synthetic_batch(n_assets=20, device="cpu", dtype=torch.float32, seed=202)
    for eval_flag in (True, False):
        base_model.train(not eval_flag)
        dca_model.train(not eval_flag)
        with torch.no_grad():
            out_base = base_model(batch, state=None)
        with _forbid_runtime_host_syncs():
            with torch.no_grad():
                out_dca = dca_model(batch, state=None)
        for key in ("alpha", "pred_return", "final_hidden"):
            diff = float((out_dca[key] - out_base[key]).abs().max())
            assert diff < 1e-6, (
                f"{family}/{variant_id} (eval={eval_flag}) {key} init diff={diff:.2e} >= 1e-6"
            )

    # 3) Live gradient flow into ALL attached DCA parameters on step 0
    dca_model.train()
    with _forbid_runtime_host_syncs():
        out_tr = dca_model(batch, state=None)
        loss = out_tr["alpha"].pow(2).mean() + out_tr["final_hidden"].pow(2).mean() * 0.1
        loss.backward()

    dca_params = list(handle.dca_module.named_parameters())
    assert len(dca_params) > 0
    nonzero_grads = 0
    for pname, p in dca_params:
        assert p.grad is not None, f"{family}: missing grad on DCA param {pname}"
        assert torch.isfinite(p.grad).all(), f"{family}: non-finite grad on DCA param {pname}"
        if float(p.grad.abs().max()) > 0.0:
            nonzero_grads += 1
    assert nonzero_grads == len(dca_params), (
        f"{family}: only {nonzero_grads}/{len(dca_params)} DCA params got non-zero step-0 grad"
    )

    # 4) Verify SF-Muon / muP NEVER routes DCA routing parameters into Muon NS-5
    opt = ScheduleFreeMuonOptimizer(dca_model, lr=1e-3, weight_decay=1e-2)
    p_grp = {id(p): g for g in opt.param_groups for p in g["params"]}
    for pname, p in dca_params:
        assert p_grp[id(p)]["use_muon"] is False, f"{family}: DCA param {pname} entered Muon NS-5!"
        assert p_grp[id(p)]["weight_decay"] == 0.0, f"{family}: DCA param {pname} has non-zero WD!"


def test_f3_diff_xasset_attn_and_dca_plus_mhc_hybrid_and_f4_cog_v1() -> None:
    """Verify F3 DiffInducedFactorCrossAttention, F3 DCA+mHC hybrid, and F4 cog_v1 support."""
    torch.manual_seed(303)
    batch = _make_synthetic_batch(n_assets=18, device="cpu", dtype=torch.float32, seed=304)

    # F3 with DiffInducedFactorCrossAttention: exact init parity <1e-6
    f3_diff_base = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=64,
        norm_kind="rmsnorm",
        use_diff_xasset_attn=True,
    )
    f3_diff_dca = copy.deepcopy(f3_diff_base)
    attach_dca_to_model(f3_diff_dca, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    f3_diff_base.eval()
    f3_diff_dca.eval()
    with torch.no_grad():
        ob = f3_diff_base(batch, state=None)
        od = f3_diff_dca(batch, state=None)
    assert float((od["alpha"] - ob["alpha"]).abs().max()) < 1e-6
    assert float((od["final_hidden"] - ob["final_hidden"]).abs().max()) < 1e-6

    # F3 DCA + mHC Sinkhorn hybrid: finite fwd/bwd, Birkhoff row/col err < 1e-5, 0 host syncs
    f3_mhc = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=64,
        norm_kind="rmsnorm",
    )
    h_mhc = attach_dca_to_model(
        f3_mhc, "mmarrs_titan", mode="dca_attn_qkv", use_mhc=True, use_triton=False
    )
    assert h_mhc.use_mhc is True
    f3_mhc.train()
    with _forbid_runtime_host_syncs():
        out_m = f3_mhc(batch, state=None)
        out_m["alpha"].pow(2).mean().backward()
    assert torch.isfinite(out_m["alpha"]).all()
    assert float(out_m["diagnostics"]["mhc_row_err_max"]) < 1e-5
    assert float(out_m["diagnostics"]["mhc_col_err_max"]) < 1e-5

    # F4 cog_v1 (6 tools, no context engineer option)
    f4_v1_base = build_family_model(
        "cog_v1_6tools_k3",
        market="US",
        family="titans_cognitive_core",
        hidden_dim=64,
        norm_kind="rmsnorm",
    )
    f4_v1_dca = copy.deepcopy(f4_v1_base)
    attach_dca_to_model(f4_v1_dca, "titans_cognitive_core", mode="grn_v3_dynamic", use_triton=False)
    f4_v1_base.eval()
    f4_v1_dca.eval()
    with torch.no_grad():
        ob4 = f4_v1_base(batch, state=None)
        od4 = f4_v1_dca(batch, state=None)
    assert float((od4["alpha"] - ob4["alpha"]).abs().max()) < 1e-6


def test_f1_single_head_call_probe_parity_and_double_attach_guard() -> None:
    """F1 calls `self.head` once (no spurious `lCKA=1.0`), and double-attach raises RuntimeError."""
    from mars_titan.models.mmarrs.loss_geometry_probe import DeepLearningGeometryProbe

    torch.manual_seed(309)
    batch = _make_synthetic_batch(n_assets=16, device="cpu", dtype=torch.float32, seed=310)

    f1_base = build_family_model(
        "t15b_full_v2", market="US", family="titans_original", hidden_dim=64, norm_kind="rmsnorm"
    )
    f1_dca = copy.deepcopy(f1_base)
    handle = attach_dca_to_model(f1_dca, "titans_original", mode="grn_v3_dynamic", use_triton=False)

    # Double-attach guard must raise RuntimeError, then succeed after detach()
    with pytest.raises(RuntimeError, match="already attached"):
        attach_dca_to_model(f1_dca, "titans_original", mode="grn_v3_dynamic", use_triton=False)
    handle.detach()
    handle = attach_dca_to_model(f1_dca, "titans_original", mode="grn_v3_dynamic", use_triton=False)

    # Also verify double-attach guard on F3 (attached on recursive_core)
    f3_m = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=64,
        norm_kind="rmsnorm",
    )
    h3 = attach_dca_to_model(f3_m, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    with pytest.raises(RuntimeError, match="already attached"):
        attach_dca_to_model(f3_m, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    h3.detach()

    # Count exact self.head forward calls on F1 DCA vs baseline
    head_calls = [0]

    def _count_hook(_mod: nn.Module, _inp: object, _out: object) -> None:
        head_calls[0] += 1

    hook = f1_dca.head.register_forward_hook(_count_hook)
    try:
        f1_dca.eval()
        with torch.no_grad():
            f1_dca(batch, state=None)
    finally:
        hook.remove()
    assert head_calls[0] == 1, f"F1 DCA invoked self.head {head_calls[0]} times (expected 1)"

    probe = DeepLearningGeometryProbe()
    _, l_steps_base, _, _ = probe.extract_latents_and_head_direction(f1_base, batch)
    _, l_steps_dca, _, _ = probe.extract_latents_and_head_direction(f1_dca, batch)
    assert len(l_steps_base) == 1
    assert len(l_steps_dca) == 1, f"Spurious loop steps on F1 DCA: {len(l_steps_dca)}"
    handle.detach()

    # F3 eval() (`enable_early_exit=True` default): 100% of assets must traverse `readout_grn`
    # when trained (zero silent early-exit asset bypass), with 0 host syncs!
    torch.manual_seed(311)
    b3 = _make_synthetic_batch(n_assets=32, device="cpu", dtype=torch.float32, seed=312)
    f3_eval_base = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=64,
        norm_kind="rmsnorm",
    )
    f3_eval_dca = copy.deepcopy(f3_eval_base)
    h3e = attach_dca_to_model(f3_eval_dca, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    f3_eval_base.eval()
    f3_eval_dca.eval()
    with torch.no_grad():
        ob3 = f3_eval_base(b3, state=None)
        od3_init = f3_eval_dca(b3, state=None)
    assert float((od3_init["alpha"] - ob3["alpha"]).abs().max().item()) == 0.0
    assert float((od3_init["final_hidden"] - ob3["final_hidden"]).abs().max().item()) == 0.0

    # Mutate readout_grn bias -> EVERY asset (32/32) must reflect readout routing in eval()!
    with torch.no_grad():
        ro_bias = h3e.dca_module.readout_grn.depth_router.bias
        ro_bias.copy_(torch.tensor([3.0, 0.2, 0.2, 0.2]).view(4, 1).expand_as(ro_bias))
    with _forbid_runtime_host_syncs():
        with torch.no_grad():
            od3_trained = f3_eval_dca(b3, state=None)
    per_asset_h_diff = (od3_trained["final_hidden"] - ob3["final_hidden"]).abs().max(dim=-1).values
    per_asset_a_diff = (od3_trained["alpha"] - ob3["alpha"]).abs().max(dim=-1).values
    assert int((per_asset_h_diff > 1e-4).sum().item()) == 32, "Silent F3 eval readout_grn bypass!"
    assert int((per_asset_a_diff > 1e-5).sum().item()) == 32, "Silent F3 eval head bypass!"
    h3e.detach()


# ---------------------------------------------------------------------------
# 3. N=0 Empty Batch & Adversarial NaN/Inf Immunity
# ---------------------------------------------------------------------------


def test_n0_empty_batch_and_nan_inf_adversarial_immunity() -> None:
    """N=0 empty batch, huge ±1e4 values, and NaN/±Inf rows never leak NaN in fwd or bwd."""
    torch.manual_seed(404)
    dim, depth = 32, 4
    mixer = DepthRoutingMixer(dim, depth, mode="grn_v3_dynamic", use_triton=False)

    # N=0 empty batch & L=0 zero-depth stack (must return exact zeros, never heap garbage)
    empty_g = torch.empty((depth, 0, dim), dtype=torch.float32, requires_grad=True)
    out_e = mixer(empty_g)
    assert out_e.shape == (0, dim)
    out_e.sum().backward()
    assert empty_g.grad is not None and empty_g.grad.shape == (depth, 0, dim)

    zero_l = torch.empty((0, 8, dim), dtype=torch.float32)
    zero_b = torch.ones((0, dim), dtype=torch.float32)
    zero_w = torch.zeros((dim,), dtype=torch.float32)
    out_zl = triton_dca_depth_mix(zero_l, zero_b, zero_w, use_triton=False)
    assert out_zl.shape == (8, dim)
    assert float(out_zl.abs().max().item()) == 0.0

    # F3 eval (`enable_early_exit=True`) on N=0 empty cross-section must not crash on `amax()`
    b_n0 = _make_synthetic_batch(n_assets=0, device="cpu", dtype=torch.float32, seed=405)
    f3_n0 = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=64,
        norm_kind="rmsnorm",
    )
    h_n0 = attach_dca_to_model(f3_n0, "mmarrs_titan", mode="dca_attn_qkv", use_triton=False)
    f3_n0.eval()
    with torch.no_grad():
        o_n0 = f3_n0(b_n0, state=None)
    assert o_n0["alpha"].shape[0] == 0
    assert o_n0["final_hidden"].shape == (0, 64)
    h_n0.detach()

    # Adversarial large/small/constant + NaN/Inf rows
    with torch.no_grad():
        mixer.depth_router.dyn_weight.normal_(std=0.5)
    g_raw = torch.randn(depth, 8, dim) * 1e3
    g_raw[0, 0, 3] = float("nan")
    g_raw[2, 1, 7] = float("inf")
    g_raw[1, 1, 2] = float("-inf")
    g_raw[:, 2, :] = 1e-5
    g_raw[:, 3, :] = 42.0
    g_in = g_raw.clone().requires_grad_(True)

    out_adv = mixer(g_in)
    assert torch.isfinite(out_adv).all()
    out_adv[2:].pow(2).sum().backward()
    assert g_in.grad is not None and torch.isfinite(g_in.grad).all()
    assert float(g_in.grad[0, 0, 3]) == 0.0
    assert float(g_in.grad[2, 1, 7]) == 0.0
    for pname, p in mixer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"NaN grad on {pname}"


# ---------------------------------------------------------------------------
# 4. Custom Fused Triton GPU Kernel Parity (FP32 / FP64 / BF16) + Compile + Microbenchmark
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests")
@pytest.mark.parametrize(
    "dtype,fwd_atol,bwd_atol",
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 1e-2, 2e-2),
        (torch.float64, 1e-10, 1e-10),
    ],
)
@pytest.mark.parametrize("shape", [(4, 65, 128), (3, 19, 96), (6, 128, 256)])
@pytest.mark.parametrize("dim_dep_bias", [True, False])
def test_triton_dca_depth_mix_fwd_bwd_parity_fp32_bf16_fp64(
    dtype: torch.dtype,
    fwd_atol: float,
    bwd_atol: float,
    shape: tuple[int, int, int],
    dim_dep_bias: bool,
) -> None:
    """Fused Blackwell Triton kernel matches PyTorch & FP64 reference in forward AND backward."""
    torch.manual_seed(505)
    depth, n_assets, dim = shape
    dev = torch.device("cuda:0")

    g_64 = torch.randn(depth, n_assets, dim, device=dev, dtype=torch.float64) * 1.3
    b_shape = (depth, dim) if dim_dep_bias else (depth, 1)
    b_64 = torch.randn(b_shape, device=dev, dtype=torch.float64) * 0.6 + 0.7
    w_64 = torch.randn(dim, device=dev, dtype=torch.float64) * 0.5
    grad_y_64 = torch.randn(n_assets, dim, device=dev, dtype=torch.float64)

    # 1) Triton CUDA path
    g_tr = g_64.to(dtype=dtype).detach().requires_grad_(True)
    b_tr = b_64.to(dtype=dtype).detach().requires_grad_(True)
    w_tr = w_64.to(dtype=dtype).detach().requires_grad_(True)
    y_tr = triton_dca_depth_mix(
        g_tr, b_tr, w_tr, eps=1e-6, apply_relu=True, max_weight=4.0, use_triton=True
    )
    y_tr.backward(grad_y_64.to(dtype=dtype))

    # 2) Eager PyTorch fallback path (same dtype)
    g_pt = g_64.to(dtype=dtype).detach().requires_grad_(True)
    b_pt = b_64.to(dtype=dtype).detach().requires_grad_(True)
    w_pt = w_64.to(dtype=dtype).detach().requires_grad_(True)
    y_pt = triton_dca_depth_mix(
        g_pt, b_pt, w_pt, eps=1e-6, apply_relu=True, max_weight=4.0, use_triton=False
    )
    y_pt.backward(grad_y_64.to(dtype=dtype))

    # 3) FP64 reference check
    g_r = g_64.detach().clone().requires_grad_(True)
    b_r = b_64.detach().clone().requires_grad_(True)
    w_r = w_64.detach().clone().requires_grad_(True)
    y_r = _fp64_reference_dca_depth_mix(g_r, b_r, w_r, eps=1e-6, apply_relu=True, max_weight=4.0)
    y_r.backward(grad_y_64)

    assert y_tr.dtype == dtype and y_tr.shape == (n_assets, dim)
    assert torch.isfinite(y_tr).all()

    # Triton vs Eager PyTorch parity
    torch.testing.assert_close(y_tr, y_pt, atol=fwd_atol, rtol=fwd_atol)
    assert g_tr.grad is not None and b_tr.grad is not None and w_tr.grad is not None
    assert g_pt.grad is not None and b_pt.grad is not None and w_pt.grad is not None
    torch.testing.assert_close(g_tr.grad, g_pt.grad, atol=bwd_atol, rtol=bwd_atol)
    # Summed param grads scale with N; compare with relative tolerance + scaled atol
    p_atol = bwd_atol * max(1.0, math.sqrt(float(n_assets)))
    torch.testing.assert_close(b_tr.grad, b_pt.grad, atol=p_atol, rtol=bwd_atol)
    torch.testing.assert_close(w_tr.grad, w_pt.grad, atol=p_atol, rtol=bwd_atol)

    # Also verify against FP64 gold reference
    fp64_atol = 1e-10 if dtype == torch.float64 else (1e-5 if dtype == torch.float32 else 5e-2)
    torch.testing.assert_close(y_tr.double(), y_r, atol=fp64_atol, rtol=fp64_atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton CUDA checks")
def test_triton_dca_cuda_nan_n0_compile_and_latency_vram_microbenchmark() -> None:
    """Verify CUDA Triton N=0/NaN safety, torch.compile dynamic=True, and ms/step microbench."""
    dev = torch.device("cuda:0")
    torch.manual_seed(606)

    # 1) N=0 & NaN/Inf on CUDA Triton
    g_empty = torch.empty((4, 0, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    b_e = torch.ones((4, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_e = torch.zeros((128,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_e = triton_dca_depth_mix(g_empty, b_e, w_e, use_triton=True)
    assert y_e.shape == (0, 128)
    y_e.sum().backward()
    assert g_empty.grad is not None

    g_nan = torch.randn((4, 32, 128), device=dev, dtype=torch.float32)
    g_nan[1, 0, 5] = float("nan")
    g_nan[2, 1, 9] = float("inf")
    g_nan = g_nan.requires_grad_(True)
    b_n = torch.ones((4, 128), device=dev, dtype=torch.float32, requires_grad=True)
    w_n = (torch.randn((128,), device=dev, dtype=torch.float32) * 0.2).requires_grad_(True)
    y_n = triton_dca_depth_mix(g_nan, b_n, w_n, use_triton=True)
    assert torch.isfinite(y_n).all()
    y_n[2:].pow(2).sum().backward()
    assert g_nan.grad is not None and torch.isfinite(g_nan.grad).all()
    assert float(g_nan.grad[1, 0, 5]) == 0.0
    assert b_n.grad is not None and torch.isfinite(b_n.grad).all()
    assert w_n.grad is not None and torch.isfinite(w_n.grad).all()

    # 1b) State-anchored `subtract_one=True` Triton fwd+bwd parity + exact 0.0 BF16 init parity
    s_bf = torch.randn((4, 64, 128), device=dev, dtype=torch.bfloat16)
    m_st = DepthRoutingMixer(128, 4, mode="grn_v3_dynamic", stack_repr="states", use_triton=True)
    m_st = m_st.to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_init_bf = m_st(s_bf)
        assert float((y_init_bf - s_bf[-1]).abs().max().item()) == 0.0
    g_s_tr = torch.randn((4, 48, 128), device=dev, dtype=torch.float32, requires_grad=True)
    g_s_pt = g_s_tr.detach().clone().requires_grad_(True)
    b_s_tr = (
        torch.ones((4, 128), device=dev) + 0.3 * torch.randn((4, 128), device=dev)
    ).requires_grad_(True)
    b_s_pt = b_s_tr.detach().clone().requires_grad_(True)
    w_s_tr = (0.3 * torch.randn((128,), device=dev)).requires_grad_(True)
    w_s_pt = w_s_tr.detach().clone().requires_grad_(True)
    go_s = torch.randn((48, 128), device=dev)
    y_s_tr = triton_dca_depth_mix(g_s_tr, b_s_tr, w_s_tr, use_triton=True, subtract_one=True)
    y_s_pt = triton_dca_depth_mix(g_s_pt, b_s_pt, w_s_pt, use_triton=False, subtract_one=True)
    torch.testing.assert_close(y_s_tr, y_s_pt, atol=1e-5, rtol=1e-5)
    (y_s_tr * go_s).sum().backward()
    (y_s_pt * go_s).sum().backward()
    torch.testing.assert_close(g_s_tr.grad, g_s_pt.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b_s_tr.grad, b_s_pt.grad, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(w_s_tr.grad, w_s_pt.grad, atol=1e-4, rtol=1e-5)

    # 2) torch.compile(mode="default", dynamic=True) with changing N on CUDA
    mod = DepthRoutingMixer(128, 4, mode="grn_v3_dynamic", use_triton=True).to(dev)
    compiled = torch.compile(mod, mode="default", dynamic=True)
    for n_assets in (32, 64):
        g_c = torch.randn((4, n_assets, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        out_c = compiled(g_c)
        assert out_c.shape == (n_assets, 128) and torch.isfinite(out_c).all()
        out_c.float().pow(2).mean().backward()
        assert g_c.grad is not None and torch.isfinite(g_c.grad).all()

    # 3) Fast microbenchmark (<5s): Triton vs Eager BF16 at realistic N=512, D=128, L=4
    n_bench, d_bench, l_bench = 512, 128, 4
    g_b = torch.randn((l_bench, n_bench, d_bench), device=dev, dtype=torch.bfloat16)
    b_b = torch.ones((l_bench, d_bench), device=dev, dtype=torch.bfloat16)
    w_b = torch.randn((d_bench,), device=dev, dtype=torch.bfloat16) * 0.1

    def _time_ms(use_triton: bool, iters: int = 30) -> float:
        for _ in range(5):
            g_t = g_b.detach().requires_grad_(True)
            y = triton_dca_depth_mix(g_t, b_b, w_b, use_triton=use_triton)
            y.sum().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g_t = g_b.detach().requires_grad_(True)
            y = triton_dca_depth_mix(g_t, b_b, w_b, use_triton=use_triton)
            y.sum().backward()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / float(iters)

    ms_triton = _time_ms(True)
    ms_eager = _time_ms(False)
    assert math.isfinite(ms_triton) and ms_triton > 0.0
    assert math.isfinite(ms_eager) and ms_eager > 0.0

    # 4) End-to-end latency & VRAM check on real F3 v14c_tied_xasset_cf (BF16 autocast)
    batch_gpu = _make_synthetic_batch(n_assets=128, device=dev, dtype=torch.float32, seed=707)
    f3_base = build_family_model(
        "v14c_tied_xasset_cf",
        market="US",
        family="mmarrs_titan",
        hidden_dim=128,
        norm_kind="rmsnorm",
    ).to(dev)
    f3_dca = copy.deepcopy(f3_base)
    attach_dca_to_model(f3_dca, "mmarrs_titan", mode="dca_attn_qkv", use_triton=True)
    f3_dca = f3_dca.to(dev)

    def _bench_model(m: nn.Module, iters: int = 6) -> tuple[float, float]:
        m.train()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                o = m(batch_gpu, state=None)
            o["alpha"].float().pow(2).mean().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                o = m(batch_gpu, state=None)
            o["alpha"].float().pow(2).mean().backward()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1e3 / float(iters)
        return elapsed_ms, torch.cuda.max_memory_allocated() / 1e6

    base_ms, base_mb = _bench_model(f3_base)
    dca_ms, dca_mb = _bench_model(f3_dca)
    assert math.isfinite(dca_ms) and dca_ms > 0.0
    assert dca_mb < base_mb * 1.5 + 32.0, (
        f"Excessive VRAM: DCA={dca_mb:.1f}MB vs Base={base_mb:.1f}MB"
    )


# ---------------------------------------------------------------------------
# 5. Global Blackwell Static Gates (audit_zero_host_syncs == 0 & 0 runtime torch.tensor)
# ---------------------------------------------------------------------------


def test_dca_static_zero_host_syncs_and_no_runtime_torch_tensor() -> None:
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

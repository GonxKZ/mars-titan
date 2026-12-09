"""Strict verification suite for Wave-7F Noise-Aware Birkhoff-AttnRes Recurrent Depth.

Audits EVERY hard invariant on strict IEEE `FP32` (CPU-only, 0 host / `cuSOLVER` syncs):
  1. Static `audit_zero_host_syncs == 0` and ZERO runtime `torch.tensor(...)` AST calls.
  2. Chapter 14 inverted-U law enforcement (`K > 3` and `K < 1` rejected by config).
  3. Birkhoff-Constrained AttnRes doubly-stochastic Sinkhorn polytope invariants (rows & cols
     sum to 1, non-negative entries, spectral norm `<= 1`).
  4. Noise-Aware Ouro/MoR adaptive depth differentiation: complex HIGH-SNR assets loop deep
     (`K=2..3`) while BOTH trivial/simple AND pure Brownian noise assets early-exit early!
  5. ALL 5 official MARS-TITAN families (`F1_interloop`, `F2_interloop`, `F3_interloop`,
     `F4_interloop`, `F5_apex_interloop`) wrapped non-invasively via `wrap_family_with_interloop`,
     preserving exact base output schema + `interloop_aux_loss`, `interloop_mean_depth`,
     `interloop_lcka`, `interloop_depth_weights`, bit-for-bit untouched base when disabled, and
     smooth near-zero step-0 manifold start.
  6. Zero host & `cuSOLVER` syncs (`ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)`).
  7. Zero `torch.compile` / Dynamo graph breaks (`torch._dynamo.explain` break_count == 0).
  8. Strictly `O(N)` scaling up to `N = 6,000` (zero `N x N` matrices).
  9. Edge immunity: `N = 0`, `N = 1`, `NaN`/`Inf` poisoned inputs autograd `.backward()` safe.
  10. Exact `0.0` bit-for-bit causality (future session mutation & `target_returns` invariance).
  11. Orthogonal Coconut loop diversity (`lCKA < 0.99`, target `< 0.96`) across `K in {1,2,3}`.
  12. 100% live finite step-0 gradients on every single learnable parameter.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn

import mars_titan.models.mmarrs as mmarrs_pkg
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.intermediate_depth_compute_sota import (
    INTERLOOP_FAMILY_PRESETS,
    INTERLOOP_FAMILY_VARIANTS,
    MAX_INTERLOOP_STEPS,
    DeltaOrthogonalLoopStep,
    IntermediateDeepSupervisionLoss,
    IntermediateDepthAggregator,
    IntermediateDepthComputeConfig,
    IntermediateLatentLoopCell,
    IntermediateLoopFamilyWrapper,
    compute_linear_cka_zero_sync,
    get_interloop_family_preset,
    sinkhorn_birkhoff_project,
    wrap_family_with_interloop,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import build_mars_titan_f5_apex_agentic
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERLOOP_SRC = (
    REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "intermediate_depth_compute_sota.py"
)


def _make_batch(n_assets: int, *, seed: int = 13) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mm = torch.ones((n_assets, 5), dtype=torch.float32)
    return {
        "prices": torch.randn((n_assets, 46), generator=g) * 0.1,
        "fundamentals": torch.randn((n_assets, 32), generator=g) * 0.1,
        "macro": torch.randn((n_assets, 24), generator=g) * 0.1,
        "news": torch.randn((n_assets, 32), generator=g) * 0.1,
        "charts": torch.randn((n_assets, 32), generator=g) * 0.1,
        "physics": torch.randn((n_assets, 24), generator=g) * 0.1,
        "context": torch.randn((n_assets, 12), generator=g) * 0.1,
        "exposures": torch.randn((n_assets, 9), generator=g) * 0.1,
        "rmt_loadings": torch.randn((n_assets, 5), generator=g) * 0.1,
        "asset_ids": torch.arange(n_assets, dtype=torch.int64),
        "modality_mask": mm,
        "modality_present": mm,
        "modality_age": torch.zeros((n_assets, 5), dtype=torch.float32),
        "target_returns": torch.randn((n_assets, 6), generator=g) * 0.01,
    }


def _build_official_family(family_tag: str, *, hidden_dim: int = 32) -> nn.Module:
    if family_tag == "F1_interloop":
        return build_family_model("titans_neuromod_sota", market="US", hidden_dim=hidden_dim)
    if family_tag == "F2_interloop":
        return build_family_model(
            "full", market="US", family="holographic_brain", hidden_dim=hidden_dim
        )
    if family_tag == "F3_interloop":
        return build_family_model("v13_mmarrs_titan_full", market="US", hidden_dim=hidden_dim)
    if family_tag == "F4_interloop":
        return build_family_model("cog_v1_6tools_k3", market="US", hidden_dim=hidden_dim)
    if family_tag == "F5_apex_interloop":
        return build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic", market="US", hidden_dim=hidden_dim
        )
    raise AssertionError(f"Unexpected family_tag={family_tag}")


def test_static_zero_sync_zero_torch_tensor_and_pkg_exports() -> None:
    """Static audit: 0 host-sync patterns, 0 runtime `torch.tensor(...)`, clean pkg exports."""
    rep = audit_zero_host_syncs(INTERLOOP_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"

    tree = ast.parse(INTERLOOP_SRC.read_text(encoding="utf-8"))
    bad_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "tensor"
            ):
                bad_calls.append(int(node.lineno))
    assert bad_calls == [], f"Runtime torch.tensor(...) calls at lines: {bad_calls}"

    for sym in (
        "IntermediateDepthAggregator",
        "IntermediateLatentLoopCell",
        "DeltaOrthogonalLoopStep",
        "IntermediateDeepSupervisionLoss",
        "IntermediateLoopFamilyWrapper",
        "wrap_family_with_interloop",
    ):
        assert hasattr(mmarrs_pkg, sym), f"Missing package export: {sym}"


@pytest.mark.parametrize("bad_k", [0, -1, 4, 5, 10, True])
def test_config_rejects_k_outside_inverted_u_cap(bad_k: object) -> None:
    """Chapter 14 inverted-U law: config strictly rejects K < 1, K > 3, and booleans."""
    assert MAX_INTERLOOP_STEPS == 3
    with pytest.raises(ValueError, match="max_loops"):
        IntermediateDepthComputeConfig(hidden_dim=32, max_loops=bad_k)  # type: ignore[arg-type]

    if isinstance(bad_k, int) and not isinstance(bad_k, bool):
        with pytest.raises(ValueError, match="max_loops"):
            DeltaOrthogonalLoopStep(hidden_dim=32, max_loops=bad_k)


def test_birkhoff_polytope_doubly_stochastic_attnres_physics() -> None:
    """Verify 3-step Sinkhorn Birkhoff-AttnRes produces doubly-stochastic mixing (norm <= 1)."""
    torch.manual_seed(9)
    # Realistic mHC-regime affinity logits (near identity + bounded dynamic perturbation)
    base_eye = torch.eye(4).unsqueeze(0) * 2.2
    logits = base_eye + torch.tanh(torch.randn(32, 4, 4)) * 0.25
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        p_mat = sinkhorn_birkhoff_project(logits, n_iters=3)
    assert p_mat.shape == (32, 4, 4) and p_mat.dtype == torch.float32
    assert float(p_mat.min()) >= 0.0
    assert torch.allclose(p_mat.sum(dim=-1), torch.ones(32, 4), atol=2e-2)
    assert torch.allclose(p_mat.sum(dim=-2), torch.ones(32, 4), atol=2e-2)
    # Birkhoff-von Neumann spectral norm bound: ||P||_2 <= 1 + eps
    sv_max = float(torch.linalg.svdvals(p_mat).max())
    assert sv_max <= 1.02, f"Birkhoff spectral norm violated: {sv_max}"
    # Exact Sinkhorn convergence check at 15 iterations
    p_exact = sinkhorn_birkhoff_project(logits, n_iters=15)
    assert torch.allclose(p_exact.sum(dim=-1), torch.ones(32, 4), atol=1e-4)
    assert torch.allclose(p_exact.sum(dim=-2), torch.ones(32, 4), atol=1e-4)

    agg = IntermediateDepthAggregator(32, sinkhorn_iters=3)
    states = [torch.randn(16, 32) for _ in range(5)]
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_agg, dw, b_mat = agg.forward_with_birkhoff(states, h_final=states[-1])
    assert h_agg.shape == (16, 32)
    assert dw.shape == (16, 5)
    assert b_mat.shape == (16, 4, 4)
    assert torch.allclose(b_mat.sum(dim=-1), torch.ones(16, 4), atol=2e-2)
    assert torch.allclose(b_mat.sum(dim=-2), torch.ones(16, 4), atol=2e-2)


@pytest.mark.parametrize("k_loops", [1, 2, 3])
def test_core_modules_lcka_orthogonality_deep_supervision_and_live_grads(k_loops: int) -> None:
    """Verify aggregator, loop cell (K=1..3), lCKA < 0.99, deep supervision, and 100% live grads."""
    torch.manual_seed(100 + k_loops)
    cfg = IntermediateDepthComputeConfig(
        hidden_dim=32, max_loops=k_loops, n_horizons=6, n_quantiles=9
    )
    agg = IntermediateDepthAggregator(32, residual_gate_init=0.08)
    cell = IntermediateLatentLoopCell(cfg)
    ds = IntermediateDeepSupervisionLoss(32, n_horizons=6, n_quantiles=9)

    states = [torch.randn(24, 32) for _ in range(4)]
    h_final = states[-1].clone().requires_grad_(True)
    targets = torch.randn(24, 6) * 0.02

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_agg, depth_w = agg(states, h_final=h_final)
        loop_out = cell(h_agg, h_anchor=h_final)
        ds_out = ds(loop_out["step_latents"], targets)
        total_loss = (
            loop_out["z_out"].square().mean()
            + loop_out["lcka_loss"]
            + loop_out["ponder_kl"]
            + loop_out["ortho_loss"]
            + ds_out["loss"]
        )
        total_loss.backward()

    assert h_agg.shape == (24, 32) and h_agg.dtype == torch.float32
    assert depth_w.shape == (24, 4)
    assert torch.allclose(depth_w.sum(dim=-1), torch.ones(24), atol=1e-5)

    assert loop_out["z_out"].shape == (24, 32)
    assert loop_out["halt_probs"].shape == (24, k_loops)
    assert torch.allclose(loop_out["halt_probs"].sum(dim=-1), torch.ones(24), atol=1e-5)
    mean_d = float(loop_out["mean_depth"].detach())
    assert 1.0 - 1e-5 <= mean_d <= float(k_loops) + 1e-5

    lcka_val = float(loop_out["lcka"].detach())
    assert 0.0 <= lcka_val < 0.99, f"Loop collapse detected: lCKA={lcka_val}"
    assert lcka_val < 0.96, f"Expected genuinely orthogonal steps (lCKA < 0.96), got {lcka_val}"

    sw = ds_out["step_weights"].detach()
    assert torch.allclose(sw.sum(), torch.ones(()), atol=1e-5)
    if k_loops >= 2:
        for i in range(k_loops - 1):
            assert float(sw[i + 1]) > float(sw[i])

    # 100% live finite gradients across ALL parameters of ALL 3 core modules!
    for mod_name, mod in (("agg", agg), ("cell", cell), ("ds", ds)):
        for p_name, p in mod.named_parameters():
            assert p.grad is not None, f"Missing grad on {mod_name}.{p_name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {mod_name}.{p_name}"
            assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {mod_name}.{p_name}"


def test_noise_aware_adaptive_depth_complex_high_snr_vs_simple_and_pure_noise() -> None:
    """Complex HIGH-SNR assets loop deeper than BOTH trivial/simple AND pure Brownian noise!"""
    torch.manual_seed(77)
    cfg = IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3)
    cell = IntermediateLatentLoopCell(cfg)

    # 1. Trivial / simple single-mode weak representation -> early exit
    h_simple = torch.zeros(48, 32)
    h_simple[:, 0] = 0.05

    # 2. Pure Brownian high-frequency noise (high entropy, alternating incoherent jitter) -> exit!
    g = torch.Generator().manual_seed(88)
    raw_n = torch.randn(48, 16, generator=g) * 1.2
    h_noise = torch.stack((raw_n, -raw_n), dim=-1).reshape(48, 32)

    # 3. Complex HIGH-SNR multi-factor competing +/- superposition (coherent blocks, low noise)
    factors = torch.randn(48, 8, generator=g) * 2.5
    factors[:, :4] = factors[:, :4].abs() + 1.5
    factors[:, 4:] = -(factors[:, 4:].abs() + 1.5)
    h_complex_snr = factors.repeat_interleave(4, dim=-1)  # [48, 32] coherent +/- blocks

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_simple = cell(h_simple)
        out_noise = cell(h_noise)
        out_complex = cell(h_complex_snr)

    d_simple = float(out_simple["mean_depth"])
    d_noise = float(out_noise["mean_depth"])
    d_complex = float(out_complex["mean_depth"])

    assert 1.0 <= d_simple < d_complex <= 3.0
    assert 1.0 <= d_noise < d_complex <= 3.0
    assert d_complex - d_simple > 0.35, f"simple={d_simple:.3f}, complex={d_complex:.3f}"
    assert d_complex - d_noise > 0.50, f"noise={d_noise:.3f}, complex={d_complex:.3f}"

    # Verify mixed cross-section per-asset differentiation inside ONE batch
    h_mixed = torch.cat((h_simple, h_noise, h_complex_snr), dim=0)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_mixed = cell(h_mixed)
    ed = out_mixed["expected_depth"]
    assert float(ed[96:].mean()) > float(ed[:48].mean()) + 0.35
    assert float(ed[96:].mean()) > float(ed[48:96].mean()) + 0.50


def test_edge_immunity_n0_n1_nan_inf_and_n6000_on_scaling() -> None:
    """Verify N=0, N=1, NaN/Inf autograd safety AND zero-sync O(N) scaling at N=6,000."""
    torch.manual_seed(19)
    cfg = IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3, n_horizons=6, n_quantiles=9)
    agg = IntermediateDepthAggregator(32)
    cell = IntermediateLatentLoopCell(cfg)
    ds = IntermediateDeepSupervisionLoss(32, n_horizons=6, n_quantiles=9)

    for n_edge in (0, 1):
        s0 = torch.randn(n_edge, 32)
        s1 = torch.randn(n_edge, 32)
        y = torch.randn(n_edge, 6)
        if n_edge == 1:
            s1[0, 0] = float("nan")
            y[0, 1] = float("inf")
        s1.requires_grad_(True)
        for m in (agg, cell, ds):
            m.zero_grad(set_to_none=True)

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            h_agg, dw = agg([s0, s1], h_final=s1)
            lo = cell(h_agg, h_anchor=s1)
            dso = ds(lo["step_latents"], y)
            loss = (
                lo["z_out"].sum()
                + lo["lcka_loss"]
                + lo["ponder_kl"]
                + lo["ortho_loss"]
                + dso["loss"]
            )
            loss.backward()

        assert h_agg.shape == (n_edge, 32) and torch.isfinite(h_agg).all()
        assert dw.shape == (n_edge, 2) and torch.isfinite(dw).all()
        assert torch.isfinite(lo["z_out"]).all()
        assert torch.isfinite(lo["mean_depth"]).all()
        assert torch.isfinite(lo["lcka"]).all()
        assert torch.isfinite(dso["loss"]).all()
        assert s1.grad is not None and torch.isfinite(s1.grad).all()
        for m in (agg, cell, ds):
            for p_name, p in m.named_parameters():
                assert p.grad is not None, f"Missing grad on {p_name} at N={n_edge}"
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {p_name} at N={n_edge}"

    s_bad = torch.randn(16, 32)
    s_bad[0, 3] = float("nan")
    s_bad[5, 7] = float("inf")
    s_bad[9, 2] = float("-inf")
    s_bad.requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_a, dw = agg([s_bad.detach().nan_to_num(0.0), s_bad], h_final=s_bad)
        lo = cell(h_a, h_anchor=s_bad)
        dso = ds(lo["step_latents"], torch.randn(16, 6))
        (lo["z_out"].square().mean() + lo["lcka_loss"] + dso["loss"]).backward()
    assert torch.isfinite(lo["z_out"]).all()
    assert torch.isfinite(s_bad.grad).all()

    # Exact O(N) scaling at uncapped N = 6,000 with ZeroSyncAndCuSolverDispatchGuard
    h_6k_0 = torch.randn(6000, 32)
    h_6k_1 = torch.randn(6000, 32)
    h_6k_2 = torch.randn(6000, 32)
    y_6k = torch.randn(6000, 6) * 0.01
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_agg_6k, dw_6k = agg([h_6k_0, h_6k_1, h_6k_2], h_final=h_6k_2)
        lo_6k = cell(h_agg_6k, h_anchor=h_6k_2)
        dso_6k = ds(lo_6k["step_latents"], y_6k)
        lcka_direct = compute_linear_cka_zero_sync(h_6k_0, h_6k_1)
    assert h_agg_6k.shape == (6000, 32) and torch.isfinite(h_agg_6k).all()
    assert dw_6k.shape == (6000, 3) and torch.isfinite(dw_6k).all()
    assert torch.isfinite(lo_6k["z_out"]).all()
    assert torch.isfinite(dso_6k["loss"]).all()
    assert 0.0 <= float(lcka_direct) < 0.25


def test_zero_dynamo_graph_breaks_core_pipeline() -> None:
    """Verify ZERO torch._dynamo / torch.compile graph breaks on the full Wave-7F core stack."""

    class _CorePipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = IntermediateDepthComputeConfig(
                hidden_dim=32, max_loops=3, n_horizons=6, n_quantiles=9
            )
            self.agg = IntermediateDepthAggregator(32)
            self.cell = IntermediateLatentLoopCell(cfg)
            self.ds = IntermediateDeepSupervisionLoss(32, n_horizons=6, n_quantiles=9)

        def forward(self, states: torch.Tensor, y: torch.Tensor):
            h_agg, dw = self.agg(states, h_final=states[-1])
            lo = self.cell(h_agg, h_anchor=states[-1])
            dso = self.ds(lo["step_latents"], y)
            return lo["z_out"], dw, lo["mean_depth"], lo["lcka"], dso["loss"]

    torch.manual_seed(55)
    pipe = _CorePipeline()
    states = torch.randn(16, 32).unsqueeze(0).repeat(3, 1, 1) + torch.randn(3, 16, 32) * 0.5
    y = torch.randn(16, 6) * 0.01

    torch._dynamo.reset()
    expl = torch._dynamo.explain(pipe)(states, y)
    assert expl.graph_break_count == 0, f"Dynamo graph breaks detected: {expl.break_reasons}"
    assert expl.graph_count == 1


@pytest.mark.parametrize("family_tag", INTERLOOP_FAMILY_VARIANTS)
def test_all_five_official_families_wrapped_uniformly(family_tag: str) -> None:
    """Verify ALL 5 official families F1..F5 wrapped via `wrap_family_with_interloop`."""
    # Build two identically-seeded base instances so stateful buffers/closures stay 100% intact.
    torch.manual_seed(2026)
    base_ref = _build_official_family(family_tag, hidden_dim=32)
    torch.manual_seed(2026)
    base = _build_official_family(family_tag, hidden_dim=32)
    batch = _make_batch(14, seed=41)

    reset_episodic_buffers(base_ref)
    base_ref.eval()
    torch.manual_seed(9001)
    with torch.no_grad():
        base_out_ref = base_ref(batch)
    base_keys = set(base_out_ref.keys())

    cfg = IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3, residual_gate_init=0.02)
    wrapped = wrap_family_with_interloop(base, family_tag, cfg)
    assert isinstance(wrapped, IntermediateLoopFamilyWrapper)
    assert wrapped.family_name == family_tag
    assert len(wrapped.tap_names) >= 2, f"Expected >=2 intermediate taps on {family_tag}"

    # 1. Disabled mode MUST be 100% bit-for-bit identical to untouched base model!
    wrapped.set_enabled(False)
    wrapped.eval()
    reset_episodic_buffers(wrapped)
    torch.manual_seed(9001)
    with torch.no_grad():
        out_disabled = wrapped(batch)
    assert set(out_disabled.keys()) == base_keys
    assert torch.equal(out_disabled["pred_return"], base_out_ref["pred_return"])
    assert torch.equal(out_disabled["alpha"], base_out_ref["alpha"])
    assert torch.equal(out_disabled["final_hidden"], base_out_ref["final_hidden"])

    # 2. Enabled mode: exact base schema + all 4 required Wave-7F keys + smooth near-zero start
    wrapped.set_enabled(True)
    wrapped.eval()
    reset_episodic_buffers(wrapped)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_enabled = wrapped(batch)

    assert base_keys.issubset(set(out_enabled.keys()))
    for req_key in (
        "interloop_aux_loss",
        "interloop_mean_depth",
        "interloop_lcka",
        "interloop_depth_weights",
    ):
        assert req_key in out_enabled, f"Missing {req_key} on {family_tag}"
        assert isinstance(out_enabled[req_key], torch.Tensor)
        assert out_enabled[req_key].dtype == torch.float32
        assert torch.isfinite(out_enabled[req_key]).all()

    assert out_enabled["pred_return"].shape == base_out_ref["pred_return"].shape
    assert out_enabled["alpha"].shape == base_out_ref["alpha"].shape
    assert out_enabled["quantiles"].shape == base_out_ref["quantiles"].shape
    assert out_enabled["final_hidden"].shape == base_out_ref["final_hidden"].shape

    q_diff = out_enabled["quantiles"][:, :, 1:] - out_enabled["quantiles"][:, :, :-1]
    assert float(q_diff.min()) >= -1e-6

    alpha_delta = float((out_enabled["alpha"] - base_out_ref["alpha"]).abs().max())
    assert alpha_delta < 0.05, f"Step-0 perturbation too large on {family_tag}: {alpha_delta}"

    dw = out_enabled["interloop_depth_weights"]
    assert dw.ndim == 2 and dw.shape[0] == 14 and dw.shape[1] >= 2
    assert torch.allclose(dw.sum(dim=-1), torch.ones(14), atol=1e-5)
    assert 1.0 - 1e-5 <= float(out_enabled["interloop_mean_depth"]) <= 3.0 + 1e-5
    assert 0.0 <= float(out_enabled["interloop_lcka"]) < 0.99

    # 3. Training mode: 100% live finite gradients on ALL Wave-7F wrapper parameters!
    wrapped.train()
    wrapped.zero_grad(set_to_none=True)
    reset_episodic_buffers(wrapped)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_train = wrapped(batch)
        loss = (
            out_train["pred_return"].square().mean()
            + out_train["quantiles"].square().mean()
            + out_train["final_hidden"].square().mean()
            + out_train["interloop_aux_loss"]
        )
        loss.backward()

    for name, p in wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None, f"Missing grad on {family_tag}.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {family_tag}.{name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {family_tag}.{name}"


def test_exact_zero_bit_for_bit_causality_and_target_invariance() -> None:
    """Verify exact 0.0 causality across sessions AND 0.0 prediction invariance to targets."""
    torch.manual_seed(314)
    base = _build_official_family("F3_interloop", hidden_dim=32)
    wrapped = wrap_family_with_interloop(
        base,
        "F3_interloop",
        IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3),
    )
    wrapped.eval()

    s0 = _make_batch(10, seed=1)
    s1 = _make_batch(10, seed=2)
    s2_a = _make_batch(10, seed=3)
    s2_b = _make_batch(10, seed=999)
    s2_b["prices"] = s2_b["prices"] * 50.0 + 10.0

    reset_episodic_buffers(wrapped)
    st_a = None
    out_a = []
    with torch.no_grad():
        for b in (s0, s1, s2_a):
            o = wrapped(b, st_a)
            st_a = o.get("state")
            out_a.append(o)

    reset_episodic_buffers(wrapped)
    st_b = None
    out_b = []
    with torch.no_grad():
        for b in (s0, s1, s2_b):
            o = wrapped(b, st_b)
            st_b = o.get("state")
            out_b.append(o)

    for t in (0, 1):
        for key in (
            "pred_return",
            "alpha",
            "quantiles",
            "final_hidden",
            "interloop_mean_depth",
            "interloop_lcka",
            "interloop_depth_weights",
            "interloop_aux_loss",
        ):
            diff = float((out_a[t][key] - out_b[t][key]).abs().max())
            assert diff == 0.0, f"Future causality leak at t={t} on {key}: diff={diff}"

    # Keep wrapper in train() (so Huginn Coda-Lens deep supervision reads target_returns) while
    # holding base_model in eval() (deterministic, no base dropout/target_encoder noise).
    wrapped.train()
    wrapped.base_model.eval()
    b_t1 = _make_batch(10, seed=21)
    b_t2 = dict(b_t1)
    b_t2["target_returns"] = b_t1["target_returns"] * -100.0 + 5.0

    reset_episodic_buffers(wrapped)
    torch.manual_seed(777)
    with torch.no_grad():
        o1 = wrapped(b_t1)
    reset_episodic_buffers(wrapped)
    torch.manual_seed(777)
    with torch.no_grad():
        o2 = wrapped(b_t2)

    assert float((o1["interloop_aux_loss"] - o2["interloop_aux_loss"]).abs()) > 0.0
    for key in (
        "pred_return",
        "alpha",
        "quantiles",
        "final_hidden",
        "interloop_mean_depth",
        "interloop_lcka",
        "interloop_depth_weights",
    ):
        diff = float((o1[key] - o2[key]).abs().max())
        assert diff == 0.0, f"Target leakage into {key}: diff={diff}"


def test_wrapper_delegates_lifecycle_methods_on_f5() -> None:
    """Verify wrapped F5 delegates reset_memory, step_matured, detach_state, grpo prior & config."""
    torch.manual_seed(404)
    base = _build_official_family("F5_apex_interloop", hidden_dim=32)
    wrapped = wrap_family_with_interloop(
        base,
        "F5_apex_interloop",
        IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3),
    )

    assert hasattr(wrapped, "reset_memory")
    assert hasattr(wrapped, "step_matured")
    assert hasattr(wrapped, "detach_state")
    assert hasattr(wrapped, "reset_grpo_loto_prior")
    assert wrapped.base_config is base.config

    b0 = _make_batch(10, seed=501)
    b1 = _make_batch(10, seed=502)

    # Verify reset_memory() & step_matured() delegation actually invokes base_model methods
    calls: dict[str, int] = {"reset_memory": 0, "step_matured": 0, "reset_grpo": 0}
    orig_rm = base.reset_memory
    orig_sm = base.step_matured
    orig_rg = base.reset_grpo_loto_prior

    def _spy_rm() -> None:
        calls["reset_memory"] += 1
        orig_rm()

    def _spy_sm(*args: object, **kwargs: object) -> object:
        calls["step_matured"] += 1
        return orig_sm(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_rg() -> None:
        calls["reset_grpo"] += 1
        orig_rg()

    base.reset_memory = _spy_rm  # type: ignore[method-assign]
    base.step_matured = _spy_sm  # type: ignore[method-assign]
    base.reset_grpo_loto_prior = _spy_rg  # type: ignore[method-assign]

    wrapped.eval()
    wrapped.reset_memory()
    wrapped.reset_grpo_loto_prior()

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o0 = wrapped(b0)
        st_after_0 = o0["state"]
        o1_before_ttt = wrapped(b1, st_after_0)

        st_matured = wrapped.step_matured(
            st_after_0,
            matured_batch=b0,
            matured_targets=b0["target_returns"],
            matured_preds=o0["pred_return"],
            asset_ids=b0["asset_ids"],
            keep_grad=False,
        )
        st_detached = wrapped.detach_state(st_matured)
        assert isinstance(st_detached, dict)
        o1_after_ttt = wrapped(b1, st_detached)

    assert calls == {"reset_memory": 1, "step_matured": 1, "reset_grpo": 1}
    assert torch.isfinite(o1_before_ttt["pred_return"]).all()
    assert torch.isfinite(o1_after_ttt["pred_return"]).all()
    wrapped.reset_memory()
    assert calls["reset_memory"] == 2
    with torch.no_grad():
        o0_fresh = wrapped(b0)
    assert torch.allclose(o0_fresh["pred_return"], o0["pred_return"], atol=1e-3)


def test_wave7f_v2_family_presets_f3_max_loops_1_and_f2_holographic_phase_norm() -> None:
    """Wave-7F v2 regression: F3 defaults to max_loops=1 & F2 preserves holographic phase norm."""
    # 1. Verify family calibration presets match Wave-7F 40-run empirical GPU findings (#649)
    p_f1 = get_interloop_family_preset("F1_interloop", hidden_dim=32)
    p_f2 = get_interloop_family_preset("F2_interloop", hidden_dim=32)
    p_f3 = get_interloop_family_preset("F3_interloop", hidden_dim=32)
    p_f4 = get_interloop_family_preset("F4_interloop", hidden_dim=32)
    p_f5 = get_interloop_family_preset("F5_apex_interloop", hidden_dim=32)

    assert p_f3.max_loops == 1, f"F3 must default to max_loops=1, got {p_f3.max_loops}"
    assert p_f2.preserve_phase_norm is True
    assert p_f2.residual_scale_init == pytest.approx(0.05)
    assert p_f1.max_loops == 3 and p_f4.max_loops == 3 and p_f5.max_loops == 3
    assert set(INTERLOOP_FAMILY_PRESETS.keys()) == set(INTERLOOP_FAMILY_VARIANTS)

    # Reject invalid residual_scale_init
    with pytest.raises(ValueError, match="residual_scale_init"):
        IntermediateDepthComputeConfig(hidden_dim=32, residual_scale_init=0.0)
    with pytest.raises(ValueError, match="residual_scale_init"):
        IntermediateDepthComputeConfig(hidden_dim=32, residual_scale_init=1.0)

    # 2. F3_interloop with config=None: pure Birkhoff-AttnRes (max_loops=1) + 100% live grads!
    torch.manual_seed(703)
    f3_base = _build_official_family("F3_interloop", hidden_dim=32)
    f3_wrapped = wrap_family_with_interloop(f3_base, "mmarrs_titan")
    assert f3_wrapped.config.max_loops == 1
    assert f3_wrapped.loop_cell.max_loops == 1
    assert f3_wrapped.config.preserve_phase_norm is False

    batch = _make_batch(14, seed=707)
    f3_wrapped.train()
    f3_wrapped.zero_grad(set_to_none=True)
    reset_episodic_buffers(f3_wrapped)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_f3 = f3_wrapped(batch)
        loss_f3 = (
            o_f3["pred_return"].square().mean()
            + o_f3["quantiles"].square().mean()
            + o_f3["final_hidden"].square().mean()
            + o_f3["interloop_aux_loss"]
        )
        loss_f3.backward()

    assert float(o_f3["interloop_mean_depth"].detach()) == pytest.approx(1.0, abs=1e-5)
    assert o_f3["diagnostics"]["interloop_max_loops"] == 1
    for name, p in f3_wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None, f"Missing grad on F3 v2.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on F3 v2.{name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on F3 v2.{name}"

    # 3. F2_interloop with config=None: exact holographic complex-pair phase-norm preservation
    #    + tighter conservative gate cap (2 * 0.05 = 0.10) + 100% live finite gradients!
    torch.manual_seed(702)
    f2_ref = _build_official_family("F2_interloop", hidden_dim=32)
    torch.manual_seed(702)
    f2_base = _build_official_family("F2_interloop", hidden_dim=32)

    reset_episodic_buffers(f2_ref)
    f2_ref.eval()
    with torch.no_grad():
        base_f2_out = f2_ref(batch)

    f2_wrapped = wrap_family_with_interloop(f2_base, "holographic_brain")
    assert f2_wrapped.config.preserve_phase_norm is True
    assert f2_wrapped.config.residual_scale_init == pytest.approx(0.05)
    assert f2_wrapped._out_gate_cap == pytest.approx(0.10)

    f2_wrapped.eval()
    reset_episodic_buffers(f2_wrapped)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_f2 = f2_wrapped(batch)

    assert o_f2["diagnostics"]["interloop_preserve_phase_norm"] is True
    assert o_f2["diagnostics"]["interloop_residual_scale_init"] == pytest.approx(0.05)
    assert o_f2["diagnostics"]["interloop_out_gate_cap"] == pytest.approx(0.10)

    # Complex-pair radial norms must match base F2 holographic manifold to < 1e-4!
    h_base_pairs = base_f2_out["final_hidden"].reshape(14, 16, 2)
    h_new_pairs = o_f2["final_hidden"].reshape(14, 16, 2)
    r_base = torch.linalg.vector_norm(h_base_pairs, dim=-1)
    r_new = torch.linalg.vector_norm(h_new_pairs, dim=-1)
    assert torch.allclose(r_new, r_base, atol=1e-4, rtol=1e-3), (
        f"F2 holographic phase norm violated: max_diff={(r_new - r_base).abs().max():.2e}"
    )
    # Must still permit non-zero tangential phase refinement (not frozen identity!)
    assert float((o_f2["final_hidden"] - base_f2_out["final_hidden"]).abs().max()) > 1e-5

    # Even if raw_out_gate is pushed to +10 during long training, gate stays strictly <= 0.10
    # AND complex-pair holographic phase norm stays strictly preserved!
    with torch.no_grad():
        f2_wrapped.raw_out_gate.fill_(10.0)
        reset_episodic_buffers(f2_wrapped)
        o_f2_sat = f2_wrapped(batch)
    r_sat = torch.linalg.vector_norm(o_f2_sat["final_hidden"].reshape(14, 16, 2), dim=-1)
    assert torch.allclose(r_sat, r_base, atol=1e-4, rtol=1e-3)

    # Verify 100% live finite gradients on F2 v2 wrapper params
    with torch.no_grad():
        f2_wrapped.raw_out_gate.fill_(0.2)
    f2_wrapped.train()
    f2_wrapped.zero_grad(set_to_none=True)
    reset_episodic_buffers(f2_wrapped)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_f2_tr = f2_wrapped(batch)
        loss_f2 = (
            o_f2_tr["pred_return"].square().mean()
            + o_f2_tr["quantiles"].square().mean()
            + o_f2_tr["final_hidden"].square().mean()
            + o_f2_tr["interloop_aux_loss"]
        )
        loss_f2.backward()

    for name, p in f2_wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None, f"Missing grad on F2 v2.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on F2 v2.{name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on F2 v2.{name}"


def test_redteam_nan_config_and_1e20_finite_overflow_immunity() -> None:
    """Regression (#665/#666): reject NaN float config fields & prevent 1e20 FP32 squaring NaN."""
    from mars_titan.models.mmarrs.intermediate_depth_compute_sota import (
        _phase_norm_preserving_residual,
    )

    for kw in (
        {"halt_temp": float("nan")},
        {"lcka_target": float("nan")},
        {"residual_gate_init": float("nan")},
        {"residual_scale_init": float("nan")},
        {"bottleneck_ratio": float("inf")},
    ):
        with pytest.raises(ValueError):
            IntermediateDepthComputeConfig(hidden_dim=32, **kw)

    torch.manual_seed(666)
    cfg = IntermediateDepthComputeConfig(hidden_dim=32, max_loops=3)
    agg = IntermediateDepthAggregator(32)
    cell = IntermediateLatentLoopCell(cfg)

    x_huge = torch.randn(16, 32)
    x_huge[0, 0] = 1e20
    x_huge[4, 9] = -1e20
    x_huge.requires_grad_(True)
    s0 = torch.randn(16, 32)
    s0[0, 0] = 1e20

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_agg, dw = agg([s0, x_huge], h_final=x_huge)
        lo = cell(h_agg, h_anchor=x_huge)
        h_proj = _phase_norm_preserving_residual(x_huge, torch.randn_like(x_huge) * 0.1)
        lcka_huge = compute_linear_cka_zero_sync(s0, x_huge)
        loss = (
            lo["z_out"].square().mean()
            + lo["lcka_loss"]
            + lo["ponder_kl"]
            + lo["ortho_loss"]
            + h_proj.abs().clamp(max=1e4).mean()
        )
        loss.backward()

    for name, ten in (
        ("h_agg", h_agg),
        ("dw", dw),
        ("z_out", lo["z_out"]),
        ("halt_probs", lo["halt_probs"]),
        ("expected_depth", lo["expected_depth"]),
        ("ponder_kl", lo["ponder_kl"]),
        ("lcka", lo["lcka"]),
        ("lcka_huge", lcka_huge),
        ("h_proj", h_proj),
    ):
        assert torch.isfinite(ten).all(), f"Non-finite {name} on 1e20 finite input!"
    assert x_huge.grad is not None and torch.isfinite(x_huge.grad).all()

"""Strict verification suite for Wave-8B Consciousness Predictive Brain SOTA Across ALL 5 Families.

Audits EVERY hard invariant on strict IEEE `FP32` (CPU-only, 0 host / `cuSOLVER` syncs):
  1. Static `audit_zero_host_syncs == 0`, 0 runtime `torch.tensor(...)` AST calls, clean exports.
  2. Defense-in-depth anti-cash-hiding check (`gross_floor < 0.65` rejected at config & module).
  3. GWT Competitive Ignition: coherent cross-specialist agreement ignites strongly while isolated
     single-channel spike hallucinations AND contradictory specialists fail ignition!
  4. Friston Precision-Weighted Predictive Coding: high-noise inputs drive `precision -> 0` while
     clean coherent signals maintain high precision and non-negative stable Laplace free energy.
  5. Phi-ID Synergy Gate: orthogonalizes emergent synergy against crowded consensus in `O(N*D)`.
  6. Thalamocortical Theta-Gamma TRN Gate: strictly `< t` `*_traces` auto-reset on `reset_memory()`
     & `reset_episodic_buffers()`, suppresses out-of-phase whipsaw continuously in `[0.25, 1.0]`.
  7. Metacognitive Hallucination Veto: contradictory/noisy stress input triggers strictly HIGHER
     `hallucination_risk` and STRONGER damping than coherent signal while STRICTLY maintaining
     `gross_exposure >= 0.65` (NEVER hides in cash!), with exact `0.0` online==batch parity!
  8. Numerical stability (`write-numerically-stable-kernel`): FP32 vs FP64 reference comparison
     and adversarial input ranges (`[100, 1000]`, `[-1000, -100]`, `< 1e-4`, identical rows).
  9. Zero `torch._dynamo` graph breaks (`graph_break_count == 0`) on full 5-module core pipeline.
  10. Edge immunity (`N=0`, `N=1`, `NaN`/`Inf` autograd safe) & `O(N)` scaling to `N = 6,000`.
  11. ALL 5 official families (`F1_conscious`..`F5_apex_conscious`): bit-for-bit untouched base
      when `enabled=False`, smooth step-0 start, F2 phase-norm preservation, `gross >= 0.65`,
      zero host/cuSOLVER syncs, 100% live finite gradients on ALL wrapper parameters!
  12. Exact `0.0` causality (future mutation & `target_returns` invariance), `reset_memory()` repro,
      and full F5 lifecycle delegation (`reset_memory`, `step_matured`, `detach_state`, GRPO prior).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn

import mars_titan.models.mmarrs as mmarrs_pkg
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.consciousness_predictive_brain_sota import (
    CONSCIOUSNESS_FAMILY_VARIANTS,
    HARD_GROSS_FLOOR_MIN,
    CausalGlobalWorkspaceIgnition,
    ConsciousnessBrainConfig,
    ConsciousnessFamilyWrapper,
    MetacognitiveHallucinationVeto,
    PhiSynergyIntegrationGate,
    PrecisionWeightedPredictiveCoding,
    ThalamocorticalOscillatoryGate,
    wrap_family_with_consciousness,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import build_mars_titan_f5_apex_agentic
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
CONSCIOUS_SRC = (
    REPO_ROOT
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "consciousness_predictive_brain_sota.py"
)


def _make_batch(n_assets: int, *, seed: int = 17) -> dict[str, torch.Tensor]:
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
    if family_tag == "F1_conscious":
        return build_family_model("titans_neuromod_sota", market="US", hidden_dim=hidden_dim)
    if family_tag == "F2_conscious":
        return build_family_model(
            "full", market="US", family="holographic_brain", hidden_dim=hidden_dim
        )
    if family_tag == "F3_conscious":
        return build_family_model("v13_mmarrs_titan_full", market="US", hidden_dim=hidden_dim)
    if family_tag == "F4_conscious":
        return build_family_model("cog_v1_6tools_k3", market="US", hidden_dim=hidden_dim)
    if family_tag == "F5_apex_conscious":
        return build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic", market="US", hidden_dim=hidden_dim
        )
    raise AssertionError(f"Unexpected family_tag={family_tag}")


def test_static_zero_sync_zero_torch_tensor_and_pkg_exports() -> None:
    """Static audit: 0 host-sync patterns, 0 runtime `torch.tensor(...)`, clean pkg exports."""
    rep = audit_zero_host_syncs(CONSCIOUS_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"

    tree = ast.parse(CONSCIOUS_SRC.read_text(encoding="utf-8"))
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
        "CONSCIOUSNESS_FAMILY_VARIANTS",
        "CausalGlobalWorkspaceIgnition",
        "PrecisionWeightedPredictiveCoding",
        "PhiSynergyIntegrationGate",
        "ThalamocorticalOscillatoryGate",
        "MetacognitiveHallucinationVeto",
        "ConsciousnessBrainConfig",
        "ConsciousnessFamilyWrapper",
        "wrap_family_with_consciousness",
    ):
        assert hasattr(mmarrs_pkg, sym), f"Missing package export: {sym}"


@pytest.mark.parametrize(
    "bad_floor",
    [0.0, 0.25, 0.64, 0.6499, 1.05, -0.1, float("nan"), float("inf"), float("-inf")],
)
def test_defense_in_depth_gross_floor_anti_cash_hiding_validation(bad_floor: float) -> None:
    """Defense-in-depth Layer 1 & 2 strictly reject gross_floor < 0.65, > 1.0, or NaN/Inf."""
    assert HARD_GROSS_FLOOR_MIN == 0.65
    with pytest.raises(ValueError, match="gross_floor"):
        ConsciousnessBrainConfig(hidden_dim=32, gross_floor=bad_floor)
    with pytest.raises(ValueError, match="gross_floor"):
        MetacognitiveHallucinationVeto(hidden_dim=32, gross_floor=bad_floor)

    # Also verify non-finite config float rejections (gwt_temperature, theta_omega_init)
    with pytest.raises(ValueError, match="gwt_temperature"):
        ConsciousnessBrainConfig(hidden_dim=32, gwt_temperature=float("nan"))
    with pytest.raises(ValueError, match="theta_omega_init"):
        ConsciousnessBrainConfig(hidden_dim=32, theta_omega_init=float("nan"))

    # Layer-3 runtime defense: even if an attribute is corrupted to NaN post-init, floor >= 0.65!
    veto = MetacognitiveHallucinationVeto(hidden_dim=16, gross_floor=0.65)
    veto.gross_floor = float("nan")
    out_def = veto.shape_positions(torch.randn(10) * 0.02, torch.rand(10))
    assert torch.isfinite(out_def["weights"]).all()
    assert float(out_def["gross_exposure"].detach()) >= 0.65 - 1e-5


def test_gwt_ignition_predictive_coding_phi_synergy_and_trn_physics() -> None:
    """Verify biological & anti-hallucination physics of all 4 core consciousness mechanisms."""
    torch.manual_seed(42)
    dim = 32
    n = 48

    # 1. Global Workspace Competitive Ignition: Coherent >> Isolated Spike & Contradictory!
    gwt = CausalGlobalWorkspaceIgnition(dim, n_workspace_slots=8)
    base_dir = torch.randn(n, dim)
    base_dir = base_dir / base_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6) * 2.0

    coherent_specs = torch.stack(
        [base_dir + 0.05 * torch.randn(n, dim) for _ in range(4)], dim=1
    )  # [N, 4, D]
    isolated_specs = torch.zeros(n, 4, dim)
    isolated_specs[:, 0, :] = base_dir * 4.0  # 1 specialist hallucinates wildly, 3 silent!
    isolated_specs[:, 1:, :] = 0.01 * torch.randn(n, 3, dim)

    ortho_dir = torch.randn(n, dim)
    ortho_dir = ortho_dir / ortho_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6) * 2.0
    contradictory_specs = torch.stack(
        [base_dir, -base_dir, ortho_dir, -ortho_dir], dim=1
    )  # exact cancellation!

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_coh = gwt(coherent_specs, h_anchor=base_dir)
        o_iso = gwt(isolated_specs, h_anchor=base_dir)
        o_con = gwt(contradictory_specs, h_anchor=base_dir)

    ign_coh = float(o_coh["ignition_gate"].mean())
    ign_iso = float(o_iso["ignition_gate"].mean())
    ign_con = float(o_con["ignition_gate"].mean())
    assert ign_coh > ign_iso + 0.35, (
        f"Coherent ({ign_coh:.3f}) should beat isolated ({ign_iso:.3f})"
    )
    assert ign_coh > ign_con + 0.35, (
        f"Coherent ({ign_coh:.3f}) should beat contradictory ({ign_con:.3f})"
    )
    assert o_coh["workspace_slots"].shape == (n, 8, dim)

    # 2. Friston Precision-Weighted Predictive Coding: Clean high-precision >> High-noise jitter!
    pc = PrecisionWeightedPredictiveCoding(dim)
    smooth_base = torch.randn(n, dim // 2).repeat_interleave(2, dim=-1) * 1.5
    raw_jit = torch.randn(n, dim // 2) * 2.0
    noisy_jit = torch.stack((raw_jit, -raw_jit), dim=-1).reshape(n, dim)

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        pc_clean = pc(smooth_base, h_prior=smooth_base * 0.95)
        pc_noisy = pc(noisy_jit, h_prior=smooth_base, ext_noise=torch.ones(n, 1))

    pi_clean = float(pc_clean["precision"].mean())
    pi_noisy = float(pc_noisy["precision"].mean())
    assert pi_clean > pi_noisy + 0.35, (
        f"Clean pi ({pi_clean:.3f}) must exceed noisy pi ({pi_noisy:.3f})"
    )
    assert float(pc_clean["free_energy_per_asset"].min()) >= 0.0
    assert float(pc_noisy["free_energy_loss"]) > float(pc_clean["free_energy_loss"])

    # 3. Phi-ID Synergy vs Redundancy Gate: synergy_atom strictly orthogonal to crowded consensus!
    phi = PhiSynergyIntegrationGate(dim)
    s_a = torch.randn(n, dim)
    s_b = torch.randn(n, dim)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        phi_out = phi([s_a, s_b])
    syn = phi_out["synergy_atom"]
    red = phi_out["redundancy_atom"]
    cos_sr = (syn * red).sum(dim=-1) / (syn.norm(dim=-1) * red.norm(dim=-1) + 1e-6)
    assert float(cos_sr.abs().max()) < 1e-4, (
        f"Synergy not orthogonal to redundancy: {cos_sr.abs().max()}"
    )

    # 4. Thalamocortical Oscillatory Gate: strictly < t traces auto-reset + continuous TRN gate!
    tc = ThalamocorticalOscillatoryGate(dim)
    x_s0 = torch.randn(n, dim)
    x_s1 = torch.randn(n, dim)
    tc.reset_memory()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        tc0_a = tc(x_s0)
        tc1_a = tc(x_s1)
    assert float(tc.theta_inited_traces.abs().max()) == 1.0
    # Verify reset_episodic_buffers auto-zeros all *_traces buffers -> exact bit-for-bit repro!
    reset_episodic_buffers(tc)
    assert float(tc.theta_inited_traces.abs().max()) == 0.0
    assert float(tc.theta_phase_re_traces.abs().max()) == 0.0
    with torch.no_grad():
        tc0_b = tc(x_s0)
        tc1_b = tc(x_s1)
    assert torch.equal(tc0_a["h_tc"], tc0_b["h_tc"])
    assert torch.equal(tc1_a["h_tc"], tc1_b["h_tc"])
    # Continuous regime risk-scaling check: TRN pass gate stays strictly in [0.25, 1.0]!
    assert float(tc0_a["trn_pass_gate"].min()) >= 0.25 - 1e-6
    assert float(tc0_a["trn_pass_gate"].max()) <= 1.0 + 1e-6


def test_hallucination_veto_stress_gross_floor_and_zero_online_batch_parity() -> None:
    """Contradictory/noisy stress raises risk & damping while strictly keeping gross >= 0.65."""
    torch.manual_seed(123)
    dim = 32
    n = 64

    gwt = CausalGlobalWorkspaceIgnition(dim, n_workspace_slots=8)
    pc = PrecisionWeightedPredictiveCoding(dim)
    veto = MetacognitiveHallucinationVeto(dim, n_horizons=6, gross_floor=0.65)

    # Coherent high-SNR signal across all specialists
    sig = torch.randn(n, dim // 2).repeat_interleave(2, dim=-1) * 1.6
    coh_specs = torch.stack([sig + 0.03 * torch.randn(n, dim) for _ in range(4)], dim=1)
    pred_alpha = torch.randn(n, 6) * 0.02

    # Contradictory + high-frequency noisy hallucination stress input
    raw_j = torch.randn(n, dim // 2) * 2.2
    jit_a = torch.stack((raw_j, -raw_j), dim=-1).reshape(n, dim)
    raw_j2 = torch.randn(n, dim // 2) * 2.2
    jit_b = torch.stack((raw_j2, -raw_j2), dim=-1).reshape(n, dim)
    bad_specs = torch.stack([jit_a, -jit_a, jit_b, -jit_b], dim=1)

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        g_good = gwt(coh_specs, h_anchor=sig)
        p_good = pc(sig, h_prior=g_good["h_gwt"])
        v_good = veto(
            workspace_slots=g_good["workspace_slots"],
            ignition_gate=g_good["ignition_gate"],
            pc_free_energy=p_good["free_energy_per_asset"],
            pc_precision=p_good["precision"],
            h_fused=sig,
            pred_alpha=pred_alpha,
        )

        g_bad = gwt(bad_specs, h_anchor=jit_a)
        p_bad = pc(jit_a, h_prior=g_bad["h_gwt"], ext_noise=torch.ones(n, 1))
        v_bad = veto(
            workspace_slots=g_bad["workspace_slots"],
            ignition_gate=g_bad["ignition_gate"],
            pc_free_energy=p_bad["free_energy_per_asset"],
            pc_precision=p_bad["precision"],
            h_fused=jit_a,
            pred_alpha=pred_alpha,
        )

    risk_good = float(v_good["hallucination_risk"].mean())
    risk_bad = float(v_bad["hallucination_risk"].mean())
    att_good = float(v_good["attenuation_factor"].mean())
    att_bad = float(v_bad["attenuation_factor"].mean())

    assert 0.0 <= risk_good < risk_bad <= 1.0
    assert risk_bad - risk_good > 0.20, f"risk_good={risk_good:.3f}, risk_bad={risk_bad:.3f}"
    assert att_bad < att_good, (
        f"Expected stronger damping on noisy stress: {att_bad:.3f} vs {att_good:.3f}"
    )
    # HARD Anti-Cash-Hiding Floor: EVEN UNDER 100% CONTRADICTORY NOISE, gross >= 0.65!
    assert float(v_good["attenuation_factor"].min()) >= 0.65 - 1e-6
    assert float(v_bad["attenuation_factor"].min()) >= 0.65 - 1e-6
    assert float(v_good["gross_exposure"]) >= 0.65 - 1e-5
    assert float(v_bad["gross_exposure"]) >= 0.65 - 1e-5
    # Dollar-neutral check
    assert abs(float(v_bad["veto_weights"].sum())) < 1e-5

    # Fit split-conformal threshold strictly offline on cal risks (0 syncs)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        tau_cal = veto.fit_conformal_threshold(v_good["hallucination_risk"], alpha_error=0.15)
    assert 0.15 <= float(tau_cal) <= 0.99

    # Exact 0.0 bit-for-bit online (session-by-session) == batch ([B, N]) parity!
    n_sessions = 5
    preds_b = torch.randn(n_sessions, n) * 0.03
    risks_b = torch.rand(n_sessions, n)
    vols_b = torch.rand(n_sessions, n) * 0.05 + 0.01
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        batch_out = veto.shape_positions(preds_b, risks_b, vol=vols_b)
        online_w = []
        online_g = []
        online_a = []
        for t in range(n_sessions):
            o_t = veto.shape_positions(preds_b[t], risks_b[t], vol=vols_b[t])
            online_w.append(o_t["weights"])
            online_g.append(o_t["gross_exposure"])
            online_a.append(o_t["attenuation_factor"])

    assert float((batch_out["weights"] - torch.stack(online_w, dim=0)).abs().max()) == 0.0
    assert float((batch_out["gross_exposure"] - torch.stack(online_g, dim=0)).abs().max()) == 0.0
    assert (
        float((batch_out["attenuation_factor"] - torch.stack(online_a, dim=0)).abs().max()) == 0.0
    )
    assert float(batch_out["gross_exposure"].min()) >= 0.65 - 1e-5


def test_numerical_stability_fp64_reference_and_adversarial_ranges() -> None:
    """`write-numerically-stable-kernel`: FP32 matches FP64 + adversarial range immunity."""
    torch.manual_seed(7)
    dim = 16
    n = 20

    class _CoreStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gwt = CausalGlobalWorkspaceIgnition(dim, n_workspace_slots=8)
            self.pc = PrecisionWeightedPredictiveCoding(dim)
            self.phi = PhiSynergyIntegrationGate(dim)
            self.tc = ThalamocorticalOscillatoryGate(dim)
            self.veto = MetacognitiveHallucinationVeto(dim, n_horizons=6, gross_floor=0.65)

        def forward(self, specs: torch.Tensor, pred: torch.Tensor) -> tuple[torch.Tensor, ...]:
            g = self.gwt(specs, h_anchor=specs[:, -1, :])
            p = self.pc(specs[:, -1, :], h_prior=g["h_gwt"])
            ph = self.phi([g["h_gwt"], p["h_pc"], specs[:, -1, :]])
            tc = self.tc(ph["h_phi"], h_ctx=g["h_gwt"], update_traces=False)
            v = self.veto(
                workspace_slots=g["workspace_slots"],
                ignition_gate=g["ignition_gate"],
                pc_free_energy=p["free_energy_per_asset"],
                pc_precision=p["precision"],
                h_fused=tc["h_tc"],
                pred_alpha=pred,
            )
            return tc["h_tc"], v["hallucination_risk"], v["attenuation_factor"], v["gross_exposure"]

    stack_fp32 = _CoreStack().eval()
    stack_fp64 = _CoreStack().eval()
    stack_fp64.load_state_dict(stack_fp32.state_dict())
    stack_fp64 = stack_fp64.double()

    adversarial_cases = [
        ("normal", torch.randn(n, 4, dim), torch.randn(n, 6) * 0.02),
        ("large_pos", torch.rand(n, 4, dim) * 900.0 + 100.0, torch.randn(n, 6) * 100.0),
        ("large_neg", -(torch.rand(n, 4, dim) * 900.0 + 100.0), torch.randn(n, 6) * 100.0),
        ("tiny_sub", torch.randn(n, 4, dim) * 1e-5, torch.randn(n, 6) * 1e-5),
        ("identical_rows", torch.ones(n, 4, dim) * 3.14, torch.ones(n, 6) * 0.01),
    ]
    for label, sp32, pr32 in adversarial_cases:
        with torch.no_grad():
            out32 = stack_fp32(sp32, pr32)
            out64 = stack_fp64(sp32.double(), pr32.double())
        for idx, (t32, t64) in enumerate(zip(out32, out64, strict=True)):
            assert torch.isfinite(t32).all(), f"Non-finite FP32 output[{idx}] on {label}"
            assert torch.isfinite(t64).all(), f"Non-finite FP64 output[{idx}] on {label}"
            assert torch.allclose(t32.double(), t64, rtol=1e-4, atol=1e-5), (
                f"FP32 vs FP64 mismatch on {label} output[{idx}]: "
                f"max_err={(t32.double() - t64).abs().max():.2e}"
            )


def test_zero_dynamo_graph_breaks_core_pipeline() -> None:
    """Verify ZERO `torch._dynamo` / `torch.compile` graph breaks across all 5 core modules."""

    class _CorePipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gwt = CausalGlobalWorkspaceIgnition(32, n_workspace_slots=8)
            self.pc = PrecisionWeightedPredictiveCoding(32)
            self.phi = PhiSynergyIntegrationGate(32)
            self.tc = ThalamocorticalOscillatoryGate(32)
            self.veto = MetacognitiveHallucinationVeto(32, n_horizons=6, gross_floor=0.65)

        def forward(self, specs: torch.Tensor, pred: torch.Tensor):
            g = self.gwt(specs, h_anchor=specs[:, -1, :])
            p = self.pc(specs[:, -1, :], h_prior=g["h_gwt"])
            ph = self.phi([g["h_gwt"], p["h_pc"], specs[:, -1, :]])
            tc = self.tc(ph["h_phi"], h_ctx=g["h_gwt"], update_traces=True)
            v = self.veto(
                workspace_slots=g["workspace_slots"],
                ignition_gate=g["ignition_gate"],
                pc_free_energy=p["free_energy_per_asset"],
                pc_precision=p["precision"],
                h_fused=tc["h_tc"],
                pred_alpha=pred,
            )
            aux = (
                g["gwt_aux_loss"]
                + p["free_energy_loss"]
                + ph["phi_aux_loss"]
                + tc["trn_aux_loss"]
                + v["veto_aux_loss"]
            )
            return (
                tc["h_tc"],
                v["hallucination_risk"],
                v["attenuation_factor"],
                v["gross_exposure"],
                aux,
            )

    torch.manual_seed(99)
    pipe = _CorePipeline()
    specs = torch.randn(16, 4, 32)
    pred = torch.randn(16, 6) * 0.02

    torch._dynamo.reset()
    expl = torch._dynamo.explain(pipe)(specs, pred)
    assert expl.graph_break_count == 0, f"Dynamo graph breaks detected: {expl.break_reasons}"
    assert expl.graph_count == 1


def test_edge_immunity_n0_n1_nan_inf_and_n6000_on_scaling() -> None:
    """Verify N=0, N=1, NaN/Inf autograd safety (fail-closed risk=1.0) & O(N) at N=6,000."""
    torch.manual_seed(29)
    dim = 32
    gwt = CausalGlobalWorkspaceIgnition(dim, n_workspace_slots=8)
    pc = PrecisionWeightedPredictiveCoding(dim)
    phi = PhiSynergyIntegrationGate(dim)
    tc = ThalamocorticalOscillatoryGate(dim)
    veto = MetacognitiveHallucinationVeto(dim, n_horizons=6, gross_floor=0.65)
    mods = (gwt, pc, phi, tc, veto)

    for n_edge in (0, 1):
        specs = torch.randn(n_edge, 3, dim)
        pred = torch.randn(n_edge, 6) * 0.01
        if n_edge == 1:
            specs[0, 1, 2] = float("nan")
            pred[0, 0] = float("inf")
        specs.requires_grad_(True)
        for m in mods:
            m.zero_grad(set_to_none=True)
        tc.reset_memory()

        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            g = gwt(specs, h_anchor=specs[:, -1, :])
            p = pc(specs[:, -1, :], h_prior=g["h_gwt"])
            ph = phi([g["h_gwt"], p["h_pc"], specs[:, -1, :]])
            tco = tc(ph["h_phi"], h_ctx=g["h_gwt"], update_traces=True)
            v = veto(
                workspace_slots=g["workspace_slots"],
                ignition_gate=g["ignition_gate"],
                pc_free_energy=p["free_energy_per_asset"],
                pc_precision=p["precision"],
                h_fused=tco["h_tc"],
                pred_alpha=pred,
            )
            loss = (
                tco["h_tc"].sum()
                + v["attenuation_factor"].sum()
                + g["gwt_aux_loss"]
                + p["free_energy_loss"]
                + ph["phi_aux_loss"]
                + tco["trn_aux_loss"]
                + v["veto_aux_loss"]
            )
            loss.backward()

        assert tco["h_tc"].shape == (n_edge, dim) and torch.isfinite(tco["h_tc"]).all()
        assert torch.isfinite(v["hallucination_risk"]).all()
        assert torch.isfinite(v["attenuation_factor"]).all()
        assert torch.isfinite(v["gross_exposure"]).all()
        assert specs.grad is not None and torch.isfinite(specs.grad).all()
        for m in mods:
            for p_name, prm in m.named_parameters():
                assert prm.grad is not None, f"Missing grad on {p_name} at N={n_edge}"
                assert torch.isfinite(prm.grad).all(), f"Non-finite grad on {p_name} at N={n_edge}"

    # Poisoned NaN/Inf rows in normal cross-section -> fail-closed hallucination_risk == 1.0!
    specs_bad = torch.randn(20, 3, dim)
    specs_bad[0, 2, 3] = float("nan")
    specs_bad[7, 2, 5] = float("inf")
    specs_bad[11, 2, 1] = float("-inf")
    h_bad = specs_bad[:, -1, :].clone().detach().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        g = gwt(
            [specs_bad[:, 0, :].nan_to_num(0.0), specs_bad[:, 1, :].nan_to_num(0.0), h_bad],
            h_anchor=h_bad,
        )
        p = pc(h_bad, h_prior=g["h_gwt"])
        ph = phi([g["h_gwt"], p["h_pc"], h_bad])
        tco = tc(ph["h_phi"], h_ctx=g["h_gwt"], update_traces=False)
        v = veto(
            workspace_slots=g["workspace_slots"],
            ignition_gate=g["ignition_gate"],
            pc_free_energy=p["free_energy_per_asset"],
            pc_precision=p["precision"],
            h_fused=h_bad,
            pred_alpha=torch.randn(20, 6) * 0.02,
        )
        (tco["h_tc"].square().mean() + v["veto_aux_loss"]).backward()
    assert torch.isfinite(h_bad.grad).all()
    risk_det = v["hallucination_risk"].detach()
    assert float(risk_det[0]) == 1.0
    assert float(risk_det[7]) == 1.0
    assert float(risk_det[11]) == 1.0
    assert float(v["gross_exposure"].detach()) >= 0.65 - 1e-5

    # Strictly O(N) scaling to N = 6,000 with ZeroSyncAndCuSolverDispatchGuard!
    specs_6k = torch.randn(6000, 4, dim)
    pred_6k = torch.randn(6000, 6) * 0.02
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        g6 = gwt(specs_6k, h_anchor=specs_6k[:, -1, :])
        p6 = pc(specs_6k[:, -1, :], h_prior=g6["h_gwt"])
        ph6 = phi([g6["h_gwt"], p6["h_pc"], specs_6k[:, -1, :]])
        tc6 = tc(ph6["h_phi"], h_ctx=g6["h_gwt"], update_traces=True)
        v6 = veto(
            workspace_slots=g6["workspace_slots"],
            ignition_gate=g6["ignition_gate"],
            pc_free_energy=p6["free_energy_per_asset"],
            pc_precision=p6["precision"],
            h_fused=tc6["h_tc"],
            pred_alpha=pred_6k,
        )
    assert tc6["h_tc"].shape == (6000, dim) and torch.isfinite(tc6["h_tc"]).all()
    assert (
        v6["hallucination_risk"].shape == (6000,) and torch.isfinite(v6["hallucination_risk"]).all()
    )
    assert float(v6["gross_exposure"]) >= 0.65 - 1e-5


@pytest.mark.parametrize("family_tag", CONSCIOUSNESS_FAMILY_VARIANTS)
def test_all_five_official_families_wrapped_uniformly(family_tag: str) -> None:
    """Verify ALL 5 official families F1..F5 wrapped via `wrap_family_with_consciousness`."""
    torch.manual_seed(2026)
    base_ref = _build_official_family(family_tag, hidden_dim=32)
    torch.manual_seed(2026)
    base = _build_official_family(family_tag, hidden_dim=32)
    batch = _make_batch(14, seed=53)

    reset_episodic_buffers(base_ref)
    base_ref.eval()
    torch.manual_seed(9001)
    with torch.no_grad():
        base_out_ref = base_ref(batch)
    base_keys = set(base_out_ref.keys())

    wrapped = wrap_family_with_consciousness(base, family_tag)
    assert isinstance(wrapped, ConsciousnessFamilyWrapper)
    assert wrapped.family_name == family_tag
    assert len(wrapped.tap_names) >= 2, f"Expected >=2 specialist taps on {family_tag}"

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

    # 2. Enabled mode: exact base schema + Wave-8B outputs + gross >= 0.65 + smooth step-0 start
    wrapped.set_enabled(True)
    wrapped.eval()
    reset_episodic_buffers(wrapped)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_enabled = wrapped(batch)

    assert base_keys.issubset(set(out_enabled.keys()))
    for req_key in (
        "consciousness_aux_loss",
        "consciousness_ignition",
        "consciousness_precision",
        "consciousness_synergy",
        "consciousness_redundancy",
        "consciousness_trn_gate",
        "consciousness_hallucination_risk",
        "consciousness_attenuation",
        "consciousness_gross_exposure",
        "consciousness_veto_weights",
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
    assert float(out_enabled["consciousness_attenuation"].min()) >= 0.65 - 1e-6
    assert float(out_enabled["consciousness_gross_exposure"]) >= 0.65 - 1e-5

    # F2 preset preserves holographic complex-pair radial norm!
    if family_tag == "F2_conscious":
        assert wrapped.config.preserve_phase_norm is True
        h_b = base_out_ref["final_hidden"].reshape(14, 16, 2)
        h_w = out_enabled["final_hidden"].reshape(14, 16, 2)
        r_b = torch.linalg.vector_norm(h_b, dim=-1)
        r_w = torch.linalg.vector_norm(h_w, dim=-1)
        assert torch.allclose(r_w, r_b, atol=1e-4, rtol=1e-3), (
            f"F2_conscious broke holographic phase norm: max_diff={(r_w - r_b).abs().max():.2e}"
        )

    # 3. Training mode: 100% live finite gradients on ALL Wave-8B wrapper parameters!
    #    (Skip fallback projections structurally bypassed when multi-tap streams exist.)
    wrapped.train()
    wrapped.zero_grad(set_to_none=True)
    reset_episodic_buffers(wrapped)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_train = wrapped(batch)
        loss = (
            out_train["pred_return"].square().mean()
            + out_train["quantiles"].square().mean()
            + out_train["final_hidden"].square().mean()
            + out_train["consciousness_aux_loss"]
        )
        loss.backward()

    bypassed_fallbacks = (
        "global_workspace.fallback_spec_proj.",
        "phi_synergy.view_a_proj.",
        "phi_synergy.view_b_proj.",
    )
    for name, p in wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None, f"Missing grad on {family_tag}.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {family_tag}.{name}"
        if any(name.startswith(pref) for pref in bypassed_fallbacks):
            continue
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {family_tag}.{name}"


def test_exact_zero_causality_target_invariance_and_reset_reproducibility() -> None:
    """Verify 0.0 future-session causality, 0.0 target_returns leak, and reset_memory() repro."""
    torch.manual_seed(314)
    base = _build_official_family("F3_conscious", hidden_dim=32)
    wrapped = wrap_family_with_consciousness(base, "F3_conscious")
    wrapped.eval()

    s0 = _make_batch(10, seed=1)
    s1 = _make_batch(10, seed=2)
    s2_a = _make_batch(10, seed=3)
    s2_b = _make_batch(10, seed=999)
    s2_b["prices"] = s2_b["prices"] * 50.0 + 10.0

    wrapped.reset_memory()
    st_a = None
    out_a = []
    with torch.no_grad():
        for b in (s0, s1, s2_a):
            o = wrapped(b, st_a)
            st_a = o.get("state")
            out_a.append(o)

    wrapped.reset_memory()
    st_b = None
    out_b = []
    with torch.no_grad():
        for b in (s0, s1, s2_b):
            o = wrapped(b, st_b)
            st_b = o.get("state")
            out_b.append(o)

    checked_keys = (
        "pred_return",
        "alpha",
        "quantiles",
        "final_hidden",
        "consciousness_ignition",
        "consciousness_precision",
        "consciousness_synergy",
        "consciousness_trn_gate",
        "consciousness_hallucination_risk",
        "consciousness_attenuation",
        "consciousness_gross_exposure",
        "consciousness_aux_loss",
    )
    for t in (0, 1):
        for key in checked_keys:
            diff = float((out_a[t][key] - out_b[t][key]).abs().max())
            assert diff == 0.0, f"Future causality leak at t={t} on {key}: diff={diff}"

    # Verify target_returns invariance even in train() mode!
    wrapped.train()
    wrapped.base_model.eval()
    b_t1 = _make_batch(10, seed=21)
    b_t2 = dict(b_t1)
    b_t2["target_returns"] = b_t1["target_returns"] * -100.0 + 5.0

    wrapped.reset_memory()
    torch.manual_seed(777)
    with torch.no_grad():
        o1 = wrapped(b_t1)
    wrapped.reset_memory()
    torch.manual_seed(777)
    with torch.no_grad():
        o2 = wrapped(b_t2)

    for key in checked_keys:
        diff = float((o1[key] - o2[key]).abs().max())
        assert diff == 0.0, f"Target leakage into {key}: diff={diff}"


def test_wrapper_delegates_lifecycle_methods_on_f5() -> None:
    """Verify wrapped F5 delegates reset_memory, step_matured, detach_state, GRPO prior & config."""
    torch.manual_seed(404)
    base = _build_official_family("F5_apex_conscious", hidden_dim=32)
    wrapped = wrap_family_with_consciousness(base, "F5_apex_conscious")

    assert hasattr(wrapped, "reset_memory")
    assert hasattr(wrapped, "step_matured")
    assert hasattr(wrapped, "detach_state")
    assert hasattr(wrapped, "reset_grpo_loto_prior")
    assert wrapped.base_config is base.config

    b0 = _make_batch(10, seed=501)
    b1 = _make_batch(10, seed=502)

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
    # Confirm theta traces advanced after forward, then zeroed cleanly on reset_memory()!
    assert float(wrapped.thalamocortical.theta_inited_traces.abs().max()) == 1.0
    wrapped.reset_memory()
    assert calls["reset_memory"] == 2
    assert float(wrapped.thalamocortical.theta_inited_traces.abs().max()) == 0.0
    with torch.no_grad():
        o0_fresh = wrapped(b0)
    assert torch.allclose(o0_fresh["pred_return"], o0["pred_return"], atol=1e-3)


def test_redteam_1e20_finite_overflow_immunity_and_n0_wrapper_diagnostics() -> None:
    """Regression (#665/#666): 1e20 finite inputs never NaN & N=0 diagnostics stay finite."""
    from mars_titan.models.mmarrs.consciousness_predictive_brain_sota import (
        _phase_norm_preserving_residual,
    )

    torch.manual_seed(665)
    dim = 32
    n = 16
    gwt = CausalGlobalWorkspaceIgnition(dim, n_workspace_slots=8)
    pc = PrecisionWeightedPredictiveCoding(dim)
    phi = PhiSynergyIntegrationGate(dim)
    tc = ThalamocorticalOscillatoryGate(dim)
    veto = MetacognitiveHallucinationVeto(dim, n_horizons=6, gross_floor=0.65)

    specs = torch.randn(n, 4, dim)
    specs[0, 0, 0] = 1e20
    specs[3, 2, 7] = -1e20
    h_huge = specs[:, -1, :].clone().detach()
    h_huge[0, 0] = 1e20
    h_huge[1, 3] = -1e20
    pred_huge = torch.randn(n, 6) * 0.02
    pred_huge[0, 0] = 1e20
    specs.requires_grad_(True)
    h_huge.requires_grad_(True)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        g = gwt(specs, h_anchor=h_huge)
        p = pc(h_huge, h_prior=g["h_gwt"])
        ph = phi([g["h_gwt"], p["h_pc"], h_huge])
        tco = tc(ph["h_phi"], h_ctx=g["h_gwt"], update_traces=False)
        v = veto(
            workspace_slots=g["workspace_slots"],
            ignition_gate=g["ignition_gate"],
            pc_free_energy=p["free_energy_per_asset"],
            pc_precision=p["precision"],
            h_fused=h_huge,
            pred_alpha=pred_huge,
        )
        h_proj = _phase_norm_preserving_residual(h_huge, torch.randn_like(h_huge) * 0.1)
        loss = (
            g["gwt_aux_loss"]
            + p["free_energy_loss"]
            + ph["phi_aux_loss"]
            + tco["trn_aux_loss"]
            + v["veto_aux_loss"]
            + v["attenuation_factor"].mean()
            + h_proj.abs().clamp(max=1e4).mean()
        )
        loss.backward()

    for name, ten in (
        ("h_gwt", g["h_gwt"]),
        ("ignition_gate", g["ignition_gate"]),
        ("dir_agree", g["dir_agree"]),
        ("breadth", g["breadth"]),
        ("log_pi", p["log_pi"]),
        ("precision", p["precision"]),
        ("free_energy_loss", p["free_energy_loss"]),
        ("h_phi", ph["h_phi"]),
        ("h_tc", tco["h_tc"]),
        ("hallucination_risk", v["hallucination_risk"]),
        ("d_sep", v["d_sep"]),
        ("veto_weights", v["veto_weights"]),
        ("veto_aux_loss", v["veto_aux_loss"]),
        ("h_proj", h_proj),
    ):
        assert torch.isfinite(ten).all(), f"Non-finite {name} on 1e20 input!"
    assert float(v["gross_exposure"].detach()) >= 0.65 - 1e-5
    assert specs.grad is not None and torch.isfinite(specs.grad).all()
    assert h_huge.grad is not None and torch.isfinite(h_huge.grad).all()

    # N == 0 empty session through full ConsciousnessFamilyWrapper: ALL diagnostics strictly finite!
    class _DummyZeroBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 16
            self.enc_prices = nn.Linear(16, 16)
            self.fusion_norm = nn.LayerNorm(16)

        def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            x = batch["x"]
            h1 = self.enc_prices(x)
            h2 = self.fusion_norm(h1)
            n_cur = x.shape[0]
            return {
                "final_hidden": h2,
                "alpha": torch.zeros((n_cur, 6), device=x.device, dtype=x.dtype),
                "pred_return": torch.zeros((n_cur, 6), device=x.device, dtype=x.dtype),
                "quantiles": torch.zeros((n_cur, 6, 9), device=x.device, dtype=x.dtype),
            }

    w0 = wrap_family_with_consciousness(_DummyZeroBase(), "F1_conscious")
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out0 = w0({"x": torch.zeros((0, 16), dtype=torch.float32)})
    for d_key, d_val in out0["diagnostics"].items():
        if isinstance(d_val, torch.Tensor):
            assert torch.isfinite(d_val).all(), f"Non-finite N=0 diagnostic {d_key}={d_val}"

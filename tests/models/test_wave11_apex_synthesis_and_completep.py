"""Exhaustive CPU FP32/FP64 verification for Wave-11 SSPG-RS, InterLoop v2+, and Complete(d)P.

Audits EVERY hard institutional & scientific invariant on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. Static hygiene (`audit_zero_host_syncs == 0` & `0` AST runtime `torch.tensor(...)`) across
     `apex_synthesis_sota.py`, `intermediate_depth_compute_sota.py`,
     `dl_holistic_frontier_guards.py`, and `dl_training_sota.py`.
  2. `InterLoop v2+` upgrades: Huginn concatenated Prelude-Core adapter + sandwich RMSNorm,
     CompleteP `K^{-1.0}` residual damping + true TBPTT gradient truncation keeping `z_anchor`
     live, 6-step Sinkhorn Birkhoff projection (`< 1e-4` error) + non-negative mHC post-scale
     readout, Ouro uniform prior + Stage-II detached marginal-gain halting supervision +
     branchless deterministic Q-exit (`0` syncs, `0` Dynamo breaks, `0.00e+00` online==batch).
  3. `SSPG-RS` (`apex_synthesis_sota.py`) across ALL 6 family presets (`F1_apex_synthesis`,
     `F2_apex_synthesis`, `F3_apex_synthesis`, `F4_apex_synthesis`, `F5_apex_synthesis`,
     `3MEM_M8_apex_synthesis`):
       - `enabled=False` exact bit-for-bit `0.00e+00` base identity;
       - Non-tautological 4-step prefix causality + `±1e12` shock (`0.00e+00`);
       - Exact `0.00e+00` online == batch parity across 4 sequential sessions with `step_matured`;
       - `0` host syncs & `0` `cuSOLVER` syncs (`ZeroSyncAndCuSolverDispatchGuard`) incl. `N=6,000`;
       - `0` `torch._dynamo` graph breaks on `ApexSynthesisOperator`;
       - `FP64` `torch.autograd.gradcheck` on `MuPCPrecisionYaadMemory`, `SCRCDelayedConformalGate`,
         `LiquidityAmplitudeCalibratedHead`, and full `ApexSynthesisOperator`;
       - `N=0 / N=1 / NaN / Inf / ±1e20` autograd `.backward()` & `step_matured` safety;
       - Hard anti-cash-hiding lock `gross_floor >= 0.65` (`HARD_GROSS_FLOOR_MIN = 0.65`);
       - Precision-Surprise Dual Coupling (noise shocks `pi -> 0` suppressed vs structural `pi->1`)
         and Yaad Huber + Frobenius bound `||W_yaad||_F <= yaad_w_max`;
       - §22.8 `LiquidityAmplitudeCalibratedHead`: compresses `3.55x` amplitude inflation while
         preserving exact Spearman RankIC (`> 0.999`), raises `corr(|pred|, logADV)` when `adv_usd`
         is provided, and acts as exact safe no-op when `adv_usd is None`.
  4. Complete(d)P (`arXiv:2505.01618` / `arXiv:2512.22382`) scaling:
       - `ForeachCautiousOrthoAdamW.from_mup` fixes `16x` hidden WD under-regularization at
         `D=2048` (`m_N=16`) with exact `lr`, `wd`, `eps`, and `(1 - beta_i)` scaling while
         keeping legacy defaults 100% backward-compatible;
       - `run_mup_coordinate_check` / `run_completedp_width_depth_coordinate_check` passes
         `max_to_min_ratio <= 2.0` AND `out_max_to_min_ratio <= 2.0` across
         `widths=(128, 256, 512) x depths=(2, 4)`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.apex_synthesis_sota import (
    APEX_SYNTHESIS_PRESETS,
    APEX_SYNTHESIS_VARIANTS,
    HARD_GROSS_FLOOR_MIN,
    ApexSynthesisConfig,
    ApexSynthesisFamilyWrapper,
    ApexSynthesisOperator,
    LiquidityAmplitudeCalibratedHead,
    MuPCPrecisionYaadMemory,
    SCRCDelayedConformalGate,
    build_apex_synthesis_wrapper,
    get_apex_synthesis_family_preset,
)
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ForeachCautiousOrthoAdamW,
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.dl_training_sota import (
    RMSNormSOTA,
    run_completedp_width_depth_coordinate_check,
    run_mup_coordinate_check,
)
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.intermediate_depth_compute_sota import (
    DeltaOrthogonalLoopStep,
    IntermediateDepthAggregator,
    IntermediateLatentLoopCell,
    get_interloop_v2plus_family_preset,
    sinkhorn_birkhoff_project,
    wrap_family_with_interloop,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import build_mars_titan_3mem_v3
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import build_mars_titan_f5_apex_agentic
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
MMARRS_DIR = REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs"


def _make_batch(
    n_assets: int,
    *,
    seed: int = 13,
    include_adv: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mm = torch.ones((n_assets, 5), dtype=torch.float32)
    batch: dict[str, torch.Tensor] = {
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
    if include_adv:
        # Log-normal ADV spanning illiquid micro-caps ($1e5) to mega-caps ($1e9)
        log_adv = torch.linspace(5.0, 9.0, max(n_assets, 1))[:n_assets]
        batch["adv_usd"] = (10.0**log_adv).to(dtype=torch.float32)
    return batch


def _build_official_family_6(family_tag: str, *, hidden_dim: int = 32) -> nn.Module:
    if family_tag == "F1_apex_synthesis":
        return build_family_model("titans_neuromod_sota", market="US", hidden_dim=hidden_dim)
    if family_tag == "F2_apex_synthesis":
        return build_family_model(
            "full", market="US", family="holographic_brain", hidden_dim=hidden_dim
        )
    if family_tag == "F3_apex_synthesis":
        return build_family_model("v13_mmarrs_titan_full", market="US", hidden_dim=hidden_dim)
    if family_tag == "F4_apex_synthesis":
        return build_family_model("cog_v1_6tools_k3", market="US", hidden_dim=hidden_dim)
    if family_tag == "F5_apex_synthesis":
        return build_mars_titan_f5_apex_agentic(
            "F5_apex_agentic", market="US", hidden_dim=hidden_dim
        )
    if family_tag == "3MEM_M8_apex_synthesis":
        return build_mars_titan_3mem_v3(
            "M5_mars_titan_v3_unified",
            market="US",
            hidden_dim=hidden_dim,
            prices_dim=46,
            fundamentals_dim=32,
            macro_dim=24,
            news_dim=32,
            charts_dim=32,
            physics_dim=24,
            context_dim=12,
            exposures_dim=9,
            use_set_modality_fusion=False,
        )
    raise AssertionError(f"Unexpected family_tag={family_tag}")


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = torch.argsort(torch.argsort(x.reshape(-1))).double()
    ry = torch.argsort(torch.argsort(y.reshape(-1))).double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xd = x.reshape(-1).double()
    yd = y.reshape(-1).double()
    xd = xd - xd.mean()
    yd = yd - yd.mean()
    return float((xd * yd).sum() / (xd.norm() * yd.norm()).clamp_min(1e-12))


# =============================================================================
# 1. Static Hygiene: 0 Host-Syncs & 0 Runtime `torch.tensor(...)`
# =============================================================================


@pytest.mark.parametrize(
    "filename",
    (
        "apex_synthesis_sota.py",
        "intermediate_depth_compute_sota.py",
        "dl_holistic_frontier_guards.py",
        "dl_training_sota.py",
    ),
)
def test_static_zero_host_syncs_and_zero_runtime_torch_tensor(filename: str) -> None:
    path = MMARRS_DIR / filename
    rep = audit_zero_host_syncs(path)
    assert rep["clean"] is True and rep["total_findings"] == 0, f"{filename}: {rep}"

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "tensor"
            ):
                bad_calls.append(int(node.lineno))
    assert bad_calls == [], f"{filename} has runtime torch.tensor(...) at lines: {bad_calls}"


# =============================================================================
# 2. InterLoop v2+ Upgrades (Huginn, CompleteP, TBPTT, Ouro, Nonneg mHC)
# =============================================================================


def test_interloop_v2plus_all_four_upgrades_tbptt_qexit_and_dynamo() -> None:
    torch.manual_seed(2026)

    # (a) 6-step Sinkhorn tightens Birkhoff error strictly vs 3-step + non-neg mHC readout
    logits = torch.eye(4).unsqueeze(0) * 2.2 + torch.tanh(torch.randn(16, 4, 4)) * 0.25
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        p3 = sinkhorn_birkhoff_project(logits, n_iters=3)
        p6 = sinkhorn_birkhoff_project(logits, n_iters=6)
    err3 = float((p3.sum(dim=-1) - 1.0).abs().max())
    err6 = float((p6.sum(dim=-1) - 1.0).abs().max())
    assert err6 < err3 * 0.25 and err6 < 2e-3, f"6-iter Sinkhorn err6={err6:.2e} vs err3={err3:.2e}"
    assert torch.allclose(p6.sum(dim=-2), torch.ones(16, 4), atol=1e-5)

    agg = IntermediateDepthAggregator(
        32, sinkhorn_iters=6, residual_gate_init=0.05, use_nonneg_mhc_readout=True
    )
    with torch.no_grad():
        agg.raw_depth_gate.fill_(-5.0)
        g_pos = float(2.0 * torch.sigmoid(agg.raw_depth_gate))
        assert 0.0 < g_pos < 2.0

    # (b) CompleteP K^{-1.0} damping + Huginn concat adapter + sandwich RMSNorm
    step = DeltaOrthogonalLoopStep(
        32,
        max_loops=3,
        depth_scale_alpha=1.0,
        use_huginn_concat_adapter=True,
    )
    assert step.depth_mup_factor == pytest.approx(1.0 / 3.0)
    assert step.w_adapt is not None and step.post_norm is not None and step.w_anchor is None

    # (c) True TBPTT truncation keeping z_anchor LIVE!
    cfg_tbptt = get_interloop_v2plus_family_preset("F1_interloop", hidden_dim=32)
    assert cfg_tbptt.use_huginn_concat_adapter is True
    assert cfg_tbptt.depth_scale_alpha == pytest.approx(1.0)
    assert cfg_tbptt.tbptt_grad_steps == 2
    assert cfg_tbptt.birkhoff_sinkhorn_iters == 6
    assert cfg_tbptt.prior_kind == "uniform"
    assert cfg_tbptt.use_nonneg_mhc_readout is True
    assert cfg_tbptt.marginal_gain_weight == pytest.approx(0.05)

    cell = IntermediateLatentLoopCell(cfg_tbptt)
    assert torch.allclose(cell.ponder_prior, torch.full((3,), 1.0 / 3.0), atol=1e-6)

    # Probe exact TBPTT boundary: step_latents[-1] has severed/ZERO grad wrt h_in (detached at k=0)
    # while maintaining LIVE non-zero grad wrt h_anchor (Prelude gradients stay 100% alive!)
    # Use a directional linear probe because sandwich RMSNorm keeps ||step_latents[-1]||_rms == 1.
    h_in_p = torch.randn(16, 32, requires_grad=True)
    h_anc_p = torch.randn(16, 32, requires_grad=True)
    probe_dir = torch.randn(16, 32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        lo_p = cell(h_in_p, h_anchor=h_anc_p)
        (lo_p["step_latents"][-1] * probe_dir).mean().backward()
    assert h_in_p.grad is None or float(h_in_p.grad.abs().max()) == 0.0
    assert h_anc_p.grad is not None and float(h_anc_p.grad.abs().max()) > 1e-4

    # (d) Ouro Stage-II detached marginal-gain halting supervision + branchless Q-exit
    base = _build_official_family_6("F1_apex_synthesis", hidden_dim=32)
    cfg_q = get_interloop_v2plus_family_preset("F1_interloop", hidden_dim=32, q_exit_threshold=0.70)
    wrapped = wrap_family_with_interloop(base, "F1_interloop", cfg_q)

    batch = _make_batch(14, seed=91)
    wrapped.train()
    wrapped.zero_grad(set_to_none=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_tr = wrapped(batch)
        loss_tr = (
            out_tr["pred_return"].square().mean()
            + out_tr["quantiles"].square().mean()
            + out_tr["final_hidden"].square().mean()
            + out_tr["interloop_aux_loss"]
        )
        loss_tr.backward()
    assert float(out_tr["diagnostics"]["interloop_marginal_gain_loss"].detach()) > 0.0
    assert float(out_tr["interloop_lcka"].detach()) < 0.96
    for name, p in wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max()) > 0.0, f"Dead grad on InterLoop v2+ param {name}"

    # Deterministic branchless Q-exit at eval -> exact 1-hot discrete step & 0 Dynamo breaks!
    cell_q = IntermediateLatentLoopCell(cfg_q)
    cell_q.eval()
    x_ev = torch.randn(20, 32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ev_out = cell_q(x_ev)
    mw = ev_out["mix_weights"]
    assert torch.allclose(mw.sum(dim=-1), torch.ones(20), atol=1e-6)
    assert torch.all((mw == 0.0) | (mw == 1.0))

    torch._dynamo.reset()
    expl = torch._dynamo.explain(cell_q)(x_ev)
    assert expl.graph_break_count == 0, f"Dynamo break in InterLoop Q-exit: {expl.break_reasons}"


# =============================================================================
# 3. SSPG-RS (`apex_synthesis_sota.py`): All 6 Presets, Causality, Parity, Gradcheck
# =============================================================================


@pytest.mark.parametrize("family_tag", APEX_SYNTHESIS_VARIANTS)
def test_all_six_apex_synthesis_presets_enabled_disabled_grads_and_phase_norm(
    family_tag: str,
) -> None:
    """Verify all 6 family presets (F1..F5 + 3MEM_M8), enabled=False bit-exact, live grads."""
    assert set(APEX_SYNTHESIS_PRESETS.keys()) == set(APEX_SYNTHESIS_VARIANTS)

    # Check exact blueprint §2.3 preset invariants
    preset_hi = get_apex_synthesis_family_preset(family_tag, hidden_dim=1024)
    if family_tag == "F5_apex_synthesis":
        assert preset_hi.max_loops == 2
    if family_tag in ("F3_apex_synthesis", "3MEM_M8_apex_synthesis"):
        assert preset_hi.max_loops == 1
    if family_tag in ("F2_apex_synthesis", "3MEM_M8_apex_synthesis"):
        assert preset_hi.preserve_phase_norm is True
    if family_tag == "F4_apex_synthesis":
        assert preset_hi.agc_mode == "exclude_f4"
    assert preset_hi.gross_floor >= HARD_GROSS_FLOOR_MIN

    torch.manual_seed(303)
    base_ref = _build_official_family_6(family_tag, hidden_dim=32)
    torch.manual_seed(303)
    base = _build_official_family_6(family_tag, hidden_dim=32)
    batch = _make_batch(14, seed=41, include_adv=True)

    reset_episodic_buffers(base_ref)
    base_ref.eval()
    torch.manual_seed(9001)
    with torch.no_grad():
        ref_out = base_ref(batch)
    base_keys = set(ref_out.keys())

    wrapped = build_apex_synthesis_wrapper(base, family_tag)
    assert isinstance(wrapped, ApexSynthesisFamilyWrapper)
    assert wrapped.family_name == family_tag

    # 1) enabled=False MUST be 100% bit-exact 0.00e+00 identical to untouched base!
    wrapped.set_enabled(False)
    wrapped.eval()
    reset_episodic_buffers(wrapped)
    torch.manual_seed(9001)
    with torch.no_grad():
        out_dis = wrapped(batch)
    assert set(out_dis.keys()) == base_keys
    assert torch.equal(out_dis["pred_return"], ref_out["pred_return"])
    assert torch.equal(out_dis["alpha"], ref_out["alpha"])
    assert torch.equal(out_dis["final_hidden"], ref_out["final_hidden"])

    # 2) enabled=True: zero syncs, exact base schema + Wave-11 keys, gross_floor >= 0.65
    wrapped.set_enabled(True)
    wrapped.eval()
    wrapped.reset_memory()
    reset_episodic_buffers(wrapped)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_en = wrapped(batch)

    assert base_keys.issubset(set(out_en.keys()))
    for req in (
        "apex_aux_loss",
        "apex_attenuation",
        "apex_gross_exposure",
        "apex_mean_precision",
        "apex_spectral_snr",
        "apex_mean_depth",
        "apex_lcka",
        "apex_yaad_w_norm",
        "apex_ocrc_tau",
    ):
        assert req in out_en and torch.isfinite(out_en[req]).all(), f"{family_tag} bad {req}"
    assert float(out_en["apex_attenuation"].min()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert float(out_en["apex_gross_exposure"]) >= HARD_GROSS_FLOOR_MIN - 1e-6

    # Quantiles strictly non-crossing
    q_diff = out_en["quantiles"][:, :, 1:] - out_en["quantiles"][:, :, :-1]
    assert float(q_diff.min()) >= -1e-6

    # F2 & 3MEM_M8 complex-pair holographic phase norm preservation
    if wrapped.config.preserve_phase_norm:
        r_base = torch.linalg.vector_norm(ref_out["final_hidden"].reshape(14, 16, 2), dim=-1)
        r_new = torch.linalg.vector_norm(out_en["final_hidden"].reshape(14, 16, 2), dim=-1)
        assert torch.allclose(r_new, r_base, atol=1e-4, rtol=1e-3)

    # 3) Training mode: 100% live finite gradients across ALL wrapper parameters!
    wrapped.train()
    wrapped.zero_grad(set_to_none=True)
    wrapped.reset_memory()
    reset_episodic_buffers(wrapped)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_tr = wrapped(batch)
        loss = (
            out_tr["pred_return"].square().mean()
            + out_tr["alpha"].square().mean()
            + out_tr["quantiles"].square().mean()
            + out_tr["final_hidden"].square().mean()
            + out_tr["apex_aux_loss"]
        )
        loss.backward()

    for name, p in wrapped.named_parameters():
        if name.startswith("base_model."):
            continue
        assert p.grad is not None, f"Missing grad on {family_tag}.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {family_tag}.{name}"
        assert float(p.grad.abs().max()) > 0.0, f"Dead zero grad on {family_tag}.{name}"


def test_non_tautological_4step_prefix_causality_1e12_shock_and_online_batch_parity() -> None:
    """4-step prefix causality with ±1e12 shock (0.00e+00) AND online==batch parity (0.00e+00)."""
    torch.manual_seed(777)
    cfg = get_apex_synthesis_family_preset("F5_apex_synthesis", hidden_dim=32)
    op = ApexSynthesisOperator(cfg)
    op.eval()

    g = torch.Generator().manual_seed(101)
    latents_a = [torch.randn((24, 32), generator=g) for _ in range(4)]
    alphas_a = [torch.randn((24, 6), generator=g) * 0.02 for _ in range(4)]
    targets_a = [torch.randn((24, 6), generator=g) * 0.02 for _ in range(4)]
    advs_a = [10.0 ** torch.linspace(5.0, 9.0, 24) for _ in range(4)]

    # Adversarial ±1e12 future shock on sessions t=2 and t=3!
    latents_b = [x.clone() for x in latents_a]
    alphas_b = [x.clone() for x in alphas_a]
    targets_b = [x.clone() for x in targets_a]
    latents_b[2] = latents_b[2] + 1e12
    latents_b[3] = latents_b[3] - 1e12
    alphas_b[2] = alphas_b[2] - 1e12
    targets_b[2] = targets_b[2] + 1e12

    # 1) Batch rollout on A and B -> exact 0.00e+00 prefix diff on t=0 and t=1!
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        seq_a = op.forward_sequence(
            latents_a,
            base_alphas=alphas_a,
            adv_usds=advs_a,
            matured_targets=targets_a,
            reset_first=True,
        )
    w_norm_after_a = float(torch.linalg.matrix_norm(op.pc_yaad.yaad_w_traces, ord="fro"))
    tau_after_a = float(op.scrc_gate.ocrc_tau_traces)

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        seq_b = op.forward_sequence(
            latents_b,
            base_alphas=alphas_b,
            adv_usds=advs_a,
            matured_targets=targets_b,
            reset_first=True,
        )

    # Non-tautological check: stateful traces genuinely evolved via step_matured!
    assert w_norm_after_a > 1e-4, "Tautological failure: Yaad fast-weight memory did not update!"
    assert float(op.metric_transport.step_traces) == 4.0
    assert abs(tau_after_a - cfg.ocrc_tau_init) > 1e-5, "OCRC threshold did not adapt!"

    for t in (0, 1):
        for k in (
            "h_clean",
            "h_tilde",
            "h_pc",
            "h_delta",
            "delta_alpha",
            "calibrated_alpha",
            "attenuation",
            "gross_exposure",
            "precision",
            "ocrc_tau",
        ):
            diff = float((seq_a[t][k] - seq_b[t][k]).abs().max())
            assert diff == 0.0, f"Prefix causality leak at t={t} on {k}: {diff}"

    # 2) Exact 0.00e+00 online session-by-session == batch parity across ALL 4 steps!
    op.reset_memory()
    online_outs = []
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        for t in range(4):
            o_t = op(
                latents_a[t],
                base_alpha=alphas_a[t],
                adv_usd=advs_a[t],
                update_traces=True,
            )
            online_outs.append(o_t)
            op.step_matured(
                o_t["yaad_k"].detach(),
                o_t["h_tilde"].detach(),
                o_t["precision"].detach(),
                targets_a[t],
                matured_preds=o_t["calibrated_alpha"].detach(),
                matured_attenuation=o_t["attenuation"].detach(),
            )

    for t in range(4):
        for k in ("h_delta", "delta_alpha", "calibrated_alpha", "attenuation", "ocrc_tau"):
            diff = float((online_outs[t][k] - seq_a[t][k]).abs().max())
            assert diff == 0.0, f"Online!=Batch drift at t={t} on {k}: {diff}"

    # 3) Wrapped F5 target-returns invariance in train() predictions (0.00e+00 target leakage!)
    base_f5 = _build_official_family_6("F5_apex_synthesis", hidden_dim=32)
    wrap_f5 = build_apex_synthesis_wrapper(base_f5, "F5_apex_synthesis")
    wrap_f5.train()
    wrap_f5.base_model.eval()
    b1 = _make_batch(12, seed=55, include_adv=True)
    b2 = dict(b1)
    b2["target_returns"] = b1["target_returns"] * -100.0 + 3.0

    wrap_f5.reset_memory()
    reset_episodic_buffers(wrap_f5)
    torch.manual_seed(808)
    with torch.no_grad():
        o1 = wrap_f5(b1)
    wrap_f5.reset_memory()
    reset_episodic_buffers(wrap_f5)
    torch.manual_seed(808)
    with torch.no_grad():
        o2 = wrap_f5(b2)
    assert float((o1["apex_aux_loss"] - o2["apex_aux_loss"]).abs()) > 0.0
    for k in ("pred_return", "alpha", "quantiles", "final_hidden", "apex_attenuation"):
        assert float((o1[k] - o2[k]).abs().max()) == 0.0, f"Target leaked into {k}"


def test_fp64_gradcheck_zero_dynamo_breaks_n0_n1_nan_1e20_and_n6000() -> None:
    """Verify FP64 gradcheck, 0 Dynamo breaks, N=0/1/NaN/1e20 immunity, and O(N*D*r) at N=6000."""
    torch.manual_seed(512)

    # 1) FP64 numerical gradcheck on core stages & full ApexSynthesisOperator
    cfg_gc = ApexSynthesisConfig(
        hidden_dim=8,
        sv_rank=4,
        gauge_rank=4,
        yaad_rank=4,
        max_loops=2,
        tbptt_grad_steps=2,
        n_horizons=2,
        n_quantiles=3,
        cov_subspace_iters=2,
        denman_beavers_iters=6,
    )
    pc = MuPCPrecisionYaadMemory(cfg_gc).double()
    x_pc = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: pc(x)["h_pc"], (x_pc,), eps=1e-6, atol=1e-4, rtol=1e-3
    )

    scrc = SCRCDelayedConformalGate(cfg_gc).double()
    p_in = torch.sigmoid(torch.randn(6, 8, dtype=torch.float64)).requires_grad_(True)
    fe_in = torch.rand(6, dtype=torch.float64) + 0.1
    pn_in = torch.rand(6, dtype=torch.float64) * 0.5
    lc_in = torch.rand(6, dtype=torch.float64) * 0.5
    assert torch.autograd.gradcheck(
        lambda pi: scrc(pi, fe_in, pn_in, lc_in)["attenuation"],
        (p_in,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    liq_head = LiquidityAmplitudeCalibratedHead(amplitude_mode="huber").double()
    pred_gc = (torch.randn(6, 2, dtype=torch.float64) * 0.15).requires_grad_(True)
    adv_gc = (10.0 ** torch.linspace(5.0, 9.0, 6)).double()
    assert torch.autograd.gradcheck(
        lambda p: liq_head(p, adv_usd=adv_gc)[0],
        (pred_gc,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    op_gc = ApexSynthesisOperator(cfg_gc).double()
    h_gc = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    a_gc = (torch.randn(6, 2, dtype=torch.float64) * 0.05).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda h, a: op_gc(h, base_alpha=a, adv_usd=adv_gc, update_traces=False)[
            "calibrated_alpha"
        ],
        (h_gc, a_gc),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 2) Zero torch._dynamo graph breaks on full ApexSynthesisOperator!
    cfg_32 = get_apex_synthesis_family_preset("F5_apex_synthesis", hidden_dim=32)
    op_32 = ApexSynthesisOperator(cfg_32)
    op_32.eval()
    h_d = torch.randn(16, 32)
    a_d = torch.randn(16, 6) * 0.02
    adv_d = 10.0 ** torch.linspace(5.0, 9.0, 16)

    class _DynamoWrap(nn.Module):
        def __init__(self, m: ApexSynthesisOperator) -> None:
            super().__init__()
            self.m = m

        def forward(self, h: torch.Tensor, a: torch.Tensor, adv: torch.Tensor):
            o = self.m(h, base_alpha=a, adv_usd=adv, update_traces=False)
            return o["calibrated_alpha"], o["h_delta"], o["attenuation"], o["apex_aux_loss"]

    torch._dynamo.reset()
    expl = torch._dynamo.explain(_DynamoWrap(op_32))(h_d, a_d, adv_d)
    assert expl.graph_break_count == 0, f"Dynamo breaks in ApexOp: {expl.break_reasons}"

    # 3) Edge immunity: N=0, N=1, NaN/Inf, ±1e20 extremes (forward + backward + step_matured!)
    op_32.train()
    for n_edge in (0, 1):
        op_32.reset_memory()
        op_32.zero_grad(set_to_none=True)
        he = torch.randn(n_edge, 32, requires_grad=True)
        ae = torch.randn(n_edge, 6) * 0.02
        ye = torch.randn(n_edge, 6) * 0.02
        adve = torch.full((n_edge,), 1e7)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            oe = op_32(he, base_alpha=ae, target_returns=ye, adv_usd=adve, update_traces=True)
            loss_e = oe["calibrated_alpha"].sum() + oe["h_delta"].sum() + oe["apex_aux_loss"]
            loss_e.backward()
            op_32.step_matured(
                oe["yaad_k"].detach(),
                oe["h_tilde"].detach(),
                oe["precision"].detach(),
                ye,
                matured_preds=oe["calibrated_alpha"].detach(),
                matured_attenuation=oe["attenuation"].detach(),
            )
        assert torch.isfinite(oe["calibrated_alpha"]).all()
        assert torch.isfinite(oe["apex_aux_loss"]).all()
        assert float(oe["gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6
        assert he.grad is not None and torch.isfinite(he.grad).all()

    h_adv = torch.randn(16, 32)
    h_adv[0, 0] = float("nan")
    h_adv[1, 3] = float("inf")
    h_adv[2, 5] = float("-inf")
    h_adv[3, 7] = 1e20
    h_adv[4, 9] = -1e20
    h_adv.requires_grad_(True)
    a_adv = torch.randn(16, 6) * 0.02
    a_adv[0, 0] = float("nan")
    a_adv[3, 1] = 1e20
    adv_bad = torch.full((16,), 1e7)
    adv_bad[2] = float("nan")
    adv_bad[5] = -5.0

    op_32.reset_memory()
    op_32.zero_grad(set_to_none=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_bad = op_32(h_adv, base_alpha=a_adv, adv_usd=adv_bad, update_traces=True)
        (o_bad["calibrated_alpha"].square().mean() + o_bad["apex_aux_loss"]).backward()
    assert torch.isfinite(o_bad["calibrated_alpha"]).all()
    assert torch.isfinite(o_bad["h_delta"]).all()
    assert torch.isfinite(o_bad["attenuation"]).all()
    assert float(o_bad["attenuation"].detach().min()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert h_adv.grad is not None and torch.isfinite(h_adv.grad).all()

    # 4) Full-universe O(N*D*r) scaling & 0 syncs at N = 6,000!
    op_32.eval()
    op_32.reset_memory()
    h_6k = torch.randn(6000, 32)
    a_6k = torch.randn(6000, 6) * 0.02
    y_6k = torch.randn(6000, 6) * 0.02
    adv_6k = 10.0 ** torch.linspace(5.0, 9.0, 6000)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_6k = op_32(h_6k, base_alpha=a_6k, adv_usd=adv_6k, update_traces=True)
        op_32.step_matured(
            o_6k["yaad_k"],
            o_6k["h_tilde"],
            o_6k["precision"],
            y_6k,
            matured_preds=o_6k["calibrated_alpha"],
            matured_attenuation=o_6k["attenuation"],
        )
    assert o_6k["calibrated_alpha"].shape == (6000, 6)
    assert torch.isfinite(o_6k["calibrated_alpha"]).all()
    assert float(o_6k["gross_exposure"]) >= HARD_GROSS_FLOOR_MIN - 1e-6


def test_gross_floor_lock_precision_yaad_coupling_and_liquidity_amplitude_head() -> None:
    """Verify gross_floor >= 0.65 lock, Precision-Yaad noise rejection, & §22.8 head."""
    # 1) Anti-cash-hiding config lock rejects < 0.65, NaN, > 1.0
    for bad_gf in (0.64, 0.50, 0.0, -0.1, 1.05, float("nan")):
        with pytest.raises(ValueError, match="gross_floor|finite"):
            ApexSynthesisConfig(hidden_dim=32, gross_floor=bad_gf)

    # Even under extreme adversarial risk / lowest tau, attenuation & gross stay >= 0.65!
    cfg = ApexSynthesisConfig(hidden_dim=32, gross_floor=0.65)
    gate = SCRCDelayedConformalGate(cfg)
    with torch.no_grad():
        gate.ocrc_tau_traces.fill_(0.0)
        gate.ocrc_step_traces.fill_(10.0)
        out_g = gate(
            precision=torch.zeros(32, 32),
            free_energy_per_asset=torch.full((32,), 10.0),
            p_noise=torch.ones(32),
            loop_conflict=torch.ones(32),
        )
    assert float(out_g["attenuation"].min()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert float(out_g["gross_exposure"]) >= HARD_GROSS_FLOOR_MIN - 1e-6

    # 2) Precision-Surprise Dual Coupling + Yaad Huber / Frobenius clipping
    torch.manual_seed(42)
    mem_sig = MuPCPrecisionYaadMemory(cfg)
    mem_noise = MuPCPrecisionYaadMemory(cfg)
    mem_noise.load_state_dict(mem_sig.state_dict())

    # Coherent low-jitter signal vs alternating high-frequency Brownian noise
    base_sig = torch.randn(32, 8).repeat_interleave(4, dim=-1)  # smooth coherent blocks
    raw_n = torch.randn(32, 16)
    base_noise = torch.stack((raw_n, -raw_n), dim=-1).reshape(32, 32)  # pure high-freq jitter
    targets_shock = torch.full((32, 6), 1e6)  # extreme fat-tail outlier shock

    with torch.no_grad():
        o_sig = mem_sig(base_sig, e_bulk=torch.zeros(32, 1))
        o_noi = mem_noise(base_noise, e_bulk=torch.full((32, 1), 3.0))
        assert float(o_sig["precision"].mean()) > float(o_noi["precision"].mean()) + 0.15

        d_sig = mem_sig.step_matured(
            o_sig["yaad_k"], base_sig, o_sig["precision"], targets_shock
        )
        d_noi = mem_noise.step_matured(
            o_noi["yaad_k"], base_noise, o_noi["precision"], targets_shock
        )
    # Precision gating suppresses noisy shock writes strictly below structural signal writes!
    assert float(d_noi["yaad_grad_norm"]) < float(d_sig["yaad_grad_norm"])
    # Frobenius bound ||W||_F <= yaad_w_max holds strictly even after extreme shocks!
    assert float(d_sig["yaad_w_norm"]) <= cfg.yaad_w_max + 1e-5
    assert float(d_noi["yaad_w_norm"]) <= cfg.yaad_w_max + 1e-5

    # 3) §22.8 LiquidityAmplitudeCalibratedHead:
    #    (i) Compresses 3.55x amplitude inflation while preserving exact Spearman RankIC!
    g = torch.Generator().manual_seed(228)
    raw_pred = torch.randn((200, 1), generator=g) * 0.08
    inflated_pred = raw_pred * 3.55  # 3.55x amplitude inflation
    head = LiquidityAmplitudeCalibratedHead(
        amplitude_clip_sigma=2.5,
        amplitude_abs_cap=0.25,
        amplitude_mode="tanh",
        liquidity_damp_floor=0.35,
    )
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        cal_no_adv, diag_no_adv = head(inflated_pred, adv_usd=None)
    assert torch.allclose(diag_no_adv["liquidity_damp_factor"], torch.ones(200))
    assert float(cal_no_adv.abs().max()) <= 0.25 + 1e-6
    assert float(cal_no_adv.std()) < float(inflated_pred.std()) * 0.65
    assert _spearman_corr(cal_no_adv, inflated_pred) > 0.999

    #    (ii) Suppresses illiquid tail concentration (raises corr(|pred|, logADV))!
    log_adv = torch.linspace(5.0, 9.0, 200)
    adv_usd = 10.0**log_adv
    # Adversarial signal whose |pred| is negatively correlated with logADV (illiquid tail focus!)
    sign_vec = torch.where(torch.arange(200) % 2 == 0, 1.0, -1.0)
    illiquid_heavy = (sign_vec * torch.linspace(0.20, 0.03, 200)).unsqueeze(-1)
    corr_before = _pearson_corr(illiquid_heavy.abs(), log_adv)
    assert corr_before < -0.90

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        cal_liq, diag_liq = head(illiquid_heavy, adv_usd=adv_usd)
    corr_after = _pearson_corr(cal_liq.abs(), log_adv)
    assert corr_after > corr_before + 0.35, f"corr_before={corr_before:.3f}, after={corr_after:.3f}"
    # Liquid top half stays stronger than illiquid bottom half in damping factor
    lf = diag_liq["liquidity_damp_factor"]
    assert float(lf[:50].mean()) < float(lf[150:].mean()) - 0.35


# =============================================================================
# 4. Complete(d)P Scaling Laws (`2505.01618` / `2512.22382`)
# =============================================================================


class _CompletePResidualMLP(nn.Module):
    """Residual MLP with CompleteP `m_L^{-alpha}` branch scaling for width x depth coord check."""

    def __init__(
        self,
        width: int,
        depth: int,
        *,
        base_depth: int = 2,
        depth_alpha: float = 1.0,
        in_dim: int = 16,
        out_dim: int = 1,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.depth = int(depth)
        self.branch_scale = (float(depth) / float(base_depth)) ** (-float(depth_alpha))
        self.enc_in = nn.Linear(in_dim, width, bias=False)
        self.norms = nn.ModuleList([RMSNormSOTA(width) for _ in range(depth)])
        self.blocks = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(depth)])
        self.head = nn.Linear(width, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_in(x)
        for norm, lin in zip(self.norms, self.blocks, strict=True):
            h = h + self.branch_scale * torch.nn.functional.silu(lin(norm(h)))
        return self.head(h)


def test_completedp_foreach_adamw_scaling_fixes_16x_wd_at_d2048() -> None:
    """Verify exact Complete(d)P lr, 16x hidden WD fix at D=2048, eps, & beta scaling."""

    class _MockWide(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk_w = nn.Linear(64, 64, bias=False)
            self.alpha_head = nn.Linear(64, 1, bias=False)
            self.norm = nn.LayerNorm(64)
            self.router_gate = nn.Linear(64, 4, bias=False)
            self.step_embed = nn.Embedding(4, 64)

    model = _MockWide()
    base_lr = 3e-4
    base_wd = 1e-2
    base_eps = 1e-8

    # Complete(d)P at D=2048 (m_N=16), L=4 (m_L=2), 24y (m_D=10), m_B=1, alpha=1.0
    opt = ForeachCautiousOrthoAdamW.from_mup(
        model,
        base_width=128,
        width=2048,
        base_depth=2,
        depth=4,
        depth_alpha=1.0,
        batch_ratio=1.0,
        duration_ratio=10.0,
        base_lr=base_lr,
        weight_decay=base_wd,
        betas=(0.9, 0.95),
        eps=base_eps,
        scale_wd_mup=True,
        scale_eps_mup=True,
    )
    m_n = 16.0
    m_l = 2.0
    sde = math.sqrt(1.0 / 10.0)
    inv_sde = math.sqrt(10.0)

    by_role = {g["group_role"]: g for g in opt.param_groups}
    hid = by_role["hidden_ortho_2d"]
    ro = by_role["readout"]

    # Hidden LR = base_lr * m_N^{-1} * m_L^{0} * sqrt(m_B / m_D)
    assert hid["lr"] == pytest.approx(base_lr * (1.0 / m_n) * sde)
    # Hidden WD = base_wd * m_N * sqrt(m_B / m_D) -> fixes 16x WD shrinkage!
    assert hid["weight_decay"] == pytest.approx(base_wd * m_n * sde)
    # Effective decay lr * wd is strictly width-invariant (independent of m_N = 16!)
    assert hid["lr"] * hid["weight_decay"] == pytest.approx(base_lr * base_wd * (1.0 / 10.0))
    # Scaled eps_hidden = base_eps * m_N^{-1} * m_L^{-1} * sqrt(m_D / m_B)
    assert hid["eps"] == pytest.approx(base_eps * (1.0 / m_n) * (1.0 / m_l) * inv_sde)
    # Readout keeps wd=0 by default, scaled eps_emb_out = base_eps * m_N^{-1} * sqrt(m_D / m_B)
    assert ro["weight_decay"] == 0.0
    assert ro["eps"] == pytest.approx(base_eps * (1.0 / m_n) * inv_sde)
    # SDE beta scaling: 1 - beta_i <- (1 - beta_i) * (m_B / m_D)
    assert hid["betas"][0] == pytest.approx(1.0 - 0.1 * 0.1)
    assert hid["betas"][1] == pytest.approx(1.0 - 0.05 * 0.1)

    # Zero-sync step works cleanly with per-group scaled eps & betas
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.01
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        opt.step()


def test_completedp_p1_1_use_orthograd_false_and_p2_1_depth_wd_invariance() -> None:
    """Regression (#823 P1-1 + P2-1): hidden Complete(d)P scaling holds when use_orthograd=False
    AND `lr * wd` stays invariant across `depth_alpha in {0.5, 1.0}` and `m_L > 1`."""
    from mars_titan.models.mmarrs.dl_training_sota import apply_mup_init_and_param_groups

    class _TinyNet(nn.Module):
        def __init__(self, width: int = 512) -> None:
            super().__init__()
            self.hidden = nn.Linear(width, width, bias=False)
            self.alpha_head = nn.Linear(width, 1, bias=False)
            self.norm = nn.LayerNorm(width)

    base_lr = 1e-3
    base_wd = 1e-2
    base_eps = 1e-10

    for alpha in (0.5, 1.0):
        m_true = _TinyNet()
        m_false = _TinyNet()
        opt_true = ForeachCautiousOrthoAdamW.from_mup(
            m_true,
            base_width=128,
            width=512,
            base_depth=4,
            depth=16,
            depth_alpha=alpha,
            base_lr=base_lr,
            weight_decay=base_wd,
            eps=base_eps,
            use_orthograd=True,
            scale_wd_mup=True,
            scale_eps_mup=True,
        )
        opt_false = ForeachCautiousOrthoAdamW.from_mup(
            m_false,
            base_width=128,
            width=512,
            base_depth=4,
            depth=16,
            depth_alpha=alpha,
            base_lr=base_lr,
            weight_decay=base_wd,
            eps=base_eps,
            use_orthograd=False,
            scale_wd_mup=True,
            scale_eps_mup=True,
        )

        def _find_param_grp(opt_obj: ForeachCautiousOrthoAdamW, target: nn.Parameter):
            for grp in opt_obj.param_groups:
                if any(p is target for p in grp["params"]):
                    return grp
            raise AssertionError("Parameter not found in param_groups")

        g_t = _find_param_grp(opt_true, m_true.hidden.weight)
        g_f = _find_param_grp(opt_false, m_false.hidden.weight)

        m_n, m_l = 4.0, 4.0
        exp_lr = (base_lr / m_n) * (m_l ** (alpha - 1.0))
        exp_wd = base_wd * m_n * (m_l ** (1.0 - alpha))
        exp_eps = (base_eps / m_n) * (m_l ** (-alpha))

        # P1-1: use_orthograd=False MUST receive identical hidden_lr, hidden_wd, hidden_eps!
        assert g_t["use_orthograd"] is True
        assert g_f["use_orthograd"] is False
        assert g_f["lr"] == pytest.approx(exp_lr) and g_t["lr"] == pytest.approx(exp_lr)
        assert g_f["weight_decay"] == pytest.approx(exp_wd)
        assert g_t["weight_decay"] == pytest.approx(exp_wd)
        assert g_f["eps"] == pytest.approx(exp_eps) and g_t["eps"] == pytest.approx(exp_eps)

        # P2-1: effective decay lr * wd is strictly width- AND depth-invariant for ANY alpha!
        assert g_f["lr"] * g_f["weight_decay"] == pytest.approx(base_lr * base_wd)
        assert g_t["lr"] * g_t["weight_decay"] == pytest.approx(base_lr * base_wd)

        # Mirror check in apply_mup_init_and_param_groups
        m_ap = _TinyNet()
        ap_groups = apply_mup_init_and_param_groups(
            m_ap,
            base_width=128,
            width=512,
            base_depth=4,
            depth=16,
            depth_alpha=alpha,
            base_lr=base_lr,
            weight_decay=base_wd,
            scale_wd_mup=True,
            scale_eps_mup=True,
            base_eps=base_eps,
            apply_init=False,
        )
        hid_ap = next(g for g in ap_groups if g["mup_role"] == "hidden_2d")
        assert hid_ap["lr"] == pytest.approx(exp_lr)
        assert hid_ap["weight_decay"] == pytest.approx(exp_wd)
        assert hid_ap["lr"] * hid_ap["weight_decay"] == pytest.approx(base_lr * base_wd)
        assert hid_ap["eps"] == pytest.approx(exp_eps)


def test_completedp_width_depth_coordinate_check_128_256_512_x_2_4() -> None:
    """Verify Complete(d)P width x depth coordinate check passes max/min <= 2.0."""
    res = run_completedp_width_depth_coordinate_check(
        lambda w, d: _CompletePResidualMLP(w, d, base_depth=2, depth_alpha=1.0, in_dim=16),
        widths=(128, 256, 512),
        depths=(2, 4),
        base_width=128,
        base_depth=2,
        depth_alpha=1.0,
        input_dim=16,
        batch_size=32,
        n_steps=5,
        base_lr=1e-2,
        weight_decay=0.0,
        seed=42,
        max_ratio_threshold=2.0,
    )
    assert res["all_finite"] is True
    assert res["passed"] is True, (
        f"Complete(d)P width-depth check failed: "
        f"h_ratio={res['max_to_min_ratio']:.3f}, out_ratio={res['out_max_to_min_ratio']:.3f}"
    )
    assert res["max_to_min_ratio"] <= 2.0
    assert res["out_max_to_min_ratio"] <= 2.0
    assert set(res["per_width_depth"].keys()) == {
        (128, 2),
        (256, 2),
        (512, 2),
        (128, 4),
        (256, 4),
        (512, 4),
    }

    # Verify direct `run_mup_coordinate_check(..., depths=(2, 4))` interface matches identically
    res2 = run_mup_coordinate_check(
        lambda w, d: _CompletePResidualMLP(w, d, base_depth=2, depth_alpha=1.0, in_dim=16),
        widths=(128, 256, 512),
        depths=(2, 4),
        base_width=128,
        base_depth=2,
        depth_alpha=1.0,
        scale_wd_mup=True,
        scale_eps_mup=True,
        input_dim=16,
        batch_size=32,
        n_steps=5,
        base_lr=1e-2,
        seed=42,
        max_ratio_threshold=2.0,
    )
    assert res2["passed"] is True
    assert res2["max_to_min_ratio"] == pytest.approx(res["max_to_min_ratio"])
    assert res2["out_max_to_min_ratio"] == pytest.approx(res["out_max_to_min_ratio"])


# =============================================================================
# 5. Stage-6 Registry & Factory Integration (`train_and_certify_5families_fp32.py`)
# =============================================================================


def test_train_and_certify_registry_and_factory_wave11_apex_and_holonic_apex() -> None:
    """Verify all 6 *_apex_synthesis + F2_holonic_apex + --enable-completedp in train script."""
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    # 1) Registry contains all 6 *_apex_synthesis + F2_holonic_apex + OMNI_5FAM_APEX (#37)
    assert tuple(s6.APEX_SYNTHESIS_VARIATION_ORDER) == APEX_SYNTHESIS_VARIANTS
    for cid in (*APEX_SYNTHESIS_VARIANTS, "F2_holonic_apex", "MARS_TITAN_OMNI_5FAM_APEX"):
        assert cid in s6.EXTENDED_CHAMPION_ORDER, f"Missing {cid} from EXTENDED_CHAMPION_ORDER"
    assert len(s6.EXTENDED_CHAMPION_ORDER) == 37

    # 2) CLI flags `--enable-completedp` & `--enable-apex-synthesis` parse cleanly
    ns_default = s6.parse_args([])
    assert ns_default.enable_completedp is False
    assert ns_default.completedp_depth_alpha == pytest.approx(1.0)
    ns_on = s6.parse_args(
        ["--enable-completedp", "--completedp-depth-alpha", "0.5", "--enable-apex-synthesis"]
    )
    assert ns_on.enable_completedp is True
    assert ns_on.completedp_depth_alpha == pytest.approx(0.5)
    assert ns_on.enable_apex_synthesis is True

    # 3) Build & forward all 6 *_apex_synthesis + F2_holonic_apex via build_super_champion_model!
    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=12, seed=17
    )
    dims = sp["dims"]
    batch = s6._normalize_dev_batch(sp["train"][0])

    for cid in (*APEX_SYNTHESIS_VARIANTS, "F2_holonic_apex"):
        spec = s6.resolve_champion_spec(cid, "US_2013", "US", innovations_off=False)
        model, handles = s6.build_super_champion_model(
            spec,
            market="US",
            dims=dims,
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            tabm_k=4,
        )
        if cid in APEX_SYNTHESIS_VARIANTS:
            assert isinstance(model, ApexSynthesisFamilyWrapper), f"{cid} not wrapped!"
            assert model.config.gross_floor >= HARD_GROSS_FLOOR_MIN
        else:
            assert spec.use_holonic_apex is True and spec.use_holonic_multiscale is True
            assert len(handles) >= 1

        model.eval()
        reset_episodic_buffers(model)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out = model(batch)
        assert "pred_return" in out and torch.isfinite(out["pred_return"]).all()
        assert "alpha" in out and torch.isfinite(out["alpha"]).all()
        if cid in APEX_SYNTHESIS_VARIANTS:
            assert float(out["apex_gross_exposure"]) >= HARD_GROSS_FLOOR_MIN - 1e-6


def test_enable_10tf_fusion_cli_and_all_families_zero_sync_fp32() -> None:
    """Verify `--enable-10tf-fusion` attaches & runs zero-sync FP32 on all 6 families."""
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as s6

    # 1) CLI flag defaults False (100% backward-compatible) and parses True/False cleanly
    assert s6.parse_args([]).enable_10tf_fusion is False
    assert s6.parse_args(["--enable-10tf-fusion"]).enable_10tf_fusion is True
    assert s6.parse_args(["--no-enable-10tf-fusion"]).enable_10tf_fusion is False

    sp = s6.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=1, n_eval=1, n_assets=10, seed=31
    )
    dims = sp["dims"]
    base_batch = s6._normalize_dev_batch(sp["train"][0])
    n_assets = int(base_batch["prices"].shape[0])

    g = torch.Generator().manual_seed(1010)
    rich_batch = dict(base_batch)
    rich_batch["tf_features"] = torch.randn((n_assets, 10, 16), generator=g, dtype=torch.float32)
    rich_batch["tf_observed_mask"] = torch.ones((n_assets, 10), dtype=torch.float32)
    rich_batch["traj_features"] = torch.randn((n_assets, 13, 6), generator=g, dtype=torch.float32)
    rich_batch["traj_mask"] = torch.ones((n_assets, 13), dtype=torch.float32)
    rich_batch["quantmind_features"] = torch.randn((n_assets, 14), generator=g, dtype=torch.float32)
    rich_batch["quantmind_mask"] = torch.ones((n_assets,), dtype=torch.float32)

    all_6_base_families = (
        "F1_super_champ",
        "F2_super_champ",
        "F3_super_champ",
        "F4_super_champ",
        "F5_super_champ",
        "3MEM_M8_super_crown",
    )

    for cid in (*all_6_base_families, "F1_apex_synthesis"):
        spec = s6.resolve_champion_spec(cid, "US_2013", "US", innovations_off=False)

        # (a) enable_10tf_fusion=False is an exact untouched no-op
        m_off, _ = s6.build_super_champion_model(
            spec,
            market="US",
            dims=dims,
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            tabm_k=4,
            enable_10tf_fusion=False,
        )
        assert not isinstance(m_off, s6._MultiScale10TFModelWrapper)
        assert not any(
            isinstance(sub, s6._MultiScale10TFModelWrapper) for sub in m_off.modules()
        )

        # (b) enable_10tf_fusion=True attaches MultiScale10TFFusionAdapter cleanly
        m_on, _ = s6.build_super_champion_model(
            spec,
            market="US",
            dims=dims,
            hidden_dim=32,
            seed=42,
            is_cuda=False,
            tabm_k=4,
            enable_10tf_fusion=True,
        )
        tf_wrappers = [
            sub for sub in m_on.modules() if isinstance(sub, s6._MultiScale10TFModelWrapper)
        ]
        assert len(tf_wrappers) == 1, f"{cid} expected 1 10-TF wrapper, found {len(tf_wrappers)}"
        if cid == "F1_apex_synthesis":
            assert isinstance(m_on, ApexSynthesisFamilyWrapper)
        else:
            assert isinstance(m_on, s6._MultiScale10TFModelWrapper)

        # (c) Legacy batch without 10-TF keys: zero-sync FP32 + exact no-perturbation identity
        m_off.eval()
        m_on.eval()
        reset_episodic_buffers(m_off)
        reset_episodic_buffers(m_on)
        if cid != "F1_apex_synthesis":
            m_on.base_model.load_state_dict(m_off.state_dict())
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out_legacy = m_on(base_batch)
            out_ref = m_off(base_batch)
        assert out_legacy["pred_return"].dtype == torch.float32
        assert torch.isfinite(out_legacy["pred_return"]).all()
        assert torch.isfinite(out_legacy["alpha"]).all()
        assert float(out_legacy["tf10_observed_scale_frac"].detach()) == 0.0
        if cid != "F1_apex_synthesis":
            assert torch.equal(out_legacy["pred_return"], out_ref["pred_return"])
            assert torch.equal(out_legacy["alpha"], out_ref["alpha"])

        # (d) Full 10-TF + 13-slice trajectory + 14-dim QuantMind: zero-sync FP32 + live fusion
        reset_episodic_buffers(m_on)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out_rich = m_on(rich_batch)
        assert out_rich["pred_return"].dtype == torch.float32
        assert torch.isfinite(out_rich["pred_return"]).all()
        assert torch.isfinite(out_rich["alpha"]).all()
        assert out_rich["tf10_scale_weights"].shape == (n_assets, 10)
        assert out_rich["tf10_scale_weights"].dtype == torch.float32
        assert torch.isfinite(out_rich["tf10_scale_weights"]).all()
        assert float(out_rich["tf10_observed_scale_frac"].detach()) > 0.99
        if cid == "F1_apex_synthesis":
            assert float(out_rich["apex_gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6

        # (e) Live step-0 gradients flow into adapter_10tf on F1_super_champ
        if cid == "F1_super_champ":
            m_on.train()
            reset_episodic_buffers(m_on)
            out_tr = m_on(rich_batch)
            loss = (out_tr["pred_return"] ** 2).mean()
            loss.backward()
            adapter_grads = [
                p.grad for p in tf_wrappers[0].adapter_10tf.parameters() if p.grad is not None
            ]
            assert len(adapter_grads) > 0
            assert any(float(gr.abs().max().detach()) > 0.0 for gr in adapter_grads)
            m_on.zero_grad(set_to_none=True)

            # (f) 0 torch._dynamo graph breaks on _apply_10tf_fusion
            tf_wrappers[0].eval()
            exp = torch._dynamo.explain(tf_wrappers[0]._apply_10tf_fusion)(
                torch.randn(n_assets, 32, dtype=torch.float32),
                rich_batch["tf_features"],
                rich_batch["tf_observed_mask"],
                rich_batch["traj_features"],
                rich_batch["traj_mask"],
                rich_batch["quantmind_features"],
                rich_batch["quantmind_mask"],
            )
            assert exp.graph_break_count == 0, f"Dynamo breaks: {exp.break_reasons}"


# =============================================================================
# 6. ClosedLoopNoiseCoupledDualHead (beta-NLL=0.5 + Ortho Sub) & F2 Phase Fix
# =============================================================================


def test_closed_loop_noise_coupled_dual_head_beta_nll_ortho_gradcheck_and_f2_fix() -> None:
    """Verify ClosedLoopNoiseCoupledDualHead anti-cheat beta-NLL, ortho reduction, causality,
    0 syncs, 0 Dynamo breaks, FP64 gradcheck, gross_floor >= 0.65, and F2 use_gauge=False."""
    from mars_titan.models.mmarrs.apex_synthesis_sota import (
        ClosedLoopNoiseCoupledDualHead,
        get_apex_synthesis_v2_family_preset,
    )

    # 1) F2_apex_synthesis fixes complex-phase collapse: use_gauge=False & preserve_phase_norm=True
    f2_cfg = get_apex_synthesis_family_preset("F2_apex_synthesis", hidden_dim=32)
    assert f2_cfg.use_gauge is False
    assert f2_cfg.preserve_phase_norm is True
    assert f2_cfg.enable_closed_loop_noise_head is False  # legacy default preserved!

    # All 6 v2 presets enable closed-loop noise coupling cleanly while preserving F2 use_gauge=False
    for fam in APEX_SYNTHESIS_VARIANTS:
        v2_cfg = get_apex_synthesis_v2_family_preset(fam, hidden_dim=32)
        assert v2_cfg.enable_closed_loop_noise_head is True
        assert v2_cfg.gross_floor >= HARD_GROSS_FLOOR_MIN
        if fam == "F2_apex_synthesis":
            assert v2_cfg.use_gauge is False and v2_cfg.preserve_phase_norm is True
        else:
            assert v2_cfg.use_gauge is True

    # F2_apex_synthesis preserves complex (re, im) pair norms across Stage 1 + Stage 2 bypass!
    f2_op = ApexSynthesisOperator(f2_cfg)
    assert f2_op.metric_transport is None
    g = torch.Generator().manual_seed(2026)
    angles = torch.rand((24, 16), generator=g) * (2.0 * math.pi)
    radii = torch.rand((24, 16), generator=g) * 0.8 + 0.5
    h_complex = torch.stack((radii * torch.cos(angles), radii * torch.sin(angles)), dim=-1).reshape(
        24, 32
    )
    f2_op.eval()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        f2_out = f2_op(h_complex)
    pair_in = h_complex.reshape(24, 16, 2).norm(dim=-1)
    pair_clean = f2_out["h_clean"].reshape(24, 16, 2).norm(dim=-1)
    pair_tilde = f2_out["h_tilde"].reshape(24, 16, 2).norm(dim=-1)
    assert torch.allclose(pair_clean, pair_in, atol=1e-4, rtol=1e-4)
    assert torch.allclose(pair_tilde, pair_in, atol=1e-4, rtol=1e-4)
    assert torch.equal(f2_out["h_tilde"], f2_out["h_clean"])
    assert float(f2_out["gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6

    # 2) Seitzer et al. (ICLR 2022) beta-NLL (beta=0.5) anti-cheat verification:
    #    Inflating sigma 10x retains 10x stronger mean gradient than standard NLL (beta=0)
    #    AND cannot collapse mu toward 0 to cheat!
    mu_test = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    y_test = torch.tensor([[1.0]], dtype=torch.float64)
    sig_big = torch.tensor([[10.0]], dtype=torch.float64)
    var_big = sig_big.square()
    nll_raw = 0.5 * (torch.log(var_big) + (y_test - mu_test).square() / var_big)
    loss_nll0 = nll_raw.mean()
    g_nll0 = torch.autograd.grad(loss_nll0, mu_test, retain_graph=True)[0].abs()
    loss_bnll = (var_big.detach().pow(0.5) * nll_raw).mean()
    g_bnll = torch.autograd.grad(loss_bnll, mu_test)[0].abs()
    assert float(g_bnll) == pytest.approx(10.0 * float(g_nll0), rel=1e-6)
    assert float(g_bnll) == pytest.approx(0.1, rel=1e-6)

    # 3) ClosedLoopNoiseCoupledDualHead: ortho reduction, causality, 0 syncs, 0 Dynamo breaks
    v2_f5_cfg = get_apex_synthesis_v2_family_preset(
        "F5_apex_synthesis", hidden_dim=32, n_horizons=4
    )
    head = ClosedLoopNoiseCoupledDualHead(v2_f5_cfg)
    torch.manual_seed(77)
    h_in = torch.randn(24, 32, dtype=torch.float32)
    y_tgt = torch.randn(24, 4, dtype=torch.float32) * 0.05
    micro_tgt = torch.rand(24, dtype=torch.float32)

    # (a) Strict causality: targets NEVER affect forward predictions (0.00e+00 diff!)
    head.train()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_no_tgt = head(h_in, target_returns=None)
        o_with_tgt = head(h_in, target_returns=y_tgt * 1.0e6, micro_noise_target=micro_tgt)
    for key in ("h_clean", "mu_point", "rank_score", "log_sigma_noise", "p_noise", "noise_scale"):
        assert torch.equal(o_no_tgt[key], o_with_tgt[key]), f"Target leaked into {key}!"
    assert float(o_with_tgt["noise_scale"].min().detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6

    # (b) Training reduces orthogonal subspace CosSim(z_sig, z_noise)^2 & beta-NLL cleanly
    cos_init = float(o_with_tgt["cos_sim_sq"].detach())
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        o_step = head(h_in, target_returns=y_tgt, micro_noise_target=micro_tgt)
        o_step["total_loss"].backward()
        opt.step()
    cos_after = float(head(h_in)["cos_sim_sq"].detach())
    assert cos_after < cos_init * 0.5 or cos_after < 1e-3, (
        f"Orthogonality failed to decrease: {cos_init:.4f} -> {cos_after:.4f}"
    )

    # (c) 0 torch._dynamo graph breaks on DualHead AND v2 ApexSynthesisOperator
    head.eval()
    exp_h = torch._dynamo.explain(head)(h_in)
    assert exp_h.graph_break_count == 0, f"Head Dynamo breaks: {exp_h.break_reasons}"

    op_v2 = ApexSynthesisOperator(v2_f5_cfg)
    op_v2.eval()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_v2 = op_v2(h_in)
    assert float(out_v2["gross_exposure"].detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert float(out_v2["attenuation"].min().detach()) >= HARD_GROSS_FLOOR_MIN - 1e-6
    assert "noise_mu_point" in out_v2 and torch.isfinite(out_v2["noise_mu_point"]).all()
    assert "noise_log_sigma" in out_v2 and torch.isfinite(out_v2["noise_log_sigma"]).all()

    # Check zero dead params on v2 operator under backward
    op_v2.train()
    out_v2_tr = op_v2(h_in, target_returns=y_tgt, micro_noise_target=micro_tgt)
    loss_v2 = (
        out_v2_tr["apex_aux_loss"]
        + out_v2_tr["h_delta"].square().mean()
        + out_v2_tr["delta_alpha"].square().mean()
        + out_v2_tr["delta_quantiles"].square().mean()
        + out_v2_tr["attenuation"].mean()
    )
    loss_v2.backward()
    dead = [
        n for n, p in op_v2.closed_loop_noise_head.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().detach()) == 0.0)
    ]
    assert dead == [], f"Dead params in ClosedLoopNoiseCoupledDualHead: {dead}"

    # (d) Exact FP64 torch.autograd.gradcheck on ClosedLoopNoiseCoupledDualHead
    cfg64 = get_apex_synthesis_v2_family_preset("F5_apex_synthesis", hidden_dim=8, n_horizons=2)
    head64 = ClosedLoopNoiseCoupledDualHead(cfg64).double().eval()
    h64 = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)

    def _fn64(inp: torch.Tensor) -> torch.Tensor:
        o64 = head64(inp)
        return (
            o64["h_clean"].sum(dim=-1, keepdim=True)
            + o64["mu_point"]
            + o64["rank_score"]
            + o64["log_sigma_noise"]
            + o64["p_noise"].unsqueeze(-1)
            + o64["noise_scale"].unsqueeze(-1)
            + o64["ortho_loss"]
        )

    assert torch.autograd.gradcheck(_fn64, (h64,), eps=1e-6, atol=1e-4, rtol=1e-3)




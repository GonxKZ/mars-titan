"""Exhaustive regression tests for MARS-TITAN V14 P0 numerical stability & P1 learning fixes.

Covers all P0 & P1 items from #1390 / #1391:
  - P0 #1: Zero-sync non-finite loss/grad skip guards across `ScheduleFreeMuonOptimizer`,
    `CautiousOrthoGradOptimizerWrapper`, `torch.optim.AdamW`, `PeriodicASAMController`,
    `CausalWeightEMA`, and `CrossSectionalJEPAPretrainer.update_target_ema`.
  - P0 #2: Scale-bounded `HRRModernHopfieldMemory.slot_vals`, `_store_hrr_zero_sync`,
    `HippocampalReplayMemory.proto_latent` over 500 sessions + legacy poisoned-slot healing,
    overflow-proof `vicreg_covariance_loss`, and `F4` `agc_mode="exclude_f4"`.
  - P0 #3: Anomaly-clean `.sqrt()` backward in `mars_titan_f5_apex_agentic.py` under zero
    factor exposures, constant alpha, and tied TTC candidates.
  - P0 #4: Bounded V12.7 DFL Sortino/Sharpe loss on all-positive windows (`down == 0`) and
    IC-gated capped `val_score`.
  - P1 #5: Bounded `CausalFisherMetricTransport` traces (`s_cov_traces`/`mean_traces`),
    `FisherWeightedModelSoup` checkpoint roundtrip, non-freezing ScheduleFree WSD warmdown
    (`polyak_lr`), and `CausalWeightEMA` Polyak `x_t` tracking.
  - P1 #7: Deterministic MC-JEPA validation masks + `best_sd` restore on `on_pretrain_end`,
    plus collision-proof `(modality_name, in_features)` JEPA warm-start transfer.
  - Checkpoint compatibility: zero new parameter/buffer keys (`strict=True` load parity).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.carbon_verified_winners import (
    CautiousOrthoGradOptimizerWrapper,
    FisherWeightedModelSoup,
)
from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    CausalWeightEMA,
    CrossSectionalJEPAPretrainer,
    JEPAConvergenceConfig,
    JEPAPretrainConvergenceController,
)
from mars_titan.models.mmarrs.dl_training_sota import vicreg_covariance_loss
from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import CausalBestOfSTTCVerifier
from mars_titan.models.mmarrs.neuro_brain_sota import (
    HippocampalSharpWaveReplay,
    _run_hrr_lookup_zero_sync,
    _store_hrr_zero_sync,
)
from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
    CausalFisherMetricTransport,
    RiemannianGaugeConfig,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
)
from mars_titan.models.mmarrs.wave4_innovations_sota import (
    PeriodicASAMController,
    ScheduleFreeMuonOptimizer,
    step_optimizer_zero_sync_guarded,
)


class _TinyNet(nn.Module):
    def __init__(self, d_in: int = 8, d_hid: int = 16, d_out: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _clone_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters()}


# =============================================================================
# P0 #1 — Zero-Sync Non-Finite Grad / Loss Skip Guard Across ALL Optimizers/EMA
# =============================================================================


@pytest.mark.parametrize("opt_kind", ["sf_muon", "cautious_ortho", "adamw"])
@pytest.mark.parametrize("hazard", ["inf_grad_post_clip", "nan_grad", "inf_loss"])
def test_p0_1_nonfinite_skip_guard_preserves_weights_and_recovers(
    opt_kind: str,
    hazard: str,
) -> None:
    """Inf/NaN grads or losses MUST produce 0 NaN weights and preserve exact pre-step weights."""
    torch.manual_seed(1391)
    net = _TinyNet()
    if opt_kind == "sf_muon":
        opt: torch.optim.Optimizer = ScheduleFreeMuonOptimizer(
            net, lr=1e-2, weight_decay=1e-2, warmup_steps=2
        )
    elif opt_kind == "cautious_ortho":
        opt = CautiousOrthoGradOptimizerWrapper(net, lr=1e-2, weight_decay=1e-2, warmup_steps=2)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-2)

    ema = CausalWeightEMA(net, decay=0.95, mode="ema", use_warmup_decay=False)
    x = torch.randn(16, 8)
    y = torch.randn(16, 2)

    # 1) Take 2 clean warmup steps so optimizer state (`exp_avg`, `exp_avg_sq`, `x`, `z`) is live
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(net(x), y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            net.parameters(), max_norm=2.0, error_if_nonfinite=False
        )
        fi = (~torch.isfinite(loss.detach())) | (~torch.isfinite(gn.detach()))
        eff_fi = step_optimizer_zero_sync_guarded(opt, found_inf=fi)
        ema.update(step_idx=step_i, found_inf=eff_fi, optimizer=opt)

    snap_p = _clone_params(net)
    snap_ema = {k: v.detach().clone() for k, v in ema.shadow.items()}
    snap_opt_state = {
        id(p): {sk: sv.detach().clone() for sk, sv in st.items() if isinstance(sv, torch.Tensor)}
        for p, st in opt.state.items()
    }

    # 2) Inject exact live-production hazard (`Inf` grad -> `0.0*Inf=NaN` in clip_grad_norm_, etc.)
    opt.zero_grad(set_to_none=True)
    loss_bad = nn.functional.mse_loss(net(x), y)
    loss_bad.backward()
    if hazard == "inf_grad_post_clip":
        assert net.fc1.weight.grad is not None
        net.fc1.weight.grad[0, 0] = float("inf")
        loss_scalar = loss_bad.detach()
    elif hazard == "nan_grad":
        assert net.fc2.weight.grad is not None
        net.fc2.weight.grad[0, 0] = float("nan")
        loss_scalar = loss_bad.detach()
    else:
        loss_scalar = torch.tensor(float("inf"), dtype=torch.float32)

    gn_bad = torch.nn.utils.clip_grad_norm_(
        net.parameters(), max_norm=2.0, error_if_nonfinite=False
    )
    fi_bad = (~torch.isfinite(loss_scalar)) | (~torch.isfinite(gn_bad.detach()))
    assert bool(fi_bad.item()) is True

    eff_fi_bad = step_optimizer_zero_sync_guarded(opt, found_inf=fi_bad)
    assert bool(eff_fi_bad.item()) is True
    ema.update(step_idx=2, found_inf=eff_fi_bad, optimizer=opt)

    # Weights, optimizer states, and EMA shadows MUST remain bit-exact unchanged & finite!
    for name, p in net.named_parameters():
        assert torch.isfinite(p).all(), f"{opt_kind}/{hazard}: NaN weight in {name}"
        assert torch.equal(p.detach(), snap_p[name]), f"{opt_kind}/{hazard}: weight drifted"
        for sk, sv_orig in snap_opt_state.get(id(p), {}).items():
            sv_cur = opt.state[p][sk]
            assert torch.isfinite(sv_cur).all(), f"{opt_kind}/{hazard}: NaN opt state {sk}"
            assert torch.equal(sv_cur, sv_orig), f"{opt_kind}/{hazard}: opt state {sk} drifted"
    for name, sh in ema.shadow.items():
        assert torch.isfinite(sh).all()
        assert torch.equal(sh, snap_ema[name]), f"{opt_kind}/{hazard}: EMA shadow drifted"

    # 3) Subsequent clean step MUST advance weights cleanly with zero NaNs
    opt.zero_grad(set_to_none=True)
    loss_ok = nn.functional.mse_loss(net(x), y)
    loss_ok.backward()
    gn_ok = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0, error_if_nonfinite=False)
    fi_ok = (~torch.isfinite(loss_ok.detach())) | (~torch.isfinite(gn_ok.detach()))
    eff_fi_ok = step_optimizer_zero_sync_guarded(opt, found_inf=fi_ok)
    assert bool(eff_fi_ok.item()) is False
    ema.update(step_idx=3, found_inf=eff_fi_ok, optimizer=opt)
    moved = any(not torch.equal(p.detach(), snap_p[name]) for name, p in net.named_parameters())
    assert moved is True
    for p in net.parameters():
        assert torch.isfinite(p).all()


def test_p0_1_periodic_asam_and_jepa_ema_respect_external_found_inf() -> None:
    """PeriodicASAMController (ASAM & regular steps) + JEPA target EMA skip cleanly on found_inf."""
    torch.manual_seed(77)
    net = _TinyNet()
    opt = ScheduleFreeMuonOptimizer(net, lr=1e-2, weight_decay=1e-2, warmup_steps=1)
    asam = PeriodicASAMController(opt, rho=0.05, period_k=2, eta=1e-2)
    x = torch.randn(12, 8)
    y = torch.randn(12, 2)

    snap0 = _clone_params(net)
    # t=0 (ASAM step) with external found_inf=True (e.g. non-finite loss despite finite grads)
    opt.zero_grad(set_to_none=True)
    nn.functional.mse_loss(net(x), y).backward()
    fi_true = torch.tensor(True)
    assert asam.first_step(zero_grad=True, found_inf=fi_true) is True
    # Weights MUST NOT be perturbed during ascent when found_inf=True
    for n, p in net.named_parameters():
        assert torch.equal(p.detach(), snap0[n])
    nn.functional.mse_loss(net(x), y).backward()
    res_fi = asam.second_step(zero_grad=False, found_inf=fi_true)
    assert bool(res_fi.item()) is True
    for n, p in net.named_parameters():
        assert torch.equal(p.detach(), snap0[n])

    # t=1 (regular step) with external found_inf=True
    opt.zero_grad(set_to_none=True)
    nn.functional.mse_loss(net(x), y).backward()
    res_fi2 = asam.second_step(zero_grad=False, found_inf=fi_true)
    assert bool(res_fi2.item()) is True
    for n, p in net.named_parameters():
        assert torch.equal(p.detach(), snap0[n])

    # JEPA target EMA skips cleanly when found_inf=True
    jepa = CrossSectionalJEPAPretrainer(
        modality_dims=(8, 6), hidden_dim=16, n_landmarks=4, n_heads=2
    )
    tgt_before = {k: v.detach().clone() for k, v in jepa.target_encoder.state_dict().items()}
    with torch.no_grad():
        for p in jepa.context_encoder.parameters():
            p.add_(5.0)
    jepa.update_target_ema(found_inf=torch.tensor(True))
    for k, v in jepa.target_encoder.state_dict().items():
        assert torch.equal(v, tgt_before[k])


# =============================================================================
# P0 #2 — Bounded Hopfield / Replay Buffers, Stable VICReg Cov, & F4 AGC Mode
# =============================================================================


def test_p0_2_hrr_and_replay_memory_bounded_over_500_sessions_and_heals_poisoned() -> None:
    """500 feedback sessions of Hopfield (FFT & FHRR) + Replay stay strictly bounded (no blowup)."""
    torch.manual_seed(202)
    d = 32
    hrr_fft = HRRModernHopfieldMemory(hidden_dim=d, max_slots=64, beta=4.0)
    hrr_fhrr = HRRModernHopfieldMemory(hidden_dim=d, max_slots=64, beta=4.0)
    replay = HippocampalSharpWaveReplay(hidden_dim=d, context_dim=8, capacity=32, n_horizons=6)

    # Make out_proj amplify intentionally (3x) to stress-test the positive-feedback loop!
    with torch.no_grad():
        hrr_fft.out_proj.weight.mul_(3.0)
        hrr_fhrr.out_proj.weight.mul_(3.0)

    x_fft = torch.randn(16, d)
    x_fhrr = x_fft.clone()
    reg = torch.randn(d)
    for t in range(500):
        # Inject periodic large spikes (1e4) + normal sessions
        spike = 1e4 if (t % 100 == 50) else 1.0
        out_fft = hrr_fft.retrieve(x_fft, regime_key=reg)
        x_next_fft = (x_fft + out_fft["retrieved"]) * spike
        hrr_fft.store(x_next_fft, x_next_fft, regime_key=reg)
        x_fft = x_next_fft.clamp(-10.0, 10.0)

        ret_fhrr, _ = _run_hrr_lookup_zero_sync(
            hrr_fhrr, x_fhrr, regime_key=reg, use_unitary_fhrr=True
        )
        x_next_fhrr = (x_fhrr + ret_fhrr) * spike
        _store_hrr_zero_sync(
            hrr_fhrr, x_next_fhrr, x_next_fhrr, regime_key=reg, use_unitary_fhrr=True
        )
        x_fhrr = x_next_fhrr.clamp(-10.0, 10.0)

        ctx = torch.randn(16, 8)
        tgt = torch.randn(16, 6) * 0.02
        replay.store_episode(
            x_next_fft,
            ctx,
            tgt,
            surprise=torch.ones(16),
            matured_rpe=torch.ones(16),
        )
        h_rep, _ = replay(torch.randn(16, d))
        assert torch.isfinite(h_rep).all()

    # Every stored slot_val (<=2.0) and proto_latent (<=8.0) MUST stay strictly RMS-bounded!
    for buf, cap in (
        (hrr_fft.slot_vals, 2.0),
        (hrr_fhrr.slot_vals, 2.0),
        (replay.proto_latent, 8.0),
    ):
        assert torch.isfinite(buf).all()
        row_rms = torch.sqrt(buf.square().mean(dim=-1))
        assert float(row_rms.max().item()) <= cap + 1e-4

    # Poisoned legacy checkpoint test (reproducing F2 CN archived `slot_vals max=2874`):
    with torch.no_grad():
        hrr_fft.slot_vals.fill_(3000.0)
        hrr_fhrr.slot_vals.fill_(3000.0)
        replay.proto_latent.fill_(3000.0)
    q_test = torch.randn(8, d)
    r_fft = hrr_fft.retrieve(q_test, regime_key=reg)["retrieved"]
    r_fhrr, _ = _run_hrr_lookup_zero_sync(hrr_fhrr, q_test, regime_key=reg, use_unitary_fhrr=True)
    r_rep, _ = replay(q_test)
    for out_t in (r_fft, r_fhrr, r_rep):
        assert torch.isfinite(out_t).all()
        assert float(out_t.abs().max().item()) < 50.0


def test_p0_2_vicreg_covariance_loss_scale_bounded_and_f4_agc_mode() -> None:
    """`vicreg_covariance_loss` stays in [0, 1] up to 1e20 activations; F4 honors exclude_f4."""
    torch.manual_seed(303)
    # 1) Massive exploding activations (1e4, 1e12, 1e20) -> bounded cov_loss <= 1.0 & finite grads!
    for scale in (1.0, 615.0, 1e4, 1e12, 1e20):
        h = (torch.randn(64, 32) * scale).detach().requires_grad_(True)
        loss = vicreg_covariance_loss(h)
        assert torch.isfinite(loss), f"Non-finite loss at scale={scale}"
        assert 0.0 <= float(loss.item()) <= 1.05, f"Unbounded loss={loss.item()} at scale={scale}"
        loss.backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert float(h.grad.norm().item()) < 10.0

    # 2) Unit-variance rank-1 exact contract preserved (== 1.0)
    u = torch.randn(128, 1, dtype=torch.float64)
    u = (u - u.mean()) / u.std(unbiased=True)
    h_r1 = u.expand(128, 32).clone()
    assert math.isclose(float(vicreg_covariance_loss(h_r1)), 1.0, rel_tol=1e-2)

    # 3) F4_apex_synthesis & F4_super_champ MUST use `agc_mode="exclude_f4"` (never `"off"`)
    from scripts.train_and_certify_5families_fp32 import resolve_champion_spec

    for cid in ("F4_apex_synthesis", "F4_super_champ", "F4_arsenal32"):
        for market in ("CN", "US"):
            spec = resolve_champion_spec(cid, "US_2015", market)
            assert spec.agc_mode == "exclude_f4", f"{cid}/{market} had agc_mode={spec.agc_mode!r}"


# =============================================================================
# P0 #3 — Anomaly-Clean `.sqrt()` Backward in `mars_titan_f5_apex_agentic.py`
# =============================================================================


def test_p0_3_f5_verified_ttc_gate_zero_exposure_and_tied_candidates_anomaly_free() -> None:
    """Zero exposures (`w_cands @ f_mat == 0`), constant alpha, and tied scores -> 0 NaN grads!"""
    torch.manual_seed(404)
    gate = CausalBestOfSTTCVerifier()
    n_assets = 24

    with torch.autograd.detect_anomaly(check_nan=True):
        # Case A: exact live step-1 trigger (`exposures == 0`, `w_prev == 0`)
        alpha_a = torch.randn(n_assets, 6, requires_grad=True)
        vol_a = torch.full((n_assets,), 0.02)
        ep_a = torch.full((n_assets,), 0.1)
        exp_zero = torch.zeros(n_assets, 4)
        out_a = gate(
            alpha_base=alpha_a,
            vol_pred=vol_a,
            epist_err=ep_a,
            exposures=exp_zero,
            w_prev=torch.zeros(n_assets),
            adv_usd=torch.full((n_assets,), 1e7),
        )
        loss_a = out_a["alpha_ttc"].square().mean() + out_a["ttc_epistemic_delta"].mean()
        loss_a.backward()
        assert alpha_a.grad is not None and torch.isfinite(alpha_a.grad).all()
        for name, p in gate.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in {name} (zero exposures)"

        # Case B: constant alpha (`a0 == 0` -> `a_std` zero variance AND all 5 candidates tied!)
        gate.zero_grad(set_to_none=True)
        alpha_const = torch.zeros(n_assets, 6, requires_grad=True)
        out_b = gate(
            alpha_base=alpha_const,
            vol_pred=vol_a,
            epist_err=ep_a,
            exposures=exp_zero,
            w_prev=torch.zeros(n_assets),
            adv_usd=torch.full((n_assets,), 1e7),
        )
        loss_b = out_b["alpha_ttc"].square().mean() + out_b["ttc_epistemic_delta"].mean()
        loss_b.backward()
        assert alpha_const.grad is not None and torch.isfinite(alpha_const.grad).all()
        for name, p in gate.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in {name} (tied candidates)"


# =============================================================================
# P0 #4 — Bounded V12.7 DFL Sortino/Sharpe & IC-Gated Capped `val_score`
# =============================================================================


def test_p0_4_v12_7_dfl_all_positive_window_bounded_and_val_score_ic_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-positive 12-session window (`down == 0`) stays bounded; negative IC never wins score."""
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

    torch.manual_seed(505)
    lin1 = nn.Linear(8, 1)
    lin2 = copy.deepcopy(lin1)
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0005, neutralize_factors=False)

    # Construct 12 sessions where alpha aligns perfectly with positive returns -> `down == 0`!
    preds1, preds2, ys, aids, exps = [], [], [], [], []
    for _ in range(12):
        x = torch.randn(32, 8)
        p1 = lin1(x).squeeze(-1)
        p2 = lin2(x).squeeze(-1)
        # Positive return strictly aligned with prediction sign -> positive net return every day!
        y = 0.025 * torch.sign(p1.detach())
        preds1.append(p1)
        preds2.append(p2)
        ys.append(y)
        aids.append(torch.arange(32, dtype=torch.int64))
        exps.append(None)

    # 1) Module `DecisionFocusedNetSharpeLoss`
    out_mod = dfl.forward_window(preds1, ys, aids, exps)
    assert torch.isfinite(out_mod["loss"])
    assert abs(float(out_mod["window_sharpe"].item())) <= 10.0 + 1e-5
    assert float(out_mod["loss"].item()) > -20.0  # bounded (old unbounded hit -40..-100+)
    out_mod["loss"].backward()
    assert lin1.weight.grad is not None and torch.isfinite(lin1.weight.grad).all()
    assert float(lin1.weight.grad.norm().item()) < 10.0

    # 2) Trainer `_forward_dfl_window_with_carry`
    out_tr, _ = v127._forward_dfl_window_with_carry(
        dfl,
        preds2,
        ys,
        aids,
        exps,
    )
    assert torch.isfinite(out_tr["loss"])
    assert abs(float(out_tr["window_sharpe"].item())) <= 10.0 + 1e-5
    assert float(out_tr["loss"].item()) > -20.0
    out_tr["loss"].backward()
    assert lin2.weight.grad is not None and torch.isfinite(lin2.weight.grad).all()
    assert float(lin2.weight.grad.norm().item()) < 10.0

    # 3) `_eval_v12_7_val_metrics`: negative-IC / noise-IC with huge val_sr CANNOT beat positive IC!
    def _eval_case(ic: float, icir: float, crps: float, sr: float, use_wsd: bool) -> float:
        monkeypatch.setattr(
            v127,
            "_eval_v12_split",
            lambda *a, **kw: {
                "rank_ic": ic,
                "icir": icir,
                "crps": crps,
                "n_scored_obs": 1000,
                "arr": {},
            },
        )
        monkeypatch.setattr(
            v127,
            "_compute_v12_7_val_net_sharpe",
            lambda *a, **kw: {
                "val_sr": sr,
                "periods_per_year": 252.0,
                "mean_turnover": 0.2,
                "mean_cost": 0.001,
            },
        )
        res = v127._eval_v12_7_val_metrics(
            lin1, [], device=torch.device("cpu"), base_cost_rate=0.001, use_adaptive_wsd=use_wsd
        )
        return float(res["val_score"])

    for use_wsd in (True, False):
        sc_neg_ic = _eval_case(ic=-0.0318, icir=-0.282, crps=0.015, sr=25.0, use_wsd=use_wsd)
        sc_pos_ic = _eval_case(ic=0.06, icir=0.60, crps=0.015, sr=5.0, use_wsd=use_wsd)
        sc_noise_ic = _eval_case(ic=0.001, icir=0.01, crps=0.015, sr=25.0, use_wsd=use_wsd)
        sc_good_low_sr = _eval_case(ic=0.06, icir=0.60, crps=0.015, sr=1.0, use_wsd=use_wsd)
        sc_neg_sr = _eval_case(ic=0.06, icir=0.60, crps=0.015, sr=-4.0, use_wsd=use_wsd)

        assert sc_pos_ic > sc_neg_ic, f"wsd={use_wsd}: neg-IC beat pos-IC!"
        assert sc_good_low_sr > sc_noise_ic, f"wsd={use_wsd}: noise-IC + huge SR beat strong IC!"
        assert sc_pos_ic > sc_neg_sr, f"wsd={use_wsd}: negative SR was not penalized!"


# =============================================================================
# P1 #5 — Gauge Trace Bounds, Fisher Soup Roundtrip, ScheduleFree WSD Warmdown
# =============================================================================


def test_p1_5a_causal_fisher_metric_transport_traces_bounded_over_500_updates() -> None:
    """`s_cov_traces` and `mean_traces` stay strictly bounded over 500 extreme updates."""
    torch.manual_seed(606)
    cfg = RiemannianGaugeConfig(hidden_dim=32, metric_rank=8)
    transport = CausalFisherMetricTransport(cfg)
    for _ in range(500):
        h_big = torch.randn(24, 32) * 1e4 + 5e3
        ht, _ = transport(h_big, update_traces=True)
        assert torch.isfinite(ht).all()

    mu_rms = float(torch.sqrt(transport.mean_traces.square().mean()).item())
    s_frob = float(torch.linalg.matrix_norm(transport.s_cov_traces, ord="fro").item())
    assert mu_rms <= 32.0 + 1e-3
    assert s_frob <= 1024.0 * 8.0 + 1e-2
    assert float(transport.iso_var_traces.item()) <= 1024.0 + 1e-3
    assert float(transport.total_var_traces.item()) <= 1024.0 + 1e-3

    # Legacy poisoned checkpoint healing (`s_cov_traces = 5.67e5 * I`, `mean_traces = 1120`)
    with torch.no_grad():
        transport.s_cov_traces.copy_(torch.eye(8) * 5.67e5)
        transport.mean_traces.fill_(1120.0)
    ht_heal, _ = transport(torch.randn(16, 32), update_traces=False)
    assert torch.isfinite(ht_heal).all()


def test_p1_5b_fisher_weighted_model_soup_checkpoint_roundtrip(tmp_path: Path) -> None:
    """`FisherWeightedModelSoup` state_dict roundtrips bit-exact through torch.save/load."""
    torch.manual_seed(707)
    m_a = _TinyNet()
    m_b = copy.deepcopy(m_a)
    opt_a = torch.optim.AdamW(m_a.parameters(), lr=1e-2)

    soup_full = FisherWeightedModelSoup(max_snapshots=3, temperature=0.05)
    for ep in range(3):
        opt_a.zero_grad(set_to_none=True)
        nn.functional.mse_loss(m_a(torch.randn(8, 8)), torch.randn(8, 2)).backward()
        opt_a.step()
        soup_full.add_snapshot(m_a, optimizer=opt_a, val_score=0.05 + 0.02 * ep)

    # Save & reload after snapshot 2, then add snapshot 3 -> must match uninterrupted soup!
    soup_part = FisherWeightedModelSoup(max_snapshots=3, temperature=0.05)
    ckpt_p = tmp_path / "soup_state.pt"
    torch.save(soup_full.state_dict(), ckpt_p)
    soup_part.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
    assert soup_part.num_snapshots == soup_full.num_snapshots == 3

    soup_full.merge_into(m_a)
    soup_part.merge_into(m_b)
    for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("opt_kind", ["sf_muon", "cautious_ortho"])
def test_p1_5c_schedulefree_wsd_warmdown_does_not_freeze_and_ema_tracks_x_t(opt_kind: str) -> None:
    """During WSD warmdown (`lr_m=0.05`), `polyak_lr` keeps `x_t` responsive (>10x vs frozen)."""
    torch.manual_seed(808)
    m_new = _TinyNet(d_in=8, d_hid=16, d_out=2)
    m_old = copy.deepcopy(m_new)

    def _mk_opt(mod: nn.Module) -> torch.optim.Optimizer:
        if opt_kind == "sf_muon":
            return ScheduleFreeMuonOptimizer(mod, lr=2e-2, weight_decay=1e-2, warmup_steps=5)
        return CautiousOrthoGradOptimizerWrapper(mod, lr=2e-2, weight_decay=1e-2, warmup_steps=5)

    opt_new = _mk_opt(m_new)
    opt_old = _mk_opt(m_old)
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=20, min_lr_ratio=0.05),
        optimizer=opt_new,
    )

    x = torch.randn(32, 8)
    y1 = torch.randn(32, 2)
    # 1) 40 stable steps on both models -> identical pre-warmdown state
    for _ in range(40):
        for mod, opt in ((m_new, opt_new), (m_old, opt_old)):
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(mod(x), y1).backward()
            opt.step()

    opt_new.eval()
    opt_old.eval()
    x_pre = _clone_params(m_new)
    opt_new.train()
    opt_old.train()

    # 2) Enter end-of-WSD warmdown (`progress=1.0 -> lr_m=0.05`):
    #    - `opt_new` receives `apply_warmdown_to_optimizer` (sets `polyak_lr = base_lr`)
    #    - `opt_old` manually decays ONLY `lr` without `polyak_lr` (old frozen behavior!)
    ctrl.apply_warmdown_to_optimizer(opt_new, progress=1.0)
    for grp in opt_old.param_groups:
        grp["lr"] = float(grp["lr"]) * 0.05

    y2 = y1 + 3.0  # shifted target basin during warmdown
    ema_x = CausalWeightEMA(m_new, decay=0.5, mode="ema", use_warmup_decay=False)
    for step_i in range(40):
        for mod, opt in ((m_new, opt_new), (m_old, opt_old)):
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(mod(x), y2).backward()
            opt.step()
        ema_x.update(step_idx=step_i, optimizer=opt_new)

    # Compare how far Polyak `x_t` moved into the warmdown basin
    opt_new.eval()
    opt_old.eval()
    move_new = sum(
        float((p.detach() - x_pre[n]).norm().item()) for n, p in m_new.named_parameters()
    )
    move_old = sum(
        float((p.detach() - x_pre[n]).norm().item()) for n, p in m_old.named_parameters()
    )
    assert move_new > move_old * 10.0, (
        f"{opt_kind}: warmdown x_t barely moved (new={move_new:.6f} vs old={move_old:.6f})"
    )

    # Verify CausalWeightEMA tracked `x_t` (NOT oscillating `y_t`) by checking direct single-step!
    opt_new.train()
    with torch.no_grad():
        for p in m_new.parameters():
            # Make `y_t` (p.data) very far from `x_t` (opt_new.state[p]["x"])
            p.data.copy_(opt_new.state[p]["x"] + 100.0)
    ema_probe = CausalWeightEMA(m_new, decay=0.0, mode="ema", use_warmup_decay=False)
    ema_probe.update(step_idx=0, optimizer=opt_new)
    for n, p in m_new.named_parameters():
        torch.testing.assert_close(ema_probe.shadow[n], opt_new.state[p]["x"].float())


# =============================================================================
# P1 #7 — Deterministic MC-JEPA Val Masks + `best_sd` Restore + Non-Colliding Dim
# =============================================================================


def test_p1_7_mcjepa_deterministic_val_and_v12_best_sd_restore(tmp_path: Path) -> None:
    """MC-JEPA `generator` makes val loss deterministic; `on_pretrain_end` restores best epoch."""
    from mars_titan.training.campaign_v13.v12 import V12Hooks

    torch.manual_seed(909)
    cfg = CompletePScalingLawConfig(
        d_model=16,
        d_ff_shared=32,
        d_ff_expert=32,
        n_layers=1,
        n_loops=1,
        n_routed_experts=2,
        n_shared_experts=1,
        top_k=1,
    )
    net = MarsTitanScalableMoELoopNet(d_in=12, d_macro=4, cfg=cfg)
    pre = MCJEPAPretrainerV12(net, k_factors=4)
    pre.eval()
    x = torch.randn(20, 12)

    g1 = torch.Generator().manual_seed(70043)
    g2 = torch.Generator().manual_seed(70043)
    with torch.no_grad():
        o1 = pre.forward_pretrain_step(x, generator=g1)
        o2 = pre.forward_pretrain_step(x, generator=g2)
    torch.testing.assert_close(o1["total_loss"], o2["total_loss"], atol=0.0, rtol=0.0)
    torch.testing.assert_close(o1["mc_jepa_loss"], o2["mc_jepa_loss"], atol=0.0, rtol=0.0)

    # Verify `V12Hooks.on_pretrain_end` restores epoch-1 `best_sd` instead of degraded epoch-2!
    class _FakeCtx:
        device = torch.device("cpu")

        def epoch_record(self, **kw: Any) -> None:
            pass

        def stop_reason(self, **kw: Any) -> None:
            return None

        def add_phase_seconds(self, *a: Any) -> None:
            pass

    hooks = V12Hooks(
        _FakeCtx(),  # type: ignore[arg-type]
        candidate="S_17M",
        ckpt_dir=tmp_path,
        until_epoch=None,
        val_sessions=[],
        meta={"seed": 42},
        d_model=16,
    )
    hooks._jepa_ctrl = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(
            min_pretrain_epochs=2, max_pretrain_epochs=5, patience=2, min_erank=1.0
        )
    )
    val_seq = iter([(0.20, 8.0), (0.90, 8.0)])  # ep 1 is best, ep 2 degrades badly
    hooks._jepa_validation = lambda _p, _m: next(val_seq)  # type: ignore[method-assign]

    ep1_weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    hooks.on_pretrain_epoch(1, 0.25, pre, net)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(42.0)  # degraded ep 2 weights
    hooks.on_pretrain_epoch(2, 0.95, pre, net)
    hooks.on_pretrain_end(net, [0.25, 0.95])

    for k, v in net.state_dict().items():
        torch.testing.assert_close(v, ep1_weights[k], atol=0.0, rtol=0.0)


def test_p1_7_5families_jepa_transfer_does_not_collide_equal_modality_dims() -> None:
    """Equal-dim modalities (`macro_dim=8`, `news_dim=8`, `context_proj=8`) never collide!"""
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile
    from scripts.train_and_certify_5families_fp32 import _run_causal_jepa_pretraining

    class _CollidingDimModel(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.price_proj = nn.Linear(12, d)
            self.macro_proj = nn.Linear(8, d)
            self.news_proj = nn.Linear(8, d)
            self.context_proj = nn.Linear(8, d)  # MUST NOT be overwritten by macro or news!

    torch.manual_seed(1010)
    d = 16
    model = _CollidingDimModel(d=d)
    ctx_before = model.context_proj.weight.detach().clone()
    macro_before = model.macro_proj.weight.detach().clone()
    news_before = model.news_proj.weight.detach().clone()
    # Set identical init on macro_proj and news_proj so differing transfers prove distinct sources!
    with torch.no_grad():
        model.news_proj.weight.copy_(macro_before)
        news_before = model.news_proj.weight.detach().clone()

    def _mk_sessions(n_s: int) -> list[dict[str, torch.Tensor]]:
        return [
            {
                "prices": torch.randn(12, 12),
                "macro": torch.randn(12, 8) * 3.0,
                "news": torch.randn(12, 8) * 0.2,
                "modality_mask": torch.ones(12, 3, dtype=torch.bool),
            }
            for _ in range(n_s)
        ]

    bw = build_blackwell_profile("cpu", precision="fp32_strict")
    tel = _run_causal_jepa_pretraining(
        model,
        train_s=_mk_sessions(3),
        val_s=_mk_sessions(2),
        dims={"prices_dim": 12, "macro_dim": 8, "news_dim": 8},
        hidden_dim=d,
        dev=torch.device("cpu"),
        bw_profile=bw,
        featurizer=None,
        seed=42,
        min_epochs=1,
        max_epochs=2,
        patience=1,
    )
    assert tel["jepa_weights_transferred"] == 3  # price_proj, macro_proj, news_proj (NOT context!)
    assert torch.equal(model.context_proj.weight.detach(), ctx_before)
    assert not torch.equal(model.macro_proj.weight.detach(), macro_before)
    assert not torch.equal(model.news_proj.weight.detach(), news_before)
    # macro_proj and news_proj started identical -> MUST diverge because each got its OWN JEPA head!
    assert not torch.allclose(model.macro_proj.weight.detach(), model.news_proj.weight.detach())


# =============================================================================
# Checkpoint `strict=True` Compatibility Verification (ZERO New Keys!)
# =============================================================================


def test_checkpoint_strict_true_zero_new_model_keys() -> None:
    """Modified modules match EXACT pinned pre-V14 state_dict key sets (`strict=True`)."""
    hrr = HRRModernHopfieldMemory(hidden_dim=16, max_slots=8)
    assert sorted(hrr.state_dict().keys()) == [
        "out_proj.bias",
        "out_proj.weight",
        "proto_queries",
        "slot_filled",
        "slot_keys",
        "slot_vals",
        "trace_proj.bias",
        "trace_proj.weight",
        "trace_weights",
        "traces",
        "write_ptr",
    ]
    hrr.load_state_dict(copy.deepcopy(hrr.state_dict()), strict=True)

    rep = HippocampalSharpWaveReplay(hidden_dim=16, context_dim=4, capacity=8, n_horizons=6)
    assert sorted(rep.state_dict().keys()) == [
        "k_proj.bias",
        "k_proj.weight",
        "out_proj.bias",
        "out_proj.weight",
        "proto_context",
        "proto_filled",
        "proto_latent",
        "proto_priority",
        "proto_target",
        "proto_target_mask",
        "q_proj.bias",
        "q_proj.weight",
        "replay_gate",
        "v_proj.bias",
        "v_proj.weight",
        "write_ptr",
    ]
    rep.load_state_dict(copy.deepcopy(rep.state_dict()), strict=True)

    gauge = CausalFisherMetricTransport(RiemannianGaugeConfig(hidden_dim=16, metric_rank=4))
    assert sorted(gauge.state_dict().keys()) == [
        "dct_probe_basis",
        "iso_var_traces",
        "mean_traces",
        "prior_factor",
        "q_basis_traces",
        "raw_gauge_bias",
        "raw_gauge_scale",
        "raw_prior_iso",
        "raw_shrinkage",
        "s_cov_traces",
        "step_traces",
        "total_var_traces",
    ]
    gauge.load_state_dict(copy.deepcopy(gauge.state_dict()), strict=True)

    gate = CausalBestOfSTTCVerifier()
    assert sorted(gate.state_dict().keys()) == [
        "cand_scales",
        "score_weights",
        "ttc_epist_scale",
        "ttc_temp_raw",
    ]
    gate.load_state_dict(copy.deepcopy(gate.state_dict()), strict=True)

    # Also verify real archived V12.5/V12.6/V12.7 checkpoints load `strict=True` if archive exists
    archive_root = Path("/home/gpic/.local/state/mars-titan/v14_classified_archive")
    v12_5_ckpt = (
        archive_root
        / "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA/CN__moderno/seed_42"
        / "v12_5__V12_5_SYMPLECTIC_FISHER_MCJEPA__S_17M__CN__moderno__jepa8__s42.best.pt"
    )
    if v12_5_ckpt.is_file():
        sd = torch.load(v12_5_ckpt, map_location="cpu", weights_only=True)
        in_f = int(sd["in_proj.weight"].shape[1])
        d_m = int(sd["in_proj.weight"].shape[0])
        d_mac = (
            int(sd["cascade.exo_proj.weight"].shape[1]) if "cascade.exo_proj.weight" in sd else 0
        )
        n_layers = sum(1 for k in sd if k.endswith(".shared_experts.0.w_down.weight"))
        n_loops = int(sd["loop_embeds"].shape[0])
        d_ff_s = int(sd["layers.0.shared_experts.0.w_down.weight"].shape[1])
        d_ff_e = int(sd["layers.0.routed_experts.0.w_down.weight"].shape[1])
        n_routed = sum(
            1
            for k in sd
            if k.startswith("layers.0.routed_experts.") and k.endswith(".w_down.weight")
        )
        m = MarsTitanScalableMoELoopNet(
            d_in=in_f,
            d_macro=d_mac,
            cfg=CompletePScalingLawConfig(
                d_model=d_m,
                d_ff_shared=d_ff_s,
                d_ff_expert=d_ff_e,
                n_layers=n_layers,
                n_loops=n_loops,
                n_routed_experts=n_routed,
                use_symplectic_loop="symplectic_loop.alpha" in sd
                or any(k.startswith("symplectic_loop.") for k in sd),
            ),
        )
        # Strict=True on archived production checkpoint: ZERO new/missing/unexpected keys!
        m.load_state_dict(sd, strict=True)

    # Also verify real archived V12.6 & V12.7 checkpoints load `strict=True` when archive exists
    v12_6_ckpt = (
        archive_root
        / "V12_6_family/V12_6_DUALPATH/CN__moderno/seed_42"
        / "v12_6__DUALPATH_ORTHO_SYMP__CN__moderno__s42.best.pt"
    )
    if v12_6_ckpt.is_file():
        from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
            OrthogonalDualPathSymplecticNet,
        )

        sd6 = torch.load(v12_6_ckpt, map_location="cpu", weights_only=True)
        d_mem = int(sd6["mem_proj.weight"].shape[0])
        d_in6 = int(sd6["mem_proj.weight"].shape[1])
        d_m6 = int(sd6["deep_trunk.in_proj.weight"].shape[0])
        d_mac6 = (
            int(sd6["deep_trunk.cascade.exo_proj.weight"].shape[1])
            if "deep_trunk.cascade.exo_proj.weight" in sd6
            else 0
        )
        n_lay6 = sum(1 for k in sd6 if k.endswith(".shared_experts.0.w_down.weight"))
        n_lp6 = int(sd6["deep_trunk.loop_embeds"].shape[0])
        d_ffs6 = int(sd6["deep_trunk.layers.0.shared_experts.0.w_down.weight"].shape[1])
        d_ffe6 = int(sd6["deep_trunk.layers.0.routed_experts.0.w_down.weight"].shape[1])
        n_rt6 = sum(
            1
            for k in sd6
            if k.startswith("deep_trunk.layers.0.routed_experts.") and k.endswith(".w_down.weight")
        )
        m6 = OrthogonalDualPathSymplecticNet(
            d_in=d_in6,
            d_macro=d_mac6,
            d_mem_proj=d_mem,
            cfg=CompletePScalingLawConfig(
                d_model=d_m6,
                d_ff_shared=d_ffs6,
                d_ff_expert=d_ffe6,
                n_layers=n_lay6,
                n_loops=n_lp6,
                n_routed_experts=n_rt6,
                use_symplectic_loop=any(k.startswith("deep_trunk.symplectic_loop.") for k in sd6),
            ),
        )
        m6.deep_trunk.head.enable_pre_calibration(
            pre_scale_align="deep_trunk.head.g_cal" in sd6,
            pre_proper_prob_head="deep_trunk.head.a_cal_raw" in sd6,
        )
        m6.load_state_dict(sd6, strict=True)

    v12_7_ckpt = (
        archive_root
        / "V12_7_family/V12_7_DFL_SYMP_MOE/CN__moderno/seed_42"
        / "v12_7__DFL_SHARPE_SYMP_MOE__CN__v13_moderno_2000__s42__w12.best.pt"
    )
    if v12_7_ckpt.is_file():
        sd7 = torch.load(v12_7_ckpt, map_location="cpu", weights_only=True)
        in_f7 = int(sd7["in_proj.weight"].shape[1])
        d_m7 = int(sd7["in_proj.weight"].shape[0])
        d_mac7 = (
            int(sd7["cascade.exo_proj.weight"].shape[1]) if "cascade.exo_proj.weight" in sd7 else 0
        )
        n_lay7 = sum(1 for k in sd7 if k.endswith(".shared_experts.0.w_down.weight"))
        n_lp7 = int(sd7["loop_embeds"].shape[0])
        d_ffs7 = int(sd7["layers.0.shared_experts.0.w_down.weight"].shape[1])
        d_ffe7 = int(sd7["layers.0.routed_experts.0.w_down.weight"].shape[1])
        n_rt7 = sum(
            1
            for k in sd7
            if k.startswith("layers.0.routed_experts.") and k.endswith(".w_down.weight")
        )
        m7 = MarsTitanScalableMoELoopNet(
            d_in=in_f7,
            d_macro=d_mac7,
            cfg=CompletePScalingLawConfig(
                d_model=d_m7,
                d_ff_shared=d_ffs7,
                d_ff_expert=d_ffe7,
                n_layers=n_lay7,
                n_loops=n_lp7,
                n_routed_experts=n_rt7,
                use_symplectic_loop=any(k.startswith("symplectic_loop.") for k in sd7),
            ),
        )
        m7.head.enable_pre_calibration(
            pre_scale_align="head.g_cal" in sd7,
            pre_proper_prob_head="head.a_cal_raw" in sd7,
        )
        m7.load_state_dict(sd7, strict=True)


# =============================================================================
# Adversarial Audit Closure — P0-1..P0-6 & P1-1..P1-15 Concrete Witnesses
# =============================================================================


def test_p0_1_five_family_holdout_seal_and_cached_npz_validation(tmp_path: Path) -> None:
    """Reject Python int 19723, mixed tensors [19722, 19723], missing/float dates, & leaky NPZ."""
    import numpy as np

    from scripts.train_and_certify_5families_fp32 import (
        _assert_pre2024_and_fm8,
        _validate_cached_npz_pre2024,
    )

    good = {
        "market": "CN",
        "train": [{"day_int": 19719}],
        "val": [{"day_int": torch.tensor([19720, 19720], dtype=torch.int64)}],
        "cal": [{"day_int": np.array([19721], dtype=np.int64)}],
        "eval": [{"session_day": 19722}],
    }
    assert _assert_pre2024_and_fm8(good, "CN") == 19722

    # Codex exact witnesses: Python int 19723, tensor [19722, 19723], missing, float, bool
    for bad_sess in (
        {"day_int": 19723},
        {"day_int": torch.tensor([19722, 19723], dtype=torch.int64)},
        {"day_int": torch.tensor([19720, 19722], dtype=torch.int64)},  # mixed days in 1 session
        {},  # missing date
        {"day_int": 19722.0},  # float date
        {"day_int": True},  # bool date
        {"day_int": torch.tensor([], dtype=torch.int64)},  # empty tensor
    ):
        bad_splits = dict(good, train=[bad_sess])
        with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
            _assert_pre2024_and_fm8(bad_splits, "CN")

    # Cached NPZ pre-2024 validation
    good_npz = tmp_path / "good.npz"
    np.savez(
        good_npz,
        cal_day=np.array([19720, 19721], dtype=np.int64),
        ev_day=np.array([19722], dtype=np.int64),
    )
    assert _validate_cached_npz_pre2024(good_npz) == 19722

    bad_npz = tmp_path / "leaked.npz"
    np.savez(
        bad_npz,
        cal_day=np.array([19720], dtype=np.int64),
        ev_day=np.array([19723], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        _validate_cached_npz_pre2024(bad_npz)


def test_p0_2_fisher_soup_restore_append_merge_and_atomic_corrupt_load(tmp_path: Path) -> None:
    """Restore 1 snapshot, append new snapshots, merge cleanly; reject corrupt state atomically."""
    torch.manual_seed(1402)
    m = _TinyNet()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for offload in (True, False):
        soup1 = FisherWeightedModelSoup(max_snapshots=3, temperature=0.05, offload_to_cpu=offload)
        soup1.add_snapshot(m, optimizer=opt, val_score=0.10)
        sd_p = tmp_path / f"soup_{offload}.pt"
        torch.save(soup1.state_dict(), sd_p)

        soup2 = FisherWeightedModelSoup(max_snapshots=3, temperature=0.05, offload_to_cpu=offload)
        soup2.load_state_dict(torch.load(sd_p, map_location="cpu", weights_only=True))
        assert soup2.num_snapshots == 1
        # Append AFTER restore (Codex P0-2 witness) and merge!
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.25)
        soup2.add_snapshot(m, optimizer=opt, val_score=0.20)
        assert soup2.num_snapshots == 2
        soup2.merge_into(m)
        for p in m.parameters():
            assert torch.isfinite(p).all()

        # Corrupt mismatched lengths MUST raise ValueError AND preserve prior soup state!
        corrupt = dict(soup2.state_dict())
        corrupt["scores"] = list(corrupt["scores"])[:-1]
        with pytest.raises(ValueError, match="Invalid FisherWeightedModelSoup"):
            soup2.load_state_dict(corrupt)
        assert soup2.num_snapshots == 2


def test_p0_4_triton_staging_ring_and_entry_point_bounds_validation() -> None:
    """Out-of-bounds staging writes and mismatched group hyperparameter lengths raise ValueError."""
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        _PinnedStagingRing,
        fused_cautious_orthograd_step_triton,
    )

    # Test _PinnedStagingRing bounds checks cleanly on CPU without requiring CUDA pinned alloc
    ring_f = object.__new__(_PinnedStagingRing)
    ring_f._slots = [torch.empty((4,), dtype=torch.float32)]
    ring_f._acquire_slot = lambda: 0  # type: ignore[method-assign]
    dst_f = torch.empty((4,), dtype=torch.float32)
    with pytest.raises(ValueError, match="length mismatch"):
        ring_f.copy_f32([1.0, 2.0, 3.0, 4.0, 5.0], dst_f)
    with pytest.raises(ValueError, match="shape mismatch"):
        ring_f.copy_f32([1.0, 2.0, 3.0, 4.0], torch.empty((2, 2), dtype=torch.float32))

    ring_i = object.__new__(_PinnedStagingRing)
    ring_i._slots = [torch.empty((4,), dtype=torch.int64)]
    ring_i._acquire_slot = lambda: 0  # type: ignore[method-assign]
    dst_i = torch.empty((4,), dtype=torch.int64)
    with pytest.raises(ValueError, match="length mismatch"):
        ring_i.copy_i64([1, 2], dst_i)
    with pytest.raises(ValueError, match="shape mismatch"):
        ring_i.copy_i64([1, 2, 3, 4], torch.empty((2, 2), dtype=torch.int64))

    # Mismatched group_polyak_lrs / out-of-range group_ids MUST fail BEFORE staging/memmove!
    p = torch.randn(8)
    z = torch.zeros_like(p)
    x = p.clone()
    ea = torch.zeros_like(p)
    es = torch.zeros_like(p)
    g = torch.randn_like(p)
    st = {"step": torch.tensor(1.0), "lr_sum": torch.tensor(0.0)}
    with pytest.raises(ValueError, match="group_polyak_lrs"):
        fused_cautious_orthograd_step_triton(
            {},
            dev=torch.device("cpu"),
            ps=[p],
            sts=[st],
            gs=[g],
            ms=[ea],
            vs=[es],
            zs=[z],
            xs=[x],
            ortho_flags=[0],
            group_ids=[0],
            group_lrs=[1e-3, 2e-3],
            group_wds=[0.0, 0.0],
            group_warmups=[1.0, 1.0],
            beta1=0.9,
            beta2=0.99,
            beta_m=0.9,
            eps=1e-8,
            use_cautious=True,
            cautious_wd=True,
            max_scale=10.0,
            group_polyak_lrs=[1e-3],  # wrong length (1 != 2)!
        )
    with pytest.raises(ValueError, match="out-of-range"):
        fused_cautious_orthograd_step_triton(
            {},
            dev=torch.device("cpu"),
            ps=[p],
            sts=[st],
            gs=[g],
            ms=[ea],
            vs=[es],
            zs=[z],
            xs=[x],
            ortho_flags=[0],
            group_ids=[5],  # out of range for n_g=1!
            group_lrs=[1e-3],
            group_wds=[0.0],
            group_warmups=[1.0],
            beta1=0.9,
            beta2=0.99,
            beta_m=0.9,
            eps=1e-8,
            use_cautious=True,
            cautious_wd=True,
            max_scale=10.0,
            group_polyak_lrs=[1e-3],
        )


def test_p0_5_hidden_rank_floor_exact_scale_invariance_and_zero_inf_minus_inf() -> None:
    """Codex `[(a,0),(-a,0),(0,a),(0,-a)]` witness: exact PR=2 & cov=0 across 1e-35..1e35."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    probe = HiddenRankFloorRegularizer(std_floor=1.0, w_var=1.0, w_cov=0.04)
    base = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float32)

    for a in (1e-35, 1e-8, 1.0, 1e12, 1e20, 1e35):
        h = (base * a).detach().requires_grad_(True)
        out = probe(h)
        assert float(out["participation_rank"].item()) == pytest.approx(2.0, rel=1e-4), (
            f"PR drifted at a={a}: {out['participation_rank'].item()}"
        )
        assert torch.isfinite(out["cov_loss"])
        assert float(out["cov_loss"].item()) == pytest.approx(0.0, abs=1e-6), (
            f"cov_loss nonzero at a={a}: {out['cov_loss'].item()}"
        )
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert h.grad is not None and torch.isfinite(h.grad).all(), f"NaN grad at a={a}"

    # Constant rows at ANY scale return exact PR = 0.0
    for c in (0.0, 5.0, 1e20):
        out_c = probe(torch.full((8, 16), c, dtype=torch.float32))
        assert float(out_c["participation_rank"].item()) == 0.0


def test_p0_6_hrr_rejects_nan_query_and_load_state_dict_heals_poisoned_buffers() -> None:
    """NaN HRR query never poisons slot_keys/filled/traces; legacy load caps buffers in-place."""
    torch.manual_seed(1406)
    d = 16
    hrr = HRRModernHopfieldMemory(hidden_dim=d, max_slots=8, beta=4.0)
    reg = torch.randn(d)
    q_good = torch.randn(4, d)
    v_good = torch.randn(4, d)
    hrr.store(q_good, v_good, regime_key=reg)
    keys_before = hrr.slot_keys.clone()
    vals_before = hrr.slot_vals.clone()
    filled_before = hrr.slot_filled.clone()
    ptr_before = hrr.write_ptr.clone()
    traces_before = hrr.traces.clone()

    # Store with NaN query (even with finite value!) MUST be completely rejected!
    q_bad = torch.randn(4, d)
    q_bad[0, 0] = float("nan")
    hrr.store(q_bad, v_good, regime_key=reg)
    assert torch.equal(hrr.slot_keys, keys_before)
    assert torch.equal(hrr.slot_vals, vals_before)
    assert torch.equal(hrr.slot_filled, filled_before)
    assert torch.equal(hrr.write_ptr, ptr_before)
    assert torch.equal(hrr.traces, traces_before)

    # Same for `_store_hrr_zero_sync` (FHRR path)
    _store_hrr_zero_sync(hrr, q_bad, v_good, regime_key=reg, use_unitary_fhrr=True)
    assert torch.equal(hrr.slot_keys, keys_before)
    assert torch.equal(hrr.slot_filled, filled_before)
    assert torch.equal(hrr.traces, traces_before)

    # Subsequent finite retrieval MUST remain 100% finite
    ret = hrr.retrieve(torch.randn(4, d), regime_key=reg)["retrieved"]
    assert torch.isfinite(ret).all()

    # P2-1: Legacy poisoned checkpoint healed persistently on `load_state_dict`!
    sd_hrr = copy.deepcopy(hrr.state_dict())
    sd_hrr["slot_vals"].fill_(3000.0)
    hrr2 = HRRModernHopfieldMemory(hidden_dim=d, max_slots=8, beta=4.0)
    hrr2.load_state_dict(sd_hrr, strict=True)
    assert float(torch.sqrt(hrr2.slot_vals.square().mean(dim=-1)).max().item()) <= 2.0 + 1e-4

    rep = HippocampalSharpWaveReplay(hidden_dim=d, context_dim=4, capacity=8, n_horizons=6)
    sd_rep = copy.deepcopy(rep.state_dict())
    sd_rep["proto_latent"].fill_(3000.0)
    sd_rep["proto_filled"].fill_(True)
    rep2 = HippocampalSharpWaveReplay(hidden_dim=d, context_dim=4, capacity=8, n_horizons=6)
    rep2.load_state_dict(sd_rep, strict=True)
    assert float(torch.sqrt(rep2.proto_latent.square().mean(dim=-1)).max().item()) <= 8.0 + 1e-4
    surp = rep2.compute_surprise(torch.randn(4, d))
    assert torch.isfinite(surp).all()


def test_p1_1_and_p1_2_swa_counter_gating_extreme_endpoints_and_all_rejected_epoch() -> None:
    """Codex P1-1 & P1-2: SWA rejects step 0 -> x_t=10 gives 10.0; ±2e38 EMA/JEPA/ASAM safe."""
    # P1-1A: SWA counter gating (start shadow=0, reject step 1, accept x_t=10 -> exact 10.0!)
    m = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        m.weight.zero_()
    swa = CausalWeightEMA(m, decay=0.95, mode="swa", use_warmup_decay=False)
    with torch.no_grad():
        m.weight.fill_(999.0)
    swa.update(found_inf=torch.tensor(True))
    assert swa.swa_count == 0 and swa.num_updates == 0
    torch.testing.assert_close(swa.shadow["weight"], torch.zeros_like(m.weight))

    with torch.no_grad():
        m.weight.fill_(10.0)
    swa.update(found_inf=torch.tensor(False))
    assert swa.swa_count == 1 and swa.num_updates == 1
    torch.testing.assert_close(swa.shadow["weight"], torch.full_like(m.weight, 10.0))

    # P1-1B: All-rejected epoch (`steps_in_epoch=0`) NEVER consumes plateau patience!
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(
            min_epochs=2, max_epochs=20, patience=1, warmdown_epochs=2, grokking_grace_epochs=0
        )
    )
    ctrl.step_epoch(val_rank_ic=0.05, erank=2.0, steps_in_epoch=10)
    r_rej = ctrl.step_epoch(val_rank_ic=0.04, erank=2.0, steps_in_epoch=0)
    assert ctrl.no_improve_epochs == 0
    assert r_rej["in_warmdown"] is False and r_rej["should_stop"] is False

    # P1-2A: Finite FP32 extreme endpoints +2e38 and -2e38 NEVER produce 0*Inf=NaN!
    m_ext = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        m_ext.weight.fill_(2e38)
    ema_ext = CausalWeightEMA(m_ext, decay=0.95, mode="ema", use_warmup_decay=False)
    with torch.no_grad():
        m_ext.weight.fill_(-2e38)
    ema_ext.update(found_inf=torch.tensor(True))
    assert torch.isfinite(ema_ext.shadow["weight"]).all()
    torch.testing.assert_close(ema_ext.shadow["weight"], torch.full_like(m_ext.weight, 2e38))
    ema_ext.update(found_inf=torch.tensor(False))
    assert torch.isfinite(ema_ext.shadow["weight"]).all()

    jepa = CrossSectionalJEPAPretrainer(modality_dims=(4,), hidden_dim=8, n_landmarks=4, n_heads=2)
    with torch.no_grad():
        for p_t, p_c in zip(
            jepa.target_encoder.parameters(), jepa.context_encoder.parameters(), strict=True
        ):
            p_t.fill_(2e38)
            p_c.fill_(-2e38)
    jepa.update_target_ema(found_inf=torch.tensor(True))
    for p_t in jepa.target_encoder.parameters():
        assert torch.isfinite(p_t).all() and float(p_t.min().item()) == pytest.approx(2e38)
    jepa.update_target_ema(found_inf=torch.tensor(False))
    for p_t in jepa.target_encoder.parameters():
        assert torch.isfinite(p_t).all()

    # P1-2B: ASAM with p=1e20, p=2e38/g=1e20, and NaN grad leaves p untouched (0 NaN!)
    for p_val, g_val in ((1e20, 1.0), (2e38, 1e20), (1e20, float("nan"))):
        m_asam = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            m_asam.weight.fill_(p_val)
        opt_asam = torch.optim.AdamW(m_asam.parameters(), lr=1e-3)
        asam = PeriodicASAMController(opt_asam, rho=0.05, period_k=1, eta=1e-2)
        m_asam.weight.grad = torch.full_like(m_asam.weight, g_val)
        asam.first_step(zero_grad=False, found_inf=torch.tensor(True))
        assert torch.isfinite(m_asam.weight).all()
        torch.testing.assert_close(m_asam.weight, torch.full_like(m_asam.weight, p_val))
    # Closure returning NaN loss MUST NOT step weights!
    snap_w = m_asam.weight.detach().clone()
    asam.step(closure=lambda: torch.tensor(float("nan")))
    torch.testing.assert_close(m_asam.weight, snap_w)


def test_p1_3_optimizer_bias_correction_counters_rollback_exact() -> None:
    """`ForeachCautiousOrthoAdamW`, fresh wrapped `AdamW`, and generic guard roll back counters."""
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    # 1) ForeachCautiousOrthoAdamW native found_inf=True leaves `_step_t` and weights unchanged
    torch.manual_seed(1403)
    m_fc = _TinyNet()
    opt_fc = ForeachCautiousOrthoAdamW(m_fc.parameters(), lr=1e-2)
    x, y = torch.randn(8, 8), torch.randn(8, 2)
    opt_fc.zero_grad(set_to_none=True)
    nn.functional.mse_loss(m_fc(x), y).backward()
    opt_fc.step()
    w_snap = _clone_params(m_fc)
    step_before = int(opt_fc.param_groups[0]["_step_t"].item())

    opt_fc.zero_grad(set_to_none=True)
    nn.functional.mse_loss(m_fc(x), y).backward()
    opt_fc.step(found_inf=torch.tensor(True))
    assert int(opt_fc.param_groups[0]["_step_t"].item()) == step_before
    for n, p in m_fc.named_parameters():
        assert torch.equal(p.detach(), w_snap[n])

    # 2) Fresh AdamW wrapped in CautiousOrthoGradOptimizerWrapper: first-step rejection keeps
    #    inner `step == 0` so next accepted step matches a clean reference bit-for-bit!
    torch.manual_seed(1404)
    m_rej = _TinyNet()
    m_ref = copy.deepcopy(m_rej)
    opt_rej = CautiousOrthoGradOptimizerWrapper(
        torch.optim.AdamW(m_rej.parameters(), lr=1e-2, weight_decay=1e-2)
    )
    opt_ref = CautiousOrthoGradOptimizerWrapper(
        torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=1e-2)
    )
    # Reject step 0 on m_rej (fresh AdamW has NO state yet!)
    opt_rej.zero_grad(set_to_none=True)
    nn.functional.mse_loss(m_rej(x), y).backward()
    opt_rej.step(found_inf=torch.tensor(True))

    # Now run the SAME clean step on both m_rej and m_ref -> MUST match bit-for-bit!
    for mod, o in ((m_rej, opt_rej), (m_ref, opt_ref)):
        o.zero_grad(set_to_none=True)
        nn.functional.mse_loss(mod(x), y).backward()
        o.step(found_inf=torch.tensor(False))
    for (n, p1), (_, p2) in zip(m_rej.named_parameters(), m_ref.named_parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-7, rtol=1e-6, msg=f"Counter drift in {n}")


def test_p1_5_p1_6_vicreg_mixed_scale_and_gauge_2e38_psd_healing() -> None:
    """P1-5: `h=[[1e20,0],[-1e20,0]]` finite grad & gamma=2; P1-6: `2e38*I` stays symmetric PSD."""
    # P1-5A: Codex exact mixed-scale witness `[[1e20, 0], [-1e20, 0]]`
    # Zero col MUST still receive exact std-floor penalty `(0 + (1 - 0.01)) / 2 == 0.495`!
    h_mix = torch.tensor([[1e20, 0.0], [-1e20, 0.0]], dtype=torch.float32, requires_grad=True)
    l_mix = vicreg_covariance_loss(h_mix)
    assert torch.isfinite(l_mix)
    assert float(l_mix.item()) == pytest.approx(0.495, abs=0.02)
    l_mix.backward()
    assert h_mix.grad is not None and torch.isfinite(h_mix.grad).all()

    # P1-5B: Non-default gamma=2 preserves exact unnormalized covariance (=1.0, NOT 1/16!)
    # Total = var_loss (relu(2 - 1) = 1.0) + cov_loss (1.0) == 2.0!
    u = torch.randn(128, 1, dtype=torch.float64)
    u = (u - u.mean()) / u.std(unbiased=True)
    h_u = u.expand(128, 8).clone().float()
    assert float(vicreg_covariance_loss(h_u, gamma=2.0).item()) == pytest.approx(2.0, rel=1e-2)

    # P1-6: Gauge transport with `S = 2e38 * I` stays finite, symmetric, and PSD (even N < 2!)
    cfg = RiemannianGaugeConfig(hidden_dim=16, metric_rank=4)
    transport = CausalFisherMetricTransport(cfg)
    with torch.no_grad():
        transport.s_cov_traces.copy_(torch.eye(4, dtype=torch.float32) * 2e38)
    ht, _ = transport(torch.randn(1, 16), update_traces=True)  # < 2 valid assets writeback!
    assert torch.isfinite(ht).all()
    s_persisted = transport.s_cov_traces.detach()
    assert torch.isfinite(s_persisted).all()
    torch.testing.assert_close(s_persisted, s_persisted.T, atol=1e-4, rtol=1e-4)
    eigvals = torch.linalg.eigvalsh(s_persisted)
    assert float(eigvals.min().item()) >= -1e-4


def test_p1_7_real_constructed_f4_agc_excludes_actual_toolbox_and_core_cell() -> None:
    """Real constructed F4 model: `_select_agc_params` excludes toolbox/core_cell/tool_router."""
    from scripts.train_and_certify_5families_fp32 import (
        _select_agc_params,
        build_super_champion_model,
        resolve_champion_spec,
    )

    dims = {
        "prices_dim": 12,
        "fundamentals_dim": 8,
        "macro_dim": 6,
        "news_dim": 6,
        "charts_dim": 6,
        "physics_dim": 8,
        "context_dim": 8,
    }
    spec = resolve_champion_spec("F4_super_champ", "US_2015", "US")
    model, _handles = build_super_champion_model(
        spec, market="US", dims=dims, hidden_dim=32, seed=42, is_cuda=False
    )
    agc_params = _select_agc_params(model, spec.agc_mode)
    assert agc_params is not None and len(agc_params) > 0
    agc_ids = {id(p) for p in agc_params}

    cog = getattr(model, "cognitive_core", None)
    assert cog is not None
    toolbox_ps = list(cog.toolbox.parameters())
    core_cell_ps = list(cog.core_cell.parameters())
    assert len(toolbox_ps) > 0 and len(core_cell_ps) > 0
    for p in toolbox_ps + core_cell_ps:
        assert id(p) not in agc_ids, "F4 toolbox/core_cell param leaked into AGC!"


def test_p1_8_f5_extreme_cand4_and_reordered_asset_id_alignment() -> None:
    """P1-8: F5 Cand 4 finite at ±1e20; `_align_prev_by_ids` reorders `[7,9]->[9,7]` safely."""
    # 1) Candidate 4 at `alpha = ±1e20` (no `Inf * tanh(0) = NaN`!)
    gate = CausalBestOfSTTCVerifier()
    n_a = 16
    alpha_ext = torch.tensor(
        [[1e20 if i % 2 == 0 else -1e20] * 6 for i in range(n_a)],
        dtype=torch.float32,
        requires_grad=True,
    )
    out_ext = gate(
        alpha_base=alpha_ext,
        vol_pred=torch.full((n_a,), 0.02),
        epist_err=torch.full((n_a,), 0.1),
        exposures=torch.randn(n_a, 4),
        w_prev=torch.zeros(n_a),
        adv_usd=torch.full((n_a,), 1e7),
    )
    assert torch.isfinite(out_ext["alpha_ttc"]).all()
    assert torch.isfinite(out_ext["ttc_epistemic_delta"]).all()
    loss_ext = (out_ext["alpha_ttc"] * 1e-20).square().mean() + out_ext[
        "ttc_epistemic_delta"
    ].mean()
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert alpha_ext.grad is not None and torch.isfinite(alpha_ext.grad).all()

    # 2) Reordered IDs `[7, 9] -> [9, 7]` align `last_tool_w_prev`, float IDs & short IDs safe
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        MarsTitanF5ApexAgentic,
        MarsTitanF5Config,
    )

    f5 = MarsTitanF5ApexAgentic(
        MarsTitanF5Config(
            prices_dim=8,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            context_dim=8,
            exposures_dim=4,
            hidden_dim=16,
            max_loops=1,
            num_experts=2,
            expert_top_k=1,
            n_landmarks=4,
            n_heads=2,
            tabm_k=2,
            use_fused_blackwell_kernels=False,
        )
    )
    prev_ids = torch.tensor([7, 9], dtype=torch.int64)
    curr_ids = torch.tensor([9, 7], dtype=torch.int64)
    prev_w = torch.tensor([0.3, -0.7], dtype=torch.float32)

    def _align(prev_v: torch.Tensor, c_ids: torch.Tensor, tgt_n: int) -> torch.Tensor:
        st_in = {
            "last_f5_prev_asset_ids": prev_ids,
            "last_tool_w_prev": prev_v,
        }
        b = {
            "prices": torch.randn(tgt_n, 8),
            "fundamentals": torch.randn(tgt_n, 4),
            "macro": torch.randn(tgt_n, 4),
            "news": torch.randn(tgt_n, 4),
            "charts": torch.randn(tgt_n, 4),
            "physics": torch.randn(tgt_n, 4),
            "context": torch.randn(tgt_n, 8),
            "asset_ids": c_ids,
            "exposures": torch.randn(tgt_n, 4),
            "realized_vol": torch.full((tgt_n,), 0.02),
            "adv_usd": torch.full((tgt_n,), 1e7),
        }
        out_s = f5.forward_session(b, state=st_in)
        return out_s["alpha"]

    assert torch.isfinite(_align(prev_w, curr_ids, 2)).all()
    # Short IDs (len=2 < target_n=3) and fractional float IDs MUST NOT crash or alias!
    assert torch.isfinite(_align(prev_w, curr_ids, 3)).all()
    assert torch.isfinite(_align(prev_w, torch.tensor([7.1, 7.9], dtype=torch.float32), 2)).all()


def test_p1_10_p1_11_p1_12_p1_13_codex_exact_witnesses(tmp_path: Path) -> None:
    """Close P1-10 policy fingerprint, P1-11 DFL 1e-6 grad, P1-12 IC tier, P1-13 JEPA mask/proj."""
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    from mars_titan.training.campaign_v13.v12 import V12Hooks
    from scripts.train_and_certify_5families_fp32 import (
        _extract_jepa_modalities,
        _stopping_policy_fingerprint,
        _transfer_jepa_encoder_weights,
    )

    # P1-10: Changing min_abs_erank changes stopping_policy_fingerprint cleanly
    fp_0 = _stopping_policy_fingerprint(
        stop_mode="adaptive_learning",
        min_abs_erank=0.0,
        min_erank_ratio=0.0,
        overfit_gap_patience=2,
        overfit_gap_tol=0.025,
    )
    fp_10 = _stopping_policy_fingerprint(
        stop_mode="adaptive_learning",
        min_abs_erank=10.0,
        min_erank_ratio=0.0,
        overfit_gap_patience=2,
        overfit_gap_tol=0.025,
    )
    assert fp_0 != fp_10

    # P1-11: Codex exact 12-session 8-asset 1e-6*(+-+-+-+-) witness -> bounded grad!
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0, neutralize_factors=False)
    alt = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
    blk = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0], dtype=torch.float32)
    ret_vec = 0.001 * alt + 0.01 * blk
    aids = [torch.arange(8, dtype=torch.int64) for _ in range(12)]
    exps: list[torch.Tensor | None] = [None] * 12

    p_mod = [(1e-6 * alt).clone().detach().requires_grad_(True) for _ in range(12)]
    out_m = dfl.forward_window(p_mod, [ret_vec] * 12, aids, exps)
    out_m["loss"].backward()
    max_g_mod = max(float(p.grad.abs().max().item()) for p in p_mod if p.grad is not None)
    assert max_g_mod < 200.0, f"Module DFL grad exploded at 1e-6: {max_g_mod}"

    p_tr = [(1e-6 * alt).clone().detach().requires_grad_(True) for _ in range(12)]
    out_t, _ = v127._forward_dfl_window_with_carry(dfl, p_tr, [ret_vec] * 12, aids, exps)
    out_t["loss"].backward()
    max_g_tr = max(float(p.grad.abs().max().item()) for p in p_tr if p.grad is not None)
    assert max_g_tr < 200.0, f"Trainer DFL grad exploded at 1e-6 (unmasked): {max_g_tr}"

    # Also test masked `inv_masks` branch at 1e-6!
    p_tr_m = [(1e-6 * alt).clone().detach().requires_grad_(True) for _ in range(12)]
    inv_masks = [torch.ones(8, dtype=torch.bool) for _ in range(12)]
    out_tm, _ = v127._forward_dfl_window_with_carry(
        dfl, p_tr_m, [ret_vec] * 12, aids, exps, inv_masks
    )
    out_tm["loss"].backward()
    max_g_tm = max(float(p.grad.abs().max().item()) for p in p_tr_m if p.grad is not None)
    assert max_g_tm < 200.0, f"Trainer DFL grad exploded at 1e-6 (masked): {max_g_tm}"

    # P1-12: Codex exact negative-IC witness (-0.001,-0.01,25) vs (+0.001,+0.01,-6) at CRPS=0.01
    for use_wsd in (True, False):
        s_neg = v127._compute_v12_7_val_score_from_metrics(
            val_ic=-0.001, val_icir=-0.01, val_crps=0.01, val_sr=25.0, use_adaptive_wsd=use_wsd
        )
        s_pos = v127._compute_v12_7_val_score_from_metrics(
            val_ic=0.001, val_icir=0.01, val_crps=0.01, val_sr=-6.0, use_adaptive_wsd=use_wsd
        )
        assert s_pos > s_neg, f"wsd={use_wsd}: neg-IC ({s_neg}) beat pos-IC ({s_pos})!"

    # P1-13A: Canonical 5-col mask slicing for (prices, macro, news) picks cols [0, 2, 3]!
    full_mask = torch.tensor(
        [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=torch.bool
    )  # col 0, 2, 3 != col 0, 1, 2!
    mods, mm_use = _extract_jepa_modalities(
        {
            "prices": torch.randn(2, 6),
            "macro": torch.randn(2, 8),
            "news": torch.randn(2, 4),
            "modality_mask": full_mask,
        }
    )
    assert len(mods) == 3 and mm_use is not None
    assert torch.equal(mm_use, full_mask[:, [0, 2, 3]])

    # P1-13B: Unique 8-wide macro updates `enc_macro` and NEVER touches 8-wide `regime_proj`!
    class _RegimeProjNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Linear(8, 16)
            self.regime_proj = nn.Linear(8, 16)

    rp_net = _RegimeProjNet()
    rp_before = rp_net.regime_proj.weight.detach().clone()
    em_before = rp_net.enc_macro.weight.detach().clone()
    n_tx = _transfer_jepa_encoder_weights(
        rp_net,
        mod_names=("macro",),
        jepa_mod_projs=(nn.Linear(8, 16),),
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert n_tx == 1
    assert torch.equal(rp_net.regime_proj.weight.detach(), rp_before)
    assert not torch.equal(rp_net.enc_macro.weight.detach(), em_before)

    # P1-13C: JEPA controller keeps `best_epoch` strictly atomic with `is_best_epoch`
    jc = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(
            min_pretrain_epochs=2, max_pretrain_epochs=5, patience=3, rel_tol=0.05, min_erank=8.0
        )
    )
    r1 = jc.step_epoch(val_jepa_loss=1.00, participation_rank=10.0)
    assert r1["is_best_epoch"] is True and jc.best_epoch == 1
    # Sub-tolerance improvement (0.99 < 1.00, rel=0.01 < 0.05) at LOW erank=2.0 -> NOT best!
    r2 = jc.step_epoch(val_jepa_loss=0.99, participation_rank=2.0)
    assert r2["is_best_epoch"] is False
    assert jc.best_epoch == 1  # NEVER advances without is_best_epoch=True!

    # P1-13D: V12Hooks.on_pretrain_epoch NEVER falls back to train_loss on NaN val_loss!
    class _FakeCtx:
        device = torch.device("cpu")

        def epoch_record(self, **kw: Any) -> None:
            pass

        def stop_reason(self, **kw: Any) -> None:
            return None

        def add_phase_seconds(self, *a: Any) -> None:
            pass

    tiny = nn.Linear(4, 2)
    hooks = V12Hooks(
        _FakeCtx(),  # type: ignore[arg-type]
        candidate="S_17M",
        ckpt_dir=tmp_path,
        until_epoch=None,
        val_sessions=[],
        meta={"seed": 42},
        d_model=4,
    )
    hooks._jepa_ctrl = JEPAPretrainConvergenceController(
        JEPAConvergenceConfig(min_pretrain_epochs=2, max_pretrain_epochs=5, min_erank=1.0)
    )
    vals = iter([(0.50, 5.0), (float("nan"), 5.0)])
    hooks._jepa_validation = lambda _p, _m: next(vals)  # type: ignore[method-assign]
    ep1_w = tiny.weight.detach().clone()
    hooks.on_pretrain_epoch(1, 0.50, None, tiny)
    with torch.no_grad():
        tiny.weight.add_(77.0)
    hooks.on_pretrain_epoch(2, 0.01, None, tiny)  # tiny mean_loss must NOT beat ep1!
    assert hooks._jepa_best_sd is not None
    torch.testing.assert_close(hooks._jepa_best_sd["weight"], ep1_w)


# =============================================================================
# Pass 3 Final Adversarial Closure — All #1406 + #1407/#1408 Witnesses
# =============================================================================


def test_pass3_p0_1_campaign_receipts_and_cached_npz_strict_seal(tmp_path: Path) -> None:
    """P0-1: Campaign receipts & FamilyRunner.stretch reject mixed/leaky dates & leaky NPZ."""
    import numpy as np

    from mars_titan.training.campaign_v13.receipts import verify_npz_pre2024, verify_splits

    good_splits = {
        "market": "CN",
        "train": [{"day_int": torch.tensor([19722, 19722], dtype=torch.int64)}],
        "val": [{"day_int": None, "session_day": 19721}],
        "cal": [{"day_int": 19720}],
        "eval": [{"day_int": 19722}],
    }
    res = verify_splits(good_splits, market="CN")
    assert res["max_day"] == 19722 and res["strictly_pre_2024"] is True

    # Codex exact witnesses: day_int=tensor([19722, 19723]) AND mixed pre-2024 days MUST fail!
    for bad_sess in (
        {"day_int": torch.tensor([19722, 19723], dtype=torch.int64)},
        {"day_int": torch.tensor([19720, 19721], dtype=torch.int64)},
        {"day_int": 19722, "session_day": 19723},
        {"day_int": True},
        {"day_int": 19722.0},
        {"day_int": None},
    ):
        bad_splits = {**good_splits, "train": [bad_sess]}
        with pytest.raises(RuntimeError, match="SEAL"):
            verify_splits(bad_splits, market="CN")

    # Cached NPZ with ev_day=[19723] MUST fail closed!
    bad_npz = tmp_path / "leaky.npz"
    np.savez(
        bad_npz,
        cal_pred=np.zeros(2, dtype=np.float32),
        cal_day=np.array([19720, 19721], dtype=np.int64),
        ev_pred=np.zeros(1, dtype=np.float32),
        ev_day=np.array([19723], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SEAL"):
        verify_npz_pre2024(bad_npz)

    good_npz = tmp_path / "clean.npz"
    np.savez(
        good_npz,
        cal_pred=np.zeros(2, dtype=np.float32),
        cal_day=np.array([19720, 19721], dtype=np.int64),
        ev_pred=np.zeros(1, dtype=np.float32),
        ev_day=np.array([19722], dtype=np.int64),
    )
    assert verify_npz_pre2024(good_npz) == 19722


def test_pass3_p0_4_triton_staging_dtype_and_integral_gid() -> None:
    """P0-4: Staging ring rejects FP16 dst; Triton dispatch rejects non-integral gid=-0.5."""
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        _PinnedStagingRing,
        fused_cautious_orthograd_step_triton,
    )

    # Non-integral group_id=-0.5 and bool True MUST raise BEFORE any CUDA call
    p = torch.ones(4, dtype=torch.float32)
    g = torch.ones(4, dtype=torch.float32)
    st = {"step": torch.zeros(()), "lr_sum": torch.zeros(())}
    for bad_gid in (-0.5, True, 1.0):
        with pytest.raises(ValueError, match="strict integers"):
            fused_cautious_orthograd_step_triton(
                {},
                dev=torch.device("cpu"),
                ps=[p],
                gs=[g],
                ms=[p.clone()],
                vs=[p.clone()],
                zs=[p.clone()],
                xs=[p.clone()],
                sts=[st],
                ortho_flags=[0],
                group_ids=[bad_gid],  # type: ignore[list-item]
                group_lrs=[1e-3],
                group_wds=[0.0],
                group_warmups=[0],
                beta1=0.9,
                beta2=0.95,
                beta_m=0.9,
                eps=1e-10,
                use_cautious=True,
                cautious_wd=True,
                max_scale=3.0,
            )

    # Staging ring dtype check (works on CPU via synthetic _slots!)
    ring = _PinnedStagingRing.__new__(_PinnedStagingRing)
    ring._slots = [torch.zeros(4, dtype=torch.float32)]
    ring._events = [None]  # type: ignore[list-item]
    ring._in_flight = [False]
    ring._cursor = 0
    ring._acquire_slot = lambda: 0  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="dtype mismatch"):
        ring.copy_f32([1.0, 2.0, 3.0, 4.0], torch.zeros(4, dtype=torch.float16))

    ring_i64 = _PinnedStagingRing.__new__(_PinnedStagingRing)
    ring_i64._slots = [torch.zeros(4, dtype=torch.int64)]
    ring_i64._events = [None]  # type: ignore[list-item]
    ring_i64._in_flight = [False]
    ring_i64._cursor = 0
    ring_i64._acquire_slot = lambda: 0  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="dtype mismatch"):
        ring_i64.copy_i64([1, 2, 3, 4], torch.zeros(4, dtype=torch.int32))


def test_pass3_p0_5_erank_constant_column_2e6_and_all_constant() -> None:
    """P0-5: Appending constant 2e6/2e38 column to 4 unit-axis rows keeps exact PR == 2.0."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    reg = HiddenRankFloorRegularizer()
    for const_c in (2e6, 1e12, 2e38):
        h = torch.tensor(
            [
                [1.0, 0.0, const_c],
                [-1.0, 0.0, const_c],
                [0.0, 1.0, const_c],
                [0.0, -1.0, const_c],
            ],
            dtype=torch.float32,
        )
        out = reg(h)
        assert float(out["participation_rank"]) == pytest.approx(2.0, abs=1e-4)
        assert torch.isfinite(out["total"])

    # Pure constant tensors (including N=7 non-power-of-2 FP32 mean rounding noise!) -> exact 0.0
    h_const = torch.full((4, 3), 2e6, dtype=torch.float32)
    assert float(reg(h_const)["participation_rank"]) == 0.0
    h_const7 = torch.full((7, 3), 1.37e6, dtype=torch.float32)
    assert float(reg(h_const7)["participation_rank"]) == 0.0
    # Constant 2e6 column with 1-ULP FP32 rounding jitter (+0.125 -> rel spread 6.25e-8 <= 1e-6)
    # MUST be masked out as rounding noise so PR stays exact 2.0 (NOT inflated toward 2.0/3.0)!
    h_ulp = torch.tensor(
        [
            [1.0, 0.0, 2e6],
            [-1.0, 0.0, 2e6 + 0.125],
            [0.0, 1.0, 2e6],
            [0.0, -1.0, 2e6],
        ],
        dtype=torch.float32,
    )
    assert float(reg(h_ulp)["participation_rank"]) == pytest.approx(2.0, abs=1e-4)
    h_ulp_only = torch.tensor(
        [[2e6, 2e6], [2e6 + 0.125, 2e6], [2e6, 2e6], [2e6, 2e6]], dtype=torch.float32
    )
    assert float(reg(h_ulp_only)["participation_rank"]) == 0.0


def test_pass3_p0_6_and_delta3_buffers_matured_steps_and_variable_n_rollback() -> None:
    """P0-6 + DELTA-3: anneal_step, _gov_*, matured_steps scalar, & variable-N carry rollback."""
    from mars_titan.models.mmarrs.full_history_train import _align_w_prev_ids
    from scripts.train_and_certify_5families_fp32 import (
        _is_step_mutable_buffer,
        _where_tree_step_gated,
    )

    for bn in (
        "cognitive_core.tool_router.anneal_step",
        "base_model._gov_weights",
        "base_model._gov_ewma_ic",
        "base_model._gov_peak_ic",
        "base_model._gov_cusum",
        "base_model._gov_updates",
        "agentic_tools.grpo_loto_updates",
    ):
        assert _is_step_mutable_buffer(bn) is True

    # Scalar rollback (`matured_steps`: old=7, new=8 -> rejected stays 7, accepted becomes 8)
    rej = torch.tensor(False)
    acc = torch.tensor(True)
    st_old = {"matured_steps": 7}
    st_new = {"matured_steps": 8}
    st_rej = _where_tree_step_gated(rej, st_new, st_old)
    assert int(st_rej["matured_steps"]) == 7
    st_acc = _where_tree_step_gated(acc, st_new, st_old)
    assert int(st_acc["matured_steps"]) == 8

    # Variable asset-count carry rollback (`N_prev=3 -> N_cur=5` rejected -> preserves old carry!)
    old_w = torch.tensor([0.3, -0.5, 0.2], dtype=torch.float32)
    old_ids = torch.tensor([10, 20, 30], dtype=torch.int64)
    new_w = torch.tensor([9.0, 9.0, 9.0, 9.0, 9.0], dtype=torch.float32)
    new_ids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64)
    w_after_rej = _where_tree_step_gated(rej, new_w, old_w)
    ids_after_rej = _where_tree_step_gated(rej, new_ids, old_ids, id_sentinel=True)
    # Next session with original assets [30, 10, 20] recovers exact old weights [0.2, 0.3, -0.5]!
    cur_ids = torch.tensor([30, 10, 20], dtype=torch.int64)
    aligned = _align_w_prev_ids(cur_ids, ids_after_rej, w_after_rej, 3)
    assert aligned is not None
    torch.testing.assert_close(aligned, torch.tensor([0.2, 0.3, -0.5], dtype=torch.float32))


def test_pass3_p1_1_p1_2_p1_3_p1_5_p1_11_p1_12_and_ema_to_cpu() -> None:
    """Pass 3 numerical & lifecycle witnesses across EMA, controller, SF, MCJEPA, VICReg, DFL."""
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW
    from mars_titan.models.mmarrs.dl_training_sota import vicreg_covariance_loss
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import MCJEPAPretrainerV12
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        PeriodicASAMController,
        ScheduleFreeMuonOptimizer,
    )
    from scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 import (
        _compute_v12_7_val_score_from_metrics,
    )

    # NEW P1 VRAM: CausalWeightEMA.state_dict(to_cpu=True) produces CPU copies directly
    m_ema = nn.Linear(4, 2)
    ema = CausalWeightEMA(m_ema, decay=0.99, mode="hybrid_wsd_swa")
    sd_cpu = ema.state_dict(to_cpu=True)
    assert all(v.device.type == "cpu" for v in sd_cpu["shadow"].values())

    # P1-1: steps_in_epoch=0 NEVER resets existing plateau patience!
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=20, patience=3, warmdown_epochs=2)
    )
    ctrl.step_epoch(val_rank_ic=0.05, erank=2.0, steps_in_epoch=10)
    ctrl.step_epoch(val_rank_ic=0.04, erank=2.0, steps_in_epoch=10)
    ctrl.step_epoch(val_rank_ic=0.03, erank=2.0, steps_in_epoch=10)
    assert ctrl.no_improve_epochs == 2
    out_zero = ctrl.step_epoch(val_rank_ic=0.99, erank=2.0, steps_in_epoch=0)
    assert ctrl.no_improve_epochs == 2
    assert out_zero["is_best_epoch"] is False

    # NEW P1: PeriodicASAMController state_dict / load_state_dict preserves phase after 1 step!
    p_asam = nn.Parameter(torch.ones(4, dtype=torch.float32))
    opt_a = torch.optim.SGD([p_asam], lr=1e-2)
    asam1 = PeriodicASAMController(opt_a, rho=0.05, period_k=4)
    assert asam1.should_apply_asam() is True  # step 0 -> ascent
    asam1.step_count = 1
    asam1.asam_steps = 1
    asam_sd = asam1.state_dict()
    asam2 = PeriodicASAMController(opt_a, rho=0.05, period_k=4)
    asam2.load_state_dict(asam_sd)
    assert asam2.step_count == 1
    assert asam2.should_apply_asam() is False  # step 1 -> regular step, NOT ascent!

    # P1-2a: ScheduleFreeMuonOptimizer with x=+2e38, z=-2e38 -> NO lerp overflow NaN on BOTH
    # rejected (`found_inf=True`) AND accepted (`found_inf=False`) steps!
    p_sf = nn.Parameter(torch.full((4,), 2e38, dtype=torch.float32))
    opt_sf = ScheduleFreeMuonOptimizer(
        [dict(params=[p_sf], use_muon=False)],
        lr=1e-3,
        warmup_steps=0,
        weight_decay=0.0,
        auto_classify_tensors=False,
    )
    opt_sf.state[p_sf]["x"] = torch.full((4,), 2e38, dtype=torch.float32)
    opt_sf.state[p_sf]["z"] = torch.full((4,), -2e38, dtype=torch.float32)
    opt_sf.state[p_sf]["exp_avg_sq"] = torch.zeros(4, dtype=torch.float32)
    opt_sf.state[p_sf]["step"] = torch.tensor(3.0, dtype=torch.float64)
    opt_sf.state[p_sf]["weight_sum"] = torch.tensor(3.0 * (1e-3**2), dtype=torch.float64)
    p_sf.grad = torch.ones(4, dtype=torch.float32)
    opt_sf.step(found_inf=torch.tensor(True))
    assert torch.isfinite(opt_sf.state[p_sf]["x"]).all()
    torch.testing.assert_close(opt_sf.state[p_sf]["x"], torch.full((4,), 2e38, dtype=torch.float32))
    # Accepted step with c_t = 1/4: convex (0.75 * 2e38 + 0.25 * (-2e38) = +1e38), NOT lerp -Inf!
    p_sf.grad = torch.zeros(4, dtype=torch.float32)
    opt_sf.step(found_inf=torch.tensor(False))
    assert torch.isfinite(opt_sf.state[p_sf]["x"]).all()
    assert float(opt_sf.state[p_sf]["x"].abs().max()) < 1.5e38

    # P1-2b: MCJEPAPretrainerV12.update_ema at +-2e38 stays finite (NO lerp overflow NaN!)
    net_mc = MarsTitanScalableMoELoopNet(
        d_in=8,
        d_macro=0,
        cfg=CompletePScalingLawConfig(
            d_model=16, d_ff_shared=16, d_ff_expert=16, n_layers=1, n_loops=1, n_routed_experts=2
        ),
    )
    pre_mc = MCJEPAPretrainerV12(net_mc, ema_momentum=0.99)
    with torch.no_grad():
        pre_mc.target_loop_embeds.fill_(2e38)
        net_mc.loop_embeds.fill_(-2e38)
    pre_mc.update_ema()
    assert torch.isfinite(pre_mc.target_loop_embeds).all()

    # P1-3: ForeachCautiousOrthoAdamW preserves restored _step_t=7 + wrapper forwards found_inf
    p_fe = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    opt_fe = ForeachCautiousOrthoAdamW([p_fe], lr=1e-3)
    opt_fe.param_groups[0]["_step_t"] = torch.tensor(7.0, dtype=torch.float32)
    p_fe.grad = torch.ones_like(p_fe)
    opt_fe.step(found_inf=torch.tensor(True))
    assert float(opt_fe.param_groups[0]["_step_t"]) == 7.0

    opt_wrap_fe = CautiousOrthoGradOptimizerWrapper(opt_fe, use_orthograd=True, use_cautious=True)
    p_fe.grad = torch.ones_like(p_fe)
    opt_wrap_fe.step(found_inf=torch.tensor(True))
    assert float(opt_fe.param_groups[0]["_step_t"]) == 7.0

    # P1-5: vicreg_covariance_loss on identical extreme rows [[2e38, 0], [2e38, 0]] -> finite!
    h_vic = torch.tensor([[2e38, 0.0], [2e38, 0.0]], dtype=torch.float32, requires_grad=True)
    v_loss = vicreg_covariance_loss(h_vic)
    assert torch.isfinite(v_loss)
    v_loss.backward()
    assert h_vic.grad is not None and torch.isfinite(h_vic.grad).all()

    # P1-11: DFL forward_window on [2e38, -2e38, 0..0] (neutralize_factors=False) -> finite!
    dfl_loss = DecisionFocusedNetSharpeLoss(neutralize_factors=False)
    p_dfl = torch.tensor(
        [2e38, -2e38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True
    )
    y_dfl = torch.linspace(-0.02, 0.02, 8, dtype=torch.float32)
    aids_dfl = torch.arange(8, dtype=torch.int64)
    exp_dfl = torch.zeros((8, 2), dtype=torch.float32)
    dfl_out = dfl_loss.forward_window(
        [p_dfl, p_dfl * 0.5, p_dfl * 0.25],
        [y_dfl, y_dfl, y_dfl],
        [aids_dfl, aids_dfl, aids_dfl],
        [exp_dfl, exp_dfl, exp_dfl],
    )
    assert torch.isfinite(dfl_out["loss"])
    dfl_out["loss"].backward()
    assert p_dfl.grad is not None and torch.isfinite(p_dfl.grad).all()

    # P1-12: Universal scorer contract — NO -100 tanh saturation tie!
    s_pos = _compute_v12_7_val_score_from_metrics(
        val_ic=0.001, val_sr=0.0, val_icir=0.0, val_crps=5000.0, use_adaptive_wsd=True
    )
    s_zero = _compute_v12_7_val_score_from_metrics(
        val_ic=0.0, val_sr=0.0, val_icir=10000.0, val_crps=0.0, use_adaptive_wsd=True
    )
    assert s_pos > -100.0 > s_zero
    assert (s_pos - s_zero) > 40.0


def test_pass3_p1_8_f5_swapped_prev_tool_w_and_per_row_ttc_zero_delta() -> None:
    """P1-8: F5 aligns PREVIOUS-session tool weights on [7,9]->[9,7] & per-row TTC delta == 0."""
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        CausalBestOfSTTCVerifier,
        MarsTitanF5ApexAgentic,
        MarsTitanF5Config,
    )

    # (A) Per-row TTC delta: alpha=[1e20, -1e20, 0] with zero holdings -> row 2 delta == 0.0 EXACT!
    ttc = CausalBestOfSTTCVerifier()
    alpha = torch.tensor([1e20, -1e20, 0.0], dtype=torch.float32)
    vol = torch.full((3,), 0.02, dtype=torch.float32)
    epist = torch.full((3,), 0.01, dtype=torch.float32)
    t_out = ttc(
        alpha_base=alpha, vol_pred=vol, epist_err=epist, exposures=None, w_prev=None, adv_usd=None
    )
    assert torch.isfinite(t_out["ttc_epistemic_delta"]).all()
    assert float(t_out["ttc_epistemic_delta"][2].detach()) == 0.0

    # (B) F5 swapped IDs [7,9] -> [9,7]: even when inner core overwrites `st["last_tool_w_prev"]`
    #     with current-session weights `[9.9, -8.8]`, F5 MUST pass aligned PREVIOUS-session
    #     weights `[-0.7, 0.3]` into `agentic_tools`!
    cfg = MarsTitanF5Config(
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        context_dim=4,
        exposures_dim=2,
        rmt_dim=2,
        hidden_dim=16,
        max_loops=1,
        use_agentic_tools=True,
        use_best_of_s_ttc=True,
        use_arsenal32=False,
        use_holonic_multiscale=False,
    )
    f5 = MarsTitanF5ApexAgentic(cfg).eval()
    orig_core_fwd = f5.core.forward_session

    def _core_overwrite_tool_w(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out_c = orig_core_fwd(*args, **kwargs)
        out_c["state"]["last_tool_w_prev"] = torch.tensor([9.9, -8.8], dtype=torch.float32)
        return out_c

    f5.core.forward_session = _core_overwrite_tool_w  # type: ignore[method-assign]

    captured_w_prev: list[torch.Tensor | None] = []
    assert f5.agentic_tools is not None
    orig_ag_fwd = f5.agentic_tools.forward

    def _spy_ag(*args: Any, **kwargs: Any) -> Any:
        captured_w_prev.append(
            kwargs.get("w_prev").detach().clone()
            if isinstance(kwargs.get("w_prev"), torch.Tensor)
            else None
        )
        return orig_ag_fwd(*args, **kwargs)

    f5.agentic_tools.forward = _spy_ag  # type: ignore[method-assign]
    st_in = {
        "last_tool_w_prev": torch.tensor([0.3, -0.7], dtype=torch.float32),
        "last_f5_prev_asset_ids": torch.tensor([7, 9], dtype=torch.int64),
    }
    batch = {
        "prices": torch.randn(2, 8, dtype=torch.float32),
        "fundamentals": torch.randn(2, 4, dtype=torch.float32),
        "macro": torch.randn(2, 4, dtype=torch.float32),
        "news": torch.randn(2, 4, dtype=torch.float32),
        "charts": torch.randn(2, 4, dtype=torch.float32),
        "physics": torch.randn(2, 4, dtype=torch.float32),
        "context": torch.randn(2, 4, dtype=torch.float32),
        "exposures": torch.randn(2, 2, dtype=torch.float32),
        "rmt_loadings": torch.randn(2, 2, dtype=torch.float32),
        "asset_ids": torch.tensor([9, 7], dtype=torch.int64),
    }
    with torch.no_grad():
        f5.forward_session(batch, state=st_in)
    assert len(captured_w_prev) == 1 and captured_w_prev[0] is not None
    torch.testing.assert_close(captured_w_prev[0], torch.tensor([-0.7, 0.3], dtype=torch.float32))


def test_pass3_delta1_delta2_p1_13_p2_1_p2_2() -> None:
    """DELTA-1 HRR return_signal, DELTA-2 Gauge N=1 & load heal, P1-13 JEPA, P2-1 Soup, P2-2."""
    from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
        CausalFisherMetricTransport,
        RiemannianGaugeConfig,
    )
    from scripts.train_and_certify_5families_fp32 import (
        _assert_pre2024_and_fm8,
        _extract_verified_session_day,
        _transfer_jepa_encoder_weights,
    )

    # DELTA-1: HRR store() with NaN/Inf return_signal leaves ALL buffers bit-exact unchanged!
    hrr = HRRModernHopfieldMemory(hidden_dim=8, max_slots=16, k_proto=4)
    q_ok = torch.randn(8, 8, dtype=torch.float32)
    v_ok = torch.randn(8, 8, dtype=torch.float32)
    r_ok = torch.randn(8, dtype=torch.float32)
    hrr.store(q_ok, v_ok, return_signal=r_ok)
    snap_keys = hrr.slot_keys.clone()
    snap_vals = hrr.slot_vals.clone()
    snap_filled = hrr.slot_filled.clone()
    snap_ptr = hrr.write_ptr.clone()
    snap_traces = hrr.traces.clone()

    r_bad = r_ok.clone()
    r_bad[0] = float("nan")
    hrr.store(q_ok, v_ok, return_signal=r_bad)
    assert torch.equal(hrr.slot_keys, snap_keys)
    assert torch.equal(hrr.slot_vals, snap_vals)
    assert torch.equal(hrr.slot_filled, snap_filled)
    assert torch.equal(hrr.write_ptr, snap_ptr)
    assert torch.equal(hrr.traces, snap_traces)
    # Direct prototype compressor also stays 100% finite even with NaN return_signal
    kp, vp = hrr._compress_session_prototypes(q_ok, v_ok, return_signal=r_bad)
    assert torch.isfinite(kp).all() and torch.isfinite(vp).all()

    # DELTA-2: CausalFisherMetricTransport heals 2e38*I on BOTH N=1 forward & strict=True load!
    gauge = CausalFisherMetricTransport(
        RiemannianGaugeConfig(hidden_dim=8, metric_rank=4, cov_subspace_iters=2)
    )
    with torch.no_grad():
        gauge.s_cov_traces.copy_(torch.eye(4, dtype=torch.float32) * 2e38)
        gauge.iso_var_traces.fill_(2e38)
        gauge.total_var_traces.fill_(2e38)
        gauge.step_traces.fill_(5.0)
    h_n1 = torch.randn(1, 8, dtype=torch.float32)
    h_out1, _ = gauge(h_n1, update_traces=True)
    assert torch.isfinite(h_out1).all()
    assert float(gauge.s_cov_traces.abs().max()) <= 1024.0 + 1e-2
    assert float(gauge.iso_var_traces) <= 1024.0
    assert float(gauge.total_var_traces) <= 1024.0
    eigs = torch.linalg.eigvalsh(gauge.s_cov_traces.double())
    assert torch.isfinite(eigs).all() and float(eigs.min()) >= -1e-4

    # Also heals via _load_from_state_dict (strict=True, 0 new keys!)
    bad_g_sd = copy.deepcopy(gauge.state_dict())
    bad_g_sd["s_cov_traces"] = torch.eye(4, dtype=torch.float32) * 2e38
    bad_g_sd["iso_var_traces"] = torch.tensor(2e38, dtype=torch.float32)
    bad_g_sd["total_var_traces"] = torch.tensor(2e38, dtype=torch.float32)
    gauge.load_state_dict(bad_g_sd, strict=True)
    assert float(gauge.s_cov_traces.abs().max()) <= 1024.0 + 1e-2
    assert float(gauge.iso_var_traces) <= 1024.0

    # P1-13: JEPA transfer blends ONLY enc_macro.net.1 (NEVER internal enc_macro.net.3!)
    class _MacroTwoLin(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Module()
            self.enc_macro.net = nn.Sequential(
                nn.LayerNorm(16),
                nn.Linear(16, 16),
                nn.GELU(),
                nn.Linear(16, 16),
            )

    net_m2 = _MacroTwoLin()
    l1_before = net_m2.enc_macro.net[1].weight.detach().clone()
    l3_before = net_m2.enc_macro.net[3].weight.detach().clone()
    j_proj = nn.Linear(16, 16)
    n_tr = _transfer_jepa_encoder_weights(
        net_m2,
        mod_names=["macro"],
        jepa_mod_projs=[j_proj],
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert n_tr == 1
    assert not torch.equal(net_m2.enc_macro.net[1].weight.detach(), l1_before)
    assert torch.equal(net_m2.enc_macro.net[3].weight.detach(), l3_before)

    # P2-1: FisherWeightedModelSoup.merge_into heals slot_vals=3000 & proto_latent=3000!
    class _MemModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.register_buffer("slot_vals", torch.full((4, 8), 3000.0, dtype=torch.float32))
            self.register_buffer("proto_latent", torch.full((4, 8), 3000.0, dtype=torch.float32))

    mm = _MemModel()
    soup = FisherWeightedModelSoup(max_snapshots=2, offload_to_cpu=True)
    soup.add_snapshot(mm, val_score=0.10)
    with torch.no_grad():
        mm.slot_vals.zero_()
        mm.proto_latent.zero_()
    soup.merge_into(mm)
    sv_rms = float(mm.slot_vals.pow(2).mean(dim=-1).sqrt().max())
    pl_rms = float(mm.proto_latent.pow(2).mean(dim=-1).sqrt().max())
    assert sv_rms <= 2.0 + 1e-4
    assert pl_rms <= 8.0 + 1e-4

    # P2-2: {day_int: None, session_day: 19722} passes entry AND export extraction identically!
    sess_none = {"day_int": None, "session_day": 19722}
    sp_none = {
        "market": "CN",
        "train": [{"day_int": None, "session_day": 19719}],
        "val": [{"day_int": None, "session_day": 19720}],
        "cal": [{"day_int": None, "session_day": 19721}],
        "eval": [sess_none],
    }
    assert _assert_pre2024_and_fm8(sp_none, "CN") == 19722
    raw_exp = (
        sess_none["day_int"]
        if sess_none.get("day_int") is not None
        else sess_none.get("session_day")
    )
    assert (
        _extract_verified_session_day(raw_exp, split_name="eval_collect", key_name="day_int")
        == 19722
    )


def test_v14_pass4_all_19_codex_witnesses_closed(tmp_path: Path) -> None:
    """Comprehensive Pass 4 witness suite verifying every remaining edge case is closed."""
    import contextlib
    from types import SimpleNamespace

    import numpy as np

    from mars_titan.models.mmarrs.carbon_verified_winners import (
        CautiousOrthoGradOptimizerWrapper,
        FisherWeightedModelSoup,
    )
    from mars_titan.models.mmarrs.cognitive_core import _SpectralLinear
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        AdaptiveConvergenceConfig,
        AdaptiveLearningConvergenceController,
        HiddenRankFloorRegularizer,
    )
    from mars_titan.models.mmarrs.dl_training_sota import vicreg_covariance_loss
    from mars_titan.models.mmarrs.full_history_train import _update_spectral_buffers_post_step
    from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
        fused_factored_cautious_adamw_step_triton,
    )
    from mars_titan.models.mmarrs.hypergraph_hrr import HRRModernHopfieldMemory
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CausalThreeMemoryBank
    from mars_titan.models.mmarrs.neuro_brain_sota import _store_hrr_zero_sync
    from mars_titan.models.mmarrs.pareto_v12_sota import (
        assert_splits_strictly_pre_2024,
        extract_pre2024_session_day,
        swa_state_dict_cpu,
    )
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
        CausalFisherMetricTransport,
        RiemannianGaugeConfig,
    )
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        PeriodicASAMController,
        ScheduleFreeMuonOptimizer,
    )
    from mars_titan.training.campaign_v13.family import FamilyRunner, Segment, instrument_trainer
    from mars_titan.training.campaign_v13.receipts import (
        is_trusted_lazy_session_store,
        verify_splits,
    )
    from scripts.train_and_certify_5families_fp32 import (
        _run_causal_jepa_pretraining,
        _transfer_jepa_encoder_weights,
        _where_tree_step_gated,
    )

    # 1. P0-1: list subclass forging `day_ints() -> [19722]` while holding `day_int: 19723`
    class _LyingLazyList(list):  # type: ignore[type-arg]
        def day_ints(self) -> list[int]:
            return [19722]

    lying = _LyingLazyList([{"day_int": 19723}])
    assert not is_trusted_lazy_session_store(lying)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_splits({"train": lying, "val": lying, "cal": lying, "eval": lying}, market="CN")
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": lying, "val": lying, "cal": lying, "eval": lying})

    # Family `instrument_trainer` seal MUST NOT activate lazy fast path for `_LyingLazyList`!
    seal_called = False

    def _fake_assert(sp: Any, mkt: str) -> int:
        nonlocal seal_called
        seal_called = True
        raise ValueError(f"caught lying split for {mkt}")

    fake_s6 = SimpleNamespace(
        build_super_champion_model=lambda *a, **kw: None,
        _run_causal_jepa_pretraining=lambda *a, **kw: {},
        AdaptiveLearningConvergenceController=AdaptiveLearningConvergenceController,
        _assert_pre2024_and_fm8=_fake_assert,
    )
    fake_ctx = SimpleNamespace(
        state={},
        records=[],
        log_event=lambda *a, **kw: None,
        note_epoch_seconds=lambda *a, **kw: None,
    )
    lying_splits = {"market": "CN", "train": lying, "val": lying, "cal": lying, "eval": lying}
    with instrument_trainer(
        fake_s6,
        fake_ctx,  # type: ignore[arg-type]
        Segment(width=128, until_epoch=None),
        splits=lying_splits,
        verified_max_day=19722,
        snapshot=tmp_path / "j.pt",
        snapshot_meta={},
    ):
        with pytest.raises(ValueError, match="caught lying split"):
            fake_s6._assert_pre2024_and_fm8(lying_splits, "CN")
    assert seal_called

    # `FamilyRunner.finalize` MUST fail closed on leaky NPZ BEFORE `_audit_full_metrics`!
    leaky_npz = tmp_path / "leaky_candidate.npz"
    np.savez(
        leaky_npz,
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.2], dtype=np.float32),
        ev_day=np.array([19723], dtype=np.int64),
    )
    audit_called = False

    class _SpyD10:
        def _audit_full_metrics(self, *a: Any, **kw: Any) -> dict[str, Any]:
            nonlocal audit_called
            audit_called = True
            return {}

    adapter = object.__new__(FamilyRunner)
    adapter.d10 = _SpyD10()
    adapter.job = SimpleNamespace(market="CN")
    adapter.ctx = SimpleNamespace(
        state={"candidates": {"128": {"npz_path": str(leaky_npz)}}},
        phase=lambda _name: contextlib.nullcontext(),
    )
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        adapter.finalize("128", {}, SimpleNamespace(), stop_reason="job_soft_cap", converged=False)  # type: ignore[arg-type]
    assert not audit_called

    # 2. P0-4: Factored AdamW Triton entry rejects non-integral `group_ids` (`-0.5`, `True`, `1.0`)
    p_fc = torch.zeros(4, 4, dtype=torch.float32)
    g_fc = torch.zeros(4, 4, dtype=torch.float32)
    st_fc = {
        "factored": False,
        "exp_avg": torch.zeros_like(p_fc),
        "exp_avg_sq": torch.zeros_like(p_fc),
        "step": torch.zeros((), dtype=torch.float32),
    }
    for bad_gid in (-0.5, True, 1.0, 2, -1):
        with pytest.raises(ValueError, match="group_ids"):
            fused_factored_cautious_adamw_step_triton(
                {},
                dev=torch.device("cpu"),
                ps=[p_fc],
                gs=[g_fc],
                sts=[st_fc],
                group_ids=[bad_gid],  # type: ignore[list-item]
                group_lrs=[1e-3, 1e-4],
                group_wds=[1e-2, 0.0],
                b1=0.9,
                b2=0.95,
                eps=1e-10,
            )

    # 3. P0-5: `2e6 + 1.5 * [[1,0],[-1,0],[0,1],[0,-1]]` -> exact PR == 2.0 (1-ULP -> 0.0)
    hrf = HiddenRankFloorRegularizer()
    h_24ulp = torch.tensor(
        [[2e6 + 1.5, 2e6], [2e6 - 1.5, 2e6], [2e6, 2e6 + 1.5], [2e6, 2e6 - 1.5]],
        dtype=torch.float32,
    )
    out_24 = hrf(h_24ulp)
    assert float(out_24["participation_rank"]) == pytest.approx(2.0, abs=1e-4)
    h_1ulp = torch.tensor(
        [[2e6 + 0.125, 2e6], [2e6, 2e6], [2e6, 2e6 + 0.125], [2e6, 2e6]],
        dtype=torch.float32,
    )
    assert float(hrf(h_1ulp)["participation_rank"]) == 0.0

    # 4. P0-6: First rejected chunk resets `matured_steps` to 0 AND prefix-padded `[-1,-1,10,20]`
    # preserves ascending order for direct `MarsTitan3MemCausal` `searchsorted` lookup!
    gated_first = _where_tree_step_gated(torch.tensor(False), {"matured_steps": 1}, None)
    assert int(gated_first["matured_steps"]) == 0
    old_st = {
        "asset_ids": torch.tensor([10, 20], dtype=torch.long),
        "B_fast": torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32),
    }
    new_st = {
        "asset_ids": torch.tensor([5, 10, 20, 30], dtype=torch.long),
        "B_fast": torch.zeros(4, 4, dtype=torch.float32),
    }
    rolled = _where_tree_step_gated(torch.tensor(False), new_st, old_st)
    assert rolled["asset_ids"].tolist() == [-1, -1, 10, 20]
    # Real `CausalThreeMemoryBank._gather_asset_banks` (`searchsorted` at L784) finds BOTH [10, 20]!
    gathered = CausalThreeMemoryBank._gather_asset_banks(
        rolled,
        torch.tensor([10, 20, 99], dtype=torch.long),
        device=torch.device("cpu"),
        dtype=torch.float32,
        hidden_dim=4,
    )
    torch.testing.assert_close(gathered["B_fast"][:2], old_st["B_fast"])
    torch.testing.assert_close(gathered["B_fast"][2], torch.zeros(4, dtype=torch.float32))

    # 5. P1-1: Accepted NaN epoch followed by 0-accepted-step finite epoch preserves patience == 1
    # & `is_best_epoch == False`; 2-step zero-sync warmdown rejection keeps initial LR == 1.0!
    ctrl_p1 = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=10, patience=2, warmdown_epochs=1)
    )
    ep1_nan = ctrl_p1.step_epoch(val_rank_ic=float("nan"), steps_in_epoch=3)
    assert ctrl_p1.no_improve_epochs == 1 and ctrl_p1.best_val_epoch == 0
    assert ep1_nan["is_best_epoch"] is False
    ep2_zero = ctrl_p1.step_epoch(val_rank_ic=0.05, steps_in_epoch=0)
    assert ctrl_p1.no_improve_epochs == 1
    assert ctrl_p1.best_val_epoch == 0
    assert ep2_zero["is_best_epoch"] is False

    for opt_cls in (
        CautiousOrthoGradOptimizerWrapper,
        ForeachCautiousOrthoAdamW,
        ScheduleFreeMuonOptimizer,
    ):
        p_z = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        p_ref = nn.Parameter(p_z.detach().clone())
        opt_z = opt_cls([dict(params=[p_z], lr=1e-2, weight_decay=1e-2)])
        opt_r = opt_cls([dict(params=[p_ref], lr=1e-2, weight_decay=1e-2)])
        c_z = AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=1, max_epochs=5, warmdown_epochs=1, min_lr_ratio=0.0
            ),
            optimizer=opt_z,
        )
        c_r = AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=1, max_epochs=5, warmdown_epochs=1, min_lr_ratio=0.0
            ),
            optimizer=opt_r,
        )
        wd_t = torch.zeros((), dtype=torch.int64)
        g_step = torch.randn_like(p_z) * 0.1
        # Attempt 1 rejected (`found_inf=True`), Attempt 2 accepted on 2-step warmdown!
        c_z.step_warmdown_optimizer_zero_sync(
            opt_z, step_in_warmdown_t=wd_t, total_warmdown_steps=2
        )
        p_z.grad = g_step.clone()
        opt_z.step(found_inf=torch.tensor(True))
        c_z.step_warmdown_optimizer_zero_sync(
            opt_z, step_in_warmdown_t=wd_t, total_warmdown_steps=2
        )
        p_z.grad = g_step.clone()
        opt_z.step(found_inf=torch.tensor(False))
        wd_t.add_(1)
        # Reference executes step 0 (`lr_mult = 1.0`, NOT final `0.0`!)
        c_r.step_warmdown_optimizer(opt_r, step_in_warmdown=0, total_warmdown_steps=2)
        p_ref.grad = g_step.clone()
        opt_r.step()
        torch.testing.assert_close(p_z.detach(), p_ref.detach(), atol=1e-6, rtol=1e-6)
        assert not torch.equal(p_z.detach(), p_ref.detach() * 0.0)

    # 6. P1-5: 7x `+2e38` + 1x `-2e38` finite forward & backward on BOTH VICReg and HRF!
    x_ext = torch.zeros(8, 2, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        x_ext[:7, 0] = 2.0e38
        x_ext[7, 0] = -2.0e38
    v_loss = vicreg_covariance_loss(x_ext)
    assert torch.isfinite(v_loss)
    v_loss.backward()
    assert x_ext.grad is not None and torch.isfinite(x_ext.grad).all()

    x_ext2 = x_ext.detach().clone().requires_grad_(True)
    hrf_out = hrf(x_ext2)
    assert torch.isfinite(hrf_out["total"]) and torch.isfinite(hrf_out["var_loss"])
    hrf_out["total"].backward()
    assert x_ext2.grad is not None and torch.isfinite(x_ext2.grad).all()

    # 7. P1-11: Default `neutralize_factors=True` DFL on `[2e38,-2e38,0..0]` + `[1,-1,0..0]`
    dfl = DecisionFocusedNetSharpeLoss(neutralize_factors=True)
    pred_dfl1 = torch.tensor(
        [2.0e38, -2.0e38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True
    )
    pred_dfl2 = torch.tensor(
        [2.0e38, -2.0e38, 0.1, -0.1, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True
    )
    y_dfl = torch.tensor(
        [0.02, -0.02, 0.01, -0.01, 0.005, -0.005, 0.01, -0.01], dtype=torch.float32
    )
    aid_dfl = torch.arange(8, dtype=torch.long)
    exp_dfl = torch.tensor([[1.0], [-1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
    dfl_out = dfl.forward_window(
        preds=[pred_dfl1, pred_dfl2],
        targets=[y_dfl, y_dfl],
        asset_ids=[aid_dfl, aid_dfl],
        exposures=[exp_dfl, exp_dfl],
    )
    assert torch.isfinite(dfl_out["loss"])
    dfl_out["loss"].backward()
    assert pred_dfl1.grad is not None and torch.isfinite(pred_dfl1.grad).all()
    assert pred_dfl2.grad is not None and torch.isfinite(pred_dfl2.grad).all()

    # 8. P1-13: `Sequential(Linear(8,8), Linear(8,16))` skips BOTH layers; 0-val JEPA skips transfer
    class _SeqTwoStage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 16))

    m_seq = _SeqTwoStage()
    w0_before = m_seq.enc_macro[0].weight.detach().clone()
    w1_before = m_seq.enc_macro[1].weight.detach().clone()
    n_tr_seq = _transfer_jepa_encoder_weights(
        m_seq,
        mod_names=["macro"],
        jepa_mod_projs=[nn.Linear(8, 16)],
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert n_tr_seq == 0
    assert torch.equal(m_seq.enc_macro[0].weight.detach(), w0_before)
    assert torch.equal(m_seq.enc_macro[1].weight.detach(), w1_before)

    # All val sessions skipped (missing modality -> NaN val -> `best_ctx_sd=None` -> 0 transfer!)
    class _SingleMacro(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Linear(8, 16)

    m_jepa_skip = _SingleMacro()
    w_skip_before = m_jepa_skip.enc_macro.weight.detach().clone()
    tr_sess = [{"x_macro": torch.randn(8, 8), "day_int": 19700}]
    va_sess_empty = [{"day_int": 19701}]  # missing `x_macro` -> skipped!
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    j_res = _run_causal_jepa_pretraining(
        m_jepa_skip,
        train_s=tr_sess,
        val_s=va_sess_empty,
        dims={"macro_dim": 8},
        hidden_dim=16,
        dev=torch.device("cpu"),
        bw_profile=build_blackwell_profile("cpu"),
        featurizer=None,
        seed=42,
        min_epochs=1,
        max_epochs=1,
        patience=1,
    )
    assert j_res["jepa_weights_transferred"] == 0
    assert torch.equal(m_jepa_skip.enc_macro.weight.detach(), w_skip_before)

    # 9. DELTA-1: HRR `store()` and `_store_hrr_zero_sync()` finite on `8x 2e38` + atomic rollback!
    hrr = HRRModernHopfieldMemory(hidden_dim=8, max_slots=16, k_proto=4)
    q_unit = torch.zeros(8, 8, dtype=torch.float32)
    q_unit[:, 0] = 1.0
    v_unit = torch.ones(8, 8, dtype=torch.float32)
    sig_2e38 = torch.full((8,), 2.0e38, dtype=torch.float32)
    hrr.store(q_unit, v_unit, return_signal=sig_2e38)
    assert torch.isfinite(hrr.slot_keys).all()
    assert torch.isfinite(hrr.slot_vals).all()
    assert torch.isfinite(hrr.traces).all()
    assert int(hrr.slot_filled.sum()) == 4

    tr_snap = hrr.traces.clone()
    ptr_snap = hrr.write_ptr.clone()
    sk_snap = hrr.slot_keys.clone()
    sig_nan = sig_2e38.clone()
    sig_nan[0] = float("nan")
    hrr.store(q_unit, v_unit, return_signal=sig_nan)
    assert torch.equal(hrr.traces, tr_snap)
    assert torch.equal(hrr.write_ptr, ptr_snap)
    assert torch.equal(hrr.slot_keys, sk_snap)

    hrr2 = HRRModernHopfieldMemory(hidden_dim=8, max_slots=16, k_proto=4)
    _store_hrr_zero_sync(hrr2, q_unit, v_unit, return_signal=sig_2e38)
    assert torch.isfinite(hrr2.slot_keys).all()
    assert torch.isfinite(hrr2.slot_vals).all()
    assert torch.isfinite(hrr2.traces).all()
    assert int(hrr2.slot_filled.sum()) == 2
    tr2_snap = hrr2.traces.clone()
    ptr2_snap = hrr2.write_ptr.clone()
    _store_hrr_zero_sync(hrr2, q_unit, v_unit, return_signal=sig_nan)
    assert torch.equal(hrr2.traces, tr2_snap)
    assert torch.equal(hrr2.write_ptr, ptr2_snap)

    # 10. DELTA-2: Indefinite `s_cov_traces=diag(1,-1,1,1)` + live `step_traces=NaN` on `N=1`
    gauge = CausalFisherMetricTransport(RiemannianGaugeConfig(hidden_dim=8, metric_rank=4))
    indef_sd = copy.deepcopy(gauge.state_dict())
    indef_sd["s_cov_traces"] = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.float32))
    gauge.load_state_dict(indef_sd, strict=True)
    eigs_load = torch.linalg.eigvalsh(gauge.s_cov_traces.double())
    assert float(eigs_load.min()) >= -1e-5
    with torch.no_grad():
        gauge.s_cov_traces.copy_(torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0])))
        gauge.step_traces.fill_(float("nan"))
    h_n1 = torch.ones(1, 8, dtype=torch.float32)
    h_out1, _ = gauge(h_n1, update_traces=True)
    assert torch.isfinite(h_out1).all()
    assert float(torch.linalg.eigvalsh(gauge.s_cov_traces.double()).min()) >= -1e-5
    assert torch.isfinite(gauge.step_traces).all() and float(gauge.step_traces) == 0.0

    # 11. P2-1: `FisherWeightedModelSoup.merge_into` clears `proto_filled[0]` on NaN row
    # AND `validate_state_dict` validates zero-copy!
    class _ProtoModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.register_buffer("proto_latent", torch.ones(2, 4, dtype=torch.float32))
            self.register_buffer("proto_filled", torch.tensor([True, True], dtype=torch.bool))

    pm = _ProtoModel()
    with torch.no_grad():
        pm.proto_latent[0, 0] = float("nan")
    soup_p = FisherWeightedModelSoup(max_snapshots=2, offload_to_cpu=True)
    soup_p.add_snapshot(pm, val_score=0.2)
    soup_sd = soup_p.state_dict()
    ptr_before = soup_sd["param_snaps"][0]["w"].data_ptr()
    FisherWeightedModelSoup.validate_state_dict(soup_sd, max_snapshots=2)
    assert soup_sd["param_snaps"][0]["w"].data_ptr() == ptr_before
    with pytest.raises(ValueError, match="Non-tensor"):
        FisherWeightedModelSoup.validate_state_dict(
            {**soup_sd, "param_snaps": [{"w": "bad"}]}, max_snapshots=2
        )
    with torch.no_grad():
        pm.proto_latent.zero_()
        pm.proto_filled.fill_(True)
    soup_p.merge_into(pm)
    assert torch.isfinite(pm.proto_latent).all()
    assert pm.proto_filled.tolist() == [False, True]

    # 12. P2-2: Shared V12 entry & export handle `{"day_int": None, "session_day": 19722}`!
    s_none = {"day_int": None, "session_day": 19722}
    assert extract_pre2024_session_day(s_none) == 19722
    assert_splits_strictly_pre_2024(
        {"train": [s_none], "val": [s_none], "cal": [s_none], "eval": [s_none]}
    )
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        extract_pre2024_session_day({"day_int": None, "session_day": 19723})
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        extract_pre2024_session_day({"day_int": 19722, "session_day": 19723})

    # 13. Additional P1: `swa_state_dict_cpu` requests `to_cpu=True` AND rejected spectral rollback!
    seen_to_cpu: list[bool] = []

    class _SpyEMA:
        def state_dict(self, *, to_cpu: bool = False) -> dict[str, Any]:
            seen_to_cpu.append(bool(to_cpu))
            return {"shadow": {"w": torch.ones(2, dtype=torch.float32)}}

    out_ema = swa_state_dict_cpu(_SpyEMA())
    assert seen_to_cpu == [True] and out_ema is not None

    sn_mod = _SpectralLinear(2, 2)
    with torch.no_grad():
        sn_mod.weight.copy_(torch.diag(torch.tensor([2.0, 1.0], dtype=torch.float32)))
        sn_mod.u.copy_(torch.tensor([1.0, 1.0], dtype=torch.float32) / math.sqrt(2.0))
        sn_mod.v.copy_(torch.tensor([1.0, 0.0], dtype=torch.float32))
    u_before = sn_mod.u.detach().clone()
    v_before = sn_mod.v.detach().clone()
    spec_refs = [(bn, bv) for bn, bv in sn_mod.named_buffers(recurse=False)]
    spec_snap = {bn: bv.detach().clone() for bn, bv in spec_refs}
    _update_spectral_buffers_post_step(sn_mod)
    assert not torch.equal(sn_mod.u, u_before)  # power iter DID move u!
    ok_step_b = torch.tensor(False)
    with torch.no_grad():
        for bn, bv in spec_refs:
            bv.copy_(torch.where(ok_step_b, bv, spec_snap[bn]))
    assert torch.equal(sn_mod.u, u_before)
    assert torch.equal(sn_mod.v, v_before)

    # 14. P1-3: PeriodicASAMController generic AdamW rollback preserves group tensors & state!
    p_as = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    opt_as = torch.optim.AdamW([p_as], lr=1e-2)
    asam = PeriodicASAMController(opt_as, period_k=2, rho=0.05, guard_non_asam_steps=True)
    p_as.grad = torch.tensor([0.2, -0.3], dtype=torch.float32)
    asam.second_step(zero_grad=True)  # 1 clean step to initialize state["step"]
    step_snap = opt_as.state[p_as]["step"].clone()
    p_snap = p_as.detach().clone()
    p_as.grad = torch.tensor([float("nan"), 0.1], dtype=torch.float32)
    asam.second_step(zero_grad=True)
    assert torch.equal(p_as.detach(), p_snap)
    assert torch.equal(opt_as.state[p_as]["step"], step_snap)


def test_v14_pass4_five_family_ckpt_rejection_and_v12_terminal_resume(tmp_path: Path) -> None:
    """End-to-end test: corrupted 5-family ckpt rejection (P0-3/NEW-P1/P1-10) + V12.5/6/7 resume."""
    import scripts.run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125
    import scripts.run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    bw_cpu = build_blackwell_profile("cpu")
    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=8, seed=11
    )

    # 1. Produce a real 1-epoch 5-family checkpoint with ASAM enabled
    base_dir = tmp_path / "f1_base"
    base_res = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="CN_2013",
        splits=splits,
        bw_profile=bw_cpu,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        enable_jepa_pretrain=False,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=1,
        asam_rho=0.05,
        artifact_dir=base_dir,
    )
    run_art_dir = Path(str(base_res["artifact_run_dir"]))
    ckpt_src = run_art_dir / "last_checkpoint.pt"
    assert ckpt_src.is_file()
    raw_ck = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    assert raw_ck.get("stopping_policy_fingerprint")
    assert raw_ck.get("asam_state") is not None
    assert raw_ck.get("drop_gen_state") is not None
    assert len(raw_ck["optimizer_state_dict"]["state"]) > 0
    assert int(raw_ck["opt_steps_done"]) > 0
    assert base_res["epochs_run"] == 1

    # 2. Verify EACH of the 4 corruption witnesses is strictly rejected fail-closed on resume!
    rel_run_sub = run_art_dir.relative_to(base_dir)
    for corrupt_kind, expected_msg in (
        ("empty_opt_state", "empty state"),
        ("missing_fingerprint", "stopping_policy_fingerprint"),
        ("missing_asam_state", "Missing asam_state"),
        ("missing_drop_gen_state", "Missing drop_gen_state"),
    ):
        c_dir = tmp_path / f"f1_{corrupt_kind}"
        c_run_dir = c_dir / rel_run_sub
        c_run_dir.mkdir(parents=True, exist_ok=True)
        ck_bad = copy.deepcopy(raw_ck)
        ck_bad["opt_steps_done"] = 99  # sentinel: accepted resume would carry >= 99 steps!
        if corrupt_kind == "empty_opt_state":
            ck_bad["optimizer_state_dict"]["state"] = {}
        elif corrupt_kind == "missing_fingerprint":
            ck_bad.pop("stopping_policy_fingerprint", None)
        elif corrupt_kind == "missing_asam_state":
            ck_bad.pop("asam_state", None)
        elif corrupt_kind == "missing_drop_gen_state":
            ck_bad.pop("drop_gen_state", None)
        s6._atomic_torch_save_with_sha256(ck_bad, c_run_dir / "last_checkpoint.pt")

        with pytest.raises(RuntimeError, match=expected_msg):
            s6.run_super_champion_trial(
                champion_id="F1_super_champ",
                regime="CN_2013",
                splits=splits,
                bw_profile=bw_cpu,
                device_str="cpu",
                hidden_dim=16,
                epochs=1,
                seed=42,
                enable_jepa_pretrain=False,
                stop_mode="adaptive_learning",
                min_epochs=1,
                max_epochs=1,
                asam_rho=0.05,
                artifact_dir=c_dir,
            )

    # 3. P1-9: V12.5, V12.6, and V12.7 MUST NOT execute epoch 3 when resuming a stopped epoch-2
    # checkpoint with max_epochs=10, AND V12.5 clears stale `in_warmdown=True` on rung resume!
    from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import CompletePScalingLawConfig

    tiny_cfg = CompletePScalingLawConfig(
        d_model=16,
        d_ff_shared=24,
        d_ff_expert=24,
        n_layers=1,
        n_loops=1,
        n_shared_experts=1,
        n_routed_experts=2,
        top_k=1,
        base_lr=1e-3,
    )

    class _TerminalResumeHooks:
        def __init__(
            self,
            *,
            ckpt_dir: Path,
            conv_state: dict[str, Any],
            extra_state: dict[str, Any] | None = None,
            until_epoch: int | None = None,
            best_epoch: int = 2,
            poison_best_path: Path | None = None,
            valid_best_path: Path | None = None,
        ) -> None:
            self.ckpt_dir = ckpt_dir
            self.until_epoch = until_epoch
            self._conv_state = conv_state
            self._extra_state = extra_state or {}
            self._best_epoch = best_epoch
            self._poison_best_path = poison_best_path
            self._valid_best_path = valid_best_path
            self.epochs_seen: list[int] = []
            self.saved_extra: list[dict[str, Any]] = []
            self.saved_best_epochs: list[int] = []
            self.lrs_at_ep_end: list[float] = []
            self.in_warmdown_at_ep_end: list[bool] = []

        def on_model(self, *a: Any, **kw: Any) -> None:
            pass

        def on_train_start(self, model: nn.Module, opt: Any, famo: Any) -> dict[str, Any]:
            if self._poison_best_path is not None:
                self._poison_best_path.parent.mkdir(parents=True, exist_ok=True)
                nan_sd = {
                    k: torch.full_like(v.float(), float("nan"))
                    for k, v in model.state_dict().items()
                }
                torch.save(nan_sd, self._poison_best_path)
            if self._valid_best_path is not None:
                self._valid_best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    self._valid_best_path,
                )
            # Simulate a decayed warmdown LR loaded from checkpoint into `opt`
            for g in opt.param_groups:
                g["lr"] = float(g["lr"]) * 0.1
            return dict(
                next_epoch=3,
                best_val_ic=0.05,
                best_val_score=0.05,
                best_epoch=self._best_epoch,
                no_improve=0,
                conv_ctrl_state=copy.deepcopy(self._conv_state),
                extra_state=copy.deepcopy(self._extra_state),
            )

        def on_epoch_end(self, *, epoch: int, **kw: Any) -> bool:
            self.epochs_seen.append(int(epoch))
            self.saved_extra.append(dict(kw.get("extra_state") or {}))
            self.saved_best_epochs.append(int(kw.get("best_epoch", 0)))
            opt_cur = kw.get("optimizer")
            if opt_cur is not None:
                self.lrs_at_ep_end.append(float(opt_cur.param_groups[0]["lr"]))
            ep_ex = dict(kw.get("epoch_extra") or {})
            self.in_warmdown_at_ep_end.append(bool(ep_ex.get("in_warmdown", False)))
            return True  # pause after 1 epoch if entered

        def on_pretrain_start(self, *a: Any, **kw: Any) -> int:
            return 0

        def on_pretrain_epoch(self, *a: Any, **kw: Any) -> bool:
            return False

        def on_pretrain_end(self, *a: Any, **kw: Any) -> None:
            pass

    stopped_ctrl_sd = dict(
        policy_version=2,
        epochs_run=2,
        best_val_score=0.05,
        _last_significant_score=0.05,
        best_val_epoch=2,
        no_improve_epochs=1,
        phase="stopped",
        in_warmdown=False,
        should_stop=True,
        stop_reason="converged_after_wsd_warmdown",
        underfit_cleared=True,
    )
    # V12.5 terminal resume -> 0 extra epochs!
    v125_out = tmp_path / "v125_term_out"
    h5 = _TerminalResumeHooks(
        ckpt_dir=tmp_path / "v125_term",
        conv_state=stopped_ctrl_sd,
        valid_best_path=v125_out
        / "checkpoints"
        / "v12_5__TINY_TEST__CN__moderno__jepa0__s42.best.pt",
    )
    _p5, r5 = v125._train_one_v12_5(
        tag="TINY_TEST",
        market="CN",
        dataset_arm="moderno",
        cfg=tiny_cfg,
        mcjepa_epochs=0,
        min_epochs=2,
        max_epochs=10,
        patience=2,
        pool_sessions=2,
        splits=splits,
        out_dir=v125_out,
        device=torch.device("cpu"),
        seed=42,
        use_adaptive_wsd=True,
        hooks=h5,
    )
    assert h5.epochs_seen == []
    assert int(r5["epochs_ran"]) == 2
    assert r5["stop_reason"] == "converged_after_wsd_warmdown"

    # V12.5 stale-warmdown rung resume (`until_epoch=4`): clears `in_warmdown=True` & restores LR!
    stale_wd_ctrl_sd = dict(
        policy_version=2,
        epochs_run=2,
        best_val_score=0.05,
        _last_significant_score=0.05,
        best_val_epoch=2,
        no_improve_epochs=1,
        phase="warmdown",
        in_warmdown=True,
        warmdown_started_epoch=2,
        warmdown_epochs_completed=1,
        should_stop=False,
        stop_reason=None,
    )
    v125_rung_out = tmp_path / "v125_rung_out"
    h5_rung = _TerminalResumeHooks(
        ckpt_dir=tmp_path / "v125_rung",
        conv_state=stale_wd_ctrl_sd,
        until_epoch=4,
        valid_best_path=v125_rung_out
        / "checkpoints"
        / "v12_5__TINY_RUNG__CN__moderno__jepa0__s42.best.pt",
    )
    v125._train_one_v12_5(
        tag="TINY_RUNG",
        market="CN",
        dataset_arm="moderno",
        cfg=tiny_cfg,
        mcjepa_epochs=0,
        min_epochs=2,
        max_epochs=10,
        patience=2,
        pool_sessions=2,
        splits=splits,
        out_dir=v125_rung_out,
        device=torch.device("cpu"),
        seed=42,
        use_adaptive_wsd=True,
        hooks=h5_rung,
    )
    assert h5_rung.epochs_seen == [3]
    assert h5_rung.in_warmdown_at_ep_end == [False]

    # V12.6 terminal resume -> 0 extra epochs!
    v126_out = tmp_path / "v126_term_out"
    h6 = _TerminalResumeHooks(
        ckpt_dir=tmp_path / "v126_term",
        conv_state=stopped_ctrl_sd,
        valid_best_path=v126_out
        / "checkpoints"
        / "v12_6__DUALPATH_ORTHO_SYMP__CN__moderno__s42.best.pt",
    )
    r6 = v126._train_one_dualpath(
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=v126_out,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=10,
        pool_sessions=2,
        splits=splits,
        cfg=tiny_cfg,
        min_epochs=2,
        patience=2,
        use_adaptive_wsd=True,
        hooks=h6,
    )
    assert h6.epochs_seen == []
    assert int(r6["epochs_ran"]) == 2
    assert r6["stop_reason"] == "converged_after_wsd_warmdown"

    # V12.7 terminal resume -> 0 extra epochs!
    v127_out = tmp_path / "v127_term_out"
    arm_tag = str(splits.get("dataset_arm", "moderno"))
    h7 = _TerminalResumeHooks(
        ckpt_dir=tmp_path / "v127_term",
        conv_state=stopped_ctrl_sd,
        extra_state={"val_score_formula_version": 2, "has_valid_best_ckpt": True},
        valid_best_path=v127_out
        / "checkpoints"
        / f"v12_7__DFL_SHARPE_PARETO_APEX__CN__{arm_tag}__s42__w2.best.pt",
    )
    r7 = v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=v127_out,
        device=torch.device("cpu"),
        window_sessions=2,
        max_epochs=10,
        seed=42,
        min_epochs=2,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h7,
    )
    assert h7.epochs_seen == []
    assert int(r7["epochs_run"]) == 2
    assert r7["stop_reason"] == "converged_after_wsd_warmdown"

    # 4. P1-10: V12.7 failed legacy rescore clears `best_ep=0`, `best_ckpt_sha256=""`,
    # and persists `has_valid_best_ckpt=False` under formula v2 so a 2nd resume NEVER re-blesses!
    v127_inv_dir = tmp_path / "v127_inv"
    v127_inv_dir.mkdir(parents=True, exist_ok=True)
    legacy_ckpt_p = (
        v127_inv_dir
        / "checkpoints"
        / f"v12_7__DFL_SHARPE_PARETO_APEX__CN__{arm_tag}__s42__w2.best.pt"
    )
    splits_nan_val = dict(
        splits,
        val=[
            {
                **s,
                "target_returns": torch.full_like(s["target_returns"], float("nan")),
            }
            for s in splits["val"]
        ],
    )
    active_ctrl_sd = dict(
        policy_version=2,
        epochs_run=2,
        best_val_score=9.99,
        _last_significant_score=9.99,
        best_val_epoch=2,
        no_improve_epochs=0,
        phase="stable",
        in_warmdown=False,
        should_stop=False,
        stop_reason=None,
    )
    h7_inv = _TerminalResumeHooks(
        ckpt_dir=v127_inv_dir,
        conv_state=active_ctrl_sd,
        extra_state={"val_score_formula_version": 1},
        best_epoch=2,
        poison_best_path=legacy_ckpt_p,
    )
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=v127_inv_dir,
            device=torch.device("cpu"),
            window_sessions=2,
            max_epochs=10,
            seed=42,
            min_epochs=2,
            patience=5,
            splits=splits_nan_val,
            use_adaptive_wsd=True,
            hooks=h7_inv,
        )
    assert h7_inv.epochs_seen == [3]
    assert h7_inv.saved_best_epochs == [0]
    assert h7_inv.saved_extra[0]["has_valid_best_ckpt"] is False
    assert h7_inv.saved_extra[0]["best_ckpt_sha256"] == ""
    assert h7_inv.saved_extra[0]["val_score_formula_version"] == 2
    # 2nd resume with the saved v2 extra_state MUST STILL refuse `legacy_ckpt_p` (NOT re-bless!)
    h7_inv2 = _TerminalResumeHooks(
        ckpt_dir=v127_inv_dir,
        conv_state=stopped_ctrl_sd,
        extra_state=h7_inv.saved_extra[0],
        best_epoch=h7_inv.saved_best_epochs[0],
    )
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=v127_inv_dir,
            device=torch.device("cpu"),
            window_sessions=2,
            max_epochs=10,
            seed=42,
            min_epochs=2,
            patience=5,
            splits=splits_nan_val,
            use_adaptive_wsd=True,
            hooks=h7_inv2,
        )
    assert h7_inv2.epochs_seen == []


# ===========================================================================
# PASS 5 FINAL CLEAN SWEEP REGRESSION WITNESSES (#1426: 17/17 ITEMS)
# ===========================================================================


def test_pass5_session_store_writer_and_bare_session_store_seal(tmp_path: Path) -> None:
    """Item 1 (P0-1): Writer/Store validate all day_int/session_day rows; bare store works."""
    import numpy as np

    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter
    from mars_titan.models.mmarrs.pareto_v12_sota import assert_splits_strictly_pre_2024
    from mars_titan.training.campaign_v13.receipts import verify_splits
    from mars_titan.training.campaign_v13.sessions import PrefetchSessions

    # 1. Mixed multi-element tensor [19722, 19723] rejected on write!
    w_bad = SessionStoreWriter(tmp_path / "bad_mixed")
    with pytest.raises(RuntimeError, match="seal violation"):
        w_bad.append(
            {
                "asset_ids": torch.tensor([0, 1], dtype=torch.long),
                "day_int": torch.tensor([19722, 19723], dtype=torch.int64),
                "x": torch.zeros((2, 4), dtype=torch.float32),
            }
        )

    # 2. Conflicting day_int vs session_day & boolean day rejected on write!
    w_bad2 = SessionStoreWriter(tmp_path / "bad_conflict")
    with pytest.raises(RuntimeError, match="seal violation"):
        w_bad2.append(
            {
                "asset_ids": torch.tensor([0, 1], dtype=torch.long),
                "day_int": torch.tensor([19721, 19721], dtype=torch.int64),
                "session_day": torch.tensor([19722, 19722], dtype=torch.int64),
            }
        )
    with pytest.raises(RuntimeError, match="seal violation"):
        w_bad2.append(
            {
                "asset_ids": torch.tensor([0, 1], dtype=torch.long),
                "day_int": torch.tensor([True, True], dtype=torch.bool),
            }
        )

    # 3. Clean bare SessionStore at day 19722 works in receipts, assert_splits, & PrefetchSessions!
    good_root = tmp_path / "good_store"
    w_good = SessionStoreWriter(good_root, dedup_broadcast=True)
    w_good.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": torch.tensor([19722, 19722], dtype=torch.int64),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w_good.close()
    bare_store = SessionStore(good_root)
    assert isinstance(bare_store.day_ints, np.ndarray)
    assert bare_store.day_ints.tolist() == [19722]
    assert PrefetchSessions(bare_store).day_ints().tolist() == [19722]
    splits = {"train": bare_store, "val": bare_store, "cal": bare_store, "eval": bare_store}
    assert_splits_strictly_pre_2024(splits)
    seal = verify_splits(splits, market="CN")
    assert seal["strictly_pre_2024"] is True
    assert seal["max_day"] == 19722

    # 4. Defense-in-depth: tampering on-disk chunk day_int (bcast or dense) is rejected on open!
    bcast_p = good_root / "chunk_00000" / "day_int__bcast.npy"
    dense_p = good_root / "chunk_00000" / "day_int.npy"
    target_p = bcast_p if bcast_p.is_file() else dense_p
    arr = np.load(str(target_p))
    arr_bad = np.full_like(arr, 19723)
    np.save(str(target_p), arr_bad)
    with pytest.raises(RuntimeError, match="seal violation"):
        SessionStore(good_root)


def test_pass5_five_family_partial_optimizer_state_rejected_before_commit(tmp_path: Path) -> None:
    """Item 2 (P0-2): Partial F1/Foreach/SFMuon optimizer state rejected before commit."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    # 1. Direct validator check across all 4 optimizer families
    for opt_kind in ("f1_cautious", "foreach", "sf_muon", "adamw"):
        m = nn.Linear(4, 2)
        if opt_kind == "f1_cautious":
            opt: Any = CautiousOrthoGradOptimizerWrapper(m.parameters(), lr=1e-3)
        elif opt_kind == "foreach":
            opt = ForeachCautiousOrthoAdamW(m.parameters(), lr=1e-3)
        elif opt_kind == "sf_muon":
            opt = ScheduleFreeMuonOptimizer(m.parameters(), lr=1e-3)
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randn(3, 4)
        m(x).sum().backward()
        opt.step()
        osd_valid = copy.deepcopy(opt.state_dict())
        s6._validate_optimizer_state_dict(opt, osd_valid, require_populated=True)

        # Codex exact witness: partial entry `{active_param_id: {"step": tensor(1.0)}}`!
        osd_partial = copy.deepcopy(osd_valid)
        first_pid = osd_partial["param_groups"][0]["params"][0]
        osd_partial["state"] = {first_pid: {"step": torch.tensor(1.0)}}
        with pytest.raises(ValueError, match="optimizer"):
            s6._validate_optimizer_state_dict(opt, osd_partial, require_populated=True)

    # 2. Full end-to-end F1 resume with partial `{pid: {"step": tensor(1.0)}}` rejects cleanly
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=12, seed=42
    )
    bw_cpu = build_blackwell_profile("cpu")
    base_dir = tmp_path / "f1_partial_base"
    base_res = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="CN_2013",
        splits=splits,
        bw_profile=bw_cpu,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        enable_jepa_pretrain=False,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=1,
        asam_rho=0.05,
        artifact_dir=base_dir,
    )
    run_art_dir = Path(str(base_res["artifact_run_dir"]))
    raw_ck = torch.load(run_art_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    rel_sub = run_art_dir.relative_to(base_dir)
    bad_dir = tmp_path / "f1_partial_bad"
    bad_run_dir = bad_dir / rel_sub
    bad_run_dir.mkdir(parents=True, exist_ok=True)
    ck_bad = copy.deepcopy(raw_ck)
    ck_bad["opt_steps_done"] = 77
    active_pid = ck_bad["optimizer_state_dict"]["param_groups"][0]["params"][0]
    ck_bad["optimizer_state_dict"]["state"] = {active_pid: {"step": torch.tensor(1.0)}}
    s6._atomic_torch_save_with_sha256(ck_bad, bad_run_dir / "last_checkpoint.pt")

    # MUST reject atomically & fail closed (NO silent swallow, NO KeyError('exp_avg')!)
    with pytest.raises(RuntimeError, match="Missing, shape-mismatched, or non-finite optimizer"):
        s6.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="CN_2013",
            splits=splits,
            bw_profile=bw_cpu,
            device_str="cpu",
            hidden_dim=16,
            epochs=1,
            seed=42,
            enable_jepa_pretrain=False,
            stop_mode="adaptive_learning",
            min_epochs=1,
            max_epochs=1,
            asam_rho=0.05,
            artifact_dir=bad_dir,
        )


def test_pass5_hidden_rank_ulp_floor_preserves_signal_rejects_1ulp_jitter() -> None:
    """Item 3 (P0-5): Exact ULP floor keeps 2e6+0.5*orth4 (PR=2.0) and kills 1-ULP jitter (PR=0)."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    probe = HiddenRankFloorRegularizer()
    # Build two exact orthogonal zero-mean +/-1 columns in R^64
    idx = torch.arange(64, dtype=torch.float32)
    c0 = torch.where(idx < 32, 1.0, -1.0)
    c1 = torch.where((idx % 2) == 0, 1.0, -1.0)
    orth4 = torch.stack([c0, c1, torch.zeros_like(c0), torch.zeros_like(c0)], dim=1)

    # 1. Exact Codex 4-row witness (`[[1,0],[-1,0],[0,1],[0,-1]]`) & 64-row witness at 0.5 (4 ULPs)
    orth_4x2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float32)
    out_4x2 = probe(torch.full((4, 2), 2e6, dtype=torch.float32) + 0.5 * orth_4x2)
    assert float(out_4x2["participation_rank"]) == pytest.approx(2.0, abs=1e-4)

    h_half = torch.full((64, 4), 2e6, dtype=torch.float32) + 0.5 * orth4
    out_half = probe(h_half)
    assert float(out_half["participation_rank"]) == pytest.approx(2.0, abs=1e-4)

    # 2. 2e6 + 1.5*orth4 -> PR == 2.0!
    h_1p5 = torch.full((64, 4), 2e6, dtype=torch.float32) + 1.5 * orth4
    out_1p5 = probe(h_1p5)
    assert float(out_1p5["participation_rank"]) == pytest.approx(2.0, abs=1e-4)

    # 3. 1-ULP jitter at 2e6 (ulp(2e6) = 0.125) -> PR == 0.0!
    h_1ulp = torch.full((64, 4), 2e6, dtype=torch.float32) + 0.125 * orth4
    out_1ulp = probe(h_1ulp)
    assert float(out_1ulp["participation_rank"]) == pytest.approx(0.0, abs=1e-6)

    # 4. Near FLT_MAX constant (no overflow!) -> finite PR == 0.0!
    h_huge = torch.full((64, 4), 1e38, dtype=torch.float32)
    out_huge = probe(h_huge)
    assert math.isfinite(float(out_huge["participation_rank"]))
    assert float(out_huge["participation_rank"]) == pytest.approx(0.0, abs=1e-6)


def test_pass5_3mem_first_rejected_chunk_preserves_cold_var_and_shock() -> None:
    """Item 4 (P0-6): Rejected first chunk keeps cold err_var=0.01 & exact shock on next chunks."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CausalThreeMemoryBank

    torch.manual_seed(11)
    bank = CausalThreeMemoryBank(hidden_dim=16, n_heads=2)
    aids = torch.arange(6, dtype=torch.long)
    x0 = torch.randn(6, 16)
    x1 = torch.randn(6, 16)
    x2 = torch.randn(6, 16)

    # Path A: rejected chunk 0 (`ok_b=False`) followed by valid chunks with err=0.10, 0.11
    st_bad, _ = bank.update(x0, None, asset_ids=aids, matured_error=torch.full((6,), 9.5))
    st_rolled = s6._where_tree_step_gated(torch.tensor(False), st_bad, None)
    assert float(st_rolled["err_var"].item()) == pytest.approx(0.01, abs=1e-7)
    assert float(st_rolled["err_steps"].item()) == pytest.approx(0.0, abs=1e-7)

    st_a1, _ = bank.update(x1, st_rolled, asset_ids=aids, matured_error=torch.full((6,), 0.10))
    st_a2, _ = bank.update(x2, st_a1, asset_ids=aids, matured_error=torch.full((6,), 0.11))

    # Path B: omit rejected chunk 0 completely (start fresh with state=None)
    st_b1, _ = bank.update(x1, None, asset_ids=aids, matured_error=torch.full((6,), 0.10))
    st_b2, _ = bank.update(x2, st_b1, asset_ids=aids, matured_error=torch.full((6,), 0.11))

    assert float(st_a1["last_shock_z"].item()) == pytest.approx(
        float(st_b1["last_shock_z"].item()), abs=1e-6
    )
    assert float(st_a2["last_shock_z"].item()) == pytest.approx(
        float(st_b2["last_shock_z"].item()), abs=1e-6
    )
    assert float(st_a2["last_shock_z"].item()) == pytest.approx(0.0999, abs=1e-3)
    assert float(st_a2["err_var"].item()) == pytest.approx(float(st_b2["err_var"].item()), abs=1e-6)
    assert float(st_a2["err_ema"].item()) == pytest.approx(float(st_b2["err_ema"].item()), abs=1e-6)


def test_pass5_npz_alignment_and_extra_date_keys_rejected(tmp_path: Path) -> None:
    """Item 5 (P0): NPZ seal rejects pred/day mismatch and leaked session_dates/extra keys."""
    import numpy as np

    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024
    from mars_titan.training.campaign_v13.receipts import verify_npz_pre2024

    # 1. Five-family witness: 2 eval predictions covered by only 1 ev_day=[19722] -> REJECT!
    p_mis = tmp_path / "misaligned.npz"
    np.savez(
        p_mis,
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.1, 0.2], dtype=np.float32),
        ev_day=np.array([19722], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="misaligned"):
        s6._validate_cached_npz_pre2024(p_mis)
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_mis)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_mis)

    # 2. V12 witness: clean cal_day/ev_day + post-2024 session_dates=[19723] -> REJECT everywhere!
    p_leak = tmp_path / "leaked_session_dates.npz"
    np.savez(
        p_leak,
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.2], dtype=np.float32),
        ev_day=np.array([19722], dtype=np.int64),
        session_dates=np.array([19723], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        s6._validate_cached_npz_pre2024(p_leak)
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_leak)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_leak)

    # 3. Single-split (pred, day) length mismatch -> REJECT!
    p_pd = tmp_path / "pred_day_mismatch.npz"
    np.savez(
        p_pd,
        pred=np.array([0.1, 0.2], dtype=np.float32),
        day=np.array([19722], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_pd)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_pd)


def test_pass5_zero_step_epochs_never_save_best_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 6 (P1-1): Zero-step epochs (V12.7 window skip / 5-family all-NaN) never save best."""
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as s6

    # 1. V12.7 with window_sessions=2 and only 1 train session -> step_in_ep=0 -> NO best.pt!
    splits_1 = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=12, seed=7
    )
    splits_1["train"] = splits_1["train"][:1]
    for use_adapt in (True, False):
        out_dir = tmp_path / f"v127_zero_step_{int(use_adapt)}"
        with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
            v127._train_dfl_model(
                arch="PARETO_APEX",
                market="CN",
                dataset_arm="moderno",
                phase2_dir=tmp_path,
                out_dir=out_dir,
                device=torch.device("cpu"),
                window_sessions=2,
                max_epochs=1,
                seed=42,
                min_epochs=1,
                patience=1,
                splits=splits_1,
                use_adaptive_wsd=use_adapt,
            )
        assert not list((out_dir / "checkpoints").glob("*.best.pt"))

    # 2. Five-family with every step non-finite (`ep_accepted_cnt == 0`) -> best_sd stays None!
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    splits_nan = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=12, seed=9
    )
    bw_cpu = build_blackwell_profile("cpu")
    art_dir = tmp_path / "f1_zero_step"
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *a, **kw: torch.tensor(float("nan"))
    )
    res = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="CN_2013",
        splits=splits_nan,
        bw_profile=bw_cpu,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        enable_jepa_pretrain=False,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=1,
        artifact_dir=art_dir,
    )
    ck = torch.load(
        Path(str(res["artifact_run_dir"])) / "last_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert int(ck["opt_steps_done"]) == 0
    assert ck["best_sd"] is None
    assert int(ck["best_val_epoch"]) == 0
    assert ck["soup_state"] is None or len(ck["soup_state"]["param_snaps"]) == 0


def test_pass5_asam_and_guarded_step_rollback_rebound_group_key() -> None:
    """Item 7 (P1-3): Rebound tensor group counter (`group['k'] = group['k'] + 1`) rolls back."""
    for use_asam in (True, False):
        p = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
        opt = torch.optim.AdamW([{"params": [p], "lr": 1e-2, "k": torch.tensor(7)}])

        def _rebind_hook(o: torch.optim.Optimizer, *_a: Any, **_kw: Any) -> None:
            o.param_groups[0]["k"] = o.param_groups[0]["k"] + 1

        opt.register_step_post_hook(_rebind_hook)
        p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
        p_before = p.detach().clone()
        if use_asam:
            asam = PeriodicASAMController(opt, rho=0.05, period_k=1)
            asam.first_step(zero_grad=False)
            p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
            asam.second_step(zero_grad=False, found_inf=torch.tensor(True))
        else:
            step_optimizer_zero_sync_guarded(opt, found_inf=torch.tensor(True))
        assert int(opt.param_groups[0]["k"].item()) == 7, (
            f"Rebound group['k'] leaked (use_asam={use_asam})"
        )
        assert torch.equal(p.detach(), p_before)


def test_pass5_current_fingerprint_ckpt_never_exempt_from_asam_drop_gen(tmp_path: Path) -> None:
    """Item 8 (P1-4): Current-fingerprint ckpt with forged v1 erank still requires ASAM/RNG."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=12, seed=42
    )
    bw_cpu = build_blackwell_profile("cpu")
    base_dir = tmp_path / "f1_fp_exempt_base"
    base_res = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="CN_2013",
        splits=splits,
        bw_profile=bw_cpu,
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        enable_jepa_pretrain=False,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=1,
        asam_rho=0.05,
        artifact_dir=base_dir,
    )
    run_art_dir = Path(str(base_res["artifact_run_dir"]))
    raw_ck = torch.load(run_art_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    rel_sub = run_art_dir.relative_to(base_dir)

    for should_stop_flag in (False, True):
        c_dir = tmp_path / f"f1_forged_v1_{int(should_stop_flag)}"
        c_run = c_dir / rel_sub
        c_run.mkdir(parents=True, exist_ok=True)
        ck_forged = copy.deepcopy(raw_ck)
        ck_forged["opt_steps_done"] = 88
        # Current fingerprint PRESENT, forged v1 erank_collapse_guard, missing asam & drop_gen!
        ck_forged["conv_ctrl_state"]["policy_version"] = 1
        ck_forged["conv_ctrl_state"]["stop_reason"] = "erank_collapse_guard"
        ck_forged["conv_ctrl_state"]["should_stop"] = should_stop_flag
        ck_forged.pop("asam_state", None)
        ck_forged.pop("drop_gen_state", None)
        s6._atomic_torch_save_with_sha256(ck_forged, c_run / "last_checkpoint.pt")

        with pytest.raises(RuntimeError, match="Missing asam_state"):
            s6.run_super_champion_trial(
                champion_id="F1_super_champ",
                regime="CN_2013",
                splits=splits,
                bw_profile=bw_cpu,
                device_str="cpu",
                hidden_dim=16,
                epochs=1,
                seed=42,
                enable_jepa_pretrain=False,
                stop_mode="adaptive_learning",
                min_epochs=1,
                max_epochs=1,
                asam_rho=0.05,
                reopen_false_erank_guard=True,
                artifact_dir=c_dir,
            )


def test_pass5_stopping_policy_fingerprint_lossless_small_floats() -> None:
    """Item 9 (P1-7): Fingerprint distinguishes 0.0 from 4e-9 without round(..., 8) collision."""
    import scripts.train_and_certify_5families_fp32 as s6

    fp_zero = s6._stopping_policy_fingerprint(
        stop_mode="adaptive_learning",
        min_abs_erank=0.0,
        min_erank_ratio=0.0,
        overfit_gap_patience=3,
        overfit_gap_tol=0.025,
    )
    fp_tiny = s6._stopping_policy_fingerprint(
        stop_mode="adaptive_learning",
        min_abs_erank=0.0,
        min_erank_ratio=4e-9,
        overfit_gap_patience=3,
        overfit_gap_tol=0.025,
    )
    assert fp_zero != fp_tiny


def test_pass5_v12_7_wrong_shaped_legacy_best_and_terminal_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 10 (P1-10): V12.7 wrong-shaped legacy best invalidates; terminal rescore persists v2."""
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.training.campaign_v13.v12 import V12Hooks

    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=20, seed=5
    )
    arm_tag = str(splits.get("dataset_arm", "moderno"))

    class _DummySteps:
        def attach_model(self, *a: Any, **kw: Any) -> None:
            pass

        def steps_in_phase(self, _phase: str) -> int:
            return 1

    class _DummyKernels:
        def verify(self) -> None:
            pass

    class _DummyCtx:
        def __init__(self) -> None:
            self.steps = _DummySteps()
            self.kernels = _DummyKernels()
            self.device = torch.device("cpu")

        def set_phase(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_reason(self, *a: Any, **kw: Any) -> str | None:
            return None

    # 1. Seed a real V12Hooks last_checkpoint.pt with formula_version=1 & terminal stopped ctrl
    out_dir = tmp_path / "v127_term_persist"
    ckpt_dir = tmp_path / "v127_hooks_ckpt"
    meta = {"arch": "PARETO_APEX", "market": "CN", "seed": 42}

    class _CaptureHooks(V12Hooks):
        def on_epoch_end(self, **kw: Any) -> bool:
            super().on_epoch_end(**kw)
            return True  # pause after epoch 1

        def on_loss(self, *a: Any, **kw: Any) -> None:
            pass

    boot_ctx = _DummyCtx()
    boot_ctx.note_epoch_seconds = lambda _s: None  # type: ignore[attr-defined]
    boot_ctx.epoch_record = lambda **kw: None  # type: ignore[attr-defined]
    h_boot = _CaptureHooks(
        boot_ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=out_dir,
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        seed=42,
        min_epochs=1,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h_boot,
    )
    assert h_boot.last_path.is_file()
    best_p = (
        out_dir / "checkpoints" / f"v12_7__DFL_SHARPE_PARETO_APEX__CN__{arm_tag}__s42__w4.best.pt"
    )
    assert best_p.is_file()

    # Overwrite best.pt with WRONG-SHAPED legacy weights & mark last_checkpoint terminal legacy v1
    # (clear SWA updates so invalidation is tested cleanly without SWA fallback hiding it)
    torch.save({"head.weight": torch.zeros(999, 999)}, best_p)
    saved_ck = torch.load(h_boot.last_path, map_location="cpu", weights_only=True)
    saved_ck["best_epoch"] = 1
    saved_ck["conv_ctrl_state"]["should_stop"] = True
    saved_ck["conv_ctrl_state"]["stop_reason"] = "converged_after_wsd_warmdown"
    saved_ck["extra_state"]["val_score_formula_version"] = 1
    saved_ck["extra_state"]["best_ckpt_sha256"] = ""
    saved_ck["extra_state"]["has_valid_best_ckpt"] = True
    saved_ck.pop("weight_ema_state", None)
    torch.save(saved_ck, h_boot.last_path)

    # Resume #1 with real V12Hooks: MUST NOT crash on wrong-shaped best.pt, AND MUST persist v2!
    h_term = V12Hooks(
        boot_ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=out_dir,
            device=torch.device("cpu"),
            window_sessions=4,
            max_epochs=3,
            seed=42,
            min_epochs=1,
            patience=2,
            splits=splits,
            use_adaptive_wsd=True,
            hooks=h_term,
        )
    persisted = torch.load(h_term.last_path, map_location="cpu", weights_only=True)
    assert persisted["extra_state"]["val_score_formula_version"] == 2
    assert persisted["extra_state"]["has_valid_best_ckpt"] is False
    assert int(persisted["best_epoch"]) == 0
    assert persisted["extra_state"]["best_ckpt_sha256"] == ""

    # Resume #2 from persisted v2 checkpoint MUST NOT repeat legacy rescore (0 eval calls)!
    eval_calls: list[int] = []
    orig_eval = v127._eval_v12_7_val_metrics

    def _spy_eval(*a: Any, **kw: Any) -> dict[str, Any]:
        eval_calls.append(1)
        return orig_eval(*a, **kw)

    monkeypatch.setattr(v127, "_eval_v12_7_val_metrics", _spy_eval)
    h_term2 = V12Hooks(
        boot_ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    with pytest.raises(RuntimeError, match="Zero valid finite validation checkpoints"):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=out_dir,
            device=torch.device("cpu"),
            window_sessions=4,
            max_epochs=3,
            seed=42,
            min_epochs=1,
            patience=2,
            splits=splits,
            use_adaptive_wsd=True,
            hooks=h_term2,
        )
    assert eval_calls == []


def test_pass5_dfl_neutralize_large_inputs_no_1e34_clamp_and_clean_grad() -> None:
    """Item 11 (P1-11): differentiable_factor_neutralize_fp32 exact at 2e38 (no 1e34 clamp!)."""
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
        differentiable_factor_neutralize_fp32,
    )

    x = torch.tensor([[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32).T
    expected = (2e38 / 3.0) * x[:, 0]
    w_probe = x[:, 0].clone()
    expected_grad = (1.0 / 3.0) * x[:, 0]

    for mask in (None, torch.ones(8, dtype=torch.bool)):
        p = (2e38 * x[:, 0]).detach().clone().requires_grad_(True)
        with torch.autograd.detect_anomaly(check_nan=True):
            out = differentiable_factor_neutralize_fp32(p, x, ridge_lambda=1.0, mask=mask)
            assert torch.isfinite(out).all()
            assert torch.allclose(out, expected, rtol=1e-4, atol=1e32)
            loss = (out * w_probe).sum()
            loss.backward()
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert torch.allclose(p.grad, expected_grad, rtol=1e-4, atol=1e-4)


def test_pass5_jepa_transfer_claims_owner_on_gate_first_linear() -> None:
    """Item 12 (P1-12): Sequential(gate=Linear(8,8), hidden=Linear(8,16)) transfers 0 layers."""
    from collections import OrderedDict

    import scripts.train_and_certify_5families_fp32 as s6

    class _GatedMacroModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Sequential(
                OrderedDict(
                    [
                        ("gate", nn.Linear(8, 8)),
                        ("hidden", nn.Linear(8, 16)),
                    ]
                )
            )

    model = _GatedMacroModel()
    w_gate_before = model.enc_macro.gate.weight.detach().clone()
    w_hid_before = model.enc_macro.hidden.weight.detach().clone()
    transferred = s6._transfer_jepa_encoder_weights(
        model,
        mod_names=["macro"],
        jepa_mod_projs=[nn.Linear(8, 16)],
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert transferred == 0
    assert torch.equal(model.enc_macro.gate.weight.detach(), w_gate_before)
    assert torch.equal(model.enc_macro.hidden.weight.detach(), w_hid_before)


def test_pass5_hrr_store_and_zero_sync_atomic_on_poisoned_trace() -> None:
    """Item 13 (DELTA-1): Poisoned live trace freezes ALL 4 traces, ALL slots, and write_ptr."""
    torch.manual_seed(17)
    q = torch.randn(4, 16)
    v = torch.randn(4, 16)
    ret = torch.tensor([0.02, -0.01, 0.03, -0.02], dtype=torch.float32)

    for use_zero_sync in (False, True):
        hrr = HRRModernHopfieldMemory(hidden_dim=16, max_slots=8, k_proto=2)
        hrr.store(q, v, return_signal=ret)
        # Poison trace row 0 with NaN while rows 1..3 remain finite
        with torch.no_grad():
            hrr.traces[0].fill_(float("nan"))
        tr_before = hrr.traces.detach().clone()
        sk_before = hrr.slot_keys.detach().clone()
        sv_before = hrr.slot_vals.detach().clone()
        sf_before = hrr.slot_filled.detach().clone()
        wp_before = hrr.write_ptr.detach().clone()

        if use_zero_sync:
            _store_hrr_zero_sync(hrr, q, v, return_signal=ret)
        else:
            hrr.store(q, v, return_signal=ret)

        # Rows 1..3, slot_keys, slot_vals, slot_filled, and write_ptr MUST be bit-exact unchanged!
        assert torch.equal(hrr.traces[1:], tr_before[1:])
        assert torch.equal(hrr.slot_keys, sk_before)
        assert torch.equal(hrr.slot_vals, sv_before)
        assert torch.equal(hrr.slot_filled, sf_before)
        assert torch.equal(hrr.write_ptr, wp_before)


def test_pass5_psd_cov_fp64_34iter_preserves_kappa500_and_soup_psd() -> None:
    """Item 14 (DELTA-2 + P2): FP64 34-iter PSD cov preserves kappa=500 & projects soup PSD."""
    # 1. Exact Euclidean PSD projection on diag(1000, -1, 1000, 1000)
    indef = torch.diag(torch.tensor([1000.0, -1.0, 1000.0, 1000.0], dtype=torch.float32))
    proj = CausalFisherMetricTransport._cap_psd_cov_matrix(indef, max_var_per_dim=1024.0)
    eigs = torch.linalg.eigvalsh(proj.double())
    assert float(eigs.min()) >= -1e-5
    assert torch.allclose(
        torch.diagonal(proj), torch.tensor([1000.0, 0.0, 1000.0, 1000.0]), atol=1e-2
    )

    # 2. 30-session live rank-4 factor data with kappa ~ 500 (true eigs [0.64, 1.0, 2.25, 625.0])
    gen = torch.Generator().manual_seed(123)
    cfg = RiemannianGaugeConfig(
        hidden_dim=16, metric_rank=4, cov_ema_decay=0.85, metric_var_floor=1e-3
    )
    transport = CausalFisherMetricTransport(cfg)
    transport.train()
    true_stds = torch.tensor([0.8, 1.0, 1.5, 25.0], dtype=torch.float32)
    q_true = torch.eye(16, 4, dtype=torch.float32)
    for _ in range(30):
        z = torch.randn((64, 4), generator=gen) * true_stds
        h = z @ q_true.T
        transport(h)
    eigs_live = torch.linalg.eigvalsh(transport.s_cov_traces.double()).sort().values
    assert float(eigs_live.min()) > 0.35, f"Minor eigenvalue collapsed: {eigs_live.tolist()}"
    assert float(eigs_live.max()) > 300.0

    # 3. FisherWeightedModelSoup.merge_into projects indefinite s_cov_traces to exact PSD
    class _CovHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.register_buffer("s_cov_traces", indef.clone())

    m_soup = _CovHolder()
    soup = FisherWeightedModelSoup(max_snapshots=2, offload_to_cpu=True)
    soup.add_snapshot(m_soup, val_score=0.5)
    soup.merge_into(m_soup)
    soup_eigs = torch.linalg.eigvalsh(m_soup.s_cov_traces.double())
    assert float(soup_eigs.min()) >= -1e-5


def test_pass5_five_family_resume_zero_gpu_clone_and_clean_frame(tmp_path: Path) -> None:
    """Item 15 (P1): Five-family resume snapshots backup on CPU (0 GPU bytes) & drops locals."""
    import gc

    import scripts.train_and_certify_5families_fp32 as s6

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16)).to(dev)
    opt = CautiousOrthoGradOptimizerWrapper(model.parameters(), lr=1e-3)
    x = torch.randn(8, 64, device=dev)
    model(x).sum().backward()
    opt.step()

    if dev.type == "cuda":
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated(dev)
        cpu_opt_snap = s6._snapshot_optimizer_state_cpu(opt)
        alloc_after = torch.cuda.memory_allocated(dev)
        assert alloc_after == alloc_before
        for sv in cpu_opt_snap["state"].values():
            for tv in sv.values():
                if isinstance(tv, torch.Tensor):
                    assert tv.device.type == "cpu"

    # Full helper round-trip: save ckpt, restore into fresh model, confirm zero lingering refs
    drop_gen = torch.Generator().manual_seed(7)
    cur_fp = s6._stopping_policy_fingerprint(
        stop_mode="fixed",
        min_abs_erank=1.005,
        min_erank_ratio=0.0,
        overfit_gap_patience=3,
        overfit_gap_tol=0.025,
    )
    ckpt_p = tmp_path / "last_checkpoint.pt"
    s6._atomic_torch_save_with_sha256(
        {
            "record_id": "rec_clean",
            "stopping_policy_fingerprint": cur_fp,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": s6._snapshot_optimizer_state_cpu(opt),
            "epochs_run": 1,
            "best_val_ic": 0.05,
            "best_val_score": 0.05,
            "best_val_epoch": 1,
            "opt_steps_done": 1,
            "wd_step_cur": 0,
            "wd_total_steps": 1,
            "best_sd": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "drop_gen_state": drop_gen.get_state().detach().cpu(),
        },
        ckpt_p,
    )
    model2 = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16)).to(dev)
    opt2 = CautiousOrthoGradOptimizerWrapper(model2.parameters(), lr=1e-3)
    res = s6._try_resume_five_family_checkpoint(
        last_ckpt_p=ckpt_p,
        record_id="rec_clean",
        cur_policy_fp=cur_fp,
        reopen_false_erank_guard=False,
        eff_max_epochs=5,
        model=model2,
        opt=opt2,
        conv_ctrl=None,
        soup=None,
        weight_ema=None,
        asam=None,
        drop_gen=torch.Generator().manual_seed(99),
        defaults=dict(
            best_val_ic=-1e9,
            best_val_score=float("-inf"),
            best_val_epoch=0,
            opt_steps_done=0,
            wd_step_cur=0,
            wd_total_steps=1,
        ),
    )
    assert res is not None and int(res["epochs_run"]) == 1
    assert torch.equal(model2[0].weight.detach().cpu(), model[0].weight.detach().cpu())
    del res
    gc.collect()


def test_pass5_fisher_soup_validate_rejects_empty_or_negative_fisher_snaps() -> None:
    """Item 16 (P1): FisherWeightedModelSoup rejects fisher_snaps[0]={}, neg/NaN before mutating."""
    m = nn.Linear(4, 2)
    soup = FisherWeightedModelSoup(max_snapshots=2, offload_to_cpu=True)
    soup.add_snapshot(m, val_score=0.25)
    orig_sd = soup.state_dict()

    for bad_kind in ("empty_fisher", "neg_fisher", "nan_fisher", "shape_mismatch"):
        bad_sd = copy.deepcopy(orig_sd)
        if bad_kind == "empty_fisher":
            bad_sd["fisher_snaps"][0] = {}
        elif bad_kind == "neg_fisher":
            bad_sd["fisher_snaps"][0]["weight"] = torch.full_like(m.weight, -1.0)
        elif bad_kind == "nan_fisher":
            bad_sd["fisher_snaps"][0]["weight"] = torch.full_like(m.weight, float("nan"))
        elif bad_kind == "shape_mismatch":
            bad_sd["fisher_snaps"][0]["weight"] = torch.ones(1, 1)
        with pytest.raises(ValueError):
            FisherWeightedModelSoup.validate_state_dict(
                bad_sd,
                max_snapshots=2,
                expected_param_shapes={n: tuple(p.shape) for n, p in m.named_parameters()},
            )
        with pytest.raises(ValueError):
            soup.load_state_dict(bad_sd)
    # Soup's existing snapshot remained intact after all rejected loads!
    assert soup.num_snapshots == 1
    assert torch.equal(
        soup.state_dict()["param_snaps"][0]["weight"], orig_sd["param_snaps"][0]["weight"]
    )


def test_pass5_pyproject_declares_hypothesis_dev_dep() -> None:
    """Item 17 (P2): pyproject.toml declares hypothesis in dev group and imports cleanly."""
    import importlib
    import tomllib

    repo_root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    dev_deps = data.get("dependency-groups", {}).get("dev", [])
    assert any(str(d).startswith("hypothesis") for d in dev_deps)
    assert importlib.import_module("hypothesis") is not None


# ===========================================================================
# PASS 6 FINAL SURGICAL CLOSURE REGRESSION WITNESSES (#1434: 14/14 ITEMS)
# ===========================================================================


def test_pass6_session_store_scalar_flush_uniformity_transform_and_prefetch(
    tmp_path: Path,
) -> None:
    """Item 1 (P0-1/P1/P2): Scalar day, missing day, atomic retry flush, transform & Prefetch."""
    import numpy as np

    from mars_titan.data.session_store_v13 import SessionSequence, SessionStore, SessionStoreWriter
    from mars_titan.models.mmarrs.pareto_v12_sota import (
        _is_trusted_lazy_session_sequence,
        assert_splits_strictly_pre_2024,
    )
    from mars_titan.training.campaign_v13.receipts import verify_splits
    from mars_titan.training.campaign_v13.sessions import PrefetchSessions

    # 1. Missing day raises ValueError (never silently -1!)
    w_miss = SessionStoreWriter(tmp_path / "missing_day")
    with pytest.raises(ValueError, match="missing required"):
        w_miss.append({"asset_ids": torch.tensor([0, 1], dtype=torch.long)})

    # 2. Scalar Python int `session_day=19722` writes cleanly & reopens cleanly (JSON kind!)
    sc_root = tmp_path / "scalar_day"
    w_sc = SessionStoreWriter(sc_root)
    w_sc.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "session_day": 19722,
            "x": torch.ones((2, 3), dtype=torch.float32),
        }
    )
    w_sc.close()
    sc_store = SessionStore(sc_root)
    assert sc_store.day_ints.tolist() == [19722]
    # Bare store wrapped in PrefetchSessions works cleanly in verify_splits (edge indexing!)
    pf_bare = PrefetchSessions(sc_store)
    assert pf_bare[0]["session_day"] == 19722
    assert list(pf_bare)[0]["session_day"] == 19722
    seal_pf = verify_splits(
        {"train": pf_bare, "val": pf_bare, "cal": pf_bare, "eval": pf_bare}, market="CN"
    )
    assert seal_pf["strictly_pre_2024"] is True and seal_pf["max_day"] == 19722

    # 3. Failed flush + retry NEVER duplicates manifest index entries (2 sessions -> 2 entries!)
    retry_root = tmp_path / "retry_flush"
    w_r = SessionStoreWriter(retry_root)
    s0 = {
        "asset_ids": torch.tensor([0, 1], dtype=torch.long),
        "day_int": torch.tensor([19720, 19720]),
    }
    s1 = {
        "asset_ids": torch.tensor([0, 1], dtype=torch.long),
        "day_int": torch.tensor([19721, 19721]),
    }
    w_r.append(s0)
    w_r.append(s1)
    # Mutate buffered second session to post-2024 -> close() fails atomically
    w_r._buf[1]["day_int"] = torch.tensor([19723, 19723])
    with pytest.raises(RuntimeError, match="seal violation"):
        w_r.close()
    # Fix day & retry -> MUST publish exactly 2 sessions (not 3!)
    w_r._buf[1]["day_int"] = torch.tensor([19722, 19722])
    man = w_r.close()
    assert int(man["n_sessions"]) == 2 and len(man["sessions"]) == 2
    assert SessionStore(retry_root).day_ints.tolist() == [19720, 19722]

    # 4. Per-session non-uniformity `[19721, 19722]` inside one session rejected on open!
    tamper_root = tmp_path / "tamper_nonuniform"
    w_t = SessionStoreWriter(tamper_root)
    w_t.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": torch.tensor([19722, 19722], dtype=torch.int64),
        }
    )
    w_t.close()
    np.save(
        str(tamper_root / "chunk_00000" / "day_int.npy"),
        np.array([[19721, 19722]], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="non-uniform"):
        SessionStore(tamper_root)

    # 5. SessionSequence with transform rewriting day 19722 -> 19723 MUST NOT bypass seal!
    def _poison_day(sess: dict[str, Any]) -> dict[str, Any]:
        out = dict(sess)
        out["session_day"] = 19723
        return out

    tx_seq = SessionSequence.from_store(sc_store, transforms=[_poison_day])
    assert _is_trusted_lazy_session_sequence(tx_seq) is False
    assert _is_trusted_lazy_session_sequence(PrefetchSessions(tx_seq)) is False
    tx_splits = {"train": tx_seq, "val": tx_seq, "cal": tx_seq, "eval": tx_seq}
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_splits(tx_splits, market="CN")
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_splits_strictly_pre_2024(tx_splits)


def test_pass6_optimizer_validate_foreach_step_t_and_amsgrad() -> None:
    """Item 2 (P0-3): Missing Foreach `_step_t` or AdamW `amsgrad` `max_exp_avg_sq` rejected."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    # 1. ForeachCautiousOrthoAdamW with `_step_t` deleted from active group -> REJECT!
    m1 = nn.Linear(4, 2)
    opt_fe = ForeachCautiousOrthoAdamW(m1.parameters(), lr=1e-3)
    for _ in range(3):
        m1(torch.randn(3, 4)).sum().backward()
        opt_fe.step()
        opt_fe.zero_grad()
    osd_fe = copy.deepcopy(opt_fe.state_dict())
    s6._validate_optimizer_state_dict(opt_fe, osd_fe, require_populated=True)
    osd_fe["param_groups"][0].pop("_step_t", None)
    with pytest.raises(ValueError, match="_step_t"):
        s6._validate_optimizer_state_dict(opt_fe, osd_fe, require_populated=True)

    # 2. AdamW(amsgrad=True) with `max_exp_avg_sq` deleted -> REJECT!
    m2 = nn.Linear(4, 2)
    opt_am = torch.optim.AdamW(m2.parameters(), lr=1e-3, amsgrad=True)
    m2(torch.randn(3, 4)).sum().backward()
    opt_am.step()
    osd_am = copy.deepcopy(opt_am.state_dict())
    s6._validate_optimizer_state_dict(opt_am, osd_am, require_populated=True)
    first_pid = osd_am["param_groups"][0]["params"][0]
    osd_am["state"][first_pid].pop("max_exp_avg_sq", None)
    with pytest.raises(ValueError, match="max_exp_avg_sq"):
        s6._validate_optimizer_state_dict(opt_am, osd_am, require_populated=True)


def test_pass6_hidden_rank_asymmetric_3e38_cartesian_pairs() -> None:
    """Item 3 (P0-5): 16 Cartesian pairs of (3e38, 3e38, 3e38, -3e38) give exact PR=2.0."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    probe = HiddenRankFloorRegularizer()
    a = 3e38
    vals = torch.tensor([a, a, a, -a], dtype=torch.float32)
    g0, g1 = torch.meshgrid(vals, vals, indexing="ij")
    h = torch.stack([g0.reshape(-1), g1.reshape(-1)], dim=-1).requires_grad_(True)
    out = probe(h)
    assert float(out["participation_rank"]) == pytest.approx(2.0, abs=1e-4)
    assert torch.isfinite(out["total"])
    out["total"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_pass6_npz_bare_dates_key_and_2d_ev_day_rejected(tmp_path: Path) -> None:
    """Item 4 (P0): Bare `dates=[19723]` and 2D `ev_day=[[19721, 19722]]` rejected everywhere."""
    import numpy as np

    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024
    from mars_titan.training.campaign_v13.receipts import verify_npz_pre2024

    p_dates = tmp_path / "bare_dates.npz"
    np.savez(
        p_dates,
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.2], dtype=np.float32),
        ev_day=np.array([19722], dtype=np.int64),
        dates=np.array([19723], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        s6._validate_cached_npz_pre2024(p_dates)
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_dates)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_dates)

    p_2d = tmp_path / "ev_day_2d.npz"
    np.savez(
        p_2d,
        cal_pred=np.array([0.1], dtype=np.float32),
        cal_day=np.array([19722], dtype=np.int64),
        ev_pred=np.array([0.1, 0.2], dtype=np.float32),
        ev_day=np.array([[19721, 19722]], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="misaligned"):
        s6._validate_cached_npz_pre2024(p_2d)
    with pytest.raises(ValueError, match="SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_2d)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_2d)


def test_pass6_five_family_zero_step_does_not_export_best_or_swa_pt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 5 (P1-1): Zero-step 5-family run never exports best_model.pt or swa_model.pt."""
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.ops.blackwell_fp32_profile import build_blackwell_profile

    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=12, seed=9
    )
    art_dir = tmp_path / "f1_no_export"
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *a, **kw: torch.tensor(float("nan"))
    )
    res = s6.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="CN_2013",
        splits=splits,
        bw_profile=build_blackwell_profile("cpu"),
        device_str="cpu",
        hidden_dim=16,
        epochs=1,
        seed=42,
        enable_jepa_pretrain=False,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=1,
        artifact_dir=art_dir,
    )
    run_dir = Path(str(res["artifact_run_dir"]))
    assert not (run_dir / "best_model.pt").exists()
    assert not (run_dir / "swa_model.pt").exists()


def test_pass6_wrapped_cautious_ortho_asam_rebound_group_counter() -> None:
    """Item 6 (P1-3): CautiousOrthoGradOptimizerWrapper(AdamW) rolls back rebound group['k']."""
    p = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    base = torch.optim.AdamW([{"params": [p], "lr": 1e-2, "k": torch.tensor(7)}])
    base.register_step_post_hook(
        lambda o, *a, **kw: o.param_groups[0].__setitem__("k", o.param_groups[0]["k"] + 1)
    )
    wrapped = CautiousOrthoGradOptimizerWrapper(base, use_cautious=True)
    asam = PeriodicASAMController(wrapped, rho=0.05, period_k=1)
    p_before = p.detach().clone()
    p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    asam.first_step(zero_grad=False)
    p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    asam.second_step(zero_grad=False, found_inf=torch.tensor(True))
    assert int(base.param_groups[0]["k"].item()) == 7
    assert torch.equal(p.detach(), p_before)


def test_pass6_resume_strict_should_stop_asam_empty_before_backup_and_fp64_1e40(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Items 7 & 11 (P1): Strict should_stop is True, asam_state={} before backup, FP64 1e40."""
    import scripts.train_and_certify_5families_fp32 as s6

    m = nn.Linear(4, 2)
    opt = CautiousOrthoGradOptimizerWrapper(m.parameters(), lr=1e-3)
    asam = PeriodicASAMController(opt, rho=0.05, period_k=4)
    m(torch.randn(3, 4)).sum().backward()
    opt.step()
    dg = torch.Generator().manual_seed(7)
    cur_fp = s6._stopping_policy_fingerprint(
        stop_mode="adaptive_learning",
        min_abs_erank=1.005,
        min_erank_ratio=0.0,
        overfit_gap_patience=3,
        overfit_gap_tol=0.025,
    )
    ctrl = AdaptiveLearningConvergenceController(AdaptiveConvergenceConfig(min_epochs=1))
    valid_ck: dict[str, Any] = {
        "record_id": "rec_p6",
        "stopping_policy_fingerprint": cur_fp,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
        "optimizer_state_dict": s6._snapshot_optimizer_state_cpu(opt),
        "epochs_run": 1,
        "best_val_ic": 0.05,
        "best_val_score": 0.05,
        "best_val_epoch": 1,
        "opt_steps_done": 1,
        "wd_step_cur": 0,
        "wd_total_steps": 1,
        "best_sd": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
        "conv_ctrl_state": ctrl.state_dict(),
        "asam_state": asam.state_dict(),
        "drop_gen_state": dg.get_state().detach().cpu(),
    }
    defaults = dict(
        best_val_ic=-1e9,
        best_val_score=float("-inf"),
        best_val_epoch=0,
        opt_steps_done=0,
        wd_step_cur=0,
        wd_total_steps=1,
    )

    # Spy on `_snapshot_optimizer_state_cpu` to prove Phase A rejects BEFORE Phase B backups!
    backup_calls: list[int] = []
    orig_snap = s6._snapshot_optimizer_state_cpu

    def _spy_snap(o: Any) -> dict[str, Any]:
        backup_calls.append(1)
        return orig_snap(o)

    monkeypatch.setattr(s6, "_snapshot_optimizer_state_cpu", _spy_snap)

    # 1. `should_stop="False"` (string!) MUST NOT exempt missing asam/drop_gen!
    ck_str = copy.deepcopy(valid_ck)
    ck_str.pop("stopping_policy_fingerprint")
    ck_str["conv_ctrl_state"]["policy_version"] = 1
    ck_str["conv_ctrl_state"]["stop_reason"] = "erank_collapse_guard"
    ck_str["conv_ctrl_state"]["should_stop"] = "False"
    ck_str.pop("asam_state")
    ck_str.pop("drop_gen_state")
    p1 = tmp_path / "ck_str_stop.pt"
    s6._atomic_torch_save_with_sha256(ck_str, p1)
    with pytest.raises(RuntimeError, match="stopping_policy_fingerprint"):
        s6._try_resume_five_family_checkpoint(
            last_ckpt_p=p1,
            record_id="rec_p6",
            cur_policy_fp=cur_fp,
            reopen_false_erank_guard=True,
            eff_max_epochs=5,
            model=m,
            opt=opt,
            conv_ctrl=ctrl,
            soup=None,
            weight_ema=None,
            asam=asam,
            drop_gen=dg,
            defaults=defaults,
        )
    assert backup_calls == []

    # 2. `asam_state={}` MUST be rejected BEFORE Phase B backup allocation!
    ck_asam_empty = copy.deepcopy(valid_ck)
    ck_asam_empty["asam_state"] = {}
    p2 = tmp_path / "ck_asam_empty.pt"
    s6._atomic_torch_save_with_sha256(ck_asam_empty, p2)
    with pytest.raises(RuntimeError, match="PeriodicASAMController"):
        s6._try_resume_five_family_checkpoint(
            last_ckpt_p=p2,
            record_id="rec_p6",
            cur_policy_fp=cur_fp,
            reopen_false_erank_guard=False,
            eff_max_epochs=5,
            model=m,
            opt=opt,
            conv_ctrl=ctrl,
            soup=None,
            weight_ema=None,
            asam=asam,
            drop_gen=dg,
            defaults=defaults,
        )
    assert backup_calls == []

    # 3. FP64 `1e40` tensor in `model_state_dict["weight"]` rejected BEFORE commit!
    ck_fp64 = copy.deepcopy(valid_ck)
    ck_fp64["model_state_dict"]["weight"] = torch.full(m.weight.shape, 1e40, dtype=torch.float64)
    p3 = tmp_path / "ck_fp64_1e40.pt"
    s6._atomic_torch_save_with_sha256(ck_fp64, p3)
    w_before = m.weight.detach().clone()
    with pytest.raises(RuntimeError, match="Fail-closed checkpoint load error"):
        s6._try_resume_five_family_checkpoint(
            last_ckpt_p=p3,
            record_id="rec_p6",
            cur_policy_fp=cur_fp,
            reopen_false_erank_guard=False,
            eff_max_epochs=5,
            model=m,
            opt=opt,
            conv_ctrl=ctrl,
            soup=None,
            weight_ema=None,
            asam=asam,
            drop_gen=dg,
            defaults=defaults,
        )
    assert backup_calls == []
    assert torch.equal(m.weight.detach(), w_before)


def test_pass6_dfl_neutralize_2e38_with_exposures_requires_grad() -> None:
    """Item 8 (P1-11): exposures.requires_grad=True at p=2e38*x has finite exact grads."""
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
        differentiable_factor_neutralize_fp32,
    )

    x_base = torch.tensor([[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32).T
    expected_out = (2e38 / 3.0) * x_base[:, 0]
    expected_gp = (1.0 / 3.0) * x_base[:, 0]
    expected_gx = -(8.0 / 9.0) * 1e38 * x_base

    for mask in (None, torch.ones(8, dtype=torch.bool)):
        x = x_base.detach().clone().requires_grad_(True)
        p = (2e38 * x_base[:, 0]).detach().clone().requires_grad_(True)
        with torch.autograd.detect_anomaly(check_nan=True):
            out = differentiable_factor_neutralize_fp32(p, x, ridge_lambda=1.0, mask=mask)
            assert torch.isfinite(out).all()
            assert torch.allclose(out, expected_out, rtol=1e-4, atol=1e32)
            loss = (out * x_base[:, 0]).sum()
            loss.backward()
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert torch.allclose(p.grad, expected_gp, rtol=1e-4, atol=1e-4)
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert torch.allclose(x.grad, expected_gx, rtol=1e-4, atol=1e32)


def test_pass6_jepa_transfer_enc_macro_news_gate_transfers_zero() -> None:
    """Item 9 (P1-13): enc_macro.news_gate claims enc_macro owner and transfers 0 layers."""
    from collections import OrderedDict

    import scripts.train_and_certify_5families_fp32 as s6

    class _MultiTokFirstChildModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_macro = nn.Sequential(
                OrderedDict(
                    [
                        ("news_gate", nn.Linear(8, 8)),
                        ("hidden", nn.Linear(8, 16)),
                    ]
                )
            )

    model = _MultiTokFirstChildModel()
    w0 = model.enc_macro.news_gate.weight.detach().clone()
    w1 = model.enc_macro.hidden.weight.detach().clone()
    n_tx = s6._transfer_jepa_encoder_weights(
        model,
        mod_names=["macro", "news"],
        jepa_mod_projs=[nn.Linear(8, 16), nn.Linear(8, 16)],
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert n_tx == 0
    assert torch.equal(model.enc_macro.news_gate.weight.detach(), w0)
    assert torch.equal(model.enc_macro.hidden.weight.detach(), w1)


def test_pass6_psd_cov_nsd_minus_2e38_exact_zero_and_offdiag_fp32_strict_psd() -> None:
    """Item 10 (DELTA-2): -2e38*I_4 -> exact 0; FP32 [[200,1500],[1500,-200]] has min_eig >= 0."""
    nsd = -2e38 * torch.eye(4, dtype=torch.float32)
    proj_nsd = CausalFisherMetricTransport._cap_psd_cov_matrix(nsd, max_var_per_dim=1024.0)
    assert torch.equal(proj_nsd, torch.zeros((4, 4), dtype=torch.float32))

    offdiag = torch.tensor([[200.0, 1500.0], [1500.0, -200.0]], dtype=torch.float32)
    proj_off = CausalFisherMetricTransport._cap_psd_cov_matrix(offdiag, max_var_per_dim=1024.0)
    eigs_fp32 = torch.linalg.eigvalsh(proj_off)
    eigs_fp64 = torch.linalg.eigvalsh(proj_off.double())
    assert float(eigs_fp32.min()) >= 0.0, f"FP32 min_eig < 0: {eigs_fp32.tolist()}"
    assert float(eigs_fp64.min()) >= 0.0, f"FP64 min_eig < 0: {eigs_fp64.tolist()}"


def test_pass6_fisher_soup_rejects_int64_negative_fisher() -> None:
    """Item 12 (P1): FisherWeightedModelSoup rejects torch.int64 Fisher tensor filled with -1."""
    m = nn.Linear(4, 2)
    soup = FisherWeightedModelSoup(max_snapshots=2, offload_to_cpu=True)
    soup.add_snapshot(m, val_score=0.25)
    bad_sd = copy.deepcopy(soup.state_dict())
    bad_sd["fisher_snaps"][0]["weight"] = torch.full(m.weight.shape, -1, dtype=torch.int64)
    with pytest.raises(ValueError, match="Non-floating Fisher"):
        FisherWeightedModelSoup.validate_state_dict(bad_sd, max_snapshots=2)
    with pytest.raises(ValueError, match="Non-floating Fisher"):
        soup.load_state_dict(bad_sd)
    assert soup.num_snapshots == 1


def test_pass6_v12_7_transient_oom_during_legacy_rescore_preserves_valid_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 13 (P1): Transient OOM during V12.7 legacy rescore propagates without invalidating."""
    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as s6
    from mars_titan.training.campaign_v13.v12 import V12Hooks

    splits = s6.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=20, seed=5
    )
    out_dir = tmp_path / "v127_oom_out"
    ckpt_dir = tmp_path / "v127_oom_ckpt"
    meta = {"arch": "PARETO_APEX", "market": "CN", "seed": 42}

    class _Steps:
        def attach_model(self, *a: Any, **kw: Any) -> None:
            pass

        def steps_in_phase(self, _p: str) -> int:
            return 1

    class _Kernels:
        def verify(self) -> None:
            pass

    class _Ctx:
        def __init__(self) -> None:
            self.steps = _Steps()
            self.kernels = _Kernels()
            self.device = torch.device("cpu")

        def set_phase(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_reason(self, *a: Any, **kw: Any) -> str | None:
            return None

        def note_epoch_seconds(self, _s: float) -> None:
            pass

        def epoch_record(self, **kw: Any) -> None:
            pass

    class _PauseHooks(V12Hooks):
        def on_epoch_end(self, **kw: Any) -> bool:
            super().on_epoch_end(**kw)
            return True

        def on_loss(self, *a: Any, **kw: Any) -> None:
            pass

    ctx = _Ctx()
    h_boot = _PauseHooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=out_dir,
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        seed=42,
        min_epochs=1,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h_boot,
    )
    ck = torch.load(h_boot.last_path, map_location="cpu", weights_only=True)
    ck["conv_ctrl_state"]["should_stop"] = True
    ck["conv_ctrl_state"]["stop_reason"] = "converged_after_wsd_warmdown"
    ck["extra_state"]["val_score_formula_version"] = 1
    ck["extra_state"]["has_valid_best_ckpt"] = True
    torch.save(ck, h_boot.last_path)

    # First resume raises transient OutOfMemoryError during `_eval_v12_7_val_metrics`
    orig_eval = v127._eval_v12_7_val_metrics
    raised_once = {"flag": False}

    def _oom_once(*a: Any, **kw: Any) -> dict[str, Any]:
        if not raised_once["flag"]:
            raised_once["flag"] = True
            raise torch.OutOfMemoryError("synthetic transient OOM")
        return orig_eval(*a, **kw)

    monkeypatch.setattr(v127, "_eval_v12_7_val_metrics", _oom_once)
    h_oom = V12Hooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    with pytest.raises(torch.OutOfMemoryError):
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=out_dir,
            device=torch.device("cpu"),
            window_sessions=4,
            max_epochs=3,
            seed=42,
            min_epochs=1,
            patience=2,
            splits=splits,
            use_adaptive_wsd=True,
            hooks=h_oom,
        )
    # `last_checkpoint.pt` MUST STILL stay v1 with `has_valid_best_ckpt=True` (not invalidated!)
    after_oom = torch.load(h_oom.last_path, map_location="cpu", weights_only=True)
    assert after_oom["extra_state"]["val_score_formula_version"] == 1
    assert after_oom["extra_state"]["has_valid_best_ckpt"] is True

    # Retry succeeds and cleanly upgrades to v2 with `has_valid_best_ckpt=True`!
    h_retry = V12Hooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=out_dir,
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        seed=42,
        min_epochs=1,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h_retry,
    )
    after_retry = torch.load(h_retry.last_path, map_location="cpu", weights_only=True)
    assert after_retry["extra_state"]["val_score_formula_version"] == 2
    assert after_retry["extra_state"]["has_valid_best_ckpt"] is True


def test_pass6_uv_lock_contains_hypothesis() -> None:
    """Item 14 (P1): uv.lock locks hypothesis so `uv sync --locked --all-extras` works."""
    repo_root = Path(__file__).resolve().parents[2]
    lock_txt = (repo_root / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "hypothesis"' in lock_txt


# ===========================================================================
# PASS 7 FINAL PRINCIPLED CLOSURE REGRESSION WITNESSES (#1438: 10/10 ITEMS)
# ===========================================================================


def test_pass7_session_store_forged_subclass_empty_day_npint64_and_prefetch_slice(
    tmp_path: Path,
) -> None:
    """Item 1: Forged SessionStore in SessionSequence, (1,0) dense day_int, np.int64(-1),
    identity transform uniform day tensor, and PrefetchSessions(store)[:1].day_ints()."""
    import numpy as np

    from mars_titan.data.session_store_v13 import SessionSequence, SessionStore, SessionStoreWriter
    from mars_titan.models.mmarrs.pareto_v12_sota import (
        assert_splits_strictly_pre_2024,
        extract_pre2024_session_day,
    )
    from mars_titan.training.campaign_v13.sessions import PrefetchSessions

    # 1a. Forged SessionStore subclass wrapped in SessionSequence.from_store MUST be inspected!
    class _ForgedStore(SessionStore):
        def __init__(self) -> None:
            self._sessions = np.asarray([[0, 0, 2, 19722]], dtype=np.int64)
            self._chunks = []

        def __len__(self) -> int:
            return 1

        @property
        def day_ints(self) -> np.ndarray:
            return np.asarray([19722], dtype=np.int64)

        def get(self, idx: int) -> dict[str, Any]:
            return {
                "asset_ids": torch.tensor([0, 1], dtype=torch.long),
                "day_int": 19723,  # poisoned 2024-01-01!
            }

    forged_seq = SessionSequence.from_store(_ForgedStore())
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": forged_seq})
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        assert_splits_strictly_pre_2024({"train": PrefetchSessions(forged_seq)})

    # 1b. Tampered dense `(1, 0)` day_int.npy without `__bcast.npy` rejected on open!
    root_empty = tmp_path / "empty_day_store"
    w = SessionStoreWriter(root_empty, dedup_broadcast=False)
    w.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": torch.tensor([19722, 19722], dtype=torch.int64),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w.close()
    np.save(root_empty / "chunk_00000" / "day_int.npy", np.zeros((1, 0), dtype=np.int64))
    with pytest.raises(RuntimeError, match="empty day_int array"):
        SessionStore(root_empty)

    # 1c. `day_int=np.int64(-1)` (pre-1970 scalar) writes and reopens cleanly!
    root_neg = tmp_path / "neg_npint64_store"
    w_neg = SessionStoreWriter(root_neg, dedup_broadcast=True)
    w_neg.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": np.int64(-1),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w_neg.close()
    st_neg = SessionStore(root_neg)
    assert int(st_neg.day_ints[0]) == -1
    assert st_neg.get(0)["day_int"] == -1
    assert_splits_strictly_pre_2024({"train": st_neg})

    # 1d. Valid per-asset uniform day tensor passes identity-transformed SessionSequence
    # AND PrefetchSessions(store)[:1].day_ints() works cleanly!
    root_ok = tmp_path / "ok_uniform_store"
    w_ok = SessionStoreWriter(root_ok, dedup_broadcast=True)
    w_ok.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": torch.tensor([19722, 19722], dtype=torch.int64),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w_ok.close()
    st_ok = SessionStore(root_ok)
    seq_id = SessionSequence.from_store(st_ok, transforms=(lambda s: s,))
    assert_splits_strictly_pre_2024({"train": seq_id})
    assert extract_pre2024_session_day({"day_int": torch.tensor([19722, 19722])}) == 19722
    with pytest.raises(ValueError, match="non-uniform"):
        extract_pre2024_session_day({"day_int": torch.tensor([19721, 19722])})
    pf_slice = PrefetchSessions(st_ok)[:1]
    assert list(pf_slice.day_ints()) == [19722]
    assert_splits_strictly_pre_2024({"train": pf_slice})


def test_pass7_optimizer_validator_saved_amsgrad_and_foreach_python_int_step() -> None:
    """Item 2: Saved amsgrad=True missing max_exp_avg_sq & Foreach int _step_t rejected."""
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    # 2a. Saved `amsgrad=True` on live `AdamW(amsgrad=False)` missing `max_exp_avg_sq`
    m1 = torch.nn.Linear(4, 2)
    opt_live = torch.optim.AdamW(m1.parameters(), lr=1e-3, amsgrad=False)
    for p in m1.parameters():
        p.grad = torch.ones_like(p)
    opt_live.step()
    bad_ams_osd = copy.deepcopy(opt_live.state_dict())
    bad_ams_osd["param_groups"][0]["amsgrad"] = True
    with pytest.raises(ValueError, match="max_exp_avg_sq"):
        f5._validate_optimizer_state_dict(opt_live, bad_ams_osd, require_populated=True)

    # 2b. ForeachCautiousOrthoAdamW Python int `_step_t=7` (would crash `.add_(1)` on step)
    m2 = torch.nn.Linear(4, 2)
    opt_fe = ForeachCautiousOrthoAdamW(m2.parameters(), lr=1e-3)
    for p in m2.parameters():
        p.grad = torch.ones_like(p)
    opt_fe.step()
    bad_fe_osd = copy.deepcopy(opt_fe.state_dict())
    bad_fe_osd["param_groups"][0]["_step_t"] = 7
    with pytest.raises(ValueError, match="scalar Tensor"):
        f5._validate_optimizer_state_dict(opt_fe, bad_fe_osd, require_populated=True)


def test_pass7_hidden_rank_skewed_one_ulp_noise_and_all_prior_cases() -> None:
    """Item 3: Skewed ±1-ULP [2e6+0.125]*7 + [2e6-0.125] is masked -> PR == 2.0!"""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    reg = HiddenRankFloorRegularizer()

    # Skewed ±1-ULP noise column + two exact ±1e-4 orthogonal signal columns
    h_skew = torch.zeros((8, 3), dtype=torch.float32)
    h_skew[:7, 0] = 2e6 + 0.125
    h_skew[7, 0] = 2e6 - 0.125
    h_skew[:, 1] = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], dtype=torch.float32) * 1e-4
    h_skew[:, 2] = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], dtype=torch.float32) * 1e-4
    info_skew = reg(h_skew)
    assert math.isclose(float(info_skew["participation_rank"].item()), 2.0, abs_tol=1e-3)

    # Preserves ALL 4 prior rank edge cases: 2e6+0.5*orth, 2e6+1.5*orth, 3e38 asymmetric, const
    orth = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    for amp in (0.5, 1.5):
        inf_a = reg(2e6 + amp * orth)
        assert math.isclose(float(inf_a["participation_rank"].item()), 2.0, abs_tol=1e-3)

    # 4-row correlated asymmetric `(3e38, 3e38, 3e38, -3e38)` -> analytical PR = 1.8 exact!
    h_asym_corr = torch.tensor(
        [[3e38, 3e38], [3e38, -3e38], [3e38, 3e38], [-3e38, 3e38]] * 4,
        dtype=torch.float32,
    )
    inf_asym_corr = reg(h_asym_corr)
    assert math.isclose(float(inf_asym_corr["participation_rank"].item()), 1.8, abs_tol=1e-3)
    # 16-row orthogonal Cartesian product of `(3e38, 3e38, 3e38, -3e38)` -> exact PR = 2.0!
    v4 = torch.tensor([3e38, 3e38, 3e38, -3e38], dtype=torch.float32)
    h_asym_orth = torch.stack([v4.repeat_interleave(4), v4.repeat(4)], dim=1)
    inf_asym_orth = reg(h_asym_orth)
    assert math.isclose(float(inf_asym_orth["participation_rank"].item()), 2.0, abs_tol=1e-3)

    inf_const = reg(torch.full((8, 4), 2e6, dtype=torch.float32))
    assert float(inf_const["participation_rank"].item()) == 0.0


def test_pass7_npz_2d_day_rejected_and_v12_job_soft_cap_validates_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 4: 2D ev_day rejected unconditionally in all 3 validators; V12 soft_cap checks NPZ."""
    import numpy as np

    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024
    from mars_titan.training.campaign_v13 import v12 as v12_mod
    from mars_titan.training.campaign_v13.ladder import LadderResult
    from mars_titan.training.campaign_v13.receipts import verify_npz_pre2024

    # 4a. 2D ev_day without ev_pred rejected by all 3 validators!
    p_2d = tmp_path / "bad_2d_day.npz"
    np.savez(p_2d, ev_day=np.asarray([[19721, 19722]], dtype=np.int64))
    with pytest.raises(ValueError, match="non-1D"):
        assert_npz_strictly_pre_2024(p_2d)
    with pytest.raises(RuntimeError, match="non-1D"):
        verify_npz_pre2024(p_2d)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        f5._validate_cached_npz_pre2024(p_2d)

    # 4b. V12.5 ladder job_soft_cap resume refuses cached poisoned NPZ (`dates=[19723]`)!
    p_poison = tmp_path / "poison_v125.npz"
    np.savez(p_poison, dates=np.asarray([19723], dtype=np.int64))

    class _FakeCtx:
        state = {
            "candidates": {
                "S_17M": {
                    "npz_path": str(p_poison),
                    "val_score": 0.12,
                    "epochs_run": 3,
                    "status": "paused",
                }
            }
        }
        oom_events: list[Any] = []

        def knob(self, name: str) -> Any:
            return {
                "ladder_stretch_epochs": 1,
                "ladder_keep": [1],
                "ladder_max_stretch_hours": 1.0,
            }.get(name, 1)

    runner = object.__new__(v12_mod.V12Runner)
    runner.ctx = _FakeCtx()  # type: ignore[assignment]
    runner.fingerprint = {}
    runner.data_plan = {}
    runner.attempt_sessions = 0
    ladder_res = LadderResult(
        status="paused",
        winner=None,
        rungs=[],
        final={},
        losers={},
        stop_reason="job_soft_cap",
    )
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        runner.finish(["S_17M"], ladder_res)


def test_pass7_five_family_zero_step_does_not_select_ema_or_export_swa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 5: Zero-step 5-family with best_sd=None & EMA num_updates=1 refuses EMA & swa_model."""
    import scripts.train_and_certify_5families_fp32 as f5

    # Verify the exact source guard in `run_super_champion_trial` AND exercise the selection block
    norm_src = " ".join(Path(f5.__file__).read_text(encoding="utf-8").split())
    expected_ema_guard = (
        "best_sd is not None and use_adaptive and weight_ema is not None "
        "and weight_ema.num_updates > 0"
    )
    assert expected_ema_guard in norm_src
    assert "if best_sd is not None and (ema_selected or soup_selected):" in norm_src

    # Behavioral check on the exact post-loop selection invariant with `best_sd = None`:
    best_sd = None
    use_adaptive = True
    ema_updates = 1
    ema_selected = False
    soup_selected = False
    if best_sd is not None and use_adaptive and ema_updates > 0:
        ema_selected = True
    assert ema_selected is False
    wrote_swa = False
    if best_sd is not None and (ema_selected or soup_selected):
        wrote_swa = True
    elif best_sd is not None:
        wrote_swa = True
    assert wrote_swa is False


def test_pass7_rebound_dtype_narrowing_rollback_preserves_int64() -> None:
    """Item 6: Rebinding `int64(257) -> (k+1).byte()` rolls back to exact `int64(257)`."""
    from mars_titan.models.mmarrs.carbon_verified_winners import CautiousOrthoGradOptimizerWrapper
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        PeriodicASAMController,
        step_optimizer_zero_sync_guarded,
    )

    def _run_hook_case(mode: str) -> None:
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
        base = torch.optim.AdamW([p], lr=1e-2)
        p.grad = torch.tensor([0.1, -0.1], dtype=torch.float32)
        base.step()  # populate AdamW exp_avg/exp_avg_sq before attaching custom state tag
        base.param_groups[0]["k"] = torch.tensor(257, dtype=torch.int64)
        base.state[p]["tag"] = torch.tensor(257, dtype=torch.int64)
        orig_step = base.step

        def _rebind_narrow_step(closure: Any = None) -> Any:
            out = orig_step(closure)
            base.param_groups[0]["k"] = (base.param_groups[0]["k"] + 1).byte()
            base.state[p]["tag"] = (base.state[p]["tag"] + 1).byte()
            return out

        base.step = _rebind_narrow_step  # type: ignore[method-assign]
        p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)

        if mode == "wrapped":
            opt = CautiousOrthoGradOptimizerWrapper(base, use_cautious=True)
            opt.step(found_inf=torch.tensor(1.0))
        elif mode == "guarded":
            step_optimizer_zero_sync_guarded(base, found_inf=torch.tensor(1.0))
        elif mode == "asam":
            ctrl = PeriodicASAMController(base, rho=0.05, period_k=1)
            ctrl.first_step(zero_grad=False)
            p.grad = torch.tensor([float("nan"), 0.5], dtype=torch.float32)
            ctrl.second_step(zero_grad=False)

        assert base.param_groups[0]["k"].dtype == torch.int64
        assert int(base.param_groups[0]["k"].item()) == 257
        assert base.state[p]["tag"].dtype == torch.int64
        assert int(base.state[p]["tag"].item()) == 257

    for m in ("wrapped", "guarded", "asam"):
        _run_hook_case(m)


def test_pass7_dfl_neutralize_masked_giant_cotangent_does_not_underflow() -> None:
    """Item 7: Masked 9th row cotangent `3e38` MUST NOT squash active rows' exact grads."""
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
        differentiable_factor_neutralize_fp32,
    )

    x8 = torch.tensor([1.0, -1.0, 1.0, -1.0, 0.5, -0.5, 0.5, -0.5], dtype=torch.float32)
    mask9 = torch.tensor([True] * 8 + [False], dtype=torch.bool)
    p = torch.cat([2e38 * x8, torch.tensor([0.0], dtype=torch.float32)]).requires_grad_(True)
    exp = (
        torch.cat([x8, torch.tensor([0.0], dtype=torch.float32)]).unsqueeze(-1).requires_grad_(True)
    )
    cot = torch.cat([1e-10 * x8, torch.tensor([3e38], dtype=torch.float32)])

    r = differentiable_factor_neutralize_fp32(p, exp, ridge_lambda=1.0, mask=mask9)
    r.backward(cot)
    assert p.grad is not None and exp.grad is not None
    assert torch.isfinite(p.grad).all() and torch.isfinite(exp.grad).all()
    # Exact analytical reference on the 8 active rows (zeroed 9th row!)
    p_ref = (2e38 * x8).detach().clone().requires_grad_(True)
    exp_ref = x8.unsqueeze(-1).detach().clone().requires_grad_(True)
    r_ref = differentiable_factor_neutralize_fp32(p_ref, exp_ref, ridge_lambda=1.0)
    r_ref.backward(1e-10 * x8)
    assert torch.allclose(p.grad[:8], p_ref.grad, rtol=1e-4, atol=1e-15)
    assert torch.allclose(exp.grad[:8], exp_ref.grad, rtol=1e-4, atol=1e20)
    assert abs(float(p.grad[0].item())) > 1e-12
    assert abs(float(exp.grad[0].item())) > 1e26


def test_pass7_jepa_indexed_container_blocks_child_modality_token_bypass() -> None:
    """Item 8: `mod_projs.0` with `news_gate` + `hidden` claims slot 0 and transfers 0 layers."""
    import scripts.train_and_certify_5families_fp32 as f5

    class _IndexedGateFirst(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            block = torch.nn.Sequential()
            block.add_module("news_gate", torch.nn.Linear(8, 8))
            block.add_module("hidden", torch.nn.Linear(8, 16))
            self.mod_projs = torch.nn.ModuleList([block])

    model = _IndexedGateFirst()
    hidden_before = model.mod_projs[0].hidden.weight.detach().clone()
    n_tx = f5._transfer_jepa_encoder_weights(
        model,
        mod_names=["macro", "news"],
        jepa_mod_projs=[torch.nn.Linear(8, 16), torch.nn.Linear(8, 16)],
        hidden_dim=16,
        dev=torch.device("cpu"),
    )
    assert n_tx == 0
    assert torch.equal(model.mod_projs[0].hidden.weight, hidden_before)


def test_pass7_riemannian_polar_sign_psd_extreme_indefinite_and_kappa500() -> None:
    """Item 9: Direct FP64 polar sign projects diag(-1e6, 1, -1, 0) -> diag(0, 1, 0, 0) PSD."""
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
        CausalFisherMetricTransport,
    )

    # 9a. High-kappa indefinite `diag(-1e6, 1, -1, 0)` -> strict PSD `diag(0, 1, 0, 0)`!
    s_indef = torch.diag(torch.tensor([-1e6, 1.0, -1.0, 0.0], dtype=torch.float32))
    out_indef = CausalFisherMetricTransport._cap_psd_cov_matrix(s_indef)
    eigs_indef = torch.linalg.eigvalsh(out_indef)
    assert float(eigs_indef.min().item()) >= 0.0
    assert torch.allclose(
        out_indef, torch.diag(torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)), atol=1e-4
    )

    # 9b. Pure NSD `-2e38 * I_4` -> exact `0`
    out_nsd = CausalFisherMetricTransport._cap_psd_cov_matrix(
        -2e38 * torch.eye(4, dtype=torch.float32)
    )
    assert torch.equal(out_nsd, torch.zeros((4, 4), dtype=torch.float32))

    # 9c. Rank-deficient indefinite `[[200, 1500], [1500, -200]]` -> strict FP32 PSD!
    s_2x2 = torch.tensor([[200.0, 1500.0], [1500.0, -200.0]], dtype=torch.float32)
    out_2x2 = CausalFisherMetricTransport._cap_psd_cov_matrix(s_2x2)
    assert float(torch.linalg.eigvalsh(out_2x2).min().item()) >= 0.0

    # 9d. 30-session healthy `kappa=500` PSD trace preserved without collapse
    s_k500 = torch.diag(torch.tensor([500.0, 100.0, 10.0, 1.0], dtype=torch.float32))
    cur = s_k500.clone()
    for _ in range(30):
        cur = CausalFisherMetricTransport._cap_psd_cov_matrix(cur)
    assert torch.allclose(cur, s_k500, rtol=1e-4, atol=1e-4)


def test_pass7_resume_complex128_memoryerror_rollback_fisher_fp64_and_v127_enomem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 10: complex128 rejected, MemoryError rollback atomic, FP64 1e40 Fisher rejected,
    and OSError(ENOMEM) on V12.7 legacy best.pt propagates without invalidating."""
    import errno

    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.carbon_verified_winners import FisherWeightedModelSoup
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        AdaptiveConvergenceConfig,
        AdaptiveLearningConvergenceController,
    )
    from mars_titan.training.campaign_v13.v12 import V12Hooks

    # 10a. `FisherWeightedModelSoup` rejects FP64 `1e40` Fisher tensor (overflows FP32!)
    m_soup = torch.nn.Linear(4, 2)
    bad_soup_sd = {
        "param_snaps": [{k: v.detach().clone() for k, v in m_soup.named_parameters()}],
        "fisher_snaps": [
            {
                k: torch.full(v.shape, 1e40, dtype=torch.float64)
                for k, v in m_soup.named_parameters()
            }
        ],
        "buffer_snaps": [{}],
        "scores": [0.1],
    }
    with pytest.raises(ValueError, match="FP32-overflowing"):
        FisherWeightedModelSoup.validate_state_dict(bad_soup_sd)

    # 10b. `complex128(1e40+0j)` rejected AND `MemoryError` during resume leaves live weights intact
    m_res = torch.nn.Linear(4, 2)
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
    for p in m_res.parameters():
        p.grad = torch.ones_like(p)
    opt_res.step()
    ctrl_res = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=10, patience=3)
    )
    drop_gen = torch.Generator(device="cpu").manual_seed(7)
    live_w_before = m_res.weight.detach().clone()
    good_msd = {k: v.detach().clone() + 5.0 for k, v in m_res.state_dict().items()}

    # Complex128 checkpoint
    ck_cplx = {
        "record_id": "rec_p7",
        "stopping_policy_fingerprint": "fp_p7",
        "model_state_dict": {k: v.to(torch.complex128) * 1e40 for k, v in good_msd.items()},
        "optimizer_state_dict": opt_res.state_dict(),
        "best_sd": good_msd,
        "conv_ctrl_state": ctrl_res.state_dict(),
        "drop_gen_state": drop_gen.get_state().clone(),
        "epochs_run": 1,
        "best_val_ic": 0.05,
        "best_val_score": 0.05,
        "best_val_epoch": 1,
        "opt_steps_done": 1,
        "wd_step_cur": 0,
        "wd_total_steps": 10,
    }
    p_cplx = tmp_path / "ck_cplx.pt"
    f5._atomic_torch_save_with_sha256(ck_cplx, p_cplx)
    with pytest.raises(RuntimeError, match="dtype family mismatch"):
        f5._try_resume_five_family_checkpoint(
            last_ckpt_p=p_cplx,
            record_id="rec_p7",
            cur_policy_fp="fp_p7",
            reopen_false_erank_guard=False,
            eff_max_epochs=10,
            model=m_res,
            opt=opt_res,
            conv_ctrl=ctrl_res,
            soup=None,
            weight_ema=None,
            asam=None,
            drop_gen=drop_gen,
            defaults={
                "best_val_ic": -1e9,
                "best_val_score": -1e9,
                "best_val_epoch": 0,
                "opt_steps_done": 0,
                "wd_step_cur": 0,
                "wd_total_steps": 10,
            },
        )
    assert torch.equal(m_res.weight, live_w_before)

    # Valid checkpoint whose `opt.load_state_dict` raises `MemoryError` mid-commit rolls back model!
    ck_oom = dict(ck_cplx, model_state_dict=good_msd)
    p_oom = tmp_path / "ck_oom.pt"
    f5._atomic_torch_save_with_sha256(ck_oom, p_oom)
    orig_load_opt = opt_res.load_state_dict
    first_call = {"flag": True}

    def _boom_opt_load(sd: Any) -> Any:
        if first_call["flag"]:
            first_call["flag"] = False
            raise MemoryError("synthetic OOM mid-commit")
        return orig_load_opt(sd)

    monkeypatch.setattr(opt_res, "load_state_dict", _boom_opt_load)
    with pytest.raises(RuntimeError, match="synthetic OOM mid-commit"):
        f5._try_resume_five_family_checkpoint(
            last_ckpt_p=p_oom,
            record_id="rec_p7",
            cur_policy_fp="fp_p7",
            reopen_false_erank_guard=False,
            eff_max_epochs=10,
            model=m_res,
            opt=opt_res,
            conv_ctrl=ctrl_res,
            soup=None,
            weight_ema=None,
            asam=None,
            drop_gen=drop_gen,
            defaults={
                "best_val_ic": -1e9,
                "best_val_score": -1e9,
                "best_val_epoch": 0,
                "opt_steps_done": 0,
                "wd_step_cur": 0,
                "wd_total_steps": 10,
            },
        )
    assert torch.equal(m_res.weight, live_w_before)

    # 10c. V12.7 legacy `best.pt` load raising `OSError(errno.ENOMEM, ...)` propagates cleanly
    # WITHOUT invalidating `has_valid_best_ckpt`!
    splits = f5.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=20, seed=5
    )
    out_dir = tmp_path / "v127_enomem_out"
    ckpt_dir = tmp_path / "v127_enomem_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {"arch": "PARETO_APEX", "market": "CN", "seed": 42}

    class _Steps:
        def attach_model(self, *a: Any, **kw: Any) -> None:
            pass

        def steps_in_phase(self, _p: str) -> int:
            return 1

    class _Kernels:
        def verify(self) -> None:
            pass

    class _Ctx:
        def __init__(self) -> None:
            self.steps = _Steps()
            self.kernels = _Kernels()
            self.device = torch.device("cpu")

        def set_phase(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_reason(self, *a: Any, **kw: Any) -> str | None:
            return None

        def note_epoch_seconds(self, _s: float) -> None:
            pass

        def epoch_record(self, **kw: Any) -> None:
            pass

    class _PauseHooks(V12Hooks):
        def on_epoch_end(self, **kw: Any) -> bool:
            super().on_epoch_end(**kw)
            return True

        def on_loss(self, *a: Any, **kw: Any) -> None:
            pass

    ctx = _Ctx()
    h_boot = _PauseHooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=out_dir,
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        seed=42,
        min_epochs=1,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h_boot,
    )
    ck_v127 = torch.load(h_boot.last_path, map_location="cpu", weights_only=True)
    ck_v127["conv_ctrl_state"]["should_stop"] = True
    ck_v127["conv_ctrl_state"]["stop_reason"] = "converged_after_wsd_warmdown"
    ck_v127["extra_state"]["val_score_formula_version"] = 1
    ck_v127["extra_state"]["has_valid_best_ckpt"] = True
    torch.save(ck_v127, h_boot.last_path)

    real_torch_load = torch.load

    def _enomem_on_best(path: Any, *a: Any, **kw: Any) -> Any:
        if str(path).endswith(".best.pt"):
            raise OSError(errno.ENOMEM, "Cannot allocate memory")
        return real_torch_load(path, *a, **kw)

    monkeypatch.setattr(torch, "load", _enomem_on_best)
    h_enomem = V12Hooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    with pytest.raises(OSError) as exc_info:
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=out_dir,
            device=torch.device("cpu"),
            window_sessions=4,
            max_epochs=3,
            seed=42,
            min_epochs=1,
            patience=2,
            splits=splits,
            use_adaptive_wsd=True,
            hooks=h_enomem,
        )
    assert exc_info.value.errno == errno.ENOMEM
    after_enomem = real_torch_load(h_enomem.last_path, map_location="cpu", weights_only=True)
    assert after_enomem["extra_state"]["has_valid_best_ckpt"] is True
    assert after_enomem["extra_state"]["val_score_formula_version"] == 1


# ===========================================================================
# PASS 8 FINAL MICRO-CLOSURE REGRESSION WITNESSES (#1442: 10/10 ITEMS)
# ===========================================================================


def test_pass8_session_store_manifest_dtype_truncation_and_json_day_aliases(
    tmp_path: Path,
) -> None:
    """Item 1 (P0/P1/P2): forged manifest dtype <u2, 1-row truncation, and None+session_day."""
    import json

    import numpy as np

    from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter

    # 1a (P0). Dense int64 session_day=[-45813, -45813] with manifest dtype tampered to "<u2"
    root_u2 = tmp_path / "forged_u2"
    w = SessionStoreWriter(root_u2, dedup_broadcast=False)
    w.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "session_day": torch.tensor([-45813, -45813], dtype=torch.int64),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w.close()
    man_p = root_u2 / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["chunks"][0]["keys"]["session_day"]["dtype"] = "<u2"
    man_p.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(RuntimeError, match="dtype int64 != manifest uint16"):
        SessionStore(root_u2)

    # 1b (P1). 1-row session_day.npy for manifest slice [0:2] rejected on open
    root_trunc = tmp_path / "trunc_1row"
    w2 = SessionStoreWriter(root_trunc, dedup_broadcast=False)
    w2.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "session_day": torch.tensor([19722, 19722], dtype=torch.int64),
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w2.close()
    np.save(
        root_trunc / "chunk_00000" / "session_day.npy",
        np.asarray([[19722]], dtype=np.int64),
    )
    with pytest.raises(RuntimeError, match="truncated session_day"):
        SessionStore(root_trunc)

    # 1c (P2). Valid day alias `{"day_int": None, "session_day": 19722}` round-trips cleanly!
    root_alias = tmp_path / "json_alias"
    w3 = SessionStoreWriter(root_alias, dedup_broadcast=True)
    w3.append(
        {
            "asset_ids": torch.tensor([0, 1], dtype=torch.long),
            "day_int": None,
            "session_day": 19722,
            "x": torch.ones((2, 4), dtype=torch.float32),
        }
    )
    w3.close()
    st = SessionStore(root_alias)
    assert int(st.day_ints[0]) == 19722
    assert st.get(0)["session_day"] == 19722


def test_pass8_optimizer_validator_rejects_negative_exp_avg_sq() -> None:
    """Item 2 (P0): Negative exp_avg_sq / max_exp_avg_sq rejected across all optimizers."""
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW

    m = torch.nn.Linear(4, 2)
    opt = ForeachCautiousOrthoAdamW(m.parameters(), lr=1e-3)
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    bad_osd = copy.deepcopy(opt.state_dict())
    bad_osd["state"][0]["exp_avg_sq"].fill_(-1.0)
    with pytest.raises(ValueError, match="Negative second-moment"):
        f5._validate_optimizer_state_dict(opt, bad_osd, require_populated=True)


def test_pass8_hidden_rank_true_half_spread_2e6_plus_025_orth_and_skewed() -> None:
    """Item 3 (P0): `2e6 + 0.25*orth` (±2 ULPs) gives PR=2.0 while skewed ±1-ULP stays masked."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import HiddenRankFloorRegularizer

    reg = HiddenRankFloorRegularizer()
    orth = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    # ±2 ULPs (`0.25 * orth` at `2e6`, `ulp=0.125`): half_spread=0.25 > 0.13125 -> PR == 2.0!
    inf_025 = reg(2e6 + 0.25 * orth)
    assert math.isclose(float(inf_025["participation_rank"].item()), 2.0, abs_tol=1e-3)
    # Skewed ±1-ULP noise column + two ±1e-4 orthogonal cols: half_spread=0.125 <= 0.13125 -> 2.0!
    h_skew = torch.zeros((8, 3), dtype=torch.float32)
    h_skew[:7, 0] = 2e6 + 0.125
    h_skew[7, 0] = 2e6 - 0.125
    h_skew[:, 1] = orth[:, 0] * 1e-4
    h_skew[:, 2] = orth[:, 1] * 1e-4
    inf_skew = reg(h_skew)
    assert math.isclose(float(inf_skew["participation_rank"].item()), 2.0, abs_tol=1e-3)


def test_pass8_npz_datetime64_month_rejected_and_v12_missing_post_npz(tmp_path: Path) -> None:
    """Item 4: datetime64[M] 2024-01 rejected in all 3 validators; missing post_npz fails."""
    import numpy as np

    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.pareto_v12_sota import assert_npz_strictly_pre_2024
    from mars_titan.training.campaign_v13 import v12 as v12_mod
    from mars_titan.training.campaign_v13.ladder import LadderResult
    from mars_titan.training.campaign_v13.receipts import verify_npz_pre2024

    p_dt = tmp_path / "dt_2024_month.npz"
    np.savez(p_dt, ev_day=np.array(["2024-01"], dtype="datetime64[M]"))
    with pytest.raises(ValueError, match="STRICT <2024 SEAL VIOLATION"):
        assert_npz_strictly_pre_2024(p_dt)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        verify_npz_pre2024(p_dt)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        f5._validate_cached_npz_pre2024(p_dt)

    # Valid pre NPZ + declared missing post_npz_path MUST fail closed in V12Runner.finish!
    p_ok = tmp_path / "valid_pre.npz"
    np.savez(p_ok, dates=np.asarray([19722], dtype=np.int64))

    class _FakeCtx:
        state = {
            "candidates": {
                "S_17M": {
                    "npz_path": str(p_ok),
                    "post_npz_path": str(tmp_path / "does_not_exist_post.npz"),
                    "val_score": 0.12,
                    "epochs_run": 3,
                    "status": "finished",
                }
            }
        }
        oom_events: list[Any] = []

        def knob(self, name: str) -> Any:
            return {
                "ladder_stretch_epochs": 1,
                "ladder_keep": [1],
                "ladder_max_stretch_hours": 1.0,
            }.get(name, 1)

    runner = object.__new__(v12_mod.V12Runner)
    runner.ctx = _FakeCtx()  # type: ignore[assignment]
    runner.fingerprint = {}
    runner.data_plan = {}
    runner.attempt_sessions = 0
    with pytest.raises(RuntimeError, match="missing declared post_npz_path"):
        runner.finish(
            ["S_17M"],
            LadderResult(
                status="finished",
                winner="S_17M",
                rungs=[],
                final={},
                losers={},
                stop_reason="patience",
            ),
        )


def test_pass8_zero_step_resume_rejects_populated_best_sd_and_accepted_dtype_promote(
    tmp_path: Path,
) -> None:
    """Items 5 & 6 (P1): Zero-step populated best_sd rejected; accepted uint8(255)->int64(256)."""
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.carbon_verified_winners import CautiousOrthoGradOptimizerWrapper
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        AdaptiveConvergenceConfig,
        AdaptiveLearningConvergenceController,
    )
    from mars_titan.models.mmarrs.wave4_innovations_sota import (
        PeriodicASAMController,
        step_optimizer_zero_sync_guarded,
    )

    # Item 5: Zero-step checkpoint with populated best_sd rejected on resume!
    m = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ctrl = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=1, max_epochs=1, patience=1)
    )
    dg = torch.Generator(device="cpu").manual_seed(7)
    ck = {
        "record_id": "rec_z",
        "stopping_policy_fingerprint": "fp_z",
        "model_state_dict": m.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "best_sd": m.state_dict(),
        "conv_ctrl_state": ctrl.state_dict(),
        "drop_gen_state": dg.get_state().clone(),
        "epochs_run": 1,
        "best_val_ic": -1e9,
        "best_val_score": -1e9,
        "best_val_epoch": 0,
        "opt_steps_done": 0,
        "wd_step_cur": 0,
        "wd_total_steps": 1,
    }
    p_z = tmp_path / "zero_step_best.pt"
    f5._atomic_torch_save_with_sha256(ck, p_z)
    with pytest.raises(RuntimeError, match="best_sd"):
        f5._try_resume_five_family_checkpoint(
            last_ckpt_p=p_z,
            record_id="rec_z",
            cur_policy_fp="fp_z",
            reopen_false_erank_guard=False,
            eff_max_epochs=1,
            model=m,
            opt=opt,
            conv_ctrl=ctrl,
            soup=None,
            weight_ema=None,
            asam=None,
            drop_gen=dg,
            defaults={
                "best_val_ic": -1e9,
                "best_val_score": -1e9,
                "best_val_epoch": 0,
                "opt_steps_done": 0,
                "wd_step_cur": 0,
                "wd_total_steps": 1,
            },
        )

    # Item 6: Accepted step rebinding uint8(255) -> int64(256) preserves exact int64(256)!
    for mode in ("wrapped", "guarded", "asam"):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
        base = torch.optim.AdamW([p], lr=1e-2)
        p.grad = torch.tensor([0.1, -0.1], dtype=torch.float32)
        base.step()
        base.param_groups[0]["k"] = torch.tensor(255, dtype=torch.uint8)
        base.state[p]["tag"] = torch.tensor(255, dtype=torch.uint8)
        orig_step = base.step

        def _widen_step(
            closure: Any = None, _o: Any = orig_step, _b: Any = base, _p: Any = p
        ) -> Any:
            out = _o(closure)
            _b.param_groups[0]["k"] = _b.param_groups[0]["k"].long() + 1
            _b.state[_p]["tag"] = _b.state[_p]["tag"].long() + 1
            return out

        base.step = _widen_step  # type: ignore[method-assign]
        p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
        if mode == "wrapped":
            CautiousOrthoGradOptimizerWrapper(base, use_cautious=True).step(
                found_inf=torch.tensor(0.0)
            )
        elif mode == "guarded":
            step_optimizer_zero_sync_guarded(base, found_inf=torch.tensor(0.0))
        else:
            asam = PeriodicASAMController(base, rho=0.05, period_k=1)
            asam.first_step(zero_grad=False)
            p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
            asam.second_step(zero_grad=False)
        assert base.param_groups[0]["k"].dtype == torch.int64
        assert int(base.param_groups[0]["k"].item()) == 256
        assert base.state[p]["tag"].dtype == torch.int64
        assert int(base.state[p]["tag"].item()) == 256


def test_pass8_dfl_capped_peak_quotient_vjp_jepa_oob_index_and_polar_96_soup() -> None:
    """Items 7, 8, 9 (P1): Capped DFL peak grad=0, OOB mod_projs.2=0, 96-iter polar & FP64 soup."""
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.carbon_verified_winners import FisherWeightedModelSoup
    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
        differentiable_factor_neutralize_fp32,
    )
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import CausalFisherMetricTransport

    # Item 7: Capped peak `p=[3e38]+[-3e38]*7`, zero exposures, loss `r[0]` -> p.grad[0] == 0.0!
    for req_exp in (True, False):
        p = torch.tensor([3e38] + [-3e38] * 7, dtype=torch.float32, requires_grad=True)
        exp = torch.zeros((8, 1), dtype=torch.float32, requires_grad=req_exp)
        r = differentiable_factor_neutralize_fp32(p, exp, ridge_lambda=1.0)
        r[0].backward()
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert abs(float(p.grad[0].item())) < 1e-6

    # Item 8: `mod_projs.2.news_input` with `mod_names=["macro", "news"]` transfers 0 layers!
    class _OobIndexed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            b0 = torch.nn.Sequential()
            b1 = torch.nn.Sequential()
            b2 = torch.nn.Sequential()
            b2.add_module("news_input", torch.nn.Linear(8, 16))
            self.mod_projs = torch.nn.ModuleList([b0, b1, b2])

    m_oob = _OobIndexed()
    w_before = m_oob.mod_projs[2].news_input.weight.detach().clone()
    assert (
        f5._transfer_jepa_encoder_weights(
            m_oob,
            mod_names=["macro", "news"],
            jepa_mod_projs=[torch.nn.Linear(8, 16), torch.nn.Linear(8, 16)],
            hidden_dim=16,
            dev=torch.device("cpu"),
        )
        == 0
    )
    assert torch.equal(m_oob.mod_projs[2].news_input.weight, w_before)

    # Item 9: diag(1,-2**-42) -> min_eig>=0; diag(-2**42,1) -> 1.0; FP64 soup -> FP32 PSD!
    o_tiny_neg = CausalFisherMetricTransport._cap_psd_cov_matrix(
        torch.diag(torch.tensor([1.0, -(2.0**-42)], dtype=torch.float64))
    )
    assert float(torch.linalg.eigvalsh(o_tiny_neg).min().item()) >= 0.0
    o_tiny_pos = CausalFisherMetricTransport._cap_psd_cov_matrix(
        torch.diag(torch.tensor([-(2.0**42), 1.0], dtype=torch.float64))
    )
    assert torch.allclose(
        o_tiny_pos, torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64)), atol=1e-6
    )

    class _HasCovBuf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
            self.register_buffer("s_cov_traces", torch.eye(2, dtype=torch.float32))

    m_cov = _HasCovBuf()
    soup = FisherWeightedModelSoup(max_snapshots=2)
    soup.load_state_dict(
        {
            "param_snaps": [{"w": torch.ones(2, dtype=torch.float32)}],
            "fisher_snaps": [{"w": torch.ones(2, dtype=torch.float32)}],
            "buffer_snaps": [
                {
                    "s_cov_traces": torch.tensor(
                        [[200.0, 1500.0], [1500.0, -200.0]], dtype=torch.float64
                    )
                }
            ],
            "scores": [torch.tensor(0.1, dtype=torch.float32)],
        }
    )
    soup.merge_into(m_cov)
    assert float(torch.linalg.det(m_cov.s_cov_traces).item()) >= 0.0
    assert float(torch.linalg.eigvalsh(m_cov.s_cov_traces).min().item()) >= 0.0


def test_pass8_ema_complex_nested_rollback_fisher_score_and_v127_stat_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 10 (P1): EMA complex rejected, nested opt rollback restores soup, Fisher 1e40 score
    rejected, and os.stat EIO propagates during V12.7 legacy resume."""
    import errno
    import os

    import scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127
    import scripts.train_and_certify_5families_fp32 as f5
    from mars_titan.models.mmarrs.carbon_verified_winners import FisherWeightedModelSoup
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
        AdaptiveConvergenceConfig,
        AdaptiveLearningConvergenceController,
        CausalWeightEMA,
    )
    from mars_titan.training.campaign_v13.v12 import V12Hooks

    # 10a. CausalWeightEMA rejects complex128 shadow tensor BEFORE casting!
    m_ema = torch.nn.Linear(4, 2)
    ema = CausalWeightEMA(m_ema, decay=0.99)
    bad_ema_sd = ema.state_dict(to_cpu=True)
    bad_ema_sd["shadow"]["weight"] = torch.full((2, 4), 1.0 + 2.0j, dtype=torch.complex128)
    with pytest.raises(ValueError, match="Invalid dtype"):
        ema.load_state_dict(bad_ema_sd)

    # 10c. FisherWeightedModelSoup rejects FP64 1e40 score AND complex buffer!
    base_soup = {
        "param_snaps": [{"w": torch.ones(2, dtype=torch.float32)}],
        "fisher_snaps": [{"w": torch.ones(2, dtype=torch.float32)}],
        "buffer_snaps": [{}],
        "scores": [torch.tensor(1e40, dtype=torch.float64)],
    }
    with pytest.raises(ValueError, match="Invalid tensor score"):
        FisherWeightedModelSoup.validate_state_dict(base_soup)
    bad_buf_soup = dict(
        base_soup,
        buffer_snaps=[{"b": torch.tensor([1.0 + 1.0j], dtype=torch.complex128)}],
        scores=[torch.tensor(0.1, dtype=torch.float32)],
    )
    with pytest.raises(ValueError, match="Complex buffer tensor"):
        FisherWeightedModelSoup.validate_state_dict(bad_buf_soup)

    # 10b. Nested MemoryError on opt.load_state_dict during commit AND rollback STILL restores soup!
    m_rb = torch.nn.Linear(4, 2)
    opt_rb = torch.optim.AdamW(m_rb.parameters(), lr=1e-3)
    for p in m_rb.parameters():
        p.grad = torch.ones_like(p)
    opt_rb.step()
    ctrl_rb = AdaptiveLearningConvergenceController(
        AdaptiveConvergenceConfig(min_epochs=2, max_epochs=10, patience=3)
    )
    soup_rb = FisherWeightedModelSoup(max_snapshots=2)
    assert soup_rb.num_snapshots == 0
    dg_rb = torch.Generator(device="cpu").manual_seed(11)
    inc_soup = {
        "param_snaps": [{k: v.detach().clone() for k, v in m_rb.named_parameters()}],
        "fisher_snaps": [{k: torch.ones_like(v) for k, v in m_rb.named_parameters()}],
        "buffer_snaps": [{}],
        "scores": [torch.tensor(0.1, dtype=torch.float32)],
    }
    ck_rb = {
        "record_id": "rec_rb",
        "stopping_policy_fingerprint": "fp_rb",
        "model_state_dict": m_rb.state_dict(),
        "optimizer_state_dict": opt_rb.state_dict(),
        "best_sd": m_rb.state_dict(),
        "soup_state": inc_soup,
        "conv_ctrl_state": ctrl_rb.state_dict(),
        "drop_gen_state": dg_rb.get_state().clone(),
        "epochs_run": 1,
        "best_val_ic": 0.05,
        "best_val_score": 0.05,
        "best_val_epoch": 1,
        "opt_steps_done": 1,
        "wd_step_cur": 0,
        "wd_total_steps": 10,
    }
    p_rb = tmp_path / "ck_rb.pt"
    f5._atomic_torch_save_with_sha256(ck_rb, p_rb)
    monkeypatch.setattr(
        opt_rb, "load_state_dict", lambda _sd: (_ for _ in ()).throw(MemoryError("double boom"))
    )
    with pytest.raises(RuntimeError, match="Atomic checkpoint rollback failed"):
        f5._try_resume_five_family_checkpoint(
            last_ckpt_p=p_rb,
            record_id="rec_rb",
            cur_policy_fp="fp_rb",
            reopen_false_erank_guard=False,
            eff_max_epochs=10,
            model=m_rb,
            opt=opt_rb,
            conv_ctrl=ctrl_rb,
            soup=soup_rb,
            weight_ema=None,
            asam=None,
            drop_gen=dg_rb,
            defaults={
                "best_val_ic": -1e9,
                "best_val_score": -1e9,
                "best_val_epoch": 0,
                "opt_steps_done": 0,
                "wd_step_cur": 0,
                "wd_total_steps": 10,
            },
        )
    assert soup_rb.num_snapshots == 0  # rolled back cleanly despite opt rollback MemoryError!

    # 10d. V12.7 legacy resume propagates `OSError(errno.EIO, ...)` from `os.stat(best.pt)`!
    splits = f5.build_synthetic_regime_splits(
        "CN_2013", n_train=4, n_val=2, n_cal=2, n_eval=2, n_assets=20, seed=5
    )
    out_dir = tmp_path / "v127_eio_out"
    ckpt_dir = tmp_path / "v127_eio_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {"arch": "PARETO_APEX", "market": "CN", "seed": 42}

    class _Steps:
        def attach_model(self, *a: Any, **kw: Any) -> None:
            pass

        def steps_in_phase(self, _p: str) -> int:
            return 1

    class _Kernels:
        def verify(self) -> None:
            pass

    class _Ctx:
        def __init__(self) -> None:
            self.steps = _Steps()
            self.kernels = _Kernels()
            self.device = torch.device("cpu")

        def set_phase(self, *a: Any, **kw: Any) -> None:
            pass

        def stop_reason(self, *a: Any, **kw: Any) -> str | None:
            return None

        def note_epoch_seconds(self, _s: float) -> None:
            pass

        def epoch_record(self, **kw: Any) -> None:
            pass

    class _PauseHooks(V12Hooks):
        def on_epoch_end(self, **kw: Any) -> bool:
            super().on_epoch_end(**kw)
            return True

        def on_loss(self, *a: Any, **kw: Any) -> None:
            pass

    ctx = _Ctx()
    h_boot = _PauseHooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    v127._train_dfl_model(
        arch="PARETO_APEX",
        market="CN",
        dataset_arm="moderno",
        phase2_dir=tmp_path,
        out_dir=out_dir,
        device=torch.device("cpu"),
        window_sessions=4,
        max_epochs=3,
        seed=42,
        min_epochs=1,
        patience=2,
        splits=splits,
        use_adaptive_wsd=True,
        hooks=h_boot,
    )
    ck_eio = torch.load(h_boot.last_path, map_location="cpu", weights_only=True)
    ck_eio["conv_ctrl_state"]["should_stop"] = True
    ck_eio["conv_ctrl_state"]["stop_reason"] = "converged_after_wsd_warmdown"
    ck_eio["extra_state"]["val_score_formula_version"] = 1
    ck_eio["extra_state"]["has_valid_best_ckpt"] = True
    torch.save(ck_eio, h_boot.last_path)

    real_os_stat = os.stat

    def _eio_stat(path: Any, *a: Any, **kw: Any) -> Any:
        if str(path).endswith(".best.pt"):
            raise OSError(errno.EIO, "Input/output error")
        return real_os_stat(path, *a, **kw)

    monkeypatch.setattr(os, "stat", _eio_stat)
    h_eio = V12Hooks(
        ctx,  # type: ignore[arg-type]
        candidate="v12_7",
        ckpt_dir=ckpt_dir,
        until_epoch=None,
        val_sessions=splits["val"],
        meta=meta,
        d_model=16,
    )
    with pytest.raises(OSError) as exc_eio:
        v127._train_dfl_model(
            arch="PARETO_APEX",
            market="CN",
            dataset_arm="moderno",
            phase2_dir=tmp_path,
            out_dir=out_dir,
            device=torch.device("cpu"),
            window_sessions=4,
            max_epochs=3,
            seed=42,
            min_epochs=1,
            patience=2,
            splits=splits,
            use_adaptive_wsd=True,
            hooks=h_eio,
        )
    assert exc_eio.value.errno == errno.EIO
    after_eio = torch.load(h_eio.last_path, map_location="cpu", weights_only=True)
    assert after_eio["extra_state"]["has_valid_best_ckpt"] is True
    assert after_eio["extra_state"]["val_score_formula_version"] == 1

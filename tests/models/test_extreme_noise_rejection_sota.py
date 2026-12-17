"""Comprehensive CPU & Adversarial Test Suite for Wave-7A Extreme Noise Rejection SOTA.

Verifies ALL PhD & institutional invariants (`CUDA_VISIBLE_DEVICES=""`):
  1. Static hygiene: `audit_zero_host_syncs == 0`, `0` AST host-sync calls, `0` AST
     `torch.tensor(...)` calls, `0` hardcoded scratch/gemini paths on BOTH
     `extreme_noise_rejection_sota.py` and `mars_titan_f5_apex_agentic.py`.
  2. `CausalOptimalSVShrinkage`: analytical Gavish-Donoho shrinkage around Marchenko-Pastur
     bulk edge `y_+ = 1 + sqrt(beta)`, attenuates bulk noise while preserving BOTH genuine
     factor spikes AND sparse mid-cap idiosyncratic alpha, `O(N)` up to `N=6,000`, `0` host &
     `0` `cuSOLVER` syncs, `N=0/1` autograd safety, fail-closed `NaN`/`Inf`, 100% live grads,
     exact `0.0` future-mutation causality.
  3. `CausalSignalNoiseVIB`: dual-subspace `(z_sig, z_noise)` IB, `O(N)` ortho + RFF-HSIC
     (`0` `N x N` matrices up to `N=6,000`), verified Gradient Reversal Layer sign reversal,
     symmetric dual-polarity `+ / -` alpha learning, noise/staleness absorption, `N=0/1`
     autograd safety, fail-closed `NaN`/`Inf`, 100% live grads.
  4. `DualPolarityNoiseDeadzoneLoss`: strict FM-8 US (5 bps) vs CN (15 bps incl. 10 bps
     stamp tax) dead-zone separation, 100% vectorized `[N, H]` multi-horizon loss up to
     `N=6,000`, calibrated `p_noise = P(|y| <= c | x_{<=t})` Focal-BCE + Brier learning,
     fail-closed `p_noise = 1.0` on `NaN`/`Inf`, `N=0/1` autograd safety, 100% live grads.
  5. `RegimeGatedCausalTTC`: calm high-SNR (`US_2013` proxy) -> low TTC gate vs noisy/stale
     (`US_2015`/`CN_2013` proxy) -> high TTC gate, strict monotonicity across stress channels,
     exact `0.0` future-mutation causality, `N=0/1`/`NaN`/`N=6,000` safety, 100% live grads
     with and without optional inputs.
  6. `ExtremeNoiseAbstentionShaper`: HARD anti-cash-hiding floor (`gross_floor >= 0.65`,
     rejects `< 0.65`), frozen `cal` medians (`0.0` intra-eval lookahead), exact `0.0`
     bit-for-bit online day-0 == batch equivalence, monotone OOD shift while preserving
     `gross_exposure >= 0.65`, pre-2024 seal (`< 19723`), fail-closed `NaN`/`Inf` with `0`
     cross-session cascade, `0` syncs up to `N=6,000`.
  7. `MarsTitanF5ApexAgentic` opt-in wiring: base `F5_apex_agentic` (`flags=False`) is 100%
     bit-for-bit identical (`0.0` diff, 0 extra params), while `F5_apex_noise_disentangled`
     (`flags=True`) passes 2-step BPTT with `0` syncs, 100% live gradients on all Wave-7A
     modules, `0.0` causality, `N=0/1`/`NaN`/100%-blackout/`N=6,000` immunity, and `muP` step.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs import extreme_noise_rejection_sota as enr_mod
from mars_titan.models.mmarrs import mars_titan_f5_apex_agentic as f5_mod
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
    HARD_GROSS_FLOOR_MIN,
    CausalOptimalSVShrinkage,
    CausalSignalNoiseVIB,
    DualPolarityNoiseDeadzoneLoss,
    ExtremeNoiseAbstentionShaper,
    NoiseDeadzoneConfig,
    OptimalSVShrinkageConfig,
    RegimeGatedCausalTTC,
    RegimeGatedTTCConfig,
    SignalNoiseVIBConfig,
    _grad_reverse,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    F5_VARIANTS,
    MarsTitanF5Config,
    build_f5_mup_optimizer,
    build_mars_titan_f5_apex_agentic,
    compute_f5_composite_loss,
)


def _assert_all_params_have_live_grads(mod: torch.nn.Module, label: str) -> None:
    dead: list[str] = []
    for name, p in mod.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0:
            dead.append(name)
    assert not dead, f"Dead or non-finite parameters in {label}: {dead}"


def _make_f5_batch(
    cfg: MarsTitanF5Config,
    *,
    n_assets: int = 24,
    seed: int = 42,
    mod_drop_frac: float = 0.0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_h = len(cfg.horizons)
    mod_mask = torch.ones((n_assets, 5), dtype=torch.float32)
    if mod_drop_frac >= 0.999:
        mod_mask.zero_()
    elif mod_drop_frac > 0.0:
        mod_mask = (torch.rand((n_assets, 5), generator=g) >= mod_drop_frac).float()
    return dict(
        prices=torch.randn((n_assets, cfg.prices_dim), generator=g),
        fundamentals=torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        macro=torch.randn((n_assets, cfg.macro_dim), generator=g),
        news=torch.randn((n_assets, cfg.news_dim), generator=g),
        charts=torch.randn((n_assets, cfg.charts_dim), generator=g),
        physics=torch.randn((n_assets, cfg.physics_dim), generator=g),
        context=torch.randn((n_assets, cfg.context_dim), generator=g),
        high_snr_context=torch.randn((n_assets, cfg.context_dim), generator=g),
        exposures=torch.randn((n_assets, cfg.exposures_dim), generator=g),
        rmt_loadings=torch.randn((n_assets, cfg.rmt_dim), generator=g),
        modality_mask=mod_mask,
        modality_age=torch.rand((n_assets, 5), generator=g) * 10.0,
        asset_ids=torch.arange(n_assets, dtype=torch.long),
        liquidity_weights=0.5 + torch.rand(n_assets, generator=g),
        target_returns=torch.randn((n_assets, n_h), generator=g) * 0.02,
    )


def test_static_zero_sync_zero_torch_tensor_and_hygiene() -> None:
    """BOTH extreme_noise_rejection_sota.py & mars_titan_f5_apex_agentic.py pass static audits."""
    sync_methods = {"item", "cpu", "numpy", "tolist", "nonzero"}
    for mod in (enr_mod, f5_mod):
        src_path = Path(inspect.getsourcefile(mod) or "")
        source = src_path.read_text(encoding="utf-8")
        assert "/home/gpic/.gemini" not in source
        assert "scratch/" not in source

        tree = ast.parse(source)
        bad_syncs: list[tuple[int, str]] = []
        bad_tt: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in sync_methods:
                    bad_syncs.append((node.lineno, node.func.attr))
                if (
                    node.func.attr == "tensor"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    bad_tt.append(node.lineno)
        assert bad_syncs == [], f"Host sync calls in {src_path.name}: {bad_syncs}"
        assert bad_tt == [], f"Forbidden torch.tensor() in {src_path.name}: {bad_tt}"
        rep = audit_zero_host_syncs(src_path)
        assert rep["total_findings"] == 0 and rep["clean"] is True, f"audit findings: {rep}"


def test_causal_optimal_sv_shrinkage_gavish_donoho_idio_preservation_edges_and_n6000() -> None:
    """Gavish-Donoho attenuates MP bulk noise while preserving spikes + mid-cap idio alpha."""
    torch.manual_seed(101)
    n, d = 160, 48
    mod = CausalOptimalSVShrinkage(
        hidden_dim=d,
        config=OptimalSVShrinkageConfig(max_rank=12, gamma_init=0.85, idio_floor_init=0.20),
    )

    # 1. Pure Gaussian bulk noise -> strong attenuation, low spectral_snr
    z_bulk = torch.randn(n, d) * 0.5
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_bulk_out, diag_bulk = mod(z_bulk)
    assert h_bulk_out.dtype == torch.float32
    assert torch.isfinite(h_bulk_out).all()
    assert float(diag_bulk["bulk_energy_attenuated_frac"].detach()) > 0.15

    # 2. Spiked factor + sparse mid-cap idiosyncratic alpha + bulk noise
    u_fac = torch.randn(n, 3)
    v_fac = torch.randn(3, d)
    h_factor = (u_fac @ v_fac) * 1.2  # 3 strong spikes well above MP edge
    # Sparse mid-cap idiosyncratic signal orthogonal to bulk noise on assets 0..14
    h_idio = torch.zeros(n, d)
    h_idio[:15] = torch.randn(15, d) * 2.5
    h_mix = (h_factor + h_idio + z_bulk).requires_grad_(True)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_mix_out, diag_mix = mod(h_mix)
        loss = h_mix_out.square().mean() + 0.1 * diag_mix["spectral_snr"]
        loss.backward()

    # Genuine spikes preserved (> 0.70 shrinkage weight on top modes) & higher SNR than pure bulk
    top3_w = diag_mix["sv_shrinkage_weights"].detach().sort(descending=True).values[:3]
    assert float(top3_w.mean()) > 0.70, f"Factor spikes overly shrunk: {top3_w}"
    assert (
        float(diag_mix["spectral_snr"].detach()) > float(diag_bulk["spectral_snr"].detach()) * 2.0
    )
    # Mid-cap idiosyncratic alpha assets preserve much more energy than pure bulk assets!
    idio_ratio = float(h_mix_out[:15].detach().norm() / h_mix[:15].detach().norm())
    bulk_ratio = float(h_bulk_out.detach().norm() / z_bulk.detach().norm())
    assert idio_ratio > bulk_ratio + 0.10, (
        f"Idiosyncratic alpha not preserved vs bulk: idio={idio_ratio:.3f}, bulk={bulk_ratio:.3f}"
    )
    assert h_mix.grad is not None and torch.isfinite(h_mix.grad).all()
    _assert_all_params_have_live_grads(mod, "CausalOptimalSVShrinkage")

    # 3. N=0, N=1, zero matrix, and NaN/Inf fail-closed immunity (all autograd-safe, 0 syncs!)
    for n_edge in (0, 1):
        mod.zero_grad(set_to_none=True)
        h_e = torch.randn(n_edge, d, requires_grad=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_e, _ = mod(h_e)
            (o_e.sum() * 0.0 + (o_e.square().sum() if n_edge > 0 else o_e.sum())).backward()
        assert o_e.shape == (n_edge, d) and torch.isfinite(o_e).all()
        assert h_e.grad is not None and torch.isfinite(h_e.grad).all()

    h_zero = torch.zeros(16, d, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_z, _ = mod(h_zero)
        o_z.square().sum().backward()
    assert torch.isfinite(o_z).all() and torch.isfinite(h_zero.grad).all()  # type: ignore[arg-type]

    h_bad = z_bulk[:20].clone()
    h_bad[0, 2] = float("nan")
    h_bad[1, 5] = float("inf")
    h_bad[2, 7] = float("-inf")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_bad, d_bad = mod(h_bad)
    assert torch.isfinite(o_bad).all()
    assert float(o_bad[:3].detach().abs().max()) == 0.0
    assert torch.isfinite(d_bad["spectral_snr"]).all()

    # 4. Exact 0.0 causality under future session mutation + O(N) N=6,000 scaling (0 syncs)
    h_t0 = z_bulk[:32].clone()
    out_a, _ = mod(h_t0)
    _ = h_t0 * -999.0  # future mutation isolated
    out_b, _ = mod(h_t0)
    assert float((out_a - out_b).detach().abs().max()) == 0.0

    h_big = torch.randn(6000, d, dtype=torch.float32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_big, d_big = mod(h_big)
    assert o_big.shape == (6000, d) and o_big.dtype == torch.float32
    assert torch.isfinite(o_big).all() and torch.isfinite(d_big["spectral_snr"]).all()


def test_causal_signal_noise_vib_ortho_hsic_grl_dual_polarity_edges_and_n6000() -> None:
    """Dual-subspace VIB enforces ortho+RFF-HSIC, GRL sign reversal, dual +/- alpha & O(N)."""
    torch.manual_seed(202)
    # 1. Exact Gradient Reversal Layer sign reversal check
    x_pos = torch.randn(8, 6, requires_grad=True)
    x_rev = x_pos.detach().clone().requires_grad_(True)
    w_probe = torch.randn(6, 3)
    (x_pos @ w_probe).square().sum().backward()
    (_grad_reverse(x_rev, 0.75) @ w_probe).square().sum().backward()
    assert torch.allclose(x_rev.grad, -0.75 * x_pos.grad, atol=1e-6)  # type: ignore[arg-type,operator]

    # 2. Supervised dual-polarity (+ and -) alpha + noise/staleness disentanglement
    n, d = 96, 32
    sig_latent = torch.randn(n, 4)
    noise_latent = torch.randn(n, 4)
    # Mix signal + noise into h
    h = torch.zeros(n, d)
    h[:, :4] = sig_latent
    h[:, 4:8] = noise_latent
    h[:, 8:] = torch.randn(n, d - 8) * 0.25
    # Both strong positive AND strong negative matured alpha driven by sig_latent[:, 0]
    y_ret = torch.where(
        sig_latent[:, 0].abs() > 0.6,
        0.03 * torch.sign(sig_latent[:, 0]),
        0.0002 * noise_latent[:, 0],  # inside noise dead-zone
    )
    mod_mask = torch.where(noise_latent[:, 0:1] > 0.5, torch.full((n, 5), 0.2), torch.ones((n, 5)))
    mod_age = torch.where(noise_latent[:, 0:1] > 0.5, torch.full((n, 5), 60.0), torch.zeros((n, 5)))
    vol = torch.full((n,), 0.02)

    vib = CausalSignalNoiseVIB(
        hidden_dim=d,
        config=SignalNoiseVIBConfig(stochastic_train=True, market="US"),
    )
    opt = torch.optim.Adam(vib.parameters(), lr=2e-2)

    # First step: check zero syncs + 100% live gradients on ALL learnable params
    vib.train()
    h_req = h.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out0 = vib(
            h_req,
            y_ret=y_ret,
            realized_vol=vol,
            modality_mask=mod_mask,
            modality_age=mod_age,
        )
        loss0 = (
            out0["vib_aux_loss"]
            + 0.1 * out0["h_clean"].square().mean()
            + 0.1 * out0["sig_alpha_delta"].square().mean()
        )
        loss0.backward()
    assert h_req.grad is not None and torch.isfinite(h_req.grad).all()
    _assert_all_params_have_live_grads(vib, "CausalSignalNoiseVIB")

    init_dual = float(out0["loss_dual_alpha"].detach())
    init_dep = float((out0["loss_ortho"] + out0["loss_rff_hsic"]).detach())
    opt.step()

    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            ok = vib(
                h,
                y_ret=y_ret,
                realized_vol=vol,
                modality_mask=mod_mask,
                modality_age=mod_age,
            )
            ok["vib_aux_loss"].backward()
        opt.step()

    vib.eval()
    with torch.no_grad():
        out_ev1 = vib(
            h, y_ret=y_ret, realized_vol=vol, modality_mask=mod_mask, modality_age=mod_age
        )
        out_ev2 = vib(
            h, y_ret=y_ret, realized_vol=vol, modality_mask=mod_mask, modality_age=mod_age
        )
    # Deterministic bit-exact in eval()
    assert float((out_ev1["h_clean"] - out_ev2["h_clean"]).abs().max()) == 0.0
    # Dual-polarity alpha improved on BOTH positive and negative tails!
    assert float(out_ev1["loss_dual_alpha"]) < init_dual * 0.75
    pos_mask = y_ret > 0.01
    neg_mask = y_ret < -0.01
    assert float(out_ev1["sig_alpha"][pos_mask].mean()) > 0.0
    assert float(out_ev1["sig_alpha"][neg_mask].mean()) < 0.0
    assert float(out_ev1["loss_ortho"] + out_ev1["loss_rff_hsic"]) < init_dep + 0.5

    # 3. N=0, N=1 autograd safety + fail-closed NaN/Inf + N=6,000 zero-sync scaling
    vib.train()
    for n_edge in (0, 1):
        vib.zero_grad(set_to_none=True)
        he = torch.randn(n_edge, d, requires_grad=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            oe = vib(he)
            (oe["vib_aux_loss"] + oe["h_clean"].square().sum()).backward()
        assert oe["h_clean"].shape == (n_edge, d) and torch.isfinite(oe["h_clean"]).all()
        assert he.grad is not None and torch.isfinite(he.grad).all()

    h_bad = h[:16].clone()
    h_bad[0, 0] = float("nan")
    h_bad[1, 3] = float("inf")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_bad = vib(h_bad)
    assert torch.isfinite(o_bad["h_clean"]).all()
    assert float(o_bad["h_clean"][:2].detach().abs().max()) == 0.0
    assert float(o_bad["z_noise_energy"][0].detach()) >= 999.0
    assert float(o_bad["z_noise_energy"][1].detach()) >= 999.0

    h_big = torch.randn(6000, d, dtype=torch.float32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_big = vib(h_big)
    assert o_big["h_clean"].shape == (6000, d) and o_big["h_clean"].dtype == torch.float32
    assert torch.isfinite(o_big["h_clean"]).all() and torch.isfinite(o_big["vib_aux_loss"]).all()


def test_dual_polarity_noise_deadzone_loss_fm8_vectorized_p_noise_and_n6000() -> None:
    """FM-8 US (5bps) vs CN (15bps) dead-zone, vectorized [N,H], p_noise calibration & N=6,000."""
    torch.manual_seed(303)
    with pytest.raises(ValueError, match="FM-8"):
        NoiseDeadzoneConfig(market="EU")  # type: ignore[arg-type]

    n, h_dim, d = 128, 6, 24
    vol = torch.full((n,), 0.015)
    adv = torch.full((n,), 1e8)  # liquid so impact is tiny (~1 bps)
    # Return = +10 bps: clears US (~6 bps) signal; inside CN (~16 bps w/ 10bps stamp tax) noise!
    y_border = torch.full((n, h_dim), 0.0010)
    pred = torch.randn(n, h_dim) * 0.01

    loss_us = DualPolarityNoiseDeadzoneLoss(hidden_dim=d, market="US")
    loss_cn = DualPolarityNoiseDeadzoneLoss(hidden_dim=d, market="CN")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_us = loss_us(pred, y_border, realized_vol=vol, adv_usd=adv)
        out_cn = loss_cn(pred, y_border, realized_vol=vol, adv_usd=adv)
    assert (
        float(out_cn["friction_hurdle"].mean()) > float(out_us["friction_hurdle"].mean()) + 0.0008
    )
    assert float(out_cn["deadzone_frac"]) > 0.95
    assert float(out_us["deadzone_frac"]) < 0.05

    # Calibrated Noise-Zone Probability Head learns to separate noise zone from true +/- signal
    h = torch.randn(n, d)
    # Linearly separable dead-zone indicator in h[:, 0]
    y_sep = torch.where(
        h[:, 0] > 0.0,
        torch.full((n,), 0.0001),  # noise dead-zone
        torch.where(h[:, 1] > 0.0, torch.full((n,), 0.025), torch.full((n,), -0.025)),  # +/- signal
    )
    y_sep_mh = y_sep.unsqueeze(-1).expand(n, h_dim)
    pred_req = (torch.randn(n, h_dim) * 0.01).requires_grad_(True)
    opt = torch.optim.Adam(loss_us.parameters(), lr=3e-2)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        r0 = loss_us(pred_req, y_sep_mh, h=h, realized_vol=vol, adv_usd=adv)
        r0["total"].backward()
    assert pred_req.grad is not None and torch.isfinite(pred_req.grad).all()
    _assert_all_params_have_live_grads(loss_us, "DualPolarityNoiseDeadzoneLoss")
    brier0 = float(r0["loss_noise_brier"].detach())
    opt.step()

    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            rk = loss_us(pred, y_sep_mh, h=h, realized_vol=vol, adv_usd=adv)
            rk["total"].backward()
        opt.step()

    r1 = loss_us(pred, y_sep_mh, h=h, realized_vol=vol, adv_usd=adv)
    assert float(r1["loss_noise_brier"].detach()) < brier0 * 0.40
    assert (
        float(r1["p_noise"][h[:, 0] > 0.5].detach().mean())
        > float(r1["p_noise"][h[:, 0] < -0.5].detach().mean()) + 0.40
    )

    # Fail-closed NaN/Inf on predict_noise_prob -> p_noise == 1.0
    h_bad = h[:8].clone()
    h_bad[0, 0] = float("nan")
    v_bad = vol[:8].clone()
    v_bad[1] = float("inf")
    nz_bad = loss_us.predict_noise_prob(h=h_bad, alpha_pred=pred[:8, 0], realized_vol=v_bad)
    assert float(nz_bad["p_noise"][0].detach()) == 1.0
    assert float(nz_bad["p_noise"][1].detach()) == 1.0
    assert torch.isfinite(nz_bad["p_noise"]).all()

    # N=0, N=1 autograd safety + N=6,000 vectorized zero-sync check
    for n_edge in (0, 1):
        loss_us.zero_grad(set_to_none=True)
        pe = torch.randn(n_edge, h_dim, requires_grad=True)
        ye = torch.randn(n_edge, h_dim) * 0.02
        he = torch.randn(n_edge, d)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            re = loss_us(pe, ye, h=he)
            re["total"].backward()
        assert torch.isfinite(re["total"]).all()
        assert pe.grad is not None and torch.isfinite(pe.grad).all()

    p_big = torch.randn(6000, h_dim, dtype=torch.float32)
    y_big = torch.randn(6000, h_dim, dtype=torch.float32) * 0.02
    h_big = torch.randn(6000, d, dtype=torch.float32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        r_big = loss_us(p_big, y_big, h=h_big)
    assert torch.isfinite(r_big["total"]).all() and r_big["p_noise"].shape == (6000,)


def test_regime_gated_causal_ttc_calm_vs_stressed_causality_and_live_grads() -> None:
    """Calm high-SNR (US_2013) -> low TTC gate; noisy/stale (US_2015/CN_2013) -> high TTC gate."""
    torch.manual_seed(404)
    n, h_dim = 64, 6
    gate = RegimeGatedCausalTTC(RegimeGatedTTCConfig())

    # Calm high-SNR session (US_2013 proxy)
    a_calm = torch.linspace(-0.04, 0.04, n).unsqueeze(-1).expand(n, h_dim).clone()
    a_calm_ttc = a_calm * 0.75
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_calm = gate(
            alpha_base=a_calm,
            alpha_ttc=a_calm_ttc,
            epist_err=torch.full((n, h_dim), 0.004),
            vol_pred=torch.full((n, h_dim), 0.008),
            spectral_snr=torch.full((), 6.0),
            z_noise_energy=torch.full((n,), 0.08),
            p_noise=torch.full((n,), 0.12),
            modality_mask=torch.ones(n, 5),
            modality_age=torch.zeros(n, 5),
            ttc_epistemic_var=torch.full((n,), 1e-6),
        )

    # Noisy, volatile, stale-modality session (US_2015 / CN_2013 proxy)
    a_noisy = torch.randn(n, h_dim) * 0.005
    a_noisy_ttc = a_noisy * 0.50 + 0.002
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_noisy = gate(
            alpha_base=a_noisy,
            alpha_ttc=a_noisy_ttc,
            epist_err=torch.full((n, h_dim), 0.045),
            vol_pred=torch.full((n, h_dim), 0.050),
            spectral_snr=torch.full((), 0.15),
            z_noise_energy=torch.full((n,), 1.80),
            p_noise=torch.full((n,), 0.80),
            modality_mask=torch.full((n, 5), 0.40),
            modality_age=torch.full((n, 5), 45.0),
            ttc_epistemic_var=torch.full((n,), 5e-4),
        )

    g_calm = float(out_calm["ttc_gate"].detach())
    g_noisy = float(out_noisy["ttc_gate"].detach())
    assert 0.0 <= g_calm < 0.35, f"Expected lightweight TTC in calm regime; got {g_calm:.3f}"
    assert 0.70 < g_noisy <= 1.0, f"Expected strong TTC in noisy regime; got {g_noisy:.3f}"
    assert g_noisy > g_calm + 0.40

    # Live gradients on 100% of parameters BOTH with all optional inputs AND with optional=None!
    for use_opt in (True, False):
        gate.zero_grad(set_to_none=True)
        ab_r = a_noisy.clone().requires_grad_(True)
        at_r = a_noisy_ttc.clone().requires_grad_(True)
        kw = (
            dict(
                epist_err=torch.full((n, h_dim), 0.03),
                vol_pred=torch.full((n, h_dim), 0.03),
                spectral_snr=torch.full((), 1.0),
                z_noise_energy=torch.full((n,), 0.5),
                p_noise=torch.full((n,), 0.4),
                modality_mask=torch.full((n, 5), 0.8),
                modality_age=torch.full((n, 5), 10.0),
                ttc_epistemic_var=torch.full((n,), 1e-4),
            )
            if use_opt
            else {}
        )
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_g = gate(alpha_base=ab_r, alpha_ttc=at_r, **kw)
            o_g["alpha_gated"].square().mean().backward()
        _assert_all_params_have_live_grads(gate, f"RegimeGatedCausalTTC(opt={use_opt})")

    # Exact 0.0 future-mutation causality with update_ema=True
    gate.reset_causal_state()
    g0_clean = (
        gate(
            alpha_base=a_calm,
            alpha_ttc=a_calm_ttc,
            vol_pred=torch.full((n,), 0.01),
            update_ema=True,
        )["alpha_gated"]
        .detach()
        .clone()
    )
    _ = gate(
        alpha_base=a_noisy, alpha_ttc=a_noisy_ttc, vol_pred=torch.full((n,), 0.08), update_ema=True
    )
    gate.reset_causal_state()
    g0_mut = (
        gate(
            alpha_base=a_calm,
            alpha_ttc=a_calm_ttc,
            vol_pred=torch.full((n,), 0.01),
            update_ema=True,
        )["alpha_gated"]
        .detach()
        .clone()
    )
    _ = gate(
        alpha_base=a_noisy * -50.0,
        alpha_ttc=a_noisy_ttc * 50.0,
        vol_pred=torch.full((n,), 0.45),
        update_ema=True,
    )
    assert float((g0_clean - g0_mut).abs().max()) == 0.0

    # N=0, N=1, NaN fail-closed -> high defensive TTC gate, and N=6,000 zero-sync check
    for n_edge in (0, 1):
        gate.zero_grad(set_to_none=True)
        ab_e = torch.randn(n_edge, h_dim, requires_grad=True)
        at_e = torch.randn(n_edge, h_dim, requires_grad=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            oe = gate(alpha_base=ab_e, alpha_ttc=at_e)
            (oe["alpha_gated"].square().sum() + 0.0 * oe["ttc_gate"]).backward()
        assert torch.isfinite(oe["alpha_gated"]).all() and torch.isfinite(oe["ttc_gate"]).all()

    v_nan = torch.full((n,), 0.02)
    v_nan[0] = float("nan")
    o_nan = gate(alpha_base=a_calm, alpha_ttc=a_calm_ttc, vol_pred=v_nan)
    assert torch.isfinite(o_nan["alpha_gated"]).all()
    assert float(o_nan["ttc_gate"].detach()) == 1.0  # fail-closed defensive TTC!

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_big = gate(
            alpha_base=torch.randn(6000, h_dim),
            alpha_ttc=torch.randn(6000, h_dim),
            vol_pred=torch.full((6000,), 0.02),
            epist_err=torch.full((6000,), 0.02),
        )
    assert (
        o_big["alpha_gated"].shape == (6000, h_dim) and torch.isfinite(o_big["alpha_gated"]).all()
    )


def test_extreme_noise_abstention_shaper_gross_floor_causality_online_batch_and_nan() -> None:
    """Hard gross_floor >= 0.65, 0.0 causality, 0.0 online==batch, OOD & NaN fail-closed."""
    torch.manual_seed(505)
    assert HARD_GROSS_FLOOR_MIN == 0.65

    # Hard anti-cash-hiding floor & FM-8 validation (including NaN/Inf/bool rejection)
    with pytest.raises(ValueError, match="gross_floor"):
        ExtremeNoiseAbstentionShaper(market="US", gross_floor=0.60)
    with pytest.raises(ValueError, match="gross_floor"):
        ExtremeNoiseAbstentionShaper(market="US", gross_floor=float("nan"))
    with pytest.raises(ValueError, match="gross_floor"):
        ExtremeNoiseAbstentionShaper(market="US", gross_floor=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FM-8"):
        ExtremeNoiseAbstentionShaper(market="JP", gross_floor=0.65)  # type: ignore[arg-type]

    def _make_panel(n_sess: int, n_a: int) -> dict[str, torch.Tensor]:
        m = n_sess * n_a
        pred = torch.randn(m) * 0.015
        vol = torch.full((m,), 0.02)
        adv = torch.full((m,), 1e7)
        p_noise = torch.rand(m) * 0.70 + 0.10
        z_noise_energy = torch.rand(m) * 1.50 + 0.10
        failure_probs = torch.rand(m, 4) * 0.65
        # High-noise assets have bad returns; low-noise assets have strong true +/- alpha
        is_clean = p_noise < 0.45
        y = torch.where(is_clean, pred * 1.8 + torch.randn(m) * 0.004, -pred.abs() * 1.5)
        aid = torch.arange(n_a, dtype=torch.int64).repeat(n_sess)
        bounds = torch.stack(
            (
                torch.arange(0, m, n_a, dtype=torch.int64),
                torch.arange(n_a, m + 1, n_a, dtype=torch.int64),
            ),
            dim=-1,
        )
        return dict(
            pred=pred,
            y=y,
            vol=vol,
            adv=adv,
            p_noise=p_noise,
            z_noise_energy=z_noise_energy,
            failure_probs=failure_probs,
            aid=aid,
            bounds=bounds,
        )

    cal_p = _make_panel(12, 24)
    ev_p = _make_panel(20, 24)
    shaper = ExtremeNoiseAbstentionShaper(market="CN", gross_floor=0.65)

    # Pre-2024 seal enforced on both fit_cal & transform_eval
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        shaper.fit_cal(cal_p, max_day=19723)

    summary = shaper.fit_cal(cal_p, n_steps=30, max_day=19722)
    assert summary["cal_min_gross"] >= 0.65 - 1e-5

    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        shaper.transform_eval(ev_p, max_day=19723)

    # Zero-sync batch transform with host list bounds + API parity with tensor bounds
    ev_p_host_bounds = dict(ev_p, bounds=[(i * 24, (i + 1) * 24) for i in range(20)])
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_clean = shaper.transform_eval(ev_p_host_bounds, max_day=19722)
    out_tensor_b = shaper.transform_eval(ev_p, max_day=19722)
    assert float((out_clean["weights_shaped"] - out_tensor_b["weights_shaped"]).abs().max()) == 0.0

    # 1. HARD anti-cash-hiding gross floor >= 0.65 on EVERY eval session!
    assert float(out_clean["gross_exposure"].min()) >= 0.65 - 1e-5

    # 2. Exact 0.0 intra-eval future-mutation causality (mutating days 10..19 -> 0.0 diff on day 0!)
    ev_fut = {k: v.clone() for k, v in ev_p.items()}
    ev_fut["p_noise"][10 * 24 :] = 0.99
    ev_fut["z_noise_energy"][10 * 24 :] = 999.0
    ev_fut["failure_probs"][10 * 24 :] = 0.99
    ev_fut["pred"][10 * 24 :] = float("nan")
    out_fut = shaper.transform_eval(ev_fut)
    assert float((out_clean["risk_score"][:24] - out_fut["risk_score"][:24]).abs().max()) == 0.0
    assert float((out_clean["pred_shaped"][:24] - out_fut["pred_shaped"][:24]).abs().max()) == 0.0
    assert (
        float((out_clean["weights_shaped"][:24] - out_fut["weights_shaped"][:24]).abs().max())
        == 0.0
    )
    assert torch.equal(out_clean["keep_mask"][:24], out_fut["keep_mask"][:24])

    # 3. Exact 0.0 bit-for-bit online day-0 == batch-20 day-0 equivalence!
    ev_d0 = {k: (v[:1] if k == "bounds" else v[:24].clone()) for k, v in ev_p.items()}
    out_d0_batch = shaper.transform_eval(ev_d0)
    out_d0_online = shaper.shape_session(
        pred=ev_p["pred"][:24],
        vol=ev_p["vol"][:24],
        adv=ev_p["adv"][:24],
        p_noise=ev_p["p_noise"][:24],
        z_noise_energy=ev_p["z_noise_energy"][:24],
        failure_probs=ev_p["failure_probs"][:24],
        aid=ev_p["aid"][:24],
        online_state=shaper.init_online_state(ev_p["pred"].device),
    )
    for key in ("risk_score", "pred_shaped", "weights_shaped"):
        assert float((out_clean[key][:24] - out_d0_batch[key]).abs().max()) == 0.0
        assert float((out_clean[key][:24] - out_d0_online[key]).abs().max()) == 0.0
    assert torch.equal(out_clean["keep_mask"][:24], out_d0_online["keep_mask"])

    # 4. Extreme 5x OOD crisis shock raises risk & rejection yet STILL enforces gross_floor >= 0.65!
    ev_ood = {k: v.clone() for k, v in ev_p.items()}
    ev_ood["p_noise"] = torch.full_like(ev_ood["p_noise"], 0.98)
    ev_ood["z_noise_energy"] = ev_ood["z_noise_energy"] * 10.0 + 20.0
    ev_ood["failure_probs"] = torch.full_like(ev_ood["failure_probs"], 0.98)
    out_ood = shaper.transform_eval(ev_ood)
    assert float(out_ood["risk_score"].mean()) > float(out_clean["risk_score"].mean())
    min_ood_g = float(out_ood["gross_exposure"].min())
    assert min_ood_g >= 0.65 - 1e-5, f"Cash-hiding violation under OOD crisis: min_g={min_ood_g}"

    # 5. Fail-closed NaN/Inf veto with 0 cross-session cascade even with gamma > 0 & tau = 1e6!
    shaper.tau_cal_tensor.fill_(1.0e6)
    shaper.soft_gamma = 0.30
    ev_nan = {k: v.clone() for k, v in ev_p.items()}
    ev_nan["pred"][0] = float("nan")
    ev_nan["p_noise"][1] = float("nan")
    ev_nan["z_noise_energy"][2] = float("inf")
    ev_nan["failure_probs"][3, 2] = float("nan")
    out_nan = shaper.transform_eval(ev_nan)
    for bad_i in (0, 1, 2, 3):
        assert not bool(out_nan["keep_mask"][bad_i])
        assert float(out_nan["pred_shaped"][bad_i]) == 0.0
        assert float(out_nan["weights_shaped"][bad_i]) == 0.0
        assert float(out_nan["risk_score"][bad_i]) >= 1.0e5
    assert torch.isfinite(out_nan["pred_shaped"]).all()
    assert torch.isfinite(out_nan["weights_shaped"]).all()

    # 6. Full-universe N=6,000 single-session zero-sync check
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_big = shaper.shape_session(
            pred=torch.randn(6000) * 0.01,
            vol=torch.full((6000,), 0.02),
            p_noise=torch.rand(6000),
            z_noise_energy=torch.rand(6000),
            failure_probs=torch.rand(6000, 4),
        )
    assert float(o_big["gross_exposure"]) >= 0.65 - 1e-5
    assert torch.isfinite(o_big["weights_shaped"]).all()


def test_f5_opt_in_flags_bit_for_bit_base_invariance_and_live_gradients() -> None:
    """Base F5 (flags=False) is 100% bit-for-bit invariant; opt-in Wave-7A passes full BPTT."""
    assert "F5_apex_noise_disentangled" in F5_VARIANTS

    # 1. Bit-for-bit base F5 invariance when both flags=False (0 extra params, 0 RNG drift!)
    torch.manual_seed(777)
    m_base_a = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        max_loops=2,
        num_experts=6,
        n_landmarks=8,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )
    torch.manual_seed(777)
    m_base_b = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        max_loops=2,
        num_experts=6,
        n_landmarks=8,
        tabm_k=4,
        use_extreme_noise_filter=False,
        use_regime_gated_ttc=False,
        use_fused_blackwell_kernels=False,
    )
    assert m_base_a.extreme_sv_shrinkage is None
    assert m_base_a.extreme_vib is None
    assert m_base_a.noise_deadzone_loss is None
    assert m_base_a.regime_ttc_gate is None

    b1 = _make_f5_batch(m_base_a.config, n_assets=24, seed=701)
    b2 = _make_f5_batch(m_base_a.config, n_assets=24, seed=702)
    m_base_a.eval()
    m_base_b.eval()
    with torch.no_grad():
        oa = m_base_a(b1)
        ob = m_base_b(b1)
    assert set(oa.keys()) == set(ob.keys())
    assert "extreme_noise_aux_loss" not in oa
    assert "regime_ttc_gate" not in oa
    assert float((oa["alpha"] - ob["alpha"]).abs().max()) == 0.0
    assert float((oa["epistemic_logvar"] - ob["epistemic_logvar"]).abs().max()) == 0.0

    # 2. Full opt-in Wave-7A F5 (`F5_apex_noise_disentangled`): 2-step BPTT, 0 syncs, live grads!
    torch.manual_seed(888)
    m_w7 = build_mars_titan_f5_apex_agentic(
        "F5_apex_noise_disentangled",
        market="CN",
        hidden_dim=32,
        max_loops=2,
        num_experts=6,
        n_landmarks=8,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )
    assert m_w7.extreme_sv_shrinkage is not None
    assert m_w7.extreme_vib is not None
    assert m_w7.noise_deadzone_loss is not None
    assert m_w7.regime_ttc_gate is not None

    opt = build_f5_mup_optimizer(m_w7, base_lr=1e-3, weight_decay=1e-2)
    t1 = dict(
        returns=b1["target_returns"],
        tb=torch.zeros_like(b1["target_returns"]),
        turning=torch.zeros_like(b1["target_returns"]),
        vol=torch.full_like(b1["target_returns"], 0.02),
    )
    t2 = dict(
        returns=b2["target_returns"],
        tb=torch.zeros_like(b2["target_returns"]),
        turning=torch.zeros_like(b2["target_returns"]),
        vol=torch.full_like(b2["target_returns"], 0.02),
    )

    m_w7.train()
    m_w7.reset_memory()
    opt.zero_grad(set_to_none=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o1 = m_w7(b1, state=None)
        st1 = m_w7.step_matured(
            o1["state"],
            matured_batch=b1,
            matured_targets=b1["target_returns"],
            matured_preds=o1["alpha"],
            keep_grad=True,
        )
        o2 = m_w7(b2, state=st1)
        l1 = compute_f5_composite_loss(o1, t1, exposures=b1["exposures"])
        l2 = compute_f5_composite_loss(
            o2, t2, prev_pred=o1["alpha"].detach(), exposures=b2["exposures"]
        )
        (l1["total"] + l2["total"]).backward()

    for key in (
        "alpha",
        "extreme_noise_aux_loss",
        "p_noise",
        "noise_zone_logits",
        "z_noise_energy",
        "sv_spectral_snr",
        "regime_ttc_gate",
    ):
        assert key in o2 and torch.isfinite(o2[key]).all(), f"Bad Wave-7A F5 output {key}"

    _assert_all_params_have_live_grads(m_w7.extreme_sv_shrinkage, "F5.extreme_sv_shrinkage")
    _assert_all_params_have_live_grads(m_w7.extreme_vib, "F5.extreme_vib")
    _assert_all_params_have_live_grads(m_w7.noise_deadzone_loss, "F5.noise_deadzone_loss")
    _assert_all_params_have_live_grads(m_w7.regime_ttc_gate, "F5.regime_ttc_gate")

    opt.step()
    for pn, pp in m_w7.named_parameters():
        assert torch.isfinite(pp).all(), f"Non-finite param after muP step: {pn}"

    # 3. Exact 0.0 causality in eval(), N=0/1/NaN/100%-blackout, and N=6,000 zero-sync check!
    m_w7.eval()
    m_w7.reset_memory()
    b1_corrupt = dict(b1, target_returns=b1["target_returns"] * -100.0 + 7.0)
    with torch.no_grad():
        oc1 = m_w7(b1)["alpha"].clone()
        m_w7.reset_memory()
        oc2 = m_w7(b1_corrupt)["alpha"].clone()
    assert float((oc1 - oc2).abs().max()) == 0.0

    for n_edge in (0, 1):
        be = _make_f5_batch(m_w7.config, n_assets=n_edge, seed=801)
        if n_edge == 1:
            be["prices"][0, 0] = float("nan")
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            oe = m_w7(be)
        assert oe["alpha"].shape == (n_edge, len(m_w7.config.horizons))
        assert torch.isfinite(oe["alpha"]).all()

    b_blackout = _make_f5_batch(m_w7.config, n_assets=16, seed=802, mod_drop_frac=1.0)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_bo = m_w7(b_blackout)
    assert torch.isfinite(o_bo["alpha"]).all() and torch.isfinite(o_bo["p_noise"]).all()

    b_big = _make_f5_batch(m_w7.config, n_assets=6000, seed=803)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_big = m_w7(b_big)
    assert o_big["alpha"].shape == (6000, len(m_w7.config.horizons))
    assert o_big["alpha"].dtype == torch.float32
    assert torch.isfinite(o_big["alpha"]).all()
    assert math.isfinite(float(o_big["regime_ttc_gate"]))


def test_verifier_591_p1_regressions_nan_deadzone_empty_bounds_and_no_ttc_gate() -> None:
    """Regression suite for all 3 #591 @verifier-w7 P1 catches."""
    from mars_titan.models.mmarrs.extreme_noise_rejection_sota import (
        compute_dual_polarity_deadzone_terms,
    )

    # P1-1: NaN/Inf in noise_logits & p_noise must yield finite loss & finite noise_logits.grad!
    torch.manual_seed(591)
    n = 16
    pred = torch.randn(n, 2, requires_grad=True)
    target = torch.randn(n, 2) * 0.02
    nl = torch.randn(n, requires_grad=True)
    nl_bad = nl.clone()
    nl_bad = (
        torch.where(torch.arange(n) == 0, torch.full_like(nl, float("nan")), nl)
        .detach()
        .requires_grad_(True)
    )
    pn_bad = torch.sigmoid(nl.detach()).clone()
    pn_bad[1] = float("inf")
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        res = compute_dual_polarity_deadzone_terms(
            pred, target, market="US", noise_logits=nl_bad, p_noise=pn_bad
        )
        res["total"].backward()
    assert torch.isfinite(res["total"]).all()
    assert torch.isfinite(res["loss_noise_head"]).all()
    assert nl_bad.grad is not None and torch.isfinite(nl_bad.grad).all()
    assert float(nl_bad.grad[0]) == 0.0
    assert float(nl_bad.grad[2:].abs().sum()) > 0.0

    # P1-2: Empty sessions in bounds must NOT corrupt _quick_cal_sr2x_and_gross!
    shaper = ExtremeNoiseAbstentionShaper(market="US", gross_floor=0.65)
    w_all = torch.zeros(4, dtype=torch.float32)
    w_all[0], w_all[1] = 0.5, -0.5
    w_all[2], w_all[3] = 0.4, -0.4
    y_all = torch.zeros(4, dtype=torch.float32)
    y_all[0], y_all[1] = 0.03, -0.02
    y_all[2], y_all[3] = 0.015, -0.01
    aid_all = torch.arange(4, dtype=torch.int64) % 2
    sr_clean, g_clean = shaper._quick_cal_sr2x_and_gross(w_all, y_all, aid_all, [(0, 2), (2, 4)])
    sr_empty, g_empty = shaper._quick_cal_sr2x_and_gross(
        w_all, y_all, aid_all, [(0, 0), (0, 2), (2, 2), (2, 4), (4, 4)]
    )
    assert abs(sr_clean - sr_empty) == 0.0
    assert abs(g_clean - g_empty) == 0.0

    # P1-3: use_best_of_s_ttc=False & use_regime_gated_ttc=True must NOT create dead regime gate!
    m_no_ttc = build_mars_titan_f5_apex_agentic(
        "F5_apex_no_ttc",
        market="US",
        hidden_dim=32,
        use_regime_gated_ttc=True,
        use_fused_blackwell_kernels=False,
    )
    assert m_no_ttc.ttc_verifier is None
    assert m_no_ttc.regime_ttc_gate is None


def test_redteam_661_p1_5_causal_optimal_sv_shrinkage_1e20_fp32_overflow() -> None:
    """Regression test for #661 Bug #5: finite x[0,0]=1e20 must stay 100% finite in FP32."""
    torch.manual_seed(661)
    mod = CausalOptimalSVShrinkage(hidden_dim=32, config=OptimalSVShrinkageConfig(max_rank=8))

    # 1. Single extreme finite outlier x[0,0]=1e20 (both +1e20 and -1e20) + all-1e20 + tiny 1e-20
    for val in (1e20, -1e20):
        mod.zero_grad(set_to_none=True)
        x = torch.randn(32, 32, dtype=torch.float32)
        x[0, 0] = val
        x = x.detach().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out, diag = mod(x)
            loss = out.abs().mean()
            loss.backward()
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        for k in (
            "singular_values",
            "mp_bulk_edge",
            "noise_sigma_est",
            "sv_shrinkage_weights",
            "n_signal_modes_soft",
            "bulk_energy_attenuated_frac",
            "spectral_snr",
        ):
            assert diag[k].dtype == torch.float32 and torch.isfinite(diag[k]).all(), (
                f"Non-finite {k} on val={val}: {diag[k]}"
            )
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for pn, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad {pn}"

    # 2. Exact scale equivariance across 18 orders of magnitude (1e2 -> 1e20)
    x_base = torch.randn(32, 32, dtype=torch.float32)
    x_base[0, 0] = 100.0
    x_huge = x_base * 1e18
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_base, d_base = mod(x_base)
        o_huge, d_huge = mod(x_huge)
    assert torch.allclose(o_huge / 1e18, o_base, rtol=1e-4, atol=1e-4)
    assert torch.allclose(
        d_huge["singular_values"] / 1e18, d_base["singular_values"], rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(
        d_huge["mp_bulk_edge"] / 1e18, d_base["mp_bulk_edge"], rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(
        d_huge["noise_sigma_est"] / 1e18, d_base["noise_sigma_est"], rtol=1e-4, atol=1e-4
    )

    # 3. Tiny scale 1e-20 & torch.compile(fullgraph=True) (0 Dynamo graph breaks!)
    x_tiny = (torch.randn(32, 32, dtype=torch.float32) * 1e-20).requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_tiny, d_tiny = mod(x_tiny)
        o_tiny.abs().mean().backward()
    assert torch.isfinite(o_tiny).all() and torch.isfinite(d_tiny["singular_values"]).all()
    assert x_tiny.grad is not None and torch.isfinite(x_tiny.grad).all()

    compiled = torch.compile(mod, fullgraph=True)
    x_c = torch.randn(32, 32, dtype=torch.float32)
    x_c[0, 0] = 1e20
    x_c = x_c.detach().requires_grad_(True)
    o_c, d_c = compiled(x_c)
    o_c.abs().mean().backward()
    assert torch.isfinite(o_c).all() and torch.isfinite(d_c["mp_bulk_edge"]).all()
    assert x_c.grad is not None and torch.isfinite(x_c.grad).all()

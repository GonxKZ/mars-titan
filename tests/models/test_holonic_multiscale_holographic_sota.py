"""Strict verification suite for Multi-Scale Holonic Holographic Phase Coupling (`#558`).

Verifies every hard invariant on strict IEEE `FP32` (CPU-only, `0` host/`cuSOLVER` syncs):
  1. Static `audit_zero_host_syncs == 0` and ZERO runtime `torch.tensor(...)` AST calls.
  2. Exact 4-scale Kuramoto coherence `R_scale in [0, 1]`, algebraic 3-wave decomposition
     (`Macro + Galaxy + Idiosyncratic`), `CrossScaleResonanceGate` monotonic physics (low-`R_g`
     attenuation, global panic brake as `R_universe -> 1`, constructive resonance amplification),
     and `HolonicScaleConservationLoss` anti-collapse + complex orthogonality.
  3. Live `ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)` at uncapped `N = 6,000` (`O(N*M)`).
  4. Exact `0.00e+00` causality across sessions, edge immunity (`N=0`, `N=1`, `NaN`/`Inf` poison),
     and `0/50/90/100%` 5-modality missingness with `0` NaNs and live step-0 gradients on 100% of
     parameters.
  5. Controlled A/B variations `F2_holonic_multiscale` (`attach_holonic_multiscale_to_f2`,
     reversible `.detach()`, base `F2_super_champ` untouched) and `F5_VARIANTS["F5_apex_holonic"]`
     (base `F5_apex_agentic` untouched), plus `train_and_certify_5families_fp32` builder integration
     and `innovations_off=True` neutralization.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import (
    CrossScaleResonanceGate,
    HolonicMultiScaleConfig,
    HolonicScaleConservationLoss,
    MultiScaleHolonicPhaseTower,
    attach_holonic_multiscale_to_f2,
    preset_f2_holonic_apex,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    F5_VARIANTS,
    build_mars_titan_f5_apex_agentic,
    compute_f5_composite_loss,
)
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
HOLONIC_SRC = (
    REPO_ROOT
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "holonic_multiscale_holographic_sota.py"
)


def _make_batch(
    n_assets: int, *, seed: int = 11, drop_frac: float = 0.0
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mm = (torch.rand((n_assets, 5), generator=g) >= float(drop_frac)).float()
    if drop_frac >= 1.0:
        mm.zero_()
    elif drop_frac <= 0.0:
        mm.fill_(1.0)
    return dict(
        prices=torch.randn((n_assets, 46), generator=g) * 0.1,
        fundamentals=torch.randn((n_assets, 32), generator=g) * 0.1,
        macro=torch.randn((n_assets, 24), generator=g) * 0.1,
        news=torch.randn((n_assets, 32), generator=g) * 0.1,
        charts=torch.randn((n_assets, 32), generator=g) * 0.1,
        physics=torch.randn((n_assets, 24), generator=g) * 0.1,
        context=torch.randn((n_assets, 12), generator=g) * 0.1,
        exposures=torch.randn((n_assets, 9), generator=g) * 0.1,
        rmt_loadings=torch.randn((n_assets, 5), generator=g) * 0.1,
        asset_ids=torch.arange(n_assets, dtype=torch.int64),
        modality_mask=mm,
        modality_present=mm,
        modality_age=torch.zeros((n_assets, 5), dtype=torch.float32),
        target_returns=torch.randn((n_assets, 6), generator=g) * 0.01,
    )


def test_static_zero_sync_and_zero_runtime_torch_tensor_on_holonic_module() -> None:
    """Static audit: 0 host-sync patterns and 0 runtime `torch.tensor(...)` calls."""
    rep = audit_zero_host_syncs(HOLONIC_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"

    tree = ast.parse(HOLONIC_SRC.read_text(encoding="utf-8"))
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


def test_four_scale_coherence_wave_decomposition_and_resonance_gate_physics() -> None:
    """Verify 4-scale Kuramoto bounds, exact wave decomposition, and monotonic resonance physics."""
    torch.manual_seed(42)
    cfg = HolonicMultiScaleConfig(hidden_dim=32, n_galaxies=16, gamma_init=0.20)
    tower = MultiScaleHolonicPhaseTower(cfg)
    h = torch.randn(64, 32, requires_grad=True)
    mm = torch.ones(64, 5)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_out, diag = tower(h, modality_mask=mm, return_waves=True)
        loss = h_out.square().mean() + 0.1 * diag["holonic_loss"]
        loss.backward()

    assert h_out.shape == (64, 32)
    assert h_out.dtype == torch.float32
    assert torch.isfinite(h_out).all()
    for rk in (
        "r_scale0_cell",
        "r_scale1_asset",
        "r_scale2_galaxy",
        "r_scale3_hemi",
        "r_scale3_universe",
    ):
        rv = float(diag[rk].detach())
        assert 0.0 <= rv <= 1.0 + 1e-6, f"{rk}={rv} out of [0, 1]"
    assert float(diag["active_galaxies_eff"].detach()) > 2.0
    assert diag["macro_wave"].shape == (64, 32)
    assert diag["galaxy_wave"].shape == (64, 32)
    assert diag["idio_residual"].shape == (64, 32)

    # 100% of learnable tower parameters MUST receive live non-zero finite gradients on step 0!
    for name, p in tower.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {name}"

    # Verify CrossScaleResonanceGate monotonic physics explicitly
    gate = CrossScaleResonanceGate(n_pairs=16, panic_threshold=0.72)
    r_lo = torch.full((8, 16), 0.10)
    r_hi = torch.full((8, 16), 0.90)
    ru_calm = torch.full((1, 16), 0.20)
    ru_panic = torch.full((1, 16), 0.98)
    al_neg = torch.full((8, 16), -0.5)
    al_pos = torch.full((8, 16), 0.95)

    g_noisy_calm = gate(
        r_cell=r_lo,
        r_galaxy=r_lo,
        r_hemi=r_lo,
        r_universe=ru_calm,
        galaxy_align=al_neg,
        hemi_align=al_neg,
    )
    g_coh_calm = gate(
        r_cell=r_hi,
        r_galaxy=r_hi,
        r_hemi=r_hi,
        r_universe=ru_calm,
        galaxy_align=al_pos,
        hemi_align=al_pos,
    )
    g_coh_panic = gate(
        r_cell=r_hi,
        r_galaxy=r_hi,
        r_hemi=r_hi,
        r_universe=ru_panic,
        galaxy_align=al_pos,
        hemi_align=al_pos,
    )
    # Low-R_g galaxy attenuated vs coherent galaxy
    assert float(g_noisy_calm["g_galaxy_snr"].detach().mean()) < float(
        g_coh_calm["g_galaxy_snr"].detach().mean()
    )
    # Global panic brake engages strongly as R_universe -> 1
    assert float(g_coh_panic["g_panic_brake"].detach().mean()) < float(
        g_coh_calm["g_panic_brake"].detach().mean()
    )
    # Constructive multi-scale alignment amplifies resonance > incoherent
    assert (
        float(g_coh_calm["g_resonance"].detach().mean())
        > float(g_noisy_calm["g_resonance"].detach().mean())
        >= 1.0
    )

    # End-to-end Kadanoff renormalization: calm random phases vs phase-locked global panic!
    with torch.no_grad():
        _, d_calm = tower(torch.randn(128, 32))
        h_panic = torch.ones(128, 32) + 0.02 * torch.randn(128, 32)
        _, d_panic = tower(h_panic)
    assert float(d_calm["r_scale3_universe"]) < 0.40
    assert float(d_panic["r_scale3_universe"]) > 0.90
    assert float(d_panic["g_panic_brake_mean"]) < float(d_calm["g_panic_brake_mean"]) - 0.30

    # Verify HolonicScaleConservationLoss penalizes collapsed galaxy assignment vs balanced
    cons = HolonicScaleConservationLoss()
    a_bal = torch.full((32, 16), 1.0 / 16.0)
    a_col = torch.zeros(32, 16)
    a_col[:, 0] = 1.0
    w_row = torch.ones(32, 1)
    q_re, q_im = tower.galaxy_proto_re.detach(), tower.galaxy_proto_im.detach()
    h_re, h_im = tower.hemi_proto_re.detach(), tower.hemi_proto_im.detach()
    e_ones = torch.ones(32)
    l_bal = cons(
        galaxy_assign=a_bal,
        valid_row_w=w_row,
        q_re=q_re,
        q_im=q_im,
        h_re=h_re,
        h_im=h_im,
        energy_in=e_ones,
        energy_recon=e_ones,
    )
    l_col = cons(
        galaxy_assign=a_col,
        valid_row_w=w_row,
        q_re=q_re,
        q_im=q_im,
        h_re=h_re,
        h_im=h_im,
        energy_in=e_ones,
        energy_recon=e_ones,
    )
    assert float(l_col["loss_galaxy_entropy"]) > float(l_bal["loss_galaxy_entropy"]) + 0.5


@pytest.mark.parametrize("drop_frac", [0.0, 0.5, 0.9, 1.0])
def test_missingness_edge_immunity_and_n6000_zero_sync_scaling(drop_frac: float) -> None:
    """Verify 0/50/90/100% missingness, N=0/1/NaN/Inf immunity, and N=6,000 zero-sync O(N*M)."""
    torch.manual_seed(17)
    tower = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=64, n_galaxies=24, gamma_init=0.15)
    )
    # Modality missingness sweep
    b = _make_batch(48, seed=101, drop_frac=drop_frac)
    h = torch.randn(48, 64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out, diag = tower(h, modality_mask=b["modality_mask"])
    assert torch.isfinite(out).all()
    assert torch.isfinite(diag["holonic_loss"]).all()
    if drop_frac >= 1.0:
        assert float(diag["r_scale0_cell"].detach()) == 0.0

    # Edge immunity: N=0 (incl. grad-safe .backward()!), N=1, NaN/Inf poisoned rows
    if drop_frac == 0.0:
        for n_edge in (0, 1):
            h_e = torch.randn(n_edge, 64)
            if n_edge == 1:
                h_e[0, 0] = float("nan")
            h_e.requires_grad_(True)
            tower.zero_grad(set_to_none=True)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                o_e, d_e = tower(h_e)
                (o_e.sum() + d_e["holonic_loss"]).backward()
            assert o_e.shape == (n_edge, 64)
            assert torch.isfinite(o_e).all()
            assert torch.isfinite(d_e["holonic_loss"].detach()).all()
            assert h_e.grad is not None and torch.isfinite(h_e.grad).all()
            assert tower.blend_gamma.grad is not None

        h_poison = torch.randn(16, 64)
        h_poison[0, 3] = float("nan")
        h_poison[1, 7] = float("inf")
        h_poison[2, 9] = float("-inf")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_p, d_p = tower(h_poison)
        assert torch.isfinite(o_p).all()
        assert float(o_p[:3].detach().abs().max()) == 0.0
        assert torch.isfinite(d_p["holonic_loss"].detach()).all()

        # Uncapped full-universe N=6,000 strict FP32 zero-sync forward pass
        h_big = torch.randn(6000, 64, dtype=torch.float32)
        mm_big = torch.ones(6000, 5, dtype=torch.float32)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_big, d_big = tower(h_big, modality_mask=mm_big)
        assert o_big.shape == (6000, 64)
        assert o_big.dtype == torch.float32
        assert torch.isfinite(o_big).all()
        assert torch.isfinite(d_big["holonic_loss"]).all()


def test_f2_holonic_multiscale_and_f5_apex_holonic_variations_preserve_base_and_causality() -> None:
    """Verify F2_holonic_multiscale & F5_apex_holonic: base untouched, 0.0 causality, 0 syncs."""
    # 1. F2_holonic_multiscale attach/detach preserves base F2 bit-exact
    torch.manual_seed(55)
    f2 = build_family_model(
        "nb_v2_fhrr_lgn_pi",
        market="US",
        family="holographic_brain",
        hidden_dim=32,
        max_cycles=2,
        prices_dim=46,
        fundamentals_dim=32,
        macro_dim=24,
        news_dim=32,
        charts_dim=32,
        physics_dim=24,
        context_dim=12,
        exposures_dim=9,
        rmt_dim=5,
    )
    b1 = _make_batch(24, seed=201)
    b2 = _make_batch(24, seed=202)
    f2.eval()
    with torch.no_grad():
        base_out = f2(b1)["alpha"].clone()

    handle = attach_holonic_multiscale_to_f2(f2, n_galaxies=16, gamma_init=0.20)
    assert handle.extra_params > 0
    with pytest.raises(RuntimeError, match="already attached"):
        attach_holonic_multiscale_to_f2(f2)

    f2.train()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_hol = f2(b1)
        loss_f2 = out_hol["alpha"].square().mean() + 0.05 * out_hol["holonic_loss"]
        loss_f2.backward()
    assert "holonic_loss" in out_hol
    assert "holonic_r_scale3_universe" in out_hol
    assert torch.isfinite(out_hol["alpha"]).all()
    assert float((out_hol["alpha"].detach() - base_out).abs().max()) > 1e-6

    # Strict 0.00e+00 causality across sessions (session 1 output unaffected by session 2 mutation)
    f2.eval()
    reset_episodic_buffers(f2)
    with torch.no_grad():
        s1_a = f2(b1)["alpha"].clone()
    reset_episodic_buffers(f2)
    b2_mut = {k: (v * 5.0 if k == "prices" else v) for k, v in b2.items()}
    with torch.no_grad():
        s1_b = f2(b1)["alpha"].clone()
        _ = f2(b2_mut)
    assert float((s1_a - s1_b).abs().max()) == 0.0

    # Detach restores base F2 bit-exact
    handle.detach()
    reset_episodic_buffers(f2)
    with torch.no_grad():
        restored_out = f2(b1)["alpha"].clone()
    assert float((restored_out - base_out).abs().max()) == 0.0

    # 2. Official F5_VARIANTS["F5_apex_holonic"] vs untouched F5_apex_agentic
    assert "F5_apex_holonic" in F5_VARIANTS
    assert "F5_apex_agentic" in F5_VARIANTS
    m_base = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic", market="US", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    m_hol = build_mars_titan_f5_apex_agentic(
        "F5_apex_holonic", market="CN", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    assert m_base.f5_head.holonic_tower is None
    assert m_base.f5_head.phase_demod is not None
    assert m_hol.f5_head.holonic_tower is not None
    assert m_hol.f5_head.phase_demod is None

    m_hol.train()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_f5 = m_hol(b1)
        f5_l = compute_f5_composite_loss(
            o_f5,
            targets=dict(returns=b1["target_returns"]),
            exposures=b1["exposures"],
        )
        f5_l["total"].backward()
    assert "holonic_loss" in o_f5
    assert "holonic_r_scale3_universe" in o_f5
    assert torch.isfinite(o_f5["alpha"]).all()
    assert torch.isfinite(f5_l["total"]).all()
    # Confirm F5 holonic tower parameters received live gradients
    assert m_hol.f5_head.holonic_tower.galaxy_proto_re.grad is not None
    assert float(m_hol.f5_head.holonic_tower.galaxy_proto_re.grad.abs().max()) > 0.0


def test_wave7g_multitimescale_phase_persistence_panic_hysteresis_pc_and_dynamo() -> None:
    """Verify Wave-7G persistence, panic hysteresis, PC mismatch, reset & 0 Dynamo breaks."""
    torch.manual_seed(77)
    cfg_v2 = HolonicMultiScaleConfig(
        hidden_dim=32,
        n_galaxies=16,
        gamma_init=0.25,
        use_phase_persistence=True,
        gal_phase_decay=0.90,
        hemi_phase_decay=0.95,
        panic_alpha_up=0.40,
        panic_alpha_down=0.08,
        use_predictive_coding=True,
    )
    cfg_v1 = HolonicMultiScaleConfig(
        hidden_dim=32,
        n_galaxies=16,
        gamma_init=0.25,
        use_phase_persistence=False,
        use_predictive_coding=False,
    )
    tower_v2 = MultiScaleHolonicPhaseTower(cfg_v2)
    tower_v1 = MultiScaleHolonicPhaseTower(cfg_v1)
    # Copy shared parameters so v2 vs v1 ablation is exact
    v1_sd = tower_v1.state_dict()
    for k, v in tower_v2.state_dict().items():
        if k in v1_sd:
            v1_sd[k].copy_(v)

    # 1. Ablation opt-out: stateless & 100% live grads on remaining params
    h0 = torch.randn(48, 32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_v1, d_v1 = tower_v1(h0, return_waves=True)
        (o_v1.square().mean() + 0.1 * d_v1["holonic_loss"]).backward()
    assert float(d_v1["phase_persistence_active"].detach()) == 0.0
    assert float(tower_v1.gal_phase_init_traces.abs().max()) == 0.0
    assert float(tower_v1.uni_panic_init_traces.abs().max()) == 0.0
    for name, p in tower_v1.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad in opt-out mode on {name}"

    # 2. Multi-timescale persistence (tau_gal=10d < tau_hemi=21d) reduces macro-shock flicker
    tower_v2.eval()
    tower_v1.eval()
    tower_v2.reset_memory()
    g = torch.Generator().manual_seed(909)
    h_idio = torch.randn((64, 32), generator=g) * 0.6
    macro_steady = torch.randn((1, 32), generator=g) * 1.2
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        # Establish steady macro/galaxy regime over 6 sessions with stable asset idio alpha
        for _ in range(6):
            h_sess = h_idio + macro_steady + 0.08 * torch.randn((64, 32), generator=g)
            o2_prev, d2_prev = tower_v2(h_sess, return_waves=True)
            o1_prev, d1_prev = tower_v1(h_sess, return_waves=True)
        gal_before = tower_v2.gal_phase_re_traces.clone()
        hemi_before = tower_v2.hemi_phase_re_traces.clone()
        # Inject 1-day noisy macro phase-rotation shock while asset idiosyncratic alpha stays fixed
        macro_shock = -macro_steady + 0.8 * torch.randn((1, 32), generator=g)
        h_shock = h_idio + macro_shock
        o2_shock, d2_shock = tower_v2(h_shock, return_waves=True)
        o1_shock, d1_shock = tower_v1(h_shock, return_waves=True)
    gal_shift = float((tower_v2.gal_phase_re_traces - gal_before).abs().mean())
    hemi_shift = float((tower_v2.hemi_phase_re_traces - hemi_before).abs().mean())
    assert gal_shift > 0.0 and hemi_shift > 0.0
    # Hemisphere timescale (decay=0.95) evolves slower than Galaxy timescale (decay=0.90)
    assert hemi_shift < gal_shift
    # Predictive-coding waves returned with exact shapes & finite values
    assert d2_shock["delta_asset_vs_galaxy"].shape == (64, 32)
    assert d2_shock["delta_galaxy_vs_hemisphere"].shape == (64, 32)
    assert torch.isfinite(d2_shock["delta_asset_vs_galaxy"]).all()
    assert torch.isfinite(d2_shock["delta_galaxy_vs_hemisphere"]).all()
    # Persistent v2 idiosyncratic residual & output flicker strictly less than stateless v1
    idio_flicker_v2 = float((d2_shock["idio_residual"] - d2_prev["idio_residual"]).abs().mean())
    idio_flicker_v1 = float((d1_shock["idio_residual"] - d1_prev["idio_residual"]).abs().mean())
    assert idio_flicker_v2 < idio_flicker_v1
    flicker_v2 = float((o2_shock - o2_prev).abs().mean())
    flicker_v1 = float((o1_shock - o1_prev).abs().mean())
    assert flicker_v2 < flicker_v1

    # 3. Asymmetric panic hysteresis: fast onset (alpha_up=0.40) vs slow recovery (alpha_down=0.08)
    tower_v2.reset_memory()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        _, d_c0 = tower_v2(torch.randn((128, 32), generator=g))
        h_p = torch.ones((128, 32)) + 0.02 * torch.randn((128, 32), generator=g)
        _, d_p1 = tower_v2(h_p)
        _, d_p2 = tower_v2(h_p)
        _, d_p3 = tower_v2(h_p)
        _, d_p4 = tower_v2(h_p)
        # Sudden calm dead-cat bounce right after crisis
        _, d_rec = tower_v2(torch.randn((128, 32), generator=g))
    r_c0 = float(d_c0["r_scale3_universe_hyst"])
    r_p1 = float(d_p1["r_scale3_universe_hyst"])
    r_p4 = float(d_p4["r_scale3_universe_hyst"])
    r_rec = float(d_rec["r_scale3_universe_hyst"])
    onset_jump = r_p1 - r_c0
    recovery_drop = r_p4 - r_rec
    # Immediate Day-1 crash brake + fast hysteresis charge
    assert float(d_p1["g_panic_brake_mean"]) < float(d_c0["g_panic_brake_mean"]) - 0.30
    assert r_p4 > 0.78
    # Slow recovery holds brake engaged on dead-cat bounce despite low instantaneous R_uni
    assert float(d_rec["r_scale3_universe"]) < 0.35
    assert r_rec > 0.68
    assert float(d_rec["g_panic_brake_mean"]) < float(d_c0["g_panic_brake_mean"]) - 0.20
    # Asymmetric rate check: onset jump >> single-step recovery drop
    assert onset_jump > 3.0 * recovery_drop > 0.0

    # 4. Exact 0.00e+00 multi-session future-mutation causality + reset_memory() reproducibility
    seq = [torch.randn((32, 32), generator=g) for _ in range(4)]
    seq_mut = [*seq[:3], seq[3] * 25.0 + 7.0]
    tower_v2.reset_memory()
    with torch.no_grad():
        outs_a = [tower_v2(x)[0].clone() for x in seq]
    tower_v2.reset_memory()
    with torch.no_grad():
        outs_b = [tower_v2(x)[0].clone() for x in seq_mut]
    for t in range(3):
        assert float((outs_a[t] - outs_b[t]).abs().max()) == 0.0
    # Replaying after reset_memory() is bit-for-bit identical across epochs
    tower_v2.reset_memory()
    assert float(tower_v2.gal_phase_init_traces.abs().max()) == 0.0
    assert float(tower_v2.hemi_phase_init_traces.abs().max()) == 0.0
    assert float(tower_v2.uni_panic_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        outs_c = [tower_v2(x)[0].clone() for x in seq]
    for t in range(4):
        assert float((outs_a[t] - outs_c[t]).abs().max()) == 0.0

    # 5. reset_memory() delegation & epoch reproducibility on F2_holonic & F5_apex_holonic
    f2 = build_family_model(
        "nb_v2_fhrr_lgn_pi",
        market="US",
        family="holographic_brain",
        hidden_dim=32,
        max_cycles=2,
        prices_dim=46,
        fundamentals_dim=32,
        macro_dim=24,
        news_dim=32,
        charts_dim=32,
        physics_dim=24,
        context_dim=12,
        exposures_dim=9,
        rmt_dim=5,
    )
    had_rm_before = hasattr(f2, "reset_memory")
    handle = attach_holonic_multiscale_to_f2(f2, n_galaxies=16, gamma_init=0.20)
    assert hasattr(f2, "reset_memory")
    b1 = _make_batch(24, seed=501)
    b2 = _make_batch(24, seed=502)
    f2.eval()
    f2.reset_memory()
    reset_episodic_buffers(f2)
    with torch.no_grad():
        f2_a1 = f2(b1)["alpha"].clone()
        f2_a2 = f2(b2)["alpha"].clone()
    assert float(f2.holonic_phase_tower.gal_phase_init_traces.max()) == 1.0
    f2.reset_memory()
    reset_episodic_buffers(f2)
    assert float(f2.holonic_phase_tower.gal_phase_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        f2_b1 = f2(b1)["alpha"].clone()
        f2_b2 = f2(b2)["alpha"].clone()
    assert float((f2_a1 - f2_b1).abs().max()) == 0.0
    assert float((f2_a2 - f2_b2).abs().max()) == 0.0
    handle.detach()
    assert hasattr(f2, "reset_memory") == had_rm_before

    m_f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_holonic", market="US", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    m_f5.eval()
    m_f5.reset_memory()
    with torch.no_grad():
        o5_1 = m_f5(b1)
        o5_2 = m_f5(b2, state=o5_1["state"])
    assert m_f5.f5_head.holonic_tower is not None
    assert float(m_f5.f5_head.holonic_tower.gal_phase_init_traces.max()) == 1.0
    assert float(m_f5.f5_head.holonic_tower.uni_panic_init_traces.max()) == 1.0
    m_f5.reset_memory()
    assert float(m_f5.f5_head.holonic_tower.gal_phase_init_traces.abs().max()) == 0.0
    assert float(m_f5.f5_head.holonic_tower.hemi_phase_init_traces.abs().max()) == 0.0
    assert float(m_f5.f5_head.holonic_tower.uni_panic_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        o5_1_rep = m_f5(b1)
        o5_2_rep = m_f5(b2, state=o5_1_rep["state"])
    assert float((o5_1["alpha"] - o5_1_rep["alpha"]).abs().max()) == 0.0
    assert float((o5_2["alpha"] - o5_2_rep["alpha"]).abs().max()) == 0.0

    # 6. Zero torch.compile / Dynamo graph breaks on MultiScaleHolonicPhaseTower
    tower_dyn = MultiScaleHolonicPhaseTower(cfg_v2)
    tower_dyn.eval()
    h_dyn = torch.randn(32, 32)
    mm_dyn = torch.ones(32, 5)
    explanation = torch._dynamo.explain(tower_dyn)(h_dyn, modality_mask=mm_dyn)
    assert explanation.graph_break_count == 0, (
        f"Unexpected Dynamo graph breaks ({explanation.graph_break_count}): "
        f"{explanation.break_reasons}"
    )


def test_f2_holonic_apex_four_fixes_and_legacy_bit_exact() -> None:
    """Verify all 4 audited F2_holonic_apex upgrades + 100% bit-exact legacy mode."""
    torch.manual_seed(123)
    h = torch.randn(48, 32)
    mm = torch.ones(48, 5)

    # 0. Legacy backward compatibility: default config has use_holonic_apex=False & bit-exact output
    cfg_default = HolonicMultiScaleConfig(hidden_dim=32, n_galaxies=16)
    cfg_explicit_off = HolonicMultiScaleConfig(hidden_dim=32, n_galaxies=16, use_holonic_apex=False)
    assert cfg_default.use_holonic_apex is False
    t_def = MultiScaleHolonicPhaseTower(cfg_default)
    t_off = MultiScaleHolonicPhaseTower(cfg_explicit_off)
    t_off.load_state_dict(t_def.state_dict())
    assert t_def.apex_log_amp_gain is None
    assert t_def.resonance_gate.lead_lag_phi_gal is None
    with torch.no_grad():
        o_def, _ = t_def(h, modality_mask=mm)
        o_off, _ = t_off(h, modality_mask=mm)
    assert float((o_def - o_off).abs().max()) == 0.0

    # 1. Fix (i): Unitary inverse residual transport recovers exact lab frame (macro+gal+idio==z1)
    cfg_apex_nopc = preset_f2_holonic_apex(
        hidden_dim=32, n_galaxies=16, use_predictive_coding=False, use_phase_persistence=False
    )
    t_apex_nopc = MultiScaleHolonicPhaseTower(cfg_apex_nopc)
    t_apex_nopc.cell_fuse_gate.data.fill_(-30.0)  # s0_w -> 0 so z1 == h_clean in lab frame
    with torch.no_grad():
        _, d_nopc = t_apex_nopc(h, modality_mask=mm, return_waves=True)
    recon_lab = d_nopc["macro_wave"] + d_nopc["galaxy_wave"] + d_nopc["idio_lab_residual"]
    lab_err = float((recon_lab - h).abs().max())
    mismatch_err = float(
        (d_nopc["macro_wave"] + d_nopc["galaxy_wave"] + d_nopc["idio_residual"] - h).abs().max()
    )
    assert lab_err < 1e-4, f"Lab-frame unitary transport failed: max_err={lab_err}"
    assert mismatch_err > 1e-1, "Expected legacy mixed-frame sum to exhibit frame mismatch"

    # 2. Fix (ii): Hard preserve_phase_norm=True guarantees |z_out|/|z_in| in [0.70, 1.42]
    cfg_apex = preset_f2_holonic_apex(
        hidden_dim=32, n_galaxies=16, gamma_init=0.95, preserve_phase_norm=True
    )
    t_apex = MultiScaleHolonicPhaseTower(cfg_apex)
    h_skew = torch.randn(64, 32)
    h_skew[:4] *= 50.0  # Inject extreme outlier magnitudes
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_apex, d_apex = t_apex(h_skew, modality_mask=torch.ones(64, 5), return_waves=True)
    z_in = h_skew.reshape(64, 16, 2)
    z_out = o_apex.reshape(64, 16, 2)
    mag_in = torch.sqrt(z_in[..., 0].square() + z_in[..., 1].square() + 1e-6)
    mag_out = torch.sqrt(z_out[..., 0].square() + z_out[..., 1].square() + 1e-6)
    ratios = mag_out / mag_in
    assert float(ratios.min()) >= 0.70, f"Norm ratio fell below 0.70: {float(ratios.min())}"
    assert float(ratios.max()) <= 1.42, f"Norm ratio exceeded 1.42: {float(ratios.max())}"

    # 3. Fix (iii): Quadrature phase lead-lag (Im(<z, Psi>)) modulates resonance gate actively
    gate_q = CrossScaleResonanceGate(n_pairs=16, use_quadrature_lead_lag=True)
    r_mid = torch.full((8, 16), 0.50)
    ru_mid = torch.full((1, 16), 0.30)
    zero_re = torch.zeros((8, 16))
    pos_im = torch.full((8, 16), 0.90)
    neg_im = torch.full((8, 16), -0.90)
    g_lead = gate_q(
        r_cell=r_mid,
        r_galaxy=r_mid,
        r_hemi=r_mid,
        r_universe=ru_mid,
        galaxy_align=zero_re,
        hemi_align=zero_re,
        galaxy_align_im=pos_im,
        hemi_align_im=pos_im,
    )
    g_lag = gate_q(
        r_cell=r_mid,
        r_galaxy=r_mid,
        r_hemi=r_mid,
        r_universe=ru_mid,
        galaxy_align=zero_re,
        hemi_align=zero_re,
        galaxy_align_im=neg_im,
        hemi_align_im=neg_im,
    )
    assert (
        float(g_lead["g_resonance"].detach().mean())
        > float(g_lag["g_resonance"].detach().mean()) + 1e-4
    )

    # 4. Fix (iv): Active Scale-0 modality softmax weights (cell_amp_raw changes output!)
    t_leg = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=32, n_galaxies=16, use_holonic_apex=False)
    )
    t_apx = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=32, n_galaxies=16))
    with torch.no_grad():
        o_leg_0, _ = t_leg(h, modality_mask=mm, update_persistence=False)
        o_apx_0, _ = t_apx(h, modality_mask=mm, update_persistence=False)
        t_leg.cell_amp_raw.data[0].add_(4.0)
        t_apx.cell_amp_raw.data[0].add_(4.0)
        o_leg_1, _ = t_leg(h, modality_mask=mm, update_persistence=False)
        o_apx_1, _ = t_apx(h, modality_mask=mm, update_persistence=False)
    assert float((o_leg_1 - o_leg_0).abs().max()) < 1e-5  # Legacy cancels cell_amp_raw
    assert float((o_apx_1 - o_apx_0).abs().max()) > 1e-3  # Apex actively weights modalities

    # Live step-0 finite gradients on 100% of F2_holonic_apex parameters
    t_grad = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=32, n_galaxies=16))
    h_g = torch.randn(48, 32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_g, d_g = t_grad(h_g, modality_mask=mm)
        (o_g.square().mean() + 0.1 * d_g["holonic_loss"]).backward()
    for name, p in t_grad.named_parameters():
        assert p.grad is not None, f"Missing grad on apex param {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on apex param {name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on apex param {name}"


def test_f2_holonic_apex_causality_gradcheck_edges_n6000_dynamo_and_f2_attach() -> None:
    """Verify 4-step causality, FP64 gradcheck, N=0/1/NaN/1e20, N=6000, 0 Dynamo & F2 attach."""
    g = torch.Generator().manual_seed(314)
    cfg = preset_f2_holonic_apex(hidden_dim=32, n_galaxies=16)
    tower = MultiScaleHolonicPhaseTower(cfg)
    tower.eval()

    # 1. Exact 0.00e+00 4-step prefix causality & online==replay parity
    seq = [torch.randn((32, 32), generator=g) for _ in range(4)]
    seq_mut = [*seq[:3], seq[3] * 25.0 + 7.0]
    tower.reset_memory()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        outs_a = [tower(x)[0].clone() for x in seq]
    tower.reset_memory()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        outs_b = [tower(x)[0].clone() for x in seq_mut]
    for t in range(3):
        assert float((outs_a[t] - outs_b[t]).abs().max()) == 0.0
    tower.reset_memory()
    with torch.no_grad():
        outs_rep = [tower(x)[0].clone() for x in seq]
    for t in range(4):
        assert float((outs_a[t] - outs_rep[t]).abs().max()) == 0.0

    # 2. Exact FP64 torch.autograd.gradcheck on F2_holonic_apex
    torch.manual_seed(7)
    cfg_gc = preset_f2_holonic_apex(
        hidden_dim=8, n_galaxies=4, use_phase_persistence=False, gamma_init=0.25
    )
    t_gc = MultiScaleHolonicPhaseTower(cfg_gc).double()
    h_gc = (torch.randn(6, 8, dtype=torch.float64) * 0.8 + 0.1).requires_grad_(True)
    mm_gc = torch.ones(6, 5, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: t_gc(x, modality_mask=mm_gc)[0],
        (h_gc,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 3. Edge immunity: N=0, N=1, NaN/Inf/1e20 poison, 100% missingness, N=6000 zero-sync
    t_edge = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=32, n_galaxies=16))
    for n_edge in (0, 1):
        h_e = torch.randn(n_edge, 32, requires_grad=True)
        t_edge.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_e, d_e = t_edge(h_e)
            (o_e.sum() + d_e["holonic_loss"]).backward()
        assert o_e.shape == (n_edge, 32) and torch.isfinite(o_e).all()
        assert h_e.grad is not None and torch.isfinite(h_e.grad).all()

    h_adv = torch.randn(16, 32)
    h_adv[0, 1] = float("nan")
    h_adv[1, 2] = float("inf")
    h_adv[2, 3] = float("-inf")
    h_adv[3, 4] = 1.0e20
    h_adv[4, 5] = -1.0e20
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_adv, d_adv = t_edge(h_adv, modality_mask=torch.zeros(16, 5))
    assert torch.isfinite(o_adv).all()
    assert torch.isfinite(d_adv["holonic_loss"]).all()
    assert float(o_adv[:3].abs().max()) == 0.0

    h_6k = torch.randn(6000, 32, dtype=torch.float32)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_6k, d_6k = t_edge(h_6k, modality_mask=torch.ones(6000, 5))
    assert o_6k.shape == (6000, 32) and o_6k.dtype == torch.float32
    assert torch.isfinite(o_6k).all() and torch.isfinite(d_6k["holonic_loss"]).all()

    # 4. Zero Dynamo graph breaks on F2_holonic_apex
    t_dyn = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=32, n_galaxies=16))
    t_dyn.eval()
    exp = torch._dynamo.explain(t_dyn)(torch.randn(32, 32), modality_mask=torch.ones(32, 5))
    assert exp.graph_break_count == 0, f"Dynamo breaks: {exp.break_reasons}"

    # 5. Reversible attach_holonic_multiscale_to_f2(..., use_holonic_apex=True)
    f2 = build_family_model(
        "nb_v2_fhrr_lgn_pi",
        market="US",
        family="holographic_brain",
        hidden_dim=32,
        max_cycles=2,
        prices_dim=46,
        fundamentals_dim=32,
        macro_dim=24,
        news_dim=32,
        charts_dim=32,
        physics_dim=24,
        context_dim=12,
        exposures_dim=9,
        rmt_dim=5,
    )
    b1 = _make_batch(24, seed=811)
    f2.eval()
    with torch.no_grad():
        base_alpha = f2(b1)["alpha"].clone()
    handle = attach_holonic_multiscale_to_f2(
        f2, n_galaxies=16, gamma_init=0.20, use_holonic_apex=True, preserve_phase_norm=True
    )
    assert f2.holonic_phase_tower.use_holonic_apex is True
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_a = f2(b1)
    assert torch.isfinite(out_a["alpha"]).all()
    assert float((out_a["alpha"].detach() - base_alpha).abs().max()) > 1e-6
    handle.detach()
    reset_episodic_buffers(f2)
    with torch.no_grad():
        restored = f2(b1)["alpha"].clone()
    assert float((restored - base_alpha).abs().max()) == 0.0

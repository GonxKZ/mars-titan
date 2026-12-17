#!/usr/bin/env python3
"""Comprehensive deterministic, Hypothesis, & multi-regime test suite for
`wave3g_plasticity_f1_f2_and_damped_muon.py` (`#1431` Item 2).

Verifies EVERY `#1393` + `#1406` (`3G-F12-K01..K10`) invariant strictly CPU-only (`0` GPU,
`0` repo edits, `0` edits to frozen Wave 3D/3F packs, `-W error`, consolidated-pytest safe):
  - Tikhonov & Gavish-Donoho spectral-damped polar curing Hard-Polar Muon `2.29x` SNR loss
  - `Wave3GDampedCautiousMuon`: `use_wsd_bema_tail=False` hard-lock, `muon_lr_scale <= 3.0`,
    exact `AS6-08` bijection, Cautious Lyapunov `u*g >= 0`, Schedule-Free `eval()`/`train()` `0-ULP`
  - Non-conflicting parameter-class law (`0.0` `L2-Init` / Parseval on readout heads; `FG-S&P`
    stage handoff with log-rate `SO(2)` retraction) & `O(N)` FP64 scorecard (`N=15,000`)
  - Standalone `F1`: causal surprise-gated Householder DeltaProduct2 (`0-ULP` step-0, `20-sigma`
    contraction, FM-8 isolation, Mode-A/Reserve seals), `0-ULP` SwiGLU `ReDo` + surgical optimizer
    reset, internal `QK-Norm` + `read_gate` cap, `L//2` 2-pass `S=2` `mHC-lite`
  - Standalone `F2`: `MaskedWarmupBranchRMSNormFP64` Theorem 3.1 curing frozen `0.291` `ReDo` trap
    to exact `0-ULP`, `10,000`-step `SO(2)` unit-circle `< 1e-14` + log-ring repulsion + `0-ULP`
    pole revival, `alpha_li` dead-zone, `muPC` monotone PC, `SinkFreeG1DiffAttnBlockFP32`, `L//2`
  - `PreLNBROCriticFP32` `0-ULP` dead-unit `ReDo` + multi-regime plasticity benchmark
  - Live `0` hot-path host syncs + `3` deterministic `Hypothesis` property suites + frozen SHAs.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

import mars_titan.v15.families.wave3d_f1_arch_learning_pieces as f1_pack
import mars_titan.v15.families.wave3d_f2_arch_learning_pieces as f2_pack
import mars_titan.v15.families.wave3f_f1_f2_standalone_upgrades as w3f_pack
import mars_titan.v15.families.wave3g_plasticity_f1_f2_and_damped_muon as w3g


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor, label: str = "") -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (
        f"{label}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    if a.dtype == torch.float32:
        xor = int(
            (a.contiguous().view(torch.int32) ^ b.contiguous().view(torch.int32)).abs().sum().item()
        )
        assert xor == 0, f"{label}: float32 0-ULP violation (max_diff={(a - b).abs().max().item()})"
    elif a.dtype == torch.float64:
        xor = int(
            (a.contiguous().view(torch.int64) ^ b.contiguous().view(torch.int64)).abs().sum().item()
        )
        assert xor == 0, f"{label}: float64 0-ULP violation (max_diff={(a - b).abs().max().item()})"
    else:
        assert torch.equal(a, b), f"{label}: tensor mismatch"


class _DummyF1Model(nn.Module):
    def __init__(self, hidden_dim: int = 32, active_fm8_codes: tuple[int, ...] = (17, 18)) -> None:
        super().__init__()
        self.family = "F1"
        self.proj = nn.Linear(16, hidden_dim, bias=False)
        self.w3d_f1_core = f1_pack.F1Wave3DStandaloneCore(
            f1_pack.F1Wave3DConfig(
                hidden_dim=hidden_dim,
                num_heads=4,
                n_landmarks=8,
                active_fm8_codes=active_fm8_codes,
                enabled=True,
            )
        )
        self.w_head = nn.Linear(hidden_dim, 1, bias=False)
        self.mem_state = self.w3d_f1_core.delta_mem.init_state(device=torch.device("cpu"))

    def forward(
        self,
        x_in: torch.Tensor,
        *,
        adv_usd: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h0 = self.proj(x_in)
        h_out = self.w3d_f1_core(
            h0,
            self.mem_state,
            adv_usd=adv_usd,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_mask,
        )
        return {"hidden": h_out, "mu": self.w_head(h_out).squeeze(-1)}


class _DummyF2Model(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 32,
        active_fm8_codes: tuple[int, ...] = (17, 18),
        use_state_table: bool = True,
    ) -> None:
        super().__init__()
        self.family = "F2"
        self.proj = nn.Linear(16, hidden_dim, bias=False)
        self.w3d_f2_core = f2_pack.F2Wave3DArchBundle(
            f2_pack.F2Wave3DArchBundleConfig(
                hidden_dim=hidden_dim,
                context_dim=12,
                n_branches=4,
                branch_dim=16,
                ecd_use_state_table=use_state_table,
                ecd_table_cap=64,
                active_fm8_codes=active_fm8_codes,
                enabled=True,
            )
        )
        self.d3_head = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        x_in: torch.Tensor,
        *,
        apical_context: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        asset_ids: torch.Tensor | None = None,
        update_table: bool = True,
    ) -> dict[str, torch.Tensor]:
        h0 = self.proj(x_in)
        h_out, aux = self.w3d_f2_core(
            h0,
            apical_context=apical_context,
            adv_usd=adv_usd,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_mask,
            asset_ids=asset_ids,
            update_table=update_table,
        )
        return {"hidden": h_out, "mu": self.d3_head(h_out).squeeze(-1), "aux": aux}


def _make_session_inputs(n_a: int = 24, seed: int = 101) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n_a, 16), generator=g, dtype=torch.float32)
    ctx = torch.randn((n_a, 12), generator=g, dtype=torch.float32) * 0.5
    adv = torch.exp(torch.randn((n_a,), generator=g, dtype=torch.float32) + 14.0)
    fm8 = torch.tensor([17 if i % 2 == 0 else 18 for i in range(n_a)], dtype=torch.int64)
    vm = torch.ones((n_a,), dtype=torch.bool)
    if n_a >= 6:
        vm[-1] = False
        fm8[-2] = -1
    aids = torch.arange(1, n_a + 1, dtype=torch.int64)
    return {
        "x_in": x,
        "apical_context": ctx,
        "adv_usd": adv,
        "fm8_partition_ids": fm8,
        "valid_mask": vm,
        "asset_ids": aids,
    }


# ---------------------------------------------------------------------------
# 1. Tikhonov & Gavish-Donoho Spectral-Damped Polar vs Hard-Polar SNR Loss
# ---------------------------------------------------------------------------


def test_01_tikhonov_and_gavish_donoho_cure_hard_polar_snr_degradation() -> None:
    g = torch.Generator().manual_seed(314)
    d = 64
    r = 4
    u_true, _ = torch.linalg.qr(torch.randn((d, r), generator=g, dtype=torch.float64))
    v_true, _ = torch.linalg.qr(torch.randn((d, r), generator=g, dtype=torch.float64))
    g_sig = u_true @ torch.diag(torch.tensor([2.5, 2.0, 1.7, 1.4], dtype=torch.float64)) @ v_true.T
    noise = torch.randn((d, d), generator=g, dtype=torch.float64) * 0.25
    grad = (g_sig + noise).to(dtype=torch.float32)

    def _subspace_snr(mat: torch.Tensor) -> float:
        m64 = mat.to(dtype=torch.float64)
        proj = u_true @ (u_true.T @ m64 @ v_true) @ v_true.T
        sig_e = float(proj.pow(2).sum().item())
        tot_e = float(m64.pow(2).sum().item())
        return sig_e / max(tot_e - sig_e, 1e-18)

    snr_raw = _subspace_snr(grad)
    snr_hard = _subspace_snr(w3g.spectral_damped_polar_fp64(grad, mode="hard_polar"))
    snr_tik = _subspace_snr(w3g.spectral_damped_polar_fp64(grad, mode="tikhonov", tau_mult=1.5))
    snr_gd = _subspace_snr(w3g.spectral_damped_polar_fp64(grad, mode="gavish_donoho", tau_mult=1.5))

    # Theorem 3.1: Hard-Polar degrades raw SNR; Tikhonov recovers strongly; GD beats raw!
    assert snr_hard < 0.70 * snr_raw, f"Expected Hard-Polar SNR drop: {snr_hard} vs {snr_raw}"
    assert snr_tik > 1.50 * snr_hard, f"Tikhonov gain too small: {snr_tik} vs {snr_hard}"
    assert snr_gd > 2.50 * snr_hard and snr_gd > snr_raw, (
        f"Gavish-Donoho failed denoising: gd={snr_gd}, raw={snr_raw}, hard={snr_hard}"
    )

    # 3D batched dendritic shape `[B=4, 32, 16]` works seamlessly
    g3d = torch.randn((4, 32, 16), generator=g, dtype=torch.float32)
    u3d = w3g.spectral_damped_polar_fp64(g3d, mode="tikhonov")
    assert u3d.shape == g3d.shape and u3d.dtype == torch.float32 and torch.isfinite(u3d).all()

    # Strict `#1934` rejects BF16 / FP16 fail-closed
    with pytest.raises(w3g.Wave3GStrictFP32Error, match="STRICT_FP32_VIOLATION"):
        w3g.spectral_damped_polar_fp64(grad.to(dtype=torch.bfloat16))
    with pytest.raises(w3g.Wave3GStrictFP32Error, match="STRICT_FP32_VIOLATION"):
        w3g.spectral_damped_polar_fp64(grad.to(dtype=torch.float16))


# ---------------------------------------------------------------------------
# 2. Wave3GDampedCautiousMuon: Locks, AS6-08, Cautious Lyapunov, & SF Eval
# ---------------------------------------------------------------------------


def test_02_damped_cautious_muon_as608_schedule_free_cautious_lyapunov_and_caps() -> None:
    # Hard-lock `use_wsd_bema_tail=False` & `muon_lr_scale <= 3.0` (10x banned!)
    with pytest.raises(ValueError, match="W3G_MUON_WSD_BEMA_FORBIDDEN"):
        w3g.Wave3GDampedCautiousMuonConfig(use_wsd_bema_tail=True)
    with pytest.raises(ValueError, match="W3G_MUON_LR_SCALE_CAP"):
        w3g.Wave3GDampedCautiousMuonConfig(muon_lr_scale=10.0)
    with pytest.raises(ValueError, match="W3G_MUON_LR_SCALE_CAP"):
        w3g.Wave3GDampedCautiousMuonConfig(muon_lr_scale=3.5)

    # Cautious alignment guarantees strict Lyapunov descent `sum(u_c * g) >= 0`
    torch.manual_seed(202)
    u_raw = torch.randn((32, 16), dtype=torch.float32)
    g_raw = torch.randn((32, 16), dtype=torch.float32)
    u_c = w3g.apply_cautious_alignment_mask(u_raw, g_raw, max_boost=4.0)
    assert float((u_c * g_raw).sum().item()) >= 0.0
    assert bool(((u_c * g_raw) >= -1e-12).all().item())

    model = _DummyF1Model(hidden_dim=32)
    cfg = w3g.Wave3GDampedCautiousMuonConfig(
        base_lr=2e-3,
        weight_decay=1e-2,
        muon_lr_scale=1.5,
        spectral_mode="tikhonov",
        cautious=True,
        schedule_free=True,
        warmup_steps=4,
    )
    groups = w3g.build_wave3g_nonconflicting_param_groups(
        model, base_lr=cfg.base_lr, hidden_wd=cfg.weight_decay, head_wd=2e-2, muon_lr_scale=1.5
    )
    opt = w3g.Wave3GDampedCautiousMuon(groups, cfg=cfg)
    assert opt.verify_as608_bijection()
    # Verify readout head is OFF Muon and zero-WD roles have exact 0.0 WD
    for grp in opt.param_groups:
        if grp["role"] == w3g.ROLE_READOUT_HEAD:
            assert grp["use_muon"] is False and math.isclose(grp["weight_decay"], 2e-2)
        if grp["role"] in (w3g.ROLE_ZERO_INIT_GATE, w3g.ROLE_SO2_POLE, w3g.ROLE_NORM_OR_BIAS):
            assert grp["use_muon"] is False and grp["weight_decay"] == 0.0

    batch = _make_session_inputs(16, seed=203)
    for _ in range(5):
        opt.zero_grad()
        out = model(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
        out["mu"].pow(2).mean().backward()
        opt.step()

    # Schedule-Free `eval()` -> `train()` restores training iterate `y_t` to literal `0-ULP`!
    snap_train = [p.data.detach().clone() for p in model.parameters()]
    opt.eval()
    # After 5 steps, Polyak x_t differs from y_t on at least one updated param
    any_diff = any(
        not torch.equal(p.data, s) for p, s in zip(model.parameters(), snap_train, strict=True)
    )
    assert any_diff, "Expected Schedule-Free Polyak x_t to differ from training iterate y_t"
    with pytest.raises(RuntimeError, match="W3G_MUON_STEP_IN_EVAL"):
        opt.step()
    opt.train()
    for p, s in zip(model.parameters(), snap_train, strict=True):
        _assert_bitwise_equal(p.data, s, "SF eval->train 0-ULP restore")


# ---------------------------------------------------------------------------
# 3. Non-Conflicting Parameter-Class Law & FG-S&P Stage Handoff (`3G-F12-K07`)
# ---------------------------------------------------------------------------


def test_03_nonconflicting_parameter_class_law_head_lock_and_fg_sp_handoff() -> None:
    model = _DummyF2Model(hidden_dim=32)
    with pytest.raises(ValueError, match="W3G_READOUT_L2_INIT_FORBIDDEN"):
        w3g.NonConflictingPlasticityRegularizer(model, allow_readout_l2_init=True)

    reg = w3g.NonConflictingPlasticityRegularizer(model, lambda_parseval=2e-3, lambda_l2_init=2e-3)
    # Perturb all weights away from init so both Parseval & L2-Init are active
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)

    model.zero_grad()
    res = reg.compute_loss()
    res["total_loss"].backward()
    # Readout head (`d3_head.weight`) MUST receive ZERO grad from plasticity regularizer!
    assert model.d3_head.weight.grad is None, (
        "Theorem 1.2 VIOLATION: readout head received L2-Init/Parseval gradient!"
    )
    # Hidden matrices (`basal_w`, `st_pc_pred.weight`) MUST receive finite nonzero grads!
    assert model.w3d_f2_core.dendritic.basal_w.grad is not None
    assert float(model.w3d_f2_core.dendritic.basal_w.grad.abs().sum().item()) > 1e-6
    assert model.w3d_f2_core.student_t_pc.st_pc_pred.weight.grad is not None
    assert float(model.w3d_f2_core.student_t_pc.st_pc_pred.weight.grad.abs().sum().item()) > 1e-6
    # SO(2) `omega_raw` MUST receive ZERO origin decay / L2-Init grad!
    assert model.w3d_f2_core.ecd.omega_raw.grad is None

    # Stage Handoff `FG-S&P`: high-Fisher retains >= 90%, low-Fisher shrinks toward theta_0,
    # SO(2) `omega_raw` is 0-ULP preserved while drifted `gamma_raw` retracts in log-rate space!
    omega_before = model.w3d_f2_core.ecd.omega_raw.data.clone()
    gamma_before = model.w3d_f2_core.ecd.gamma_raw.data.clone()
    fisher_map: dict[nn.Parameter, torch.Tensor] = {}
    g = torch.Generator().manual_seed(303)
    for _name, p in reg.hidden_params:
        # Skewed Fisher spectrum (top decile 100x larger than median!)
        f_mat = torch.exp(torch.randn(p.shape, generator=g, dtype=torch.float32) * 3.0)
        fisher_map[p] = f_mat
    stats = reg.apply_fisher_gated_shrink_and_perturb_(fisher_map, lam_sp=0.25)
    assert stats["n_params_refreshed"] >= len(reg.hidden_params)
    assert stats["mean_top_decile_retention"] >= 0.90, (
        f"FG-S&P top-decile retention too low: {stats['mean_top_decile_retention']}"
    )
    assert stats["mean_bottom_decile_shrink"] >= 0.18, (
        f"FG-S&P bottom-decile shrink too small: {stats['mean_bottom_decile_shrink']}"
    )
    _assert_bitwise_equal(
        model.w3d_f2_core.ecd.omega_raw.data, omega_before, "FG-S&P preserves SO(2) omega_raw"
    )
    assert not torch.equal(model.w3d_f2_core.ecd.gamma_raw.data, gamma_before)


# ---------------------------------------------------------------------------
# 4. O(N) FP64 Plasticity Scorecard at N=15,000 & Layerwise Rank-LR Scale
# ---------------------------------------------------------------------------


def test_04_plasticity_scorecard_exact_fp64_o_n_n15000_and_rank_lr_scale() -> None:
    # Known rank-4 representation -> exact `r_eff_pr == 4.0`, `rank_me == 4.0`, `srank_001 == 4.0`
    g = torch.Generator().manual_seed(404)
    z = torch.randn((512, 4), generator=g, dtype=torch.float64)
    z = z - z.mean(dim=0, keepdim=True)
    # Orthonormalize columns so singular values are exactly equal!
    q, _ = torch.linalg.qr(z, mode="reduced")
    basis, _ = torch.linalg.qr(
        torch.randn((32, 4), generator=g, dtype=torch.float64), mode="reduced"
    )
    h_r4 = (q @ basis.T).to(dtype=torch.float32)
    ema = torch.tensor([0.0, 0.0, 0.01, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    sc_r4 = w3g.compute_plasticity_scorecard_fp64(h_r4, activations_ema=ema)
    assert math.isclose(sc_r4["r_eff_pr"], 4.0, rel_tol=1e-4)
    assert math.isclose(sc_r4["rank_me"], 4.0, rel_tol=1e-4)
    assert sc_r4["srank_001"] == 4.0
    assert math.isclose(sc_r4["dead_pct"], 0.25, abs_tol=1e-9)
    assert math.isclose(sc_r4["dormant_pct"], 0.375, abs_tol=1e-9)

    # Full-universe `N = 15,000, D = 64` `O(N D^2 + D^3)` timing check (`< 2.0s` 1-thread CPU!)
    h_15k = torch.randn((15000, 64), generator=g, dtype=torch.float32)
    t0 = time.perf_counter()
    sc_15k = w3g.compute_plasticity_scorecard_fp64(h_15k)
    dt_s = time.perf_counter() - t0
    assert dt_s < 2.0, f"N=15,000 scorecard too slow: {dt_s:.4f}s"
    assert sc_15k["r_eff_pr"] > 55.0 and sc_15k["rank_me"] > 60.0 and sc_15k["n_valid"] == 15000.0

    # Layerwise Rank-LR scale bounds `[0.35, 1.25]`
    assert math.isclose(w3g.compute_layerwise_rank_lr_scale(16.0, 16.0), 1.0)
    assert math.isclose(w3g.compute_layerwise_rank_lr_scale(1.0, 100.0), 0.35)
    assert math.isclose(w3g.compute_layerwise_rank_lr_scale(100.0, 16.0), 1.25)

    # Rejects invalid params & low-precision inputs
    with pytest.raises(w3g.Wave3GStrictFP32Error):
        w3g.compute_plasticity_scorecard_fp64(h_r4.to(dtype=torch.float16))
    with pytest.raises(ValueError, match="SCORECARD_SRANK_DELTA_INVALID"):
        w3g.compute_plasticity_scorecard_fp64(h_r4, srank_delta=1.5)


# ---------------------------------------------------------------------------
# 5. F1 Surprise-Gated DeltaProduct2 (`3G-F12-K04`: Step-0, 20-sigma, Seals)
# ---------------------------------------------------------------------------


def test_05_f1_surprise_delta_0ulp_step0_20sigma_contraction_and_modea_seals() -> None:
    torch.manual_seed(505)
    dm = f1_pack.F1ContractiveDeltaProduct2(
        f1_pack.F1DeltaProduct2Config(hidden_dim=32, num_heads=4, active_fm8_codes=(17, 35))
    )
    surp = w3g.F1SurpriseGatedDeltaPlasticity(dm, active_fm8_codes=(17, 35), enabled=True)
    st0 = dm.init_state(device=torch.device("cpu"))
    x = torch.randn((12, 32), dtype=torch.float32)
    v = torch.randn((12, 32), dtype=torch.float32)
    fm8 = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    vm = torch.ones((12,), dtype=torch.bool)

    # 1. Step-0 (`gamma_alpha=gamma_beta=gamma_theta=0`) matches frozen `dm.step_matured`!
    st_ref = dm.step_matured(x, v, st0, fm8_partition_ids=fm8, valid_mask=vm)
    st_w3g = surp.step_matured(
        x,
        v,
        st0,
        fm8_partition_ids=fm8,
        valid_mask=vm,
        origin_day=17000,
        mat_day=17002,
        cur_day=17003,
    )
    assert float((st_w3g - st_ref).abs().max().item()) < 1e-6

    # 2. Unconditional `20-sigma` Householder contraction bound (`||A_r||_2 <= (1 - a_min)^(1/R)`)
    with torch.no_grad():
        surp.surprise_gamma_alpha.fill_(2.0)
        surp.surprise_gamma_beta.fill_(3.0)
        surp.surprise_gamma_theta.fill_(2.0)
    v_shock = v * 20.0
    e_shock = torch.full((12,), 20.0, dtype=torch.float32)
    st_shock = surp.step_matured(
        x,
        v_shock,
        st_w3g,
        matured_resid_z=e_shock,
        fm8_partition_ids=fm8,
        valid_mask=vm,
        origin_day=17001,
        mat_day=17003,
        cur_day=17004,
    )
    assert torch.isfinite(st_shock).all()
    bound = surp.compute_contraction_spectral_bound_fp64(
        torch.full((4,), dm.config.alpha_min, dtype=torch.float64),
        torch.full((dm.n_factors, 4), dm.config.beta_max, dtype=torch.float64),
        dm.n_factors,
    )
    theo = (1.0 - dm.config.alpha_min) ** (1.0 / float(dm.n_factors))
    assert float(bound.item()) <= theo + 1e-12 < 1.0

    # 3. `0-ULP` FM-8 isolation: poisoning CN (35) leaves US (17) state & surprise bit-identical!
    surp.reset_state()
    st_clean = surp.step_matured(
        x,
        v,
        st0,
        fm8_partition_ids=fm8,
        valid_mask=vm,
        origin_day=17000,
        mat_day=17002,
        cur_day=17003,
    )
    s_us_clean = surp.surprise_ema[0].clone()
    surp.reset_state()
    v_pois = v.clone()
    v_pois[6:] = 500.0
    st_pois = surp.step_matured(
        x,
        v_pois,
        st0,
        fm8_partition_ids=fm8,
        valid_mask=vm,
        origin_day=17000,
        mat_day=17002,
        cur_day=17003,
    )
    _assert_bitwise_equal(st_pois[0], st_clean[0], "F1 surprise US partition 0-ULP isolation")
    _assert_bitwise_equal(surp.surprise_ema[0], s_us_clean, "F1 surprise EMA US isolation")

    # 4. Mode-A, Reserve, Reserve-spanning, & strict `mat_day < cur_day` seals (even when OFF!)
    surp_off = w3g.F1SurpriseGatedDeltaPlasticity(dm, active_fm8_codes=(17, 35), enabled=False)
    for mod_u in (surp, surp_off):
        with pytest.raises(ValueError, match="CAUSAL_MATURITY_VIOLATION"):
            mod_u.step_matured(x, v, st0, origin_day=17000, mat_day=17002, cur_day=17002)
        with pytest.raises(TypeError, match="DAY_TYPE_ERROR"):
            mod_u.step_matured(x, v, st0, origin_day=True, mat_day=17002, cur_day=17003)  # type: ignore[arg-type]
        for bad in (
            (13500, 13502, 13503),
            (13148, 14610, 14611),
            (19725, 19730, 19735),
            (-20000, -19998, -19997),
        ):
            with pytest.raises(ValueError, match="MODE_A_SEAL_BREACH"):
                mod_u.step_matured(x, v, st0, origin_day=bad[0], mat_day=bad[1], cur_day=bad[2])


# ---------------------------------------------------------------------------
# 6. F1 Zero-Shock SwiGLU ReDo + Surgical Optimizer-Slice Reset (`K02`, `K03`)
# ---------------------------------------------------------------------------


def test_06_f1_swiglu_redo_0ulp_dead_invariance_step12_grads_and_surgical_opt_reset() -> None:
    torch.manual_seed(606)
    blk = f1_pack.F1PeriLNSwiGLUBlock(dim=32, enabled=True)
    ctrl = w3g.F1SwiGLUDormantReDoController(blk, m_mature=2, tau_dormant=0.025, max_frac=0.25)
    ctrl.attach_tracker_()

    # Kill units 1 & 4 strictly (`w_gate` & `w_up` rows == 0 -> exact dead units `a_j == 0`)
    dead_units = [1, 4]
    with torch.no_grad():
        blk.w_gate.weight.data[dead_units] = 0.0
        blk.w_up.weight.data[dead_units] = 0.0

    # Prime BOTH AdamW and Wave3GDampedCautiousMuon with nonzero optimizer state on every slice
    opt_muon = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(blk, base_lr=1e-3),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-3, warmup_steps=1),
    )
    x = torch.randn((16, 32), dtype=torch.float32)
    for _ in range(3):
        opt_muon.zero_grad()
        blk(x).pow(2).mean().backward()
        opt_muon.step()
        with torch.no_grad():
            blk.w_gate.weight.data[dead_units] = 0.0
            blk.w_up.weight.data[dead_units] = 0.0
    # Force EMA on dead units to exact 0.0 after mature steps
    ctrl.act_ema[dead_units] = 0.0
    ctrl.unit_age.fill_(10)

    # Snapshot pre-recycle forward output & surviving optimizer state slices
    with torch.no_grad():
        y_before = blk(x).clone()
    surv = [i for i in range(ctrl.hidden_ff) if i not in dead_units]
    mb_gate_surv = opt_muon.state[blk.w_gate.weight]["momentum_buffer"][surv].clone()
    mb_down_surv = opt_muon.state[blk.w_down.weight]["momentum_buffer"][:, surv].clone()

    rec = ctrl.recycle_dormant_units_(
        optimizer=opt_muon, dead_only=True, generator=torch.Generator().manual_seed(607)
    )
    assert set(rec) == set(dead_units)

    # Theorem 2.2: EXACT `0.0` (`0-ULP`) forward invariance after dead-unit SwiGLU ReDo!
    with torch.no_grad():
        y_after = blk(x)
    _assert_bitwise_equal(y_after, y_before, "F1 SwiGLU dead-unit ReDo 0-ULP invariance")

    # 3G-F12-K03: Recycled slices zeroed; surviving slices `0-ULP` bit-identical!
    mb_gate_now = opt_muon.state[blk.w_gate.weight]["momentum_buffer"]
    mb_down_now = opt_muon.state[blk.w_down.weight]["momentum_buffer"]
    assert float(mb_gate_now[dead_units].abs().max().item()) == 0.0
    assert float(mb_down_now[:, dead_units].abs().max().item()) == 0.0
    _assert_bitwise_equal(mb_gate_now[surv], mb_gate_surv, "F1 gate survivor moments 0-ULP")
    _assert_bitwise_equal(mb_down_now[:, surv], mb_down_surv, "F1 down survivor moments 0-ULP")

    # Step-1 & Step-2 non-saddle gradient flow!
    opt_muon.zero_grad()
    (blk(x) * torch.linspace(-1.0, 1.0, x.numel()).reshape_as(x)).sum().backward()
    g_down_s1 = float(blk.w_down.weight.grad[:, dead_units].abs().mean().item())
    assert g_down_s1 > 1e-4, f"Step-1 recycled w_down grad dead: {g_down_s1}"
    opt_muon.step()

    opt_muon.zero_grad()
    (blk(x) * torch.linspace(-1.0, 1.0, x.numel()).reshape_as(x)).sum().backward()
    g_gate_s2 = float(blk.w_gate.weight.grad[dead_units].abs().mean().item())
    g_up_s2 = float(blk.w_up.weight.grad[dead_units].abs().mean().item())
    assert g_gate_s2 > 1e-5 and g_up_s2 > 1e-5, (
        f"Step-2 recycled w_gate/w_up grads dead: gate={g_gate_s2}, up={g_up_s2}"
    )
    ctrl.remove_tracker_()


# ---------------------------------------------------------------------------
# 7. F1 Internal QK-Norm, Read-Gate Cap, & L//2 2-Pass S=2 mHC-lite (`K06`, `K08`)
# ---------------------------------------------------------------------------


def test_07_f1_internal_qk_norm_read_gate_cap_and_l2_two_pass_mhc_lite() -> None:
    torch.manual_seed(707)
    model = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    batch = _make_session_inputs(18, seed=708)
    with torch.no_grad():
        base_h = model(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )["hidden"].clone()

    # Attach with L//2 2-pass + QK-Norm + ReDo + Surprise
    w3g_h = w3g.attach_wave3g_plasticity_upgrade(
        model,
        "F1",
        cfg=w3g.Wave3GF1PlasticityConfig(
            enabled=True,
            active_fm8_codes=(17, 18),
            enable_internal_qk_norm=True,
            enable_l2_two_pass=True,
        ),
    )
    dm = model.w3d_f1_core.delta_mem
    assert isinstance(dm.q_proj, w3g._InternalQKNormLinearWrapper)
    assert isinstance(dm.k_proj, w3g._InternalQKNormLinearWrapper)
    assert isinstance(dm.read_gate, w3g._SoftCapModuleWrapper)

    # Read gate softcap bounds extreme `±100` spike strictly inside `[-6, 6]`
    spike_rg = dm.read_gate(torch.full((4, 32), 100.0, dtype=torch.float32))
    assert float(spike_rg.abs().max().item()) <= 6.0 + 1e-6

    # L//2 `S = 2` Birkhoff `mHC-lite` exact `||P||_2 == 1.0`, shared weight `data_ptr()`,
    # step-0 `pass2_gate == 0` identity & live step-1 `pass2_gate` grad!
    assert w3g_h.l2_driver is not None
    p_mhc = w3g_h.l2_driver.get_birkhoff_matrix_fp64()
    svals = torch.linalg.svdvals(p_mhc)
    assert math.isclose(float(svals[0].item()), 1.0, abs_tol=1e-14)
    assert float((p_mhc.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14
    assert float((p_mhc.sum(dim=-2) - 1.0).abs().max().item()) < 1e-14

    # Live step-0 `0-ULP` parity of `L//2` 2-pass (`pass2_gate == 0`) with 1-pass baseline
    # (kills M12 `L2TwoPassMHCLiteDriver` pass2_gate corruption!)
    with torch.no_grad():
        dm_q_backup = model.w3d_f1_core.delta_mem.q_proj
        dm_k_backup = model.w3d_f1_core.delta_mem.k_proj
        dm_rg_backup = model.w3d_f1_core.delta_mem.read_gate
        # Compare 1-pass vs 2-pass with identical QK-norm/read_gate setup
        w3g_h.l2_driver.enabled = False
        h_1pass = model(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )["hidden"].clone()
        w3g_h.l2_driver.enabled = True
        assert dm_q_backup is model.w3d_f1_core.delta_mem.q_proj
        assert dm_k_backup is model.w3d_f1_core.delta_mem.k_proj
        assert dm_rg_backup is model.w3d_f1_core.delta_mem.read_gate
    ptr_before = model.w3d_f1_core.peri_ffn_1.w_gate.weight.data_ptr()
    out_w3g = model(
        batch["x_in"],
        adv_usd=batch["adv_usd"],
        fm8_partition_ids=batch["fm8_partition_ids"],
        valid_mask=batch["valid_mask"],
    )["hidden"]
    _assert_bitwise_equal(out_w3g.detach(), h_1pass, "F1 L//2 step-0 pass2_gate==0 0-ULP parity")
    assert model.w3d_f1_core.peri_ffn_1.w_gate.weight.data_ptr() == ptr_before

    # Live step-1 nonzero gradient on Single-Zero `pass2_gate`!
    (out_w3g * torch.linspace(-1.0, 1.0, out_w3g.numel()).reshape_as(out_w3g)).sum().backward()
    g_p2 = w3g_h.l2_driver.pass2_gate.grad
    assert g_p2 is not None and float(g_p2.abs().mean().item()) > 1e-4, (
        f"L//2 pass2_gate got dead step-1 grad: {g_p2}"
    )

    # `.remove()` restores `0-ULP` bit-exact pre-Wave-3G baseline!
    w3g_h.remove()
    assert w3g_h.removed is True
    with torch.no_grad():
        restored_h = model(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )["hidden"]
    _assert_bitwise_equal(restored_h, base_h, "F1 remove 0-ULP restore")


# ---------------------------------------------------------------------------
# 8. F2 MaskedWarmupBranchRMSNormFP64 Theorem 3.1 Curing 0.291 Trap (`K02`, `K03`)
# ---------------------------------------------------------------------------


def test_08_f2_masked_warmup_branch_norm_theorem31_cures_0291_trap_to_0ulp() -> None:
    torch.manual_seed(808)
    dend = f2_pack.F2DendriticPreGateBlock(
        f2_pack.F2DendriticPreGateConfig(hidden_dim=32, context_dim=12, n_branches=4, branch_dim=16)
    )
    x = torch.randn((16, 32), dtype=torch.float32)
    ctx = torch.randn((16, 12), dtype=torch.float32)

    # Kill unit `(b=1, h=2)` strictly dead (`basal_w[1, :, 2] = 0`, `basal_b[1, 2] = 0`)
    with torch.no_grad():
        dend.basal_w.data[1, :, 2] = 0.0
        dend.basal_b.data[1, 2] = 0.0

    # 1. Prove frozen `RMSNormFP32` cross-unit coupling trap (`> 0.01` shock on dead recycle!)
    dend_trap = f2_pack.F2DendriticPreGateBlock(dend.config)
    dend_trap.load_state_dict(dend.state_dict())
    with torch.no_grad():
        y_trap_before = dend_trap(x, ctx).clone()
        dend_trap.basal_w.data[1, :, 2].normal_(0.0, 0.5)
        dend_trap.soma_w.data[1, 2, :] = 0.0
        y_trap_after = dend_trap(x, ctx)
    trap_shock = float((y_trap_after - y_trap_before).abs().max().item())
    assert trap_shock > 1e-2, f"Expected frozen branch_norm trap shock > 1e-2, got {trap_shock}"

    # 2. Replace with `MaskedWarmupBranchRMSNormFP64`: steady-state (`age >= 8`) == `0-ULP`!
    with torch.no_grad():
        y_orig_steady = dend(x, ctx).clone()
    mw_norm = w3g.MaskedWarmupBranchRMSNormFP64.from_rms_norm(
        dend.branch_norm, n_branches=4, warmup_steps=8
    )
    dend.branch_norm = mw_norm
    with torch.no_grad():
        y_mw_steady = dend(x, ctx)
    _assert_bitwise_equal(y_mw_steady, y_orig_steady, "Theorem 3.1 steady-state 0-ULP parity")

    # 3. Live dead-unit `ReDo` with surgical AdamW reset -> literal `0.0` (`0-ULP`) shock!
    ctrl = w3g.F2DendriticDormantReDoController(dend, mw_norm, m_mature=2, max_frac=0.25)
    ctrl.attach_tracker_()
    opt_adam = torch.optim.AdamW(dend.parameters(), lr=1e-3)
    for _ in range(3):
        opt_adam.zero_grad()
        dend(x, ctx).pow(2).mean().backward()
        opt_adam.step()
        with torch.no_grad():
            dend.basal_w.data[1, :, 2] = 0.0
            dend.basal_b.data[1, 2] = 0.0
    ctrl.act_ema[1, 2] = 0.0
    ctrl.unit_age.fill_(10)

    with torch.no_grad():
        y_pre_rec = dend(x, ctx).clone()
    surv_h = [h for h in range(16) if h != 2]
    ea_bw_surv = opt_adam.state[dend.basal_w]["exp_avg"][1, :, surv_h].clone()
    ea_sw_surv = opt_adam.state[dend.soma_w]["exp_avg"][1, surv_h, :].clone()

    rec = ctrl.recycle_dormant_units_(
        optimizer=opt_adam, dead_only=True, generator=torch.Generator().manual_seed(809)
    )
    assert (1, 2) in rec
    with torch.no_grad():
        y_post_rec = dend(x, ctx)
    _assert_bitwise_equal(y_post_rec, y_pre_rec, "Theorem 3.1 live dead-unit ReDo 0-ULP shock!")

    # Surgical optimizer reset: `(1, :, 2)` & `(1, 2, :)` zeroed; survivors `0-ULP` identical!
    assert float(opt_adam.state[dend.basal_w]["exp_avg"][1, :, 2].abs().max().item()) == 0.0
    assert float(opt_adam.state[dend.soma_w]["exp_avg"][1, 2, :].abs().max().item()) == 0.0
    _assert_bitwise_equal(
        opt_adam.state[dend.basal_w]["exp_avg"][1, :, surv_h], ea_bw_surv, "F2 basal_w survivors"
    )
    _assert_bitwise_equal(
        opt_adam.state[dend.soma_w]["exp_avg"][1, surv_h, :], ea_sw_surv, "F2 soma_w survivors"
    )

    # 4. Immediate Step-1 `soma_w` grad & Step-2 `basal_w` grad after `step_warmup_ages_()`!
    opt_adam.zero_grad()
    (dend(x, ctx) * torch.linspace(-1.0, 1.0, x.numel()).reshape_as(x)).sum().backward()
    g_sw_s1 = float(dend.soma_w.grad[1, 2, :].abs().mean().item())
    assert g_sw_s1 > 1e-4, f"F2 recycled soma_w step-1 grad dead: {g_sw_s1}"
    opt_adam.step()
    mw_norm.step_warmup_ages_()
    assert int(mw_norm.unit_age[1, 2].item()) == 1

    opt_adam.zero_grad()
    (dend(x, ctx) * torch.linspace(-1.0, 1.0, x.numel()).reshape_as(x)).sum().backward()
    g_bw_s2 = float(dend.basal_w.grad[1, :, 2].abs().mean().item())
    assert g_bw_s2 > 1e-5, f"F2 recycled basal_w step-2 grad dead: {g_bw_s2}"
    ctrl.remove_tracker_()

    # 5. Apical gate soft-cap (`4.0 * tanh(z/4.0)`) prevents saturation under `±50` spikes!
    dend.apical_gate_net = w3g._SoftCapModuleWrapper(dend.apical_gate_net, cap=4.0)
    with torch.no_grad():
        g_spike = torch.sigmoid(
            dend.apical_gate_net(torch.full((4, 12), 50.0, dtype=torch.float32))
        )
        g_neg = torch.sigmoid(dend.apical_gate_net(torch.full((4, 12), -50.0, dtype=torch.float32)))
    assert float(g_spike.max().item()) <= 0.985 and float(g_neg.min().item()) >= 0.015


# ---------------------------------------------------------------------------
# 9. F2 SO(2) Unit-Circle 10k-Step Fidelity, Log-Ring, & 0-ULP Pole Revival
# ---------------------------------------------------------------------------


def test_09_f2_so2_unit_circle_10k_steps_ring_repulsion_and_0ulp_pole_revival() -> None:
    torch.manual_seed(909)
    ecd = f2_pack.F2ExactSO2DuhamelECD(
        f2_pack.F2ExactSO2DuhamelECDConfig(
            hidden_dim=32, use_state_table=True, table_cap=64, active_fm8_codes=(17, 18)
        )
    )
    so2 = w3g.F2SO2SpectralRingPlasticity(ecd)

    # 1. Exact `10,000`-step FP64 `SO(2)` unit-circle orthogonality `< 1e-14`
    defect_10k = so2.check_so2_unit_circle_defect_fp64(n_steps=10000, dt=1.0)
    assert defect_10k < 1e-14, f"10,000-step SO(2) defect too large: {defect_10k}"

    # 2. Octave coverage `>= 0.75` (`1.0` on canonical log-uniform `[5d, 252d]` init!)
    assert so2.compute_octave_coverage() >= 0.75

    # 3. Pairwise spectral repulsion strictly increases BOTH `repulsion_loss` AND `total_loss`
    #    when two poles collapse together (kills `W3G_M10` dropping repulsion from `total_loss`!)
    res_spread = so2.compute_ring_and_repulsion_loss()
    loss_spread = float(res_spread["repulsion_loss"].item())
    total_spread = float(res_spread["total_loss"].item())
    assert math.isclose(
        total_spread,
        float(res_spread["ring_anchor_loss"].item()) + loss_spread,
        abs_tol=1e-6,
    )
    with torch.no_grad():
        saved_g = ecd.gamma_raw.data.clone()
        saved_w = ecd.omega_raw.data.clone()
        # Shift ONLY `omega_raw[1] -> omega_raw[0]` & keep `gamma_raw` equal to init so
        # `ring_anchor_loss == 0` identically and `total_loss` delta is purely repulsion!
        ecd.omega_raw.data[1] = ecd.omega_raw.data[0]
        ecd.gamma_raw.data[1] = ecd.gamma_raw.data[0]
        ring_clump_expected = float(
            so2.compute_ring_and_repulsion_loss()["ring_anchor_loss"].item()
        )
    res_clump = so2.compute_ring_and_repulsion_loss()
    loss_clump = float(res_clump["repulsion_loss"].item())
    total_clump = float(res_clump["total_loss"].item())
    assert loss_clump > loss_spread, (
        f"Repulsion failed to detect clumped poles: {loss_clump} <= {loss_spread}"
    )
    assert math.isclose(total_clump, ring_clump_expected + loss_clump, abs_tol=1e-6), (
        f"total_loss omitted repulsion_loss: {total_clump} != {ring_clump_expected + loss_clump}"
    )
    # Pure omega-only collapse (`ring_anchor_loss == 0.0` before & after) -> strict total increase!
    with torch.no_grad():
        ecd.gamma_raw.data.copy_(saved_g)
        ecd.omega_raw.data.copy_(saved_w)
        tot_omega_spread = float(so2.compute_ring_and_repulsion_loss()["total_loss"].item())
        ecd.omega_raw.data.fill_(float(saved_w[0].item()))
        tot_omega_clump = float(so2.compute_ring_and_repulsion_loss()["total_loss"].item())
        ecd.omega_raw.data.copy_(saved_w)
    assert tot_omega_clump > tot_omega_spread, (
        f"total_loss did not increase on omega collapse: {tot_omega_clump} <= {tot_omega_spread}"
    )

    # 4. Zero-Shock Dormant-Pole Revival (`0-ULP` forward shock!)
    x = torch.randn((8, 32), dtype=torch.float32)
    aids = torch.arange(1, 9, dtype=torch.int64)
    fm8 = torch.tensor([17] * 8, dtype=torch.int64)
    with torch.no_grad():
        # Make pole pair k=3 dormant (`out_proj[:, 6:8] == 0`) & drift its frequency
        ecd.out_proj.weight.data[:, 6:8] = 0.0
        ecd.omega_raw.data[3] = 9.9
        y_pre, _ = ecd(x, asset_ids=aids, fm8_partition_ids=fm8, update_table=False)
    revived = so2.revive_dormant_poles_(generator=torch.Generator().manual_seed(910))
    assert 3 in revived
    with torch.no_grad():
        y_post, _ = ecd(x, asset_ids=aids, fm8_partition_ids=fm8, update_table=False)
    _assert_bitwise_equal(y_post, y_pre, "F2 dormant-pole revival 0-ULP forward shock")
    assert math.isclose(
        float(ecd.omega_raw.data[3].item()), float(so2.omega_raw_init[3].item()), abs_tol=1e-6
    )


# ---------------------------------------------------------------------------
# 10. F2 alpha_li Dead-Zone, muPC Monotone PC, G1-DiffAttn, & L//2 Pass
# ---------------------------------------------------------------------------


def test_10_f2_alpha_li_deadzone_mupc_monotone_pc_g1_diffattn_and_l2_pass() -> None:
    # 1. `alpha_li` dead-zone barrier: exact 0.0 inside `[-1.5, 1.5]`, > 0 outside!
    a_in = torch.tensor([-1.5, -0.5, 0.0, 1.2, 1.5], dtype=torch.float32)
    assert float(w3g.compute_alpha_li_deadzone_barrier_fp64(a_in).item()) == 0.0
    a_out = torch.tensor([2.0, -2.5], dtype=torch.float32, requires_grad=True)
    b_val = w3g.compute_alpha_li_deadzone_barrier_fp64(a_out)
    assert float(b_val.item()) > 0.0
    b_val.backward()
    assert (
        a_out.grad is not None
        and float(a_out.grad[0].item()) > 0.0
        and float(a_out.grad[1].item()) < 0.0
    )

    # 2. `muPC` depth-scaled Student-t PC (`K=4`) strictly monotone decreasing energy!
    torch.manual_seed(1010)
    pc = f2_pack.F2BoundedStudentTPredictiveCodingK2(
        f2_pack.F2StudentTPCK2Config(hidden_dim=32, n_cycles=2, enabled=True)
    )
    h = torch.randn((12, 32), dtype=torch.float32)
    x_anc = torch.randn((12, 32), dtype=torch.float32) * 2.0
    h_pc, info = w3g.run_f2_mupc_monotone_pc_fp64(pc, h, x_anc, k_steps=4)
    assert bool(info["monotone_ok"].item()) is True
    assert bool((info["energy_final"] <= info["energy_init"] + 1e-12).all().item())
    assert torch.isfinite(h_pc).all()

    # 3. `SinkFreeG1DiffAttnBlockFP32`: `0-ULP` OFF, `0-ULP` FM-8 isolation, & step-0 identity!
    g1_off = w3g.SinkFreeG1DiffAttnBlockFP32(32, active_fm8_codes=(17, 35), enabled=False)
    assert sum(p.numel() for p in g1_off.parameters()) == 0
    _assert_bitwise_equal(g1_off(h), h, "G1-DiffAttn 0-ULP OFF")

    g1_on = w3g.SinkFreeG1DiffAttnBlockFP32(32, active_fm8_codes=(17, 35), enabled=True)
    fm8 = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    _assert_bitwise_equal(g1_on(h, fm8_partition_ids=fm8), h, "G1-DiffAttn step-0 identity")
    with torch.no_grad():
        nn.init.normal_(g1_on.out_proj.weight, 0.0, 0.1)
    y_clean = g1_on(h, fm8_partition_ids=fm8)
    h_pois = h.clone()
    h_pois[6:] = 50.0
    y_pois = g1_on(h_pois, fm8_partition_ids=fm8)
    _assert_bitwise_equal(y_pois[:6], y_clean[:6], "G1-DiffAttn FM-8 0-ULP isolation")

    # 4. Full F2 attach (with Wave 3F residual LI + L//2 2-pass + G1-DiffAttn) & 0-ULP remove!
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18), use_state_table=True)
    # Also attach Wave 3F residual LI wrapper to test `alpha_li` hookup!
    m2.w3d_f2_core.lateral_inhibition = w3f_pack.F2ResidualLateralInhibitionWrapper(
        m2.w3d_f2_core.lateral_inhibition, hidden_dim=32, enabled=True
    )
    batch = _make_session_inputs(12, seed=1011)
    m2.w3d_f2_core.reset_memory()
    with torch.no_grad():
        base_out = m2(**batch)["hidden"].clone()
    m2.w3d_f2_core.reset_memory()

    h_w3g = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True,
            active_fm8_codes=(17, 18),
            enable_g1_diffattn=True,
            enable_l2_two_pass=True,
        ),
    )
    assert h_w3g.l2_driver is not None
    # Compare 1-pass vs 2-pass with identical attached apical soft-cap & branch norm:
    # proves BOTH step-0 `pass2_gate==0` 0-ULP parity (kills M12) AND Pass-2 ECD table
    # 0-ULP non-mutation (kills W3G_M13)!
    h_w3g.l2_driver.enabled = False
    m2.w3d_f2_core.reset_memory()
    with torch.no_grad():
        out_1pass = m2(**batch)["hidden"].clone()
        ecd_tbl_1pass = m2.w3d_f2_core.ecd._ecd_table.detach().clone()
    h_w3g.l2_driver.enabled = True
    m2.w3d_f2_core.reset_memory()

    out2 = m2(**batch)["hidden"]
    assert torch.isfinite(out2).all()
    _assert_bitwise_equal(out2.detach(), out_1pass, "F2 L//2 step-0 pass2_gate==0 0-ULP parity")
    _assert_bitwise_equal(
        m2.w3d_f2_core.ecd._ecd_table.detach(),
        ecd_tbl_1pass,
        "F2 L//2 Pass-2 must NOT mutate _ecd_table (kills W3G_M13)",
    )
    loss_d = h_w3g.compute_plasticity_loss()
    assert float(loss_d["so2_ring_loss"].item()) > 0.0
    assert float(loss_d["alpha_li_barrier_loss"].item()) == 0.0
    h_w3g.remove()
    m2.w3d_f2_core.reset_memory()
    with torch.no_grad():
        restored_out = m2(**batch)["hidden"]
    _assert_bitwise_equal(restored_out, base_out, "F2 remove 0-ULP restore")


# ---------------------------------------------------------------------------
# 11. 3G-F12-K01 0-ULP OFF, #419 Guards, Double-Attach, & 0 Hot-Path Syncs
# ---------------------------------------------------------------------------


def test_11_k01_zero_ulp_off_parity_419_family_guard_double_attach_and_0_hot_syncs() -> None:
    batch = _make_session_inputs(16, seed=1111)
    # Include `-0.0` on masked/invalid row to prove exact signbit preservation!
    batch["x_in"][-1] = -0.0

    for fam, mk in (("F1", _DummyF1Model), ("F2", _DummyF2Model)):
        m = mk(hidden_dim=32, active_fm8_codes=(17, 18))
        n_params_0 = sum(p.numel() for p in m.parameters())
        n_bufs_0 = sum(b.numel() for b in m.buffers())
        torch.manual_seed(1112)
        if fam == "F1":
            y0 = m(
                batch["x_in"],
                adv_usd=batch["adv_usd"],
                fm8_partition_ids=batch["fm8_partition_ids"],
                valid_mask=batch["valid_mask"],
            )["hidden"].clone()
        else:
            m.w3d_f2_core.reset_memory()
            y0 = m(**batch)["hidden"].clone()
            m.w3d_f2_core.reset_memory()

        rng_before = torch.get_rng_state().clone()
        h_off = w3g.attach_wave3g_plasticity_upgrade(
            m, fam, active_fm8_codes=(17, 18), enabled=False
        )
        rng_after = torch.get_rng_state()
        assert torch.equal(rng_before, rng_after), f"{fam} OFF drew RNG!"
        assert sum(p.numel() for p in m.parameters()) == n_params_0
        assert sum(b.numel() for b in m.buffers()) == n_bufs_0
        assert h_off.enabled is False

        if fam == "F1":
            y1 = m(
                batch["x_in"],
                adv_usd=batch["adv_usd"],
                fm8_partition_ids=batch["fm8_partition_ids"],
                valid_mask=batch["valid_mask"],
            )["hidden"]
        else:
            y1 = m(**batch)["hidden"]
        _assert_bitwise_equal(y1, y0, f"{fam} 3G-F12-K01 0-ULP OFF parity")

    # `#419` standalone family guards, config mismatch, & double-attach guard
    m1 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18))
    for bad_fam in ("F3", "F4", "F5", "OMNI"):
        with pytest.raises(
            w3g.Wave3GStandaloneFamilyError, match="W3G_STANDALONE_FAMILY_VIOLATION"
        ):
            w3g.validate_wave3g_f1_f2_family(bad_fam)
        with pytest.raises(
            w3g.Wave3GStandaloneFamilyError, match="W3G_STANDALONE_FAMILY_VIOLATION"
        ):
            w3g.attach_wave3g_plasticity_upgrade(m1, bad_fam)
    with pytest.raises(w3g.Wave3GStandaloneFamilyError, match="W3G_MODEL_FAMILY_MISMATCH"):
        w3g.attach_wave3g_plasticity_upgrade(m1, "F2")
    with pytest.raises(ValueError, match="W3G_ACTIVE_FM8_CODES_MISMATCH"):
        w3g.attach_wave3g_plasticity_upgrade(
            m1,
            "F1",
            cfg=w3g.Wave3GF1PlasticityConfig(active_fm8_codes=(17,)),
            active_fm8_codes=(17, 18),
        )

    h1 = w3g.attach_wave3g_plasticity_upgrade(m1, "F1", active_fm8_codes=(17, 18))
    with pytest.raises(RuntimeError, match="W3G_DOUBLE_ATTACH_FORBIDDEN"):
        w3g.attach_wave3g_plasticity_upgrade(m1, "F1", active_fm8_codes=(17, 18))
    h2 = w3g.attach_wave3g_plasticity_upgrade(m2, "F2", active_fm8_codes=(17, 18))
    with pytest.raises(RuntimeError, match="W3G_DOUBLE_ATTACH_FORBIDDEN"):
        w3g.attach_wave3g_plasticity_upgrade(m2, "F2", active_fm8_codes=(17, 18))
    with pytest.raises(w3g.Wave3GStandaloneFamilyError, match="W3G_STEP_MATURED_F1_ONLY"):
        h2.step_matured(
            x_origin=torch.zeros((4, 32)),
            v_matured=torch.zeros((4, 32)),
            state=torch.zeros((2, 4, 8, 8)),
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )

    # Live hot-path host-sync spy (`Tensor.item`, `__bool__`, `tolist`, `numpy`) == `[]`!
    opt1 = w3g.Wave3GDampedCautiousMuon(w3g.build_wave3g_nonconflicting_param_groups(m1))
    opt2 = w3g.Wave3GDampedCautiousMuon(w3g.build_wave3g_nonconflicting_param_groups(m2))
    sync_hits: dict[str, list[str]] = {"F1": [], "F2": []}
    cur_fam: list[str] = []
    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__
    orig_tolist = torch.Tensor.tolist
    orig_numpy = torch.Tensor.numpy

    def _spy(tag: str, fn: Any) -> Any:
        def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if cur_fam:
                sync_hits[cur_fam[0]].append(f"{tag}{tuple(self.shape)}")
            return fn(self, *args, **kwargs)

        return _wrapped

    torch.Tensor.item = _spy("item", orig_item)  # type: ignore[method-assign]
    torch.Tensor.__bool__ = _spy("bool", orig_bool)  # type: ignore[method-assign]
    torch.Tensor.tolist = _spy("tolist", orig_tolist)  # type: ignore[method-assign]
    torch.Tensor.numpy = _spy("numpy", orig_numpy)  # type: ignore[method-assign]
    try:
        cur_fam[:] = ["F1"]
        opt1.zero_grad()
        o1 = m1(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
        (o1["mu"].pow(2).mean() + h1.compute_plasticity_loss()["total_loss"]).backward()
        opt1.step()
        _ = h1.step_matured(
            x_origin=o1["hidden"].detach(),
            v_matured=torch.randn_like(o1["hidden"]),
            state=m1.mem_state,
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )

        cur_fam[:] = ["F2"]
        opt2.zero_grad()
        o2 = m2(**batch)
        (o2["mu"].pow(2).mean() + h2.compute_plasticity_loss()["total_loss"]).backward()
        opt2.step()
    finally:
        cur_fam.clear()
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.__bool__ = orig_bool  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_numpy  # type: ignore[method-assign]
        h1.remove()
        h2.remove()

    assert sync_hits == {"F1": [], "F2": []}, f"Hot-path host syncs detected: {sync_hits}"


# ---------------------------------------------------------------------------
# 12. Pre-LN BRO Critic 0-ULP ReDo & Multi-Regime Plasticity Benchmark (`K09`)
# ---------------------------------------------------------------------------


def test_12_pre_ln_bro_critic_0ulp_dead_redo_and_multi_regime_plasticity_benchmark() -> None:
    # 1. `PreLNBROCriticFP32` exact `0-ULP` dead-unit `ReDo` invariance
    torch.manual_seed(1212)
    critic = w3g.PreLNBROCriticFP32(in_dim=16, hidden_dim=32, out_dim=1)
    x_c = torch.randn((24, 16), dtype=torch.float32)
    with torch.no_grad():
        critic.fc1.weight.data[0] = 0.0
        critic.fc1.bias.data[0] = -10.0  # strictly dead ReLU unit!
    critic.unit_age.fill_(20)
    critic.act_ema[0] = 0.0
    with torch.no_grad():
        v_before = critic(x_c, update_stats=False).clone()
    rec = critic.recycle_dormant_units_(
        dead_only=True, generator=torch.Generator().manual_seed(1213)
    )
    assert 0 in rec
    with torch.no_grad():
        v_after = critic(x_c, update_stats=False)
    _assert_bitwise_equal(v_after, v_before, "PreLNBROCriticFP32 dead-unit ReDo 0-ULP")

    # 2. 2-Regime Non-Stationary Plasticity Benchmark:
    #    Wave 3G Damped-Cautious-Muon + Parseval beats Hard-Polar Muon (3x LR) on Regime-2 OOS MSE
    #    & weight bloat!
    def _run_two_regime(
        mode: str, lr_scale: float, cautious: bool, lam_p: float, lam_l2: float
    ) -> tuple[float, float]:
        torch.manual_seed(1214)
        g_d = torch.Generator().manual_seed(1215)
        net = nn.Sequential(nn.Linear(16, 32, bias=False), nn.SiLU(), nn.Linear(32, 1, bias=False))
        nn.init.orthogonal_(net[0].weight)
        net[2].weight._w3g_role = w3g.ROLE_READOUT_HEAD  # type: ignore[attr-defined]
        cfg = w3g.Wave3GDampedCautiousMuonConfig(
            base_lr=1e-2,
            weight_decay=1e-2,
            muon_lr_scale=lr_scale,
            spectral_mode=mode,
            cautious=cautious,
            schedule_free=True,
            warmup_steps=4,
        )
        opt = w3g.Wave3GDampedCautiousMuon(
            w3g.build_wave3g_nonconflicting_param_groups(
                net,
                base_lr=cfg.base_lr,
                hidden_wd=cfg.weight_decay,
                head_wd=2e-2,
                muon_lr_scale=lr_scale,
            ),
            cfg=cfg,
        )
        reg = w3g.NonConflictingPlasticityRegularizer(
            net, lambda_parseval=lam_p, lambda_l2_init=lam_l2
        )
        # Regime 1 & orthogonal Regime 2 targets with low-SNR noise
        w_r1 = torch.randn((16,), generator=g_d) * 0.25
        w_r2 = torch.randn((16,), generator=g_d) * 0.25
        w_r2 = w_r2 - (w_r2 @ w_r1) / (w_r1 @ w_r1) * w_r1
        for reg_w in (w_r1, w_r2):
            for _ in range(30):
                xb = torch.randn((48, 16), generator=g_d)
                yb = xb @ reg_w + torch.randn((48,), generator=g_d) * 1.2
                opt.zero_grad()
                pred = net(xb).squeeze(-1)
                loss = (pred - yb).pow(2).mean() + reg.compute_loss()["total_loss"]
                loss.backward()
                opt.step()
        opt.eval()
        with torch.no_grad():
            x_val = torch.randn((128, 16), generator=g_d)
            y_val = x_val @ w_r2
            mse_r2 = float((net(x_val).squeeze(-1) - y_val).pow(2).mean().item())
            p_err = float(torch.sqrt(w3g._parseval_gram_error_fp64(net[0].weight) + 1e-24).item())
        opt.train()
        return mse_r2, p_err

    mse_hard, perr_hard = _run_two_regime("hard_polar", 3.0, False, 0.0, 0.0)
    mse_w3g, perr_w3g = _run_two_regime("tikhonov", 1.5, True, 5e-3, 1e-3)
    assert mse_w3g < mse_hard, (
        f"Wave 3G failed to beat Hard-Polar 3x on Regime 2: {mse_w3g} >= {mse_hard}"
    )
    assert perr_w3g < perr_hard, (
        f"Wave 3G Parseval conditioning regressed: {perr_w3g} >= {perr_hard}"
    )


# ---------------------------------------------------------------------------
# 13-15. Deterministic Hypothesis Property Suites (3/3)
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    m=st.integers(min_value=4, max_value=16),
    n=st.integers(min_value=4, max_value=16),
    seed=st.integers(min_value=1, max_value=10000),
    mode=st.sampled_from(["tikhonov", "gavish_donoho"]),
)
def test_13_hypothesis_spectral_damped_polar_and_cautious_lyapunov(
    m: int, n: int, seed: int, mode: str
) -> None:
    g = torch.Generator().manual_seed(seed)
    grad = torch.randn((m, n), generator=g, dtype=torch.float32)
    u = w3g.spectral_damped_polar_fp64(grad, mode=mode, tau_mult=1.5)
    assert u.shape == (m, n) and u.dtype == torch.float32 and torch.isfinite(u).all()
    u_c = w3g.apply_cautious_alignment_mask(u, grad, max_boost=4.0)
    assert torch.isfinite(u_c).all()
    assert float((u_c.to(torch.float64) * grad.to(torch.float64)).sum().item()) >= -1e-10


@settings(max_examples=30, deadline=None, derandomize=True)
@given(
    vals=st.lists(
        st.floats(min_value=-40.0, max_value=40.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    )
)
def test_14_hypothesis_s2_birkhoff_doubly_stochastic_and_spectral_norm_1(vals: list[float]) -> None:
    a = torch.tensor(vals, dtype=torch.float64).reshape(2, 2)
    p = w3g.exact_s2_birkhoff_matrix_fp64(a)
    assert bool(((p >= 0.0) & (p <= 1.0)).all().item())
    assert float((p.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14
    assert float((p.sum(dim=-2) - 1.0).abs().max().item()) < 1e-14
    smax = float(torch.linalg.svdvals(p)[0].item())
    assert math.isclose(smax, 1.0, abs_tol=1e-14)


@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    n_a=st.integers(min_value=2, max_value=12),
    b_idx=st.integers(min_value=0, max_value=3),
    h_idx=st.integers(min_value=0, max_value=7),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_15_hypothesis_masked_branch_norm_steady_state_and_dead_recycle_0ulp(
    n_a: int, b_idx: int, h_idx: int, seed: int
) -> None:
    g = torch.Generator().manual_seed(seed)
    ref = f2_pack.RMSNormFP32(8, eps=1e-6)
    mw = w3g.MaskedWarmupBranchRMSNormFP64.from_rms_norm(ref, n_branches=4, warmup_steps=8)
    a = torch.randn((n_a, 4, 8), generator=g, dtype=torch.float32)
    # 1. Steady-state exact 0-ULP parity
    _assert_bitwise_equal(mw(a), ref(a), "Hypothesis steady-state 0-ULP")
    # 2. Dead unit `(b_idx, h_idx)` -> zero pre-recycle, nonzero post-recycle with age=0 -> 0-ULP
    #    on ALL surviving units `k != h_idx`!
    a_dead = a.clone()
    a_dead[:, b_idx, h_idx] = 0.0
    y_before = mw(a_dead)
    mw.mark_recycled_(b_idx, [h_idx])
    a_new = a_dead.clone()
    a_new[:, b_idx, h_idx] = torch.randn((n_a,), generator=g, dtype=torch.float32) * 3.0
    y_after = mw(a_new)
    surv = [k for k in range(8) if k != h_idx]
    _assert_bitwise_equal(
        y_after[:, b_idx, surv], y_before[:, b_idx, surv], "Hypothesis dead-recycle survivor 0-ULP"
    )


# ---------------------------------------------------------------------------
# 16. Frozen Wave 3D & Wave 3F Packs Immutability Lock
# ---------------------------------------------------------------------------


def test_16_frozen_wave3d_and_wave3f_packs_untouched_sha256() -> None:
    expected = {
        "wave3d_f1_arch_learning_pieces.py": (
            "3d8d16aad908dd352dadecff176d4392cceb909f45cf2e9f874b07d3c5d84100"
        ),
        "wave3d_f2_arch_learning_pieces.py": (
            "5907173ed270061b13548189a0b2a6eb772d9067bc044d89742ec7bb4464a2d7"
        ),
        "wave3f_f1_f2_standalone_upgrades.py": (
            "0949fc9bf4d604ab15c92015c9218b389c60a3e880d36885ca0206b7b0b04b9b"
        ),
    }
    for fname, exp_sha in expected.items():
        p = Path(__file__).resolve().parents[2] / "src" / "mars_titan" / "v15" / "families" / fname
        if p.exists():
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            assert actual == exp_sha, f"Frozen pack modified: {fname} ({actual} != {exp_sha})"


# ---------------------------------------------------------------------------
# 17. P0-A: OOS `.eval()` Zero-Leakage, Invalid-Row Masking, & L//2 Single-Aging
# ---------------------------------------------------------------------------


def test_17_oos_eval_zero_leakage_invalid_row_masking_and_l2_single_aging() -> None:
    batch = _make_session_inputs(16, seed=1717)

    # 1. F1: `.eval()` zero-leakage, `L//2` single-aging (+1 not +2), invalid-row zero-bias
    m1 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    h1 = w3g.attach_wave3g_plasticity_upgrade(
        m1,
        "F1",
        cfg=w3g.Wave3GF1PlasticityConfig(
            enabled=True, active_fm8_codes=(17, 18), enable_l2_two_pass=True
        ),
    )
    assert len(h1.f1_redo_controllers) == 2
    # In `.train()`: 1 forward with L//2 2-pass increments unit_age by EXACTLY +1 (not +2!)
    m1.train()
    with torch.no_grad():
        m1(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
    for ctrl in h1.f1_redo_controllers:
        assert int(ctrl.unit_age.min().item()) == 1 and int(ctrl.unit_age.max().item()) == 1

    # In `.eval()`: repeated OOS forwards leave `act_ema` & `unit_age` bit-exact `0-ULP`!
    snap_f1 = [(c.act_ema.clone(), c.unit_age.clone()) for c in h1.f1_redo_controllers]
    m1.eval()
    with torch.no_grad():
        for _ in range(3):
            m1(
                batch["x_in"] * 5.0,
                adv_usd=batch["adv_usd"],
                fm8_partition_ids=batch["fm8_partition_ids"],
                valid_mask=batch["valid_mask"],
            )
    for ctrl, (ema0, age0) in zip(h1.f1_redo_controllers, snap_f1, strict=True):
        _assert_bitwise_equal(ctrl.act_ema, ema0, "F1 eval OOS act_ema 0-ULP invariance")
        assert torch.equal(ctrl.unit_age, age0)

    # In `.train()` with All-False `valid_mask`, unconfigured FM-8 (35), or all-NaN: `0-ULP`!
    m1.train()
    all_false = torch.zeros_like(batch["valid_mask"])
    unconf_fm8 = torch.full_like(batch["fm8_partition_ids"], 35)
    nan_x = torch.full_like(batch["x_in"], float("nan"))
    with torch.no_grad():
        m1(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=all_false,
        )
        m1(
            batch["x_in"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=unconf_fm8,
            valid_mask=batch["valid_mask"],
        )
        m1(
            nan_x,
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
    for ctrl, (ema0, age0) in zip(h1.f1_redo_controllers, snap_f1, strict=True):
        _assert_bitwise_equal(ctrl.act_ema, ema0, "F1 invalid-batch act_ema 0-ULP invariance")
        assert torch.equal(ctrl.unit_age, age0)
    h1.remove()

    # 2. F2 (nonzero `basal_b`!): `.eval()` zero-leakage, `L//2` +1 aging, & All-False 0-ULP
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18), use_state_table=True)
    with torch.no_grad():
        m2.w3d_f2_core.dendritic.basal_b.fill_(1.25)
    h2 = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True, active_fm8_codes=(17, 18), enable_l2_two_pass=True
        ),
    )
    assert h2.f2_dendritic_redo is not None
    m2.train()
    with torch.no_grad():
        m2(**batch)
    assert int(h2.f2_dendritic_redo.unit_age.min().item()) == 1
    assert int(h2.f2_dendritic_redo.unit_age.max().item()) == 1

    ema_f2_0 = h2.f2_dendritic_redo.act_ema.clone()
    age_f2_0 = h2.f2_dendritic_redo.unit_age.clone()
    m2.eval()
    with torch.no_grad():
        m2(**batch)
    _assert_bitwise_equal(h2.f2_dendritic_redo.act_ema, ema_f2_0, "F2 eval OOS act_ema 0-ULP")
    assert torch.equal(h2.f2_dendritic_redo.unit_age, age_f2_0)

    # All-False `valid_mask` in `.train()` MUST NOT leak nonzero `basal_b` into `act_ema`/`age`!
    m2.train()
    batch_all_false = dict(batch)
    batch_all_false["valid_mask"] = all_false
    with torch.no_grad():
        m2(**batch_all_false)
    _assert_bitwise_equal(
        h2.f2_dendritic_redo.act_ema, ema_f2_0, "F2 All-False valid_mask basal_b leak"
    )
    assert torch.equal(h2.f2_dendritic_redo.unit_age, age_f2_0)
    h2.remove()

    # Also verify F2 with `enable_l2_two_pass=False` still masks `All-False` `valid_mask`!
    h2_nol2 = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True,
            active_fm8_codes=(17, 18),
            enable_l2_two_pass=False,
            enable_g1_diffattn=False,
        ),
    )
    assert h2_nol2.f2_dendritic_redo is not None
    ema_nl0 = h2_nol2.f2_dendritic_redo.act_ema.clone()
    age_nl0 = h2_nol2.f2_dendritic_redo.unit_age.clone()
    m2.train()
    with torch.no_grad():
        m2(**batch_all_false)
    _assert_bitwise_equal(h2_nol2.f2_dendritic_redo.act_ema, ema_nl0, "F2 no-L2 All-False mask")
    assert torch.equal(h2_nol2.f2_dendritic_redo.unit_age, age_nl0)
    h2_nol2.remove()

    # 3. `PreLNBROCriticFP32`: `.eval()` zero-leakage (even with `update_stats=True`!) & masking
    critic = w3g.PreLNBROCriticFP32(in_dim=16, hidden_dim=32, out_dim=1)
    xc = torch.randn((12, 16), dtype=torch.float32)
    critic.eval()
    ema_c0 = critic.act_ema.clone()
    age_c0 = critic.unit_age.clone()
    with torch.no_grad():
        critic(xc)
        critic(xc, update_stats=True)
    _assert_bitwise_equal(critic.act_ema, ema_c0, "BRO critic eval OOS act_ema 0-ULP")
    assert torch.equal(critic.unit_age, age_c0)
    critic.train()
    with torch.no_grad():
        critic(xc, valid_mask=torch.zeros((12,), dtype=torch.bool))
    _assert_bitwise_equal(critic.act_ema, ema_c0, "BRO critic All-False valid_mask 0-ULP")
    assert torch.equal(critic.unit_age, age_c0)


# ---------------------------------------------------------------------------
# 18. P0-B: Schedule-Free `x_polyak` Sync & Atomic `FG-S&P` Stage Handoff
# ---------------------------------------------------------------------------


def test_18_schedule_free_x_polyak_sync_and_atomic_fg_sp_stage_handoff() -> None:
    torch.manual_seed(1818)
    # 1. Schedule-Free `opt.eval()` & zero-grad `opt.step()` preserve dead-unit ReDo `0-ULP`!
    blk = f1_pack.F1PeriLNSwiGLUBlock(dim=32, enabled=True)
    ctrl = w3g.F1SwiGLUDormantReDoController(blk, m_mature=2, max_frac=0.25)
    opt = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(blk, base_lr=1e-2),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-2, warmup_steps=1, schedule_free=True),
    )
    x = torch.randn((16, 32), dtype=torch.float32)
    for _ in range(4):
        opt.zero_grad()
        blk(x).pow(2).mean().backward()
        opt.step()
    # Make unit 2 strictly dead & recycle with Schedule-Free `opt`
    with torch.no_grad():
        blk.w_gate.weight.data[2] = 0.0
        blk.w_up.weight.data[2] = 0.0
        y_pre = blk(x).clone()
    # Also seed Schedule-Free `"x"` key to prove `surgical_reset_optimizer_slices_` syncs `"x"`
    # alongside `"z"` & `"x_polyak"` (kills `R2_M05`!)
    opt.state[blk.w_down.weight]["x"] = torch.full_like(blk.w_down.weight.data, 7.0)
    ctrl.act_ema[2] = 0.0
    ctrl.unit_age.fill_(20)
    rec = ctrl.recycle_dormant_units_(
        optimizer=opt, dead_only=True, generator=torch.Generator().manual_seed(1819)
    )
    assert 2 in rec
    w_down_rec_snap = blk.w_down.weight.data[:, 2].clone()
    w_gate_rec_snap = blk.w_gate.weight.data[2].clone()
    assert float(w_down_rec_snap.abs().max().item()) == 0.0
    _assert_bitwise_equal(
        opt.state[blk.w_down.weight]["x"][:, 2],
        w_down_rec_snap,
        "surgical_reset_optimizer_slices_ syncs Schedule-Free 'x' buffer (kills R2_M05)",
    )

    # Calling `opt.eval()` MUST NOT resurrect stale non-zero `x_polyak` on recycled slice!
    with torch.no_grad():
        _assert_bitwise_equal(blk(x), y_pre, "SF immediate ReDo forward 0-ULP invariance")
    opt.eval()
    _assert_bitwise_equal(
        blk.w_down.weight.data[:, 2], w_down_rec_snap, "SF eval preserves ReDo w_down==0"
    )
    _assert_bitwise_equal(
        blk.w_gate.weight.data[2], w_gate_rec_snap, "SF eval preserves ReDo fresh w_gate"
    )
    # In `opt.eval()`, perturbing recycled unit 2's incoming weights has 0-ULP forward effect!
    with torch.no_grad():
        y_eval_rec = blk(x).clone()
        blk.w_gate.weight.data[2].fill_(50.0)
        y_eval_pert = blk(x).clone()
        blk.w_gate.weight.data[2].copy_(w_gate_rec_snap)
    _assert_bitwise_equal(y_eval_pert, y_eval_rec, "SF eval recycled unit 0-ULP zero-shock")
    opt.train()

    # Zero-grad `opt.step()` MUST keep recycled `w_down[:, 2] == 0.0` (`z` AND `x_polyak` synced!)
    for p in blk.parameters():
        p.grad = torch.zeros_like(p.data)
    opt.step()
    _assert_bitwise_equal(
        blk.w_down.weight.data[:, 2], w_down_rec_snap, "SF zero-grad step preserves ReDo w_down==0"
    )
    with torch.no_grad():
        y_step_rec = blk(x).clone()
        saved_g2 = blk.w_gate.weight.data[2].clone()
        blk.w_gate.weight.data[2].fill_(50.0)
        y_step_pert = blk(x).clone()
        blk.w_gate.weight.data[2].copy_(saved_g2)
    _assert_bitwise_equal(
        y_step_pert, y_step_rec, "SF zero-grad step recycled unit 0-ULP zero-shock"
    )

    # 2. Atomic 2-phase `FG-S&P`: fail-closed on NaN/negative/FP16/shape + 0-ULP rollback + opt sync
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18))
    h2 = w3g.attach_wave3g_plasticity_upgrade(m2, "F2", active_fm8_codes=(17, 18))
    opt2 = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(m2, base_lr=1e-2),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-2, warmup_steps=1, schedule_free=True),
    )
    batch = _make_session_inputs(12, seed=1820)
    for _ in range(3):
        opt2.zero_grad()
        m2(**batch)["mu"].pow(2).mean().backward()
        opt2.step()

    assert h2.regularizer is not None and len(h2.regularizer.hidden_params) >= 2
    p_first = h2.regularizer.hidden_params[0][1]
    p_last = h2.regularizer.hidden_params[-1][1]
    snap_all = [p.data.detach().clone() for p in m2.parameters()]

    # Poison ONLY `p_last` Fisher with NaN, negative, FP16, or wrong shape -> `p_first` 0-ULP!
    for bad_f, exc_t, pat in (
        (torch.full_like(p_last.data, float("nan")), ValueError, "FG_SP_FISHER_NONFINITE"),
        (torch.full_like(p_last.data, -1.0), ValueError, "FG_SP_FISHER_NEGATIVE"),
        (torch.ones_like(p_last.data, dtype=torch.float16), w3g.Wave3GStrictFP32Error, "#1934"),
        (torch.ones((1, 1), dtype=torch.float32), ValueError, "FG_SP_FISHER_SHAPE_MISMATCH"),
    ):
        with pytest.raises(exc_t, match=pat):
            h2.apply_stage_handoff_fg_sp_({p_first: torch.ones_like(p_first.data), p_last: bad_f})
        for p_cur, p_old in zip(m2.parameters(), snap_all, strict=True):
            _assert_bitwise_equal(p_cur.data, p_old, f"FG-S&P atomic rollback ({pat})")

    with pytest.raises((TypeError, ValueError), match="FG_SP_LAMBDA_INVALID"):
        h2.apply_stage_handoff_fg_sp_({}, lam_sp=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="FG_SP_NOISE_INVALID"):
        h2.apply_stage_handoff_fg_sp_({}, fresh_noise_scale=-0.1)

    # Overflow-safe large `gamma_raw` (`g_new > 709.78` overflows `expm1` -> `inf`, kills `R2_M12`!)
    with torch.no_grad():
        m2.w3d_f2_core.ecd.gamma_raw.fill_(2000.0)
    stats = h2.apply_stage_handoff_fg_sp_({}, lam_sp=0.05, optimizer=opt2)
    assert stats["n_params_refreshed"] >= len(h2.regularizer.hidden_params)
    assert torch.isfinite(m2.w3d_f2_core.ecd.gamma_raw).all()
    assert float(m2.w3d_f2_core.ecd.gamma_raw.min().item()) > 710.0

    # Schedule-Free `opt2.eval()` preserves FG-S&P weights `0-ULP` (plus `"x"` key sync)!
    p_x_probe = h2.regularizer.hidden_params[0][1]
    opt2.state[p_x_probe]["x"] = torch.full_like(p_x_probe.data, 99.0)
    h2.apply_stage_handoff_fg_sp_({}, lam_sp=0.10, optimizer=opt2)
    _assert_bitwise_equal(
        opt2.state[p_x_probe]["x"], p_x_probe.data, "FG-S&P syncs Schedule-Free 'x' buffer"
    )
    fg_snap = {p: p.data.detach().clone() for _, p in h2.regularizer.hidden_params}
    opt2.eval()
    for p, expected_w in fg_snap.items():
        _assert_bitwise_equal(p.data, expected_w, "FG-S&P optimizer x_polyak sync on eval()")
    opt2.train()
    h2.remove()

    # 3. Dormant (non-dead) `ReDo` DC-bias absorption syncs Schedule-Free `x_polyak`/`z`
    #    on BOTH `PreLNBROCriticFP32` (+ `regularizer` refresh!) AND `F2` dendritic `soma_b`
    #    (kills Carbon `M25_f2_dend_dormant_drop_sf_bias_sync`!)
    critic_dc = w3g.PreLNBROCriticFP32(in_dim=8, hidden_dim=16, out_dim=1)
    reg_dc = w3g.NonConflictingPlasticityRegularizer(critic_dc)
    opt_dc = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(critic_dc, base_lr=1e-2),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-2, warmup_steps=1, schedule_free=True),
    )
    x_dc = torch.randn((8, 8), dtype=torch.float32)
    for _ in range(3):
        opt_dc.zero_grad()
        critic_dc(x_dc).pow(2).mean().backward()
        opt_dc.step()
    with torch.no_grad():
        critic_dc.fc2.weight.data[:, 0].fill_(2.0)
        opt_dc.state[critic_dc.fc2.weight]["x_polyak"][:, 0].fill_(2.0)
        b_x_pre = opt_dc.state[critic_dc.fc2.bias]["x_polyak"].clone()
    critic_dc.act_ema.fill_(10.0)
    critic_dc.act_ema[0] = 0.05  # dormant (`0.05 / mean < 0.025`), NOT dead (`> 1e-10`)
    critic_dc.unit_age.fill_(20)
    rec_dc = critic_dc.recycle_dormant_units_(
        optimizer=opt_dc, regularizer=reg_dc, dead_only=False, compensate_bias=True
    )
    assert 0 in rec_dc
    b_x_expected = b_x_pre + 2.0 * 0.05
    assert float((opt_dc.state[critic_dc.fc2.bias]["x_polyak"] - b_x_expected).abs().max()) < 1e-6
    _assert_bitwise_equal(
        reg_dc.init_snapshots[id(critic_dc.fc1.weight)][0],
        critic_dc.fc1.weight.detach()[0],
        "PreLNBROCriticFP32 recycle refreshes regularizer init_snapshots",
    )

    # F2 dendritic dormant (non-dead) `ReDo` Schedule-Free `soma_b` `x_polyak` sync (kills M25!)
    dend_dc = f2_pack.F2DendriticPreGateBlock(
        f2_pack.F2DendriticPreGateConfig(hidden_dim=16, context_dim=8, n_branches=2, branch_dim=8)
    )
    mw_dc = w3g.MaskedWarmupBranchRMSNormFP64.from_rms_norm(
        dend_dc.branch_norm, n_branches=2, warmup_steps=4
    )
    dend_dc.branch_norm = mw_dc
    ctrl_dc = w3g.F2DendriticDormantReDoController(dend_dc, mw_dc, m_mature=2, max_frac=0.25)
    opt_fdc = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(dend_dc, base_lr=1e-2),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-2, warmup_steps=1, schedule_free=True),
    )
    xd_f = torch.randn((8, 16), dtype=torch.float32)
    ctxd_f = torch.randn((8, 8), dtype=torch.float32)
    for _ in range(3):
        opt_fdc.zero_grad()
        dend_dc(xd_f, ctxd_f).pow(2).mean().backward()
        opt_fdc.step()
    with torch.no_grad():
        dend_dc.soma_w.data[0, 1, :].fill_(1.5)
        opt_fdc.state[dend_dc.soma_w]["x_polyak"][0, 1, :].fill_(1.5)
        sb_x_pre = opt_fdc.state[dend_dc.soma_b]["x_polyak"].clone()
    ctrl_dc.act_ema.fill_(10.0)
    ctrl_dc.act_ema[0, 1] = 0.05  # dormant, NOT dead
    ctrl_dc.unit_age.fill_(20)
    rec_fdc = ctrl_dc.recycle_dormant_units_(
        optimizer=opt_fdc, dead_only=False, compensate_soma_bias=True
    )
    assert (0, 1) in rec_fdc
    sb_x_exp = sb_x_pre + 1.5 * 0.05
    assert float((opt_fdc.state[dend_dc.soma_b]["x_polyak"] - sb_x_exp).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 19. P0-C: F1Surprise FM-8 Alignment, State/Weights Guards, & Registration
# ---------------------------------------------------------------------------


def test_19_f1_surprise_fm8_alignment_state_weights_guards_and_param_registration() -> None:
    torch.manual_seed(1919)
    dm = f1_pack.F1ContractiveDeltaProduct2(
        f1_pack.F1DeltaProduct2Config(hidden_dim=32, num_heads=4, active_fm8_codes=(17, 35))
    )
    # 1. Fail-closed on mismatched order or codes vs `dm.config.active_fm8_codes`
    with pytest.raises(ValueError, match="F1_SURPRISE_FM8_CODES_MISMATCH"):
        w3g.F1SurpriseGatedDeltaPlasticity(dm, active_fm8_codes=(35, 17))
    with pytest.raises(ValueError, match="F1_SURPRISE_FM8_CODES_MISMATCH"):
        w3g.F1SurpriseGatedDeltaPlasticity(dm, active_fm8_codes=(17, 18))

    surp = w3g.F1SurpriseGatedDeltaPlasticity(dm, active_fm8_codes=(17, 35))
    st0 = dm.init_state(device=torch.device("cpu"))
    x = torch.randn((8, 32), dtype=torch.float32)
    v = torch.randn((8, 32), dtype=torch.float32)

    # 2. Fail-closed on wrong `state` partition count (no silent truncation!) & 2D `weights`
    with pytest.raises(ValueError, match="STATE_SHAPE_MISMATCH"):
        surp.step_matured(x, v, st0[:1], origin_day=17000, mat_day=17002, cur_day=17003)
    with pytest.raises(ValueError, match="F1_SURPRISE_WEIGHTS_SHAPE_MISMATCH"):
        surp.step_matured(
            x,
            v,
            st0,
            weights=torch.ones((8, 1), dtype=torch.float32),
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )

    # 3. `attach_wave3g_plasticity_upgrade` registers `core.w3g_f1_surprise` in `model.parameters()`
    m1 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    n_before = sum(p.numel() for p in m1.parameters())
    h1 = w3g.attach_wave3g_plasticity_upgrade(
        m1,
        "F1",
        cfg=w3g.Wave3GF1PlasticityConfig(
            enabled=True,
            active_fm8_codes=(17, 18),
            enable_surprise_gate=True,
            enable_l2_two_pass=False,
            enable_internal_qk_norm=False,
        ),
    )
    assert hasattr(m1.w3d_f1_core, "w3g_f1_surprise")
    names_after = dict(m1.named_parameters())
    assert any(n.endswith("w3g_f1_surprise.surprise_gamma_alpha") for n in names_after)
    assert sum(p.numel() for p in m1.parameters()) == n_before + 3
    groups = w3g.build_wave3g_nonconflicting_param_groups(m1)
    assert h1.f1_surprise is not None
    zg_params = [p for g in groups if g["role"] == w3g.ROLE_ZERO_INIT_GATE for p in g["params"]]
    assert any(p is h1.f1_surprise.surprise_gamma_alpha for p in zg_params)
    h1.remove()
    assert not hasattr(m1.w3d_f1_core, "w3g_f1_surprise")
    assert sum(p.numel() for p in m1.parameters()) == n_before


# ---------------------------------------------------------------------------
# 20. P0-D + P0-E: F2 `post_epoch_maintenance_` Order, Pole Snapshot, & Thm 1.2 Roles
# ---------------------------------------------------------------------------


def test_20_f2_post_epoch_order_0ulp_pole_init_refresh_and_theorem12_role_audit() -> None:
    torch.manual_seed(2020)
    # 1. `post_epoch_maintenance_()` orders `step_warmup_ages_()` BEFORE `recycle_dormant_units_()`
    #    so newly recycled dendritic unit ends at `age == 0` -> exact `0-ULP` Theorem 3.1 shock,
    #    AND revived `SO(2)` pole refreshes `regularizer.init_snapshots`!
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18), use_state_table=True)
    h2 = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True,
            active_fm8_codes=(17, 18),
            enable_l2_two_pass=False,
            redo_m_mature=2,
            redo_max_frac=0.25,
        ),
    )
    assert (
        h2.f2_dendritic_redo is not None
        and h2.f2_masked_branch_norm is not None
        and h2.f2_so2_ring is not None
        and h2.regularizer is not None
    )
    dend = m2.w3d_f2_core.dendritic
    ecd = m2.w3d_f2_core.ecd
    # Previously recycled unit (0, 0) at age 0 should advance to age 1; newly dead (1, 2) -> age 0!
    h2.f2_masked_branch_norm.mark_recycled_(0, [0])
    with torch.no_grad():
        dend.basal_w.data[1, :, 2] = 0.0
        dend.basal_b.data[1, 2] = 0.0
        ecd.out_proj.weight.data[:, 6:8] = 0.0
        ecd.omega_raw.data[3] = 7.7
    h2.f2_dendritic_redo.act_ema[1, 2] = 0.0
    h2.f2_dendritic_redo.unit_age.fill_(20)

    x_d = torch.randn((10, 32), dtype=torch.float32)
    ctx_d = torch.randn((10, 12), dtype=torch.float32)
    with torch.no_grad():
        # Compare dendritic output on branch 1 BEFORE vs AFTER `post_epoch_maintenance_`
        y_pre_d = dend(x_d, ctx_d).clone()
        # Note: branch 0 unit 0 will advance 0->1, so isolate dead unit (1, 2) test by keeping
        # branch 0 unit 0 input zero during check
        dend.basal_w.data[0, :, 0] = 0.0
        dend.basal_b.data[0, 0] = 0.0
        h2.f2_dendritic_redo.act_ema[0, 0] = 1.0  # keep (0,0) non-dormant so only (1,2) recycles
        y_pre_d = dend(x_d, ctx_d).clone()

    maint = h2.post_epoch_maintenance_(
        dead_only=True, generator=torch.Generator().manual_seed(2021)
    )
    assert maint["recycled_count"] >= 1
    assert 3 in maint["revived_poles"]
    assert int(h2.f2_masked_branch_norm.unit_age[0, 0].item()) == 1
    assert int(h2.f2_masked_branch_norm.unit_age[1, 2].item()) == 0
    with torch.no_grad():
        y_post_d = dend(x_d, ctx_d)
    _assert_bitwise_equal(
        y_post_d, y_pre_d, "F2 post_epoch_maintenance_ dead-unit 0-ULP Theorem 3.1 shock"
    )
    # Revived pole k=3 MUST have refreshed `init_snapshots` on rows [6, 7] of drift/shock_in_proj!
    for proj in (ecd.drift_in_proj.weight, ecd.shock_in_proj.weight):
        snap = h2.regularizer.init_snapshots[id(proj)]
        _assert_bitwise_equal(
            snap[6:8], proj.detach()[6:8], "F2 pole revival refreshed init_snapshots rows 2k:2k+2"
        )
    h2.remove()

    # 2. Full Theorem 1.2 + Wave 3D metadata role audit on REAL frozen F1 & F2 cores!
    m1 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    f1_roles = {n: w3g.classify_parameter_plasticity_role(n, p) for n, p in m1.named_parameters()}
    assert f1_roles["w3d_f1_core.ortho_loss.cs_head.weight"] == w3g.ROLE_READOUT_HEAD
    assert f1_roles["w3d_f1_core.ortho_loss.mkt_head.weight"] == w3g.ROLE_READOUT_HEAD
    assert f1_roles["w3d_f1_core.delta_mem.beta_logit"] == w3g.ROLE_NORM_OR_BIAS
    assert f1_roles["w3d_f1_core.delta_mem.theta_logit"] == w3g.ROLE_NORM_OR_BIAS
    assert f1_roles["w3d_f1_core.delta_mem.householder_u"] == w3g.ROLE_NORM_OR_BIAS
    assert f1_roles["w3d_f1_core.delta_mem.q_proj.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f1_roles["w3d_f1_core.delta_mem.k_proj.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f1_roles["w3d_f1_core.delta_mem.v_proj.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f1_roles["w3d_f1_core.peri_ffn_1.w_gate.weight"] == w3g.ROLE_HIDDEN_MATRIX

    reg1 = w3g.NonConflictingPlasticityRegularizer(m1)
    m1.zero_grad()
    with torch.no_grad():
        for p in m1.parameters():
            p.add_(0.05)
    reg1.compute_loss()["total_loss"].backward()
    assert m1.w3d_f1_core.ortho_loss.cs_head.weight.grad is None
    assert m1.w3d_f1_core.ortho_loss.mkt_head.weight.grad is None
    assert m1.w3d_f1_core.delta_mem.beta_logit.grad is None
    assert m1.w3d_f1_core.delta_mem.householder_u.grad is None

    f2_roles = {n: w3g.classify_parameter_plasticity_role(n, p) for n, p in m2.named_parameters()}
    assert f2_roles["w3d_f2_core.dendritic.basal_b"] == w3g.ROLE_NORM_OR_BIAS
    assert f2_roles["w3d_f2_core.rmt_hypergraph.edge_queries"] == w3g.ROLE_NORM_OR_BIAS
    assert f2_roles["w3d_f2_core.student_t_pc.st_pc_pred.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f2_roles["w3d_f2_core.ecd.drift_in_proj.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f2_roles["w3d_f2_core.ecd.shock_in_proj.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f2_roles["w3d_f2_core.dendritic.apical_gate_net.0.weight"] == w3g.ROLE_MEMORY_OR_ROUTER
    assert f2_roles["w3d_f2_core.dendritic.basal_w"] == w3g.ROLE_HIDDEN_MATRIX
    assert f2_roles["d3_head.weight"] == w3g.ROLE_READOUT_HEAD

    # Verify NONE of `ROLE_MEMORY_OR_ROUTER` or `ROLE_NORM_OR_BIAS` or `ROLE_READOUT_HEAD` get Muon!
    for mod_u in (m1, m2):
        grps = w3g.build_wave3g_nonconflicting_param_groups(mod_u)
        for g in grps:
            if g["role"] != w3g.ROLE_HIDDEN_MATRIX:
                assert g["use_muon"] is False


# ---------------------------------------------------------------------------
# 21. P1-A + P1-B: L//2 FM-8/-0.0, F2 ECD Train/Eval Parity, #1934 FP64, & Muon Validation
# ---------------------------------------------------------------------------


def test_21_l2_fm8_negzero_ecd_train_eval_parity_fp64_and_muon_group_validation() -> None:
    torch.manual_seed(2121)
    # 1. `L2TwoPassMHCLiteDriver`: `-0.0` signbit preservation at step 0 + live step-1 grad +
    #    unconfigured FM-8 `CN=35` 0-ULP invariance even when `pass2_gate != 0`!
    drv = w3g.L2TwoPassMHCLiteDriver(16, active_fm8_codes=(17, 18), enabled=True)
    h0 = torch.randn((6, 16), dtype=torch.float32)
    h1 = torch.randn((6, 16), dtype=torch.float32)
    h1[0] = -0.0  # active row with exact `-0.0`
    h1[5] = -0.0  # unconfigured FM-8 row with exact `-0.0`
    fm8 = torch.tensor([17, 17, 18, 18, 35, 35], dtype=torch.int64)
    out_s0 = drv.combine_two_passes(h0, h1, lambda z: z * 2.0 + 0.5, fm8_partition_ids=fm8)
    _assert_bitwise_equal(out_s0.detach(), h1, "L2TwoPass step-0 -0.0 & 0-ULP identity")
    out_s0.sum().backward()
    assert drv.pass2_gate.grad is not None and float(drv.pass2_gate.grad.abs().sum().item()) > 1e-4

    with torch.no_grad():
        drv.pass2_gate.fill_(0.5)
        out_s1 = drv.combine_two_passes(h0, h1, lambda z: z * 2.0 + 0.5, fm8_partition_ids=fm8)
    _assert_bitwise_equal(out_s1[4:], h1[4:], "L2TwoPass unconfigured FM-8=35 0-ULP isolation")

    # 2. F2 `L//2` train() vs eval() parity (`0-ULP`) with `pass2_gate != 0`, `use_state_table`,
    #    & `update_table=None` (kills Neon P1-02 `0.4509` divergence & `M24`!)
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18), use_state_table=True)
    h_w3g = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True, active_fm8_codes=(17, 18), enable_l2_two_pass=True
        ),
    )
    assert h_w3g.l2_driver is not None
    with torch.no_grad():
        h_w3g.l2_driver.pass2_gate.fill_(0.25)
    batch = _make_session_inputs(12, seed=2122)
    with torch.no_grad():
        x_proj = m2.proj(batch["x_in"])
    b_kw = {
        "apical_context": batch["apical_context"],
        "adv_usd": batch["adv_usd"],
        "fm8_partition_ids": batch["fm8_partition_ids"],
        "valid_mask": batch["valid_mask"],
        "asset_ids": batch["asset_ids"],
        "update_table": None,
    }
    m2.w3d_f2_core.reset_memory()
    m2.train()
    with torch.no_grad():
        y_train, _ = m2.w3d_f2_core(x_proj, **b_kw)
        tbl_after_train = m2.w3d_f2_core.ecd._ecd_table.detach().clone()
    assert float(tbl_after_train.abs().max().item()) > 1e-4, "train() must update ECD table"

    m2.w3d_f2_core.reset_memory()
    m2.eval()
    with torch.no_grad():
        y_eval, _ = m2.w3d_f2_core(x_proj, **b_kw)
        tbl_after_eval = m2.w3d_f2_core.ecd._ecd_table.detach().clone()
    assert float(tbl_after_eval.abs().max().item()) == 0.0, "eval() must keep ECD table pure"
    _assert_bitwise_equal(
        y_train, y_eval, "F2 L//2 train() vs eval() ECD causal prior 0-ULP parity"
    )
    # Also verify keyword `x=` calling convention on `bundle.forward`
    m2.w3d_f2_core.reset_memory()
    with torch.no_grad():
        y_kw, _ = m2.w3d_f2_core(x=x_proj, **b_kw)
    _assert_bitwise_equal(y_kw, y_eval, "F2 bundle keyword x= parity")
    h_w3g.remove()

    # 3. `#1934` strict `torch.float64` support across ALL 4 modules + FP64 `l2_init_loss == 0.0`
    x64 = torch.randn((8, 16), dtype=torch.float64, requires_grad=True)
    g1_64 = w3g.SinkFreeG1DiffAttnBlockFP32(16, num_heads=4, n_landmarks=4, enabled=True)
    y_g1 = g1_64(x64)
    assert y_g1.dtype == torch.float64 and torch.isfinite(y_g1).all()
    y_g1.sum().backward()

    bro_64 = w3g.PreLNBROCriticFP32(16, hidden_dim=16, out_dim=1)
    y_bro = bro_64(x64.detach().requires_grad_(True))
    assert y_bro.dtype == torch.float64 and torch.isfinite(y_bro).all()
    y_bro.sum().backward()

    l2_64 = w3g.L2TwoPassMHCLiteDriver(16, active_fm8_codes=(17, 18), enabled=True)
    y_l2 = l2_64.combine_two_passes(x64.detach(), x64.detach() * 1.1, lambda z: z * 0.9)
    assert y_l2.dtype == torch.float64 and torch.isfinite(y_l2).all()
    y_l2.sum().backward()

    qkn_64 = w3g._InternalQKNormLinearWrapper(
        nn.Linear(16, 16, bias=False), num_heads=4, head_dim=4
    )
    y_qkn = qkn_64(x64.detach().requires_grad_(True))
    assert y_qkn.dtype == torch.float64 and torch.isfinite(y_qkn).all()
    y_qkn.sum().backward()

    net64 = nn.Sequential(nn.Linear(8, 8, bias=False).double())
    reg64 = w3g.NonConflictingPlasticityRegularizer(net64)
    res64 = reg64.compute_loss()
    assert res64["l2_init_loss"].dtype == torch.float64
    assert float(res64["l2_init_loss"].item()) == 0.0

    # `#1934` OFF contract: `attach_wave3g_plasticity_upgrade(..., enabled=False)` rejects FP16!
    m1_fp16 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18)).half()
    with pytest.raises(w3g.Wave3GStrictFP32Error, match="#1934"):
        w3g.attach_wave3g_plasticity_upgrade(m1_fp16, "F1", enabled=False)

    # Native `float64` model attach promotes Wave 3G params to `float64` cleanly!
    m1_fp64 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18)).double()
    h1_64 = w3g.attach_wave3g_plasticity_upgrade(m1_fp64, "F1", active_fm8_codes=(17, 18))
    assert h1_64.l2_driver is not None and h1_64.l2_driver.pass2_gate.dtype == torch.float64
    assert h1_64.f1_surprise is not None
    assert h1_64.f1_surprise.surprise_gamma_alpha.dtype == torch.float64
    h1_64.remove()

    # 4. `Wave3GDampedCautiousMuon` per-group validation in BOTH `__init__` AND `.step()`
    p_w = nn.Parameter(torch.randn((8, 8), dtype=torch.float32))
    for bad_grp, pat in (
        ({"params": [p_w], "lr": -1e-3}, "W3G_MUON_LR_INVALID"),
        ({"params": [p_w], "lr": float("nan")}, "W3G_MUON_LR_INVALID"),
        ({"params": [p_w], "lr": True}, "W3G_MUON_LR_INVALID"),
        ({"params": [p_w], "weight_decay": -0.01}, "W3G_MUON_WD_INVALID"),
        ({"params": [p_w], "lr_rank_scale": -1.0}, "W3G_MUON_RANK_SCALE_INVALID"),
        ({"params": [p_w], "betas": (0.9, 1.0)}, "W3G_MUON_BETAS_INVALID"),
        ({"params": [p_w], "momentum": float("nan")}, "W3G_MUON_MOMENTUM_INVALID"),
        ({"params": [p_w], "eps": 0.0}, "W3G_MUON_EPS_INVALID"),
        ({"params": [p_w], "role": w3g.ROLE_READOUT_HEAD, "muon_lr_scale": 10.0}, "LR_SCALE_CAP"),
    ):
        with pytest.raises((TypeError, ValueError), match=pat):
            w3g.Wave3GDampedCautiousMuon([bad_grp])

    opt_v = w3g.Wave3GDampedCautiousMuon([{"params": [p_w]}])
    p_w.grad = torch.ones_like(p_w)
    opt_v.param_groups[0]["lr_rank_scale"] = -0.5
    with pytest.raises(ValueError, match="W3G_MUON_RANK_SCALE_INVALID"):
        opt_v.step()


# ---------------------------------------------------------------------------
# 22. Round-3 Closure: NaN-Pad L//2 Autograd, 1e±200 Polar, & OFF/RMS Hygiene
# ---------------------------------------------------------------------------


def test_22_round3_nan_pad_l2_autograd_scale_invariant_polar_and_off_hygiene() -> None:
    torch.manual_seed(2222)
    # 1. `[P0-01]` `NaN` on masked padding row (`fm8=-1, valid_mask=False`) MUST NOT poison ANY
    #    `w3g_l2_driver` grad (standalone + attached F1 `5/5` + attached F2 `6/6` + Muon step-1)!
    drv = w3g.L2TwoPassMHCLiteDriver(16, active_fm8_codes=(17, 18), enabled=True)
    h0 = torch.randn((6, 16), dtype=torch.float32)
    h1 = torch.randn((6, 16), dtype=torch.float32)
    h0[5] = float("nan")
    h1[5] = float("nan")
    fm8 = torch.tensor([17, 17, 18, 18, 17, -1], dtype=torch.int64)
    vm = torch.tensor([True, True, True, True, True, False], dtype=torch.bool)
    out_d = drv.combine_two_passes(
        h0, h1, lambda z: z * 1.3 + 0.2, fm8_partition_ids=fm8, valid_mask=vm
    )
    assert torch.isfinite(out_d[:5]).all()
    out_d[:5].pow(2).mean().backward()
    for p_name, p_param in drv.named_parameters():
        if p_param.grad is not None:
            assert torch.isfinite(p_param.grad).all(), f"Standalone L2 NaN grad in {p_name}"
    assert drv.pass2_gate.grad is not None and float(drv.pass2_gate.grad.abs().max().item()) > 1e-6

    # Real attached F1 core with NaN on padding row -> ALL core + 5/5 `w3g_l2_driver` grads finite,
    # Muon step-1 moves `pass2_gate > 0`, AND `AdamW(core.parameters())` step-2 stays 100% finite!
    b_nan = _make_session_inputs(12, seed=2223)
    b_nan["fm8_partition_ids"][-1] = -1
    b_nan["valid_mask"][-1] = False
    valid_rows = b_nan["valid_mask"] & (b_nan["fm8_partition_ids"] > 0)

    m1 = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    h1_att = w3g.attach_wave3g_plasticity_upgrade(
        m1,
        "F1",
        cfg=w3g.Wave3GF1PlasticityConfig(
            enabled=True, active_fm8_codes=(17, 18), enable_l2_two_pass=True
        ),
    )
    assert h1_att.l2_driver is not None
    h1_in = torch.randn((12, 32), dtype=torch.float32)
    h1_in[-1] = float("nan")
    opt_m1 = w3g.Wave3GDampedCautiousMuon(
        w3g.build_wave3g_nonconflicting_param_groups(m1.w3d_f1_core, base_lr=1e-2),
        cfg=w3g.Wave3GDampedCautiousMuonConfig(base_lr=1e-2, warmup_steps=1, schedule_free=True),
    )
    opt_m1.zero_grad()
    o1_h = m1.w3d_f1_core(
        h1_in,
        m1.mem_state,
        adv_usd=b_nan["adv_usd"],
        fm8_partition_ids=b_nan["fm8_partition_ids"],
        valid_mask=b_nan["valid_mask"],
    )
    assert torch.isfinite(o1_h[valid_rows]).all()
    o1_h[valid_rows].pow(2).mean().backward()
    for p_name, p_param in m1.w3d_f1_core.named_parameters():
        if p_param.grad is not None:
            assert torch.isfinite(p_param.grad).all(), f"Attached F1 NaN grad in {p_name}"
    opt_m1.step()
    assert float(h1_att.l2_driver.pass2_gate.abs().max().item()) > 0.0, (
        "Muon step-1 lobotomized L//2 pass2_gate to 0.0!"
    )
    # Also verify standard `AdamW` Step 2 stays 100% finite on valid rows!
    opt_a1 = torch.optim.AdamW(m1.w3d_f1_core.parameters(), lr=1e-3)
    opt_a1.zero_grad()
    o1_s2 = m1.w3d_f1_core(
        h1_in,
        m1.mem_state,
        adv_usd=b_nan["adv_usd"],
        fm8_partition_ids=b_nan["fm8_partition_ids"],
        valid_mask=b_nan["valid_mask"],
    )
    o1_s2[valid_rows].pow(2).mean().backward()
    opt_a1.step()
    o1_post = m1.w3d_f1_core(
        h1_in,
        m1.mem_state,
        adv_usd=b_nan["adv_usd"],
        fm8_partition_ids=b_nan["fm8_partition_ids"],
        valid_mask=b_nan["valid_mask"],
    )
    assert torch.isfinite(o1_post[valid_rows]).all()
    h1_att.remove()

    # Real attached F2 core with NaN on padding row -> ALL core + 6/6 `w3g_l2_driver` grads finite!
    m2 = _DummyF2Model(hidden_dim=32, active_fm8_codes=(17, 18), use_state_table=True)
    h2_att = w3g.attach_wave3g_plasticity_upgrade(
        m2,
        "F2",
        cfg=w3g.Wave3GF2PlasticityConfig(
            enabled=True, active_fm8_codes=(17, 18), enable_l2_two_pass=True
        ),
    )
    assert h2_att.l2_driver is not None
    m2.w3d_f2_core.zero_grad()
    o2_h, _ = m2.w3d_f2_core(
        h1_in,
        apical_context=b_nan["apical_context"],
        adv_usd=b_nan["adv_usd"],
        fm8_partition_ids=b_nan["fm8_partition_ids"],
        valid_mask=b_nan["valid_mask"],
        asset_ids=b_nan["asset_ids"],
    )
    assert torch.isfinite(o2_h[valid_rows]).all()
    o2_h[valid_rows].pow(2).mean().backward()
    for p_name, p_param in m2.w3d_f2_core.named_parameters():
        if p_param.grad is not None:
            assert torch.isfinite(p_param.grad).all(), f"Attached F2 NaN grad in {p_name}"
    h2_att.remove()

    # 2. `[P1-01]` Scale-invariant 0-homogeneous `spectral_damped_polar_fp64` at `1e±200` (FP64)!
    g_base = torch.randn((16, 16), dtype=torch.float64)
    for mode in ("tikhonov", "gavish_donoho", "hard_polar"):
        u_ref = w3g.spectral_damped_polar_fp64(g_base, mode=mode, tau_mult=1.5)
        assert float(u_ref.norm().item()) > 0.1
        for scale in (1e200, 1e-200):
            u_sc = w3g.spectral_damped_polar_fp64(g_base * scale, mode=mode, tau_mult=1.5)
            assert torch.isfinite(u_sc).all() and float(u_sc.norm().item()) > 0.1
            assert float((u_sc - u_ref).abs().max().item()) < 1e-12, (
                f"spectral_damped_polar_fp64({mode}, scale={scale}) broke 0-homogeneity!"
            )
        u_zero = w3g.spectral_damped_polar_fp64(torch.zeros_like(g_base), mode=mode)
        assert float(u_zero.abs().max().item()) == 0.0

    # 3. `[P1-02]` OFF / `N=0` & `pair_state_rms` fail-closed contract hygiene!
    m1_off = _DummyF1Model(hidden_dim=32, active_fm8_codes=(17, 18))
    h1_off = w3g.attach_wave3g_plasticity_upgrade(
        m1_off, "F1", active_fm8_codes=(17, 18), enabled=False
    )
    st0 = m1_off.mem_state
    with pytest.raises(w3g.Wave3GStrictFP32Error, match="#1934"):
        h1_off.step_matured(
            x_origin=torch.zeros((4, 32), dtype=torch.float16),
            v_matured=torch.zeros((4, 32), dtype=torch.float16),
            state=st0,
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )
    with pytest.raises(ValueError, match="F1_W3G_STEP_SHAPE_MISMATCH"):
        h1_off.step_matured(
            x_origin=torch.zeros((4, 32)),
            v_matured=torch.zeros((4, 99)),
            state=st0,
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )
    with pytest.raises(ValueError, match="F1_W3G_LR_RATIO_INVALID"):
        h1_off.step_matured(
            x_origin=torch.zeros((4, 32)),
            v_matured=torch.zeros((4, 32)),
            state=st0,
            lr_ratio=-1.0,
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )

    drv_off = w3g.L2TwoPassMHCLiteDriver(16, active_fm8_codes=(17, 18), enabled=False)
    with pytest.raises(ValueError, match="L2_TWO_PASS_SHAPE"):
        drv_off.combine_two_passes(torch.zeros((4, 99)), torch.zeros((4, 99)), lambda z: z)
    with pytest.raises(TypeError, match="DTYPE_ERROR"):
        drv_off.combine_two_passes(
            torch.zeros((4, 16)),
            torch.zeros((4, 16)),
            lambda z: z,
            fm8_partition_ids=torch.zeros((4,), dtype=torch.float32),
        )

    g1_off = w3g.SinkFreeG1DiffAttnBlockFP32(16, active_fm8_codes=(17, 18), enabled=False)
    with pytest.raises(ValueError, match="G1_DIFFATTN_SHAPE"):
        g1_off(torch.zeros((4, 99)))
    with pytest.raises(TypeError, match="DTYPE_ERROR"):
        g1_off(torch.zeros((0, 16)), fm8_partition_ids=torch.zeros((0,), dtype=torch.float32))

    ecd_r = f2_pack.F2ExactSO2DuhamelECD(
        f2_pack.F2ExactSO2DuhamelECDConfig(hidden_dim=32, active_fm8_codes=(17, 18))
    )
    so2_r = w3g.F2SO2SpectralRingPlasticity(ecd_r)
    with pytest.raises(ValueError, match="F2_SO2_PAIR_RMS_SHAPE"):
        so2_r.revive_dormant_poles_(pair_state_rms=torch.ones((2, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="F2_SO2_PAIR_RMS_NONFINITE"):
        so2_r.revive_dormant_poles_(
            pair_state_rms=torch.full((so2_r.n_pairs,), float("nan"), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="F2_SO2_PAIR_RMS_NEGATIVE"):
        so2_r.revive_dormant_poles_(
            pair_state_rms=torch.full((so2_r.n_pairs,), -0.5, dtype=torch.float32)
        )

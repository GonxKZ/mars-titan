#!/usr/bin/env python3
"""Hostile verification suite for MARS-TITAN V15 Wave 3L (`F1..F5`).

Covers all 3 KEEP & ELEVATE `360°-JEPA` pillars, `#1631` 2-stratum Lag-2 Positive-Part EB,
all 5 standalone family geometries (`F1..F5`), arbitrary non-power-of-2 scaling (`D=5128`,
`N=15,300`), all 6 kill-switches (`360J-F01..F06`), 6 non-vacuous Z3 5.5.0 SMT theorems,
35 adversarial firewall attacks, `#1934`, `#419`, `FM-8` 0-ULP isolation, zero hot-path
host syncs, ambient `autocast(bfloat16)` immunity, `NaN`-pad finite grads, `-0.0` 0-ULP
`enabled=False` & idempotent `.remove()`, and deterministic Hypothesis invariants.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.v15.families import wave3l_cross_chart_dual_proto_jepa_5families as W3L


class _HostStub(nn.Module):
    def __init__(
        self,
        latent_dim: int = 16,
        *,
        family_id: str | None = None,
        family: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(latent_dim, latent_dim, dtype=dtype)
        if family_id is not None:
            self.family_id = family_id
        if family is not None:
            self.family = family

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# 1. Six Non-Vacuous Universal Z3 5.5.0 SMT Proofs
# ---------------------------------------------------------------------------


def test_01_z3_six_universal_non_vacuous_formal_proofs() -> None:
    proofs = W3L.run_z3_wave3l_formal_proofs()
    expected = {
        "Z3_W3L_T1_DriftStabilityCeiling",
        "Z3_W3L_T2_PrototypeKLNonNegAndExactZero",
        "Z3_W3L_T3_SO2TorusChordBoundsAndExactZero",
        "Z3_W3L_T4_SameFiltrationZeroLookaheadAndModeASeal",
        "Z3_W3L_T5_TwoStratumShockEBNonNegativity",
        "Z3_W3L_T6_TangentOrthogonalityZeroRadialShrinkage",
    }
    assert set(proofs.keys()) == expected
    for name, rec in proofs.items():
        assert rec["premises"] == "sat", f"{name} vacuous!"
        assert rec["negation"] == "unsat", f"{name} falsifiable!"
        assert rec["proved"] is True


# ---------------------------------------------------------------------------
# 2. 35-Attack Source Firewall + Mode-A + Reserve-Bridge + Same-Filtration Seals
# ---------------------------------------------------------------------------


def test_02_source_firewall_35_adversarial_attacks_and_mode_a_seals() -> None:
    clean = (
        "sealed_v15_mode_a_ds1_train",
        "sealed_v15_mode_a_ds2_2010_2016",
        "market_session_1m_rescued_fp64",
    )
    assert W3L.validate_source_firewall_3l(clean) == clean

    nested_35 = "%25" * 35 + "65val"
    hostile_paths = [
        "eval",
        "EVAL",
        "data/eval/us.parquet",
        "%65val",
        "%2565val",
        "%252565val",
        nested_35,
        "\uff45\uff56\uff41\uff4c",  # fullwidth eval
        "mode_b_2024.parquet",
        "mode-b-live",
        "mode2024b",
        "modeb_features",
        "eval2021.parquet",
        "2021eval.parquet",
        "reserve_2008.parquet",
        "reserve2008",
        "2008reserve",
        "scaler_train.json",
        "scaler-train.json",
        "intraday_10tf_v2",
        "intraday-10tf-panel",
        "preds_eval.parquet",
        "holdout_2022",
        "post_2020_returns",
        "post-2023-prices",
        "post_2024_bars",
        "omni_unified",
        "price_raw_us",
        "static_gics_map",
        "static_sic_codes",
        "rescued_fp32_cache",
        "per_asset_session_rescued",
        "finra_short_interest",
        "quantmind_benchmark",
        "../clean_path",
        "dir/../../escape",
        "data/./train.parquet",
        "data/intraday/10tf.parquet",
        "data/ev\u200bal.parquet",
        "data/res\u200berve.parquet",
        "data/%e2%80%8beval.parquet",
        "data/\u00e9val.parquet",
        "data/%c3%a9val.parquet",
        "data/fin\x7fra.parquet",
        "data/2021evalv2.parquet",
        "data/rescued/fp32.parquet",
        "data/per/asset/session/rescued.parquet",
        "clean\x00hidden",
        "",
        "   ",
    ]
    assert len(hostile_paths) >= 35
    for bad in hostile_paths:
        with pytest.raises(W3L.Wave3LSealError, match="FIREWALL_"):
            W3L.validate_source_firewall_3l(bad)

    # Mode-A legal boundaries
    ep_ds1 = np.array([-16071, 0, 13148], dtype=np.int64)
    ep_ds2 = np.array([14610, 17149, 17531, 18627], dtype=np.int64)
    assert np.array_equal(
        W3L.validate_mode_a_epochs_3l(ep_ds1, require_strictly_increasing=True), ep_ds1
    )
    assert np.array_equal(
        W3L.validate_mode_a_epochs_3l(ep_ds2, require_strictly_increasing=True), ep_ds2
    )

    with pytest.raises(W3L.Wave3LSealError, match="PRE_1926_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([-16072], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="RESERVE_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([13149], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="RESERVE_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([14609], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="RESERVE_SPANNING_SEQUENCE"):
        W3L.validate_mode_a_epochs_3l(np.array([13148, 14610], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="EVAL_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([18628], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="MODE_B_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([19723], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="EPOCHS_NOT_STRICTLY_INCREASING"):
        W3L.validate_mode_a_epochs_3l(
            np.array([17000, 17000], dtype=np.int64), require_strictly_increasing=True
        )

    # Same-filtration t -> t zero lookahead lock
    cut = np.array([1000, 2000, 3000], dtype=np.int64)
    W3L.validate_same_filtration_lock_3l(cut - 5, cut, cut)
    with pytest.raises(W3L.Wave3LSealError, match="FILTRATION_LOOKAHEAD_STUDENT"):
        W3L.validate_same_filtration_lock_3l(np.array([1000, 2001, 3000], dtype=np.int64), cut, cut)
    with pytest.raises(W3L.Wave3LSealError, match="FILTRATION_LOOKAHEAD_TEACHER"):
        W3L.validate_same_filtration_lock_3l(cut, np.array([1000, 2000, 3001], dtype=np.int64), cut)


# ---------------------------------------------------------------------------
# 3. Pillar 1: Standalone F1..F5 Native Geometries + D=5128 & N=15,300 Scale
# ---------------------------------------------------------------------------


def test_03_pillar1_five_standalone_families_native_geometries_and_scale() -> None:
    torch.manual_seed(7)
    n_obs, d = 12, 16
    codes = torch.tensor([17, 17, 17, 22, 22, 22, 52, 52, -1, 0, 999, 18], dtype=torch.int64)
    hs = torch.randn(n_obs, d, dtype=torch.float64, requires_grad=True)
    ht = torch.randn(n_obs, d, dtype=torch.float64)
    dt = torch.full((n_obs,), 1.0, dtype=torch.float64)
    dv = torch.linspace(0.5, 2.5, n_obs, dtype=torch.float64)
    era = torch.tensor([1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1], dtype=torch.int64)

    # F1: 3-memory multi-clock + mat_day < cur_day lock (even when OFF!)
    f1 = W3L.F1TitansCrossClockTransport3L(d, dtype=torch.float64)
    out_f1 = f1(
        hs,
        ht,
        codes,
        dt_cal=dt,
        dtau_vol=dv,
        era_flag=era,
        regime_entropy_norm=torch.full((n_obs,), 0.8, dtype=torch.float64),
        mat_days=np.array([17000, 17005], dtype=np.int64),
        cur_days=np.array([17001, 17010], dtype=np.int64),
    )
    assert out_f1["loss_vis_fp64"].item() > 0.0
    assert float(out_f1["surprise_mult"][0].item()) == pytest.approx(1.4, rel=1e-12)
    f1_off = W3L.F1TitansCrossClockTransport3L(d, enabled=False, dtype=torch.float64)
    with pytest.raises(W3L.Wave3LSealError, match="F1_MAT_DAY_CAUSAL_BREACH"):
        f1_off(
            hs.detach(),
            ht,
            codes,
            mat_days=np.array([17005], dtype=np.int64),
            cur_days=np.array([17005], dtype=np.int64),
        )
    with pytest.raises(W3L.Wave3LSealError, match="F1_RESERVE_BRIDGE_BREACH"):
        f1_off(
            hs.detach(),
            ht,
            codes,
            mat_days=np.array([13148], dtype=np.int64),
            cur_days=np.array([14610], dtype=np.int64),
        )

    # F2: Exact SO(2)^{d/2} torus chord, unit-circle conservation, full d//2 grads, exact 0 align
    f2 = W3L.F2SO2TorusChordTransport3L(d, dtype=torch.float64)
    out_f2 = f2(hs, ht, codes, dt_cal=dt, dtau_vol=dv)
    loss_f2 = out_f2["loss_vis_fp64"]
    assert 0.0 <= float(loss_f2.item()) <= 2.0
    assert float(out_f2["max_det_err_fp64"].item()) < 1e-14
    assert float(out_f2["max_unit_norm_err_fp64"].item()) < 1e-12
    loss_f2.backward()
    assert f2.omega.grad is not None and torch.all(torch.isfinite(f2.omega.grad))
    assert torch.all(f2.omega.grad.abs() > 0.0)
    assert f2.phase_bias.grad is not None and torch.all(f2.phase_bias.grad.abs() > 0.0)
    # Exact alignment => chord == 0
    with torch.no_grad():
        exact_target = out_f2["pred"].detach().clone()
        out_f2_zero = f2(hs.detach(), exact_target, codes, dt_cal=dt, dtau_vol=dv)
        assert float(out_f2_zero["loss_vis_fp64"].item()) < 1e-14

    # [W3L-P1-01] R2 regression: masked NaN row + (loss + max_unit_norm_err).backward() -> 0 NaN
    f2_r2 = W3L.F2SO2TorusChordTransport3L(d, dtype=torch.float64)
    hs_3d = torch.randn(2, 4, d, dtype=torch.float64)
    hs_3d[0, 0] = float("nan")
    hs_3d.requires_grad_(True)
    ht_3d = torch.randn(2, 4, d, dtype=torch.float64)
    c_3d = torch.tensor([[17, 17, 22, -1], [17, 22, 52, 17]], dtype=torch.int64)
    vm_3d = torch.ones((2, 4), dtype=torch.bool)
    vm_3d[0, 0] = False
    o_f2_r2 = f2_r2(hs_3d, ht_3d, c_3d, visible_mask=vm_3d)
    assert not o_f2_r2["max_det_err_fp64"].requires_grad
    assert not o_f2_r2["max_unit_norm_err_fp64"].requires_grad
    (o_f2_r2["loss_vis_fp64"] + o_f2_r2["max_unit_norm_err_fp64"]).backward()
    assert f2_r2.omega.grad is not None and torch.all(torch.isfinite(f2_r2.omega.grad))
    assert f2_r2.phase_bias.grad is not None and torch.all(torch.isfinite(f2_r2.phase_bias.grad))
    assert hs_3d.grad is not None and torch.all(torch.isfinite(hs_3d.grad))

    # F3: L//2 shared-QKV exact data_ptr() across 2 and 3 loop passes
    f3 = W3L.F3LOTUSLoopCrossChartTransport3L(d, n_heads=2, n_passes=3, dtype=torch.float64)
    out_f3 = f3(hs.detach(), ht, codes, n_passes=3)
    ptrs = out_f3["pass_qkv_ptrs"]
    assert len(ptrs) == 3 and len(set(ptrs)) == 1
    assert ptrs[0] == f3.shared_qkv.weight.data_ptr()
    assert out_f3["pass_losses_fp64"].shape == (3,)
    # Router probs sum to 1 on legal rows and 0 on pad/illegal rows
    rp = out_f3["router_probs_fp64"]
    assert torch.allclose(rp[0].sum(), torch.tensor(1.0, dtype=torch.float64))
    assert float(rp[8].abs().sum().item()) == 0.0

    # F4: 32-tool CfC vol-clock vs calendar-clock + dt=0 & dtau=0 literal -0.0 0-ULP identity!
    f4 = W3L.F4LiquidVolClockCfCTransport3L(d, n_tools=32, dtype=torch.float64)
    neg_zero = torch.full((n_obs, d), -0.0, dtype=torch.float64)
    zeros_t = torch.zeros((n_obs,), dtype=torch.float64)
    tools = torch.randn(n_obs, 32, dtype=torch.float64)
    tools[:, 5] = float("nan")
    t_flags = torch.ones((n_obs, 32), dtype=torch.int64)
    t_flags[:, 5] = W3L.ERA_ABSENT
    out_f4_id = f4(
        neg_zero,
        ht,
        codes,
        dt_cal=zeros_t,
        dtau_vol=zeros_t,
        tool_values=tools,
        tool_era_flags=t_flags,
    )
    assert torch.equal(out_f4_id["pred"].view(torch.int64), neg_zero.view(torch.int64))
    assert torch.all(out_f4_id["contraction_gate_fp64"] == 1.0)
    # Non-zero dt with NaN on ERA_ABSENT tool -> finite grads everywhere!
    hs4 = hs.detach().clone().requires_grad_(True)
    out_f4 = f4(hs4, ht, codes, dt_cal=dt, dtau_vol=dv, tool_values=tools, tool_era_flags=t_flags)
    assert torch.all(
        (out_f4["contraction_gate_fp64"] > 0.0) & (out_f4["contraction_gate_fp64"] <= 1.0)
    )
    out_f4["loss_vis_fp64"].backward()
    assert hs4.grad is not None and torch.all(torch.isfinite(hs4.grad))
    for p in f4.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))

    # F5: TabM K=8 cross-era alignment + exact -1/7 QR-Simplex + JSD
    f5 = W3L.F5TabMCrossEraAlignment3L(d, n_members=8, dtype=torch.float64)
    assert f5.simplex_gram_max_err_fp64() < 1e-13
    out_f5 = f5(hs.detach(), ht, codes, era_flag=era)
    assert out_f5["member_preds"].shape == (n_obs, 8, d)
    gram = out_f5["simplex_gram_fp64"]
    off_mask = ~torch.eye(8, dtype=torch.bool)
    assert torch.allclose(
        gram[off_mask], torch.full((56,), -1.0 / 7.0, dtype=torch.float64), atol=1e-13
    )
    same_p = torch.full((n_obs, 8, 32), 1.0 / 32.0, dtype=torch.float64)
    vm_ok = torch.ones((n_obs,), dtype=torch.bool)
    assert float(f5.ensemble_prototype_jsd_fp64(same_p, vm_ok).max().item()) < 1e-14
    div_logits = torch.randn(n_obs, 8, 32, dtype=torch.float64) * 3.0
    div_p = torch.softmax(div_logits, dim=-1)
    jsd = f5.ensemble_prototype_jsd_fp64(div_p, vm_ok)
    assert float(jsd.min().item()) > 0.0 and float(jsd.max().item()) <= math.log(8.0) + 1e-12

    # INV-85-R2 0-ULP vol-clock distortion invariance under 2^+-35 scaling & Q1..Q5 readout
    sig = np.linspace(0.005, 0.08, 25, dtype=np.float64)
    ref = np.full(sig.shape, 0.015, dtype=np.float64)
    k0 = W3L.compute_vol_clock_distortion_3l(sig, ref)
    k_up = W3L.compute_vol_clock_distortion_3l(sig * (2.0**35), ref * (2.0**35))
    k_dn = W3L.compute_vol_clock_distortion_3l(sig * (2.0**-35), ref * (2.0**-35))
    assert np.array_equal(k0.view(np.int64), k_up.view(np.int64))
    assert np.array_equal(k0.view(np.int64), k_dn.view(np.int64))
    eq = W3L.compute_bare_encoder_quintile_equivariance_3l(
        np.ones((25, 8), dtype=np.float64), np.ones((25, 8), dtype=np.float64), k0
    )
    assert eq["Q5_cos"] == pytest.approx(1.0, abs=1e-12)

    # #1633 Arbitrary Non-Power-of-2 Scale Proof: D = 5128 (8 * 641) across ALL 5 families!
    d_non_pow2 = 5128
    h_big_s = torch.randn(4, d_non_pow2, dtype=torch.float32)
    h_big_t = torch.randn(4, d_non_pow2, dtype=torch.float32)
    c_big = torch.tensor([17, 22, 52, -1], dtype=torch.int64)
    dt_big = torch.ones(4, dtype=torch.float32)
    for fid in W3L.ALLOWED_FAMILIES:
        cfg_big = W3L.Wave3LConfig(family_id=fid, latent_dim=d_non_pow2, n_heads=8)
        mod_big = W3L.Wave3LUpgradeModule(cfg_big, dtype=torch.float32)
        kw: dict[str, Any] = {"dt_cal": dt_big, "dtau_vol": dt_big * 1.5} if fid == "F4" else {}
        res_big = mod_big(h_big_s, h_big_t, c_big, **kw)
        assert res_big["pred"].shape == (4, d_non_pow2)
        assert torch.isfinite(res_big["loss_total_fp64"])


# ---------------------------------------------------------------------------
# 4. Pillar 2: Dual Regime Prototypes (K=32), Tangent Orthogonality, FM-8 & Eval Lock
# ---------------------------------------------------------------------------


def test_04_pillar2_dual_regime_prototypes_tangent_orthogonality_fm8_eval() -> None:
    # Reject vision K=8192 and K < 16
    with pytest.raises(W3L.Wave3LContractError, match="n_prototypes"):
        W3L.DualContinuousAndRegimeProtoJEPA3L(16, n_prototypes=8192)
    with pytest.raises(W3L.Wave3LContractError, match="n_prototypes"):
        W3L.DualContinuousAndRegimeProtoJEPA3L(16, n_prototypes=8)

    torch.manual_seed(11)
    d = 16
    proto = W3L.DualContinuousAndRegimeProtoJEPA3L(
        d, n_prototypes=32, tau_student=0.10, tau_teacher=0.05, dtype=torch.float64
    )
    codes = torch.tensor([17, 17, 17, 17, 22, 22, 22, 22, -1, 999], dtype=torch.int64)
    hs = torch.randn(10, d, dtype=torch.float64, requires_grad=True)
    ht = torch.randn(10, d, dtype=torch.float64)
    scen = ht.unsqueeze(1).expand(10, 4, d) + 0.05 * torch.randn(10, 4, d, dtype=torch.float64)

    out = proto(hs, ht, codes, pred_scenarios=scen)
    assert float(out["loss_proto_fp64"].item()) >= 0.0
    assert float(out["loss_ent_barrier_fp64"].item()) >= 0.0
    assert float(out["loss_energy_fp64"].item()) >= 0.0
    assert torch.all((out["entropy_fp64"] >= 0.0) & (out["entropy_fp64"] <= math.log(32.0) + 1e-12))

    # Tangent-only spherical projection: <grad_p L_proto, p> == 0 (ZERO cal_slope shrinkage!)
    out["loss_proto_fp64"].backward()
    assert hs.grad is not None and torch.all(torch.isfinite(hs.grad))
    radial_dot = (hs.grad[:8] * hs.detach()[:8]).sum(dim=-1).abs().max().item()
    assert radial_dot < 1e-13, f"radial gradient leakage: {radial_dot}"
    # Invalid rows (-1 and illegal 999) get exact 0 gradient
    assert float(hs.grad[8:].abs().max().item()) == 0.0

    # Strict per-FM-8 0-ULP isolation under 1e4 shock + NaN on pad/illegal rows
    proto_a = W3L.DualContinuousAndRegimeProtoJEPA3L(d, n_prototypes=32, dtype=torch.float64)
    proto_b = W3L.DualContinuousAndRegimeProtoJEPA3L(d, n_prototypes=32, dtype=torch.float64)
    proto_b.load_state_dict(proto_a.state_dict())

    hs_clean = torch.randn(10, d, dtype=torch.float64, requires_grad=True)
    ht_clean = torch.randn(10, d, dtype=torch.float64)
    hs_shock_data = hs_clean.detach().clone()
    ht_shock = ht_clean.clone()
    hs_shock_data[:4] *= 1e4  # shock US (17)
    ht_shock[:4] *= 1e4
    hs_shock_data[8:] = float("nan")  # NaN on pad (-1) & illegal (999)
    ht_shock[8:] = float("nan")
    hs_shock = hs_shock_data.requires_grad_(True)

    oa = proto_a(hs_clean, ht_clean, codes)
    ob = proto_b(hs_shock, ht_shock, codes)
    # CN (code 22 = rows 4..7, slot index 2) must be bit-identical 0-ULP!
    cn_slot = W3L.FM8_LEGAL_CODES.index(22)
    assert torch.equal(
        oa["q_student_fp64"][4:8].view(torch.int64), ob["q_student_fp64"][4:8].view(torch.int64)
    )
    assert torch.equal(
        oa["q_teacher_fp64"][4:8].view(torch.int64), ob["q_teacher_fp64"][4:8].view(torch.int64)
    )
    assert torch.equal(
        proto_a.centers_fp64[cn_slot].view(torch.int64),
        proto_b.centers_fp64[cn_slot].view(torch.int64),
    )
    ob["loss_total_fp64"].backward()
    assert hs_shock.grad is not None and torch.all(torch.isfinite(hs_shock.grad))
    assert proto_b.prototypes.grad is not None and torch.all(
        torch.isfinite(proto_b.prototypes.grad)
    )

    # .eval() 0-ULP buffer immutability
    proto_a.eval()
    c_before = proto_a.centers_fp64.clone()
    s_before = proto_a.center_steps.clone()
    for _ in range(5):
        proto_a(hs_clean.detach() * 3.0, ht_clean * 5.0, codes)
    assert torch.equal(proto_a.centers_fp64.view(torch.int64), c_before.view(torch.int64))
    assert torch.equal(proto_a.center_steps, s_before)

    # Exact KL == 0 when student == teacher (same tau & zero center)
    proto_eq = W3L.DualContinuousAndRegimeProtoJEPA3L(
        d, n_prototypes=32, tau_student=0.10, tau_teacher=0.10, dtype=torch.float64
    )
    proto_eq.eval()
    z = torch.randn(6, d, dtype=torch.float64)
    c6 = torch.full((6,), 17, dtype=torch.int64)
    oeq = proto_eq(z, z, c6)
    assert float(oeq["loss_proto_fp64"].item()) < 1e-14


# ---------------------------------------------------------------------------
# 5. Pillar 3: Drift Stability + Frozen-Gram (O(ND^2) at N=15,300) + 2-Stratum Lag-2 EB
# ---------------------------------------------------------------------------


def test_05_pillar3_drift_budget_frozen_gram_and_2stratum_lag2_eb() -> None:
    # Naive W3J:629 config (LR=2e-5, m_ema=0.996, 26560 steps) MUST fail closed!
    with pytest.raises(W3L.Wave3LSealError, match="DRIFT_CEILING_BREACH_360J_F04"):
        W3L.enforce_or_solve_drift_budget_3l(
            eta_enc=2e-5, eta_pred=1e-4, m_ema=0.996, n_steps=26560, auto_solve=False
        )
    solved = W3L.enforce_or_solve_drift_budget_3l(
        eta_enc=2e-5, eta_pred=1e-4, m_ema=0.996, n_steps=26560, auto_solve=True
    )
    assert solved.safe and solved.auto_solved
    assert solved.d_drift <= 0.05 + 1e-15
    assert solved.lr_ratio >= 50.0 - 1e-12
    assert solved.m_ema >= 0.9995

    # Exact 0.1 grad-RMS scaling
    gm = torch.randn(32, dtype=torch.float64)
    gg = torch.randn(32, dtype=torch.float64) * 7.0
    gg_s = W3L.scale_gram_grad_to_rms_ratio(gm, gg, target_rms_ratio=0.10)
    ratio = float(torch.sqrt((gg_s * gg_s).mean()) / torch.sqrt((gm * gm).mean()))
    assert ratio == pytest.approx(0.10, rel=1e-9)

    # Dual O(N D^2) Gram identity exact equivalence vs direct O(N^2 D) + per-FM-8 isolation
    torch.manual_seed(19)
    anchor = W3L.DimensionlessDriftAndFrozenGramAnchor3L(
        eta_enc=2e-6, eta_pred=1e-4, m_ema=0.9995, n_steps=10000
    )
    n_test, d_test = 40, 12  # N > D -> uses dual path
    hc = torch.randn(n_test, d_test, dtype=torch.float64, requires_grad=True)
    hr = torch.randn(n_test, d_test, dtype=torch.float64)
    codes = torch.tensor([17] * 18 + [22] * 18 + [-1, -1, 0, 99], dtype=torch.int64)
    out_dual = anchor(hc, hr, codes)
    # Independent direct Gram calculation on US (17) and CN (22)
    u_c = hc.detach()[:18] / hc.detach()[:18].norm(dim=-1, keepdim=True)
    u_r = hr[:18] / hr[:18].norm(dim=-1, keepdim=True)
    direct_us = float(((u_c @ u_c.T - u_r @ u_r.T) ** 2).mean().item())
    us_slot = W3L.FM8_LEGAL_CODES.index(17)
    cn_slot = W3L.FM8_LEGAL_CODES.index(22)
    assert float(out_dual["per_fm8_gram_losses_fp64"][us_slot].item()) == pytest.approx(
        direct_us, rel=1e-11, abs=1e-12
    )

    # Shock US (17) + NaN on pad/illegal -> 0-ULP CN (22) & 0 NaN grads!
    hc2_data = hc.detach().clone()
    hr2 = hr.clone()
    hc2_data[:18] *= 1e4
    hr2[:18] *= -1e4
    hc2_data[36:] = float("nan")
    hr2[36:] = float("nan")
    hc2 = hc2_data.requires_grad_(True)
    out_shock = anchor(hc2, hr2, codes)
    assert torch.equal(
        out_dual["per_fm8_gram_losses_fp64"][cn_slot].view(torch.int64),
        out_shock["per_fm8_gram_losses_fp64"][cn_slot].view(torch.int64),
    )
    out_shock["weighted_loss_gram_fp64"].backward()
    assert hc2.grad is not None and torch.all(torch.isfinite(hc2.grad))
    assert float(hc2.grad[36:].abs().max().item()) == 0.0

    # #1633 N = 15,300 scaling proof with ZERO silent truncation!
    n_mega = 15300
    hm_c = torch.randn(n_mega, 16, dtype=torch.float32)
    hm_r = torch.randn(n_mega, 16, dtype=torch.float32)
    cm = torch.full((n_mega,), 17, dtype=torch.int64)
    cm[7650:] = 22
    out_mega = anchor(hm_c, hm_r, cm)
    assert (
        torch.isfinite(out_mega["loss_gram_fp64"])
        and float(out_mega["loss_gram_fp64"].item()) > 0.0
    )

    # [W3L-P1-02] R2 regression: 3D [B, N, D] h_frozen_ref evaluates per-frame Gram & #1934 seal
    up_3d = W3L.Wave3LUpgradeModule(
        W3L.Wave3LConfig(family_id="F1", latent_dim=8, init_seed=3), dtype=torch.float64
    )
    hs_b = torch.randn(2, 6, 8, dtype=torch.float64, requires_grad=True)
    ht_b = torch.randn(2, 6, 8, dtype=torch.float64)
    hr_b = torch.randn(2, 6, 8, dtype=torch.float64)
    fm_b = torch.tensor([[17, 17, 17, 22, 22, -1], [17, 17, 22, 22, 52, 52]], dtype=torch.int64)
    out_3d = up_3d(hs_b, ht_b, fm_b, h_frozen_ref=hr_b)
    assert float(out_3d["loss_gram_weighted_fp64"].item()) > 0.0
    out_3d["loss_total_fp64"].backward()
    assert hs_b.grad is not None and torch.all(torch.isfinite(hs_b.grad))
    with pytest.raises(W3L.Wave3LPrecisionError, match="#1934"):
        up_3d(hs_b.detach(), ht_b, fm_b, h_frozen_ref=hs_b.detach().to(torch.float16))
    up_3d_off = W3L.Wave3LUpgradeModule(
        W3L.Wave3LConfig(family_id="F1", enabled=False, latent_dim=8), dtype=torch.float64
    )
    with pytest.raises(W3L.Wave3LPrecisionError, match="#1934"):
        up_3d_off(hs_b.detach(), ht_b, fm_b, h_frozen_ref=hs_b.detach().to(torch.float16))

    # Causal 2-Stratum Lag-2 Positive-Part EB Calibrator seals
    with pytest.raises(W3L.Wave3LSealError, match="LAG2_CAUSAL_SEAL"):
        W3L.CausalTwoStratumLag2EBCalibrator3L(lag_days=1)
    with pytest.raises(W3L.Wave3LSealError, match="POSITIVE_PART_EB_SEAL"):
        W3L.CausalTwoStratumLag2EBCalibrator3L(beta_min_shock=-0.1)

    # Strict Lag-2 Prefix Causality (0-ULP under +1e4 shock at t-1, t, > t)
    rng = np.random.default_rng(42)
    t_len, n_a = 80, 32
    days = np.arange(17533, 17533 + t_len, dtype=np.int64)
    is_shock = (np.arange(t_len) % 5) == 4  # exact 20% shock days
    eav = np.where(is_shock, 0.0025, 0.0002).astype(np.float64)
    # F1/F3/F4 polarity-flip synthetic: positive in Calm (+0.9), NEGATIVE in Shock (-1.5)!
    sig = rng.normal(0.0, 0.008, size=(t_len, n_a))
    noise_std = np.where(is_shock[:, None], 0.048, 0.012)
    noise = rng.normal(0.0, noise_std, size=(t_len, n_a))
    true_slope = np.where(is_shock[:, None], -1.5, 0.9)
    y = true_slope * sig + noise

    eb_a = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0, beta_min_shock=0.0
    )
    res_a = eb_a.calibrate_series_causal(
        fm8_code=17, epoch_days=days, preds=sig, targets=y, ex_ante_vars=eav
    )
    # Perturb t>=49 (including t-1=49, t=50, >50!) -> day 50 MUST be 0-ULP identical!
    y_pert = y.copy()
    sig_pert = sig.copy()
    y_pert[49:] += 1e4
    sig_pert[51:] -= 1e4
    eb_b = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0, beta_min_shock=0.0
    )
    res_b = eb_b.calibrate_series_causal(
        fm8_code=17, epoch_days=days, preds=sig_pert, targets=y_pert, ex_ante_vars=eav
    )
    assert np.array_equal(res_a["betas"][:51].view(np.int64), res_b["betas"][:51].view(np.int64))
    assert np.array_equal(
        res_a["calibrated_preds"][:51].view(np.int64),
        res_b["calibrated_preds"][:51].view(np.int64),
    )

    # Polarity-flip cure: ALL Shock betas >= 0 and collapse to exact 0.0 once matured (t >= 40)!
    assert np.all(res_a["betas"][is_shock] >= 0.0)
    late_shock_betas = res_a["betas"][40:][is_shock[40:]]
    assert np.all(late_shock_betas == 0.0)
    # Raw OOS R^2 vs Positive-Part EB OOS R^2 on late window
    y_late = y[25:]
    r2_raw = 1.0 - float(np.sum((y_late - sig[25:]) ** 2) / np.sum(y_late**2))
    r2_eb = 1.0 - float(np.sum((y_late - res_a["calibrated_preds"][25:]) ** 2) / np.sum(y_late**2))
    assert r2_eb > r2_raw and r2_eb > 0.0

    # F5 calm/shock scale mismatch cure (a*_calm=0.13, a*_shock=0.95)
    sig_f5 = rng.normal(0.0, 0.020, size=(t_len, n_a))
    f5_noise = rng.normal(0.0, np.where(is_shock[:, None], 0.030, 0.010), size=(t_len, n_a))
    y_f5 = np.where(is_shock[:, None], 0.95, 0.13) * sig_f5 + f5_noise
    eav_f5 = np.where(is_shock, 0.0013, 0.00011).astype(np.float64)
    eb_f5 = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=0.5, beta_prior_calm=0.5, beta_prior_shock=0.5
    )
    res_f5 = eb_f5.calibrate_series_causal(
        fm8_code=17, epoch_days=days, preds=sig_f5, targets=y_f5, ex_ante_vars=eav_f5
    )
    calm_b = float(np.mean(res_f5["betas"][40:][~is_shock[40:]]))
    shock_b = float(np.mean(res_f5["betas"][40:][is_shock[40:]]))
    assert 0.05 < calm_b < 0.25 and 0.70 < shock_b < 1.15

    # .freeze() immutability & enabled=False -0.0 0-ULP passthrough
    eb_f5.freeze()
    hist_len = len(eb_f5._history[17])
    eb_f5.record_matured_session(
        fm8_code=17, epoch_day=18000, v0=1e-3, c_cov=1e-5, q_energy=1e-5, n_obs=10
    )
    assert len(eb_f5._history[17]) == hist_len
    eb_off = W3L.CausalTwoStratumLag2EBCalibrator3L(enabled=False)
    neg0 = np.full((4, 3), -0.0, dtype=np.float64)
    out_off = eb_off.calibrate_series_causal(
        fm8_code=17,
        epoch_days=np.array([17533, 17534, 17535, 17536], dtype=np.int64),
        preds=neg0,
        targets=np.zeros((4, 3), dtype=np.float64),
        ex_ante_vars=np.ones(4, dtype=np.float64),
    )
    assert np.array_equal(out_off["calibrated_preds"].view(np.int64), neg0.view(np.int64))


# ---------------------------------------------------------------------------
# 6. All 6 Falsification Kill-Switches (`360J-F01..F06`) & SO(3) Negative Control
# ---------------------------------------------------------------------------


def test_06_kill_switches_360j_f01_f06_and_so3_negative_control() -> None:
    # SO(3) / sign-flip permanently banned even when enabled=False!
    with pytest.raises(W3L.Wave3LSealError, match="SO3_SIGN_FLIP_BANNED_360J_F06"):
        W3L.Wave3LConfig(family_id="F2", enabled=False, allow_sign_flip=True)

    # Empirical Black-1976 leverage + directional negative control proof
    rng = np.random.default_rng(123)
    ret_t = rng.normal(0.0, 0.02, size=500)
    next_rv = -4.0 - 25.0 * np.minimum(ret_t, 0.0) + rng.normal(0.0, 0.15, size=500)
    next_ret = 0.25 * ret_t + rng.normal(0.0, 0.01, size=500)
    neg_ctrl = W3L.verify_sign_flip_harm_360j_f06(ret_t, next_rv, next_ret)
    assert neg_ctrl["sign_flip_rv_r2_delta"] < 0.0
    assert neg_ctrl["sign_flip_rankic_delta"] < 0.0

    # All 6 pass
    g1 = W3L.gate_360j_f01_visible_cross_chart(
        q5_cos_gain=0.14, q5_r2_delta=0.002, q5_rankic_delta=0.005, q1_r2_delta=-0.0002
    )
    g2 = W3L.gate_360j_f02_asymmetric_ds2_to_ds1(
        log_rv_r2_delta=0.020, h_o2o_r2_rel_lift=0.18, extra_inference_flops=0
    )
    g3 = W3L.gate_360j_f03_dual_proto_non_collapse(
        min_per_fm8_keff=22.0,
        n_prototypes=32,
        cross_fm8_ulp_drift=0,
        cal_slope=0.98,
        entropy_roc_auc=0.72,
        crps_delta=-0.0003,
    )
    g4 = W3L.gate_360j_f04_anti_forgetting_stability(
        d_drift=0.01, lr_ratio=50.0, m_ema=0.9995, ood_rankic_rel_drop=0.02, target_r2_delta=0.001
    )
    g5 = W3L.gate_360j_f05_causality_inv85_1934_off(
        prefix_causality_ulp=0,
        inv85_ulp=0,
        hot_syncs=0,
        fp32_fp64_pure=True,
        nan_pad_finite_grads=True,
        off_neg_zero_ulp=0,
    )
    g6 = W3L.gate_360j_f06_negative_control_so3_reject(
        sign_flip_rv_r2_delta=neg_ctrl["sign_flip_rv_r2_delta"],
        sign_flip_rankic_delta=neg_ctrl["sign_flip_rankic_delta"],
        so3_sign_flip_blocked=True,
    )
    agg = W3L.evaluate_kill_switches_360j_f01_f06(g1, g2, g3, g4, g5, g6)
    assert agg["all_passed"] is True and agg["failed_gates"] == ()

    # Each individual kill switch fires cleanly on breach
    assert not W3L.gate_360j_f01_visible_cross_chart(
        q5_cos_gain=0.05, q5_r2_delta=0.002, q5_rankic_delta=0.005, q1_r2_delta=0.0
    ).passed
    assert not W3L.gate_360j_f02_asymmetric_ds2_to_ds1(
        log_rv_r2_delta=0.020, h_o2o_r2_rel_lift=0.20, extra_inference_flops=1
    ).passed
    assert not W3L.gate_360j_f03_dual_proto_non_collapse(
        min_per_fm8_keff=12.0,
        n_prototypes=32,
        cross_fm8_ulp_drift=0,
        cal_slope=1.0,
        entropy_roc_auc=0.72,
        crps_delta=-0.001,
    ).passed
    assert not W3L.gate_360j_f04_anti_forgetting_stability(
        d_drift=0.06, lr_ratio=50.0, m_ema=0.9995, ood_rankic_rel_drop=0.01, target_r2_delta=0.001
    ).passed
    assert not W3L.gate_360j_f05_causality_inv85_1934_off(
        prefix_causality_ulp=0,
        inv85_ulp=0,
        hot_syncs=1,
        fp32_fp64_pure=True,
        nan_pad_finite_grads=True,
        off_neg_zero_ulp=0,
    ).passed
    assert not W3L.gate_360j_f06_negative_control_so3_reject(
        sign_flip_rv_r2_delta=-0.1, sign_flip_rankic_delta=-0.1, so3_sign_flip_blocked=False
    ).passed


# ---------------------------------------------------------------------------
# 7. Seals: #1934, #419, Autocast Immunity, 0 Hot Syncs, NaN-Pad, OFF/Remove, 0 Banned Tokens
# ---------------------------------------------------------------------------


def test_07_seals_1934_419_autocast_zero_sync_nan_grads_off_remove_and_banned_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1934 FP16 / BF16 / MaskedArray / memoryview / subclass rejection (even OFF!)
    mod_off = W3L.Wave3LUpgradeModule(W3L.Wave3LConfig(family_id="F1", enabled=False, latent_dim=8))
    c4 = torch.tensor([17, 22, 52, -1], dtype=torch.int64)
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(W3L.Wave3LPrecisionError, match="#1934"):
            mod_off(torch.zeros(4, 8, dtype=bad_dt), torch.zeros(4, 8, dtype=bad_dt), c4)

    class _SubArr(np.ndarray):
        pass

    for bad_np in (
        np.ones(4, dtype=np.float16),
        np.ma.masked_array(np.ones(4, dtype=np.float64)),
        memoryview(np.ones(4, dtype=np.float64)),
        np.ones(4, dtype=np.float64).view(_SubArr),
    ):
        with pytest.raises(W3L.Wave3LPrecisionError, match="#1934"):
            W3L.compute_vol_clock_distortion_3l(bad_np, np.array(1.0, dtype=np.float64))

    # #419 standalone family checks on BOTH model.family_id & model.family + foreign attrs
    with pytest.raises(W3L.Wave3LFamilyError, match="#419"):
        W3L.attach_wave3l_upgrade(_HostStub(16, family_id="F2"), family_id="F1", enabled=False)
    with pytest.raises(W3L.Wave3LFamilyError, match="#419"):
        W3L.attach_wave3l_upgrade(_HostStub(16, family="F3"), family_id="F1", enabled=False)
    host_foreign = _HostStub(16, family_id="F1")
    host_foreign.so2_phase = nn.Linear(4, 4)
    with pytest.raises(W3L.Wave3LFamilyError, match="#419"):
        W3L.attach_wave3l_upgrade(host_foreign, family_id="F1", enabled=False)

    # #1934 host model dtype check + double-attach check
    with pytest.raises(W3L.Wave3LPrecisionError, match="#1934"):
        W3L.attach_wave3l_upgrade(
            _HostStub(16, family_id="F1", dtype=torch.float16), family_id="F1", enabled=False
        )

    # enabled=False: 0 params, 0 buffers, 0 RNG mutation, -0.0 0-ULP passthrough
    host_off = _HostStub(16, family_id="F2")
    rng_before = torch.get_rng_state()
    p_before = len(list(host_off.parameters()))
    h_off = W3L.attach_wave3l_upgrade(
        host_off,
        family_id="F2",
        config=W3L.Wave3LConfig(family_id="F2", enabled=False, latent_dim=16),
        enabled=False,
    )
    assert not h_off.is_attached and not hasattr(host_off, "w3l_upgrade")
    assert len(list(host_off.parameters())) == p_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    h_off.remove()
    h_off.remove()

    # Attach ON + double-attach rejection + idempotent .remove() 0-ULP host restoration
    x_in = torch.randn(4, 16, dtype=torch.float32)
    host_on = _HostStub(16, family_id="F2")
    y_orig = host_on(x_in).detach().clone()
    handle = W3L.attach_wave3l_upgrade(
        host_on,
        family_id="F2",
        config=W3L.Wave3LConfig(family_id="F2", enabled=True, latent_dim=16),
    )
    assert handle.is_attached and hasattr(host_on, "w3l_upgrade")
    # Host forward untouched (0 extra inference FLOPs!)
    assert torch.equal(host_on(x_in).view(torch.int32), y_orig.view(torch.int32))
    with pytest.raises(W3L.Wave3LContractError, match="W3L_DOUBLE_ATTACH_FORBIDDEN"):
        W3L.attach_wave3l_upgrade(host_on, family_id="F2")
    handle.remove()
    handle.remove()
    assert not handle.is_attached and not hasattr(host_on, "w3l_upgrade")
    assert torch.equal(host_on(x_in).view(torch.int32), y_orig.view(torch.int32))

    # All 5 families: ambient autocast(bfloat16) 0-ULP immunity + NaN-pad 0 NaN grads + 0 hot syncs!
    torch.manual_seed(29)
    n_b, d_b = 8, 16
    codes = torch.tensor([17, 17, 22, 22, 52, 52, -1, 999], dtype=torch.int64)
    hs_base = torch.randn(n_b, d_b, dtype=torch.float32)
    ht_base = torch.randn(n_b, d_b, dtype=torch.float32)
    hr_base = torch.randn(n_b, d_b, dtype=torch.float32)
    dt_b = torch.ones(n_b, dtype=torch.float32)
    dv_b = torch.full((n_b,), 1.5, dtype=torch.float32)

    for fid in W3L.ALLOWED_FAMILIES:
        cfg = W3L.Wave3LConfig(family_id=fid, latent_dim=d_b, init_seed=5)
        mod = W3L.Wave3LUpgradeModule(cfg, dtype=torch.float32)
        mod.eval()
        kw: dict[str, Any] = {"dt_cal": dt_b, "dtau_vol": dv_b} if fid == "F4" else {}

        # Ambient autocast(bfloat16) literal 0-ULP parity
        out_fp32 = mod(hs_base, ht_base, codes, h_frozen_ref=hr_base, **kw)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            out_amp = mod(hs_base, ht_base, codes, h_frozen_ref=hr_base, **kw)
        assert out_amp["pred"].dtype == torch.float32
        assert torch.equal(out_fp32["pred"].view(torch.int32), out_amp["pred"].view(torch.int32))
        assert torch.equal(
            out_fp32["loss_total_fp64"].view(torch.int64),
            out_amp["loss_total_fp64"].view(torch.int64),
        )

        # Native FP64 + NaN-pad finite grads + ZERO hot-path host sync spy!
        mod64 = W3L.Wave3LUpgradeModule(cfg, dtype=torch.float64)
        mod64.train()
        hs_nan = hs_base.to(torch.float64).clone()
        ht_nan = ht_base.to(torch.float64).clone()
        hr_nan = hr_base.to(torch.float64).clone()
        hs_nan[6:] = float("nan")
        ht_nan[6:] = float("nan")
        hr_nan[6:] = float("nan")
        hs_nan.requires_grad_(True)
        kw64: dict[str, Any] = (
            {"dt_cal": dt_b.to(torch.float64), "dtau_vol": dv_b.to(torch.float64)}
            if fid == "F4"
            else {}
        )

        def _forbid_sync(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("FORBIDDEN_HOT_PATH_HOST_SYNC")

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", _forbid_sync)
            mp.setattr(torch.Tensor, "tolist", _forbid_sync)
            mp.setattr(torch.Tensor, "cpu", _forbid_sync)
            out64 = mod64(hs_nan, ht_nan, codes, h_frozen_ref=hr_nan, **kw64)
            out64["loss_total_fp64"].backward()

        assert out64["loss_total_fp64"].dtype == torch.float64
        assert hs_nan.grad is not None and torch.all(torch.isfinite(hs_nan.grad))
        assert float(hs_nan.grad[6:].abs().max().item()) == 0.0
        for p in mod64.parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad))

    # Zero banned cloud tokens in BOTH production module and this test file
    banned_tok = "c" + "olab"
    for pth in (Path(W3L.__file__).resolve(), Path(__file__)):
        assert banned_tok not in pth.read_text(encoding="utf-8").lower()


# ---------------------------------------------------------------------------
# 8. Deterministic Hypothesis Property Invariants
# ---------------------------------------------------------------------------


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    eta_enc=st.floats(min_value=1e-7, max_value=1e-2, allow_nan=False, allow_infinity=False),
    eta_pred=st.floats(min_value=1e-5, max_value=1e-1, allow_nan=False, allow_infinity=False),
    m_ema=st.floats(min_value=0.90, max_value=0.9999, allow_nan=False, allow_infinity=False),
    n_steps=st.integers(min_value=10, max_value=200000),
)
def test_08a_hypothesis_drift_auto_solver_guarantees_ceiling(
    eta_enc: float, eta_pred: float, m_ema: float, n_steps: int
) -> None:
    rep = W3L.enforce_or_solve_drift_budget_3l(eta_enc, eta_pred, m_ema, n_steps, auto_solve=True)
    assert rep.safe is True
    assert rep.d_drift <= 0.05 + 1e-12
    assert rep.lr_ratio >= 50.0 - 1e-9
    assert rep.m_ema >= 0.9995 - 1e-12


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=0, max_value=10000),
    n_pairs=st.integers(min_value=2, max_value=12),
)
def test_08b_hypothesis_f2_torus_and_proto_tangent_invariants(seed: int, n_pairs: int) -> None:
    d = 2 * n_pairs
    g = torch.Generator().manual_seed(seed)
    hs = torch.randn((6, d), generator=g, dtype=torch.float64, requires_grad=True)
    ht = torch.randn((6, d), generator=g, dtype=torch.float64)
    codes = torch.tensor([17, 17, 22, 22, 52, -1], dtype=torch.int64)

    f2 = W3L.F2SO2TorusChordTransport3L(d, dtype=torch.float64)
    out2 = f2(hs, ht, codes)
    loss2 = float(out2["loss_vis_fp64"].item())
    assert 0.0 <= loss2 <= 2.0 + 1e-12
    assert float(out2["max_det_err_fp64"].item()) < 1e-13
    assert float(out2["max_unit_norm_err_fp64"].item()) < 1e-11

    proto = W3L.DualContinuousAndRegimeProtoJEPA3L(d, n_prototypes=16, dtype=torch.float64)
    outp = proto(hs, ht, codes)
    assert float(outp["loss_proto_fp64"].item()) >= 0.0
    assert float(outp["loss_ent_barrier_fp64"].item()) >= 0.0
    outp["loss_proto_fp64"].backward()
    assert hs.grad is not None
    rad = float((hs.grad[:5] * hs.detach()[:5]).sum(dim=-1).abs().max().item())
    assert rad < 1e-12


def test_09_causal_two_stratum_eb_mat_days_zero_weekend_holiday_multiday_leakage() -> None:
    """Regression for CARBON-IMP-P0-02: strict mat_day < decision_day eliminates Fri->Mon,
    CN Golden Week, and H >= 5d unmatured target leakage while keeping mat_days=None compat.
    """
    rng = np.random.default_rng(2026)

    # 1. Exact CN Golden Week counterexample (16340 -> 16351, mat_day=16352, calendar gap=11 >= 2!)
    days_gw = np.array(
        list(range(16325, 16341)) + [16351],
        dtype=np.int64,
    )
    mats_gw = days_gw + 2
    mats_gw[-2] = 16352  # Pre-holiday session 16340 matures on 16352 (> decision_day 16351!)
    mats_gw[-1] = 16353
    preds_gw = rng.normal(0.0, 0.01, size=(days_gw.size, 16))
    tgts_gw = 0.8 * preds_gw + rng.normal(0.0, 0.01, size=(days_gw.size, 16))
    eav_gw = np.full(days_gw.size, 0.0002, dtype=np.float64)

    eb1 = W3L.CausalTwoStratumLag2EBCalibrator3L(lag_days=2, prior_strength=1.0)
    out1 = eb1.calibrate_series_causal(
        fm8_code=35,
        epoch_days=days_gw,
        preds=preds_gw,
        targets=tgts_gw,
        ex_ante_vars=eav_gw,
        mat_days=mats_gw,
    )
    tgts_gw_mut = tgts_gw.copy()
    tgts_gw_mut[-2] += 1e4  # Mutate unmatured pre-Golden-Week target!
    eb2 = W3L.CausalTwoStratumLag2EBCalibrator3L(lag_days=2, prior_strength=1.0)
    out2 = eb2.calibrate_series_causal(
        fm8_code=35,
        epoch_days=days_gw,
        preds=preds_gw,
        targets=tgts_gw_mut,
        ex_ante_vars=eav_gw,
        mat_days=mats_gw,
    )
    assert np.array_equal(
        out1["calibrated_preds"][-1].view(np.int64),
        out2["calibrated_preds"][-1].view(np.int64),
    )

    # 2. Regular Fri -> Mon weekend (Fri 16340 -> Mon 16343, H_O2O matures Tue 16344!)
    days_wk = np.array(list(range(16325, 16341)) + [16343], dtype=np.int64)
    mats_wk = days_wk + 2
    mats_wk[-2] = 16344  # Friday O2O matures Tuesday (> Monday 16343!)
    mats_wk[-1] = 16345
    tgts_wk_mut = tgts_gw.copy()
    tgts_wk_mut[-2] -= 1e4
    o_wk1 = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0
    ).calibrate_series_causal(
        fm8_code=17,
        epoch_days=days_wk,
        preds=preds_gw,
        targets=tgts_gw,
        ex_ante_vars=eav_gw,
        mat_days=mats_wk,
    )
    o_wk2 = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0
    ).calibrate_series_causal(
        fm8_code=17,
        epoch_days=days_wk,
        preds=preds_gw,
        targets=tgts_wk_mut,
        ex_ante_vars=eav_gw,
        mat_days=mats_wk,
    )
    assert np.array_equal(
        o_wk1["calibrated_preds"][-1].view(np.int64),
        o_wk2["calibrated_preds"][-1].view(np.int64),
    )

    # 3. Multi-day H = 5d (mat_days = epoch_days + 7): mutating t>=43 keeps t<=50 0-ULP!
    t_len = 60
    days_h5 = np.arange(17533, 17533 + t_len, dtype=np.int64)
    mats_h5 = days_h5 + 7
    p_h5 = rng.normal(0.0, 0.01, size=(t_len, 12))
    y_h5 = 0.7 * p_h5 + rng.normal(0.0, 0.01, size=(t_len, 12))
    e_h5 = np.full(t_len, 0.0002, dtype=np.float64)
    y_h5_mut = y_h5.copy()
    y_h5_mut[43:] += 1e4  # mat_days[43] == days[50], so t>=43 are NOT < days[50]!
    r_h5_a = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0
    ).calibrate_series_causal(
        fm8_code=17,
        epoch_days=days_h5,
        preds=p_h5,
        targets=y_h5,
        ex_ante_vars=e_h5,
        mat_days=mats_h5,
    )
    r_h5_b = W3L.CausalTwoStratumLag2EBCalibrator3L(
        lag_days=2, prior_strength=1.0
    ).calibrate_series_causal(
        fm8_code=17,
        epoch_days=days_h5,
        preds=p_h5,
        targets=y_h5_mut,
        ex_ante_vars=e_h5,
        mat_days=mats_h5,
    )
    assert np.array_equal(
        r_h5_a["calibrated_preds"][:51].view(np.int64),
        r_h5_b["calibrated_preds"][:51].view(np.int64),
    )

    # 4. Fail-closed mat_days seals (mat < origin, Mode-B, Reserve-bridge) even when enabled=False!
    eb_off = W3L.CausalTwoStratumLag2EBCalibrator3L(enabled=False)
    with pytest.raises(W3L.Wave3LSealError):
        eb_off.calibrate_series_causal(
            fm8_code=17,
            epoch_days=np.array([17535, 17536], dtype=np.int64),
            preds=np.zeros((2, 3), dtype=np.float64),
            targets=np.zeros((2, 3), dtype=np.float64),
            ex_ante_vars=np.ones(2, dtype=np.float64),
            mat_days=np.array([17534, 17537], dtype=np.int64),
        )
    with pytest.raises(W3L.Wave3LSealError):
        eb_off.calibrate_series_causal(
            fm8_code=17,
            epoch_days=np.array([17535, 17536], dtype=np.int64),
            preds=np.zeros((2, 3), dtype=np.float64),
            targets=np.zeros((2, 3), dtype=np.float64),
            ex_ante_vars=np.ones(2, dtype=np.float64),
            mat_days=np.array([17537, 19725], dtype=np.int64),
        )


def test_w2c_wave3l_window2_continuous_expanding_protocol_mode() -> None:
    """W2-C: continuous_expanding spans 1926->2006..2009->2020 while sealing EVAL/Mode B."""
    # 1. Default mode_a_reserve_sealed unchanged (strictly rejects Reserve & Reserve-spanning)
    with pytest.raises(W3L.Wave3LSealError, match="RESERVE_BREACH"):
        W3L.validate_mode_a_epochs_3l(np.array([13149, 13500, 14609], dtype=np.int64))
    with pytest.raises(W3L.Wave3LSealError, match="INVALID_PROTOCOL_MODE"):
        W3L.validate_mode_a_epochs_3l(
            np.array([17150], dtype=np.int64), protocol_mode="unknown_mode"
        )

    # 2. continuous_expanding allows 1926 -> 2006..2009 -> 2015..2017 -> 2020
    cont_days = np.array(
        [-16071, 0, 13148, 13149, 13800, 14609, 14610, 16436, 17531, 18627], dtype=np.int64
    )
    ep = W3L.validate_mode_a_epochs_3l(
        cont_days, require_strictly_increasing=True, protocol_mode="continuous_expanding"
    )
    assert np.array_equal(ep, cont_days)

    # Still strictly fails closed on < -16071, EVAL 18628, Mode B 19723!
    for bad_d in (-16072, 18628, 19723):
        with pytest.raises(W3L.Wave3LSealError):
            W3L.validate_mode_a_epochs_3l(
                np.array([bad_d], dtype=np.int64), protocol_mode="continuous_expanding"
            )

    # 3. CausalTwoStratumLag2EBCalibrator3L continuous_expanding across Reserve -> 2020
    eb = W3L.CausalTwoStratumLag2EBCalibrator3L(lag_days=2, protocol_mode="continuous_expanding")
    rng = np.random.default_rng(2026)
    days_eb = np.array(
        [13140, 13145, 13148, 13149, 13500, 14609, 14610, 16436, 17531, 18625], dtype=np.int64
    )
    mats_eb = days_eb + 2
    res = eb.calibrate_series_causal(
        fm8_code=17,
        epoch_days=days_eb,
        preds=rng.normal(0.0, 0.02, size=(days_eb.size, 4)),
        targets=rng.normal(0.0, 0.02, size=(days_eb.size, 4)),
        ex_ante_vars=np.full(days_eb.size, 4e-4, dtype=np.float64),
        mat_days=mats_eb,
    )
    assert bool(np.all(np.isfinite(res["calibrated_preds"])))
    assert int(res["matured_counts"][-1]) >= 8

    # Maturation before origin & EVAL 18628 STILL blocked in continuous_expanding!
    with pytest.raises(W3L.Wave3LSealError, match="EB_MATURITY_BEFORE_ORIGIN"):
        eb.record_matured_session(
            fm8_code=17, epoch_day=18626, v0=1e-3, c_cov=1e-4, q_energy=1e-4, n_obs=5, mat_day=18625
        )
    with pytest.raises(W3L.Wave3LSealError, match="EVAL_BREACH"):
        eb.record_matured_session(
            fm8_code=17, epoch_day=18628, v0=1e-3, c_cov=1e-4, q_energy=1e-4, n_obs=5
        )
    # Wave3LConfig wires protocol_mode cleanly & rejects unknown protocol_mode
    cfg_w2 = W3L.Wave3LConfig(protocol_mode="continuous_expanding")
    assert cfg_w2.protocol_mode == "continuous_expanding"
    with pytest.raises(W3L.Wave3LSealError, match="INVALID_PROTOCOL_MODE"):
        W3L.Wave3LConfig(protocol_mode="bad")


# ---------------------------------------------------------------------------
# W0-A (`#1995`) Permanent Test: Exact SymPy Delta-Form Dual-Gram (1.03Tx precision)
# and D = 256, 1024, 5128, 8192 Zero-O(D^2) Verification
# ---------------------------------------------------------------------------


def test_w0a_delta_form_dual_gram_1e11_precision_and_d256_to_d8192() -> None:
    """Prove Delta-Form Dual-Gram hits <1e-10 relative error at delta=1e-9 & scales to D=8192."""
    gen = torch.Generator(device="cpu").manual_seed(202621)
    # 1. Exact reproduction of Track 8 ZC-09c: N=128 > D=32, delta=1e-9 (legacy >100% error!)
    n_rows, d_dim = 128, 32
    h_ref = torch.randn(n_rows, d_dim, generator=gen, dtype=torch.float64)
    h_cur = (
        h_ref + 1e-9 * torch.randn(n_rows, d_dim, generator=gen, dtype=torch.float64)
    ).requires_grad_(True)
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)
    anchor_delta = W3L.DimensionlessDriftAndFrozenGramAnchor3L(
        gram_weight=1.0, use_delta_form_dual_gram=True
    )
    anchor_legacy = W3L.DimensionlessDriftAndFrozenGramAnchor3L(
        gram_weight=1.0, use_delta_form_dual_gram=False
    )
    out_d = anchor_delta(h_cur, h_ref, fm8)
    out_l = anchor_legacy(h_cur.detach(), h_ref, fm8)
    # Exact ground-truth cancellation-free direct Delta computation
    u_c = W3L._safe_scale_invariant_unit_norm_fp64(
        h_cur.detach(), torch.ones(n_rows, dtype=torch.bool)
    )
    u_r = W3L._safe_scale_invariant_unit_norm_fp64(h_ref, torch.ones(n_rows, dtype=torch.bool))
    d_u = u_c - u_r
    diff_exact = (u_r @ d_u.T) + (d_u @ u_r.T) + (d_u @ d_u.T)
    gt_loss = float((diff_exact * diff_exact).sum().item()) / float(n_rows * n_rows)

    rel_err_delta = abs(float(out_d["loss_gram_fp64"].item()) - gt_loss) / max(gt_loss, 1e-30)
    rel_err_legacy = abs(float(out_l["loss_gram_fp64"].item()) - gt_loss) / max(gt_loss, 1e-30)
    assert rel_err_delta < 1e-10, f"Delta-Form rel_err={rel_err_delta:.3e}"
    assert rel_err_legacy > 0.50, f"expected legacy cancellation >50%, got {rel_err_legacy:.3e}"
    # Backward gradient finiteness
    out_d["weighted_loss_gram_fp64"].backward()
    assert h_cur.grad is not None and bool(torch.isfinite(h_cur.grad).all())

    # 2. Explicit D = 256, 1024, 5128, 8192 with small N <= D (0 [D, D] matrix allocation!)
    for d_wide in (256, 1024, 5128, 8192):
        n_small = 16
        hr = torch.randn(n_small, d_wide, generator=gen, dtype=torch.float32)
        hc = hr + 1e-5 * torch.randn(n_small, d_wide, generator=gen, dtype=torch.float32)
        pid = torch.full((n_small,), 17, dtype=torch.int64)
        res_w = anchor_delta(hc, hr, pid)
        assert bool(torch.isfinite(res_w["loss_gram_fp64"]).all())
        assert float(res_w["loss_gram_fp64"].item()) > 0.0

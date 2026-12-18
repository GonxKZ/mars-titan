#!/usr/bin/env python3
"""
Rigorous First-Principles Verification Suite for MARS-TITAN V15 Wave 5A
4-Level (Global / Layer-wise / Component-wise / Temporal), 30-Domain
Family-Specialized Learning Observability & Closed-Loop Optimization Engine.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from mars_titan.ops import wave5a_autonomous_scale_trainer_and_monitor as w5a
from mars_titan.ops import wave5a_learning_observability_4level as obs4

MOD_PATH = Path(obs4.__file__).resolve()


class _QuadraticProbeModel(nn.Module):
    """Exact quadratic objective L(w) = 0.5 * w^T A w + b^T w for analytical Hessian verification."""

    def __init__(self, eigs: Sequence[float]) -> None:
        super().__init__()
        self.family = "F1"
        self.family_id = "F1"
        d = len(eigs)
        self.w = nn.Parameter(torch.linspace(0.5, 1.5, d, dtype=torch.float32))
        self.register_buffer("a_diag", torch.tensor(list(eigs), dtype=torch.float32))
        self.register_buffer("b_vec", torch.linspace(-0.2, 0.3, d, dtype=torch.float32))

    def loss(self) -> Tensor:
        return 0.5 * torch.sum(self.a_diag * self.w * self.w) + torch.sum(self.b_vec * self.w)


class _MiniMoEMultiLayerModel(nn.Module):
    """Compact synthetic model exercising trunk layers, attention QKV, MoE router, and norm hooks."""

    def __init__(self, family: str = "F3", d_in: int = 8, d_m: int = 16) -> None:
        super().__init__()
        self.family = family
        self.family_id = family
        self.backbone = nn.Module()
        self.backbone.input_proj = nn.Linear(d_in, d_m, dtype=torch.float32)
        blk0 = nn.Module()
        blk0.norm = nn.LayerNorm(d_m, dtype=torch.float32)
        blk0.fc_up = nn.Linear(d_m, d_m, dtype=torch.float32)
        blk0.fc_down = nn.Linear(d_m, d_m, dtype=torch.float32)
        self.backbone.trunk_blocks = nn.ModuleList([blk0])
        self.backbone.q_proj = nn.Linear(d_m, d_m, dtype=torch.float32)
        self.backbone.moe_router = nn.Linear(d_m, 4, dtype=torch.float32)
        self.backbone.final_norm = nn.LayerNorm(d_m, dtype=torch.float32)
        self.backbone.head_mu = nn.Linear(d_m, 1, dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.backbone.input_proj(x))
        blk = self.backbone.trunk_blocks[0]
        h = h + blk.fc_down(torch.nn.functional.silu(blk.fc_up(blk.norm(h))))
        q = self.backbone.q_proj(h)
        _r = self.backbone.moe_router(h)
        h = self.backbone.final_norm(h + 0.1 * q)
        return self.backbone.head_mu(h).squeeze(-1)


def test_01_ast_purity_and_strict_fp32_discipline() -> None:
    src = MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden: {bare_asserts}"
    low = src.lower()
    for bad in ("co" + "lab", "or\u00e1" + "culo", "scatter_add_", "index_add_", "float" + "16", "bfloat" + "16"):
        assert bad not in low, f"Forbidden token found: {bad!r}"
    assert len(obs4.ALL_30_OBSERVABILITY_DOMAINS) == 30


def test_02_exact_central_diff_hessian_against_analytical_quadratic() -> None:
    eigs = [10.0, 5.0, 2.0, 1.0, 0.5, 0.25]
    qm = _QuadraticProbeModel(eigs)
    w_before = qm.w.detach().clone()
    g_true = qm.a_diag * qm.w.detach() + qm.b_vec
    h_g = qm.a_diag * g_true
    true_curv = float(torch.dot(g_true, h_g) / torch.dot(g_true, g_true))
    true_align = float(torch.dot(g_true, h_g) / (g_true.norm() * h_g.norm()))

    res = obs4.compute_central_diff_hessian_diagnostics_fp32(
        qm,
        qm.loss,
        effective_lr=0.1,
        n_hutchinson_vecs=4,
        n_power_iters=8,
        seed=7,
    )
    assert res["hvp_eval_ok"] == 1.0
    assert abs(res["hessian_lambda_max"] - 10.0) < 0.15
    assert abs(res["critical_lr"] - 0.20) < 0.01
    assert abs(res["local_curvature"] - true_curv) < 1e-3
    assert abs(res["grad_hessian_alignment"] - true_align) < 1e-3
    assert res["basin_stability"] == pytest.approx(0.5, abs=0.02)
    # 0-ULP bit-exact restoration of weights!
    assert torch.equal(qm.w.detach(), w_before)


def test_03_representation_geometry_cka_svcca_procrustes_tda_intrinsic_dim() -> None:
    rng = np.random.default_rng(123)
    m, d = 160, 12
    # Embed clean 2D manifold inside R^12 (with tiny orthogonal noise) -> intrinsic dim ~ 2
    u = rng.uniform(-2.0, 2.0, size=(m, 2))
    proj = rng.normal(0.0, 1.0, size=(2, d))
    h_a = u @ proj + 1e-4 * rng.normal(0.0, 1.0, size=(m, d))
    # Random orthogonal rotation Q -> CKA=1.0, Procrustes=0.0, SVCCA=1.0!
    q_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    h_b = h_a @ q_orth
    y = (u[:, 0] + 0.5 * u[:, 1]).astype(np.float64)

    geo = obs4.compute_representation_geometry_info_fp64(
        h_a, h_ref=h_b, x_in=u, y_target=y, max_points=160
    )
    assert geo["status"] == "OK"
    assert geo["linear_cka"] > 0.99999
    assert geo["svcca"] > 0.999
    assert geo["pwcca"] > 0.999
    assert geo["procrustes_dist"] < 1e-5
    assert geo["rsa_spearman"] > 0.9999
    assert 1.3 <= geo["intrinsic_dim_twonn"] <= 3.0
    assert 1.3 <= geo["intrinsic_dim_levina_bickel"] <= 3.0
    assert geo["effective_rank"] >= 1.8
    assert geo["betti0_persistence_entropy"] > 1.0
    assert geo["mutual_info_hy_nats"] > 0.1
    assert geo["trustworthiness"] > 0.95 and geo["continuity"] > 0.95


def test_04_30domain_scorecard_aurc_shift_causality_mcnemar_fdr() -> None:
    rng = np.random.default_rng(42)
    s_len, n_a = 30, 32
    y_dev = rng.normal(0.0, 0.02, size=(s_len, n_a))
    # Model has real predictive edge + well-calibrated heteroscedastic sigma
    sig_true = rng.uniform(0.005, 0.04, size=(s_len, n_a))
    noise = rng.normal(0.0, 1.0, size=(s_len, n_a)) * sig_true
    y_dev = 0.6 * rng.normal(0.0, 0.015, size=(s_len, n_a)) + noise
    mu_dev = y_dev - noise * 0.95
    mu_ridge = rng.normal(0.0, 0.005, size=(s_len, n_a))
    vm = np.ones((s_len, n_a), dtype=bool)
    x_tr = rng.normal(0.0, 1.0, size=(20, n_a, 8))
    x_ca = rng.normal(1.2, 1.5, size=(20, n_a, 8))  # intentional covariate shift!
    fm8 = np.full((s_len, n_a), 17, dtype=np.int64)
    fm8[:, 16:] = 35

    sc = obs4.compute_30domain_comprehensive_scorecard_fp64(
        y_dev=y_dev,
        mu_dev=mu_dev,
        sigma_dev=sig_true,
        valid_dev=vm,
        epistemic_dev=0.2 * sig_true,
        mu_ridge_dev=mu_ridge,
        y_train=y_dev[:15],
        valid_train=vm[:15],
        y_cal=y_dev[15:],
        valid_cal=vm[15:],
        x_train_last=x_tr,
        x_cal_last=x_ca,
        fm8_dev=fm8,
        sigma_ex_ante_dev=sig_true,
        n_params=128,
        n_bootstrap=100,
        seed=42,
    )
    assert sc["status"] == "OK"
    assert sc["10_regression"]["r2_zero"] > 0.0
    assert sc["11_classification"]["roc_auc"] > 0.65
    assert sc["12_probabilistic_prediction"]["crps"] > 0.0
    # Selective prediction: sorting by true uncertainty must beat full-coverage MSE (AURC < MSE)
    assert sc["13_uncertainty"]["aurc"] < sc["10_regression"]["mse"]
    assert sc["13_uncertainty"]["uncertainty_error_spearman"] > 0.25
    assert sc["19_21_data_quality_shift_diversity"]["covariate_shift_flag"] is True
    assert sc["22_23_causality_and_time_series"]["future_leakage_violations"] == 0
    assert sc["30_statistical_validation"]["cohens_d_mse_vs_ridge"] > 0.5
    assert sc["30_statistical_validation"]["mcnemar_p_vs_ridge"] < 0.05


def test_05_4level_engine_end_to_end_closed_loop_and_off_passthrough(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _MiniMoEMultiLayerModel(family="F3")
    x = torch.randn(16, 8, dtype=torch.float32)
    y = torch.randn(16, dtype=torch.float32)

    eng = obs4.LearningObservability4LevelEngine5A(
        model,
        obs4.LearningObservability4LevelConfig5A(
            enabled=True,
            family="F3",
            run_id="unit_test_f3",
            out_dir=tmp_path,
            enable_closed_loop_lr_guard=True,
            enable_component_u2w_equilibrium=True,
            enable_epoch_hessian=True,
            enable_epoch_activation_probe=True,
        ),
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.05)

    for _step in range(3):
        opt.zero_grad()
        pred = model(x)
        loss = torch.mean((pred - y) ** 2)
        loss.backward()
        eng.record_pre_step_gpu_(
            loss_val=loss,
            loss_components={"mse": loss},
            task_grad_cos=0.4,
            batch_samples=16,
        )
        opt.step()
        eng.record_post_step_gpu_()

    rec, action = eng.end_epoch_and_optimize(
        phase="P2_SFT",
        epoch=0,
        cal_loss=0.25,
        cal_crps=0.12,
        cal_rank_ic=0.05,
        loss_closure_hessian=lambda: torch.mean((model(x) - y) ** 2),
        forward_closure_probe=lambda: model(x),
        x_perturb_closure=lambda eps: model(x + eps * torch.ones_like(x)),
        batch_size=16,
    )
    assert rec["level1_global"]["01_gradients"]["l2_norm"] > 0.0
    assert rec["level1_global"]["02_parameter_updates"]["update_norm"] > 0.0
    assert rec["level1_global"]["03_convergence_and_curvature"]["hvp_eval_ok"] == 1.0
    assert rec["level1_global"]["28_numerical_stability"]["fp32_strict_pure"] is True
    assert len(rec["level2_layer_wise"]) >= 3
    assert len(rec["level3_component_wise"]["parameter_components"]) >= 3
    assert "backbone.moe_router" in rec["level3_component_wise"]["activation_and_module_probes"]["moe_probes"]
    assert 0.35 <= action.global_lr_scale <= 1.0
    for m_v in action.component_lr_multipliers.values():
        assert 0.50 <= m_v <= 2.00
    assert eng.jsonl_path is not None and eng.jsonl_path.is_file()
    parsed = json.loads(eng.jsonl_path.read_text(encoding="utf-8").strip())
    assert parsed["schema"] == "mars_titan_v15_wave5a_observability_4level_v1"

    # Governor integration: recommend_wsd_cooldown triggers WSD_COOLDOWN cleanly
    gov = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(family="F3", min_checks_before_stop=1, wsd_cooldown_checks=2)
    )
    dec = gov.observe_cal_checkpoint(
        epoch=0,
        model=model,
        cal_loss_series=np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64),
        cal_crps_series=np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float64),
        cal_origin_days=[17200, 17201, 17202, 17203],
        cal_mat_days=[17202, 17203, 17204, 17205],
        grad_snr=1.0,
        srank=4.0,
        dormant_pct=1.0,
        recommend_wsd_cooldown=True,
    )
    assert dec.action == "WSD_COOLDOWN"

    # OFF passthrough: zero files, zero side effects
    off_dir = tmp_path / "should_not_exist"
    eng_off = obs4.LearningObservability4LevelEngine5A(
        model,
        obs4.LearningObservability4LevelConfig5A(enabled=False, family="F3", out_dir=off_dir),
    )
    r_off, a_off = eng_off.end_epoch_and_optimize(phase="P2_SFT", epoch=0)
    assert r_off == {"enabled": False}
    assert a_off.global_lr_scale == 1.0
    assert not off_dir.exists()


def test_06_all_5_families_taxonomy_and_z3_formal_theorems() -> None:
    sample_names = {
        "F1": ["backbone.w6_family_bundle.memory.sys_q_proj.weight", "backbone.w6_family_bundle.bimac.q_proj.weight", "w3n_engine.gamma"],
        "F2": ["backbone.so2_theta", "backbone.w6_family_bundle.so4_kuramoto.kura_coupling", "backbone.w6_family_bundle.scan.raw_lambda"],
        "F3": ["backbone.w6_family_bundle.scpr_loop.attn_blocks.0.landmarks", "backbone.w6_family_bundle.scpr_loop.moe_blocks.0.router.weight", "backbone.w6_family_bundle.do_calql_critic.z_proj.weight"],
        "F4": ["backbone.liquid_log_tau.weight", "backbone.w6_family_bundle.ode_core.nlin_h.weight", "backbone.w6_family_bundle.arsenal.router_proj.weight"],
        "F5": ["backbone.tabm_r", "backbone.w6_family_bundle.core.diffx_q.weight", "backbone.w6_family_bundle.core.mmr_temp_raw", "backbone.w6_family_bundle.core.routed_w1"],
    }
    for fam, names in sample_names.items():
        comps = {obs4.classify_param_component_5a(n, fam) for n in names}
        assert len(comps) == len(names), f"{fam} collision in component mapping: {comps}"
        for n in names:
            assert obs4.classify_param_layer_5a(n).startswith("L")

    z3_res = obs4.verify_wave5a_observability_z3_theorems()
    assert len(z3_res) == 3
    for k, v in z3_res.items():
        assert v["premises_sat"] is True, f"{k} vacuous"
        assert v["neg_unsat"] is True, f"{k} counterexample"
        assert v["proved"] is True


def test_07_rng_zero_perturbation_strided_hessian_and_lag1_granger(tmp_path: Path) -> None:
    """Verifies 0-bit CPU RNG isolation on probes, strided Hessian caching, and lag-1 Granger."""
    torch.manual_seed(77)
    model = _MiniMoEMultiLayerModel(family="F2")
    x = torch.randn(16, 8, dtype=torch.float32)
    y = torch.randn(16, dtype=torch.float32)

    rng_before_h = torch.get_rng_state()
    h_res = obs4.compute_central_diff_hessian_diagnostics_fp32(
        model, lambda: torch.mean((model(x) - y) ** 2), n_hutchinson_vecs=1, n_power_iters=2, seed=5
    )
    assert h_res["hvp_eval_ok"] == 1.0
    assert h_res["hvp_error"] is None
    assert torch.equal(rng_before_h, torch.get_rng_state())

    rng_before_p = torch.get_rng_state()
    p_res = obs4.probe_epoch_activations_and_components_5a(model, lambda: model(x), family="F2")
    assert p_res["probe_error"] is None
    assert torch.equal(rng_before_p, torch.get_rng_state())

    eng = obs4.LearningObservability4LevelEngine5A(
        model,
        obs4.LearningObservability4LevelConfig5A(
            enabled=True,
            family="F2",
            run_id="stride_test",
            out_dir=tmp_path,
            hessian_every_n_epochs=2,
            hessian_hutchinson_vecs=1,
            hessian_power_iters=2,
        ),
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    for ep in range(3):
        opt.zero_grad()
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        eng.record_pre_step_gpu_(loss_val=loss, batch_samples=16)
        opt.step()
        eng.record_post_step_gpu_()
        rec, _ = eng.end_epoch_and_optimize(
            phase="P2_SFT",
            epoch=ep,
            cal_loss=0.1,
            loss_closure_hessian=lambda: torch.mean((model(x) - y) ** 2),
            batch_size=16,
        )
        c_blk = rec["level1_global"]["03_convergence_and_curvature"]
        if ep == 1:
            assert c_blk.get("hvp_cached_from_prev_epoch") is True
        else:
            assert "hvp_cached_from_prev_epoch" not in c_blk
            assert c_blk["hvp_eval_ok"] == 1.0


def test_08_property_and_edge_cases_all_30_domains() -> None:
    """Property & adversarial edge-case test: aligned 44-metric geometry/info,
    overparameterized adjusted_r2 stability, extreme scales (1e-10..1e6), NaN/Inf
    injection, and constant-column invariance across all 30 domains."""
    rng = np.random.default_rng(2026)
    s_n, a_n, d_h, d_x = 12, 32, 16, 24
    x_probe = rng.standard_normal((s_n, a_n, d_x)).astype(np.float64)
    w_true = rng.standard_normal((d_x, d_h)).astype(np.float64) * 0.3
    h_p1 = x_probe @ w_true + 0.1 * rng.standard_normal((s_n, a_n, d_h))
    h_p3 = h_p1 * 1.15 + 0.05 * rng.standard_normal((s_n, a_n, d_h))
    y_probe = (h_p3[:, :, 0] * 0.5 + 0.05 * rng.standard_normal((s_n, a_n))).astype(np.float64)

    # 1. Subsampled h_ref (256 rows) vs full h_cur (384 rows) + aligned x_probe & y_probe
    h_p1_flat = h_p1.reshape(-1, d_h)
    stride = max(1, h_p1_flat.shape[0] // 256)
    h_p1_sub = h_p1_flat[np.arange(0, h_p1_flat.shape[0], stride)[:256]]
    rep = obs4.compute_representation_geometry_info_fp64(
        h_p3.reshape(-1, d_h),
        h_ref=h_p1_sub,
        x_in=x_probe.reshape(-1, d_x),
        y_target=y_probe.reshape(-1),
        max_points=256,
    )
    assert rep["status"] == "OK"
    assert 0.5 < rep["linear_cka"] <= 1.0
    assert 0.5 < rep["svcca"] <= 1.0
    assert 0.5 < rep["pwcca"] <= 1.0
    assert 0.5 < rep["rsa_spearman"] <= 1.0
    assert rep["procrustes_dist"] >= 0.0
    assert rep["trustworthiness"] > 0.5
    assert rep["continuity"] > 0.5
    assert rep["knn_neighborhood_preservation"] > 0.0
    assert rep["info_x_mi_proxy"] > 0.0
    assert rep["fisher_separability"] > 0.0
    assert rep["mutual_info_hy_nats"] > 0.0
    assert rep["information_bottleneck_ratio"] > 0.0

    # 2. Extreme scale & NaN/Inf injection resilience on representation probe
    for scale in (1e-10, 1e6):
        h_sc = h_p3.reshape(-1, d_h) * scale
        h_sc[0, 0] = np.nan
        h_sc[1, 1] = np.inf
        r_sc = obs4.compute_representation_geometry_info_fp64(h_sc, max_points=128)
        assert r_sc["status"] == "OK"
        for k_v, val in r_sc.items():
            if isinstance(val, float):
                assert math.isfinite(val), f"Non-finite {k_v} at scale={scale}"

    # 3. Overparameterized adjusted_r2 stability (N_params = 500_000 >> N_obs = 600)
    y_dev = rng.standard_normal((15, 40)).astype(np.float64) * 0.02
    mu_dev = y_dev * 0.25 + rng.standard_normal((15, 40)) * 0.005
    sig_dev = np.full_like(y_dev, 0.02)
    val_dev = np.ones_like(y_dev, dtype=bool)
    x_ca = rng.standard_normal((10, 40, 114)).astype(np.float64)
    sc = obs4.compute_30domain_comprehensive_scorecard_fp64(
        y_dev=y_dev,
        mu_dev=mu_dev,
        sigma_dev=sig_dev,
        valid_dev=val_dev,
        x_cal_last=x_ca,
        n_params=500_000,
    )
    adj_r2 = sc["10_regression"]["adjusted_r2"]
    r2_m = sc["10_regression"]["r2_mean"]
    assert math.isfinite(adj_r2)
    assert abs(adj_r2 - r2_m) < 0.5, f"Overparameterized adjusted_r2 exploded: {adj_r2} vs {r2_m}"

    # 4. Constant-column / zero-variance edge case must never raise or emit NaN/Inf
    sc_const = obs4.compute_30domain_comprehensive_scorecard_fp64(
        y_dev=np.zeros((8, 16), dtype=np.float64),
        mu_dev=np.zeros((8, 16), dtype=np.float64),
        sigma_dev=np.full((8, 16), 1e-6, dtype=np.float64),
        valid_dev=np.ones((8, 16), dtype=bool),
        n_params=100_000,
    )
    assert sc_const["status"] == "OK"
    assert math.isfinite(sc_const["10_regression"]["mse"])
    assert math.isfinite(sc_const["10_regression"]["adjusted_r2"])


def test_09_cautious_adamw_bounded_trust_region_and_eps() -> None:
    """Verify RoleRoutedCautiousOptimizer5 cures 1,000x Cautious shock blowup (floor 0.5),
    40M eps=1e-8 variance amplification (eps=1e-6), and bounds per-tensor u2w <= 5%."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "run_w5_camp_opt_test",
        str(Path(obs4.__file__).resolve().parents[3] / "scripts" / "run_wave5_full_stack_5family_campaign.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    torch.manual_seed(909)
    head_p = nn.Parameter(torch.randn(16, 4, dtype=torch.float32) * 0.05)
    sparse_p = nn.Parameter(torch.randn(32, dtype=torch.float32) * 0.1)
    opt = mod.RoleRoutedCautiousOptimizer5(
        [("readout_trigeo_dist.weight", head_p), ("w3m_engram_memory.bias", sparse_p)],
        lr_matrix=2e-3,
        lr_adamw=0.5,  # Deliberately huge LR to stress trust-region cap
        weight_decay=0.0,
        enable_normuon=False,
    )
    assert opt.eps == pytest.approx(1e-6)

    # Step 1: establish positive momentum
    head_p.grad = torch.ones_like(head_p) * 10.0
    sparse_p.grad = torch.zeros_like(sparse_p)
    w0 = head_p.detach().clone()
    opt.step()
    dw1 = float((head_p.detach() - w0).pow(2).sum().sqrt().item())
    w0_n = max(1e-2, float(w0.pow(2).sum().sqrt().item()))
    assert dw1 / w0_n <= 0.050001, f"Per-tensor trust-region cap violated: {dw1 / w0_n}"

    # Step 2: 95% regime sign-flip shock (only 3/64 entries agree -> mask.mean() ~ 0.047)
    g_shock = -torch.ones_like(head_p) * 10.0
    g_shock[0, :3] = 10.0
    head_p.grad = g_shock
    sparse_p.grad = torch.zeros_like(sparse_p)
    w1 = head_p.detach().clone()
    opt.step()
    dw2 = float((head_p.detach() - w1).pow(2).sum().sqrt().item())
    w1_n = max(1e-2, float(w1.pow(2).sum().sqrt().item()))
    assert dw2 / w1_n <= 0.050001, f"Shock step exploded beyond 5% trust cap: {dw2 / w1_n}"

    stats = opt.get_optimizer_moment_stats()
    assert stats["adam_variance_adaptation_mean"] <= 1.01e6, (
        f"Dormant variance adaptation still exploded: {stats['adam_variance_adaptation_mean']}"
    )


def test_10_canonical_546_indicator_ledger_zero_gaps() -> None:
    """Certify exact 546/546 indicator coverage across all 30 categories with 0 unmapped items
    and honest N/A_STRICT_FP32_CONTRACT marking on forbidden FP16/BF16/INT8 metrics."""
    total_defined = sum(len(v) for v in obs4.CANONICAL_546_INDICATORS_BY_CATEGORY.values())
    assert len(obs4.CANONICAL_546_INDICATORS_BY_CATEGORY) == 30
    assert total_defined == 546, f"Expected exact 546 canonical indicators, got {total_defined}"

    rng = np.random.default_rng(546)
    s_n, a_n = 12, 24
    y_dev = rng.standard_normal((s_n, a_n)) * 0.02
    mu_dev = 0.2 * y_dev + rng.standard_normal((s_n, a_n)) * 0.005
    val_dev = np.ones((s_n, a_n), dtype=bool)
    x_p = rng.standard_normal((s_n, a_n, 114))
    h_p = rng.standard_normal((s_n, a_n, 32))
    base_summary = {
        "latest_epoch_4level": {
            "level1_global": {
                "01_gradients": {"l2_norm": 0.5, "gsnr": 1.2, "density": 0.9},
                "02_parameter_updates": {"effective_lr": 1e-3, "adam_variance_adaptation_mean": 5e4},
                "03_convergence_and_curvature": {"hessian_lambda_max": 12.0, "basin_stability": 0.95},
                "04_loss_function": {"train_loss_mean": 0.1, "cal_loss": 0.12},
                "27_compute_efficiency": {"flops_per_step_est": 1e9, "samples_per_sec": 300.0},
                "28_numerical_stability": {"fp32_strict_pure": True, "nonfinite_grad_steps": 0},
            },
            "level2_layer_wise": {"L00": {"update_to_weight_ratio": 1e-3, "grad_l2_norm": 0.2}},
            "level3_component_wise": {
                "parameter_components": {
                    "f3_scpr_attention": {"gsnr": 1.1},
                    "f3_moe_experts": {"gsnr": 0.9},
                    "w3m_engram_memory": {"gsnr": 0.8},
                },
                "activation_and_module_probes": {"act_rms_mean": 0.7, "dead_neuron_pct": 0.01},
            },
        },
        "scorecard_30domain": obs4.compute_30domain_comprehensive_scorecard_fp64(
            y_dev=y_dev,
            mu_dev=mu_dev,
            sigma_dev=np.full_like(y_dev, 0.02),
            valid_dev=val_dev,
            x_cal_last=x_p,
            n_params=100_000,
        ),
        "05_06_representation_geometry_and_info": obs4.compute_representation_geometry_info_fp64(
            h_p.reshape(-1, 32), x_in=x_p.reshape(-1, 114), y_target=y_dev.reshape(-1), max_points=128
        ),
        "08_learning_efficiency": {"learning_curve_slope": -0.05, "learning_curve_area": 1.5, "total_samples_seen": 1000},
        "25_reinforcement_learning": {"net_sharpe_1x": 0.5, "constraint_violations": 0},
        "26_reasoning_and_planning": {"looped_l2_cal_mse_gain": 1e-4, "constraint_satisfaction_rate": 1.0},
        "29_transfer_and_continual_learning": {"jepa_drift_forgetting": 0.002, "cross_phase_cka_retention": {"P1_to_P3": 0.99}},
    }
    ledger = obs4.build_canonical_546_indicator_ledger_fp64(
        summary_payload=base_summary,
        y_dev=y_dev,
        mu_dev=mu_dev,
        valid_dev=val_dev,
        x_probe_cal=x_p,
        h_probe_cal=h_p,
        family="F3",
    )
    assert ledger["categories_count"] == 30
    assert ledger["total_indicators"] == 546
    assert ledger["unmapped_count"] == 0
    assert ledger["na_strict_fp32_contract_count"] == 7
    assert ledger["measured_count"] == 539
    assert ledger["by_category"]["28_numerical_stability"]["fp32_vs_bf16_divergence"]["status"] == "N/A_STRICT_FP32_CONTRACT"
    assert ledger["by_category"]["14_robustness"]["local_lipschitz_constant"]["value"] > 0.0
    assert ledger["by_category"]["23_time_series_and_sequences"]["dtw_distance"]["value"] >= 0.0





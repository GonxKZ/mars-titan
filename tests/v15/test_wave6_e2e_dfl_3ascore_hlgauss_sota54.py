#!/usr/bin/env python3
"""Permanent Cold-CPU First-Principles Verification Suite for Wave 6 E2E DFL,
Single-Point 3A-SCoRE OOD, 5T-NDG Lifecycle Certificates, SOTA-Cert-54,
HL-Gauss (K=51) / Cal-QL->SPO RL, CS-Trust-TTC, and RIW-MQ Online Adaptation (`#2030`).
"""

from __future__ import annotations

import ast
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.v15.rl_worlds import wave6_e2e_dfl_3ascore_hlgauss_sota54 as w6

PROD_PATH = Path(w6.__file__).resolve()


# ---------------------------------------------------------------------------
# 1. Static AST, Precision & Forbidden-Token Hygiene Gates
# ---------------------------------------------------------------------------


def test_01_static_ast_hygiene_and_forbidden_tokens() -> None:
    """Verify 0 bare asserts, 0 FP16/BF16, 0 scatter/index_add_, 0 cuSOLVER, 0 .item() in prod."""
    src = PROD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in production module at lines {bare_asserts}"

    forbidden_substrings = (
        "float16",
        "bfloat16",
        ".half(",
        ".bfloat16(",
        "scatter_add_",
        "index_add_",
        "np.linalg.inv",
        "torch.linalg.inv",
        "torch.linalg.pinv",
        "torch.linalg.eigh",
        "torch.linalg.svd",
        "torch.linalg.cholesky",
        "cholesky_ex",
        ".item(",
    )
    for tok in forbidden_substrings:
        assert tok not in src, f"Forbidden token {tok!r} found in {PROD_PATH.name}"

    # Verify strict IEEE-754 validator rejects integer/half-like dtypes
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.validate_strict_fp_torch_6(torch.zeros(4, dtype=torch.int32), "bad_int")
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.validate_strict_fp_torch_6(torch.zeros(4, dtype=torch.int64), "bad_i64")


def test_02_mode_a_and_window2_temporal_seals() -> None:
    """Verify Mode-A Reserve vs Window-2 continuous_expanding GFC and hard EVAL/Mode-B blocks."""
    # Pre-1926, EVAL (>18627), Mode-B (>=19723), unknown protocol fail closed in BOTH modes
    for mode in w6.VALID_PROTOCOL_MODES:
        with pytest.raises(w6.Wave6E2ESealError):
            w6.validate_mode_a_day_6(w6.MODE_A_MIN_EPOCH_DAY - 1, protocol_mode=mode)
        with pytest.raises(w6.Wave6E2ESealError):
            w6.validate_mode_a_day_6(w6.DEV_END_EPOCH_DAY + 1, protocol_mode=mode)
        with pytest.raises(w6.Wave6E2ESealError):
            w6.validate_mode_a_day_6(w6.MODE_B_START_EPOCH_DAY, protocol_mode=mode)

    with pytest.raises(w6.Wave6E2ESealError):
        w6.validate_mode_a_day_6(15000, protocol_mode="invalid_mode")  # type: ignore[arg-type]

    # GFC 2008 day (14137): blocked under mode_a_reserve_sealed, allowed under continuous_expanding
    with pytest.raises(w6.Wave6E2ESealError):
        w6.validate_mode_a_day_6(14137, protocol_mode=w6.PROTOCOL_MODE_RESERVE_SEALED)
    assert (
        w6.validate_mode_a_day_6(14137, protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING)
        == 14137
    )
    assert (
        w6.validate_mode_a_day_6(-16071, protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING)
        == -16071
    )


# ---------------------------------------------------------------------------
# 2. `[E1a]` WoodburyConicKKTDFL6 — Gradcheck, stop_grad(sigma), CN Homotopy & N=15,300
# ---------------------------------------------------------------------------


def test_03_woodbury_dfl_elliptical_cvar_and_0ulp_off() -> None:
    """Verify exact analytical Student-t elliptical CVaR multiplier and 0-ULP OFF parity."""
    from scipy import integrate, stats

    # Verify exact quadrature parity of unit-variance Student-t ES_alpha / Gaussian ES_alpha!
    for nu, alpha in ((3.0, 0.01), (5.0, 0.05), (10.0, 0.05), (20.0, 0.05)):
        scale = math.sqrt((nu - 2.0) / nu)
        q_t = float(stats.t.ppf(alpha, df=nu))
        es_t_quad, _ = integrate.quad(
            lambda x, s=scale, d=nu: -s * x * float(stats.t.pdf(x, df=d)), -np.inf, q_t
        )
        es_t_quad /= alpha
        z_g = float(stats.norm.ppf(alpha))
        es_g = float(stats.norm.pdf(z_g)) / alpha
        expected = max(1.0, es_t_quad / es_g)
        got = w6.compute_elliptical_student_t_cvar_multiplier_fp64(nu, alpha)
        assert abs(got - expected) < 1e-11

    # Strict tail monotonicity at alpha=0.01 (extreme tail) and alpha=0.05 (nu >= 5)
    m3_01 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(3.0, 0.01)
    m5_01 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(5.0, 0.01)
    m20_01 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(20.0, 0.01)
    mg_01 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(1e7, 0.01)
    assert m3_01 > m5_01 > m20_01 > mg_01 == 1.0

    m5_05 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(5.0, 0.05)
    m10_05 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(10.0, 0.05)
    m20_05 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(20.0, 0.05)
    mg_05 = w6.compute_elliptical_student_t_cvar_multiplier_fp64(1e7, 0.05)
    assert m5_05 > m10_05 > m20_05 > mg_05 == 1.0

    # 0-ULP OFF toggle returns exact bit-identical copy of w_prev
    layer_off = w6.WoodburyConicKKTDFL6(w6.WoodburyConicKKTConfig6(enabled=False))
    wp = torch.tensor([[0.05, -0.0, 0.02, -0.07]], dtype=torch.float32)
    out_off = layer_off(
        torch.randn(1, 4),
        torch.full((1, 4), 0.02),
        wp,
        torch.full((1, 4), 5e-4),
        torch.full((1, 4), 1e-3),
    )
    assert torch.equal(out_off.view(torch.int32), wp.view(torch.int32))


def test_04_woodbury_dfl_fp64_gradcheck_dn_and_stop_grad_sigma() -> None:
    """Verify FP64 gradcheck < 1e-6 on interior optimum, stop_grad(sigma_cal), and masked-NaN."""
    torch.manual_seed(7)
    b_sz, n_a, k_f = 1, 8, 3
    r_hat = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.025).requires_grad_(True)
    sigma_cal = (torch.rand(b_sz, n_a, dtype=torch.float64) * 0.14 + 0.18).requires_grad_(True)
    eta_risk = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.08).requires_grad_(True)
    w_prev = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.02).requires_grad_(True)
    c1 = torch.full((b_sz, n_a), 0.0005, dtype=torch.float64, requires_grad=True)
    c2 = torch.full((b_sz, n_a), 0.001, dtype=torch.float64, requires_grad=True)
    b_tilde = (torch.randn(b_sz, n_a, k_f, dtype=torch.float64) * 0.10).requires_grad_(True)
    a_f = torch.randn(b_sz, k_f, k_f, dtype=torch.float64) * 0.10
    f_mat = (
        torch.einsum("bik,bjk->bij", a_f, a_f)
        + 0.08 * torch.eye(k_f, dtype=torch.float64).unsqueeze(0)
    ).requires_grad_(True)
    vm = torch.ones(b_sz, n_a, dtype=torch.bool)
    vm[0, -1] = False

    cfg = w6.WoodburyConicKKTConfig6(
        enabled=True,
        max_factors_k=32,
        lambda_var=8.0,
        lambda_cvar=2.0,
        max_weight=0.30,
        equality_mode=True,
        cn_long_only_homotopy=0.0,
        n_newton_iters=45,
        n_bisect_proj=48,
    )

    def _fn(
        r_: torch.Tensor,
        er_: torch.Tensor,
        wp_: torch.Tensor,
        c1_: torch.Tensor,
        c2_: torch.Tensor,
        b_: torch.Tensor,
        f_: torch.Tensor,
    ) -> torch.Tensor:
        return w6.woodbury_conic_kkt_solve_6(
            r_,
            sigma_cal,
            wp_,
            c1_,
            c2_,
            eta_risk=er_,
            b_tilde=b_,
            f_mat=f_,
            valid_mask=vm,
            cfg=cfg,
        )

    assert torch.autograd.gradcheck(
        _fn, (r_hat, eta_risk, w_prev, c1, c2, b_tilde, f_mat), eps=1e-6, atol=1e-6, rtol=1e-5
    )

    # Mandatory stop_grad(sigma_cal): exact None (0.0) into sigma_cal while all others flow!
    w_out = _fn(r_hat, eta_risk, w_prev, c1, c2, b_tilde, f_mat)
    (w_out * torch.linspace(-1.0, 1.0, n_a, dtype=torch.float64).unsqueeze(0)).sum().backward()
    assert sigma_cal.grad is None, "stop_grad(sigma_cal) violated!"
    assert eta_risk.grad is not None and float(eta_risk.grad.detach().abs().max()) > 1e-4
    assert b_tilde.grad is not None and float(b_tilde.grad.detach().abs().max()) > 1e-4
    assert f_mat.grad is not None and float(f_mat.grad.detach().abs().max()) > 1e-4
    assert float(w_out[0, -1].detach()) == 0.0
    assert abs(float(w_out.detach().sum())) < 1e-12

    # Masked-NaN/Inf isolation: invalid slot poisoned with NaN has exact 0-ULP fwd+bwd effect!
    r_nan = r_hat.detach().clone()
    r_nan[0, -1] = float("nan")
    r_nan.requires_grad_(True)
    er_nan = eta_risk.detach().clone()
    er_nan[0, -1] = float("inf")
    er_nan.requires_grad_(True)
    w_nan = w6.woodbury_conic_kkt_solve_6(
        r_nan,
        sigma_cal.detach(),
        w_prev.detach(),
        c1.detach(),
        c2.detach(),
        eta_risk=er_nan,
        b_tilde=b_tilde.detach(),
        f_mat=f_mat.detach(),
        valid_mask=vm,
        cfg=cfg,
    )
    assert torch.equal(w_nan.detach().view(torch.int64), w_out.detach().view(torch.int64))
    w_nan.sum().backward()
    assert r_nan.grad is not None and bool(torch.isfinite(r_nan.grad).all())
    assert er_nan.grad is not None and bool(torch.isfinite(er_nan.grad).all())


def test_05_woodbury_dfl_cn_long_only_homotopy_gradcheck() -> None:
    """Verify FP64 gradcheck < 1e-6 on CN long-only homotopy (active cap + cash-holding cap)."""
    torch.manual_seed(7)
    b_sz, n_a, k_f = 1, 8, 3
    sigma_cal = torch.rand(b_sz, n_a, dtype=torch.float64) * 0.02 + 0.03
    b_tilde = torch.randn(b_sz, n_a, k_f, dtype=torch.float64) * 0.06
    a_f = torch.randn(b_sz, k_f, k_f, dtype=torch.float64) * 0.06
    f_mat = torch.einsum("bik,bjk->bij", a_f, a_f) + 0.05 * torch.eye(
        k_f, dtype=torch.float64
    ).unsqueeze(0)
    vm = torch.ones(b_sz, n_a, dtype=torch.bool)
    vm[0, -1] = False

    # Active cap: gross_limit_cn = 0.60, max_weight = 0.25, strictly long-only [0, 0.25]
    cfg_act = w6.WoodburyConicKKTConfig6(
        enabled=True,
        lambda_var=4.0,
        lambda_cvar=1.0,
        max_weight=0.25,
        gross_limit_cn=0.60,
        equality_mode=False,
        cn_long_only_homotopy=1.0,
        n_newton_iters=50,
    )
    r_cn = (torch.rand(b_sz, n_a, dtype=torch.float64) * 0.015 + 0.010).requires_grad_(True)
    er_cn = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.05).requires_grad_(True)
    wp_cn = (torch.rand(b_sz, n_a, dtype=torch.float64) * 0.03).requires_grad_(True)
    c1_cn = torch.full((b_sz, n_a), 0.001, dtype=torch.float64, requires_grad=True)
    c2_cn = torch.full((b_sz, n_a), 0.002, dtype=torch.float64, requires_grad=True)

    def _fn_act(
        r_: torch.Tensor, er_: torch.Tensor, wp_: torch.Tensor, c1_: torch.Tensor, c2_: torch.Tensor
    ) -> torch.Tensor:
        return w6.woodbury_conic_kkt_solve_6(
            r_,
            sigma_cal,
            wp_,
            c1_,
            c2_,
            eta_risk=er_,
            b_tilde=b_tilde,
            f_mat=f_mat,
            valid_mask=vm,
            cfg=cfg_act,
        )

    assert torch.autograd.gradcheck(
        _fn_act, (r_cn, er_cn, wp_cn, c1_cn, c2_cn), eps=1e-6, atol=1e-6, rtol=1e-5
    )
    w_act = _fn_act(r_cn, er_cn, wp_cn, c1_cn, c2_cn).detach()
    assert float(w_act.min()) >= -1e-12
    assert abs(float(w_act.sum()) - 0.60) < 1e-10

    # Homotopy intermediate tau = 0.5 allows bounded short down to -0.5 * max_weight
    cfg_mid = w6.WoodburyConicKKTConfig6(
        enabled=True,
        lambda_var=2.0,
        max_weight=0.20,
        gross_limit_cn=0.50,
        equality_mode=False,
        cn_long_only_homotopy=0.5,
        n_newton_iters=40,
    )
    w_mid = w6.woodbury_conic_kkt_solve_6(
        torch.tensor([[-0.08, -0.05, 0.04, 0.03, 0.02, 0.01, -0.04, 0.0]], dtype=torch.float64),
        sigma_cal,
        torch.zeros_like(sigma_cal),
        c1_cn.detach(),
        c2_cn.detach(),
        valid_mask=vm,
        cfg=cfg_mid,
    )
    assert float(w_mid.min()) >= -0.10 - 1e-12 and float(w_mid.min()) < -1e-3


@pytest.mark.parametrize("n_assets", [64, 500, 4096, 15300])
def test_06_woodbury_dfl_scale_breadth_and_f5_tabm_factors(n_assets: int) -> None:
    """Verify O(N K^2) Woodbury DFL across N = 64..15,300 with K = 32 (24 market + 8 F5 TabM)."""
    torch.manual_seed(11)
    layer = w6.WoodburyConicKKTDFL6(
        w6.WoodburyConicKKTConfig6(
            enabled=True,
            max_factors_k=32,
            equality_mode=True,
            max_weight=0.05,
            n_newton_iters=8,
            n_bisect_proj=32,
        )
    )
    r_hat = torch.randn(1, n_assets, dtype=torch.float32) * 0.015
    sig = torch.full((1, n_assets), 0.02, dtype=torch.float32)
    wp = torch.zeros(1, n_assets, dtype=torch.float32)
    c1 = torch.full((1, n_assets), 5e-4, dtype=torch.float32)
    c2 = torch.full((1, n_assets), 1e-3, dtype=torch.float32)
    b_mkt = torch.randn(1, n_assets, 24, dtype=torch.float32) * 0.05
    tabm_m = torch.randn(1, n_assets, 8, dtype=torch.float32) * 0.01
    b32 = layer.append_f5_tabm_epistemic_factors(b_mkt, tabm_m, max_factors_k=32)
    assert b32.shape == (1, n_assets, 32)
    vm = torch.ones(1, n_assets, dtype=torch.bool)
    vm[0, -1] = False

    tracemalloc.start()
    w_out = layer(r_hat, sig, wp, c1, c2, b_tilde=b32, valid_mask=vm)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert w_out.shape == (1, n_assets)
    assert w_out.dtype == torch.float32
    assert bool(torch.isfinite(w_out).all())
    assert float(w_out[0, -1]) == 0.0
    assert abs(float(w_out.sum())) < 1e-4
    # A dense [15300, 15300] FP64 matrix would consume 1,872 MB; Python overhead must stay tiny!
    assert peak_bytes < 50_000_000


# ---------------------------------------------------------------------------
# 3. `[E1b]` SinglePoint3ASCoREAbstain6 — 3-Axis OOD, 0 White-Noise Turnover, D=256..8192
# ---------------------------------------------------------------------------


def test_07_3ascore_all_5_families_white_noise_0_turnover_and_crash_0_floor() -> None:
    """Verify F1..F5 epistemic hook, single-point lock, 0.0 white-noise TO, 0.0 crash floor."""
    rng = np.random.default_rng(19)
    n_a = 64

    # Unified family-native epistemic extraction across ALL 5 standalone families
    fam_payloads = {
        "F1": {"memory_surprise": rng.uniform(0.01, 0.2, n_a)},
        "F2": {"phase_dispersion": rng.uniform(0.01, 0.2, n_a)},
        "F3": {
            "router_entropy": rng.uniform(0.01, 0.2, n_a),
            "loop_residual": rng.uniform(0.01, 0.2, n_a),
        },
        "F4": {"tool_disagreement": rng.uniform(0.01, 0.2, n_a)},
        "F5": {"tabm_members": rng.normal(0.0, 0.05, size=(n_a, 8))},
    }
    for fam, payload in fam_payloads.items():
        u = w6.get_epistemic_uncertainty(fam, payload)  # type: ignore[arg-type]
        assert u.shape == (n_a,) and bool(np.all(u >= 0.0))

    # Fit SinglePoint3ASCoREAbstain6 on D=256..8192 (test D=2048 JL projection!)
    d_wide = 2048
    x_tr = rng.standard_normal((120, d_wide)).astype(np.float32)
    x_ca = rng.standard_normal((80, d_wide)).astype(np.float32)
    u_ca = rng.uniform(0.02, 0.10, 80).astype(np.float32)
    r_ca = rng.uniform(0.0, 0.3, 80).astype(np.float32)
    days_ca = np.arange(16500, 16580, dtype=np.int64)

    gate_eng = w6.SinglePoint3ASCoREAbstain6(
        w6.SinglePoint3ASCoREConfig6(
            enabled=True,
            white_noise_snr_floor=0.15,
            protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )
    )
    fit_info = gate_eng.fit_train_and_cal(
        x_train=x_tr, x_cal=x_ca, u_epi_cal=u_ca, regime_nov_cal=r_ca, cal_origin_days=days_ca
    )
    assert fit_info["fitted"] == 1.0 and 0.0 <= fit_info["oas_rho"] <= 1.0

    # 1) Pure white-noise signal (< white_noise_snr_floor) => EXACT 0.0 gate & 0.0 DFL turnover!
    sig_cur = np.full(n_a, 0.02, dtype=np.float32)
    mu_wn = rng.normal(0.0, 1e-4, n_a).astype(np.float32)  # SNR ~ 0.005 << 0.15
    res_wn = gate_eng.gate_once(
        mu_raw=mu_wn,
        sigma_cal=sig_cur,
        x_feat=rng.standard_normal((n_a, d_wide)).astype(np.float32),
        u_epi=rng.uniform(0.02, 0.08, n_a).astype(np.float32),
        regime_nov=0.1,
    )
    assert res_wn["white_noise_abstained"] is True
    assert np.all(res_wn["gate"] == 0.0) and np.all(res_wn["mu_gated"] == 0.0)
    # Pass into Woodbury DFL from w_prev = 0 -> EXACT 0.0 turnover!
    dfl = w6.WoodburyConicKKTDFL6(w6.WoodburyConicKKTConfig6(enabled=True, n_newton_iters=15))
    w_wn = dfl(
        torch.from_numpy(res_wn["mu_gated"]).unsqueeze(0),
        torch.from_numpy(sig_cur).unsqueeze(0),
        torch.zeros(1, n_a, dtype=torch.float32),
        torch.full((1, n_a), 5e-4, dtype=torch.float32),
        torch.full((1, n_a), 1e-3, dtype=torch.float32),
    )
    assert float(w_wn.abs().sum()) == 0.0

    # 2) Extreme crash OOD shock => g_min = 0.0 (ZERO forced crash exposure!)
    mu_strong = np.full(n_a, 0.05, dtype=np.float32)
    res_crash = gate_eng.gate_once(
        mu_raw=mu_strong,
        sigma_cal=sig_cur,
        x_feat=(rng.standard_normal((n_a, d_wide)) * 10.0).astype(np.float32),
        u_epi=np.full(n_a, 50.0, dtype=np.float32),
        regime_nov=50.0,
    )
    assert float(np.max(res_crash["gate"])) == 0.0
    assert float(np.max(np.abs(res_crash["mu_gated"]))) == 0.0

    # 3) Single-point idempotency lock prevents double/triple shrinking (g^3)!
    with pytest.raises(w6.Wave6E2EIntegrityError, match="DOUBLE_SHRINK_VIOLATION"):
        gate_eng.gate_once(
            mu_raw=res_crash["mu_gated"],
            sigma_cal=sig_cur,
            x_feat=rng.standard_normal((n_a, d_wide)).astype(np.float32),
            u_epi=np.full(n_a, 0.05, dtype=np.float32),
            regime_nov=0.1,
            already_gated=res_crash["already_gated"],
        )

    # 4) 0-ULP OFF parity
    gate_off = w6.SinglePoint3ASCoREAbstain6(w6.SinglePoint3ASCoREConfig6(enabled=False))
    res_off = gate_off.gate_once(
        mu_raw=mu_strong,
        sigma_cal=sig_cur,
        x_feat=np.zeros((n_a, 4), dtype=np.float32),
        u_epi=np.zeros(n_a, dtype=np.float32),
        regime_nov=0.0,
    )
    assert np.array_equal(res_off["mu_gated"].view(np.uint32), mu_strong.view(np.uint32))


# ---------------------------------------------------------------------------
# 4. `[E1c]` FiveTransitionNDGCertifier6 — Gram-Free CKA, WiSE-FT, RL>=DFL, SR
# ---------------------------------------------------------------------------


def test_08_five_transition_ndg_cka_wiseft_rl_gate_and_sr_alarm() -> None:
    """Verify Gram-free CKA at D=8192, atomic WiSE-FT bisection/rollback, RL>=DFL & live SR."""
    rng = np.random.default_rng(23)
    # Gram-free Linear-CKA at ultra-wide D=8192 (no [N,N] or [D,D] allocation!)
    x0 = rng.standard_normal((128, 8192)).astype(np.float32)
    cka_id = w6.compute_linear_cka_gram_free_fp64(x0, 2.5 * x0 + 1.0)
    assert cka_id > 0.999999
    x_rand = rng.standard_normal((128, 8192)).astype(np.float32)
    assert w6.compute_linear_cka_gram_free_fp64(x0, x_rand) < 0.35

    ndg = w6.FiveTransitionNDGCertifier6(w6.FiveTransitionNDGConfig6(enabled=True))
    sd0 = {"w": torch.zeros(4, 4, dtype=torch.float32)}
    sd1 = {"w": torch.ones(4, 4, dtype=torch.float32)}

    # Case A: alpha > 0.6 violates JEPA drift -> atomic bisection selects alpha* in (0.4, 0.6]
    def _eval_partial(sd: dict[str, torch.Tensor]) -> dict[str, float]:
        a = float(sd["w"].mean())
        return {
            "cal_score": 1.0 + 0.2 * a,
            "jepa_loss": 1.0 + (0.005 * a if a <= 0.55 else 0.10),
            "linear_cka": 1.0 - 0.10 * a,
        }

    rep_mid = ndg.certify_wise_ft_transition(
        transition_name="T2_CMTL_TO_SFT",
        state_before=sd0,
        state_after=sd1,
        eval_callback=_eval_partial,
        baseline_jepa_loss=1.0,
        baseline_cal_score=1.0,
    )
    assert 0.45 <= rep_mid["alpha_selected"] <= 0.56
    assert rep_mid["rolled_back"] is False

    # Case B: all alpha > 0 violate CKA < 0.85 -> exact SHA-256 rollback to alpha = 0.0!
    rep_rb = ndg.certify_wise_ft_transition(
        transition_name="T3_SFT_TO_SPEC",
        state_before=sd0,
        state_after=sd1,
        eval_callback=lambda sd: {"cal_score": 1.5, "jepa_loss": 1.0, "linear_cka": 0.50},
        baseline_jepa_loss=1.0,
        baseline_cal_score=1.0,
    )
    assert rep_rb["alpha_selected"] == 0.0 and rep_rb["rolled_back"] is True

    # Transition 4: RL_2x >= DFL_2x promotion gate
    assert (
        ndg.certify_rl_vs_dfl_promotion(
            sr_rl_2x=1.40,
            sr_dfl_2x=1.25,
            max_dd_rl_2x=0.10,
            max_dd_dfl_2x=0.11,
            wwz26_rl_rejected=False,
        )["selected_policy"]
        == "RL"
    )
    assert (
        ndg.certify_rl_vs_dfl_promotion(
            sr_rl_2x=1.10,
            sr_dfl_2x=1.25,
            max_dd_rl_2x=0.10,
            max_dd_dfl_2x=0.11,
            wwz26_rl_rejected=False,
        )["selected_policy"]
        == "DFL"
    )

    # Transition 5: Live Shiryaev-Roberts E-Detector alarm on sustained degradation vs H_0 silence
    sr_ok = ndg.check_online_shiryaev_roberts_alarm(np.full((30, 2), 0.85, dtype=np.float64))
    assert sr_ok["rollback_triggered"] is False
    sr_bad = ndg.check_online_shiryaev_roberts_alarm(np.full((30, 2), 3.0, dtype=np.float64))
    assert sr_bad["rollback_triggered"] is True and sr_bad["alarm_step"] is not None


# ---------------------------------------------------------------------------
# 5. `[E2-Cert]` SOTA-Cert-54 Live 7-Block 54-Metric Scorecard & DSR Trial Ledger
# ---------------------------------------------------------------------------


def test_09_sota_cert_54_live_7_blocks_capacity_aum_and_dsr_ledger() -> None:
    """Verify live execution of all 7 blocks / 54 metrics, Capacity AUM, and N_trials <= 12 cap."""
    ledger = w6.DSRGlobalTrialLedger6(max_trials_per_family=12)
    # 0-DOF bugfix & kernel entries do NOT consume trial budget
    ledger.record_trial(
        family="F1", label="W0_bugfix_bundle", category="bugfix_0dof", cal_sharpe=1.2
    )
    ledger.record_trial(
        family="F1", label="W1_kernel_bundle", category="kernel_0dof", cal_sharpe=1.2
    )
    assert ledger.n_trials("F1") == 0
    for idx in range(12):
        ledger.record_trial(
            family="F1", label=f"CAL_trial_{idx}", category="bundle_ab", cal_sharpe=1.2 + 0.02 * idx
        )
    assert ledger.n_trials("F1") == 12
    assert ledger.n_trials("F2") == 0  # Strictly isolated across families (#419)!
    assert ledger.verify_integrity("F1") is True
    # 13th trial MUST fail closed!
    with pytest.raises(w6.Wave6E2ESealError, match="DSR_TRIAL_BUDGET_EXCEEDED"):
        ledger.record_trial(
            family="F1", label="CAL_trial_13", category="drop_ablation", cal_sharpe=1.5
        )

    # Full 7-block / 54-metric evaluation wiring ALL live cert_v15 + predictive_ability funcs
    rng = np.random.default_rng(101)
    n_t, n_a = 80, 32
    days = np.arange(17600, 17600 + n_t, dtype=np.int64)
    sig_p = np.full((n_t, n_a), 0.02, dtype=np.float64)
    mu_p = rng.normal(0.0, 0.008, size=(n_t, n_a))
    y_p = 0.7 * mu_p + rng.normal(0.0, 0.018, size=(n_t, n_a))
    vm_p = np.ones((n_t, n_a), dtype=np.bool_)

    gross_r = rng.normal(0.0020, 0.009, size=n_t)
    to_s = rng.uniform(0.15, 0.30, size=n_t)
    var_s = np.full(n_t, 0.015, dtype=np.float64)
    es_s = np.full(n_t, 0.022, dtype=np.float64)
    bm_ret = rng.normal(0.0002, 0.010, size=(n_t, 3))
    bm_loss = rng.uniform(0.0004, 0.0008, size=(n_t, 2))
    fac_ret = rng.normal(0.0003, 0.011, size=(n_t, 3))
    is_comp = {
        "spread_bps": 2.0,
        "temp_impact_bps": 3.5,
        "perm_impact_bps": 1.2,
        "delay_overnight_bps": 0.8,
        "opportunity_unfilled_bps": 0.5,
    }

    eng = w6.SOTACert54DominanceEngine6(
        w6.SOTACert54Config6(
            enabled=True,
            n_bootstrap=200,
            mcs_replicates=100,
            seed=42,
            protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        ),
        trial_ledger=ledger,
    )
    rep = eng.evaluate_54_metrics(
        family="F1",
        epoch_days=days,
        y_true_panel=y_p,
        mu_pred_panel=mu_p,
        sigma_pred_panel=sig_p,
        valid_mask_panel=vm_p,
        gross_returns=gross_r,
        daily_turnover=to_s,
        is_components_bps=is_comp,
        var_pred_series=var_s,
        es_pred_series=es_s,
        benchmark_returns_matrix=bm_ret,
        benchmark_losses_matrix=bm_loss,
        factor_returns=fac_ret,
        cost_1x_bps=5.0,
        base_impact_bps=8.0,
    )
    assert rep["n_blocks"] == 7
    assert rep["n_metrics"] == 54
    assert rep["n_trials_ledger"] == 12
    assert all(math.isfinite(v) for v in rep["metrics_flat"].values())

    # Exact 5-component IS identity
    b5 = rep["blocks"]["block5_execution_is"]
    is_sum = (
        b5["is_spread_bps"]
        + b5["is_temp_impact_bps"]
        + b5["is_perm_impact_bps"]
        + b5["is_delay_overnight_bps"]
        + b5["is_opportunity_unfilled_bps"]
    )
    assert abs(b5["is_total_bps"] - is_sum) < 1e-12

    # Monotonic Capacity AUM curve ($10M >= $50M >= $250M >= $1B >= $5B) & positive breakeven AUM
    b6 = rep["blocks"]["block6_capacity_aum"]
    assert (
        b6["net_sharpe_aum_10m"]
        >= b6["net_sharpe_aum_50m"]
        >= b6["net_sharpe_aum_250m"]
        >= b6["net_sharpe_aum_1b"]
        >= b6["net_sharpe_aum_5b"]
    )
    assert b6["breakeven_aum_usd"] > 0.0

    # 0-ULP OFF toggle
    eng_off = w6.SOTACert54DominanceEngine6(w6.SOTACert54Config6(enabled=False))
    rep_off = eng_off.evaluate_54_metrics(
        family="F1",
        epoch_days=days,
        y_true_panel=y_p,
        mu_pred_panel=mu_p,
        sigma_pred_panel=sig_p,
        valid_mask_panel=vm_p,
        gross_returns=gross_r,
        daily_turnover=to_s,
        is_components_bps=is_comp,
        var_pred_series=var_s,
        es_pred_series=es_s,
        benchmark_returns_matrix=bm_ret,
        benchmark_losses_matrix=bm_loss,
    )
    assert rep_off["enabled"] is False and rep_off["n_metrics"] == 0


# ---------------------------------------------------------------------------
# 6. `[E3a]` HL-Gauss (K=51) Critic + Multi-Step Cal-QL->SPO + Curriculum
# ---------------------------------------------------------------------------


def test_10_hlgauss_bounded_grad_breadth_invariance_and_multistep_calql_spo() -> None:
    """Verify default OFF, |grad| <= 1, O(1) params up to N=15,300 & D=8192, and MC G_t Cal-QL."""
    # Strict default enabled=False -> 0 params, 0 RNG mutation, 0-ULP OFF parity!
    rng_before = torch.get_rng_state()
    critic_def = w6.HLGaussCategoricalCVaRCritic6()
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert sum(p.numel() for p in critic_def.parameters()) == 0
    assert critic_def.cfg.enabled is False
    fb = torch.tensor([1.25, -0.5], dtype=torch.float32)
    out_off = critic_def(
        torch.randn(2, 16, 16), torch.randn(2, 16), torch.randn(2, 4), fallback_q=fb
    )
    assert torch.equal(out_off["q_mean"].view(torch.int32), fb.view(torch.int32))

    # Active HL-Gauss critic: exact categorical CVaR <= VaR <= mean & bounded logit grad |g| <= 1.0!
    critic = w6.HLGaussCategoricalCVaRCritic6(
        w6.HLGaussCriticConfig6(
            enabled=True, d_asset_in=16, d_global_in=4, d_hidden=64, n_ensemble=3
        )
    )
    critic.float()
    assert critic.support.dtype == torch.float64  # FP64 support survives .float()!
    n_params_base = sum(p.numel() for p in critic.parameters())
    for n_assets in (64, 500, 4096, 15300):
        xa = torch.randn(1, n_assets, 16, dtype=torch.float32)
        act = torch.randn(1, n_assets, dtype=torch.float32) * 0.01
        gc = torch.randn(1, 4, dtype=torch.float32)
        out = critic(xa, act, gc)
        assert sum(p.numel() for p in critic.parameters()) == n_params_base  # Exact O(1) w.r.t. N!
        assert float((out["q_ensemble_cvar"] - out["q_ensemble_var"]).detach().max()) <= 1e-6
        assert float((out["q_ensemble_var"] - out["q_ensemble_mean"]).detach().max()) <= 1e-6

    # Masked-NaN/Inf isolation in critic forward + backward!
    xa_m = torch.randn(1, 8, 16, dtype=torch.float32)
    xa_m[0, -1, :] = float("nan")
    act_m = torch.randn(1, 8, dtype=torch.float32)
    act_m[0, -1] = float("inf")
    vm_m = torch.ones(1, 8, dtype=torch.bool)
    vm_m[0, -1] = False
    out_m = critic(xa_m, act_m, torch.randn(1, 4, dtype=torch.float32), valid_mask=vm_m)
    out_m["q_mean"].sum().backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in critic.parameters()
    )
    critic.zero_grad()

    # Wide D=8192 asset feature support
    critic_wide = w6.HLGaussCategoricalCVaRCritic6(
        w6.HLGaussCriticConfig6(
            enabled=True, d_asset_in=8192, d_global_in=4, d_hidden=32, n_ensemble=2
        )
    )
    out_w = critic_wide(torch.randn(1, 8, 8192), torch.randn(1, 8), torch.randn(1, 4))
    assert bool(torch.isfinite(out_w["q_cvar_pess"]).all())

    # Bounded gradient theorem: |dL/dz_k| <= 1.0 even for extreme 1000-sigma shock!
    logits_sh = torch.randn(4, 3, 51, dtype=torch.float64, requires_grad=True)
    shock_tgt = torch.tensor([1000.0, -1000.0, 0.5, -2.0], dtype=torch.float64)
    # Per-sample unaveraged CE to verify exact individual logit gradient bound <= 1.0
    p_tgt = w6.hl_gauss_target_probs_fp64(shock_tgt)
    ce_sum = -(p_tgt.unsqueeze(1) * torch.log_softmax(logits_sh, dim=-1)).sum()
    ce_sum.backward()
    assert logits_sh.grad is not None
    assert float(logits_sh.grad.detach().abs().max()) <= 1.0 + 1e-12

    # Multi-step Cal-QL Theorem 1 discounted MC return-to-go G_t (NOT 1-step r_t!) + SPO + Curr
    rews = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    g_mc = w6.compute_discounted_mc_return_to_go_fp64(rews, gamma=0.9)
    expected_g0 = 1.0 + 0.9 * (2.0 + 0.9 * (3.0 + 0.9 * 4.0))
    assert abs(float(g_mc[0].detach()) - expected_g0) < 1e-13
    assert float(g_mc[0].detach()) > float(rews[0].detach()) * 3.0

    trainer = w6.CalQLToSPOTrainer6(w6.CalQLToSPOConfig6(enabled=True, gamma=0.9))
    c_out = critic(torch.randn(4, 32, 16), torch.randn(4, 32), torch.randn(4, 4))
    cql_res = trainer.cal_ql_critic_loss(
        critic=critic,
        logits_beh=c_out["logits"],
        q_beh_mean=c_out["q_mean"],
        q_ood_samples=torch.randn(4, 5, dtype=torch.float32),
        trajectory_rewards=rews.to(torch.float32),
    )
    assert bool(torch.isfinite(cql_res["total"]))
    assert float((cql_res["mc_return_to_go"] - g_mc.to(torch.float32)).detach().abs().max()) < 1e-5

    lp_new = torch.tensor([-1.0, -0.8, -1.2, -0.5], dtype=torch.float32, requires_grad=True)
    spo_res = trainer.spo_actor_loss(
        logp_new=lp_new,
        logp_old=torch.tensor([-1.5, -0.8, -0.6, -0.5], dtype=torch.float32),
        advantages=torch.tensor([1.0, -0.5, 2.0, -1.0], dtype=torch.float32),
    )
    spo_res["loss"].backward()
    assert lp_new.grad is not None and bool(torch.isfinite(lp_new.grad).all())

    cur = w6.SqrtImpactCurriculum6(
        enabled=True, min_cal_sharpe_to_advance=0.5, max_cal_drawdown_to_advance=0.2
    )
    assert cur.current_cost_multiplier == 1.0
    assert cur.maybe_advance(cal_sharpe=0.2, cal_max_dd=0.1)["cost_mult"] == 1.0
    assert cur.maybe_advance(cal_sharpe=0.7, cal_max_dd=0.1)["cost_mult"] == 2.0
    assert cur.maybe_advance(cal_sharpe=0.8, cal_max_dd=0.15)["cost_mult"] == 3.0


# ---------------------------------------------------------------------------
# 7. `[E3b]` CSTrustTTCEscalator6 — Top-10% VOI, Zero-Centered Pass-1, ESS<15 Prior
# ---------------------------------------------------------------------------


def test_11_cs_trust_ttc_top10_voi_zero_centered_and_novel_regime_ess_prior() -> None:
    """Verify default OFF, O(N) top-10% VOI at N=15,300, zero-center, and ESS<15 neutral prior."""
    esc_off = w6.CSTrustTTCEscalator6()
    assert esc_off.cfg.enabled is False
    m0 = torch.randn(64, dtype=torch.float32)
    out_off = esc_off.escalate(
        mu_pass0=m0,
        sigma_cal=torch.full((64,), 0.02),
        u_epi=torch.ones(64),
        valid_mask=torch.ones(64, dtype=torch.bool),
        cur_day=17000,
        cur_regime_vec=np.zeros(3, dtype=np.float64),
        refine_fn=lambda sub, idx: sub + 1.0,
    )
    assert torch.equal(out_off["mu_out"].view(torch.int32), m0.view(torch.int32))

    # Active escalator with 25 calm-era losses -> familiar calm regime gets locked out (~0.0),
    # BUT Day-1 novel crash regime (ESS < 15) gets neutral ~0.5 prior (NEVER locked out!)
    esc = w6.CSTrustTTCEscalator6(
        w6.CSTrustTTCConfig6(
            enabled=True,
            budget_frac=0.10,
            regime_tau=0.5,
            min_ess_neutral_prior=15.0,
            protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )
    )
    calm_reg = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    crash_reg = np.array([8.0, 8.0, 8.0], dtype=np.float64)
    for d in range(17000, 17025):
        esc.enqueue_verification_outcome(
            origin_day=d, mat_day=d + 1, regime_vec=calm_reg, loss_pass0=0.10, loss_pass1=0.20
        )
    gate_calm, ess_calm = esc.verifier_gate_and_ess(cur_day=17030, cur_regime_vec=calm_reg)
    assert ess_calm >= 15.0 and gate_calm == 0.0  # Familiar losing regime cleanly gated off!

    gate_crash, ess_crash = esc.verifier_gate_and_ess(cur_day=17030, cur_regime_vec=crash_reg)
    assert ess_crash < 15.0 and abs(gate_crash - 0.5) < 1e-3  # Novel crash keeps neutral 0.5 prior!

    # Top-10% escalation at N = 15,300 + strict zero-centered Pass-1 update!
    n_big = 15300
    m0_big = torch.randn(n_big, dtype=torch.float32) * 0.02
    res_big = esc.escalate(
        mu_pass0=m0_big,
        sigma_cal=torch.full((n_big,), 0.02),
        u_epi=torch.rand(n_big),
        valid_mask=torch.ones(n_big, dtype=torch.bool),
        cur_day=17030,
        cur_regime_vec=crash_reg,
        refine_fn=lambda sub, idx: sub + 0.05 + 0.01 * torch.sin(idx.to(torch.float32)),
    )
    assert res_big["n_escalated"] == math.ceil(0.10 * n_big)
    delta_esc = (res_big["mu_out"] - m0_big)[res_big["escalated_mask"]]
    assert (
        abs(float(delta_esc.mean())) < 1e-6
    )  # Strictly zero-centered despite +0.05 bias in refine_fn!


# ---------------------------------------------------------------------------
# 8. `[E3c]` RIW-MQ + CausalEWCOnlineAdapter6 — <0.1% Params, Staleness Cure & SR Rollback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_latent", [256, 2048, 8192])
def test_12_riw_mq_staleness_cure_param_budget_and_sr_rollback(d_latent: int) -> None:
    """Verify OFF parity, mat_day < cur_day, H=21d staleness cure, <0.1% budget, SR rollback."""
    # Default OFF -> 0-ULP passthrough
    ad_off = w6.CausalEWCOnlineAdapter6(w6.CausalEWCOnlineConfig6(enabled=False, d_latent=d_latent))
    rng = np.random.default_rng(77)
    bp = rng.normal(0.0, 0.02, 16).astype(np.float32)
    h_f = rng.standard_normal((16, d_latent)).astype(np.float32)
    out_off = ad_off.step_session(
        cur_day=17100,
        cur_regime_vec=np.zeros(3, dtype=np.float64),
        h_feat=h_f,
        base_pred=bp,
        sigma_cal=np.full(16, 0.02, dtype=np.float32),
    )
    assert np.array_equal(out_off["mu_adapted"].view(np.uint32), bp.view(np.uint32))

    # Parameter budget check: strictly < 0.1% of trunk params!
    cfg_on = w6.CausalEWCOnlineConfig6(
        enabled=True,
        d_latent=d_latent,
        rank_r=4,
        trunk_param_count=10_000_000,
        sr_alarm_a_min=10.0,
        riw_cfg=w6.RIWMQConfig6(
            enabled=True,
            regime_tau=0.5,
            age_gamma=0.97,
            protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        ),
    )
    ad = w6.CausalEWCOnlineAdapter6(cfg_on)
    assert ad.adapted_param_fraction < 0.001

    # Exceeding < 0.1% adapted parameter budget fails closed
    with pytest.raises(w6.Wave6E2EContractError):
        w6.CausalEWCOnlineAdapter6(
            w6.CausalEWCOnlineConfig6(
                enabled=True,
                d_latent=64,
                rank_r=4,
                trunk_param_count=1000,
                max_adapted_param_frac=0.001,
            )
        )

    # RIW-MQ H=21d cross-regime staleness cure + strict mat_day < cur_day causality
    q = w6.RegimeWeightedMaturityQueue6(
        w6.RIWMQConfig6(
            enabled=True, regime_tau=0.5, protocol_mode=w6.PROTOCOL_MODE_CONTINUOUS_EXPANDING
        )
    )
    calm = np.array([0.0, 0.0], dtype=np.float64)
    crash = np.array([5.0, 5.0], dtype=np.float64)
    q.enqueue(
        origin_day=17000,
        mat_day=17021,
        regime_vec=calm,
        h_feat=np.zeros((4, 8)),
        residual=np.ones(4),
        sigma=np.ones(4),
    )
    q.enqueue(
        origin_day=17020,
        mat_day=17021,
        regime_vec=crash,
        h_feat=np.zeros((4, 8)),
        residual=np.ones(4),
        sigma=np.ones(4),
    )
    # At cur_day == 17021: mat_day < cur_day is FALSE -> ZERO items consumed (strict causality!)
    assert len(q.consume_matured(cur_day=17021, cur_regime_vec=crash)) == 0
    # At cur_day == 17022: BOTH mature, calm entry downweighted < 1e-10 vs crash entry ~ 1.0!
    matured = q.consume_matured(cur_day=17022, cur_regime_vec=crash)
    assert len(matured) == 2
    w_calm, w_crash = matured[0][1], matured[1][1]
    assert w_calm < 1e-10 and w_crash > 0.90

    # Online Shiryaev-Roberts rollback: train adapter on +bias, then flip sign to trigger SR alarm!
    for step_i in range(10):
        day_i = 17100 + step_i * 2
        y_tgt = (bp + 0.05) if step_i < 3 else (bp - 0.50)
        res = ad.step_session(
            cur_day=day_i,
            cur_regime_vec=calm,
            h_feat=h_f,
            base_pred=bp,
            sigma_cal=np.full(16, 0.02, dtype=np.float32),
            y_future_for_queue=y_tgt.astype(np.float32),
            mat_day=day_i + 1,
        )
        if res["rollback_triggered"]:
            assert res["theta_norm"] == 0.0
            break
    assert ad._rollback_count >= 1


# ---------------------------------------------------------------------------
# 9. R2 Permanent Hostile Regression Suite (ALL 12 P0 + 6 P1 + 4 P2 Closures)
# ---------------------------------------------------------------------------


def test_13_r2_e1a_singular_f_gradcheck_active_nan_fail_closed_and_n0() -> None:
    """Kill [W5-P0-01], [W5-CARBON-P1-06], [W5-CARBON-P0-09], [W5-P1-04]: singular F, NaN, N=0."""
    torch.manual_seed(11)
    b_sz, n_a, k_f = 1, 8, 3
    r_hat = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.025).requires_grad_(True)
    sigma_cal = (torch.rand(b_sz, n_a, dtype=torch.float64) * 0.14 + 0.18).requires_grad_(True)
    w_prev = (torch.randn(b_sz, n_a, dtype=torch.float64) * 0.02).requires_grad_(True)
    c1 = torch.full((b_sz, n_a), 5e-4, dtype=torch.float64, requires_grad=True)
    c2 = torch.full((b_sz, n_a), 1e-3, dtype=torch.float64, requires_grad=True)
    b_tilde = (torch.randn(b_sz, n_a, k_f, dtype=torch.float64) * 0.10).requires_grad_(True)
    u_vec = torch.randn(b_sz, k_f, 1, dtype=torch.float64) * 0.25
    # Rank-1 singular F = u u^T: smooth C^inf F_reg passes exact FP64 gradcheck!
    f_sing = torch.einsum("bik,bjk->bij", u_vec, u_vec).requires_grad_(True)
    cfg = w6.WoodburyConicKKTConfig6(
        enabled=True, lambda_var=8.0, lambda_cvar=2.0, max_weight=0.30, n_newton_iters=45
    )

    def _fn_sing(r_: torch.Tensor, b_: torch.Tensor, f_: torch.Tensor) -> torch.Tensor:
        return w6.woodbury_conic_kkt_solve_6(
            r_, sigma_cal, w_prev, c1, c2, b_tilde=b_, f_mat=f_, cfg=cfg
        )

    assert torch.autograd.gradcheck(
        _fn_sing, (r_hat, b_tilde, f_sing), eps=1e-6, atol=1e-6, rtol=1e-5
    )

    # K=32 rank-3 noisy empirical covariance: zero Cholesky overflow, finite fwd+bwd!
    z32 = torch.randn(10, 32, dtype=torch.float32) * 0.12
    f32 = ((z32.T @ z32) / 10.0 + 1e-8 * torch.randn(32, 32)).unsqueeze(0).requires_grad_(True)
    r32 = (torch.randn(1, 32, dtype=torch.float32) * 0.02).requires_grad_(True)
    b32 = (torch.randn(1, 32, 32, dtype=torch.float32) * 0.08).requires_grad_(True)
    w32 = w6.woodbury_conic_kkt_solve_6(
        r32,
        torch.full((1, 32), 0.20, dtype=torch.float32),
        torch.zeros(1, 32, dtype=torch.float32),
        torch.full((1, 32), 5e-4, dtype=torch.float32),
        torch.full((1, 32), 1e-3, dtype=torch.float32),
        b_tilde=b32,
        f_mat=f32,
        cfg=cfg,
    )
    assert bool(torch.isfinite(w32).all())
    assert abs(float(w32.detach().sum())) < 1e-5
    w32.sum().backward()
    assert r32.grad is not None and bool(torch.isfinite(r32.grad).all())
    assert b32.grad is not None and bool(torch.isfinite(b32.grad).all())
    assert f32.grad is not None and bool(torch.isfinite(f32.grad).all())

    # Active-asset NaN fails CLOSED (w_0 == 0.0, excluded from sum(w), 100% finite grads!)
    r_bad = r_hat.detach().clone()
    r_bad[0, 0] = float("nan")
    r_bad.requires_grad_(True)
    b_bad = b_tilde.detach().clone()
    b_bad[0, 1, 0] = float("inf")
    b_bad.requires_grad_(True)
    f_ok = (
        f_sing.detach() + 0.05 * torch.eye(k_f, dtype=torch.float64).unsqueeze(0)
    ).requires_grad_(True)
    w_bad = w6.woodbury_conic_kkt_solve_6(
        r_bad,
        sigma_cal.detach(),
        w_prev.detach(),
        c1.detach(),
        c2.detach(),
        b_tilde=b_bad,
        f_mat=f_ok,
        cfg=cfg,
    )
    assert bool(torch.isfinite(w_bad).all())
    assert float(w_bad[0, 0].detach()) == 0.0 and float(w_bad[0, 1].detach()) == 0.0
    assert abs(float(w_bad.detach().sum())) < 1e-12
    (w_bad * torch.linspace(-1.0, 1.0, n_a, dtype=torch.float64).unsqueeze(0)).sum().backward()
    assert r_bad.grad is not None and bool(torch.isfinite(r_bad.grad).all())
    assert b_bad.grad is not None and bool(torch.isfinite(b_bad.grad).all())
    assert f_ok.grad is not None and bool(torch.isfinite(f_ok.grad).all())

    # Active NaN in f_mat fails CLOSED across entire batch row with finite grads
    f_nan = f_ok.detach().clone()
    f_nan[0, 0, 0] = float("nan")
    f_nan.requires_grad_(True)
    w_fnan = w6.woodbury_conic_kkt_solve_6(
        r_hat.detach().requires_grad_(True),
        sigma_cal.detach(),
        w_prev.detach(),
        c1.detach(),
        c2.detach(),
        b_tilde=b_tilde.detach().requires_grad_(True),
        f_mat=f_nan,
        cfg=cfg,
    )
    assert float(w_fnan.detach().abs().max()) == 0.0
    w_fnan.sum().backward()
    assert f_nan.grad is not None and bool(torch.isfinite(f_nan.grad).all())

    # Explicit require_finite=True fails closed
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.validate_strict_fp_torch_6(torch.tensor([1.0, float("nan")]), "x", require_finite=True)

    # N = 0 empty asset batch runs cleanly forward + backward (0 IndexError!)
    r0 = torch.empty((2, 0), dtype=torch.float64, requires_grad=True)
    w0 = w6.woodbury_conic_kkt_solve_6(
        r0,
        torch.empty((2, 0), dtype=torch.float64),
        torch.empty((2, 0), dtype=torch.float64),
        torch.empty((2, 0), dtype=torch.float64),
        torch.empty((2, 0), dtype=torch.float64),
        cfg=cfg,
    )
    assert w0.shape == (2, 0)
    w0.sum().backward()
    assert r0.grad is not None and r0.grad.shape == (2, 0)


def test_14_r2_e1b_fm8_canonical_isolation_h0_eprocess_and_cur_day_seal() -> None:
    """Kill [W5-CARBON-P0-10], [W5-CARBON-P0-11], [W5-P1-02], [W5-P1-03]: FM-8, H0 e-proc, seal."""
    assert w6.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    assert w6.FM8_PADDING_CODE == -1

    rng = np.random.default_rng(31)
    d_dim = 16
    x_tr = rng.standard_normal((120, d_dim)).astype(np.float32)
    x_ca = rng.standard_normal((80, d_dim)).astype(np.float32)
    fm8_tr = np.array([17] * 60 + [53] * 60, dtype=np.int64)
    fm8_ca = np.array([17] * 40 + [53] * 40, dtype=np.int64)
    days_ca = np.arange(17000, 17080, dtype=np.int64)

    g = w6.SinglePoint3ASCoREAbstain6(
        w6.SinglePoint3ASCoREConfig6(enabled=True, white_noise_snr_floor=0.20)
    )
    # Empty CAL or length mismatch fails closed cleanly
    with pytest.raises(w6.Wave6E2EContractError):
        g.fit_train_and_cal(
            x_train=x_tr,
            x_cal=x_ca,
            u_epi_cal=np.zeros(80, dtype=np.float32),
            regime_nov_cal=np.zeros(80, dtype=np.float32),
            cal_origin_days=days_ca[:10],
        )

    rep = g.fit_train_and_cal(
        x_train=x_tr,
        x_cal=x_ca,
        u_epi_cal=rng.uniform(0.05, 0.15, 80).astype(np.float32),
        regime_nov_cal=rng.uniform(0.0, 0.2, 80).astype(np.float32),
        cal_origin_days=days_ca,
        fm8_codes=fm8_ca,
        fm8_codes_train=fm8_tr,
    )
    assert rep["n_fm8_partitions_fitted"] == 2.0

    # Causal cur_day <= cal_max_day fails closed!
    with pytest.raises(w6.Wave6E2ESealError):
        g.gate_once(
            mu_raw=np.ones(4, dtype=np.float32),
            sigma_cal=np.ones(4, dtype=np.float32),
            x_feat=np.zeros((4, d_dim), dtype=np.float32),
            u_epi=np.zeros(4, dtype=np.float32),
            regime_nov=0.0,
            cur_day=17079,
        )

    # Illegal active FM-8 code (e.g., 0 or 99) rejected fail-closed!
    with pytest.raises(w6.Wave6E2EContractError):
        g.gate_once(
            mu_raw=np.ones(4, dtype=np.float32),
            sigma_cal=np.ones(4, dtype=np.float32),
            x_feat=np.zeros((4, d_dim), dtype=np.float32),
            u_epi=np.zeros(4, dtype=np.float32),
            regime_nov=0.0,
            fm8_codes=np.array([0, 17, 53, 99], dtype=np.int64),
            cur_day=17080,
        )

    # FM-8 multi-market isolation: US=17 white noise abstains EVEN WITH strong CRYPTO=53 alpha!
    n_a = 12
    mu_mix = np.array([1e-4] * 5 + [0.10] * 5 + [float("nan"), float("nan")], dtype=np.float32)
    sig_mix = np.full(n_a, 0.02, dtype=np.float32)
    x_mix = rng.standard_normal((n_a, d_dim)).astype(np.float32) * 0.1
    u_mix = np.full(n_a, 0.05, dtype=np.float32)
    vm_mix = np.array([True] * 10 + [True, False], dtype=np.bool_)  # idx 10 is ACTIVE NaN!
    fm8_mix = np.array([17] * 5 + [53] * 6 + [w6.FM8_PADDING_CODE], dtype=np.int64)
    res_mix = g.gate_once(
        mu_raw=mu_mix,
        sigma_cal=sig_mix,
        x_feat=x_mix,
        u_epi=u_mix,
        regime_nov=0.0,
        valid_mask=vm_mix,
        fm8_codes=fm8_mix,
        cur_day=17080,
    )
    assert res_mix["partition_white_noise_abstained"][17] is True
    assert res_mix["partition_white_noise_abstained"][53] is False
    assert np.all(res_mix["gate"][:5] == 0.0) and np.all(res_mix["mu_gated"][:5] == 0.0)
    assert np.all(res_mix["gate"][5:10] > 0.5)
    assert res_mix["gate"][10] == 0.0 and res_mix["mu_gated"][10] == 0.0  # Active NaN fail-CLOSED!
    assert res_mix["gate"][11] == 0.0 and res_mix["mu_gated"][11] == 0.0  # Padded NaN fail-CLOSED!

    # Disabled 0-ULP passthrough works even when mu_raw[~vm] is NaN!
    g_off = w6.SinglePoint3ASCoREAbstain6(w6.SinglePoint3ASCoREConfig6(enabled=False))
    res_off = g_off.gate_once(
        mu_raw=mu_mix,
        sigma_cal=sig_mix,
        x_feat=x_mix,
        u_epi=u_mix,
        regime_nov=0.0,
        valid_mask=vm_mix,
        cur_day=17080,
    )
    assert np.array_equal(res_off["mu_gated"].view(np.uint32), mu_mix.view(np.uint32))

    # 250-step zero-mean H_0 e-process: ZERO 99.998% cash-hiding drift!
    rng_h0 = np.random.default_rng(999)
    for _ in range(250):
        res_h0 = g.gate_once(
            mu_raw=np.full(4, 0.10, dtype=np.float32),
            sigma_cal=np.full(4, 0.02, dtype=np.float32),
            x_feat=np.zeros((4, d_dim), dtype=np.float32),
            u_epi=np.full(4, 0.05, dtype=np.float32),
            regime_nov=0.0,
            update_e_process=True,
            matured_loss_excess=float(rng_h0.standard_normal()),
        )
    assert res_h0["e_wealth"] < 10.0 and float(np.min(res_h0["gate"])) > 0.5


def test_15_r2_e1c_cka_collapse_fail_closed_torch_guards_and_sr_joint_stat() -> None:
    """Kill [W5-P0-02], [W5-P0-03], [W5-P1-01]: CKA collapse, torch fp16/NaN, SR joint_statistic."""
    rng = np.random.default_rng(43)
    x = rng.standard_normal((32, 64)).astype(np.float32)
    # 100% representation collapse MUST return 0.0 (NEVER 1.0!)
    assert w6.compute_linear_cka_gram_free_fp64(x, np.zeros_like(x)) == 0.0
    assert w6.compute_linear_cka_gram_free_fp64(x, np.full_like(x, 42.0)) == 0.0
    assert w6.compute_linear_cka_gram_free_fp64(np.zeros_like(x), np.zeros_like(x)) == 0.0
    assert w6.compute_linear_cka_gram_free_fp64(x[:1], x[:1]) == 0.0

    # Masked-NaN NumPy passes cleanly while torch float16 / active NaN fail closed!
    x_m = x.copy()
    x_m[0, :] = np.nan
    vm = np.ones(32, dtype=np.bool_)
    vm[0] = False
    assert w6.compute_linear_cka_gram_free_fp64(x_m, 2.0 * x_m, valid_mask=vm) > 0.999999
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.compute_linear_cka_gram_free_fp64(
            torch.randn(16, 8, dtype=torch.float16), torch.randn(16, 8, dtype=torch.float16)
        )
    t_nan = torch.randn(16, 8, dtype=torch.float32)
    t_nan[2, 3] = float("nan")
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.compute_linear_cka_gram_free_fp64(t_nan, torch.randn(16, 8, dtype=torch.float32))

    # WiSE-FT rolls back on collapsed h_after=zeros AND supports baseline_jepa_loss=0.0!
    ndg = w6.FiveTransitionNDGCertifier6(w6.FiveTransitionNDGConfig6(enabled=True))
    sd0 = {"w": torch.zeros(4, dtype=torch.float32)}
    sd1 = {"w": torch.ones(4, dtype=torch.float32)}
    rb = ndg.certify_wise_ft_transition(
        transition_name="T_COLLAPSE",
        state_before=sd0,
        state_after=sd1,
        eval_callback=lambda sd: {
            "cal_score": 2.0,
            "jepa_loss": 0.0,
            "h_before": x,
            "h_after": np.zeros_like(x),
        },
        baseline_jepa_loss=0.0,
        baseline_cal_score=1.0,
    )
    assert rb["rolled_back"] is True and rb["alpha_selected"] == 0.0

    # Live Shiryaev-Roberts returns true max_joint_stat > 0 (NOT hardcoded 0.0!)
    sr_bad = ndg.check_online_shiryaev_roberts_alarm(np.full((25, 2), 3.0, dtype=np.float64))
    assert sr_bad["rollback_triggered"] is True
    assert sr_bad["max_joint_stat"] > 1e5


def test_16_r2_e2_cert_ledger_tamper_spa_rw_dominance_and_unbalanced_panel() -> None:
    """Kill [W5-P0-07], [W5-P0-08], [W5-P1-02], [W5-P2-03]: ledger tamper, SPA/RW dir, NaN panel."""
    # 1) Cross-family transplant & sub-12-digit tamper caught by verify_integrity!
    led = w6.DSRGlobalTrialLedger6(max_trials_per_family=12)
    rec_f2 = led.record_trial(
        family="F2", label="t0", category="bundle_ab", cal_sharpe=1.234567890123456
    )
    # Sub-12-digit tamper (digit 13) caught via full IEEE-754 float.hex()!
    led_sub = w6.DSRGlobalTrialLedger6(max_trials_per_family=12)
    r0 = led_sub.record_trial(
        family="F1", label="t0", category="bundle_ab", cal_sharpe=1.234567890123456
    )
    led_sub._records["F1"][0] = w6.DSRTrialRecord6(
        trial_index=r0.trial_index,
        family=r0.family,
        label=r0.label,
        category=r0.category,
        dof_increment=r0.dof_increment,
        cal_sharpe=1.234567890123999,
        prev_hash=r0.prev_hash,
        record_hash=r0.record_hash,
    )
    with pytest.raises(w6.Wave6E2EIntegrityError):
        led_sub.verify_integrity("F1")

    # Cross-family transplant F2 -> F1 caught!
    led_tx = w6.DSRGlobalTrialLedger6(max_trials_per_family=12)
    led_tx._records["F1"].append(rec_f2)
    led_tx._dof_counts["F1"] = 1
    with pytest.raises(w6.Wave6E2EIntegrityError):
        led_tx.verify_integrity("F1")

    # 2) Zero-alpha model vs [strong_bm, weak_bm] MUST NOT get false p < 0.01 dominance!
    rng = np.random.default_rng(707)
    n_t, n_a = 80, 16
    days = np.arange(17600, 17600 + n_t, dtype=np.int64)
    y_p = rng.normal(0.0, 0.02, size=(n_t, n_a))
    mu_p = rng.normal(0.0, 0.01, size=(n_t, n_a))
    sig_p = np.full((n_t, n_a), 0.02, dtype=np.float64)
    vm_p = np.ones((n_t, n_a), dtype=np.bool_)
    # Unbalanced masked-NaN panel works cleanly!
    vm_p[:10, -2:] = False
    y_p[:10, -2:] = np.nan
    mu_p[:10, -2:] = np.nan

    gross_zero = rng.normal(0.0, 0.008, size=n_t)
    to_s = np.full(n_t, 0.05, dtype=np.float64)
    var_s = np.full(n_t, 0.015, dtype=np.float64)
    es_s = np.full(n_t, 0.022, dtype=np.float64)
    bm_ret = np.column_stack(
        [
            rng.normal(0.008, 0.006, size=n_t),  # strong benchmark
            rng.normal(-0.020, 0.006, size=n_t),  # weak benchmark
        ]
    )
    bm_loss = rng.uniform(0.0004, 0.0008, size=(n_t, 2))
    is_ok = {
        "spread_bps": 1.0,
        "temp_impact_bps": 1.0,
        "perm_impact_bps": 1.0,
        "delay_overnight_bps": 0.5,
        "opportunity_unfilled_bps": 0.5,
    }

    # Tampered ledger rejected inside evaluate_54_metrics!
    eng_tampered = w6.SOTACert54DominanceEngine6(
        w6.SOTACert54Config6(enabled=True, n_bootstrap=100, mcs_replicates=60),
        trial_ledger=led_sub,
    )
    with pytest.raises(w6.Wave6E2EIntegrityError):
        eng_tampered.evaluate_54_metrics(
            family="F1",
            epoch_days=days,
            y_true_panel=y_p,
            mu_pred_panel=mu_p,
            sigma_pred_panel=sig_p,
            valid_mask_panel=vm_p,
            gross_returns=gross_zero,
            daily_turnover=to_s,
            is_components_bps=is_ok,
            var_pred_series=var_s,
            es_pred_series=es_s,
            benchmark_returns_matrix=bm_ret,
            benchmark_losses_matrix=bm_loss,
        )

    # Clean ledger + unbalanced masked-NaN panel + worst-case SPA / RW dominance!
    eng = w6.SOTACert54DominanceEngine6(
        w6.SOTACert54Config6(enabled=True, n_bootstrap=150, mcs_replicates=80),
        trial_ledger=w6.DSRGlobalTrialLedger6(),
    )
    rep = eng.evaluate_54_metrics(
        family="F1",
        epoch_days=days,
        y_true_panel=y_p,
        mu_pred_panel=mu_p,
        sigma_pred_panel=sig_p,
        valid_mask_panel=vm_p,
        gross_returns=gross_zero,
        daily_turnover=to_s,
        is_components_bps=is_ok,
        var_pred_series=var_s,
        es_pred_series=es_s,
        benchmark_returns_matrix=bm_ret,
        benchmark_losses_matrix=bm_loss,
    )
    assert rep["n_metrics"] == 54
    b7 = rep["blocks"]["block7_multiple_testing_dominance"]
    assert b7["hansen_spa_p_consistent"] > 0.25
    assert b7["romano_wolf_adj_p_max"] > 0.25

    # Incoherent ES < VaR fails closed (NO silent repair!)
    with pytest.raises(w6.Wave6E2EContractError, match="es_pred_series < var_pred_series"):
        eng.evaluate_54_metrics(
            family="F1",
            epoch_days=days,
            y_true_panel=y_p,
            mu_pred_panel=mu_p,
            sigma_pred_panel=sig_p,
            valid_mask_panel=vm_p,
            gross_returns=gross_zero,
            daily_turnover=to_s,
            is_components_bps=is_ok,
            var_pred_series=var_s,
            es_pred_series=var_s - 0.005,
            benchmark_returns_matrix=bm_ret,
            benchmark_losses_matrix=bm_loss,
        )


def test_17_r2_e3a_fp64_support_0ulp_autocast_bfloat16_nan_targets_and_empty_session() -> None:
    """Kill [W5-P0-04], [W5-CARBON-P1-05]: 0-ULP .float(), autocast immunity, NaN tgt, empty VM."""
    critic = w6.HLGaussCategoricalCVaRCritic6(
        w6.HLGaussCriticConfig6(
            enabled=True, d_asset_in=8, d_global_in=4, d_hidden=32, n_ensemble=2
        )
    )
    sup_orig = critic.support.clone()
    critic.float()
    assert critic.support.dtype == torch.float64
    assert torch.equal(critic.support.view(torch.int64), sup_orig.view(torch.int64))

    # Ambient bfloat16 autocast immunity across ALL hot PyTorch modules!
    xa = torch.randn(2, 12, 8, dtype=torch.float32)
    act = torch.randn(2, 12, dtype=torch.float32) * 0.02
    gc = torch.randn(2, 4, dtype=torch.float32)
    dfl = w6.WoodburyConicKKTDFL6(w6.WoodburyConicKKTConfig6(enabled=True, n_newton_iters=15))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_ac = critic(xa, act, gc)
        w_ac = dfl(
            torch.randn(1, 8, dtype=torch.float32) * 0.02,
            torch.full((1, 8), 0.20, dtype=torch.float32),
            torch.zeros(1, 8, dtype=torch.float32),
            torch.full((1, 8), 5e-4, dtype=torch.float32),
            torch.full((1, 8), 1e-3, dtype=torch.float32),
        )
    assert out_ac["logits"].dtype == torch.float32
    assert out_ac["q_mean"].dtype == torch.float32
    assert w_ac.dtype == torch.float32

    # All-masked empty session returns clean fallback_q (or 0.0), NOT unmasked global bias!
    vm_empty = torch.zeros((2, 12), dtype=torch.bool)
    fb = torch.tensor([0.75, -0.25], dtype=torch.float32)
    out_emp = critic(xa, act, gc, valid_mask=vm_empty, fallback_q=fb)
    assert torch.equal(out_emp["q_mean"].detach(), fb)
    assert torch.equal(out_emp["q_cvar_pess"].detach(), fb)
    out_emp0 = critic(xa, act, gc, valid_mask=vm_empty)
    assert float(out_emp0["q_cvar_pess"].detach().abs().max()) == 0.0

    # Non-finite targets in hl_gauss_target_probs_fp64 & cal_ql_critic_loss: finite & fail-closed!
    probs_nan = w6.hl_gauss_target_probs_fp64(
        torch.tensor([0.5, float("nan")], dtype=torch.float64)
    )
    assert bool(torch.isfinite(probs_nan).all())
    assert abs(float(probs_nan[0].sum()) - 1.0) < 1e-12
    assert float(probs_nan[1].abs().max()) == 0.0
    with pytest.raises(w6.Wave6E2EPrecisionError):
        w6.hl_gauss_target_probs_fp64(
            torch.tensor([0.5, float("nan")], dtype=torch.float64), require_finite=True
        )
    trainer = w6.CalQLToSPOTrainer6(w6.CalQLToSPOConfig6(enabled=True, gamma=0.9))
    c_out = critic(torch.randn(4, 12, 8), torch.randn(4, 12), torch.randn(4, 4))
    rew_nan = torch.tensor([1.0, float("nan"), 0.5, 0.2], dtype=torch.float32)
    cql_nan = trainer.cal_ql_critic_loss(
        critic=critic,
        logits_beh=c_out["logits"],
        q_beh_mean=c_out["q_mean"],
        q_ood_samples=torch.randn(4, 3, dtype=torch.float32),
        trajectory_rewards=rew_nan,
    )
    assert bool(torch.isfinite(cql_nan["total"]).all())
    cql_nan["total"].backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in critic.parameters()
    )


def test_18_r2_e3bc_disabled_seals_ttc_nan_fm8_valid_mask_and_zero_host_syncs() -> None:
    """Kill [W5-P0-05], [W5-P0-06], [W5-CARBON-P0-12], [W5-P2-01..02] + LIVE 0-host-sync audit!"""
    from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
        RuntimeZeroHostSyncAuditor3K,
    )

    # 1) Disabled temporal seals fail closed on Mode-B (19723), EVAL (18628), Reserve (14137)!
    esc_off = w6.CSTrustTTCEscalator6(w6.CSTrustTTCConfig6(enabled=False))
    ad_off = w6.CausalEWCOnlineAdapter6(w6.CausalEWCOnlineConfig6(enabled=False, d_latent=256))
    assert ad_off._u_basis.size == 0  # Zero QR allocation when disabled!
    for bad_day in (19723, 18628, 14137):
        with pytest.raises(w6.Wave6E2ESealError):
            esc_off.escalate(
                mu_pass0=torch.zeros(4),
                sigma_cal=torch.ones(4),
                u_epi=torch.ones(4),
                valid_mask=torch.ones(4, dtype=torch.bool),
                cur_day=bad_day,
                cur_regime_vec=np.zeros(2),
                refine_fn=lambda m, idx: m,
            )
        with pytest.raises(w6.Wave6E2ESealError):
            ad_off.step_session(
                cur_day=bad_day,
                cur_regime_vec=np.zeros(2),
                h_feat=np.zeros((4, 256)),
                base_pred=np.zeros(4),
                sigma_cal=np.ones(4),
            )
    with pytest.raises(w6.Wave6E2ESealError):
        ad_off.step_session(
            cur_day=17100,
            cur_regime_vec=np.zeros(2),
            h_feat=np.zeros((4, 256)),
            base_pred=np.zeros(4),
            sigma_cal=np.ones(4),
            mat_day=17100,
        )

    # 2) CSTrustTTCEscalator6 masked-NaN with n_valid < k_esc + true n_escalated + FM-8 isolation!
    esc = w6.CSTrustTTCEscalator6(w6.CSTrustTTCConfig6(enabled=True, budget_frac=0.10))
    m0 = torch.full((100,), float("nan"), dtype=torch.float32)
    m0[:5] = torch.tensor([0.02, -0.01, 0.03, -0.02, 0.015], dtype=torch.float32)
    sig = torch.full((100,), 0.02, dtype=torch.float32)
    ue = torch.ones(100, dtype=torch.float32)
    vm = torch.zeros(100, dtype=torch.bool)
    vm[:5] = True
    out_sparse = esc.escalate(
        mu_pass0=m0,
        sigma_cal=sig,
        u_epi=ue,
        valid_mask=vm,
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        refine_fn=lambda m, idx: m + 0.01,
    )
    assert bool(torch.isfinite(out_sparse["mu_out"][vm]).all())
    assert int(out_sparse["n_escalated"]) == int(out_sparse["escalated_mask"].sum()) == 5

    # Exact 0-ULP cross-FM-8 partition isolation in CSTrustTTCEscalator6!
    torch.manual_seed(55)
    m_fm = torch.randn(40, dtype=torch.float32) * 0.02
    sig_fm = torch.full((40,), 0.02, dtype=torch.float32)
    ue_fm = torch.rand(40, dtype=torch.float32) + 0.2
    vm_fm = torch.ones(40, dtype=torch.bool)
    codes_fm = torch.tensor([17] * 20 + [53] * 20, dtype=torch.int64)
    out_fm_a = esc.escalate(
        mu_pass0=m_fm,
        sigma_cal=sig_fm,
        u_epi=ue_fm,
        valid_mask=vm_fm,
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        refine_fn=lambda m, idx: m * 1.3 + 0.02,
        fm8_codes=codes_fm,
    )
    m_fm_b = m_fm.clone()
    m_fm_b[20:] = m_fm_b[20:] * 10.0 + 0.5  # Perturb CRYPTO=53 wildly!
    out_fm_b = esc.escalate(
        mu_pass0=m_fm_b,
        sigma_cal=sig_fm,
        u_epi=ue_fm,
        valid_mask=vm_fm,
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        refine_fn=lambda m, idx: m * 1.3 + 0.02,
        fm8_codes=codes_fm,
    )
    assert torch.equal(
        out_fm_a["mu_out"][:20].view(torch.int32), out_fm_b["mu_out"][:20].view(torch.int32)
    )

    # 3) CausalEWCOnlineAdapter6 valid_mask padded-NaN handling + disabled rollback_count key!
    rng = np.random.default_rng(123)
    bp_pad = rng.normal(0.0, 0.02, 16).astype(np.float32)
    bp_pad[12:] = np.nan
    h_pad = rng.standard_normal((16, 64)).astype(np.float32)
    h_pad[12:, :] = np.nan
    vm_np = np.array([True] * 12 + [False] * 4, dtype=np.bool_)
    out_ad_off = ad_off.step_session(
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        h_feat=np.zeros((16, 256), dtype=np.float32),
        base_pred=bp_pad,
        sigma_cal=np.full(16, 0.02, dtype=np.float32),
        valid_mask=vm_np,
    )
    assert out_ad_off["rollback_count"] == 0
    assert np.array_equal(out_ad_off["mu_adapted"].view(np.uint32), bp_pad.view(np.uint32))

    ad_on = w6.CausalEWCOnlineAdapter6(
        w6.CausalEWCOnlineConfig6(enabled=True, d_latent=64, riw_cfg=w6.RIWMQConfig6(enabled=True))
    )
    r_ad = ad_on.step_session(
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        h_feat=h_pad,
        base_pred=bp_pad,
        sigma_cal=np.full(16, 0.02, dtype=np.float32),
        y_future_for_queue=(bp_pad + 0.01).astype(np.float32),
        mat_day=17101,
        valid_mask=vm_np,
    )
    assert bool(np.isfinite(r_ad["mu_adapted"][vm_np]).all())

    # 4) LIVE RuntimeZeroHostSyncAuditor3K(fail_closed=True) == 0 host syncs across ALL hot paths!
    dfl = w6.WoodburyConicKKTDFL6(w6.WoodburyConicKKTConfig6(enabled=True, n_newton_iters=15))
    critic = w6.HLGaussCategoricalCVaRCritic6(
        w6.HLGaussCriticConfig6(
            enabled=True, d_asset_in=8, d_global_in=4, d_hidden=32, n_ensemble=2
        )
    )
    trainer = w6.CalQLToSPOTrainer6(w6.CalQLToSPOConfig6(enabled=True, gamma=0.9))
    r_z = (torch.randn(1, 16, dtype=torch.float32) * 0.02).requires_grad_(True)
    r_z_in = r_z.clone()
    s_z = torch.full((1, 16), 0.20, dtype=torch.float32)
    w_z = torch.zeros(1, 16, dtype=torch.float32)
    c1_z = torch.full((1, 16), 5e-4, dtype=torch.float32)
    c2_z = torch.full((1, 16), 1e-3, dtype=torch.float32)
    b_z = torch.randn(1, 16, 4, dtype=torch.float32) * 0.05
    f_z = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    xa_z = torch.randn(4, 16, 8, dtype=torch.float32)
    act_z = torch.randn(4, 16, dtype=torch.float32) * 0.02
    gc_z = torch.randn(4, 4, dtype=torch.float32)
    rew_z = torch.randn(4, dtype=torch.float32)
    qood_z = torch.randn(4, 3, dtype=torch.float32)
    lp_n = torch.randn(4, dtype=torch.float32, requires_grad=True)
    lp_o = torch.randn(4, dtype=torch.float32)
    adv_z = torch.randn(4, dtype=torch.float32)

    with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud:
        w_out_z = dfl(r_z_in, s_z, w_z, c1_z, c2_z, b_tilde=b_z, f_mat=f_z)
        w_out_z.sum().backward()
        c_out_z = critic(xa_z, act_z, gc_z)
        cql_z = trainer.cal_ql_critic_loss(
            critic=critic,
            logits_beh=c_out_z["logits"],
            q_beh_mean=c_out_z["q_mean"],
            q_ood_samples=qood_z,
            trajectory_rewards=rew_z,
        )
        cql_z["total"].backward()
        spo_z = trainer.spo_actor_loss(logp_new=lp_n, logp_old=lp_o, advantages=adv_z)
        spo_z["loss"].backward()
        _ = esc.escalate(
            mu_pass0=m_fm,
            sigma_cal=sig_fm,
            u_epi=ue_fm,
            valid_mask=vm_fm,
            cur_day=17100,
            cur_regime_vec=np.zeros(2),
            refine_fn=lambda m, idx: m * 1.1,
        )
        _ = esc.escalate(
            mu_pass0=m_fm,
            sigma_cal=sig_fm,
            u_epi=ue_fm,
            valid_mask=vm_fm,
            cur_day=17100,
            cur_regime_vec=np.zeros(2),
            refine_fn=lambda m, idx: m * 1.1,
            fm8_codes=codes_fm,
        )
    assert aud.total_syncs == 0, f"Unexpected runtime host syncs: {aud.counts}"


def test_19_r3_abstaining_constant_r2x_nan_vol_scale_and_numpy_fm8_padding() -> None:
    """Kill [W5B-NEON-P0-3]/[CAMP-P0-5], #2148 P2 (NaN vol_scale), and #2164 P2 (-1 NumPy FM-8)."""
    # 1) Constant/zero-variance abstaining CN cash-holding r_2x -> 54 finite metrics (0 NaN crash!)
    rng = np.random.default_rng(2026)
    n_t, n_a = 40, 12
    days = np.arange(17600, 17600 + n_t, dtype=np.int64)
    y_p = rng.normal(0.0, 0.015, size=(n_t, n_a))
    mu_p = rng.normal(0.0, 0.005, size=(n_t, n_a))
    sig_p = np.full((n_t, n_a), 0.02, dtype=np.float64)
    vm_p = np.ones((n_t, n_a), dtype=np.bool_)
    var_s = np.full(n_t, 0.015, dtype=np.float64)
    es_s = np.full(n_t, 0.022, dtype=np.float64)
    bm_ret = rng.normal(0.0005, 0.008, size=(n_t, 2))
    bm_loss = rng.uniform(0.0002, 0.0006, size=(n_t, 2))
    is_zero = {
        "spread_bps": 0.0,
        "temp_impact_bps": 0.0,
        "perm_impact_bps": 0.0,
        "delay_overnight_bps": 0.0,
        "opportunity_unfilled_bps": 0.0,
    }
    eng = w6.SOTACert54DominanceEngine6(
        w6.SOTACert54Config6(enabled=True, n_bootstrap=100, mcs_replicates=60, seed=42),
        trial_ledger=w6.DSRGlobalTrialLedger6(),
    )
    for const_r in (0.0, 0.001):
        rep = eng.evaluate_54_metrics(
            family="F1",
            epoch_days=days,
            y_true_panel=y_p,
            mu_pred_panel=mu_p,
            sigma_pred_panel=sig_p,
            valid_mask_panel=vm_p,
            gross_returns=np.full(n_t, const_r, dtype=np.float64),
            daily_turnover=np.zeros(n_t, dtype=np.float64),
            is_components_bps=is_zero,
            var_pred_series=var_s,
            es_pred_series=es_s,
            benchmark_returns_matrix=bm_ret,
            benchmark_losses_matrix=bm_loss,
        )
        assert rep["n_metrics"] == 54
        assert all(math.isfinite(v) for v in rep["metrics_flat"].values())

    # 2) #2148 P2: Active-NaN vol_scale in HLGaussCategoricalCVaRCritic6.forward fails closed!
    critic = w6.HLGaussCategoricalCVaRCritic6(
        w6.HLGaussCriticConfig6(
            enabled=True, d_asset_in=8, d_global_in=4, d_hidden=32, n_ensemble=2
        )
    )
    xa = torch.randn(2, 10, 8, dtype=torch.float32)
    act = torch.randn(2, 10, dtype=torch.float32) * 0.02
    gc = torch.randn(2, 4, dtype=torch.float32)
    fb = torch.tensor([0.5, -0.75], dtype=torch.float32)
    vs_bad = torch.tensor([0.02, float("nan")], dtype=torch.float32)
    out_vs = critic(xa, act, gc, vol_scale=vs_bad, fallback_q=fb)
    assert bool(torch.isfinite(out_vs["q_mean"]).all())
    assert bool(torch.isfinite(out_vs["q_cvar_pess"]).all())
    assert float(out_vs["q_mean"][1].detach()) == float(fb[1])
    assert float(out_vs["q_cvar_pess"][1].detach()) == float(fb[1])
    out_vs["q_mean"].sum().backward()
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in critic.parameters()
    )

    # 3) #2164 P2: Host-NumPy fm8_codes allows -1 padding on masked slots (rejects illegal active)!
    esc = w6.CSTrustTTCEscalator6(w6.CSTrustTTCConfig6(enabled=True, budget_frac=0.20))
    m0 = torch.randn(20, dtype=torch.float32) * 0.02
    sig = torch.full((20,), 0.02, dtype=torch.float32)
    ue = torch.ones(20, dtype=torch.float32)
    vm_t = torch.tensor([True] * 14 + [False] * 6, dtype=torch.bool)
    fm8_np = np.array([17] * 7 + [35] * 7 + [w6.FM8_PADDING_CODE] * 6, dtype=np.int64)
    out_np = esc.escalate(
        mu_pass0=m0,
        sigma_cal=sig,
        u_epi=ue,
        valid_mask=vm_t,
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        refine_fn=lambda m, idx: m * 1.15,
        fm8_codes=fm8_np,
    )
    out_t = esc.escalate(
        mu_pass0=m0,
        sigma_cal=sig,
        u_epi=ue,
        valid_mask=vm_t,
        cur_day=17100,
        cur_regime_vec=np.zeros(2),
        refine_fn=lambda m, idx: m * 1.15,
        fm8_codes=torch.from_numpy(fm8_np),
    )
    assert torch.equal(out_np["mu_out"].view(torch.int32), out_t["mu_out"].view(torch.int32))
    assert torch.equal(out_np["escalated_mask"], out_t["escalated_mask"])
    # Illegal code on an ACTIVE slot in NumPy fm8_codes still fails closed!
    fm8_bad = fm8_np.copy()
    fm8_bad[0] = -1
    with pytest.raises(w6.Wave6E2EContractError):
        esc.escalate(
            mu_pass0=m0,
            sigma_cal=sig,
            u_epi=ue,
            valid_mask=vm_t,
            cur_day=17100,
            cur_regime_vec=np.zeros(2),
            refine_fn=lambda m, idx: m * 1.15,
            fm8_codes=fm8_bad,
        )

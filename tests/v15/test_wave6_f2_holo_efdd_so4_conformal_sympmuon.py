"""Comprehensive Cold-CPU Verification Suite for Wave 6 Family F2 Standalone Module.

Verifies all Carbon-High hardened (`#1969`, `#1978`, `#1983`, `#2024`) mathematical
invariants, strict IEEE-754 FP32/FP64 contracts, `0-ULP` OFF parity (`-0.0` preserving),
`0-ULP` FM-8 partition isolation, static hygiene gates, and safe scaling across
`D in {256, 1024, 5128, 8192, 10240}` and `N in {64, 512, 15300}`.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch

import mars_titan.v15.families.wave6_f2_holo_efdd_so4_conformal_sympmuon as w6f2
from mars_titan.v15.families.wave6_f2_holo_efdd_so4_conformal_sympmuon import (
    FM8_LEGAL_CODES,
    POLAR_EXPRESS_COEFFS_5,
    SUPPORTED_FAMILIES,
    F2ChunkSO4MagnusKuramoto6,
    F2ConformalTorusJEPA6,
    F2GeoRLEncoder6,
    F2HoloPolarEFDDScan6,
    F2HSympMuon6,
    F2NyquistSmithPLL6,
    F2Wave6Config,
    F2Wave6UpgradeBundle,
    StrictIEEE754Error,
    bounded_pfaffian_cayley_so4_f32,
    complex_symplectic_polar_express_f32,
    mark_symplectic_param,
    pack_so4_skew_matrix,
    poincare_pole_natural_step,
    polar_efdd_parallel_scan_f32,
    von_mises_entropy_f32,
    von_mises_nll_overflow_safe,
)


def _h2_transfer_dist_sq(w1: float, g1: float, w2: float, g2: float) -> float:
    """Exact analytic H_2 squared distance between normalized continuous-time oscillators."""
    denom = complex(g1 + g2, -(w1 - w2))
    inner = math.sqrt(4.0 * g1 * g2) / denom
    return float(2.0 - 2.0 * inner.real)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Governance Seals (`#419`, `#1934`, `#2024`)
# ---------------------------------------------------------------------------


def test_static_hygiene_zero_bare_asserts_and_forbidden_apis() -> None:
    assert SUPPORTED_FAMILIES == ("F2",)
    src_path = Path(inspect.getfile(w6f2))
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts in production module: {bare_asserts}"

    forbidden_calls = {
        "scatter_add_",
        "index_add_",
        "item",
        "half",
        "bfloat16",
        "svd",
        "eigh",
        "inv",
        "solve",
        "cholesky",
    }
    found_bad: list[tuple[int, str]] = []
    forbidden_dtype_attrs = {"complex64", "complex128", "float8_e4m3fn", "float8_e5m2"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden_calls:
                found_bad.append((node.lineno, node.func.attr))
        if isinstance(node, ast.Attribute) and node.attr in forbidden_dtype_attrs:
            found_bad.append((node.lineno, node.attr))
    assert found_bad == [], f"Forbidden runtime/sync/cuSOLVER/dtype usages found: {found_bad}"
    assert "allow_tf32" not in src_text


# ---------------------------------------------------------------------------
# 2. Pure-FP32 Polar-EFDD Parallel Scan (`T = 8,192`, `0` FP64 Ops!)
# ---------------------------------------------------------------------------


def test_polar_efdd_scan_8192_norm_and_phase_precision() -> None:
    torch.manual_seed(2026)
    t_len = 8192
    gamma_slow = 0.0005
    omega_val = 1.23456789

    log_r = torch.full((1, t_len, 1), -gamma_slow, dtype=torch.float32)
    dphi = torch.full((1, t_len, 1), omega_val, dtype=torch.float32)
    b_re = 0.01 * torch.randn((1, t_len, 1), dtype=torch.float32)
    b_im = 0.01 * torch.randn((1, t_len, 1), dtype=torch.float32)

    # Pure-FP32 O(log T) Polar-EFDD parallel scan
    h_re, h_im, cum_ph_hi, cum_ph_lo = polar_efdd_parallel_scan_f32(
        log_r, dphi, b_re, b_im, return_cum_phase=True
    )
    assert h_re.dtype == torch.float32
    assert h_im.dtype == torch.float32

    # Exact FP64 sequential ground truth (using exact float32 input values)
    lr_np = log_r[0, :, 0].double().numpy()
    dp_np = dphi[0, :, 0].double().numpy()
    br_np = b_re[0, :, 0].double().numpy()
    bi_np = b_im[0, :, 0].double().numpy()
    ref_re = torch.zeros(t_len, dtype=torch.float64)
    ref_im = torch.zeros(t_len, dtype=torch.float64)
    acc_r, acc_i = 0.0, 0.0
    for idx in range(t_len):
        rr = math.exp(float(lr_np[idx]))
        cc = math.cos(float(dp_np[idx]))
        ss = math.sin(float(dp_np[idx]))
        nr = rr * (cc * acc_r - ss * acc_i) + float(br_np[idx])
        ni = rr * (ss * acc_r + cc * acc_i) + float(bi_np[idx])
        acc_r, acc_i = nr, ni
        ref_re[idx] = acc_r
        ref_im[idx] = acc_i

    err_abs = torch.hypot(h_re[0, :, 0].double() - ref_re, h_im[0, :, 0].double() - ref_im)
    max_ref = float(torch.hypot(ref_re, ref_im).max())
    rel_err = float(err_abs.max()) / max(max_ref, 1e-12)
    assert rel_err < 5e-5, f"Polar-EFDD FP32 scan relative error too high: {rel_err}"

    # Verify exact 0.0 rad cumulative EFDD phase accumulation over T = 8,192
    efdd_total_phase = float(cum_ph_hi[0, -1, 0].double() + cum_ph_lo[0, -1, 0].double())
    exact_phase = t_len * float(dphi[0, 0, 0].double())
    assert abs(efdd_total_phase - exact_phase) < 1e-10

    # Verify unitary rotation norm drift << naive FP32 Cartesian drift at T = 8,192
    u_re = torch.tensor(math.cos(omega_val), dtype=torch.float32)
    u_im = torch.tensor(math.sin(omega_val), dtype=torch.float32)
    pr = torch.tensor(1.0, dtype=torch.float32)
    pi = torch.tensor(0.0, dtype=torch.float32)
    for _ in range(t_len):
        pr, pi = u_re * pr - u_im * pi, u_re * pi + u_im * pr
    naive_norm_drift = abs(math.hypot(float(pr), float(pi)) - 1.0)
    ang_red = float(w6f2._cody_waite_reduce_efdd_f32(cum_ph_hi[0, -1, 0], cum_ph_lo[0, -1, 0]))
    efdd_norm_drift = abs(math.cos(ang_red) ** 2 + math.sin(ang_red) ** 2 - 1.0)
    assert efdd_norm_drift < 5e-7
    assert naive_norm_drift > 50.0 * max(efdd_norm_drift, 1e-10)


@pytest.mark.parametrize("t_len", [1, 7, 37, 65])
def test_polar_efdd_scan_arbitrary_lengths_and_autograd(t_len: int) -> None:
    torch.manual_seed(11 + t_len)
    log_r = -torch.rand((2, t_len, 8), dtype=torch.float32) * 0.2
    dphi = torch.randn((2, t_len, 8), dtype=torch.float32) * 0.5
    b_re = torch.randn((2, t_len, 8), dtype=torch.float32, requires_grad=True)
    b_im = torch.randn((2, t_len, 8), dtype=torch.float32, requires_grad=True)

    h_re, h_im = polar_efdd_parallel_scan_f32(log_r, dphi, b_re, b_im)
    assert h_re.shape == (2, t_len, 8)
    assert torch.isfinite(h_re).all() and torch.isfinite(h_im).all()

    # Exact sequential parity check
    cur_r = torch.zeros((2, 8), dtype=torch.float64)
    cur_i = torch.zeros((2, 8), dtype=torch.float64)
    for t in range(t_len):
        rr = torch.exp(log_r[:, t].double())
        cc = torch.cos(dphi[:, t].double())
        ss = torch.sin(dphi[:, t].double())
        nr = rr * (cc * cur_r - ss * cur_i) + b_re[:, t].detach().double()
        ni = rr * (ss * cur_r + cc * cur_i) + b_im[:, t].detach().double()
        cur_r, cur_i = nr, ni
        assert float((h_re[:, t].detach().double() - cur_r).abs().max()) < 5e-6
        assert float((h_im[:, t].detach().double() - cur_i).abs().max()) < 5e-6

    loss = (h_re.pow(2) + h_im.pow(2)).mean()
    loss.backward()
    assert b_re.grad is not None and torch.isfinite(b_re.grad).all()
    assert b_im.grad is not None and torch.isfinite(b_im.grad).all()


# ---------------------------------------------------------------------------
# 3. Causal K=3 Gabor + ExpFOH Boundedness + Century OU Floor
# ---------------------------------------------------------------------------


def test_causal_gabor_0ulp_causality_and_expfoh_crash_boundedness() -> None:
    torch.manual_seed(42)
    scan = F2HoloPolarEFDDScan6(d_model=64, gabor_stages=3, enable_causal_gabor=True)
    with torch.no_grad():
        scan.gabor_mix.fill_(0.5)

    # Check century decay floor strictly enforced
    lam = scan.effective_lambda()
    assert float(lam.detach().min()) >= (1.0 / 25200.0) - 1e-9

    x = torch.randn((2, 4, 40, 64), dtype=torch.float32)
    dt_cal = torch.ones((2, 4, 40), dtype=torch.float32)
    dt_cal[:, :, 15] = 9.0  # 9-day CN Golden Week holiday gap
    dtau_vol = torch.ones((2, 4, 40), dtype=torch.float32)
    dtau_vol[:, :, 25] = 25.0  # 5-sigma crash volatility clock spike

    y_ref, aux_ref = scan(x, dt_cal=dt_cal, dtau_vol=dtau_vol)
    assert torch.isfinite(y_ref).all()
    # ExpFOH + OU scaling prevents 78x crash blowup
    assert float(y_ref.detach().abs().max()) < 25.0

    # Literal 0-ULP future causality at t_split = 20
    t_split = 20
    x_mut = x.clone()
    x_mut[:, :, t_split + 1 :, :] += 1e6
    dt_mut = dt_cal.clone()
    dt_mut[:, :, t_split + 1 :] = 50.0
    y_mut, _ = scan(x_mut, dt_cal=dt_mut, dtau_vol=dtau_vol)
    max_future_bleed = float(
        (y_ref.detach()[:, :, : t_split + 1, :] - y_mut.detach()[:, :, : t_split + 1, :])
        .abs()
        .max()
    )
    assert max_future_bleed == 0.0, f"Future causality leaked: {max_future_bleed}"

    # Verify autograd across scan + Gabor parameters
    y_ref.pow(2).mean().backward()
    assert scan.omega.grad is not None and torch.isfinite(scan.omega.grad).all()
    assert scan.raw_lambda.grad is not None and torch.isfinite(scan.raw_lambda.grad).all()
    assert scan.gabor_mix.grad is not None and float(scan.gabor_mix.grad.abs().max()) > 0.0


# ---------------------------------------------------------------------------
# 4. Bounded Pfaffian Cayley SO(4) (`||S|| = 1e10`, `0` `-I_4` Lock) + Magnus-2 Lévy Area
# ---------------------------------------------------------------------------


def test_bounded_pfaffian_cayley_so4_extreme_1e10_zero_nan_zero_minus_i_lock() -> None:
    torch.manual_seed(7)
    eye4 = torch.eye(4, dtype=torch.float32)

    for scale in [0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e10, 1e30]:
        raw = torch.randn((32, 4, 4), dtype=torch.float32) * scale
        s_mat = 0.5 * (raw - raw.transpose(-2, -1))
        q_mat = bounded_pfaffian_cayley_so4_f32(s_mat, tau_max=1.5)

        assert torch.isfinite(q_mat).all(), f"Non-finite Q at scale={scale}"
        ortho_err = float((torch.matmul(q_mat.transpose(-2, -1), q_mat) - eye4).abs().max())
        assert ortho_err < 2e-6, f"Orthogonality drift {ortho_err} at scale={scale}"
        dets = torch.linalg.det(q_mat.double())
        assert float((dets - 1.0).abs().max()) < 2e-6, f"det(Q) != +1 at scale={scale}"

        # ZERO asymptotic -I_4 lock even at ||S|| = 1e10..1e30!
        dist_to_neg_i = float((q_mat + eye4).norm(dim=(-2, -1)).mean())
        assert dist_to_neg_i > 1.5, f"Collapsed toward -I_4 ({dist_to_neg_i}) at scale={scale}"

    # Literal 0.0 (0-ULP) reduction to SO(2) x SO(2) when cross-plane entries are 0!
    wa = torch.tensor([0.7, -1.2], dtype=torch.float32)
    wb = torch.tensor([-0.4, 0.9], dtype=torch.float32)
    z0 = torch.zeros_like(wa)
    s_diag = pack_so4_skew_matrix(wa, wb, z0, z0, z0, z0)
    q_diag = bounded_pfaffian_cayley_so4_f32(s_diag, tau_max=1.5)
    assert float(q_diag[:, :2, 2:].abs().max()) == 0.0
    assert float(q_diag[:, 2:, :2].abs().max()) == 0.0


def test_so4_magnus2_levy_area_path_order_separation() -> None:
    # Construct shock A (vol spike) and shock B (price crash) in non-Abelian so(4)
    wa_a, wb_a = torch.tensor(0.9), torch.tensor(0.1)
    wa_b, wb_b = torch.tensor(0.1), torch.tensor(0.8)
    om_a = pack_so4_skew_matrix(
        wa_a, wb_a, torch.tensor(0.45), torch.tensor(-0.30), torch.tensor(0.25), torch.tensor(0.35)
    )
    om_b = pack_so4_skew_matrix(
        wa_b, wb_b, torch.tensor(-0.35), torch.tensor(0.50), torch.tensor(-0.40), torch.tensor(0.15)
    )
    h0 = torch.tensor([1.0, 0.0, 0.5, 0.5], dtype=torch.float32)

    # Path A -> B vs Path B -> A under Magnus-2 commutator
    comm_ab = om_a @ om_b - om_b @ om_a
    comm_ba = om_b @ om_a - om_a @ om_b
    q_ab = bounded_pfaffian_cayley_so4_f32(0.5 * (om_b + (1.0 / 12.0) * comm_ab), tau_max=1.5) @ (
        bounded_pfaffian_cayley_so4_f32(0.5 * om_a, tau_max=1.5)
    )
    q_ba = bounded_pfaffian_cayley_so4_f32(0.5 * (om_a + (1.0 / 12.0) * comm_ba), tau_max=1.5) @ (
        bounded_pfaffian_cayley_so4_f32(0.5 * om_b, tau_max=1.5)
    )
    sep_nonabelian = float((q_ab @ h0 - q_ba @ h0).norm())
    assert sep_nonabelian > 0.1, (
        f"Non-Abelian SO(4) path-order separation too small: {sep_nonabelian}"
    )

    # Verify end-to-end F2ChunkSO4MagnusKuramoto6 separates reversed sequence inputs!
    torch.manual_seed(9)
    layer = F2ChunkSO4MagnusKuramoto6(d_model=16, enable_so4_magnus=True, enable_fm8_kuramoto=False)
    with torch.no_grad():
        layer.gen_up_cross.weight.normal_(0.0, 0.6)
    x_a = torch.randn((1, 1, 1, 16), dtype=torch.float32)
    x_b = torch.randn((1, 1, 1, 16), dtype=torch.float32)
    x_c = torch.randn((1, 1, 1, 16), dtype=torch.float32)
    seq_ab = torch.cat((x_a, x_b, x_c), dim=2)
    seq_ba = torch.cat((x_b, x_a, x_c), dim=2)
    out_ab, aux_ab = layer(seq_ab)
    out_ba, aux_ba = layer(seq_ba)
    assert float((out_ab.detach()[:, :, 1] - out_ba.detach()[:, :, 1]).norm()) > 0.1
    assert float(aux_ab["magnus_comm_norm"].detach()[:, :, 1].mean()) > 0.0
    assert float(aux_ba["magnus_comm_norm"].detach()[:, :, 1].mean()) > 0.0


# ---------------------------------------------------------------------------
# 5. FM-8 Kuramoto `0-ULP` Isolation, Adaptive Rank & `N = 15,300` Scaling
# ---------------------------------------------------------------------------


def test_fm8_kuramoto_0ulp_isolation_and_adaptive_rank() -> None:
    torch.manual_seed(123)
    layer = F2ChunkSO4MagnusKuramoto6(d_model=32, enable_so4_magnus=True, enable_fm8_kuramoto=True)
    with torch.no_grad():
        layer.gen_up_cross.weight.normal_(0.0, 0.2)

    bsz, n_assets, t_len, d_model = 1, 80, 4, 32
    h = torch.randn((bsz, n_assets, t_len, d_model), dtype=torch.float32)
    log_adv = torch.randn((bsz, n_assets, t_len), dtype=torch.float32)
    # First 64 assets in bucket 17 (US -> r_p = 2), last 16 assets in bucket 53 (CRYPTO -> r_p = 1)
    fm8 = torch.cat(
        (
            torch.full((bsz, 64), FM8_LEGAL_CODES[0], dtype=torch.long),
            torch.full((bsz, 16), FM8_LEGAL_CODES[-1], dtype=torch.long),
        ),
        dim=1,
    )

    out_ref, aux_ref = layer(h, fm8_partition_ids=fm8, log_adv=log_adv)
    assert torch.isfinite(out_ref).all()

    # Mutate bucket 53 massively in h AND log_adv -> bucket 17 MUST have LITERAL 0.0 (0-ULP) change!
    h_mut = h.clone()
    adv_mut = log_adv.clone()
    h_mut[:, 64:, :, :] += 1e6
    adv_mut[:, 64:, :] += 15.0
    out_mut, aux_mut = layer(h_mut, fm8_partition_ids=fm8, log_adv=adv_mut)

    bleed_h = float((out_ref.detach()[:, :64] - out_mut.detach()[:, :64]).abs().max())
    bleed_r = float(
        (aux_ref["kuramoto_R"].detach()[:, :64] - aux_mut["kuramoto_R"].detach()[:, :64])
        .abs()
        .max()
    )
    assert bleed_h == 0.0, f"FM-8 isolation violated on h: {bleed_h}"
    assert bleed_r == 0.0, f"FM-8 isolation violated on Kuramoto R: {bleed_r}"


# ---------------------------------------------------------------------------
# 6. Tied-Generator Conformal-Torus JEPA (`10x` Radial Shock + `kappa = 1e6` + SIGReg)
# ---------------------------------------------------------------------------


def test_conformal_torus_jepa_radial_shock_overflow_and_sigreg() -> None:
    torch.manual_seed(99)
    cfg = F2Wave6Config(d_model=64, enabled=True)
    bundle = F2Wave6UpgradeBundle(cfg)

    # Exact parameter-tying verification (shared data_ptr() with F2HoloPolarEFDDScan6!)
    assert bundle.jepa.omega_tied.data_ptr() == bundle.scan.omega.data_ptr()
    assert bundle.jepa.raw_lambda_tied.data_ptr() == bundle.scan.raw_lambda.data_ptr()

    # Overflow-safe von Mises NLL & entropy up to kappa = 1e6 in strict FP32
    kappas = torch.logspace(-6, 6, 25, dtype=torch.float32)
    nll_grid = von_mises_nll_overflow_safe(torch.full_like(kappas, 0.1), kappas)
    ent_grid, cstd_grid = von_mises_entropy_f32(kappas)
    assert torch.isfinite(nll_grid).all()
    assert torch.isfinite(ent_grid).all()
    assert torch.isfinite(cstd_grid).all()
    assert float(ent_grid[0]) > float(ent_grid[-1])  # Low kappa -> higher circular entropy!

    # 10x radial shock along identical phase ray -> MUST give large loss & non-zero gradient!
    jepa = F2ConformalTorusJEPA6(d_model=64, student_t_nu=4.0, sigreg_weight=0.0)
    z_ctx = torch.randn((4, 8, 64), dtype=torch.float32, requires_grad=True)
    # Build target at exact predicted phase (zero angular error) with calm vs 10x radial shock!
    with torch.no_grad():
        pred0 = jepa.predict_distribution(z_ctx, dt_horizon=1.0)
        r_calm = torch.exp(pred0["rho_hat"])
        th0 = pred0["theta_hat"]
        z_calm = torch.stack((r_calm * torch.cos(th0), r_calm * torch.sin(th0)), dim=-1).reshape_as(
            z_ctx
        )
        z_shock = 10.0 * z_calm  # 10x radial shock, IDENTICAL phase!

    res_calm = jepa(z_ctx, z_calm, dt_horizon=1.0)
    res_shock = jepa(z_ctx, z_shock, dt_horizon=1.0)
    delta_rad_loss = float(
        (res_shock["radial_student_t_nll"] - res_calm["radial_student_t_nll"]).detach()
    )
    # Exact analytic Student-t_4 delta at sigma_0 = softplus(0.5) ~= 0.9741 is ~2.1855!
    sigma_0 = float(torch.nn.functional.softplus(torch.tensor(0.5)))
    expected_delta = 2.5 * math.log1p((math.log(10.0) ** 2) / (4.0 * sigma_0 * sigma_0))
    assert abs(delta_rad_loss - expected_delta) < 1e-4, (
        f"Radial shock delta {delta_rad_loss} != exact analytic {expected_delta}"
    )
    assert delta_rad_loss > 2.0

    res_shock["total_loss"].backward()
    assert z_ctx.grad is not None
    assert float(z_ctx.grad.abs().max()) > 1e-4, "Radial shock gradient vanished!"

    # Verify Student-t_4 redescending influence bounds 50-sigma outlier gradient >> 100x vs Gaussian
    resid_50 = torch.tensor(50.0, dtype=torch.float32, requires_grad=True)
    nll_50 = w6f2.student_t_radial_nll_f32(resid_50, torch.tensor(1.0), nu=4.0)
    nll_50.backward()
    assert resid_50.grad is not None
    assert 50.0 / float(resid_50.grad.abs()) > 400.0

    # Circular-SIGReg cleanly separates single-angle phase collapse from uniform spread
    jepa_reg = F2ConformalTorusJEPA6(d_model=32, sigreg_harmonics=4)
    rho_ok = torch.randn((256, 16), dtype=torch.float32)
    th_collapsed = torch.zeros((256, 16), dtype=torch.float32)
    th_uniform = (
        torch.linspace(-math.pi, math.pi, 256, dtype=torch.float32).unsqueeze(-1).expand(256, 16)
    )
    loss_col = float(jepa_reg.circular_sigreg_loss(rho_ok, th_collapsed).detach())
    loss_uni = float(jepa_reg.circular_sigreg_loss(rho_ok, th_uniform).detach())
    assert loss_col > 1.2 and loss_uni < 0.05


# ---------------------------------------------------------------------------
# 7. H-SympMuon (`H_2` Pole Equalization `1.000x` + Cushioned Polar Express)
# ---------------------------------------------------------------------------


def test_hsympmuon_poincare_equalization_and_symplectic_polar_express() -> None:
    # 1) Exact H_2 Poincaré pole equalization: 252d vs 5d pole step ratio == 1.000x!
    g_5d = math.log(2.0) / 5.0
    g_252d = math.log(2.0) / 252.0
    w_5d = 2.0 * math.pi / 5.0
    w_252d = 2.0 * math.pi / 252.0

    # Euclidean baseline distortion > 2,500x
    euc_ratio = _h2_transfer_dist_sq(w_252d, g_252d, w_252d + 1e-4, g_252d) / _h2_transfer_dist_sq(
        w_5d, g_5d, w_5d + 1e-4, g_5d
    )
    assert euc_ratio > 2500.0

    omega = torch.tensor([w_5d, w_252d], dtype=torch.float64)
    gamma = torch.tensor([g_5d, g_252d], dtype=torch.float64)
    grad_w = torch.tensor([1.0, 1.0], dtype=torch.float64)
    grad_g = torch.tensor([0.0, 0.0], dtype=torch.float64)
    w_new, g_new = poincare_pole_natural_step(
        omega, gamma, grad_w, grad_g, lr=1e-3, trust_region=True
    )
    d_5d = _h2_transfer_dist_sq(w_5d, g_5d, float(w_new[0]), float(g_new[0]))
    d_252d = _h2_transfer_dist_sq(w_252d, g_252d, float(w_new[1]), float(g_new[1]))
    poincare_ratio = d_252d / d_5d
    assert abs(poincare_ratio - 1.0) < 1e-4, f"Poincaré equalization failed: {poincare_ratio}"
    assert float(g_new.min()) >= (1.0 / 25200.0)

    # 2) Complex-Symplectic Polar Express (cushioned POLAR_EXPRESS_COEFFS_5):
    assert len(POLAR_EXPRESS_COEFFS_5) == 5
    torch.manual_seed(314)
    p_dim = 16
    d_dim = 2 * p_dim
    j_mat = torch.zeros((d_dim, d_dim), dtype=torch.float32)
    for idx in range(p_dim):
        j_mat[2 * idx, 2 * idx + 1] = -1.0
        j_mat[2 * idx + 1, 2 * idx] = 1.0

    g_mat = torch.randn((d_dim, d_dim), dtype=torch.float32)
    u_symp = complex_symplectic_polar_express_f32(g_mat, steps=5)
    assert u_symp.dtype == torch.float32
    assert torch.isfinite(u_symp).all()

    # Exact 0.0 (0-ULP) J_P-equivariance by algebraic construction!
    j_err = float((u_symp @ j_mat - j_mat @ u_symp).abs().max())
    assert j_err == 0.0, f"J-equivariance violation: {j_err}"

    # Verify Polar Express singular values cluster tightly near 1.0 (NOT Keller-5's 0.70!)
    svals = torch.linalg.svdvals(u_symp.double())
    assert float(svals.min()) > 0.85 and float(svals.max()) < 1.15
    assert abs(float(svals.mean()) - 1.0) < 0.05

    # 3) Full F2HSympMuon6 optimizer step on F2Wave6UpgradeBundle
    cfg = F2Wave6Config(d_model=32, enabled=True)
    bundle = F2Wave6UpgradeBundle(cfg)
    opt = F2HSympMuon6(
        bundle.build_optimizer_param_groups(lr_pole=1e-3, lr_symp=1e-3, lr_other=1e-3)
    )
    x = torch.randn((1, 4, 8, 32), dtype=torch.float32)
    h_out, epist, _ = bundle.encode(x)
    loss = h_out.pow(2).mean() + epist.mean()
    loss.backward()
    opt.step()
    for p in bundle.parameters():
        assert torch.isfinite(p).all()


# ---------------------------------------------------------------------------
# 8. Sign-Preserving 6D Geo-RL Encoder + Coherence-Gated Nyquist Smith-PLL
# ---------------------------------------------------------------------------


def test_sign_preserving_geo_rl_and_coherence_gated_nyquist_pll() -> None:
    torch.manual_seed(55)
    enc = F2GeoRLEncoder6(out_dim=8)
    s_pos = torch.tensor([[[1.5, 0.2]]], dtype=torch.float32)
    s_neg = torch.tensor([[[-1.5, 0.2]]], dtype=torch.float32)
    h_re = torch.ones((1, 1, 8), dtype=torch.float32)
    h_im = torch.zeros((1, 1, 8), dtype=torch.float32)
    kura_calm = torch.full((1, 1, 1), 0.15, dtype=torch.float32)
    kura_crisis = torch.full((1, 1, 1), 0.92, dtype=torch.float32)
    zeros1 = torch.zeros((1, 1, 1), dtype=torch.float32)

    out_pos = enc(
        s_pos,
        h_re=h_re,
        h_im=h_im,
        kuramoto_r=kura_calm,
        lead_lag=zeros1,
        circ_entropy=zeros1,
        radial_z=zeros1,
    )
    out_neg = enc(
        s_neg,
        h_re=h_re,
        h_im=h_im,
        kuramoto_r=kura_calm,
        lead_lag=zeros1,
        circ_entropy=zeros1,
        radial_z=zeros1,
    )
    out_crisis = enc(
        s_pos,
        h_re=h_re,
        h_im=h_im,
        kuramoto_r=kura_crisis,
        lead_lag=zeros1,
        circ_entropy=zeros1,
        radial_z=zeros1,
    )
    # Strictly sign-preserving (curing wave4e:L1676 sqrt(s0^2+s1^2) sign erasure!)
    assert float(out_pos["rl_state"].detach()[0, 0, 0]) > 0.0
    assert float(out_neg["rl_state"].detach()[0, 0, 0]) < 0.0
    assert out_pos["geom_6d"].shape == (1, 1, 6)
    # Smooth contagion de-grossing reduces risk_gate cleanly in crisis
    assert float(out_crisis["risk_gate"].detach()) < float(out_pos["risk_gate"].detach()) * 0.5

    # Coherence-gated (R_bar > 0.55) Nyquist Smith-Predictor Causal PLL
    pll = F2NyquistSmithPLL6(n_pairs=4, horizon_lag=5, coherence_threshold=0.55)
    assert (
        list(pll.parameters()) == []
    )  # 0 nn.Parameters -> literal 0-ULP .eval() weight immutability!

    # Low coherence (0.40 <= 0.55): PLL MUST remain frozen at exact 0.0!
    for step in range(25):
        ph_in = torch.full((4,), 0.2 * step, dtype=torch.float32)
        obs = torch.full((4,), 0.2 * step + 1.5, dtype=torch.float32)
        pll.step_and_predict(ph_in, matured_obs_phase=obs, coherence_r=0.40)
    assert float(pll.delta_theta.abs().max()) == 0.0
    assert float(pll.delta_omega.abs().max()) == 0.0

    # High coherence (0.88 > 0.55): PLL locks onto shifted frequency & phase after maturity lag!
    pll.reset_state()
    w_frozen = 2.0 * math.pi / 20.0
    w_true = 2.0 * math.pi / 15.0
    true_hist: list[float] = []
    last_cos_align = 0.0
    for step in range(220):
        t_ph = (step * w_true) + 1.8
        true_hist.append(t_ph)
        f_ph = torch.full((4,), step * w_frozen, dtype=torch.float32)
        obs_m = torch.full((4,), true_hist[step - 5], dtype=torch.float32) if step >= 5 else None
        pred_ph, _ = pll.step_and_predict(f_ph, matured_obs_phase=obs_m, coherence_r=0.88)
        if step >= 180:
            last_cos_align += math.cos(float(pred_ph[0]) - t_ph) / 40.0
    assert last_cos_align > 0.85, f"Nyquist Smith-PLL failed to re-lock: {last_cos_align}"


# ---------------------------------------------------------------------------
# 9. Bundle `0-ULP` OFF (`-0.0`), Ambient Autocast, Extreme `D=256..10240`, `N=64..15300`
# ---------------------------------------------------------------------------


def test_bundle_0ulp_off_signed_zero_strict_fp32_and_ambient_autocast() -> None:
    x_neg0 = torch.tensor([[[[-0.0, 0.0, -1.5, 2.25]]]], dtype=torch.float32)
    bundle_off = F2Wave6UpgradeBundle(F2Wave6Config(d_model=4, enabled=False))
    h_off, epist_off, aux_off = bundle_off.encode(x_neg0)
    assert h_off is x_neg0
    assert bool(torch.signbit(h_off[0, 0, 0, 0])) is True
    assert bool(torch.signbit(h_off[0, 0, 0, 1])) is False
    assert float(epist_off.abs().max()) == 0.0
    assert aux_off == {}

    # Rejects low-precision dtypes strictly (#1934)
    bundle_on = F2Wave6UpgradeBundle(F2Wave6Config(d_model=16, enabled=True))
    with pytest.raises(StrictIEEE754Error):
        bundle_on.encode(torch.randn((1, 2, 4, 16), dtype=torch.float16))
    with pytest.raises(StrictIEEE754Error):
        bundle_on.encode(torch.randn((1, 2, 4, 16), dtype=torch.bfloat16))

    # Ambient bfloat16 autocast produces bit-identical 0-ULP FP32 output!
    torch.manual_seed(77)
    x = torch.randn((1, 4, 6, 16), dtype=torch.float32)
    with torch.amp.autocast(device_type="cpu", enabled=False):
        h_ref, e_ref, _ = bundle_on.encode(x)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        h_ac, e_ac, _ = bundle_on.encode(x)
    assert h_ac.dtype == torch.float32 and e_ac.dtype == torch.float32
    assert torch.equal(h_ref, h_ac) and torch.equal(e_ref, e_ac)


@pytest.mark.parametrize("d_model", [256, 1024, 5128, 8192, 10240])
def test_bundle_scales_cleanly_across_d_256_to_10240(d_model: int) -> None:
    torch.manual_seed(d_model)
    cfg = F2Wave6Config(d_model=d_model, enabled=True)
    bundle = F2Wave6UpgradeBundle(cfg)
    total_params = sum(p.numel() for p in bundle.parameters())
    # Bounded parameter count even at giant D = 10,240 (< 8M params = < 32 MiB FP32 weights!)
    assert total_params < 8_000_000, (
        f"Unexpectedly large param count at D={d_model}: {total_params}"
    )

    x = torch.randn((1, 4, 4, d_model), dtype=torch.float32)
    fm8 = torch.tensor([[17, 17, 53, 53]], dtype=torch.long)
    with torch.no_grad():
        h_out, epist, aux = bundle.encode(x, fm8_partition_ids=fm8)
    assert h_out.shape == (1, 4, 4, d_model)
    assert epist.shape == (1, 4, 4, 1)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(epist).all() and float(epist.detach().min()) > 0.0
    assert torch.isfinite(aux["kuramoto_R"]).all()


@pytest.mark.parametrize("n_assets", [64, 512, 15300])
def test_bundle_scales_cleanly_across_n_64_to_15300(n_assets: int) -> None:
    torch.manual_seed(n_assets)
    cfg = F2Wave6Config(d_model=64, enabled=True)
    bundle = F2Wave6UpgradeBundle(cfg)
    x = torch.randn((1, n_assets, 2, 64), dtype=torch.float32)
    codes = torch.tensor(FM8_LEGAL_CODES, dtype=torch.long)
    fm8 = codes[torch.arange(n_assets) % len(FM8_LEGAL_CODES)].unsqueeze(0)
    log_adv = torch.randn((1, n_assets, 2), dtype=torch.float32)

    with torch.no_grad():
        h_out, epist, aux = bundle.encode(x, fm8_partition_ids=fm8, log_adv=log_adv)
        s_raw = torch.randn((1, n_assets, 2, 2), dtype=torch.float32)
        rl = bundle.encode_rl_state(s_raw, h_out, aux)

    assert h_out.shape == (1, n_assets, 2, 64)
    assert epist.shape == (1, n_assets, 2, 1)
    assert rl["rl_state"].shape == (1, n_assets, 2, 8)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(epist).all()
    assert torch.isfinite(rl["rl_state"]).all()


def test_bundle_eval_pll_0ulp_weight_immutability_and_jepa_api() -> None:
    torch.manual_seed(303)
    cfg = F2Wave6Config(d_model=32, enabled=True, enable_nyquist_pll=True)
    bundle = F2Wave6UpgradeBundle(cfg).eval()
    snap_params = [p.detach().clone() for p in bundle.parameters()]

    x = torch.randn((1, 4, 6, 32), dtype=torch.float32)
    z_tgt = torch.randn((1, 4, 6, 32), dtype=torch.float32)
    with torch.no_grad():
        h_out, epist, aux = bundle.encode(x)
        epist_direct = bundle.get_epistemic_uncertainty(h_out)
        assert torch.equal(epist, bundle.get_epistemic_uncertainty(h_out, aux))
        assert epist_direct.shape == epist.shape and float(epist_direct.min()) > 0.0
        jepa_out = bundle.compute_jepa_loss(h_out, z_tgt, dt_horizon=5.0)
        assert torch.isfinite(jepa_out["total_loss"]).all()

        s_raw = torch.randn((1, 4, 6, 2), dtype=torch.float32)
        obs_ph = torch.randn((16,), dtype=torch.float32)
        for _ in range(12):
            rl = bundle.encode_rl_state(s_raw, h_out, aux, matured_obs_phase=obs_ph)
            assert torch.isfinite(rl["rl_state"]).all()

    # Literal 0-ULP .eval() weight immutability across ALL bundle parameters!
    for p_before, p_after in zip(snap_params, bundle.parameters(), strict=True):
        assert torch.equal(p_before, p_after.detach())


# ---------------------------------------------------------------------------
# 10. Permanent R2 Regression Tests (`#2040` Neon + `#2042` Carbon + `#2044`)
# ---------------------------------------------------------------------------


def _rk4_foh_scalar(
    lam: float, om: float, dt: float, u0: complex, u1: complex, n_steps: int = 20000
) -> complex:
    """20,000-step FP64 RK4 reference for dz/ds = (-lam + i*om)*z + u0 + (s/dt)*(u1 - u0)."""
    mu = complex(-lam, om)
    h = dt / float(n_steps)
    z = 0.0 + 0.0j
    for i in range(n_steps):
        s0 = i * h
        s_mid = (i + 0.5) * h
        s1 = (i + 1) * h
        f0 = u0 + (s0 / dt) * (u1 - u0)
        fm = u0 + (s_mid / dt) * (u1 - u0)
        f1 = u0 + (s1 / dt) * (u1 - u0)
        k1 = mu * z + f0
        k2 = mu * (z + 0.5 * h * k1) + fm
        k3 = mu * (z + 0.5 * h * k2) + fm
        k4 = mu * (z + h * k3) + f1
        z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return z


@pytest.mark.parametrize(
    ("lam_v", "om_v", "dt_v", "u0", "u1"),
    [
        (1.0, 0.5, 10.0, 0.0 + 0.0j, 1.0 + 0.0j),
        (0.8, 0.5, 10.0, 0.25 - 0.5j, -3.0 + 1.5j),
    ],
)
def test_r2_expfoh_exact_20000_step_rk4_parity(
    lam_v: float, om_v: float, dt_v: float, u0: complex, u1: complex
) -> None:
    """[W4F2-P0-1] Verify ExpFOH variation-of-constants matches 20,000-step RK4 (< 1e-6)."""
    scan = F2HoloPolarEFDDScan6(d_model=4, enable_causal_gabor=False)
    # Build 2-step sequence: step 0 uses ds=1e-9 (~0 initial state),
    # then step 1 integrates the exact linear ramp u0 -> u1 over dt_v!
    u_re = torch.tensor([[[u0.real], [u1.real]]], dtype=torch.float32)
    u_im = torch.tensor([[[u0.imag], [u1.imag]]], dtype=torch.float32)
    ds = torch.tensor([[[1e-9], [dt_v]]], dtype=torch.float32)
    lam = torch.tensor([lam_v], dtype=torch.float32)
    om = torch.tensor([om_v], dtype=torch.float32)

    h_re, h_im = scan._run_expfoh_efdd_stage(u_re, u_im, ds, lam, om, ou_scale=False)
    got = complex(float(h_re[0, 1, 0]), float(h_im[0, 1, 0]))
    ref = _rk4_foh_scalar(lam_v, om_v, dt_v, u0, u1, n_steps=20000)
    rel_err = abs(got - ref) / max(abs(ref), 1e-12)
    assert rel_err < 1e-6, f"ExpFOH vs 20k-step RK4 rel_err={rel_err:.3e} (got={got}, ref={ref})"


def test_r2_cody_waite_exact_mod_2pi_8192_25200_and_100k_revs() -> None:
    """[W4F2-P0-2] Verify 4-part 12-bit 2*pi split & 2-stage coarse/fine reduction (< 2e-6 rad)."""
    two_pi_sum = w6f2._TWO_PI_H1 + w6f2._TWO_PI_H2 + w6f2._TWO_PI_H3 + w6f2._TWO_PI_H4
    assert abs(two_pi_sum - 2.0 * math.pi) < 1e-15

    # Check T = 8,192, T = 25,200, and k = 100,000 revolutions via exact FP32 EFDD accumulation
    for n_steps, om_f in [
        (8192, 1.23456789),
        (25200, 2.0 * math.pi / 2.5),
        (100000, 2.0 * math.pi * 1.000123),
    ]:
        om32 = float(torch.tensor(om_f, dtype=torch.float32))
        exact_total = n_steps * om32
        exact_mod = math.atan2(math.sin(exact_total), math.cos(exact_total))
        # Build EFDD (ph, pl) representing exact_total as hi+lo in pure FP32
        ph = torch.tensor(exact_total, dtype=torch.float32)
        pl = torch.tensor(exact_total - float(ph), dtype=torch.float32)
        ang_red = float(w6f2._cody_waite_reduce_efdd_f32(ph, pl))
        wrap_err = abs(math.atan2(math.sin(ang_red - exact_mod), math.cos(ang_red - exact_mod)))
        assert wrap_err < 2e-6, f"Cody-Waite error {wrap_err:.3e} at N={n_steps}"


def test_r2_phi1_phi2_smooth_grad_at_a0_and_so4_cayley_gradcheck_at_s0() -> None:
    """[W4F2-P0-3] Verify smooth grad at a=0 in _complex_phi1_phi2_f32 & gradcheck at S=0."""
    # (a) _complex_phi1_phi2_f32 at a=0.0, b=0.0101 (previously exploded to +10,000.15!)
    a = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.0101, dtype=torch.float32, requires_grad=True)
    p1r, p1i, p2r, p2i = w6f2._complex_phi1_phi2_f32(a, b)
    (p1r + p2r).backward()
    assert a.grad is not None and b.grad is not None
    # Analytical d(Re(phi_1 + phi_2))/da at z = 0 + i*0.0101 is ~ (1/2 + 1/6) = 0.6667!
    assert abs(float(a.grad) - (2.0 / 3.0)) < 1e-3, f"Exploding/wrong grad ga={float(a.grad)}"
    assert torch.isfinite(b.grad).all()

    # Exact FP64 gradcheck across Taylor boundary (|z|=0.01, |z|=0.25, |z|=0.5)
    a64 = torch.tensor([0.0, -0.01, -0.2, -0.5], dtype=torch.float64, requires_grad=True)
    b64 = torch.tensor([0.0101, 0.01, 0.2, 0.4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x, y: sum(w6f2._complex_phi1_phi2_f32(x, y)),
        (a64, b64),
        eps=1e-6,
        atol=1e-4,
    )

    # (b) bounded_pfaffian_cayley_so4_f32 exact non-zero grad & FP64 gradcheck at S == 0.0!
    s0 = torch.zeros((4, 4), dtype=torch.float64, requires_grad=True)
    q0 = bounded_pfaffian_cayley_so4_f32(s0, tau_max=1.5)
    # Linear probe sensitive to skew part: sum(W * Q) with skew W has exact grad norm > 2.0 at S=0!
    w_probe = torch.tensor(
        [
            [0.0, 1.0, 0.5, 0.0],
            [-1.0, 0.0, 0.0, 0.5],
            [-0.5, 0.0, 0.0, 1.0],
            [0.0, -0.5, -1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    (q0 * w_probe).sum().backward()
    assert s0.grad is not None
    assert float(s0.grad.norm()) > 2.0, f"Dead zero gradient at S=0: {float(s0.grad.norm())}"

    s_gc = torch.zeros((4, 4), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s: bounded_pfaffian_cayley_so4_f32(s, tau_max=1.5),
        (s_gc,),
        eps=1e-6,
        atol=1e-5,
    )
    s_nz = (0.3 * w_probe).clone().detach().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s: bounded_pfaffian_cayley_so4_f32(s, tau_max=1.5),
        (s_nz,),
        eps=1e-6,
        atol=1e-5,
    )


def test_r2_canonical_2d_valid_mask_and_masked_nan_fwd_bwd_immunity() -> None:
    """[W4F2-P0-2 Carbon / W4F2-P1-1 Neon] 2D [B,N] mask & NaN-in-masked-slot fwd+bwd safety."""
    torch.manual_seed(404)
    cfg = F2Wave6Config(d_model=32, enabled=True)
    bundle = F2Wave6UpgradeBundle(cfg)

    x = torch.randn((2, 6, 4, 32), dtype=torch.float32)
    x[:, 4:, :, :] = float("nan")
    x.requires_grad_(True)
    log_adv = torch.randn((2, 6, 4), dtype=torch.float32)
    log_adv[:, 4:, :] = float("nan")
    vm_2d = torch.tensor([[True, True, True, True, False, False]] * 2, dtype=torch.bool)
    fm8 = torch.tensor([[17, 17, 53, 53, 17, 53]] * 2, dtype=torch.long)

    # Canonical 2D [B, N] valid_mask must work without RuntimeError AND block NaN bleed!
    h_out, epist, aux = bundle.encode(x, fm8_partition_ids=fm8, log_adv=log_adv, valid_mask=vm_2d)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(epist).all()
    assert torch.isfinite(aux["kuramoto_R"]).all()
    assert float(h_out.detach()[:, 4:].abs().max()) == 0.0
    assert float(epist.detach()[:, 4:].abs().max()) == 0.0

    (h_out[:, :4].pow(2).mean() + epist[:, :4].mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad[:, :4]).all()
    assert float(x.grad[:, 4:].abs().max()) == 0.0

    # Direct F2ConformalTorusJEPA6 masked-NaN forward + backward immunity
    jepa = F2ConformalTorusJEPA6(d_model=32)
    zc = torch.randn((2, 6, 4, 32), dtype=torch.float32)
    zt = torch.randn((2, 6, 4, 32), dtype=torch.float32)
    zc[:, 4:] = float("nan")
    zt[:, 4:] = float("nan")
    zc.requires_grad_(True)
    j_out = jepa(zc, zt, dt_horizon=1.0, valid_mask=vm_2d)
    assert torch.isfinite(j_out["total_loss"]).all()
    assert torch.isfinite(j_out["circular_sigreg_loss"]).all()
    j_out["total_loss"].backward()
    assert zc.grad is not None and torch.isfinite(zc.grad[:, :4]).all()
    assert float(zc.grad[:, 4:].abs().max()) == 0.0
    for p in jepa.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_r2_hsympmuon_strict_cwd_explicit_symplectic_routing_and_nan_grad_immunity() -> None:
    """[W4F2-P1-2 Neon / P1-1 & P2-2 Carbon] Strict CWD, explicit symp routing & NaN grad guard."""
    # (a) Strict CWD: zero gradient must cause EXACT 0.0 weight decay!
    w_symp = torch.nn.Parameter(torch.randn((8, 8), dtype=torch.float32))
    w_before = w_symp.detach().clone()
    opt_cwd = F2HSympMuon6(
        [
            {
                "params": [w_symp],
                "role": "symp_matrix",
                "lr": 0.1,
                "weight_decay": 1.0,
                "cautious_wd": True,
            }
        ]
    )
    w_symp.grad = torch.zeros_like(w_symp)
    opt_cwd.step()
    assert torch.equal(w_symp.detach(), w_before), "Cautious WD decayed weights on zero gradient!"

    # (b) Explicit _f2_is_symplectic routing: MLPs/JEPA out_proj MUST NOT route to symp_matrix!
    bundle = F2Wave6UpgradeBundle(F2Wave6Config(d_model=32, enabled=True))
    groups = bundle.build_optimizer_param_groups()
    symp_ids = {id(p) for g in groups if g["role"] == "symp_matrix" for p in g["params"]}
    assert id(bundle.jepa.out_proj.weight) not in symp_ids
    assert id(bundle.so4_kuramoto.sector_proj.weight) not in symp_ids
    assert id(bundle.so4_kuramoto.gen_down.weight) not in symp_ids
    assert id(bundle.so4_kuramoto.gen_up_diag.weight) not in symp_ids
    assert id(bundle.so4_kuramoto.gen_up_cross.weight) not in symp_ids

    # Tagging an explicit complex-paired parameter routes it cleanly to role='symp_matrix'
    w_tagged = mark_symplectic_param(torch.nn.Parameter(torch.randn((8, 8), dtype=torch.float32)))
    bundle.register_parameter("explicit_complex_proj", w_tagged)
    groups2 = bundle.build_optimizer_param_groups()
    symp_ids2 = {id(p) for g in groups2 if g["role"] == "symp_matrix" for p in g["params"]}
    assert id(w_tagged) in symp_ids2

    # (c) 0-sync non-finite (NaN / Inf) gradient immunity across ALL 3 roles!
    opt_all = F2HSympMuon6(groups2, lr=1e-2)
    snap = [p.detach().clone() for p in bundle.parameters()]
    for idx, p in enumerate(bundle.parameters()):
        g_bad = torch.randn_like(p)
        g_bad.reshape(-1)[0] = float("nan") if idx % 2 == 0 else float("inf")
        p.grad = g_bad
    opt_all.step()
    for p_old, p_now in zip(snap, bundle.parameters(), strict=True):
        assert torch.equal(p_old, p_now.detach()), "Non-finite grad mutated weights!"


def test_r2_pll_circular_mean_wrap_and_per_fm8_0ulp_rl_isolation() -> None:
    """[W4F2-P1-3 Neon / P2-1 Carbon] Circular mean at ±pi & 0-ULP per-FM-8 RL PLL isolation."""
    # (a) Circular mean of [+pi - 0.02, -pi + 0.02] MUST store ~±pi (NEVER 0.0!)
    pll = F2NyquistSmithPLL6(n_pairs=4, horizon_lag=5, coherence_threshold=0.55)
    ph_wrap = torch.tensor(
        [[math.pi - 0.02] * 4, [-math.pi + 0.02] * 4],
        dtype=torch.float32,
    )
    pll.step_and_predict(ph_wrap, coherence_r=0.0)
    stored = pll.pred_ring[0, 0]
    assert float(stored.abs().min()) > 3.10, f"Circular wrap inverted ±pi to {stored}"

    # (b) Per-FM-8 0-ULP isolation inside bundle.encode_rl_state(enable_nyquist_pll=True)
    torch.manual_seed(606)
    cfg = F2Wave6Config(d_model=16, enabled=True, enable_nyquist_pll=True, pll_horizon_lag=3)
    b_ref = F2Wave6UpgradeBundle(cfg).eval()
    b_mut = F2Wave6UpgradeBundle(cfg).eval()
    b_mut.load_state_dict(b_ref.state_dict())

    fm8 = torch.tensor([[17, 17, 17, 17, 53, 53, 53, 53]], dtype=torch.long)
    x_base = torch.randn((1, 8, 2, 16), dtype=torch.float32)
    s_raw = torch.randn((1, 8, 2, 2), dtype=torch.float32)
    obs_base = torch.randn((1, 8, 2, 8), dtype=torch.float32)

    x_mut = x_base.clone()
    x_mut[:, 4:, :, :] += 1e4
    obs_mut = obs_base.clone()
    obs_mut[:, 4:, :, :] += 2.0

    with torch.no_grad():
        for _ in range(8):
            h_r, _, aux_r = b_ref.encode(x_base, fm8_partition_ids=fm8)
            h_m, _, aux_m = b_mut.encode(x_mut, fm8_partition_ids=fm8)
            # Force high coherence so PLL actively updates matured steps!
            aux_r["kuramoto_R"] = torch.full_like(aux_r["kuramoto_R"], 0.90)
            aux_m["kuramoto_R"] = torch.full_like(aux_m["kuramoto_R"], 0.90)
            rl_r = b_ref.encode_rl_state(s_raw, h_r, aux_r, matured_obs_phase=obs_base)
            rl_m = b_mut.encode_rl_state(s_raw, h_m, aux_m, matured_obs_phase=obs_mut)

    bleed_state = float((rl_r["rl_state"][:, :4] - rl_m["rl_state"][:, :4]).abs().max())
    bleed_gate = float((rl_r["risk_gate"][:, :4] - rl_m["risk_gate"][:, :4]).abs().max())
    assert bleed_state == 0.0, f"Cross-FM-8 bleed in PLL rl_state: {bleed_state}"
    assert bleed_gate == 0.0, f"Cross-FM-8 bleed in PLL risk_gate: {bleed_gate}"


def test_r2_von_mises_entropy_exact_and_nonzero_grad_at_kappa_1e6() -> None:
    """[W4F2-P2-1 Neon] Cancellation-free von Mises entropy & non-zero grad at kappa = 1e6."""
    k_val = 1e6
    k = torch.tensor(k_val, dtype=torch.float32, requires_grad=True)
    ent, cstd = von_mises_entropy_f32(k)
    ent.backward()
    assert k.grad is not None

    # Exact asymptotic entropy: 0.5 * log(2*pi*e / k) + 1/(4*k)
    exact_ent = 0.5 * math.log(2.0 * math.pi * math.e / k_val) + 0.25 / k_val
    exact_cstd = math.sqrt(0.5 / k_val + 0.125 / (k_val * k_val))
    exact_dent_dk = -0.5 / k_val

    assert abs(float(ent.detach()) - exact_ent) < 1e-5
    assert abs(float(cstd.detach()) - exact_cstd) / exact_cstd < 1e-4
    assert abs(float(k.grad) - exact_dent_dk) / abs(exact_dent_dk) < 1e-2

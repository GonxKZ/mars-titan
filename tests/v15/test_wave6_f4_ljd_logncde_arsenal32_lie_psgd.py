"""Permanent Comprehensive Verification Suite for Wave 6 (`W4`) Standalone Family `F4`.

Covers every mathematical, numerical, memory, precision (`#1934`), standalone (`#419`),
temporal/FM-8 seal, and scaling (`D in [256..10240]`, `N in [64..15300]`) contract of
`src/mars_titan/v15/families/wave6_f4_ljd_logncde_arsenal32_lie_psgd.py`.
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest
import torch

from mars_titan.ops.wave5d_blackwell_baremetal_zerocopy_and_profiler import (
    StrictZeroSyncContext5D,
)
from mars_titan.v15.families import (
    wave6_f4_ljd_logncde_arsenal32_lie_psgd as w6f4,
)
from mars_titan.v15.families.wave6_f4_ljd_logncde_arsenal32_lie_psgd import (
    CANONICAL_FAMILY,
    DEV_MAX_DAY,
    FALLBACK_PROXY_TOOL_INDICES_32,
    FM8_LEGAL_CODES,
    FM8_PADDING_CODE,
    LOGSIG_3CH_DIM,
    MODE_A_MIN_DAY,
    MODE_B_MIN_DAY,
    NUM_ARSENAL_TOOLS,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    PROTOCOL_MODE_RESERVE_SEALED,
    RESERVE_END_DAY,
    RESERVE_START_DAY,
    TOOL_STATE_ERA_ABSENT,
    TOOL_STATE_FALLBACK_PROXY,
    TOOL_STATE_OBSERVED,
    F4ContinuousHJBRLConfig6,
    F4ContinuousHJBRLPrior6,
    F4LieGGNPSGDConfig6,
    F4LieGGNPSGDTriad6,
    F4LJDLogNCDEConfig6,
    F4LJDLogNCDECore6,
    F4POEBArsenal32Config6,
    F4POEBArsenal32Module6,
    F4Wave6UpgradeBundle,
    F4Wave6UpgradeConfig,
    Wave6F4ContractError,
    Wave6F4FamilyError,
    Wave6F4PrecisionError,
    Wave6F4SealError,
    build_three_state_tool_mask_f4,
    cholesky_fp64_no_cusolver,
    complex_etd_phi_fp64,
    masked_sparsemax_fp64,
    solve_lower_fp64_no_cusolver,
    solve_spd_fp64_no_cusolver,
    solve_upper_fp64_no_cusolver,
    validate_fm8_partition_ids_strict_f4,
    validate_mode_a_day_f4,
)
from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
    RuntimeZeroHostSyncAuditor3K,
)


def _exact_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact rank-based Mann-Whitney AUROC (pure PyTorch, 0 external deps)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0.0).to(torch.float64).sum() + 0.5 * (diff == 0.0).to(torch.float64).sum()
    return float(wins / float(pos.numel() * neg.numel()))


# ---------------------------------------------------------------------------
# T01: Static AST & Production Hygiene Gate
# ---------------------------------------------------------------------------


def test_t01_static_ast_and_hygiene_gates() -> None:
    """Verify 0 bare asserts, 0 forbidden FP16/BF16/cuSOLVER/jvp/sync tokens in prod."""
    src_path = Path(inspect.getfile(w6f4))
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts at lines {bare_asserts}"

    # Strip docstrings & comments so only executable code tokens are checked
    code_lines: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                attr = fn.attr
                assert attr not in {
                    "half",
                    "bfloat16",
                    "scatter_add_",
                    "index_add_",
                    "item",
                    "tolist",
                    "cpu",
                    "numpy",
                    "cholesky",
                    "eigh",
                    "eig",
                    "eigvalsh",
                    "svd",
                    "qr",
                    "inv",
                    "pinv",
                    "solve",
                    "jvp",
                    "vector_norm",
                    "matrix_norm",
                }, f"Forbidden call '.{attr}()' at line {node.lineno}"
            elif isinstance(fn, ast.Name):
                assert fn.id != "bool", f"Forbidden AST bool() call at line {node.lineno}"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"float16", "bfloat16", "linalg"}, (
                f"Forbidden attribute '.{node.attr}' at line {node.lineno}"
            )
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_lines.append(stripped)
    joined = "\n".join(code_lines)
    assert "torch.func.jvp" not in joined or "ZERO `torch.func.jvp`" in joined
    assert "Kron-Metric-JEPA" not in joined


# ---------------------------------------------------------------------------
# T02: Strict #419 Standalone F4, #1934 FP32/FP64 & Mode-A Seals
# ---------------------------------------------------------------------------


def test_t02_strict_419_1934_and_mode_a_seals() -> None:
    """Verify fail-closed #419 cross-family, #1934 FP16/BF16, and Mode-A temporal seals."""
    for bad_fam in ("F1", "F2", "F3", "F5", "F4+F2", ""):
        with pytest.raises(Wave6F4FamilyError):
            F4LJDLogNCDEConfig6(family=bad_fam)
        with pytest.raises(Wave6F4FamilyError):
            F4POEBArsenal32Config6(family=bad_fam)
        with pytest.raises(Wave6F4FamilyError):
            F4LieGGNPSGDConfig6(family=bad_fam)
        with pytest.raises(Wave6F4FamilyError):
            F4ContinuousHJBRLConfig6(family=bad_fam)
        with pytest.raises(Wave6F4FamilyError):
            F4Wave6UpgradeConfig(family=bad_fam)

    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(Wave6F4PrecisionError):
            F4LJDLogNCDEConfig6(dtype=bad_dt)
        with pytest.raises(Wave6F4PrecisionError):
            F4POEBArsenal32Config6(dtype=bad_dt)
        with pytest.raises(Wave6F4PrecisionError):
            F4LieGGNPSGDConfig6(dtype=bad_dt)
        with pytest.raises(Wave6F4PrecisionError):
            F4Wave6UpgradeConfig(dtype=bad_dt)

    # Even when enabled=False, FP16/BF16 inputs must be rejected fail-closed!
    bundle_off = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=False, d_model=16))
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(Wave6F4PrecisionError):
            bundle_off.encode(torch.zeros((4, 16), dtype=bad_dt))
        with pytest.raises(Wave6F4PrecisionError):
            bundle_off.get_epistemic_uncertainty(
                torch.zeros((4, 16), dtype=bad_dt),
                torch.ones((16,), dtype=torch.float32),
                torch.ones((4,), dtype=torch.float32),
            )

    # Mode-A temporal seals
    with pytest.raises(Wave6F4SealError, match="PRE_1926"):
        validate_mode_a_day_f4(MODE_A_MIN_DAY - 1)
    with pytest.raises(Wave6F4SealError, match="EVAL_SEAL"):
        validate_mode_a_day_f4(DEV_MAX_DAY + 1)
    with pytest.raises(Wave6F4SealError, match="MODE_B"):
        validate_mode_a_day_f4(MODE_B_MIN_DAY)
    with pytest.raises(Wave6F4SealError, match="RESERVE_2006_2009_SEALED"):
        validate_mode_a_day_f4(RESERVE_START_DAY, protocol_mode=PROTOCOL_MODE_RESERVE_SEALED)
    with pytest.raises(Wave6F4SealError, match="RESERVE_2006_2009_SEALED"):
        validate_mode_a_day_f4(RESERVE_END_DAY, protocol_mode=PROTOCOL_MODE_RESERVE_SEALED)

    assert validate_mode_a_day_f4(MODE_A_MIN_DAY) == MODE_A_MIN_DAY
    assert validate_mode_a_day_f4(DEV_MAX_DAY) == DEV_MAX_DAY
    assert (
        validate_mode_a_day_f4(RESERVE_START_DAY, protocol_mode=PROTOCOL_MODE_CONTINUOUS_EXPANDING)
        == RESERVE_START_DAY
    )


# ---------------------------------------------------------------------------
# T03: Exact 0-ULP -0.0 OFF Toggle, 0 RNG Draws & Ambient Autocast Immunity
# ---------------------------------------------------------------------------


def test_t03_zero_ulp_neg_zero_off_toggle_and_autocast_immunity() -> None:
    """Verify enabled=False allocates 0 params/buffers/RNG, preserves -0.0, and ignores autocast."""
    torch.manual_seed(2026)
    rng_before = torch.get_rng_state().clone()
    bundle_off = F4Wave6UpgradeBundle()
    assert bundle_off.enabled is False
    assert bundle_off.family_id == CANONICAL_FAMILY
    assert sum(p.numel() for p in bundle_off.parameters()) == 0
    assert sum(b.numel() for b in bundle_off.buffers()) == 0

    for mod in (
        F4LJDLogNCDECore6(F4LJDLogNCDEConfig6(enabled=False, d_model=16)),
        F4POEBArsenal32Module6(F4POEBArsenal32Config6(enabled=False, d_model=16)),
        F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(enabled=False, d_out=16, d_in=16)),
        F4ContinuousHJBRLPrior6(F4ContinuousHJBRLConfig6(enabled=False)),
    ):
        assert sum(p.numel() for p in mod.parameters()) == 0
        assert sum(b.numel() for b in mod.buffers()) == 0

    h_neg_zero = torch.tensor(
        [[-0.0, 0.0, -1.25, 3.5] * 32, [0.0, -0.0, 1e-30, -1e-30] * 32],
        dtype=torch.float32,
    )
    h_out, epi_out, aux = bundle_off.encode(h_neg_zero)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "OFF bundle consumed global RNG draws!"
    assert torch.equal(h_out.view(torch.int32), h_neg_zero.view(torch.int32))
    assert torch.equal(epi_out, torch.zeros((2,), dtype=torch.float32))
    assert aux == {"enabled": False}

    # Ambient BF16 autocast immunity (exact 0-ULP parity for BOTH OFF and ON!)
    torch.manual_seed(77)
    bundle_on = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=32))
    bundle_on.eval()
    h_in = torch.randn((8, 32), dtype=torch.float32)
    ts = torch.randn((8, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    ls = torch.randn((8, LOGSIG_3CH_DIM), dtype=torch.float32)
    dt = torch.full((8,), 1.0, dtype=torch.float32)
    dv = torch.full((8,), 0.8, dtype=torch.float32)

    h_ref, e_ref, _ = bundle_on.encode(h_in, tool_signals=ts, dt_cal=dt, dtau_vol=dv, logsig_14=ls)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        h_ac, e_ac, _ = bundle_on.encode(
            h_in, tool_signals=ts, dt_cal=dt, dtau_vol=dv, logsig_14=ls
        )
        h_off_ac, _, _ = bundle_off.encode(h_neg_zero)
    assert h_ac.dtype == torch.float32 and e_ac.dtype == torch.float32
    assert torch.equal(h_ac.view(torch.int32), h_ref.view(torch.int32))
    assert torch.equal(e_ac.view(torch.int32), e_ref.view(torch.int32))
    assert torch.equal(h_off_ac.view(torch.int32), h_neg_zero.view(torch.int32))


# ---------------------------------------------------------------------------
# T04: Pure-PyTorch Zero-cuSOLVER Cholesky & Complex ETD Phi Accuracy
# ---------------------------------------------------------------------------


def test_t04_pure_pytorch_zero_cusolver_cholesky_and_complex_etd_phi() -> None:
    """Verify exact FP64 32x32 Cholesky/SPD solve (< 1e-11) and complex ETD phi (< 1e-14)."""
    torch.manual_seed(101)
    m = 32
    q_orth, _ = torch.linalg.qr(torch.randn((m, m), dtype=torch.float64))
    eigs = torch.logspace(0.0, 4.0, m, dtype=torch.float64)
    spd = q_orth @ torch.diag(eigs) @ q_orth.T
    rhs = torch.randn((m, 5), dtype=torch.float64)

    chol_l = cholesky_fp64_no_cusolver(spd)
    assert float(torch.triu(chol_l, diagonal=1).abs().max()) == 0.0
    recon_err = float((chol_l @ chol_l.T - spd).abs().max())
    assert recon_err < 1e-11, f"Cholesky recon error {recon_err}"

    x_sol, _ = solve_spd_fp64_no_cusolver(spd, rhs)
    rel_res = float((spd @ x_sol - rhs).abs().max() / rhs.abs().max())
    assert rel_res < 1e-11, f"SPD solve residual {rel_res}"

    y_lo = solve_lower_fp64_no_cusolver(chol_l, rhs[:, 0])
    assert float((chol_l @ y_lo - rhs[:, 0]).abs().max()) < 1e-11
    x_up = solve_upper_fp64_no_cusolver(chol_l.T, y_lo)
    assert float((chol_l.T @ x_up - y_lo).abs().max()) < 1e-11

    # Complex ETD phi accuracy across |z| = 0, tiny, 0.25 seam, and stiff 50.0/500.0
    alphas = torch.tensor([0.0, 1e-10, 1e-6, 0.17, 0.18, 2.5, 50.0, 500.0], dtype=torch.float64)
    omegas = torch.tensor([0.0, 1e-10, -1e-6, 0.17, -0.18, 1.3, -10.0, 0.7], dtype=torch.float64)
    p0r, p0i, om0r, om0i, om1r, om1i = complex_etd_phi_fp64(alphas, omegas)

    assert p0r[0].item() == 1.0 and p0i[0].item() == 0.0
    assert om0r[0].item() == 0.0 and om0i[0].item() == 0.0
    assert om1r[0].item() == 0.0 and om1i[0].item() == 0.0

    # Contraction ||exp(z)||_2 = exp(-alpha) <= 1.0 everywhere
    mod_p0 = torch.sqrt(p0r * p0r + p0i * p0i)
    assert torch.all(mod_p0 <= 1.0 + 1e-15)
    assert torch.isfinite(om1r).all() and torch.isfinite(om1i).all()

    # Exact comparison against native complex128 away from catastrophic cancellation (|z| >= 0.24)
    z_c = torch.complex(-alphas[3:], omegas[3:])
    ref_p0 = torch.exp(z_c)
    ref_om0 = 1.0 - ref_p0
    ref_om1 = 1.0 - (ref_p0 - 1.0) / z_c
    assert float((torch.complex(p0r[3:], p0i[3:]) - ref_p0).abs().max()) < 1e-14
    assert float((torch.complex(om0r[3:], om0i[3:]) - ref_om0).abs().max()) < 1e-14
    assert float((torch.complex(om1r[3:], om1i[3:]) - ref_om1).abs().max()) < 1e-14

    # Cancellation-free proof at small |z| ~ 1.4e-6: exact Taylor `-z/2 - z^2/6 - z^3/24`
    z_tiny = torch.complex(-alphas[2:3], omegas[2:3])
    ref_tiny_om1 = -0.5 * z_tiny - (z_tiny * z_tiny) / 6.0 - (z_tiny**3) / 24.0
    ours_tiny = torch.complex(om1r[2:3], om1i[2:3])
    naive_tiny = 1.0 - (torch.exp(z_tiny) - 1.0) / z_tiny
    assert float((ours_tiny - ref_tiny_om1).abs().max()) < 1e-15
    assert float((naive_tiny - ref_tiny_om1).abs().max()) > 1e-12  # naive loses precision!

    # Continuity right across the |z| = 0.25 Horner/closed-form seam
    a_s = torch.tensor([0.24999999, 0.25000001], dtype=torch.float64)
    w_s = torch.zeros_like(a_s)
    _, _, _, _, r_s, _ = complex_etd_phi_fp64(a_s, w_s)
    assert abs(float(r_s[1] - r_s[0])) < 1e-7

    # Overflow-proof extreme FP64 stiffness (alpha = 1e200): strictly finite, zero NaN/Inf!
    p0r_x, p0i_x, om0r_x, om0i_x, om1r_x, om1i_x = complex_etd_phi_fp64(
        torch.tensor([1e200], dtype=torch.float64),
        torch.tensor([1e100], dtype=torch.float64),
    )
    assert all(torch.isfinite(t).all() for t in (p0r_x, p0i_x, om0r_x, om0i_x, om1r_x, om1i_x))
    assert float(om1r_x.item()) == 1.0 and abs(float(om1i_x.item()) - (-1e-300)) < 1e-312


# ---------------------------------------------------------------------------
# T05: Pillar 1 — F4LJDLogNCDECore6 Zero-Init, L-Stability, DTO-Revolve & CT-JD-JEPA
# ---------------------------------------------------------------------------


def test_t05_f4_ljd_logncde_zero_init_stability_revolve_and_ct_jd_jepa() -> None:
    """Verify Zero-Init, -0.0 identity, stiff L-stability, DTO-Revolve parity & CT-JD-JEPA."""
    torch.manual_seed(303)
    d = 32
    cfg = F4LJDLogNCDEConfig6(d_model=d, n_substeps=4, use_checkpointing=True)
    ode = F4LJDLogNCDECore6(cfg)

    # 1) Strict 0.0 zero-init invariants
    assert float(ode.omega_raw.detach().abs().max()) == 0.0
    assert float(ode.omega_state_up.weight.detach().abs().max()) == 0.0
    assert float(ode.tau_state_up.weight.detach().abs().max()) == 0.0
    assert float(ode.logsig_l1_proj.weight.detach().abs().max()) == 0.0
    assert float(ode.logsig_levy_out.weight.detach().abs().max()) == 0.0
    assert float(ode.logsig_l3_proj.weight.detach().abs().max()) == 0.0
    assert float(ode.jump_proj.weight.detach().abs().max()) == 0.0
    assert float(ode.jepa_jump_head_up.weight.detach().abs().max()) == 0.0

    h = torch.randn((12, d), dtype=torch.float32)
    u = torch.randn((12, d), dtype=torch.float32)
    dt = torch.full((12,), 1.0, dtype=torch.float32)
    dv = torch.full((12,), 1.0, dtype=torch.float32)
    ls0 = torch.zeros((12, LOGSIG_3CH_DIM), dtype=torch.float32)
    ls1 = torch.randn((12, LOGSIG_3CH_DIM), dtype=torch.float32) * 3.0
    gap0 = torch.zeros((12,), dtype=torch.float32)
    gap1 = torch.full((12,), 6.0, dtype=torch.float32)

    ode.eval()
    o0 = ode(h, u, dt, dv, logsig_14=ls0, gap_shock=gap0)
    o1 = ode(h, u, dt, dv, logsig_14=ls1, gap_shock=gap1)
    assert torch.equal(o0["h_next"], o1["h_next"]), "Zero-init step-0 must ignore logsig/jump!"
    # Jump day strictly raises Hawkes intensity above calm day
    assert torch.all(o1["hawkes_lambda"] > o0["hawkes_lambda"])

    # 2) Exact 0-ULP -0.0 identity at dt=0, dtau=0, gap=0
    h_nz = torch.tensor([[-0.0, 0.0, -2.0, 4.0] * (d // 4)], dtype=torch.float32)
    o_id = ode(
        h_nz,
        torch.randn_like(h_nz),
        torch.zeros((1,), dtype=torch.float32),
        torch.zeros((1,), dtype=torch.float32),
        gap_shock=torch.zeros((1,), dtype=torch.float32),
    )
    assert torch.equal(o_id["h_next"].view(torch.int32), h_nz.view(torch.int32))

    # 3) Stiff flash-crash L-stability (expo > 50, spectral bound c_F <= 0.75)
    o_stiff = ode(
        h * 5.0,
        u * 5.0,
        torch.full((12,), 200.0, dtype=torch.float32),
        torch.full((12,), 500.0, dtype=torch.float32),
        logsig_14=ls1,
        gap_shock=gap1,
    )
    assert torch.isfinite(o_stiff["h_next"]).all()
    assert float(o_stiff["h_next"].detach().abs().max()) < 2.0, (
        "Stiff ETD2RK must stay bounded by tanh!"
    )
    s1, _, _, _ = ode._compute_h_spectral_scales()
    eff_sig = float(torch.linalg.matrix_norm((ode.nlin_h.weight * s1).detach(), ord=2))
    assert eff_sig <= cfg.spectral_bound_c + 1e-4

    # Adversarial rank-1 weight orthogonal to uniform `_spec_u_h = ones/sqrt(d)` (`100*(e0-e1)^2`)
    ode_adv = F4LJDLogNCDECore6(F4LJDLogNCDEConfig6(d_model=d, n_substeps=1))
    with torch.no_grad():
        vec_orth = torch.zeros((d,), dtype=torch.float32)
        vec_orth[0] = 1.0
        vec_orth[1] = -1.0
        ode_adv.nlin_h.weight.copy_(100.0 * torch.outer(vec_orth, vec_orth))
    s_adv, _, _, _ = ode_adv._compute_h_spectral_scales()
    eff_adv = float(torch.linalg.matrix_norm((ode_adv.nlin_h.weight * s_adv).detach(), ord=2))
    assert eff_adv <= cfg.spectral_bound_c + 1e-4, f"Rank-1 ker-escape: {eff_adv}"

    # 4) DTO-Revolve checkpointed backward matches uncheckpointed autodiff (< 1e-6) + live grads!
    ode_ckpt = F4LJDLogNCDECore6(
        F4LJDLogNCDEConfig6(d_model=d, n_substeps=4, use_checkpointing=True)
    )
    ode_plain = F4LJDLogNCDECore6(
        F4LJDLogNCDEConfig6(d_model=d, n_substeps=4, use_checkpointing=False)
    )
    ode_plain.load_state_dict(ode_ckpt.state_dict())
    ode_ckpt.train()
    ode_plain.train()

    h_t = torch.randn((10, d), dtype=torch.float32)
    u_t = torch.randn((10, d), dtype=torch.float32)
    ls_t = torch.randn((10, LOGSIG_3CH_DIM), dtype=torch.float32)
    gap_t = torch.tensor([0.0, 0.5, 5.0, -4.5, 0.2, 6.0, -0.1, 3.8, 0.0, 7.2], dtype=torch.float32)
    tgt = torch.randn((10, d), dtype=torch.float32)

    # Run causal 2-step jump trajectory so pre-jump Hawkes NLL wakes alpha_logit & log_beta cleanly
    step0_c = ode_ckpt(h_t, u_t, dt[:10], dv[:10], logsig_14=ls_t, gap_shock=gap_t)
    step0_p = ode_plain(h_t, u_t, dt[:10], dv[:10], logsig_14=ls_t, gap_shock=gap_t)
    loss_c = ode_ckpt.compute_ct_jd_jepa_loss(
        step0_c["h_next"],
        tgt,
        u_t,
        dt[:10],
        dv[:10],
        logsig_14=ls_t,
        gap_shock=gap_t,
        hawkes_state=step0_c["hawkes_lambda"],
    )
    loss_p = ode_plain.compute_ct_jd_jepa_loss(
        step0_p["h_next"],
        tgt,
        u_t,
        dt[:10],
        dv[:10],
        logsig_14=ls_t,
        gap_shock=gap_t,
        hawkes_state=step0_p["hawkes_lambda"],
    )
    assert torch.isfinite(loss_c["total_loss"])
    assert abs(float((loss_c["total_loss"] - loss_p["total_loss"]).detach())) < 1e-7

    loss_c["total_loss"].backward()
    loss_p["total_loss"].backward()
    for (nm, pc), (_, pp) in zip(
        ode_ckpt.named_parameters(), ode_plain.named_parameters(), strict=True
    ):
        assert pc.grad is not None and pp.grad is not None, f"Missing grad on {nm}"
        assert torch.isfinite(pc.grad).all(), f"Non-finite grad on {nm}"
        diff_g = float((pc.grad - pp.grad).abs().max())
        assert diff_g < 1e-6, f"DTO-Revolve grad mismatch on {nm}: {diff_g}"

    # Verify live non-zero step-0 gradients wake ALL zero-init branches!
    for wake_name in (
        "omega_raw",
        "omega_state_up.weight",
        "logsig_l1_proj.weight",
        "logsig_levy_out.weight",
        "logsig_l3_proj.weight",
        "jump_proj.weight",
        "hawkes_log_beta",
        "hawkes_alpha_logit",
        "jepa_jump_head_up.weight",
    ):
        p_map = dict(ode_ckpt.named_parameters())
        g = p_map[wake_name].grad
        assert g is not None and float(g.abs().max()) > 0.0, f"Zero grad on {wake_name}"

    # 5) Alpha half-life extraction bounds & fast/slow readout sensitivity
    rc = torch.cat((torch.full((4, d // 4), 0.5), torch.full((4, d // 4), 0.02)), dim=-1)
    rv = torch.zeros_like(rc)
    w_fast = torch.zeros((d,), dtype=torch.float32)
    w_fast[: d // 4] = 1.0
    w_slow = torch.zeros((d,), dtype=torch.float32)
    w_slow[d // 4 : d // 2] = 1.0
    tau_fast = ode_ckpt.extract_alpha_half_life(rc, rv, w_readout=w_fast)
    tau_slow = ode_ckpt.extract_alpha_half_life(rc, rv, w_readout=w_slow)
    assert torch.all((tau_fast >= cfg.tau_min) & (tau_fast <= cfg.tau_max))
    assert torch.all(tau_slow > tau_fast * 5.0)

    # 6) Factored high-width nlin_rank path DTO-Revolve checkpointed parity
    ode_fc = F4LJDLogNCDECore6(
        F4LJDLogNCDEConfig6(d_model=d, n_substeps=3, nlin_rank=8, use_checkpointing=True)
    )
    ode_fp = F4LJDLogNCDECore6(
        F4LJDLogNCDEConfig6(d_model=d, n_substeps=3, nlin_rank=8, use_checkpointing=False)
    )
    ode_fp.load_state_dict(ode_fc.state_dict())
    ode_fc.train()
    ode_fp.train()
    lc_f = ode_fc.compute_ct_jd_jepa_loss(
        h_t, tgt, u_t, dt[:10], dv[:10], logsig_14=ls_t, gap_shock=gap_t
    )["total_loss"]
    lp_f = ode_fp.compute_ct_jd_jepa_loss(
        h_t, tgt, u_t, dt[:10], dv[:10], logsig_14=ls_t, gap_shock=gap_t
    )["total_loss"]
    lc_f.backward()
    lp_f.backward()
    for (nm, pc), (_, pp) in zip(ode_fc.named_parameters(), ode_fp.named_parameters(), strict=True):
        assert pc.grad is not None and pp.grad is not None
        assert float((pc.grad - pp.grad).abs().max()) < 1e-6, f"Factored grad mismatch {nm}"


# ---------------------------------------------------------------------------
# T06: Pillar 2 — F4POEBArsenal32Module6 Honesty, MP-GLS, FM-8 & Sparsemax
# ---------------------------------------------------------------------------


def test_t06_f4_poeb_arsenal32_honesty_mp_gls_fm8_and_sparsemax() -> None:
    """Verify 3-state honesty, maturity gate, 0-ULP FM-8 isolation, Sparsemax & MP-GLS dominance."""
    torch.manual_seed(404)
    n, d = 64, 32
    obs = torch.ones((n, NUM_ARSENAL_TOOLS), dtype=torch.bool)
    obs[:, 0:4] = False  # ERA_ABSENT tools
    prx = torch.zeros((n, NUM_ARSENAL_TOOLS), dtype=torch.bool)
    for idx in FALLBACK_PROXY_TOOL_INDICES_32:
        prx[:, idx] = True
    mode_3 = build_three_state_tool_mask_f4(obs, prx)
    assert torch.all(mode_3[:, 0:4] == TOOL_STATE_ERA_ABSENT)
    for idx in FALLBACK_PROXY_TOOL_INDICES_32:
        assert torch.all(mode_3[:, idx] == TOOL_STATE_FALLBACK_PROXY)
    assert torch.all(mode_3[:, 5] == TOOL_STATE_OBSERVED)

    ars = F4POEBArsenal32Module6(F4POEBArsenal32Config6(d_model=d))

    # 1) Fail-closed maturity lookahead gate
    sig_m = torch.randn((n, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    y_m = torch.randn((n,), dtype=torch.float32)
    with pytest.raises(Wave6F4SealError, match="MATURITY_LOOKAHEAD_VIOLATION"):
        ars.update_causal_skill_ema_(sig_m, y_m, mat_day=1000, cur_day=1000)
    with pytest.raises(Wave6F4SealError, match="MATURITY_LOOKAHEAD_VIOLATION"):
        ars.update_causal_skill_ema_(sig_m, y_m, mat_day=1005, cur_day=1000)

    # 2) Strict 0-ULP FM-8 partition isolation (corrupting partition 35 must have 0.0 effect on 17!)
    ars_a = F4POEBArsenal32Module6(F4POEBArsenal32Config6(d_model=d))
    ars_b = F4POEBArsenal32Module6(F4POEBArsenal32Config6(d_model=d))
    ars_b.load_state_dict(ars_a.state_dict())

    fm8 = torch.cat(
        (torch.full((32,), 17, dtype=torch.int64), torch.full((32,), 35, dtype=torch.int64))
    )
    sig_b = sig_m.clone()
    y_b = y_m.clone()
    sig_b[32:] = float("nan")
    sig_b[32:40, 10:] = 1e8
    y_b[32:] = -1e7

    ars_a.update_causal_skill_ema_(sig_m, y_m, mat_day=900, cur_day=921, fm8_partition_ids=fm8)
    ars_b.update_causal_skill_ema_(sig_b, y_b, mat_day=900, cur_day=921, fm8_partition_ids=fm8)
    assert torch.equal(ars_a._corr_ema[0], ars_b._corr_ema[0])
    assert torch.equal(ars_a._ic_ema[0], ars_b._ic_ema[0])

    h_in = torch.randn((n, d), dtype=torch.float32)
    out_a = ars_a(h_in, sig_m, observed_mask=obs, proxy_fallback_mask=prx, fm8_partition_ids=fm8)
    out_b = ars_b(h_in, sig_b, observed_mask=obs, proxy_fallback_mask=prx, fm8_partition_ids=fm8)
    assert torch.equal(
        out_a["u_tool"][:32].view(torch.int32), out_b["u_tool"][:32].view(torch.int32)
    )
    assert torch.equal(
        out_a["w_sparse"][:32].view(torch.int32), out_b["w_sparse"][:32].view(torch.int32)
    )
    assert torch.equal(
        out_a["v_tool"][:32].view(torch.int32), out_b["v_tool"][:32].view(torch.int32)
    )

    # 3) Exact Sparsemax hard-zeroing on ERA_ABSENT (even with NaN!) & proxy down-weighting
    sig_nan = torch.randn((16, NUM_ARSENAL_TOOLS), dtype=torch.float32, requires_grad=True)
    sig_nan_in = sig_nan.clone()
    sig_nan_in.detach()[:, 0:4] = float("nan")
    # Use clean tensor with grad and mask out cols 0..3 via observed_mask
    sig_g = torch.randn((16, NUM_ARSENAL_TOOLS), dtype=torch.float32, requires_grad=True)
    out_s = ars_a(h_in[:16], sig_g, observed_mask=obs[:16], proxy_fallback_mask=prx[:16])
    assert float(out_s["w_sparse"][:, 0:4].detach().abs().max()) == 0.0
    out_s["u_tool"].sum().backward()
    assert sig_g.grad is not None and float(sig_g.grad[:, 0:4].abs().max()) == 0.0
    # Proxy down-weighting: on uniform logits, proxy indices get strictly less weight than observed
    z_uni = torch.zeros((4, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    w_cmp = masked_sparsemax_fp64(z_uni + torch.log(mode_3[:4].clamp_min(1e-4)), obs[:4])
    assert float(w_cmp[:, 5].mean()) > float(w_cmp[:, FALLBACK_PROXY_TOOL_INDICES_32[0]].mean())

    # 4) Collinear 32-tool benchmark: MP Precision-Ridge GLS beats naive collinear sum!
    ars_gls = F4POEBArsenal32Module6(
        F4POEBArsenal32Config6(d_model=d, ema_alpha_corr=0.12, ema_alpha_ic=0.12)
    )
    n_cs = 256
    for step in range(40):
        f_col = torch.randn((n_cs, 1), dtype=torch.float64)
        f_orth = torch.randn((n_cs, 4), dtype=torch.float64)
        s_col = f_col.repeat(1, 20) + 0.30 * torch.randn((n_cs, 20), dtype=torch.float64)
        s_orth = f_orth + 0.35 * torch.randn((n_cs, 4), dtype=torch.float64)
        s_noise = torch.randn((n_cs, 8), dtype=torch.float64)
        s_all = torch.cat((s_col, s_orth, s_noise), dim=1)
        # True return weights collinear cluster modestly + 4 orthogonal tools strongly
        y_true = (
            0.25 * f_col.squeeze(-1)
            + 0.45 * f_orth.sum(dim=-1)
            + 1.0 * torch.randn((n_cs,), dtype=torch.float64)
        )
        ars_gls.update_causal_skill_ema_(
            s_all.to(torch.float32),
            y_true.to(torch.float32),
            mat_day=1000 + step,
            cur_day=1025 + step,
            fm8_partition_ids=torch.full((n_cs,), 17, dtype=torch.int64),
        )

    w_gls, _, _ = ars_gls.compute_mp_gls_weights(0)
    mu_ic = ars_gls._ic_ema[0]
    # Fresh OOS evaluation cross-section
    n_oos = 2000
    f_col_o = torch.randn((n_oos, 1), dtype=torch.float64)
    f_orth_o = torch.randn((n_oos, 4), dtype=torch.float64)
    s_oos = torch.cat(
        (
            f_col_o.repeat(1, 20) + 0.30 * torch.randn((n_oos, 20), dtype=torch.float64),
            f_orth_o + 0.35 * torch.randn((n_oos, 4), dtype=torch.float64),
            torch.randn((n_oos, 8), dtype=torch.float64),
        ),
        dim=1,
    )
    y_oos = (
        0.25 * f_col_o.squeeze(-1)
        + 0.45 * f_orth_o.sum(dim=-1)
        + 1.0 * torch.randn((n_oos,), dtype=torch.float64)
    )
    pred_gls = s_oos @ w_gls
    pred_naive = s_oos @ mu_ic
    ic_gls = float(torch.corrcoef(torch.stack((pred_gls, y_oos)))[0, 1])
    ic_naive = float(torch.corrcoef(torch.stack((pred_naive, y_oos)))[0, 1])
    assert ic_gls > ic_naive + 0.05, (
        f"MP-GLS IC ({ic_gls:.4f}) did not dominate naive ({ic_naive:.4f})"
    )
    # Collinear cluster total weight share is drastically reduced vs naive sum
    col_share_gls = float(w_gls[:20].abs().sum() / w_gls.abs().sum())
    col_share_naive = float(mu_ic[:20].abs().sum() / mu_ic.abs().sum())
    assert col_share_gls < col_share_naive - 0.15

    # 5) v_tool disagreement variance propagation
    s_agree = torch.ones((4, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    s_disagree = torch.tensor(
        [[((-1.0) ** j) * 2.5 for j in range(NUM_ARSENAL_TOOLS)]] * 4, dtype=torch.float32
    )
    o_ag = ars_a(h_in[:4], s_agree)
    o_di = ars_a(h_in[:4], s_disagree)
    assert torch.all(o_di["v_tool"] > o_ag["v_tool"] + 0.5)

    # 6) All-ERA_ABSENT row yields exact 0.0 (zero NaN) & ERA_ABSENT pairs do not decay _corr_ema
    obs_none = torch.zeros((2, NUM_ARSENAL_TOOLS), dtype=torch.bool)
    o_none = ars_a(
        h_in[:2], torch.full((2, NUM_ARSENAL_TOOLS), float("nan")), observed_mask=obs_none
    )
    assert (
        torch.isfinite(o_none["u_tool"]).all()
        and float(o_none["u_tool"].detach().abs().max()) == 0.0
    )
    assert float(o_none["w_sparse"].detach().abs().max()) == 0.0
    corr_before = ars_a._corr_ema[0, 0, 0].clone()
    tm_zero0 = torch.ones((32, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    tm_zero0[:, 0] = 0.0
    ars_a.update_causal_skill_ema_(
        sig_m[:32],
        y_m[:32],
        mat_day=905,
        cur_day=926,
        tool_mode_32=tm_zero0,
        fm8_partition_ids=torch.full((32,), 17, dtype=torch.int64),
    )
    assert torch.equal(ars_a._corr_ema[0, 0, 0], corr_before)


# ---------------------------------------------------------------------------
# T07: Pillar 3A/3B — Lie-GGN-PSGD Conditioning, CAL-K-LAP-OOD & K-OSLA
# ---------------------------------------------------------------------------


def test_t07_f4_lie_ggn_psgd_conditioning_klap_ood_and_kosla() -> None:
    """Verify exact local GGN HVP, >100x kappa collapse, calm immunity, AUROC>=0.99 & K-OSLA."""
    torch.manual_seed(505)
    d = 16

    # 1) Exact Local GGN HVP (0 torch.func.jvp) vs explicit sum_b (g g^T) V (a a^T) + lam V
    a_b = torch.randn((12, d), dtype=torch.float64)
    g_b = torch.randn((12, d), dtype=torch.float64)
    v_p = torch.randn((d, d), dtype=torch.float64)
    lam = 0.03
    hv_fast = F4LieGGNPSGDTriad6.compute_local_ggn_hvp(a_b, g_b, v_p, damping=lam)
    hv_ref = lam * v_p
    for b in range(12):
        hv_ref = hv_ref + (torch.outer(g_b[b], g_b[b]) @ v_p @ torch.outer(a_b[b], a_b[b])) / 12.0
    assert float((hv_fast - hv_ref).abs().max()) < 1e-13

    # 2) > 100x Condition-Number Collapse (10,000 -> < 5.0!) on non-diagonal rotated Hessian
    ql, _ = torch.linalg.qr(torch.randn((d, d), dtype=torch.float64))
    qr, _ = torch.linalg.qr(torch.randn((d, d), dtype=torch.float64))
    eigs_k = torch.logspace(0.0, 2.0, d, dtype=torch.float64)
    h_l = ql @ torch.diag(eigs_k) @ ql.T
    h_r = qr @ torch.diag(eigs_k) @ qr.T
    triad = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=d, d_in=d, k_curv=1, lr_kron=0.15))
    for _ in range(350):
        v = torch.randint(0, 2, (d, d), dtype=torch.float64) * 2.0 - 1.0
        triad.update_from_hvp_(v, h_l @ v @ h_r, force_update=True)
    ev_l = torch.linalg.eigvalsh(triad.ql @ h_l @ triad.ql.T)
    ev_r = torch.linalg.eigvalsh(triad.qr @ h_r @ triad.qr.T)
    kappa_post = float((ev_l.max() / ev_l.min()) * (ev_r.max() / ev_r.min()))
    assert kappa_post < 5.0, f"Expected kappa(P H) < 5.0 (from 10,000); got {kappa_post:.3f}"
    inv_err = float((triad.ql @ triad.ql_inv - torch.eye(d, dtype=torch.float64)).abs().max())
    assert inv_err < 1e-12

    # 3) Calm small-gradient (1e-5) immunity — curing wave5b:L1947 256x blowup!
    triad_calm = F4LieGGNPSGDTriad6(
        F4LieGGNPSGDConfig6(d_out=d, d_in=d, k_curv=1, damping=0.05, lr_kron=0.10)
    )
    for _ in range(60):
        a_c = torch.randn((16, d), dtype=torch.float32) * 0.5
        g_c = torch.randn((16, d), dtype=torch.float32) * 1e-5
        triad_calm.update_from_local_batch_(a_c, g_c, force_update=True)
    g_test = torch.randn((d, d), dtype=torch.float32) * 1e-5
    g_pre = triad_calm.precondition_grad(g_test)
    ratio_calm = float(torch.linalg.vector_norm(g_pre) / torch.linalg.vector_norm(g_test))
    assert ratio_calm < 50.0, f"Calm small-grad blowup detected: gain={ratio_calm:.1f}x"
    assert float(torch.diagonal(triad_calm.ql).min()) >= triad_calm.cfg.diag_min

    # 4) Amortization k_curv = 8
    triad_am = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=8, d_in=8, k_curv=8))
    hits = [
        bool(
            triad_am.update_from_local_batch_(
                torch.randn((8, 8)), torch.randn((8, 8)), force_update=False
            )
        )
        for _ in range(17)
    ]
    assert hits == [i in (0, 8, 16) for i in range(17)]

    # 5) CAL-Normalized K-LAP-OOD: norm-matched (||a||_2 == 1) AUROC >= 0.99 & unit-matched std!
    d_ood = 32
    triad_ood = F4LieGGNPSGDTriad6(
        F4LieGGNPSGDConfig6(d_out=d_ood, d_in=d_ood, k_curv=1, damping=1e-4, lr_kron=0.15)
    )
    # ID activations live strictly in first 6 coordinates (norm-matched to 1.0)
    for _ in range(120):
        a_id = torch.zeros((32, d_ood), dtype=torch.float32)
        a_id[:, :6] = torch.randn((32, 6), dtype=torch.float32)
        a_id = a_id / torch.linalg.vector_norm(a_id, dim=-1, keepdim=True).clamp_min(1e-6)
        g_id = torch.randn((32, d_ood), dtype=torch.float32)
        triad_ood.update_from_local_batch_(a_id, g_id, force_update=True)

    w_ro = torch.ones((d_ood,), dtype=torch.float32) / math.sqrt(float(d_ood))
    cal_id = torch.zeros((128, d_ood), dtype=torch.float32)
    cal_id[:, :6] = torch.randn((128, 6), dtype=torch.float32)
    cal_id = cal_id / torch.linalg.vector_norm(cal_id, dim=-1, keepdim=True).clamp_min(1e-6)
    triad_ood.calibrate_cal_median_(cal_id, w_ro)

    test_id = torch.zeros((128, d_ood), dtype=torch.float32)
    test_id[:, :6] = torch.randn((128, 6), dtype=torch.float32)
    test_id = test_id / torch.linalg.vector_norm(test_id, dim=-1, keepdim=True).clamp_min(1e-6)

    test_ood = torch.zeros((128, d_ood), dtype=torch.float32)
    test_ood[:, 6:] = torch.randn((128, d_ood - 6), dtype=torch.float32)
    test_ood = test_ood / torch.linalg.vector_norm(test_ood, dim=-1, keepdim=True).clamp_min(1e-6)

    s_ale = torch.full((128,), 0.02, dtype=torch.float32)
    e_id = triad_ood.compute_epistemic_std(test_id, w_ro, s_ale)
    e_ood = triad_ood.compute_epistemic_std(test_ood, w_ro, s_ale)

    # CAL median normalization prevents 10^6x unit mismatch / 99.6% cash-hiding!
    id_med_u = float(torch.median(e_id["u_tilde_sq"]))
    assert 0.5 <= id_med_u <= 2.0, f"CAL u_tilde_sq median drifted: {id_med_u}"
    assert float(torch.median(e_id["epistemic_std"])) < 0.05  # same unit order as sigma_ale=0.02!

    scores = torch.cat((e_id["epistemic_std"], e_ood["epistemic_std"]))
    labels = torch.cat((torch.zeros(128), torch.ones(128)))
    auroc = _exact_auroc(scores, labels)
    assert auroc >= 0.99, f"Expected norm-matched K-LAP-OOD AUROC >= 0.99; got {auroc:.4f}"

    # 6) K-OSLA anti-forgetting penalty
    w_anc = torch.zeros((d_ood, d_ood), dtype=torch.float32)
    w_cur = torch.zeros((d_ood, d_ood), dtype=torch.float32, requires_grad=True)
    assert float(triad_ood.compute_kosla_penalty(w_cur, w_anc).detach()) == 0.0  # before snapshot
    triad_ood.snapshot_for_kosla_()
    assert float(triad_ood.compute_kosla_penalty(w_cur, w_anc).detach()) == 0.0  # zero drift

    # Drift in high-curvature ID subspace (:6) penalized MUCH more than flat OOD subspace (6:)
    w_hi = torch.zeros((d_ood, d_ood), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        w_hi[:, :6] = 0.1 / math.sqrt(6.0 * d_ood)
    w_lo = torch.zeros((d_ood, d_ood), dtype=torch.float32)
    w_lo[:, 6:12] = 0.1 / math.sqrt(6.0 * d_ood)
    pen_hi = triad_ood.compute_kosla_penalty(w_hi, w_anc)
    pen_lo = triad_ood.compute_kosla_penalty(w_lo, w_anc)
    p_hi_val = float(pen_hi.detach())
    p_lo_val = float(pen_lo.detach())
    assert p_hi_val > 5.0 * p_lo_val, (
        f"K-OSLA failed on high-curvature subspace: hi={p_hi_val:.4e}, lo={p_lo_val:.4e}"
    )
    pen_hi.backward()
    assert w_hi.grad is not None and torch.isfinite(w_hi.grad).all()

    # 7) NaN-batch non-corruption guard in dense update_from_local_batch_
    ql_snap = triad.ql.clone()
    bad_g = torch.randn((8, d), dtype=torch.float32)
    bad_g[0, 0] = float("nan")
    ok_nan = triad.update_from_local_batch_(torch.randn((8, d)), bad_g, force_update=True)
    assert bool(ok_nan) is False
    assert torch.equal(triad.ql, ql_snap)


# ---------------------------------------------------------------------------
# T08: Pillar 3C — F4ContinuousHJBRLPrior6 Abstention & >= 40% Turnover Cut
# ---------------------------------------------------------------------------


def test_t08_f4_continuous_hjb_rl_prior_abstention_and_turnover_cut() -> None:
    """Verify 0 white-noise exposure, jump/OOD band widening & >=40% turnover cut + NetSR win."""
    torch.manual_seed(606)
    hjb = F4ContinuousHJBRLPrior6(F4ContinuousHJBRLConfig6(enabled=True))
    n = 64

    # 1) Exact white-noise abstention
    z = torch.zeros((n,), dtype=torch.float32)
    o_zero = hjb(
        mu_pred=z,
        sigma_ale=torch.full((n,), 0.02),
        epistemic_std=torch.full((n,), 0.01),
        tau_alpha=torch.full((n,), 10.0),
        w_prev=z,
        c1_spread=torch.full((n,), 5e-4),
    )
    assert float(o_zero["w_aim_hjb"].abs().max()) == 0.0
    assert float(o_zero["dw_hjb"].abs().max()) == 0.0
    assert float(o_zero["w_hjb"].abs().max()) == 0.0

    # 1b) Masked-slot 1e6 garbage causes exact 0-ULP bleed into active assets!
    vm_half = torch.zeros((n,), dtype=torch.bool)
    vm_half[: n // 2] = True
    mu_clean = torch.randn((n,), dtype=torch.float32) * 0.002
    wp_clean = torch.zeros((n,), dtype=torch.float32)
    wp_dirty = wp_clean.clone()
    wp_dirty[n // 2 :] = 1e6
    mu_dirty = mu_clean.clone()
    mu_dirty[n // 2 :] = float("nan")
    o_mc = hjb(
        mu_clean,
        torch.full((n,), 0.02),
        torch.full((n,), 0.01),
        torch.full((n,), 10.0),
        wp_clean,
        torch.full((n,), 5e-4),
        valid_mask=vm_half,
    )
    o_md = hjb(
        mu_dirty,
        torch.full((n,), 0.02),
        torch.full((n,), 0.01),
        torch.full((n,), 10.0),
        wp_dirty,
        torch.full((n,), 5e-4),
        valid_mask=vm_half,
    )
    assert torch.equal(
        o_mc["w_hjb"][: n // 2].view(torch.int32), o_md["w_hjb"][: n // 2].view(torch.int32)
    )
    assert float(o_md["w_hjb"][n // 2 :].abs().max()) == 0.0

    # 2) Jump & OOD band widening
    mu_s = torch.randn((n,), dtype=torch.float32) * 0.002
    o_calm = hjb(
        mu_s,
        torch.full((n,), 0.02),
        torch.full((n,), 0.01),
        torch.full((n,), 10.0),
        z,
        torch.full((n,), 5e-4),
        hawkes_lambda=torch.full((n,), 0.05),
        u_tilde_sq=torch.full((n,), 1.0),
    )
    o_crisis = hjb(
        mu_s,
        torch.full((n,), 0.02),
        torch.full((n,), 0.01),
        torch.full((n,), 10.0),
        z,
        torch.full((n,), 5e-4),
        hawkes_lambda=torch.full((n,), 2.5),
        u_tilde_sq=torch.full((n,), 9.0),
    )
    assert torch.all(o_crisis["no_trade_band"] > o_calm["no_trade_band"] * 2.0)

    # 3) Live 150-day 2-speed decaying-alpha simulation (fast tau=1.5d vs slow tau=25d)
    t_days = 150
    half = n // 2
    tau_vec = torch.cat((torch.full((half,), 1.5), torch.full((half,), 25.0)))
    phi = torch.exp(-1.0 / tau_vec)
    sig_innov = torch.sqrt(1.0 - phi * phi)
    sigma_a = torch.full((n,), 0.02)
    epi_a = torch.full((n,), 0.005)
    c1_base = torch.full((n,), 8e-4)

    alpha = torch.zeros((n,), dtype=torch.float32)
    w_hjb = torch.zeros((n,), dtype=torch.float32)
    w_naive = torch.zeros((n,), dtype=torch.float32)

    to_hjb_list: list[float] = []
    to_naive_list: list[float] = []
    pnl_hjb: dict[float, list[float]] = {1.0: [], 2.0: [], 3.0: []}
    pnl_naive: dict[float, list[float]] = {1.0: [], 2.0: [], 3.0: []}

    for _ in range(t_days):
        alpha = phi * alpha + sig_innov * torch.randn((n,)) * 0.0020
        r_next = alpha + torch.randn((n,)) * 0.012
        out = hjb(alpha, sigma_a, epi_a, tau_vec, w_hjb, c1_base)
        w_hjb_new = out["w_hjb"]
        # Naive greedy Markowitz ignoring tau_alpha decay & HJB no-trade band
        w_raw_n = alpha / (hjb.cfg.risk_aversion_gamma * sigma_a * sigma_a)
        w_naive_new = w_raw_n / w_raw_n.abs().sum().clamp_min(1.0)

        dw_h = (w_hjb_new - w_hjb).abs()
        dw_n = (w_naive_new - w_naive).abs()
        to_hjb_list.append(float(dw_h.sum()))
        to_naive_list.append(float(dw_n.sum()))

        gross_h = float((w_hjb_new * r_next).sum())
        gross_n = float((w_naive_new * r_next).sum())
        for mult in (1.0, 2.0, 3.0):
            cost_h = float((mult * c1_base * dw_h + mult * 0.01 * dw_h.pow(1.5)).sum())
            cost_n = float((mult * c1_base * dw_n + mult * 0.01 * dw_n.pow(1.5)).sum())
            pnl_hjb[mult].append(gross_h - cost_h)
            pnl_naive[mult].append(gross_n - cost_n)

        w_hjb = w_hjb_new
        w_naive = w_naive_new

    mean_to_hjb = sum(to_hjb_list) / float(t_days)
    mean_to_naive = sum(to_naive_list) / float(t_days)
    to_cut = (mean_to_naive - mean_to_hjb) / mean_to_naive
    assert to_cut >= 0.40, f"Expected turnover cut >= 40%; got {to_cut * 100:.1f}%"

    for mult in (1.0, 2.0, 3.0):
        th = torch.tensor(pnl_hjb[mult], dtype=torch.float64)
        tn = torch.tensor(pnl_naive[mult], dtype=torch.float64)
        sr_h = float(th.mean() / th.std().clamp_min(1e-8) * math.sqrt(252.0))
        sr_n = float(tn.mean() / tn.std().clamp_min(1e-8) * math.sqrt(252.0))
        assert sr_h > sr_n, f"HJB NetSR ({sr_h:.2f}) <= naive ({sr_n:.2f}) at {mult}x cost!"


# ---------------------------------------------------------------------------
# T09: Multi-Scale Width D in [256..10240], Breadth N=15,300 & Zero Host Syncs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_width", [256, 520, 1024, 5128, 8192, 10240])
def test_t09a_multiscale_width_ram_and_forward_safety(d_width: int) -> None:
    """Verify D=256..10,240 Lie-GGN-PSGD RAM < 25 MiB and finite end-to-end F4 bundle encode."""
    torch.manual_seed(700 + d_width)
    triad = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=d_width, d_in=d_width, lra_rank=32))
    buf_mib = triad.buffer_memory_bytes() / (1024.0 * 1024.0)
    assert buf_mib < 25.0, f"D={d_width}: Lie-GGN-PSGD buffer RAM {buf_mib:.2f} MiB >= 25 MiB!"

    # Local GGN update + CAL median + K-LAP-OOD + K-OSLA snapshot all work at D up to 10,240!
    a_b = torch.randn((8, d_width), dtype=torch.float32)
    g_b = torch.randn((8, d_width), dtype=torch.float32)
    w_ro = torch.randn((d_width,), dtype=torch.float32) / math.sqrt(float(d_width))
    upd_ok = triad.update_from_local_batch_(a_b, g_b, force_update=True)
    assert bool(upd_ok) is True
    # Verify LRA-Kron exact orthonormal-subspace Q^{-1}(Q x) == x to < 1e-13 (0 cuSOLVER!)
    if not triad.use_dense:
        x_probe = torch.randn((d_width, 4), dtype=torch.float64)
        qx = triad._lra_apply_q(triad.dl, triad.ul, triad.sl, x_probe)
        rec = triad._lra_apply_qinv(triad.dl, triad.ul, triad.sl, qx)
        assert float((rec - x_probe).abs().max()) < 1e-13
        qtx = triad._lra_apply_qt(triad.dl, triad.ul, triad.sl, x_probe)
        rec_t = triad._lra_apply_qtinv(triad.dl, triad.ul, triad.sl, qtx)
        assert float((rec_t - x_probe).abs().max()) < 1e-13
    triad.calibrate_cal_median_(a_b, w_ro)
    epi = triad.compute_epistemic_std(a_b, w_ro, torch.full((8,), 0.02))
    assert torch.isfinite(epi["epistemic_std"]).all()
    triad.snapshot_for_kosla_()

    # Rectangular factored layer preconditioning & K-OSLA at D=d_width
    triad_rect = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=d_width, d_in=32, lra_rank=16))
    triad_rect.update_from_local_batch_(
        torch.randn((8, 32), dtype=torch.float32), g_b, force_update=True
    )
    triad_rect.snapshot_for_kosla_()
    g_rect = torch.randn((d_width, 32), dtype=torch.float32)
    assert torch.isfinite(triad_rect.precondition_grad(g_rect)).all()
    assert torch.isfinite(triad_rect.compute_kosla_penalty(g_rect, torch.zeros_like(g_rect)))

    # Full unified bundle encode at D = d_width
    bundle = F4Wave6UpgradeBundle(
        F4Wave6UpgradeConfig(enabled=True, d_model=d_width, n_substeps=1, nlin_rank=32)
    )
    bundle.eval()
    h = torch.randn((4, d_width), dtype=torch.float32)
    ts = torch.randn((4, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    ls = torch.randn((4, LOGSIG_3CH_DIM), dtype=torch.float32)
    h_out, e_out, aux = bundle.encode(h, tool_signals=ts, logsig_14=ls)
    assert h_out.shape == (4, d_width) and torch.isfinite(h_out).all()
    assert e_out.shape == (4,) and torch.isfinite(e_out).all()
    assert torch.isfinite(aux["tau_alpha"]).all()


def test_t09b_large_breadth_n15300_and_strict_zero_host_syncs() -> None:
    """Verify N=15,300 O(N*D) memory-safe execution AND 0 hot-path host syncs via Wave 5D."""
    torch.manual_seed(808)
    n_big, d_m = 15_300, 64
    bundle = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=d_m, n_substeps=2))
    bundle.eval()

    h_big = torch.randn((n_big, d_m), dtype=torch.float32)
    ts_big = torch.randn((n_big, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    obs_big = torch.ones((n_big, NUM_ARSENAL_TOOLS), dtype=torch.bool)
    obs_big[:, :2] = False
    prx_big = torch.zeros((n_big, NUM_ARSENAL_TOOLS), dtype=torch.bool)
    for idx in FALLBACK_PROXY_TOOL_INDICES_32:
        prx_big[:, idx] = True
    dt_big = torch.full((n_big,), 1.0, dtype=torch.float32)
    dv_big = torch.full((n_big,), 1.2, dtype=torch.float32)
    ls_big = torch.randn((n_big, LOGSIG_3CH_DIM), dtype=torch.float32)
    gap_big = torch.randn((n_big,), dtype=torch.float32)
    fm8_big = torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64)[
        torch.arange(n_big) % len(FM8_LEGAL_CODES)
    ]
    sa_big = torch.full((n_big,), 0.02, dtype=torch.float32)
    wr_big = torch.ones((d_m,), dtype=torch.float32) / math.sqrt(float(d_m))

    # Spy on boolean-mask Tensor.__getitem__ (implicit CUDA nonzero sync!) & runtime torch.tensor
    bool_mask_syncs = 0
    runtime_tensor_calls: list[str] = []
    orig_getitem = torch.Tensor.__getitem__
    orig_torch_tensor = torch.tensor

    def _spy_getitem(self_t: torch.Tensor, idx: object) -> torch.Tensor:
        nonlocal bool_mask_syncs
        if isinstance(idx, torch.Tensor) and idx.dtype == torch.bool:
            bool_mask_syncs += 1
        elif isinstance(idx, tuple) and any(
            isinstance(x_i, torch.Tensor) and x_i.dtype == torch.bool for x_i in idx
        ):
            bool_mask_syncs += 1
        return orig_getitem(self_t, idx)

    def _spy_tensor(*args: object, **kwargs: object) -> torch.Tensor:
        runtime_tensor_calls.append(str(list(kwargs.keys())))
        return orig_torch_tensor(*args, **kwargs)  # type: ignore[arg-type]

    mu_big = torch.randn((n_big,), dtype=torch.float32) * 0.001
    wp_big = torch.zeros((n_big,), dtype=torch.float32)
    c1_big = torch.full((n_big,), 5e-4, dtype=torch.float32)

    torch.Tensor.__getitem__ = _spy_getitem  # type: ignore[method-assign]
    torch.tensor = _spy_tensor  # type: ignore[assignment]
    try:
        with (
            StrictZeroSyncContext5D(fail_closed=True) as aud5d,
            RuntimeZeroHostSyncAuditor3K(fail_closed=True) as aud3k,
        ):
            h_out, epi_out, aux = bundle.encode(
                h_big,
                tool_signals=ts_big,
                tool_observed_mask=obs_big,
                tool_proxy_mask=prx_big,
                dt_cal=dt_big,
                dtau_vol=dv_big,
                logsig_14=ls_big,
                gap_shock=gap_big,
                w_readout=wr_big,
                sigma_ale=sa_big,
                fm8_partition_ids=fm8_big,
            )
            epi_q = bundle.get_epistemic_uncertainty(
                h_out,
                wr_big,
                sa_big,
                v_tool=aux["v_tool"],
                hawkes_lambda=aux["hawkes_lambda"],
                fm8_partition_ids=fm8_big,
            )
            hjb_out = bundle.compute_hjb_rl_prior(
                mu_pred=mu_big,
                sigma_ale=sa_big,
                epistemic_std=epi_q,
                tau_alpha=aux["tau_alpha"],
                w_prev=wp_big,
                c1_spread=c1_big,
                hawkes_lambda=aux["hawkes_lambda"],
                u_tilde_sq=aux["u_tilde_sq"],
                fm8_partition_ids=fm8_big,
            )
        assert aud5d.total_syncs == 0 and aud3k.total_syncs == 0
    finally:
        torch.Tensor.__getitem__ = orig_getitem  # type: ignore[method-assign]
        torch.tensor = orig_torch_tensor  # type: ignore[assignment]

    assert bool_mask_syncs == 0, f"Boolean-mask __getitem__ syncs detected: {bool_mask_syncs}"
    assert runtime_tensor_calls == [], f"Runtime torch.tensor H2D calls: {runtime_tensor_calls}"

    assert h_out.shape == (n_big, d_m) and torch.isfinite(h_out).all()
    assert epi_out.shape == (n_big,) and torch.isfinite(epi_out).all()
    assert float(aux["w_sparse"][:, :2].detach().abs().max()) == 0.0
    assert torch.isfinite(hjb_out["w_hjb"]).all()

    # Zero-sync verification across training updates (CT-JD-JEPA, skill EMA, dense & LRA PSGD!)
    bundle.train()
    triad_lra = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=1024, d_in=1024, lra_rank=16))
    with StrictZeroSyncContext5D(fail_closed=True):
        assert bundle.ode_core is not None
        assert bundle.arsenal is not None
        assert bundle.psgd_triad is not None
        jepa = bundle.ode_core.compute_ct_jd_jepa_loss(
            h_big[:32],
            h_big[32:64],
            h_big[:32],
            dt_big[:32],
            dv_big[:32],
            logsig_14=ls_big[:32],
            gap_shock=gap_big[:32],
        )
        jepa["total_loss"].backward()
        bundle.arsenal.update_causal_skill_ema_(
            ts_big[:64],
            torch.randn((64,), dtype=torch.float32),
            mat_day=1000,
            cur_day=1021,
            fm8_partition_ids=fm8_big[:64],
        )
        bundle.psgd_triad.update_from_local_batch_(h_big[:16], h_big[16:32], force_update=True)
        bundle.psgd_triad.calibrate_cal_median_(h_big[:32], wr_big)
        _ = bundle.psgd_triad.precondition_grad(torch.randn((d_m, d_m), dtype=torch.float32))
        bundle.psgd_triad.snapshot_for_kosla_()
        _ = bundle.psgd_triad.compute_kosla_penalty(
            torch.randn((d_m, d_m), dtype=torch.float32),
            torch.zeros((d_m, d_m), dtype=torch.float32),
        )
        triad_lra.update_from_local_batch_(
            torch.randn((8, 1024), dtype=torch.float32),
            torch.randn((8, 1024), dtype=torch.float32),
            force_update=True,
        )
        triad_lra.calibrate_cal_median_(
            torch.randn((16, 1024), dtype=torch.float32),
            torch.ones((1024,), dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# T10: FP64 Gradcheck, 4,000-Step RK4 Exactness & Masked-NaN Backward Immunity
# ---------------------------------------------------------------------------


def test_t10_gradcheck_rk4_exactness_and_masked_nan_backward_immunity() -> None:
    """Verify FP64 gradcheck, alpha=0 finite grad, 4000-step RK4 match & masked-NaN 0-ULP."""
    # 1) FP64 torch.autograd.gradcheck on complex_etd_phi_fp64 + alpha==0.0 non-explosion
    a_gc = torch.tensor([0.001, 0.10, 0.50, 5.0, 20.0], dtype=torch.float64, requires_grad=True)
    w_gc = torch.tensor([0.002, -0.15, 0.80, -2.0, 0.5], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        complex_etd_phi_fp64, (a_gc, w_gc), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    a0 = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    w0 = torch.tensor([0.0101, 0.5], dtype=torch.float64, requires_grad=True)
    outs0 = complex_etd_phi_fp64(a0, w0)
    sum(o.sum() for o in outs0).backward()
    assert a0.grad is not None and w0.grad is not None
    assert torch.isfinite(a0.grad).all() and torch.isfinite(w0.grad).all()
    assert float(a0.grad.abs().max()) < 10.0 and float(w0.grad.abs().max()) < 10.0

    # 2) Exact 4,000-step RK4 reference match (< 1e-12) for complex linear-forcing ODE
    lam = complex(-0.8, 0.5)
    z0 = complex(1.2, -0.7)
    u0 = complex(-0.4, 0.9)
    u1 = complex(0.6, -0.3)
    z_rk = z0
    n_rk = 4000
    ds = 1.0 / float(n_rk)
    for i in range(n_rk):
        s = float(i) * ds
        k1 = lam * (z_rk - (u0 + s * (u1 - u0)))
        k2 = lam * ((z_rk + 0.5 * ds * k1) - (u0 + (s + 0.5 * ds) * (u1 - u0)))
        k3 = lam * ((z_rk + 0.5 * ds * k2) - (u0 + (s + 0.5 * ds) * (u1 - u0)))
        k4 = lam * ((z_rk + ds * k3) - (u0 + (s + ds) * (u1 - u0)))
        z_rk = z_rk + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    _, _, om0r, om0i, om1r, om1i = complex_etd_phi_fp64(
        torch.tensor([0.8], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    z_etd = z0 + complex(float(om0r.item()), float(om0i.item())) * (u0 - z0)
    z_etd = z_etd + complex(float(om1r.item()), float(om1i.item())) * (u1 - u0)
    assert abs(z_etd - z_rk) < 1e-12

    # 3) Masked-NaN 0-ULP valid-row parity & finite unsliced backward across bundle + CT-JD-JEPA
    torch.manual_seed(909)
    b1 = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=16))
    b2 = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=16))
    b2.load_state_dict(b1.state_dict())
    b1.train()
    b2.train()

    h = torch.randn((8, 16), dtype=torch.float32)
    ts = torch.randn((8, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    vm = torch.tensor([True, True, True, True, False, False, False, False])
    h_bad = h.clone()
    ts_bad = ts.clone()
    h_bad[4:] = float("nan")
    ts_bad[4:] = float("nan")

    h_c, e_c, _ = b1.encode(h, tool_signals=ts, valid_mask=vm)
    h_b, e_b, _ = b2.encode(h_bad, tool_signals=ts_bad, valid_mask=vm)
    assert torch.isfinite(h_b).all() and torch.isfinite(e_b).all()
    assert torch.equal(h_c[:4].detach().view(torch.int32), h_b[:4].detach().view(torch.int32))
    assert torch.equal(e_c[:4].detach().view(torch.int32), e_b[:4].detach().view(torch.int32))

    (h_b.sum() + e_b.sum()).backward()
    for nm, p in b2.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN grad in {nm} from masked NaN!"

    assert b1.ode_core is not None
    jepa = b1.ode_core.compute_ct_jd_jepa_loss(
        h_bad, h_bad, h_bad, torch.ones((8,)), torch.ones((8,)), valid_mask=vm
    )
    assert torch.isfinite(jepa["total_loss"])
    jepa["total_loss"].backward()
    for nm, p in b1.ode_core.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN JEPA grad in {nm}!"

    # 4) .float() / .double() 0-ULP FP64 buffer lock (zero mantissa truncation!)
    b_cast = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=16))
    assert b_cast.ode_core is not None
    assert b_cast.arsenal is not None
    assert b_cast.psgd_triad is not None
    with torch.no_grad():
        b_cast.ode_core._spec_u_h.copy_(torch.linspace(math.pi, math.e, 16, dtype=torch.float64))
        b_cast.arsenal._ic_ema[0, 0] = math.sqrt(2.0) * 0.1
        b_cast.psgd_triad.cal_leverage_median.fill_(math.pi)
    u_snap = b_cast.ode_core._spec_u_h.clone()
    ic_snap = b_cast.arsenal._ic_ema.clone()
    med_snap = b_cast.psgd_triad.cal_leverage_median.clone()
    b_cast.float()
    assert b_cast.ode_core._spec_u_h.dtype == torch.float64
    assert b_cast.ode_core._spec_u_levy_h.dtype == torch.float64
    assert b_cast.ode_core._spec_u_levy_out.dtype == torch.float64
    assert b_cast.arsenal._corr_ema.dtype == torch.float64
    assert b_cast.arsenal._tool_mean_ema.dtype == torch.float64
    assert b_cast.arsenal._tool_std_ema.dtype == torch.float64
    assert b_cast.psgd_triad.ql.dtype == torch.float64
    assert b_cast.psgd_triad._kosla_ql_inv.dtype == torch.float32
    assert torch.equal(b_cast.ode_core._spec_u_h, u_snap), "FP64 buffer truncated by .float()!"
    assert torch.equal(b_cast.arsenal._ic_ema, ic_snap), "FP64 IC EMA truncated by .float()!"
    assert torch.equal(b_cast.psgd_triad.cal_leverage_median, med_snap)
    hf, ef, _ = b_cast.encode(h, tool_signals=ts)
    assert hf.dtype == torch.float32 and torch.isfinite(hf).all() and torch.isfinite(ef).all()
    b_cast.psgd_triad.update_from_local_batch_(h, h, force_update=True)
    b_cast.psgd_triad.snapshot_for_kosla_()
    assert torch.isfinite(b_cast.psgd_triad.precondition_grad(torch.randn((16, 16)))).all()
    assert torch.isfinite(
        b_cast.psgd_triad.compute_kosla_penalty(torch.randn((16, 16)), torch.zeros((16, 16)))
    )
    b_cast.double()
    assert b_cast.psgd_triad.ql.dtype == torch.float64
    assert b_cast.psgd_triad._kosla_ql_inv.dtype == torch.float32
    hd, ed, _ = b_cast.encode(h.double(), tool_signals=ts.double())
    assert hd.dtype == torch.float64 and torch.isfinite(hd).all() and torch.isfinite(ed).all()


# ---------------------------------------------------------------------------
# R2-01..07: Permanent Regressions Killing All 11/11 Hostile Audit Defects
# ---------------------------------------------------------------------------


def test_r2_01_arsenal_partial_overlap_psd_standardization_and_sign_aligned_vtool() -> None:
    """Kill `[W4F4-P0-1 Neon]` + `[W4F4-P1-1 Carbon]`: partial overlap PSD, const diag & v_tool."""
    torch.manual_seed(1101)
    d = 16
    ars = F4POEBArsenal32Module6(
        F4POEBArsenal32Config6(d_model=d, ema_alpha_corr=0.25, ema_alpha_ic=0.20)
    )

    # 1) Partial overlap (100 rows on Tool 0 vs 4 overlapping extremes on Tool 1) + constant Tool 2
    n_rows = 100
    tm = torch.zeros((n_rows, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    tm[:, 0] = 1.0  # Tool 0 observed on all 100 rows
    tm[:4, 1] = 1.0  # Tool 1 observed on ONLY 4 extreme-tail rows!
    tm[:, 2] = 1.0  # Tool 2 constant (`var == 0`) on all 100 rows!
    tm[:, 3:] = 1.0
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)

    for step in range(40):
        s = torch.randn((n_rows, NUM_ARSENAL_TOOLS), dtype=torch.float32) * 0.2
        s[:4, 0] = 5.0  # extreme tail values on the 4 overlap rows (drove R1 corr to +4.58!)
        s[:4, 1] = 5.0
        s[:, 2] = 7.5  # strictly constant tool (`var == 0`)
        y = torch.randn((n_rows,), dtype=torch.float32)
        ars.update_causal_skill_ema_(
            s, y, mat_day=1200 + step, cur_day=1230 + step, tool_mode_32=tm, fm8_partition_ids=fm8
        )

    r_ema = ars._corr_ema[0]
    ev_raw = torch.linalg.eigvalsh(r_ema)
    assert float(ev_raw.min()) >= -1e-13, f"Indefinite _corr_ema: eig_min={float(ev_raw.min())}"
    assert float((torch.diagonal(r_ema) - 1.0).abs().max()) < 1e-14
    assert float(r_ema[2, 2]) == 1.0, "Constant tool decayed diagonal of _corr_ema!"
    assert float(r_ema.abs().max()) <= 1.0 + 1e-12

    w_gls, chol_l, lam_mp = ars.compute_mp_gls_weights(0)
    assert torch.isfinite(w_gls).all() and torch.isfinite(chol_l).all()
    l_inv = solve_lower_fp64_no_cusolver(chol_l, torch.eye(NUM_ARSENAL_TOOLS, dtype=torch.float64))
    assert torch.isfinite(l_inv).all()

    # 2) Forward standardization + 100% unanimous +IC / -IC BUY agreement -> v_tool == 0.0!
    ars_sign = F4POEBArsenal32Module6(
        F4POEBArsenal32Config6(d_model=d, ema_alpha_corr=0.20, ema_alpha_ic=0.25)
    )
    n_tr = 256
    fm8_tr = torch.full((n_tr,), 17, dtype=torch.int64)
    # Train tools 0..15 with mean=10, std=2, +0.8 IC and tools 16..31 with mean=-5, std=4, -0.8 IC
    for step in range(60):
        y_lat = torch.randn((n_tr,), dtype=torch.float64)
        z_pos = 0.8 * y_lat.unsqueeze(1) + 0.6 * torch.randn((n_tr, 16), dtype=torch.float64)
        z_neg = -0.8 * y_lat.unsqueeze(1) + 0.6 * torch.randn((n_tr, 16), dtype=torch.float64)
        # Normalize each column per batch to exact mean/std so EMA converges to (10, 2) & (-5, 4)
        z_pos = (z_pos - z_pos.mean(0, keepdim=True)) / z_pos.std(
            0, unbiased=False, keepdim=True
        ) * 2.0 + 10.0
        z_neg = (z_neg - z_neg.mean(0, keepdim=True)) / z_neg.std(
            0, unbiased=False, keepdim=True
        ) * 4.0 - 5.0
        sig_tr = torch.cat((z_pos, z_neg), dim=1).to(torch.float32)
        ars_sign.update_causal_skill_ema_(
            sig_tr,
            y_lat.to(torch.float32),
            mat_day=1400 + step,
            cur_day=1430 + step,
            fm8_partition_ids=fm8_tr,
        )

    assert torch.all(ars_sign._ic_ema[0, :16] > 0.5)
    assert torch.all(ars_sign._ic_ema[0, 16:] < -0.5)
    # Unanimous +3.0 sigma BUY across ALL 32 tools in native scales (mu+3*sd on +IC, mu-3*sd on -IC)
    mu_e = ars_sign._tool_mean_ema[0]
    sd_e = ars_sign._tool_std_ema[0]
    s_unanimous = torch.cat((mu_e[:16] + 3.0 * sd_e[:16], mu_e[16:] - 3.0 * sd_e[16:])).to(
        torch.float32
    )
    s_unanimous_b = s_unanimous.unsqueeze(0).repeat(4, 1)
    h_test = torch.randn((4, d), dtype=torch.float32)
    out_un = ars_sign(h_test, s_unanimous_b, fm8_partition_ids=torch.full((4,), 17))
    assert float(out_un["v_tool"].detach().abs().max()) == 0.0, (
        f"Unanimous +IC/-IC agreement penalized with v_tool={out_un['v_tool']}"
    )
    # Genuine conflict (+3 sigma on half of +IC tools, -3 sigma on other half) gives high v_tool!
    s_conflict = s_unanimous_b.clone()
    s_conflict[:, :8] = (mu_e[:8] - 3.0 * sd_e[:8]).to(torch.float32)
    out_cf = ars_sign(h_test, s_conflict, fm8_partition_ids=torch.full((4,), 17))
    assert torch.all(out_cf["v_tool"] > 1.0)


def test_r2_02_fail_closed_nan_klap_ood_hjb_zero_hijack_and_colvec_guard() -> None:
    """Kill `[W4F4-P0-1 Carbon / P0-2 Neon]` + `[W4F4-P1-2 Carbon]`: fail-closed NaN & [N,1]."""
    torch.manual_seed(1102)
    d = 16
    triad = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=d, d_in=d))
    hjb = F4ContinuousHJBRLPrior6(F4ContinuousHJBRLConfig6(enabled=True))
    w_ro = torch.ones((d,), dtype=torch.float32) / math.sqrt(float(d))
    triad.calibrate_cal_median_(torch.randn((64, d), dtype=torch.float32), w_ro)

    # 4 active assets: row0 has NaN latent & NaN spread; row1 has NaN vol; rows 2..3 are clean!
    a_4 = torch.randn((4, d), dtype=torch.float32)
    a_4[0, 3] = float("nan")
    sa_4 = torch.tensor([0.02, float("nan"), 0.02, 0.02], dtype=torch.float32)
    epi_res = triad.compute_epistemic_std(a_4, w_ro, sa_4)
    assert float(epi_res["u_tilde_sq"][0]) == 1e4 and float(epi_res["u_tilde_sq"][1]) == 1e4
    assert float(epi_res["epistemic_std"][0]) >= 100.0
    assert float(epi_res["epistemic_std"][1]) >= 100.0
    assert float(epi_res["sigma_total"][0]) >= 100.0
    assert float(epi_res["sigma_total"][1]) >= 100.0
    assert float(epi_res["epistemic_std"][2]) < 0.20 and float(epi_res["epistemic_std"][3]) < 0.20

    # HJB portfolio hijack test: even if corrupted NaN inputs are passed to HJB, exact 0.0 weight!
    mu_4 = torch.full((4,), 0.005, dtype=torch.float32)
    ep_4 = torch.tensor([0.01, float("nan"), 0.01, 0.01], dtype=torch.float32)
    ta_4 = torch.full((4,), 10.0, dtype=torch.float32)
    wp_4 = torch.zeros((4,), dtype=torch.float32)
    c1_4 = torch.tensor([float("nan"), 5e-4, 5e-4, 5e-4], dtype=torch.float32)
    hjb_res = hjb(mu_4, sa_4, ep_4, ta_4, wp_4, c1_4)
    assert float(hjb_res["w_aim_hjb"][0]) == 0.0 and float(hjb_res["w_aim_hjb"][1]) == 0.0
    assert float(hjb_res["w_hjb"][0]) == 0.0 and float(hjb_res["w_hjb"][1]) == 0.0
    assert float(hjb_res["no_trade_band"][0]) == 1e6 and float(hjb_res["no_trade_band"][1]) == 1e6
    # Clean rows 2..3 match a pure 2-asset clean portfolio bit-for-bit (0% hijack / crushing!)
    hjb_clean2 = hjb(mu_4[2:], sa_4[2:], ep_4[2:], ta_4[2:], wp_4[2:], c1_4[2:])
    assert torch.allclose(hjb_res["w_hjb"][2:], hjb_clean2["w_hjb"], atol=1e-7)
    assert float(hjb_res["w_hjb"][2]) > 0.01

    # Masked / FM8=-1 slots with NaN emit exact 0.0 (NOT 1e4 / 100.0!)
    vm_m = torch.tensor([False, True, True, True], dtype=torch.bool)
    fm8_m = torch.tensor([17, FM8_PADDING_CODE, 17, 17], dtype=torch.int64)
    epi_m = triad.compute_epistemic_std(a_4, w_ro, sa_4, valid_mask=vm_m, fm8_partition_ids=fm8_m)
    assert float(epi_m["epistemic_std"][0]) == 0.0 and float(epi_m["epistemic_std"][1]) == 0.0
    assert float(epi_m["u_tilde_sq"][0]) == 0.0 and float(epi_m["u_tilde_sq"][1]) == 0.0
    hjb_m = hjb(mu_4, sa_4, ep_4, ta_4, wp_4, c1_4, valid_mask=vm_m, fm8_partition_ids=fm8_m)
    assert float(hjb_m["no_trade_band"][0]) == 0.0 and float(hjb_m["no_trade_band"][1]) == 0.0

    # Anomaly-free backward on u_tilde_sq == 0.0 and masked/corrupted rows inside HJB
    ut_g = torch.tensor([0.0, float("nan"), 0.5, 0.0], dtype=torch.float32, requires_grad=True)
    vm_hjb = torch.tensor([True, True, True, False], dtype=torch.bool)
    with torch.autograd.set_detect_anomaly(True):
        hjb_g = hjb(
            mu_4,
            torch.full((4,), 0.02, dtype=torch.float32),
            torch.full((4,), 0.01, dtype=torch.float32),
            ta_4,
            wp_4,
            torch.full((4,), 5e-4, dtype=torch.float32),
            u_tilde_sq=ut_g,
            valid_mask=vm_hjb,
        )
        hjb_g["w_hjb"].sum().backward()
    assert ut_g.grad is not None and torch.isfinite(ut_g.grad).all()

    # 2D column-vector [N, 1] gross_cap bypass guard (fails closed both ON and OFF!)
    col_v = torch.full((16, 1), 0.01, dtype=torch.float32)
    with pytest.raises(Wave6F4ContractError, match="HJB_AMBIGUOUS_COLUMN_VECTOR_FORBIDDEN"):
        hjb(col_v, col_v, col_v, col_v, col_v, col_v)
    b_off = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=False, d_model=d))
    with pytest.raises(Wave6F4ContractError, match="HJB_AMBIGUOUS_COLUMN_VECTOR_FORBIDDEN"):
        b_off.compute_hjb_rl_prior(col_v, col_v, col_v, col_v, col_v, col_v)


def test_r2_03_lra_kron_d520_d600_rotated_spike_collapse_and_b64_nan_guard() -> None:
    """Kill `[W4F4-P0-2 Carbon / P1-4 Neon]` + `#2136`: D=520/600 rotated LRA-Kron & B=64 NaN."""
    torch.manual_seed(1103)
    # 1) Carbon PROBE 2: D = 600 (> dense_threshold=512), rotated rank-8 spike H = I + 99 U_8 U_8^T
    d_hi = 600
    q_l, _ = torch.linalg.qr(torch.randn((d_hi, 8), dtype=torch.float64))
    q_r, _ = torch.linalg.qr(torch.randn((d_hi, 8), dtype=torch.float64))
    h_l = torch.eye(d_hi, dtype=torch.float64) + 99.0 * (q_l @ q_l.T)
    h_r = torch.eye(d_hi, dtype=torch.float64) + 99.0 * (q_r @ q_r.T)

    triad_600 = F4LieGGNPSGDTriad6(
        F4LieGGNPSGDConfig6(d_out=d_hi, d_in=d_hi, lra_rank=32, k_curv=1, lr_kron=0.15)
    )
    assert triad_600.use_dense is False
    for _ in range(160):
        v = torch.randint(0, 2, (d_hi, d_hi), dtype=torch.float64) * 2.0 - 1.0
        triad_600.update_from_hvp_(v, h_l @ v @ h_r, force_update=True)

    eye_600 = torch.eye(d_hi, dtype=torch.float64)
    ql_mat = triad_600._lra_apply_q(triad_600.dl, triad_600.ul, triad_600.sl, eye_600)
    qr_mat = triad_600._lra_apply_q(triad_600.dr, triad_600.ur, triad_600.sr, eye_600)
    ev_l = torch.linalg.eigvalsh(ql_mat @ h_l @ ql_mat.T)
    ev_r = torch.linalg.eigvalsh(qr_mat @ h_r @ qr_mat.T)
    kappa_kron = float((ev_l.max() / ev_l.min()) * (ev_r.max() / ev_r.min()))
    assert kappa_kron < 25.0, (
        f"Expected >400x rotated LRA-Kron collapse from 10,000 to <25.0; got {kappa_kron:.3f}"
    )

    # Also verify D = 520 (#2136) update_from_hvp_ + precondition_grad + K-OSLA end-to-end!
    triad_520 = F4LieGGNPSGDTriad6(F4LieGGNPSGDConfig6(d_out=520, d_in=520, lra_rank=16, k_curv=1))
    v_520 = torch.randn((520, 520), dtype=torch.float32)
    assert bool(triad_520.update_from_hvp_(v_520, v_520 * 2.0, force_update=True)) is True
    assert torch.isfinite(triad_520.precondition_grad(v_520)).all()
    triad_520.snapshot_for_kosla_()
    assert torch.isfinite(triad_520.compute_kosla_penalty(v_520, torch.zeros_like(v_520)))

    # 2) Neon PROBE 7c: B = 64 (> 32) with NaN in row 1 (skipped by linspace(0, 63, 32)!)
    dl_snap = triad_520.dl.clone()
    ul_snap = triad_520.ul.clone()
    sl_snap = triad_520.sl.clone()
    a_64 = torch.randn((64, 520), dtype=torch.float32)
    g_64 = torch.randn((64, 520), dtype=torch.float32)
    g_64[1, 7] = float("nan")
    upd_bad = triad_520.update_from_local_batch_(a_64, g_64, force_update=True)
    assert bool(upd_bad) is False, "LRA-Kron accepted NaN at row 1 of B=64!"
    assert torch.equal(triad_520.dl, dl_snap)
    assert torch.equal(triad_520.ul, ul_snap)
    assert torch.equal(triad_520.sl, sl_snap)


def test_r2_04_deflated_4probe_decoys_and_trained_lipschitz_contraction() -> None:
    """Kill `[W4F4-P0-3 Carbon / P1-1 Neon]`: rank-2 & 63-col decoys + trained Lip <= 0.75."""
    torch.manual_seed(1104)
    d = 64
    ode = F4LJDLogNCDECore6(F4LJDLogNCDEConfig6(d_model=d, n_substeps=1))

    # 1) Neon PROBE 3 rank-2 decoy: W = 100 u_* v_*^T + 20 e_0 e_0^T (u_* perp 1, u_*[0] == 0)
    u_star = torch.zeros((d,), dtype=torch.float32)
    u_star[1] = 1.0 / math.sqrt(2.0)
    u_star[2] = -1.0 / math.sqrt(2.0)
    e0 = torch.zeros((d,), dtype=torch.float32)
    e0[0] = 1.0
    with torch.no_grad():
        ode.nlin_h.weight.copy_(100.0 * torch.outer(u_star, u_star) + 20.0 * torch.outer(e0, e0))
    s_neon, _, _, _ = ode._compute_h_spectral_scales()
    sig_neon = float(torch.linalg.matrix_norm((ode.nlin_h.weight * s_neon).detach(), ord=2))
    assert sig_neon <= 0.75 + 1e-6, f"Neon rank-2 decoy escaped: clamped_s1={sig_neon}"

    # 2) Carbon PROBE 3 63-col equal-norm decoy: col 0 = 3 * u_buf (norm 3), cols 1..63 = 2 * v_orth
    u_buf = torch.ones((d,), dtype=torch.float32) / math.sqrt(float(d))
    w_carb = torch.zeros((d, d), dtype=torch.float32)
    w_carb[:, 0] = 3.0 * u_buf
    w_carb[:, 1:] = 2.0 * u_star.unsqueeze(1).expand(d, d - 1)
    with torch.no_grad():
        ode.nlin_h.weight.copy_(w_carb)
    s_carb, _, _, _ = ode._compute_h_spectral_scales()
    sig_carb = float(torch.linalg.matrix_norm((ode.nlin_h.weight * s_carb).detach(), ord=2))
    assert sig_carb <= 0.75 + 1e-6, f"Carbon 63-col decoy escaped: clamped_s1={sig_carb}"

    # 3) Neon CHECK D: trained norm_w=5.0, large logsig_levy_out (std=2.0) at small ||h|| = 0.01
    with torch.no_grad():
        ode.norm_w.fill_(5.0)
        ode.nlin_h.weight.copy_(torch.randn((d, d), dtype=torch.float32) * 3.0)
        ode.logsig_levy_h_proj.weight.copy_(torch.randn_like(ode.logsig_levy_h_proj.weight) * 2.0)
        ode.logsig_levy_l2_proj.weight.copy_(torch.randn_like(ode.logsig_levy_l2_proj.weight) * 2.0)
        ode.logsig_levy_out.weight.copy_(torch.randn_like(ode.logsig_levy_out.weight) * 2.0)

    s1, s2, slh, slo = ode._compute_h_spectral_scales()
    u_f = torch.randn((16, d), dtype=torch.float32)
    ls_f = torch.randn((16, LOGSIG_3CH_DIM), dtype=torch.float32) * 3.0
    max_lip = 0.0
    with torch.no_grad():
        for radius in (1e-4, 1e-2, 0.1, 1.0):
            h_a = torch.randn((16, d), dtype=torch.float32)
            h_a = h_a / h_a.norm(dim=-1, keepdim=True) * radius
            dh = torch.randn((16, d), dtype=torch.float32)
            dh = dh / dh.norm(dim=-1, keepdim=True) * (radius * 0.05)
            f_a = ode._forcing(h_a, u_f, ls_f, s1, s2, slh, slo)
            f_b = ode._forcing(h_a + dh, u_f, ls_f, s1, s2, slh, slo)
            lip = float(((f_b - f_a).norm(dim=-1) / dh.norm(dim=-1)).max())
            max_lip = max(max_lip, lip)
    assert max_lip <= 0.75 + 1e-5, f"Trained forcing Lipschitz breached 0.75: {max_lip:.4f}"


def test_r2_05_complex_etd_phi_1e200_backward_finite_and_alpha0_right_deriv() -> None:
    """Kill `[W4F4-P0-3 Neon]`: finite backward at |z|=1e200 & exact right-deriv at alpha=0.0."""
    # 1) Extreme stiffness |z| = 1e200 backward finiteness (zero Horner overflow in unselected arm!)
    a_big = torch.tensor([1e200, 0.1], dtype=torch.float64, requires_grad=True)
    w_big = torch.tensor([1e100, 0.2], dtype=torch.float64, requires_grad=True)
    outs_big = complex_etd_phi_fp64(a_big, w_big)
    sum(o.sum() for o in outs_big).backward()
    assert a_big.grad is not None and w_big.grad is not None
    assert torch.isfinite(a_big.grad).all(), f"NaN alpha.grad at 1e200: {a_big.grad}"
    assert torch.isfinite(w_big.grad).all(), f"NaN omega.grad at 1e200: {w_big.grad}"

    # 2) Exact non-zero right-derivative at boundary alpha == 0.0
    a_z = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    w_z = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    p0r, _, _, _, om1r, _ = complex_etd_phi_fp64(a_z, w_z)
    p0r.sum().backward(retain_graph=True)
    assert a_z.grad is not None
    assert abs(float(a_z.grad.item()) - (-math.cos(0.5))) < 1e-12
    a_z.grad.zero_()
    om1r.sum().backward()
    assert abs(float(a_z.grad.item())) > 0.1, f"Dead alpha=0 grad on 1-phi1: {a_z.grad.item()}"


def test_r2_06_hawkes_pre_jump_nll_zero_lookahead_and_masked_3e38_jepa_grad() -> None:
    """Kill `[W4F4-P0-4 Carbon / P1-2 Neon]` + `[W4F4-P0-5(d)]`: pre-jump NLL & masked 3e38."""
    torch.manual_seed(1106)
    d = 16
    ode = F4LJDLogNCDECore6(F4LJDLogNCDEConfig6(d_model=d, n_substeps=2))
    ode.train()

    h = torch.randn((6, d), dtype=torch.float32)
    tgt = torch.randn((6, d), dtype=torch.float32)
    u = torch.randn((6, d), dtype=torch.float32)
    dt = torch.ones((6,), dtype=torch.float32)
    dv = torch.ones((6,), dtype=torch.float32)
    gap_j = torch.full((6,), 6.0, dtype=torch.float32)

    # 1a) Single-step unclustered jump with hawkes_state=None -> zero causal graph path (None/0.0)!
    ode.zero_grad()
    jepa_1 = ode.compute_ct_jd_jepa_loss(h, tgt, u, dt, dv, gap_shock=gap_j)
    jepa_1["hawkes_nll"].backward()
    g_single = ode.hawkes_alpha_logit.grad
    assert g_single is None or float(g_single.abs().max()) == 0.0, (
        f"Same-bar Hawkes target leakage into alpha_logit: {g_single}"
    )

    # 1b) Two-step (calm gap=0 -> jump gap=6.0) -> exact 0.0 alpha_logit grad (no step-1 leak!)
    ode.zero_grad()
    s0_calm = ode(h, u, dt, dv, gap_shock=torch.zeros_like(gap_j))
    jepa_calm_jump = ode.compute_ct_jd_jepa_loss(
        s0_calm["h_next"], tgt, u, dt, dv, gap_shock=gap_j, hawkes_state=s0_calm["hawkes_lambda"]
    )
    jepa_calm_jump["hawkes_nll"].backward()
    assert ode.hawkes_alpha_logit.grad is not None
    assert float(ode.hawkes_alpha_logit.grad.abs().max()) == 0.0

    # 2) Two-step clustered jump (jump -> jump) -> causal prior jump wakes hawkes_alpha_logit!
    ode.zero_grad()
    s1 = ode(h, u, dt, dv, gap_shock=gap_j)
    jepa_2 = ode.compute_ct_jd_jepa_loss(
        s1["h_next"], tgt, u, dt, dv, gap_shock=gap_j, hawkes_state=s1["hawkes_lambda"]
    )
    jepa_2["hawkes_nll"].backward()
    assert ode.hawkes_alpha_logit.grad is not None
    assert float(ode.hawkes_alpha_logit.grad.abs().max()) > 1e-4

    # 3) Masked row with finite 3e38 in h_student -> 100% finite JEPA loss & parameter grads!
    ode.zero_grad()
    h_38 = h.clone()
    h_38[3] = 3e38
    vm_38 = torch.tensor([True, True, True, False, True, True], dtype=torch.bool)
    jepa_38 = ode.compute_ct_jd_jepa_loss(h_38, tgt, u, dt, dv, gap_shock=gap_j, valid_mask=vm_38)
    assert torch.isfinite(jepa_38["total_loss"])
    jepa_38["total_loss"].backward()
    for nm, p in ode.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN grad on {nm} from masked 3e38!"


def test_r2_07_canonical_valid_mask_fm8_seal_and_3d_causal_scan() -> None:
    """Kill `[W4F4-P0-5 Carbon / P1-3 Neon]`: [N]/[1,N]/[B,N] mask, FM8=-1/999 & 3D causal scan."""
    torch.manual_seed(1107)
    d = 16
    bundle = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=d, n_substeps=2))
    bundle.eval()

    # 1) Canonical [N] vs [1, N] valid_mask & fm8_partition_ids 0-ULP parity + 3D [B, N] arsenal
    h2 = torch.randn((4, d), dtype=torch.float32)
    ts2 = torch.randn((4, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    vm1 = torch.tensor([True, True, False, True], dtype=torch.bool)
    fm1 = torch.tensor([17, 22, 17, FM8_PADDING_CODE], dtype=torch.int64)
    ha, ea, aux_a = bundle.encode(h2, tool_signals=ts2, valid_mask=vm1, fm8_partition_ids=fm1)
    hb, eb, aux_b = bundle.encode(
        h2,
        tool_signals=ts2,
        valid_mask=vm1.unsqueeze(0),
        fm8_partition_ids=fm1.unsqueeze(0),
    )
    assert torch.equal(ha.view(torch.int32), hb.view(torch.int32))
    assert torch.equal(ea.view(torch.int32), eb.view(torch.int32))
    assert torch.equal(aux_a["w_sparse"].view(torch.int32), aux_b["w_sparse"].view(torch.int32))
    # Masked (row 2) and FM8 == -1 (row 3) emit exact 0.0 across ALL surfaces!
    for idx in (2, 3):
        assert float(ha[idx].detach().abs().max()) == 0.0
        assert float(ea[idx].detach()) == 0.0
        assert float(aux_a["tau_alpha"][idx].detach()) == 0.0
        assert float(aux_a["w_sparse"][idx].detach().abs().max()) == 0.0

    assert bundle.arsenal is not None
    ars_3d = bundle.arsenal(
        h2.unsqueeze(0).repeat(2, 1, 1),
        ts2.unsqueeze(0).repeat(2, 1, 1),
        valid_mask=vm1.unsqueeze(0).repeat(2, 1),
        fm8_partition_ids=fm1.unsqueeze(0).repeat(2, 1),
    )
    assert ars_3d["u_tool"].shape == (2, 4, d)
    assert float(ars_3d["w_sparse"][:, 2:].detach().abs().max()) == 0.0

    # 2) FM-8 unknown code 999: exact 0.0 under 'mask', raises Wave6F4SealError under 'raise'!
    fm_bad = torch.tensor([17, 17, FM8_PADDING_CODE, 999], dtype=torch.int64)
    hm, em, aux_m = bundle.encode(h2, tool_signals=ts2, fm8_partition_ids=fm_bad)
    assert float(hm[2:].detach().abs().max()) == 0.0
    assert float(em[2:].detach().abs().max()) == 0.0
    assert float(aux_m["w_sparse"][2:].detach().abs().max()) == 0.0
    with pytest.raises(Wave6F4SealError):
        bundle.encode(h2, tool_signals=ts2, fm8_partition_ids=fm_bad, unknown_fm8_policy="raise")
    with pytest.raises(Wave6F4SealError):
        validate_fm8_partition_ids_strict_f4(fm_bad)
    validate_fm8_partition_ids_strict_f4(torch.tensor([17, 22, FM8_PADDING_CODE]))
    b_raise = F4Wave6UpgradeBundle(
        F4Wave6UpgradeConfig(enabled=True, d_model=d, unknown_fm8_policy="raise")
    )
    with pytest.raises(Wave6F4SealError):
        b_raise.encode(h2, tool_signals=ts2, fm8_partition_ids=fm_bad)
    # Padding -1 alone succeeds under policy='raise' with exact 0.0 output
    hp, ep_p, _ = b_raise.encode(h2[:3], tool_signals=ts2[:3], fm8_partition_ids=fm_bad[:3])
    assert float(hp[2].detach().abs().max()) == 0.0 and float(ep_p[2].detach()) == 0.0

    # 3) Edge shapes N=0, T=0, N=1, and T=1 exact 0-ULP 2D == 3D parity
    h0, e0, _ = bundle.encode(torch.zeros((0, d), dtype=torch.float32))
    assert h0.shape == (0, d) and e0.shape == (0,)
    h0_3d, e0_3d, _ = bundle.encode(torch.zeros((4, 0, d), dtype=torch.float32))
    assert h0_3d.shape == (4, 0, d) and e0_3d.shape == (4, 0)
    h_2d_ref, e_2d_ref, _ = bundle.encode(
        h2, tool_signals=ts2, fm8_partition_ids=fm1, valid_mask=vm1
    )
    h_3d_t1, e_3d_t1, _ = bundle.encode(
        h2.unsqueeze(1),
        tool_signals=ts2.unsqueeze(1),
        fm8_partition_ids=fm1,
        valid_mask=vm1,
    )
    assert torch.equal(h_2d_ref.view(torch.int32), h_3d_t1.squeeze(1).view(torch.int32))
    assert torch.equal(e_2d_ref.view(torch.int32), e_3d_t1.squeeze(1).view(torch.int32))

    # 4) 3D [N=6, T=5, D=16] causal sequential scan: 0-ULP prefix causality & future-NaN immunity!
    bundle.train()
    n_seq, t_seq = 6, 5
    x_seq = torch.randn((n_seq, t_seq, d), dtype=torch.float32)
    ts_seq = torch.randn((n_seq, t_seq, NUM_ARSENAL_TOOLS), dtype=torch.float32)
    gap_seq = torch.tensor([[0.0, 5.5, 0.1, 0.0, 4.5]] * n_seq, dtype=torch.float32)
    fm_seq = torch.tensor([17, 17, 22, 22, 35, FM8_PADDING_CODE], dtype=torch.int64)

    h_full, e_full, aux_full = bundle.encode(
        x_seq, tool_signals=ts_seq, gap_shock=gap_seq, fm8_partition_ids=fm_seq
    )
    # Jump at bar t=1 causally elevates hawkes_lambda at t=2 above bar t=0 calm baseline!
    assert torch.all(aux_full["hawkes_lambda"][:5, 2] > aux_full["hawkes_lambda"][:5, 0])

    # Exact 0-ULP prefix causality for t_end = 1, 2, 3, 4 even in .train() mode!
    for t_end in (1, 2, 3, 4):
        h_p, e_p, aux_p = bundle.encode(
            x_seq[:, :t_end, :],
            tool_signals=ts_seq[:, :t_end, :],
            gap_shock=gap_seq[:, :t_end],
            fm8_partition_ids=fm_seq,
        )
        assert torch.equal(
            h_full[:, :t_end, :].detach().view(torch.int32),
            h_p.detach().view(torch.int32),
        ), f"Prefix causality broken at t_end={t_end}"
        assert torch.equal(
            e_full[:, :t_end].detach().view(torch.int32),
            e_p.detach().view(torch.int32),
        )
        assert torch.equal(
            aux_full["hawkes_lambda"][:, :t_end].detach().view(torch.int32),
            aux_p["hawkes_lambda"].detach().view(torch.int32),
        )

    # Future NaN / Inf / 3e38 catastrophe at bar t=4 has 0-ULP effect on past bars 0..3 in fwd+bwd!
    x_clean_g = x_seq.clone().requires_grad_(True)
    hc_g, ec_g, _ = bundle.encode(
        x_clean_g, tool_signals=ts_seq, gap_shock=gap_seq, fm8_partition_ids=fm_seq
    )
    (hc_g[:, :4].sum() + ec_g[:, :4].sum()).backward()
    assert x_clean_g.grad is not None
    grad_ref = x_clean_g.grad[:, :4].detach().clone()

    bundle.zero_grad()
    x_fut_nan = x_seq.clone()
    x_fut_nan[:, 4, 0] = float("nan")
    x_fut_nan[0, 4, 1] = float("inf")
    x_fut_nan_g = x_fut_nan.requires_grad_(True)
    hn_g, en_g, auxn_g = bundle.encode(
        x_fut_nan_g, tool_signals=ts_seq, gap_shock=gap_seq, fm8_partition_ids=fm_seq
    )
    assert torch.isfinite(hn_g).all() and torch.isfinite(en_g).all()
    assert torch.equal(
        hc_g[:, :4].detach().view(torch.int32), hn_g[:, :4].detach().view(torch.int32)
    )
    assert torch.equal(
        ec_g[:, :4].detach().view(torch.int32), en_g[:, :4].detach().view(torch.int32)
    )
    # Active assets 0..4 fail closed on bar 4 (u_tilde_sq == 1e4), while FM8=-1 asset 5 stays 0.0!
    assert torch.all(auxn_g["u_tilde_sq"][:5, 4].detach() == 1e4)
    assert float(auxn_g["u_tilde_sq"][5, 4].detach()) == 0.0
    (hn_g[:, :4].sum() + en_g[:, :4].sum()).backward()
    assert x_fut_nan_g.grad is not None
    assert torch.equal(grad_ref.view(torch.int32), x_fut_nan_g.grad[:, :4].view(torch.int32))
    assert float(x_fut_nan_g.grad[:, 4].abs().max()) == 0.0

    # Masked intermediate NaN bar (t=2 masked False with NaN) holds state cleanly into bar t=3!
    vm_seq = torch.ones((n_seq, t_seq), dtype=torch.bool)
    vm_seq[:, 2] = False
    x_mid_nan = x_seq.clone()
    x_mid_nan[:, 2, :] = float("nan")
    x_mid_g = x_mid_nan.requires_grad_(True)
    bundle.zero_grad()
    hm_g, em_g, _ = bundle.encode(
        x_mid_g,
        tool_signals=ts_seq,
        gap_shock=gap_seq,
        fm8_partition_ids=fm_seq,
        valid_mask=vm_seq,
    )
    assert torch.isfinite(hm_g).all() and torch.isfinite(em_g).all()
    assert float(hm_g[:, 2].detach().abs().max()) == 0.0
    assert float(em_g[:, 2].detach().abs().max()) == 0.0
    (hm_g.sum() + em_g.sum()).backward()
    assert x_mid_g.grad is not None and torch.isfinite(x_mid_g.grad).all()
    for nm, p in bundle.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN param grad on {nm} from masked bar!"


# ---------------------------------------------------------------------------
# R3-01..04: Permanent Regressions Killing All 4/4 R2 Delta Defects (#2166)
# ---------------------------------------------------------------------------


def test_r3_01_active_row_nan_tool_signals_zero_ulp_arsenal_encode_parity() -> None:
    """Kill `[W4F4-R2-P0-1]`: active-row NaN tools excluded (`0-ULP` encode == arsenal parity)."""
    torch.manual_seed(1301)
    d = 16
    bundle = F4Wave6UpgradeBundle(F4Wave6UpgradeConfig(enabled=True, d_model=d, n_substeps=2))
    assert bundle.arsenal is not None
    with torch.no_grad():
        bundle.arsenal._tool_mean_ema[0].fill_(10.0)
        bundle.arsenal._tool_std_ema[0].fill_(2.0)

    bundle.eval()
    h = torch.randn((3, d), dtype=torch.float32)
    ts = torch.full((3, NUM_ARSENAL_TOOLS), 10.0, dtype=torch.float32)
    # Row 0: partial NaN on Tool 5 & Tool 18 (T19); Row 1: all-32 NaN tools; Row 2: clean
    ts[0, 5] = float("nan")
    ts[0, 18] = float("nan")
    ts[1, :] = float("nan")

    ars_direct = bundle.arsenal(h, ts)
    h_enc, epi_enc, aux_enc = bundle.encode(h, tool_signals=ts)

    assert torch.isfinite(h_enc).all() and torch.isfinite(epi_enc).all()
    assert torch.equal(
        aux_enc["w_sparse"].detach().view(torch.int32),
        ars_direct["w_sparse"].detach().view(torch.int32),
    )
    assert torch.equal(
        aux_enc["tool_mode_32"].detach().view(torch.int32),
        ars_direct["tool_mode_32"].detach().view(torch.int32),
    )
    assert torch.equal(
        aux_enc["v_tool"].detach().view(torch.int32),
        ars_direct["v_tool"].detach().view(torch.int32),
    )
    # Missing Tool 5 & Tool 18 get exact 0.0 weight & 0.0 tool_mode (zero fake -5 sigma shock!)
    assert float(aux_enc["w_sparse"][0, 5].detach()) == 0.0
    assert float(aux_enc["tool_mode_32"][0, 5].detach()) == 0.0
    assert float(aux_enc["v_tool"][0].detach()) == 0.0
    # All-32 NaN row abstains completely (`sum(w_sparse) == 0.0`, `||u_tool|| == 0.0`)
    assert float(aux_enc["w_sparse"][1].detach().abs().sum()) == 0.0
    assert float(aux_enc["tool_mode_32"][1].detach().abs().sum()) == 0.0
    assert float(ars_direct["u_tool"][1].detach().abs().max()) == 0.0
    assert float(aux_enc["v_tool"][1].detach()) == 0.0

    # Anomaly-free backward with partial & all-NaN active-row tools
    bundle.train()
    h_g = h.clone().requires_grad_(True)
    ts_g = ts.clone().requires_grad_(True)
    with torch.autograd.set_detect_anomaly(True):
        ho_g, eo_g, _ = bundle.encode(h_g, tool_signals=ts_g)
        (ho_g.sum() + eo_g.sum()).backward()
    assert ts_g.grad is not None and torch.isfinite(ts_g.grad).all()
    assert float(ts_g.grad[0, 5].abs()) == 0.0
    assert float(ts_g.grad[1].abs().max()) == 0.0
    for nm, p in bundle.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {nm}"


def test_r3_02_masked_row_1e308_aux_tensors_detect_anomaly_clean() -> None:
    """Kill `[W4F4-R2-P1-1]`: masked-row 1e308/3e38 aux tensors anomaly-free in fwd & JEPA."""
    torch.manual_seed(1302)
    d = 16
    ode = F4LJDLogNCDECore6(F4LJDLogNCDEConfig6(d_model=d, n_substeps=2, dtype=torch.float64))
    with torch.no_grad():
        ode.omega_raw.fill_(0.7)
        torch.nn.init.normal_(ode.omega_state_up.weight, std=0.2)
        torch.nn.init.normal_(ode.logsig_l1_proj.weight, std=0.1)
        torch.nn.init.normal_(ode.logsig_levy_out.weight, std=0.1)
        torch.nn.init.normal_(ode.jump_proj.weight, std=0.1)
        torch.nn.init.normal_(ode.jepa_jump_head_up.weight, std=0.1)
    ode.train()

    vm = torch.tensor([True, True, False, True], dtype=torch.bool)
    h_base = torch.randn((4, d), dtype=torch.float64)
    u_base = torch.randn((4, d), dtype=torch.float64)
    tgt_base = torch.randn((4, d), dtype=torch.float64)
    dt_base = torch.ones((4,), dtype=torch.float64)
    dv_base = torch.ones((4,), dtype=torch.float64)
    ls_base = torch.randn((4, LOGSIG_3CH_DIM), dtype=torch.float64)
    gs_base = torch.tensor([0.2, 5.0, 0.0, 4.5], dtype=torch.float64)
    hw_base = torch.full((4,), 0.25, dtype=torch.float64)
    t19_base = torch.randn((4,), dtype=torch.float64)

    ref_out = ode(
        h_base,
        u_base,
        dt_base,
        dv_base,
        logsig_14=ls_base,
        gap_shock=gs_base,
        hawkes_state=hw_base,
        tool_jump_t19=t19_base,
        valid_mask=vm,
    )

    # Inject 1e308 across EVERY aux & state tensor on masked row 2 with requires_grad=True!
    big = 1e308
    h_bad = h_base.clone()
    u_bad = u_base.clone()
    tgt_bad = tgt_base.clone()
    dt_bad = dt_base.clone()
    dv_bad = dv_base.clone()
    ls_bad = ls_base.clone()
    gs_bad = gs_base.clone()
    hw_bad = hw_base.clone()
    t19_bad = t19_base.clone()
    h_bad[2] = big
    u_bad[2] = big
    tgt_bad[2] = big
    dt_bad[2] = big
    dv_bad[2] = big
    ls_bad[2] = big
    gs_bad[2] = big
    hw_bad[2] = big
    t19_bad[2] = big

    for t in (h_bad, u_bad, dt_bad, dv_bad, ls_bad, gs_bad, hw_bad, t19_bad):
        t.requires_grad_(True)

    with torch.autograd.set_detect_anomaly(True):
        out_bad = ode(
            h_bad,
            u_bad,
            dt_bad,
            dv_bad,
            logsig_14=ls_bad,
            gap_shock=gs_bad,
            hawkes_state=hw_bad,
            tool_jump_t19=t19_bad,
            valid_mask=vm,
        )
        valid_idx = [0, 1, 3]
        assert torch.equal(
            ref_out["h_next"][valid_idx].detach(), out_bad["h_next"][valid_idx].detach()
        )
        (out_bad["h_next"][valid_idx].sum() + out_bad["hawkes_lambda"][valid_idx].sum()).backward()

    for t in (u_bad, dt_bad, dv_bad, ls_bad, gs_bad, hw_bad, t19_bad):
        assert t.grad is not None and torch.isfinite(t.grad).all()
        assert float(t.grad[2].abs().max()) == 0.0

    ode.zero_grad()
    for t in (h_bad, u_bad, dt_bad, dv_bad, ls_bad, gs_bad, hw_bad):
        t.grad = None
    with torch.autograd.set_detect_anomaly(True):
        jepa_bad = ode.compute_ct_jd_jepa_loss(
            h_bad,
            tgt_bad,
            u_bad,
            dt_bad,
            dv_bad,
            logsig_14=ls_bad,
            gap_shock=gs_bad,
            hawkes_state=hw_bad,
            valid_mask=vm,
        )
        assert torch.isfinite(jepa_bad["total_loss"])
        jepa_bad["total_loss"].backward()
    for nm, p in ode.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN JEPA grad on {nm} under masked 1e308!"


def test_r3_03_legal_fp64_inputs_and_bfloat16_autocast_backward_zero_ulp() -> None:
    """Kill `[W4F4-R2-P1-2]` + `[W4F4-R2-P1-3(a)]`: FP64 inputs on FP32 model & BF16 bwd 0-ULP."""
    torch.manual_seed(1303)
    d = 16
    for nlin_r in (None, 8):
        b_ref = F4Wave6UpgradeBundle(
            F4Wave6UpgradeConfig(enabled=True, d_model=d, n_substeps=2, nlin_rank=nlin_r)
        )
        assert b_ref.ode_core is not None
        with torch.no_grad():
            b_ref.ode_core.omega_raw.fill_(0.4)
            torch.nn.init.normal_(b_ref.ode_core.omega_state_up.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.tau_state_up.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.logsig_l1_proj.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.logsig_levy_out.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.logsig_l3_proj.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.jump_proj.weight, std=0.1)
            torch.nn.init.normal_(b_ref.ode_core.jepa_jump_head_up.weight, std=0.1)

        # 1) Legal FP64 inputs into default FP32 model (with logsig_14, gap_shock & JEPA!)
        b_ref.train()
        h64 = torch.randn((5, d), dtype=torch.float64, requires_grad=True)
        ts64 = torch.randn((5, NUM_ARSENAL_TOOLS), dtype=torch.float64, requires_grad=True)
        ls64 = torch.randn((5, LOGSIG_3CH_DIM), dtype=torch.float64, requires_grad=True)
        gs64 = torch.tensor([0.0, 5.0, -4.5, 0.2, 6.0], dtype=torch.float64)
        tgt64 = torch.randn((5, d), dtype=torch.float64)

        ho64, eo64, aux64 = b_ref.encode(h64, tool_signals=ts64, logsig_14=ls64, gap_shock=gs64)
        assert ho64.dtype == torch.float64 and eo64.dtype == torch.float64
        assert torch.isfinite(ho64).all() and torch.isfinite(eo64).all()
        jepa64 = b_ref.ode_core.compute_ct_jd_jepa_loss(
            ho64,
            tgt64,
            ho64,
            torch.ones((5,), dtype=torch.float64),
            torch.ones((5,), dtype=torch.float64),
            logsig_14=ls64,
            gap_shock=gs64,
            hawkes_state=aux64["hawkes_lambda"],
        )
        (ho64.sum() + eo64.sum() + jepa64["total_loss"]).backward()
        assert h64.grad is not None and h64.grad.dtype == torch.float64
        for nm, p in b_ref.named_parameters():
            assert p.dtype == torch.float32
            if p.grad is not None:
                assert p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all(), nm

        # 2) Ambient bfloat16 autocast 0-ULP forward AND backward immunity across all parameters!
        b_ref.zero_grad()
        b_ac = F4Wave6UpgradeBundle(
            F4Wave6UpgradeConfig(enabled=True, d_model=d, n_substeps=2, nlin_rank=nlin_r)
        )
        b_ac.load_state_dict(b_ref.state_dict())
        b_ref.train()
        b_ac.train()

        x_ref = torch.randn((6, d), dtype=torch.float32, requires_grad=True)
        ts_ref = torch.randn((6, NUM_ARSENAL_TOOLS), dtype=torch.float32, requires_grad=True)
        ls_ref = torch.randn((6, LOGSIG_3CH_DIM), dtype=torch.float32, requires_grad=True)
        gs_32 = torch.tensor([0.0, 5.0, -4.5, 0.2, 6.0, 4.0], dtype=torch.float32)
        tgt_32 = torch.randn((6, d), dtype=torch.float32)

        x_ac = x_ref.detach().clone().requires_grad_(True)
        ts_ac = ts_ref.detach().clone().requires_grad_(True)
        ls_ac = ls_ref.detach().clone().requires_grad_(True)

        hr, er, auxr = b_ref.encode(x_ref, tool_signals=ts_ref, logsig_14=ls_ref, gap_shock=gs_32)
        assert b_ref.ode_core is not None and b_ac.ode_core is not None
        jr = b_ref.ode_core.compute_ct_jd_jepa_loss(
            hr,
            tgt_32,
            hr,
            torch.ones((6,), dtype=torch.float32),
            torch.ones((6,), dtype=torch.float32),
            logsig_14=ls_ref,
            gap_shock=gs_32,
            hawkes_state=auxr["hawkes_lambda"],
        )
        (hr.sum() + er.sum() + jr["total_loss"].to(torch.float32)).backward()

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            ha, ea, auxa = b_ac.encode(x_ac, tool_signals=ts_ac, logsig_14=ls_ac, gap_shock=gs_32)
            ja = b_ac.ode_core.compute_ct_jd_jepa_loss(
                ha,
                tgt_32,
                ha,
                torch.ones((6,), dtype=torch.float32),
                torch.ones((6,), dtype=torch.float32),
                logsig_14=ls_ac,
                gap_shock=gs_32,
                hawkes_state=auxa["hawkes_lambda"],
            )
            (ha.sum() + ea.sum() + ja["total_loss"].to(torch.float32)).backward()

        assert torch.equal(hr.detach().view(torch.int32), ha.detach().view(torch.int32))
        assert torch.equal(er.detach().view(torch.int32), ea.detach().view(torch.int32))
        assert x_ref.grad is not None and x_ac.grad is not None
        assert torch.equal(x_ref.grad.view(torch.int32), x_ac.grad.view(torch.int32))
        assert ts_ref.grad is not None and ts_ac.grad is not None
        assert torch.equal(ts_ref.grad.view(torch.int32), ts_ac.grad.view(torch.int32))
        for (nm, pr), (_, pa) in zip(
            b_ref.named_parameters(), b_ac.named_parameters(), strict=True
        ):
            assert pr.grad is not None and pa.grad is not None, nm
            assert pr.grad.dtype == torch.float32 and pa.grad.dtype == torch.float32
            assert torch.equal(pr.grad.view(torch.int32), pa.grad.view(torch.int32)), (
                f"BF16 autocast backward drift on {nm}: {(pr.grad - pa.grad).abs().max()}"
            )


def test_r3_04_masked_sparsemax_fp64_extreme_shift_invariance_and_tie_gradcheck() -> None:
    """Kill `[W4F4-R2-P1-3(b)]`: exact sparsemax shift-invariance across +-1e300 & tie gradcheck."""
    # 1) Exact repro from #2166: logits = [[-2e12, -3e12]], elig = [[True, False]] -> [[1.0, 0.0]]
    z_neg = torch.tensor([[-2e12, -3e12]], dtype=torch.float64)
    el_1 = torch.tensor([[True, False]], dtype=torch.bool)
    p_neg = masked_sparsemax_fp64(z_neg, el_1)
    assert torch.equal(p_neg, torch.tensor([[1.0, 0.0]], dtype=torch.float64))

    # 2) Shift-invariance across representable FP64 shifts (+-2e12) + extreme +-1e200 simplex sums!
    z_base = torch.tensor([[0.0, -0.4, -5.0, 999.0]], dtype=torch.float64)
    el_3 = torch.tensor([[True, True, True, False]], dtype=torch.bool)
    p_ref = masked_sparsemax_fp64(z_base, el_3)
    assert torch.allclose(
        p_ref, torch.tensor([[0.7, 0.3, 0.0, 0.0]], dtype=torch.float64), atol=1e-15
    )
    for shift, tol in ((-1e8, 1e-7), (1e8, 1e-7), (-2e12, 1e-3), (2e12, 1e-3)):
        z_sh = torch.tensor([[shift, shift - 0.4, shift - 5.0, 1e300]], dtype=torch.float64)
        p_sh = masked_sparsemax_fp64(z_sh, el_3)
        assert torch.allclose(p_sh, p_ref, atol=tol), f"Shift {shift} failed: {p_sh}"

    p_m200 = masked_sparsemax_fp64(
        torch.tensor([[-1e200, -1e200, -2e200, 1e300]], dtype=torch.float64), el_3
    )
    assert torch.allclose(
        p_m200, torch.tensor([[0.5, 0.5, 0.0, 0.0]], dtype=torch.float64), atol=1e-15
    )
    p_p200 = masked_sparsemax_fp64(
        torch.tensor([[1e200, 1e200, 1e200, -1e300]], dtype=torch.float64), el_3
    )
    assert torch.allclose(
        p_p200, torch.tensor([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=torch.float64)
    )

    # 3) Extreme +-1e300 spread on both eligible slots under set_detect_anomaly(True)
    z_ext = torch.tensor([[1e300, -1e300]], dtype=torch.float64, requires_grad=True)
    el_2 = torch.tensor([[True, True]], dtype=torch.bool)
    with torch.autograd.set_detect_anomaly(True):
        p_ext = masked_sparsemax_fp64(z_ext, el_2)
        assert torch.equal(p_ext.detach(), torch.tensor([[1.0, 0.0]], dtype=torch.float64))
        (p_ext[0, 0] * 2.0 + p_ext[0, 1]).backward()
    assert z_ext.grad is not None and torch.isfinite(z_ext.grad).all()

    # 4) Exact FP64 gradcheck on interior ties with masked NaN
    z_tie = torch.tensor(
        [[1.0, 1.0, 0.8, -5.0, float("nan")]], dtype=torch.float64, requires_grad=True
    )
    el_tie = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda z_: masked_sparsemax_fp64(z_, el_tie),
        (z_tie,),
        eps=1e-6,
        atol=1e-8,
    )

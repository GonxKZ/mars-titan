#!/usr/bin/env python3
"""Hostile & Property Verification Suite for Wave 4E Neural Iterated-CVaR + Cal-QL + IFT KKT RL."""

from __future__ import annotations

import ast
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.v15.rl_worlds import (
    wave4c_native_cpp20_bridge as w4cb,
)
from mars_titan.v15.rl_worlds import (
    wave4e_neural_cvar_calql_5family_rl as w4e,
)

PROD_PATH = Path(w4e.__file__).resolve()
TEST_PATH = Path(__file__).resolve()

_BANNED_CLOUD_PATTERNS = (
    "col" + "ab.research",
    "google." + "co" + "lab",
    "drive." + "mount",
    "a1" + "00-sxm4",
)


class _DummyBackbone(nn.Module):
    def __init__(
        self,
        *,
        family: str | None = None,
        family_id: str | None = None,
        bad_buf_fp16: bool = False,
    ) -> None:
        super().__init__()
        if family is not None:
            self.family = family
        if family_id is not None:
            self.family_id = family_id
        self.lin = nn.Linear(8, 8)
        buf = torch.zeros(4, dtype=torch.float16 if bad_buf_fp16 else torch.float32)
        self.register_buffer("state_buf", buf)


def test_00_static_hygiene_pins_and_5_z3_theorems() -> None:
    """Verify 0 bare asserts, 0 forbidden ops/tokens, `#1598+#1614` pins, and `5/5` Z3 theorems."""
    src = PROD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == []
    for forbidden in ("scatter_add_", "index_add_", "torch.float16", "torch.bfloat16"):
        assert forbidden not in src

    for fpath in (PROD_PATH, TEST_PATH):
        lower = fpath.read_text(encoding="utf-8").lower()
        for pat in _BANNED_CLOUD_PATTERNS:
            assert pat not in lower

    pins = w4e.verify_wave4e_upstream_pins()
    assert len(pins) == 4
    assert all(rec["verified"] is True for rec in pins.values())

    tmp = Path(tempfile.mkdtemp(prefix="w4e_pin_")).resolve()
    try:
        rel_cpp = w4e.PINNED_W4E_UPSTREAM["wave4c_native_cpp20_accel"][0]
        tampered = tmp / rel_cpp
        tampered.parent.mkdir(parents=True, exist_ok=True)
        tampered.write_text("// tampered\n", encoding="utf-8")
        with pytest.raises(w4e.Wave4EIntegrityError, match="FROZEN_PIN_MISMATCH"):
            w4e.verify_wave4e_upstream_pins(
                scratch_dir=tmp,
                expected_pins={
                    "wave4c_native_cpp20_accel": w4e.PINNED_W4E_UPSTREAM[
                        "wave4c_native_cpp20_accel"
                    ]
                },
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    z3_res = w4e.verify_wave4e_z3_theorems()
    assert len(z3_res) == 5
    for rec in z3_res.values():
        assert rec["witness_sat"] is True and rec["negation_unsat"] is True


def test_01_seals_31_firewall_temporal_bridge_fm8_419_and_1934() -> None:
    """Verify 31/31 firewall attacks, Reserve bridging, canonical FM-8, #419, and #1934."""
    hostile_paths = (
        "data/res\u200berve.parquet",
        "data/train\x01.parquet",
        "data/bad\x00.parquet",
        "data/\u00e9val.parquet",
        "data/%" + "25" * 19 + "6d.parquet",
        "data/" + "%25" * 20 + "6d.parquet",
        "../../secret/train.parquet",
        "data/2021eval.parquet",
        "data/2021evalv2.parquet",
        "data/./train.parquet",
        "data/eval1.parquet",
        "data/2007reserve.parquet",
        "data/reserve2.parquet",
        "data/2024holdout.parquet",
        "data/holdout1.parquet",
        "data/mode_b/panel.npz",
        "data/scaler-train.json",
        "data/preds-eval.parquet",
        "data/finra_short.parquet",
        "data/finra_cnms.parquet",
        "data/price-raw.parquet",
        "data/price_raw.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/quantmind_v1.parquet",
        "data/post-2020.npz",
        "data/post_2023.parquet",
        "data/post_2024.parquet",
        "data/intraday_10tf.parquet",
        "data/omni_5fam.npz",
        "data/eval/foo.npz",
    )
    assert len(hostile_paths) == 33
    for hp in hostile_paths:
        with pytest.raises(w4e.Wave4ESealError):
            w4e.validate_mode_a_source_path_4e(hp)
    for clean_p in ("data/us_10yr_daily.parquet", "scratch/real_oos_phase23_panels/US_F1.npz"):
        assert w4e.validate_mode_a_source_path_4e(clean_p) == clean_p

    # Scalar & 1D Mode-A seals + Reserve bridging
    assert w4e.validate_mode_a_day_scalar_4e(-16071) == -16071
    assert w4e.validate_mode_a_day_scalar_4e(18627) == 18627
    for bad_d in (-16072, 13149, 13500, 14609, 18628, 19723):
        with pytest.raises(w4e.Wave4ETemporalSealError):
            w4e.validate_mode_a_day_scalar_4e(bad_d)
    for bad_seq in (
        np.asarray([-16072, 0], dtype=np.int64),
        np.asarray([13148, 13149], dtype=np.int64),
        np.asarray([13148, 14610], dtype=np.int64),
        np.concatenate(
            [np.arange(13120, 13149, dtype=np.int64), np.arange(14610, 14640, dtype=np.int64)]
        ),
        np.asarray([18627, 18628], dtype=np.int64),
        np.asarray([18600, 19725], dtype=np.int64),
    ):
        with pytest.raises(w4e.Wave4ETemporalSealError):
            w4e.validate_mode_a_days_1d_4e(bad_seq)

    # Canonical FM-8
    assert w4e.FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)
    w4e.validate_fm8_domain_ids_4e(np.asarray([17, 22, 23], dtype=np.int64), domain="US")
    w4e.validate_fm8_domain_ids_4e(np.asarray([35, 38, 39], dtype=np.int64), domain="CN")
    w4e.validate_fm8_domain_ids_4e(np.asarray([52, 53], dtype=np.int64), domain="CRYPTO")
    for bad_fm8 in ([19], [999], [-2], [0]):
        with pytest.raises(w4e.Wave4ESealError):
            w4e.validate_fm8_domain_ids_4e(np.asarray(bad_fm8, dtype=np.int64))

    # Config __post_init__ self-validation
    with pytest.raises(w4e.Wave4ESealError):
        w4e.Wave4EConfig(family="F6")  # type: ignore[arg-type]
    with pytest.raises(w4e.Wave4EContractError):
        w4e.Wave4EConfig(dd_soft_threshold=0.25, dd_hard_threshold=0.10)
    with pytest.raises(w4e.Wave4EContractError):
        w4e.Wave4EConfig(enabled=1)  # type: ignore[arg-type]

    # #419 attach checks BOTH model.family AND model.family_id + #1934 checks buffers too!
    cfg_f1 = w4e.Wave4EConfig(family="F1", domain="US", enabled=False)
    with pytest.raises(w4e.Wave4ESealError):
        w4e.attach_wave4e_neural_rl(_DummyBackbone(family="F2"), cfg_f1)
    with pytest.raises(w4e.Wave4ESealError):
        w4e.attach_wave4e_neural_rl(_DummyBackbone(family_id="F3"), cfg_f1)
    with pytest.raises(w4e.Wave4ESealError):
        w4e.attach_wave4e_neural_rl(_DummyBackbone(family="F1", family_id="F2"), cfg_f1)
    with pytest.raises(w4e.Wave4EPrecisionError):
        w4e.attach_wave4e_neural_rl(_DummyBackbone(family="F1", bad_buf_fp16=True), cfg_f1)

    # All public __all__ scoring functions MUST reject fp16 & bf16 (#1934)
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(w4e.Wave4EPrecisionError):
            w4e.iterated_cvar_from_quantiles_fp64(torch.zeros(2, 5, dtype=bad_dt))
        with pytest.raises(w4e.Wave4EPrecisionError):
            w4e.quantile_huber_loss_fp64(
                torch.zeros(2, 5, dtype=bad_dt), torch.zeros(2, 5, dtype=torch.float32)
            )
        with pytest.raises(w4e.Wave4EPrecisionError):
            w4e.cal_ql_conservative_loss_fp64(
                torch.zeros(2, 3, dtype=bad_dt),
                torch.zeros(2, dtype=torch.float32),
                torch.zeros(2, dtype=torch.float32),
            )
        with pytest.raises(w4e.Wave4EPrecisionError):
            w4e.sign_preserving_residual_add(
                torch.zeros(2, dtype=bad_dt), torch.zeros(2, dtype=torch.float32)
            )


def test_02_differentiable_kkt_ift_gradcheck_cpp20_parity_and_slater_extremes() -> None:
    """Verify exact IFT Jacobian vs FP64 central finite diffs, C++20 parity, and DN Slater."""
    # 1. Exact IFT analytical Jacobian vs FP64 central finite differences across active regimes
    torch.manual_seed(7)
    b, n = 4, 8
    r_base = torch.tensor(
        [
            [0.03, 0.015, -0.02, -0.025, 0.01, -0.012, 0.004, -0.008],
            [0.08, 0.06, -0.07, -0.05, 0.04, -0.03, 0.02, -0.025],
            [0.05, 0.03, 0.02, 0.01, -0.01, -0.02, 0.04, 0.015],
            [0.09, 0.07, 0.06, 0.04, 0.03, 0.02, 0.01, 0.005],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    h_diag = torch.full((b, n), 0.5, dtype=torch.float64)
    w_prev = torch.zeros((b, n), dtype=torch.float64)
    c1 = torch.full((b, n), 0.001, dtype=torch.float64)
    lo = torch.tensor([[-0.2] * n, [-0.2] * n, [0.0] * n, [0.0] * n], dtype=torch.float64)
    hi = torch.full((b, n), 0.2, dtype=torch.float64)
    frozen = torch.zeros((b, n), dtype=torch.bool)
    eff_cap = torch.tensor([1.0, 0.16, 1.0, 0.25], dtype=torch.float64, requires_grad=True)
    is_dn = torch.tensor([True, True, False, False], dtype=torch.bool)
    probe = torch.linspace(-1.0, 1.3, n, dtype=torch.float64).unsqueeze(0).expand(b, n)

    w_star, nu_s, mu_s = w4e.differentiable_kkt_projection_4e(
        r_base, h_diag, w_prev, c1, lo, hi, frozen, eff_cap, is_dn
    )
    loss = torch.sum(w_star * probe)
    loss.backward()
    grad_ift = r_base.grad.detach().clone()  # type: ignore[union-attr]
    cap_grad_ift = eff_cap.grad.detach().clone()  # type: ignore[union-attr]

    # Central finite differences in FP64 for BOTH r_base AND eff_cap (`[W4E-P0-01]`)
    eps = 1e-6
    grad_fd = torch.zeros_like(grad_ift)
    cap_grad_fd = torch.zeros_like(cap_grad_ift)
    with torch.no_grad():
        for i in range(b):
            for j in range(n):
                rp = r_base.detach().clone()
                rm = r_base.detach().clone()
                rp[i, j] += eps
                rm[i, j] -= eps
                wp_o, _, _ = w4e.differentiable_kkt_projection_4e(
                    rp, h_diag, w_prev, c1, lo, hi, frozen, eff_cap.detach(), is_dn
                )
                wm_o, _, _ = w4e.differentiable_kkt_projection_4e(
                    rm, h_diag, w_prev, c1, lo, hi, frozen, eff_cap.detach(), is_dn
                )
                grad_fd[i, j] = (torch.sum(wp_o * probe) - torch.sum(wm_o * probe)) / (2.0 * eps)
            cp = eff_cap.detach().clone()
            cm = eff_cap.detach().clone()
            cp[i] += eps
            cm[i] -= eps
            wcp, _, _ = w4e.differentiable_kkt_projection_4e(
                r_base.detach(), h_diag, w_prev, c1, lo, hi, frozen, cp, is_dn
            )
            wcm, _, _ = w4e.differentiable_kkt_projection_4e(
                r_base.detach(), h_diag, w_prev, c1, lo, hi, frozen, cm, is_dn
            )
            cap_grad_fd[i] = (torch.sum(wcp * probe) - torch.sum(wcm * probe)) / (2.0 * eps)

    max_grad_err = float(torch.max(torch.abs(grad_ift - grad_fd)).item())
    max_cap_err = float(torch.max(torch.abs(cap_grad_ift - cap_grad_fd)).item())
    assert max_grad_err < 1e-5, f"IFT r_base vs FD mismatch: {max_grad_err}"
    assert max_cap_err < 1e-5, f"IFT eff_cap vs FD mismatch: {max_cap_err}"
    # Rows 1 & 3 have strictly active gross caps -> non-zero cap gradients!
    assert abs(float(cap_grad_ift[1].item())) > 1e-3
    assert abs(float(cap_grad_ift[3].item())) > 1e-3

    # End-to-end actor_scale_head.bias.grad vs central FP64 FD under active leverage cap (`mu* > 0`)
    rng_before = torch.get_rng_state()
    cfg_e2e = w4e.Wave4EConfig(
        family="F1",
        domain="US",
        state_dim=8,
        action_dim=6,
        hidden_dim=16,
        gross_leverage_cap=0.20,
        max_abs_weight=0.15,
        seed=99,
    )
    ag_e2e = w4e.StandaloneNeuralActorCritic4E(cfg_e2e).double()
    # `[W4E-P1-01]`: construction MUST NOT clobber global torch RNG state!
    assert torch.equal(rng_before, torch.get_rng_state())
    s_e2e = torch.tensor([[0.2, -0.3, 0.5, 0.1, -0.4, 0.2, 0.1, -0.1]], dtype=torch.float64)
    a_e2e = torch.tensor([[0.09, 0.07, -0.08, -0.06, 0.04, -0.02]], dtype=torch.float64)
    h_e2e = torch.full((1, 6), 0.1, dtype=torch.float64)
    wp_e2e = torch.zeros((1, 6), dtype=torch.float64)
    c1_e2e = torch.full((1, 6), 0.0005, dtype=torch.float64)
    vm_e2e = torch.ones((1, 6), dtype=torch.bool)
    hm_e2e = torch.zeros((1, 6), dtype=torch.bool)
    adv_e2e = torch.full((1, 6), 1e8, dtype=torch.float64)
    dd_e2e = torch.tensor([0.0], dtype=torch.float64)
    ag_e2e.zero_grad()
    dec_e2e = ag_e2e.act(
        state=s_e2e,
        alpha_calibrated=a_e2e,
        h_diag=h_e2e,
        w_prev=wp_e2e,
        c1_friction=c1_e2e,
        valid_mask=vm_e2e,
        halt_mask=hm_e2e,
        adv_usd=adv_e2e,
        drawdown_cur=dd_e2e,
    )
    assert float(dec_e2e["mu"][0].item()) > 1e-4  # leverage cap strictly active!
    assert "r_eff" in dec_e2e
    crit_e2e = ag_e2e.critic_ensemble(s_e2e, dec_e2e["w_target"])
    (-torch.mean(crit_e2e["cvar_lcb"])).backward()
    g_bias_auto = float(ag_e2e.actor_scale_head.bias.grad.item())  # type: ignore[union-attr]
    eps_b = 1e-6
    with torch.no_grad():
        orig_b = float(ag_e2e.actor_scale_head.bias.item())
        ag_e2e.actor_scale_head.bias.fill_(orig_b + eps_b)
        lp = -float(
            torch.mean(
                ag_e2e.critic_ensemble(
                    s_e2e,
                    ag_e2e.act(
                        state=s_e2e,
                        alpha_calibrated=a_e2e,
                        h_diag=h_e2e,
                        w_prev=wp_e2e,
                        c1_friction=c1_e2e,
                        valid_mask=vm_e2e,
                        halt_mask=hm_e2e,
                        adv_usd=adv_e2e,
                        drawdown_cur=dd_e2e,
                    )["w_target"],
                )["cvar_lcb"]
            ).item()
        )
        ag_e2e.actor_scale_head.bias.fill_(orig_b - eps_b)
        lm = -float(
            torch.mean(
                ag_e2e.critic_ensemble(
                    s_e2e,
                    ag_e2e.act(
                        state=s_e2e,
                        alpha_calibrated=a_e2e,
                        h_diag=h_e2e,
                        w_prev=wp_e2e,
                        c1_friction=c1_e2e,
                        valid_mask=vm_e2e,
                        halt_mask=hm_e2e,
                        adv_usd=adv_e2e,
                        drawdown_cur=dd_e2e,
                    )["w_target"],
                )["cvar_lcb"]
            ).item()
        )
        ag_e2e.actor_scale_head.bias.fill_(orig_b)
    g_bias_fd = (lp - lm) / (2.0 * eps_b)
    rel_err_e2e = abs(g_bias_auto - g_bias_fd) / max(abs(g_bias_fd), 1e-9)
    assert rel_err_e2e < 1e-4, f"End-to-end actor bias grad mismatch: {g_bias_auto} vs {g_bias_fd}"

    # 2. Forward parity vs certified `#1598` C++20 accelerator AND KKT residual < 1e-11
    accel = w4cb.Wave4CNativeAccelerator(enabled=True, build_mode="release", verify_pins=True)
    try:
        for i in range(b):
            w_cpp, nu_c, mu_c = accel.solve_coupled_dual_l1_l2_box(
                r_base.detach()[i].numpy(),
                h_diag[i].numpy(),
                w_prev[i].numpy(),
                c1[i].numpy(),
                lo[i].numpy(),
                hi[i].numpy(),
                frozen[i].numpy(),
                eff_cap=float(eff_cap[i].item()),
                max_abs_w_hint=0.2,
                dual_tol=1e-11,
                is_dn_solve=bool(is_dn[i].item()),
            )
            assert float(np.max(np.abs(w_star.detach()[i].numpy() - w_cpp))) < 1e-10
            kkt = w4e.verify_kkt_optimality_4e_fp64(
                r_base.detach()[i].numpy(),
                h_diag[i].numpy(),
                w_prev[i].numpy(),
                c1[i].numpy(),
                lo[i].numpy(),
                hi[i].numpy(),
                frozen[i].numpy(),
                w_star.detach()[i].numpy(),
                float(nu_s.detach()[i].item()),
                float(mu_s.detach()[i].item()),
                eff_cap=float(eff_cap[i].item()),
                is_dn_solve=bool(is_dn[i].item()),
            )
            assert kkt["max_kkt_residual"] < 1e-11
            _ = (nu_c, mu_c)
    finally:
        accel.close()

    # 3. Exact DN Slater 2*max(P_min, N_min) under unfrozen illiquid holding & dd=0.20 (g_dd=0)
    cfg = w4e.Wave4EConfig(family="F1", domain="US", action_dim=8, max_abs_weight=0.08)
    layer = w4e.DifferentiableKKTLayer4E(cfg)
    w_inc = torch.tensor([[0.08] + [-0.08 / 7.0] * 7], dtype=torch.float64)
    adv_tight = torch.tensor([[2e5] + [5e7] * 7], dtype=torch.float64)
    out = layer(
        torch.zeros((1, 8), dtype=torch.float64),
        torch.full((1, 8), 1e-3, dtype=torch.float64),
        w_inc,
        torch.full((1, 8), 5e-4, dtype=torch.float64),
        valid_mask=torch.ones((1, 8), dtype=torch.bool),
        halt_mask=torch.zeros((1, 8), dtype=torch.bool),
        adv_usd=adv_tight,
        nav_usd=1e6,
        gross_cap=0.0,
    )
    bnd = out["bounds"]
    assert float(bnd["eff_cap"][0].item()) >= 0.14
    kkt_sl = w4e.verify_kkt_optimality_4e_fp64(
        np.zeros((8,), dtype=np.float64),
        np.full((8,), 1e-3, dtype=np.float64),
        w_inc[0].numpy(),
        np.full((8,), 5e-4, dtype=np.float64),
        bnd["lo"][0].numpy(),
        bnd["hi"][0].numpy(),
        bnd["frozen"][0].numpy(),
        out["w_target"][0].detach().numpy(),
        float(out["nu"][0].item()),
        float(out["mu"][0].item()),
        eff_cap=float(bnd["eff_cap"][0].item()),
        is_dn_solve=bool(bnd["is_dn_vec"][0].item()),
    )
    assert kkt_sl["max_kkt_residual"] < 1e-11
    assert abs(float(torch.sum(out["w_target"][0]).item())) < 1e-11

    # 4. Arbitrary non-power-of-2 scale verification (`D = 5128 = 8*641`, `N = 15300+` config)
    cfg_big = w4e.Wave4EConfig(
        family="F2", domain="US", state_dim=5128, hidden_dim=5128, action_dim=15300
    )
    assert cfg_big.state_dim == 5128 and cfg_big.action_dim == 15300
    n_non_pow2 = 5128
    r_np2 = torch.linspace(-0.02, 0.02, n_non_pow2, dtype=torch.float64).unsqueeze(0)
    w_np2, _, _ = w4e.differentiable_kkt_projection_4e(
        r_np2,
        torch.full((1, n_non_pow2), 1.0, dtype=torch.float64),
        torch.zeros((1, n_non_pow2), dtype=torch.float64),
        torch.full((1, n_non_pow2), 0.001, dtype=torch.float64),
        torch.full((1, n_non_pow2), -0.05, dtype=torch.float64),
        torch.full((1, n_non_pow2), 0.05, dtype=torch.float64),
        torch.zeros((1, n_non_pow2), dtype=torch.bool),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([True], dtype=torch.bool),
    )
    assert w_np2.shape == (1, 5128) and abs(float(torch.sum(w_np2).item())) < 1e-10


def test_03_cvar_calql_zero_syncs_nan_immunity_autocast_and_0ulp_off() -> None:
    """Verify Iterated-CVaR<=VaR, Cal-QL, 0 hot syncs, NaN-pad 0 NaN grads, autocast, 0-ULP OFF."""
    for fam in w4e.CANONICAL_FAMILIES:
        cfg = w4e.Wave4EConfig(
            family=fam, domain="US", state_dim=12, action_dim=6, hidden_dim=24, seed=10
        )
        agent = w4e.StandaloneNeuralActorCritic4E(cfg)
        b = 4
        s = torch.randn(b, 12, dtype=torch.float32)
        ab = torch.randn(b, 6, dtype=torch.float32) * 0.02
        rew = torch.randn(b, dtype=torch.float32) * 0.01
        ns = torch.randn(b, 12, dtype=torch.float32)
        dn = torch.zeros(b, dtype=torch.float32)
        vref = torch.full((b,), -0.01, dtype=torch.float32)
        alpha = torch.randn(b, 6, dtype=torch.float32) * 0.02
        h_d = torch.full((b, 6), 0.02, dtype=torch.float32)
        wp = torch.zeros(b, 6, dtype=torch.float32)
        c1 = torch.full((b, 6), 0.0005, dtype=torch.float32)
        vm = torch.ones(b, 6, dtype=torch.bool)
        hm = torch.zeros(b, 6, dtype=torch.bool)
        adv = torch.full((b, 6), 1e7, dtype=torch.float32)
        dd = torch.full((b,), 0.02, dtype=torch.float32)

        # Verify CVaR <= VaR and CVaR <= Mean across all E=5 ensemble critics
        ce = agent.critic_ensemble(s, ab)
        assert bool(torch.all(ce["cvar_per_member"] <= ce["var_per_member"] + 1e-12))
        assert bool(torch.all(ce["cvar_per_member"] <= ce["mean_per_member"] + 1e-12))
        assert bool(torch.all(ce["epistemic_std"] >= 0.0))

        # Verify ZERO hot-path host syncs via monkeypatched Tensor.item & Tensor.tolist!
        syncs = {"item": 0, "tolist": 0}
        orig_item, orig_tolist = torch.Tensor.item, torch.Tensor.tolist

        def _spy_item(self_t: Tensor, _cnt: dict[str, int] = syncs, _orig: Any = orig_item) -> Any:
            _cnt["item"] += 1
            return _orig(self_t)

        def _spy_tolist(
            self_t: Tensor, _cnt: dict[str, int] = syncs, _orig: Any = orig_tolist
        ) -> Any:
            _cnt["tolist"] += 1
            return _orig(self_t)

        torch.Tensor.item = _spy_item  # type: ignore[method-assign]
        torch.Tensor.tolist = _spy_tolist  # type: ignore[method-assign]
        try:
            losses = agent.compute_offline_online_losses(
                state=s,
                action_beh=ab,
                reward=rew,
                next_state=ns,
                done=dn,
                v_behavior_ref=vref,
                alpha_calibrated=alpha,
                h_diag=h_d,
                w_prev=wp,
                c1_friction=c1,
                valid_mask=vm,
                halt_mask=hm,
                adv_usd=adv,
                drawdown_cur=dd,
                cur_day=18010,
                mat_day=18005,
            )
            (losses["critic_loss"] + losses["actor_loss"]).backward()
        finally:
            torch.Tensor.item = orig_item  # type: ignore[method-assign]
            torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]

        assert syncs == {"item": 0, "tolist": 0}, f"Hot sync detected for {fam}: {syncs}"
        for pname, p in agent.named_parameters():
            if p.grad is not None:
                assert bool(torch.all(torch.isfinite(p.grad))), f"NaN grad in {fam}.{pname}"

    # NaN-pad zero-NaN-grad immunity & ambient autocast(bfloat16) 0-ULP FP32 parity
    cfg1 = w4e.Wave4EConfig(family="F1", domain="US", state_dim=8, action_dim=4, hidden_dim=16)
    ag1 = w4e.StandaloneNeuralActorCritic4E(cfg1)
    s_nan = torch.randn(3, 8, dtype=torch.float32, requires_grad=True)
    s_in = s_nan.clone()
    s_in.data[2, :] = float("nan")
    ab_in = torch.zeros(3, 4, dtype=torch.float32)
    out_ref = ag1.critic_ensemble(s_in, ab_in)["cvar_lcb"]
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_ac = ag1.critic_ensemble(s_in, ab_in)["cvar_lcb"]
    assert torch.equal(out_ref.view(torch.int64), out_ac.view(torch.int64))
    out_ref.sum().backward()
    for p in ag1.parameters():
        if p.grad is not None:
            assert bool(torch.all(torch.isfinite(p.grad)))

    # Strict 0-ULP `-0.0`-preserving OFF on attach handle & ImaginedImpactRollout4E
    m_f1 = _DummyBackbone(family="F1")
    h_off = w4e.attach_wave4e_neural_rl(
        m_f1, w4e.Wave4EConfig(family="F1", domain="US", state_dim=8, action_dim=4, enabled=False)
    )
    assert h_off.is_attached is False
    assert not hasattr(m_f1, "_wave4e_neural_rl_attached")
    w_nz = torch.tensor([[-0.0, 0.02, -0.0, -0.02]], dtype=torch.float64)
    res_off = h_off.apply_rl_step(w_incumbent=w_nz)
    assert torch.equal(res_off["w_target"].view(torch.int64), w_nz.view(torch.int64))

    # Idempotent remove()
    h_on = w4e.attach_wave4e_neural_rl(
        m_f1, w4e.Wave4EConfig(family="F1", domain="US", state_dim=8, action_dim=4, enabled=True)
    )
    assert h_on.is_attached is True and hasattr(m_f1, "_wave4e_neural_rl_attached")
    h_on.remove()
    h_on.remove()
    assert h_on.is_attached is False and not hasattr(m_f1, "_wave4e_neural_rl_attached")
    res_rem = h_on.apply_rl_step(w_incumbent=w_nz)
    assert torch.equal(res_rem["w_target"].view(torch.int64), w_nz.view(torch.int64))

    # ImaginedImpactRollout4E causality seal + passive 0-ULP `-0.0` preservation
    roll = w4e.ImaginedImpactRollout4E(cfg1)
    z_nz = torch.tensor([[-0.0] * 8], dtype=torch.float64)
    sig4 = torch.full((1, 4), 0.02, dtype=torch.float64)
    phi4 = torch.full((1, 4), 0.01, dtype=torch.float64)
    with pytest.raises(w4e.Wave4ETemporalSealError):
        roll.rollout(
            z_nz, None, sigma_vec=sig4, participation_phi=phi4, cur_day=18000, mat_day=18000
        )
    with pytest.raises(w4e.Wave4ETemporalSealError):
        roll.rollout(
            z_nz, None, sigma_vec=sig4, participation_phi=phi4, cur_day=19725, mat_day=18000
        )
    r_pas = roll.rollout(
        z_nz, None, sigma_vec=sig4, participation_phi=phi4, cur_day=18010, mat_day=18005
    )
    assert r_pas["passive_0ulp"] is True
    assert torch.equal(r_pas["z_final"].view(torch.int64), z_nz.view(torch.int64))
    r_act = roll.rollout(
        z_nz,
        torch.full((1, 4), 0.05, dtype=torch.float64),
        sigma_vec=sig4,
        participation_phi=phi4,
        cur_day=18010,
        mat_day=18005,
    )
    assert float(r_act["cum_impact_cost_fp64"][0].item()) > 0.0


def test_04_0femto_rollout_us_cn_crypto_and_zero_noise_abstention() -> None:
    """Verify exact 0-femto C++20 rollouts across US/CN/CRYPTO + strict 0 turnover on zero alpha."""
    t_n, n_a = 18, 6
    days = np.arange(18400, 18400 + t_n, dtype=np.int64)
    rng = np.random.default_rng(77)
    rets = rng.normal(0.0, 0.01, size=(t_n, n_a))
    px = np.empty((t_n, n_a), dtype=np.float64)
    px[0] = 60.0
    for t in range(1, t_n):
        px[t] = np.maximum(5.0, px[t - 1] * (1.0 + rets[t - 1]))
    c_i64 = np.round(px * 1e9).astype(np.int64)
    adv_m = np.full((t_n, n_a), 400_000 * 10**6, dtype=np.int64)
    sig_p = np.full((t_n, n_a), 0.015, dtype=np.float64)
    alpha_sig = rng.normal(0.0, 0.012, size=(t_n, n_a))

    for dom, fm8_c, fam in (("US", 17, "F1"), ("CN", 35, "F2"), ("CRYPTO", 53, "F5")):
        cfg = w4e.Wave4EConfig(family=fam, domain=dom, state_dim=8, action_dim=n_a, hidden_dim=16)
        rep = w4e.run_wave4e_0femto_rollout_smoke(
            config=cfg,
            day_ints=days,
            close_px_i64=c_i64,
            alpha_panel=alpha_sig,
            sigma_panel=sig_p,
            adv_micro=adv_m,
            fm8_partition_ids=np.full((n_a,), fm8_c, dtype=np.int64),
            cost_mult=1,
        )
        assert rep["dual_ledger_residual_femto"] == 0
        assert rep["max_kkt_residual"] < 1e-11
        assert rep["sha_checks"] >= 1
        assert rep["turnover_daily"] > 0.0

    # Zero-alpha noise panel MUST yield literal Turnover == 0.0 (zero forced trades!)
    cfg_z = w4e.Wave4EConfig(family="F3", domain="US", state_dim=8, action_dim=n_a, hidden_dim=16)
    rep_z = w4e.run_wave4e_0femto_rollout_smoke(
        config=cfg_z,
        day_ints=days,
        close_px_i64=c_i64,
        alpha_panel=np.zeros((t_n, n_a), dtype=np.float64),
        sigma_panel=sig_p,
        adv_micro=adv_m,
        fm8_partition_ids=np.full((n_a,), 17, dtype=np.int64),
        cost_mult=2,
    )
    assert rep_z["dual_ledger_residual_femto"] == 0
    assert rep_z["turnover_daily"] == 0.0


@settings(max_examples=20, deadline=None, database=None)
@given(
    vals=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=19,
    ),
    alpha=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_05_hypothesis_iterated_cvar_coherence(vals: list[float], alpha: float) -> None:
    """Property: exact quantile CVaR_alpha <= VaR_alpha and CVaR_alpha <= mean for all alpha."""
    q = torch.tensor([vals], dtype=torch.float64)
    cvar, var, mean = w4e.iterated_cvar_from_quantiles_fp64(q, alpha=alpha)
    assert float(cvar[0].item()) <= float(var[0].item()) + 1e-12
    assert float(cvar[0].item()) <= float(mean[0].item()) + 1e-12


def test_06_breadth_invariant_simba_bro_critic_n15000_and_100pct_live_grads() -> None:
    """Regression for RL-P0-01 (N=64..15,000 O(1) var_a & params) and CARBON-IMP-P1-03."""
    torch.manual_seed(42)

    # 1. RL-P0-01: N_act-scaled permutation-invariant SimBa-BRO Critic keeps var_a O(1) at N=15,000!
    state_dim = 16
    hidden_dim = 32
    var_a_by_n: dict[int, float] = {}
    param_counts: dict[int, int] = {}
    for n_assets in (64, 500, 15_000):
        cfg_n = w4e.Wave4EConfig(
            family="F1",
            domain="US",
            state_dim=state_dim,
            action_dim=n_assets,
            hidden_dim=hidden_dim,
            n_ensemble=2,
            use_breadth_invariant_critic=True,
        )
        crit_n = w4e.BROQuantileCriticEnsemble4E(cfg_n)
        param_counts[n_assets] = sum(p.numel() for p in crit_n.parameters())
        # Gross-capped portfolio actions w_i ~ O(1 / N)
        raw_w = torch.randn(4, n_assets, dtype=torch.float32)
        w_gross1 = raw_w / raw_w.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s_in = torch.randn(4, state_dim, dtype=torch.float32)
        c0 = crit_n.critics[0]
        phi, pooled = c0.encode_action_features(w_gross1)
        h_a = c0.action_proj(c0.action_ln(pooled))
        var_a_by_n[n_assets] = float(h_a.var().item())
        assert float(phi.var().item()) > 1e-2
        out_n = crit_n(s_in, w_gross1)
        assert bool(torch.isfinite(out_n["cvar_lcb"]).all())

    # Exact O(1) parameter count independent of N (N=64 == N=15,000!)
    assert param_counts[64] == param_counts[500] == param_counts[15_000]
    # var_a stays O(1) across 234x breadth jump (NO 29,450x / 131,900x collapse!)
    assert var_a_by_n[15_000] > 0.05
    assert 0.25 <= (var_a_by_n[15_000] / var_a_by_n[64]) <= 4.0

    # Permutation invariance & valid_mask 0-ULP NaN isolation on breadth-invariant critic
    cfg_pi = w4e.Wave4EConfig(
        family="F3",
        domain="US",
        state_dim=12,
        action_dim=32,
        hidden_dim=24,
        use_breadth_invariant_critic=True,
    )
    crit_pi = w4e.BROQuantileCriticEnsemble4E(cfg_pi).double()
    s_pi = torch.randn(3, 12, dtype=torch.float64)
    a_pi = torch.randn(3, 32, dtype=torch.float64) / 32.0
    vm_pi = torch.ones(3, 32, dtype=torch.bool)
    vm_pi[:, -4:] = False
    perm = torch.randperm(32)
    out_a = crit_pi(s_pi, a_pi, valid_mask=vm_pi)["cvar_lcb"]
    out_b = crit_pi(s_pi, a_pi[:, perm], valid_mask=vm_pi[:, perm])["cvar_lcb"]
    assert float((out_a - out_b).abs().max().item()) < 1e-12
    a_poison = a_pi.clone()
    a_poison[:, -4:] = float("nan")
    out_p = crit_pi(s_pi, a_poison, valid_mask=vm_pi)["cvar_lcb"]
    assert torch.equal(out_a.view(torch.int64), out_p.view(torch.int64))

    # 2. CARBON-IMP-P1-03: 100% of active trainable params receive non-None live grads on Step 1
    #    and > 0 grads by Step 2 (BOTH use_world_rollout=False AND use_world_rollout=True!)
    for use_wr in (False, True):
        for fam in w4e.CANONICAL_FAMILIES:
            cfg = w4e.Wave4EConfig(
                family=fam,
                domain="US",
                state_dim=8,
                action_dim=6,
                hidden_dim=16,
                n_ensemble=2,
                use_breadth_invariant_critic=True,
                use_world_rollout=use_wr,
            )
            ag = w4e.StandaloneNeuralActorCritic4E(cfg)
            assert (ag.world_rollout is not None) is use_wr
            opt = torch.optim.AdamW([p for p in ag.parameters() if p.requires_grad], lr=1e-2)
            s = torch.randn(4, 8, dtype=torch.float32)
            ab = torch.randn(4, 6, dtype=torch.float32) * 0.05
            rew = torch.randn(4, dtype=torch.float32) * 0.01
            ns = torch.randn(4, 8, dtype=torch.float32)
            dn = torch.zeros(4, dtype=torch.float32)
            vref = torch.full((4,), -0.01, dtype=torch.float32)
            alpha = torch.randn(4, 6, dtype=torch.float32) * 0.03
            h_d = torch.full((4, 6), 0.02, dtype=torch.float32)
            wp = torch.zeros(4, 6, dtype=torch.float32)
            c1 = torch.full((4, 6), 0.0005, dtype=torch.float32)
            vm = torch.ones(4, 6, dtype=torch.bool)
            hm = torch.zeros(4, 6, dtype=torch.bool)
            adv = torch.full((4, 6), 1e7, dtype=torch.float32)
            dd = torch.full((4,), 0.02, dtype=torch.float32)

            for step_idx in (1, 2):
                opt.zero_grad(set_to_none=True)
                ld = ag.compute_offline_online_losses(
                    state=s,
                    action_beh=ab,
                    reward=rew,
                    next_state=ns,
                    done=dn,
                    v_behavior_ref=vref,
                    alpha_calibrated=alpha,
                    h_diag=h_d,
                    w_prev=wp,
                    c1_friction=c1,
                    valid_mask=vm,
                    halt_mask=hm,
                    adv_usd=adv,
                    drawdown_cur=dd,
                    cur_day=18010,
                    mat_day=18005,
                )
                (ld["critic_loss"] + ld["actor_loss"]).backward()
                for pname, p in ag.named_parameters():
                    if not p.requires_grad:
                        continue
                    assert p.grad is not None, (
                        f"None grad on {fam} wr={use_wr} step={step_idx}: {pname}"
                    )
                    assert bool(torch.all(torch.isfinite(p.grad))), f"NaN grad: {pname}"
                    if step_idx == 2:
                        assert float(p.grad.abs().max().item()) > 0.0, (
                            f"Dead zero grad at step 2 on {fam} wr={use_wr}: {pname}"
                        )
                opt.step()


def test_w2c_wave4e_window2_continuous_expanding_protocol_mode() -> None:
    """W2-C: Wave4EConfig & validators support protocol_mode='continuous_expanding' safely."""
    # 1. Default mode_a_reserve_sealed unchanged; unknown protocol_mode fails closed
    with pytest.raises(w4e.Wave4ETemporalSealError, match="RESERVE_2006_2009_FORBIDDEN"):
        w4e.validate_mode_a_day_scalar_4e(13500)
    with pytest.raises(w4e.Wave4ETemporalSealError, match="INVALID_PROTOCOL_MODE"):
        w4e.Wave4EConfig(protocol_mode="invalid_mode", verify_pins=False)

    # 2. continuous_expanding spans 1926 -> 2006..2009 -> 2015..2017 -> 2020
    cont = np.array([-16071, 0, 13148, 13149, 13800, 14609, 14610, 17531, 18627], dtype=np.int64)
    out_d = w4e.validate_mode_a_days_1d_4e(cont, "cont", protocol_mode="continuous_expanding")
    assert np.array_equal(out_d, cont)

    # Still blocks < -16071, EVAL 18628, Mode B 19723!
    for bad_d in (-16072, 18628, 19723):
        with pytest.raises(w4e.Wave4ETemporalSealError):
            w4e.validate_mode_a_day_scalar_4e(bad_d, protocol_mode="continuous_expanding")

    # 3. Rollout & loss gates under continuous_expanding vs mode_a_reserve_sealed
    cfg_sealed = w4e.Wave4EConfig(
        family="F1", domain="US", state_dim=8, action_dim=4, hidden_dim=16, verify_pins=False
    )
    cfg_cont = w4e.Wave4EConfig(
        family="F1",
        domain="US",
        state_dim=8,
        action_dim=4,
        hidden_dim=16,
        verify_pins=False,
        protocol_mode="continuous_expanding",
    )
    ro_sealed = w4e.ImaginedImpactRollout4E(cfg_sealed)
    ro_cont = w4e.ImaginedImpactRollout4E(cfg_cont)

    z = torch.randn(2, 8, dtype=torch.float32)
    sig = torch.full((2, 4), 0.02, dtype=torch.float32)
    phi = torch.full((2, 4), 0.01, dtype=torch.float32)
    af = torch.zeros((2, 4), dtype=torch.float32)

    # Default sealed forbids Reserve-spanning rollout (13148 -> 14610)
    with pytest.raises(w4e.Wave4ETemporalSealError, match="RESERVE_SPANNING_ROLLOUT_FORBIDDEN"):
        ro_sealed.rollout(z, af, sigma_vec=sig, participation_phi=phi, cur_day=14610, mat_day=13148)

    # continuous_expanding allows 13148 -> 14610 and Reserve cur_day=13500 (mat_day=13498)
    ro = ro_cont.rollout(z, af, sigma_vec=sig, participation_phi=phi, cur_day=14610, mat_day=13148)
    assert all(bool(torch.isfinite(v).all()) for v in ro.values() if isinstance(v, torch.Tensor))
    ro2 = ro_cont.rollout(z, af, sigma_vec=sig, participation_phi=phi, cur_day=13500, mat_day=13498)
    assert all(bool(torch.isfinite(v).all()) for v in ro2.values() if isinstance(v, torch.Tensor))

    # Still blocks inverted maturity (mat >= cur) and EVAL 18628!
    with pytest.raises(w4e.Wave4ETemporalSealError, match="CAUSAL_MATURITY_VIOLATION"):
        ro_cont.rollout(z, af, sigma_vec=sig, participation_phi=phi, cur_day=13500, mat_day=13500)
    with pytest.raises(w4e.Wave4ETemporalSealError, match="SEALED_EVAL_OR_CAP_FORBIDDEN"):
        ro_cont.rollout(z, af, sigma_vec=sig, participation_phi=phi, cur_day=18628, mat_day=18626)


def test_wave4e_dynamic_breadth_n64_to_n15300_and_d8192_and_decoupled_g_epi():
    """Verify Wave 4E dynamic breadth N=64..15,300+, D=256..8192+, perm-equivariance, and g_epi."""
    # 1. Config safety up to D=8192 and N=15,300
    cfg_big = w4e.Wave4EConfig(
        family="F5",
        state_dim=8192,
        hidden_dim=256,
        action_dim=15300,
        verify_pins=False,
        use_breadth_invariant_critic=True,
        use_decoupled_g_epi=True,
        protocol_mode=w4e.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    cfg_big.validate()

    # 2. Single O(1)-param actor-critic handles N = 64, 500, 4096, 15300 seamlessly
    cfg = w4e.Wave4EConfig(
        family="F1",
        state_dim=16,
        hidden_dim=32,
        action_dim=64,
        n_ensemble=2,
        n_quantiles=8,
        verify_pins=False,
        use_breadth_invariant_critic=True,
        use_decoupled_g_epi=True,
        protocol_mode=w4e.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    agent = w4e.StandaloneNeuralActorCritic4E(cfg)
    rollout = w4e.ImaginedImpactRollout4E(cfg)
    rng = np.random.default_rng(2026)

    for n_assets in (64, 500, 4096, 15300):
        s_t = torch.from_numpy(rng.normal(0.0, 0.5, size=(1, 16)).astype(np.float32))
        a_hat = torch.from_numpy(rng.normal(0.0, 0.008, size=(1, n_assets)).astype(np.float32))
        h_d = torch.full((1, n_assets), 0.04, dtype=torch.float32)
        cur_w = torch.zeros((1, n_assets), dtype=torch.float32)
        c1 = torch.full((1, n_assets), 0.0005, dtype=torch.float32)
        adv = torch.full((1, n_assets), 5e7, dtype=torch.float32)
        mask = torch.ones((1, n_assets), dtype=torch.bool)
        halt = torch.zeros((1, n_assets), dtype=torch.bool)
        dd = torch.zeros((1,), dtype=torch.float32)
        mask[0, -3:] = False
        a_hat[0, -3:] = float("nan")
        out = agent.act(
            state=s_t,
            alpha_calibrated=a_hat,
            h_diag=h_d,
            w_prev=cur_w,
            c1_friction=c1,
            valid_mask=mask,
            halt_mask=halt,
            adv_usd=adv,
            drawdown_cur=dd,
        )
        w_t = out["w_target"]
        assert w_t.shape == (1, n_assets)
        assert bool(torch.isfinite(w_t).all())
        assert float(w_t[0, -3:].abs().max().item()) == 0.0
        # Critic and ImaginedImpactRollout also accept dynamic N!
        c_out = agent.critic_ensemble(s_t, w_t, valid_mask=mask)
        assert c_out["cvar_lcb"].shape == (1,) and bool(torch.isfinite(c_out["cvar_lcb"]).all())
        ro = rollout.rollout(
            s_t,
            torch.zeros((1, n_assets), dtype=torch.float32),
            sigma_vec=torch.full((1, n_assets), 0.02, dtype=torch.float32),
            participation_phi=torch.full((1, n_assets), 0.01, dtype=torch.float32),
            cur_day=13500,
            mat_day=13498,
        )
        assert all(
            bool(torch.isfinite(v).all()) for v in ro.values() if isinstance(v, torch.Tensor)
        )

    # 3. Exact permutation equivariance across N=64
    s_p = torch.randn(1, 16, dtype=torch.float32, generator=torch.Generator().manual_seed(5))
    a_p = torch.randn(1, 64, dtype=torch.float32, generator=torch.Generator().manual_seed(6)) * 0.01
    h_p = torch.full((1, 64), 0.04, dtype=torch.float32)
    cw_p = torch.zeros((1, 64), dtype=torch.float32)
    c1_p = torch.full((1, 64), 0.0005, dtype=torch.float32)
    adv_p = torch.full((1, 64), 5e7, dtype=torch.float32)
    vm_p = torch.ones((1, 64), dtype=torch.bool)
    hm_p = torch.zeros((1, 64), dtype=torch.bool)
    dd_p = torch.zeros((1,), dtype=torch.float32)
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(9))
    w1 = agent.act(
        state=s_p,
        alpha_calibrated=a_p,
        h_diag=h_p,
        w_prev=cw_p,
        c1_friction=c1_p,
        valid_mask=vm_p,
        halt_mask=hm_p,
        adv_usd=adv_p,
        drawdown_cur=dd_p,
    )["w_target"]
    w2 = agent.act(
        state=s_p,
        alpha_calibrated=a_p[:, perm],
        h_diag=h_p[:, perm],
        w_prev=cw_p[:, perm],
        c1_friction=c1_p[:, perm],
        valid_mask=vm_p[:, perm],
        halt_mask=hm_p[:, perm],
        adv_usd=adv_p[:, perm],
        drawdown_cur=dd_p,
    )["w_target"]
    torch.testing.assert_close(w2, w1[:, perm], rtol=1e-5, atol=1e-6)

    # 4. Crash-safe decoupled g_epi (g_min=0.0, NO forced exposure floor!) + decoupled r_eff
    # Inject massive epistemic disagreement between ensemble critics -> g_epi -> 0, cash!
    cfg_crash = w4e.Wave4EConfig(
        family="F1",
        state_dim=16,
        hidden_dim=32,
        action_dim=64,
        n_ensemble=5,
        n_quantiles=8,
        epistemic_risk_beta=1.0,
        verify_pins=False,
        use_breadth_invariant_critic=True,
        use_decoupled_g_epi=True,
    )
    ag_crash = w4e.StandaloneNeuralActorCritic4E(cfg_crash)
    # Both bidirectional (+50/-50) AND one-sided crash alarm ([0,0,0,0,-50]) collapse to 0.0 cash
    # even at DEFAULT epistemic_risk_beta=1.0 (proving TRUE g_min=0.0 with ZERO hidden floor!)
    for biases in ([50.0, -50.0, 50.0, -50.0, 0.0], [0.0, 0.0, 0.0, 0.0, -50.0]):
        with torch.no_grad():
            for ci, bval in enumerate(biases):
                ag_crash.critic_ensemble.critics[ci].head.bias.fill_(bval)
        out_hi_epi = ag_crash.act(
            state=s_p,
            alpha_calibrated=a_p,
            h_diag=h_p,
            w_prev=cw_p,
            c1_friction=c1_p,
            valid_mask=vm_p,
            halt_mask=hm_p,
            adv_usd=adv_p,
            drawdown_cur=dd_p,
        )
        assert float(out_hi_epi["risk_scale"].item()) < 1e-6
        assert float(out_hi_epi["w_target"].abs().sum().item()) < 1e-5
    # Conversely, agreeing high-positive critics ([100.0, 100.1, ...]) are NOT over-shrunk!
    with torch.no_grad():
        for ci, bval in enumerate([100.0, 100.1, 99.9, 100.0, 100.0]):
            ag_crash.critic_ensemble.critics[ci].head.bias.fill_(bval)
    out_agree = ag_crash.act(
        state=s_p,
        alpha_calibrated=a_p,
        h_diag=h_p,
        w_prev=cw_p,
        c1_friction=c1_p,
        valid_mask=vm_p,
        halt_mask=hm_p,
        adv_usd=adv_p,
        drawdown_cur=dd_p,
    )
    assert float(out_agree["risk_scale"].item()) > 0.2

    # Compare r_eff decoupling: under moderate disagreement, use_decoupled_g_epi=True keeps r_eff
    # uncrushed by g_epi while still shrinking risk_scale/gross_cap cleanly!
    cfg_dec = w4e.Wave4EConfig(
        family="F1",
        state_dim=8,
        hidden_dim=16,
        action_dim=4,
        n_ensemble=2,
        n_quantiles=8,
        epistemic_risk_beta=2.0,
        verify_pins=False,
        use_breadth_invariant_critic=False,
        use_decoupled_g_epi=True,
    )
    cfg_leg = w4e.Wave4EConfig(
        family="F1",
        state_dim=8,
        hidden_dim=16,
        action_dim=4,
        n_ensemble=2,
        n_quantiles=8,
        epistemic_risk_beta=2.0,
        verify_pins=False,
        use_breadth_invariant_critic=False,
        use_decoupled_g_epi=False,
    )
    ag_dec = w4e.StandaloneNeuralActorCritic4E(cfg_dec)
    ag_leg = w4e.StandaloneNeuralActorCritic4E(cfg_leg)
    ag_leg.load_state_dict(ag_dec.state_dict())
    with torch.no_grad():
        ag_dec.critic_ensemble.critics[0].head.bias.fill_(1.0)
        ag_dec.critic_ensemble.critics[1].head.bias.fill_(-1.0)
        ag_leg.critic_ensemble.critics[0].head.bias.fill_(1.0)
        ag_leg.critic_ensemble.critics[1].head.bias.fill_(-1.0)
    s8 = torch.zeros((1, 8), dtype=torch.float32)
    a4 = torch.tensor([[0.01, -0.01, 0.005, -0.005]], dtype=torch.float32)
    h4 = torch.full((1, 4), 0.04, dtype=torch.float32)
    c1_4 = torch.full((1, 4), 0.0005, dtype=torch.float32)
    adv4 = torch.full((1, 4), 5e7, dtype=torch.float32)
    vm4 = torch.ones((1, 4), dtype=torch.bool)
    hm4 = torch.zeros((1, 4), dtype=torch.bool)
    out_dec = ag_dec.act(
        state=s8,
        alpha_calibrated=a4,
        h_diag=h4,
        w_prev=torch.zeros_like(a4),
        c1_friction=c1_4,
        valid_mask=vm4,
        halt_mask=hm4,
        adv_usd=adv4,
        drawdown_cur=dd_p,
    )
    out_leg = ag_leg.act(
        state=s8,
        alpha_calibrated=a4,
        h_diag=h4,
        w_prev=torch.zeros_like(a4),
        c1_friction=c1_4,
        valid_mask=vm4,
        halt_mask=hm4,
        adv_usd=adv4,
        drawdown_cur=dd_p,
    )
    assert float(out_dec["r_eff"].abs().mean().item()) > float(out_leg["r_eff"].abs().mean().item())

    # 5. Dynamic breadth 0-femto rollout smoke when panel N (12) != config.action_dim (64)
    n_smoke = 12
    px_i64 = np.full((16, n_smoke), 100_000_000, dtype=np.int64)
    smoke = w4e.run_wave4e_0femto_rollout_smoke(
        config=w4e.Wave4EConfig(
            family="F5",
            state_dim=16,
            hidden_dim=24,
            action_dim=64,
            n_ensemble=2,
            n_quantiles=8,
            verify_pins=False,
            use_breadth_invariant_critic=True,
            use_decoupled_g_epi=True,
            protocol_mode=w4e.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        ),
        day_ints=np.arange(13150, 13166, dtype=np.int64),
        close_px_i64=px_i64,
        alpha_panel=rng.normal(0.0, 0.01, size=(16, n_smoke)).astype(np.float64),
        sigma_panel=np.full((16, n_smoke), 0.02, dtype=np.float64),
        adv_micro=np.full((16, n_smoke), 50_000_000_000_000, dtype=np.int64),
        fm8_partition_ids=np.full(n_smoke, 17, dtype=np.int64),
        cost_mult=1,
    )
    assert (
        smoke["enabled"] is True
        and smoke["dual_ledger_residual_femto"] == 0
        and smoke["final_nav_usd"] > 0.0
    )

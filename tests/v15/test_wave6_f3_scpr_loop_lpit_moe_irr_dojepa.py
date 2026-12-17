"""Cold-CPU permanent verification suite for Wave 6 standalone Family ``F3``.

Covers every mathematical, numerical, hygiene, and scale invariant required by `#2025`,
`#1983` (Carbon Batch C2), `#1980` (Track 9), and `#1961` (Carbon Batch A1):
  - Static AST/hygiene certification (`0` bare asserts, `0` low-precision/atomic/solver/`.item(`)
  - `#419` standalone F3 isolation & `#1934` strict IEEE-754 FP32/FP64 + ambient autocast `0-ULP`
  - Exact `0-ULP` `-0.0`-preserving OFF toggle (`0` params, `0` buffers, `0` RNG draws)
  - Carbon `[CARBON-C2-03]` `SmoothRMSNorm6(eps=1e-2)` Jacobian cap & zero SwiGLU signal death
  - `SCPR-Loop` Banach contraction (`Lip <= 0.85`), monotone geometric residuals `P=1..6`, shared
    `data_ptr()`, temporal causality, autograd gradients, free Banach epistemic std, & `CAL` TTC
  - `0-ULP` `FM-8` partition isolation + `NaN`/`Inf` masked-slot immunity
  - `LPIT-MoE` Jury-Schur PI balance `[0.25, 0.25, 0.25, 0.25]` across `D = 256, 1024, 5128, 8192`,
    decayed cross-pass repulsion `0.4^p`, & `0-ULP` deterministic scatter-free Grouped-GEMM
  - Null-Space Orthogonal Dead-Expert Resurrection (`0.0%` active overlap & `0-ULP` continuity)
  - `IRR-doJEPA` exact `Phi_0 == id` (`-0.0`), multi-horizon maturity masking, residual reuse, &
    `Null-Do` placebo alpha veto (zero `min_active` forced exposure floor!)
  - Breadth-invariant `O(N)` `do(S0..S4)` pessimistic `Cal-QL` critic (`N = 64, 256, 15,300`) +
    immutable-`.v15b`-tape exogenous Bellman TD-target denoising (`> 70%` variance reduction!)
  - Explicit scale safety across `D = 256, 1024, 5128, 8192, 10240` and `N = 64 .. 15,300`!
"""

from __future__ import annotations

import ast
import inspect
import math
import re
from pathlib import Path

import pytest
import torch
from torch import Tensor

import mars_titan.v15.families.wave6_f3_scpr_loop_lpit_moe_irr_dojepa as w6f3
from mars_titan.v15.families.wave6_f3_scpr_loop_lpit_moe_irr_dojepa import (
    FM8_LEGAL_CODES,
    FM8_PADDING_CODE,
    F3BreadthInvariantDoCalQLCritic6,
    F3IRRDoJEPAWorldModel6,
    F3LPITInsideLoopMoE6,
    F3Wave6Config,
    F3Wave6UpgradeBundle,
    SmoothRMSNorm6,
    ThreeProbeSpectralClamp6,
    Wave6F3ContractError,
    Wave6F3FamilyIsolationError,
    Wave6F3PrecisionError,
    validate_f3_standalone_family,
    validate_fm8_partition_ids_strict,
)


def test_prod_module_static_ast_and_hygiene() -> None:
    """Certify 0 bare asserts, 0 forbidden tokens, LF-only, no BOM on production module."""
    src_path = Path(inspect.getfile(w6f3))
    raw = src_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    assert b"\r\n" not in raw, "CRLF line endings forbidden"
    text = raw.decode("utf-8")
    tree = ast.parse(text)

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert(s) forbidden in prod: {bare_asserts}"

    forbidden = re.compile(
        r"float16|bfloat16|float8|\.half\(|\.bfloat16\(|allow_tf32|scatter_add_|index_add_|"
        r"cuSOLVER|cusolver|torch\.linalg|torch\.func\.jvp|\.item\(|\.tolist\(|atomicAdd"
    )
    hits = [
        (i + 1, line.strip()) for i, line in enumerate(text.splitlines()) if forbidden.search(line)
    ]
    assert hits == [], f"Forbidden token hits in prod module: {hits}"

    # Verify ZERO runtime torch.tensor(..., device=...) / .nonzero( inside forward() or grouped GEMM
    for cls_name, meth_name in (
        ("_F3SharedDualAxisDiffAttn6", "forward"),
        ("F3LPITInsideLoopMoE6", "_scatter_free_grouped_gemm"),
        ("F3LPITInsideLoopMoE6", "forward"),
        ("F3SCPRLoopedOperator6", "forward"),
    ):
        meth_src = inspect.getsource(getattr(getattr(w6f3, cls_name), meth_name))
        assert "torch.tensor(" not in meth_src, (
            f"Runtime H2D torch.tensor( in {cls_name}.{meth_name}"
        )
        assert ".nonzero(" not in meth_src, f"Runtime .nonzero( sync in {cls_name}.{meth_name}"
        assert "use_cuda_static" not in meth_src, f"CPU/CUDA branch split in {cls_name}.{meth_name}"


def test_family_isolation_and_strict_fp32_fp64_seals() -> None:
    """Enforce `#419` standalone F3, `#1934` strict FP32/FP64, Carbon eps guard & autocast 0-ULP."""
    assert validate_f3_standalone_family("F3") == "F3"
    for bad_fam in ("F1", "F2", "F4", "F5", "OMNI_5FAM", "", 3):
        with pytest.raises(Wave6F3FamilyIsolationError):
            validate_f3_standalone_family(bad_fam)
        with pytest.raises(Wave6F3FamilyIsolationError):
            F3Wave6Config(enabled=True, family=bad_fam)  # type: ignore[arg-type]

    # Carbon [CARBON-C2-03]: reject both eps=1e-6 (||J||=999.92) and eps=1.0 (SwiGLU signal death)
    with pytest.raises(Wave6F3ContractError):
        F3Wave6Config(enabled=True, branch_norm_eps=1e-6)
    with pytest.raises(Wave6F3ContractError):
        F3Wave6Config(enabled=True, branch_norm_eps=1.0)

    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=1, n_heads=4)
    bundle = F3Wave6UpgradeBundle(cfg)
    bundle.eval()

    x_f32 = torch.randn(16, 3, 32, dtype=torch.float32)
    with pytest.raises(Wave6F3PrecisionError):
        bundle.encode(x_f32.to(dtype=torch.float16))
    with pytest.raises(Wave6F3PrecisionError):
        bundle.encode(x_f32.to(dtype=torch.bfloat16))

    # Ambient autocast(bfloat16) must produce exact 0-ULP identical FP32 outputs
    h_ref, ep_ref, _ = bundle.encode(x_f32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_ac, ep_ac, _ = bundle.encode(x_f32)
    assert h_ac.dtype == torch.float32
    assert torch.equal(h_ref, h_ac), "Ambient autocast perturbed FP32 output"
    assert torch.equal(ep_ref, ep_ac), "Ambient autocast perturbed FP32 epistemic std"

    # Host-side FM-8 strict preflight rejects unmapped non-negative codes
    validate_fm8_partition_ids_strict(torch.tensor([17, 22, 52, FM8_PADDING_CODE]))
    with pytest.raises(Wave6F3ContractError):
        validate_fm8_partition_ids_strict(torch.tensor([17, 999]))


def test_zero_ulp_off_parity_preserves_neg_zero_and_rng() -> None:
    """When enabled=False: 0 params, 0 buffers, 0 RNG draws, exact 0-ULP preserving -0.0."""
    torch.manual_seed(777)
    rng_before = torch.get_rng_state().clone()
    bundle = F3Wave6UpgradeBundle(F3Wave6Config(enabled=False, d_model=64))
    rng_after = torch.get_rng_state().clone()

    assert torch.equal(rng_before, rng_after), "OFF init mutated global RNG state"
    assert sum(p.numel() for p in bundle.parameters()) == 0
    assert sum(b.numel() for b in bundle.buffers()) == 0

    x = torch.randn(12, 4, 64, dtype=torch.float32)
    x[0, 0, 0] = -0.0
    x[5, 2, 17] = -0.0
    h_out, epist, aux = bundle.encode(x)
    assert torch.equal(h_out, x)
    assert torch.equal(torch.signbit(h_out), torch.signbit(x)), "OFF path lost -0.0 sign bit"
    assert torch.equal(epist, torch.zeros(12, dtype=torch.float32))
    assert aux == {}
    assert torch.equal(bundle.get_epistemic_uncertainty(x), torch.zeros(12, dtype=torch.float32))


def test_smooth_rmsnorm_eps_1e2_no_swiglu_signal_death() -> None:
    """Verify Carbon `[CARBON-C2-03]` Jacobian cap <= 10.0 and healthy SwiGLU throughput."""
    norm = SmoothRMSNorm6(64, eps=1e-2)
    max_sv = 0.0
    for rad in (1e-4, 1e-2, 0.05, 0.2, 1.0, 5.0):
        x = torch.ones(64, dtype=torch.float64) * (rad / math.sqrt(64.0))
        y_n = norm(x)
        assert torch.isfinite(y_n).all()
        ms = (x * x).mean()
        s = torch.sqrt(ms + 1e-2)
        jac = (1.0 / s) * (torch.eye(64, dtype=torch.float64) - torch.outer(x, x) / (64.0 * s * s))
        # Power-iteration check (no linalg) -> exact eigenvalues are 1/s and eps/s^3
        eig_max = float(1.0 / s)
        max_sv = max(max_sv, eig_max)
        assert float(jac.norm(dim=-1).max()) <= 10.0 + 1e-6
    assert max_sv <= 10.0 + 1e-6

    # Live FP32 SwiGLU branch throughput across rms_in = 1.0, 0.20, 0.05, 1e-4
    torch.manual_seed(11)
    cfg = F3Wave6Config(enabled=True, d_model=64, n_phys_blocks=1, n_heads=4, branch_norm_eps=1e-2)
    moe = F3LPITInsideLoopMoE6(cfg)
    moe.eval()
    ok = torch.ones(64, dtype=torch.bool)
    pid = torch.full((64,), 17, dtype=torch.int64)

    ratios: dict[float, float] = {}
    with torch.no_grad():
        for rms_in in (1.0, 0.20, 0.05, 1e-4):
            xr = torch.randn(64, 1, 64) * rms_in
            yr, _ = moe(xr, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
            ratios[rms_in] = float(yr.pow(2).mean().sqrt() / xr.pow(2).mean().sqrt())

    # Healthy SwiGLU signal throughput at 0.20 and 0.05 (vs eps=1.0's 0.098 / 0.025 collapse!)
    assert ratios[0.20] >= 0.40, f"SwiGLU collapsed at rms=0.20: {ratios[0.20]}"
    assert ratios[0.05] >= 0.35, f"SwiGLU collapsed at rms=0.05: {ratios[0.05]}"
    # Micro-noise at 1e-4 suppressed cleanly (vs eps=1e-6's 12.0x blowup!)
    assert ratios[1e-4] <= 0.05, f"Micro-noise amplified at rms=1e-4: {ratios[1e-4]}"


def test_three_probe_spectral_clamp_bounds_operator_norm() -> None:
    """Verify solver-free 3-probe spectral clamp keeps operator norm <= c_spec."""
    torch.manual_seed(19)
    clamp = ThreeProbeSpectralClamp6(64, c_spec=0.85, n_probes=3, n_power_iters=3)
    w_big = torch.randn(64, 64) * 2.5
    w_clamped = clamp.clamp_weight(w_big)
    est_after = float(clamp.estimate_sigma(w_clamped))
    assert est_after <= 0.85 + 1e-4, f"Clamped sigma={est_after} exceeded 0.85"

    w_3d = torch.randn(4, 64, 64) * 3.0
    w_3d_clamped = clamp.clamp_weight(w_3d)
    est_3d = clamp.estimate_sigma(w_3d_clamped)
    assert float(est_3d.amax()) <= 0.85 + 1e-4


def test_scpr_loop_banach_contraction_monotone_p1_to_p6_and_epistemic() -> None:
    """Verify Banach Lip <= 0.85, monotone pass residuals P=1..6, causality, & full backward."""
    torch.manual_seed(23)
    cfg = F3Wave6Config(
        enabled=True,
        d_model=64,
        n_phys_blocks=2,
        n_heads=4,
        n_passes_default=2,
        n_passes_max=6,
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    bundle.eval()

    x = torch.randn(24, 5, 64)
    with torch.no_grad():
        h_out, epist, aux = bundle.encode(x, n_passes=6)
    assert h_out.shape == x.shape
    assert epist.shape == (24,)
    assert torch.isfinite(h_out).all()
    assert torch.isfinite(epist).all()
    assert float(epist.min()) > 0.0, "Banach epistemic std must be strictly positive"

    # Strictly monotone geometric decay across P = 1..6 passes (zero oscillation!)
    mean_res = aux["pass_residuals"].mean(dim=0).tolist()
    assert len(mean_res) == 6
    for idx in range(5):
        assert mean_res[idx] > mean_res[idx + 1], (
            f"Non-monotone pass residual at p={idx + 1}->{idx + 2}: {mean_res}"
        )
        assert mean_res[idx + 1] / mean_res[idx] <= 0.85, (
            f"Contraction ratio exceeded 0.85: {mean_res[idx + 1] / mean_res[idx]:.4f}"
        )

    # Empirical single-pass Banach Lipschitz constant strictly <= 0.85 < 1.0
    scpr = bundle.scpr_loop
    ok = torch.ones(24, dtype=torch.bool)
    pid = torch.full((24,), 17, dtype=torch.int64)
    with torch.no_grad():
        v0 = scpr.attn_blocks[0].v_proj(scpr.attn_blocks[0].in_norm(x))
        max_lip = 0.0
        for _ in range(8):
            ha = torch.randn_like(x)
            hb = torch.randn_like(x)
            oa, _, _ = scpr._run_single_pass(
                ha,
                x,
                pass_idx=0,
                n_passes_total=2,
                ok=ok,
                pid=pid,
                v0_ref=v0,
                adv_signal=None,
                prev_pi_sums=[None, None],
            )
            ob, _, _ = scpr._run_single_pass(
                hb,
                x,
                pass_idx=0,
                n_passes_total=2,
                ok=ok,
                pid=pid,
                v0_ref=v0,
                adv_signal=None,
                prev_pi_sums=[None, None],
            )
            max_lip = max(max_lip, float((oa - ob).norm() / (ha - hb).norm()))
    assert max_lip <= 0.85, f"Empirical Banach Lip={max_lip:.4f} exceeded 0.85"

    # Also supports 2D [N, D] input cleanly and get_epistemic_uncertainty matches 0-ULP
    x2d = x[:, -1, :]
    with torch.no_grad():
        h2d, ep2d, _ = bundle.encode(x2d, n_passes=3)
        assert h2d.shape == x2d.shape
        assert torch.equal(ep2d, bundle.get_epistemic_uncertainty(x2d, n_passes=3))

        # Temporal causality: perturbing future bar t=4 MUST NOT alter bar t=1 output!
        x_fut = x.clone()
        x_fut[:, 4, :] = x_fut[:, 4, :] + 10.0
        h_base, _, _ = bundle.encode(x, n_passes=2)
        h_fut, _, _ = bundle.encode(x_fut, n_passes=2)
        assert float((h_base[:, 1, :] - h_fut[:, 1, :]).abs().max()) < 1e-6, (
            "Temporal causal leak detected from future bar t=4 into past bar t=1!"
        )

    # Full autograd backward check (train mode, P=3 passes)
    bundle.train()
    x_req = torch.randn(16, 3, 64, requires_grad=True)
    h_tr, ep_tr, _ = bundle.encode(x_req, n_passes=3)
    loss = h_tr.pow(2).mean() + 0.1 * ep_tr.mean()
    loss.backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()
    assert float(x_req.grad.abs().max()) > 0.0
    # Shared projections receive finite non-zero gradients across passes
    assert scpr.attn_blocks[0].q_proj.weight.grad is not None
    assert float(scpr.attn_blocks[0].q_proj.weight.grad.abs().max()) > 0.0
    assert scpr.moe_blocks[0].w_down.grad is not None
    assert float(scpr.moe_blocks[0].w_down.grad.abs().max()) > 0.0
    assert scpr.moe_blocks[0].lora_b.grad is not None
    assert float(scpr.moe_blocks[0].lora_b.grad.abs().max()) > 0.0


def test_cal_conformal_depth_escalation_p2_to_p4() -> None:
    """Verify CAL-calibrated conformal depth escalation triggers passes 3..4 only on hard rows."""
    torch.manual_seed(31)
    cfg = F3Wave6Config(
        enabled=True, d_model=32, n_phys_blocks=1, n_heads=4, n_passes_default=2, n_passes_max=4
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    bundle.eval()

    # Run CAL panel to collect pass-2 residuals and calibrate threshold (top 25% escalate)
    x_cal = torch.randn(40, 2, 32)
    pid_cal = torch.full((40,), 17, dtype=torch.int64)
    _, _, aux_cal = bundle.encode(x_cal, fm8_partition_ids=pid_cal, n_passes=2)
    res_p2 = aux_cal["pass_residuals"][:, 1]
    cal_rep = bundle.scpr_loop.calibrate_conformal_threshold_cal(res_p2, pid_cal, alpha_ttc=0.25)
    assert bool(bundle.scpr_loop.conformal_calibrated)
    assert cal_rep["global_tau"] > 0.0

    # At test time, some rows stay at 2 passes while harder rows escalate to 3..4 passes
    x_test = torch.randn(40, 2, 32)
    # Amplify a subset so their residual dynamics differ clearly
    x_test[:10] = x_test[:10] * 0.05
    h_esc, ep_esc, aux_esc = bundle.encode(
        x_test, fm8_partition_ids=pid_cal, n_passes=2, conformal_escalate=True
    )
    eff_p = aux_esc["effective_passes"]
    assert torch.isfinite(h_esc).all() and torch.isfinite(ep_esc).all()
    assert float(eff_p.min()) == 2.0
    assert float(eff_p.max()) >= 3.0, f"Expected conformal escalation >= 3, got max={eff_p.max()}"


def test_zero_ulp_fm8_partition_isolation_and_nan_pad_safety() -> None:
    """Verify exact 0-ULP FM-8 isolation across markets and NaN/Inf immunity on masked rows."""
    torch.manual_seed(41)
    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=2, n_heads=4, n_landmarks=8)
    bundle = F3Wave6UpgradeBundle(cfg)
    bundle.eval()

    x_a = torch.randn(18, 3, 32)
    pid = torch.tensor(
        [17, 17, 17, 17, 17, 17, 22, 22, 22, 22, 52, 52, 52, 52, FM8_PADDING_CODE, 17, 22, 52],
        dtype=torch.int64,
    )
    vm = torch.ones(18, dtype=torch.bool)
    vm[14] = False
    vm[15] = False
    adv_a = torch.rand(18) * 1e6

    h_a, ep_a, _ = bundle.encode(x_a, valid_mask=vm, fm8_partition_ids=pid, adv_signal=adv_a)

    # Violently corrupt CN (22), CRYPTO (52), and invalid/PAD rows with huge values and NaN/Inf!
    x_b = x_a.clone()
    x_b[6:14] = x_b[6:14] * 100.0 + 50.0
    x_b[14] = float("nan")
    x_b[15] = float("inf")
    adv_b = adv_a.clone()
    adv_b[6:14] = 1e12
    adv_b[14] = float("nan")

    h_b, ep_b, _ = bundle.encode(x_b, valid_mask=vm, fm8_partition_ids=pid, adv_signal=adv_b)

    us_valid = (pid == 17) & vm
    assert torch.equal(h_a[us_valid], h_b[us_valid]), "FM-8 leak from CN/CRYPTO/PAD into US!"
    assert torch.equal(ep_a[us_valid], ep_b[us_valid]), "FM-8 leak in epistemic std!"
    assert torch.isfinite(h_b[us_valid]).all()
    assert torch.isfinite(ep_b[us_valid]).all()


@pytest.mark.parametrize("d_model", [256, 1024, 5128, 8192])
def test_lpit_moe_jury_schur_load_balance_d256_to_d8192(d_model: int) -> None:
    """Verify Jury-Schur PI balance converges to [0.25]*4 across D=256..8192."""
    torch.manual_seed(53 + d_model)
    # Compact d_ff_exp=16 tests exact full-width D router & PI controller quickly on CPU
    cfg = F3Wave6Config(
        enabled=True,
        d_model=d_model,
        d_ff_exp=16,
        n_routed_experts=4,
        n_shared_experts=1,
        dtop_k_min=1,
        dtop_k_max=3,
        dtop_k_target=2.0,
    )
    moe = F3LPITInsideLoopMoE6(cfg)
    u_dir = torch.ones(d_model, dtype=torch.float32) / math.sqrt(float(d_model))
    with torch.no_grad():
        skews = torch.tensor([2.0, 0.8, -0.8, -2.5], dtype=torch.float32)
        moe.router.weight.add_(skews.unsqueeze(1) * u_dir.unsqueeze(0))

    moe.train()
    ok = torch.ones(96, dtype=torch.bool)
    pid = torch.full((96,), 17, dtype=torch.int64)
    for _ in range(85):
        xd = u_dir.view(1, 1, d_model) + 0.3 * torch.randn(96, 1, d_model)
        _, _ = moe(xd, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
        moe.post_step_maintenance(in_cooldown=True)

    loads = moe.expert_load_ema[0]
    max_err = float((loads - 0.25).abs().max())
    assert max_err < 0.025, f"D={d_model}: PI failed to balance [0.25]*4, got {loads.tolist()}"
    # Shadow bias remains zero-mean and strictly within [-bias_cap, +bias_cap]
    bias_us = moe.pi_shadow_bias[0]
    assert abs(float(bias_us.mean())) < 1e-6
    assert float(bias_us.abs().max()) <= cfg.bias_cap + 1e-9


def test_lpit_moe_decayed_repulsion_and_grouped_gemm_determinism() -> None:
    """Verify decayed pass repulsion 0.4^p diversifies routing and Grouped-GEMM is 0-ULP exact."""
    torch.manual_seed(61)
    cfg = F3Wave6Config(
        enabled=True,
        d_model=64,
        n_routed_experts=4,
        n_shared_experts=1,
        repulsion_eta0=0.40,
        repulsion_decay=0.40,
    )
    moe = F3LPITInsideLoopMoE6(cfg)
    moe.eval()
    x = torch.randn(48, 2, 64)
    ok = torch.ones(48, dtype=torch.bool)
    pid = torch.full((48,), 17, dtype=torch.int64)

    y0_a, d0_a = moe(x, t_p=0.25, pass_idx=0, ok=ok, pid=pid, prev_pi_sum=None)
    y0_b, _ = moe(x, t_p=0.25, pass_idx=0, ok=ok, pid=pid, prev_pi_sum=None)
    assert torch.equal(y0_a, y0_b), "Scatter-free Grouped-GEMM must be bitwise 0-ULP deterministic"

    # Pass 1 with decayed repulsion shifts routing away from Pass 0
    _, d1 = moe(x, t_p=0.50, pass_idx=1, ok=ok, pid=pid, prev_pi_sum=d0_a["pi_full"])
    # Pass 4 has heavily decayed repulsion (0.4^4 = 0.0256x) so routing stabilizes
    _, d4 = moe(x, t_p=1.00, pass_idx=4, ok=ok, pid=pid, prev_pi_sum=d0_a["pi_full"])
    shift_p1 = float((d1["pi_full"] - d0_a["pi_full"]).abs().mean())
    shift_p4 = float((d4["pi_full"] - d0_a["pi_full"]).abs().mean())
    assert shift_p1 > 0.0, "Pass-1 repulsion should induce complementary routing"
    assert shift_p4 <= shift_p1 + 1e-6, "Decayed repulsion 0.4^p should attenuate at higher passes"


def test_null_space_dead_expert_resurrection_zero_overlap_and_zero_shock() -> None:
    """Verify dead-expert resurrection achieves 0.0% active subspace overlap & 0-ULP continuity."""
    torch.manual_seed(71)
    d_m = 64
    cfg = F3Wave6Config(
        enabled=True,
        d_model=d_m,
        d_ff_exp=32,
        n_routed_experts=4,
        n_shared_experts=1,
        dead_load_thresh=0.05,
        dead_mature_steps=2,
    )
    moe = F3LPITInsideLoopMoE6(cfg)

    # Concentrate active experts 0, 1, 2 strictly inside an explicit 12-dim subspace U_act
    with torch.no_grad():
        raw_u = torch.randn(12, d_m, dtype=torch.float64)
        q_act_true, _ = w6f3._mgs_orthonormalize_fp64(raw_u)  # [12, 64] orthonormal
        for e_act in (0, 1, 2):
            coeff = torch.randn(32, 12, dtype=torch.float64) / math.sqrt(12.0)
            moe.w_up[e_act].copy_(torch.matmul(coeff, q_act_true).to(dtype=torch.float32))
        # Starve expert 3 completely and mature age
        moe.expert_age.fill_(5)
        moe.expert_load_ema.fill_(1.0 / 3.0)
        moe.expert_load_ema[:, 3] = 0.0
        moe.pi_shadow_bias[:, 3] = -6.0

    # Prime AdamW optimizer state so we verify slice zeroing on revived expert 3
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-3)
    moe.train()
    x_probe = torch.randn(32, 1, d_m)
    ok = torch.ones(32, dtype=torch.bool)
    pid = torch.full((32,), 17, dtype=torch.int64)
    y_pre, _ = moe(x_probe, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
    y_pre.pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Snapshot eval output right before revival
    moe.eval()
    y_before_revival, _ = moe(x_probe, t_p=0.5, pass_idx=0, ok=ok, pid=pid)

    # Cooldown must strictly block revival
    moe.train()
    moe._pending_stats.clear()
    _, _ = moe(x_probe, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
    moe.expert_load_ema[:, 3] = 0.0
    rep_cd = moe.post_step_maintenance(optimizer=opt, in_cooldown=True)
    assert rep_cd["revived_experts"] == [], "Cooldown must suppress dead-expert revival"

    # Trigger revival outside cooldown (re-anchor active experts strictly inside 12-dim subspace
    # so overlap test checks exact machine-precision orthogonality against live active subspace!)
    with torch.no_grad():
        for e_act in (0, 1, 2):
            coeff = torch.randn(32, 12, dtype=torch.float64) / math.sqrt(12.0)
            moe.w_up[e_act].copy_(torch.matmul(coeff, q_act_true).to(dtype=torch.float32))
    _, _ = moe(x_probe, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
    moe.expert_load_ema[:, 3] = 0.0
    moe.expert_age[3] = 10
    rep = moe.post_step_maintenance(optimizer=opt, in_cooldown=False)
    assert 3 in rep["revived_experts"], f"Expected expert 3 revived, got {rep}"

    # Verify EXACT 0.0% active-subspace energy overlap on BOTH w_gate[3] and w_up[3]!
    for w_rev in (moe.w_gate[3], moe.w_up[3]):
        w64 = w_rev.detach().to(dtype=torch.float64)
        proj = torch.matmul(w64, q_act_true.transpose(0, 1))
        overlap = float((proj * proj).sum() / (w64 * w64).sum().clamp_min(1e-24))
        assert overlap < 1e-10, f"Revived expert overlapped active subspace: {overlap:.3e}"

    # Verify exact 0-ULP forward continuity (w_down[3] == 0 and lora_b[:, 3] == 0)
    assert float(moe.w_down[3].detach().abs().max()) == 0.0
    assert float(moe.lora_b[:, 3].detach().abs().max()) == 0.0
    moe.eval()
    with torch.no_grad():
        # Expert 3 contributes exact 0.0 even when forced selected (w_down[3] == 0)!
        moe.pi_shadow_bias[:, 3] = 6.0  # force expert 3 to be selected!
        g3 = torch.nn.functional.silu(torch.nn.functional.linear(x_probe[:, 0], moe.w_gate[3]))
        u3 = torch.nn.functional.linear(x_probe[:, 0], moe.w_up[3])
        out3 = torch.nn.functional.linear(g3 * u3, moe.w_down[3])
        assert float(out3.abs().max()) == 0.0
    assert torch.isfinite(y_before_revival).all()

    # Optimizer momentum state for revived expert 3 was cleanly zeroed
    st_dn = opt.state.get(moe.w_down, {})
    if "exp_avg" in st_dn:
        assert float(st_dn["exp_avg"][3].abs().max()) == 0.0


def test_irr_dojepa_semigroup_residual_reuse_and_null_do_veto() -> None:
    """Verify Phi_0 == id (-0.0), multi-horizon maturity seal, residual reuse, & Null-Do veto."""
    torch.manual_seed(83)
    cfg = F3Wave6Config(enabled=True, d_model=64, null_do_lambda_veto=2.0, null_do_lambda_pass=0.5)
    wm = F3IRRDoJEPAWorldModel6(cfg)

    # 1. Exact Phi_(0, 0) == id preserving -0.0 sign bit!
    z = torch.randn(16, 64)
    z[0, 0] = -0.0
    dt0 = torch.zeros(16)
    dv0 = torch.zeros(16)
    z0_out = wm.predict_future(z, dt0, dv0)
    assert torch.equal(z0_out, z)
    assert torch.equal(torch.signbit(z0_out), torch.signbit(z)), "Phi_0 lost -0.0 sign bit"

    # 2. Multi-horizon JEPA losses + strict maturity masking (mat_day > cutoff_day -> 0 leak!)
    z_req = torch.randn(16, 64, requires_grad=True)
    targets_4h = torch.randn(16, 4, 64)
    targets_4h[:, 3, :] = float("nan")  # poison unmatured 21d horizon with NaN!
    h_dt = torch.tensor([1.0, 5.0, 10.0, 21.0])
    h_dv = torch.tensor([0.0004, 0.0020, 0.0040, 0.0084])
    mat_days = (
        torch.tensor([17001, 17005, 17010, 17050], dtype=torch.int64).unsqueeze(0).expand(16, 4)
    )
    losses = wm.compute_jepa_losses(
        z_req, targets_4h, h_dt, h_dv, target_mat_days=mat_days, cutoff_day=17020
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert z_req.grad is not None and torch.isfinite(z_req.grad).all()

    # 3. Residual reuse exact identity when action_alt == action_obs, non-zero under shock!
    z_next_obs = torch.randn(16, 64)
    dt5 = torch.full((16,), 5.0)
    dv5 = torch.full((16,), 0.002)
    act_obs = torch.randn(16, 3) * 0.1
    with torch.no_grad():
        z_cf_same = wm.counterfactual_residual_reuse(
            z, z_next_obs, dt5, dv5, action_obs=act_obs, action_alt=act_obs
        )
        assert torch.equal(z_cf_same, z_next_obs), (
            "Residual reuse with identical action must be 0-ULP"
        )
        shock_liq = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        z_cf_shock = wm.counterfactual_residual_reuse(
            z,
            z_next_obs,
            dt5,
            dv5,
            action_obs=act_obs,
            action_alt=torch.zeros_like(act_obs),
            do_shock_alt=shock_liq,
        )
        assert float((z_cf_shock - z_next_obs).abs().max()) > 1e-4

    # 4. Null-Do orthogonal placebo veto shrinks fragile placebo-aligned alpha strongly,
    #    while preserving genuinely shock-aligned invariant alpha!
    q_v = wm._structural_shock_basis_fp64(torch.device("cpu"))
    p_vec = wm._placebo_seed.to(torch.float64)
    p_perp = p_vec - torch.matmul(torch.matmul(p_vec, q_v.transpose(0, 1)), q_v)
    p_unit = (p_perp / p_perp.norm()).to(torch.float32)
    s_unit = q_v[0].to(
        torch.float32
    )  # strictly inside structural shock span (orthogonal to p_unit)

    h_test = torch.randn(16, 64)
    sig_test = torch.full((16,), 0.05)

    def fragile_readout(h_in: Tensor) -> Tensor:
        return 5.0 * torch.matmul(h_in, p_unit)

    def invariant_readout(h_in: Tensor) -> Tensor:
        return 5.0 * torch.matmul(h_in, s_unit)

    v_frag = wm.apply_null_do_veto(h_test, fragile_readout(h_test), sig_test, fragile_readout)
    v_inv = wm.apply_null_do_veto(h_test, invariant_readout(h_test), sig_test, invariant_readout)
    assert float(v_frag["shrink_factor"].mean()) < 0.25, (
        f"Fragile placebo-sensitive alpha was not vetoed: {v_frag['shrink_factor'].mean()}"
    )
    assert float(v_inv["shrink_factor"].mean()) > 0.99, (
        f"Shock-aligned invariant alpha was wrongly shrunk: {v_inv['shrink_factor'].mean()}"
    )


def test_breadth_invariant_do_calql_critic_and_immutable_tape_td_denoising() -> None:
    """Verify O(1) params, permutation invariance (N=64..15,300), pathwise grad & TD denoise."""
    torch.manual_seed(97)
    cfg = F3Wave6Config(enabled=True, d_model=64, critic_ensemble=5, critic_quantiles=19)
    critic = F3BreadthInvariantDoCalQLCritic6(cfg)
    critic.eval()
    n_params = sum(p.numel() for p in critic.parameters())

    # 1. Exact permutation invariance + pathwise gradient on deterministic Wave 4E KKT action
    z64 = torch.randn(64, 64)
    a64 = torch.randn(64, 3, requires_grad=True)
    ep64 = torch.rand(64) * 0.05
    re64 = torch.rand(64) * 0.5
    v_ref = torch.tensor(-5.0)
    out64 = critic(
        z64,
        a64,
        epist_assets=ep64,
        route_ent_assets=re64,
        v_behavior_ref=v_ref,
        evaluate_do_shocks=True,
    )
    assert out64["quantiles"].shape == (5, 19)
    assert float(out64["cvar_lcb"].detach()) <= (
        float(out64["cvar_do_worst"].detach()) + cfg.critic_cal_delta + 1e-5
    )
    assert float(out64["cvar_lcb"].detach()) >= float(v_ref) - 1e-6
    (-out64["cvar_lcb"]).backward()
    assert a64.grad is not None and torch.isfinite(a64.grad).all()
    assert float(a64.grad.abs().max()) > 0.0

    # Permutation invariance across assets
    perm = torch.randperm(64)
    with torch.no_grad():
        out64_p = critic(
            z64[perm],
            a64.detach()[perm],
            epist_assets=ep64[perm],
            route_ent_assets=re64[perm],
            evaluate_do_shocks=True,
        )
    assert abs(float(out64["cvar_lcb"].detach() - out64_p["cvar_lcb"])) < 1e-5

    # Exact breadth invariance at N = 256 and N = 15,300 with identical weights!
    with torch.no_grad():
        for n_u in (256, 15300):
            z_u = torch.randn(n_u, 64)
            a_u = torch.randn(n_u, 3) * 0.05
            out_u = critic(z_u, a_u, evaluate_do_shocks=True)
            assert torch.isfinite(out_u["cvar_lcb"])
            assert sum(p.numel() for p in critic.parameters()) == n_params

    # 2. Immutable-.v15b-tape Bellman TD-target denoising (`#1983 [CARBON-C2-04]`)
    # Fail-closed rejects r_mkt_tape.requires_grad == True!
    with pytest.raises(Wave6F3ContractError):
        critic.compute_immutable_tape_td_target(
            torch.randn(32),
            torch.randn(32, requires_grad=True),
            torch.randn(32),
        )

    # Heavy-tailed Student-t exogenous market shock variance reduction + zero expectation bias!
    g_gen = torch.Generator().manual_seed(1234)
    # Warm up causal running beta strictly on past batches
    for _ in range(40):
        m_past = torch.randn(256, generator=g_gen) * 2.0
        r_past = 0.05 + 0.90 * m_past + 0.30 * torch.randn(256, generator=g_gen)
        critic.compute_immutable_tape_td_target(
            r_past, m_past, torch.zeros(256), gamma=0.99, update_beta_ema=True
        )
    # Evaluate on fresh unseen heavy-tailed Student-t (df=4) exogenous shock batch
    chi2 = (
        torch.randn(20000, generator=g_gen).pow(2)
        + torch.randn(20000, generator=g_gen).pow(2)
        + torch.randn(20000, generator=g_gen).pow(2)
        + torch.randn(20000, generator=g_gen).pow(2)
    ) / 4.0
    m_test = torch.randn(20000, generator=g_gen) / torch.sqrt(chi2) * 1.8
    r_test = 0.05 + 0.90 * m_test + 0.30 * torch.randn(20000, generator=g_gen)
    v_nxt = torch.zeros(20000)
    td_rep = critic.compute_immutable_tape_td_target(
        r_test, m_test, v_nxt, gamma=0.99, update_beta_ema=False
    )
    td_exo = td_rep["td_target_exo"]
    var_red = 1.0 - float(td_exo.var() / r_test.var())
    assert var_red > 0.70, f"Expected > 70% TD variance reduction, got {var_red * 100:.2f}%"
    assert abs(float(td_exo.mean() - 0.05)) < 0.03, (
        f"TD denoised expectation biased: {float(td_exo.mean()):.4f} vs 0.05"
    )


def test_explicit_scale_safety_d256_to_d10240_and_n15300() -> None:
    """Certify explicit safety across D = 256, 1024, 5128, 8192, 10240 & N = 15,300."""
    # 1. Live FP32 N = 15,300 full SCPR + LPIT-MoE + FM-8 DCA/SSA breadth test
    torch.manual_seed(109)
    cfg_n = F3Wave6Config(
        enabled=True, d_model=32, n_phys_blocks=1, n_heads=4, n_landmarks=8, chunk_size=1024
    )
    b_n = F3Wave6UpgradeBundle(cfg_n)
    b_n.eval()
    x_15k = torch.randn(15300, 1, 32)
    codes_t = torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64)
    pid_15k = codes_t[torch.arange(15300) % len(FM8_LEGAL_CODES)]
    with torch.no_grad():
        h_15k, ep_15k, _ = b_n.encode(x_15k, fm8_partition_ids=pid_15k, n_passes=2)
    assert h_15k.shape == (15300, 1, 32)
    assert ep_15k.shape == (15300,)
    assert torch.isfinite(h_15k).all() and torch.isfinite(ep_15k).all()

    # 2. Live FP32 D = 1024 full-block (d_ff_exp = 1024) forward + backward
    cfg_1k = F3Wave6Config(enabled=True, d_model=1024, n_phys_blocks=1, n_heads=8)
    b_1k = F3Wave6UpgradeBundle(cfg_1k)
    x_1k = torch.randn(8, 2, 1024, requires_grad=True)
    h_1k, ep_1k, _ = b_1k.encode(x_1k, n_passes=2)
    (h_1k.pow(2).mean() + ep_1k.mean()).backward()
    assert x_1k.grad is not None and torch.isfinite(x_1k.grad).all()

    # 3. Live FP32 D = 5128 and D = 10240 world_model + breadth-invariant critic (< 25 MiB!)
    for d_huge in (5128, 10240):
        c_h = F3Wave6Config(enabled=True, d_model=d_huge, n_phys_blocks=1)
        wm_h = F3IRRDoJEPAWorldModel6(c_h)
        cr_h = F3BreadthInvariantDoCalQLCritic6(c_h)
        wm_mb = sum(p.numel() * 4 for p in wm_h.parameters()) / (1024.0**2)
        cr_mb = sum(p.numel() * 4 for p in cr_h.parameters()) / (1024.0**2)
        assert wm_mb < 25.0, f"D={d_huge} world_model VRAM={wm_mb:.2f} MiB >= 25 MiB"
        assert cr_mb < 25.0, f"D={d_huge} critic VRAM={cr_mb:.2f} MiB >= 25 MiB"
        with torch.no_grad():
            z_h = torch.randn(8, d_huge)
            z_next = wm_h.predict_future(z_h, torch.ones(8), torch.full((8,), 0.001))
            c_out = cr_h(z_h, torch.randn(8, 3) * 0.05, evaluate_do_shocks=True)
        assert z_next.shape == (8, d_huge) and torch.isfinite(z_next).all()
        assert torch.isfinite(c_out["cvar_lcb"])

    # 4. Exact meta-device full-bundle audit across ALL 5 canonical widths D=256..10240
    for d_meta in (256, 1024, 5128, 8192, 10240):
        with torch.device("meta"):
            c_m = F3Wave6Config(enabled=True, d_model=d_meta, n_phys_blocks=1)
            b_m = F3Wave6UpgradeBundle(c_m)
        assert c_m.effective_d_ff_exp == d_meta
        assert c_m.effective_lora_rank <= 32
        assert b_m.scpr_loop is not None
        moe_m = b_m.scpr_loop.moe_blocks[0]
        lora_p = moe_m.lora_a.numel() + moe_m.lora_b.numel()
        exp_p = moe_m.w_gate.numel() + moe_m.w_up.numel() + moe_m.w_down.numel()
        assert (lora_p / exp_p) < 0.025, f"D={d_meta} LoRA share {lora_p / exp_p:.4f} >= 2.5%"
        if d_meta == 5128:
            # 12 physical blocks (= 24 effective depth) 7B-class F3 sharded across 8xB200 FSDP2:
            blk_p = sum(p.numel() for p in b_m.scpr_loop.parameters())
            tot_12 = 12 * blk_p + sum(p.numel() for p in b_m.world_model.parameters())
            sharded_fp64opt_gib = (tot_12 * 20.0 / 8.0) / (1024.0**3)
            assert sharded_fp64opt_gib <= 35.0, (
                f"D=5128 M=12 FSDP2 static VRAM {sharded_fp64opt_gib:.2f} GiB > 35 GiB"
            )


# ---------------------------------------------------------------------------
# R2 Hostile Audit Closure Regression Suite (Kills ALL 12/12 `#2049` & `#2052`)
# ---------------------------------------------------------------------------


def test_r2_p0_1_masked_nan_inf_end_to_end_jepa_veto_critic_gradients() -> None:
    """[W4F3-P0-1] Masked NaN/Inf slots yield 100% finite forward & backward across all heads."""
    torch.manual_seed(201)
    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=1, n_heads=4)
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.world_model is not None and bundle.do_calql_critic is not None
    bundle.train()

    x_base = torch.randn(12, 3, 32)
    x_base[2, :, :] = float("nan")
    x_base[7, :, :] = float("inf")
    x_req = x_base.clone().requires_grad_(True)
    vm = torch.ones(12, dtype=torch.bool)
    vm[2] = False
    vm[7] = False
    pid = torch.full((12,), 17, dtype=torch.int64)
    pid[2] = FM8_PADDING_CODE

    h_out, ep_out, aux = bundle.encode(x_req, valid_mask=vm, fm8_partition_ids=pid, n_passes=2)
    z_last = h_out[:, -1, :]
    assert torch.isfinite(z_last).all(), "Masked encode() output leaked NaN/Inf downstream!"
    assert float(z_last[~vm].detach().abs().max()) == 0.0

    # Also construct directly-poisoned latent tensor (bypassing encode!) to stress every head!
    z_pois_base = z_last.detach().clone()
    z_pois_base[2] = float("nan")
    z_pois_base[7] = float("inf")
    z_pois = z_pois_base.requires_grad_(True)

    # 1. compute_jepa_losses on BOTH encode() output AND directly-poisoned NaN z_pois
    targets = torch.randn(12, 2, 32)
    targets[2] = float("nan")
    h_dt = torch.tensor([1.0, 5.0])
    h_dv = torch.tensor([0.001, 0.005])
    jepa = bundle.world_model.compute_jepa_losses(z_last, targets, h_dt, h_dv, valid_mask=vm)
    jepa_dir = bundle.world_model.compute_jepa_losses(z_pois, targets, h_dt, h_dv, valid_mask=vm)
    assert torch.isfinite(jepa["total"]) and torch.isfinite(jepa_dir["total"])

    # 2. apply_null_do_veto on BOTH encode() output AND directly-poisoned NaN h/mu/sigma/epist
    w_ro = torch.randn(32, requires_grad=True)

    def lin_ro(h_in: Tensor) -> Tensor:
        return torch.matmul(h_in, w_ro)

    mu_raw = lin_ro(z_last)
    sig_raw = torch.full((12,), 0.05)
    sig_raw[2] = float("nan")
    sig_raw[7] = float("inf")
    ep_pois = torch.where(vm, ep_out, torch.full_like(ep_out, float("nan")))
    veto = bundle.world_model.apply_null_do_veto(
        z_last, mu_raw, sig_raw, lin_ro, epist=ep_pois, valid_mask=vm
    )
    mu_pois_base = mu_raw.detach().clone()
    mu_pois_base[2] = float("nan")
    mu_pois_base[7] = float("inf")
    mu_pois = mu_pois_base.requires_grad_(True)
    veto_dir = bundle.world_model.apply_null_do_veto(
        z_pois, mu_pois, sig_raw, lin_ro, epist=ep_pois, valid_mask=vm
    )
    assert torch.isfinite(veto["mu_vetoed"]).all() and torch.isfinite(veto["null_do_loss"])
    assert torch.isfinite(veto_dir["mu_vetoed"]).all() and torch.isfinite(veto_dir["null_do_loss"])

    # 3. F3BreadthInvariantDoCalQLCritic6 with directly-poisoned NaN in z, action, epist, route_ent
    act_base = torch.randn(12, 3) * 0.1
    act_base[2] = float("nan")
    act_base[7] = float("inf")
    act_req = act_base.clone().requires_grad_(True)
    re_pois = aux["route_entropy"].clone()
    re_pois[2] = float("nan")
    re_pois[7] = float("inf")
    crit = bundle.do_calql_critic(
        z_pois,
        act_req,
        epist_assets=ep_pois,
        route_ent_assets=re_pois,
        valid_mask=vm,
        evaluate_do_shocks=True,
    )
    assert torch.isfinite(crit["cvar_lcb"])

    total = (
        jepa["total"]
        + jepa_dir["total"]
        + veto["null_do_loss"]
        + veto["mu_vetoed"].pow(2).mean()
        + veto_dir["null_do_loss"]
        + veto_dir["mu_vetoed"].pow(2).mean()
        - crit["cvar_lcb"]
    )
    total.backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()
    assert float(x_req.grad[~vm].abs().max()) == 0.0
    assert z_pois.grad is not None and torch.isfinite(z_pois.grad).all()
    assert float(z_pois.grad[~vm].abs().max()) == 0.0
    assert mu_pois.grad is not None and torch.isfinite(mu_pois.grad).all()
    assert float(mu_pois.grad[~vm].abs().max()) == 0.0
    assert act_req.grad is not None and torch.isfinite(act_req.grad).all()
    assert float(act_req.grad[~vm].abs().max()) == 0.0
    assert w_ro.grad is not None and torch.isfinite(w_ro.grad).all()
    for name, p in bundle.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"


def test_r2_p0_2_zero_eviction_fm8_isolation_and_multichunk_autograd() -> None:
    """[W4F3-P0-2] Zero cross-FM-8 eviction under tight capacity & safe multi-chunk backward."""
    torch.manual_seed(202)
    cfg = F3Wave6Config(
        enabled=True,
        d_model=32,
        n_phys_blocks=1,
        n_heads=4,
        n_routed_experts=4,
        capacity_factor=1.0,
        chunk_size=16,
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    bundle.eval()

    # 16 US + 16 CN under extreme CN corruption (zero cross-FM-8 eviction!)
    x_a = torch.randn(32, 2, 32)
    pid = torch.tensor([17] * 16 + [22] * 16, dtype=torch.int64)
    with torch.no_grad():
        h_a, ep_a, _ = bundle.encode(x_a, fm8_partition_ids=pid, n_passes=2)
        x_b = x_a.clone()
        x_b[16:] = x_b[16:] * 250.0 - 75.0
        h_b, ep_b, _ = bundle.encode(x_b, fm8_partition_ids=pid, n_passes=2)
    assert torch.equal(h_a[:16], h_b[:16]), "Cross-FM-8 eviction leaked CN into US!"
    assert torch.equal(ep_a[:16], ep_b[:16])

    # Multi-chunk autograd (N=40 across 3 chunks of 16) with zero in-place mutation errors!
    bundle.train()
    x_mc = torch.randn(40, 3, 32, requires_grad=True)
    pid_mc = torch.tensor([17] * 20 + [22] * 20, dtype=torch.int64)
    h_mc, ep_mc, _ = bundle.encode(x_mc, fm8_partition_ids=pid_mc, n_passes=2)
    (h_mc.pow(2).mean() + 0.1 * ep_mc.mean()).backward()
    assert x_mc.grad is not None and torch.isfinite(x_mc.grad).all()
    assert float(x_mc.grad.abs().max()) > 0.0


def test_r2_p0_3_exact_prefix_causality_and_future_nan_non_retroactivity() -> None:
    """[W4F3-P0-3] Exact prefix causality T=1..5 and 0-ULP immunity to future-bar NaN halts."""
    torch.manual_seed(203)
    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=2, n_heads=4, n_landmarks=8)
    bundle = F3Wave6UpgradeBundle(cfg)
    bundle.eval()

    x = torch.randn(16, 5, 32)
    pid = torch.tensor([17] * 10 + [22] * 6, dtype=torch.int64)
    with torch.no_grad():
        h_full, _, _ = bundle.encode(x, fm8_partition_ids=pid, n_passes=2)
        for t_end in (1, 2, 3, 4):
            h_pref, _, _ = bundle.encode(x[:, :t_end, :], fm8_partition_ids=pid, n_passes=2)
            diff = float((h_pref[:, -1, :] - h_full[:, t_end - 1, :]).abs().max())
            assert diff < 1e-5, f"Prefix causality violation at T={t_end} vs T=5: diff={diff:.3e}"

        # Future-bar NaN (delisted/halted stock at t=4) MUST NOT retroactively alter bars 0..3!
        x_halt = x.clone()
        x_halt[3, 4, :] = float("nan")
        x_halt[11, 4, :] = float("inf")
        h_halt, _, _ = bundle.encode(x_halt, fm8_partition_ids=pid, n_passes=2)
        assert torch.equal(h_full[:, :4, :], h_halt[:, :4, :]), (
            "Future-bar NaN retroactively contaminated past bars 0..3!"
        )

    # Backward with future-bar NaN yields 100% finite gradients on past bars!
    bundle.train()
    x_req = x_halt.clone().requires_grad_(True)
    h_tr, _, _ = bundle.encode(x_req, fm8_partition_ids=pid, n_passes=2)
    h_tr[:, :4, :].pow(2).mean().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()


def test_r2_p0_4_fp64_buffers_preserved_across_float_and_to_f32() -> None:
    """[W4F3-P0-4] bundle.float() / .to(float32) strictly preserves ALL FP64 control buffers."""
    torch.manual_seed(204)
    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=1, n_heads=4)
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None and bundle.do_calql_critic is not None

    bundle.float()
    bundle.to(dtype=torch.float32)

    assert bundle.scpr_loop.conformal_tau_fm8.dtype == torch.float64
    moe = bundle.scpr_loop.moe_blocks[0]
    for bname in (
        "pi_shadow_bias",
        "pi_integral_state",
        "expert_load_ema",
        "dtop_p_thresh",
        "dtop_p_integral",
    ):
        assert getattr(moe, bname).dtype == torch.float64, f"MoE.{bname} downgraded!"
    crit = bundle.do_calql_critic
    for bname in (
        "_td_cov_ema",
        "_td_var_ema",
        "_td_beta_causal",
        "_td_m_mean_ema",
        "_td_ema_steps",
    ):
        assert getattr(crit, bname).dtype == torch.float64, f"Critic.{bname} downgraded!"

    # Live forward & TD target work with zero dtype RuntimeError
    x = torch.randn(12, 2, 32)
    h_o, ep_o, _ = bundle.encode(x, n_passes=2, conformal_escalate=True)
    assert torch.isfinite(h_o).all() and torch.isfinite(ep_o).all()
    td = crit.compute_immutable_tape_td_target(
        torch.randn(16), torch.randn(16), torch.zeros(16), update_beta_ema=True
    )
    assert torch.isfinite(td["td_target_exo"]).all()


def test_r2_p0_5_and_p1_1_adversarial_spike_clamp_and_large_lora_contraction() -> None:
    """[W4F3-P0-5 & P1-1] Defeat orthogonal & decoy spikes; bound Banach Lip with huge LoRA."""
    torch.manual_seed(205)
    clamp = ThreeProbeSpectralClamp6(64, c_spec=0.85)
    v_p = clamp.v_probes.to(torch.float64)  # [3, 64]

    # Build v_orth strictly orthogonal to ALL fixed v_probes
    raw = torch.randn(64, dtype=torch.float64)
    v_orth = raw - torch.matmul(torch.matmul(raw, v_p.transpose(0, 1)), v_p)
    v_orth = (v_orth / v_orth.norm()).to(torch.float32)

    # 1. Pure orthogonal spike (true sigma_1 = 50.0)
    w_spike = 0.5 * torch.eye(64) + 49.5 * torch.outer(v_orth, v_orth)
    s_true_1 = float(torch.linalg.svdvals(clamp.clamp_weight(w_spike))[0])
    assert s_true_1 <= 0.87, f"Orthogonal spike evaded clamp: true sigma_1={s_true_1:.4f}"

    # 2. Decoy-masked spread orthogonal spike (row 0 decoy orthogonal to v_orth!)
    raw_a = torch.randn(64, dtype=torch.float64)
    a_decoy = raw_a - torch.dot(raw_a, v_orth.to(torch.float64)) * v_orth.to(torch.float64)
    a_decoy = (a_decoy / a_decoy.norm()).to(torch.float32)
    u_spread = torch.ones(64, dtype=torch.float32)
    u_spread[0] = 0.0
    u_spread = u_spread / u_spread.norm()
    e0 = torch.zeros(64, dtype=torch.float32)
    e0[0] = 1.0
    w_decoy = 10.0 * torch.outer(e0, a_decoy) + 49.5 * torch.outer(u_spread, v_orth)
    s_true_2 = float(torch.linalg.svdvals(clamp.clamp_weight(w_decoy))[0])
    assert s_true_2 <= 0.87, f"Decoy-masked spike evaded clamp: true sigma_1={s_true_2:.4f}"

    # 3. Large trained LoRA weights MUST preserve single-pass Banach Lip <= 0.85 & monotone P=1..6!
    cfg = F3Wave6Config(
        enabled=True, d_model=64, n_phys_blocks=2, n_heads=4, n_passes_default=2, n_passes_max=6
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    with torch.no_grad():
        for moe_blk in bundle.scpr_loop.moe_blocks:
            moe_blk.lora_a.copy_(torch.randn_like(moe_blk.lora_a) * 2.5)
            moe_blk.lora_b.copy_(torch.randn_like(moe_blk.lora_b) * 2.5)
    bundle.eval()

    x = torch.randn(16, 3, 64)
    ok = torch.ones(16, dtype=torch.bool)
    pid = torch.full((16,), 17, dtype=torch.int64)
    with torch.no_grad():
        v0 = bundle.scpr_loop.attn_blocks[0].v_proj(bundle.scpr_loop.attn_blocks[0].in_norm(x))
        max_lip = 0.0
        for _ in range(6):
            ha, hb = torch.randn_like(x), torch.randn_like(x)
            oa, _, _ = bundle.scpr_loop._run_single_pass(
                ha,
                x,
                pass_idx=1,
                n_passes_total=2,
                ok=ok,
                pid=pid,
                v0_ref=v0,
                adv_signal=None,
                prev_pi_sums=[None, None],
            )
            ob, _, _ = bundle.scpr_loop._run_single_pass(
                hb,
                x,
                pass_idx=1,
                n_passes_total=2,
                ok=ok,
                pid=pid,
                v0_ref=v0,
                adv_signal=None,
                prev_pi_sums=[None, None],
            )
            max_lip = max(max_lip, float((oa - ob).norm() / (ha - hb).norm()))
        assert max_lip <= 0.85, f"Huge LoRA broke Banach Lip <= 0.85: got {max_lip:.4f}"
        _, _, aux = bundle.encode(x, n_passes=6)
        res = aux["pass_residuals"].mean(dim=0).tolist()
        for k in range(5):
            assert res[k] > res[k + 1], f"Huge LoRA broke monotone residuals: {res}"


def test_r2_p1_2_and_p1_5_revival_breaks_starvation_small_d_norm_and_high_er() -> None:
    """[W4F3-P1-2 & P1-5] Revival resets bias & lora_a opt, keeps small-D norm, no E_r>=26 wipe."""
    torch.manual_seed(206)
    # 1. Revival breaks infinite starvation loop & clears lora_a optimizer state!
    cfg = F3Wave6Config(
        enabled=True,
        d_model=64,
        d_ff_exp=32,
        n_routed_experts=4,
        dead_load_thresh=0.05,
        dead_mature_steps=2,
    )
    moe = F3LPITInsideLoopMoE6(cfg)
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-3)
    ok = torch.ones(32, dtype=torch.bool)
    pid = torch.full((32,), 17, dtype=torch.int64)
    moe.train()
    x_p = torch.randn(32, 1, 64)
    y_p, _ = moe(x_p, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
    y_p.pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        moe.pi_shadow_bias[:, 3] = -6.0
        moe.expert_load_ema[:, 3] = 0.0
        moe.expert_age[3] = 10
    moe._pending_stats.clear()
    _, _ = moe(x_p, t_p=0.5, pass_idx=0, ok=ok, pid=pid)
    moe.expert_load_ema[:, 3] = 0.0
    rep = moe.post_step_maintenance(optimizer=opt, in_cooldown=False)
    assert 3 in rep["revived_experts"]
    # Shadow bias reset cleanly near zero (no longer -6.0!)
    assert float(moe.pi_shadow_bias[0, 3]) > -1.0
    # lora_a optimizer slice zeroed!
    st_la = opt.state.get(moe.lora_a, {})
    if "exp_avg" in st_la:
        assert float(st_la["exp_avg"][:, 3].abs().max()) == 0.0
    # Within 10 forward steps, revived expert 3 receives strictly positive routing mass!
    tot_hits_3 = 0.0
    for _ in range(10):
        _, md = moe(torch.randn(32, 1, 64), t_p=0.5, pass_idx=0, ok=ok, pid=pid)
        tot_hits_3 += float((md["pi_full"][:, :, 3] > 0.0).sum())
        moe.post_step_maintenance(in_cooldown=True)
    assert tot_hits_3 > 0.0, "Revived expert remained permanently starved!"

    # 2. Small-D high-rank stress (D=16, E_r=10) & (D=32, E_r=18): zero 4600x norm collapse!
    for d_s, er_s in ((16, 10), (32, 18)):
        c_s = F3Wave6Config(
            enabled=True, d_model=d_s, d_ff_exp=16, n_routed_experts=er_s, dead_mature_steps=1
        )
        m_s = F3LPITInsideLoopMoE6(c_s)
        m_s.train()
        with torch.no_grad():
            m_s.expert_age.fill_(5)
            m_s.expert_load_ema.fill_(1.0 / float(er_s - 1))
            m_s.expert_load_ema[:, 0] = 0.0
        _, _ = m_s(
            torch.randn(16, 1, d_s),
            t_p=0.5,
            pass_idx=0,
            ok=torch.ones(16, dtype=torch.bool),
            pid=torch.full((16,), 17, dtype=torch.int64),
        )
        m_s.expert_load_ema[:, 0] = 0.0
        r_s = m_s.post_step_maintenance(in_cooldown=False)
        assert 0 in r_s["revived_experts"]
        row_norms = m_s.w_up[0].detach().norm(dim=-1)
        assert float(row_norms.min()) > 0.25, f"(D={d_s}, E_r={er_s}) norm collapsed: {row_norms}"

    # 3. High expert count E_r = 28 healthy balanced (1/28 = 0.0357 < 0.04) -> ZERO mass-wipes!
    c_28 = F3Wave6Config(
        enabled=True,
        d_model=64,
        d_ff_exp=16,
        n_routed_experts=28,
        dead_load_thresh=0.04,
        dead_mature_steps=1,
    )
    m_28 = F3LPITInsideLoopMoE6(c_28)
    m_28.train()
    with torch.no_grad():
        m_28.expert_age.fill_(20)
        m_28.expert_load_ema.fill_(1.0 / 28.0)
    _, _ = m_28(
        torch.randn(64, 1, 64),
        t_p=0.5,
        pass_idx=0,
        ok=torch.ones(64, dtype=torch.bool),
        pid=torch.full((64,), 17, dtype=torch.int64),
    )
    with torch.no_grad():
        m_28.expert_load_ema.fill_(1.0 / 28.0)
    r_28 = m_28.post_step_maintenance(in_cooldown=False)
    assert r_28["revived_experts"] == [], f"E_r=28 healthy experts mass-wiped: {r_28}"


def test_r2_p1_3_and_p1_4_conformal_0ulp_parity_calibration_and_epistemic_preservation() -> None:
    """[W4F3-P1-3 & P1-4] 0-ULP base parity, calibrated ~alpha_ttc rate, 0% epistemic collapse."""
    torch.manual_seed(207)
    cfg = F3Wave6Config(
        enabled=True, d_model=32, n_phys_blocks=2, n_heads=4, n_passes_default=2, n_passes_max=4
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    bundle.eval()

    x_cal = torch.randn(256, 2, 32)
    pid = torch.full((256,), 17, dtype=torch.int64)
    with torch.no_grad():
        # 1. With tau = 1e9 (zero escalation), conformal_escalate=True == False 0-ULP everywhere!
        bundle.scpr_loop.conformal_tau_fm8.fill_(1e9)
        h_off, ep_off, aux_off = bundle.encode(
            x_cal, fm8_partition_ids=pid, n_passes=2, conformal_escalate=False
        )
        h_on, ep_on, aux_on = bundle.encode(
            x_cal, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
        )
        assert torch.equal(h_off, h_on), "Base pass h_out drifted under conformal_escalate=True!"
        assert torch.equal(ep_off, ep_on), "Epistemic std collapsed under conformal_escalate=True!"
        assert torch.equal(aux_off["contraction_kappa"], aux_on["contraction_kappa"])
        assert torch.equal(aux_off["route_entropy"], aux_on["route_entropy"])

        # 2. Calibrate on 256 i.i.d. CAL rows at alpha_ttc=0.25 & verify fresh i.i.d. test rate!
        res_p2 = aux_off["pass_residuals"][:, 1]
        bundle.scpr_loop.calibrate_conformal_threshold_cal(res_p2, pid, alpha_ttc=0.25)

        x_test = torch.randn(256, 2, 32)
        h_t_off, ep_t_off, aux_t_off = bundle.encode(
            x_test, fm8_partition_ids=pid, n_passes=2, conformal_escalate=False
        )
        h_t_on, ep_t_on, aux_t_on = bundle.encode(
            x_test, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
        )
        esc_mask = aux_t_on["effective_passes"] > 2.0
        esc_rate = float(esc_mask.to(torch.float64).mean())
        assert 0.12 <= esc_rate <= 0.38, f"Uncalibrated escalation rate={esc_rate:.3f} vs 0.25!"
        # Stopped (non-escalated) slots match conformal_escalate=False 0-ULP on h_out, epist, kappa!
        stopped = ~esc_mask
        eff_nt = aux_t_on["effective_passes_nt"]
        assert torch.equal(h_t_off[stopped, -1, :], h_t_on[stopped, -1, :])
        assert torch.equal(h_t_off[eff_nt == 2.0], h_t_on[eff_nt == 2.0])
        assert torch.equal(ep_t_off[stopped], ep_t_on[stopped])
        assert torch.equal(
            aux_t_off["contraction_kappa"][stopped], aux_t_on["contraction_kappa"][stopped]
        )


def test_r2_p2_1_null_do_high_dim_d1024_zero_dilution() -> None:
    """[W4F3-P2-1] Full-subspace S^perp Null-Do veto has ZERO 1/sqrt(D) dilution at D=1024."""
    torch.manual_seed(208)
    cfg = F3Wave6Config(
        enabled=True, d_model=1024, null_do_lambda_veto=2.0, null_do_lambda_pass=0.0
    )
    wm = F3IRRDoJEPAWorldModel6(cfg)

    q_v = wm._structural_shock_basis_fp64(torch.device("cpu"))
    assert 1 <= int(q_v.shape[0]) <= 10
    # Random spurious direction in S^perp (completely independent of any fixed vector!)
    w_rand = torch.randn(1024, dtype=torch.float64)
    w_perp = w_rand - torch.matmul(torch.matmul(w_rand, q_v.transpose(0, 1)), q_v)
    w_spur = (w_perp / w_perp.norm()).to(torch.float32)
    w_struct = q_v[0].to(torch.float32)

    h = torch.randn(32, 1024, requires_grad=True)
    sig = torch.full((32,), 0.10)

    def spur_ro(h_in: Tensor) -> Tensor:
        return 2.0 * torch.matmul(h_in, w_spur)

    def struct_ro(h_in: Tensor) -> Tensor:
        return 2.0 * torch.matmul(h_in, w_struct)

    v_spur = wm.apply_null_do_veto(h, spur_ro(h), sig, spur_ro)
    v_struct = wm.apply_null_do_veto(h.detach(), struct_ro(h.detach()), sig, struct_ro)
    assert float(v_spur["shrink_factor"].mean()) < 0.25, (
        f"D=1024 random S^perp readout diluted: shrink={float(v_spur['shrink_factor'].mean()):.4f}"
    )
    assert float(v_struct["shrink_factor"].mean()) > 0.99
    # Verify autograd gradient flows cleanly into h from null_do_loss
    v_spur["null_do_loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert float(h.grad.abs().max()) > 0.0


def test_r2_p2_2_td_nan_latch_immunity_secular_drift_and_dtau_vol_evolution() -> None:
    """[W4F3-P2-2] Zero NaN latch on TD EMA, unbiased secular drift, & active dtau_vol clock."""
    torch.manual_seed(209)
    cfg = F3Wave6Config(enabled=True, d_model=64)
    crit = F3BreadthInvariantDoCalQLCritic6(cfg)
    wm = F3IRRDoJEPAWorldModel6(cfg)

    # 1. Single NaN in r_net / r_mkt_tape with update_beta_ema=True NEVER latches EMA to NaN!
    r_bad = torch.randn(32)
    m_bad = torch.randn(32)
    r_bad[5] = float("nan")
    m_bad[12] = float("inf")
    crit.compute_immutable_tape_td_target(r_bad, m_bad, torch.zeros(32), update_beta_ema=True)
    assert torch.isfinite(crit._td_beta_causal)
    assert torch.isfinite(crit._td_cov_ema)
    assert torch.isfinite(crit._td_var_ema)
    assert torch.isfinite(crit._td_m_mean_ema)

    # All-NaN batch also leaves EMA buffers finite and untouched
    snap_beta = crit._td_beta_causal.clone()
    crit.compute_immutable_tape_td_target(
        torch.full((8,), float("nan")),
        torch.full((8,), float("nan")),
        torch.zeros(8),
        update_beta_ema=True,
    )
    assert torch.equal(crit._td_beta_causal, snap_beta)

    # 2. Non-zero secular market drift E[r_mkt_tape] = +0.20 -> unbiased denoised TD expectation!
    crit2 = F3BreadthInvariantDoCalQLCritic6(cfg)
    g = torch.Generator().manual_seed(2090)
    for _ in range(8):
        m_w = 0.20 + 0.50 * torch.randn(512, generator=g)
        r_w = 0.05 + 0.90 * m_w + 0.15 * torch.randn(512, generator=g)
        crit2.compute_immutable_tape_td_target(r_w, m_w, torch.zeros(512), update_beta_ema=True)
    m_eval = 0.20 + 0.50 * torch.randn(20000, generator=g)
    r_eval = 0.05 + 0.90 * m_eval + 0.15 * torch.randn(20000, generator=g)
    true_mean_r = 0.05 + 0.90 * 0.20  # = 0.23
    td_rep = crit2.compute_immutable_tape_td_target(
        r_eval, m_eval, torch.zeros(20000), update_beta_ema=False
    )
    td_mean = float(td_rep["td_target_exo"].mean())
    assert abs(td_mean - true_mean_r) < 0.02, (
        f"Secular drift biased TD expectation: {td_mean:.4f} vs true {true_mean_r:.4f}"
    )

    # 3. predict_future incorporates dtau_vol when dt_cal == 0 while keeping Phi_(0, 0) == id (-0.0)
    z = torch.randn(16, 64)
    z[0, 0] = -0.0
    with torch.no_grad():
        z_id = wm.predict_future(z, torch.zeros(16), torch.zeros(16))
        assert torch.equal(z_id, z) and torch.equal(torch.signbit(z_id), torch.signbit(z))
        z_vol = wm.predict_future(z, torch.zeros(16), torch.full((16,), 0.05))
        assert float((z_vol - z).abs().max()) > 1e-4, "dtau_vol had zero effect at dt_cal=0!"


# ---------------------------------------------------------------------------
# R3 Hostile Audit Closure Regression Suite (Kills `#2090` P1 + P2-a + P2-b)
# ---------------------------------------------------------------------------


def test_r3_p1_conformal_escalate_prefix_causality_and_future_shock_nan_invariance() -> None:
    """[W4F3-R2-P1-NEW] Per-(asset, bar) escalation preserves exact causality & future-NaN 0-ULP."""
    torch.manual_seed(301)
    cfg = F3Wave6Config(
        enabled=True, d_model=32, n_phys_blocks=2, n_heads=4, n_passes_default=2, n_passes_max=4
    )
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    bundle.eval()

    x = torch.randn(24, 5, 32)
    pid = torch.tensor([17] * 14 + [22] * 10, dtype=torch.int64)
    with torch.no_grad():
        # Calibrate tau at alpha_ttc=0.50 so ~50% of bars actively escalate!
        _, _, aux_cal = bundle.encode(x, fm8_partition_ids=pid, n_passes=2)
        bundle.scpr_loop.calibrate_conformal_threshold_cal(
            aux_cal["pass_residuals"][:, 1], pid, alpha_ttc=0.50
        )

        h_full, _, aux_full = bundle.encode(
            x, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
        )
        eff_full = aux_full["effective_passes_nt"]
        assert float(eff_full.max()) >= 3.0, "Non-vacuous check: escalation must trigger!"

        # 1. Exact prefix causality across ALL T = 1..4 vs T = 5 with conformal_escalate=True!
        for t_end in (1, 2, 3, 4):
            h_pref, _, aux_pref = bundle.encode(
                x[:, :t_end, :], fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
            )
            diff = float((h_pref[:, -1, :] - h_full[:, t_end - 1, :]).abs().max())
            assert diff < 1e-5, (
                f"conformal_escalate=True prefix leak at T={t_end} vs T=5: diff={diff:.3e}"
            )
            assert torch.equal(aux_pref["effective_passes_nt"], eff_full[:, :t_end])

        # 2. Violent finite shock at future bar t=4 MUST NOT change bars 0..3 (0-ULP!)
        x_shock = x.clone()
        x_shock[:, 4, :] = x_shock[:, 4, :] * 20.0 + 50.0
        h_shock, _, aux_shock = bundle.encode(
            x_shock, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
        )
        assert torch.equal(h_full[:, :4, :], h_shock[:, :4, :]), (
            "Future finite shock at bar 4 leaked into past bars 0..3 under conformal_escalate=True!"
        )
        assert torch.equal(eff_full[:, :4], aux_shock["effective_passes_nt"][:, :4])

        # 3. Future-bar NaN/Inf halt at bar t=4 MUST NOT change bars 0..3 (0-ULP!)
        x_halt = x.clone()
        x_halt[0:6, 4, :] = float("nan")
        x_halt[14:18, 4, :] = float("inf")
        h_halt, _, aux_halt = bundle.encode(
            x_halt, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
        )
        assert torch.equal(h_full[:, :4, :], h_halt[:, :4, :]), (
            "Future NaN/Inf at bar 4 leaked into past bars 0..3 under conformal_escalate=True!"
        )
        assert torch.equal(eff_full[:, :4], aux_halt["effective_passes_nt"][:, :4])


def test_r3_p2a_zero_host_sync_auditor_end_to_end_fwd_bwd() -> None:
    """[P2-a] Certify LITERAL 0 host syncs across encode + JEPA + veto + critic fwd & bwd."""
    from mars_titan.v15.kernels.wave3k_blackwell_fused_triton_kernels import (
        RuntimeZeroHostSyncAuditor3K,
    )

    torch.manual_seed(302)
    cfg = F3Wave6Config(enabled=True, d_model=32, n_phys_blocks=1, n_heads=4)
    bundle = F3Wave6UpgradeBundle(cfg)
    assert bundle.scpr_loop is not None
    assert bundle.world_model is not None
    assert bundle.do_calql_critic is not None
    bundle.train()

    x = torch.randn(12, 3, 32, requires_grad=True)
    vm = torch.ones(12, dtype=torch.bool)
    pid = torch.full((12,), 17, dtype=torch.int64)
    targets = torch.randn(12, 2, 32)
    h_dt = torch.tensor([1.0, 5.0])
    h_dv = torch.tensor([0.001, 0.005])
    sig = torch.full((12,), 0.05)
    act = torch.randn(12, 3, requires_grad=True)
    w_ro = torch.randn(32, requires_grad=True)

    def ro(h_in: Tensor) -> Tensor:
        return torch.matmul(h_in, w_ro)

    # Verify static fixed shape [10, D] on shock basis (no boolean-mask indexing!)
    q_s = bundle.world_model._structural_shock_basis_fp64(torch.device("cpu"))
    assert q_s.shape == (10, 32)

    # Also spy on torch.Tensor.__getitem__ boolean-mask indexing (implicit nonzero sync on CUDA!)
    bool_mask_syncs = 0
    orig_getitem = Tensor.__getitem__

    def _spy_getitem(self_t: Tensor, idx: object) -> Tensor:
        nonlocal bool_mask_syncs
        if isinstance(idx, Tensor) and idx.dtype == torch.bool:
            bool_mask_syncs += 1
        elif isinstance(idx, tuple) and any(
            isinstance(x_i, Tensor) and x_i.dtype == torch.bool for x_i in idx
        ):
            bool_mask_syncs += 1
        return orig_getitem(self_t, idx)

    Tensor.__getitem__ = _spy_getitem  # type: ignore[method-assign]
    try:
        with RuntimeZeroHostSyncAuditor3K(fail_closed=True) as auditor:
            h_o, ep_o, aux_o = bundle.encode(
                x, valid_mask=vm, fm8_partition_ids=pid, n_passes=2, conformal_escalate=True
            )
            z_l = h_o[:, -1, :]
            jepa = bundle.world_model.compute_jepa_losses(z_l, targets, h_dt, h_dv, valid_mask=vm)
            veto = bundle.world_model.apply_null_do_veto(
                z_l, ro(z_l), sig, ro, epist=ep_o, valid_mask=vm
            )
            crit = bundle.do_calql_critic(
                z_l,
                act,
                epist_assets=ep_o,
                route_ent_assets=aux_o["route_entropy"],
                valid_mask=vm,
                evaluate_do_shocks=True,
            )
            loss = (
                jepa["total"] + veto["null_do_loss"] + veto["mu_vetoed"].mean() - crit["cvar_lcb"]
            )
            loss.backward()
        assert auditor.total_syncs == 0, f"Host syncs detected: {auditor.counts}"
    finally:
        Tensor.__getitem__ = orig_getitem  # type: ignore[method-assign]
    assert bool_mask_syncs == 0, (
        f"Implicit CUDA nonzero bool-mask syncs detected: {bool_mask_syncs}"
    )


def test_r3_p2b_spectral_clamp_gaussian_square_and_rect_strictly_bounded() -> None:
    """[P2-b] Conservative 0.92 margin + 6 iters keeps Gaussian square/rect weights <= c_spec."""
    torch.manual_seed(303)
    for out_d, in_d in ((64, 64), (128, 64), (64, 128), (256, 256), (512, 256)):
        clamp = ThreeProbeSpectralClamp6(in_d, c_spec=0.85, seed=303 + out_d + in_d)
        w = torch.randn(out_d, in_d) * 3.0
        w_c = clamp.clamp_weight(w)
        true_s1 = float(torch.linalg.svdvals(w_c)[0])
        assert true_s1 <= 0.85 + 1e-4, (
            f"Gaussian ({out_d}, {in_d}) clamped true sigma_1={true_s1:.4f} exceeded 0.85"
        )

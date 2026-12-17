"""Hostile unit, invariant, and synthetic low-SNR learning-gain tests for Wave 3D `F1` (`#860`)."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

_MOD_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/families/wave3d_f1_arch_learning_pieces.py"
)


def _load_f1_module() -> Any:
    spec = importlib.util.spec_from_file_location("wave3d_f1_arch_learning_pieces", _MOD_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {_MOD_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wave3d_f1_arch_learning_pieces"] = mod
    spec.loader.exec_module(mod)
    return mod


F1D = _load_f1_module()


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor, label: str = "") -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, (
        f"{label}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    ba = a.detach().contiguous().view(torch.uint8)
    bb = b.detach().contiguous().view(torch.uint8)
    assert bool(torch.equal(ba, bb)), f"{label}: bitwise parity failed"


def _participation_ratio_centered_fp64(x: torch.Tensor) -> float:
    x64 = x.detach().to(device="cpu", dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)
    scale = float(xc.abs().max().item())
    if scale == 0.0:
        return 0.0
    sv = torch.linalg.svdvals(xc / scale)
    s2 = sv * sv
    num = float(s2.sum().item()) ** 2
    den = float((s2 * s2).sum().item())
    return 0.0 if den == 0.0 else (num / den)


def test_01_ast_hygiene_no_hot_syncs_no_solve_no_bare_asserts_and_seals() -> None:
    """AST hygiene: 0 bare asserts, 0 hot syncs / solves in forward/read/step_matured, seals."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts at lines {bare_asserts}"

    forbidden_hot_attrs = {
        "item",
        "cpu",
        "numpy",
        "tolist",
        "nonzero",
        "solve",
        "solve_ex",
        "svd",
        "svdvals",
        "eigh",
        "cholesky",
        "cholesky_ex",
        "cholesky_inverse",
    }
    hot_funcs = {
        "forward",
        "read",
        "step_matured",
        "update_matured",
        "predict",
        "_predict_with_mask",
        "apply_",
        "_resolve_pid_1d",
        "_resolve_valid_1d",
        "_compute_partition_liq_weights",
        "_resolve_weights",
        "_project_detached_fp64",
        "_spectral_norm_upper_bound_fp64",
        "_batched_spd_cholesky_inv_once_fp64",
        "_batched_spd_inv_fp64_nosync",
        "compute_adaptive_kish_vol_weights_fp64",
        "landmark_orthogonality_loss",
    }
    violations: list[tuple[str, str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in hot_funcs:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in forbidden_hot_attrs:
                    violations.append((node.name, sub.attr, sub.lineno))
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "bool"
                ):
                    violations.append((node.name, "bool()", sub.lineno))
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "tensor"
                    and any(kw.arg == "device" for kw in sub.keywords)
                ):
                    violations.append((node.name, "torch.tensor(device=...)", sub.lineno))
    assert violations == [], f"Forbidden hot-path sync/solver/bool/H2D calls: {violations}"

    # `#419` strict standalone F1 seal
    assert F1D.validate_f1_standalone("F1") == "F1"
    for bad_fam in ("F2", "F3", "F4", "F5", "OMNI", "F1+F3", ""):
        with pytest.raises(F1D.StandaloneFamilyViolationError):
            F1D.validate_f1_standalone(bad_fam)
        with pytest.raises(F1D.StandaloneFamilyViolationError):
            F1D.F1Wave3DConfig(family=bad_fam)

    # `#1934` strict IEEE-754 FP32/FP64 seal rejects BF16/FP16 on every piece
    eg = F1D.F1ColdStartEGRMSNorm(16)
    dp = F1D.F1ContractiveDeltaProduct2(F1D.F1DeltaProduct2Config(hidden_dim=16, num_heads=2))
    cs = F1D.F1LiquidityWeightedDiffCSSSA2(
        F1D.F1DiffCSSSA2Config(hidden_dim=16, num_heads=2, n_landmarks=4)
    )
    rb = F1D.F1FrobeniusResidualRankBudget()
    ol = F1D.PythagoreanOrthoLossA(16)
    ep = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(hidden_dim=16, proj_dim=4)
    )
    st = dp.init_state()
    for bad_dt in (torch.float16, torch.bfloat16):
        x_bad = torch.randn((8, 16), dtype=bad_dt)
        with pytest.raises(F1D.StrictFP32ViolationError):
            eg(x_bad)
        with pytest.raises(F1D.StrictFP32ViolationError):
            dp.read(x_bad, st)
        with pytest.raises(F1D.StrictFP32ViolationError):
            cs(x_bad)
        with pytest.raises(F1D.StrictFP32ViolationError):
            rb(x_bad, x_bad)
        with pytest.raises(F1D.StrictFP32ViolationError):
            ol(x_bad, torch.zeros((8,), dtype=bad_dt))
        with pytest.raises(F1D.StrictFP32ViolationError):
            ep(
                x_bad,
                log_sigma=torch.zeros(8),
                log_liq=torch.zeros(8),
                coverage=torch.ones(8),
            )


def test_02_zero_ulp_off_reversibility_and_zero_rng_consumption() -> None:
    """`G1`: `enabled=False` allocates ZERO children/params/buffers, 0 RNG, & is literal 0-ULP."""
    torch.manual_seed(2026)
    rng_before = torch.get_rng_state().clone()

    core_off = F1D.F1Wave3DStandaloneCore(F1D.F1Wave3DConfig(enabled=False, hidden_dim=32))
    assert list(core_off.children()) == []
    assert list(core_off.parameters()) == []
    assert list(core_off.buffers()) == []
    assert core_off.post_step_maintenance_() == 0

    # Each standalone piece with `enabled=False` also allocates 0 children/params/buffers/RNG!
    dp_off = F1D.F1ContractiveDeltaProduct2(F1D.F1DeltaProduct2Config(hidden_dim=32, enabled=False))
    cs_off = F1D.F1LiquidityWeightedDiffCSSSA2(F1D.F1DiffCSSSA2Config(hidden_dim=32, enabled=False))
    ffn_off = F1D.F1PeriLNSwiGLUBlock(32, enabled=False)
    eg_off = F1D.F1ColdStartEGRMSNorm(32, enabled=False)
    rb_off = F1D.F1FrobeniusResidualRankBudget(enabled=False)
    ol_off = F1D.PythagoreanOrthoLossA(32, enabled=False)
    ep_off = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(hidden_dim=32, enabled=False)
    )
    for mod_off in (dp_off, cs_off, ffn_off, eg_off, rb_off, ol_off, ep_off):
        assert list(mod_off.children()) == []
        assert list(mod_off.parameters()) == []
        assert list(mod_off.buffers()) == []
    _assert_bitwise_equal(torch.get_rng_state(), rng_before, label="off_zero_rng")

    # Include `-0.0`, subnormal `1e-40`, `NaN`, and `+Inf` to verify literal bitwise preservation
    h = torch.randn((12, 32), dtype=torch.float32)
    h[0, 0] = -0.0
    h[1, 1] = 1e-40
    h[2, 2] = float("nan")
    h[3, 3] = float("inf")
    delta = torch.randn_like(h)
    st = dp_off.init_state()
    rng_after_inputs = torch.get_rng_state().clone()

    out_core = core_off(h, st)
    assert out_core is h
    _assert_bitwise_equal(out_core, h, label="core_off_0ulp")
    assert core_off(h) is h
    _assert_bitwise_equal(eg_off(h), h, label="eg_off_0ulp")
    _assert_bitwise_equal(dp_off.read(h, st), h, label="dp_read_off_0ulp")
    _assert_bitwise_equal(dp_off.step_matured(h, h, st), st, label="dp_step_off_0ulp")
    _assert_bitwise_equal(cs_off(h), h, label="csssa_off_0ulp")
    _assert_bitwise_equal(ffn_off(h), h, label="peri_off_0ulp")
    _assert_bitwise_equal(rb_off(h, delta), h + delta, label="rank_budget_off_0ulp")

    ep_out = ep_off(
        h,
        log_sigma=torch.zeros(12),
        log_liq=torch.zeros(12),
        coverage=torch.ones(12),
    )
    assert float(ep_out["combined_risk"].abs().sum().item()) == 0.0
    _assert_bitwise_equal(torch.get_rng_state(), rng_after_inputs, label="off_zero_rng_after_fwd")


def test_03_cold_start_eg_rmsnorm_and_peri_ln_swiglu_stability() -> None:
    """`F1ColdStartEGRMSNorm` cures 1,000x cold-start spike; `F1PeriLNSwiGLUBlock` bounds FFN."""
    torch.manual_seed(3)
    dim = 128
    eg = F1D.F1ColdStartEGRMSNorm(dim, cold_start_norm_eps=1e-5, tau_init=0.5)

    # Cold-start vector `||v||_2 = 0.015` (single-day tail noise in `B_slow`)
    v_dir = F.normalize(torch.randn((16, dim), dtype=torch.float32), dim=-1)
    v_cold = v_dir * 0.015
    raw_rms = v_cold / torch.sqrt(v_cold.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    out_cold = eg(v_cold)
    raw_norm = float(raw_rms.norm(dim=-1).mean().item())
    eg_norm = float(out_cold.norm(dim=-1).mean().item())
    assert raw_norm > 8.5
    assert eg_norm < 0.25 and (raw_norm / eg_norm) > 50.0
    # Theoretical finite Lipschitz envelope: `||out||_2 <= (sqrt(D) / tau) * ||v||_2`
    assert eg_norm <= (dim**0.5 / 0.5) * 0.015 + 1e-3

    # Mature vector `||v||_2 = 10.0` smoothly converges to standard RMSNorm (~10.77)
    v_mat = v_dir * 10.0
    out_mat = eg(v_mat)
    assert float(out_mat.norm(dim=-1).mean().item()) > 10.0

    # Zero input (brand-new IPO) emits exact 0.0 with finite, non-dead Lipschitz grad
    # `d(out)/dx|_0 = 1 / (tau + sqrt(eps)) ~= 1.9874` (>500x quieter than RMSNorm's 1000.0!)
    v_zero = torch.zeros((4, dim), dtype=torch.float32, requires_grad=True)
    y_zero = eg(v_zero)
    assert float(y_zero.abs().max().item()) == 0.0
    y_zero.sum().backward()
    assert v_zero.grad is not None and bool(torch.isfinite(v_zero.grad).all().item())
    expected_zero_slope = 1.0 / (0.5 + (1e-5**0.5))
    assert float((v_zero.grad - expected_zero_slope).abs().max().item()) < 1e-4
    assert float(v_zero.grad.abs().max().item()) < (1.0 / 0.5)

    # Non-zero finite gradients on BOTH `weight` & `tau_raw`
    eg.zero_grad()
    v_tr = (v_dir * 1.0).requires_grad_(True)
    eg(v_tr).pow(2).mean().backward()
    assert eg.weight is not None and eg.weight.grad is not None
    assert eg.tau_raw is not None and eg.tau_raw.grad is not None
    assert float(eg.weight.grad.abs().sum().item()) > 1e-6
    assert float(eg.tau_raw.grad.abs().sum().item()) > 1e-6

    # `F1PeriLNSwiGLUBlock`: even with `10x` blown-up SwiGLU weights, residual delta stays bounded!
    blk = F1D.F1PeriLNSwiGLUBlock(dim=dim, complete_p_num_blocks=2, layer_scale_init=0.5)
    with torch.no_grad():
        assert blk.w_gate is not None and blk.w_up is not None and blk.w_down is not None
        blk.w_gate.weight.mul_(10.0)
        blk.w_up.weight.mul_(10.0)
        blk.w_down.weight.mul_(10.0)
    h_in = torch.randn((32, dim), dtype=torch.float32, requires_grad=True)
    h_out = blk(h_in)
    delta_norm = float((h_out - h_in).norm(dim=-1).max().item())
    # Exact bound: `complete_p_scale (0.5) * layer_scale (0.5) * sqrt(128) = 2.828`!
    assert delta_norm <= 0.5 * 0.5 * (dim**0.5) + 1e-3
    h_out.pow(2).mean().backward()
    for pname, p in blk.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), pname
        assert float(p.grad.abs().sum().item()) > 1e-8, f"Zero grad on {pname}"

    # `#905 F1-CARBON-P0-02` + `#900 P0-02`: `valid_mask=False` & `pid=-1` are literal 0-ULP
    # passthrough across `F1PeriLNSwiGLUBlock` AND full `F1Wave3DStandaloneCore`, while illegal
    # non-negative FM-8 codes (`0` or `99`) fail closed with `ILLEGAL_FM8_PARTITION_CODE`!
    vm = torch.ones((32,), dtype=torch.bool)
    vm[24:] = False
    h_vm = torch.randn((32, dim), dtype=torch.float32)
    h_blk_vm = blk(h_vm, valid_mask=vm)
    _assert_bitwise_equal(h_blk_vm[24:], h_vm[24:], label="peri_ffn_valid_mask_false_0ulp")

    core_vm = F1D.F1Wave3DStandaloneCore(
        F1D.F1Wave3DConfig(hidden_dim=32, num_heads=4, n_landmarks=8, epistemic_proj_dim=4)
    )
    st_vm = core_vm.delta_mem.init_state()
    h_cvm = torch.randn((16, 32), dtype=torch.float32)
    vm16 = torch.ones((16,), dtype=torch.bool)
    vm16[12:] = False
    pid_sent = torch.full((16,), 17, dtype=torch.int64)
    pid_sent[10:12] = -1  # negative sentinel rows MUST also pass through 0-ULP!
    out_cvm = core_vm(h_cvm, st_vm, fm8_partition_ids=pid_sent, valid_mask=vm16)
    _assert_bitwise_equal(out_cvm[10:], h_cvm[10:], label="core_valid_mask_and_sentinel_0ulp")

    for bad_pid in (
        torch.zeros((16,), dtype=torch.int64),
        torch.full((16,), 99, dtype=torch.int64),
    ):
        # Ingress boundary validator fails closed immediately
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_CODE"):
            F1D.validate_fm8_partition_ids_strict(bad_pid)
        # Hot execution paths strictly mask unrecognized PIDs (`0` host syncs `G2`, `0-ULP` rows!)
        assert core_vm.diff_csssa is not None and core_vm.delta_mem is not None
        assert core_vm.ortho_loss is not None
        _assert_bitwise_equal(
            core_vm.diff_csssa(h_cvm, fm8_partition_ids=bad_pid),
            h_cvm,
            label="csssa_illegal_pid_masked_0ulp",
        )
        _assert_bitwise_equal(
            core_vm.delta_mem.read(h_cvm, st_vm, fm8_partition_ids=bad_pid),
            h_cvm,
            label="dp_illegal_pid_masked_0ulp",
        )
        ol_bad = core_vm.ortho_loss(h_cvm, torch.randn((16,)), fm8_partition_ids=bad_pid)
        assert float(ol_bad["loss_total"].item()) == 0.0
        assert float(ol_bad["mu_raw"].abs().sum().item()) == 0.0
    # `validate_fm8_partition_ids_strict` allows negative sentinels ONLY when explicitly requested
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_CODE"):
        F1D.validate_fm8_partition_ids_strict(pid_sent, allow_negative_sentinel=False)
    assert F1D.validate_fm8_partition_ids_strict(pid_sent, allow_negative_sentinel=True).shape == (
        16,
    )


def test_04_contractive_delta_product2_lyapunov_csos_fm8_and_grads() -> None:
    """`F1ContractiveDeltaProduct2`: Lyapunov contraction, zero crash freeze, FM-8 0-ULP."""
    torch.manual_seed(4)
    cfg = F1D.F1DeltaProduct2Config(hidden_dim=32, num_heads=4, n_factors=2, beta_max=1.80)
    dp = F1D.F1ContractiveDeltaProduct2(cfg)
    st0 = dp.init_state(dtype=torch.float64)

    # 1) Lyapunov contraction with LIVE `theta_logit=+10.0` AND `beta_logit=+10.0` (`#900 P0-01`)
    #    over 10 consecutive `v=0` steps — proves ZERO double-erasure explosion (`||T||_2 <= 1-a`)!
    st_rand = torch.randn_like(st0) * 0.5
    x_in = torch.randn((24, 32), dtype=torch.float64)
    v_zero = torch.zeros_like(x_in)
    pid = torch.cat(
        [torch.full((12,), 17, dtype=torch.int64), torch.full((12,), 22, dtype=torch.int64)]
    )
    with torch.no_grad():
        assert dp.theta_logit is not None and dp.beta_logit is not None
        saved_theta = dp.theta_logit.clone()
        saved_beta = dp.beta_logit.clone()
        dp.theta_logit.fill_(10.0)
        dp.beta_logit.fill_(10.0)
    st_live = st_rand.clone()
    for _ in range(10):
        st_live = dp.step_matured(x_in, v_zero, st_live, fm8_partition_ids=pid, lr_ratio=50.0)
    # Active partitions 0 (code 17) & 2 (code 22) strictly contract; untouched partition 1 is 0-ULP!
    assert float(st_live[0].norm().item()) < 0.85 * float(st_rand[0].norm().item())
    assert float(st_live[2].norm().item()) < 0.85 * float(st_rand[2].norm().item())
    _assert_bitwise_equal(st_live[1], st_rand[1], label="dp_empty_partition_0ulp_freeze")

    # 2) Redescending Yaad outlier test (`#900 M06` kill): from zero state `st0`, a `1000σ`
    #    outlier writes strictly LESS (`< 1%`) than a `10σ` outlier (whereas Huber-only saturates
    #    to a flat constant!). From non-zero `st_rand`, `1000σ` still contracts at `(1 - alpha)`!
    with torch.no_grad():
        dp.theta_logit.copy_(saved_theta)
        dp.beta_logit.copy_(saved_beta)
    v_dir = F.normalize(torch.randn_like(x_in), dim=-1)
    st_w10 = dp.step_matured(x_in, v_dir * 10.0, st0, fm8_partition_ids=pid, lr_ratio=1.0)
    st_w1000 = dp.step_matured(x_in, v_dir * 1000.0, st0, fm8_partition_ids=pid, lr_ratio=1.0)
    w10_norm = float(st_w10[0].norm().item())
    w1000_norm = float(st_w1000[0].norm().item())
    assert w10_norm > 1e-6 and w1000_norm < 0.01 * w10_norm
    st_1000s = dp.step_matured(x_in, v_dir * 1000.0, st_rand, fm8_partition_ids=pid, lr_ratio=1.0)
    assert bool(torch.isfinite(st_1000s).all().item())
    assert float(st_1000s[0].norm().item()) < float(st_rand[0].norm().item())

    # 3) Exact `0-ULP` FM-8 isolation + per-FM-8 CSOS `read()` shift invariance (`#905 P0-01`)!
    v_clean = torch.randn_like(x_in)
    st_a = dp.step_matured(x_in, v_clean, st_rand, fm8_partition_ids=pid)
    x_pois = x_in.clone()
    v_pois = v_clean.clone()
    x_pois[12:, :] = 1e6
    v_pois[12, 0] = float("nan")
    st_b = dp.step_matured(x_pois, v_pois, st_rand, fm8_partition_ids=pid)
    _assert_bitwise_equal(st_a[0], st_b[0], label="dp_fm8_state_0ulp")

    # Enable non-zero `out_proj` & `read_gate` to verify isolation & `common_x=10.0` invariance!
    with torch.no_grad():
        assert dp.out_proj is not None and dp.read_gate is not None
        nn.init.normal_(dp.out_proj.weight, std=0.1)
        nn.init.normal_(dp.read_gate.weight, std=0.1)
    r_a = dp.read(x_in, st_a, fm8_partition_ids=pid)
    r_b = dp.read(x_pois, st_b, fm8_partition_ids=pid)
    _assert_bitwise_equal(r_a[:12], r_b[:12], label="dp_fm8_read_0ulp")

    # Adding large daily common level shift `common_x = 10.0` MUST leave CSOS `read()` delta exact!
    x_shift = x_in.clone()
    x_shift[:12] = x_shift[:12] + 10.0
    x_shift[12:] = x_shift[12:] - 7.5
    r_shift = dp.read(x_shift, st_a, fm8_partition_ids=pid)
    delta_base = r_a - x_in
    delta_shift = r_shift - x_shift
    assert float(delta_base.abs().max().item()) > 1e-4
    assert float((delta_shift - delta_base).abs().max().item()) < 1e-10

    # 4) Full differentiable path: EVERY parameter in `F1ContractiveDeltaProduct2` gets nonzero grad
    dp.zero_grad()
    x_g = torch.randn((16, 32), dtype=torch.float32, requires_grad=True)
    v_g = torch.randn((16, 32), dtype=torch.float32)
    st_g0 = dp.init_state(dtype=torch.float32) + 0.1 * torch.randn(
        dp.init_state(dtype=torch.float32).shape
    )
    st_g1 = dp.step_matured(x_g, v_g, st_g0)
    r_g = dp.read(x_g, st_g1)
    r_g.pow(2).mean().backward()
    for pname, p in dp.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), pname
        assert float(p.grad.abs().sum().item()) > 1e-8, f"Zero grad on {pname}"


def test_05_liquidity_weighted_diff_csssa2_n15k_microcap_cure_fm8_and_grads() -> None:
    """`F1LiquidityWeightedDiffCSSSA2`: N=15k O(NLD), micro-cap cure, FM-8 0-ULP, full grads."""
    torch.manual_seed(5)
    cfg = F1D.F1DiffCSSSA2Config(hidden_dim=32, num_heads=4, n_landmarks=8, complete_p_num_blocks=2)
    cs = F1D.F1LiquidityWeightedDiffCSSSA2(cfg)

    # 1) Zero-init `out_proj` gives exact 0 delta at init while receiving nonzero grad on step 1
    h_small = torch.randn((24, 32), dtype=torch.float32, requires_grad=True)
    adv_small = torch.exp(torch.linspace(9.0, 18.0, 24, dtype=torch.float32))
    out0 = cs(h_small, adv_usd=adv_small)
    _assert_bitwise_equal(out0, h_small, label="csssa_zero_init_identity")
    (out0.pow(2).mean() + cs.landmark_orthogonality_loss()).backward()
    assert cs.out_proj is not None and cs.out_proj.weight.grad is not None
    assert float(cs.out_proj.weight.grad.abs().sum().item()) > 1e-7

    # 2) Non-zero `out_proj`: verify ALL parameters get nonzero finite gradients (no lambda saddle!)
    with torch.no_grad():
        nn.init.normal_(cs.out_proj.weight, std=0.1)
    cs.zero_grad()
    h_g = torch.randn((24, 32), dtype=torch.float32, requires_grad=True)
    (cs(h_g, adv_usd=adv_small).pow(2).mean() + 0.01 * cs.landmark_orthogonality_loss()).backward()
    for pname, p in cs.named_parameters():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item()), pname
        assert float(p.grad.abs().sum().item()) > 1e-8, f"Zero grad on {pname}"

    # 3) Exact `0-ULP` FM-8 isolation (poisoning partition 22 with `1e5` + `NaN` leaves 17 0-ULP!)
    pid = torch.cat(
        [torch.full((12,), 17, dtype=torch.int64), torch.full((12,), 22, dtype=torch.int64)]
    )
    h_a = torch.randn((24, 32), dtype=torch.float32)
    h_b = h_a.clone()
    h_b[12:, :] = 1e5
    h_b[13, 0] = float("nan")
    adv_b = adv_small.clone()
    adv_b[12:] = float("nan")
    o_a = cs(h_a, adv_usd=adv_small, fm8_partition_ids=pid)
    o_b = cs(h_b, adv_usd=adv_b, fm8_partition_ids=pid)
    _assert_bitwise_equal(o_a[:12], o_b[:12], label="csssa_fm8_0ulp")
    assert bool(torch.isfinite(o_b[:12]).all().item())

    # 4) Live `N = 15,000` test (`#810 C-788-C`): 500 liquid leaders ($100M) vs 14,500 microcaps
    #    ($10K) — proves O(N L D) execution + massive liquidity-precision shift toward leaders!
    n15k = 15_000
    adv15 = torch.cat([torch.full((500,), 1e8), torch.full((n15k - 500,), 1e4)]).to(torch.float32)
    pm15 = torch.ones((n15k,), dtype=torch.bool)
    pi15 = cs._compute_partition_liq_weights(pm15, adv15)
    leader_share_weighted = float((pi15[:500].sum() / pi15.sum()).item())
    leader_share_unweighted = 500.0 / float(n15k)  # 3.33% (`29:1` microcap takeover!)
    assert leader_share_weighted > 10.0 * leader_share_unweighted  # > 33% (> 10x cure!)

    h15 = torch.randn((n15k, 32), dtype=torch.float32)
    with torch.no_grad():
        o15 = cs(h15, adv_usd=adv15)
    assert o15.shape == (n15k, 32) and bool(torch.isfinite(o15).all().item())


def test_06_frobenius_residual_rank_budget_theorem_n64_to_n15000() -> None:
    """`#842 Law 4` / `#824 §4.5`: guarantees `PR(H') >= 0.6700963 * PR(H)` from N=64..15,000."""
    torch.manual_seed(6)
    rb = F1D.F1FrobeniusResidualRankBudget(rho=0.05)
    floor_ratio = rb.guaranteed_pr_retention_ratio
    assert abs(floor_ratio - 0.6700963) < 1e-6

    dim = 64
    for n_a in (64, 256, 4000, 15_000):
        h = torch.randn((n_a, dim), dtype=torch.float32)
        # Adversarial dominant rank-1 spike (100x blowup along one direction!)
        u_vec = torch.randn((n_a, 1), dtype=torch.float32)
        v_vec = torch.randn((1, dim), dtype=torch.float32)
        delta_r1 = 10.0 * (u_vec @ v_vec)

        pr_init = _participation_ratio_centered_fp64(h)
        pr_unbudg = _participation_ratio_centered_fp64(h + delta_r1)
        h_budg, s = rb(h, delta_r1, return_scale=True)
        pr_budg = _participation_ratio_centered_fp64(h_budg)

        assert pr_unbudg < 5.0, f"Rank-1 adversary should collapse unbudgeted PR at N={n_a}"
        assert pr_budg >= floor_ratio * pr_init - 1e-6, (
            f"N={n_a}: PR={pr_budg:.4f} < floor={floor_ratio * pr_init:.4f}"
        )
        assert float(s.max().item()) < 0.25

    # Singleton partition (`N_v = 1`) gets exact `s = 0.0` + FM-8 `0-ULP` isolation + grad flow
    h2 = torch.randn((17, 16), dtype=torch.float32)
    d2 = torch.randn((17, 16), dtype=torch.float32, requires_grad=True)
    pid2 = torch.cat(
        [torch.full((16,), 17, dtype=torch.int64), torch.tensor([22], dtype=torch.int64)]
    )
    out2, s2 = rb(h2, d2, fm8_partition_ids=pid2, return_scale=True)
    assert float(s2[16].item()) == 0.0
    _assert_bitwise_equal(out2[16], h2[16], label="rank_budget_singleton_0ulp")
    out2[:16].pow(2).mean().backward()
    assert d2.grad is not None and float(d2.grad[:16].abs().sum().item()) > 1e-6
    assert float(d2.grad[16].abs().sum().item()) == 0.0


def test_07_full_spectral_weight_guard_swiglu_clustered_and_healthy_0ulp() -> None:
    """`F1FullSpectralWeightGuard`: clamps w_gate/w_up/w_down/3D landmark/clustered; 0-ULP ok."""
    torch.manual_seed(7)

    class _MiniF1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate = nn.Linear(64, 96, bias=False)
            self.w_up = nn.Linear(64, 96, bias=False)
            self.w_down = nn.Linear(96, 64, bias=False)
            self.contrast_proj = nn.Linear(64, 64, bias=False)
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.landmark_k1 = nn.Parameter(torch.randn(4, 16, 16))
            self.healthy_fusion_proj = nn.Linear(64, 64, bias=False)

    m = _MiniF1()
    with torch.no_grad():
        # Rank-1 10x explosion in SwiGLU FFN
        m.w_gate.weight.mul_(12.0)
        m.w_up.weight.mul_(12.0)
        m.w_down.weight.mul_(12.0)
        # 64-fold degenerate clustered spectrum `2.5 * I_64` (kills naive power iteration!)
        m.contrast_proj.weight.copy_(2.5 * torch.eye(64))
        m.q_proj.weight.copy_(3.2 * torch.eye(64))
        # 3-D landmark blowup on head 2, healthy on head 0
        m.landmark_k1.zero_()
        m.landmark_k1[0, :8, :8].copy_(0.5 * torch.eye(8))
        m.landmark_k1[2, :16, :16].copy_(3.5 * torch.eye(16))
        # Healthy weight strictly below 2.0 (`sigma_1 = 0.8`)
        m.healthy_fusion_proj.weight.copy_(0.8 * torch.eye(64))

    healthy_before = m.healthy_fusion_proj.weight.detach().clone()
    lm0_before = m.landmark_k1.detach()[0].clone()

    guard = F1D.F1FullSpectralWeightGuard(max_sigma=2.0, n_squarings=6)
    n_guarded = guard.apply_(m)
    assert n_guarded == 7

    for w_check in (
        m.w_gate.weight,
        m.w_up.weight,
        m.w_down.weight,
        m.contrast_proj.weight,
        m.q_proj.weight,
    ):
        sig1 = float(torch.linalg.svdvals(w_check.detach().to(torch.float64)).max().item())
        assert sig1 <= 2.0 + 1e-6, f"Spectral guard leaked: sigma_1={sig1}"
    sig_lm2 = float(torch.linalg.svdvals(m.landmark_k1.detach()[2].to(torch.float64)).max().item())
    assert sig_lm2 <= 2.0 + 1e-6

    # Healthy weights untouched to literal `0-ULP`!
    _assert_bitwise_equal(m.healthy_fusion_proj.weight, healthy_before, label="healthy_0ulp")
    _assert_bitwise_equal(m.landmark_k1[0], lm0_before, label="healthy_lm0_0ulp")


def test_08_pythagorean_ortho_loss_a_exact_identity_zero_mkt_grad_and_kish() -> None:
    """`PythagoreanOrthoLossA`: exact identity, `0-ULP` market-shock trunk grad, adaptive core_k."""
    torch.manual_seed(8)
    loss_mod = F1D.PythagoreanOrthoLossA(hidden_dim=32, macro_dim=4)
    n_a = 256
    h = torch.randn((n_a, 32), dtype=torch.float64, requires_grad=True)
    y_base = torch.randn((n_a,), dtype=torch.float64) * 0.02
    macro_x = torch.randn((4,), dtype=torch.float64)
    adv = torch.exp(torch.linspace(18.0, 9.0, n_a, dtype=torch.float64))
    sig = torch.full((n_a,), 0.02, dtype=torch.float64)
    pid = torch.cat(
        [torch.full((128,), 17, dtype=torch.int64), torch.full((128,), 22, dtype=torch.int64)]
    )

    # 1) Adaptive Kish fixes `CARBON-P0-01` at `Top-256` (Core-64 gets 90%, Tail-192 gets 10%!)
    w256 = F1D.compute_adaptive_kish_vol_weights_fp64(
        torch.ones((256,), dtype=torch.bool), adv_usd=adv, trailing_sigma=sig
    )
    assert abs(float(w256[:64].sum().item()) - 0.90) < 1e-12
    assert abs(float(w256[64:].sum().item()) - 0.10) < 1e-12

    # 2) Exact Pythagorean identity `|L_total_direct - (L_mkt + L_cs)| < 1e-13`
    res1 = loss_mod(
        h, y_base, macro_x=macro_x, adv_usd=adv, trailing_sigma=sig, fm8_partition_ids=pid
    )
    assert float(res1["pythagorean_residual_abs"].item()) < 1e-13
    g_mkt_h = torch.autograd.grad(res1["loss_mkt"], h, retain_graph=True, allow_unused=True)[0]
    assert g_mkt_h is None
    res1["loss_total"].backward()
    assert h.grad is not None
    grad_h_base = h.grad.detach().clone()
    assert loss_mod.mkt_head is not None and loss_mod.mkt_head.bias is not None
    assert loss_mod.mkt_head.bias.grad is not None
    grad_mkt_base = loss_mod.mkt_head.bias.grad.detach().clone()

    # 3) Inject huge `+25.0` / `-40.0` market shocks: `d(loss_total) / dh` stays invariant to
    #    FP64 machine eps (`< 1e-14`) while `mkt_head` absorbs the market shock cleanly!
    h2 = h.detach().clone().requires_grad_(True)
    loss_mod.zero_grad()
    y_shock = y_base.clone()
    y_shock[:128] += 25.0
    y_shock[128:] -= 40.0
    res2 = loss_mod(
        h2, y_shock, macro_x=macro_x, adv_usd=adv, trailing_sigma=sig, fm8_partition_ids=pid
    )
    assert float(res2["pythagorean_residual_abs"].item()) < 1e-10
    res2["loss_total"].backward()
    assert h2.grad is not None
    assert float((h2.grad - grad_h_base).abs().max().item()) < 1e-14
    assert loss_mod.mkt_head.bias.grad is not None
    assert float((loss_mod.mkt_head.bias.grad - grad_mkt_base).abs().item()) > 1.0


def test_09_vol_orthogonal_private_leverage_epistemic_head_and_dual_gate() -> None:
    """`#842 Law 5` / `#824 §8.5`: 0-XOR detach, OOF orthogonality, null fail & positive pass."""
    torch.manual_seed(9)
    cfg = F1D.F1EpistemicLeverageConfig(hidden_dim=32, proj_dim=8, ridge_lambda=1.0)
    ep = F1D.VolOrthogonalPrivateLeverageEpistemicHead(cfg)

    # 1) Update matured on an anisotropic training distribution (strong along dims 0..3, rare 4..7)
    n_train = 800
    h_tr = torch.randn((n_train, 32), dtype=torch.float32)
    # Build features aligned mostly with first 4 projected directions
    p_mat = ep.proj_mat.to(dtype=torch.float32)  # [32, 8]
    z_tr = torch.randn((n_train, 8), dtype=torch.float32)
    z_tr[:, 4:] *= 0.08  # rare epistemic directions!
    h_tr = z_tr @ p_mat.T
    ep.update_matured(h_tr)

    # 2) Calibration + Eval datasets with independent vol strata & genuine epistemic OOD risk
    def _make_split(seed: int, n_obs: int, epistemic_amp: float) -> tuple[Any, ...]:
        g = torch.Generator().manual_seed(seed)
        vol = torch.exp(torch.empty((n_obs,)).uniform_(-4.2, -2.5, generator=g))  # 0.015 .. 0.082
        log_sig = torch.log(vol)
        log_liq = torch.empty((n_obs,)).uniform_(10.0, 18.0, generator=g)
        cov = torch.ones((n_obs,), dtype=torch.float32)
        z = torch.randn((n_obs, 8), generator=g)
        # Half the stocks are in-distribution, half step into sparse epistemic directions 4..7
        is_ood = torch.rand((n_obs,), generator=g) < 0.35
        z[:, 4:] *= torch.where(
            is_ood[:, None], torch.full((n_obs, 1), 2.5), torch.full((n_obs, 1), 0.1)
        )
        h_sp = z @ p_mat.T
        # True conditional squared error = vol^2 * eps^2 + epistemic_amp * ||z_rare||^2
        eps_noise = torch.randn((n_obs,), generator=g)
        true_err = vol * eps_noise + epistemic_amp * torch.sqrt(
            (z[:, 4:].pow(2).sum(dim=-1)).clamp_min(0.0)
        ) * torch.randn((n_obs,), generator=g)
        losses = true_err.pow(2)
        return h_sp, vol, log_sig, log_liq, cov, losses

    # Positive epistemic scenario (`epistemic_amp = 0.04`)
    h_cal, _, ls_cal, ll_cal, cv_cal, loss_cal = _make_split(91, 2000, epistemic_amp=0.04)
    out_cal = ep(h_cal, log_sigma=ls_cal, log_liq=ll_cal, coverage=cv_cal)
    fit_info = ep.fit_oof_residualizer(out_cal["raw_leverage"], ls_cal, ll_cal, cv_cal, loss_cal)
    assert fit_info["fitted"] is True
    assert fit_info["max_abs_control_orthogonality"] < 1e-10
    assert float(ep.gamma_epi[0].item()) > 0.0

    # `0-XOR` trunk detachment check on eval split
    h_ev, v_ev, ls_ev, ll_ev, cv_ev, loss_ev = _make_split(92, 2000, epistemic_amp=0.04)
    h_ev_g = h_ev.clone().requires_grad_(True)
    out_ev = ep(h_ev_g, log_sigma=ls_ev, log_liq=ll_ev, coverage=cv_ev)
    assert out_ev["combined_risk"].requires_grad is False
    assert h_ev_g.grad is None

    gate_pos = F1D.evaluate_vol_orthogonal_epistemic_gate(
        loss_ev, out_ev["r_vol"], out_ev["combined_risk"], v_ev
    )
    assert gate_pos["delta_aurc_total"] < 0.0
    assert gate_pos["delta_aurc_within_vol"] < 0.0
    assert gate_pos["epistemic_beats_vol_only_aurc"] is True

    # Null negative control (`epistemic_amp = 0.0`, pure aleatoric vol): MUST NOT falsely claim win!
    ep_null = F1D.VolOrthogonalPrivateLeverageEpistemicHead(cfg)
    ep_null.update_matured(h_tr)
    h_nc, _, ls_nc, ll_nc, cv_nc, loss_nc = _make_split(93, 2000, epistemic_amp=0.0)
    out_nc = ep_null(h_nc, log_sigma=ls_nc, log_liq=ll_nc, coverage=cv_nc)
    ep_null.fit_oof_residualizer(out_nc["raw_leverage"], ls_nc, ll_nc, cv_nc, loss_nc)
    h_ne, v_ne, ls_ne, ll_ne, cv_ne, loss_ne = _make_split(94, 2000, epistemic_amp=0.0)
    out_ne = ep_null(h_ne, log_sigma=ls_ne, log_liq=ll_ne, coverage=cv_ne)
    gate_null = F1D.evaluate_vol_orthogonal_epistemic_gate(
        loss_ne, out_ne["r_vol"], out_ne["combined_risk"], v_ne
    )
    assert gate_null["epistemic_beats_vol_only_aurc"] is False

    # `#900 P0-03`: extreme `1e9` shock MUST NOT crash Cholesky; invalid shapes/strata fail closed!
    ep_shock = F1D.VolOrthogonalPrivateLeverageEpistemicHead(cfg)
    ep_shock.update_matured(torch.ones((1, 32), dtype=torch.float32) * 1e9)
    assert bool(torch.isfinite(ep_shock.prec_mat[0]).all().item())
    with pytest.raises(ValueError, match="raw_leverage_SHAPE_MISMATCH"):
        ep_shock.fit_oof_residualizer(
            torch.randn((20, 2)),
            torch.randn((20,)),
            torch.randn((20,)),
            torch.randn((20,)),
            torch.randn((20,)),
        )
    with pytest.raises(ValueError, match="r_vol_SHAPE_MISMATCH"):
        F1D.evaluate_vol_orthogonal_epistemic_gate(
            torch.ones((20,)), torch.ones((20, 1)), torch.ones((20,)), torch.ones((20,))
        )
    with pytest.raises(ValueError, match="n_vol_strata"):
        F1D.evaluate_vol_orthogonal_epistemic_gate(
            torch.ones((20,)),
            torch.ones((20,)),
            torch.ones((20,)),
            torch.ones((20,)),
            n_vol_strata=0,
        )

    # `#900 M15` kill: vol-confounded adversary (`delta_aurc_total < 0` ONLY by cross-stratum vol
    # ordering while `delta_aurc_within_vol >= 0`) MUST be rejected (`False`)!
    n_adv = 400
    v_adv = torch.cat([torch.full((200,), 0.01), torch.full((200,), 0.10)])
    # Losses strictly higher in high-vol stratum, constant within each stratum
    l_adv = torch.cat([torch.full((200,), 1.0), torch.full((200,), 10.0)])
    # `r_vol` is constant (`0.0`, random order); `combined` purely copies `v_adv`!
    r_vol_flat = torch.zeros((n_adv,))
    gate_adv = F1D.evaluate_vol_orthogonal_epistemic_gate(
        l_adv, r_vol_flat, v_adv, v_adv, n_vol_strata=2
    )
    assert gate_adv["delta_aurc_total"] < -1.0
    assert abs(gate_adv["delta_aurc_within_vol"]) < 1e-12
    assert gate_adv["epistemic_beats_vol_only_aurc"] is False

    # `#905 F1-CARBON-P1-01`: White `t >= 1.96` + split-half gate caps null Type-I FPR (`<= 5%`)!
    n_fp_null = 0
    for seed_i in range(40):
        ep_i = F1D.VolOrthogonalPrivateLeverageEpistemicHead(cfg)
        ep_i.update_matured(h_tr)
        h_ni, _, ls_ni, ll_ni, cv_ni, loss_ni = _make_split(1000 + seed_i, 400, epistemic_amp=0.0)
        out_ni = ep_i(h_ni, log_sigma=ls_ni, log_liq=ll_ni, coverage=cv_ni)
        ep_i.fit_oof_residualizer(out_ni["raw_leverage"], ls_ni, ll_ni, cv_ni, loss_ni)
        if float(ep_i.gamma_epi[0].item()) > 0.0:
            n_fp_null += 1
    assert n_fp_null <= 2, f"Null Type-I FPR too high: {n_fp_null}/40"


def test_10_synthetic_low_snr_paired_learning_gain_f1_wave3d_vs_baseline() -> None:
    """Paired low-SNR (`R^2_Bayes ~ 0.04`) FP32 learning proof: lower OOS MSE & grad noise!"""
    # Part A: Paired comparison of `PythagoreanOrthoLossA` + `F1PeriLNSwiGLUBlock` +
    # `F1FullSpectralWeightGuard` vs legacy coupled raw MSE + unguarded `Pre-LN SwiGLU`
    # on a 120-session low-SNR panel with 45% unforecastable daily market shock + heteroskedastic
    # Tail-192 noise!
    n_train_sess, n_test_sess = 90, 60
    n_assets, d_in, d_h = 128, 16, 32
    g = torch.Generator().manual_seed(101)
    true_w = F.normalize(torch.randn((d_in,), generator=g), dim=0) * 0.008  # low-SNR CS alpha!
    adv = torch.exp(torch.linspace(18.0, 9.0, n_assets))
    sig_asset = torch.cat([torch.full((32,), 0.014), torch.full((n_assets - 32,), 0.036)])

    def _gen_sessions(n_s: int, seed_s: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        gs = torch.Generator().manual_seed(seed_s)
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_s):
            # Realistic non-zero cross-sectional feature mean (common level + CS spread!)
            common_x = torch.randn((1, d_in), generator=gs) * 1.2 + 0.5
            x_cs = torch.randn((n_assets, d_in), generator=gs)
            x_cs = x_cs - x_cs.mean(dim=0, keepdim=True)
            x = common_x + x_cs
            alpha_true = x_cs @ true_w  # std ~ 0.008 -> CS R^2_Bayes ~ 0.04..0.15 on Core!
            mkt_shock = torch.randn((1,), generator=gs) * 0.035  # huge unforecastable rank-1 shock!
            idio_noise = torch.randn((n_assets,), generator=gs) * sig_asset
            y = mkt_shock + alpha_true + idio_noise
            out.append((x, y))
        return out

    train_sess = _gen_sessions(n_train_sess, 202)
    test_sess = _gen_sessions(n_test_sess, 303)

    # Identical linear input encoder init for paired comparison
    torch.manual_seed(404)
    base_enc = nn.Linear(d_in, d_h, bias=False)
    base_head = nn.Linear(d_h, 1, bias=True)
    nn.init.zeros_(base_head.weight)
    nn.init.zeros_(base_head.bias)

    w3d_enc = nn.Linear(d_in, d_h, bias=False)
    w3d_enc.load_state_dict(base_enc.state_dict())
    w3d_ffn = F1D.F1PeriLNSwiGLUBlock(dim=d_h, complete_p_num_blocks=2, layer_scale_init=0.25)
    w3d_loss = F1D.PythagoreanOrthoLossA(hidden_dim=d_h, core_k_min=32, core_k_max=64)
    assert w3d_loss.cs_head is not None
    nn.init.zeros_(w3d_loss.cs_head.weight)
    guard = F1D.F1FullSpectralWeightGuard(max_sigma=2.0)

    opt_base = torch.optim.AdamW(
        list(base_enc.parameters()) + list(base_head.parameters()), lr=4e-3, weight_decay=1e-2
    )
    opt_w3d = torch.optim.AdamW(
        list(w3d_enc.parameters()) + list(w3d_ffn.parameters()) + list(w3d_loss.parameters()),
        lr=4e-3,
        weight_decay=1e-2,
    )

    grad_norms_base: list[float] = []
    grad_norms_w3d: list[float] = []
    for _ep in range(3):
        for x_t, y_t in train_sess:
            opt_base.zero_grad()
            p_b = base_head(base_enc(x_t)).squeeze(-1)
            l_b = (p_b - y_t).pow(2).mean()
            l_b.backward()
            assert base_enc.weight.grad is not None
            grad_norms_base.append(float(base_enc.weight.grad.norm().item()))
            opt_base.step()

            opt_w3d.zero_grad()
            h_w = w3d_ffn(w3d_enc(x_t))
            l_w = w3d_loss(h_w, y_t, adv_usd=adv, trailing_sigma=sig_asset)["loss_total"]
            l_w.backward()
            assert w3d_enc.weight.grad is not None
            grad_norms_w3d.append(float(w3d_enc.weight.grad.norm().item()))
            opt_w3d.step()
            guard.apply_(w3d_ffn)

    # Evaluate held-out OOS demeaned Core-32 MSE (exact reducible error benchmark!)
    mse_base_list: list[float] = []
    mse_w3d_list: list[float] = []
    ic_base_list: list[float] = []
    ic_w3d_list: list[float] = []
    with torch.no_grad():
        for x_t, y_t in test_sess:
            y_core = y_t[:32] - y_t[:32].mean()
            pb = base_head(base_enc(x_t)).squeeze(-1)[:32]
            pb_c = pb - pb.mean()
            pw = w3d_loss.predict(w3d_ffn(w3d_enc(x_t)), adv_usd=adv, trailing_sigma=sig_asset)[
                "mu_tilde"
            ][:32]
            pw_c = pw - pw.mean()
            mse_base_list.append(float((pb_c - y_core).pow(2).mean().item()))
            mse_w3d_list.append(float((pw_c - y_core).pow(2).mean().item()))
            ic_base_list.append(
                float(
                    ((pb_c * y_core).sum() / (pb_c.norm() * y_core.norm()).clamp_min(1e-12)).item()
                )
            )
            ic_w3d_list.append(
                float(
                    ((pw_c * y_core).sum() / (pw_c.norm() * y_core.norm()).clamp_min(1e-12)).item()
                )
            )

    mean_grad_base = sum(grad_norms_base) / len(grad_norms_base)
    mean_grad_w3d = sum(grad_norms_w3d) / len(grad_norms_w3d)
    mean_mse_base = sum(mse_base_list) / len(mse_base_list)
    mean_mse_w3d = sum(mse_w3d_list) / len(mse_w3d_list)
    mean_ic_base = sum(ic_base_list) / len(ic_base_list)
    mean_ic_w3d = sum(ic_w3d_list) / len(ic_w3d_list)
    print(
        f"[F1_SYNTH_GAIN] grad_base={mean_grad_base:.6f} grad_w3d={mean_grad_w3d:.6f} "
        f"mse_base={mean_mse_base:.6e} mse_w3d={mean_mse_w3d:.6e} "
        f"ic_base={mean_ic_base:.4f} ic_w3d={mean_ic_w3d:.4f}"
    )

    # Prove lower trunk gradient noise, strictly lower OOS MSE, & higher OOS IC!
    assert mean_grad_w3d < 0.5 * mean_grad_base
    assert mean_mse_w3d < mean_mse_base
    assert mean_ic_w3d > mean_ic_base

    # Part B: End-to-end `F1Wave3DStandaloneCore` smoke (forward + step_matured + loss + guard)
    core = F1D.F1Wave3DStandaloneCore(
        F1D.F1Wave3DConfig(hidden_dim=32, num_heads=4, n_landmarks=8, epistemic_proj_dim=4)
    )
    st = core.delta_mem.init_state()
    h0 = torch.randn((48, 32), dtype=torch.float32, requires_grad=True)
    y0 = torch.randn((48,), dtype=torch.float32) * 0.02
    adv48 = torch.exp(torch.linspace(18.0, 10.0, 48))
    st = core.delta_mem.step_matured(h0.detach(), torch.randn((48, 32)), st)
    h_out = core(h0, st, adv_usd=adv48)
    loss_d = core.ortho_loss(h_out, y0, adv_usd=adv48)
    loss_d["loss_total"].backward()
    assert h0.grad is not None and bool(torch.isfinite(h0.grad).all().item())
    assert core.post_step_maintenance_() > 0


def test_11_f1_optimizer_param_groups_bijection_roles_and_as6_08() -> None:
    """`#905 F1-CARBON-P0-03`: explicit `INV-156/157` bijection + `AS6-08` LR/WD scaling."""
    core = F1D.F1Wave3DStandaloneCore(
        F1D.F1Wave3DConfig(hidden_dim=32, num_heads=4, n_landmarks=8, epistemic_proj_dim=4)
    )
    base_lr, wd, m_scale = 3e-4, 1e-2, 5.0
    groups = F1D.build_f1_optimizer_param_groups(
        core, base_lr=base_lr, weight_decay=wd, muon_lr_scale=m_scale, modular_duality=True
    )
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == set(F1D.F1_VALID_PARAM_ROLES)

    # Exact bijection over all trainable parameters (`0` dropped, `0` duplicated)
    all_model_ids = {id(p) for p in core.parameters() if p.requires_grad}
    all_group_ids: list[int] = []
    for g in groups:
        all_group_ids.extend(id(p) for p in g["params"])
    assert len(all_group_ids) == len(set(all_group_ids))
    assert set(all_group_ids) == all_model_ids

    # `AS6-08` single-owner Muon scaling: `lr_m * wd_m == base_lr * wd`
    g_muon = by_name[F1D.F1_ROLE_MUON_HIDDEN]
    g_zero = by_name[F1D.F1_ROLE_ZERO_INIT_GATES_AND_HEADS]
    g_nodec = by_name[F1D.F1_ROLE_NO_DECAY]
    assert g_muon["use_muon"] is True and g_muon["modular_duality"] is True
    assert abs(g_muon["lr"] - base_lr * m_scale) < 1e-15
    assert abs(g_muon["weight_decay"] - wd / m_scale) < 1e-15
    assert abs(g_muon["lr"] * g_muon["weight_decay"] - base_lr * wd) < 1e-15
    assert g_zero["use_muon"] is False and abs(g_zero["weight_decay"] - wd) < 1e-15
    assert g_nodec["use_muon"] is False and g_nodec["weight_decay"] == 0.0

    # 2D/3D gate logits & Householder spheres strictly protected in `no_decay` (`use_muon=False`)
    nodec_names = set(g_nodec["param_names"])
    for protected in (
        "delta_mem.beta_logit",
        "delta_mem.theta_logit",
        "delta_mem.alpha_logit",
        "delta_mem.householder_u",
        "diff_csssa.lambda_logit",
        "peri_ffn_1.layer_scale",
        "peri_ffn_2.layer_scale",
        "delta_mem.read_eg_norm.tau_raw",
        "delta_mem.read_gate.bias",
        "diff_csssa.gate_proj.bias",
        "ortho_loss.mkt_head.bias",
    ):
        assert protected in nodec_names, f"{protected} leaked out of no_decay!"

    # All `delta_mem` projections (`#1003 G5`), `zero_init=True` 2D gates & `ortho_loss` heads
    # are strictly routed OFF Muon into AdamW decay (`f1_zero_init_gates_and_heads`)!
    zero_names = set(g_zero["param_names"])
    for z_name in (
        "delta_mem.q_proj.weight",
        "delta_mem.k_proj.weight",
        "delta_mem.v_proj.weight",
        "delta_mem.out_proj.weight",
        "delta_mem.read_gate.weight",
        "diff_csssa.gate_proj.weight",
        "diff_csssa.out_proj.weight",
        "ortho_loss.cs_head.weight",
        "ortho_loss.mkt_head.weight",
    ):
        assert z_name in zero_names, f"{z_name} missing from zero_init_gates_and_heads!"

    # Non-memory 2D trunk/attn & 3D landmark keys strictly in `f1_muon_hidden`
    muon_names = set(g_muon["param_names"])
    for mem_excluded in (
        "delta_mem.q_proj.weight",
        "delta_mem.k_proj.weight",
        "delta_mem.v_proj.weight",
    ):
        assert mem_excluded not in muon_names, f"{mem_excluded} leaked into Muon!"
    for m_name in (
        "diff_csssa.q1_proj.weight",
        "diff_csssa.q2_proj.weight",
        "diff_csssa.v_proj.weight",
        "diff_csssa.landmark_k1",
        "diff_csssa.landmark_k2",
        "peri_ffn_1.w_gate.weight",
        "peri_ffn_1.w_up.weight",
        "peri_ffn_1.w_down.weight",
    ):
        assert m_name in muon_names, f"{m_name} missing from f1_muon_hidden!"

    # Untagged foreign parameter fails closed immediately
    with pytest.raises(ValueError, match="UNREGISTERED_F1_PARAM_ROLE"):
        F1D.build_f1_optimizer_param_groups(nn.Linear(8, 8))


def test_12_astra_turn02_all_8_p0_kills_g1_g2_g4_g5_and_p0_f1_01_to_04(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact reproduction kills for ALL 8/8 Astra Team #4 Turn-02 F1 P0s (`#1003` / `#1005`)."""
    # --- P0-F1-01: Reject illegal FM-8 codes (`(-1,)`, `(0,)`, `(True,)`, duplicates, etc.) ---
    for bad_codes in (
        (-1,),
        (0,),
        (99,),
        (17, -1),
        (17, 17),
        (True,),
        (17.0,),
        (),
    ):
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F1D.F1Wave3DConfig(active_fm8_codes=bad_codes)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F1D.F1DeltaProduct2Config(active_fm8_codes=bad_codes)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            F1D.validate_fm8_partition_ids_strict(
                torch.tensor([-1], dtype=torch.int64),
                active_fm8_codes=bad_codes,  # type: ignore[arg-type]
            )

    # --- P0-F1-02: Astra's exact FP32 constant-offset rank-budget adversary ---
    h_adv = (
        1e-8
        * torch.cat(
            [torch.eye(128, dtype=torch.float32), -torch.eye(128, dtype=torch.float32)], dim=0
        )
    ).to(dtype=torch.float32)
    delta_adv = torch.ones_like(h_adv)
    delta_adv[:, 0] = 0.0
    rb = F1D.F1FrobeniusResidualRankBudget(rho=0.05)
    pr_init = _participation_ratio_centered_fp64(h_adv)
    h_out_adv = rb(h_adv, delta_adv)
    pr_out = _participation_ratio_centered_fp64(h_out_adv)
    assert pr_init > 127.99
    assert pr_out >= rb.guaranteed_pr_retention_ratio * pr_init - 1e-4, (
        f"P0-F1-02 regression: PR collapsed from {pr_init:.2f} to {pr_out:.2f}"
    )

    # --- P0-F1-03: Future `isfinite(y_raw)` MUST NEVER change returned `mu_raw` (`0-ULP`!) ---
    ol = F1D.PythagoreanOrthoLossA(hidden_dim=1, active_fm8_codes=(17,))
    with torch.no_grad():
        assert ol.cs_head is not None and ol.mkt_head is not None
        ol.cs_head.weight.fill_(1.0)
        ol.mkt_head.weight.zero_()
        assert ol.mkt_head.bias is not None
        ol.mkt_head.bias.zero_()
    h3 = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
    pred_direct = ol.predict(h3)
    fwd_clean = ol(h3, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
    fwd_nan = ol(h3, torch.tensor([1.0, 2.0, float("nan")], dtype=torch.float32))
    _assert_bitwise_equal(fwd_clean["mu_raw"], pred_direct["mu_raw"], label="p0_f1_03_clean")
    _assert_bitwise_equal(fwd_nan["mu_raw"], pred_direct["mu_raw"], label="p0_f1_03_nan_invar")
    assert torch.allclose(
        fwd_nan["mu_raw"], torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32), atol=1e-7
    )
    assert float(fwd_nan["pythagorean_residual_abs"].item()) < 1e-6

    # --- G4: Prevent `[N, 1] - [N] -> [N, N]` quadratic broadcast on disabled loss path ---
    ol_off = F1D.PythagoreanOrthoLossA(hidden_dim=4, enabled=False)
    h_g4 = torch.zeros((3, 4), dtype=torch.float32)
    y_g4 = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    ok_res = ol_off(h_g4, y_g4, raw_pred_if_disabled=y_g4)
    assert float(ok_res["loss_total"].item()) == 0.0
    for bad_pred in (y_g4.unsqueeze(-1), y_g4.unsqueeze(0), torch.zeros((3, 2))):
        with pytest.raises(ValueError, match="RAW_PRED_SHAPE_MISMATCH"):
            ol_off(h_g4, y_g4, raw_pred_if_disabled=bad_pred)

    # --- G2 + P0-F1-04: Runtime spy proving ZERO `Tensor.__bool__`, `.item()`, `.cpu()`,
    #     `cholesky_ex`, or `cholesky_inverse` calls in hot `forward()` AND `update_matured()`! ---
    core = F1D.F1Wave3DStandaloneCore(
        F1D.F1Wave3DConfig(hidden_dim=32, num_heads=4, n_landmarks=8, epistemic_proj_dim=8)
    )
    assert core.delta_mem is not None and core.epistemic_head is not None
    st = core.delta_mem.init_state()
    h18 = torch.randn((18, 32), dtype=torch.float32)
    adv18 = torch.exp(torch.linspace(12.0, 18.0, 18, dtype=torch.float32))
    # Populate ALL 9 legal FM-8 partitions (2 assets each) + test mixed illegal PIDs too!
    pid9 = torch.tensor([c for c in F1D.FM8_LEGAL_CODES for _ in range(2)], dtype=torch.int64)
    pid_mix = pid9.clone()
    pid_mix[0] = 0
    pid_mix[1] = 99

    sync_counts = {"bool": 0, "item": 0, "cpu": 0, "cholesky_ex": 0, "cholesky_inverse": 0}
    orig_bool = torch.Tensor.__bool__
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu
    orig_chol_ex = torch.linalg.cholesky_ex
    orig_chol_inv = torch.cholesky_inverse

    def _spy_bool(self: torch.Tensor) -> bool:
        sync_counts["bool"] += 1
        return orig_bool(self)

    def _spy_item(self: torch.Tensor) -> Any:
        sync_counts["item"] += 1
        return orig_item(self)

    def _spy_cpu(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        sync_counts["cpu"] += 1
        return orig_cpu(self, *a, **kw)

    def _spy_chol_ex(*a: Any, **kw: Any) -> Any:
        sync_counts["cholesky_ex"] += 1
        return orig_chol_ex(*a, **kw)

    def _spy_chol_inv(*a: Any, **kw: Any) -> Any:
        sync_counts["cholesky_inverse"] += 1
        return orig_chol_inv(*a, **kw)

    monkeypatch.setattr(torch.Tensor, "__bool__", _spy_bool)
    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", _spy_chol_ex)
    monkeypatch.setattr(torch, "cholesky_inverse", _spy_chol_inv)

    _ = core(h18, st, adv_usd=adv18, fm8_partition_ids=pid9)
    _ = core(h18, st, adv_usd=adv18, fm8_partition_ids=pid_mix)
    core.epistemic_head.update_matured(h18, fm8_partition_ids=pid9)
    _ = core.epistemic_head(
        h18,
        log_sigma=torch.zeros(18),
        log_liq=torch.zeros(18),
        coverage=torch.ones(18),
        fm8_partition_ids=pid9,
    )
    monkeypatch.undo()
    assert sync_counts == {
        "bool": 0,
        "item": 0,
        "cpu": 0,
        "cholesky_ex": 0,
        "cholesky_inverse": 0,
    }, f"Hot-path host syncs / cuSOLVER detected: {sync_counts}"

    # Verify exact FP64 inverse accuracy `G @ P == I` across all 9 updated partitions
    eye8 = torch.eye(8, dtype=torch.float64)
    for p_idx in range(9):
        assert int(core.epistemic_head.n_matured_steps[p_idx].item()) == 1
        inv_err = float(
            (core.epistemic_head.gram_mat[p_idx] @ core.epistemic_head.prec_mat[p_idx] - eye8)
            .abs()
            .max()
            .item()
        )
        assert inv_err < 1e-11, f"Partition {p_idx} batched SPD inv err={inv_err}"

    # --- G5: Owner-module precedence on integrated backbone (memories, _SpectralLinear, router,
    #     BatchEnsemble `r_in`/`s_mid`, while keeping genuine SwiGLU `w_gate` on Muon!) ---
    class _SpectralLinear(nn.Linear):
        pass

    class _MockRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 16))

    class _MockTabMSkip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.r_in = nn.Parameter(torch.ones(8, 16))
            self.s_mid = nn.Parameter(torch.ones(8, 16))

    class _MockIntegratedF1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.core = core
            self.sn_h = _SpectralLinear(16, 16, bias=False)
            self.router = _MockRouter()
            self.enc_tabm_skip = _MockTabMSkip()
            self.w_gate = nn.Linear(16, 32, bias=False)

    integ = _MockIntegratedF1()
    igroups = F1D.build_f1_optimizer_param_groups(integ, allow_untagged_backbone=True)
    iby = {g["name"]: set(g["param_names"]) for g in igroups}
    muon_i = iby[F1D.F1_ROLE_MUON_HIDDEN]
    zero_i = iby[F1D.F1_ROLE_ZERO_INIT_GATES_AND_HEADS]
    nodec_i = iby[F1D.F1_ROLE_NO_DECAY]
    assert "core.delta_mem.q_proj.weight" in zero_i
    assert "core.delta_mem.k_proj.weight" in zero_i
    assert "core.delta_mem.v_proj.weight" in zero_i
    assert "sn_h.weight" in zero_i and "sn_h.weight" not in muon_i
    assert "router.weight" in zero_i and "router.weight" not in muon_i
    assert "enc_tabm_skip.r_in" in nodec_i and "enc_tabm_skip.r_in" not in muon_i
    assert "enc_tabm_skip.s_mid" in nodec_i and "enc_tabm_skip.s_mid" not in muon_i
    assert "w_gate.weight" in muon_i


def test_13_astra_turn02_p1_edge_cases_spectral_near_cap_tiny_weights_and_empty_n0() -> None:
    """Close all 3/3 Astra Turn-02 F1 P1s: near-cap spectral guard, 1e-19 weights, & N=0 loss."""
    # P1-1: Near-cap spectral guard preserves `sigma_ub <= cap` 0-ULP & enforces `sigma_1 <= cap`
    torch.manual_seed(13)

    class _NearCapMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate = nn.Linear(32, 32, bias=False)
            self.w_up = nn.Linear(32, 32, bias=False)

    nm = _NearCapMod()
    with torch.no_grad():
        q_orth, _ = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64))
        nm.w_gate.weight.copy_((1.99 * q_orth).to(torch.float32))
        g_mat = torch.randn(32, 32, dtype=torch.float64)
        g_sig = float(torch.linalg.svdvals(g_mat).max().item())
        nm.w_up.weight.copy_(((1.50 / g_sig) * g_mat).to(torch.float32))
    w_up_before = nm.w_up.weight.detach().clone()
    assert float(F1D._spectral_norm_upper_bound_fp64(nm.w_up.weight).item()) <= 2.0
    F1D.apply_f1_full_spectral_weight_guard_(nm, max_sigma=2.0)
    assert (
        float(torch.linalg.svdvals(nm.w_gate.weight.to(torch.float64)).max().item()) <= 2.0 + 1e-6
    )
    _assert_bitwise_equal(nm.w_up.weight, w_up_before, label="p1_1_sigma_ub_le_cap_0ulp")

    # P1-3a: Tiny weights `[1e-19, 1e-19, 1e-19]` preserve exact Pythagorean identity!
    ol = F1D.PythagoreanOrthoLossA(hidden_dim=8, active_fm8_codes=(17,))
    h_t = torch.randn((3, 8), dtype=torch.float64)
    y_t = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    w_tiny = torch.full((3,), 1e-19, dtype=torch.float64)
    res_tiny = ol(h_t, y_t, weights=w_tiny)
    assert float(res_tiny["pythagorean_residual_abs"].item()) < 1e-13
    assert (
        abs(float(res_tiny["loss_total"].item()) - float(res_tiny["loss_total_direct"].item()))
        < 1e-13
    )

    # P1-3b: Empty `N = 0` input works cleanly in BOTH `predict()` and `forward()` (no KeyError!)
    h_empty = torch.zeros((0, 8), dtype=torch.float32)
    y_empty = torch.zeros((0,), dtype=torch.float32)
    p_empty = ol.predict(h_empty)
    assert p_empty["mu_raw"].shape == (0,) and p_empty["weights_fp64"].shape == (0,)
    f_empty = ol(h_empty, y_empty)
    assert float(f_empty["loss_total"].item()) == 0.0 and f_empty["mu_raw"].shape == (0,)


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    bad_code=st.integers(min_value=-50, max_value=120).filter(
        lambda c: c not in F1D.FM8_LEGAL_CODES
    ),
    h_exp=st.integers(min_value=-9, max_value=1),
    offset_exp=st.integers(min_value=-2, max_value=3),
    bnd_exp=st.integers(min_value=-10, max_value=10),
)
def test_14_hypothesis_fm8_allowlist_and_rank_budget_fp32_constant_offset(
    bad_code: int, h_exp: int, offset_exp: int, bnd_exp: int
) -> None:
    with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
        F1D.F1Wave3DConfig(active_fm8_codes=(bad_code,))
    scale_h = float(10.0**h_exp)
    scale_off = float(10.0**offset_exp)
    h = (
        scale_h
        * torch.cat(
            [torch.eye(16, dtype=torch.float32), -torch.eye(16, dtype=torch.float32)], dim=0
        )
    ).to(dtype=torch.float32)
    delta = torch.full_like(h, scale_off)
    delta[:, 0] = 0.0
    rb = F1D.F1FrobeniusResidualRankBudget(rho=0.05)
    pr_in = _participation_ratio_centered_fp64(h)
    pr_out = _participation_ratio_centered_fp64(rb(h, delta))
    assert pr_out >= rb.guaranteed_pr_retention_ratio * pr_in - 1e-4

    # `#1072 P0-F1-02`: Arbitrary FP32 exponent boundary `base = 2^e` with `base - 2^(e-24)`
    base = float(2.0**bnd_exp)
    step_below = float(2.0 ** (bnd_exp - 24))
    h_b = torch.full((32, 16), base - step_below, dtype=torch.float32)
    h_b[torch.arange(16), torch.arange(16)] = base
    d_b = torch.full_like(h_b, base)
    d_b[:, 0] = 0.0
    pr_b_in = _participation_ratio_centered_fp64(h_b)
    pr_b_out = _participation_ratio_centered_fp64(rb(h_b, d_b))
    assert pr_b_out >= rb.guaranteed_pr_retention_ratio * pr_b_in - 1e-4


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    w_exp=st.integers(min_value=-22, max_value=2),
    nan_idx=st.integers(min_value=0, max_value=7),
    seed=st.integers(min_value=0, max_value=500),
)
def test_15_hypothesis_pythagorean_causal_invariance_and_tiny_weights(
    w_exp: int, nan_idx: int, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    ol = F1D.PythagoreanOrthoLossA(hidden_dim=8, active_fm8_codes=(17,))
    h = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    y1 = torch.randn((8,), generator=gen, dtype=torch.float64)
    y2 = y1.clone()
    y2[nan_idx] = float("nan")
    w = torch.full((8,), float(10.0**w_exp), dtype=torch.float64)
    pred0 = ol.predict(h, weights=w)
    r1 = ol(h, y1, weights=w)
    r2 = ol(h, y2, weights=w)
    _assert_bitwise_equal(r1["mu_raw"], pred0["mu_raw"], label="hyp_causal_y1")
    _assert_bitwise_equal(r2["mu_raw"], pred0["mu_raw"], label="hyp_causal_y2_nan")
    assert float(r1["pythagorean_residual_abs"].item()) < 1e-11
    assert float(r2["pythagorean_residual_abs"].item()) < 1e-11


@settings(derandomize=True, database=None, max_examples=25, deadline=None)
@given(
    n_rows=st.integers(min_value=2, max_value=12),
    bad_cols=st.integers(min_value=1, max_value=4),
    tr_scale_exp=st.integers(min_value=0, max_value=4),
    seed=st.integers(min_value=0, max_value=500),
)
def test_16_hypothesis_batched_spd_inv_accuracy_and_g4_shape_guard(
    n_rows: int, bad_cols: int, tr_scale_exp: int, seed: int
) -> None:
    gen = torch.Generator().manual_seed(seed)
    ep = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(hidden_dim=16, proj_dim=4, active_fm8_codes=(17, 22))
    )
    h_scale = float(10.0**tr_scale_exp)
    h = h_scale * torch.randn((n_rows, 16), generator=gen, dtype=torch.float32)
    pid = torch.tensor([17 if i % 2 == 0 else 22 for i in range(n_rows)], dtype=torch.int64)
    ep.update_matured(h, fm8_partition_ids=pid)
    eye4 = torch.eye(4, dtype=torch.float64)
    for p_idx in range(2):
        err = float((ep.gram_mat[p_idx] @ ep.prec_mat[p_idx] - eye4).abs().sum(dim=-1).amax())
        assert err < 1e-11

    ol_off = F1D.PythagoreanOrthoLossA(hidden_dim=4, enabled=False)
    h0 = torch.zeros((n_rows, 4), dtype=torch.float32)
    y0 = torch.zeros((n_rows,), dtype=torch.float32)
    with pytest.raises(ValueError, match="RAW_PRED_SHAPE_MISMATCH"):
        ol_off(h0, y0, raw_pred_if_disabled=torch.zeros((n_rows, bad_cols), dtype=torch.float32))


def test_17_astra_turn03_p0_kills_canonical_root_fp32_boundary_and_large_trace_gram() -> None:
    """Close ALL 3/3 Astra Team #4 Turn-03 F1 P0s (`G5`, `P0-F1-02`, `P0-F1-04`) + PR oracle."""
    # --- PR oracle scale-invariance (`T1:44-51` coverage fix) ---
    h_tiny_iso = 1e-9 * torch.cat(
        [torch.eye(16, dtype=torch.float64), -torch.eye(16, dtype=torch.float64)], dim=0
    )
    assert abs(_participation_ratio_centered_fp64(h_tiny_iso) - 16.0) < 1e-12

    # --- P0-F1-02: Exact Astra Turn-03 FP32 exponent-boundary counterexample ---
    h_bnd = torch.full((256, 128), 1.0 - 2.0**-24, dtype=torch.float32)
    h_bnd[torch.arange(128), torch.arange(128)] = 1.0
    delta_bnd = torch.ones_like(h_bnd)
    delta_bnd[:, 0] = 0.0
    h_bnd_g = h_bnd.clone().requires_grad_(True)
    delta_bnd_g = delta_bnd.clone().requires_grad_(True)
    rb = F1D.F1FrobeniusResidualRankBudget(rho=0.05)
    pr_in = _participation_ratio_centered_fp64(h_bnd)
    assert pr_in > 127.0
    out_bnd, sc_bnd = rb(h_bnd_g, delta_bnd_g, return_scale=True)
    pr_out = _participation_ratio_centered_fp64(out_bnd)
    assert pr_out >= rb.guaranteed_pr_retention_ratio * pr_in
    assert abs(pr_out - pr_in) < 1e-9, f"Expected exact H restore: pr_in={pr_in}, pr_out={pr_out}"
    _assert_bitwise_equal(out_bnd, h_bnd, label="p0_f1_02_fp32_boundary_restore")
    assert float(sc_bnd.abs().max().item()) == 0.0
    out_bnd.sum().backward()
    assert h_bnd_g.grad is not None and torch.isfinite(h_bnd_g.grad).all()
    assert delta_bnd_g.grad is not None and torch.isfinite(delta_bnd_g.grad).all()

    # --- P0-F1-04: Large-trace Gram `tr(G) > 1e4 * lam` (`N=15,000` cyclic, concentrated, Gaussian)
    ep = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(
            hidden_dim=16, proj_dim=8, ridge_lambda=1.0, active_fm8_codes=(17,)
        )
    )
    eye8 = torch.eye(8, dtype=torch.float64)
    p_mat = ep.proj_mat.to(dtype=torch.float32)  # [16, 8] orthonormal columns

    # Case A: Concentrated `G = diag(15001, 1, ..., 1)` (`tr(G) = 15008 > 1e4`)
    h_conc = (15000.0**0.5) * p_mat[:, 0:1].transpose(0, 1)  # [1, 16] -> phi = [sqrt(15000), 0..]
    ep.update_matured(h_conc, fm8_partition_ids=torch.tensor([17], dtype=torch.int64))
    err_conc = float((ep.gram_mat[0] @ ep.prec_mat[0] - eye8).abs().sum(dim=-1).amax())
    assert err_conc < 1e-13, f"Concentrated Gram inv inf-norm err={err_conc}"
    assert abs(float(ep.gram_mat[0, 0, 0].item()) - 15001.0) < 1e-2

    # Case B: `N = 15,000` cyclic one-hot rows in projected basis (`tr(G) = 15008`)
    ep_cyc = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(
            hidden_dim=16, proj_dim=8, ridge_lambda=1.0, active_fm8_codes=(17,)
        )
    )
    idx_cyc = torch.arange(15_000, dtype=torch.int64) % 8
    h_cyc = ep_cyc.proj_mat.to(dtype=torch.float32).transpose(0, 1)[idx_cyc]  # [15000, 16]
    ep_cyc.update_matured(h_cyc, fm8_partition_ids=torch.full((15_000,), 17, dtype=torch.int64))
    err_cyc = float((ep_cyc.gram_mat[0] @ ep_cyc.prec_mat[0] - eye8).abs().sum(dim=-1).amax())
    assert err_cyc < 1e-13, f"N=15,000 cyclic Gram inv inf-norm err={err_cyc}"

    # Case C: `N = 5,000` Gaussian rows (`tr(G) ~ 40,008 > 1e4`)
    gen_g = torch.Generator().manual_seed(42)
    ep_gau = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(
            hidden_dim=16, proj_dim=8, ridge_lambda=1.0, active_fm8_codes=(17,)
        )
    )
    h_gau = torch.randn((5_000, 16), generator=gen_g, dtype=torch.float32)
    ep_gau.update_matured(h_gau, fm8_partition_ids=torch.full((5_000,), 17, dtype=torch.int64))
    err_gau = float((ep_gau.gram_mat[0] @ ep_gau.prec_mat[0] - eye8).abs().sum(dim=-1).amax())
    assert err_gau < 1e-13, f"N=5,000 Gaussian Gram inv inf-norm err={err_gau}"

    # Case D: Genuinely singular matrix triggers consistent regularized `(G_reg, G_reg^-1)` or
    # atomic rollback (stored pair ALWAYS satisfies true matrix `||G_stored @ P - I||_inf < 1e-11`!)
    g_sing = torch.zeros((1, 4, 4), dtype=torch.float64)
    g_sing[0, 0, 0] = 1e6
    g_st, p_st, ok_st = F1D._batched_spd_inv_fp64_nosync(g_sing, lam=1.0)
    assert bool(ok_st[0].item()) is True
    err_sing = float(
        (g_st[0] @ p_st[0] - torch.eye(4, dtype=torch.float64)).abs().sum(dim=-1).amax()
    )
    assert err_sing < 1e-11, f"Regularized fallback stored-Gram inf-norm residual={err_sing}"

    # Case E (`#1111` Astra Turn-04 exact correlated counterexample): `H[:, :8] = +/- 1.375`
    # (`G[0,0] = 28360.375`, `max_elem < 1e-11` BUT true matrix `||GP - I||_inf > 1e-11`!)
    ep_corr = F1D.VolOrthogonalPrivateLeverageEpistemicHead(
        F1D.F1EpistemicLeverageConfig(
            hidden_dim=128, proj_dim=8, ridge_lambda=1.0, active_fm8_codes=(17,)
        )
    )
    with torch.no_grad():
        ep_corr.proj_mat.copy_(torch.eye(128, 8, dtype=torch.float64))
    h_corr = torch.zeros((15_000, 128), dtype=torch.float64)
    h_corr[:, :8] = 1.375
    h_corr[::2, :8] *= -1.0
    g_corr = (eye8 + h_corr[:, :8].T @ h_corr[:, :8]).unsqueeze(0)
    _, _, ok_corr = F1D._batched_spd_inv_fp64_nosync(g_corr, lam=1.0)
    assert bool(ok_corr[0].item()) is False, (
        "Correlated G[0,0]=28360.375 must fail matrix inf-norm!"
    )
    ep_corr.update_matured(h_corr, fm8_partition_ids=torch.full((15_000,), 17, dtype=torch.int64))
    assert int(ep_corr.n_matured_steps[0].item()) == 0
    err_corr_stored = float(
        (ep_corr.gram_mat[0] @ ep_corr.prec_mat[0] - eye8).abs().sum(dim=-1).amax()
    )
    assert err_corr_stored < 1e-11, f"Stored (G, P) breached matrix inf-norm: {err_corr_stored}"

    # --- G5: Canonical `MarsTitanThreeMemoryV3` root class MUST NOT expel trunk from Muon! ---
    class MarsTitanThreeMemoryV3(nn.Module):  # noqa: N801 - exact canonical root name reproducer
        def __init__(self) -> None:
            super().__init__()
            self.core = F1D.F1Wave3DStandaloneCore(
                F1D.F1Wave3DConfig(
                    hidden_dim=16,
                    num_heads=2,
                    n_landmarks=4,
                    epistemic_proj_dim=4,
                    active_fm8_codes=(17,),
                )
            )
            self.trunk_ffn = nn.Module()
            self.trunk_ffn.w_gate = nn.Linear(16, 32, bias=False)
            self.trunk_ffn.w_up = nn.Linear(16, 32, bias=False)
            self.trunk_ffn.w_down = nn.Linear(32, 16, bias=False)
            self.memory_bank = nn.Module()
            self.memory_bank.q_proj = nn.Linear(16, 16, bias=False)

    root_mock = MarsTitanThreeMemoryV3()
    rgroups = F1D.build_f1_optimizer_param_groups(root_mock, allow_untagged_backbone=True)
    rby = {g["name"]: set(g["param_names"]) for g in rgroups}
    assert "trunk_ffn.w_gate.weight" in rby[F1D.F1_ROLE_MUON_HIDDEN]
    assert "trunk_ffn.w_up.weight" in rby[F1D.F1_ROLE_MUON_HIDDEN]
    assert "trunk_ffn.w_down.weight" in rby[F1D.F1_ROLE_MUON_HIDDEN]
    assert "core.peri_ffn_1.w_gate.weight" in rby[F1D.F1_ROLE_MUON_HIDDEN]
    assert "core.delta_mem.q_proj.weight" in rby[F1D.F1_ROLE_ZERO_INIT_GATES_AND_HEADS]
    assert "memory_bank.q_proj.weight" in rby[F1D.F1_ROLE_ZERO_INIT_GATES_AND_HEADS]
    assert len(rby[F1D.F1_ROLE_MUON_HIDDEN]) >= 12

    # Real canonical `MarsTitanThreeMemoryV3` integration check when repo `src/` is available
    repo_src = pathlib.Path("/home/gonzalo/mars-titan/src")
    if repo_src.is_dir():
        from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
            MarsTitan3MemConfig,
        )
        from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
            MarsTitanThreeMemoryV3 as RealF1Model,
        )

        real_m = RealF1Model(MarsTitan3MemConfig())
        real_groups = F1D.build_f1_optimizer_param_groups(real_m, allow_untagged_backbone=True)
        real_by = {g["name"]: set(g["param_names"]) for g in real_groups}
        real_muon = real_by[F1D.F1_ROLE_MUON_HIDDEN]
        real_zero = real_by[F1D.F1_ROLE_ZERO_INIT_GATES_AND_HEADS]
        real_nodec = real_by[F1D.F1_ROLE_NO_DECAY]
        assert len(real_muon) == 12, f"Expected 12 Muon matrices, got {sorted(real_muon)}"
        for must_muon in (
            "trunk_ffn.w_gate.weight",
            "trunk_ffn.w_up.weight",
            "trunk_ffn.w_down.weight",
            "fusion_proj.weight",
            "enc_prices.proj.weight",
            "enc_tabm_skip.fc1.weight",
        ):
            assert must_muon in real_muon
        for must_excl in (
            "memory_bank.q_proj.weight",
            "memory_bank.k_proj.weight",
            "memory_bank.v_proj.weight",
            "memory_bank.router_mkt_gates.weight",
            "memory_bank.router_asset_gates.weight",
            "memory_bank.read_gate.weight",
            "memory_bank.out_proj.weight",
            "head.alpha_head.weight",
            "target_encoder.weight",
        ):
            assert must_excl in real_zero and must_excl not in real_muon
        for must_nodec in (
            "enc_tabm_skip.r_in",
            "enc_tabm_skip.s_mid",
            "head.tabm_r",
            "head.tabm_s",
        ):
            assert must_nodec in real_nodec and must_nodec not in real_muon

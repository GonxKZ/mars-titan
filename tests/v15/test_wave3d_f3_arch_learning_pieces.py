"""Hostile unit, AST, FM-8 isolation, and synthetic paired learning-gain tests for Wave 3D F3."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.nn import functional as F

import mars_titan.v15.families.wave3d_f3_arch_learning_pieces as f3_w3d
from mars_titan.v15.families.wave3d_f3_arch_learning_pieces import (
    F3_FORBIDDEN_COLLISION_SENTINELS,
    FM8_LEGAL_CODES,
    F3DecoupledDepthLoopConfig,
    F3DecoupledDepthLoopDriver,
    F3PartitionedHuberVFFRLSLinearV2,
    F3PartitionedRLSConfig,
    F3RankFloorConfig,
    F3RankFloorGramCovRegularizer,
    F3SmoothLogADVSSMax,
    F3SmoothLogADVSSMaxConfig,
    F3SwiGLUMoEV3,
    F3SwiGLUMoEV3Config,
    F3Wave3DArchBundle,
    F3Wave3DConfig,
    classify_f3_wave3d_param_groups,
    validate_f3_standalone_family,
    validate_fm8_partition_ids_strict,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/families/wave3d_f3_arch_learning_pieces.py"
)


# ---------------------------------------------------------------------------
# 1. AST Hygiene: 0 Bare Asserts, 0 Forward Solves, 0 Hot Syncs, Strict FP32
# ---------------------------------------------------------------------------


def test_ast_hygiene_zero_bare_asserts_zero_hot_syncs_zero_forward_solves() -> None:
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 0 bare assert statements anywhere in production module
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts at lines {bare_asserts}"

    # Track banned linalg calls and exact solve_ex location(s)
    banned_linalg = {"solve", "inv", "pinv", "svd", "eigh", "eigvalsh", "cholesky"}
    low_prec_attrs = {"float16", "bfloat16", "half", "float8_e4m3fn", "float8_e5m2"}
    hot_sync_attrs = {"item", "tolist", "cpu", "numpy", "nonzero"}

    solve_ex_sites: list[tuple[str, str, bool]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                is_hot = item.name in ("forward", "update_matured", "post_step_maintenance")
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Attribute):
                        if is_hot and sub.attr in hot_sync_attrs:
                            raise AssertionError(
                                f"Hot sync `.{sub.attr}` in {node.name}.{item.name}:{sub.lineno}"
                            )
                        if sub.attr in low_prec_attrs:
                            raise AssertionError(
                                f"Low-prec attr `.{sub.attr}` in "
                                f"{node.name}.{item.name}:{sub.lineno}"
                            )
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        fn_name = sub.func.attr
                        if (
                            fn_name in banned_linalg
                            and isinstance(sub.func.value, ast.Attribute)
                            and sub.func.value.attr == "linalg"
                        ):
                            raise AssertionError(
                                f"Banned linalg.{fn_name} in {node.name}.{item.name}:{sub.lineno}"
                            )
                        if fn_name == "solve_ex":
                            has_check_false = any(
                                kw.arg == "check_errors"
                                and isinstance(kw.value, ast.Constant)
                                and kw.value.value is False
                                for kw in sub.keywords
                            )
                            solve_ex_sites.append((node.name, item.name, has_check_false))

    # Also verify zero hot-sync calls in module-level helpers (except host-side strict validator!)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "validate_fm8_partition_ids_strict":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in hot_sync_attrs:
                    raise AssertionError(
                        f"Hot sync `.{sub.attr}` in helper {node.name}:{sub.lineno}"
                    )

    # `solve_ex(check_errors=False)` MUST appear ONLY inside `update_matured` (0 forward solves!)
    assert solve_ex_sites == [("F3PartitionedHuberVFFRLSLinearV2", "update_matured", True)], (
        f"Unexpected solve_ex sites: {solve_ex_sites}"
    )


# ---------------------------------------------------------------------------
# 2. Fail-Closed Governance: Standalone F3 (#419), Strict FP32 (#1934), Vetoes
# ---------------------------------------------------------------------------


def test_fail_closed_standalone_f3_strict_fp32_and_vetoes() -> None:
    # #419: Reject all non-F3 / composite / OMNI family strings
    for bad_fam in ("F1", "F2", "F4", "F5", "F3+F5", "F1_F3", "OMNI", "f3", "", 3):
        with pytest.raises(ValueError, match="CROSS_FAMILY"):
            validate_f3_standalone_family(bad_fam)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="CROSS_FAMILY"):
            F3SwiGLUMoEV3Config(family=bad_fam)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="CROSS_FAMILY"):
            F3Wave3DConfig(family=bad_fam)  # type: ignore[arg-type]

    # #810: Raw isotropic SIGReg strictly VETOED
    for bad_mode in ("sigreg", "isotropic", "vicreg", "barlow"):
        with pytest.raises(ValueError, match="RAW_ISOTROPIC_SIGREG_VETOED"):
            F3RankFloorConfig(loss_mode=bad_mode)  # type: ignore[arg-type]

    # W3C-F3-GAP-01: min_loops < 2, num_loops < min_loops, and bypass_legacy_head=False rejected
    with pytest.raises(ValueError, match="MIN_LOOPS_VIOLATION"):
        F3DecoupledDepthLoopConfig(num_loops=1, min_loops=2)
    with pytest.raises(ValueError, match="MIN_LOOPS_VIOLATION"):
        F3DecoupledDepthLoopConfig(num_loops=1, min_loops=1)
    with pytest.raises(ValueError, match="MIN_LOOPS_VIOLATION"):
        F3Wave3DConfig(enabled=False, num_loops=1, min_loops=1)
    with pytest.raises(ValueError, match="LEGACY_HEAD_IN_LOOP_FORBIDDEN"):
        F3DecoupledDepthLoopConfig(bypass_legacy_head=False)

    # #842 [ASTRA4-C03]: Illegal FM-8 codes & non-1D/non-int partition IDs fail closed
    assert validate_fm8_partition_ids_strict(torch.tensor(FM8_LEGAL_CODES)).numel() == 9
    for bad_code in (-1, 0, 1, 9, 99):
        with pytest.raises(ValueError, match="ILLEGAL_FM8"):
            validate_fm8_partition_ids_strict(torch.tensor([17, bad_code], dtype=torch.int64))
        with pytest.raises(ValueError, match="ILLEGAL_FM8|must be >= 0"):
            F3PartitionedRLSConfig(active_fm8_codes=(17, bad_code))
    with pytest.raises(ValueError, match="strictly 1-D"):
        validate_fm8_partition_ids_strict(torch.full((2, 4), 17, dtype=torch.int64))
    with pytest.raises(TypeError, match="integer dtype"):
        validate_fm8_partition_ids_strict(torch.ones((4,), dtype=torch.complex64))

    # #1934: Strict IEEE-754 FP32/FP64 rejects FP16, BF16, complex64, complex128, int64, bool
    bundle = F3Wave3DArchBundle(F3Wave3DConfig(hidden_dim=32, d_ff=32, n_heads=2, n_landmarks=4))
    assert bundle.rls is not None and bundle.rank_floor is not None
    for bad_dt in (
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.complex128,
        torch.int64,
        torch.bool,
    ):
        x_bad = torch.ones((8, 32), dtype=bad_dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle(x_bad)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle.update_matured(x_bad, torch.randn((8,), dtype=torch.float32))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle.rls(x_bad)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle.rank_floor(x_bad)

    # Strict 1-D mask / FM-8 / vector enforcement (no silent reshape of 2-D tensors!)
    x_ok = torch.randn((16, 32), dtype=torch.float32)
    mask_2d = torch.ones((2, 8), dtype=torch.bool)
    fm8_2d = torch.full((2, 8), 17, dtype=torch.int64)
    adv_2d = torch.ones((2, 8), dtype=torch.float32) * 1e6
    with pytest.raises(ValueError, match="strictly 1-D"):
        bundle(x_ok, valid_mask=mask_2d)
    with pytest.raises(ValueError, match="strictly 1-D"):
        bundle(x_ok, fm8_partition_ids=fm8_2d)
    with pytest.raises(ValueError, match="strictly 1-D"):
        bundle(x_ok, adv_usd=adv_2d)
    with pytest.raises(ValueError, match="strictly 1-D"):
        bundle.update_matured(x_ok, torch.randn((2, 8), dtype=torch.float32))


# ---------------------------------------------------------------------------
# 3. Exact 0-ULP OFF Passthrough Across ALL 5 Pieces & Bundle
# ---------------------------------------------------------------------------


def test_0ulp_off_passthrough_across_all_5_pieces_and_bundle() -> None:
    torch.manual_seed(11)
    x = torch.randn((16, 32), dtype=torch.float32)
    adv = torch.rand((16,), dtype=torch.float32) * 1e7
    fm8 = torch.tensor([17] * 8 + [35] * 8, dtype=torch.int64)
    resid = torch.randn((16,), dtype=torch.float32)

    # P0-04: enabled=False allocates ZERO parameters, ZERO buffers, and draws ZERO global RNG!
    rng_before = torch.get_rng_state()
    moe_off = F3SwiGLUMoEV3(F3SwiGLUMoEV3Config(enabled=False, hidden_dim=32, d_ff=32))
    ssmax_off = F3SmoothLogADVSSMax(
        F3SmoothLogADVSSMaxConfig(enabled=False, hidden_dim=32, n_heads=2, n_landmarks=4)
    )
    rls_off = F3PartitionedHuberVFFRLSLinearV2(
        F3PartitionedRLSConfig(enabled=False, hidden_dim=32, rls_dim=8)
    )
    rf_off = F3RankFloorGramCovRegularizer(F3RankFloorConfig(enabled=False))
    drv_off = F3DecoupledDepthLoopDriver(
        F3DecoupledDepthLoopConfig(enabled=False, hidden_dim=32, d_ff=32, n_heads=2, n_landmarks=4)
    )
    bun_off = F3Wave3DArchBundle(
        F3Wave3DConfig(enabled=False, hidden_dim=32, d_ff=32, n_heads=2, n_landmarks=4, rls_dim=8)
    )
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "OFF __init__ polluted global torch RNG!"

    for mod_off in (moe_off, ssmax_off, rls_off, rf_off, drv_off, bun_off):
        assert list(mod_off.parameters()) == [], f"OFF {type(mod_off).__name__} allocated params!"
        assert list(mod_off.buffers()) == [], f"OFF {type(mod_off).__name__} allocated buffers!"
        mod_off.to(torch.float32)  # _apply guard safe with 0 buffers!

    out_m, diag_m = moe_off(x)
    assert torch.equal(out_m, x)
    assert float(diag_m["z_loss"]) == 0.0
    moe_off.reset_balance_state()
    assert torch.equal(moe_off.post_step_maintenance(), torch.zeros((9, 6), dtype=torch.float64))

    out_s, v0_s, _ = ssmax_off(x, adv_usd=adv, fm8_partition_ids=fm8)
    assert torch.equal(out_s, x)
    assert v0_s is None

    w_off = rls_off.update_matured(x, resid, fm8_partition_ids=fm8)
    assert torch.equal(w_off, torch.zeros((9, 8), dtype=torch.float64))
    rls_off.reset_memory()
    assert torch.equal(rls_off(x, fm8_partition_ids=fm8), torch.zeros_like(x))
    assert torch.equal(
        rls_off.predict_residual_scalar(x, fm8_partition_ids=fm8),
        torch.zeros((16,), dtype=torch.float32),
    )

    loss_rf, _ = rf_off(x, fm8_partition_ids=fm8)
    assert float(loss_rf) == 0.0

    out_d, diag_d = drv_off(x, adv_usd=adv, fm8_partition_ids=fm8)
    assert torch.equal(out_d, x)
    assert diag_d["loops_executed"] == 0
    assert drv_off.post_step_maintenance() == []

    w_boff = bun_off.update_matured(x, resid, fm8_partition_ids=fm8)
    assert torch.equal(w_boff, torch.zeros((9, 8), dtype=torch.float64))
    bun_off.reset_memory()
    out_b, diag_b = bun_off(x, adv_usd=adv, fm8_partition_ids=fm8)
    assert torch.equal(out_b, x)
    assert torch.equal(diag_b["h_loop"], x)
    assert float(diag_b["rank_floor_loss"]) == 0.0
    assert bun_off.post_step_maintenance() == []
    # P0-05(b): OFF bundle still rejects wrong x0 shape & BF16 fail-closed!
    with pytest.raises(ValueError, match="Expected x0 shape"):
        bun_off(torch.randn((16, 99), dtype=torch.float32))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        bun_off(torch.randn((16, 32), dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# 4. Piece 1: F3SwiGLUMoEV3 — Post-Step Bias, 1/K, Chunked N=15k, Exemptions
# ---------------------------------------------------------------------------


def test_f3_swiglu_moe_v3_post_step_bias_1_over_k_n15000_and_exemptions() -> None:
    torch.manual_seed(23)
    cfg = F3SwiGLUMoEV3Config(
        hidden_dim=32, d_ff=32, ctx_dim=8, n_shared=2, n_routed=6, top_k=2, loop_k=2, chunk_size=32
    )
    moe = F3SwiGLUMoEV3(cfg)
    assert moe.tied_loop_residual_scale == pytest.approx(0.50, abs=1e-12)
    moe_k3 = F3SwiGLUMoEV3(F3SwiGLUMoEV3Config(hidden_dim=32, d_ff=32, loop_k=3))
    assert moe_k3.tied_loop_residual_scale == pytest.approx(1.0 / 3.0, abs=1e-12)

    # Force skewed logits so expert 0/1 are heavily overloaded, expert 4/5 starved
    with torch.no_grad():
        moe.router_h.weight.zero_()
        moe.router_h.weight[0, 0] = 6.0
        moe.router_h.weight[1, 0] = 5.0
        moe.router_h.weight[4, 0] = -6.0
        moe.router_h.weight[5, 0] = -6.0

    x = torch.ones((48, 32), dtype=torch.float32)
    ctx = torch.randn((48, 8), dtype=torch.float32)

    # 1. In eval(): ZERO mutation of `_balance_bias`, `_load_accum`, or `_load_steps`!
    moe.eval()
    b_before = moe._balance_bias.clone()
    out_eval, _ = moe(x, ctx=ctx)
    assert torch.isfinite(out_eval).all()
    assert torch.equal(moe._balance_bias, b_before)
    assert float(moe._load_steps.sum()) == 0.0
    assert torch.equal(moe._load_accum, torch.zeros_like(moe._load_accum))

    # 2. In train() forward(): `_balance_bias` STILL NEVER mutates!
    moe.train()
    out_tr, diag_tr = moe(x, ctx=ctx)
    assert torch.equal(moe._balance_bias, b_before)
    us_slot = FM8_LEGAL_CODES.index(17)
    assert float(moe._load_steps[us_slot]) == 1.0
    assert float(diag_tr["z_loss"].detach()) > 0.0

    # G3 eval freeze: calling `post_step_maintenance()` while in `eval()` MUST NOT mutate bias!
    moe.eval()
    b_eval_maint = moe.post_step_maintenance(gamma_scale=1.0).clone()
    assert torch.equal(b_eval_maint, b_before)
    moe.train()

    # 3. ONLY `post_step_maintenance()` in train() mutates `_balance_bias` in deadzone sign dir!
    b_after = moe.post_step_maintenance(gamma_scale=1.0).clone()
    assert float(b_after[us_slot, 0]) == pytest.approx(-cfg.balance_lr, abs=1e-12)  # overloaded
    assert float(b_after[us_slot, 5]) == pytest.approx(+cfg.balance_lr, abs=1e-12)  # starved
    assert float(moe._load_steps.sum()) == 0.0  # accumulators cleanly reset
    # Empty non-US partitions remain bit-exact untouched!
    for p_idx in range(len(FM8_LEGAL_CODES)):
        if p_idx != us_slot:
            assert torch.equal(b_after[p_idx], b_before[p_idx])

    # 4. WSD cooldown `gamma_scale=0.0` freezes `_balance_bias` bit-exact
    _ = moe(x, ctx=ctx)
    b_wsd = moe.post_step_maintenance(gamma_scale=0.0).clone()
    assert torch.equal(b_wsd, b_after)

    # 5. Deadzone `0.02`: perfectly uniform load triggers 0.0 bias change
    with torch.no_grad():
        moe._load_accum[us_slot].fill_(10.0)
        moe._load_steps[us_slot] = 1.0
    b_dz = moe.post_step_maintenance(gamma_scale=1.0).clone()
    assert torch.equal(b_dz, b_after)

    # 6. Dense vs chunked deterministic parity + row-wise 0-ULP isolation + N=15,000 O(N) scaling
    moe.eval()
    x_par = torch.randn((80, 32), dtype=torch.float32)
    moe_dense = F3SwiGLUMoEV3(
        F3SwiGLUMoEV3Config(hidden_dim=32, d_ff=32, ctx_dim=8, chunk_size=256)
    )
    moe_dense.load_state_dict(moe.state_dict())
    moe_dense.eval()
    y_chunk, _ = moe(x_par)
    y_dense, _ = moe_dense(x_par)
    assert torch.allclose(y_chunk, y_dense, atol=1e-6, rtol=1e-6)

    # Row-wise 0-ULP isolation (NaN / 1e6 in row 5 leaves row 0 bit-exact!)
    x_pert = x_par.clone()
    x_pert[5] = float("nan")
    x_pert[6] = 1e6
    y_pert, _ = moe(x_pert)
    assert torch.equal(y_pert[0], y_chunk[0])

    # Real N=15,000 forward smoke test (chunked O(N), finite, < 2 MiB transient chunk!)
    x_15k = torch.randn((15_000, 32), dtype=torch.float32)
    with torch.no_grad():
        y_15k, diag_15k = moe_dense(x_15k)
    assert y_15k.shape == (15_000, 32)
    assert torch.isfinite(y_15k).all()
    assert torch.isfinite(diag_15k["z_loss"])

    # 7. Optimizer group classification: zero-WD router exemption & ZERO sentinel collisions!
    bundle = F3Wave3DArchBundle(
        F3Wave3DConfig(hidden_dim=32, d_ff=32, ctx_dim=8, n_heads=2, n_landmarks=4, rls_dim=8)
    )
    groups = classify_f3_wave3d_param_groups(
        bundle, base_lr=3e-4, muon_lr_scale=3.0, weight_decay=1e-2
    )
    by_role = {g["group_role"]: g for g in groups}
    assert by_role["f3_muon_hidden_2d"]["use_muon"] is True
    assert by_role["f3_muon_hidden_2d"]["lr"] == pytest.approx(9e-4, abs=1e-12)
    # AS6-08 matched fractional decay: lr_muon * wd_muon == base_lr * weight_decay!
    assert by_role["f3_muon_hidden_2d"]["weight_decay"] == pytest.approx(1e-2 / 3.0, rel=1e-12)
    assert by_role["f3_muon_hidden_2d"]["lr"] * by_role["f3_muon_hidden_2d"][
        "weight_decay"
    ] == pytest.approx(3e-4 * 1e-2, rel=1e-12)
    assert by_role["f3_adamw_no_decay_routers_rls"]["use_muon"] is False
    assert by_role["f3_adamw_no_decay_routers_rls"]["weight_decay"] == 0.0
    assert by_role["f3_adamw_no_decay_routers_rls"]["lr"] == pytest.approx(1e-4, abs=1e-12)

    # P0-05(d): Standalone RLS without "rls." prefix routes 100% into zero-WD router/RLS group,
    # and any 4-D tensor routes to AdamW decay (NEVER use_muon=True)!
    rls_standalone = F3PartitionedHuberVFFRLSLinearV2(
        F3PartitionedRLSConfig(hidden_dim=32, rls_dim=8)
    )
    rls_groups = classify_f3_wave3d_param_groups(rls_standalone, base_lr=3e-4, muon_lr_scale=3.0)
    assert len(rls_groups) == 1
    assert rls_groups[0]["group_role"] == "f3_adamw_no_decay_routers_rls"
    assert rls_groups[0]["use_muon"] is False and rls_groups[0]["weight_decay"] == 0.0
    assert len(rls_groups[0]["params"]) == 3  # phi_proj, out_proj, gamma_rls

    conv_wrap = nn.Sequential(nn.Conv2d(2, 2, kernel_size=1, bias=False))
    conv_groups = classify_f3_wave3d_param_groups(conv_wrap, base_lr=3e-4, muon_lr_scale=3.0)
    assert all(not g["use_muon"] for g in conv_groups), "4-D Conv2d leaked into use_muon=True!"

    muon_ids = {id(p) for p in by_role["f3_muon_hidden_2d"]["params"]}
    router_rls_ids = {id(p) for p in by_role["f3_adamw_no_decay_routers_rls"]["params"]}
    for name, p in bundle.named_parameters():
        if "w_gate_" in name or "w_up_" in name or "w_down_" in name:
            assert id(p) in muon_ids, f"SwiGLU weight {name} falsely exempted from SF-Muon!"
        if "router_h" in name or "router_ctx" in name or "rls." in name:
            assert id(p) in router_rls_ids, f"Router/RLS param {name} missed zero-WD exemption!"

    for sentinel in F3_FORBIDDEN_COLLISION_SENTINELS:
        assert not f3_w3d._is_f3_adamw_no_decay_name(sentinel, 2), (
            f"Lethal AdamW exemption collision on 2D sentinel {sentinel!r}!"
        )


# ---------------------------------------------------------------------------
# 5. Piece 2: F3SmoothLogADVSSMax — Smooth N=64..15,000, No 261x Cliff, FM-8
# ---------------------------------------------------------------------------


def test_f3_smooth_log_adv_ssmax_smoothness_n64_to_n15000_and_fm8_isolation() -> None:
    torch.manual_seed(37)
    cfg = F3SmoothLogADVSSMaxConfig(hidden_dim=32, n_heads=4, n_landmarks=8, loop_k=2)
    mod = F3SmoothLogADVSSMax(cfg)

    # Zero-init parameters confirmed
    assert torch.equal(mod.ssmax_s, torch.zeros_like(mod.ssmax_s))
    assert torch.equal(mod.adv_prior_gain, torch.zeros_like(mod.adv_prior_gain))
    assert torch.equal(mod.v_res_logit, torch.zeros_like(mod.v_res_logit))

    # Activate smooth non-zero SSMax + Log-ADV prior and verify ZERO rank-#500/#501 261x cliff!
    with torch.no_grad():
        mod.ssmax_s.fill_(0.6)
        mod.adv_prior_gain.fill_(0.8)

    # Smoothness sweep from N=64 to N=15,000 (O(N*R), finite, bounded norm)
    for n_sz in (64, 256, 1024, 4000, 15_000):
        x_n = torch.randn((n_sz, 32), dtype=torch.float32)
        adv_n = torch.logspace(4.0, 9.0, n_sz, dtype=torch.float32)
        with torch.no_grad():
            y_n, v0_n, d_n = mod(x_n, adv_usd=adv_n)
        assert y_n.shape == (n_sz, 32)
        assert v0_n is not None and v0_n.shape == (8, 4, 8)
        assert torch.isfinite(y_n).all()
        assert float(d_n["adv_z_abs_max"]) <= cfg.adv_clip_z + 1e-9

    # Explicit rank-#500 vs rank-#501 continuity check (NO 261x discrete jump!)
    n_c = 1000
    x_c = torch.randn((n_c, 32), dtype=torch.float32)
    x_c[500] = x_c[499].clone()  # Identical asset features at rank #500 and #501!
    adv_c = torch.logspace(8.0, 5.0, n_c, dtype=torch.float32)
    adv_c[499] = 10_010_000.0
    adv_c[500] = 10_000_000.0  # 0.1% ADV difference right across legacy core_k=500 boundary!
    z_adv = mod._compute_clipped_log_adv_z_fp64(
        None, adv_c, ok=torch.ones(n_c, dtype=torch.bool), fm8_ids=None
    )
    g_eff = float(cfg.adv_prior_max_gain * math.tanh(0.8))
    weight_ratio_500_501 = math.exp(g_eff * abs(float(z_adv[499] - z_adv[500])))
    assert weight_ratio_500_501 < 1.02, f"Discontinuity detected: ratio={weight_ratio_500_501}"
    with torch.no_grad():
        y_c, _, _ = mod(x_c, adv_usd=adv_c)
    assert float((y_c[499] - y_c[500]).abs().max()) < 1e-5

    # 0-ULP FM-8 partition isolation (CN=35 hammered with 1e6 & NaN -> US=17 bit-exact!)
    n_fm = 40
    x_fm = torch.randn((n_fm, 32), dtype=torch.float32, requires_grad=True)
    adv_fm = torch.logspace(5.0, 8.0, n_fm, dtype=torch.float32)
    fm8 = torch.tensor([17] * 20 + [35] * 20, dtype=torch.int64)
    y_a, v0_a, _ = mod(x_fm, adv_usd=adv_fm, fm8_partition_ids=fm8)
    y_a2, _, _ = mod(y_a, adv_usd=adv_fm, fm8_partition_ids=fm8, v0_cache=v0_a)
    loss_a = y_a2[:20].pow(2).sum()
    loss_a.backward()
    grad_us_a = x_fm.grad[:20].detach().clone()

    # Check live gradients on all key zero-init parameters on 2-loop call!
    for pname in ("ssmax_s", "adv_prior_gain", "v_res_logit"):
        p_t = getattr(mod, pname)
        assert p_t.grad is not None and float(p_t.grad.abs().sum()) > 0.0, f"Dead grad on {pname}"
    assert mod.phase1_val_gate_proj.weight.grad is not None
    assert float(mod.phase1_val_gate_proj.weight.grad.abs().sum()) > 0.0
    assert mod.post_sdpa_gate_proj.weight.grad is not None
    assert float(mod.post_sdpa_gate_proj.weight.grad.abs().sum()) > 0.0

    mod.zero_grad(set_to_none=True)
    x_fm_b = x_fm.detach().clone()
    x_fm_b[20:30] = 1e6
    x_fm_b[30:] = float("nan")
    x_fm_b.requires_grad_(True)
    adv_fm_b = adv_fm.clone()
    adv_fm_b[20:] = 1e12
    y_b, v0_b, _ = mod(x_fm_b, adv_usd=adv_fm_b, fm8_partition_ids=fm8)
    y_b2, _, _ = mod(y_b, adv_usd=adv_fm_b, fm8_partition_ids=fm8, v0_cache=v0_b)
    assert torch.equal(y_a[:20].detach(), y_b[:20].detach())
    assert torch.equal(y_a2[:20].detach(), y_b2[:20].detach())
    loss_b = y_b2[:20].pow(2).sum()
    loss_b.backward()
    assert torch.equal(grad_us_a, x_fm_b.grad[:20].detach())

    # P0-01: NaN / +Inf / -Inf / negative adv_usd MUST NOT inject a fake $0-ADV row into z_adv!
    n_p01 = 16
    x_p01 = torch.randn((n_p01, 32), dtype=torch.float32)
    adv_clean = torch.logspace(6.0, 8.0, n_p01, dtype=torch.float32)
    vm_drop0 = torch.ones((n_p01,), dtype=torch.bool)
    vm_drop0[0] = False
    z_ref = mod._compute_clipped_log_adv_z_fp64(None, adv_clean, ok=vm_drop0, fm8_ids=None)
    with torch.no_grad():
        y_ref_adv, _, _ = mod(x_p01, adv_usd=adv_clean, valid_mask=vm_drop0)
    ok_all = torch.ones((n_p01,), dtype=torch.bool)
    for bad_adv in (float("nan"), float("inf"), float("-inf"), -1e6, -1.0):
        adv_bad = adv_clean.clone()
        adv_bad[0] = bad_adv
        z_bad = mod._compute_clipped_log_adv_z_fp64(None, adv_bad, ok=ok_all, fm8_ids=None)
        assert float(z_bad[0]) == 0.0
        assert torch.equal(z_bad[1:], z_ref[1:]), f"Poisoned adv_usd={bad_adv} shifted z_adv[1:]!"
        with torch.no_grad():
            y_bad_adv, _, _ = mod(x_p01, adv_usd=adv_bad, valid_mask=vm_drop0)
        assert torch.equal(y_bad_adv[1:], y_ref_adv[1:])


# ---------------------------------------------------------------------------
# 6. Piece 3: F3PartitionedHuberVFFRLSLinearV2 — 9-FM8 0-ULP, FP64, Tukey, VFF
# ---------------------------------------------------------------------------


def test_f3_partitioned_rls_v2_9partition_0ulp_fp64_tukey_vff_and_nan_safety() -> None:
    torch.manual_seed(53)
    cfg = F3PartitionedRLSConfig(hidden_dim=32, rls_dim=12, rls_ridge=1e-2)
    rls = F3PartitionedHuberVFFRLSLinearV2(cfg)

    # 1. All 9 canonical FM-8 partitions isolated 0-ULP!
    for idx_c, code in enumerate(FM8_LEGAL_CODES):
        h_p = torch.randn((24, 32), dtype=torch.float32)
        e_p = torch.randn((24,), dtype=torch.float32) * (0.01 * (idx_c + 1))
        pids = torch.full((24,), code, dtype=torch.int64)
        rls.update_matured(h_p, e_p, fm8_partition_ids=pids)

    # Snapshot all 8 non-CN partitions before hammering CN=35 + unknown pid=99 with 1e6 & NaN!
    g_snap = rls._g_mat_fm8.clone()
    b_snap = rls._b_vec_fm8.clone()
    w_snap = rls._w_rls_fm8.clone()
    ema_snap = rls._innov_var_ema_fm8.clone()
    cn_slot = FM8_LEGAL_CODES.index(35)
    us_slot = FM8_LEGAL_CODES.index(17)

    h_us_probe = torch.randn((16, 32), dtype=torch.float32)
    pids_us = torch.full((16,), 17, dtype=torch.int64)
    out_us_before = rls(h_us_probe, fm8_partition_ids=pids_us).detach().clone()

    h_bomb = torch.cat([torch.full((12, 32), 1e6), torch.full((12, 32), float("nan"))], dim=0)
    e_bomb = torch.cat([torch.full((12,), 1e5), torch.full((12,), float("nan"))], dim=0)
    # F3-CARBON-P0-02a: unmapped non-negative pid=0 / pid=99 fail closed under default "auto";
    # negative padding sentinel pid=-1 masks cleanly to 0.0 without touching US=17!
    for bad_pid in (0, 99):
        bad_pids = torch.full((16,), bad_pid, dtype=torch.int64)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
            rls.update_matured(h_us_probe, torch.randn((16,)), fm8_partition_ids=bad_pids)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
            rls(h_us_probe, fm8_partition_ids=bad_pids)
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
            rls.predict_residual_scalar(h_us_probe, fm8_partition_ids=bad_pids)

    pids_bomb = torch.tensor([35] * 12 + [-1] * 12, dtype=torch.int64)
    rls.update_matured(h_bomb, e_bomb, fm8_partition_ids=pids_bomb)

    for s_idx in range(len(FM8_LEGAL_CODES)):
        if s_idx == cn_slot:
            continue
        assert torch.equal(rls._g_mat_fm8[s_idx], g_snap[s_idx])
        assert torch.equal(rls._b_vec_fm8[s_idx], b_snap[s_idx])
        assert torch.equal(rls._w_rls_fm8[s_idx], w_snap[s_idx])
        assert torch.equal(rls._innov_var_ema_fm8[s_idx], ema_snap[s_idx])

    # Forward readout on US=17 is 0-ULP unchanged, negative pad pid=-1 returns exact 0.0, mean==0!
    out_us_after = rls(h_us_probe, fm8_partition_ids=pids_us).detach()
    assert torch.equal(out_us_before, out_us_after)
    assert float(out_us_after.mean(dim=0).abs().max()) < 1e-6  # cross-sectionally demeaned!
    out_pad = rls(h_us_probe, fm8_partition_ids=torch.full((16,), -1, dtype=torch.int64))
    assert torch.equal(out_pad, torch.zeros_like(out_pad))
    sc_us = rls.predict_residual_scalar(h_us_probe, fm8_partition_ids=pids_us).detach()
    assert sc_us.shape == (16,) and abs(float(sc_us.mean())) < 1e-6
    sc_pad = rls.predict_residual_scalar(
        h_us_probe, fm8_partition_ids=torch.full((16,), -1, dtype=torch.int64)
    )
    assert torch.equal(sc_pad, torch.zeros_like(sc_pad))

    # Explicit unknown_fm8_policy="mask" masks unknown pid=99 cleanly to exact 0.0 (0 host syncs)
    rls_mask = F3PartitionedHuberVFFRLSLinearV2(
        F3PartitionedRLSConfig(hidden_dim=32, rls_dim=12, unknown_fm8_policy="mask")
    )
    rls_mask.load_state_dict(rls.state_dict())
    rls_mask.update_matured(
        h_us_probe, torch.randn((16,)), fm8_partition_ids=torch.full((16,), 99, dtype=torch.int64)
    )
    assert torch.equal(
        rls_mask(h_us_probe, fm8_partition_ids=torch.full((16,), 99, dtype=torch.int64)),
        torch.zeros_like(h_us_probe),
    )

    # 2. FP64 buffer preservation across `.to(torch.float32)` (`1 + 2^-40` bit-exact!)
    sentinel_fp64 = 1.0 + 2.0**-40
    with torch.no_grad():
        rls._g_mat_fm8[us_slot, 0, 0] = sentinel_fp64
        rls._b_vec_fm8[us_slot, 0] = sentinel_fp64
        rls._w_rls_fm8[us_slot, 0] = sentinel_fp64
        rls._innov_var_ema_fm8[us_slot] = sentinel_fp64
    rls.to(torch.float32)
    assert rls._g_mat_fm8.dtype == torch.float64
    assert rls._b_vec_fm8.dtype == torch.float64
    assert rls._w_rls_fm8.dtype == torch.float64
    assert rls._innov_var_ema_fm8.dtype == torch.float64
    assert float(rls._g_mat_fm8[us_slot, 0, 0]) == sentinel_fp64
    assert float(rls._w_rls_fm8[us_slot, 0]) == sentinel_fp64

    # 3. 2-step non-zero state NaN double-where safety (closes #833 M03!)
    rls_nan = F3PartitionedHuberVFFRLSLinearV2(cfg)
    h1 = torch.randn((32, 32), dtype=torch.float32)
    e1 = torch.randn((32,), dtype=torch.float32) * 0.02
    p1 = torch.full((32,), 17, dtype=torch.int64)
    rls_nan.update_matured(h1, e1, fm8_partition_ids=p1)
    assert float(rls_nan._w_rls_fm8[us_slot].abs().sum()) > 0.0
    g1_s = rls_nan._g_mat_fm8.clone()
    w1_s = rls_nan._w_rls_fm8.clone()
    ema1_s = rls_nan._innov_var_ema_fm8.clone()
    # Step 2 with ALL rows invalid/NaN in US=17 -> bit-exact no-op!
    h2_bad = h1.clone()
    h2_bad[:] = float("nan")
    e2_bad = torch.full((32,), float("nan"))
    rls_nan.update_matured(h2_bad, e2_bad, fm8_partition_ids=p1)
    assert torch.equal(rls_nan._g_mat_fm8, g1_s)
    assert torch.equal(rls_nan._w_rls_fm8, w1_s)
    assert torch.equal(rls_nan._innov_var_ema_fm8, ema1_s)
    # Step 3 with 1 NaN row among valid rows -> finite, zero NaN poisoning!
    h3_mix = torch.randn((32, 32), dtype=torch.float32)
    h3_mix[0] = float("nan")
    e3_mix = torch.randn((32,), dtype=torch.float32) * 0.02
    e3_mix[1] = float("nan")
    rls_nan.update_matured(h3_mix, e3_mix, fm8_partition_ids=p1)
    assert torch.isfinite(rls_nan._g_mat_fm8).all()
    assert torch.isfinite(rls_nan._w_rls_fm8).all()

    # 4. Tukey (c=4.685) exact 0.0 redescending weight (kills M13_drop_tukey_biweight!)
    rls_t1 = F3PartitionedHuberVFFRLSLinearV2(cfg)
    rls_t2 = F3PartitionedHuberVFFRLSLinearV2(cfg)
    rls_t2.load_state_dict(rls_t1.state_dict())
    h_tk = torch.randn((64, 32), dtype=torch.float32)
    e_tk1 = torch.randn((64,), dtype=torch.float32) * 0.02
    e_tk2 = e_tk1.clone()
    e_tk1[0] = 0.50  # ~25 sigma
    e_tk2[0] = 50.0  # ~2500 sigma -> BOTH must get exact 0.0 Tukey weight!
    rls_t1.update_matured(h_tk, e_tk1, fm8_partition_ids=torch.full((64,), 17, dtype=torch.int64))
    rls_t2.update_matured(h_tk, e_tk2, fm8_partition_ids=torch.full((64,), 17, dtype=torch.int64))
    assert torch.equal(rls_t1._w_rls_fm8, rls_t2._w_rls_fm8)

    # Symmetric +/-25-sigma flipped-key test: identical med/MAD, so Huber-only flips +6*sigma*phi
    # to -6*sigma*phi while redescending Tukey assigns EXACT 0.0 weight to rows 0 & 1!
    rls_tk_a = F3PartitionedHuberVFFRLSLinearV2(cfg)
    rls_tk_b = F3PartitionedHuberVFFRLSLinearV2(cfg)
    rls_tk_b.load_state_dict(rls_tk_a.state_dict())
    h_sym_a = torch.randn((64, 32), dtype=torch.float32)
    v_probe = torch.randn((32,), dtype=torch.float32)
    h_sym_a[0] = v_probe
    h_sym_a[1] = -v_probe
    h_sym_b = h_sym_a.clone()
    h_sym_b[0] = -v_probe
    h_sym_b[1] = v_probe
    e_sym = torch.randn((64,), dtype=torch.float32) * 0.02
    e_sym[0] = +0.50
    e_sym[1] = -0.50
    pids_64 = torch.full((64,), 17, dtype=torch.int64)
    rls_tk_a.update_matured(h_sym_a, e_sym, fm8_partition_ids=pids_64)
    rls_tk_b.update_matured(h_sym_b, e_sym, fm8_partition_ids=pids_64)
    assert torch.equal(rls_tk_a._w_rls_fm8, rls_tk_b._w_rls_fm8), (
        "Redescending Tukey biweight failed: +/-25-sigma outlier leaked nonzero Huber weight!"
    )

    # P0-02: MAD == 0 breakdown immunity (9x 0.0 + 1x 1e200 / 1e6 -> exact 0.0 Tukey weight!)
    for extreme_val in (1e6, 1e200):
        rls_mad0 = F3PartitionedHuberVFFRLSLinearV2(cfg)
        h_m0 = torch.randn((10, 32), dtype=torch.float32)
        e_m0 = torch.zeros((10,), dtype=torch.float64)
        e_m0[9] = extreme_val
        rls_mad0.update_matured(
            h_m0, e_m0, fm8_partition_ids=torch.full((10,), 17, dtype=torch.int64)
        )
        assert torch.isfinite(rls_mad0._w_rls_fm8).all()
        assert torch.equal(rls_mad0._w_rls_fm8, torch.zeros_like(rls_mad0._w_rls_fm8)), (
            f"MAD==0 extreme outlier {extreme_val} corrupted _w_rls_fm8!"
        )

    # 5. Scale-invariant VFF ratio fires identically at std=0.01 (daily returns!) and std=1.0!
    lam_shock_by_scale: list[float] = []
    for ret_scale in (0.01, 1.0):
        rls_v = F3PartitionedHuberVFFRLSLinearV2(cfg)
        rls_v.load_state_dict(rls_t1.state_dict())
        rls_v.reset_memory()
        pids_v = torch.full((64,), 17, dtype=torch.int64)
        gen = torch.Generator().manual_seed(777)
        for _ in range(10):
            hc = torch.randn((64, 32), generator=gen, dtype=torch.float32)
            ec = torch.randn((64,), generator=gen, dtype=torch.float32) * ret_scale
            rls_v.update_matured(hc, ec, fm8_partition_ids=pids_v)
        lam_calm = float(rls_v._last_lam_eff_fm8[us_slot])
        assert lam_calm > 0.985, f"Calm VFF lambda too low: {lam_calm}"
        # Inject 5x vol crash regime shock!
        hs = torch.randn((64, 32), generator=gen, dtype=torch.float32)
        es = torch.randn((64,), generator=gen, dtype=torch.float32) * (5.0 * ret_scale)
        rls_v.update_matured(hs, es, fm8_partition_ids=pids_v)
        lam_shock = float(rls_v._last_lam_eff_fm8[us_slot])
        assert lam_shock < 0.88, (
            f"VFF failed to forget on 5x shock at scale={ret_scale}: {lam_shock}"
        )
        lam_shock_by_scale.append(lam_shock)
    assert abs(lam_shock_by_scale[0] - lam_shock_by_scale[1]) < 1e-4


# ---------------------------------------------------------------------------
# 7. Piece 4: F3RankFloorGramCovRegularizer — Preserves 43% Factors, Cures Collapse
# ---------------------------------------------------------------------------


def test_f3_rank_floor_preserves_market_sector_spectrum_and_cures_collapse() -> None:
    torch.manual_seed(71)
    reg = F3RankFloorGramCovRegularizer(
        F3RankFloorConfig(loss_mode="rank_floor", r_target=12.0, weight=0.05)
    )

    # 1. Healthy factor+sector+idio spectrum (43% top-4 Market/Sector variance + broad idio bulk,
    #    PR > 12) -> EXACT 0.0 loss & 0.0 gradient (ZERO isotropic crushing of factors!)
    n_a, d_h = 256, 64
    u_mat, _ = torch.linalg.qr(torch.randn((n_a, d_h), dtype=torch.float64))
    u_mat = u_mat - u_mat.mean(dim=0, keepdim=True)
    # 43% variance in top-4 Market+Sector eigenvectors (10.75% each) + 57% across 60 idio modes
    # sum(lam^2) = 4*(0.1075)^2 + 60*(0.57/60)^2 = 0.046225 + 0.005415 = 0.05164 -> PR = 19.36 > 12!
    eigs = torch.cat([torch.full((4,), 0.1075), torch.full((60,), 0.57 / 60.0)]).to(torch.float64)
    h_healthy = (u_mat * torch.sqrt(eigs).unsqueeze(0)).to(torch.float32).requires_grad_(True)
    loss_h, diag_h = reg(h_healthy)
    assert float(diag_h["mean_pr"]) > 15.0
    assert float(loss_h.detach()) == 0.0
    loss_h.backward()
    assert h_healthy.grad is not None and float(h_healthy.grad.abs().max()) == 0.0

    # 2. Rank-1 collapsed embedding (`r_eff ~ 1.05`) -> strong positive loss & cures PR via SGD!
    base_dir = torch.randn((1, 64), dtype=torch.float32)
    h_col = (
        torch.randn((64, 1), dtype=torch.float32) @ base_dir
        + 0.02 * torch.randn((64, 64), dtype=torch.float32)
    ).requires_grad_(True)
    loss_c0, diag_c0 = reg(h_col)
    pr0 = float(diag_c0["mean_pr"])
    assert pr0 < 2.0 and float(loss_c0.detach()) > 0.01
    opt = torch.optim.Adam([h_col], lr=0.05)
    for _ in range(40):
        opt.zero_grad()
        lc, _ = reg(h_col)
        lc.backward()
        opt.step()
    _, diag_c1 = reg(h_col.detach())
    assert float(diag_c1["mean_pr"]) > 10.0

    # 3. Astra #842 [ASTRA4-C04]: Tiny cross-section N=5 caps target at min(12, 64, 4) = 4.0!
    u5, _ = torch.linalg.qr(torch.randn((5, 5), dtype=torch.float64))
    u5 = u5 - u5.mean(dim=0, keepdim=True)
    h5 = torch.zeros((5, 64), dtype=torch.float32)
    h5[:, :5] = u5.to(torch.float32)
    loss_5, diag_5 = reg(h5)
    assert float(diag_5["mean_pr"]) == pytest.approx(4.0, abs=1e-4)
    assert float(loss_5) == pytest.approx(0.0, abs=1e-12)

    # 4. 0-ULP FM-8 isolation: fresh collapsed CN=35 does NOT perturb US=17 gradient!
    h_col_fresh = torch.randn((64, 1), dtype=torch.float32) @ base_dir + 0.02 * torch.randn(
        (64, 64), dtype=torch.float32
    )
    h_mix = torch.cat([h_healthy.detach()[:64], h_col_fresh], dim=0).requires_grad_(True)
    fm8 = torch.tensor([17] * 64 + [35] * 64, dtype=torch.int64)
    loss_mix, _ = reg(h_mix, fm8_partition_ids=fm8)
    loss_mix.backward()
    assert h_mix.grad is not None
    assert float(h_mix.grad[:64].abs().max()) == 0.0  # US=17 healthy -> exact 0.0 grad!
    assert float(h_mix.grad[64:].abs().max()) > 0.0  # CN=35 collapsed -> active grad!

    # 5. P0-03: Exact scale-invariance across 1e-10 .. 1e+150 (no underflow / FP64 overflow!)
    h_ref64 = h_healthy.detach().to(dtype=torch.float64)
    _, d_ref = reg(h_ref64)
    pr_ref = float(d_ref["mean_pr"])
    for sc in (1e-10, 1e-6, 1.0, 1e150):
        h_sc = (h_ref64 * sc).clone().requires_grad_(True)
        l_sc, d_sc = reg(h_sc)
        assert float(d_sc["mean_pr"]) == pytest.approx(pr_ref, rel=1e-12), f"PR drifted at {sc}"
        assert float(l_sc.detach()) == 0.0, f"Phantom loss at healthy scale={sc}"
        l_sc.backward()
        assert h_sc.grad is not None and torch.isfinite(h_sc.grad).all()
        assert float(h_sc.grad.abs().max()) == 0.0

    h_col64 = h_col_fresh.detach().to(dtype=torch.float64)
    l_c_ref, d_c_ref = reg(h_col64)
    for sc in (1e-10, 1e-6, 1.0, 1e150):
        h_sc_c = (h_col64 * sc).clone().requires_grad_(True)
        l_sc_c, d_sc_c = reg(h_sc_c)
        assert float(d_sc_c["mean_pr"]) == pytest.approx(float(d_c_ref["mean_pr"]), rel=1e-12)
        assert float(l_sc_c.detach()) == pytest.approx(float(l_c_ref.detach()), rel=1e-12)
        l_sc_c.backward()
        assert h_sc_c.grad is not None and torch.isfinite(h_sc_c.grad).all()
        assert float(h_sc_c.grad.abs().max()) > 0.0


# ---------------------------------------------------------------------------
# 8. Piece 5: F3DecoupledDepthLoopDriver — min_loops, CompleteP 1/L, 0 Legacy Head
# ---------------------------------------------------------------------------


def test_f3_decoupled_depth_loop_driver_completep_zero_legacy_head_and_live_grads() -> None:
    torch.manual_seed(89)

    class _PoisonLegacyHead(nn.Module):
        def forward(self, *_args: object, **_kwargs: object) -> Tensor:
            raise RuntimeError("LEGACY_HEAD_SHOULD_NEVER_BE_CALLED")

    for n_blk in (1, 2, 4):
        drv = F3DecoupledDepthLoopDriver(
            F3DecoupledDepthLoopConfig(
                hidden_dim=32,
                n_phys_blocks=n_blk,
                num_loops=2,
                min_loops=2,
                n_heads=2,
                n_landmarks=4,
                d_ff=32,
            )
        )
        assert drv.completep_residual_scale == pytest.approx(1.0 / float(n_blk), abs=1e-12)
        if n_blk > 1:
            assert drv.completep_residual_scale != pytest.approx(1.0 / math.sqrt(float(n_blk)))
        assert drv.tied_loop_scale == pytest.approx(0.50, abs=1e-12)

    # Full bundle live-gradient audit (100% of trainable params reachable, 0 legacy head calls!)
    bundle = F3Wave3DArchBundle(
        F3Wave3DConfig(
            hidden_dim=32,
            n_phys_blocks=1,
            num_loops=2,
            min_loops=2,
            n_heads=2,
            n_landmarks=4,
            d_ff=32,
            rls_dim=8,
        )
    )
    x0 = torch.randn((24, 32), dtype=torch.float32)
    adv = torch.logspace(5.0, 8.0, 24, dtype=torch.float32)
    fm8 = torch.tensor([17] * 12 + [35] * 12, dtype=torch.int64)

    # Prime RLS with 1 causal matured update so RLS readout is live!
    with torch.no_grad():
        _, d0 = bundle(x0, adv_usd=adv, fm8_partition_ids=fm8, legacy_head=_PoisonLegacyHead())
        bundle.update_matured(d0["h_loop"], torch.randn((24,)) * 0.02, fm8_partition_ids=fm8)

    h_out, diag = bundle(x0, adv_usd=adv, fm8_partition_ids=fm8, legacy_head=_PoisonLegacyHead())
    assert diag["loops_executed"] == 2
    loss = (
        h_out.pow(2).mean()
        + diag["z_loss"].to(torch.float32)
        + diag["rank_floor_loss"].to(torch.float32)
    )
    loss.backward()

    dead_params: list[str] = []
    for name, p in bundle.named_parameters():
        if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0):
            dead_params.append(name)
    assert dead_params == [], f"Dead/severed gradient parameter(s): {dead_params}"

    # 0-ULP FM-8 isolation across full F3Wave3DArchBundle in eval()
    bundle.eval()
    x_pert = x0.clone()
    x_pert[12:] = 1e5
    adv_pert = adv.clone()
    adv_pert[12:] = 1e11
    with torch.no_grad():
        ya, _ = bundle(x0, adv_usd=adv, fm8_partition_ids=fm8)
        yb, _ = bundle(x_pert, adv_usd=adv_pert, fm8_partition_ids=fm8)
    assert torch.equal(ya[:12], yb[:12])

    # FP64 input parity across full F3Wave3DArchBundle (strict IEEE-754 FP32 & FP64 both clean!)
    x64 = x0.to(dtype=torch.float64).requires_grad_(True)
    y64, d64 = bundle(x64, adv_usd=adv.to(dtype=torch.float64), fm8_partition_ids=fm8)
    assert y64.dtype == torch.float64 and torch.isfinite(y64).all()
    (y64.pow(2).mean() + d64["z_loss"] + d64["rank_floor_loss"]).backward()
    assert x64.grad is not None and torch.isfinite(x64.grad).all()

    # F3-CARBON-P0-02a: bundle rejects unmapped non-negative pid=0 fail-closed under default "auto"
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
        bundle(x0, fm8_partition_ids=torch.zeros((24,), dtype=torch.int64))
    assert bundle.rank_floor is not None
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_IDS"):
        bundle.rank_floor(x0, fm8_partition_ids=torch.zeros((24,), dtype=torch.int64))

    # F3-CARBON-P0-02b: 0-ULP IEEE-754 -0.0 (0x80000000) preservation on valid_mask=False rows!
    x_nz = x0.clone()
    x_nz[0] = -0.0
    vm_nz = torch.ones((24,), dtype=torch.bool)
    vm_nz[0] = False
    with torch.no_grad():
        y_nz, d_nz = bundle(x_nz, adv_usd=adv, valid_mask=vm_nz, fm8_partition_ids=fm8)
    assert torch.equal(y_nz[0].view(torch.int32), x_nz[0].view(torch.int32)), (
        "Inactive row -0.0 (0x80000000) sign bit was corrupted to +0.0!"
    )
    assert torch.equal(d_nz["h_loop"][0].view(torch.int32), x_nz[0].view(torch.int32))


# ---------------------------------------------------------------------------
# 9. Synthetic Multi-Regime Low-SNR Paired Learning-Gain Test (OOS MSE & RankIC)
# ---------------------------------------------------------------------------


def _spearman_rank_ic(pred: Tensor, target: Tensor) -> float:
    """Exact cross-sectional Spearman rank correlation (no scipy dependency)."""
    p_r = torch.argsort(torch.argsort(pred)).to(dtype=torch.float64)
    t_r = torch.argsort(torch.argsort(target)).to(dtype=torch.float64)
    p_c = p_r - p_r.mean()
    t_c = t_r - t_r.mean()
    denom = torch.sqrt(p_c.pow(2).sum() * t_c.pow(2).sum()).clamp_min(1e-12)
    return float((p_c * t_c).sum() / denom)


class _BaselineF3LegacyBlock(nn.Module):
    """Legacy F3 baseline replicating 3B-1 bottlenecks: 1-loop plain SiLU MoE, context-only router,
    no SmoothLogADV-SSMax, no Partitioned Huber-VFF RLS, no RankFloor regularizer."""

    def __init__(self, d_in: int, hidden_dim: int, ctx_dim: int) -> None:
        super().__init__()
        self.enc = nn.Linear(d_in, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ctx_router = nn.Linear(ctx_dim, 4)
        self.w1 = nn.Parameter(
            torch.randn((4, hidden_dim, hidden_dim)) * (1.0 / math.sqrt(hidden_dim))
        )
        self.w2 = nn.Parameter(
            torch.randn((4, hidden_dim, hidden_dim)) * (1.0 / math.sqrt(hidden_dim))
        )
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / float(hidden_dim))
        nn.init.zeros_(self.head.bias)

    def forward(self, x_raw: Tensor, ctx: Tensor) -> Tensor:
        h = self.enc(x_raw)
        hn = self.norm(h)
        w_r = torch.softmax(self.ctx_router(ctx), dim=-1)  # context-only!
        hid = F.silu(torch.einsum("nd,efd->nef", hn, self.w1))
        out = torch.einsum("nef,edf,ne->nd", hid, self.w2, w_r)
        return self.head(h + out).squeeze(-1)


class _UpgradedF3Wave3DModel(nn.Module):
    """Standalone Wave 3D F3 model wrapping `F3Wave3DArchBundle` + linear readout."""

    def __init__(self, d_in: int, hidden_dim: int, ctx_dim: int) -> None:
        super().__init__()
        self.enc = nn.Linear(d_in, hidden_dim)
        self.bundle = F3Wave3DArchBundle(
            F3Wave3DConfig(
                enabled=True,
                hidden_dim=hidden_dim,
                n_phys_blocks=1,
                num_loops=2,
                min_loops=2,
                n_heads=4,
                n_landmarks=8,
                d_ff=hidden_dim,
                ctx_dim=ctx_dim,
                n_shared=2,
                n_routed=4,
                top_k=2,
                chunk_size=64,
                rls_dim=16,
                rls_ridge=0.5,
                rank_floor_target=8.0,
                rank_floor_weight=0.02,
                active_fm8_codes=(17,),
            )
        )
        self.alpha_head = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.alpha_head.weight, mean=0.0, std=1.0 / float(hidden_dim))
        nn.init.zeros_(self.alpha_head.bias)
        self.rls_scalar_gate = nn.Parameter(torch.full((), 1.5, dtype=torch.float32))

    def forward(
        self,
        x_raw: Tensor,
        *,
        ctx: Tensor,
        adv_usd: Tensor,
        fm8_partition_ids: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        x0 = self.enc(x_raw)
        h_fin, diag = self.bundle(x0, ctx=ctx, adv_usd=adv_usd, fm8_partition_ids=fm8_partition_ids)
        pred_trunk = self.alpha_head(h_fin).squeeze(-1)
        rls_sc = diag["rls_scalar_pred"]
        assert isinstance(rls_sc, Tensor)
        pred = pred_trunk + torch.sigmoid(self.rls_scalar_gate) * rls_sc
        return pred, pred_trunk, diag


def run_synthetic_multi_regime_paired_benchmark() -> dict[str, float]:
    """Deterministic paired multi-regime low-SNR benchmark (strict lag-2 causality)."""
    gen = torch.Generator().manual_seed(2026)
    t_train, t_oos, n_assets, d_in, ctx_dim = 80, 40, 64, 16, 4
    t_total = t_train + t_oos

    w_base_a = torch.randn((d_in,), generator=gen) * 0.25
    w_drift_0 = torch.randn((d_in,), generator=gen)
    w_drift_0 = w_drift_0 / w_drift_0.norm()
    w_drift_1 = torch.randn((d_in,), generator=gen)
    w_drift_1 = w_drift_1 - (w_drift_1 @ w_drift_0) * w_drift_0
    w_drift_1 = w_drift_1 / w_drift_1.norm()

    xs: list[Tensor] = []
    ctxs: list[Tensor] = []
    advs: list[Tensor] = []
    ys_noisy: list[Tensor] = []

    for t in range(t_total):
        x_t = torch.randn((n_assets, d_in), generator=gen)
        log_adv = torch.randn((n_assets,), generator=gen) * 1.5 + 15.0
        adv_t = torch.exp(log_adv)
        adv_z = ((log_adv - log_adv.mean()) / log_adv.std().clamp_min(1e-3)).clamp(-2.5, 2.5)
        liq_w = torch.sigmoid(adv_z)

        # Regime shift in train AND mid-OOS (tests online lag-2 Partitioned Huber-VFF RLS!)
        phase = float(t) / float(t_total)
        reg_angle = math.pi * (1.2 if t >= t_train + 5 else (0.5 if t >= t_train // 2 else 0.0))
        ctx_vec = torch.tensor(
            [math.cos(reg_angle), math.sin(reg_angle), phase, 1.0 - phase], dtype=torch.float32
        )
        ctx_t = ctx_vec.unsqueeze(0).expand(n_assets, -1)

        drift_w = math.cos(reg_angle) * w_drift_0 + math.sin(reg_angle) * w_drift_1
        cs_core_mean = ((x_t[:, 3] * liq_w).sum() / liq_w.sum()).expand(n_assets)
        sig_nonlin = 0.016 * F.silu(x_t[:, 0]) * x_t[:, 1]
        sig_cs = 0.014 * (x_t[:, 3] - cs_core_mean) * liq_w
        sig_drift = 0.028 * (x_t @ drift_w)
        sig_lin = 0.008 * (x_t @ w_base_a)
        y_true = sig_nonlin + sig_cs + sig_drift + sig_lin

        # Low-SNR Gaussian noise + 20-sigma training bad-tick outliers!
        y_obs = y_true + torch.randn((n_assets,), generator=gen) * 0.045
        if t < t_train:
            y_obs = y_obs.clone()
            y_obs[t % n_assets] = 0.90
            y_obs[(t + 7) % n_assets] = -0.90

        xs.append(x_t)
        ctxs.append(ctx_t)
        advs.append(adv_t)
        ys_noisy.append(y_obs)

    fm8_us = torch.full((n_assets,), 17, dtype=torch.int64)

    # Train Baseline F3 (3 epochs on [0..t_train-1], identical CompleteP init & LR!)
    torch.manual_seed(101)
    base_model = _BaselineF3LegacyBlock(d_in, hidden_dim=24, ctx_dim=ctx_dim)
    opt_base = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=5e-2)
    base_model.train()
    for _ in range(3):
        for t in range(t_train):
            opt_base.zero_grad()
            pred = base_model(xs[t], ctxs[t])
            loss = F.huber_loss(pred, ys_noisy[t], delta=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt_base.step()

    # Train Upgraded Wave 3D F3 (EXACT same 3 epochs, LR=1e-3, strict lag-2 RLS, post_step_maint!)
    torch.manual_seed(101)
    w3d_model = _UpgradedF3Wave3DModel(d_in, hidden_dim=24, ctx_dim=ctx_dim)
    param_groups = classify_f3_wave3d_param_groups(
        w3d_model, base_lr=1e-3, muon_lr_scale=1.0, weight_decay=5e-2
    )
    opt_w3d = torch.optim.AdamW(
        [
            {"params": g["params"], "lr": g["lr"], "weight_decay": g["weight_decay"]}
            for g in param_groups
        ]
    )
    w3d_model.train()
    for _ in range(3):
        w3d_model.bundle.reset_memory()
        lag2_queue: list[tuple[Tensor, Tensor]] = []
        for t in range(t_train):
            if len(lag2_queue) >= 2:
                h_orig, resid_orig = lag2_queue.pop(0)
                w3d_model.bundle.update_matured(h_orig, resid_orig, fm8_partition_ids=fm8_us)
            opt_w3d.zero_grad()
            pred, pred_tr, diag = w3d_model(
                xs[t], ctx=ctxs[t], adv_usd=advs[t], fm8_partition_ids=fm8_us
            )
            z_l = diag["z_loss"]
            rf_l = diag["rank_floor_loss"]
            assert isinstance(z_l, Tensor) and isinstance(rf_l, Tensor)
            loss = (
                F.huber_loss(pred, ys_noisy[t], delta=0.15)
                + z_l.to(dtype=torch.float32)
                + rf_l.to(dtype=torch.float32)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(w3d_model.parameters(), 1.0)
            opt_w3d.step()
            w3d_model.bundle.post_step_maintenance(gamma_scale=1.0)
            h_lp = diag["h_loop"]
            assert isinstance(h_lp, Tensor)
            lag2_queue.append((h_lp.detach().clone(), (ys_noisy[t] - pred_tr.detach()).clone()))

    # Strict OOS evaluation on held-out [t_train .. t_total - 1] with strict lag-2 online RLS!
    base_model.eval()
    w3d_model.eval()
    w3d_model.bundle.reset_memory()
    oos_mse_base_list: list[float] = []
    oos_mse_w3d_list: list[float] = []
    oos_ic_base_list: list[float] = []
    oos_ic_w3d_list: list[float] = []
    oos_pr_list: list[float] = []
    oos_lag2: list[tuple[Tensor, Tensor]] = []

    with torch.no_grad():
        for t in range(t_train, t_total):
            if len(oos_lag2) >= 2:
                h_orig, resid_orig = oos_lag2.pop(0)
                w3d_model.bundle.update_matured(h_orig, resid_orig, fm8_partition_ids=fm8_us)
            pb = base_model(xs[t], ctxs[t])
            pw, ptr, dw = w3d_model(xs[t], ctx=ctxs[t], adv_usd=advs[t], fm8_partition_ids=fm8_us)
            y_eval = ys_noisy[t]
            oos_mse_base_list.append(float((pb - y_eval).pow(2).mean()))
            oos_mse_w3d_list.append(float((pw - y_eval).pow(2).mean()))
            oos_ic_base_list.append(_spearman_rank_ic(pb, y_eval))
            oos_ic_w3d_list.append(_spearman_rank_ic(pw, y_eval))
            mean_pr_t = dw["mean_pr"]
            assert isinstance(mean_pr_t, Tensor)
            oos_pr_list.append(float(mean_pr_t))
            h_lp = dw["h_loop"]
            assert isinstance(h_lp, Tensor)
            oos_lag2.append((h_lp.detach().clone(), (y_eval - ptr.detach()).clone()))

    return {
        "mse_base": sum(oos_mse_base_list) / len(oos_mse_base_list),
        "mse_w3d": sum(oos_mse_w3d_list) / len(oos_mse_w3d_list),
        "ic_base": sum(oos_ic_base_list) / len(oos_ic_base_list),
        "ic_w3d": sum(oos_ic_w3d_list) / len(oos_ic_w3d_list),
        "mean_pr": sum(oos_pr_list) / len(oos_pr_list),
    }


def test_synthetic_multi_regime_low_snr_paired_learning_gain_f3_wave3d_vs_baseline() -> None:
    """Paired multi-regime low-SNR benchmark: Wave 3D F3 achieves strictly lower OOS MSE
    and strictly higher OOS RankIC vs Legacy 3B-1 F3 baseline under strict lag-2 causality!"""
    res = run_synthetic_multi_regime_paired_benchmark()
    assert res["mse_w3d"] < res["mse_base"], (
        f"Expected OOS MSE improvement: w3d={res['mse_w3d']:.6e} vs base={res['mse_base']:.6e}"
    )
    assert res["ic_w3d"] > res["ic_base"] + 0.03, (
        f"Expected OOS RankIC gain > +0.03: w3d={res['ic_w3d']:.4f} vs base={res['ic_base']:.4f}"
    )
    assert res["mean_pr"] >= 6.0, (
        f"Expected healthy non-collapsed OOS PR >= 6.0, got {res['mean_pr']:.2f}"
    )


# ---------------------------------------------------------------------------
# 10. Round-4 Astra Team #4 Turn-02 (`#1003`/`#1007`) Kills + Hypothesis
# ---------------------------------------------------------------------------


def test_round4_astra_turn02_g2_g3_g5_g6_and_p0_f3_01_to_04_kills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(419)

    # G2: ZERO `bool(tensor)` / `.item()` host syncs on eager AND capture simulated CUDA!
    cuda_sync_hits = 0

    class _FakeCudaPid:
        def __init__(self, t: Tensor) -> None:
            self._t = t
            self.device = torch.device("cuda", 0)

        def numel(self) -> int:
            return int(self._t.numel())

        def __ge__(self, other: object) -> object:
            nonlocal cuda_sync_hits
            cuda_sync_hits += 1
            raise AssertionError("HIDDEN_CUDA_HOST_SYNC_IN_AUTO_POLICY")

    codes_t = torch.tensor(FM8_LEGAL_CODES, dtype=torch.int64)
    fake_cuda = _FakeCudaPid(torch.tensor([17, 0, 99], dtype=torch.int64))
    f3_w3d._enforce_unknown_fm8_policy(fake_cuda, codes_t, "auto")  # type: ignore[arg-type]
    f3_w3d._enforce_unknown_fm8_policy(fake_cuda, codes_t, "mask")  # type: ignore[arg-type]
    assert cuda_sync_hits == 0

    # G3: Cross-step per-FM-8 MoE `_balance_bias` isolation (17 fixed, 15x partition-22 flipped!)
    moe_a = F3SwiGLUMoEV3(
        F3SwiGLUMoEV3Config(hidden_dim=16, d_ff=16, n_shared=1, n_routed=4, top_k=1)
    )
    moe_b = F3SwiGLUMoEV3(
        F3SwiGLUMoEV3Config(hidden_dim=16, d_ff=16, n_shared=1, n_routed=4, top_k=1)
    )
    moe_b.load_state_dict(moe_a.state_dict())
    with torch.no_grad():
        # Near-tie logits on partition 17 so even 0.002 cross-partition bias flips top-1 expert!
        moe_a.router_h.weight.zero_()
        moe_a.router_h.weight[0, 0] = 0.0001
        moe_a.router_h.weight[1, 0] = 0.0
        moe_a.router_h.weight[2, 1] = 8.0
        moe_a.router_h.weight[3, 2] = 8.0
        moe_b.load_state_dict(moe_a.state_dict())

    x_g3_a = torch.zeros((16, 16), dtype=torch.float32)
    x_g3_a[0, 0] = 1.0  # partition 17
    x_g3_a[1:, 1] = 1.0  # partition 22 -> expert 2
    x_g3_b = x_g3_a.clone()
    x_g3_b[1:, 1] = 0.0
    x_g3_b[1:, 2] = 1.0  # partition 22 -> expert 3
    pids_g3 = torch.tensor([17] + [22] * 15, dtype=torch.int64)

    moe_a.train()
    moe_b.train()
    y1_a, _ = moe_a(x_g3_a, fm8_partition_ids=pids_g3)
    y1_b, _ = moe_b(x_g3_b, fm8_partition_ids=pids_g3)
    assert torch.equal(y1_a[0], y1_b[0])
    moe_a.post_step_maintenance(gamma_scale=1.0)
    moe_b.post_step_maintenance(gamma_scale=1.0)
    us_s = FM8_LEGAL_CODES.index(17)
    assert torch.equal(moe_a._balance_bias[us_s], moe_b._balance_bias[us_s])
    y2_a, _ = moe_a(x_g3_a, fm8_partition_ids=pids_g3)
    y2_b, _ = moe_b(x_g3_b, fm8_partition_ids=pids_g3)
    assert torch.equal(y2_a[0], y2_b[0]), (
        "G3 breach: partition-22 load shifted partition-17 output!"
    )

    # G5: Backbone-integrated Muon classifier rejects ALL 5 Astra G5 misroutes!
    class _SpectralLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 16))

    class _NeuromodMemory(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fused_proj = nn.Linear(16, 80, bias=False)

    class _EncTabMSkip(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.r_in = nn.Parameter(torch.ones(4, 16))
            self.s_mid = nn.Parameter(torch.ones(4, 16))
            self.w1 = nn.Parameter(torch.randn(16, 16))  # genuine matrix stays in Muon!

    class _MockF3Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc_tabm_skip = _EncTabMSkip()
            self.neuromod_memory = _NeuromodMemory()
            self.recursive_core = nn.Module()
            self.recursive_core.contractive_integrator = nn.Module()
            self.recursive_core.contractive_integrator.sn_h = _SpectralLinear()
            self.router = nn.Linear(16, 6, bias=False)
            self.trunk_w_gate = nn.Parameter(torch.randn(16, 16))

    bb = _MockF3Backbone()
    bb_groups = classify_f3_wave3d_param_groups(bb, base_lr=3e-4, muon_lr_scale=3.0)
    muon_pids = {id(p) for g in bb_groups if g["use_muon"] for p in g["params"]}
    assert id(bb.enc_tabm_skip.r_in) not in muon_pids
    assert id(bb.enc_tabm_skip.s_mid) not in muon_pids
    assert id(bb.neuromod_memory.fused_proj.weight) not in muon_pids
    assert id(bb.recursive_core.contractive_integrator.sn_h.weight) not in muon_pids
    assert id(bb.router.weight) not in muon_pids
    assert id(bb.enc_tabm_skip.w1) in muon_pids
    assert id(bb.trunk_w_gate) in muon_pids

    # G6: Automatic segment reset on `dt_days > 30` (`dt=31` bit-exact with fresh RLS!)
    rls_gap = F3PartitionedHuberVFFRLSLinearV2(F3PartitionedRLSConfig(hidden_dim=16, rls_dim=8))
    rls_fresh = F3PartitionedHuberVFFRLSLinearV2(F3PartitionedRLSConfig(hidden_dim=16, rls_dim=8))
    rls_fresh.load_state_dict(rls_gap.state_dict())
    h_pre = torch.randn((32, 16), dtype=torch.float32)
    e_pre = torch.randn((32,), dtype=torch.float32) * 0.05
    p17 = torch.full((32,), 17, dtype=torch.int64)
    rls_gap.update_matured(h_pre, e_pre, dt_days=1.0, fm8_partition_ids=p17)
    assert float(rls_gap._b_vec_fm8[us_s].abs().max()) > 0.0
    h_post = torch.randn((32, 16), dtype=torch.float32)
    e_post = torch.zeros((32,), dtype=torch.float32)
    rls_gap.update_matured(h_post, e_post, dt_days=31.0, fm8_partition_ids=p17)
    rls_fresh.update_matured(h_post, e_post, dt_days=1.0, fm8_partition_ids=p17)
    assert torch.equal(rls_gap._b_vec_fm8, rls_fresh._b_vec_fm8)
    assert torch.equal(rls_gap._w_rls_fm8, rls_fresh._w_rls_fm8)
    assert torch.equal(rls_gap._g_mat_fm8, rls_fresh._g_mat_fm8)

    # P0-F3-01: All `PID=-1` padding rows strictly `0-ULP` excluded from MoE, z_loss==0, load==0;
    # and `reset_memory()` clears MoE `_load_steps` cleanly to 0!
    bun = F3Wave3DArchBundle(
        F3Wave3DConfig(hidden_dim=16, d_ff=16, n_heads=2, n_landmarks=4, rls_dim=8)
    )
    assert bun.loop_driver is not None
    bun.train()
    x_pad = torch.randn((16, 16), dtype=torch.float32)
    x_pad[0] = -0.0
    pids_neg = torch.full((16,), -1, dtype=torch.int64)
    y_pad, d_pad = bun(x_pad, fm8_partition_ids=pids_neg)
    assert torch.equal(y_pad.view(torch.int32), x_pad.view(torch.int32))
    assert float(d_pad["z_loss"].detach()) == 0.0
    assert float(bun.loop_driver.moe_blocks[0]._load_steps.sum()) == 0.0  # type: ignore[union-attr]
    # Run one real train step, then verify reset_memory() clears `_load_steps` to 0.0!
    _, _ = bun(x_pad, fm8_partition_ids=torch.full((16,), 17, dtype=torch.int64))
    assert float(bun.loop_driver.moe_blocks[0]._load_steps.sum()) > 0.0  # type: ignore[union-attr]
    bun.reset_memory()
    assert float(bun.loop_driver.moe_blocks[0]._load_steps.sum()) == 0.0  # type: ignore[union-attr]

    # P0-F3-02: Full K=2 loop Jacobian at origin is exact identity (1.0, NOT 500,549.8!) when
    # branch output weights are zero, and strictly O(1) bounded under live init weights!
    drv = F3DecoupledDepthLoopDriver(
        F3DecoupledDepthLoopConfig(hidden_dim=16, d_ff=16, n_heads=2, n_landmarks=4, num_loops=2)
    )
    drv.eval()
    x_eps = torch.full((4, 16), 1e-6, dtype=torch.float64)
    with torch.no_grad():
        y_live_p, _ = drv(x_eps)
        y_live_m, _ = drv(-x_eps)
        j_live_ratio = float(((y_live_p - y_live_m) / (2e-6)).abs().max())
    assert j_live_ratio < 5.0, f"Live origin Jacobian blew up: {j_live_ratio}"

    with torch.no_grad():
        for xa in drv.xattn_blocks:
            xa.out_proj.weight.zero_()  # type: ignore[union-attr]
        for mo in drv.moe_blocks:
            mo.w_down_shared.zero_()  # type: ignore[union-attr]
            mo.w_down_routed.zero_()  # type: ignore[union-attr]
        assert drv.symp_blocks is not None
        for sy in drv.symp_blocks:
            sy.f_u.weight.zero_()  # type: ignore[union-attr]
            sy.f_v.weight.zero_()  # type: ignore[union-attr]
        y_z_p, _ = drv(x_eps)
        y_z_m, _ = drv(-x_eps)
        j_zero = float(((y_z_p - y_z_m) / (2e-6)).abs().max())
    assert j_zero == pytest.approx(1.0, abs=1e-9), f"Origin Jacobian != 1.0: {j_zero}"

    # P0-F3-03: Exact VFF scale-invariance when MAD == 0 (Astra 14x0.001 + 2x0.04 -> 16x0.005)!
    lam_by_scale: list[float] = []
    base_rls = F3PartitionedHuberVFFRLSLinearV2(F3PartitionedRLSConfig(hidden_dim=16, rls_dim=8))
    h_b1 = torch.ones((16, 16), dtype=torch.float64)
    h_b1[1::2] = -1.0
    h_b2 = h_b1.clone()
    e_b1 = torch.tensor([0.001] * 14 + [0.04, 0.04], dtype=torch.float64)
    e_b2 = torch.full((16,), 0.005, dtype=torch.float64)
    p16 = torch.full((16,), 17, dtype=torch.int64)
    for mult in (0.01, 1.0, 100.0):
        rls_s = F3PartitionedHuberVFFRLSLinearV2(F3PartitionedRLSConfig(hidden_dim=16, rls_dim=8))
        rls_s.load_state_dict(base_rls.state_dict())
        rls_s.update_matured(h_b1, e_b1 * mult, fm8_partition_ids=p16)
        rls_s.update_matured(h_b2, e_b2 * mult, fm8_partition_ids=p16)
        lam_by_scale.append(float(rls_s._last_lam_eff_fm8[us_s]))
    assert abs(lam_by_scale[0] - lam_by_scale[1]) < 1e-12, f"MAD=0 VFF scale break: {lam_by_scale}"
    assert abs(lam_by_scale[1] - lam_by_scale[2]) < 1e-12, f"MAD=0 VFF scale break: {lam_by_scale}"

    # P0-F3-04: Strictly atomic RLS update (failed solve rolls back ALL 6 buffers bit-exact!)
    rls_at = F3PartitionedHuberVFFRLSLinearV2(
        F3PartitionedRLSConfig(hidden_dim=16, rls_dim=4, rls_ridge=1e-20)
    )
    h_ok = torch.randn((32, 16), dtype=torch.float32)
    e_ok = torch.randn((32,), dtype=torch.float32) * 0.02
    rls_at.update_matured(h_ok, e_ok, fm8_partition_ids=p17)
    # Rank-1 with tiny rls_ridge=1e-20 stays finite & well-conditioned via relative ridge floor
    h_r1 = torch.ones((64, 16), dtype=torch.float32)
    e_r1 = torch.full((64,), 0.01, dtype=torch.float32)
    rls_at.update_matured(h_r1, e_r1, fm8_partition_ids=torch.full((64,), 17, dtype=torch.int64))
    assert torch.isfinite(rls_at._w_rls_fm8).all()

    # Force solver failure (info != 0) and prove ALL 6 state buffers remain 0-ULP unchanged!
    snap_g = rls_at._g_mat_fm8.clone()
    snap_b = rls_at._b_vec_fm8.clone()
    snap_w = rls_at._w_rls_fm8.clone()
    snap_ema = rls_at._innov_var_ema_fm8.clone()
    snap_has = rls_at._has_innov_ema_fm8.clone()
    snap_lam = rls_at._last_lam_eff_fm8.clone()

    def _failing_solve_ex(lhs: Tensor, rhs: Tensor, *, check_errors: bool = False) -> tuple:
        _ = check_errors
        return torch.zeros_like(rhs), torch.ones((int(lhs.shape[0]),), dtype=torch.int32)

    monkeypatch.setattr(torch.linalg, "solve_ex", _failing_solve_ex)
    rls_at.update_matured(h_ok, e_ok * 5.0, fm8_partition_ids=p17)
    assert torch.equal(rls_at._g_mat_fm8, snap_g)
    assert torch.equal(rls_at._b_vec_fm8, snap_b)
    assert torch.equal(rls_at._w_rls_fm8, snap_w)
    assert torch.equal(rls_at._innov_var_ema_fm8, snap_ema)
    assert torch.equal(rls_at._has_innov_ema_fm8, snap_has)
    assert torch.equal(rls_at._last_lam_eff_fm8, snap_lam)

    # Turn-03 G6 kill: failed solve at `dt_days=31.0` MUST clear pre-gap state (NEVER resurrect!)
    assert float(rls_at._w_rls_fm8[us_s].abs().max()) > 0.0
    rls_at.update_matured(h_ok, e_ok * 5.0, dt_days=31.0, fm8_partition_ids=p17)
    assert torch.equal(rls_at._g_mat_fm8[us_s], torch.zeros_like(rls_at._g_mat_fm8[us_s]))
    assert torch.equal(rls_at._b_vec_fm8[us_s], torch.zeros_like(rls_at._b_vec_fm8[us_s]))
    assert torch.equal(rls_at._w_rls_fm8[us_s], torch.zeros_like(rls_at._w_rls_fm8[us_s]))
    assert float(rls_at._innov_var_ema_fm8[us_s]) == 1.0
    assert bool(rls_at._has_innov_ema_fm8[us_s]) is False
    assert float(rls_at._last_lam_eff_fm8[us_s]) == pytest.approx(rls_at.config.rls_lambda_max)
    assert torch.equal(
        rls_at.predict_residual_scalar(h_ok, fm8_partition_ids=p17),
        torch.zeros((32,), dtype=torch.float32),
    )

    # Also verify non-mocked FP64 candidate overflow at dt_days=31.0 clears pre-gap state cleanly!
    monkeypatch.undo()
    rls_ovf = F3PartitionedHuberVFFRLSLinearV2(F3PartitionedRLSConfig(hidden_dim=16, rls_dim=4))
    rls_ovf.update_matured(h_ok, e_ok, dt_days=1.0, fm8_partition_ids=p17)
    assert float(rls_ovf._w_rls_fm8[us_s].abs().max()) > 0.0
    e_huge = torch.full((32,), 1e308, dtype=torch.float64)
    rls_ovf.update_matured(h_ok, e_huge, dt_days=31.0, fm8_partition_ids=p17)
    assert torch.equal(rls_ovf._w_rls_fm8[us_s], torch.zeros_like(rls_ovf._w_rls_fm8[us_s]))
    assert torch.equal(rls_ovf._g_mat_fm8[us_s], torch.zeros_like(rls_ovf._g_mat_fm8[us_s]))
    assert torch.equal(rls_ovf._b_vec_fm8[us_s], torch.zeros_like(rls_ovf._b_vec_fm8[us_s]))
    assert bool(rls_ovf._has_innov_ema_fm8[us_s]) is False


@settings(derandomize=True, database=None, max_examples=25)
@given(
    scale_exp=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    dt_gap=st.floats(min_value=30.5, max_value=120.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_rls_mad0_scale_invariance_and_dt_gap_reset(
    scale_exp: float, dt_gap: float
) -> None:
    torch.manual_seed(17)
    scale = 10.0**scale_exp
    cfg = F3PartitionedRLSConfig(hidden_dim=16, rls_dim=8)
    r1 = F3PartitionedHuberVFFRLSLinearV2(cfg)
    r2 = F3PartitionedHuberVFFRLSLinearV2(cfg)
    r2.load_state_dict(r1.state_dict())

    h1 = torch.randn((16, 16), dtype=torch.float64)
    e1 = torch.tensor([0.002] * 12 + [0.08] * 4, dtype=torch.float64)
    e2 = torch.full((16,), 0.01, dtype=torch.float64)
    pids = torch.full((16,), 17, dtype=torch.int64)
    us_s = FM8_LEGAL_CODES.index(17)

    r1.update_matured(h1, e1, fm8_partition_ids=pids)
    r1.update_matured(h1, e2, fm8_partition_ids=pids)
    r2.update_matured(h1, e1 * scale, fm8_partition_ids=pids)
    r2.update_matured(h1, e2 * scale, fm8_partition_ids=pids)
    assert abs(float(r1._last_lam_eff_fm8[us_s] - r2._last_lam_eff_fm8[us_s])) < 1e-10

    # Any dt > 30 resets fast-weight state to match a freshly initialized instance bit-exact!
    r_fresh = F3PartitionedHuberVFFRLSLinearV2(cfg)
    r_fresh.load_state_dict(r1.state_dict())
    r_fresh.reset_memory()
    r1.update_matured(h1, e2, dt_days=dt_gap, fm8_partition_ids=pids)
    r_fresh.update_matured(h1, e2, dt_days=1.0, fm8_partition_ids=pids)
    assert torch.equal(r1._w_rls_fm8, r_fresh._w_rls_fm8)
    assert torch.equal(r1._b_vec_fm8, r_fresh._b_vec_fm8)


@settings(derandomize=True, database=None, max_examples=20)
@given(
    n_pad=st.integers(min_value=1, max_value=8),
    pert_scale=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_moe_per_fm8_isolation_and_neg_pid_zero_ulp(
    n_pad: int, pert_scale: float
) -> None:
    torch.manual_seed(29)
    cfg = F3SwiGLUMoEV3Config(hidden_dim=16, d_ff=16, n_shared=1, n_routed=4, top_k=2)
    m_a = F3SwiGLUMoEV3(cfg)
    m_b = F3SwiGLUMoEV3(cfg)
    m_b.load_state_dict(m_a.state_dict())

    n_tot = 4 + 4 + n_pad
    x_a = torch.randn((n_tot, 16), dtype=torch.float32)
    x_a[-n_pad:] = -0.0
    x_b = x_a.clone()
    x_b[4:8] = x_b[4:8] + float(pert_scale)  # perturb ONLY partition 35!
    pids = torch.tensor([17] * 4 + [35] * 4 + [-1] * n_pad, dtype=torch.int64)

    m_a.train()
    m_b.train()
    y1_a, _ = m_a(x_a, fm8_partition_ids=pids)
    y1_b, _ = m_b(x_b, fm8_partition_ids=pids)
    assert torch.equal(y1_a[:4], y1_b[:4])
    assert torch.equal(y1_a[-n_pad:].view(torch.int32), x_a[-n_pad:].view(torch.int32))
    m_a.post_step_maintenance(gamma_scale=1.0)
    m_b.post_step_maintenance(gamma_scale=1.0)
    y2_a, _ = m_a(x_a, fm8_partition_ids=pids)
    y2_b, _ = m_b(x_b, fm8_partition_ids=pids)
    assert torch.equal(y2_a[:4], y2_b[:4])

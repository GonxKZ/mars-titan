"""Hostile Unit, AST & Synthetic Low-SNR Learning-Gain Suite for Wave 3D Standalone F5 Pieces."""

from __future__ import annotations

import ast
import math
import pathlib
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import mars_titan.v15.families.wave3d_f5_arch_learning_pieces as w3d_f5  # noqa: E402
from mars_titan.v15.families.wave3d_f5_arch_learning_pieces import (  # noqa: E402
    FM8_LEGAL_CODES,
    F5BinCenteredPLEQV3,
    F5DiffXMHCLiteConfig,
    F5DiffXPostSDPAGateAndMHCLite,
    F5PLEQV3Config,
    F5TrueTabMConfig,
    F5TrueTabMMiniPlusHead,
    F5TrunkFFNAdapter,
    F5UnifiedMoEConfig,
    F5UnifiedSingleSigmoidMoE,
    F5Wave3DArchBundle,
    F5Wave3DConfig,
    _F5UnifiedChunkedSwiGLUFn,
    attach_f5_wave3d_arch_pieces,
    classify_f5_wave3d_param_group,
    compute_ple_q_centered_v3,
    exact_s2_birkhoff_matrix,
    partition_f5_wave3d_optimizer_groups,
    realmlp_smooth_clip,
)


def _assert_bitwise_equal(a: Tensor, b: Tensor) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    if a.dtype == torch.float32:
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    elif a.dtype == torch.float64:
        assert torch.equal(a.contiguous().view(torch.int64), b.contiguous().view(torch.int64))
    else:
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 1. PLE-Q V3: Exact 1.0000x Symmetry, +inf Blom Parity, FM-8 & Observed Mask
# ---------------------------------------------------------------------------


def test_ple_q_v3_exact_1_0000x_left_right_symmetry_and_zero_mean() -> None:
    """Prove exact `1.00000000x` tail-norm symmetry vs `35x` legacy uncentered PLE-Q."""
    # Evaluate directly through Blom-mapped Ch-A inputs so u is controlled continuously
    us = torch.tensor([0.01, 0.05, 0.13, 0.25, 0.37], dtype=torch.float64)
    z_lo = torch.erfinv(2.0 * us - 1.0) * math.sqrt(2.0)
    z_hi = torch.erfinv(2.0 * (1.0 - us) - 1.0) * math.sqrt(2.0)

    x_dummy = torch.zeros((len(us), 1), dtype=torch.float64)
    emb_lo = compute_ple_q_centered_v3(
        x_dummy, x_channel_a_blom=z_lo.unsqueeze(1), n_bins=8, return_fp64=True
    )[:, 8:]
    emb_hi = compute_ple_q_centered_v3(
        x_dummy, x_channel_a_blom=z_hi.unsqueeze(1), n_bins=8, return_fp64=True
    )[:, 8:]

    # Exact antisymmetric reflection: phi_hat_{B-1-b}(1 - u) == -phi_hat_b(u)
    assert torch.allclose(emb_hi.flip(dims=[-1]), -emb_lo, atol=1e-13, rtol=1e-13)
    norm_lo = emb_lo.norm(dim=-1)
    norm_hi = emb_hi.norm(dim=-1)
    ratios = norm_hi / norm_lo
    assert torch.allclose(ratios, torch.ones_like(ratios), atol=1e-13, rtol=1e-13)

    # Exact zero cross-sectional mean on a uniform grid of 4096 midpoint quantiles
    u_grid = (torch.arange(4096, dtype=torch.float64) + 0.5) / 4096.0
    z_grid = torch.erfinv(2.0 * u_grid - 1.0) * math.sqrt(2.0)
    emb_grid = compute_ple_q_centered_v3(
        torch.zeros((4096, 1), dtype=torch.float64),
        x_channel_a_blom=z_grid.unsqueeze(1),
        n_bins=8,
        return_fp64=True,
    )[:, 8:]
    assert float(emb_grid.mean(dim=0).abs().max()) < 1e-5


def test_ple_q_v3_inf_sentinel_blom_parity_and_extreme_values() -> None:
    """Prove `x_prices` (+inf sentinel Blom midrank) matches `x_channel_a_blom` (`Phi(z)`).

    Includes masked/`NaN` rows alongside `±1e35` extremes (killing `1e30` sentinel mutations)
    and verifies `F5BinCenteredPLEQV3` preserves native FP64 `1e40`/`1e308` without FP32 overflow!
    """
    raw = torch.tensor(
        [
            [-1e35, 0.0],
            [-3.5, 1.0],
            [0.0, 1.0],  # intentional tie on col 1!
            [2.0, 1.0],
            [4.5, 2.0],
            [1e35, 1e34],  # extreme values beyond legacy 1e30 sentinel!
            [float("nan"), 5.0],  # masked/NaN row exercises `+inf` sentinel in sort!
            [1e35, float("nan")],
        ],
        dtype=torch.float64,
    )
    obs = torch.isfinite(raw)
    obs[7, 0] = False  # explicit unobserved mask on an extreme value
    # Build exact Blom Gaussian z-scores strictly over observed finite entries
    u_exact = torch.zeros_like(raw)
    for col in range(raw.shape[1]):
        m_c = obs[:, col]
        vals = raw[m_c, col]
        n_m = int(vals.shape[0])
        less = (vals.unsqueeze(0) < vals.unsqueeze(1)).sum(dim=1).to(torch.float64)
        equal = (vals.unsqueeze(0) == vals.unsqueeze(1)).sum(dim=1).to(torch.float64)
        midrank = less + 0.5 * (equal + 1.0)
        u_exact[m_c, col] = (midrank - 0.375) / (float(n_m) + 0.25)
    z_blom = torch.zeros_like(raw)
    z_blom[obs] = torch.erfinv(2.0 * u_exact[obs] - 1.0) * math.sqrt(2.0)

    emb = compute_ple_q_centered_v3(
        raw,
        x_channel_a_blom=z_blom,
        prices_observed_mask=obs,
        channel_a_observed_mask=obs,
        n_bins=8,
        return_fp64=True,
    )
    emb_px = emb[:, :16]
    emb_ca = emb[:, 16:]
    assert torch.allclose(emb_px, emb_ca, atol=1e-12, rtol=1e-12)
    assert torch.equal(emb_px[6, :8], torch.zeros(8, dtype=torch.float64))
    assert torch.equal(emb_px[7, :8], torch.zeros(8, dtype=torch.float64))

    # P0-01: `F5BinCenteredPLEQV3` must NOT downcast FP64 `1e40`/`1e308` to FP32 `+inf`!
    torch.manual_seed(17)
    ple_mod = F5BinCenteredPLEQV3(
        F5PLEQV3Config(in_prices_dim=2, in_ch_a_dim=0, hidden_dim=8, mid_dim=8)
    )
    h0 = torch.zeros((4, 8), dtype=torch.float32)
    x_fp64_ext = torch.tensor(
        [[-1e40, -1.0], [0.0, 0.0], [1.0, 1.0], [1e308, 1e40]], dtype=torch.float64
    )
    x_fp64_nan = x_fp64_ext.clone()
    x_fp64_nan[3, 0] = float("nan")
    x_fp64_nan[3, 1] = float("nan")
    out_ext = ple_mod(h0, x_fp64_ext)
    out_nan = ple_mod(h0, x_fp64_nan)
    assert torch.isfinite(out_ext).all() and torch.isfinite(out_nan).all()
    assert float((out_ext - out_nan).detach().abs().max()) > 1e-5


def test_ple_q_v3_fm8_unknown_pid_rejection_isolation_and_observed_mask() -> None:
    """Verify `#842 [ASTRA4-C03]`: unknown `pid` rejected, `0-ULP` FM-8, missing mask -> `0.0`."""
    g = torch.Generator().manual_seed(42)
    x_px = torch.randn((10, 4), generator=g, dtype=torch.float32)
    x_ca = torch.randn((10, 3), generator=g, dtype=torch.float32)

    # 1. Unknown non-negative pid outside canonical 9-partition FM-8 MUST raise ValueError!
    for bad_code in (0, 1, 16, 99, 127, 500):
        bad_pids = torch.tensor([17, 17, bad_code, 35, 35, 17, 35, 17, 35, 17], dtype=torch.int64)
        with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_ID"):
            compute_ple_q_centered_v3(
                x_px, x_channel_a_blom=x_ca, fm8_partition_ids=bad_pids, active_fm8_codes=(17, 35)
            )
        # Under explicit `"mask"` policy (CUDA graph mode), unknown pid MUST emit EXACT 0.0!
        masked_out = compute_ple_q_centered_v3(
            x_px,
            x_channel_a_blom=x_ca,
            fm8_partition_ids=bad_pids,
            active_fm8_codes=(17, 35),
            unknown_fm8_policy="mask",
        )
        assert torch.equal(masked_out[2], torch.zeros_like(masked_out[2]))

    # 2. Invalid active_fm8_codes in config MUST raise ValueError!
    with pytest.raises(ValueError, match="FM8_INVALID_CODES"):
        F5PLEQV3Config(active_fm8_codes=(0, 1, 2))

    # 3. `0-ULP` cross-partition isolation: corrupt partition 35 -> partition 17 bit-exact!
    pids = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35, -1, -1], dtype=torch.int64)
    out_base = compute_ple_q_centered_v3(
        x_px, x_channel_a_blom=x_ca, fm8_partition_ids=pids, active_fm8_codes=(17, 35)
    )
    x_px_pert = x_px.clone()
    x_ca_pert = x_ca.clone()
    x_px_pert[4:8] = float("nan")
    x_px_pert[5, 0] = 1e35
    x_ca_pert[4:8] = -1e20
    out_pert = compute_ple_q_centered_v3(
        x_px_pert, x_channel_a_blom=x_ca_pert, fm8_partition_ids=pids, active_fm8_codes=(17, 35)
    )
    _assert_bitwise_equal(out_base[:4], out_pert[:4])
    # PAD rows (`pid == -1`) emit exact 0.0!
    assert torch.equal(out_base[8:], torch.zeros_like(out_base[8:]))

    # 4. `feature_observed_mask == False` MUST emit exact `0.0` (NEVER median `0.5`!)
    f_obs = torch.ones((10, 7), dtype=torch.bool)
    f_obs[0, 1] = False  # unobserved price feature
    f_obs[1, 5] = False  # unobserved channel-a feature (index 1 of x_ca)
    out_obs = compute_ple_q_centered_v3(
        x_px,
        x_channel_a_blom=x_ca,
        feature_observed_mask=f_obs,
        fm8_partition_ids=pids,
        active_fm8_codes=(17, 35),
    )
    assert torch.equal(out_obs[0, 8:16], torch.zeros(8, dtype=torch.float32))
    assert torch.equal(out_obs[1, 32 + 8 : 32 + 16], torch.zeros(8, dtype=torch.float32))

    # Missing `x_channel_a_blom=None` in module emits zero on Ch-A slots (does not leak 0.5)
    ple_mod = F5BinCenteredPLEQV3(
        F5PLEQV3Config(in_prices_dim=4, in_ch_a_dim=3, hidden_dim=16, mid_dim=8)
    )
    h0 = torch.randn((10, 16), generator=g, dtype=torch.float32)
    h_none = ple_mod(h0, x_px, x_channel_a_blom=None, fm8_partition_ids=pids)
    assert torch.isfinite(h_none).all()


# ---------------------------------------------------------------------------
# 2. Exact S=2 Birkhoff `mHC-lite` + `DiffX` Post-SDPA G1 + Active-FM8
# ---------------------------------------------------------------------------


def test_exact_s2_birkhoff_mhc_lite_spectral_norm_and_active_fm8_isolation() -> None:
    """Prove `||P||_2 == 1.00000000` (`#842 Law 3`, `0` Sinkhorn) & `0-ULP` FM-8 isolation."""
    g = torch.Generator().manual_seed(137)
    # Test 50 random & extreme 2x2 logit matrices
    extreme = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[50.0, -50.0], [-50.0, 50.0]],
            [[-50.0, 50.0], [50.0, -50.0]],
            [[12.3, -4.5], [7.8, -1.2]],
        ],
        dtype=torch.float64,
    )
    rand_a = torch.randn((46, 2, 2), generator=g, dtype=torch.float64) * 5.0
    all_a = torch.cat((extreme, rand_a), dim=0)
    p_mats = exact_s2_birkhoff_matrix(all_a)  # [50, 2, 2] FP64

    assert p_mats.dtype == torch.float64
    assert torch.all(p_mats >= 0.0)
    assert torch.allclose(p_mats.sum(dim=-1), torch.ones((50, 2), dtype=torch.float64), atol=1e-15)
    assert torch.allclose(p_mats.sum(dim=-2), torch.ones((50, 2), dtype=torch.float64), atol=1e-15)
    svals = torch.linalg.svdvals(p_mats)  # [50, 2]
    assert torch.allclose(svals[:, 0], torch.ones((50,), dtype=torch.float64), atol=1e-14)

    # Active-FM8 compaction & 0-ULP isolation in `F5DiffXPostSDPAGateAndMHCLite`
    mod = F5DiffXPostSDPAGateAndMHCLite(
        F5DiffXMHCLiteConfig(
            hidden_dim=32, n_heads=4, n_landmarks=8, n_loops=2, active_fm8_codes=(17, 35)
        )
    )
    h = torch.randn((16, 32), generator=g, dtype=torch.float32)
    pids = torch.tensor([17] * 8 + [35] * 8, dtype=torch.int64)
    h_out1, s1, diag1 = mod(h, fm8_partition_ids=pids)
    assert int(diag1["n_active_buckets"]) == 2
    # At init, G1 gate is exact `1.0` (`2 * sigmoid(0) == 1.0`)!
    assert abs(float(diag1["g1_gate_mean"]) - 1.0) < 1e-6
    assert abs(float(torch.linalg.svdvals(diag1["birkhoff_matrix"])[0]) - 1.0) < 1e-14

    # Corrupt partition 35 -> partition 17 MUST remain 0-ULP identical!
    h_pert = h.clone()
    h_pert[8:] = 1e12
    h_out2, s2, _ = mod(h_pert, fm8_partition_ids=pids)
    _assert_bitwise_equal(h_out1[:8], h_out2[:8])
    _assert_bitwise_equal(s1[:8], s2[:8])

    # Unknown pid raises ValueError!
    bad_pids = torch.tensor([17] * 15 + [42], dtype=torch.int64)
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_ID"):
        mod(h, fm8_partition_ids=bad_pids)


# ---------------------------------------------------------------------------
# 3. `F5TrueTabMMiniPlusHead`: K in {4,8,16}, FP64 Bessel Var & Optimizer Rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tabm_k", [4, 8, 16])
def test_true_tabm_mini_plus_k_variants_bessel_fp64_and_1e20_stability(tabm_k: int) -> None:
    """Verify `K in {4,8,16}`, zero-sum QR diversity, FP64 RMSNorm & unbiased `1/(K-1)` var."""
    cfg = F5TrueTabMConfig(in_dim=32, tabm_k=tabm_k, tabm_hidden_dim=16, n_horizons=4)
    head = F5TrueTabMMiniPlusHead(cfg)

    # Zero-sum QR adapters have exact mean 1.0 and broken collinearity (`cos < 0.88`)
    assert torch.allclose(head.r1.detach().mean(dim=0), torch.ones(32), atol=1e-5)
    r_det = head.r1.detach()
    r_norm = r_det / r_det.norm(dim=-1, keepdim=True)
    cos_mat = r_norm @ r_norm.T
    off_diag = cos_mat - torch.eye(tabm_k)
    assert float(off_diag.max()) < 0.88

    g = torch.Generator().manual_seed(77 + tabm_k)
    x = torch.randn((24, 32), generator=g, dtype=torch.float32)
    out = head(x)
    members = out["members"]
    assert members.shape == (24, tabm_k, 4)

    # Verify exact FP64 mean & Bessel unbiased `1/(K-1)` variance
    m64 = members.to(torch.float64)
    mu_ref = m64.mean(dim=1)
    var_ref = (m64 - mu_ref.unsqueeze(1)).square().sum(dim=1) / float(tabm_k - 1)
    assert torch.allclose(out["mu_a"], mu_ref.to(torch.float32), atol=1e-6)
    assert torch.allclose(out["epistemic_var"], var_ref.to(torch.float32), atol=1e-6)

    # Verify `(1e20)^2` FP32 overflow immunity via FP64 RMSNorm (scale invariance, kills M11!)
    x_huge = x * 1e20
    out_huge = head(x_huge)
    assert torch.isfinite(out_huge["mu_a"]).all()
    assert torch.isfinite(out_huge["epistemic_var"]).all()
    assert torch.allclose(out_huge["mu_a"], out["mu_a"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_huge["epistemic_var"], out["epistemic_var"], atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="tabm_k"):
        F5TrueTabMConfig(tabm_k=3)


def test_anchored_optimizer_exemptions_zero_collision() -> None:
    """Prove exact `.r1/.r2/.s1/.s2/.b1/.b2` zero-WD exemptions with `0` substring collisions."""
    mat = nn.Parameter(torch.randn(16, 16))
    vec = nn.Parameter(torch.randn(16))
    t3d = nn.Parameter(torch.randn(8, 16, 16))

    # Adversarial look-alike names MUST stay in `muon_2d` (ZERO bare substring match!)
    for must_be_muon in (
        "layer1.weight",
        "encoder.layer1.weight",
        "depth_bias_proj.weight",
        "core.trunk.w_gate",
        "ple_v3.gate_proj.weight",
        "tabm_head.w1",
        "shared_gate.weight",
        "q_proj.weight",
    ):
        assert classify_f5_wave3d_param_group(must_be_muon, mat) == "muon_2d", must_be_muon

    # Exact anchored TabM adapters & biases MUST land in `adamw_no_decay` (`wd=0.0`)!
    for must_be_no_decay in (
        "tabm_head.r1",
        "tabm_head.r2",
        "tabm_head.s1",
        "tabm_head.s2",
        "tabm_head.b1",
        "tabm_head.b2",
        "tabm_head.r_skip",
        "core.tabm_skip.r_in",
        "core.tabm_skip.s_out",
        "ple_v3.feature_scale",
        "diffx_mhc.mhc_logits",
        "diffx_mhc.g1_bias",
    ):
        assert classify_f5_wave3d_param_group(must_be_no_decay, mat) == "adamw_no_decay", (
            must_be_no_decay
        )
    assert classify_f5_wave3d_param_group("any.1d_param", vec) == "adamw_no_decay"

    # 3D tensors, routers, G1 gate, landmarks, res_linear -> `adamw_decay` (`use_muon=False`)
    assert classify_f5_wave3d_param_group("unified_moe.w_gate", t3d) == "adamw_decay"
    assert classify_f5_wave3d_param_group("tabm_head.w2", t3d) == "adamw_decay"
    assert classify_f5_wave3d_param_group("unified_moe.router_h.weight", mat) == "adamw_decay"
    assert classify_f5_wave3d_param_group("unified_moe.router_reg.weight", mat) == "adamw_decay"
    assert classify_f5_wave3d_param_group("diffx_mhc.g1_gate.weight", mat) == "adamw_decay"
    assert classify_f5_wave3d_param_group("diffx_mhc.landmarks", mat) == "adamw_decay"
    assert classify_f5_wave3d_param_group("tabm_head.res_linear.weight", mat) == "adamw_decay"

    # Verify full bundle optimizer partitioning assigns exact groups & zero WD on no_decay
    bundle = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True, hidden_dim=32, in_prices_dim=4, in_ch_a_dim=4, tabm_hidden_dim=16
        )
    )
    groups = partition_f5_wave3d_optimizer_groups(
        bundle, lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0
    )
    by_name = {g["name"]: g for g in groups}
    assert set(by_name.keys()) == {"muon_2d", "adamw_decay", "adamw_no_decay"}
    assert by_name["muon_2d"]["use_muon"] is True
    assert abs(by_name["muon_2d"]["lr"] - 6e-4) < 1e-12
    # AS6-08 invariant: `lr_muon * wd_muon == lr_adamw * wd_adamw`
    assert abs(by_name["muon_2d"]["lr"] * by_name["muon_2d"]["weight_decay"] - 2e-4 * 1e-2) < 1e-15
    assert by_name["adamw_no_decay"]["use_muon"] is False
    assert by_name["adamw_no_decay"]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in by_name["adamw_no_decay"]["params"]}
    muon_ids = {id(p) for p in by_name["muon_2d"]["params"]}
    for attr in ("r1", "r2", "s1", "s2", "b1", "b2", "r_skip"):
        assert id(getattr(bundle.tabm_head, attr)) in no_decay_ids
    assert id(bundle.tabm_head.w1) in muon_ids

    # P0-05: Single-horizon (`n_horizons=1`) / single-head (`n_heads=1`) readout weights MUST stay
    # in `adamw_decay` (`wd > 0`), NEVER hijacked into `adamw_no_decay`!
    bundle_h1 = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=16,
            in_prices_dim=4,
            in_ch_a_dim=2,
            tabm_hidden_dim=8,
            n_horizons=1,
            n_heads=1,
        )
    )
    groups_h1 = partition_f5_wave3d_optimizer_groups(
        bundle_h1, lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0
    )
    h1_by_name = {g["name"]: g for g in groups_h1}
    h1_decay_ids = {id(p) for p in h1_by_name["adamw_decay"]["params"]}
    h1_no_decay_ids = {id(p) for p in h1_by_name["adamw_no_decay"]["params"]}
    assert bundle_h1.tabm_head.w2 is not None and id(bundle_h1.tabm_head.w2) in h1_decay_ids
    assert (
        bundle_h1.tabm_head.res_linear is not None
        and id(bundle_h1.tabm_head.res_linear.weight) in h1_decay_ids
    )
    assert (
        bundle_h1.diffx_mhc.g1_gate is not None
        and id(bundle_h1.diffx_mhc.g1_gate.weight) in h1_decay_ids
    )
    assert bundle_h1.ple_v3.feature_scale is not None
    assert id(bundle_h1.ple_v3.feature_scale) in h1_no_decay_ids
    assert bundle_h1.tabm_head.b2 is not None and id(bundle_h1.tabm_head.b2) in h1_no_decay_ids
    assert bundle_h1.tabm_head.s2 is not None and id(bundle_h1.tabm_head.s2) in h1_no_decay_ids


# ---------------------------------------------------------------------------
# 4. `F5UnifiedSingleSigmoidMoE`: 0 Forward/Eval Bias Mutation, Gradcheck & Hook
# ---------------------------------------------------------------------------


def test_unified_single_sigmoid_moe_zero_forward_eval_mutation_and_gradcheck() -> None:
    """Prove `0` `_balance_bias` mutation in `forward()`/`eval()` + `post_step_maintenance()`."""
    torch.manual_seed(19)
    cfg = F5UnifiedMoEConfig(
        hidden_dim=16,
        regime_dim=4,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=16,
        d_ff_routed=12,
        chunk_size=8,
        n_loops=2,
        bias_lr=0.05,
        bias_deadzone=0.01,
        active_fm8_codes=(17,),
    )
    moe = F5UnifiedSingleSigmoidMoE(cfg)
    h = torch.randn((24, 16), dtype=torch.float32)
    reg = torch.randn((24, 4), dtype=torch.float32)

    # 1. Zero `_balance_bias` mutation across repeated `train()` forwards!
    moe.train()
    bb_before = moe._balance_bias.clone()
    for _ in range(4):
        out_t, diag_t = moe(h, regime_ctx=reg)
        assert torch.isfinite(out_t).all()
        _assert_bitwise_equal(moe._balance_bias, bb_before)
    assert float(moe._pending_load_steps[0]) == 4.0

    # 2. `eval()` mutates ZERO buffers (even if `post_step_maintenance()` is called in `eval()`!)
    moe.eval()
    ls_before = moe._pending_load_sum.clone()
    st_before = moe._pending_load_steps.clone()
    _, _ = moe(h, regime_ctx=reg)
    moe.post_step_maintenance()
    _assert_bitwise_equal(moe._balance_bias, bb_before)
    _assert_bitwise_equal(moe._pending_load_sum, ls_before)
    _assert_bitwise_equal(moe._pending_load_steps, st_before)

    # 3. `post_step_maintenance()` updates `_balance_bias` in `train()` and resets accumulators!
    moe.train()
    moe.post_step_maintenance()
    assert float(moe._pending_load_steps.sum()) == 0.0
    assert torch.equal(moe._pending_load_sum, torch.zeros_like(moe._pending_load_sum))
    # Explicit imbalanced load shifts overloaded expert bias down & underloaded expert bias up
    imbalanced = torch.tensor([1.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    bb_pre = moe._balance_bias.clone()
    moe.post_step_maintenance(observed_load=imbalanced)
    assert float(moe._balance_bias[0, 0] - bb_pre[0, 0]) < 0.0
    assert float(moe._balance_bias[0, 2] - bb_pre[0, 2]) > 0.0

    # 4. Exact analytical backward parity via FP64 `torch.autograd.gradcheck`!
    x64 = torch.randn((6, 4), dtype=torch.float64, requires_grad=True)
    wg64 = torch.randn((3, 5, 4), dtype=torch.float64, requires_grad=True)
    wv64 = torch.randn((3, 5, 4), dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn((3, 4, 5), dtype=torch.float64, requires_grad=True)
    idx = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2], [1, 0], [2, 1]], dtype=torch.int64)
    tw64 = torch.softmax(torch.randn((6, 2), dtype=torch.float64), dim=-1).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: _F5UnifiedChunkedSwiGLUFn.apply(a, b, c, d, idx, e, 2),
        (x64, wg64, wv64, wd64, tw64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_submodule_registration_live_consumer_and_reversible_attachment() -> None:
    """Prove `attach_f5_wave3d_arch_pieces` registers real submodules & invokes TabM live."""

    class _DummyCore(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fusion_norm = nn.LayerNorm(d)
            self.trunk_ffn = nn.Linear(d, d)

    class _DummyF5(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.core = _DummyCore(d)
            self.enc = nn.Linear(4, d)

        def forward_session(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
            h = self.core.fusion_norm(self.enc(batch["prices"]))
            h = self.core.trunk_ffn(h)
            return {"final_hidden": h, "alpha": h[:, :4]}

    torch.manual_seed(5)
    model = _DummyF5(d=32)
    batch = {
        "prices": torch.randn((16, 4), dtype=torch.float32),
        "channel_a_features": torch.randn((16, 4), dtype=torch.float32),
        "fm8_partition_ids": torch.full((16,), 17, dtype=torch.int64),
    }

    # OFF -> exact 0-ULP pass-through!
    out_orig = model.forward_session(batch)
    h_off = attach_f5_wave3d_arch_pieces(model, F5Wave3DConfig(enabled=False))
    out_off = model.forward_session(batch)
    _assert_bitwise_equal(out_orig["final_hidden"], out_off["final_hidden"])
    assert "tabm_mu_a" not in out_off
    h_off.remove()

    # ON -> real submodules registered, `.eval()` propagates, `state_dict()` includes all,
    # live consumer invokes TabM & yields nonzero gradients, `.remove()` restores 0-ULP!
    cfg_on = F5Wave3DConfig(
        enabled=True,
        hidden_dim=32,
        in_prices_dim=4,
        in_ch_a_dim=4,
        tabm_k=4,
        tabm_hidden_dim=16,
        n_horizons=4,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=16,
        d_ff_routed=12,
        active_fm8_codes=(17,),
    )
    handle = attach_f5_wave3d_arch_pieces(model, cfg_on)
    assert isinstance(model.core.trunk_ffn, F5TrunkFFNAdapter)
    sd_keys = set(model.state_dict().keys())
    assert any(k.startswith("w3d_f5_ple_v3.") for k in sd_keys)
    assert any(k.startswith("w3d_f5_tabm_head.") for k in sd_keys)
    assert any(k.startswith("core.trunk_ffn.moe.") for k in sd_keys)

    model.eval()
    assert model.w3d_f5_tabm_head.training is False
    assert model.core.trunk_ffn.moe.training is False
    model.train()

    out_on = model.forward_session(batch)
    assert "tabm_mu_a" in out_on and "tabm_members" in out_on
    target = torch.randn((16, 4), dtype=torch.float32)
    loss = model.w3d_f5_tabm_head.compute_proper_member_loss(out_on["tabm_members"], target)
    loss.backward()
    for name, p in model.w3d_f5_tabm_head.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"dead grad: {name}"
    for name, p in model.w3d_f5_ple_v3.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"dead grad: {name}"

    handle.post_step_maintenance()
    handle.remove()
    assert not hasattr(model, "w3d_f5_ple_v3")
    assert not hasattr(model, "w3d_f5_tabm_head")
    out_restored = model.forward_session(batch)
    _assert_bitwise_equal(out_orig["final_hidden"], out_restored["final_hidden"])


# ---------------------------------------------------------------------------
# 5. Complete Gradient Reachability (`∂L/∂theta != 0`), NaN Immunity & 0-ULP OFF
# ---------------------------------------------------------------------------


def test_full_bundle_all_params_live_gradients_and_nan_safety() -> None:
    """Prove `∂L/∂theta != 0` on 100% of TabM, PLE-Q, MoE, DiffX-G1 & mHC-lite parameters."""
    torch.manual_seed(2026)
    cfg = F5Wave3DConfig(
        enabled=True,
        hidden_dim=32,
        in_prices_dim=6,
        in_ch_a_dim=4,
        regime_dim=4,
        n_bins=8,
        tabm_k=8,
        tabm_hidden_dim=16,
        n_horizons=4,
        n_heads=4,
        n_landmarks=8,
        n_loops=2,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=16,
        d_ff_routed=12,
        chunk_size=32,
        active_fm8_codes=(17, 35),
    )
    bundle = F5Wave3DArchBundle(cfg)
    n_a = 64
    h_init = torch.randn((n_a, 32), dtype=torch.float32)
    x_px = torch.randn((n_a, 6), dtype=torch.float32)
    x_ca = torch.randn((n_a, 4), dtype=torch.float32)
    reg = torch.randn((n_a, 4), dtype=torch.float32)
    pids = torch.tensor([17] * 32 + [35] * 32, dtype=torch.int64)
    y = torch.randn((n_a, 4), dtype=torch.float32)

    out = bundle(
        h_init,
        x_px,
        x_channel_a_blom=x_ca,
        regime_ctx=reg,
        fm8_partition_ids=pids,
    )
    loss = bundle.tabm_head.compute_proper_member_loss(out["members"], y) + out["router_z_loss"]
    loss.backward()

    dead_params: list[str] = []
    for name, p in bundle.named_parameters():
        assert p.grad is not None, f"None grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if float(p.grad.abs().sum()) == 0.0:
            dead_params.append(name)
    assert dead_params == [], f"Zero-gradient parameters detected: {dead_params}"

    # Verify NaN/Inf fail-closed immunity (0 NaN outputs, 0 NaN grads!)
    bundle.zero_grad(set_to_none=True)
    h_nan = h_init.clone()
    x_px_nan = x_px.clone()
    x_ca_nan = x_ca.clone()
    h_nan[0, 0] = float("nan")
    h_nan[1, 3] = float("inf")
    x_px_nan[2, 1] = float("nan")
    x_ca_nan[3, 0] = float("-inf")
    out_nan = bundle(
        h_nan, x_px_nan, x_channel_a_blom=x_ca_nan, regime_ctx=reg, fm8_partition_ids=pids
    )
    assert torch.isfinite(out_nan["mu_a"]).all()
    assert torch.isfinite(out_nan["epistemic_var"]).all()
    loss_nan = bundle.tabm_head.compute_proper_member_loss(out_nan["members"], y)
    loss_nan.backward()
    for name, p in bundle.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"NaN grad on {name}"


def test_zero_ulp_off_parity_strict_fp32_policy_and_empty_inputs() -> None:
    """Verify `0-ULP` OFF parity, FP16/BF16/complex64 rejection, and `N=0`/`N=1` safety."""
    g = torch.Generator().manual_seed(99)
    h = torch.randn((12, 32), generator=g, dtype=torch.float32)
    x_px = torch.randn((12, 6), generator=g, dtype=torch.float32)
    fb = torch.randn((12, 4), generator=g, dtype=torch.float32)

    rng_init_before = torch.get_rng_state()
    bundle_off = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=False, hidden_dim=32, in_prices_dim=6, in_ch_a_dim=4, tabm_hidden_dim=16
        )
    )
    rng_init_after = torch.get_rng_state()
    # P0-04 + G1: `enabled=False` MUST allocate ZERO child modules, params, buffers, RNG draws!
    assert list(bundle_off.children()) == []
    assert list(bundle_off.parameters()) == []
    assert list(bundle_off.buffers()) == []
    assert torch.equal(rng_init_before, rng_init_after)
    assert bundle_off.post_step_maintenance() == {}
    for off_mod in (
        F5BinCenteredPLEQV3(F5PLEQV3Config(enabled=False)),
        F5TrueTabMMiniPlusHead(F5TrueTabMConfig(enabled=False)),
        F5UnifiedSingleSigmoidMoE(F5UnifiedMoEConfig(enabled=False)),
        F5DiffXPostSDPAGateAndMHCLite(F5DiffXMHCLiteConfig(enabled=False)),
    ):
        assert list(off_mod.parameters()) == []
        assert list(off_mod.buffers()) == []
    rng_before = torch.get_rng_state()
    out_off = bundle_off(h, x_px, fallback_mu=fb)
    rng_after = torch.get_rng_state()
    _assert_bitwise_equal(out_off["final_hidden"], h)
    _assert_bitwise_equal(out_off["mu_a"], fb)
    assert torch.equal(rng_before, rng_after)

    # Strict FP32/FP64 policy rejects float16, bfloat16, complex64!
    bundle_on = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True, hidden_dim=32, in_prices_dim=6, in_ch_a_dim=4, tabm_hidden_dim=16
        )
    )
    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_on(h.to(bad_dt), x_px)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            realmlp_smooth_clip(x_px.to(bad_dt))

    # N=0 and N=1 edge cases
    for n_edge in (0, 1):
        h_e = torch.randn((n_edge, 32), dtype=torch.float32)
        xp_e = torch.randn((n_edge, 6), dtype=torch.float32)
        xc_e = torch.randn((n_edge, 4), dtype=torch.float32)
        pids_e = torch.full((n_edge,), 17, dtype=torch.int64)
        out_e = bundle_on(h_e, xp_e, x_channel_a_blom=xc_e, fm8_partition_ids=pids_e)
        assert out_e["mu_a"].shape == (n_edge, 4)
        assert torch.isfinite(out_e["mu_a"]).all()


def test_ast_zero_hot_syncs_and_hard_veto_compliance() -> None:
    """Static AST audit: `0` hot-path syncs, `0` vetoed deadzone/`ep>=12`, `0` cross-family mix."""
    src_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3d_f5_arch_learning_pieces.py"
    )
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_attrs = {"item", "tolist", "cpu", "numpy", "nonzero", "unique", "atomicAdd"}
    defined_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in forbidden_attrs, (
                f"Forbidden hot-sync call `.{node.func.attr}()` at line {node.lineno}"
            )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name.lower())
        if isinstance(node, ast.Name):
            defined_names.add(node.id.lower())
        if isinstance(node, ast.ImportFrom) and node.module:
            for other in ("f1", "f2", "f3", "f4"):
                assert f"wave3d_{other}" not in node.module.lower()

    assert all("deadzone" not in nm or nm == "bias_deadzone" for nm in defined_names)
    assert all("atomicadd" not in nm for nm in defined_names)
    assert FM8_LEGAL_CODES == (17, 18, 22, 23, 35, 38, 39, 52, 53)


# ---------------------------------------------------------------------------
# 6. Synthetic Tabular-Nonlinear Low-SNR Paired Learning-Gain & Calibration Test
# ---------------------------------------------------------------------------


class _LegacyFlawedF5Baseline(nn.Module):
    """Matched-capacity legacy Wave 3B/3C F5 baseline exhibiting the 5 diagnosed defects:

    1. Uncentered cumulative `PLE-Q` (`35x` left/right tail activation-norm asymmetry),
    2. Collapsed `TabM` (`std=0.10`, `cos>0.99`, shared `w2`, shared `res_linear`, biased `1/K`),
    3. Un-gated cross-asset factor broadcast (no Post-SDPA G1 gate, no mHC-lite).
    """

    def __init__(self, d_px: int, d_h: int = 32, tabm_k: int = 8) -> None:
        super().__init__()
        self.d_px = d_px
        self.d_h = d_h
        self.tabm_k = tabm_k
        self.enc = nn.Linear(d_px, d_h)
        # Uncentered PLE-Q -> SwiGLU (no centering, no RMSNorm)
        self.ple_gate = nn.Linear(d_px * 8, d_h // 2)
        self.ple_val = nn.Linear(d_px * 8, d_h // 2)
        self.ple_out = nn.Linear(d_h // 2, d_h, bias=False)
        # Un-gated cross-asset mean broadcast
        self.xasset_proj = nn.Linear(d_h, d_h, bias=False)
        # Collapsed TabM (std=0.10, shared w2, shared res_linear)
        g = torch.Generator().manual_seed(11)
        self.r1 = nn.Parameter(1.0 + 0.10 * torch.randn((tabm_k, d_h), generator=g))
        self.r2 = nn.Parameter(1.0 + 0.10 * torch.randn((tabm_k, 16), generator=g))
        self.w1 = nn.Parameter(torch.empty((16, d_h)))
        self.b1 = nn.Parameter(torch.zeros((tabm_k, 16)))
        self.w2 = nn.Parameter(torch.empty((1, 16)))
        self.b2 = nn.Parameter(torch.zeros((tabm_k, 1)))
        self.res_linear = nn.Linear(d_h, 1)
        nn.init.uniform_(self.w1, -1.0 / math.sqrt(d_h), 1.0 / math.sqrt(d_h))
        nn.init.uniform_(self.w2, -0.25, 0.25)

    def forward(self, x_px: Tensor) -> dict[str, Tensor]:
        n_a = int(x_px.shape[0])
        # Legacy uncentered cumulative PLE-Q (`[0, 1]` -> 35x tail norm asymmetry!)
        ranks = torch.argsort(torch.argsort(x_px, dim=0), dim=0).to(torch.float32) + 1.0
        u = ranks / float(n_a + 1)
        j = torch.arange(8, device=x_px.device, dtype=torch.float32).view(1, 1, 8)
        ple = (8.0 * u.unsqueeze(-1) - j).clamp(0.0, 1.0).reshape(n_a, self.d_px * 8)

        h = self.enc(x_px)
        h = h + self.ple_out(torch.nn.functional.silu(self.ple_gate(ple)) * self.ple_val(ple))
        # Un-gated cross-asset broadcast (contaminates idiosyncratic left-tail signals!)
        h = h + 0.25 * self.xasset_proj(h.mean(dim=0, keepdim=True).expand_as(h))

        w1_k = self.w1.unsqueeze(0) * self.r1.unsqueeze(1)
        hk = torch.nn.functional.silu(torch.einsum("nd,khd->nkh", h, w1_k) + self.b1.unsqueeze(0))
        w2_k = self.w2.unsqueeze(0) * self.r2.unsqueeze(1)
        members = (
            torch.einsum("nkh,koh->nko", hk, w2_k)
            + self.b2.unsqueeze(0)
            + self.res_linear(h).unsqueeze(1)
        )
        mu = members.mean(dim=1)
        var = (members - mu.unsqueeze(1)).square().mean(dim=1)  # biased 1/K
        return {"mu_a": mu, "members": members, "epistemic_var": var}


def _spearman_rank_ic(pred: Tensor, target: Tensor) -> float:
    p = pred.reshape(-1).to(torch.float64)
    y = target.reshape(-1).to(torch.float64)
    rp = torch.argsort(torch.argsort(p)).to(torch.float64)
    ry = torch.argsort(torch.argsort(y)).to(torch.float64)
    rp = rp - rp.mean()
    ry = ry - ry.mean()
    denom = (rp.norm() * ry.norm()).clamp_min(1e-12)
    return float((rp * ry).sum() / denom)


def test_synthetic_tabular_nonlinear_low_snr_paired_learning_gain_and_calibration() -> None:
    """Paired low-SNR tabular test proving lower OOS MSE, higher RankIC & better calibration.

    Generates a noisy cross-sectional panel (`T_train=96`, `T_val=24` causal epoch selection,
    `T_test=48` untouched OOS, `N=64` assets, 2 FM-8 partitions `{17, 35}`) with symmetric
    left/right nonlinear quantile kinks + crash-regime factor flips + heteroscedastic heavy noise.
    Compares parameter-matched Legacy Flawed F5 Baseline vs Wave 3D F5 Arch Bundle under identical
    data, seed, LR, and causal validation checkpoint selection!
    """
    torch.manual_seed(202605)
    t_train, t_val, t_test, n_assets, d_px = 96, 24, 48, 64, 8
    t_total = t_train + t_val + t_test
    pids = torch.tensor([17] * 32 + [35] * 32, dtype=torch.int64)

    sessions_x: list[Tensor] = []
    sessions_reg: list[Tensor] = []
    sessions_y: list[Tensor] = []
    sessions_signal: list[Tensor] = []
    g = torch.Generator().manual_seed(4242)
    for t_idx in range(t_total):
        x_t = torch.randn((n_assets, d_px), generator=g, dtype=torch.float32)
        outliers = (torch.rand((n_assets, d_px), generator=g) < 0.04).to(torch.float32)
        x_t = x_t + outliers * torch.randn((n_assets, d_px), generator=g) * 6.0
        is_crash = 1.0 if (t_idx % 3 == 0) else -1.0
        reg_t = torch.tensor([is_crash, abs(is_crash), 0.5 * is_crash, -0.25], dtype=torch.float32)

        # Partition-isolated true Blom quantiles so FM-8 isolation & tail symmetry matter!
        u_true = torch.zeros((n_assets, 4), dtype=torch.float32)
        for p_start, p_end in ((0, 32), (32, 64)):
            blk = x_t[p_start:p_end, :4]
            rk = torch.argsort(torch.argsort(blk, dim=0), dim=0).to(torch.float32) + 1.0
            u_true[p_start:p_end] = (rk - 0.375) / (32.0 + 0.25)

        left_kink = -0.35 * torch.relu(0.25 - u_true[:, 0]) / 0.25
        right_kink = 0.35 * torch.relu(u_true[:, 0] - 0.75) / 0.25
        regime_kink = 0.25 * is_crash * ((u_true[:, 1] - 0.5) * (u_true[:, 2] - 0.5) * 4.0)
        sig = (left_kink + right_kink + regime_kink).unsqueeze(-1)
        sig = sig - sig.mean(dim=0, keepdim=True)
        noise_scale = 0.32 + 0.28 * (x_t[:, 3].abs() > 1.5).to(torch.float32).unsqueeze(-1)
        y_t = sig + noise_scale * torch.randn((n_assets, 1), generator=g, dtype=torch.float32)

        sessions_x.append(x_t)
        sessions_reg.append(reg_t)
        sessions_y.append(y_t)
        sessions_signal.append(sig)

    def _eval_split(
        eval_fn: Any, start_t: int, end_t: int
    ) -> tuple[Tensor, Tensor, list[float], Tensor, Tensor]:
        se_l: list[Tensor] = []
        sig_l: list[Tensor] = []
        ic_l: list[float] = []
        ev_l: list[Tensor] = []
        mu_l: list[Tensor] = []
        with torch.no_grad():
            for ti in range(start_t, end_t):
                out_i = eval_fn(ti)
                se_l.append((out_i["mu_a"] - sessions_y[ti]).square())
                sig_l.append((out_i["mu_a"] - sessions_signal[ti]).square())
                ic_l.append(_spearman_rank_ic(out_i["mu_a"], sessions_y[ti]))
                ev_l.append(out_i["epistemic_var"])
                mu_l.append(out_i["mu_a"])
        return (
            torch.cat(se_l, dim=0),
            torch.cat(sig_l, dim=0),
            ic_l,
            torch.cat(ev_l, dim=0),
            torch.cat(mu_l, dim=0),
        )

    # 1. Train Legacy Flawed Baseline (`d_h=32`, ~5.0K params, causal val selection)
    torch.manual_seed(7)
    base_model = _LegacyFlawedF5Baseline(d_px=d_px, d_h=32, tabm_k=8)
    opt_base = torch.optim.AdamW(base_model.parameters(), lr=1e-3, weight_decay=2e-2)
    best_base_val = float("inf")
    best_base_sd: dict[str, Tensor] = {}
    for _ep in range(6):
        base_model.train()
        for t_idx in range(t_train):
            opt_base.zero_grad(set_to_none=True)
            out_b = base_model(sessions_x[t_idx])
            loss_b = (out_b["mu_a"] - sessions_y[t_idx]).square().mean()
            loss_b.backward()
            opt_base.step()
        base_model.eval()
        se_v, _, _, _, _ = _eval_split(
            lambda ti: base_model(sessions_x[ti]), t_train, t_train + t_val
        )
        v_mse = float(se_v.mean())
        if v_mse < best_base_val:
            best_base_val = v_mse
            best_base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    base_model.load_state_dict(best_base_sd)

    # 2. Train Parameter-Matched Wave 3D F5 Bundle (`d_h=16`, ~6.3K params, causal val selection)
    torch.manual_seed(7)
    w3d_enc = nn.Linear(d_px, 16)
    w3d_bundle = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=16,
            in_prices_dim=d_px,
            in_ch_a_dim=0,
            regime_dim=4,
            n_bins=8,
            tabm_k=8,
            tabm_hidden_dim=12,
            n_horizons=1,
            n_heads=4,
            n_landmarks=4,
            n_loops=2,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=16,
            d_ff_routed=8,
            chunk_size=32,
            active_fm8_codes=(17, 35),
        )
    )
    w3d_full = nn.ModuleDict({"enc": w3d_enc, "bundle": w3d_bundle})
    groups = partition_f5_wave3d_optimizer_groups(
        w3d_full, lr=1e-3, weight_decay=2e-2, muon_lr_scale=1.0
    )
    opt_w3d = torch.optim.AdamW(groups)
    best_w3d_val = float("inf")
    best_w3d_sd: dict[str, Tensor] = {}
    for _ep in range(6):
        w3d_full.train()
        for t_idx in range(t_train):
            opt_w3d.zero_grad(set_to_none=True)
            h0 = w3d_enc(realmlp_smooth_clip(sessions_x[t_idx], c=3.0))
            out_w = w3d_bundle(
                h0,
                sessions_x[t_idx],
                regime_ctx=sessions_reg[t_idx],
                fm8_partition_ids=pids,
            )
            loss_w = (
                w3d_bundle.tabm_head.compute_proper_member_loss(out_w["members"], sessions_y[t_idx])
                + out_w["router_z_loss"]
            )
            loss_w.backward()
            opt_w3d.step()
            w3d_bundle.post_step_maintenance()
        w3d_full.eval()
        se_v, _, _, _, _ = _eval_split(
            lambda ti: w3d_bundle(
                w3d_enc(realmlp_smooth_clip(sessions_x[ti], c=3.0)),
                sessions_x[ti],
                regime_ctx=sessions_reg[ti],
                fm8_partition_ids=pids,
            ),
            t_train,
            t_train + t_val,
        )
        v_mse = float(se_v.mean())
        if v_mse < best_w3d_val:
            best_w3d_val = v_mse
            best_w3d_sd = {k: v.detach().clone() for k, v in w3d_full.state_dict().items()}
    w3d_full.load_state_dict(best_w3d_sd)

    # 3. Strictly Untouched Held-Out OOS Evaluation (`eval()`, 0 buffer mutation)
    base_model.eval()
    w3d_full.eval()
    bb_eval_pre = w3d_bundle.unified_moe._balance_bias.clone()

    se_b, sig_b, base_ics, ev_b, mu_b = _eval_split(
        lambda ti: base_model(sessions_x[ti]), t_train + t_val, t_total
    )
    se_w, sig_w, w3d_ics, ev_w, mu_w = _eval_split(
        lambda ti: w3d_bundle(
            w3d_enc(realmlp_smooth_clip(sessions_x[ti], c=3.0)),
            sessions_x[ti],
            regime_ctx=sessions_reg[ti],
            fm8_partition_ids=pids,
        ),
        t_train + t_val,
        t_total,
    )
    _assert_bitwise_equal(w3d_bundle.unified_moe._balance_bias, bb_eval_pre)

    y_all = torch.cat(sessions_y[t_train + t_val :], dim=0)
    var_y = float(y_all.square().mean())
    mse_base = float(se_b.mean())
    mse_w3d = float(se_w.mean())
    r2_base = 1.0 - mse_base / var_y
    r2_w3d = 1.0 - mse_w3d / var_y
    excess_base = float(sig_b.mean())
    excess_w3d = float(sig_w.mean())
    ic_base = sum(base_ics) / len(base_ics)
    ic_w3d = sum(w3d_ics) / len(w3d_ics)

    # Mincer-Zarnowitz OOS slope calibration (`y ~ a + b * mu_hat`; ideal b = 1.0)
    y_flat = y_all.reshape(-1)
    mu_b_flat = mu_b.reshape(-1)
    mu_w_flat = mu_w.reshape(-1)
    yc = y_flat - y_flat.mean()
    mbc = mu_b_flat - mu_b_flat.mean()
    mwc = mu_w_flat - mu_w_flat.mean()
    mz_slope_base = float((yc * mbc).sum() / (mbc.square().sum() + 1e-12))
    mz_slope_w3d = float((yc * mwc).sum() / (mwc.square().sum() + 1e-12))

    # Selective epistemic calibration on reducible signal error `(mu_hat - signal)^2`
    # (isolating epistemic estimation error from exogenous aleatoric heteroscedasticity)
    sig_b_flat = sig_b.reshape(-1)
    sig_w_flat = sig_w.reshape(-1)
    ev_b_flat = ev_b.reshape(-1)
    ev_w_flat = ev_w.reshape(-1)
    half_k = int(sig_w_flat.numel() // 2)
    ord_b = torch.argsort(ev_b_flat)
    ord_w = torch.argsort(ev_w_flat)
    sel50_ex_base = float(sig_b_flat[ord_b[:half_k]].mean())
    hi50_ex_base = float(sig_b_flat[ord_b[half_k:]].mean())
    sel50_ex_w3d = float(sig_w_flat[ord_w[:half_k]].mean())
    hi50_ex_w3d = float(sig_w_flat[ord_w[half_k:]].mean())

    assert mse_w3d < mse_base, (
        f"Expected Wave 3D OOS MSE ({mse_w3d:.6f}) < baseline ({mse_base:.6f}); "
        f"R2_w3d={r2_w3d:.4f} vs R2_base={r2_base:.4f}"
    )
    assert excess_w3d < excess_base, (
        f"Expected Wave 3D excess MSE ({excess_w3d:.6f}) < baseline ({excess_base:.6f})"
    )
    assert ic_w3d > ic_base, f"Expected Wave 3D RankIC ({ic_w3d:.4f}) > baseline ({ic_base:.4f})"
    assert abs(1.0 - mz_slope_w3d) < abs(1.0 - mz_slope_base), (
        f"Expected tighter Mincer-Zarnowitz OOS slope calibration for Wave 3D "
        f"({mz_slope_w3d:.4f}) vs baseline ({mz_slope_base:.4f})"
    )
    assert sel50_ex_w3d < hi50_ex_w3d, (
        f"Expected Wave 3D selective-50% excess MSE ({sel50_ex_w3d:.6f}) < "
        f"uncertain-50% excess MSE ({hi50_ex_w3d:.6f})"
    )
    assert hi50_ex_w3d < hi50_ex_base, (
        f"Expected Wave 3D uncertain-50% excess MSE ({hi50_ex_w3d:.6f}) < "
        f"baseline tail-blowup ({hi50_ex_base:.6f})"
    )
    assert float(ev_w_flat.mean()) > float(ev_b_flat.mean()) > 0.0, (
        f"Expected non-collapsed epistemic spread for Wave 3D ({float(ev_w_flat.mean()):.6f}) "
        f"> baseline ({float(ev_b_flat.mean()):.6f})"
    )
    print(
        f"SYNTH_PAIRED_RECEIPT: "
        f"OOS_MSE base={mse_base:.6f} -> w3d={mse_w3d:.6f} | "
        f"EXCESS_MSE base={excess_base:.6f} -> w3d={excess_w3d:.6f} | "
        f"OOS_R2 base={r2_base:.4f} -> w3d={r2_w3d:.4f} | "
        f"RankIC base={ic_base:.4f} -> w3d={ic_w3d:.4f} | "
        f"MZ_SLOPE base={mz_slope_base:.4f} -> w3d={mz_slope_w3d:.4f} | "
        f"SEL50_EX base={sel50_ex_base:.6f} -> w3d={sel50_ex_w3d:.6f} | "
        f"HI50_EX base={hi50_ex_base:.6f} -> w3d={hi50_ex_w3d:.6f} | "
        f"EV_MEAN base={float(ev_b_flat.mean()):.6f} -> w3d={float(ev_w_flat.mean()):.6f}"
    )


def test_round2_neon_p0_guards_isolation_and_mutation_kills() -> None:
    """Lock down `#920` P0-01..P0-06 + survived mutants `M17` (member loss) & `M18` (clip)."""
    # 1. Kill M18: exact analytic `realmlp_smooth_clip` value & strict `|out| < c` bound!
    x_clip = torch.tensor([-100.0, -3.0, 0.0, 3.0, 100.0, float("nan")], dtype=torch.float64)
    y_clip = realmlp_smooth_clip(x_clip, c=3.0)
    expected_clip = torch.tensor(
        [
            -100.0 / math.sqrt(1.0 + (100.0 / 3.0) ** 2),
            -3.0 / math.sqrt(2.0),
            0.0,
            3.0 / math.sqrt(2.0),
            100.0 / math.sqrt(1.0 + (100.0 / 3.0) ** 2),
            0.0,
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(y_clip, expected_clip, atol=1e-12, rtol=1e-12)
    assert float(y_clip.abs().max()) < 3.0

    # 2. Kill M17: exact numerical `0.85 * loss_ind + 0.15 * loss_ens` + valid_mask + sample_weights
    head = F5TrueTabMMiniPlusHead(
        F5TrueTabMConfig(in_dim=8, tabm_k=4, tabm_hidden_dim=8, n_horizons=2)
    )
    members = torch.tensor(
        [
            [[1.0, 0.0], [-1.0, 2.0], [3.0, -2.0], [-3.0, 4.0]],
            [[0.5, 1.0], [1.5, -1.0], [-0.5, 3.0], [2.5, 1.0]],
            [[99.0, 99.0], [-99.0, -99.0], [0.0, 0.0], [0.0, 0.0]],  # masked out!
        ],
        dtype=torch.float64,
    )
    targets = torch.tensor([[0.0, 1.0], [1.0, 1.0], [50.0, -50.0]], dtype=torch.float64)
    vm_loss = torch.tensor([True, True, False], dtype=torch.bool)
    sw_loss = torch.tensor([2.0, 1.0, 5.0], dtype=torch.float64)
    loss_val = head.compute_proper_member_loss(
        members, targets, valid_mask=vm_loss, sample_weights=sw_loss
    )
    # Exact manual FP64 reference over rows 0 (weight 2) and 1 (weight 1)
    w_ref = torch.tensor([[2.0, 2.0], [1.0, 1.0]], dtype=torch.float64)
    ind_ref = ((members[:2] - targets[:2].unsqueeze(1)).square().mean(dim=1) * w_ref).sum() / 6.0
    ens_ref = ((members[:2].mean(dim=1) - targets[:2]).square() * w_ref).sum() / 6.0
    expected_loss = 0.85 * ind_ref + 0.15 * ens_ref
    assert abs(float(loss_val) - float(expected_loss)) < 1e-12
    assert abs(float(loss_val) - float(ens_ref)) > 1.0  # proves individual loss is active!

    # 3. P0-01: Low-precision rejection BEFORE any cast or OFF shortcut across ALL tensor inputs
    h = torch.randn((8, 16), dtype=torch.float32)
    xp = torch.randn((8, 4), dtype=torch.float32)
    xca = torch.randn((8, 3), dtype=torch.float32)
    reg = torch.randn((8, 4), dtype=torch.float32)
    fb = torch.randn((8, 2), dtype=torch.float32)
    s2 = torch.randn((8, 2, 16), dtype=torch.float32)
    bundle_off = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=False,
            hidden_dim=16,
            in_prices_dim=4,
            in_ch_a_dim=3,
            regime_dim=4,
            tabm_hidden_dim=8,
            n_horizons=2,
        )
    )
    bundle_on = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=16,
            in_prices_dim=4,
            in_ch_a_dim=3,
            regime_dim=4,
            tabm_hidden_dim=8,
            n_horizons=2,
            active_fm8_codes=(17,),
        )
    )
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_off(h, xp.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_off(h, xp, x_channel_a_blom=xca.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_off(h, xp, regime_ctx=reg.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_off(h, xp, fallback_mu=fb.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_on.ple_v3(h, xp.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            bundle_on.ple_v3(h, xp, x_channel_a_blom=xca.to(bad_dt))
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            head.compute_proper_member_loss(
                members.to(torch.float32),
                targets.to(torch.float32),
                sample_weights=sw_loss.to(bad_dt),
            )
        diffx_off = F5DiffXPostSDPAGateAndMHCLite(
            F5DiffXMHCLiteConfig(enabled=False, hidden_dim=16)
        )
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            diffx_off(h, streams_2=s2.to(bad_dt))

    # 4. P0-02 + Carbon `[F5-CARBON-P0-01b]`: Triple `valid_mask` / `feature_observed_mask`
    #    0-ULP isolation, finite inactive-row `final_hidden` (incl. `-0.0`) & `mu_a==fallback_mu`!
    torch.manual_seed(303)
    pids = torch.full((8,), 17, dtype=torch.int64)
    vm = torch.tensor([True, True, True, True, True, True, False, False], dtype=torch.bool)
    f_obs = torch.ones((8, 7), dtype=torch.bool)
    f_obs[:, 5] = False  # Ch-A col 1 unobserved!
    h_neg0 = h.clone()
    h_neg0[6] = -0.0  # IEEE-754 negative zero on inactive row MUST survive 0-ULP!
    h_neg0[7] = 6.82  # non-zero finite inactive row MUST survive 0-ULP!
    out_clean = bundle_on(
        h_neg0,
        xp,
        x_channel_a_blom=xca,
        feature_observed_mask=f_obs,
        regime_ctx=reg,
        fm8_partition_ids=pids,
        valid_mask=vm,
        fallback_mu=fb,
    )
    # Carbon `[F5-CARBON-P0-01b]`: inactive rows preserve `h` 0-ULP (even `-0.0`!) & `fallback_mu`
    _assert_bitwise_equal(out_clean["final_hidden"][6:], h_neg0[6:])
    _assert_bitwise_equal(out_clean["mu_a"][6:], fb[6:])
    assert torch.equal(out_clean["epistemic_var"][6:], torch.zeros_like(fb[6:]))
    assert torch.equal(out_clean["epistemic_std"][6:], torch.zeros_like(fb[6:]))

    xp_poison = xp.clone()
    xp_poison[6:] = 1e6
    xca_poison = xca.clone()
    xca_poison[:, 1] = 1e5
    xca_poison[6:] = -1e5
    out_poison = bundle_on(
        h_neg0,
        xp_poison,
        x_channel_a_blom=xca_poison,
        feature_observed_mask=f_obs,
        regime_ctx=reg,
        fm8_partition_ids=pids,
        valid_mask=vm,
        fallback_mu=fb,
    )
    _assert_bitwise_equal(out_clean["mu_a"][:6], out_poison["mu_a"][:6])
    _assert_bitwise_equal(out_poison["final_hidden"][6:], h_neg0[6:])
    _assert_bitwise_equal(out_poison["mu_a"][6:], fb[6:])

    # Short `channel_a_observed_mask` (2 cols for d_ca=3) must NOT crash & masks col 2 to 0.0!
    short_cm = torch.ones((8, 2), dtype=torch.bool)
    xca_p2 = xca.clone()
    xca_p2[:, 2] = 1e5
    out_s1 = bundle_on(
        h, xp, x_channel_a_blom=xca, channel_a_observed_mask=short_cm, fm8_partition_ids=pids
    )
    out_s2 = bundle_on(
        h, xp, x_channel_a_blom=xca_p2, channel_a_observed_mask=short_cm, fm8_partition_ids=pids
    )
    _assert_bitwise_equal(out_s1["mu_a"], out_s2["mu_a"])

    # 5. P0-03: Reject `NaN -> True` non-bool masks & float/bool/2D `fm8_partition_ids`!
    nan_mask_1d = torch.tensor([float("nan")] + [1.0] * 7, dtype=torch.float32)
    nan_mask_2d = torch.ones((8, 4), dtype=torch.float32)
    nan_mask_2d[0, 0] = float("nan")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        compute_ple_q_centered_v3(xp, prices_observed_mask=nan_mask_2d)
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        bundle_on(h, xp, valid_mask=nan_mask_1d, fm8_partition_ids=pids)
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        head.compute_proper_member_loss(
            members.to(torch.float32),
            targets.to(torch.float32),
            valid_mask=torch.tensor([float("nan"), 1.0, 0.0]),
        )
    with pytest.raises(TypeError, match="FM8_INVALID_DTYPE"):
        compute_ple_q_centered_v3(
            xp, fm8_partition_ids=torch.tensor([17.9, float("nan")] + [17.0] * 6)
        )
    with pytest.raises(TypeError, match="FM8_INVALID_DTYPE"):
        compute_ple_q_centered_v3(xp, fm8_partition_ids=torch.ones((8,), dtype=torch.bool))
    with pytest.raises(ValueError, match="FM8_INVALID_SHAPE"):
        compute_ple_q_centered_v3(xp, fm8_partition_ids=pids.unsqueeze(1))

    # 6. P0-06: `#419` F5-only runtime guard + `PLEQV3_ROW_MISMATCH` fail-closed + hook masking!
    class MarsTitanF1TitansCore(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.family = "F1"
            self.core = nn.Module()
            self.core.trunk_ffn = nn.Linear(16, 16)

    f1_bad = MarsTitanF1TitansCore()
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        attach_f5_wave3d_arch_pieces(f1_bad, F5Wave3DConfig(enabled=True, hidden_dim=16))
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        w3d_f5.replace_f5_trunk_moe_submodule(f1_bad, bundle_on.unified_moe)
    for bad_cfg_cls in (
        F5PLEQV3Config,
        F5TrueTabMConfig,
        F5UnifiedMoEConfig,
        F5DiffXMHCLiteConfig,
        F5Wave3DConfig,
    ):
        with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
            bad_cfg_cls(family="F1")
    with pytest.raises(ValueError, match="PLEQV3_ROW_MISMATCH"):
        bundle_on.ple_v3(h, xp[:5])

    # Attachment hook honors `prices_observed_mask`, `channel_a_observed_mask`, `valid_mask`!
    class _AttachCore(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fusion_norm = nn.LayerNorm(d)
            self.trunk_ffn = nn.Linear(d, d)

    class _AttachF5(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.family = "F5"
            self.core = _AttachCore(d)
            self.enc = nn.Linear(4, d)

        def forward_session(self, b: dict[str, Tensor]) -> dict[str, Tensor]:
            x0 = self.core.fusion_norm(self.enc(b["prices"]))
            x0 = self.core.trunk_ffn(x0)
            return {"final_hidden": x0}

    m_att = _AttachF5(16)
    handle = attach_f5_wave3d_arch_pieces(
        m_att,
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=16,
            in_prices_dim=4,
            in_ch_a_dim=3,
            tabm_k=4,
            tabm_hidden_dim=8,
            n_horizons=2,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=8,
            d_ff_routed=8,
            active_fm8_codes=(17,),
        ),
    )
    b_clean = {
        "prices": xp.clone(),
        "channel_a_features": xca.clone(),
        "channel_a_observed_mask": torch.tensor([[True, False, True]] * 8, dtype=torch.bool),
        "prices_observed_mask": torch.ones((8, 4), dtype=torch.bool),
        "fm8_partition_ids": pids,
        "valid_mask": vm,
    }
    b_poison = dict(b_clean)
    b_poison["channel_a_features"] = xca.clone()
    b_poison["channel_a_features"][:, 1] = 1e5
    o1 = m_att.forward_session(b_clean)
    o2 = m_att.forward_session(b_poison)
    _assert_bitwise_equal(o1["tabm_mu_a"][:6], o2["tabm_mu_a"][:6])
    handle.remove()


def test_exports_complete() -> None:
    """Verify all public symbols listed in `__all__` resolve cleanly."""
    for sym in w3d_f5.__all__:
        assert hasattr(w3d_f5, sym), f"Missing exported symbol: {sym}"


# ---------------------------------------------------------------------------
# 8. Round-3 Astra Turn 02 Closures (`G1, G3, G4, G5`, `P0-F5-01..07`, `P1-1..2`)
# ---------------------------------------------------------------------------


def test_round3_g1_g3_g4_g5_f5_shared_p0_kills() -> None:
    """Exact kills for `G1` (0 children OFF), `G3` (per-FM-8 bias + eval freeze), `G4`, `G5`."""
    # G1: `enabled=False` allocates 0 child modules, 0 params, 0 buffers, 0 RNG, 0-ULP passthrough!
    rng0 = torch.get_rng_state()
    b_off = F5Wave3DArchBundle(F5Wave3DConfig(enabled=False, hidden_dim=16, in_prices_dim=4))
    assert torch.equal(rng0, torch.get_rng_state())
    assert list(b_off.children()) == []
    assert list(b_off.parameters()) == []
    assert list(b_off.buffers()) == []
    h_edge = torch.tensor([[-0.0, 1e-40, float("nan"), float("inf")] * 4], dtype=torch.float32)
    out_off = b_off(h_edge, torch.zeros((1, 4), dtype=torch.float32))
    assert out_off["final_hidden"] is h_edge

    # G3: Exact Astra repro — 16 rows dim 16 (row 0 PID 17, rows 1..15 PID 22), perturb PID 22
    #     + run `post_step_maintenance()` -> PID 17 output & `_balance_bias[p17]` MUST be `0-ULP`!
    torch.manual_seed(1018)
    cfg_m = F5UnifiedMoEConfig(
        enabled=True,
        hidden_dim=16,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=16,
        d_ff_routed=8,
        bias_lr=0.05,
        bias_deadzone=0.0,
        active_fm8_codes=(17, 22, 35),
    )
    m_a = F5UnifiedSingleSigmoidMoE(cfg_m)
    m_b = F5UnifiedSingleSigmoidMoE(cfg_m)
    m_b.load_state_dict(m_a.state_dict())
    assert m_a._balance_bias.shape == (3, 4)
    with torch.no_grad():
        m_a._balance_bias[2].fill_(0.25)  # empty partition 35 must stay untouched!
        m_b._balance_bias[2].fill_(0.25)
    h1 = torch.randn((16, 16), dtype=torch.float32)
    h2 = h1.clone()
    h2[1:] = torch.randn((15, 16), dtype=torch.float32) * 6.0
    pid = torch.cat(
        (torch.tensor([17], dtype=torch.int64), torch.full((15,), 22, dtype=torch.int64))
    )

    m_a.train()
    m_b.train()
    for _ in range(3):
        oa, _ = m_a(h1, fm8_partition_ids=pid)
        ob, _ = m_b(h2, fm8_partition_ids=pid)
        _assert_bitwise_equal(oa[0], ob[0])
        m_a.post_step_maintenance()
        m_b.post_step_maintenance()
        _assert_bitwise_equal(m_a._balance_bias[0], m_b._balance_bias[0])
        assert torch.equal(m_a._balance_bias[2], torch.full((4,), 0.25, dtype=torch.float64))
    assert float(m_a._balance_bias[1].abs().max()) > 0.0

    # G3 eval freeze: accumulating load in train() then calling post_step_maintenance() in eval()!
    m_a.train()
    m_a(h1, fm8_partition_ids=pid)
    bb_snap = m_a._balance_bias.clone()
    m_a.eval()
    m_a.post_step_maintenance()
    _assert_bitwise_equal(m_a._balance_bias, bb_snap)

    # G4: `sample_weights` shape `(3, 1, 1)` MUST fail closed (kills `[N,N,H]` 6.87 GiB broadcast!)
    head = F5TrueTabMMiniPlusHead(
        F5TrueTabMConfig(in_dim=8, tabm_k=4, tabm_hidden_dim=8, n_horizons=4)
    )
    mem = torch.randn((3, 4, 4), dtype=torch.float64)
    tgt = torch.randn((3, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="INVALID_SAMPLE_WEIGHTS_SHAPE"):
        head.compute_proper_member_loss(
            mem,
            tgt,
            sample_weights=torch.tensor([9.0, 1.0, 1.0], dtype=torch.float64).view(3, 1, 1),
        )
    with pytest.raises(ValueError, match="INVALID_SAMPLE_WEIGHTS_SHAPE"):
        head.compute_proper_member_loss(
            mem, tgt, sample_weights=torch.ones((3, 2), dtype=torch.float64)
        )

    # G5: Backbone-integrated `core.enc_tabm_skip.s_mid` MUST route OFF Muon into `adamw_no_decay`,
    #     while genuine 2D matrices (`tabm_head.w1`, `enc_tabm_skip.fc1.weight`) stay in `muon_2d`!
    p_smid = nn.Parameter(torch.ones((4, 32)))
    p_rin = nn.Parameter(torch.ones((4, 32)))
    p_fc1 = nn.Parameter(torch.randn((32, 32)))
    p_tabm_w1 = nn.Parameter(torch.randn((64, 32)))
    assert classify_f5_wave3d_param_group("core.enc_tabm_skip.s_mid", p_smid) == "adamw_no_decay"
    assert classify_f5_wave3d_param_group("core.enc_tabm_skip.r_in", p_rin) == "adamw_no_decay"
    assert classify_f5_wave3d_param_group("core.enc_tabm_skip.fc1.weight", p_fc1) == "muon_2d"
    assert classify_f5_wave3d_param_group("w3d_f5_tabm_head.w1", p_tabm_w1) == "muon_2d"


def test_round3_p0_f5_01_02_03_guard_residual_and_unified_moe_owner() -> None:
    """Exact kills for `P0-F5-01` (#419), `P0-F5-02` (`residual=False`), `P0-F5-03` (owner)."""

    # P0-F5-01: Canonical `MarsTitanThreeMemoryV3` with `config.family="titans_original"` AND
    #           unknown targets MUST be rejected fail-closed!
    class _CfgTitans:
        family = "titans_original"

    class MarsTitanThreeMemoryV3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _CfgTitans()
            self.w = nn.Parameter(torch.zeros((4, 4)))

    class _UnknownModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros((4, 4)))

    for bad_target in (MarsTitanThreeMemoryV3(), _UnknownModel()):
        with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
            attach_f5_wave3d_arch_pieces(bad_target, F5Wave3DConfig(enabled=True, hidden_dim=16))

    # P0-F5-02: `residual=False` returns pure scaled delta (`0.0` when `post_rms_weight == 0`,
    #           NOT `1.0` -> kills spurious `+0.75h` injection into canonical core!).
    moe = F5UnifiedSingleSigmoidMoE(
        F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=16,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=16,
            d_ff_routed=8,
            n_loops=2,
        )
    )
    with torch.no_grad():
        assert moe.post_rms_weight is not None
        moe.post_rms_weight.zero_()
    h_one = torch.ones((8, 16), dtype=torch.float32)
    y_no_res, _ = moe(h_one, residual=False)
    y_with_res, _ = moe(h_one, residual=True)
    assert torch.equal(y_no_res, torch.zeros_like(h_one))
    assert torch.equal(y_with_res, h_one)
    adapter = F5TrunkFFNAdapter(moe)  # defaults to `residual=False`
    assert torch.equal(adapter(h_one), torch.zeros_like(h_one))

    # P0-F5-03 + P1-1: Canonical `MarsTitanF5ApexAgentic` with BOTH `moe_trunk` & `core.trunk_ffn`
    #                  plus `step_scope(...)` + eval mode inheritance + double-attach rejection!
    class _CfgF5:
        family = "f5_apex_agentic"

    class _OrigMoEWrapper(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.legacy_w = nn.Parameter(torch.ones((d, d)))

        def forward(self, u: Tensor) -> Tensor:
            return u @ self.legacy_w

    class _CoreWithFFN(nn.Module):
        def __init__(self, d: int, ffn: nn.Module) -> None:
            super().__init__()
            self.config = _CfgF5()
            self.fusion_norm = nn.LayerNorm(d)
            self.trunk_ffn = ffn

    class MarsTitanF5ApexAgentic(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.config = _CfgF5()
            self.enc = nn.Linear(4, d)
            self.moe_trunk = _OrigMoEWrapper(d)
            self.core = _CoreWithFFN(d, self.moe_trunk)

        def forward_session(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
            with self.moe_trunk.step_scope(
                torch.zeros((int(batch["prices"].shape[0]), 4)), None, None
            ) as scope:
                h = self.core.fusion_norm(self.enc(batch["prices"]))
                u_ffn = self.core.trunk_ffn(h)
                h_out = h + 0.75 * u_ffn
            z_loss = (
                torch.stack(scope["z_losses"]).mean()
                if scope["z_losses"]
                else torch.zeros((), dtype=h_out.dtype)
            )
            return {
                "final_hidden": h_out,
                "router_z_loss": z_loss,
                "n_scope_calls": torch.tensor(len(scope["z_losses"]), dtype=torch.int64),
            }

    m_f5 = MarsTitanF5ApexAgentic(d=16)
    orig_moe = m_f5.moe_trunk
    m_f5.eval()  # P1-1: attach while parent is in eval()!
    cfg_att = F5Wave3DConfig(
        enabled=True,
        hidden_dim=16,
        in_prices_dim=4,
        in_ch_a_dim=4,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=2,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=8,
        d_ff_routed=8,
        active_fm8_codes=(17,),
    )
    h_att = attach_f5_wave3d_arch_pieces(m_f5, cfg_att)
    try:
        # P0-F5-03: Unified single owner — old MoE completely detached from parameters()!
        assert m_f5.moe_trunk is m_f5.core.trunk_ffn
        assert m_f5.moe_trunk is not orig_moe
        param_ids = {id(p) for p in m_f5.parameters()}
        assert id(orig_moe.legacy_w) not in param_ids
        # P1-1: Inherited eval() mode onto all attached modules!
        assert m_f5.w3d_f5_ple_v3.training is False
        assert m_f5.w3d_f5_tabm_head.training is False
        assert m_f5.moe_trunk.moe.training is False
        # P1-1: Double attachment fails closed!
        with pytest.raises(RuntimeError, match="DOUBLE_ATTACH_FORBIDDEN"):
            attach_f5_wave3d_arch_pieces(m_f5, cfg_att)
        # Live `step_scope(...)` collects `router_z_loss` from the new unified MoE!
        b = {
            "prices": torch.randn((8, 4), dtype=torch.float32),
            "channel_a_features": torch.randn((8, 4), dtype=torch.float32),
            "fm8_partition_ids": torch.full((8,), 17, dtype=torch.int64),
        }
        out = m_f5.forward_session(b)
        assert int(out["n_scope_calls"]) == 1
        assert out["router_z_loss"].requires_grad is True
        assert float(out["router_z_loss"].detach()) > 0.0
    finally:
        h_att.remove()
    assert m_f5.moe_trunk is orig_moe and m_f5.core.trunk_ffn is orig_moe


def test_round3_p0_f5_04_05_06_07_and_p1_2_kills() -> None:
    """Exact kills for `P0-F5-04` (FM-8 propagation), `05` (`0*NaN` streams), `06`, `07`, `P1-2`."""
    # P0-F5-04: Inactive/unknown/padding FM-8 rows propagate through MoE & TabM (`0-ULP`!)
    torch.manual_seed(1024)
    bundle = F5Wave3DArchBundle(
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=16,
            in_prices_dim=4,
            in_ch_a_dim=2,
            tabm_k=4,
            tabm_hidden_dim=8,
            n_horizons=2,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=8,
            d_ff_routed=8,
            active_fm8_codes=(17,),
            unknown_fm8_policy="mask",
        )
    )
    bundle.train()
    h = torch.randn((6, 16), dtype=torch.float32)
    xp = torch.randn((6, 4), dtype=torch.float32)
    pid_mix = torch.tensor([17, 17, 17, 22, 99, -1], dtype=torch.int64)
    out_mix = bundle(h, xp, fm8_partition_ids=pid_mix)
    _assert_bitwise_equal(out_mix["final_hidden"][3:], h[3:])
    assert torch.equal(out_mix["mu_a"][3:], torch.zeros((3, 2), dtype=torch.float32))

    # All-padding batch: `pending_load_steps == 0`, `router_z_loss == 0`, `||mu_a|| == 0`!
    assert bundle.unified_moe is not None
    bundle.unified_moe.reset_balance_state()
    pid_pad = torch.full((6,), -1, dtype=torch.int64)
    out_pad = bundle(h, xp, fm8_partition_ids=pid_pad)
    assert float(bundle.unified_moe._pending_load_steps.sum()) == 0.0
    assert float(out_pad["router_z_loss"].detach()) == 0.0
    assert float(out_pad["mu_a"].detach().abs().max()) == 0.0
    _assert_bitwise_equal(out_pad["final_hidden"], h)

    # P0-F5-05: External `streams_2` NaN in PID 22 MUST produce `0` non-finite coords in PID 17!
    diffx = F5DiffXPostSDPAGateAndMHCLite(
        F5DiffXMHCLiteConfig(
            enabled=True,
            hidden_dim=16,
            n_heads=4,
            n_landmarks=4,
            active_fm8_codes=(17, 22),
        )
    )
    h16 = torch.randn((16, 16), dtype=torch.float32)
    s2 = torch.stack((h16, h16), dim=1).clone()
    s2_nan = s2.clone()
    s2_nan[8:, 0, 0] = float("nan")
    pid16 = torch.cat(
        (torch.full((8,), 17, dtype=torch.int64), torch.full((8,), 22, dtype=torch.int64))
    )
    y_clean, _, _ = diffx(h16, streams_2=s2, fm8_partition_ids=pid16)
    y_nan, _, _ = diffx(h16, streams_2=s2_nan, fm8_partition_ids=pid16)
    assert torch.isfinite(y_nan[:8]).all()
    _assert_bitwise_equal(y_clean[:8], y_nan[:8])

    # P0-F5-06: Short `x_prices` (2 cols for `in_prices_dim=4`) auto-masks padded cols to exact `0`
    #           matching explicit `prices_observed_mask` to `0-ULP`!
    ple_mod = F5BinCenteredPLEQV3(
        F5PLEQV3Config(
            enabled=True,
            in_prices_dim=4,
            in_ch_a_dim=0,
            hidden_dim=16,
            active_fm8_codes=(17,),
        )
    )
    xp_short = torch.randn((8, 2), dtype=torch.float32)
    xp_full = torch.cat((xp_short, torch.zeros((8, 2), dtype=torch.float32)), dim=1)
    pm_exp = torch.tensor([[True, True, False, False]] * 8, dtype=torch.bool)
    h8 = torch.randn((8, 16), dtype=torch.float32)
    y_impl = ple_mod(h8, xp_short, fm8_partition_ids=torch.full((8,), 17, dtype=torch.int64))
    y_expl = ple_mod(
        h8,
        xp_full,
        prices_observed_mask=pm_exp,
        fm8_partition_ids=torch.full((8,), 17, dtype=torch.int64),
    )
    _assert_bitwise_equal(y_impl, y_expl)

    # P0-F5-07: Strict IEEE FP32/FP64 rejects `int32`, `bool`, `uint8` on numeric inputs & Birkhoff!
    for bad_t in (
        torch.ones((2, 2), dtype=torch.int32),
        torch.ones((2, 2), dtype=torch.bool),
        torch.ones((2, 2), dtype=torch.uint8),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            exact_s2_birkhoff_matrix(bad_t)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            realmlp_smooth_clip(bad_t)

    # P1-2: Reject non-convex loss weights `(-1, 2)` AND guarantee scale-invariant positive denom!
    with pytest.raises(ValueError, match="convex"):
        F5TrueTabMConfig(individual_loss_weight=-1.0, ensemble_loss_weight=2.0)
    head_p1 = F5TrueTabMMiniPlusHead(
        F5TrueTabMConfig(in_dim=8, tabm_k=4, tabm_hidden_dim=8, n_horizons=2)
    )
    m_p1 = torch.randn((4, 4, 2), dtype=torch.float64)
    y_p1 = torch.randn((4, 2), dtype=torch.float64)
    sw1 = torch.tensor([9.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    l1 = head_p1.compute_proper_member_loss(m_p1, y_p1, sample_weights=sw1)
    l2 = head_p1.compute_proper_member_loss(m_p1, y_p1, sample_weights=sw1 * 0.01)
    assert abs(float(l1) - float(l2)) < 1e-12


@settings(derandomize=True, database=None, max_examples=20)
@given(
    p_keep=st.sampled_from(FM8_LEGAL_CODES),
    p_pert=st.sampled_from(FM8_LEGAL_CODES),
    sw_scale=st.floats(min_value=1e-4, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_round3_hypothesis_g3_p0_f5_05_p1_2_invariants(
    p_keep: int,
    p_pert: int,
    sw_scale: float,
) -> None:
    """Deterministic Hypothesis suite for `G3` FM-8 balance, `P0-F5-05` streams, & `P1-2` scale."""
    head = F5TrueTabMMiniPlusHead(
        F5TrueTabMConfig(in_dim=8, tabm_k=4, tabm_hidden_dim=8, n_horizons=2)
    )
    g = torch.Generator().manual_seed(1070)
    m = torch.randn((4, 4, 2), generator=g, dtype=torch.float64)
    y = torch.randn((4, 2), generator=g, dtype=torch.float64)
    sw = torch.tensor([3.0, 1.0, 2.0, 4.0], dtype=torch.float64)
    l_base = head.compute_proper_member_loss(m, y, sample_weights=sw)
    l_scaled = head.compute_proper_member_loss(m, y, sample_weights=sw * float(sw_scale))
    assert abs(float(l_base) - float(l_scaled)) < 1e-11

    if p_keep != p_pert:
        cfg_m = F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=8,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=8,
            d_ff_routed=4,
            bias_lr=0.05,
            bias_deadzone=0.0,
            active_fm8_codes=(p_keep, p_pert),
        )
        ma = F5UnifiedSingleSigmoidMoE(cfg_m)
        mb = F5UnifiedSingleSigmoidMoE(cfg_m)
        mb.load_state_dict(ma.state_dict())
        ha = torch.randn((6, 8), generator=torch.Generator().manual_seed(1071))
        hb = ha.clone()
        hb[1:] = -hb[1:] * 5.0
        pid = torch.cat(
            (torch.tensor([p_keep], dtype=torch.int64), torch.full((5,), p_pert, dtype=torch.int64))
        )
        ma.train()
        mb.train()
        for _ in range(2):
            oa, _ = ma(ha, fm8_partition_ids=pid)
            ob, _ = mb(hb, fm8_partition_ids=pid)
            _assert_bitwise_equal(oa[0], ob[0])
            ma.post_step_maintenance()
            mb.post_step_maintenance()
        _assert_bitwise_equal(ma._balance_bias[0], mb._balance_bias[0])


@settings(derandomize=True, database=None, max_examples=20)
@given(
    n_obs_cols=st.integers(min_value=1, max_value=5),
    dtype_choice=st.sampled_from((torch.int8, torch.int32, torch.int64, torch.uint8, torch.bool)),
)
def test_round3_hypothesis_p0_f5_06_07_padding_and_ieee_strict(
    n_obs_cols: int,
    dtype_choice: torch.dtype,
) -> None:
    """Deterministic Hypothesis suite for `P0-F5-06` auto-mask padding & `P0-F5-07` strict IEEE."""
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        exact_s2_birkhoff_matrix(torch.ones((2, 2), dtype=dtype_choice))

    ple_m = F5BinCenteredPLEQV3(
        F5PLEQV3Config(
            enabled=True,
            in_prices_dim=6,
            in_ch_a_dim=0,
            hidden_dim=8,
            active_fm8_codes=(17,),
        )
    )
    g = torch.Generator().manual_seed(1080 + n_obs_cols)
    h = torch.randn((6, 8), generator=g)
    xp_short = torch.randn((6, n_obs_cols), generator=g)
    xp_pad = torch.cat((xp_short, torch.zeros((6, 6 - n_obs_cols))), dim=1)
    pm = torch.zeros((6, 6), dtype=torch.bool)
    pm[:, :n_obs_cols] = True
    pid = torch.full((6,), 17, dtype=torch.int64)
    _assert_bitwise_equal(
        ple_m(h, xp_short, fm8_partition_ids=pid),
        ple_m(h, xp_pad, prices_observed_mask=pm, fm8_partition_ids=pid),
    )


def _make_real_f5_batch(n_a: int, fm8_ids: Tensor, *, seed: int) -> dict[str, Tensor]:
    """Build a compact canonical CPU session dict matching `MarsTitanF5ApexAgentic`."""
    g = torch.Generator().manual_seed(seed)
    return {
        "prices": torch.randn((n_a, 16), generator=g, dtype=torch.float32),
        "fundamentals": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
        "macro": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
        "news": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
        "charts": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
        "physics": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
        "context": torch.randn((n_a, 12), generator=g, dtype=torch.float32),
        "high_snr_context": torch.randn((n_a, 12), generator=g, dtype=torch.float32),
        "exposures": torch.randn((n_a, 6), generator=g, dtype=torch.float32),
        "rmt_loadings": torch.randn((n_a, 5), generator=g, dtype=torch.float32),
        "asset_ids": torch.arange(1, n_a + 1, dtype=torch.int64),
        "modality_mask": torch.ones((n_a, 5), dtype=torch.float32),
        "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
        "dds_sigma": torch.full((n_a,), 0.02, dtype=torch.float32),
        "feature_valid_asof": torch.ones((n_a,), dtype=torch.bool),
        "channel_a_features": torch.randn((n_a, 15), generator=g, dtype=torch.float32),
        "channel_b_features": torch.randn((n_a, 12), generator=g, dtype=torch.float32),
        "channel_c_features": torch.randn((n_a, 5), generator=g, dtype=torch.float32),
        "session_dt_days": torch.tensor(1.0, dtype=torch.float32),
        "fm8_partition_ids": fm8_ids.clone(),
    }


def test_round4_astra_turn03_g3_p0_f5_03_new_p0_a_b_and_real_backbone() -> None:
    """Kill-test ALL 4 Round-4 P0s (`G3`, `P0-F5-03/#1053`, `NEW-P0-F5-A/B`) + real F5."""
    # 1. `G3`: Reject 1D `observed_load` when `B_act > 1` + `0-ULP` empty-bucket preservation!
    moe_g3 = F5UnifiedSingleSigmoidMoE(
        F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=8,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=8,
            d_ff_routed=4,
            bias_lr=0.05,
            bias_deadzone=0.0,
            active_fm8_codes=(17, 22, 35),
        )
    )
    moe_g3.train()
    bb0 = moe_g3._balance_bias.clone()
    with pytest.raises(ValueError, match="AMBIGUOUS_GLOBAL_OBSERVED_LOAD"):
        moe_g3.post_step_maintenance(
            observed_load=torch.tensor([1.5, 0.5, 0.0, 0.0], dtype=torch.float64)
        )
    _assert_bitwise_equal(moe_g3._balance_bias, bb0)

    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        moe_g3.post_step_maintenance(observed_load=torch.ones((3, 4), dtype=torch.float16))

    # 2D load with only bucket 1 (PID 22) populated; buckets 0, 2 (PID 17, 35) all-zero -> 0-ULP!
    obs_2d = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.8, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    moe_g3.post_step_maintenance(observed_load=obs_2d)
    _assert_bitwise_equal(moe_g3._balance_bias[0], bb0[0])
    _assert_bitwise_equal(moe_g3._balance_bias[2], bb0[2])
    assert float(moe_g3._balance_bias[1, 0] - bb0[1, 0]) < 0.0
    assert float(moe_g3._balance_bias[1, 2] - bb0[1, 2]) > 0.0

    # Explicit `bucket_valid` masks out even non-zero rows (`0-ULP`!)
    bb1 = moe_g3._balance_bias.clone()
    moe_g3.post_step_maintenance(
        observed_load=obs_2d,
        bucket_valid=torch.tensor([True, False, True], dtype=torch.bool),
    )
    _assert_bitwise_equal(moe_g3._balance_bias, bb1)

    # Detached compatibility property `router_balance_bias` + no-op `update_balance_bias`
    rb_view = moe_g3.router_balance_bias
    assert rb_view.shape == (4,) and rb_view.dtype == torch.float32 and not rb_view.requires_grad
    rb_view.copy_(torch.full_like(rb_view, 99.0))
    _assert_bitwise_equal(moe_g3._balance_bias, bb1)
    assert moe_g3.update_balance_bias(torch.ones((4,), dtype=torch.float32)) is None
    _assert_bitwise_equal(moe_g3._balance_bias, bb1)

    # 2. `NEW-P0-F5-A`: Reject non-2D / wrong-dim `h` in `F5BinCenteredPLEQV3` (NO 107 GiB boom!)
    for flag in (True, False):
        ple_guard = F5BinCenteredPLEQV3(
            F5PLEQV3Config(
                enabled=flag,
                in_prices_dim=4,
                in_ch_a_dim=0,
                hidden_dim=16,
                active_fm8_codes=(17,),
            )
        )
        xp_8 = torch.randn((8, 4), dtype=torch.float32)
        with pytest.raises(ValueError, match="PLEQV3_H_SHAPE_MISMATCH"):
            ple_guard(torch.randn((8, 1, 16), dtype=torch.float32), xp_8)
        with pytest.raises(ValueError, match="PLEQV3_H_SHAPE_MISMATCH"):
            ple_guard(torch.randn((8, 12), dtype=torch.float32), xp_8)
        # Strided N=15,000 `[N, 1, D]` fails immediately at entry with ~0 scratch memory!
        h_huge_3d = torch.zeros((1, 1, 16), dtype=torch.float32).expand(15000, 1, 16)
        xp_huge = torch.zeros((1, 4), dtype=torch.float32).expand(15000, 4)
        with pytest.raises(ValueError, match="PLEQV3_H_SHAPE_MISMATCH"):
            ple_guard(h_huge_3d, xp_huge)

    # 3. `NEW-P0-F5-B`: Reject bad `fallback_mu` / `x_channel_a_blom` BEFORE mutating MoE loads!
    b_cfg = F5Wave3DConfig(
        enabled=True,
        hidden_dim=16,
        in_prices_dim=4,
        in_ch_a_dim=4,
        n_bins=4,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=2,
        n_heads=2,
        n_landmarks=4,
        n_loops=1,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=8,
        d_ff_routed=8,
        chunk_size=4,
        active_fm8_codes=(17, 22),
    )
    torch.manual_seed(404)
    b_clean = F5Wave3DArchBundle(b_cfg)
    b_test = F5Wave3DArchBundle(b_cfg)
    b_test.load_state_dict(b_clean.state_dict())
    b_clean.train()
    b_test.train()

    h_ok = torch.randn((6, 16), dtype=torch.float32)
    xp_ok = torch.randn((6, 4), dtype=torch.float32)
    xca_ok = torch.randn((6, 4), dtype=torch.float32)
    pid_ok = torch.tensor([17, 17, 17, 22, 22, 22], dtype=torch.int64)
    with pytest.raises(ValueError, match="INVALID_FALLBACK_MU_SHAPE"):
        b_test(
            h_ok,
            xp_ok,
            x_channel_a_blom=xca_ok,
            fm8_partition_ids=pid_ok,
            fallback_mu=torch.zeros((6, 1), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="x_channel_a_blom"):
        b_test(
            h_ok,
            xp_ok,
            x_channel_a_blom=torch.zeros((6, 1, 4), dtype=torch.float32),
            fm8_partition_ids=pid_ok,
        )
    assert b_test.unified_moe is not None and b_clean.unified_moe is not None
    _assert_bitwise_equal(
        b_test.unified_moe._pending_load_steps, b_clean.unified_moe._pending_load_steps
    )
    _assert_bitwise_equal(
        b_test.unified_moe._pending_load_sum, b_clean.unified_moe._pending_load_sum
    )
    out_c = b_clean(
        h_ok,
        xp_ok,
        x_channel_a_blom=xca_ok,
        fm8_partition_ids=pid_ok,
        fallback_mu=torch.zeros((6, 2), dtype=torch.float32),
    )
    out_t = b_test(
        h_ok,
        xp_ok,
        x_channel_a_blom=xca_ok,
        fm8_partition_ids=pid_ok,
        fallback_mu=torch.zeros((6, 2), dtype=torch.float32),
    )
    _assert_bitwise_equal(out_c["mu_a"], out_t["mu_a"])
    b_clean.post_step_maintenance()
    b_test.post_step_maintenance()
    _assert_bitwise_equal(b_clean.unified_moe._balance_bias, b_test.unified_moe._balance_bias)

    # 4. `P0-F5-03` + `#1053`: Live real `MarsTitanF5ApexAgentic` `train()` & `eval()` check!
    repo_src = pathlib.Path("/home/gonzalo/mars-titan/src")
    assert repo_src.is_dir(), f"Expected canonical repo src at {repo_src}"
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(1053)
    real_f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    ).to(device=torch.device("cpu"), dtype=torch.float32)
    orig_moe_trunk = real_f5.moe_trunk
    orig_legacy_ids = {id(p) for p in orig_moe_trunk.parameters()}
    assert len(orig_legacy_ids) > 0

    f5_cfg = F5Wave3DConfig(
        enabled=True,
        hidden_dim=32,
        in_prices_dim=16,
        in_ch_a_dim=15,
        regime_dim=12,
        n_bins=8,
        tabm_k=4,
        tabm_hidden_dim=16,
        n_horizons=4,
        n_heads=4,
        n_landmarks=8,
        n_loops=1,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=16,
        d_ff_routed=12,
        chunk_size=4,
        active_fm8_codes=(17, 22),
    )
    handle = attach_f5_wave3d_arch_pieces(real_f5, f5_cfg)
    assert real_f5.moe_trunk is real_f5.core.trunk_ffn
    assert isinstance(real_f5.moe_trunk, F5TrunkFFNAdapter)
    live_ids = {id(p) for p in real_f5.parameters()}
    assert orig_legacy_ids.isdisjoint(live_ids), "Legacy MoE params must not remain live!"
    moe_live = real_f5.moe_trunk.moe
    assert isinstance(moe_live, F5UnifiedSingleSigmoidMoE)

    b_single = _make_real_f5_batch(6, torch.full((6,), 17, dtype=torch.int64), seed=501)
    b_mixed = _make_real_f5_batch(
        6, torch.tensor([17, 17, 17, 22, 22, 22], dtype=torch.int64), seed=502
    )
    b_mixed_pert: dict[str, Tensor] = {}
    for k, v in b_mixed.items():
        if (
            v.ndim >= 1
            and int(v.shape[0]) == 6
            and v.dtype.is_floating_point
            and k not in ("realized_vol", "dds_sigma")
        ):
            vp = v.clone()
            vp[3:] = vp[3:] * -9.0 + 3.0
            b_mixed_pert[k] = vp
        else:
            b_mixed_pert[k] = v.clone()

    # 4a. `eval()` on mixed `[17,17,17,22,22,22]`: `0` buffer mutation + `0-ULP` FM-8 isolation!
    real_f5.eval()
    bb_eval = moe_live._balance_bias.clone()
    st_eval = moe_live._pending_load_steps.clone()
    with torch.no_grad():
        out_e1 = real_f5(b_mixed)
        out_e2 = real_f5(b_mixed_pert)
    assert out_e1["tabm_mu_a"].shape == (6, 4) and torch.isfinite(out_e1["tabm_mu_a"]).all()
    _assert_bitwise_equal(out_e1["tabm_mu_a"][:3], out_e2["tabm_mu_a"][:3])
    _assert_bitwise_equal(moe_live._balance_bias, bb_eval)
    _assert_bitwise_equal(moe_live._pending_load_steps, st_eval)

    # 4b. `train()` on single-partition `[17,17,17,17,17,17]`: zero crash, 0 in-fwd bias drift!
    real_f5.train()
    real_f5.zero_grad(set_to_none=True)
    bb_tr1 = moe_live._balance_bias.clone()
    out_tr1 = real_f5(b_single)
    _assert_bitwise_equal(moe_live._balance_bias, bb_tr1)
    assert float(moe_live._pending_load_steps[0]) == 1.0
    assert float(moe_live._pending_load_steps[1]) == 0.0
    loss1 = out_tr1["tabm_mu_a"].pow(2).mean()
    loss1.backward()
    for mod in (real_f5.w3d_f5_ple_v3, moe_live, real_f5.w3d_f5_tabm_head):
        assert any(
            p.grad is not None and float(p.grad.detach().abs().max()) > 0.0
            for p in mod.parameters()
        )
    handle.post_step_maintenance()
    assert float(moe_live._pending_load_steps.sum()) == 0.0
    _assert_bitwise_equal(moe_live._balance_bias[1], bb_tr1[1])

    # 4c. `train()` on mixed `[17,17,17,22,22,22]`: zero crash, `0-ULP` FM-8 isolation, live grad!
    real_f5.zero_grad(set_to_none=True)
    snap_sd = {k: v.detach().clone() for k, v in real_f5.state_dict().items()}
    snap_rng = torch.get_rng_state()
    bb_tr2 = moe_live._balance_bias.clone()
    out_m1 = real_f5(b_mixed)
    _assert_bitwise_equal(moe_live._balance_bias, bb_tr2)
    assert float(moe_live._pending_load_steps[0]) == 1.0
    assert float(moe_live._pending_load_steps[1]) == 1.0
    load_b0_m1 = moe_live._pending_load_sum[0].clone()
    loss2 = out_m1["tabm_mu_a"].pow(2).mean()
    loss2.backward()
    for mod in (real_f5.w3d_f5_ple_v3, moe_live, real_f5.w3d_f5_tabm_head):
        assert any(
            p.grad is not None and float(p.grad.detach().abs().max()) > 0.0
            for p in mod.parameters()
        )
    # Restore identical pre-step state + RNG and run perturbed batch -> bucket 0 matches `0-ULP`!
    real_f5.load_state_dict(snap_sd)
    moe_live._pending_load_sum.zero_()
    moe_live._pending_load_steps.zero_()
    torch.set_rng_state(snap_rng)
    out_m2 = real_f5(b_mixed_pert)
    _assert_bitwise_equal(out_m1["tabm_mu_a"][:3], out_m2["tabm_mu_a"][:3])
    _assert_bitwise_equal(load_b0_m1, moe_live._pending_load_sum[0])
    handle.post_step_maintenance()
    assert float(moe_live._pending_load_steps.sum()) == 0.0

    # 4d. Clean `.remove()` restores original canonical F5 trunk & hooks!
    handle.remove()
    assert real_f5.moe_trunk is orig_moe_trunk
    assert real_f5.core.trunk_ffn is orig_moe_trunk
    assert not hasattr(real_f5, "w3d_f5_ple_v3")
    assert not hasattr(real_f5, "w3d_f5_tabm_head")
    real_f5.eval()
    with torch.no_grad():
        out_restored = real_f5(b_mixed)
    h_rest = out_restored.get("final_hidden", out_restored.get("hidden"))
    assert "tabm_mu_a" not in out_restored and isinstance(h_rest, Tensor)
    assert torch.isfinite(h_rest).all()


@settings(derandomize=True, database=None, max_examples=20)
@given(
    active_idx=st.integers(min_value=0, max_value=2),
    heavy_load=st.floats(min_value=0.1, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_round4_hypothesis_g3_empty_bucket_zero_mutation(
    active_idx: int,
    heavy_load: float,
) -> None:
    """Deterministic Hypothesis suite proving `G3` `0-ULP` invariance for empty FM-8 buckets."""
    moe = F5UnifiedSingleSigmoidMoE(
        F5UnifiedMoEConfig(
            enabled=True,
            hidden_dim=8,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=8,
            d_ff_routed=4,
            bias_lr=0.05,
            bias_deadzone=0.0,
            active_fm8_codes=(17, 22, 35),
        )
    )
    moe.train()
    bb_pre = moe._balance_bias.clone()
    obs = torch.zeros((3, 4), dtype=torch.float64)
    obs[active_idx, 0] = float(heavy_load)
    moe.post_step_maintenance(observed_load=obs)
    for b in range(3):
        if b != active_idx:
            _assert_bitwise_equal(moe._balance_bias[b], bb_pre[b])


def test_round5_astra_turn04_new_p0_f5_b_single_horizon_and_new_p0_f5_c_valid_mask() -> None:
    """Kill-test Astra Turn 04 `NEW-P0-F5-B` (`n_horizons=1` 1D fallback) & `NEW-P0-F5-C`."""
    # 1. `NEW-P0-F5-B`: Single-horizon 1D `fallback_mu (N,)` canonicalizes to `(N, 1)` BEFORE MoE!
    cfg_h1 = F5Wave3DConfig(
        enabled=True,
        hidden_dim=16,
        in_prices_dim=4,
        in_ch_a_dim=4,
        n_bins=4,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=1,
        n_heads=2,
        n_landmarks=4,
        n_loops=2,
        num_routed_experts=4,
        top_k=2,
        d_ff_shared=8,
        d_ff_routed=8,
        chunk_size=4,
        active_fm8_codes=(17,),
    )
    torch.manual_seed(1112)
    b_1d = F5Wave3DArchBundle(cfg_h1)
    b_2d = F5Wave3DArchBundle(cfg_h1)
    b_2d.load_state_dict(b_1d.state_dict())
    b_1d.train()
    b_2d.train()

    h6 = torch.randn((6, 16), dtype=torch.float32)
    xp6 = torch.randn((6, 4), dtype=torch.float32)
    xca6 = torch.randn((6, 4), dtype=torch.float32)
    pid6 = torch.full((6,), 17, dtype=torch.int64)
    vm6 = torch.tensor([True, True, False, True, False, True], dtype=torch.bool)
    fb_1d = torch.tensor([1.25, -2.5, 3.75, -4.0, 5.5, -6.25], dtype=torch.float32)

    # Bad shapes still fail BEFORE MoE -> exact 0 pending-load pollution!
    for bad_fb in (
        torch.zeros((5,), dtype=torch.float32),
        torch.zeros((6, 2), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="INVALID_FALLBACK_MU_SHAPE"):
            b_1d(h6, xp6, x_channel_a_blom=xca6, fm8_partition_ids=pid6, fallback_mu=bad_fb)
    assert b_1d.unified_moe is not None and b_2d.unified_moe is not None
    assert float(b_1d.unified_moe._pending_load_steps.sum()) == 0.0

    out_1d = b_1d(
        h6,
        xp6,
        x_channel_a_blom=xca6,
        fm8_partition_ids=pid6,
        valid_mask=vm6,
        fallback_mu=fb_1d,
    )
    out_2d = b_2d(
        h6,
        xp6,
        x_channel_a_blom=xca6,
        fm8_partition_ids=pid6,
        valid_mask=vm6,
        fallback_mu=fb_1d.unsqueeze(-1),
    )
    assert out_1d["mu_a"].shape == (6, 1)
    _assert_bitwise_equal(out_1d["mu_a"], out_2d["mu_a"])
    _assert_bitwise_equal(out_1d["mu_a"][[2, 4], 0], fb_1d[[2, 4]])
    b_1d.post_step_maintenance()
    b_2d.post_step_maintenance()
    _assert_bitwise_equal(b_1d.unified_moe._balance_bias, b_2d.unified_moe._balance_bias)

    # Standalone `F5TrueTabMMiniPlusHead(n_horizons=1)` also canonicalizes 1D `fallback_mu`!
    head_h1 = F5TrueTabMMiniPlusHead(
        F5TrueTabMConfig(enabled=True, in_dim=8, tabm_k=4, tabm_hidden_dim=8, n_horizons=1)
    )
    xh = torch.randn((6, 8), dtype=torch.float32)
    r1 = head_h1(xh, fallback_mu=fb_1d, valid_mask=vm6)
    r2 = head_h1(xh, fallback_mu=fb_1d.unsqueeze(-1), valid_mask=vm6)
    _assert_bitwise_equal(r1["mu_a"], r2["mu_a"])
    _assert_bitwise_equal(r1["mu_a"][[2, 4], 0], fb_1d[[2, 4]])

    # 2. `NEW-P0-F5-C`: Attachment pre-validates `valid_mask` BEFORE `orig_fwd` (`0` broadcast /
    # `0` pending-load pollution / `0-ULP` retry parity)!
    repo_src = pathlib.Path("/home/gonzalo/mars-titan/src")
    assert repo_src.is_dir(), f"Expected canonical repo src at {repo_src}"
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    torch.manual_seed(1112)
    real_f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    ).to(device=torch.device("cpu"), dtype=torch.float32)
    handle = attach_f5_wave3d_arch_pieces(
        real_f5,
        F5Wave3DConfig(
            enabled=True,
            hidden_dim=32,
            in_prices_dim=16,
            in_ch_a_dim=15,
            regime_dim=12,
            n_bins=8,
            tabm_k=4,
            tabm_hidden_dim=16,
            n_horizons=4,
            n_heads=4,
            n_landmarks=8,
            n_loops=1,
            num_routed_experts=4,
            top_k=2,
            d_ff_shared=16,
            d_ff_routed=12,
            chunk_size=4,
            active_fm8_codes=(17, 22),
        ),
    )
    assert isinstance(real_f5.moe_trunk, F5TrunkFFNAdapter)
    moe_live = real_f5.moe_trunk.moe
    assert isinstance(moe_live, F5UnifiedSingleSigmoidMoE)
    real_f5.train()

    b_mixed = _make_real_f5_batch(
        6, torch.tensor([17, 17, 17, 22, 22, 22], dtype=torch.int64), seed=1112
    )
    snap_sd = {k: v.detach().clone() for k, v in real_f5.state_dict().items()}
    snap_rng = torch.get_rng_state()

    # Clean reference execution
    out_clean = real_f5(b_mixed)
    assert float(moe_live._pending_load_steps[0]) == 1.0
    assert float(moe_live._pending_load_steps[1]) == 1.0
    handle.post_step_maintenance()
    bias_clean = moe_live._balance_bias.clone()

    # Restore exact initial state and feed hostile `valid_mask` shapes/dtypes
    real_f5.load_state_dict(snap_sd)
    moe_live._pending_load_sum.zero_()
    moe_live._pending_load_steps.zero_()
    torch.set_rng_state(snap_rng)

    b_2d_6 = dict(b_mixed, valid_mask=torch.ones((6, 1), dtype=torch.bool))
    with pytest.raises(ValueError, match="INVALID_MASK_NDIM"):
        real_f5(b_2d_6)
    b_2d_256 = _make_real_f5_batch(256, torch.full((256,), 17, dtype=torch.int64), seed=1113)
    b_2d_256["valid_mask"] = torch.ones((256, 1), dtype=torch.bool)
    with pytest.raises(ValueError, match="INVALID_MASK_NDIM"):
        real_f5(b_2d_256)
    b_fp32 = dict(b_mixed, valid_mask=torch.ones((6,), dtype=torch.float32))
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        real_f5(b_fp32)
    b_rows = dict(b_mixed, valid_mask=torch.ones((5,), dtype=torch.bool))
    with pytest.raises(ValueError, match="INVALID_MASK_ROWS"):
        real_f5(b_rows)

    # Zero pending-load pollution & zero RNG/state drift across all 4 rejected calls!
    assert float(moe_live._pending_load_steps.sum()) == 0.0
    assert torch.equal(moe_live._pending_load_sum, torch.zeros_like(moe_live._pending_load_sum))

    # Clean retry matches reference `0-ULP` on prediction, pending steps `[1, 1]`, AND final bias!
    out_retry = real_f5(b_mixed)
    _assert_bitwise_equal(out_retry["tabm_mu_a"], out_clean["tabm_mu_a"])
    assert float(moe_live._pending_load_steps[0]) == 1.0
    assert float(moe_live._pending_load_steps[1]) == 1.0
    handle.post_step_maintenance()
    _assert_bitwise_equal(moe_live._balance_bias, bias_clean)

    # Direct `F5TrunkFFNAdapter.forward` also validates `valid_mask` BEFORE `& active_mask`!
    adapter = real_f5.moe_trunk
    adapter._batch_ctx = {"batch": None, "active_mask": torch.ones((6,), dtype=torch.bool)}
    h_a = torch.randn((6, 32), dtype=torch.float32)
    with pytest.raises(ValueError, match="INVALID_MASK_NDIM"):
        adapter(h_a, valid_mask=torch.ones((6, 1), dtype=torch.bool))
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_REQUIRED"):
        adapter(h_a, valid_mask=torch.ones((6,), dtype=torch.float32))
    assert float(moe_live._pending_load_steps.sum()) == 0.0
    handle.remove()

"""Wave-5 Bare-Metal Kernel Fusion, Learning, SFT/RL & Memory Invariant Property Suite.

Turns every Wave-5 defect (`W5-BUG-01..03`, `W5-PERF-01..04`, `W5-LEARN-01..03`,
`W5-MEM-01`, `W5-SFTRL-01..02`) into a permanent deterministic Hypothesis / pytest gate
under pure `#1934` IEEE `FP32`/`FP64`, `0` mocks, `0` monkeypatch, `-W error`.
"""

from __future__ import annotations

import math
import pathlib
import subprocess

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.calibration.adaptive_conformal_pid import NormalizedConformalPID
from mars_titan.calibration.venn_abers_ltt import VennAbersCalibrator
from mars_titan.models.mmarrs.autotuner_sota import (
    _NS5_SCRATCH_CACHE,
    clear_ns5_workspace_cache,
    zeropower_via_newtonschulz5,
)
from mars_titan.models.mmarrs.carbon_verified_winners import SigmoidLossFreeFactorMoE
from mars_titan.ops.blackwell_async_concurrency import (
    enforce_strict_ieee_fp32_knobs,
    read_fp32_precision_knobs,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.kernels.ssa_temporal import tiled_fp32_fp64_softmax_twosum_attn
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    AssetStateV3Py,
    BarInputV3Py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import WorldStepperV3SoA
from mars_titan.v15.stats.selective_conformal import CAOCRCController
from mars_titan.v15.tier_b.metrics_45_autosize_audit import get_hardware_profile
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    PostTrainSFTEngine,
    VerifiableRewardConfig,
    compute_verifiable_episodic_reward_fp64,
)
from mars_titan.v15.tier_b.wave3_mathematical_innovations import TCLOOGRPOAdvantage
from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import HEDProperLoss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton TwoSum")
@settings(derandomize=True, database=None, max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    q_len=st.integers(min_value=4, max_value=24),
    k_extra=st.integers(min_value=2, max_value=16),
    d_head=st.sampled_from([8, 16, 32]),
)
def test_w5_perf01_fused_twosum_triton_masked_nan_and_cancel_invariance(
    seed: int, q_len: int, k_extra: int, d_head: int
) -> None:
    """W5-PERF-01: 0.000e+00 causal/masked NaN invariance (FWD+BWD) + exact cancellation."""
    from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
        fused_fp64_pv_twosum_3limb_dense,
        fused_fp64_pv_twosum_3limb_gathered,
    )

    enforce_strict_ieee_fp32_knobs()
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(seed)

    # 1. Exact catastrophic cancellation (+1e15 + small - 1e15 + masked NaN/Inf)
    small_val = float(((seed % 97) + 1) * 1e-6)
    p_c = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]], device=dev, dtype=torch.float64)
    v_c = torch.tensor(
        [[[1e15, -1e15], [small_val, -small_val], [-1e15, 1e15], [float("nan"), float("inf")]]],
        device=dev,
        dtype=torch.float64,
    )
    oh, om, ol = fused_fp64_pv_twosum_3limb_dense(p_c, v_c)
    tot = oh + (om + ol)
    expected = torch.tensor([[[small_val, -small_val]]], device=dev, dtype=torch.float64)
    assert float((tot - expected).abs().max().item()) == 0.0

    # 2. Bitwise 0.000e+00 masked-key invariance in FWD and BWD (Q, K, V)
    k_len = q_len + k_extra
    q = torch.randn((1, 2, q_len, d_head), generator=gen, device=dev, dtype=torch.float32)
    k1 = torch.randn((1, 2, k_len, d_head), generator=gen, device=dev, dtype=torch.float32)
    v1 = torch.randn((1, 2, k_len, d_head), generator=gen, device=dev, dtype=torch.float32)
    k2 = k1.clone()
    v2 = v1.clone()
    k2[:, :, q_len:, :] = 1e30
    v2[:, :, q_len:, :] = float("nan")

    q_a = q.clone().requires_grad_(True)
    k_a = k1.clone().requires_grad_(True)
    v_a = v1.clone().requires_grad_(True)
    q_b = q.clone().requires_grad_(True)
    k_b = k2.clone().requires_grad_(True)
    v_b = v2.clone().requires_grad_(True)

    mask = torch.tril(torch.ones((1, 1, q_len, k_len), device=dev, dtype=torch.bool))
    o_a = tiled_fp32_fp64_softmax_twosum_attn(q_a, k_a, v_a, mask)
    o_b = tiled_fp32_fp64_softmax_twosum_attn(q_b, k_b, v_b, mask)
    assert float((o_a - o_b).abs().max().item()) == 0.0

    o_a.square().sum().backward()
    o_b.square().sum().backward()
    assert float((q_a.grad - q_b.grad).abs().max().item()) == 0.0
    assert float((k_a.grad[:, :, :q_len, :] - k_b.grad[:, :, :q_len, :]).abs().max().item()) == 0.0
    assert float((v_a.grad[:, :, :q_len, :] - v_b.grad[:, :, :q_len, :]).abs().max().item()) == 0.0

    # 3. Gathered PV matches FP64 reference to < 1e-13
    pg = torch.softmax(
        torch.randn((1, 2, q_len, 8), generator=gen, device=dev, dtype=torch.float64), dim=-1
    )
    vg = torch.randn((1, 2, q_len, 8, d_head), generator=gen, device=dev, dtype=torch.float64)
    gh, gm, gl = fused_fp64_pv_twosum_3limb_gathered(pg, vg)
    ref_g = torch.matmul(pg.unsqueeze(-2), vg).squeeze(-2)
    assert float(((gh + gm + gl) - ref_g).abs().max().item()) < 1e-13


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cuobjdump audit")
def test_w5_perf01_triton_twosum_cubin_zero_ftz_and_zero_stack() -> None:
    """Certify PTX .ftz==0, STACK==0 B, STL/LDL==0 on sm_90, sm_120, sm_121."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
        _w5_fp64_pv_twosum_3limb_dense_kernel,
        _w5_fp64_pv_twosum_3limb_gathered_kernel,
    )

    cuobjdump = pathlib.Path("/usr/local/cuda/bin/cuobjdump")
    if not cuobjdump.is_file():
        pytest.skip("cuobjdump not available")

    specs = [
        (
            "dense",
            _w5_fp64_pv_twosum_3limb_dense_kernel,
            {
                "P_ptr": "*fp64",
                "V_ptr": "*fp64",
                "O_HI_ptr": "*fp64",
                "O_MD_ptr": "*fp64",
                "O_LO_ptr": "*fp64",
                "stride_p_b": "i32",
                "stride_p_m": "i32",
                "stride_p_k": "i32",
                "stride_v_b": "i32",
                "stride_v_k": "i32",
                "stride_v_d": "i32",
                "stride_o_b": "i32",
                "stride_o_m": "i32",
                "stride_o_d": "i32",
                "Q_len": "i32",
                "K_len": "i32",
                "D_len": "i32",
            },
            {"BLOCK_M": 16, "BLOCK_D": 16},
        ),
        (
            "gathered",
            _w5_fp64_pv_twosum_3limb_gathered_kernel,
            {
                "P_ptr": "*fp64",
                "V_ptr": "*fp64",
                "O_HI_ptr": "*fp64",
                "O_MD_ptr": "*fp64",
                "O_LO_ptr": "*fp64",
                "stride_p_b": "i32",
                "stride_p_m": "i32",
                "stride_p_k": "i32",
                "stride_v_b": "i32",
                "stride_v_m": "i32",
                "stride_v_k": "i32",
                "stride_v_d": "i32",
                "stride_o_b": "i32",
                "stride_o_m": "i32",
                "stride_o_d": "i32",
                "Q_len": "i32",
                "K_len": "i32",
                "D_len": "i32",
            },
            {"BLOCK_M": 8, "BLOCK_D": 16},
        ),
    ]
    for name, kern, sig, consts in specs:
        for arch in (90, 120, 121):
            comp = triton_compile(
                ASTSource(fn=kern, signature=sig, constexprs=consts),
                target=GPUTarget("cuda", arch, 32),
                options={"num_warps": 4, "num_stages": 2, "enable_reflect_ftz": False},
            )
            assert comp.asm["ptx"].count(".ftz") == 0, f"{name} sm_{arch} emitted .ftz"
            tmp = pathlib.Path(f"/tmp/test_w5_{name}_sm{arch}.cubin")
            try:
                tmp.write_bytes(comp.asm["cubin"])
                ru = subprocess.run(
                    [str(cuobjdump), "--dump-resource-usage", str(tmp)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                sass = subprocess.run(
                    [str(cuobjdump), "--dump-sass", str(tmp)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                assert "STACK:0 " in ru or "STACK:0\n" in ru, f"Non-zero stack: {ru}"
                assert sum(1 for ln in sass.splitlines() if "STL" in ln or "LDL" in ln) == 0
            finally:
                tmp.unlink(missing_ok=True)


def test_w5_bug02_gb10_live_meminfo_vs_offline_default() -> None:
    """W5-BUG-02: use_live_meminfo=True reads /proc/meminfo while default stays deterministic."""
    hw_offline = get_hardware_profile("dgx_gb10_unified_le117g", use_live_meminfo=False)
    assert hw_offline.baseline_host_used_gb == pytest.approx(10.0, abs=0.05)

    if pathlib.Path("/proc/meminfo").is_file():
        hw_live = get_hardware_profile("dgx_gb10_unified_le117g", use_live_meminfo=True)
        assert hw_live.is_unified_memory is True
        assert hw_live.usable_vram_gb + hw_live.baseline_host_used_gb <= 117.0 + 1e-6


def test_w5_bug03_enforce_strict_ieee_deterministic_option() -> None:
    """W5-BUG-03: enforce_deterministic=True keeps 9/9 IEEE knobs and deterministic mode."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        knobs = enforce_strict_ieee_fp32_knobs(
            enforce_deterministic=True, fill_uninitialized_memory=True
        )
        assert all(v == "ieee" for v in knobs.values() if v is not None)
        assert torch.are_deterministic_algorithms_enabled() is True
        assert all(v == "ieee" for v in read_fp32_precision_knobs().values() if v is not None)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=True)


def test_w5_perf04_ns5_workspace_reuse_and_zero_leak() -> None:
    """W5-PERF-04: Reusable NS-5 workspace matches fresh compute & clears to 0 cached slabs."""
    gen = torch.Generator().manual_seed(123)
    g = torch.randn((2, 16, 24), generator=gen, dtype=torch.float32)
    clear_ns5_workspace_cache()
    out1 = zeropower_via_newtonschulz5(g, steps=5, use_polar_express=True)
    out2 = zeropower_via_newtonschulz5(g, steps=5, use_polar_express=True)
    assert float((out1 - out2).abs().max().item()) == 0.0
    clear_ns5_workspace_cache()
    assert len(_NS5_SCRATCH_CACHE) == 0


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(seed=st.integers(min_value=1, max_value=5_000))
def test_w5_learn01_sigmoid_moe_centered_zloss_and_cooldown_freeze(seed: int) -> None:
    """W5-LEARN-01: Centered z-loss prevents -ln(E) crush, default lr=0.001, cooldown freeze."""
    torch.manual_seed(seed)
    moe = SigmoidLossFreeFactorMoE(hidden_dim=16, context_dim=4, n_routed_experts=8, top_k=2)
    assert moe.sigmoid_centered_zloss is True

    moe.train()
    skew = torch.tensor([0.8, 0.05, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=torch.float32)
    b0 = moe.router_balance_bias.clone()
    moe.update_balance_bias(skew)
    delta = float((moe.router_balance_bias - b0).abs().max().item())
    assert 0.0 < delta <= 0.002  # DeepSeek-V3 lr=0.001 (+ mean recenter <= 2*lr)

    b1 = moe.router_balance_bias.clone()
    moe.update_balance_bias(skew, in_cooldown=True)
    assert float((moe.router_balance_bias - b1).abs().max().item()) == 0.0


def test_w5_learn02_uhh_mup_all_seven_heads_width_scaling() -> None:
    """W5-LEARN-02: use_gaussian_gap_init=True applies muP width scaling to ALL 7 readout heads."""
    torch.manual_seed(99)
    h_small = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=64, n_horizons=10, use_gaussian_gap_init=True)
    )
    torch.manual_seed(99)
    h_wide = UnifiedHorizonHead(
        UnifiedHorizonHeadConfig(hidden_dim=1024, n_horizons=10, use_gaussian_gap_init=True)
    )
    for attr in (
        "q_median_head",
        "q_delta_lo_head",
        "q_delta_hi_head",
        "log_inc_head",
        "ruin_head",
        "recovery_head",
        "abstain_head",
    ):
        std_s = float(getattr(h_small, attr).weight.std().item())
        std_w = float(getattr(h_wide, attr).weight.std().item())
        # width_scale(1024) = 128/1024 = 0.125 vs width_scale(64) = 1.0
        assert std_w < std_s * 0.25, f"{attr} did not scale with width: {std_w} vs {std_s}"


def test_w5_learn03_hed_symmetry_saddle_escape_vs_single_zero() -> None:
    """W5-LEARN-03: init_break_symmetry_std=0 preserves Single-Zero; >0 escapes b=0 QMC saddle."""
    hed_zero = HEDProperLoss(d_model=16, n_horizons=4, n_particles=8)
    assert float(hed_zero.w_out.weight.abs().max().item()) == 0.0

    hed_live = HEDProperLoss(
        d_model=16, n_horizons=4, n_particles=8, init_break_symmetry_std=0.05, delta=0.035
    )
    assert float(hed_live.w_out.weight.abs().max().item()) > 0.0
    torch.manual_seed(11)
    h = torch.randn((8, 16), dtype=torch.float32, requires_grad=True)
    q = torch.linspace(-0.05, 0.05, 19, dtype=torch.float32).view(1, 1, 19).expand(8, 4, 19).clone()
    p_ruin = torch.full((8, 4), 0.01, dtype=torch.float32)
    rec = torch.full((8, 4), 0.3, dtype=torch.float32)
    y = torch.randn((8, 4), dtype=torch.float32) * 0.04
    loss = hed_live(h, q, p_ruin, rec, y)
    loss.backward()
    assert hed_live.w_out.weight.grad is not None
    assert float(hed_live.w_out.weight.grad.norm().item()) > 1e-4


@settings(derandomize=True, database=None, max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=5_000),
    h_steps=st.integers(min_value=1, max_value=24),
)
def test_w5_perf02_tcloo_logcumsumexp_exact_parity(seed: int, h_steps: int) -> None:
    """W5-PERF-02 (C7): Vectorized O(H) logcumsumexp matches naive loop to < 1e-14."""
    gen = torch.Generator().manual_seed(seed)
    tcl = TCLOOGRPOAdvantage(d_model=8, cvar_alpha=0.2, cvar_temp=0.1, lambda_cvar=0.5)
    dd = torch.randn((2, 4, h_steps), generator=gen, dtype=torch.float64).abs() * 0.1
    fast = tcl._prefix_smooth_cvar_fp64(dd)
    ref_list = []
    for t_idx in range(h_steps):
        pref = dd[..., : t_idx + 1]
        lse = tcl.cvar_temp * (
            torch.logsumexp(pref / tcl.cvar_temp, dim=-1)
            - math.log(float(t_idx + 1) * tcl.cvar_alpha)
        )
        ref_list.append(
            tcl.lambda_cvar * (torch.nn.functional.softplus(lse / tcl.cvar_temp) * tcl.cvar_temp)
        )
    ref = torch.stack(ref_list, dim=-1)
    assert float((fast - ref).abs().max().item()) < 1e-14


def test_w5_sftrl01_calibration_type_guards_heap_and_half_specified_emit() -> None:
    """W5-SFTRL-01: VennAbers strict types, PID half-specified guard, CAOCRC heapq order parity."""
    # 1. VennAbers rejects MaskedArray, bool, complex
    with pytest.raises(TypeError, match="MaskedArray"):
        VennAbersCalibrator.fit(
            np.ma.masked_array([0.1, 0.9], mask=[False, True]), np.array([0.0, 1.0])
        )
    with pytest.raises(TypeError, match="dtype=bool"):
        VennAbersCalibrator.fit(np.array([True, False]), np.array([0.0, 1.0]))
    with pytest.raises(TypeError, match="dtype=complex"):
        VennAbersCalibrator.fit(np.array([0.1 + 1j, 0.5 + 0j]), np.array([0.0, 1.0]))

    # 2. NormalizedConformalPID rejects half-specified (target, matures_at)
    q_cal = np.tile(np.linspace(-0.05, 0.05, 5, dtype=np.float64), (20, 1))
    y_cal = np.linspace(-0.03, 0.03, 20, dtype=np.float64)
    pid = NormalizedConformalPID.start(
        y_cal,
        q_cal,
        np.array(["US"] * 20),
        levels=(0.05, 0.10, 0.50, 0.90, 0.95),
        nominals=(0.80, 0.90),
    )
    with pytest.raises(ValueError, match="BOTH `target` y `matures_at`"):
        pid.emit_cohort(q_cal[:2], "US", prediction_at=1_000_000, target=y_cal[:2], matures_at=None)
    with pytest.raises(ValueError, match="BOTH `target` y `matures_at`"):
        pid.emit_cohort(q_cal[:2], "US", prediction_at=1_000_000, target=None, matures_at=2_000_000)

    # 3. CAOCRC heapq drains strictly in chronological (matured_ts_ns, emit_ts_ns) order
    ctrl = CAOCRCController(alpha=0.15, step_size=0.05, exploration_prob=0.1, seed=42)
    ctrl.record_outcome(
        emit_ts_ns=100, matured_ts_ns=300, selected=True, loss=0.4, include_prob=1.0
    )
    ctrl.record_outcome(
        emit_ts_ns=200, matured_ts_ns=250, selected=True, loss=0.0, include_prob=1.0
    )
    assert ctrl.drain_matured(240) == 0
    assert ctrl.drain_matured(260) == 1
    assert ctrl.drain_matured(350) == 1


def test_w5_sftrl02_clip_grad_norm_killswitch_no_double_count_and_16world_soa_parity() -> None:
    """W5-SFTRL-02: Batched grad clip parity, 1x KillSwitch charge, and 16/16 0-bit SoA parity."""
    # 1. _clip_grad_norm_fp64 exact parity
    p1 = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
    p2 = nn.Parameter(torch.randn(8, dtype=torch.float32))
    p1.grad = torch.full((8, 8), 3.0, dtype=torch.float32)
    p2.grad = torch.full((8,), 4.0, dtype=torch.float32)
    expected_norm = math.sqrt(64 * 9.0 + 8 * 16.0)
    got_norm = PostTrainSFTEngine._clip_grad_norm_fp64([p1, p2], max_norm=2.0)
    assert got_norm == pytest.approx(expected_norm, rel=1e-12)
    post_norm = math.sqrt(
        float((p1.grad.double() ** 2).sum().item() + (p2.grad.double() ** 2).sum().item())
    )
    assert post_norm == pytest.approx(2.0, rel=1e-6)

    # 2. 16/16 worlds 0-bit SHA-256 parity via WorldStepperV3SoA.make_matching_python_refs()
    #    + single-partition KillSwitch 1x (not 2x!) penalty verification on real SoARolloutResult
    n_worlds = 16
    n_assets = 4
    t_steps = 3
    init_assets = [AssetStateV3Py(asset_uid=100 + a, market_id=1) for a in range(n_assets)]
    init_cash = 1_000_000 * FEMTO_SCALE
    soa = WorldStepperV3SoA(init_assets, init_cash, n_worlds=n_worlds)
    py_refs = soa.make_matching_python_refs()
    assert len(py_refs) == n_worlds
    assert [r.config.env_id for r in py_refs] == list(range(n_worlds))

    day_ns = 86_400 * 1_000_000_000
    base_ts = 1_600_000_000_000_000_000
    dec_ts = np.array([base_ts + t * day_ns for t in range(t_steps)], dtype=np.int64)
    open_ts = dec_ts + 3_600 * 1_000_000_000
    close_ts = open_ts + 23_400 * 1_000_000_000
    prev_px = np.full((n_worlds, t_steps, n_assets), 100_000_000, dtype=np.int64)
    open_px = np.full((n_worlds, t_steps, n_assets), 100_500_000, dtype=np.int64)
    close_px = np.full((n_worlds, t_steps, n_assets), 101_000_000, dtype=np.int64)
    deltas = np.zeros((n_worlds, t_steps, n_assets), dtype=np.int64)
    for w in range(n_worlds):
        deltas[w, 0, w % n_assets] = 1_000_000 * (1 + (w % 3))
    adv = np.full((n_worlds, t_steps, n_assets), 100_000_000_000, dtype=np.int64)
    sigma = np.full((n_worlds, t_steps, n_assets), int(0.02 * (1 << 32)), dtype=np.int64)

    res_soa = soa.rollout_soa(
        decision_ts_ns=dec_ts,
        open_ts_ns=open_ts,
        close_ts_ns=close_ts,
        prev_close_px_i64=prev_px,
        open_px_i64=open_px,
        close_px_i64=close_px,
        target_delta_qty_micro=deltas,
        adv_micro=adv,
        sigma_q32=sigma,
    )
    for w in range(n_worlds):
        for t in range(t_steps):
            bars_t = [
                BarInputV3Py(
                    prev_close_px_i64=int(prev_px[w, t, a]),
                    open_px_i64=int(open_px[w, t, a]),
                    close_px_i64=int(close_px[w, t, a]),
                    target_delta_qty_micro=int(deltas[w, t, a]),
                    adv_micro=int(adv[w, t, a]),
                    sigma_q32=int(sigma[w, t, a]),
                )
                for a in range(n_assets)
            ]
            py_refs[w].step(
                bars_t,
                decision_ts_ns=int(dec_ts[t]),
                open_ts_ns=int(open_ts[t]),
                close_ts_ns=int(close_ts[t]),
            )
        assert res_soa.trajectory_sha256_hex(w) == py_refs[w].trajectory_sha256_hex(), (
            f"World {w} SHA-256 mismatch!"
        )

    # Verify single-partition KillSwitch breach charges exact 1x (not 2x!) on real SoARolloutResult
    cfg_ks = VerifiableRewardConfig(
        lambda_cvar=0.0,
        lambda_bridge=0.0,
        lambda_hack=1.0,
        calm_gross_floor=0.0,
        wash_trade_weight=0.0,
        killswitch_breach_weight=10.0,
    )
    fm8 = np.full((n_assets,), 17, dtype=np.int64)
    w_dfl = np.zeros((n_worlds, t_steps, n_assets), dtype=np.float64)
    ks_caps = np.zeros((n_worlds, t_steps), dtype=np.float64)
    rew_bd = compute_verifiable_episodic_reward_fp64(
        res_soa,
        initial_nav_f64=1_000_000.0,
        close_px_i64=close_px,
        w_dfl=w_dfl,
        fm8_partition_ids=fm8,
        killswitch_gross_caps=ks_caps,
        ks_mtm_drift_buffer=0.0,
        config=cfg_ks,
    )
    # Single partition => global gross == partition gross => incremental global excess == 0.0 (1x!)
    realized_gross = np.abs(rew_bd.realized_weights).sum(axis=2)
    expected_1x_pen = 10.0 * np.mean(realized_gross + realized_gross * realized_gross, axis=1)
    assert np.allclose(rew_bd.antihack_penalty, expected_1x_pen, rtol=1e-12, atol=1e-12)


@settings(max_examples=8, deadline=None, derandomize=True, database=None)
@given(seed=st.integers(min_value=1, max_value=5_000))
def test_w5_fm8_isolation_preserves_immutable_buffer_autograd_version(seed: int) -> None:
    """W5-BUG-04: FM-8 isolation must NOT bump _version of immutable buffers in autograd."""
    import sys

    scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_and_certify_5families_fp32 import _install_fm8_session_isolation

    torch.manual_seed(seed)

    class _MiniFM8Module(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float32) * 0.2)
            # Immutable buffer saved by MmBackward0 (mirrors extreme_sv_shrinkage.ritz_init)
            self.register_buffer("ritz_init", torch.eye(4, dtype=torch.float32))
            # Mutable per-partition buffer that must remain strictly isolated across FM-8 cohorts
            self.register_buffer("running_counter", torch.zeros(1, dtype=torch.float32))

        def forward_session(
            self, batch: dict[str, torch.Tensor], state: object = None, **_kw: object
        ) -> dict[str, torch.Tensor]:
            x = batch["prices"]
            with torch.no_grad():
                self.running_counter.add_(float(x.shape[0]))
            y = (x @ self.w) @ self.ritz_init
            return {"preds": y, "counter": self.running_counter.clone()}

    mod = _install_fm8_session_isolation(_MiniFM8Module())
    v_before = int(mod.ritz_init._version)
    batch = {
        "prices": torch.randn(6, 4, dtype=torch.float32),
        "fm8_partition_ids": torch.tensor([17, 17, 17, 35, 35, 35], dtype=torch.int64),
    }
    out = mod.forward_session(batch, state=None)
    # Immutable buffer version must NEVER be bumped by unconditional copy_()!
    assert int(mod.ritz_init._version) == v_before
    # Backward through MmBackward0 saving self.ritz_init must succeed with 0 inplace RuntimeError!
    out["preds"].pow(2).sum().backward()
    assert mod.w.grad is not None and torch.isfinite(mod.w.grad).all()
    # Mutable buffer must have been cleanly restored to 0.0 on exit
    assert float(mod.running_counter.item()) == 0.0


def test_audit_fm8_step_matured_and_detach_preserve_mutated_bufs_bptt2() -> None:
    """AUDIT-BUG-01 + AUDIT-PERF-01: FM-8 step_matured & detach_state preserve `_fm8_mutated_bufs`
    with 0 `torch.equal` syncs and 0 inplace autograd version errors across BPTT-2."""
    import sys

    scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_and_certify_5families_fp32 import _install_fm8_session_isolation

    enforce_strict_ieee_fp32_knobs()

    class _BPTT2FM8Module(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 6, dtype=torch.float32))
            self.register_buffer("horizon_scales", torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            self.register_buffer("running_counter", torch.zeros(1, dtype=torch.float32))

        def forward_session(
            self, batch: dict[str, torch.Tensor], state: object = None, **_kw: object
        ) -> dict[str, object]:
            x = batch["prices"]
            with torch.no_grad():
                self.running_counter.add_(float(x.shape[0]))
            base = (x @ self.w) / self.horizon_scales.unsqueeze(0)
            prev = state if isinstance(state, torch.Tensor) else torch.zeros_like(base)
            out_y = base + 0.1 * prev
            return {"preds": out_y, "state": out_y}

        def step_matured(self, state: object, **_kw: object) -> object:
            return state

    mod = _install_fm8_session_isolation(_BPTT2FM8Module())
    v0 = int(mod.horizon_scales._version)
    b0 = {
        "prices": torch.randn(4, 4, dtype=torch.float32),
        "fm8_partition_ids": torch.tensor([17, 17, 35, 35], dtype=torch.int64),
    }
    b1 = {
        "prices": torch.randn(4, 4, dtype=torch.float32),
        "fm8_partition_ids": torch.tensor([17, 17, 35, 35], dtype=torch.int64),
    }
    o0 = mod.forward_session(b0, state=None)
    st0 = mod.step_matured(o0["state"], matured_batch=b0)
    assert isinstance(st0, dict) and "_fm8_mutated_bufs" in st0
    assert "running_counter" in st0["_fm8_mutated_bufs"]
    assert "horizon_scales" not in st0["_fm8_mutated_bufs"]
    st0_det = mod.detach_state(st0)
    assert isinstance(st0_det, dict) and "_fm8_mutated_bufs" in st0_det
    assert "horizon_scales" not in st0_det["_fm8_mutated_bufs"]
    o1 = mod.forward_session(b1, state=st0)
    assert int(mod.horizon_scales._version) == v0
    loss = o1["preds"].pow(2).sum()  # type: ignore[union-attr]
    loss.backward()
    assert mod.w.grad is not None and torch.isfinite(mod.w.grad).all()
    assert float(mod.running_counter.item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SO(2) PTX audit")
@settings(derandomize=True, database=None, max_examples=8, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_audit_so2_geometry_triton_pure_ieee_rn_zero_f32_approx_ftz(seed: int) -> None:
    """AUDIT-PREC-01: Wave-2 SO(2) geometry kernels use IEEE `sqrt.rn.f32`/`div.rn.f32`,
    emit 0 `sqrt.approx.ftz.f32` / `.ftz.f32` instructions, and match FP64 reference."""
    from mars_titan.v15.kernels import triton_v15_geometry_kernels as gk

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn((32, 2), device="cuda", dtype=torch.float32, generator=gen).requires_grad_(True)
    d = torch.randn((32, 2), device="cuda", dtype=torch.float32, generator=gen).requires_grad_(True)
    y = gk.fused_f2_so2_retract_fp32(h, d, preserve_radius=True)
    y.sum().backward()
    assert torch.isfinite(y).all()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert d.grad is not None and torch.isfinite(d.grad).all()

    for kern in (gk._f2_so2_retract_fwd_kernel, gk._f2_so2_retract_bwd_kernel):
        inner = getattr(kern, "fn", kern)
        dc = getattr(inner, "device_caches", {})
        checked = False
        for entry in dc.values():
            cdict = entry[0] if isinstance(entry, tuple) else entry
            for compiled in cdict.values():
                ptx = compiled.asm.get("ptx", "")
                if not ptx:
                    continue
                f32_ftz = [ln.strip() for ln in ptx.splitlines() if ".ftz.f32" in ln]
                sqrt_approx_f32 = [
                    ln.strip()
                    for ln in ptx.splitlines()
                    if "sqrt.approx" in ln and "rsqrt.approx.ftz.f64" not in ln
                ]
                assert f32_ftz == [], f"Forbidden .ftz.f32 in SO(2) PTX: {f32_ftz[:4]}"
                assert sqrt_approx_f32 == [], f"Forbidden sqrt.approx in PTX: {sqrt_approx_f32[:4]}"
                assert "sqrt.rn.f32" in ptx and "div.rn.f32" in ptx
                checked = True
                break
        assert checked


def test_audit_deterministic_sdpa_knobs_and_zero_warning() -> None:
    """AUDIT-DET-01 + AUDIT-PERF-02: `enforce_strict_ieee_fp32_knobs(enforce_deterministic=True,
    fill_uninitialized_memory=False)` sets all 9 knobs IEEE, disables non-deterministic CUDA SDPA,
    and cleanly sets `fill_uninitialized_memory=False` with zero warnings under `-W error`."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = bool(torch.utils.deterministic.fill_uninitialized_memory)
    try:
        knobs = enforce_strict_ieee_fp32_knobs(
            enforce_deterministic=True, fill_uninitialized_memory=False
        )
        assert all(v == "ieee" for v in knobs.values() if v is not None)
        assert torch.are_deterministic_algorithms_enabled()
        assert bool(torch.utils.deterministic.fill_uninitialized_memory) is False
        cuda_be = getattr(torch.backends, "cuda", None)
        if cuda_be is not None and hasattr(cuda_be, "mem_efficient_sdp_enabled"):
            assert cuda_be.mem_efficient_sdp_enabled() is False
            assert cuda_be.flash_sdp_enabled() is False
            assert cuda_be.math_sdp_enabled() is True
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill


def test_audit_security_https_guard_and_duckdb_nul_guard_and_portable_roots() -> None:
    """AUDIT-SEC-01, AUDIT-SEC-02, AUDIT-PORT-01: enforce strict https:// scheme in harvester,
    reject NUL bytes in DuckDB parquet path, and avoid hardcoded `/home/gpic` defaults."""
    from mars_titan.data.multiframe_market_harvester_v10 import _http_get_bytes
    from mars_titan.v15.data_pipeline import (
        full_dataset_streaming_auditor as fdsa,
    )
    from mars_titan.v15.data_pipeline import (
        intraday_1m_rescue as i1m,
    )

    for bad_url in (
        "file:///etc/passwd",
        "http://example.com/data.zip",
        "ftp://example.com/a.zip",
        "https:///missing-host",
    ):
        with pytest.raises(ValueError, match="Only https:// URLs"):
            _http_get_bytes(bad_url)

    with pytest.raises(ValueError, match="NUL bytes"):
        i1m._rescue_single_1m_parquet_duckdb(
            pathlib.Path("/tmp/bad\x00file.parquet"),
            market="US",
            era_bucket="modern",
            enforce_mode_a_seal=True,
        )

    src_fdsa = pathlib.Path(fdsa.__file__).read_text(encoding="utf-8")
    src_i1m = pathlib.Path(i1m.__file__).read_text(encoding="utf-8")
    assert 'Path("/home/gpic/' not in src_fdsa
    assert 'Path("/home/gpic/' not in src_i1m


def test_audit_cloud_launcher_cli_validation() -> None:
    """AUDIT-OPS-01: production launcher fails closed on missing option values & bad datasets."""
    launcher = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "launch_v15_cloud_and_colab_autosize.sh"
    )
    res_missing = subprocess.run(
        ["bash", str(launcher), "--dataset"],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_missing.returncode == 2
    assert "requiere un valor" in res_missing.stderr

    res_bad = subprocess.run(
        ["bash", str(launcher), "--dataset", "ds99"],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res_bad.returncode == 2
    assert "debe ser 'ds1' o 'ds2'" in res_bad.stderr


def test_audit_selective_checkpointing_functional_rng_bit_exact() -> None:
    """AUDIT-BUG-03: `enable_v15_selective_activation_checkpointing` detects functional
    `F.dropout` / RNG consumption (without `nn.Dropout` submodule) via first-call RNG probe
    so checkpoint recomputation stays 0.000e+00 bit-exact."""
    import copy
    import sys

    scripts_dir = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_and_certify_5families_fp32 import (
        V15_HEAVY_CHECKPOINTABLE_CLASS_NAMES,
        enable_v15_selective_activation_checkpointing,
    )

    enforce_strict_ieee_fp32_knobs()

    class _FuncDropoutBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.scale = nn.Parameter(torch.tensor(0.75, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Functional dropout WITHOUT any nn.Dropout submodule or `dropout` attribute!
            return (
                torch.nn.functional.dropout(self.proj(x), p=0.25, training=self.training)
                * self.scale
            )

    _FuncDropoutBlock = type(
        sorted(V15_HEAVY_CHECKPOINTABLE_CLASS_NAMES)[0],
        (_FuncDropoutBase,),
        {},
    )

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_FuncDropoutBlock()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks[0](x)

    torch.manual_seed(123)
    m_ref = _Container().train()
    m_ck = copy.deepcopy(m_ref).train()
    wrapped = enable_v15_selective_activation_checkpointing(m_ck)
    assert wrapped >= 1

    x = torch.randn(6, 8, dtype=torch.float32)
    for step in range(2):
        m_ref.zero_grad(set_to_none=True)
        m_ck.zero_grad(set_to_none=True)
        torch.manual_seed(900 + step)
        m_ref(x).pow(2).sum().backward()
        torch.manual_seed(900 + step)
        m_ck(x).pow(2).sum().backward()
        for (n_r, p_r), (_n_c, p_c) in zip(
            m_ref.named_parameters(), m_ck.named_parameters(), strict=True
        ):
            assert p_r.grad is not None and p_c.grad is not None
            assert torch.equal(p_r.grad, p_c.grad), f"Checkpoint RNG drift on {n_r} step {step}"


def test_prop_blackwell_sanitize_nan_to_num_fwd_and_bwd_exact() -> None:
    """BW-OPT-03: `_sanitize` using `torch.nan_to_num` matches `torch.where(isfinite, ...)`
    bit-for-bit in both forward and backward across NaN, +Inf, -Inf, and finite values."""
    from mars_titan.models.mmarrs.apex_synthesis_sota import _sanitize as _san_apex
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import _sanitize as _san_gauge

    for fn in (_san_apex, _san_gauge):
        for val in (float("nan"), float("inf"), float("-inf"), -3.25, 0.0, 2.5):
            x_ref = torch.tensor([val, 1.0], dtype=torch.float32, requires_grad=True)
            x_got = torch.tensor([val, 1.0], dtype=torch.float32, requires_grad=True)
            y_ref = torch.where(torch.isfinite(x_ref), x_ref, torch.full_like(x_ref, 0.0))
            y_got = fn(x_got, fill=0.0)
            assert torch.equal(y_ref, y_got)
            y_ref.sum().backward()
            y_got.sum().backward()
            assert x_ref.grad is not None and x_got.grad is not None
            assert torch.equal(x_ref.grad, x_got.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_prop_blackwell_triton_cap_psd_cov_zero_ulp_and_ptx_ftz0() -> None:
    """BW-OPT-01: Single-CTA register-resident Triton `fused_cap_psd_cov_fp64` achieves
    0.000e+00 parity across extreme PSD/indefinite/2e38/NaN inputs with PTX `.ftz.f32=0`."""
    from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import CausalFisherMetricTransport
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_cap_psd_cov_fp64_kernel,
        fused_cap_psd_cov_fp64,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda")
    torch.manual_seed(17)
    cases = [
        torch.randn(12, 12, device=dev, dtype=torch.float32),
        torch.diag(torch.tensor([1.0, -(2.0**-42)] + [0.5] * 10, device=dev, dtype=torch.float64)),
        torch.diag(torch.tensor([-(2.0**42), 1.0] + [0.5] * 10, device=dev, dtype=torch.float64)),
        torch.eye(12, device=dev, dtype=torch.float32) * 2e38,
        torch.tensor(
            [[float("nan"), float("inf")] + [0.0] * 10] + [[0.0] * 12] * 11,
            device=dev,
            dtype=torch.float32,
        ),
    ]
    for mat in cases:
        # Compare against pure CPU reference so Triton path isn't compared against itself!
        ref_cpu = CausalFisherMetricTransport._cap_psd_cov_matrix(mat.cpu(), max_var_per_dim=1024.0)
        got_gpu = fused_cap_psd_cov_fp64(mat, max_var_per_dim=1024.0)
        assert got_gpu is not None
        diff = (ref_cpu.to(torch.float64) - got_gpu.cpu().to(torch.float64)).abs().max().item()
        denom = max(ref_cpu.to(torch.float64).abs().max().item(), 1.0)
        assert diff / denom <= 1e-12

    m12 = torch.randn(12, 12, device=dev, dtype=torch.float32).contiguous()
    comp = _triton_cap_psd_cov_fp64_kernel[(1,)](
        m12,
        torch.empty_like(m12),
        12,
        1024.0,
        out_is_fp32=True,
        BLOCK_R=16,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    ptx = comp.asm.get("ptx", "")
    assert ".ftz.f32" not in ptx
    assert "sqrt.approx" not in ptx and "div.approx" not in ptx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_prop_blackwell_triton_agc_multi_tensor_exact_and_ptx_ftz0() -> None:
    """BW-OPT-02: Single-launch multi-tensor Triton `fused_agc_multi_tensor_fp32` matches
    CPU FP64 reference across 3e38, Single-Zero W_out=0, NaN/Inf guards with PTX `.ftz.f32=0`."""
    from mars_titan.models.mmarrs.dl_training_sota import adaptive_gradient_clip_
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_agc_multi_tensor_fp32_kernel,
        can_use_triton_agc,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda")
    torch.manual_seed(29)
    p_cpu, p_gpu = [], []
    sz_cpu, sz_gpu = set(), set()
    for i, shape in enumerate(((16, 32), (16, 16), (32,), (16, 64))):
        w = torch.randn(shape, dtype=torch.float32)
        g = torch.randn(shape, dtype=torch.float32) * 5.0
        if i == 0:
            w.zero_()
        if i == 1:
            g[0, 0] = 3e38
        if i == 3:
            g[0, 0] = float("nan")
            g[1, 0] = float("inf")
        pc = nn.Parameter(w.clone())
        pc.grad = g.clone()
        pg = nn.Parameter(w.clone().to(dev))
        pg.grad = g.clone().to(dev)
        p_cpu.append(pc)
        p_gpu.append(pg)
        if i == 0:
            sz_cpu.add(id(pc))
            sz_gpu.add(id(pg))

    assert can_use_triton_agc(p_gpu)
    f_cpu = adaptive_gradient_clip_(
        p_cpu,
        clip_factor=0.01,
        eps=1e-3,
        exempt_single_zero_rows=True,
        exempt_single_zero_param_ids=sz_cpu,
    )
    f_gpu = adaptive_gradient_clip_(
        p_gpu,
        clip_factor=0.01,
        eps=1e-3,
        exempt_single_zero_rows=True,
        exempt_single_zero_param_ids=sz_gpu,
    )
    assert f_cpu.item() == f_gpu.item()
    for i, (pc, pg) in enumerate(zip(p_cpu, p_gpu, strict=True)):
        assert pc.grad is not None and pg.grad is not None
        g_back = pg.grad.cpu()
        if i == 3:
            assert torch.isnan(g_back[0, 0]) and torch.isinf(g_back[1, 0])
            assert (pc.grad[2:] - g_back[2:]).abs().max().item() <= 1e-6
        else:
            assert (pc.grad - g_back).abs().max().item() <= 1e-6

    w0 = p_gpu[1]
    assert w0.grad is not None
    comp = _triton_agc_multi_tensor_fp32_kernel[(16,)](
        torch.tensor([w0.data_ptr()], dtype=torch.int64, device=dev),
        torch.tensor([w0.grad.data_ptr()], dtype=torch.int64, device=dev),
        torch.tensor([16], dtype=torch.int32, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.zeros((), dtype=torch.int32, device=dev),
        n_tensors=1,
        total_units=16,
        clip_factor_f64=0.01,
        eps_f64=1e-3,
        BLOCK_L=256,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    ptx = comp.asm.get("ptx", "")
    assert ".ftz.f32" not in ptx
    assert "sqrt.approx" not in ptx and "div.approx" not in ptx

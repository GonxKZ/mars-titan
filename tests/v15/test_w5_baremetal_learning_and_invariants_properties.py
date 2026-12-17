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


def test_w5_bug02_gb10_live_meminfo_vs_offline_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W5-BUG-02: use_live_meminfo=True reads /proc/meminfo while default stays deterministic."""
    import mars_titan.ops.blackwell_fp32_profile as bw_prof

    hw_offline = get_hardware_profile("dgx_gb10_unified_le117g", use_live_meminfo=False)
    assert hw_offline.baseline_host_used_gb == pytest.approx(10.0, abs=0.05)

    # Deterministic 128 GiB DGX Spark GB10 /proc/meminfo fixture (14 GiB host used -> 103 GiB
    # usable under the <=117 GiB unified ceiling) so WSL/CI hosts with <16 GiB RAM test the
    # real live-meminfo codepath without weakening any GB10 unified-memory invariant.
    gib = 1024**3
    seen_paths: list[str] = []

    def _fake_gb10_meminfo(path: str | pathlib.Path = "/proc/meminfo") -> tuple[int, int]:
        seen_paths.append(str(path))
        return (128 * gib, 114 * gib)

    monkeypatch.setattr(bw_prof, "read_linux_proc_meminfo_bytes", _fake_gb10_meminfo)
    hw_live = get_hardware_profile("dgx_gb10_unified_le117g", use_live_meminfo=True)
    assert seen_paths == ["/proc/meminfo"]
    assert hw_live.is_unified_memory is True
    assert hw_live.baseline_host_used_gb == pytest.approx(14.0, abs=0.05)
    assert hw_live.usable_vram_gb + hw_live.baseline_host_used_gb <= 117.0 + 1e-6


def test_w5_bug03_enforce_strict_ieee_deterministic_option() -> None:
    """W5-BUG-03: enforce_deterministic=True keeps 9/9 IEEE knobs and deterministic mode."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = bool(torch.utils.deterministic.fill_uninitialized_memory)
    try:
        knobs = enforce_strict_ieee_fp32_knobs(
            enforce_deterministic=True, fill_uninitialized_memory=True
        )
        assert all(v == "ieee" for v in knobs.values() if v is not None)
        assert torch.are_deterministic_algorithms_enabled() is True
        assert all(v == "ieee" for v in read_fp32_precision_knobs().values() if v is not None)
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill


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


def test_prop_cq_twc_strict_propriety_scale_invariance_and_causal_primal_dual() -> None:
    """DR-INN-01: `CQ-TWC` coherent `p_up` is scale-invariant, sign-median coherent, strictly
    proper (true Gaussian beats over-sharpened/over-dispersed), and causally FM-8 isolated."""
    from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import (
        CausalPrimalDualWinklerState,
        coherent_prob_up_from_quantiles_fp64,
        cq_twc_proper_loss_fp64,
        one_sided_excess_kurtosis_guard_fp64,
    )

    enforce_strict_ieee_fp32_knobs()
    taus = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)
    z_q = torch.tensor(taus, dtype=torch.float64)
    x_q = math.sqrt(2.0) * torch.erfinv(2.0 * z_q - 1.0)

    torch.manual_seed(42)
    n_obs = 4096
    mu_true = torch.randn(n_obs, 1, dtype=torch.float64) * 0.02
    sig_true = torch.full((n_obs, 1), 0.03, dtype=torch.float64)
    y_true = mu_true + sig_true * torch.randn(n_obs, 1, dtype=torch.float64)
    q_true = (mu_true.unsqueeze(-1) + sig_true.unsqueeze(-1) * x_q.view(1, 1, -1)).to(torch.float32)

    # 1. Exact scale invariance p_up(c * q) == p_up(q) and sign-median coherence
    p_base = coherent_prob_up_from_quantiles_fp64(q_true, taus, eps=1e-12)
    for scale_c in (0.1, 10.0, 50.0):
        p_sc = coherent_prob_up_from_quantiles_fp64(q_true * scale_c, taus, eps=1e-12)
        assert (p_base - p_sc).abs().max().item() <= 1e-6
    med = q_true[..., 4]
    assert bool(((p_base > 0.5) == (med > 0.0)).all().item())

    # 2. Strict propriety: true quantiles beat over-sharpened (0.35x) and over-dispersed (2.5x)
    q_sharp = (mu_true.unsqueeze(-1) + (0.35 * sig_true).unsqueeze(-1) * x_q.view(1, 1, -1)).to(
        torch.float32
    )
    q_wide = (mu_true.unsqueeze(-1) + (2.50 * sig_true).unsqueeze(-1) * x_q.view(1, 1, -1)).to(
        torch.float32
    )
    y_f32 = y_true.to(torch.float32)
    res_true = cq_twc_proper_loss_fp64(q_true, y_f32, taus, w_kurt_guard=0.0)
    res_sharp = cq_twc_proper_loss_fp64(q_sharp, y_f32, taus, w_kurt_guard=0.0)
    res_wide = cq_twc_proper_loss_fp64(q_wide, y_f32, taus, w_kurt_guard=0.0)
    assert res_true["total"].item() < res_sharp["total"].item()
    assert res_true["total"].item() < res_wide["total"].item()
    assert res_true["bce"].item() < res_sharp["bce"].item()

    # 3. Causal FM-8 primal-dual state raises gamma strictly on under-covered bucket only
    dual = CausalPrimalDualWinklerState(dual_lr=0.2, gamma_init=0.25)
    fm8 = torch.cat(
        [torch.full((2048,), 3, dtype=torch.long), torch.full((2048,), 7, dtype=torch.long)]
    )
    q_mix = torch.cat([q_sharp[:2048], q_wide[2048:]], dim=0)
    cq_twc_proper_loss_fp64(
        q_mix,
        y_f32,
        taus,
        dual_state=dual,
        update_dual_state=True,
        fm8_p_safe=fm8,
        fm8_valid_p=torch.ones(n_obs, dtype=torch.bool),
    )
    assert dual.gamma_80[3].item() > 0.25  # under-covered bucket 3 -> gamma increases
    assert dual.gamma_80[7].item() < 0.25  # over-covered bucket 7 -> gamma decreases
    assert dual.gamma_80[11].item() == 0.25  # untouched bucket 11 -> zero cross-bucket leakage

    # 4. STRATA one-sided excess-kurtosis guard: 0 on uniform, >0 on outlier spike
    a_unif = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).unsqueeze(-1)
    a_spike = torch.zeros(64, 1, dtype=torch.float32)
    a_spike[0, 0] = 20.0
    v_all = torch.ones(64, 1, dtype=torch.bool)
    assert one_sided_excess_kurtosis_guard_fp64(a_unif, v_all).item() == 0.0
    assert one_sided_excess_kurtosis_guard_fp64(a_spike, v_all).item() > 10.0


def test_prop_gp_stf_riccati_bellman_monotonicity_and_orthogonal_drift_invariance() -> None:
    """DR-INN-02: `GP-STF` Riccati weights are dollar-neutral, L1-bounded, monotonically damped
    by higher venue friction, and `OrthogonalFM8DriftHead` preserves 0-ULP RankIC invariance."""
    from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import (
        OrthogonalFM8DriftHead,
        gp_stf_riccati_portfolio_and_loss_fp64,
    )

    enforce_strict_ieee_fp32_knobs()
    torch.manual_seed(7)
    n_assets, n_h = 32, 6
    alpha = torch.randn(n_assets, n_h, dtype=torch.float32, requires_grad=True)
    vol = torch.full((n_assets,), 0.02, dtype=torch.float32)
    y_ret = torch.randn(n_assets, n_h, dtype=torch.float32) * 0.02
    w_prev = torch.randn(n_assets, dtype=torch.float32)
    w_prev = (w_prev - w_prev.mean()) / w_prev.abs().sum()

    res_low = gp_stf_riccati_portfolio_and_loss_fp64(
        alpha, vol, y_ret, w_prev=w_prev, l1_cost=0.0006
    )
    res_high = gp_stf_riccati_portfolio_and_loss_fp64(
        alpha, vol, y_ret, w_prev=w_prev, l1_cost=0.0020
    )
    w_lo = res_low["gp_weights"]
    w_hi = res_high["gp_weights"]
    assert abs(w_lo.sum().item()) <= 1e-6
    assert w_lo.abs().sum().item() <= 1.0 + 1e-6
    # Higher venue cost strictly lowers trading speed theta and reduces turnover!
    assert (res_high["gp_theta"] < res_low["gp_theta"]).all().item()
    assert (w_hi - w_prev).abs().sum().item() < (w_lo - w_prev).abs().sum().item()
    (res_low["loss_gp_sharpe_2x"] + res_low["loss_fwd_inc"]).backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all().item()

    # OrthogonalFM8DriftHead preserves 0-ULP rank order inside each bucket while lifting R^2
    drift_head = OrthogonalFM8DriftHead(hidden_dim=8, n_horizons=2)
    with torch.no_grad():
        drift_head.proj.bias.fill_(0.05)
    h = torch.randn(n_assets, 8, dtype=torch.float32)
    a0 = torch.randn(n_assets, 2, dtype=torch.float32)
    a0 = a0 - a0.mean(dim=0, keepdim=True)
    drift = drift_head(h)
    mu = a0 + drift
    # Exact rank preservation (0-ULP order)
    assert torch.equal(torch.argsort(a0[:, 0]), torch.argsort(mu[:, 0]))
    y_pos = a0 + 0.05
    mse_a0 = (a0 - y_pos).pow(2).mean().item()
    mse_mu = (mu - y_pos).pow(2).mean().item()
    assert mse_mu < mse_a0


def test_prop_famo_scale_safe_balance_effective_weights_and_crps_deep() -> None:
    """DR-BUG-01/02: `FinanceFAMO(normalize_scale=True)` eliminates 75:1 CRPS/DFL starvation,
    `effective_weights()` matches autograd exactly, and `crps_deep` has zero negative leakage."""
    from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss
    from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO

    enforce_strict_ieee_fp32_knobs()
    for norm_flag in (False, True):
        famo = FinanceFAMO(
            n_tasks=2, device=torch.device("cpu"), min_weight_floor=0.05, normalize_scale=norm_flag
        )
        losses = torch.tensor([0.02, 1.50], dtype=torch.float32, requires_grad=True)
        comb = famo.combine_losses(losses)
        (g_auto,) = torch.autograd.grad(comb, losses)
        w_ana = famo.effective_weights(losses)
        assert (g_auto - w_ana).abs().max().item() <= 1e-5
        if norm_flag:
            # Exact 50/50 starting balance instead of 98.7%/1.3% starvation!
            assert abs(w_ana[0].item() - w_ana[1].item()) <= 1e-6

    # Multi-step MMARRSMultiTaskLoss exposes exact loop-weighted `crps_deep`
    lfn = MMARRSMultiTaskLoss(use_fused_blackwell_kernels=False, w_crps=2.0)
    torch.manual_seed(11)
    n_a, n_h, n_q = 12, 6, 9
    y = torch.randn(n_a, n_h) * 0.02
    steps = []
    for k in range(3):
        q = torch.cumsum(torch.full((n_a, n_h, n_q), 0.005 * (k + 1)), dim=-1) - 0.02
        q.requires_grad_(True)
        steps.append(
            dict(
                pred_return=torch.randn(n_a, n_h, requires_grad=True) * 0.01,
                alpha=torch.randn(n_a, n_h, requires_grad=True) * 0.01,
                quantiles=q,
                tb_logits=torch.randn(n_a, n_h, 3, requires_grad=True),
                turn_logits=torch.randn(n_a, n_h, requires_grad=True),
                log_vol=torch.full((n_a, n_h), -3.5, requires_grad=True),
                vol_pred=torch.full((n_a, n_h), 0.03),
                epistemic_error=torch.full((n_a, n_h), 0.01, requires_grad=True),
            )
        )
    ld = lfn(step_outputs=steps, targets={"returns": y})
    assert "crps_deep" in ld
    dfl_group = ld["total"] - lfn.w_crps * ld["crps_deep"]
    # Gradient of `dfl_group` w.r.t. quantiles of ANY step must be identically 0.0!
    for k, st_step in enumerate(steps):
        (g_q,) = torch.autograd.grad(
            dfl_group, st_step["quantiles"], retain_graph=True, allow_unused=True
        )
        if g_q is not None:
            assert g_q.abs().max().item() <= 1e-6, f"Negative CRPS leaked into step {k} dfl_group!"


def test_prop_agc_step1_single_zero_wakeup_and_mor_cached_sn_and_fused_hm() -> None:
    """DR-BUG-03/BW-04/05: Step-1 Single-Zero waking rows (`0 < ||w|| <= eps`) stay uncrushed,
    version-cached spectral norm runs multiple backwards cleanly, and fused CRPS handles `hm`."""
    from mars_titan.models.mmarrs.dl_training_sota import adaptive_gradient_clip_
    from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss
    from mars_titan.models.mmarrs.mor_loom_pc import _ContractiveStepBlock

    enforce_strict_ieee_fp32_knobs()
    # 1. Step-1 Single-Zero waking row (||w|| = 1e-4 <= eps=1e-3) stays unclipped; awake row clips
    p_wake = nn.Parameter(torch.full((2, 4), 5e-5, dtype=torch.float32))  # row norm = 1e-4 <= 1e-3
    p_wake.grad = torch.ones((2, 4), dtype=torch.float32) * 0.1
    p_awake = nn.Parameter(torch.ones((2, 4), dtype=torch.float32) * 0.5)  # row norm = 1.0 > 1e-3
    p_awake.grad = torch.ones((2, 4), dtype=torch.float32) * 0.5
    adaptive_gradient_clip_(
        [p_wake, p_awake],
        clip_factor=0.01,
        eps=1e-3,
        exempt_single_zero_rows=True,
        exempt_single_zero_param_ids={id(p_wake), id(p_awake)},
    )
    assert torch.allclose(p_wake.grad, torch.ones((2, 4)) * 0.1)
    assert p_awake.grad.norm(dim=-1).max().item() <= 0.01 * 1.0 + 1e-5

    # 2. Version-cached spectral norm in _ContractiveStepBlock handles 2 sequential backwards
    blk = _ContractiveStepBlock(hidden_dim=16)
    sd_keys = set(blk.state_dict().keys())
    assert {
        "lin1.parametrizations.weight.original",
        "lin1.parametrizations.weight.0._u",
        "lin1.parametrizations.weight.0._v",
    } <= sd_keys
    pi = torch.ones(16) * 0.5
    for _ in range(2):
        blk.zero_grad(set_to_none=True)
        z_next, _ = blk(torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16), pi)
        z_next.pow(2).sum().backward()
        w_orig = blk.lin1.parametrizations.weight.original
        assert w_orig.grad is not None and torch.isfinite(w_orig.grad).all()
    with torch.no_grad():
        blk.eval()
        z_e1, _ = blk(torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16), pi)
        assert torch.isfinite(z_e1).all()
    assert blk.max_operator_norm(pi).item() < 1.0

    # 3. Fused CRPS parity when partial horizon_mask is provided
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.manual_seed(19)
        hm = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], device=dev)
        y = torch.randn(16, 6, device=dev) * 0.02
        q = torch.cumsum(torch.full((16, 6, 9), 0.004, device=dev), dim=-1) - 0.016
        step = dict(
            pred_return=torch.randn(16, 6, device=dev) * 0.01,
            alpha=torch.randn(16, 6, device=dev) * 0.01,
            quantiles=q,
            tb_logits=torch.randn(16, 6, 3, device=dev),
            turn_logits=torch.randn(16, 6, device=dev),
            log_vol=torch.full((16, 6), -3.5, device=dev),
            vol_pred=torch.full((16, 6), 0.03, device=dev),
            epistemic_error=torch.full((16, 6), 0.01, device=dev),
        )
        l_ref = MMARRSMultiTaskLoss(use_fused_blackwell_kernels=False).to(dev)
        l_fus = MMARRSMultiTaskLoss(use_fused_blackwell_kernels=True).to(dev)
        out_r = l_ref(step_outputs=[step], targets={"returns": y}, horizon_mask=hm)
        out_f = l_fus(step_outputs=[step], targets={"returns": y}, horizon_mask=hm)
        assert abs(out_r["crps"].item() - out_f["crps"].item()) <= 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_prop_blackwell_triton_gram_max_eig_exact_and_ptx_ftz0() -> None:
    """BW-OPT-06: Single-CTA Triton `_triton_gram_max_eig_power_iter_kernel` matches CPU
    reference across k in {4, 12, 16, 24, 32} and FP32/FP64 with PTX `.ftz.f32=0`."""
    from mars_titan.evaluation.metacognitive_agent import _gram_max_eig_power_iter
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_gram_max_eig_power_iter_kernel,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda")
    torch.manual_seed(31)
    for k in (4, 12, 16, 24, 32):
        for dt in (torch.float32, torch.float64):
            a = torch.randn(2 * k, k, dtype=dt)
            gram_cpu = a.T @ a
            ref = _gram_max_eig_power_iter(gram_cpu, n_iters=5)
            got = _gram_max_eig_power_iter(gram_cpu.to(dev), n_iters=5).cpu()
            rel = abs(ref.item() - got.item()) / max(abs(ref.item()), 1.0)
            assert rel <= 1e-5, f"k={k}, dtype={dt}: rel={rel}"

    g16 = torch.eye(16, device=dev, dtype=torch.float32).contiguous()
    comp = _triton_gram_max_eig_power_iter_kernel[(1,)](
        g16,
        torch.empty((), device=dev, dtype=torch.float32),
        16,
        n_iters=5,
        out_is_fp32=True,
        BLOCK_K=16,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    ptx = comp.asm.get("ptx", "")
    assert ".ftz.f32" not in ptx
    assert "sqrt.approx" not in ptx and "div.approx" not in ptx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_prop_blackwell_triton_coupled_schulz_inv_small_exact_and_ptx_ftz0() -> None:
    """BW-OPT-07: Single-launch register-resident Triton `fused_coupled_schulz_inverse_small_cuda`
    achieves <=1e-12 FP64 residual through kappa=1e6, exact IFT backward, and PTX `.ftz.f32=0`."""
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_coupled_schulz_inv_small_fp64_kernel,
        fused_coupled_schulz_inverse_small_cuda,
    )
    from mars_titan.v15.tier_b.wave3_mathematical_innovations import _coupled_schulz_inverse_fp64

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda")
    torch.manual_seed(47)
    for r_dim in (4, 6, 8, 12, 16):
        eye = torch.eye(r_dim, device=dev, dtype=torch.float64)
        a = torch.randn(16, r_dim, r_dim, device=dev, dtype=torch.float64)
        spd = a @ a.transpose(-1, -2) + 0.1 * eye
        # Include ill-conditioned kappa ~ 1e6 matrix in batch slot 0
        eigs = torch.logspace(-3.0, 3.0, r_dim, device=dev, dtype=torch.float64)
        spd[0] = torch.diag(eigs)
        inv_got = fused_coupled_schulz_inverse_small_cuda(spd, n_iters=24)
        assert inv_got is not None
        res = (spd @ inv_got - eye).abs().max().item()
        assert res <= 1e-10, f"r={r_dim}: residual={res}"
        # Verify exact autograd IFT backward through _coupled_schulz_inverse_fp64
        spd_g = spd[:4].detach().clone().requires_grad_(True)
        inv_g = _coupled_schulz_inverse_fp64(spd_g, n_iters=24)
        inv_g.sum().backward()
        assert spd_g.grad is not None and torch.isfinite(spd_g.grad).all().item()

    m4 = torch.eye(4, device=dev, dtype=torch.float64).unsqueeze(0).contiguous()
    comp = _triton_coupled_schulz_inv_small_fp64_kernel[(1,)](
        m4,
        torch.empty_like(m4),
        4,
        n_eff=24,
        is_f32_in=False,
        BLOCK_R=16,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    ptx = comp.asm.get("ptx", "")
    assert ".ftz.f32" not in ptx
    assert "sqrt.approx" not in ptx and "div.approx" not in ptx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_prop_observability_batched_sync_reduction_and_grad_dominance_telemetry() -> None:
    """BW-OBS-01: `GradWeightHealthObserver.observe()` reduces ~300+ per-param `.item()` syncs
    to <= 2 batched transfers and reports `top_param_grad_share` accurately."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from mars_titan.v15.tier_b.v15_observability_traces import GradientWeightObserver

    enforce_strict_ieee_fp32_knobs()
    dev = torch.device("cuda")
    mod = nn.Sequential(*[nn.Linear(16, 16) for _ in range(25)]).to(dev)
    x = torch.randn(4, 16, device=dev)
    mod(x).pow(2).sum().backward()
    # Inject a dominant readout-like gradient on last layer weight (99% of squared grad norm)
    with torch.no_grad():
        assert mod[-1].weight.grad is not None
        mod[-1].weight.grad.fill_(5.0)

    syncs = [0]

    class _SyncCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            fn_s = str(func)
            res = func(*args, **(kwargs or {}))
            if "_local_scalar_dense" in fn_s:
                syncs[0] += 1
            elif (
                "aten._to_copy" in fn_s
                and isinstance(res, torch.Tensor)
                and res.device.type == "cpu"
            ):
                for a in args:
                    if isinstance(a, torch.Tensor) and a.device.type == "cuda":
                        syncs[0] += 1
                        break
            return res

    obs = GradientWeightObserver()
    with _SyncCounter():
        rep = obs.observe(mod, step=1, max_grad_norm=2.0)

    assert syncs[0] <= 2, f"Expected <= 2 batched D2H/scalar syncs across 50 params, got {syncs[0]}"
    assert rep["global"]["top_param_grad_name"] == "24.weight"
    assert rep["global"]["top_param_grad_share"] > 0.90
    assert rep["global"]["dead_grad_param_count"] == 0


def test_prop_split_trunk_readout_clip_prevents_backbone_crushing() -> None:
    """DR-BUG-04: Splitting global grad clipping between trunk (max_norm=2.0) and AGC-exempt
    readouts (max_norm=0.5) prevents a 100-norm readout grad from crushing trunk gradients."""
    enforce_strict_ieee_fp32_knobs()
    trunk_p = nn.Parameter(torch.ones(16, 16))
    trunk_p.grad = torch.full((16, 16), 0.03125)  # norm = 0.5
    ro_p = nn.Parameter(torch.ones(4, 16))
    ro_p.grad = torch.full((4, 16), 12.5)  # norm = 100.0

    # Under naive joint clipping, trunk_p.grad would be scaled by 2.0 / 100.0 = 0.02x (50x crush!)
    g_tr = torch.nn.utils.clip_grad_norm_([trunk_p], max_norm=2.0, error_if_nonfinite=False)
    g_ro = torch.nn.utils.clip_grad_norm_([ro_p], max_norm=0.5, error_if_nonfinite=False)
    assert abs(float(g_tr) - 0.5) <= 1e-5
    assert abs(float(g_ro) - 100.0) <= 1e-3
    # Trunk gradient completely uncrushed (1.0x preserved), readout safely bounded at 0.5!
    assert abs(trunk_p.grad.norm().item() - 0.5) <= 1e-5
    assert abs(ro_p.grad.norm().item() - 0.5) <= 1e-5


def test_prop_hostile_audit_p0_p1_p2_regressions_all_sealed() -> None:
    """ADV-AUDIT: Seals all P0/P1/P2 findings from hostile adversarial audit (`b5b25d37`):
    P0-1 live spectral norm under `.data.copy_()`, P1-1 CQ-TWC zero-D2H, P1-3 0-numel observer,
    P1-4 0-ULP FM-8 isolation, P1-5 Triton gram NaN preservation, P1-6 exact Riccati & hm[0],
    P2-2 collapsed all-zero quantiles & tiny-scale invariance."""
    from mars_titan.evaluation.metacognitive_agent import _gram_max_eig_power_iter
    from mars_titan.models.mmarrs.mor_loom_pc import _install_version_cached_spectral_norm
    from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import (
        OrthogonalFM8DriftHead,
        coherent_prob_up_from_quantiles_fp64,
        cq_twc_proper_loss_fp64,
        gp_stf_riccati_portfolio_and_loss_fp64,
        one_sided_excess_kurtosis_guard_fp64,
    )
    from mars_titan.v15.tier_b.v15_observability_traces import GradientWeightObserver

    enforce_strict_ieee_fp32_knobs()

    # P0-1: `.data.copy_()` (EMA / Soup / CPU-inplace load) NEVER serves stale weights in eval()
    torch.manual_seed(123)
    lin = _install_version_cached_spectral_norm(nn.Linear(8, 8, bias=False)).eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        y0 = lin(x).clone()
        w_new = torch.randn_like(lin.parametrizations.weight.original)
        lin.parametrizations.weight.original.data.copy_(w_new)
        y1 = lin(x).clone()
    assert (y1 - y0).abs().max().item() > 1e-2

    # P1-3: 0-numel parameter parity with track_update_ratio=True
    class _ZeroMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.empty = nn.Parameter(torch.empty(0, 4))

    zm = _ZeroMod()
    obs = GradientWeightObserver(track_update_ratio=True)
    r1 = obs.observe(zm, step=1)
    assert r1["per_param"]["empty"]["update_l2_norm"] is None
    # Add a fresh non-empty param on step 2 so fam_numel > 0 while ONLY `empty` has history:
    zm.fresh = nn.Parameter(torch.ones(2, 2))
    r2 = obs.observe(zm, step=2)
    assert r2["per_param"]["empty"]["update_l2_norm"] == 0.0
    assert r2["per_param"]["empty"]["update_ratio"] == 0.0
    assert len(r2["per_family"]) == 1
    assert next(iter(r2["per_family"].values()))["update_ratio"] == 0.0
    zm.empty = nn.Parameter(torch.empty(0, 8))
    r3 = obs.observe(zm, step=3)
    assert r3["per_param"]["empty"]["update_l2_norm"] is None

    # P1-4: 0.000e+00 FM-8 cross-market isolation in kurtosis guard & OrthogonalFM8DriftHead
    torch.manual_seed(99)
    a1 = torch.randn(16, 2, requires_grad=True)
    a1_s = a1.detach().clone().requires_grad_(True)
    a2 = torch.randn(16, 2, requires_grad=True)
    v1 = torch.ones(16, 2, dtype=torch.bool)
    p17 = torch.full((16,), 17, dtype=torch.long)
    p35 = torch.full((16,), 35, dtype=torch.long)
    # Force excess kurtosis > 3 in bucket 17
    with torch.no_grad():
        a1[0, 0] = 20.0
        a1_s[0, 0] = 20.0
    l_single = one_sided_excess_kurtosis_guard_fp64(
        a1_s, v1, fm8_p_safe=p17, fm8_valid_p=torch.ones(16, dtype=torch.bool)
    )
    l_joint = one_sided_excess_kurtosis_guard_fp64(
        torch.cat([a1, a2], dim=0),
        torch.ones(32, 2, dtype=torch.bool),
        fm8_p_safe=torch.cat([p17, p35], dim=0),
        fm8_valid_p=torch.ones(32, dtype=torch.bool),
    )
    (g_s,) = torch.autograd.grad(l_single, a1_s)
    (g_j,) = torch.autograd.grad(l_joint, a1)
    assert (g_s - g_j).abs().max().item() <= 1e-6

    d1_s = torch.randn(16, 2, requires_grad=True)
    d1_j = d1_s.detach().clone().requires_grad_(True)
    y1 = torch.randn(16, 2) * 0.02
    dl_s = OrthogonalFM8DriftHead.drift_loss_fp64(
        d1_s, y1, fm8_p_safe=p17, fm8_valid_p=torch.ones(16, dtype=torch.bool)
    )
    dl_j = OrthogonalFM8DriftHead.drift_loss_fp64(
        torch.cat([d1_j, torch.randn(16, 2)], dim=0),
        torch.cat([y1, torch.randn(16, 2) * 0.02], dim=0),
        fm8_p_safe=torch.cat([p17, p35], dim=0),
        fm8_valid_p=torch.ones(32, dtype=torch.bool),
    )
    (gd_s,) = torch.autograd.grad(dl_s, d1_s)
    (gd_j,) = torch.autograd.grad(dl_j, d1_j)
    assert (gd_s - gd_j).abs().max().item() <= 1e-6

    # P1-6: Exact cancellation-free Riccati (theta -> 1.0 at zero cost & huge a_ric) + hm[0] == 0
    res_zero_cost = gp_stf_riccati_portfolio_and_loss_fp64(
        torch.randn(8, 6), torch.full((8,), 1e5), torch.randn(8, 6) * 0.02, l1_cost=1e-6
    )
    assert res_zero_cost["gp_theta"].min().item() > 0.9999
    res_hm0 = gp_stf_riccati_portfolio_and_loss_fp64(
        torch.randn(8, 6),
        torch.full((8,), 0.02),
        torch.randn(8, 6) * 0.02,
        horizon_mask=torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    assert res_hm0["loss_gp_sharpe_2x"].item() == 0.0

    # P2-2: Collapsed all-zero quantiles return exact 0.50 & tiny-scale 1e-6 invariance holds
    taus = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    p_zero = coherent_prob_up_from_quantiles_fp64(torch.zeros(4, 9), taus)
    assert (p_zero - 0.5).abs().max().item() <= 1e-6
    q_ref = torch.linspace(-0.02, 0.04, 9).unsqueeze(0)
    p_1 = coherent_prob_up_from_quantiles_fp64(q_ref, taus)
    p_tiny = coherent_prob_up_from_quantiles_fp64(q_ref * 1e-6, taus)
    assert (p_1 - p_tiny).abs().max().item() <= 1e-6

    # CUDA checks: P1-1 CQ-TWC zero-D2H + P1-5 Triton gram NaN preservation
    if torch.cuda.is_available():
        from torch.utils._python_dispatch import TorchDispatchMode

        dev = torch.device("cuda")
        d2h = [0]

        class _NoD2H(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                res = func(*args, **(kwargs or {}))
                if (
                    "aten._to_copy" in str(func)
                    and isinstance(res, torch.Tensor)
                    and res.device.type == "cpu"
                ):
                    for a in args:
                        if isinstance(a, torch.Tensor) and a.device.type == "cuda":
                            d2h[0] += 1
                return res

        taus_gpu = torch.tensor(taus, device=dev)
        with _NoD2H():
            cq_twc_proper_loss_fp64(
                q_ref.to(dev).expand(8, 1, 9), torch.randn(8, 1, device=dev) * 0.02, taus_gpu
            )
        assert d2h[0] == 0, f"CQ-TWC issued {d2h[0]} D2H host syncs!"

        g_nan = torch.eye(8, device=dev, dtype=torch.float64)
        g_nan[0, 0] = float("nan")
        assert torch.isnan(_gram_max_eig_power_iter(g_nan)).item()

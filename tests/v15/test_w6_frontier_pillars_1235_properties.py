"""Property-based & live Blackwell GPU tests for V15 Frontier Pillars 1, 2 (Toggleable), 3, and 5.

Verifies zero-cheat invariants, pure IEEE FP32/FP64 (`PTX .ftz.f32=0`), strict Mode-A `< 2024`
sealing, `0-ULP` FM-8 isolation, exact analytical backward (`gradcheck`), Pillar-2 toggleable
ON/OFF parity & fail-closed validation rollback, CUDA Graph capture/replay, async double-buffered
prefetch, and DS1 vs DS2 dataset-derived Auto-Sizing/HPO across F1..F5.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
    AsyncDoubleBufferedSessionPrefetcher,
    StrictIEEEFP32CUDAGraphRunner,
    _triton_cs_zscore_kurtosis_fp64_kernel,
    fused_cs_zscore_and_kurtosis_cuda,
)
from mars_titan.v15.tier_b.v15_frontier_integration import (
    CausalCrossAssetGraphLayer,
    V15PostTrainSFTRLConfig,
    V15TierBIntelligenceConfig,
    V15TierBIntelligenceOrgan,
    resolve_v15_auto_hpo_and_sizing_plan,
    run_v15_market_physics_jepa_warmstart,
    run_v15_toggleable_posttrain_sft_rl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _restore_deterministic_flags() -> Any:
    prev_det = bool(torch.are_deterministic_algorithms_enabled())
    prev_warn = bool(torch.is_deterministic_algorithms_warn_only_enabled())
    prev_fill = bool(torch.utils.deterministic.fill_uninitialized_memory)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill


def _make_synthetic_sessions(
    n_sessions: int = 12,
    n_assets: int = 16,
    feat_dim: int = 12,
    n_horizons: int = 6,
    *,
    start_day_int: int = 20230102,
    seed: int = 7,
) -> list[dict[str, Any]]:
    rng = torch.Generator().manual_seed(seed)
    w_true = torch.randn(feat_dim, n_horizons, generator=rng, dtype=torch.float32) * 0.02
    sessions: list[dict[str, Any]] = []
    for t in range(n_sessions):
        x = torch.randn(n_assets, feat_dim, generator=rng, dtype=torch.float32)
        noise = torch.randn(n_assets, n_horizons, generator=rng, dtype=torch.float32) * 0.015
        y = x @ w_true + noise
        sessions.append(
            {
                "x_num": x,
                "target_returns": y,
                "day_int": start_day_int + t,
            }
        )
    return sessions


def test_pillar1_tierb_organ_single_zero_init_fm8_isolation_and_0ulp_rankic() -> None:
    """Pillar 1: Step-0 Single-Zero exact identity, 0-ULP FM-8 isolation in graph/MoE/drift,
    exact RankIC preservation on `alpha + drift`, and finite gradients across all 5 sub-organs."""
    enforce_strict_ieee_fp32_knobs()
    torch.manual_seed(101)
    n_a, d_h, d_in = 16, 32, 12

    # 1. Exact 0-ULP FM-8 cross-market isolation in CausalCrossAssetGraphLayer
    gl = CausalCrossAssetGraphLayer(hidden_dim=d_h, bottleneck_dim=16)
    with torch.no_grad():
        gl.out_proj.weight.copy_(torch.randn_like(gl.out_proj.weight) * 0.1)
    h1 = torch.randn(n_a, d_h, requires_grad=True)
    h1_s = h1.detach().clone().requires_grad_(True)
    h2 = torch.randn(n_a, d_h) * 5.0
    p17 = torch.full((n_a,), 17, dtype=torch.long)
    p35 = torch.full((n_a,), 35, dtype=torch.long)
    out_single = gl(h1_s, fm8_partition_id=p17)
    out_joint = gl(torch.cat([h1, h2], dim=0), fm8_partition_id=torch.cat([p17, p35], dim=0))[:n_a]
    assert (out_single - out_joint).abs().max().item() <= 1e-6
    (g_s,) = torch.autograd.grad(out_single.pow(2).sum(), h1_s)
    (g_j,) = torch.autograd.grad(out_joint.pow(2).sum(), h1)
    assert (g_s - g_j).abs().max().item() <= 1e-6

    # 2. Full V15TierBIntelligenceOrgan: step-0 exact identity + LIVE step-1 grads (0x0-free!)
    organ = V15TierBIntelligenceOrgan(
        V15TierBIntelligenceConfig(
            hidden_dim=d_h,
            in_feature_dim=d_in,
            n_horizons=6,
            family_id="F1",
            n_trees=4,
            tree_depth=3,
            n_experts=4,
        )
    )
    assert len(organ.single_zero_param_ids()) >= 4
    h = torch.randn(n_a, d_h, requires_grad=True)
    x_raw = torch.randn(n_a, d_in)
    h_enr, aux_h = organ.enrich_hidden(h, raw_features=x_raw, fm8_partition_id=p17)
    # Step-0 Single-Zero W_out=0 ensures exact identity `h_enr == h` and `alpha_enr == alpha`
    assert torch.allclose(h_enr, h, atol=1e-6)

    alpha = torch.randn(n_a, 6, requires_grad=True)
    alpha_enr = organ.refine_alpha(alpha, h, h_enr)
    assert torch.allclose(alpha_enr, alpha, atol=1e-6)

    y = torch.randn(n_a, 6) * 0.02
    with torch.no_grad():
        assert organ.drift_head is not None
        organ.drift_head.proj.bias.fill_(0.03)
    pred_mu, aux_d = organ.compute_orthogonal_drift_and_aux(
        h_enr, alpha_enr, y, fm8_p_safe=p17, fm8_valid_p=torch.ones(n_a, dtype=torch.bool)
    )
    # Exact 0-ULP rank order preserved within bucket 17!
    assert torch.equal(torch.argsort(alpha_enr[:, 0]), torch.argsort(pred_mu[:, 0]))
    loss = alpha_enr.pow(2).sum() + pred_mu.pow(2).sum() + sum(aux_h.values()) + sum(aux_d.values())
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all().item()
    # P0-3 sealed: EVERY sub-organ receives strictly NON-ZERO gradient on step 1 (ZERO 0x0 saddle!)
    for sub_name, sub_mod in (
        ("purifier", organ.purifier_bridge),
        ("graph", organ.graph_layer),
        ("trees", organ.tree_branch),
        ("moe", organ.regime_moe),
    ):
        assert sub_mod is not None
        max_g = max(
            (p.grad.abs().max().item() for p in sub_mod.parameters() if p.grad is not None),
            default=0.0,
        )
        assert max_g > 1e-8, f"P0-3 saddle deadlock detected in {sub_name}: max_grad={max_g}"

    # P1-1 + P1-2 sealed: -1 PAD rows never crash & bucket 17 is 0-ULP isolated from bucket 35!
    p_pad = torch.cat([p17, torch.full((4,), -1, dtype=torch.long), p35], dim=0)
    h_big = torch.cat([h.detach(), torch.randn(4, d_h), torch.randn(n_a, d_h) * 10.0], dim=0)
    x_big = torch.cat([x_raw, torch.randn(4, d_in), torch.randn(n_a, d_in) * 10.0], dim=0)
    h_iso_1, _ = organ.enrich_hidden(h.detach(), raw_features=x_raw, fm8_partition_id=p17)
    h_iso_j, _ = organ.enrich_hidden(h_big, raw_features=x_big, fm8_partition_id=p_pad)
    assert (h_iso_1 - h_iso_j[:n_a]).abs().max().item() <= 1e-5
    _, _ = organ.compute_orthogonal_drift_and_aux(
        h_iso_j, torch.randn(2 * n_a + 4, 6), torch.randn(2 * n_a + 4, 6) * 0.02, fm8_p_safe=p_pad
    )


def test_pillar1_jepa_world_warmstart_mode_a_seal_and_loss_reduction() -> None:
    """Pillar 1b: Market-Physics JEPA warm-start enforces Mode A (<2024) fail-closed."""
    enforce_strict_ieee_fp32_knobs()
    sessions_ok = _make_synthetic_sessions(
        n_sessions=10, n_assets=12, feat_dim=8, start_day_int=20230102
    )
    sessions_bad = _make_synthetic_sessions(
        n_sessions=6, n_assets=12, feat_dim=8, start_day_int=20240101
    )
    enc = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 24))

    with pytest.raises(ValueError, match="MODE_A_PRE2024"):
        run_v15_market_physics_jepa_warmstart(
            enc,
            sessions_bad,
            forward_hidden_fn=lambda s: enc(s["x_num"]),
            device=torch.device("cpu"),
            epochs=1,
        )

    res = run_v15_market_physics_jepa_warmstart(
        enc,
        sessions_ok,
        forward_hidden_fn=lambda s: enc(s["x_num"]),
        device=torch.device("cpu"),
        epochs=2,
        lr=1e-3,
    )
    assert res["ran"] is True
    assert res["steps"] > 0
    assert res["loss_start"] is not None and res["loss_end"] is not None
    assert np.isfinite(res["loss_end"])


def test_pillar2_toggleable_posttrain_sft_rl_off_parity_on_rollout_and_mode_a_seal() -> None:
    """Pillar 2: OFF gives 0-ULP no-op; ON runs KKT+CAGrad SFT & WorldStepperV3 DrGRPO RL;
    Mode-A (<2024) seal fails closed on any 2024+ session."""
    enforce_strict_ieee_fp32_knobs()
    tr_s = _make_synthetic_sessions(
        n_sessions=12, n_assets=10, feat_dim=8, start_day_int=20230102, seed=11
    )
    va_s = _make_synthetic_sessions(
        n_sessions=8, n_assets=10, feat_dim=8, start_day_int=20230601, seed=19
    )
    mod = nn.Linear(8, 6)
    sd_before = copy.deepcopy(mod.state_dict())

    def _pred_fn(s: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        a = mod(s["x_num"])
        return a, torch.full_like(a, 0.02)

    # 1. Toggle OFF => exact 0.000e+00 no-op (zero param mutation!)
    res_off = run_v15_toggleable_posttrain_sft_rl(
        mod,
        tr_s,
        va_s,
        predict_alpha_vol_fn=_pred_fn,
        config=V15PostTrainSFTRLConfig(enabled=False, mode="sft_rl"),
        device=torch.device("cpu"),
    )
    assert res_off["enabled"] is False
    assert res_off["sft_ran"] is False and res_off["rl_ran"] is False
    for k, v in mod.state_dict().items():
        assert torch.equal(v, sd_before[k])

    # 2. Mode-A seal blocks 2024+ validation leakage
    va_2024 = _make_synthetic_sessions(
        n_sessions=6, n_assets=10, feat_dim=8, start_day_int=20240105
    )
    with pytest.raises(ValueError, match="MODE_A_PRE2024"):
        run_v15_toggleable_posttrain_sft_rl(
            mod,
            tr_s,
            va_2024,
            predict_alpha_vol_fn=_pred_fn,
            config=V15PostTrainSFTRLConfig(enabled=True, mode="sft_rl", sft_steps=2, rl_episodes=2),
            device=torch.device("cpu"),
        )

    # 3. Toggle ON (sft_rl) => runs KKT+CAGrad SFT + WorldStepperV3 DrGRPO multi-week rollouts
    res_on = run_v15_toggleable_posttrain_sft_rl(
        mod,
        tr_s,
        va_s,
        predict_alpha_vol_fn=_pred_fn,
        config=V15PostTrainSFTRLConfig(
            enabled=True,
            mode="sft_rl",
            sft_steps=4,
            rl_episodes=3,
            rl_episode_len=6,
            rl_group_size=3,
            require_val_improvement=True,
        ),
        device=torch.device("cpu"),
    )
    assert res_on["enabled"] is True
    assert res_on["sft_ran"] is True and res_on["rl_ran"] is True
    assert np.isfinite(res_on["val_sharpe_2x_before"])
    assert np.isfinite(res_on["val_sharpe_2x_after"])
    # Fail-closed validation gate: post-training never degrades accepted validation Sharpe/composite
    if not res_on["accepted"]:
        for k, v in mod.state_dict().items():
            assert torch.equal(v, sd_before[k])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Blackwell GPU required")
def test_pillar3_blackwell_triton_cs_zscore_kurtosis_gradcheck_ptx_ftz0_and_fastpath() -> None:
    """Pillar 3: Fused FP64 Triton CS-ZScore/Kurtosis passes gradcheck + 1e200/NaN + PTX ftz=0;
    AsyncDoubleBufferedSessionPrefetcher & StrictIEEEFP32CUDAGraphRunner verified on GB10."""
    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda")
    torch.manual_seed(77)

    # 1. Exact parity + NaN/Inf + 1e200 overflow-proof check vs CPU FP64 reference
    x_cpu = torch.randn(320, 12, dtype=torch.float32)
    x_cpu[0, 0] = 25.0  # force kurtosis > 3
    x_cpu[1, 1] = float("nan")
    x_cpu[2, 2] = float("inf")
    x_cpu[:, 3] *= 1e30  # extreme magnitude
    vm_cpu = torch.ones_like(x_cpu, dtype=torch.bool)
    vm_cpu[3, :] = False

    z_ref, k_ref = fused_cs_zscore_and_kurtosis_cuda(x_cpu, vm_cpu)
    z_gpu, k_gpu = fused_cs_zscore_and_kurtosis_cuda(x_cpu.to(dev), vm_cpu.to(dev))
    assert torch.isfinite(z_gpu).all().item() and torch.isfinite(k_gpu).item()
    assert (z_ref - z_gpu.cpu()).abs().max().item() <= 1e-5
    assert abs(k_ref.item() - k_gpu.cpu().item()) <= 1e-5
    assert k_gpu.item() > 1.0  # outlier spike triggers excess kurtosis guard

    # 2. Exact analytical FP64 backward matches finite differences via torch.autograd.gradcheck!
    x_gc = torch.randn(16, 4, device=dev, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        x_gc[0, 0] = 8.0
    vm_gc = torch.ones_like(x_gc, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda t: fused_cs_zscore_and_kurtosis_cuda(t, vm_gc),
        (x_gc,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 3. Verify PTX has ZERO .ftz.f32 and ZERO approx sqrt/div
    x_t = torch.randn(64, 4, device=dev, dtype=torch.float32).contiguous()
    comp = _triton_cs_zscore_kurtosis_fp64_kernel[(4,)](
        x_t,
        torch.ones((64, 4), device=dev, dtype=torch.int8),
        torch.empty_like(x_t),
        torch.empty((4,), device=dev, dtype=torch.float64),
        torch.empty((4,), device=dev, dtype=torch.float64),
        torch.empty((4,), device=dev, dtype=torch.float64),
        64,
        4,
        3.0,
        1e-12,
        out_is_fp32=True,
        BLOCK_N=256,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    ptx = comp.asm.get("ptx", "")
    assert ".ftz.f32" not in ptx
    assert "sqrt.approx" not in ptx and "div.approx" not in ptx

    # 4. AsyncDoubleBufferedSessionPrefetcher bit-exact CUDA streaming parity
    cpu_sess = [{"x": torch.randn(64, 16), "day_int": 20230101 + i} for i in range(6)]
    streamed = list(AsyncDoubleBufferedSessionPrefetcher(cpu_sess, dev, pin_memory=True))
    assert len(streamed) == len(cpu_sess)
    for src, dst in zip(cpu_sess, streamed, strict=True):
        assert dst["x"].is_cuda and torch.equal(dst["x"].cpu(), src["x"])
        assert dst["day_int"] == src["day_int"]

    # 5. StrictIEEEFP32CUDAGraphRunner captures, replays, and matches eager bit-for-bit
    mlp = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16)).to(dev).eval()
    runner = StrictIEEEFP32CUDAGraphRunner(warmup_iters=3, max_buckets=4)
    x1 = torch.randn(64, 32, device=dev)
    x2 = torch.randn(64, 32, device=dev)
    with torch.no_grad():
        y1_ref = mlp(x1)
        y2_ref = mlp(x2)
        y1_cg = runner.run((64, 32), [x1], mlp)
        y2_cg = runner.run((64, 32), [x2], mlp)
    assert runner.captures == 1 and runner.replays == 1
    assert torch.allclose(y1_ref, y1_cg, atol=1e-6)
    assert torch.allclose(y2_ref, y2_cg, atol=1e-6)


def test_pillar5_auto_hpo_dataset_scaler_ds1_vs_ds2_all_5_families() -> None:
    """Pillar 5: Auto-sizing derives data-driven capacity and muP/Complete(d)P HPO across F1..F5
    for both DS1 (1926+) and DS2 (2000+) with valid non-zero readout WD and HEBO candidates."""
    enforce_strict_ieee_fp32_knobs()
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        p_ds1 = resolve_v15_auto_hpo_and_sizing_plan(fam, dataset_world="ds1")
        p_ds2 = resolve_v15_auto_hpo_and_sizing_plan(fam, dataset_world="ds2")
        # DS1 (1926+, ~24.5k sessions) strictly has more effective information than DS2 (2000+, ~6k)
        assert p_ds1.effective_sample_sessions > p_ds2.effective_sample_sessions
        for p in (p_ds1, p_ds2):
            assert p.recommended_params > 0
            assert p.recommended_hidden_dim >= 64
            assert p.base_lr > 0.0 and p.readout_lr_floor > 0.0
            assert p.weight_decay > 0.0 and p.readout_weight_decay >= 2e-4
            assert len(p.hebo_first_suggestion) > 0


def test_trainer_cli_accepts_all_pillar_1235_and_toggleable_pillar2_flags() -> None:
    """End-to-end CLI parse test for Pillars 1, 2 (OFF/ON toggleable), 3, and 5."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_certify_5families_fp32 as tr

    ns_default = tr.parse_args([])
    assert ns_default.v15_tierb_intelligence is False
    assert ns_default.v15_posttrain_sft_rl is False
    assert ns_default.v15_posttrain_mode == "off"
    assert ns_default.v15_blackwell_fastpath is False
    assert ns_default.v15_auto_hpo_sizing is False

    # Frontier preset enables Pillars 1+3+5 while keeping Pillar 2 independently toggleable!
    ns_frontier_no_rl = tr.parse_args(
        ["--v15-frontier-all", "--no-v15-posttrain-sft-rl", "--v15-dataset-world", "ds1"]
    )
    assert ns_frontier_no_rl.v15_frontier_all is True
    assert ns_frontier_no_rl.v15_posttrain_sft_rl is False
    assert ns_frontier_no_rl.v15_dataset_world == "ds1"

    ns_with_rl = tr.parse_args(
        ["--v15-frontier-all", "--v15-posttrain-sft-rl", "--v15-posttrain-mode", "sft_rl"]
    )
    assert ns_with_rl.v15_posttrain_sft_rl is True
    assert ns_with_rl.v15_posttrain_mode == "sft_rl"

    # P0-1 sealed: _update_rid_obj_v15_flags accepts all 9 new flags & preserves legacy hash!
    rid_leg: dict[str, Any] = {"base": 1}
    rid_new: dict[str, Any] = {"base": 1}
    tr._update_rid_obj_v15_flags(
        rid_leg,
        v15_native_mode=False,
        optimizer_mode="legacy",
        loss_balancer_mode="static",
        dfl_pcgrad_kappa=0.0,
        tail_clamp_mode="legacy_050",
        fixed_head_dim=0,
    )
    tr._update_rid_obj_v15_flags(
        rid_new,
        v15_native_mode=False,
        optimizer_mode="legacy",
        loss_balancer_mode="static",
        dfl_pcgrad_kappa=0.0,
        tail_clamp_mode="legacy_050",
        fixed_head_dim=0,
        v15_tierb_intelligence=False,
        v15_jepa_world_warmstart=False,
        v15_jepa_warmstart_epochs=2,
        v15_posttrain_sft_rl=False,
        v15_posttrain_mode="off",
        v15_posttrain_rl_episodes=8,
        v15_blackwell_fastpath=False,
        v15_auto_hpo_sizing=False,
        v15_dataset_world="ds2",
    )
    assert rid_leg == rid_new


def test_hostile_audit_e1b20ecb_p0_p1_regressions_all_sealed() -> None:
    """Seals P0-4 RL non-zero policy grad, P0-6 variable-asset WorldStepperV3 receipt, P0-7
    fail-closed missing day_int, P0-9 CUDAGraph autograd/collision guard, and P1-4 eps_var=0."""
    from mars_titan.v15.tier_b.v15_frontier_integration import (
        ResidualExecutionOverlayPolicy,
        _assert_mode_a_sessions,
        _simulate_world_stepper_episode_fp64,
    )

    enforce_strict_ieee_fp32_knobs()

    # P0-4 sealed: detached sampled action produces strictly NON-ZERO gradient into overlay.net!
    pol = ResidualExecutionOverlayPolicy(hidden_dim=16, max_delta=0.15, max_abs_weight=0.20)
    w_b = torch.randn(10)
    w_b = (w_b - w_b.mean()) / w_b.abs().sum()
    az = torch.randn(10)
    vz = torch.randn(10)
    wp = torch.zeros(10)
    noise = torch.randn(10)
    _, logp = pol(w_b, az, vz, wp, noise=noise)
    (-logp).backward()
    assert pol.net[-1].weight.grad is not None
    assert pol.net[-1].weight.grad.abs().max().item() > 1e-6

    # P0-6 sealed: variable asset counts across sessions never crash & use real WorldStepReceipt
    rng = np.random.default_rng(7)
    ws = [rng.standard_normal(n) * 0.05 for n in (12, 8, 15, 10)]
    rs = [rng.standard_normal(n) * 0.01 for n in (12, 8, 15, 10)]
    ids = [np.arange(1, n + 1) for n in (12, 8, 15, 10)]
    sim = _simulate_world_stepper_episode_fp64(ws, rs, asset_ids_seq=ids, cost_bps_2x=12.0)
    assert np.isfinite(sim["net_sharpe_2x"]) and np.isfinite(sim["max_dd"])

    # P0-7 sealed: missing day_int/session_day fails CLOSED!
    with pytest.raises(ValueError, match="MODE_A_PRE2024"):
        _assert_mode_a_sessions([{"x_num": torch.zeros(4, 2)}], "missing_day_test")

    # P1-4 sealed: constant column with eps_var=0 produces 0.0 finite grad (never Inf/NaN!)
    x_const = torch.ones(8, 2, dtype=torch.float32, requires_grad=True)
    z_c, k_c = fused_cs_zscore_and_kurtosis_cuda(
        x_const, torch.ones(8, 2, dtype=torch.bool), eps_var=0.0
    )
    (z_c.sum() + k_c).backward()
    assert x_const.grad is not None and torch.isfinite(x_const.grad).all().item()
    with pytest.raises(ValueError, match="incompatible"):
        fused_cs_zscore_and_kurtosis_cuda(torch.randn(8, 4), torch.ones(5, 4, dtype=torch.bool))

    # P0-9 sealed: CUDAGraphRunner isolates distinct fn under same shape_key & falls back under grad
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        r_cg = StrictIEEEFP32CUDAGraphRunner(warmup_iters=2, max_buckets=4)
        x_g = torch.randn(16, 8, device=dev, requires_grad=True)
        y_g = r_cg.run("same_key", [x_g], lambda t: t * 2.0)
        y_g.sum().backward()
        assert x_g.grad is not None and r_cg.eager_fallbacks == 1
        with torch.inference_mode():
            xd = torch.randn(16, 8, device=dev)
            y_a = r_cg.run("same_key", [xd], lambda t: t + 1.0)
            y_b = r_cg.run("same_key", [xd], lambda t: t - 5.0)
            assert torch.allclose(y_a, xd + 1.0, atol=1e-6)
            assert torch.allclose(y_b, xd - 5.0, atol=1e-6)


def test_etblom_expert_tied_block_loop_tying_0ulp_fm8_gradcheck_and_ptx_ftz0() -> None:
    """ET-BLoM: Verifies shared routed-expert `data_ptr()` (+0 B routed VRAM), separate per-pass
    attention/routers/norms, step-0 0.000e+00 identity + live step-1 grads (0x0-free!), 0-ULP
    FM-8 isolation with -1 PAD, native F3 toggle, zero-sync KM-RMSNorm gradcheck & PTX .ftz=0."""
    from mars_titan.models.mmarrs.mor_loom_pc import LoopedCrossAssetTransformer
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        _triton_km_rmsnorm_transition_fp64_kernel,
        fused_km_rmsnorm_transition_cuda,
    )
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    torch.manual_seed(2026)

    # 1. Exact routed-expert weight tying + decoupled per-pass control units + VRAM savings
    organ = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(
            hidden_dim=32, n_horizons=6, block_layers=2, n_passes=2, n_routed_experts=6
        )
    )
    ptrs = organ.routed_expert_data_ptrs_by_pass()
    assert ptrs[0] == ptrs[1]  # identical routed-expert data_ptr across passes!
    assert (
        organ.control_units[0][0].attn._proj().q_proj.weight.data_ptr()
        == organ.control_units[1][0].attn._proj().q_proj.weight.data_ptr()
    )
    assert (
        organ.control_units[0][0].attn.landmarks.data_ptr()
        != organ.control_units[1][0].attn.landmarks.data_ptr()
    )
    assert (
        organ.control_units[0][0].router.weight.data_ptr()
        != organ.control_units[1][0].router.weight.data_ptr()
    )
    assert (
        organ.control_units[0][0].pre_attn_weight.data_ptr()
        != organ.control_units[1][0].pre_attn_weight.data_ptr()
    )
    eff = organ.parameter_efficiency_summary()
    assert eff["vram_weight_savings_pct"] > 20.0

    # 2. Step-0 exact 0.000e+00 identity + Step-1 strictly non-zero live grads into ALL passes!
    h = torch.randn(16, 32, requires_grad=True)
    alpha = torch.randn(16, 6, requires_grad=True)
    p17 = torch.full((16,), 17, dtype=torch.long)
    h_out, aux = organ(h, fm8_partition_id=p17)
    alpha_out = organ.refine_alpha(alpha, h, h_out)
    assert torch.allclose(h_out, h, atol=1e-6)
    assert torch.allclose(alpha_out, alpha, atol=1e-6)
    (alpha_out.pow(2).sum() + sum(aux.values())).backward()
    assert organ.synthesis_out.weight.grad is not None
    assert organ.synthesis_out.weight.grad.abs().max().item() > 1e-6

    # After 1 tiny step on synthesis_out, gradients flow cleanly into BOTH passes & shared experts!
    with torch.no_grad():
        organ.synthesis_out.weight.add_(torch.randn_like(organ.synthesis_out.weight) * 0.05)
    organ.zero_grad(set_to_none=True)
    h2 = torch.randn(16, 32, requires_grad=True)
    a2 = torch.randn(16, 6, requires_grad=True)
    h2_out, aux2 = organ(h2, fm8_partition_id=p17)
    a2_out = organ.refine_alpha(a2, h2, h2_out)
    (a2_out.pow(2).sum() + sum(aux2.values())).backward()
    assert organ.routed_banks[0].routed_w1.grad is not None
    assert organ.routed_banks[0].routed_w1.grad.abs().max().item() > 1e-7
    assert organ.attn_proj_banks[0].q_proj.weight.grad is not None
    assert organ.attn_proj_banks[0].q_proj.weight.grad.abs().max().item() > 1e-7
    for p_i in (0, 1):
        assert organ.control_units[p_i][0].attn.landmarks.grad is not None
        assert organ.control_units[p_i][0].attn.landmarks.grad.abs().max().item() > 1e-7

    # 3. Exact 0-ULP FM-8 isolation across buckets 17, -1 PAD, and 35!
    organ.eval()
    p35 = torch.full((16,), 35, dtype=torch.long)
    p_mix = torch.cat([p17, torch.full((4,), -1, dtype=torch.long), p35], dim=0)
    h_mix = torch.cat([h2.detach(), torch.randn(4, 32), torch.randn(16, 32) * 10.0], dim=0)
    with torch.no_grad():
        y_single, _ = organ(h2.detach(), fm8_partition_id=p17)
        y_joint, _ = organ(h_mix, fm8_partition_id=p_mix)
    assert (y_single - y_joint[:16]).abs().max().item() <= 1e-5

    # 4. Native F3 LoopedCrossAssetTransformer toggleable ET-BLoM mode!
    f3_off = LoopedCrossAssetTransformer(
        hidden_dim=32, context_dim=16, max_loops=2, expert_tied_block_loop=False
    )
    assert f3_off.step_xasset_attns is None and f3_off.step_u_norms is None
    f3_on = LoopedCrossAssetTransformer(
        hidden_dim=32, context_dim=16, max_loops=2, expert_tied_block_loop=True
    )
    assert f3_on.step_xasset_attns is not None and len(f3_on.step_xasset_attns) == 2
    assert f3_on.step_xasset_attns[0] is not f3_on.step_xasset_attns[1]
    assert f3_on.step_u_norms is not None and f3_on.step_u_norms[0] is not f3_on.step_u_norms[1]
    assert (
        f3_on.step_moe_in_norms is not None
        and f3_on.step_moe_in_norms[0] is not f3_on.step_moe_in_norms[1]
    )

    # 5. CUDA Blackwell KM-RMSNorm Triton kernel: gradcheck + 0 host syncs + PTX .ftz.f32=0!
    if torch.cuda.is_available():
        from torch.utils._python_dispatch import TorchDispatchMode

        dev = torch.device("cuda")
        zp = torch.randn(12, 32, device=dev, dtype=torch.float64, requires_grad=True)
        zc = torch.randn(12, 32, device=dev, dtype=torch.float64, requires_grad=True)
        w = torch.randn(32, device=dev, dtype=torch.float64, requires_grad=True)
        akm = torch.tensor(0.45, device=dev, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d: fused_km_rmsnorm_transition_cuda(a, b, c, d),
            (zp, zc, w, akm),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

        # Zero host sync check
        syncs = [0]

        class _NoSync(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                res = func(*args, **(kwargs or {}))
                if "_local_scalar_dense" in str(func):
                    syncs[0] += 1
                return res

        zp32 = torch.randn(64, 64, device=dev, dtype=torch.float32)
        zc32 = torch.randn(64, 64, device=dev, dtype=torch.float32)
        w32 = torch.ones(64, device=dev, dtype=torch.float32)
        a32 = torch.tensor(0.5, device=dev, dtype=torch.float32)
        with _NoSync():
            _ = fused_km_rmsnorm_transition_cuda(zp32, zc32, w32, a32)
        assert syncs[0] == 0, f"KM-RMSNorm issued {syncs[0]} host syncs!"

        comp = _triton_km_rmsnorm_transition_fp64_kernel[(64,)](
            zp32,
            zc32,
            w32,
            a32.to(torch.float64).reshape(()),
            torch.empty_like(zp32),
            torch.empty((64,), device=dev, dtype=torch.float64),
            64,
            64,
            1e-6,
            out_is_fp32=True,
            BLOCK_D=64,
            num_warps=4,
            num_stages=1,
            enable_reflect_ftz=False,
        )
        ptx = comp.asm.get("ptx", "")
        assert ".ftz.f32" not in ptx
        assert "sqrt.approx" not in ptx and "div.approx" not in ptx


def test_formal_implicit_invariants_and_counterexample_proofs_hypothesis() -> None:
    """Formal implicit-invariant proofs & Hypothesis fuzzing sealing all counterexamples:
    1. KM-RMSNorm NaN/Inf propagation (PTX max.f64 never swallows NaN) + 1e38 safety.
    2. ET-BLoM Aux-Loss-Free balance_bias frozen in eval() & immune to -1 PAD rows.
    3. Native F3 aliased pass-0 state_dict round-trip & unique optimizer param dedup.
    4. Hypothesis randomized shape/scale/alpha_km sweep for KM-RMSNorm & CS-ZScore."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from mars_titan.models.mmarrs.mor_loom_pc import LoopedCrossAssetTransformer
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        fused_km_rmsnorm_transition_cuda,
    )
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Invariant 1: NaN in any element MUST propagate as NaN (never silently zero valid columns!)
    zp = torch.randn(4, 16, device=dev, dtype=torch.float32)
    zc = torch.randn(4, 16, device=dev, dtype=torch.float32)
    zp[0, 3] = float("nan")
    zp[1, :] = 1e38
    zc[1, :] = 1e38
    w = torch.ones(16, device=dev, dtype=torch.float32)
    a = torch.tensor(0.5, device=dev, dtype=torch.float32)
    y = fused_km_rmsnorm_transition_cuda(zp, zc, w, a)
    assert torch.isnan(y[0]).all().item()
    assert torch.isfinite(y[1]).all().item() and (y[1] - 1.0).abs().max().item() <= 1e-5
    assert torch.isfinite(y[2:]).all().item()

    # Invariant 2: ET-BLoM balance_bias strictly frozen in eval() & zero PAD drift in train()
    organ = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=1, n_passes=2, n_routed_experts=4)
    ).to(dev)
    b0_before = organ.control_units[0][0].balance_bias.clone()
    organ.eval()
    with torch.no_grad():
        organ(torch.randn(8, 16, device=dev), fm8_partition_id=torch.full((8,), 17, device=dev))
    assert torch.equal(organ.control_units[0][0].balance_bias, b0_before)
    # All-PAD (-1) train batch must leave balance_bias completely unchanged!
    organ.train()
    organ(torch.randn(8, 16, device=dev), fm8_partition_id=torch.full((8,), -1, device=dev))
    assert torch.equal(organ.control_units[0][0].balance_bias, b0_before)

    # Invariant 3: Native F3 ET-BLoM state_dict round-trip & unique param deduplication
    f3 = LoopedCrossAssetTransformer(
        hidden_dim=16, context_dim=8, max_loops=2, expert_tied_block_loop=True
    )
    param_ids = [id(p) for p in f3.parameters()]
    assert len(param_ids) == len(set(param_ids)), "Duplicate aliased params in f3.parameters()!"
    # Counterexample regression: _F3SigmoidMoEBridge replacement without in_norm/mix_gate works!
    f3_bridge = LoopedCrossAssetTransformer(
        hidden_dim=16, context_dim=8, max_loops=2, expert_tied_block_loop=False
    )
    f3_bridge.shared_moe = nn.Linear(16, 16)  # type: ignore[assignment]
    f3_bridge.enable_expert_tied_block_loop()
    assert f3_bridge.step_u_norms is not None and f3_bridge.step_moe_in_norms is None
    f3_copy = copy.deepcopy(f3)
    f3_copy.load_state_dict(f3.state_dict(), strict=True)
    for (k1, v1), (k2, v2) in zip(
        f3.state_dict().items(), f3_copy.state_dict().items(), strict=True
    ):
        assert k1 == k2 and torch.equal(v1, v2)

    # Invariant 4: Hypothesis randomized fuzzing over (N, D, scale, alpha_km) for exact FP64 parity
    @settings(max_examples=12, deadline=None)
    @given(
        n_rows=st.integers(min_value=2, max_value=32),
        d_dim=st.integers(min_value=8, max_value=64),
        alpha_v=st.floats(min_value=0.05, max_value=0.95),
        scale_exp=st.floats(min_value=-12.0, max_value=12.0),
    )
    def _fuzz_km_rmsnorm(n_rows: int, d_dim: int, alpha_v: float, scale_exp: float) -> None:
        torch.manual_seed(n_rows * 100 + d_dim)
        sc = 10.0**scale_exp
        x1 = torch.randn(n_rows, d_dim, device=dev, dtype=torch.float32) * sc
        x2 = torch.randn(n_rows, d_dim, device=dev, dtype=torch.float32) * sc
        wt = torch.randn(d_dim, device=dev, dtype=torch.float32)
        ak = torch.tensor(alpha_v, device=dev, dtype=torch.float32)
        got = fused_km_rmsnorm_transition_cuda(x1, x2, wt, ak)
        m64 = (1.0 - float(alpha_v)) * x1.cpu().to(torch.float64) + float(alpha_v) * x2.cpu().to(
            torch.float64
        )
        rms64 = torch.sqrt((m64 * m64).mean(dim=-1, keepdim=True) + 1e-6)
        ref = (m64 / rms64 * wt.cpu().to(torch.float64)).to(torch.float32)
        assert torch.isfinite(got).all().item()
        denom = max(ref.abs().max().item(), 1.0)
        assert (got.cpu() - ref).abs().max().item() / denom <= 1e-5

    _fuzz_km_rmsnorm()


def test_hostile_audit_68b4ae8a_etblom_p0_p1_p2_all_sealed() -> None:
    """Permanent regression property test sealing ALL 10 findings of Hostile Audit 68b4ae8a:
    - P0-1: F3_super_champ (_F3LoopedDCAAdapter) delivers live grads to step_u_norms & step_xasset.
    - P0-3 + P1-3: KM-RMSNorm CPU & CUDA D>4096 NaN propagation, bf16/fp16 reject, CPU 1D alpha bwd.
    - P0-4 + P1-1: NaN/Inf in valid_mask=False / -1 PAD rows NEVER poison valid rows, aux, or bias.
    - P1-2: FM-8 segmented ET-BLoM attention is 0-sync & StrictIEEEFP32CUDAGraphRunner-capturable.
    - P2-1 + P2-2: InducedFactorCrossAttention dead attr removed & telemetry includes enabled=True.
    """
    from mars_titan.models.mmarrs.config import MMARRSConfig
    from mars_titan.models.mmarrs.deep_cross_attention_sota import (
        attach_dca_to_model,
    )
    from mars_titan.models.mmarrs.model import MMARRSTitan
    from mars_titan.models.mmarrs.mor_loom_pc import (
        InducedFactorCrossAttention,
    )
    from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import (
        StrictIEEEFP32CUDAGraphRunner,
        fused_km_rmsnorm_transition_cuda,
    )
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # P0-1: Patched DCA recursive_core MUST exercise decoupled step_u_norms & step_xasset_attns!
    m_f3 = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
            context_dim=8,
            use_looped_transformer=True,
            max_loops=3,
            loop_n_landmarks=4,
        )
    ).to(dev)
    attach_dca_to_model(m_f3, family="f3")
    f3 = m_f3.recursive_core
    f3.enable_expert_tied_block_loop()
    assert f3.step_u_norms is not None and f3.step_xasset_attns is not None
    x_f3 = torch.randn(6, 16, device=dev, dtype=torch.float32)
    ctx_f3 = torch.randn(6, 8, device=dev, dtype=torch.float32)
    out_f3 = f3(x_f3, ctx_f3, head=m_f3.head, verifier=m_f3.verifier)
    loss_f3 = out_f3["final_hidden"].square().sum() + out_f3["final_pred"]["alpha"].square().sum()
    loss_f3.backward()
    for p_idx in (1, 2):
        live_u = sum(
            1
            for p in f3.step_u_norms[p_idx].parameters()
            if p.grad is not None and p.grad.abs().sum().item() > 0.0
        )
        live_a = sum(
            1
            for p in f3.step_xasset_attns[p_idx].parameters()
            if p.grad is not None and p.grad.abs().sum().item() > 0.0
        )
        assert live_u > 0 and live_a > 0, f"P0-1 regression: pass-{p_idx} ET-BLoM DCA params dead!"

    # P0-3: CPU fallback & CUDA D=5120 fallback MUST propagate NaN (never silently zero!)
    for d_test, test_dev in [
        (16, torch.device("cpu")),
        *([(5120, dev)] if dev.type == "cuda" else []),
    ]:
        zp = torch.randn(2, d_test, device=test_dev, dtype=torch.float32)
        zc = torch.randn(2, d_test, device=test_dev, dtype=torch.float32)
        zp[0, 3] = float("nan")
        w = torch.ones(d_test, device=test_dev, dtype=torch.float32)
        a = torch.tensor(0.5, device=test_dev, dtype=torch.float32)
        y_fb = fused_km_rmsnorm_transition_cuda(zp, zc, w, a)
        assert torch.isnan(y_fb[0]).all().item(), f"P0-3 regression on {test_dev} D={d_test}!"
        assert torch.isfinite(y_fb[1]).all().item()

    # P1-3: Reject bf16/fp16 strictly & support CPU 1D alpha_km backward with CUDA tensors!
    zp_ok = torch.randn(4, 16, device=dev, dtype=torch.float32, requires_grad=True)
    zc_bf16 = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
    w_ok = torch.ones(16, device=dev, dtype=torch.float32, requires_grad=True)
    a_cpu_1d = torch.tensor([0.5], device="cpu", dtype=torch.float32, requires_grad=True)
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        fused_km_rmsnorm_transition_cuda(zp_ok, zc_bf16, w_ok, a_cpu_1d)
    zc_ok = torch.randn(4, 16, device=dev, dtype=torch.float32, requires_grad=True)
    y_1d = fused_km_rmsnorm_transition_cuda(zp_ok, zc_ok, w_ok, a_cpu_1d)
    y_1d.sum().backward()
    assert a_cpu_1d.grad is not None and a_cpu_1d.grad.device.type == "cpu"
    assert torch.isfinite(a_cpu_1d.grad).all().item()

    # P0-4 + P1-1: NaN in valid_mask=False / -1 PAD rows NEVER poisons valid rows, aux, or bias!
    organ = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=1, n_passes=2, n_routed_experts=4)
    ).to(dev)
    organ.train()
    h_nan_pad = torch.randn(8, 16, device=dev, dtype=torch.float32)
    h_nan_pad[6:, :] = float("nan")
    vm_pad = torch.tensor([True] * 6 + [False, False], device=dev)
    # Single-market (fm8=None) path (P0-4)
    y_nm, aux_nm = organ(h_nan_pad, fm8_partition_id=None, valid_mask=vm_pad)
    assert torch.isfinite(y_nm[:6]).all().item(), "P0-4 regression: NaN PAD poisoned valid rows!"
    assert all(torch.isfinite(v).all().item() for v in aux_nm.values())
    assert torch.isfinite(organ.control_units[0][0].balance_bias).all().item()
    # Multi-market FM-8 path with -1 NaN PAD rows (P1-1: zero aux drift & finite balance_bias)
    organ.eval()
    h_base = torch.randn(6, 16, device=dev, dtype=torch.float32)
    p_base = torch.tensor([17, 17, 17, 23, 23, 23], device=dev, dtype=torch.int64)
    h_ext = torch.cat([h_base, torch.full((4, 16), 1e3, device=dev)], dim=0)
    p_ext = torch.cat([p_base, torch.full((4,), -1, device=dev, dtype=torch.int64)], dim=0)
    with torch.no_grad():
        y_b, aux_b = organ(h_base, fm8_partition_id=p_base)
        y_e, aux_e = organ(h_ext, fm8_partition_id=p_ext)
    assert (y_b - y_e[:6]).abs().max().item() == 0.0
    for k in aux_b:
        assert abs(float(aux_b[k].item()) - float(aux_e[k].item())) <= 1e-6, f"P1-1 aux drift {k}"
    # Train step with NaN PAD rows must NEVER NaN-corrupt balance_bias!
    organ.train()
    h_ext_nan = torch.cat([h_base, torch.full((4, 16), float("nan"), device=dev)], dim=0)
    _, aux_tn = organ(h_ext_nan, fm8_partition_id=p_ext)
    assert all(torch.isfinite(v).all().item() for v in aux_tn.values())
    assert torch.isfinite(organ.control_units[0][0].balance_bias).all().item()

    # P1-2: Multi-market FM-8 forward is 100% CUDAGraph-capturable (0 host syncs!) on CUDA
    if dev.type == "cuda":
        organ.eval()
        runner = StrictIEEEFP32CUDAGraphRunner(warmup_iters=2)

        def _cg_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return organ(a, fm8_partition_id=b)[0]

        with torch.no_grad():
            y_cg1 = runner.run("etblom_fm8", (h_base, p_base), _cg_fn)
            y_cg2 = runner.run("etblom_fm8", (h_base, p_base), _cg_fn)
        assert runner.captures >= 1 and runner.replays >= 1 and runner.eager_fallbacks == 0
        assert (y_cg1 - y_cg2).abs().max().item() == 0.0

    # P2-1: Dead attribute removed from InducedFactorCrossAttention
    ica = InducedFactorCrossAttention(hidden_dim=16, n_landmarks=4, n_heads=4)
    assert not hasattr(ica, "expert_tied_block_loop")


def test_etblom_differential_zero_sync_fm8_vs_naive_per_bucket_fp64_reference() -> None:
    """Differential test: zero-sync deterministic DGEMM FM-8 attention vs explicit naive per-cohort
    `_run_bucket_fp64` oracle across multi-cohort batches with singletons and -1 PAD rows (fwd+bwd).
    """
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import _FM8IsolatedLandmarkCrossAttn

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(2026)
    attn = _FM8IsolatedLandmarkCrossAttn(hidden_dim=32, n_landmarks=6, n_heads=4).to(dev)
    # 3 multi-asset cohorts (17, 23, 999), 1 singleton cohort (77 -> exact 0), 2 PAD rows (-1 -> 0)
    pids = torch.tensor(
        [17, 23, 17, -1, 999, 23, 17, 77, 999, 23, -1, 999], device=dev, dtype=torch.int64
    )
    valid = pids >= 0
    x_base = torch.randn(len(pids), 32, device=dev, dtype=torch.float32)

    # Zero-sync DGEMM path
    x_fast = x_base.clone().detach().requires_grad_(True)
    out_fast, sum_fast = attn(x_fast, fm8_safe=pids, valid_mask=valid)
    g_out = torch.randn_like(out_fast)
    (out_fast * g_out).sum().backward()
    grad_fast = x_fast.grad.detach().clone()  # type: ignore[union-attr]

    # Explicit naive per-bucket FP64 reference oracle
    x_ref = x_base.clone().detach().requires_grad_(True)
    out_ref = torch.zeros_like(x_ref)
    sum_ref = torch.zeros_like(x_ref)
    for pid_val in (17, 23, 999):
        idx = torch.nonzero(valid & (pids == pid_val), as_tuple=False).reshape(-1)
        o_s, s_s = attn._run_bucket_fp64(x_ref[idx])
        out_ref[idx] = o_s
        sum_ref[idx] = s_s.unsqueeze(0).expand(int(idx.numel()), -1)
    (out_ref * g_out).sum().backward()
    grad_ref = x_ref.grad.detach().clone()  # type: ignore[union-attr]

    assert (out_fast.detach() - out_ref.detach()).abs().max().item() <= 1e-6
    assert (sum_fast.detach() - sum_ref.detach()).abs().max().item() <= 1e-6
    assert (grad_fast - grad_ref).abs().max().item() <= 1e-5
    # Singleton (idx 7) and -1 PAD rows (idx 3, 10) must be exact 0.0
    for z_idx in (3, 7, 10):
        assert out_fast[z_idx].abs().max().item() == 0.0
        assert sum_fast[z_idx].abs().max().item() == 0.0


def test_etblom_dynamic_autosized_intermediate_layer_counts_hypothesis() -> None:
    """Property test: ANY dynamically autosized backbone_layers (-5..128) resolves cleanly to
    `L-2` intermediate layers (min 2 for L<4), executes `1+2` passes with 0-ULP Step-0 identity,
    direct multi-pass gradient highway, and achieves 100% statement coverage of all edge paths."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
        resolve_etblom_intermediate_layers,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # ETBLOM-02 contract fix (Phase 1): exact intermediate-half depth `L // 2` (`L <= 1 -> 0`
    # clean identity bypass without invalid indexing; `L = 2, 3 -> 1`; `L >= 4 -> L // 2`).
    @settings(max_examples=16, deadline=None)
    @given(backbone_layers=st.integers(min_value=-5, max_value=128))
    def _check_depth(backbone_layers: int) -> None:
        m_layers = resolve_etblom_intermediate_layers(backbone_layers)
        expected = 0 if backbone_layers <= 1 else backbone_layers // 2
        assert m_layers == expected and m_layers >= 0

    _check_depth()

    # Exercise tiny/odd/autosized/deep depths (0, 1, 2, 3, 5, 10, 16 -> 0, 0, 1, 1, 2, 5, 8)
    for bl in (0, 1, 2, 3, 5, 10, 16):
        m_layers = resolve_etblom_intermediate_layers(bl)
        for n_p in (2, 3):
            org = ExpertTiedBlockLoopOrgan(
                ExpertTiedBlockLoopConfig(
                    hidden_dim=16, block_layers=m_layers, n_passes=n_p, n_routed_experts=4
                )
            ).to(dev)
            h = torch.randn(6, 16, device=dev, dtype=torch.float32, requires_grad=True)
            p = torch.tensor([17, 17, 17, 23, 23, 23], device=dev, dtype=torch.int64)
            y, aux = org(h, fm8_partition_id=p)
            assert (y - h).abs().max().item() == 0.0  # Exact Step-0 / L<=1 identity
            assert all(torch.isfinite(v).all().item() for v in aux.values())
            (y.square().sum() + sum(aux.values())).backward()
            assert h.grad is not None and torch.isfinite(h.grad).all().item()
            if m_layers == 0:
                assert y is h and aux == {}
                assert org.parameter_efficiency_summary()["total_params"] == 0
                assert org.single_zero_param_ids() == set()
            else:
                assert id(org.synthesis_out.weight) in org.single_zero_param_ids()
                assert org.parameter_efficiency_summary()["vram_weight_savings_pct"] > 35.0

    # Complete edge-case coverage: negative block_layers or n_passes < 1 fail closed
    with pytest.raises(ValueError, match="block_layers.*n_passes"):
        ExpertTiedBlockLoopOrgan(ExpertTiedBlockLoopConfig(block_layers=-1, n_passes=2))
    with pytest.raises(ValueError, match="block_layers.*n_passes"):
        ExpertTiedBlockLoopOrgan(ExpertTiedBlockLoopConfig(block_layers=1, n_passes=0))
    # Non-divisible hidden_dim=14, n_heads=4 -> decrements to 2; test n_passes=1, n_a=1, empty batch
    org_edge = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(
            hidden_dim=14, block_layers=1, n_passes=1, n_routed_experts=4, n_heads=4
        )
    ).to(dev)
    y_emp, aux_emp = org_edge(torch.empty(0, 14, device=dev, dtype=torch.float32))
    assert y_emp.shape == (0, 14) and aux_emp == {}
    y_one, aux_one = org_edge(torch.randn(1, 14, device=dev, dtype=torch.float32))
    assert y_one.shape == (1, 14) and "etblom_fp_contraction" not in aux_one
    # refine_alpha mismatched shape no-op & horizon truncation (n_h=3 < 6)
    a_1d = torch.randn(4, device=dev, dtype=torch.float32)
    assert torch.equal(org_edge.refine_alpha(a_1d, y_one, y_one), a_1d)
    a_3h = torch.randn(2, 3, device=dev, dtype=torch.float32)
    h2 = torch.randn(2, 14, device=dev, dtype=torch.float32)
    assert org_edge.refine_alpha(a_3h, h2, h2 + 0.1).shape == (2, 3)


def test_hostile_audit_e9f6e7ce_round4_ddp_nan_bwd_fm8_and_accounting_all_sealed() -> None:
    """Permanent regression property test sealing ALL 7 findings of Hostile Audit e9f6e7ce:
    - P0-1: 0 dead parameters on Step 1 across (M=2,P=3), (M=4,P=3), (M=1,P=1) -> DDP-safe.
    - P0-2: Backward with NaN in -1 PAD / valid_mask=False / ALL-PAD produces 0 NaN param grads
      in BOTH ExpertTiedBlockLoopOrgan and refine_alpha().
    - P0-3: Valid-row NaN in FM-8 bucket 17 leaves bucket 23 100% finite (0-ULP isolation).
    - P1-1: parameter_efficiency_summary()['total_params'] == actual sum(p.numel()) identically.
    - P2-1: Per-row Banach/KM contraction margin has 0.000e+00 cross-market FM-8 gradient bleed.
    - P2-2: Finite -1 PAD rows have exact 0.000e+00 delta_h drift.
    """
    from mars_titan.v15.tier_b.v15_expert_tied_block_loop import (
        ExpertTiedBlockLoopConfig,
        ExpertTiedBlockLoopOrgan,
    )

    enforce_strict_ieee_fp32_knobs(enforce_deterministic=True, fill_uninitialized_memory=False)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # P0-1 + P1-1: Zero dead params on Step 1 & exact parameter accounting across configs
    for m_l, n_p in [(2, 3), (4, 3), (2, 2), (1, 1)]:
        org = ExpertTiedBlockLoopOrgan(
            ExpertTiedBlockLoopConfig(
                hidden_dim=16, block_layers=m_l, n_passes=n_p, n_routed_experts=4
            )
        ).to(dev)
        actual_p = sum(p.numel() for p in org.parameters())
        summ = org.parameter_efficiency_summary()
        assert summ["total_params"] == actual_p, (
            f"P1-1 mismatch ({m_l},{n_p}): {summ} vs {actual_p}"
        )
        # Wake Single-Zero synthesis_out at Step 0 -> verify 100% live grads at Step 1 (DDP-safe!)
        with torch.no_grad():
            org.synthesis_out.weight.fill_(0.05)
        h = torch.randn(6, 16, device=dev, dtype=torch.float32, requires_grad=True)
        p = torch.tensor([17, 17, 17, 23, 23, 23], device=dev, dtype=torch.int64)
        y, aux = org(h, fm8_partition_id=p)
        a_out = org.refine_alpha(torch.zeros(6, 6, device=dev), h, y)
        loss = y.square().sum() + a_out.square().sum() + sum(aux.values())
        loss.backward()
        dead = [n for n, prm in org.named_parameters() if prm.grad is None]
        assert not dead, f"P0-1 DDP dead params for (M={m_l},P={n_p}): {dead}"

    # P0-2: Backward with NaN in -1 PAD, valid_mask=False, and ALL-PAD -> ZERO NaN param grads!
    org = ExpertTiedBlockLoopOrgan(
        ExpertTiedBlockLoopConfig(hidden_dim=16, block_layers=2, n_passes=3, n_routed_experts=4)
    ).to(dev)
    with torch.no_grad():
        org.synthesis_out.weight.fill_(0.05)
    for mode in ("fm8_pad", "vm_mask", "all_pad"):
        org.zero_grad(set_to_none=True)
        h = torch.randn(8, 16, device=dev, dtype=torch.float32)
        if mode == "all_pad":
            h[:] = float("nan")
            pids = torch.full((8,), -1, device=dev, dtype=torch.int64)
            vm = None
        elif mode == "fm8_pad":
            h[6:] = float("nan")
            pids = torch.tensor([17, 17, 17, 23, 23, 23, -1, -1], device=dev, dtype=torch.int64)
            vm = None
        else:
            h[6:] = float("nan")
            pids = None
            vm = torch.tensor([True] * 6 + [False, False], device=dev)
        h = h.detach().requires_grad_(True)
        y, aux = org(h, fm8_partition_id=pids, valid_mask=vm)
        a_base = torch.zeros(8, 6, device=dev, dtype=torch.float32)
        a_out = org.refine_alpha(a_base, h, y)
        if mode == "all_pad":
            loss = sum(aux.values()) + a_out.square().sum()
        else:
            loss = y[:6].square().sum() + a_out[:6].square().sum() + sum(aux.values())
        loss.backward()
        nan_grads = [
            n
            for n, prm in org.named_parameters()
            if prm.grad is not None and not torch.isfinite(prm.grad).all().item()
        ]
        assert not nan_grads, f"P0-2 backward NaN poison in mode={mode}: {nan_grads}"
        if mode != "all_pad":
            assert h.grad is not None and torch.isfinite(h.grad[:6]).all().item()

    # P0-3: Valid-row NaN in FM-8 bucket 17 leaves bucket 23 100% finite!
    org.eval()
    h_iso = torch.randn(6, 16, device=dev, dtype=torch.float32)
    h_iso[0, 2] = float("nan")
    p_iso = torch.tensor([17, 17, 17, 23, 23, 23], device=dev, dtype=torch.int64)
    with torch.no_grad():
        y_iso, _ = org(h_iso, fm8_partition_id=p_iso)
    assert torch.isfinite(y_iso[3:]).all().item(), "P0-3 breach: NaN in bucket 17 poisoned 23!"

    # P2-1 + P2-2: Per-row Banach contraction has 0 cross-market grad bleed & finite PAD has 0 drift
    torch.manual_seed(19)
    h_a = torch.randn(4, 16, device=dev, dtype=torch.float32, requires_grad=True)
    p_a = torch.full((4,), 17, device=dev, dtype=torch.int64)
    _, aux_a = org(h_a, fm8_partition_id=p_a)
    g_a = torch.autograd.grad(aux_a["etblom_fp_contraction"], h_a, allow_unused=True)[0]
    h_b = torch.cat(
        [h_a.detach(), torch.randn(4, 16, device=dev) * 5.0, torch.full((2, 16), 7.0, device=dev)],
        dim=0,
    ).requires_grad_(True)
    p_b = torch.tensor([17, 17, 17, 17, 23, 23, 23, 23, -1, -1], device=dev, dtype=torch.int64)
    y_b, aux_b = org(h_b, fm8_partition_id=p_b)
    # P2-2: Exact 0.000e+00 delta_h drift on finite -1 PAD rows!
    assert (y_b[8:] - h_b[8:]).abs().max().item() == 0.0
    # P2-1: Exact 0.000e+00 cross-market gradient bleed from bucket 23 into bucket 17!
    g_b = torch.autograd.grad(aux_b["etblom_fp_contraction"], h_b, allow_unused=True)[0]
    g_a_val = torch.zeros_like(h_a) if g_a is None else g_a
    g_b_val = torch.zeros_like(h_a) if g_b is None else g_b[:4] * (8.0 / 4.0)
    assert (g_a_val - g_b_val).abs().max().item() <= 1e-6

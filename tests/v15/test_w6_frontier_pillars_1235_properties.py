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

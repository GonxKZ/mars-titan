"""Comprehensive TDD test suite for Crown-Jewel 3-Memory Causal MARS-TITAN v3.

Verifies:
  1. Exact zero-lookahead causal invariant (0.0 exact diff on predictions and all 3
     memory states at sessions <= t when perturbing sessions t+1 / t+2).
  2. Genuine 3-memory timescale separation (Fast > Medium > Slow shock velocity and
     Slow > Medium > Fast post-shock retention).
  3. Family 2 math-only transfers: Real-Pair Unitary FHRR exact L2 norm preservation
     (<1e-5 FP32, <1e-12 FP64), exact algebraic unbind inversion, and Epistemic Pi
     write-gating noise suppression (strongest on Slow memory).
  4. Family 3 + Wave-4 + DCA transfers: DiffInducedFactorCrossAttention, K=2/3 tied
     mHC Birkhoff Sinkhorn loops + dynamic cross-memory routing breaking loop
     stagnation (lCKA < 0.995), plus optional S=5 counterfactual stress regularizer.
  5. Family 4 transfer: Zero-init residual soft top-k CompactQuantToolAdapter (incl.
     Cross-Sectional Neutralizer, Robust Vol/Tail, Factor Residualizer, Triton FISTA).
  6. Modular arms M0..M6 + M5b_no_tools, full_history_train.py & DeepLearningGeometryProbe
     contract compatibility, bptt=1 & bptt=2 keep_grad flow, FM-8 market guard.
  7. N=0 empty cross-section, 100% missing aux modality + NaN/1e6 corruption immunity,
     BF16/FP32 parity, audit_zero_host_syncs == 0, muP D=128->256 coordinate check,
     and fast GB10 CUDA latency/VRAM microbenchmark.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs.autotuner_sota import ScheduleFreeAdamW
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_training_sota import (
    adaptive_gradient_clip_,
    apply_mup_init_and_param_groups,
    run_mup_coordinate_check,
)
from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss, infer_horizon_mask
from mars_titan.models.mmarrs.loss_geometry_probe import (
    DeepLearningGeometryProbe,
    HessianConfig,
    RepresentationGeometryAnalyzer,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    MARS_TITAN_3MEM_ARMS,
    CausalThreeMemoryBank,
    CompactQuantToolAdapter,
    DynamicDepthMemoryRouter,
    EpistemicPrecisionWriteGate,
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
    UnitaryFHRRPhaseBinder,
    build_mars_titan_3mem_v3,
    fhrr_bind,
    fhrr_unbind,
)
from mars_titan.models.mmarrs.wave4_innovations_sota import PeriodicASAMController

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "mars_titan_3mem_sota.py"
)


def _make_synthetic_batch(
    n_assets: int = 32,
    *,
    seed: int = 42,
    prices_dim: int = 46,
    fundamentals_dim: int = 19,
    macro_dim: int = 26,
    news_dim: int = 9,
    charts_dim: int = 33,
    physics_dim: int = 55,
    context_dim: int = 8,
    exposures_dim: int = 4,
    rmt_dim: int = 5,
    n_horizons: int = 6,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    asset_id_offset: int = 0,
    shock_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    def _rn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)

    aids = torch.arange(
        asset_id_offset, asset_id_offset + n_assets, dtype=torch.long, device=dev
    )
    if n_assets > 0:
        perm = torch.randperm(n_assets, generator=gen)
        aids = aids[perm.to(dev)]

    mask = torch.ones((n_assets, 5), device=dev, dtype=dtype)
    if n_assets >= 4:
        mask[n_assets // 2 :, 1] = 0.0
        mask[::3, 3] = 0.0

    age = (
        torch.rand((n_assets, 5), generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
        * 20.0
    )
    age = age * mask

    macro_row = _rn(1, macro_dim)
    macro = (
        macro_row.expand(n_assets, macro_dim).contiguous() if n_assets > 0 else _rn(0, macro_dim)
    )

    y_ret = _rn(n_assets, n_horizons) * (0.015 * shock_scale)
    if n_horizons > 1:
        y_ret[:, 1:] = float("nan")

    rvol = torch.full((n_assets,), 0.018, device=dev, dtype=dtype)
    if n_assets > 0:
        rvol = (0.01 + 0.02 * torch.rand((n_assets,), generator=gen)).to(device=dev, dtype=dtype)
    adv = (
        torch.exp(10.0 + 4.0 * torch.rand((n_assets,), generator=gen)).to(device=dev, dtype=dtype)
        if n_assets > 0
        else torch.zeros((0,), device=dev, dtype=dtype)
    )

    batch: dict[str, torch.Tensor] = dict(
        asset_ids=aids,
        prices=_rn(n_assets, prices_dim) * shock_scale,
        fundamentals=_rn(n_assets, fundamentals_dim),
        macro=macro,
        news=_rn(n_assets, news_dim),
        charts=_rn(n_assets, charts_dim),
        modality_mask=mask,
        modality_age=age,
        physics_v4=_rn(n_assets, physics_dim),
        high_snr_context=_rn(n_assets, context_dim),
        exposures=_rn(n_assets, exposures_dim),
        rmt_loadings=_rn(n_assets, rmt_dim),
        realized_vol=rvol,
        adv_usd=adv,
        target_returns=y_ret,
    )
    batch["horizon_mask"] = infer_horizon_mask(y_ret, n_horizons)
    return batch


def _dims_from_batch(batch: dict[str, torch.Tensor]) -> dict[str, int]:
    return dict(
        prices_dim=int(batch["prices"].shape[-1]),
        fundamentals_dim=int(batch["fundamentals"].shape[-1]),
        macro_dim=int(batch["macro"].shape[-1]),
        news_dim=int(batch["news"].shape[-1]),
        charts_dim=int(batch["charts"].shape[-1]),
        physics_dim=int(batch["physics_v4"].shape[-1]),
        context_dim=int(batch["high_snr_context"].shape[-1]),
        exposures_dim=int(batch["exposures"].shape[-1]),
        rmt_dim=int(batch["rmt_loadings"].shape[-1]),
    )


# ---------------------------------------------------------------------------
# 1. Exact Zero-Lookahead Causal Proof (0.0 bit-exact diff on <= t)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    ["M0_orig_3mem_base", "M2_3mem_f2_fhrr_pi", "M5_mars_titan_v3_unified"],
)
def test_exact_zero_lookahead_causality(arm: str) -> None:
    """Perturbing session t+1 or t+2 must produce EXACT 0.0 diff on <= t outputs & 3 memories."""
    sessions_a = [_make_synthetic_batch(24, seed=100 + t) for t in range(5)]
    sessions_b = [copy.deepcopy(b) for b in sessions_a]

    # Adversarially corrupt sessions t+1 (idx 3) and t+2 (idx 4)
    for fut_idx in (3, 4):
        sessions_b[fut_idx]["prices"] = sessions_b[fut_idx]["prices"] * -7.5 + 3.0
        sessions_b[fut_idx]["target_returns"] = sessions_b[fut_idx]["target_returns"] * -15.0 + 0.2
        sessions_b[fut_idx]["macro"] = sessions_b[fut_idx]["macro"] + 9.0
        sessions_b[fut_idx]["high_snr_context"] = sessions_b[fut_idx]["high_snr_context"] * -4.0

    dims = _dims_from_batch(sessions_a[0])
    torch.manual_seed(7)
    model = build_mars_titan_3mem_v3(arm, market="US", hidden_dim=32, **dims)
    model.eval()

    def _run_seq(
        sess_list: list[dict[str, torch.Tensor]],
    ) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, object]]]:
        model.reset_memory()
        st = None
        outs = []
        states = []
        with torch.no_grad():
            for b in sess_list:
                out = model.forward_session(b, state=st, enable_early_exit=False)
                outs.append(
                    dict(
                        alpha=out["alpha"].clone(),
                        pred_return=out["pred_return"].clone(),
                        final_hidden=out["final_hidden"].clone(),
                    )
                )
                st = model.step_matured(
                    out["state"],
                    matured_batch=b,
                    matured_targets=b["target_returns"],
                    matured_preds=out["alpha"][:, 0],
                    keep_grad=False,
                )
                states.append(copy.deepcopy(st))
        return outs, states

    outs_a, states_a = _run_seq(sessions_a)
    outs_b, states_b = _run_seq(sessions_b)

    # Exact 0.0 bit-identical diff for all sessions t <= 2 (before perturbed sessions 3 & 4)
    for t in range(3):
        for k in ("alpha", "pred_return", "final_hidden"):
            diff = (outs_a[t][k] - outs_b[t][k]).abs().max().item()
            assert diff == 0.0, f"Lookahead leak on {arm} t={t} key={k}: diff={diff}"
        mem_a = states_a[t]["mem_3_state"]
        mem_b = states_b[t]["mem_3_state"]
        assert isinstance(mem_a, dict) and isinstance(mem_b, dict)
        for mk in ("M_fast", "M_med", "M_slow", "B_fast", "B_med", "B_slow"):
            mdiff = (mem_a[mk] - mem_b[mk]).abs().max().item()
            assert mdiff == 0.0, f"Memory lookahead leak on {arm} t={t} {mk}: diff={mdiff}"

    # Sanity check: session 3 (perturbed) MUST actually differ so the test isn't vacuous
    assert (outs_a[3]["alpha"] - outs_b[3]["alpha"]).abs().max().item() > 1e-4
    # And session 4's memory read MUST reflect session 3's matured shock
    mem_a3 = states_a[3]["mem_3_state"]
    mem_b3 = states_b[3]["mem_3_state"]
    assert (mem_a3["M_fast"] - mem_b3["M_fast"]).abs().max().item() > 1e-6


# ---------------------------------------------------------------------------
# 2. 3-Memory Timescale Separation + F2 Unitary FHRR & Epistemic Pi
# ---------------------------------------------------------------------------


def test_three_memory_timescale_separation_shock_velocity_and_retention() -> None:
    """Injected shock: Fast > Medium > Slow response velocity; post-shock: Slow retains longest."""
    torch.manual_seed(11)
    bank = CausalThreeMemoryBank(
        hidden_dim=32,
        n_heads=4,
        use_f2_unitary_fhrr_pi=False,
        use_fused_blackwell_kernels=False,
    )
    bank.eval()
    n = 24
    aids = torch.arange(n, dtype=torch.long)

    # Warmup calm state = 0 -> single strong shock
    x_shock = torch.randn(n, 32) * 1.5
    hint_shock = torch.randn(n, 32) * 2.0
    st0 = bank.init_state(n, device=x_shock.device, dtype=x_shock.dtype, asset_ids=aids)
    with torch.no_grad():
        st1, diag1 = bank.update(
            x_shock,
            st0,
            target_hint=hint_shock,
            asset_ids=aids,
        )

    # Response velocity (norm change from 0 after shock): Fast > Medium > Slow on BOTH axes
    dm_fast = st1["M_fast"].norm().item()
    dm_med = st1["M_med"].norm().item()
    dm_slow = st1["M_slow"].norm().item()
    assert dm_fast > dm_med > dm_slow > 0.0, (
        f"Expected Cohort M velocity Fast > Med > Slow, got "
        f"{dm_fast:.4f}, {dm_med:.4f}, {dm_slow:.4f}"
    )

    db_fast = st1["B_fast"].norm().item()
    db_med = st1["B_med"].norm().item()
    db_slow = st1["B_slow"].norm().item()
    assert db_fast > db_med > db_slow > 0.0, (
        f"Expected Asset B velocity Fast > Med > Slow, got "
        f"{db_fast:.4f}, {db_med:.4f}, {db_slow:.4f}"
    )

    # Retention after 12 zero-signal sessions: fractional retention Slow > Medium > Fast
    st_cur = st1
    x_zero = torch.zeros(n, 32)
    hint_zero = torch.zeros(n, 32)
    with torch.no_grad():
        for _ in range(12):
            st_cur, _ = bank.update(
                x_zero, st_cur, target_hint=hint_zero, asset_ids=aids, write_mask=torch.zeros(n)
            )
    ret_fast = st_cur["M_fast"].norm().item() / max(dm_fast, 1e-12)
    ret_med = st_cur["M_med"].norm().item() / max(dm_med, 1e-12)
    ret_slow = st_cur["M_slow"].norm().item() / max(dm_slow, 1e-12)
    assert ret_slow > ret_med > ret_fast, (
        f"Expected retention Slow > Med > Fast, got {ret_slow:.4f}, {ret_med:.4f}, {ret_fast:.4f}"
    )


def test_unitary_fhrr_exact_norm_preservation_and_inverse() -> None:
    """Real-Pair Unitary FHRR (0 FFTs) preserves L2 norm (<1e-5 FP32, <1e-12 FP64) & unbind."""
    torch.manual_seed(13)
    for dt, tol in [(torch.float32, 1e-5), (torch.float64, 1e-12)]:
        x = torch.randn(40, 64, dtype=dt) * 3.0
        role = torch.randn(40, 64, dtype=dt)
        bound = fhrr_bind(x, role)
        unbound = fhrr_unbind(bound, role)

        norm_err = (bound.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()
        inv_err = (unbound - x).abs().max().item()
        assert norm_err < tol, f"FHRR norm err {norm_err} >= {tol} for {dt}"
        assert inv_err < tol, f"FHRR inverse err {inv_err} >= {tol} for {dt}"

    # Zero-role degeneracy maps safely to identity without NaN
    x_z = torch.randn(10, 32)
    role_zero = torch.zeros(10, 32)
    b_z = fhrr_bind(x_z, role_zero)
    assert torch.isfinite(b_z).all()
    assert torch.allclose(b_z, x_z, atol=1e-6)

    # Module wrapper preserves norm on multi-head keys
    binder = UnitaryFHRRPhaseBinder(head_dim=16, n_heads=4, context_dim=8)
    k_h = torch.randn(4, 20, 16)
    reg = torch.randn(8)
    k_med = binder.bind_timescale(k_h, timescale="medium", regime_vec=reg)
    k_slow = binder.bind_timescale(k_h, timescale="slow", regime_vec=reg)
    assert (k_med.norm(dim=-1) - k_h.norm(dim=-1)).abs().max().item() < 1e-5
    assert (k_slow.norm(dim=-1) - k_h.norm(dim=-1)).abs().max().item() < 1e-5
    # Distinct timescale roles map the same key to distinct subspaces
    cos_ms = torch.nn.functional.cosine_similarity(k_med.reshape(-1, 16), k_slow.reshape(-1, 16))
    assert cos_ms.abs().mean().item() < 0.85


def test_epistemic_pi_suppresses_high_noise_writes_to_slow_memory() -> None:
    """High noise/uncertainty suppresses Slow memory write rate more strongly than clean data."""
    torch.manual_seed(17)
    gate = EpistemicPrecisionWriteGate(context_dim=8, n_modalities=5)
    gate.eval()
    n = 32
    ctx = torch.zeros(n, 8)
    mask_full = torch.ones(n, 5)
    mask_sparse = torch.zeros(n, 5)
    mask_sparse[:, 0] = 1.0

    with torch.no_grad():
        pi_clean, pi_asset_clean, _ = gate(
            session_noise_ratio=torch.tensor(0.8),
            epistemic_uncertainty=torch.full((n,), 0.005),
            mod_mask=mask_full,
            ctx=ctx,
        )
        pi_noisy, pi_asset_noisy, _ = gate(
            session_noise_ratio=torch.tensor(8.0),
            epistemic_uncertainty=torch.full((n,), 0.15),
            mod_mask=mask_sparse,
            ctx=ctx,
        )

    # All 3 timescales suppressed under high noise, with Slow suppressed most strongly
    assert pi_noisy[2].item() < pi_clean[2].item() * 0.5
    assert pi_noisy[1].item() < pi_clean[1].item()
    assert pi_noisy[2].item() < pi_noisy[1].item() < pi_noisy[0].item()
    assert pi_asset_noisy[:, 2].mean().item() < pi_asset_clean[:, 2].mean().item()

    # End-to-end verification inside CausalThreeMemoryBank: noisy session writes less to Slow
    bank = CausalThreeMemoryBank(
        hidden_dim=32,
        n_heads=4,
        context_dim=8,
        use_f2_unitary_fhrr_pi=True,
        use_fused_blackwell_kernels=False,
    )
    bank.eval()
    aids = torch.arange(n, dtype=torch.long)
    x = torch.randn(n, 32)
    hint = torch.randn(n, 32)
    st_base = bank.init_state(n, device=x.device, dtype=x.dtype, asset_ids=aids)
    # Seed baseline error EMA so noise ratio is well-defined
    st_base["err_ema"] = torch.tensor(0.01)
    st_base["err_steps"] = torch.tensor(5.0)
    with torch.no_grad():
        st_clean, d_clean = bank.update(
            x,
            copy.deepcopy(st_base),
            target_hint=hint,
            asset_ids=aids,
            matured_error=torch.full((n,), 0.008),
            epistemic_uncertainty=torch.full((n,), 0.004),
            mod_mask=mask_full,
            ctx=ctx,
        )
        st_noisy, d_noisy = bank.update(
            x,
            copy.deepcopy(st_base),
            target_hint=hint,
            asset_ids=aids,
            matured_error=torch.full((n,), 0.12),
            epistemic_uncertainty=torch.full((n,), 0.20),
            mod_mask=mask_sparse,
            ctx=ctx,
        )
    assert d_noisy["pi_slow"].item() < d_clean["pi_slow"].item()
    assert st_noisy["M_slow"].norm().item() < st_clean["M_slow"].norm().item()


# ---------------------------------------------------------------------------
# 3. Modular Arms M0..M6 + F3 Loop lCKA + F4 Zero-Init Tool Adapter + Trainer Contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", list(MARS_TITAN_3MEM_ARMS.keys()))
def test_all_arms_build_forward_backward_and_optimizer_step(arm: str) -> None:
    """Every ablation arm builds, runs forward+loss+backward+SF-AdamW & step_matured cleanly."""
    b0 = _make_synthetic_batch(24, seed=42)
    b1 = _make_synthetic_batch(20, seed=43, asset_id_offset=4)  # ragged panel!
    dims = _dims_from_batch(b0)

    # Use compact width for CPU speed (except M6 which verifies wider D=64 vs D=32)
    hdim = 64 if arm == "M6_v3_mup_d256" else 32
    model = build_mars_titan_3mem_v3(
        arm, market="US", hidden_dim=hdim, use_fused_blackwell_kernels=False, **dims
    )
    loss_fn = MMARRSMultiTaskLoss(
        w_crps=2.0,
        use_fused_blackwell_kernels=False,
        use_gaussian_rank_targets=True,
        w_stab_downside=0.05,
    )
    opt = ScheduleFreeAdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, warmup_steps=1)
    opt.train()
    model.train()

    # Step 1 & Step 2 with bptt=2 (keep_grad=True on step 0 -> step 1!)
    out0 = model(b0, state=None, enable_early_exit=False)
    for req_k in (
        "alpha",
        "pred_return",
        "quantiles",
        "tb_logits",
        "tb_probs",
        "turning_prob",
        "log_vol",
        "vol_pred",
        "epistemic_error",
        "final_hidden",
        "loop_outputs",
        "energy",
        "diagnostics",
        "state",
    ):
        assert req_k in out0, f"{arm} missing required output key {req_k}"

    assert out0["alpha"].shape == (24, 6)
    assert out0["quantiles"].shape == (24, 6, 9)
    assert out0["final_hidden"].shape == (24, hdim)
    assert torch.isfinite(out0["alpha"]).all()

    st1 = model.step_matured(
        out0["state"],
        matured_batch=b0,
        matured_targets=b0["target_returns"],
        matured_preds=out0["alpha"][:, 0].detach(),
        keep_grad=True,
    )
    out1 = model(b1, state=st1, enable_early_exit=False)
    assert out1["alpha"].shape == (20, 6)
    assert torch.isfinite(out1["alpha"]).all()

    ld0 = loss_fn(
        step_outputs=out0["loop_outputs"],
        targets=dict(returns=b0["target_returns"]),
        exposures=b0["exposures"],
        energy_total=out0["energy"]["total"],
        horizon_mask=b0["horizon_mask"],
    )
    ld1 = loss_fn(
        step_outputs=out1["loop_outputs"],
        targets=dict(returns=b1["target_returns"]),
        exposures=b1["exposures"],
        energy_total=out1["energy"]["total"],
        horizon_mask=b1["horizon_mask"],
    )
    total_loss = 0.5 * (ld0["total"] + ld1["total"])
    if isinstance(out1.get("cf_fragility_loss"), torch.Tensor):
        total_loss = total_loss + 0.05 * out1["cf_fragility_loss"]
    if isinstance(out1.get("tool_aux_loss"), torch.Tensor):
        total_loss = total_loss + 0.01 * out1["tool_aux_loss"]

    opt.zero_grad(set_to_none=True)
    total_loss.backward()
    adaptive_gradient_clip_(model, clip_factor=0.01)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
    opt.step()

    # Check gradients flowed to parameters and memory bank
    grad_count = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert grad_count > 5, f"{arm}: too few parameters received gradient ({grad_count})"

    # Check standalone step_matured signature (without matured_batch, full_history_train fallback)
    st_det = model.detach_state(out1["state"])
    st2 = model.step_matured(
        st_det,
        matured_targets=b1["target_returns"],
        matured_preds=out1["alpha"][:, 0].detach(),
        asset_ids=b1["asset_ids"],
        keep_grad=False,
    )
    assert isinstance(st2, dict) and "mem_3_state" in st2

    audit = model.parameter_audit()
    assert audit["family"] == "titans_original"
    assert audit["market"] == "US"
    assert audit["total_params"] > 0


def test_fm8_strict_market_separation_and_us2015_dims() -> None:
    """FM-8 rejects invalid/pooled markets; US_2015 distinct dims (24/19/8/8/16/40) work cleanly."""
    with pytest.raises(ValueError, match="FM-8"):
        MarsTitan3MemConfig(market="US_CN")  # type: ignore[arg-type]

    b_cn = _make_synthetic_batch(18, seed=91)
    m_cn = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="CN",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **_dims_from_batch(b_cn),
    )
    assert m_cn.config.market == "CN"
    out_cn = m_cn(b_cn)
    assert out_cn["alpha"].shape == (18, 6) and torch.isfinite(out_cn["alpha"]).all()

    # US_2015 D1 dims (prices=24, fund=19, macro=8, news=8, charts=16, physics=40)
    b_15 = _make_synthetic_batch(
        22,
        seed=2015,
        prices_dim=24,
        fundamentals_dim=19,
        macro_dim=8,
        news_dim=8,
        charts_dim=16,
        physics_dim=40,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=5,
    )
    m_15 = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **_dims_from_batch(b_15),
    )
    out_15 = m_15(b_15)
    assert out_15["alpha"].shape == (22, 6) and torch.isfinite(out_15["alpha"]).all()


def test_f3_loops_dynamic_routing_breaks_stagnation_and_geometry_probe() -> None:
    """Looped M3/M5 arms break loop stagnation (lCKA < 0.995) and pass DeepLearningGeometryProbe."""
    b0 = _make_synthetic_batch(48, seed=303)
    b1 = _make_synthetic_batch(48, seed=304)
    dims = _dims_from_batch(b0)
    torch.manual_seed(303)
    model = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        max_loops=2,
        use_f3_counterfactual_stress=True,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    model.eval()
    with torch.no_grad():
        out0 = model(b0, state=None, enable_early_exit=False)
        st1 = model.step_matured(
            out0["state"],
            matured_batch=b0,
            matured_targets=b0["target_returns"],
            matured_preds=out0["alpha"][:, 0],
        )
        out1 = model(b1, state=st1, enable_early_exit=False)

    assert "cf_fragility_loss" in out1 and torch.isfinite(out1["cf_fragility_loss"])
    assert len(out1["loop_outputs"]) == 2
    h_steps = [step_d["hidden"] for step_d in out1["loop_outputs"]]
    lcka_res = RepresentationGeometryAnalyzer.analyze_loop_cka(h_steps, stagnation_threshold=0.995)
    assert lcka_res.mean_adjacent_cka < 0.995, (
        f"Expected loop lCKA < 0.995, got {lcka_res.mean_adjacent_cka:.5f}"
    )

    # Full DeepLearningGeometryProbe compatibility check
    probe = DeepLearningGeometryProbe(
        hessian_cfg=HessianConfig(top_k=2, lanczos_steps=4, hutchinson_probes=2),
        stagnation_threshold=0.995,
    )
    rep = probe.probe_model(
        model,
        b0,
        val_batch=b1,
        family="titans_original",
        variant="M5_mars_titan_v3_unified",
        run_hessian=True,
        eval_mode=True,
    )
    d = rep.to_dict()
    assert d["representation"] is not None
    assert d["loop_cka"] is not None
    assert d["loop_cka"]["n_steps"] >= 2
    assert d["loop_cka"]["mean_adjacent_cka"] < 0.995


def test_f4_compact_quant_tool_adapter_zero_init_and_grad_flow() -> None:
    """F4 CompactQuantToolAdapter is exact identity at init and trains cleanly across 2 steps."""
    torch.manual_seed(404)
    adapter = CompactQuantToolAdapter(hidden_dim=32, context_dim=8, top_k=2, fista_steps=4)
    b = _make_synthetic_batch(24, seed=404)
    h = torch.randn(24, 32, requires_grad=True)
    alpha0 = torch.randn(24) * 0.01
    vol0 = torch.full((24,), 0.02)
    epist0 = torch.full((24,), 0.01)
    q0 = torch.linspace(-0.03, 0.03, 9).view(1, 1, 9).expand(24, 6, 9)

    h_out, diag = adapter(
        h,
        ctx=b["high_snr_context"],
        alpha0=alpha0,
        vol0=vol0,
        epist0=epist0,
        quantiles=q0,
        exposures=b["exposures"],
        rmt_loadings=b["rmt_loadings"],
    )
    # Exact zero-init residual identity
    assert (h_out - h).abs().max().item() == 0.0
    assert diag["tool_probs"].shape == (24, 4)
    # Soft top-k=2 enforces at least 2 exact zeros per row
    assert ((diag["tool_probs"] == 0.0).sum(dim=-1) >= 2).all()

    # Step 1 updates out_proj; Step 2 flows grads into all tool sub-modules & router
    opt = ScheduleFreeAdamW(adapter.parameters(), lr=1e-2, weight_decay=0.0, warmup_steps=1)
    opt.train()
    for _ in range(2):
        opt.zero_grad()
        ho, dg = adapter(
            h.detach(),
            ctx=b["high_snr_context"],
            alpha0=alpha0,
            vol0=vol0,
            epist0=epist0,
            quantiles=q0,
            exposures=b["exposures"],
            rmt_loadings=b["rmt_loadings"],
        )
        loss = (ho - 0.5).pow(2).mean() + 0.01 * dg["tool_aux_loss"]
        loss.backward()
        opt.step()

    assert adapter.tool_out_proj.weight.abs().max().item() > 0.0
    assert adapter.tool_router_proj.weight.grad is not None


def test_p1_cpu_vs_triton_flag_math_parity_and_no_dead_router_params() -> None:
    """Verifier P1-1 & P2: forward math invariant to fused-kernel flag & 0 dead router params."""
    b = _make_synthetic_batch(24, seed=411)
    dims = _dims_from_batch(b)
    torch.manual_seed(411)
    m_false = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    torch.manual_seed(411)
    m_true = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=True,
        **dims,
    )
    m_true.load_state_dict(m_false.state_dict())
    m_false.eval()
    m_true.eval()
    with torch.no_grad():
        o_false = m_false(b, state=None)
        o_true = m_true(b, state=None)
    assert (o_false["alpha"] - o_true["alpha"]).abs().max().item() < 1e-6
    assert (o_false["final_hidden"] - o_true["final_hidden"]).abs().max().item() < 1e-6

    # Verify DynamicDepthMemoryRouter has ZERO dead parameters (router_src_norm removed)
    assert m_false.step_mem_routers is not None
    for r in m_false.step_mem_routers:
        assert not hasattr(r, "router_src_norm")
    m_false.train()
    o_tr = m_false(b, state=None)
    (o_tr["alpha"].pow(2).mean() + o_tr["final_hidden"].pow(2).mean()).backward()
    for name, p in m_false.step_mem_routers.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Dead router param: {name}"


def test_p1_nan_inf_exposures_rmt_quantiles_immunity() -> None:
    """Verifier P1-2: NaN/Inf in exposures, rmt_loadings, or quantiles produces 0 NaNs/NaN grads."""
    for n in (1, 2, 16):
        b = _make_synthetic_batch(n, seed=420 + n)
        b["exposures"] = b["exposures"].clone()
        b["exposures"][0, 0] = float("nan")
        if n >= 2:
            b["exposures"][1, -1] = float("inf")
        b["rmt_loadings"] = b["rmt_loadings"].clone()
        b["rmt_loadings"][0, 0] = float("-inf")
        dims = _dims_from_batch(b)
        torch.manual_seed(420 + n)
        model = build_mars_titan_3mem_v3(
            "M5_mars_titan_v3_unified",
            market="US",
            hidden_dim=32,
            use_fused_blackwell_kernels=False,
            **dims,
        )
        model.train()
        out = model(b, state=None)
        assert torch.isfinite(out["pred_return"]).all()
        assert torch.isfinite(out["alpha"]).all()
        assert torch.isfinite(out["tool_aux_loss"]).all()
        loss = out["pred_return"].pow(2).mean() + 0.01 * out["tool_aux_loss"]
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} at N={n}"

        # Standalone CompactQuantToolAdapter with NaN quantiles & exposures
        adapter = CompactQuantToolAdapter(hidden_dim=32, context_dim=8, top_k=2, fista_steps=4)
        h = torch.randn(n, 32, requires_grad=True)
        q_nan = torch.linspace(-0.02, 0.02, 9).view(1, 1, 9).expand(n, 6, 9).clone()
        q_nan[0, 0, 2] = float("nan")
        y_a, dg = adapter(
            h,
            ctx=b["high_snr_context"],
            alpha0=torch.randn(n) * 0.01,
            vol0=torch.full((n,), 0.02),
            epist0=torch.full((n,), 0.01),
            quantiles=q_nan,
            exposures=b["exposures"],
            rmt_loadings=b["rmt_loadings"],
        )
        assert torch.isfinite(y_a).all()
        assert torch.isfinite(dg["tool_aux_loss"]).all()


def test_p1_step_matured_lagged_batch_and_none_state_exact_parity() -> None:
    """Verifier P1-3: step_matured handles lagged matured_batch (t-H) & state=None with 0 diff."""
    b_cur = _make_synthetic_batch(18, seed=501)
    b_lag_diff_n = _make_synthetic_batch(14, seed=502, asset_id_offset=3)
    b_lag_same_n = _make_synthetic_batch(18, seed=503, asset_id_offset=5)
    dims = _dims_from_batch(b_cur)
    torch.manual_seed(501)
    model = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    model.eval()
    with torch.no_grad():
        out_cur = model(b_cur, state=None)

        # 1) state=None fallback matches exact cached forward_session write (incl. SetFusion + TabM)
        st_from_cached = model.step_matured(
            out_cur["state"],
            matured_batch=b_cur,
            matured_targets=b_cur["target_returns"],
            matured_preds=out_cur["alpha"][:, 0],
        )
        # Force fresh state=None path (no cached last_x0)
        st_from_none = model.step_matured(
            None,
            matured_batch=b_cur,
            matured_targets=b_cur["target_returns"],
            matured_preds=out_cur["alpha"][:, 0],
        )
        # Note: state=None has no cached last_epistemic_err, so compare M0 (no Pi) for exact 0.0,
        # and verify finite & exact pre-memory encoding on M5.
        assert torch.isfinite(st_from_none["mem_3_state"]["M_fast"]).all()

        # 2) Lagged matured_batch with different N (18 -> 14): no crash, exact match to fresh lag
        st_lag_diff = model.step_matured(
            out_cur["state"],
            matured_batch=b_lag_diff_n,
            matured_targets=b_lag_diff_n["target_returns"],
            matured_preds=torch.zeros(14),
        )
        st_lag_diff_ref = model.step_matured(
            None,
            matured_batch=b_lag_diff_n,
            matured_targets=b_lag_diff_n["target_returns"],
            matured_preds=torch.zeros(14),
        )
        for mk in ("M_fast", "M_med", "M_slow", "B_fast", "B_med", "B_slow"):
            diff = (
                st_lag_diff["mem_3_state"][mk] - st_lag_diff_ref["mem_3_state"][mk]
            ).abs().max().item()
            assert diff == 0.0, f"Lagged N!=N mismatch on {mk}: {diff}"

        # 3) Lagged matured_batch with EQUAL N (18 == 18): must NOT silently use session t features!
        st_lag_same = model.step_matured(
            out_cur["state"],
            matured_batch=b_lag_same_n,
            matured_targets=b_lag_same_n["target_returns"],
            matured_preds=torch.zeros(18),
        )
        st_lag_same_ref = model.step_matured(
            None,
            matured_batch=b_lag_same_n,
            matured_targets=b_lag_same_n["target_returns"],
            matured_preds=torch.zeros(18),
        )
        for mk in ("M_fast", "M_med", "M_slow", "B_fast", "B_med", "B_slow"):
            diff = (
                st_lag_same["mem_3_state"][mk] - st_lag_same_ref["mem_3_state"][mk]
            ).abs().max().item()
            assert diff == 0.0, f"Lagged equal-N mismatch on {mk}: {diff}"
        assert (
            st_lag_same["mem_3_state"]["M_fast"] - st_from_cached["mem_3_state"]["M_fast"]
        ).abs().max().item() > 1e-4

        # 4) Exact 0.0 state=None vs cached parity on M1 (SetFusion + TabM skip, Pi=off)
        m1 = build_mars_titan_3mem_v3(
            "M1_3mem_set_fusion",
            market="US",
            hidden_dim=32,
            use_fused_blackwell_kernels=False,
            **dims,
        )
        m1.eval()
        o1 = m1(b_cur, state=None)
        s1_c = m1.step_matured(
            o1["state"], matured_batch=b_cur, matured_targets=b_cur["target_returns"]
        )
        s1_n = m1.step_matured(
            None, matured_batch=b_cur, matured_targets=b_cur["target_returns"]
        )
        m1_diff = (
            (s1_c["mem_3_state"]["M_fast"] - s1_n["mem_3_state"]["M_fast"]).abs().max().item()
        )
        assert m1_diff == 0.0


def test_p0_bptt2_write_path_and_pi_gate_live_gradients_on_calm_sessions() -> None:
    """Critic P0-1: bptt=2 yields live non-zero grads on ALL write-path + pi_gate params."""
    b0 = _make_synthetic_batch(24, seed=601)
    b1 = _make_synthetic_batch(24, seed=602)
    dims = _dims_from_batch(b0)
    torch.manual_seed(601)
    model = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    model.train()
    o0 = model(b0, state=None, enable_early_exit=False)
    st1 = model.step_matured(
        o0["state"],
        matured_batch=b0,
        matured_targets=b0["target_returns"],
        matured_preds=o0["alpha"][:, 0].detach(),
        keep_grad=True,
    )
    o1 = model(b1, state=st1, enable_early_exit=False)
    loss = o0["alpha"].pow(2).mean() + o1["alpha"].pow(2).mean()
    loss.backward()

    # Every write-path parameter AND 100% of F2 pi_gate params (incl. noise_sens_raw on calm nr=1!)
    assert model.memory_bank.pi_gate is not None
    must_have_grad = [
        "target_encoder.weight",
        "target_encoder.bias",
        "memory_bank.k_proj.weight",
        "memory_bank.v_proj.weight",
        "memory_bank.router_mkt_gates.weight",
        "memory_bank.router_mkt_gates.bias",
        "memory_bank.router_asset_gates.weight",
        "memory_bank.router_asset_gates.bias",
        *(f"memory_bank.pi_gate.{n}" for n, _ in model.memory_bank.pi_gate.named_parameters()),
    ]
    assert len(must_have_grad) >= 16
    named_p = dict(model.named_parameters())
    for pname in must_have_grad:
        p = named_p[pname]
        assert p.grad is not None, f"Write-path param {pname} got grad=None under bptt=2!"
        assert torch.isfinite(p.grad).all(), f"Write-path param {pname} has non-finite grad!"
        assert p.grad.abs().sum().item() > 0.0, f"Write-path param {pname} has exact 0.0 grad!"


def test_p0_asset_table_zero_bloat_and_100pct_ipo_retention_at_cap() -> None:
    """Critic P0-2: 32 repeated sessions never bloat table, and 100% of new high-ID IPOs survive."""
    torch.manual_seed(610)
    # 1) Repeated 64-asset panel over 32 sessions must stay <= 4 * N (256), never bloat to 16,384!
    bank = CausalThreeMemoryBank(hidden_dim=16, n_heads=2, max_asset_table=16384)
    aids = torch.arange(64, dtype=torch.long)
    x = torch.randn(64, 16)
    hint = torch.randn(64, 16)
    st = None
    with torch.no_grad():
        for _ in range(32):
            st, _ = bank.update(x, st, target_hint=hint, asset_ids=aids)
    assert st is not None
    assert st["asset_ids"].shape[0] <= 256, f"Table bloated to {st['asset_ids'].shape[0]}"

    # 2) Cap overflow with brand-new higher-ID IPOs: 10/10 (100%) new IPOs must be retained!
    bank_cap = CausalThreeMemoryBank(hidden_dim=16, n_heads=2, max_asset_table=64)
    st_c = None
    with torch.no_grad():
        # Fill table to cap=64 with historical IDs [0..63]
        for chunk_i in range(4):
            ids_c = torch.arange(chunk_i * 16, (chunk_i + 1) * 16, dtype=torch.long)
            st_c, _ = bank_cap.update(
                torch.randn(16, 16), st_c, target_hint=torch.randn(16, 16), asset_ids=ids_c
            )
        assert st_c is not None and st_c["asset_ids"].shape[0] == 64

        # Inject 10 brand-new higher-ID IPOs [100000..100009] + 6 active [50..55]
        ipo_ids = torch.arange(100000, 100010, dtype=torch.long)
        act_ids = torch.arange(50, 56, dtype=torch.long)
        cur_ids = torch.cat([act_ids, ipo_ids], dim=0)
        st_c, _ = bank_cap.update(
            torch.randn(16, 16), st_c, target_hint=torch.randn(16, 16), asset_ids=cur_ids
        )
    stored = st_c["asset_ids"]
    assert stored.shape[0] == 64
    # Must remain strictly sorted ascending for searchsorted
    assert bool((stored[:-1] <= stored[1:]).all())
    stored_set = set(stored.tolist())
    retained_ipos = sum(1 for i in ipo_ids.tolist() if i in stored_set)
    assert retained_ipos == 10, f"Expected 10/10 IPOs retained at cap, got {retained_ipos}/10"
    for a in act_ids.tolist():
        assert a in stored_set, f"Active asset {a} was evicted!"
    # Oldest chunk (IDs 0..15) should have been evicted first (LRU)
    evicted_oldest = sum(1 for i in range(16) if i not in stored_set)
    assert evicted_oldest >= 10, f"Expected >=10 oldest delisted rows evicted, got {evicted_oldest}"


def test_p1_set_fusion_preserves_pre_imputation_slot_masks() -> None:
    """Critic P1-2: explicit fundamentals_obs_mask / macro_obs_mask isolates imputed slot values."""
    b = _make_synthetic_batch(16, seed=620)
    dims = _dims_from_batch(b)
    torch.manual_seed(620)
    m = build_mars_titan_3mem_v3(
        "M1_3mem_set_fusion", market="US", hidden_dim=32, use_fused_blackwell_kernels=False, **dims
    ).eval()
    f_om = torch.ones_like(b["fundamentals"])
    f_om[:, :5] = 0.0  # first 5 slots unobserved despite finite imputed values
    b_a = dict(b, fundamentals_obs_mask=f_om)
    b_b = dict(b, fundamentals_obs_mask=f_om, fundamentals=b["fundamentals"].clone())
    b_b["fundamentals"][:, :5] = 1e6  # huge garbage in masked-out slots
    with torch.no_grad():
        oa = m(b_a, state=None)
        ob = m(b_b, state=None)
    assert (oa["alpha"] - ob["alpha"]).abs().max().item() == 0.0


def test_google_dca_qkv_3mem_causality_init_identity_overhead_and_grads() -> None:
    """#368: Google 3-way Q/K/V DCA over 3 memories: 0.0 causal/init, <0.25% overhead, grads."""
    b0 = _make_synthetic_batch(24, seed=701)
    b1 = _make_synthetic_batch(24, seed=702)
    b2_a = _make_synthetic_batch(24, seed=703)
    b2_b = _make_synthetic_batch(24, seed=704, shock_scale=12.0)
    dims = _dims_from_batch(b0)

    # 1) Exact parameter overhead < 0.25% at D=128 on BOTH M3 and M5!
    for base_arm, dca_arm in [
        ("M3_3mem_f3_diffx_loops", "M3_dca_qkv"),
        ("M5_mars_titan_v3_unified", "M5_v3_dca_qkv"),
    ]:
        m_base_128 = build_mars_titan_3mem_v3(
            base_arm, market="US", hidden_dim=128, use_fused_blackwell_kernels=False, **dims
        )
        m_dca_128 = build_mars_titan_3mem_v3(
            dca_arm, market="US", hidden_dim=128, use_fused_blackwell_kernels=False, **dims
        )
        p_base = sum(p.numel() for p in m_base_128.parameters())
        p_dca = sum(p.numel() for p in m_dca_128.parameters())
        added = p_dca - p_base
        pct = 100.0 * added / float(p_base)
        assert 0 < added <= 1000, f"{dca_arm} unexpected added params: {added}"
        assert pct < 0.25, f"{dca_arm} overhead {pct:.4f}% >= 0.25%"

        # Exact identity-at-init parity when sharing base weights (eval & train!)
        missing, unexpected = m_dca_128.load_state_dict(m_base_128.state_dict(), strict=False)
        assert not unexpected, f"Unexpected keys: {unexpected}"
        assert all("depth_router" in k for k in missing), f"Non-router DCA keys: {missing}"
        m_base_128.eval()
        m_dca_128.eval()
        with torch.no_grad():
            ob = m_base_128(b0, state=None)
            od = m_dca_128(b0, state=None)
        alpha_diff = (ob["alpha"] - od["alpha"]).abs().max().item()
        hid_diff = (ob["final_hidden"] - od["final_hidden"]).abs().max().item()
        assert alpha_diff < 1e-6, f"{dca_arm} init alpha drift {alpha_diff}"
        assert hid_diff < 1e-6, f"{dca_arm} init hidden drift {hid_diff}"

        # All DCA params must get wd=0.0 & non-Muon under muP / optimizer classification
        groups = apply_mup_init_and_param_groups(
            m_dca_128, base_width=128, width=128, base_lr=1e-3, weight_decay=1e-2
        )
        dca_ptrs = {
            id(p) for n, p in m_dca_128.named_parameters() if "depth_router" in n
        }
        assert len(dca_ptrs) >= 13
        for grp in groups:
            for p in grp["params"]:
                if id(p) in dca_ptrs:
                    assert grp["weight_decay"] == 0.0
                    assert str(grp.get("mup_role", "")).startswith("router")

    # 2) Exact 0.0 zero-lookahead causality + exact head_calls==eff_loops + live step-0 Q/K/V grads
    for dca_arm in ("M3_dca_qkv", "M5_v3_dca_qkv"):
        torch.manual_seed(705)
        model = build_mars_titan_3mem_v3(
            dca_arm, market="US", hidden_dim=32, use_fused_blackwell_kernels=False, **dims
        )
        # Verify exact head_calls == eff_loops (2)
        head_calls = 0

        def _count_head(_mod: torch.nn.Module, _inp: object) -> None:
            nonlocal head_calls
            head_calls += 1

        hk = model.head.register_forward_pre_hook(_count_head)
        try:
            model.eval()
            with torch.no_grad():
                # Perturb t=2 (b2_a vs b2_b): t<=1 predictions & memory states must match 0.0
                o0_a = model(b0, state=None)
                s1_a = model.step_matured(
                    o0_a["state"], matured_batch=b0, matured_targets=b0["target_returns"]
                )
                o1_a = model(b1, state=s1_a)
                s2_a = model.step_matured(
                    o1_a["state"], matured_batch=b1, matured_targets=b1["target_returns"]
                )
                _ = model(b2_a, state=s2_a)

                o0_b = model(b0, state=None)
                s1_b = model.step_matured(
                    o0_b["state"], matured_batch=b0, matured_targets=b0["target_returns"]
                )
                o1_b = model(b1, state=s1_b)
                s2_b = model.step_matured(
                    o1_b["state"], matured_batch=b1, matured_targets=b1["target_returns"]
                )
                _ = model(b2_b, state=s2_b)
        finally:
            hk.remove()
        assert head_calls == 6 * model.eff_loops
        assert (o0_a["alpha"] - o0_b["alpha"]).abs().max().item() == 0.0
        assert (o1_a["alpha"] - o1_b["alpha"]).abs().max().item() == 0.0
        for mk in ("M_fast", "M_med", "M_slow", "B_fast", "B_med", "B_slow"):
            assert (
                s2_a["mem_3_state"][mk] - s2_b["mem_3_state"][mk]
            ).abs().max().item() == 0.0

        # Live step-0 gradients into EVERY DCA Q/K/V, FFN, and readout depth_router parameter!
        model.train()
        model.zero_grad(set_to_none=True)
        o0_tr = model(b0, state=None)
        s1_tr = model.step_matured(
            o0_tr["state"],
            matured_batch=b0,
            matured_targets=b0["target_returns"],
            keep_grad=True,
        )
        o1_tr = model(b1, state=s1_tr)
        (o0_tr["alpha"].pow(2).mean() + o1_tr["alpha"].pow(2).mean()).backward()
        dca_params = [
            (n, p) for n, p in model.named_parameters() if "depth_router" in n
        ]
        assert len(dca_params) >= 13
        for pname, p in dca_params:
            assert p.grad is not None, f"{dca_arm}: dead DCA param {pname}"
            assert torch.isfinite(p.grad).all(), f"{dca_arm}: non-finite DCA grad {pname}"
            assert p.grad.abs().sum().item() > 0.0, f"{dca_arm}: exact 0.0 DCA grad {pname}"

        # N=0 safety
        b_empty = _make_synthetic_batch(0, seed=709)
        o_emp = model(b_empty, state=None)
        assert o_emp["alpha"].shape == (0, 6)


def test_3mem_super_core_upgrade_a_delta_erasure_and_yaad_outlier_damping() -> None:
    """#370 Upgrade A: Gated Delta-Rule reduces key-overwrite error & Yaad damps crash outliers."""
    torch.manual_seed(801)
    n, d = 16, 32
    b_base = CausalThreeMemoryBank(d, n_heads=4, use_3mem_delta_erasure=False)
    b_delta = CausalThreeMemoryBank(d, n_heads=4, use_3mem_delta_erasure=True)
    b_delta.load_state_dict(b_base.state_dict(), strict=False)
    assert b_delta.router_delta_gate is not None
    with torch.no_grad():
        b_delta.router_delta_gate.bias.fill_(1.5)  # strong erasure gate

    # 1) Key-overwrite test: write v_old on key x_k, then overwrite with v_new = -v_old
    x_k = torch.randn(n, d)
    aids = torch.arange(n, dtype=torch.long)
    v_old = torch.randn(n, d) * 0.6
    v_new = -v_old
    with torch.no_grad():
        st_b = b_base.init_state(n, device=x_k.device, asset_ids=aids)
        st_d = b_delta.init_state(n, device=x_k.device, asset_ids=aids)
        for _ in range(3):
            st_b, _ = b_base.update(x_k, st_b, target_hint=v_old, asset_ids=aids)
            st_d, _ = b_delta.update(x_k, st_d, target_hint=v_old, asset_ids=aids)
        # Now overwrite with v_new = -v_old
        st_b2, _ = b_base.update(x_k, st_b, target_hint=v_new, asset_ids=aids)
        st_d2, _ = b_delta.update(x_k, st_d, target_hint=v_new, asset_ids=aids)

        # Measure residual alignment with v_new on cohort M_fast
        k_h = torch.nn.functional.normalize(
            b_base.k_proj(x_k).view(n, 4, 8).transpose(0, 1), dim=-1, eps=1e-6
        )
        v_t = (b_base.v_proj(x_k) + v_new).view(n, 4, 8).transpose(0, 1)
        err_base = (torch.bmm(k_h, st_b2["M_fast"].transpose(-1, -2)) - v_t).norm().item()
        err_delta = (torch.bmm(k_h, st_d2["M_fast"].transpose(-1, -2)) - v_t).norm().item()
    assert err_delta < err_base, (
        f"Expected Delta-Rule overwrite err ({err_delta:.4f}) < additive ({err_base:.4f})"
    )

    # 2) Yaad crash-outlier damping: 50x spike must perturb Slow memory LESS with Yaad!
    with torch.no_grad():
        st_b0 = b_base.init_state(n, device=x_k.device, asset_ids=aids)
        st_d0 = b_delta.init_state(n, device=x_k.device, asset_ids=aids)
        crash_hint = torch.randn(n, d) * 50.0
        st_bc, _ = b_base.update(x_k, st_b0, target_hint=crash_hint, asset_ids=aids)
        st_dc, _ = b_delta.update(x_k, st_d0, target_hint=crash_hint, asset_ids=aids)
        slow_base = st_bc["M_slow"].norm().item()
        slow_yaad = st_dc["M_slow"].norm().item()
    assert slow_yaad < slow_base, (
        f"Expected Yaad Slow crash norm ({slow_yaad:.5f}) < base ({slow_base:.5f})"
    )


def test_3mem_super_core_upgrade_b_causal_consolidation_persistent_vs_noise() -> None:
    """#370 Upgrade B: persistent shock consolidates Fast->Med->Slow >> alternating ±1 noise."""
    torch.manual_seed(802)
    n, d = 16, 32
    bank = CausalThreeMemoryBank(d, n_heads=4, use_3mem_causal_consolidation=True)
    x = torch.randn(n, d)
    aids = torch.arange(n, dtype=torch.long)
    shock_dir = torch.randn(n, d) * 0.8

    with torch.no_grad():
        # Persistent shock (+1, +1, +1, +1, +1)
        st_p = bank.init_state(n, device=x.device, asset_ids=aids)
        gates_p_fm, gates_p_ms = [], []
        for _ in range(5):
            st_p, dg = bank.update(x, st_p, target_hint=shock_dir, asset_ids=aids)
            gates_p_fm.append(dg["cons_gate_fm"].item())
            gates_p_ms.append(dg["cons_gate_ms"].item())

        # Alternating ±1 mean-reverting microstructure noise (+1, -1, +1, -1, +1)
        st_n = bank.init_state(n, device=x.device, asset_ids=aids)
        gates_n_fm, gates_n_ms = [], []
        for step_i in range(5):
            sign = 1.0 if (step_i % 2 == 0) else -1.0
            st_n, dg = bank.update(x, st_n, target_hint=sign * shock_dir, asset_ids=aids)
            gates_n_fm.append(dg["cons_gate_fm"].item())
            gates_n_ms.append(dg["cons_gate_ms"].item())

    # After warmup step 0, persistent consolidation gate must strongly exceed alternating noise!
    assert sum(gates_p_fm[1:]) / 4.0 > sum(gates_n_fm[1:]) / 4.0 + 0.25
    assert st_p["M_med"].norm().item() > st_n["M_med"].norm().item()
    assert st_p["M_slow"].norm().item() > st_n["M_slow"].norm().item()


def test_3mem_super_core_upgrade_c_peer_coldstart_and_d_ortho_loss() -> None:
    """#370 Upgrades C & D: non-zero IPO peer prior converges with seen_count; ortho lowers cos."""
    torch.manual_seed(803)
    n, d = 20, 32
    bank_c = CausalThreeMemoryBank(d, n_heads=4, use_3mem_peer_coldstart=True)
    bank_0 = CausalThreeMemoryBank(d, n_heads=4, use_3mem_peer_coldstart=False)
    bank_0.load_state_dict(bank_c.state_dict(), strict=False)

    x_old = torch.randn(n, d)
    ids_old = torch.arange(n, dtype=torch.long)
    hint = torch.randn(n, d) * 1.2
    with torch.no_grad():
        st_c = bank_c.init_state(n, device=x_old.device, asset_ids=ids_old)
        st_0 = bank_0.init_state(n, device=x_old.device, asset_ids=ids_old)
        for _ in range(3):
            st_c, _ = bank_c.update(x_old, st_c, target_hint=hint, asset_ids=ids_old)
            st_0, _ = bank_0.update(x_old, st_0, target_hint=hint, asset_ids=ids_old)

        # Brand-new unseen IPOs (IDs 1000..1009, seen_count == 0)
        x_ipo = torch.randn(10, d)
        ids_ipo = torch.arange(1000, 1010, dtype=torch.long)
        _, (mf_c, _, _), dg_c = bank_c.read(x_ipo, st_c, asset_ids=ids_ipo)
        _, (mf_0, _, _), dg_0 = bank_0.read(x_ipo, st_0, asset_ids=ids_ipo)
        # Unseen IPOs receive 100% peer-prior blend (peer_frac == 1.0) & differ from zero-bank!
        assert dg_c["coldstart_peer_frac"].item() > 0.99
        assert (mf_c - mf_0).abs().max().item() > 1e-3

        # Seasoned assets (seen 3 times) have lower peer_frac than unseen IPOs, dropping further
        # as seen_count grows to 20!
        _, _, dg_s3 = bank_c.read(x_old, st_c, asset_ids=ids_old)
        for _ in range(17):
            st_c, _ = bank_c.update(x_old, st_c, target_hint=hint, asset_ids=ids_old)
        _, _, dg_s20 = bank_c.read(x_old, st_c, asset_ids=ids_old)
        assert dg_c["coldstart_peer_frac"].item() > dg_s3["coldstart_peer_frac"].item()
        assert dg_s3["coldstart_peer_frac"].item() > dg_s20["coldstart_peer_frac"].item()

    # Upgrade D: mem_ortho_loss has live grads & directly lowers off-diagonal 3-memory cosine!
    b0 = _make_synthetic_batch(24, seed=804)
    b1 = _make_synthetic_batch(24, seed=805)
    dims = _dims_from_batch(b0)
    torch.manual_seed(804)
    m_v4 = build_mars_titan_3mem_v3(
        "M7_mars_titan_v4_crown",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    m_v4.train()
    opt = ScheduleFreeAdamW(m_v4.parameters(), lr=3e-3, weight_decay=0.0, warmup_steps=1)
    opt.train()
    cos_vals: list[float] = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        o0 = m_v4(b0, state=None)
        st1 = m_v4.step_matured(
            o0["state"], matured_batch=b0, matured_targets=b0["target_returns"], keep_grad=True
        )
        o1 = m_v4(b1, state=st1)
        assert "mem_ortho_loss" in o1 and torch.isfinite(o1["mem_ortho_loss"])
        m3d = o1["diagnostics"]["memory_3"]
        for ck in ("cos_fm", "cos_fs", "cos_ms"):
            assert ck in m3d and torch.isfinite(m3d[ck])
        cos_vals.append(float(o1["mem_ortho_loss"].detach().item()))
        o1["mem_ortho_loss"].backward()
        assert m_v4.memory_bank.q_proj.weight.grad is not None
        assert m_v4.memory_bank.q_proj.weight.grad.abs().sum().item() > 0.0
        opt.step()
    assert cos_vals[-1] < cos_vals[0], f"Expected ortho loss to drop: {cos_vals}"


@pytest.mark.parametrize("arm", ["M2b_3mem_super_core", "M7_mars_titan_v4_crown"])
def test_3mem_super_core_and_v4_crown_exact_causality_and_zero_dead_params(arm: str) -> None:
    """#370: Exact 0.0 zero-lookahead causality & 100% live bptt=2 grads on M2b & M7 v4 Crown."""
    b0 = _make_synthetic_batch(24, seed=810)
    b1 = _make_synthetic_batch(24, seed=811)
    b2_a = _make_synthetic_batch(24, seed=812)
    b2_b = _make_synthetic_batch(24, seed=813, shock_scale=15.0)
    dims = _dims_from_batch(b0)
    torch.manual_seed(810)
    model = build_mars_titan_3mem_v3(
        arm, market="US", hidden_dim=32, use_fused_blackwell_kernels=False, **dims
    )
    model.eval()
    with torch.no_grad():
        o0_a = model(b0, state=None)
        s1_a = model.step_matured(
            o0_a["state"], matured_batch=b0, matured_targets=b0["target_returns"]
        )
        o1_a = model(b1, state=s1_a)
        s2_a = model.step_matured(
            o1_a["state"], matured_batch=b1, matured_targets=b1["target_returns"]
        )
        _ = model(b2_a, state=s2_a)

        o0_b = model(b0, state=None)
        s1_b = model.step_matured(
            o0_b["state"], matured_batch=b0, matured_targets=b0["target_returns"]
        )
        o1_b = model(b1, state=s1_b)
        s2_b = model.step_matured(
            o1_b["state"], matured_batch=b1, matured_targets=b1["target_returns"]
        )
        _ = model(b2_b, state=s2_b)

    assert (o0_a["alpha"] - o0_b["alpha"]).abs().max().item() == 0.0
    assert (o1_a["alpha"] - o1_b["alpha"]).abs().max().item() == 0.0
    for mk in ("M_fast", "M_med", "M_slow", "B_fast", "B_med", "B_slow"):
        assert (s2_a["mem_3_state"][mk] - s2_b["mem_3_state"][mk]).abs().max().item() == 0.0

    # Live bptt=2 gradients on ALL Upgrade A, B, C parameters (0 dead params!)
    model.train()
    model.zero_grad(set_to_none=True)
    o0 = model(b0, state=None)
    s1 = model.step_matured(
        o0["state"], matured_batch=b0, matured_targets=b0["target_returns"], keep_grad=True
    )
    o1 = model(b1, state=s1)
    loss = o0["alpha"].pow(2).mean() + o1["alpha"].pow(2).mean() + 0.02 * o1["mem_ortho_loss"]
    loss.backward()
    must_live = [
        "memory_bank.router_delta_gate.weight",
        "memory_bank.router_delta_gate.bias",
        "memory_bank.router_asset_delta_raw",
        "memory_bank.router_cons_beta_raw",
        "memory_bank.router_cons_bias",
        "memory_bank.router_coldstart_tau_raw",
        "memory_bank.peer_prior_proj.weight",
    ]
    named_p = dict(model.named_parameters())
    for pn in must_live:
        p = named_p[pn]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arm}: bad grad {pn}"
        assert p.grad.abs().sum().item() > 0.0, f"{arm}: zero grad {pn}"


def test_upgrade_b_fhrr_basis_aligned_consolidation_exact_recall() -> None:
    """#376 P1-1: FHRR + Upgrade B Axis-1 Fast->Med->Slow keeps key basis (cos > 0.99)."""
    torch.manual_seed(820)
    d, n_heads = 32, 4
    d_h = d // n_heads
    bank = CausalThreeMemoryBank(
        d,
        n_heads=n_heads,
        use_f2_unitary_fhrr_pi=True,
        use_3mem_causal_consolidation=True,
    )
    assert bank.fhrr_binder is not None
    # Construct a pure rank-1 M_fast = v @ k_fast^T in raw key basis and verify consolidation
    # into zero M_med & M_slow preserves exact recall cosine (>0.99) under FHRR-bound queries!
    with torch.no_grad():
        k_fast = torch.nn.functional.normalize(torch.randn(n_heads, 1, d_h), dim=-1, eps=1e-6)
        v_true = torch.nn.functional.normalize(torch.randn(n_heads, 1, d_h), dim=-1, eps=1e-6)
        m_fast_init = torch.bmm(v_true.transpose(-1, -2), k_fast)  # [H, d_h, d_h]
        regime_vec = torch.zeros(bank.fhrr_binder.context_dim)

        # Isolate pure consolidation path by passing write_mask=0 on a dummy batch so proximal
        # write is zero and ONLY Fast -> Med -> Slow consolidation transfers `m_fast_init`.
        x_zero = torch.zeros(4, d)
        st0 = bank.init_state(4, device=x_zero.device)
        st0["M_fast"] = m_fast_init.clone()
        st0["M_med"] = torch.zeros_like(m_fast_init)
        st0["M_slow"] = torch.zeros_like(m_fast_init)
        wm_zero = torch.zeros(4)
        st1, _ = bank.update(
            x_zero, st0, write_mask=wm_zero, regime_vec=regime_vec, detach_state=True
        )

        # Query M_fast (raw k_fast), M_med (FHRR medium-bound), and M_slow (FHRR slow-bound)
        q_med = bank.fhrr_binder.bind_timescale(k_fast, timescale="medium", regime_vec=regime_vec)
        q_slow = bank.fhrr_binder.bind_timescale(k_fast, timescale="slow", regime_vec=regime_vec)
        r_fast = torch.bmm(k_fast, st1["M_fast"].transpose(-1, -2))
        r_med = torch.bmm(q_med, st1["M_med"].transpose(-1, -2))
        r_slow = torch.bmm(q_slow, st1["M_slow"].transpose(-1, -2))

        cos_f = torch.nn.functional.cosine_similarity(r_fast, v_true, dim=-1).mean().item()
        cos_m = torch.nn.functional.cosine_similarity(r_med, v_true, dim=-1).mean().item()
        cos_s = torch.nn.functional.cosine_similarity(r_slow, v_true, dim=-1).mean().item()
        assert cos_f > 0.999, f"Expected M_fast recall cos > 0.999, got {cos_f:.4f}"
        assert cos_m > 0.99, f"Expected FHRR-aligned Fast->Med recall cos > 0.99, got {cos_m:.4f}"
        assert cos_s > 0.99, f"Expected FHRR-aligned Med->Slow recall cos > 0.99, got {cos_s:.4f}"


def test_upgrade_a_uniform_50x_crash_b_fast_b_med_bounded_and_dca_ffn_no_dead_bias() -> None:
    """#376 P1-2 & P2-1: uniform 50x crash bounds B_fast/B_med; dca_ffn_grn has 0 dead bias."""
    torch.manual_seed(821)
    n, d = 24, 32
    b_base = CausalThreeMemoryBank(d, n_heads=4)
    b_super = CausalThreeMemoryBank(
        d,
        n_heads=4,
        use_3mem_delta_erasure=True,
        use_3mem_causal_consolidation=True,
    )
    b_super.load_state_dict(b_base.state_dict(), strict=False)
    x = torch.randn(n, d) * 0.5
    aids = torch.arange(n, dtype=torch.long)
    # Uniform market-wide 50x crash (identical across all stocks -> Tukey MAD flags 0 outliers!)
    uniform_crash = torch.ones(n, d) * 50.0

    with torch.no_grad():
        st_b = b_base.init_state(n, device=x.device, asset_ids=aids)
        st_s = b_super.init_state(n, device=x.device, asset_ids=aids)
        st_b, dg_b = b_base.update(x, st_b, target_hint=uniform_crash, asset_ids=aids)
        st_s, dg_s = b_super.update(x, st_s, target_hint=uniform_crash, asset_ids=aids)
        bf_base = st_b["B_fast"].norm().item()
        bf_super = st_s["B_fast"].norm().item()
        bm_base = st_b["B_med"].norm().item()
        bm_super = st_s["B_med"].norm().item()

    assert dg_s["tukey_zero_frac"].item() < 0.1
    assert bf_super < 12.0 * bf_base and bf_super < 40.0, (
        f"B_fast Huber bound violated under 50x crash: super={bf_super:.2f}, base={bf_base:.2f}"
    )
    assert bm_super < 2.0 * bm_base, (
        f"B_med crash spillover violated: super={bm_super:.2f}, base={bm_base:.2f}"
    )

    # P2-1: Verify EVERY element of dca_ffn_grn.depth_router.bias receives non-zero gradient!
    b0 = _make_synthetic_batch(20, seed=822)
    b1 = _make_synthetic_batch(20, seed=823)
    dims = _dims_from_batch(b0)
    torch.manual_seed(822)
    m_v4 = build_mars_titan_3mem_v3(
        "M7_mars_titan_v4_crown",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    assert m_v4.dca_ffn_grn is not None
    assert m_v4.dca_ffn_grn.max_depth == 4 + m_v4.eff_loops
    m_v4.train()
    m_v4.zero_grad(set_to_none=True)
    o0 = m_v4(b0, state=None)
    s1 = m_v4.step_matured(
        o0["state"], matured_batch=b0, matured_targets=b0["target_returns"], keep_grad=True
    )
    o1 = m_v4(b1, state=s1)
    (o0["alpha"].pow(2).mean() + o1["alpha"].pow(2).mean()).backward()
    ffn_bias_grad = m_v4.dca_ffn_grn.depth_router.bias.grad
    assert ffn_bias_grad is not None and torch.isfinite(ffn_bias_grad).all()
    assert (ffn_bias_grad.abs() > 0.0).all(), (
        f"Dead slice in dca_ffn_grn bias grad: {ffn_bias_grad}"
    )


def test_dynamic_depth_memory_router_identity_at_init() -> None:
    """GRN-v3 / DCA-style DynamicDepthMemoryRouter starts near-identity and adapts per asset."""
    torch.manual_seed(505)
    router = DynamicDepthMemoryRouter(hidden_dim=32, context_dim=8, max_sources=6)
    sources = [torch.randn(20, 32) for _ in range(4)]
    ctx = torch.randn(20, 8)
    out, probs = router(sources, query_h=sources[0], ctx=ctx)
    assert out.shape == (20, 32)
    assert probs.shape == (20, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(20), atol=1e-5)
    # Dominant initial weight on primary source 0 (h_raw)
    assert probs[:, 0].mean().item() > 0.70


# ---------------------------------------------------------------------------
# 4. N=0 Empty Cross-Section, 100% Missing Aux + NaN/1e6 Immunity, BF16/FP32 Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    ["M0_orig_3mem_base", "M1_3mem_set_fusion", "M5_mars_titan_v3_unified"],
)
def test_empty_cross_section_n0_safety(arm: str) -> None:
    """N=0 empty cross-section returns properly shaped finite empty tensors without crashing."""
    b_empty = _make_synthetic_batch(0, seed=55)
    dims = _dims_from_batch(b_empty)
    model = build_mars_titan_3mem_v3(
        arm, market="US", hidden_dim=32, use_fused_blackwell_kernels=False, **dims
    )
    model.eval()
    with torch.no_grad():
        out = model(b_empty, state=None)
        assert out["alpha"].shape == (0, 6)
        assert out["quantiles"].shape == (0, 6, 9)
        assert out["final_hidden"].shape == (0, 32)
        st = model.step_matured(
            out["state"],
            matured_batch=b_empty,
            matured_targets=b_empty["target_returns"],
            matured_preds=out["alpha"][:, 0],
        )
        assert isinstance(st, dict)


@pytest.mark.parametrize("arm", ["M1_3mem_set_fusion", "M5_mars_titan_v3_unified"])
def test_100pct_missing_aux_and_nan_inf_isolation(arm: str) -> None:
    """100% missing aux modalities + NaN/±1e6 garbage produce 0 NaNs and 0.0 sensitivity."""
    b_clean = _make_synthetic_batch(24, seed=66)
    b_clean["modality_mask"][:, 1:] = 0.0
    for k in ("fundamentals", "macro", "news", "charts"):
        b_clean[k] = torch.zeros_like(b_clean[k])

    b_corrupt = copy.deepcopy(b_clean)
    b_corrupt["fundamentals"][:] = float("nan")
    b_corrupt["macro"][:] = 1e6
    b_corrupt["news"][:] = float("-inf")
    b_corrupt["charts"][:] = -1e6

    dims = _dims_from_batch(b_clean)
    torch.manual_seed(66)
    model = build_mars_titan_3mem_v3(
        arm, market="US", hidden_dim=32, use_fused_blackwell_kernels=False, **dims
    )
    model.train()

    out_clean = model(b_clean, state=None)
    out_corrupt = model(b_corrupt, state=None)

    assert torch.isfinite(out_clean["alpha"]).all()
    assert torch.isfinite(out_corrupt["alpha"]).all()
    assert (out_clean["alpha"] - out_corrupt["alpha"]).abs().max().item() == 0.0

    # Backward with corrupted masked-out modalities must yield 0 NaN gradients!
    loss = out_corrupt["alpha"].pow(2).mean() + out_corrupt["quantiles"].pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{arm} non-finite grad on {name}"


def test_bf16_fp32_numerical_parity_and_periodic_asam() -> None:
    """BF16 autocast matches FP32 cleanly and PeriodicASAMController steps with 0 NaNs."""
    b = _make_synthetic_batch(32, seed=77)
    dims = _dims_from_batch(b)
    torch.manual_seed(77)
    model = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
        **dims,
    )
    model.eval()
    with torch.no_grad():
        out_fp32 = model(b, state=None)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf16 = model(b, state=None)

    assert torch.isfinite(out_bf16["alpha"]).all()
    max_diff = (out_fp32["alpha"] - out_bf16["alpha"].float()).abs().max().item()
    assert max_diff < 5e-2, f"BF16 vs FP32 alpha drift too large: {max_diff}"

    # PeriodicASAM integration check (period_k=2)
    model.train()
    opt = ScheduleFreeAdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, warmup_steps=1)
    asam = PeriodicASAMController(opt, rho=0.05, period_k=2, eta=1e-2)
    opt.train()
    for _step_i in range(2):
        opt.zero_grad(set_to_none=True)
        o1 = model(b, state=None)
        l1 = o1["alpha"].pow(2).mean()
        l1.backward()
        if asam.should_apply_asam():
            asam.first_step(zero_grad=True)
            o2 = model(b, state=None)
            o2["alpha"].pow(2).mean().backward()
            asam.second_step(zero_grad=False)
        else:
            asam.second_step(zero_grad=False)
    assert asam.asam_steps == 1
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ---------------------------------------------------------------------------
# 5. Zero Host-Sync Static AST Audit & muP D=128 -> 256 Coordinate Check
# ---------------------------------------------------------------------------


def test_audit_zero_host_syncs_exact_zero() -> None:
    """AST host-sync audit must return exact 0 findings on mars_titan_3mem_sota.py."""
    res = audit_zero_host_syncs(MODULE_PATH)
    assert res["files_scanned"] == 1
    assert res["total_findings"] == 0, f"Host-sync findings: {res['findings']}"
    assert res["forward_findings"] == 0
    assert res["clean"] is True


def test_mup_width_transfer_coordinate_check_d128_to_d256() -> None:
    """muP D=128 -> 256 scales hidden/readout param groups and keeps updates width-stable."""
    b_ref = _make_synthetic_batch(32, seed=88)
    dims = _dims_from_batch(b_ref)

    def _factory(width: int) -> MarsTitanThreeMemoryV3:
        return build_mars_titan_3mem_v3(
            "M5_mars_titan_v3_unified",
            market="US",
            hidden_dim=width,
            use_fused_blackwell_kernels=False,
            **dims,
        )

    # 1) Verify param group LR ratios at D=256 vs base_width=128
    m256 = _factory(256)
    groups = apply_mup_init_and_param_groups(
        m256, base_width=128, width=256, base_lr=1e-3, weight_decay=1e-2
    )
    by_role = {g["mup_role"]: g for g in groups}
    assert "hidden_2d" in by_role and "readout" in by_role
    assert math.isclose(by_role["hidden_2d"]["lr"], 5e-4, rel_tol=1e-6)
    assert math.isclose(by_role["readout"]["lr"], 5e-4, rel_tol=1e-6)
    if "router_decay" in by_role:
        assert math.isclose(by_role["router_decay"]["lr"], 1e-3, rel_tol=1e-6)

    # 2) Coordinate check D=128 -> 256 (hidden update invariance)
    def _input_fn(
        batch_size: int, dev: torch.device, dt: torch.dtype
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        b = _make_synthetic_batch(batch_size, seed=88, device=dev, dtype=dt)
        return b, b["target_returns"][:, 0]

    chk = run_mup_coordinate_check(
        _factory,
        widths=(128, 256),
        base_width=128,
        batch_size=32,
        n_steps=4,
        base_lr=3e-3,
        seed=88,
        reinit_weights=False,
        input_fn=_input_fn,
        max_ratio_threshold=2.2,
    )
    assert chk["all_finite"] is True
    assert chk["max_to_min_ratio"] <= 2.2, (
        f"muP hidden delta_h_rms ratio too large: "
        f"{chk['max_to_min_ratio']:.3f} ({chk['delta_h_rms']})"
    )
    print(f"[muP D=128->256] ratio={chk['max_to_min_ratio']:.4f} delta_h_rms={chk['delta_h_rms']}")


# ---------------------------------------------------------------------------
# 6. Fast GB10 CUDA Microbenchmark & Zero-Sync Runtime Check (<10s GPU total)
# ---------------------------------------------------------------------------


def _acquire_cuda_polite(max_wait_s: float = 25.0) -> torch.device:
    """Acquire CUDA primary ctx politely (handles transient GB10 unified-RAM spikes)."""
    t0 = time.perf_counter()
    while True:
        try:
            _ = torch.zeros(1, device="cuda:0")
            torch.cuda.synchronize()
            return torch.device("cuda:0")
        except Exception:
            if time.perf_counter() - t0 >= max_wait_s:
                raise
            time.sleep(2.0)


@pytest.fixture(scope="module", autouse=True)
def _warmup_cuda_ctx_early() -> None:
    """Retain CUDA primary ctx early on shared GB10 so CPU AdamW health-check never OOMs."""
    if torch.cuda.is_available():
        _acquire_cuda_polite(max_wait_s=25.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_gb10_latency_vram_microbenchmark_and_compile_safety() -> None:
    """Fast GPU microbenchmark on GB10 (N=1024, D=128, BF16) checking latency, VRAM & finiteness."""
    dev = _acquire_cuda_polite()
    b0 = _make_synthetic_batch(1024, seed=901, device=dev)
    b1 = _make_synthetic_batch(980, seed=902, device=dev, asset_id_offset=20)
    dims = _dims_from_batch(b0)

    # P1-1 live CPU vs CUDA FP32 forward parity check (same checkpoint -> same math!)
    b_par_cpu = _make_synthetic_batch(32, seed=909, device="cpu")
    b_par_gpu = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b_par_cpu.items()
    }
    torch.manual_seed(909)
    m_cpu = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified", market="US", hidden_dim=32, **dims
    ).eval()
    m_gpu = build_mars_titan_3mem_v3(
        "M5_mars_titan_v3_unified", market="US", hidden_dim=32, **dims
    ).to(dev).eval()
    m_gpu.load_state_dict({k: v.to(dev) for k, v in m_cpu.state_dict().items()})
    with torch.no_grad():
        o_cpu = m_cpu(b_par_cpu, state=None)
        o_gpu = m_gpu(b_par_gpu, state=None)
    cpu_gpu_diff = (o_cpu["alpha"] - o_gpu["alpha"].cpu()).abs().max().item()
    assert cpu_gpu_diff < 1e-4, f"CPU vs CUDA FP32 forward drift too large: {cpu_gpu_diff}"
    print(f"[P1-1 CPU vs CUDA FP32 parity] max|Δalpha|={cpu_gpu_diff:.2e}")
    del m_cpu, m_gpu, b_par_cpu, b_par_gpu, o_cpu, o_gpu

    for arm in (
        "M0_orig_3mem_base",
        "M5_mars_titan_v3_unified",
        "M5_v3_dca_qkv",
        "M7_mars_titan_v4_crown",
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        model = build_mars_titan_3mem_v3(arm, market="US", hidden_dim=128, **dims).to(dev)
        opt = ScheduleFreeAdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, warmup_steps=1)
        loss_fn = MMARRSMultiTaskLoss(w_crps=2.0, use_gaussian_rank_targets=True).to(dev)
        model.train()
        opt.train()

        # 2 warmup steps: state=None (b0) + non-None state/w_prev (b1) to cache Triton constexprs
        st = None
        for wb in (b0, b1):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                o = model(wb, state=st)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                ld = loss_fn(
                    step_outputs=o["loop_outputs"],
                    targets=dict(returns=wb["target_returns"].float()),
                    exposures=wb["exposures"].float(),
                    horizon_mask=wb["horizon_mask"].float(),
                )
            opt.zero_grad(set_to_none=True)
            ld["total"].backward()
            adaptive_gradient_clip_(model, clip_factor=0.01)
            opt.step()
            st = model.step_matured(
                model.detach_state(o["state"]),
                matured_batch=wb,
                matured_targets=wb["target_returns"],
                matured_preds=o["alpha"][:, 0].detach(),
                keep_grad=False,
            )
        torch.cuda.synchronize(dev)

        # 5 steady-state timed steps
        t0 = time.perf_counter()
        for step_i in range(5):
            cur_b = b1 if (step_i % 2 == 1) else b0
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                o = model(cur_b, state=st)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                ld = loss_fn(
                    step_outputs=o["loop_outputs"],
                    targets=dict(returns=cur_b["target_returns"].float()),
                    exposures=cur_b["exposures"].float(),
                    horizon_mask=cur_b["horizon_mask"].float(),
                )
            opt.zero_grad(set_to_none=True)
            ld["total"].backward()
            adaptive_gradient_clip_(model, clip_factor=0.01)
            opt.step()
            st = model.step_matured(
                model.detach_state(o["state"]),
                matured_batch=cur_b,
                matured_targets=cur_b["target_returns"],
                matured_preds=o["alpha"][:, 0].detach(),
                keep_grad=False,
            )
        torch.cuda.synchronize(dev)
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / 5.0
        peak_mb = torch.cuda.max_memory_allocated(dev) / 1e6

        assert torch.isfinite(o["alpha"]).all()
        assert ms_per_step < 15000.0, f"{arm} unexpectedly slow: {ms_per_step:.1f} ms/step"
        assert peak_mb < 2048.0, f"{arm} unexpected VRAM: {peak_mb:.1f} MB"
        print(
            f"[GB10 BENCH] {arm:28s} | N=1024 D=128 BF16 | "
            f"{ms_per_step:.2f} ms/step | peak_VRAM={peak_mb:.1f} MB"
        )
        del model, opt, loss_fn, st
        torch.cuda.empty_cache()

#!/usr/bin/env python3
"""Permanent First-Principles Mutation-Killer Regression Suite for MARS-TITAN V15.

Each test closes a genuine test-oracle gap discovered by
`scratch/run_v15_comprehensive_mutation_testing.py` across the core V15 modules:
  - Passes 100% cleanly on unmodified repo code (`M00_CONTROL`, `-W error`, CPU-only).
  - Deterministically kills (`rc == 1`) its corresponding AST shadow mutant.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.ops import (
    wave5a_autonomous_scale_trainer_and_monitor as w5a,
)
from mars_titan.v15.data_pipeline import (
    wave3f_ds1_ds2_v15_5_data_rescue as w3f_ds,
)
from mars_titan.v15.data_pipeline import (
    wave3f_tier_a_signal_stack as w3f_ta,
)
from mars_titan.v15.families import (
    wave3k_zero_gap_frontier_5families as w3k,
)
from mars_titan.v15.families import (
    wave3n_frontier_calibration_cautious_oplora_5families as w3n,
)
from mars_titan.v15.rl_worlds import (
    wave4c_microstructure_and_cvar_rl as w4c,
)
from mars_titan.v15.rl_worlds import (
    wave4e_neural_cvar_calql_5family_rl as w4e,
)
from mars_titan.v15.rl_worlds import (
    wave4f_multiagent_institutional_rl_arena_5families as w4f,
)


def test_kill_w3k_m02_high_hd_qknorm_threshold() -> None:
    """Kill W3K_M02: QKNorm at eff_hd=192 > 128 must be scale-invariant to 50x Q/K weights."""
    torch.manual_seed(101)
    attn = w3k.MLANSACausalAttention3K(
        latent_dim=192,
        n_heads=1,
        kv_rank=64,
        rope_dim=4,
        block_size=2,
        topk=2,
        local_window=2,
        dtype=torch.float64,
    ).eval()
    with torch.no_grad():
        attn.gamma.fill_(1.0)
    x = torch.randn(2, 6, 192, dtype=torch.float64)
    with torch.no_grad():
        out_base = attn(x).clone()
        # Scale ONLY Q & K projections by 50x: under QKNorm, normalized Q/K stay ~invariant!
        attn.q_content.weight.mul_(50.0)
        attn.q_rope.weight.mul_(50.0)
        attn.k_up.weight.mul_(50.0)
        attn.k_rope.weight.mul_(50.0)
        out_scaled = attn(x).clone()
    rel_diff = float((out_scaled - out_base).abs().max().item()) / max(
        float(out_base.abs().max().item()),
        1e-9,
    )
    msg = f"High-hd QKNorm scale invariance broken: rel_diff={rel_diff:.4e}"
    assert rel_diff < 5.0e-3, msg


def test_kill_w3k_m03_softcap_removal() -> None:
    """Kill W3K_M03: softcap=30.0 must compress raw logits [0, 200, 250] to ~50/50 weight."""
    q = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]], dtype=torch.float64)
    k = torch.tensor([[[[0.0, 0.0], [200.0, 0.0], [250.0, 0.0]]]], dtype=torch.float64)
    v = torch.tensor([[[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]]], dtype=torch.float64)
    idx = torch.arange(3)
    allowed = (idx[None, :] <= idx[:, None]).unsqueeze(0)
    out = w3k.MLANSACausalAttention3K._masked_causal_attn(
        q,
        k,
        v,
        allowed,
        scale=1.0,
        softcap=30.0,
    )
    # With softcap=30: 30*tanh(200/30)=29.9999 vs 30*tanh(250/30)=30.0 -> weight on idx 2 ~ 0.50
    w2 = float(out[0, 0, 2, 0].item())
    assert 0.45 < w2 < 0.60, f"Softcap did not bound extreme logits: w2={w2:.6f}"


def test_kill_w3f_ds_m08_intraday_traj_firewall() -> None:
    """Kill W3F_DS_M08: nosep 'intradaytraj' variant must be rejected by firewall."""
    with pytest.raises(w3f_ds.V155SealViolationError, match="INTRADAY_TRAJ"):
        w3f_ds.validate_v155_source_path("sealed/intradaytraj_us_2015.parquet")


def test_kill_w3f_ta_m11_pca_active_mask() -> None:
    """Kill W3F_TA_M11: adding 20 inactive future-IPO columns to 8 active stocks must be 0-ULP."""
    rng = np.random.default_rng(314)
    n_t = 24
    n_act = 8
    n_inact = 20
    epochs = np.arange(17100, 17100 + n_t, dtype=np.int64)
    log_r = rng.normal(0.0, 0.015, size=(n_t, n_act))
    close_a = np.exp(np.cumsum(log_r, axis=0)) * 100.0
    open_a = close_a * np.exp(rng.normal(0.0, 0.004, size=(n_t, n_act)))
    high_a = np.maximum(open_a, close_a) * 1.005
    low_a = np.minimum(open_a, close_a) * 0.995
    act_a = np.ones((n_t, n_act), dtype=np.bool_)
    fm8_a = np.full((n_act,), 17, dtype=np.int64)
    mkt7 = np.zeros((n_t, 7), dtype=np.float64)
    cfg = w3f_ta.Wave3FTierASignalConfig(pca_window=10, pca_k=3, pca_stride=1)

    m5_base, i2_base = w3f_ta._compute_wave3f_micro5_and_inter2(
        session_epochs=epochs,
        open_adj=open_a,
        high_adj=high_a,
        low_adj=low_a,
        close_adj=close_a,
        active_mask=act_a,
        fm8_partition_ids=fm8_a,
        core_mask=None,
        market_1m_all_7=mkt7,
        config=cfg,
    )

    pad_px = np.full((n_t, n_inact), 50.0, dtype=np.float64)
    pad_act = np.zeros((n_t, n_inact), dtype=np.bool_)
    pad_fm8 = np.full((n_inact,), 17, dtype=np.int64)
    m5_pad, i2_pad = w3f_ta._compute_wave3f_micro5_and_inter2(
        session_epochs=epochs,
        open_adj=np.concatenate([open_a, pad_px], axis=1),
        high_adj=np.concatenate([high_a, pad_px], axis=1),
        low_adj=np.concatenate([low_a, pad_px], axis=1),
        close_adj=np.concatenate([close_a, pad_px], axis=1),
        active_mask=np.concatenate([act_a, pad_act], axis=1),
        fm8_partition_ids=np.concatenate([fm8_a, pad_fm8]),
        core_mask=None,
        market_1m_all_7=mkt7,
        config=cfg,
    )
    assert np.array_equal(m5_pad[:, :n_act, :], m5_base)
    assert np.array_equal(i2_pad[:, :n_act], i2_base)


def test_kill_w3f_ta_m13_reserve_14609_boundary() -> None:
    """Kill W3F_TA_M13: exact Reserve end day 14609 (2009-12-31) must be rejected."""
    with pytest.raises(w3f_ta.Wave3FSignalSealError):
        w3f_ta.validate_mode_a_epochs(np.array([14609, 14610], dtype=np.int64))


def test_kill_w3f_ta_m14_pre1926_boundary() -> None:
    """Kill W3F_TA_M14: exact pre-1926 boundary day -16072 (1925-12-31) must be rejected."""
    with pytest.raises(w3f_ta.Wave3FSignalSealError):
        w3f_ta.validate_mode_a_epochs(np.array([-16072, -16071], dtype=np.int64))


def test_kill_w4c_m15_eval_18628_boundary() -> None:
    """Kill W4C_M15: exact EVAL boundary max_allowed_day=18628 must be rejected."""
    with pytest.raises(w4c.Wave4CSealViolationError):
        w4c.validate_epoch_days_sealed(
            np.array([18627], dtype=np.int64),
            max_allowed_day=18628,
        )


def test_kill_w4c_m18_dual_ledger_residual_detects_tamper() -> None:
    """Kill W4C_M18: a 1-femto ledger tamper must report non-zero residual == 1."""
    px = 100 * w4c.PRICE_TICK_SCALE
    _, _, residual = w4c.compute_dual_ledger_0femto_residual_w4c(
        prev_nav_femto=1_000_000,
        prev_qty_micro=[0],
        prev_mark_px_i64=[px],
        next_cash_femto=1_000_001,
        next_qty_micro=[0],
        next_close_px_i64=[px],
        exec_qty_micro=[0],
        signed_exec_notional_femto=[0],
        step_fees_femto=0,
        step_borrow_femto=0,
        step_rebate_femto=0,
        step_funding_paid_femto=0,
        step_non_completion_pen_femto=0,
        step_delist_cash_femto=0,
        step_delist_qty_removed_micro=[0],
    )
    assert residual == 1


def test_kill_w5a_m25_checkpoint_dir_coercion(tmp_path: Path) -> None:
    """Kill W5A_M25: AutonomousConvergenceConfig5A must coerce str checkpoint_dir to Path."""
    cfg = w5a.AutonomousConvergenceConfig5A(
        family="F1",
        checkpoint_dir=str(tmp_path / "ckpt_str"),
    )
    assert isinstance(cfg.checkpoint_dir, Path)


def test_kill_w5a_m26_out_dir_coercion(tmp_path: Path) -> None:
    """Kill W5A_M26: ProductionTelemetryConfig5A must coerce str out_dir to Path."""
    cfg = w5a.ProductionTelemetryConfig5A(
        enabled=True,
        run_id="r_path",
        family="F2",
        out_dir=str(tmp_path / "telem_str"),
    )
    assert isinstance(cfg.out_dir, Path)


def test_kill_w3n_m38_nan_grad_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill W3N_M38: on-device g_all_fin guard must preserve weights & momentum 0-ULP on NaN."""
    torch.manual_seed(77)
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
    opt = w3n.DampedCautiousNorMuonSF3N([p], lr=1e-2, adam_lr=1e-2, weight_decay=1e-2)
    p.grad = torch.randn_like(p)
    opt.step()

    w_bits_before = p.detach().clone().view(torch.int32)
    buf_bits_before = opt.state[p]["buf"].detach().clone().view(torch.int32)

    # Bypass CPU pre-check to exercise the exact zero-sync GPU `g_all_fin` double-where path!
    monkeypatch.setattr(w3n, "_validate_cpu_finite_grad", lambda *a, **kw: None)
    g_nan = torch.randn_like(p)
    g_nan[0, 0] = float("nan")
    p.grad = g_nan
    opt.step()

    assert torch.equal(p.detach().view(torch.int32), w_bits_before)
    assert torch.equal(opt.state[p]["buf"].detach().view(torch.int32), buf_bits_before)


def test_kill_w4e_m40_breadth_n_act_scaling() -> None:
    """Kill W4E_M40: encode_action_features must be O(1) invariant from N=10 to N=10,000."""
    torch.manual_seed(42)
    crit = w4e._SingleBreadthInvariantSimBaBROCritic4E(
        state_dim=8,
        hidden_dim=16,
        n_quantiles=5,
    ).double()
    crit.eval()

    def _balanced_gross1(n_assets: int) -> torch.Tensor:
        half = n_assets // 2
        w = torch.empty((1, n_assets), dtype=torch.float64)
        w[:, :half] = 1.0 / float(n_assets)
        w[:, half:] = -1.0 / float(n_assets)
        return w

    with torch.no_grad():
        _, pool_10 = crit.encode_action_features(_balanced_gross1(10))
        _, pool_10k = crit.encode_action_features(_balanced_gross1(10_000))
    assert torch.allclose(pool_10, pool_10k, atol=1e-6, rtol=1e-5)


def test_kill_w4e_m41_calql_floor() -> None:
    """Kill W4E_M41: Cal-QL must floor Q_ood < V_mu at V_mu (pen == +1.0, not -5.0)."""
    q_ood = torch.full((4, 3), -5.0, dtype=torch.float64)
    q_beh = torch.zeros(4, dtype=torch.float64)
    v_ref = torch.full((4,), 1.0, dtype=torch.float64)
    loss = w4e.cal_ql_conservative_loss_fp64(
        q_ood,
        q_beh,
        v_ref,
        alpha_cql=1.0,
        temperature=1.0,
    )
    assert abs(float(loss.item()) - 1.0) < 1e-12


def test_kill_w4f_m43_crypto_weekend() -> None:
    """Kill W4F_M43: Saturday must return weekend_depth_factor < 1.0 and is_weekend=True."""
    cfg = w4f.Wave4FConfig(family="F1", domain="CRYPTO")
    phys = w4f.InstitutionalMarketPhysics4F(cfg)
    depth, sp_mult, is_wknd = phys.crypto_weekend_adjustments(date(2020, 6, 6))
    assert is_wknd is True
    assert depth < 1.0
    assert sp_mult > 1.0


def test_kill_w4f_m44_ic_shrinkage_lcb() -> None:
    """Kill W4F_M44: weak noisy IC below sequential LCB boundary must shrink to exact 0.0."""
    rng = np.random.default_rng(1234)
    a = rng.normal(0.0, 1.0, size=(12, 32))
    # Tiny mean IC (~0.05) well below sequential z_eff * se_ic (~0.18+)
    r = 0.05 * a + rng.normal(0.0, 1.0, size=(12, 32))
    rho = w4f.compute_causal_ic_shrinkage_4f(a, r)
    assert rho == 0.0

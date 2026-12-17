"""Comprehensive standalone & real-model test suite for Wave 3C 5-Family Upgrades (`#702` §3)."""

from __future__ import annotations

import ast
import gc
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import mars_titan.v15.campaigns.canonical_family_factory as p2  # noqa: E402
import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c  # noqa: E402


def _make_canonical_batch(n_a: int = 12, *, seed: int = 101, fm8_code: int = 17) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "market": "US",
        "day_int": 18050,
        "asset_ids": torch.arange(1, n_a + 1, dtype=torch.int64),
        "fm8_partition_id": torch.full((n_a,), int(fm8_code), dtype=torch.int64),
        "prices": torch.randn((n_a, 16), generator=gen, dtype=torch.float32),
        "fundamentals": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "macro": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "news": torch.zeros((n_a, 8), dtype=torch.float32),
        "charts": torch.zeros((n_a, 8), dtype=torch.float32),
        "physics_v4": torch.randn((n_a, 8), generator=gen, dtype=torch.float32),
        "high_snr_context": torch.randn((n_a, 12), generator=gen, dtype=torch.float32),
        "exposures": torch.randn((n_a, 6), generator=gen, dtype=torch.float32),
        "rmt_loadings": torch.randn((n_a, 5), generator=gen, dtype=torch.float32),
        "modality_mask": torch.ones((n_a, 5), dtype=torch.float32),
        "adv_usd": torch.linspace(1e6, 1e8, n_a, dtype=torch.float32),
        "realized_vol": torch.full((n_a,), 0.02, dtype=torch.float32),
        "dds_sigma": torch.full((n_a,), 0.02, dtype=torch.float32),
        "feature_valid_asof": torch.ones((n_a,), dtype=torch.bool),
        "channel_a_features": torch.randn((n_a, 15), generator=gen, dtype=torch.float32),
        "channel_b_features": torch.randn((n_a, 12), generator=gen, dtype=torch.float32),
        "channel_c_features": torch.randn((n_a, 5), generator=gen, dtype=torch.float32),
        "session_dt_days": torch.tensor(1.0, dtype=torch.float32),
    }


def _extract_hidden(raw: Any) -> torch.Tensor:
    out_d = raw[0] if isinstance(raw, tuple) else raw
    for k in ("final_hidden", "hidden", "h_final", "alpha"):
        v = out_d.get(k)
        if isinstance(v, torch.Tensor):
            return v
    raise KeyError(f"No hidden tensor in output keys: {list(out_d.keys())}")


def test_cross_family_isolation_strict_fp32_and_zero_ulp_off_all_5_families() -> None:
    """Verify `#419` zero cross-family mixing, `#1934` FP32, & `0-ULP` OFF on real `F1..F5`."""
    device = torch.device("cpu")
    batch = _make_canonical_batch(10, seed=11)

    # Cross-family mixing fails closed!
    dummy_m = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        w3c.attach_wave3c_family_upgrades(dummy_m, "F2", f4_cfg=w3c.F4Wave3CConfig(enabled=True))
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        w3c.validate_canonical_family("F1+F2")

    # Strict FP32 rejects FP16/BF16!
    lin = w3c.StrictFP32Linear(4, 4)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        lin(torch.randn((2, 4), dtype=torch.float16))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        lin(torch.randn((2, 4), dtype=torch.bfloat16))

    # Exact `0-ULP` OFF & `.remove()` parity across ALL 5 real canonical models!
    for idx, fam in enumerate(("F1", "F2", "F3", "F4", "F5")):
        model = p2.build_canonical_family_model(
            fam,
            market="US",
            hidden_dim=64,
            seed=20 + idx,
            device=device,
            f4_final_head_only=(fam == "F4"),
        )
        model.eval()
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            h_base = _extract_hidden(model(batch)).detach().clone()

        # Disabled config -> literal `0-ULP` untouched!
        h_off = w3c.attach_wave3c_family_upgrades(
            model,
            fam,
            f1_cfg=w3c.F1Wave3CConfig(enabled=False, hidden_dim=64) if fam == "F1" else None,
            f2_cfg=w3c.F2Wave3CConfig(enabled=False, hidden_dim=64) if fam == "F2" else None,
            f3_cfg=w3c.F3Wave3CConfig(enabled=False, hidden_dim=64) if fam == "F3" else None,
            f4_cfg=w3c.F4Wave3CConfig(enabled=False, hidden_dim=64) if fam == "F4" else None,
            f5_cfg=w3c.F5Wave3CConfig(enabled=False, hidden_dim=64) if fam == "F5" else None,
        )
        assert h_off.enabled is False and h_off.receipt()["n_added_params"] == 0
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            h_after_off = _extract_hidden(model(batch)).detach().clone()
        assert torch.equal(h_base, h_after_off), f"{fam} OFF mode drifted from baseline!"

        # Attach ON then `.remove()` -> literal `0-ULP` restoration!
        h_on = w3c.attach_wave3c_family_upgrades(
            model,
            fam,
            f1_cfg=w3c.F1Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F1" else None,
            f2_cfg=w3c.F2Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F2" else None,
            f3_cfg=w3c.F3Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F3" else None,
            f4_cfg=w3c.F4Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F4" else None,
            f5_cfg=w3c.F5Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F5" else None,
        )
        assert h_on.enabled is True
        h_on.remove()
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            h_restored = _extract_hidden(model(batch)).detach().clone()
        assert torch.equal(h_base, h_restored), f"{fam} .remove() did not restore 0-ULP state!"
        del model
    gc.collect()


def test_matured_origin_queue_lag2_and_segment_gap_reset() -> None:
    """Verify strict `a(y_s) <= day_t` (`lag=2`) queue & `raw_gap > 30` memory reset."""
    q = w3c.MaturedOriginQueue(max_pending=4)
    with pytest.raises(ValueError, match="CAUSAL_MATURITY_INVERSION"):
        q.enqueue(w3c.MaturedOriginEntry(origin_day=18005, maturity_day=18004))

    q.enqueue(w3c.MaturedOriginEntry(origin_day=18000, maturity_day=18002))
    assert q.pop_matured(18001) == [], "H_O2O origin MUST NOT mature at t+1!"
    ready = q.pop_matured(18002)
    assert len(ready) == 1 and ready[0].origin_day == 18000 and len(q) == 0

    class _DummyMemModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.resets = 0

        def reset_memory(self) -> None:
            self.resets += 1

    dm = _DummyMemModel()
    q.enqueue(w3c.MaturedOriginEntry(origin_day=13147, maturity_day=13149))
    assert w3c.reset_model_memory_on_segment_gap(dm, 13144, 13147, gap_days=30, queue=q) is False
    assert dm.resets == 0 and len(q) == 1
    # 2005-12-30 -> 2010-01-04 Reserve gap (`raw_gap = 1466 > 30`) MUST reset memory & clear queue!
    assert w3c.reset_model_memory_on_segment_gap(dm, 13147, 14613, gap_days=30, queue=q) is True
    assert dm.resets == 1 and len(q) == 0 and q.total_segment_clears == 1

    # Friday (17144) -> Monday (17147) has 3 calendar days but ONLY 1 trading session: MUST REJECT!
    q_sess = w3c.MaturedOriginQueue(min_lag_sessions=2)
    with pytest.raises(ValueError, match="CAUSAL_SESSION_LAG_VIOLATION"):
        q_sess.enqueue(
            w3c.MaturedOriginEntry(
                origin_day=17144,
                maturity_day=17147,
                origin_session_idx=10,
                maturity_session_idx=11,
            )
        )
    q_sess.enqueue(
        w3c.MaturedOriginEntry(
            origin_day=17144,
            maturity_day=17148,
            origin_session_idx=10,
            maturity_session_idx=12,
        )
    )
    assert q_sess.pop_matured(17148, current_session_idx=11) == []
    assert len(q_sess.pop_matured(17148, current_session_idx=12)) == 1
    with pytest.raises(ValueError, match="NON_MONOTONIC_QUEUE_DAY"):
        q_sess.pop_matured(17147, current_session_idx=12)


def test_shared_optimizer_hygiene_post_ssl_reset_lp_ft_wsd_and_decoupled_b_fp() -> None:
    """Verify `#686` post-SSL SF-Muon reset, LP-FT, WSD `1-sqrt`, & decoupled `opt_b/opt_fp`."""
    cfg = w3c.Wave3COptimizerHygieneConfig(enabled=True, total_sft_epochs=16)
    # WSD `1 - sqrt` schedule math
    assert abs(w3c.compute_wsd_1_minus_sqrt_lr_mult(0, 160, cooldown_frac=0.25) - 1.0) < 1e-12
    assert abs(w3c.compute_wsd_1_minus_sqrt_lr_mult(119, 160, cooldown_frac=0.25) - 1.0) < 1e-12
    m_mid = w3c.compute_wsd_1_minus_sqrt_lr_mult(130, 160, cooldown_frac=0.25, min_lr_ratio=0.05)
    assert 0.05 < m_mid < 1.0
    m_end = w3c.compute_wsd_1_minus_sqrt_lr_mult(160, 160, cooldown_frac=0.25, min_lr_ratio=0.05)
    assert abs(m_end - 0.05) < 1e-12
    assert abs(w3c.compute_linear_warmup_lr(0, 5e-4, warmup_steps=32) - (5e-4 / 32.0)) < 1e-12
    assert abs(w3c.compute_linear_warmup_lr(32, 5e-4, warmup_steps=32) - 5e-4) < 1e-12

    # Post-SSL SF-Muon reset commits Polyak weights & yields fresh `weight_sum == 0.0`!
    trunk = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
    head = torch.nn.Linear(4, 1)
    opt_ssl = w3c.reset_sf_muon_post_ssl(
        None, trunk, config=cfg, optimizer_kind="sf_muon_pe_k5", total_sft_steps=160
    )
    x = torch.randn((6, 8))
    trunk(x).pow(2).mean().backward()
    opt_ssl.step()
    opt_sft = w3c.reset_sf_muon_post_ssl(
        opt_ssl,
        trunk,
        extra_a_params=list(head.parameters()),
        config=cfg,
        optimizer_kind="sf_muon_pe_k5",
        total_sft_steps=160,
    )
    assert len(opt_ssl.state) == 0
    assert len(opt_sft.state) == 0, "Fresh SFT SF-Muon must start with empty state (weight_sum=0)!"
    # `W3C-5FAM-01`: Real ScheduleFreeMuonOptimizer WSD phase counts MUST be populated (not silent!)
    assert getattr(opt_sft, "_wsd_phase_counts", None) is not None, (
        "SF-Muon WSD phase counts must be active after reset_sf_muon_post_ssl!"
    )
    assert opt_sft.param_groups[0].get("wsd_decay_shape") == "1-sqrt"
    assert int(opt_sft.param_groups[0].get("wsd_total_steps", 0)) == 160

    # LP-FT freeze keeps head trainable while freezing trunk
    frz = w3c.set_lp_ft_trunk_freeze(trunk, freeze_trunk=True, unfrozen_modules=[head])
    assert frz["frozen_params"] == 4 and all(p.requires_grad for p in head.parameters())
    assert all(not p.requires_grad for p in trunk.parameters())
    w3c.set_lp_ft_trunk_freeze(trunk, freeze_trunk=False, unfrozen_modules=[head])
    assert all(p.requires_grad for p in trunk.parameters())

    # Decoupled `opt_b` (0 WD on biases) & `opt_fp`
    class _FakeD3(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin_b = torch.nn.Linear(6, 4)

        def params_channel_b(self) -> list[torch.nn.Parameter]:
            return list(self.lin_b.parameters())

    d3_f = _FakeD3()
    fp_f = torch.nn.Linear(6, 2)
    opt_b, opt_fp = w3c.build_decoupled_wave3c_b_and_fp_optimizers(d3_f, fp_f, cfg)
    assert opt_b is not None and opt_fp is not None
    wds_b = {g["weight_decay"] for g in opt_b.param_groups}
    assert 0.0 in wds_b and cfg.b_weight_decay in wds_b
    assert opt_fp.param_groups[0]["lr"] == cfg.lr_fp
    assert opt_fp.param_groups[0]["weight_decay"] == 0.0


def test_f1_smooth_hint_fast_slow_contrast_csssa_and_spectral_guard_on_real_f1() -> None:
    """Verify F1 smooth hint (no 61% rail clip), FM-8 isolation, `CS-SSA`, & spectral guard."""
    # Smooth hint preserves strict monotonicity across `[0.5, 3.0]` where old `clamp(-0.5,0.5)` died
    z = torch.tensor([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0], dtype=torch.float32)
    h_sm = w3c.smooth_f1_target_hint(z, scale=3.0)
    assert torch.all(h_sm[1:] > h_sm[:-1]), "Smooth hint must remain strictly monotonic past 0.5!"
    assert float(h_sm.abs().max()) < 3.0

    # FM-8 isolation (`W3C-5FAM-09` kills `M5`): ASYMMETRIC CN=35 poison -> 0-ULP on US=17!
    z_m = torch.tensor([0.2, 0.8, -0.4, 1.2, 5.0, -5.0], dtype=torch.float32)
    z_m_pois = z_m.clone()
    z_m_pois[4:] = torch.tensor([1.0e6, 2.0e6])
    fm8 = torch.tensor([17, 17, 17, 17, 35, 35], dtype=torch.int64)
    o1 = w3c.smooth_f1_target_hint(z_m, fm8_partition_ids=fm8)
    o2 = w3c.smooth_f1_target_hint(z_m_pois, fm8_partition_ids=fm8)
    assert torch.equal(o1[:4], o2[:4]), "FM-8 leak in smooth_f1_target_hint!"

    # Real F1 attachment: live `fast_norm`/`slow_norm` hooks deliver real `contrast_proj` grads!
    model_f1 = p2.build_canonical_family_model(
        "F1", market="US", hidden_dim=64, seed=42, device=torch.device("cpu")
    )
    batch1 = _make_canonical_batch(12, seed=42)
    batch2 = _make_canonical_batch(12, seed=43)
    batch3 = _make_canonical_batch(12, seed=44)
    handle = w3c.attach_f1_wave3c_upgrades(
        model_f1,
        w3c.F1Wave3CConfig(
            enabled=True, hidden_dim=64, exposures_dim=6, rmt_loadings_dim=5, spectral_cap=2.0
        ),
    )
    model_f1.train()
    raw1 = model_f1(batch1)
    st1 = raw1[1] if isinstance(raw1, tuple) else raw1.get("state")
    # Mature TWO distinct sessions so fast/slow decay ratios break RMSNorm scale invariance!
    st1 = model_f1.step_matured(
        st1,
        matured_batch=batch1,
        matured_targets=torch.linspace(-0.04, 0.04, 12, dtype=torch.float32).unsqueeze(-1),
    )
    raw2 = model_f1(batch2, state=st1)
    st2 = raw2[1] if isinstance(raw2, tuple) else raw2.get("state")
    st2 = model_f1.step_matured(
        st2,
        matured_batch=batch2,
        matured_targets=torch.linspace(0.05, -0.02, 12, dtype=torch.float32).unsqueeze(-1),
    )
    model_f1.zero_grad(set_to_none=True)
    raw3 = model_f1(batch3, state=st2)
    h_out = _extract_hidden(raw3)
    h_out.pow(2).mean().backward()
    assert isinstance(handle.module, w3c.F1FastMinusSlowContrastAndCSSSA)
    c_grad = handle.module.contrast_proj.weight.grad
    assert c_grad is not None and float(c_grad.abs().max().item()) > 1e-8, (
        "W3C-5FAM-02: F1 live memory_bank.read wrapper must deliver nonzero contrast_proj grad!"
    )
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 1e-8 for p in handle.parameters()
    ), "Expected nonzero step-1 gradient on F1 Wave 3C adapter!"

    # `W3C-5FAM-08`: Anti-symmetric `W @ 1 == 0` matrix MUST still be clamped strictly <= 2.05!
    class _AntiSymDummy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion_proj = torch.nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                alt = torch.tensor(
                    [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float32
                )
                w_as = torch.outer(alt, alt) * (10.0 / 8.0)  # W @ 1 == 0, sigma_max == 10.0!
                self.fusion_proj.weight.copy_(w_as)

    as_m = _AntiSymDummy()
    assert float((as_m.fusion_proj.weight @ torch.ones(8)).abs().max().item()) < 1e-6
    assert w3c.apply_f1_spectral_weight_guard_(as_m, max_sigma=2.0, power_iters=8) == 1
    smax_as = float(torch.linalg.svdvals(as_m.fusion_proj.weight.double())[0].item())
    assert smax_as <= 2.05, f"W3C-5FAM-08 anti-symmetric matrix escaped clamp: sigma={smax_as}"

    # Spectral guard clamps inflated `fusion_proj` weight strictly <= 2.02
    with torch.no_grad():
        for name, p in model_f1.named_parameters():
            if "fusion_proj" in name and p.ndim == 2:
                p.mul_(20.0)
                break
    res_m = handle.post_step_maintenance()
    assert res_m["f1_spectral_guarded_mats"] >= 1
    with torch.no_grad():
        for name, p in model_f1.named_parameters():
            if "fusion_proj" in name and p.ndim == 2:
                smax = float(torch.linalg.svdvals(p.double())[0].item())
                assert smax <= 2.05, f"Spectral guard failed to clamp fusion_proj: sigma={smax}"
    handle.remove()


def test_f2_sg1_sg2_sg3_sg4_so2_phase_st_pc_and_ecd_semigroup_on_real_f2() -> None:
    """Verify F2 `SG-1..SG-4`, `SO(2)` rotation invariance, `K=2` St-PC, & `F2-ECD` semigroup."""
    # 1. `SO(2)` relative phase is strictly invariant to global 2D rotation `R(theta)`!
    cfg_f2 = w3c.F2Wave3CConfig(enabled=True, hidden_dim=16, use_ecd_oscillator=True)
    mod_f2 = w3c.F2ThreeLevelLIBypassAndPhase(cfg_f2)
    with torch.no_grad():
        mod_f2.so2_phase_proj.weight.fill_(0.05)
    h = torch.randn((10, 16), dtype=torch.float32)
    theta = 1.2345
    c_t, s_t = math.cos(theta), math.sin(theta)
    pairs = h.reshape(10, 8, 2)
    h_rot = torch.stack(
        (c_t * pairs[..., 0] - s_t * pairs[..., 1], s_t * pairs[..., 0] + c_t * pairs[..., 1]),
        dim=-1,
    ).reshape(10, 16)
    p1 = mod_f2.compute_so2_relative_phase(h)
    p2_rot = mod_f2.compute_so2_relative_phase(h_rot)
    assert float((p1.detach() - p2_rot.detach()).abs().max().item()) < 1e-5, (
        "SO(2) group relative phase failed invariance!"
    )

    # 1b. `W3C-5FAM-05b`: FM-8 cluster_probs isolation in BOTH `compute_li_bypass` & `SO(2)` phase!
    with torch.no_grad():
        mod_f2.mkt_bypass.weight.fill_(0.05)
        mod_f2.sec_bypass.weight.fill_(0.05)
    fm8_mix = torch.tensor([17, 17, 17, 17, 17, 35, 35, 35, 35, 35], dtype=torch.int64)
    c_probs_m = torch.softmax(torch.randn((10, 4)), dim=-1)
    h_pois = h.clone()
    h_pois[5:] = torch.tensor([1.0e5, 2.0e5] * 8, dtype=torch.float32)
    li1 = mod_f2.compute_li_bypass(h, cluster_probs=c_probs_m, fm8_partition_ids=fm8_mix)
    li2 = mod_f2.compute_li_bypass(h_pois, cluster_probs=c_probs_m, fm8_partition_ids=fm8_mix)
    assert torch.equal(li1[:5], li2[:5]), "W3C-5FAM-05b: FM-8 cluster leak in compute_li_bypass!"
    so1 = mod_f2.compute_so2_relative_phase(h, cluster_probs=c_probs_m, fm8_partition_ids=fm8_mix)
    so2 = mod_f2.compute_so2_relative_phase(
        h_pois, cluster_probs=c_probs_m, fm8_partition_ids=fm8_mix
    )
    assert torch.equal(so1[:5], so2[:5]), "W3C-5FAM-05b: FM-8 cluster leak in SO(2) relative phase!"

    # 2. `F2-ECD` exact semigroup (`dt=3` == three `dt=1` zero-input steps!) & Lyapunov contraction!
    ecd = mod_f2.ecd
    assert ecd is not None
    z0 = torch.randn((6, 16), dtype=torch.float32) * 0.5
    u0 = torch.zeros_like(z0)
    z_3step = z0
    for _ in range(3):
        z_3step, _ = ecd.step(z_3step, u0, dt=1.0)
    z_1jump, _ = ecd.step(z0, u0, dt=3.0)
    # Exact semigroup up to soft radius tanh (which is tiny at ||z|| ~ 0.5 << R_max=4.0)
    assert float((z_3step.detach() - z_1jump.detach()).abs().max().item()) < 5e-3
    assert float(z_1jump.detach().norm().item()) < float(z0.norm().item()), (
        "ECD must contract energy!"
    )

    # 3. Real F2: fail-closed `SG-2` without `lag2_verified=True` & unblocked with `lag2_verified`!
    model_f2 = p2.build_canonical_family_model(
        "F2", market="US", hidden_dim=64, seed=52, device=torch.device("cpu")
    )
    batch = _make_canonical_batch(10, seed=52)
    handle = w3c.attach_f2_wave3c_upgrades(
        model_f2, w3c.F2Wave3CConfig(enabled=True, hidden_dim=64, use_ecd_oscillator=True)
    )
    raw_f2 = model_f2(batch)
    out, st = raw_f2 if isinstance(raw_f2, tuple) else (raw_f2, raw_f2.get("state"))
    assert "f2_intrinsic_pc_energy" in out
    with pytest.raises(RuntimeError, match="F2_SG2_UNVERIFIED_LAG"):
        model_f2.step_matured(st, matured_targets=torch.randn((10, 1)), lag2_verified=False)
    st_upd = model_f2.step_matured(
        st, matured_targets=torch.randn((10, 1)) * 0.02, lag2_verified=True
    )
    assert isinstance(st_upd, dict) and "last_fm8_partition_ids" in st_upd

    # `W3C-5FAM-05a`: Mixed multi-market batch `[US=17, CN=35]` MUST NOT unblock/leak CN into US!
    st_mix = dict(st)
    st_mix["last_fm8_partition_ids"] = torch.tensor(
        [17, 17, 17, 17, 17, 35, 35, 35, 35, 35], dtype=torch.int64
    )
    buf_before = {
        n: b.detach().clone()
        for n, b in model_f2.named_buffers()
        if not n.startswith("_w3c_f2_adapter.")
    }
    st_mix_out = model_f2.step_matured(
        st_mix, matured_targets=torch.full((10, 1), 50.0), lag2_verified=True
    )
    for n, b in model_f2.named_buffers():
        if n in buf_before:
            assert torch.equal(b, buf_before[n]), (
                f"W3C-5FAM-05a: Multi-market F2 step_matured mutated buffer {n}!"
            )
    assert isinstance(st_mix_out, dict) and "last_fm8_partition_ids" in st_mix_out

    # `W3C-5FAM-05c`: Asset-ID-keyed ECD 2-session B01 permutation equivariance + gap reset!
    assert isinstance(handle.module, w3c.F2ThreeLevelLIBypassAndPhase)
    assert float(handle.module._ecd_table.abs().sum().item()) > 0.0
    assert w3c.reset_model_memory_on_segment_gap(model_f2, 13147, 14613, gap_days=30) is True
    assert float(handle.module._ecd_table.abs().sum().item()) == 0.0

    b_s1 = _make_canonical_batch(10, seed=55)
    b_s2 = _make_canonical_batch(10, seed=56)
    perm_f2 = torch.tensor([6, 1, 9, 0, 4, 8, 2, 7, 3, 5], dtype=torch.int64)
    b_s1_p = {
        k: (
            v[perm_f2]
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == 10
            else v
        )
        for k, v in b_s1.items()
    }
    b_s2_p = {
        k: (
            v[perm_f2]
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == 10
            else v
        )
        for k, v in b_s2.items()
    }
    model_f2.eval()
    with torch.no_grad():
        model_f2.reset_memory()
        raw_a1 = model_f2(b_s1)
        st_a1 = raw_a1[1] if isinstance(raw_a1, tuple) else raw_a1.get("state")
        h_a2 = _extract_hidden(model_f2(b_s2, state=st_a1)).detach().clone()
        model_f2.reset_memory()
        raw_b1 = model_f2(b_s1_p)
        st_b1 = raw_b1[1] if isinstance(raw_b1, tuple) else raw_b1.get("state")
        h_b2 = _extract_hidden(model_f2(b_s2_p, state=st_b1)).detach().clone()
    assert float((h_a2[perm_f2] - h_b2).abs().max().item()) < 1e-5, (
        "W3C-5FAM-05c: F2 2-session ECD failed B01 permutation equivariance!"
    )
    handle.remove()


def test_f3_t2_origin_binding_fp64_vff_rls_decollapse_and_pr_governor_on_real_f3() -> None:
    """Verify F3 `holographic_3l=None`, `t-2` `origin_x0`, FP64 VFF-RLS `8.5 KiB`, & PR governor."""
    assert w3c.compute_f3_titans_table_cap(64) == 2048
    assert w3c.compute_f3_titans_table_cap(15_000) == 30_000

    cfg_f3 = w3c.F3Wave3CConfig(enabled=True, hidden_dim=64, rls_dim=32)
    model_f3 = p2.build_canonical_family_model(
        "F3", market="US", hidden_dim=64, seed=62, device=torch.device("cpu")
    )
    had_h3l = getattr(model_f3, "holographic_3l", None) is not None
    handle = w3c.attach_f3_wave3c_upgrades(model_f3, cfg_f3)
    if had_h3l:
        assert model_f3.holographic_3l is None, "F3 Wave 3C must disable holographic_3l!"

    # `W3C-5FAM-03`: Real `InducedFactorCrossAttention` stabilizers & MoE balance LR <= 0.002!
    rec_core = getattr(model_f3, "recursive_core", None)
    assert rec_core is not None
    xattn = getattr(rec_core, "cross_asset_attn", None)
    assert xattn is not None
    assert xattn.post_norm is not None and xattn.use_peri_ln is True
    assert xattn.post_sdpa_gate_proj is not None and xattn.use_post_sdpa_gate == "head_scalar"
    assert xattn.v_res_logit is not None and xattn.use_loop_value_residual is True
    for r_m in getattr(rec_core, "step_routers", ()):
        r_m.train()
        b0 = r_m.balance_bias.detach().clone()
        loads_skew = torch.zeros((r_m.n_routed,), dtype=torch.float32)
        loads_skew[0] = 1.0
        r_m.update_balance_bias(loads_skew, lr=0.05)  # Legacy 0.05 MUST be capped to <= 0.002!
        delta_b = float((r_m.balance_bias - b0).abs().max().item())
        # Mean-centered step for lr=0.002 is <= 2.5*0.002=0.005 (vs ~0.125 uncapped lr=0.05!)
        assert delta_b <= 0.0055, f"W3C-5FAM-03: balance_bias step too large ({delta_b})!"
        with torch.no_grad():
            r_m.balance_bias.copy_(b0)
        break

    # Verify FP64 VFF-RLS state size (`32*32*8 + 32*8 = 8,448 B <= 8.5 KiB`) & non-trivial update
    f3_mod = handle.module
    assert isinstance(f3_mod, w3c.F3PostLoopZAHybridAndPRGovernor)
    rls_bytes = (
        f3_mod.rls._g_mat.numel() * f3_mod.rls._g_mat.element_size()
        + f3_mod.rls._b_vec.numel() * f3_mod.rls._b_vec.element_size()
    )
    assert rls_bytes == 8448

    batch = _make_canonical_batch(10, seed=62)
    # `W3C-5FAM-03-R2`: Prove all 3 stabilizers get live grads under FM-8 (`fm8_partition_id=17`)!
    model_f3.train()
    model_f3.zero_grad(set_to_none=True)
    with torch.no_grad():
        orig_og = xattn.out_gate.detach().clone()
        xattn.out_gate.fill_(0.1)
    raw_f3 = model_f3(batch)
    out, st = raw_f3 if isinstance(raw_f3, tuple) else (raw_f3, raw_f3.get("state"))
    assert "f3_pr_governor_loss" in out and torch.isfinite(out["f3_pr_governor_loss"])
    _extract_hidden(raw_f3).pow(2).mean().backward()
    pn_g = next(xattn.post_norm.parameters()).grad
    gp_g = xattn.post_sdpa_gate_proj.weight.grad
    vr_g = xattn.v_res_logit.grad
    assert pn_g is not None and float(pn_g.abs().max().item()) > 1e-6, (
        "W3C-5FAM-03-R2: post_norm received 0 grad under FM-8!"
    )
    assert gp_g is not None and float(gp_g.abs().max().item()) > 1e-6, (
        "W3C-5FAM-03-R2: post_sdpa_gate_proj received 0 grad under FM-8!"
    )
    assert vr_g is not None and float(vr_g.abs().max().item()) > 1e-6, (
        "W3C-5FAM-03-R2: v_res_logit received 0 grad under FM-8!"
    )
    with torch.no_grad():
        xattn.out_gate.copy_(orig_og)
    # Rank-1 collapsed hidden gets strictly positive PR governor penalty
    h_r1 = torch.ones((16, 64), dtype=torch.float32) * torch.linspace(1.0, 2.0, 16).unsqueeze(-1)
    assert float(f3_mod.compute_pr_governor_loss(h_r1).item()) > 0.01

    origin_x0 = torch.randn((10, 64), dtype=torch.float32)
    y_mat = torch.randn((10, 1), dtype=torch.float32) * 0.02
    model_f3.step_matured(
        st,
        matured_batch=batch,
        origin_x0=origin_x0,
        matured_targets=y_mat,
        matured_valid=torch.ones((10,), dtype=torch.bool),
        dt_days=3.0,
    )
    assert float(f3_mod.rls._g_mat.abs().sum().item()) > 0.0
    # `W3C-5FAM-04`: `F3MaturedRLSLinear.forward()` MUST be 100% read-only (eval & CUDAGraph safe!)
    with torch.no_grad():
        f3_mod.rls.innov_proj.weight.fill_(0.05)
        h_probe = torch.randn((10, 64), dtype=torch.float32)
        r_1, inv_1 = f3_mod.rls(h_probe)
        r_2, inv_2 = f3_mod.rls(h_probe)
    assert torch.equal(r_1, r_2) and torch.equal(inv_1, inv_2), (
        "W3C-5FAM-04: F3MaturedRLSLinear.forward() mutated state across repeated calls!"
    )
    assert float(inv_1.abs().max().item()) > 1e-6, "Expected nonzero buffered innovation readout!"
    handle.remove()
    assert (
        xattn.post_norm is None and xattn.post_sdpa_gate_proj is None and xattn.v_res_logit is None
    )
    if had_h3l:
        assert model_f3.holographic_3l is not None


def test_f4_arsenal32_live_bridge_double_severance_cure_and_2substep_ode_on_real_f4() -> None:
    """Prove `#684` Double Severance is CURED: `final_hidden` loss gives step-1 Arsenal32 grads!"""
    model_f4 = p2.build_canonical_family_model(
        "F4",
        market="US",
        hidden_dim=64,
        seed=72,
        device=torch.device("cpu"),
        f4_final_head_only=True,
    )
    batch = _make_canonical_batch(10, seed=72)
    arsenal = getattr(model_f4, "massive_tool_arsenal_32", None)
    assert isinstance(arsenal, torch.nn.Module), "Expected real F4 to have massive_tool_arsenal_32"

    # 1. Reproduce `#684` Double Severance BEFORE Wave 3C: `final_hidden` gives 0.0 grad!
    model_f4.zero_grad(set_to_none=True)
    raw_sev = model_f4(batch)
    out_sev = raw_sev[0] if isinstance(raw_sev, tuple) else raw_sev
    out_sev["final_hidden"].pow(2).mean().backward()
    g_before = arsenal.tool_basis_in.grad
    assert g_before is None or float(g_before.abs().max().item()) == 0.0

    # 2. Attach F4 Wave 3C -> nonzero step-1 Arsenal32 grads + T21..T26 masked (T27 awake)!
    model_f4.zero_grad(set_to_none=True)
    handle = w3c.attach_f4_wave3c_upgrades(
        model_f4, w3c.F4Wave3CConfig(enabled=True, hidden_dim=64)
    )
    assert float(arsenal.active_tool_mask[20:26].abs().sum().item()) == 0.0
    assert float(arsenal.active_tool_mask[26].item()) > 0.0
    # `W3C-5FAM-06`: Real `context_engineer.note_read_gate` MUST be capped `sigmoid <= 0.25`!
    ce = model_f4.cognitive_core.context_engineer
    assert float(torch.sigmoid(ce.note_read_gate).item()) <= 0.25 + 1e-6
    with torch.no_grad():
        ce.note_read_gate.fill_(
            5.0
        )  # Attempt upward drift; pre-forward hook MUST clamp before use!
    assert "named_features" not in batch  # Caller dict stays strictly unmutated!
    raw_live = model_f4(batch)
    assert float(torch.sigmoid(ce.note_read_gate).item()) <= 0.25 + 1e-6, (
        "W3C-5FAM-06: context_engineer.note_read_gate escaped <= 0.25 cap!"
    )
    out_live = raw_live[0] if isinstance(raw_live, tuple) else raw_live
    assert "named_features" not in batch
    out_live["final_hidden"].pow(2).mean().backward()
    g_after = arsenal.tool_basis_in.grad
    assert g_after is not None and float(g_after.abs().max().item()) > 1e-8, (
        "Arsenal32LiveBridge MUST deliver immediate nonzero step-1 gradient to tool_basis_in!"
    )
    # Disagreement contraction `g(V) = c^2 / (c^2 + V)` decreases strictly with epistemic var V
    br = handle.module
    assert isinstance(br, w3c.F4Arsenal32LiveBridgeAndSoftCapRMS)
    h_f = torch.zeros((4, 64))
    h_a = torch.ones((4, 64))
    v_lo = torch.zeros((4,))
    v_hi = torch.full((4,), 10.0)
    br_no_rms = w3c.F4Arsenal32LiveBridgeAndSoftCapRMS(
        w3c.F4Wave3CConfig(enabled=True, hidden_dim=64, use_ortho_softcap_rms=False)
    )
    y_lo = br_no_rms(h_f, h_a, tool_epistemic_var=v_lo)
    y_hi = br_no_rms(h_f, h_a, tool_epistemic_var=v_hi)
    assert float(y_hi.detach().abs().mean().item()) < float(y_lo.detach().abs().mean().item()) * 0.2
    handle.remove()
    assert float(arsenal.active_tool_mask[20:27].abs().sum().item()) > 0.0
    assert abs(float(ce.note_read_gate.item())) < 1e-6, (
        "Expected .remove() to restore note_read_gate!"
    )

    # `W3C-5FAM-09`: Exercise real F4 with real `LiquidNeuralODECore` (`n_substeps=2, max_dt=2.5`)!
    from mars_titan.models.mmarrs.cognitive_core import LiquidNeuralODECore

    m_f4_ode = p2.build_canonical_family_model(
        "F4",
        market="US",
        hidden_dim=64,
        seed=73,
        device=torch.device("cpu"),
        f4_final_head_only=True,
    )
    cc_ode = m_f4_ode.cognitive_core
    cc_ode.use_f4_continuous_liquid_ode = True
    cc_ode.core_cell = LiquidNeuralODECore(64, int(cc_ode.core_dim), n_substeps=8, max_dt=30.0)
    orig_sub = int(cc_ode.core_cell.n_substeps)
    h_ode = w3c.attach_f4_wave3c_upgrades(
        m_f4_ode, w3c.F4Wave3CConfig(enabled=True, hidden_dim=64, ode_n_substeps=2, ode_max_dt=2.5)
    )
    assert int(cc_ode.core_cell.n_substeps) == 2
    assert float(cc_ode.core_cell.max_dt) == 2.5
    out_ode = m_f4_ode(batch)
    assert torch.isfinite(_extract_hidden(out_ode)).all()
    h_ode.remove()
    assert int(cc_ode.core_cell.n_substeps) == orig_sub


def test_f5_ple_q_v2_fm8_bug_fix_qb_centering_k8_tabm_dc_filter_and_chunked_moe_on_real_f5() -> (
    None
):
    """Verify F5 `PLE-Q V2` FM-8 fix (`17,35,52`), `Q_B` `0-XOR` center, `TabM K=8`, & MoE."""
    # 1. `PLE-Q V2` fixes `range(9)` bug: real `US=17` & `CN=35` produce NON-CONSTANT embeddings!
    x_px = torch.linspace(-2.0, 2.0, 12).unsqueeze(-1).repeat(1, 4)
    x_ca = torch.linspace(-1.5, 1.5, 12).unsqueeze(-1).repeat(1, 3)
    fm8 = torch.tensor([17] * 6 + [35] * 6, dtype=torch.int64)
    ple = w3c.compute_ple_q_8bin_embeddings_v2(
        x_px, x_channel_a_blom=x_ca, n_bins=8, fm8_partition_ids=fm8
    )
    assert ple.shape == (12, (4 + 3) * 8)
    # `W3C-5FAM-09-R2` (kills `M12`): cross-asset `std(dim=0).max()` on `x_prices` MUST be `> 0.2`!
    assert float(ple[:6, : 4 * 8].std(dim=0).max().item()) > 0.2, (
        "US=17 PLE-Q V2 x_prices block collapsed identically across assets!"
    )
    # FM-8 isolation: poisoning CN=35 leaves US=17 literal 0-ULP identical!
    x_px_p = x_px.clone()
    x_px_p[6:] = 999.0
    ple_p = w3c.compute_ple_q_8bin_embeddings_v2(
        x_px_p, x_channel_a_blom=x_ca, n_bins=8, fm8_partition_ids=fm8
    )
    assert torch.equal(ple[:6], ple_p[:6]), "FM-8 leak in PLE-Q V2!"

    # 2. `Q_B` centering (`#682` #2): `E[Q_B^{F5}] == mu_TabM` with `0.0` (`0-XOR`) grad to `mu`!
    mu_tabm = torch.randn((8, 4), requires_grad=True)
    z_q = torch.tensor([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=torch.float32)
    q_b_zero_centered = z_q.view(1, 1, 5).expand(8, 4, 5).clone().requires_grad_(True)
    d3_mu_zero = torch.zeros((8, 4))
    q_anchored = w3c.anchor_f5_channel_b_quantiles(mu_tabm, q_b_zero_centered, d3_mu_zero)
    assert torch.allclose(q_anchored.mean(dim=-1), mu_tabm.detach(), atol=1e-6)
    q_anchored.pow(2).mean().backward()
    assert mu_tabm.grad is None, "0-XOR violated: Q_B centering leaked gradient into mu_TabM!"
    assert q_b_zero_centered.grad is not None

    # 3. `TabM K=8` exact `mu_a == mean_k(members)` + epistemic var + causal 21d DC filter!
    cfg_f5 = w3c.F5Wave3CConfig(enabled=True, hidden_dim=64, tabm_k=8, use_chunked_sparse_moe=True)
    tabm = w3c.F5TabMK8EpistemicAndDCFilter(in_dim=64 + 15, config=cfg_f5)
    x_a = torch.randn((10, 64 + 15))
    r1 = tabm(x_a, update_dc_state=True)
    assert torch.allclose(r1["mu_a"], r1["members"].mean(dim=1), atol=1e-6)
    assert float(r1["epistemic_var"].mean().item()) > 0.0
    # Step 1 had no prior DC state -> `mu_a_dc_filtered == mu_a`; step 2 shifts by `-lam * s_0`!
    assert torch.equal(r1["mu_a"], r1["mu_a_dc_filtered"])
    r2 = tabm(x_a, update_dc_state=True)
    assert float((r2["mu_a"].detach() - r2["mu_a_dc_filtered"].detach()).abs().max().item()) > 0.0
    tabm.reset_memory()
    r3 = tabm(x_a, update_dc_state=False)
    assert torch.equal(r3["mu_a"], r3["mu_a_dc_filtered"])

    # `W3C-5FAM-07`: `F5TabMK8` multi-market `_dc_ema` FM-8 isolation (CN poison -> 0-ULP on US!)
    fm8_t = torch.tensor([17] * 5 + [35] * 5, dtype=torch.int64)
    x_a_clean = torch.randn((10, 64 + 15))
    x_a_pois = x_a_clean.clone()
    x_a_pois[5:] = 100.0
    tabm.reset_memory()
    tabm(x_a_clean, update_dc_state=True, fm8_partition_ids=fm8_t)
    us_clean = tabm(x_a_clean, update_dc_state=False, fm8_partition_ids=fm8_t)["mu_a_dc_filtered"][
        :5
    ]
    tabm.reset_memory()
    tabm(x_a_pois, update_dc_state=True, fm8_partition_ids=fm8_t)
    us_pois = tabm(x_a_clean, update_dc_state=False, fm8_partition_ids=fm8_t)["mu_a_dc_filtered"][
        :5
    ]
    assert torch.equal(us_clean, us_pois), "W3C-5FAM-07: F5TabMK8 DC EMA leaked CN=35 into US=17!"
    # `W3C-5FAM-09-R2` (kills `M18` read-loop zeroing): DC filter MUST actually shift US=17!
    us_raw = tabm(x_a_clean, update_dc_state=False, fm8_partition_ids=fm8_t)["mu_a"][:5]
    assert not torch.equal(us_clean, us_raw), (
        "W3C-5FAM-09-R2: F5TabMK8 FM-8 DC read loop produced 0 shift on US=17!"
    )

    # 4. Chunked sparse SwiGLU MoE (`F5-U3`): FP64 `gradcheck` + deterministic mode exact parity!
    gen = torch.Generator(device="cpu").manual_seed(808)
    x64 = torch.randn((7, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    wg64 = torch.randn((4, 3, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    wv64 = torch.randn((4, 3, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    wd64 = torch.randn((4, 4, 3), generator=gen, dtype=torch.float64, requires_grad=True)
    t_idx = torch.topk(torch.randn((7, 4), generator=gen), k=2, dim=-1).indices
    t_w = torch.softmax(torch.randn((7, 2), generator=gen, dtype=torch.float64), dim=-1)
    t_w.requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, w: w3c._F5ChunkedSparseSwiGLUFn.apply(a, b, c, d, t_idx, w, 3),
        (x64, wg64, wv64, wd64, t_w),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # 5. Real F5 attachment end-to-end forward + backward + `.remove()`
    model_f5 = p2.build_canonical_family_model(
        "F5", market="US", hidden_dim=64, seed=82, device=torch.device("cpu")
    )
    handle = w3c.attach_f5_wave3c_upgrades(model_f5, cfg_f5)
    batch = _make_canonical_batch(10, seed=82)
    out_f5 = model_f5(batch)
    _extract_hidden(out_f5).pow(2).mean().backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 1e-8 for p in handle.parameters())
    handle.remove()


def test_b01_permutation_invariance_and_no_sync_ast_hygiene_all_5_families() -> None:
    """Verify `B01` issuer permutation invariance on ALL 5 real families + AST zero-sync audit."""
    # 1. Static AST audit: `0` bare `assert`s and `0` `.item()/.tolist()/.cpu()/.numpy()` in module!
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3c_standalone_5family_upgrades.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts at lines: {bare_asserts}"
    forbidden_sync_attrs = {"item", "tolist", "cpu", "numpy"}
    sync_hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden_sync_attrs:
                sync_hits.append((node.lineno, node.func.attr))
    assert sync_hits == [], f"Forbidden hot-path host syncs in Wave 3C library: {sync_hits}"

    # 2. Live `B01` issuer-order permutation invariance across ALL 5 real families `F1..F5`!
    device = torch.device("cpu")
    batch = _make_canonical_batch(10, seed=303)
    perm = torch.tensor([6, 1, 9, 0, 4, 8, 2, 7, 3, 5], dtype=torch.int64)
    batch_p = {
        k: (v[perm] if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == 10 else v)
        for k, v in batch.items()
    }
    for idx, fam in enumerate(("F1", "F2", "F3", "F4", "F5")):
        model = p2.build_canonical_family_model(
            fam,
            market="US",
            hidden_dim=64,
            seed=90 + idx,
            device=device,
            f4_final_head_only=(fam == "F4"),
        )
        handle = w3c.attach_wave3c_family_upgrades(
            model,
            fam,
            f1_cfg=w3c.F1Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F1" else None,
            f2_cfg=w3c.F2Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F2" else None,
            f3_cfg=w3c.F3Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F3" else None,
            f4_cfg=w3c.F4Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F4" else None,
            f5_cfg=w3c.F5Wave3CConfig(enabled=True, hidden_dim=64) if fam == "F5" else None,
        )
        model.eval()
        with torch.no_grad():
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            h1 = _extract_hidden(model(batch)).detach().clone()
            if hasattr(model, "reset_memory"):
                model.reset_memory()
            h2 = _extract_hidden(model(batch_p)).detach().clone()
        drift = float((h1[perm] - h2).abs().max().item())
        assert drift < 1e-5, f"{fam} Wave 3C B01 permutation drift={drift:.3e}"
        handle.remove()
        del model
    gc.collect()


def test_t59_p0_08_f3_rls_zero_forward_solves_and_solve_ex_ast_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`T59-P0-08`: Ban syncing linalg calls in `U`, 0 solves in `forward()`, singular fallback."""
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3c_standalone_5family_upgrades.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    banned_linalg = {"solve", "svdvals", "eigvalsh", "cholesky"}
    hits: list[tuple[int, str]] = []
    solve_ex_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            is_linalg = (
                isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "linalg"
            )
            if is_linalg and attr in banned_linalg:
                hits.append((node.lineno, f"linalg.{attr}"))
            if is_linalg and attr == "solve_ex":
                solve_ex_calls += 1
                ce = [kw.value for kw in node.keywords if kw.arg == "check_errors"]
                if not (len(ce) == 1 and isinstance(ce[0], ast.Constant) and ce[0].value is False):
                    hits.append((node.lineno, "linalg.solve_ex(check_errors!=False)"))
    assert hits == [], f"Forbidden CUDA-syncing linalg ops in U: {hits}"
    assert solve_ex_calls >= 1

    cfg_f3 = w3c.F3Wave3CConfig(enabled=True, hidden_dim=16, rls_dim=8)
    rls = w3c.F3MaturedRLSLinear(cfg_f3)
    calls = {"solve_ex": 0}
    orig_solve_ex = torch.linalg.solve_ex

    def _counting_solve_ex(*args: Any, **kwargs: Any) -> Any:
        calls["solve_ex"] += 1
        return orig_solve_ex(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "solve_ex", _counting_solve_ex)
    x = torch.randn((6, 16))
    rls.update_matured(x, torch.randn((6,)))
    assert calls["solve_ex"] == 1, f"Expected exactly 1 solve_ex in update_matured, got {calls}"
    rls(x)
    rls(x)
    assert calls["solve_ex"] == 1, "T59-P0-08: F3MaturedRLSLinear.forward() MUST perform 0 solves!"
    # Singular fallback (`info=1`) preserves previous finite `_w_cur` cleanly:
    w_before = rls._w_cur.detach().clone()

    def _singular_solve_ex(lhs: torch.Tensor, rhs: torch.Tensor, **kwargs: Any) -> Any:
        _ = (lhs, kwargs)
        return torch.full_like(rhs, float("nan")), torch.tensor(1, dtype=torch.int32)

    monkeypatch.setattr(torch.linalg, "solve_ex", _singular_solve_ex)
    rls.update_matured(x, torch.randn((6,)))
    assert torch.isfinite(rls._w_cur).all()
    assert torch.equal(rls._w_cur, w_before)


def test_t59_p0_09_and_p1_04_rls_nan_mask_small_weights_and_fp64_apply() -> None:
    """`T59-P0-09` & `T59-P1-04`: `0*NaN` RLS, small weights, `.to(float32)` FP64, F1 mask."""
    cfg_f3 = w3c.F3Wave3CConfig(enabled=True, hidden_dim=16, rls_dim=8)
    rls_a = w3c.F3MaturedRLSLinear(cfg_f3)
    rls_b = w3c.F3MaturedRLSLinear(cfg_f3)
    rls_b.load_state_dict(rls_a.state_dict())

    gen = torch.Generator(device="cpu").manual_seed(91)
    x0 = torch.randn((6, 16), generator=gen)
    e = torch.randn((6,), generator=gen)
    vm = torch.tensor([False, True, True, True, True, True], dtype=torch.bool)
    x0_nan = x0.clone()
    x0_nan[0, 0] = float("nan")
    e_nan = e.clone()
    e_nan[0] = float("nan")

    # `M03` kill: Run step 1 clean so `_g_mat`/`_w_cur`/`_has_innov_ema` are non-zero, then step 2
    # with `NaN` in invalid row 0 -> exact `0-ULP` equality on `_g_mat`, `_b_vec`, `_w_cur`, EMA!
    x0_init = torch.randn((6, 16), generator=gen)
    e_init = torch.randn((6,), generator=gen)
    rls_a.update_matured(x0_init, e_init)
    rls_b.update_matured(x0_init, e_init)
    assert float(rls_a._w_cur.abs().sum().item()) > 0.0
    rls_a.update_matured(x0, e, valid_mask=vm)
    rls_b.update_matured(x0_nan, e_nan, valid_mask=vm)
    assert torch.isfinite(rls_b._g_mat).all() and torch.isfinite(rls_b._w_cur).all()
    assert torch.equal(rls_a._g_mat, rls_b._g_mat)
    assert torch.equal(rls_a._b_vec, rls_b._b_vec)
    assert torch.equal(rls_a._w_cur, rls_b._w_cur)
    assert torch.equal(rls_a._innov_var_ema, rls_b._innov_var_ema)

    # `T59-P1-04`: Small positive weights (`sum_w = 0.25`) MUST update; `sum_w = 0` is 0-ULP no-op!
    rls_s = w3c.F3MaturedRLSLinear(cfg_f3)
    sw_small = torch.full((6,), 0.25 / 6.0, dtype=torch.float32)
    rls_s.update_matured(x0, e, sample_weights=sw_small)
    assert float(rls_s._g_mat.abs().sum().item()) > 0.0
    assert float(rls_s._w_cur.abs().sum().item()) > 0.0
    g_snap, w_snap = rls_s._g_mat.clone(), rls_s._w_cur.clone()
    rls_s.update_matured(x0, e, sample_weights=torch.zeros((6,)))
    assert torch.equal(rls_s._g_mat, g_snap) and torch.equal(rls_s._w_cur, w_snap)

    # `T59-P1-04`: `.to(torch.float32)` MUST preserve exact FP64 mantissa (`1 + 2^-40`)!
    val_fp64 = 1.0 + 2.0**-40  # 1.0000000000009095 (lost in FP32!)
    rls_s._w_cur.fill_(val_fp64)
    rls_s.to(dtype=torch.float32)
    assert rls_s._w_cur.dtype == torch.float64
    assert float(rls_s._w_cur[0].item()) == val_fp64

    tabm = w3c.F5TabMK8EpistemicAndDCFilter(
        in_dim=16, config=w3c.F5Wave3CConfig(enabled=True, hidden_dim=16)
    )
    tabm._dc_ema.fill_(val_fp64)
    tabm.to(dtype=torch.float32)
    assert tabm._dc_ema.dtype == torch.float64
    assert float(tabm._dc_ema[0, 0].item()) == val_fp64

    # `T59-P0-09`: F1 `_wrapped_step_matured(..., matured_valid=...)` excludes invalid rows!
    model_f1 = p2.build_canonical_family_model(
        "F1", market="US", hidden_dim=32, seed=42, device=torch.device("cpu")
    )
    captured_hints: list[torch.Tensor] = []
    orig_te = model_f1.target_encoder.forward

    def _spy_te(inp: torch.Tensor) -> torch.Tensor:
        captured_hints.append(inp.detach().clone())
        return orig_te(inp)

    model_f1.target_encoder.forward = _spy_te  # type: ignore[method-assign]
    handle_f1 = w3c.attach_f1_wave3c_upgrades(
        model_f1, w3c.F1Wave3CConfig(enabled=True, hidden_dim=32)
    )
    try:
        b1 = _make_canonical_batch(6, seed=42)
        raw1 = model_f1(b1)
        st1 = raw1[1] if isinstance(raw1, tuple) else raw1.get("state")
        y_m = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=torch.float32)
        mv_m = torch.tensor([False, True, True, True, True, True], dtype=torch.bool)
        model_f1.step_matured(st1, matured_batch=b1, matured_targets=y_m, matured_valid=mv_m)
        assert captured_hints, "F1 target_encoder was not invoked!"
        h_got = captured_hints[-1].reshape(-1)
        assert float(h_got[0].item()) == 0.0
        # Valid rows [1,2,3,4,5] have mean 3.0 -> row 3 (val=3.0) MUST map to exact 0.0!
        assert abs(float(h_got[3].item())) < 1e-6
    finally:
        handle_f1.remove()
        model_f1.target_encoder.forward = orig_te  # type: ignore[method-assign]


def test_t59_p0_13_f1_spectral_guard_clustered_adversary_and_healthy_no_crush() -> None:
    """`T59-P0-13` + `#763`: Clamp clustered spectrum `<= 2.005` with `0.00%` healthy shrinkage."""

    class _MatHolder(torch.nn.Module):
        def __init__(self, mat: torch.Tensor) -> None:
            super().__init__()
            self.q_proj = torch.nn.Parameter(mat.clone())

    # 1. Clustered adversary: diag(2.4, 1.99 * 127)
    d_adv = torch.full((128,), 1.99, dtype=torch.float32)
    d_adv[0] = 2.4
    m_adv = _MatHolder(torch.diag(d_adv))
    assert w3c.apply_f1_spectral_weight_guard_(m_adv, max_sigma=2.0, power_iters=7) == 1
    s_adv_post = float(torch.linalg.svdvals(m_adv.q_proj.detach().to(torch.float64))[0].item())
    assert s_adv_post <= 2.005, f"Clustered adversary not clamped: sigma={s_adv_post}"

    # 2. Healthy Gaussian [128, 128] scaled to true sigma=1.80 -> MUST suffer 0.00% shrinkage!
    gen = torch.Generator(device="cpu").manual_seed(13)
    g_raw = torch.randn((128, 128), generator=gen, dtype=torch.float64)
    g_s0 = float(torch.linalg.svdvals(g_raw)[0].item())
    g_18 = (g_raw * (1.80 / g_s0)).to(dtype=torch.float32)
    m_healthy = _MatHolder(g_18)
    w3c.apply_f1_spectral_weight_guard_(m_healthy, max_sigma=2.0, power_iters=7)
    assert torch.equal(m_healthy.q_proj.detach(), g_18), (
        "T59-P0-13: Healthy sigma=1.80 weight was falsely crushed!"
    )

    # 3. Extremes: 2.0*I_128, 0.0, 1e20, 1e-20
    for mat_t, expect_cap in (
        (2.0 * torch.eye(128, dtype=torch.float32), 2.001),
        (torch.zeros((32, 32), dtype=torch.float32), 0.0),
        (torch.eye(32, dtype=torch.float32) * 1.0e20, 2.001),
        (torch.eye(32, dtype=torch.float32) * 1.0e-20, 1.0e-19),
    ):
        mh = _MatHolder(mat_t)
        w3c.apply_f1_spectral_weight_guard_(mh, max_sigma=2.0, power_iters=7)
        assert torch.isfinite(mh.q_proj).all()
        s_post = float(torch.linalg.svdvals(mh.q_proj.detach().to(torch.float64))[0].item())
        assert s_post <= expect_cap + 1e-6


def test_t59_p0_14_f2_student_t_pc_negative_predictor_monotonic_and_honest_energy() -> None:
    """`T59-P0-14`: `W=-I, x=0, h0=1` MUST decrease actual energy & report exact actual energy."""
    cfg_f2 = w3c.F2Wave3CConfig(enabled=True, hidden_dim=16)
    adp = w3c.F2ThreeLevelLIBypassAndPhase(cfg_f2)
    with torch.no_grad():
        adp.st_pc_pred.weight.copy_(-torch.eye(16, dtype=torch.float32))
        adp.st_pc_out.weight.copy_(torch.eye(16, dtype=torch.float32))
    h0 = torch.ones((4, 16), dtype=torch.float32)
    x_anc = torch.zeros((4, 16), dtype=torch.float32)
    e0 = float((0.5 * (x_anc - adp.st_pc_pred(h0)).to(torch.float64).pow(2).mean(dim=-1))[0].item())
    delta_h, e_rep = adp.compute_k2_student_t_pc(h0, x_anc)
    h_fin = h0 + delta_h
    e_act = 0.5 * (x_anc - adp.st_pc_pred(h_fin)).to(torch.float64).pow(2).mean(dim=-1)
    # `M07` kill: Strict descent `< e0 - 1e-2` (kills frozen wrong-sign grad where `e_act == e0`!)
    assert float(e_act.max().item()) < e0 - 1e-2
    assert float((e_rep.to(torch.float64) - e_act).abs().max().item()) < 1e-6


def test_t59_p0_15_f4_canonical_named_bundle_single_dds_and_dt_broadcast_guard() -> None:
    """`T59-P0-15` + `§9.1`: Canonical observables, `F4_DOUBLE_DDS_OWNER`, `[N,1]` `dt` guard."""
    b = _make_canonical_batch(8, seed=15)
    b["channel_a_features"] = torch.randn((8, 15))
    b["channel_b_features"] = torch.randn((8, 12))
    b["adv_usd"] = torch.linspace(1e6, 9e6, 8)
    nf1 = w3c.build_named_market_feature_bundle_from_batch(b)
    # Perturbing ch_a[:,13], ch_b[:,0], and prices[:,1] MUST leave liquidity & hl_range 0-ULP!
    b2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    b2["channel_a_features"][:, 13] += 77.0
    b2["channel_b_features"][:, 0] += 88.0
    b2["prices"][:, 1] += 99.0
    nf2 = w3c.build_named_market_feature_bundle_from_batch(b2)
    assert torch.equal(nf1.liquidity, nf2.liquidity)
    assert torch.equal(nf1.high_low_range, nf2.high_low_range)
    # Perturbing canonical `prices[:, 4]` MUST drive `high_low_range`!
    b3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    b3["prices"][:, 4] = b3["prices"][:, 4].abs() + 0.5
    nf3 = w3c.build_named_market_feature_bundle_from_batch(b3)
    assert not torch.equal(nf1.high_low_range, nf3.high_low_range)

    # Stacking `f345` DDS + Wave 3C F4 MUST fail closed with `F4_DOUBLE_DDS_OWNER`!
    from mars_titan.models.mmarrs.cognitive_core import LiquidNeuralODECore

    m_f4 = p2.build_canonical_family_model(
        "F4",
        market="US",
        hidden_dim=32,
        seed=15,
        device=torch.device("cpu"),
        f4_final_head_only=True,
    )
    m_f4.cognitive_core.use_f4_continuous_liquid_ode = True
    m_f4.cognitive_core.core_cell = LiquidNeuralODECore(
        32, int(m_f4.cognitive_core.core_dim), n_substeps=4, max_dt=10.0
    )
    orig_lc_fwd = m_f4.cognitive_core.core_cell.forward

    def attach_f4_dds_liquid_and_tool_gate() -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            return orig_lc_fwd(*args, **kwargs)

        return _wrapped

    m_f4.cognitive_core.core_cell.forward = attach_f4_dds_liquid_and_tool_gate()
    try:
        with pytest.raises(RuntimeError, match="F4_DOUBLE_DDS_OWNER"):
            w3c.attach_f4_wave3c_upgrades(m_f4, w3c.F4Wave3CConfig(enabled=True, hidden_dim=32))
    finally:
        m_f4.cognitive_core.core_cell.forward = orig_lc_fwd

    # After removing `f345`, `sigma=0.018` gives exact `1.0x` `dt` AND `[N,1]` `dt` stays `[N]`!
    h_w3c = w3c.attach_f4_wave3c_upgrades(m_f4, w3c.F4Wave3CConfig(enabled=True, hidden_dim=32))
    try:
        lc = m_f4.cognitive_core.core_cell
        b_dt = _make_canonical_batch(8, seed=16)
        b_dt["dds_sigma"] = torch.full((8,), 0.018, dtype=torch.float32)
        b_dt["session_dt_days"] = torch.ones((8, 1), dtype=torch.float32)
        seen_dt: list[torch.Tensor] = []
        orig_res = lc._resolve_dt

        def _spy_res(dt_in: Any, *r_args: Any, **r_kwargs: Any) -> torch.Tensor:
            if isinstance(dt_in, torch.Tensor):
                seen_dt.append(dt_in.detach().clone())
            return orig_res(dt_in, *r_args, **r_kwargs)

        lc._resolve_dt = _spy_res  # type: ignore[method-assign]
        try:
            m_f4(b_dt)
            dt_ref = seen_dt[-1].clone()
            b_dt2 = dict(b_dt)
            b_dt2["dds_sigma"] = torch.full((8,), 0.036, dtype=torch.float32)
            m_f4(b_dt2)
            dt_2x = seen_dt[-1].clone()
            # `M10` kill: Inject 2-D `dt=[8,1]` directly into wrapped `lc.forward` under active
            # `dds_ctx` so removing `_wrapped_lc_fwd`'s `[N,1]->[N]` squeeze produces `(8, 8)`!
            seen_dt.clear()
            wrapped_lc = lc.forward

            def _inject_2d_dt(
                x0_i: torch.Tensor,
                h_i: torch.Tensor,
                tm_i: torch.Tensor,
                *l_args: Any,
                dt: Any = 1.0,
                **l_kwargs: Any,
            ) -> torch.Tensor:
                _ = dt
                return wrapped_lc(
                    x0_i,
                    h_i,
                    tm_i,
                    *l_args,
                    dt=torch.ones((int(h_i.shape[0]), 1), dtype=torch.float32),
                    **l_kwargs,
                )

            lc.forward = _inject_2d_dt  # type: ignore[method-assign]
            try:
                m_f4(b_dt)
            finally:
                lc.forward = wrapped_lc  # type: ignore[method-assign]
            dt_direct = seen_dt[-1].clone()
        finally:
            lc._resolve_dt = orig_res  # type: ignore[method-assign]
        assert dt_ref.shape == (8,) and dt_2x.shape == (8,) and dt_direct.shape == (8,)
        assert torch.allclose(dt_2x, 2.0 * dt_ref, atol=1e-6)
    finally:
        h_w3c.remove()


def test_t59_p1_01_lp_ft_preserves_prefrozen_clears_grad_zero_sf_muon_drift_and_f5_moe_bias() -> (
    None
):
    """`T59-P1-01`: Pre-frozen preserved, `0.0` SF-Muon/AdamW drift on frozen, MoE bias frozen."""

    class _ToyNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_frozen = torch.nn.Linear(8, 8)
            self.pre_frozen.weight.requires_grad_(False)
            self.pre_frozen.bias.requires_grad_(False)
            self.trunk = torch.nn.Linear(8, 8)
            self.head = torch.nn.Linear(8, 1)

    net = _ToyNet()
    # Allocate zero grads on trunk before LP freeze (simulating reused buffer!)
    net.trunk.weight.grad = torch.zeros_like(net.trunk.weight)
    net.trunk.bias.grad = torch.zeros_like(net.trunk.bias)
    w3c.set_lp_ft_trunk_freeze(net, freeze_trunk=True, unfrozen_modules=[net.head])
    assert net.trunk.weight.grad is None and net.trunk.bias.grad is None
    assert net.trunk.weight.requires_grad is False
    w_before = net.trunk.weight.detach().clone()

    opt_sf = w3c.reset_sf_muon_post_ssl(
        None,
        net,
        extra_a_params=list(net.head.parameters()),
        optimizer_kind="sf_muon_pe_k5",
        total_sft_steps=10,
    )
    opt_aw = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.1)
    loss = net.head(net.trunk(torch.randn((4, 8)))).pow(2).mean()
    loss.backward()
    opt_sf.step()
    opt_aw.step()
    assert torch.equal(net.trunk.weight.detach(), w_before), (
        "T59-P1-01: Frozen trunk weight drifted under SF-Muon/AdamW!"
    )

    # Unfreeze MUST restore `trunk` while keeping `pre_frozen` strictly False!
    w3c.set_lp_ft_trunk_freeze(net, freeze_trunk=False, unfrozen_modules=[net.head])
    assert net.trunk.weight.requires_grad is True
    assert net.pre_frozen.weight.requires_grad is False

    # `F5ChunkedSparseMoEResidual._balance_bias` MUST NOT mutate when router is frozen (LP)!
    moe = w3c.F5ChunkedSparseMoEResidual(w3c.F5Wave3CConfig(enabled=True, hidden_dim=16))
    moe.train()
    for p in moe.parameters():
        p.requires_grad_(False)
    b0 = moe._balance_bias.detach().clone()
    moe(torch.randn((8, 16)))
    assert torch.equal(moe._balance_bias.detach(), b0)


def test_t59_p1_02_muon_exemption_real_f1_to_f5_spectral_and_memory() -> None:
    """`T59-P1-02`: `0` `_SpectralLinear` & `0` memory-bank 2D weights land in `use_muon=True`."""
    mem_toks = ("memory_bank", "replay_memory", "neuromod_memory")
    for idx, fam in enumerate(("F1", "F2", "F3", "F4", "F5")):
        m = p2.build_canonical_family_model(
            fam,
            market="US",
            hidden_dim=32,
            seed=200 + idx,
            device=torch.device("cpu"),
            f4_final_head_only=(fam == "F4"),
        )
        opt = w3c.reset_sf_muon_post_ssl(
            None, m, optimizer_kind="sf_muon_pe_k5", total_sft_steps=20
        )
        muon_ids = {id(p) for pg in opt.param_groups if pg.get("use_muon") for p in pg["params"]}
        param_to_mod = {id(p): mod for mod in m.modules() for p in mod.parameters(recurse=False)}
        leaked: list[str] = []
        for name, p in m.named_parameters():
            if id(p) not in muon_ids:
                continue
            owner = param_to_mod.get(id(p))
            is_spec = owner is not None and (
                "spectrallinear" in type(owner).__name__.lower() or hasattr(owner, "weight_u")
            )
            is_mem = any(tok in name.lower() for tok in mem_toks)
            if is_spec or is_mem:
                leaked.append(f"{fam}:{name}")
        assert leaked == [], f"T59-P1-02: Spectral/memory weights leaked into 5x Muon: {leaked}"


def test_t59_p1_06_f2_rollback_schema_preservation_and_ecd_lazy_alloc() -> None:
    """`T59-P1-06`: Multi-market rollback preserves `old_obj` keys/scalars; ECD off = 0 B."""
    cfg_off = w3c.F2Wave3CConfig(enabled=True, hidden_dim=32, use_ecd_oscillator=False)
    adp_off = w3c.F2ThreeLevelLIBypassAndPhase(cfg_off)
    assert adp_off._ecd_table is None

    class _DummyF2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4)))
            self.register_buffer("buf", torch.zeros((4,)))

        def step_matured(self, state: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            self.buf.add_(1.0)
            return {
                "h_mem": state["h_mem"] + 5.0,
                "step_count": int(state["step_count"]) + 1,
                "spurious_new_key": torch.ones((2,)),
            }

    dm = _DummyF2()
    h_f2 = w3c.attach_f2_wave3c_upgrades(dm, cfg_off)
    try:
        st_in = {
            "h_mem": torch.zeros((4, 4)),
            "step_count": 7,
            "keep_only_old": "meta_v1",
            "last_fm8_partition_ids": torch.tensor([17, 17, 35, 35], dtype=torch.int64),
        }
        st_out = dm.step_matured(st_in, lag2_verified=True)
        assert float(dm.buf.abs().sum().item()) == 0.0
        assert set(st_out.keys()) == set(st_in.keys())
        assert st_out["step_count"] == 7
        assert st_out["keep_only_old"] == "meta_v1"
        assert torch.equal(st_out["h_mem"], st_in["h_mem"])
    finally:
        h_f2.remove()


def test_t59_p1_08_matured_queue_overflow_raise_and_immutable_origin_clone() -> None:
    """`T59-P1-08`: Cloned origin tensors immune to caller mutation + overflow raises."""
    q = w3c.MaturedOriginQueue(max_pending=2, on_overflow="raise")
    x0 = torch.ones((4, 8))
    q.enqueue(w3c.MaturedOriginEntry(origin_day=18000, maturity_day=18002, origin_x0=x0))
    x0.fill_(9.0)
    q.enqueue(w3c.MaturedOriginEntry(origin_day=18001, maturity_day=18003, origin_x0=x0))
    with pytest.raises(RuntimeError, match="MATURED_ORIGIN_QUEUE_OVERFLOW"):
        q.enqueue(w3c.MaturedOriginEntry(origin_day=18002, maturity_day=18004, origin_x0=x0))
    popped = q.pop_matured(18002)
    assert len(popped) == 1 and popped[0].origin_x0 is not None
    assert float(popped[0].origin_x0.max().item()) == 1.0


def test_t59_p1_09_11_f4_epistemic_key_ple_q_inf_sentinel_and_tabm_fp64_rms() -> None:
    """`T59-P1-09/11` + `T59-P0-16`: F4 epistemic key, `PLE-Q` `inf`, TabM FP64 RMS & anchor."""
    # 1. F4 emits BOTH `"tool_epistemic_var"` and `"f4_tool_epistemic_var"`
    m_f4 = p2.build_canonical_family_model(
        "F4",
        market="US",
        hidden_dim=32,
        seed=44,
        device=torch.device("cpu"),
        f4_final_head_only=True,
    )
    h_f4 = w3c.attach_f4_wave3c_upgrades(m_f4, w3c.F4Wave3CConfig(enabled=True, hidden_dim=32))
    try:
        out_f4 = m_f4(_make_canonical_batch(8, seed=44))
        out_d = out_f4[0] if isinstance(out_f4, tuple) else out_f4
        assert "tool_epistemic_var" in out_d and "f4_tool_epistemic_var" in out_d
        assert torch.equal(out_d["tool_epistemic_var"], out_d["f4_tool_epistemic_var"])
    finally:
        h_f4.remove()

    # 2. `PLE-Q` `+inf` sentinel (`M16` kill): `1e31` row in US=17 matches US-only ground truth!
    x_px = torch.randn((8, 2), dtype=torch.float32)
    x_px[0, 0] = 1.0e31
    fm8 = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
    p1 = w3c.compute_ple_q_8bin_embeddings_v2(x_px, n_bins=8, fm8_partition_ids=fm8)
    p_us_truth = w3c.compute_ple_q_8bin_embeddings_v2(x_px[:4], n_bins=8, fm8_partition_ids=fm8[:4])
    x_px2 = x_px.clone()
    x_px2[4:] = 1.0e32
    p2_out = w3c.compute_ple_q_8bin_embeddings_v2(x_px2, n_bins=8, fm8_partition_ids=fm8)
    assert torch.equal(p1[:4], p2_out[:4])
    assert torch.equal(p1[:4], p_us_truth), "M16: `1e31` corrupted by non-inf sort sentinel!"

    # 3. `F5TabMK8` FP64 RMS stays finite on `1e20` inputs!
    tabm = w3c.F5TabMK8EpistemicAndDCFilter(
        in_dim=16, config=w3c.F5Wave3CConfig(enabled=True, hidden_dim=16)
    )
    out_big = tabm(torch.full((6, 16), 1.0e20, dtype=torch.float32), update_dc_state=False)
    assert torch.isfinite(out_big["mu_a"]).all()

    # 4. `anchor_f5_channel_b_quantiles(..., return_fp64=True)` preserves FP64 mean `< 1e-14`!
    mu_t = torch.tensor([[0.0123456789]], dtype=torch.float64)
    q_t = torch.tensor([[[-0.02, -0.01, 0.0, 0.01, 0.02]]], dtype=torch.float64) + 5.0
    qw = torch.ones((5,), dtype=torch.float64)
    q_anc = w3c.anchor_f5_channel_b_quantiles(
        mu_t, q_t, d3_mu_a=None, quadrature_weights=qw, return_fp64=True
    )
    assert q_anc.dtype == torch.float64
    assert abs(float(q_anc.mean().item()) - float(mu_t.item())) < 1e-14


def test_784_786_sf_muon_momentum_and_f3_min_loops_rls_vff_key_alignment() -> None:
    """`#784` (`muon_momentum=0.90`, Nesterov, cautious WD) + `#786` (`W3C-F3-GAP-01/02/03`)."""
    # 1. `#784`: `reset_sf_muon_post_ssl` enables `muon_momentum=0.90`, Nesterov, cautious WD!
    m_lin = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 4))
    hcfg = w3c.Wave3COptimizerHygieneConfig(enabled=True)
    assert hcfg.muon_momentum == 0.90
    assert hcfg.nesterov_muon is True
    assert hcfg.cautious_weight_decay is True
    opt = w3c.reset_sf_muon_post_ssl(None, m_lin, config=hcfg, optimizer_kind="sf_muon_pe_k5")
    assert opt.defaults["muon_momentum"] == 0.90
    assert opt._nesterov_muon is True
    assert opt.defaults["cautious_weight_decay"] is True

    # 2. `#786` `W3C-F3-GAP-01`: `min_loops=2` forces `halt_gate` pass 0 == 0.0 (no step-0 halt)!
    m_f3 = p2.build_canonical_family_model(
        "F3", market="US", hidden_dim=32, seed=86, device=torch.device("cpu")
    )
    h_f3 = w3c.attach_f3_wave3c_upgrades(
        m_f3, w3c.F3Wave3CConfig(enabled=True, hidden_dim=32, min_loops=2)
    )
    try:
        rec = m_f3.recursive_core
        assert getattr(rec, "use_decoupled_v3_balance", False) is True
        seen_halt: list[torch.Tensor] = []
        hg = rec.halt_gate
        orig_hg = hg.forward

        def _spy_hg(*a: Any, **kw: Any) -> torch.Tensor:
            out_h = orig_hg(*a, **kw)
            seen_halt.append(out_h.detach().clone())
            return out_h

        hg.forward = _spy_hg  # type: ignore[method-assign]
        try:
            b = _make_canonical_batch(6, seed=86)
            out_f3 = m_f3(b)
        finally:
            hg.forward = orig_hg  # type: ignore[method-assign]
        assert seen_halt, "F3 halt_gate was not invoked!"
        assert float(seen_halt[0].abs().max().item()) == 0.0, (
            "W3C-F3-GAP-01: pass 0 halt probability MUST be 0.0 when min_loops=2!"
        )
        # `#786` `W3C-F3-GAP-03`: Adapter reads RLS in `x0` key space matching `origin_x0` write!
        st_f3 = (
            out_f3[1]
            if isinstance(out_f3, tuple)
            else (out_f3.get("state", {}) if isinstance(out_f3, dict) else {})
        )
        assert isinstance(st_f3.get("last_x0"), torch.Tensor)
        seen_rls_in: list[torch.Tensor] = []
        rls_mod = h_f3.module.rls
        orig_rls_fwd = rls_mod.forward

        def _spy_rls(
            h_in: torch.Tensor, *r_a: Any, **r_kw: Any
        ) -> tuple[torch.Tensor, torch.Tensor]:
            seen_rls_in.append(h_in.detach().clone())
            return orig_rls_fwd(h_in, *r_a, **r_kw)

        rls_mod.forward = _spy_rls  # type: ignore[method-assign]
        try:
            out_f3_2 = m_f3(b)
        finally:
            rls_mod.forward = orig_rls_fwd  # type: ignore[method-assign]
        st_f3_2 = (
            out_f3_2[1]
            if isinstance(out_f3_2, tuple)
            else (out_f3_2.get("state", {}) if isinstance(out_f3_2, dict) else {})
        )
        assert seen_rls_in and torch.equal(seen_rls_in[-1], st_f3_2["last_x0"].detach())
    finally:
        h_f3.remove()

    # 3. `#786` `W3C-F3-GAP-02`: Scale-invariant VFF reacts to a 5x shock even at raw scale `0.02`!
    cfg_rls = w3c.F3Wave3CConfig(enabled=True, hidden_dim=16, rls_dim=8)
    rls_calm = w3c.F3MaturedRLSLinear(cfg_rls)
    rls_shock = w3c.F3MaturedRLSLinear(cfg_rls)
    rls_shock.load_state_dict(rls_calm.state_dict())
    gen = torch.Generator(device="cpu").manual_seed(87)
    x_base = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    e_base = torch.randn((8,), generator=gen, dtype=torch.float32) * 0.02
    rls_calm.update_matured(x_base, e_base)
    rls_shock.update_matured(x_base, e_base)
    tr_init = float(torch.trace(rls_calm._g_mat).item())
    assert tr_init > 0.0
    # Feed a calm small innovation vs a 5x volatility shock with zero new phi (`x_zero`)
    x_zero = torch.zeros_like(x_base)
    rls_calm.update_matured(x_zero, e_base * 0.2)
    rls_shock.update_matured(x_zero, e_base * 5.0)
    tr_calm = float(torch.trace(rls_calm._g_mat).item())
    tr_shock = float(torch.trace(rls_shock._g_mat).item())
    # Shock decay MUST be materially stronger than calm decay even at raw 0.02 return scale!
    assert tr_shock < tr_calm * 0.94, (
        f"W3C-F3-GAP-02: VFF did not react to 5x raw-scale shock ({tr_shock} vs {tr_calm})!"
    )


def test_round4_m3_sa_p0_01_to_05_and_fm8_rls_isolation() -> None:
    """`#822/#833/#824/#836`: Explicit Muon LR, F5 MoE maint/eval, F4 softcap, queue/F2, FM8 RLS."""

    # 1. `SA-P0-01 / M3-P0-01`: Explicit `lr_a * muon_lr_scale`, `adam_no_decay`, clean tokens!
    class _RoutingNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk_ffn_w_gate = torch.nn.Parameter(torch.randn((16, 16)))
            self.norm = torch.nn.LayerNorm(16)
            self.router = torch.nn.Linear(16, 4, bias=False)
            self.head = torch.nn.Linear(16, 4, bias=True)
            self.tabm_k8 = w3c.F5TabMK8EpistemicAndDCFilter(
                in_dim=16, config=w3c.F5Wave3CConfig(enabled=True, hidden_dim=16)
            )

    rnet = _RoutingNet()
    hcfg = w3c.Wave3COptimizerHygieneConfig(enabled=True, lr_a=2e-4, weight_decay_a=1e-2)
    assert hcfg.muon_lr_scale == 3.0
    opt_r = w3c.reset_sf_muon_post_ssl(
        None, rnet, config=hcfg, optimizer_kind="sf_muon_pe_k5", total_sft_steps=40
    )
    assert getattr(opt_r, "use_wsd_bema_tail", False) is True
    muon_pgs = [g for g in opt_r.param_groups if g.get("use_muon")]
    assert len(muon_pgs) == 1
    assert abs(float(muon_pgs[0]["lr"]) - 6e-4) < 1e-12, "Muon LR silent 1x bug!"
    muon_ids = {id(p) for p in muon_pgs[0]["params"]}
    no_wd_ids = {
        id(p)
        for g in opt_r.param_groups
        if (not g.get("use_muon")) and float(g["weight_decay"]) == 0.0
        for p in g["params"]
    }
    assert id(rnet.trunk_ffn_w_gate) in muon_ids
    assert id(rnet.tabm_k8.w1) in muon_ids
    assert id(rnet.router.weight) not in muon_ids
    assert id(rnet.head.weight) not in muon_ids
    for p_nd in (
        rnet.norm.weight,
        rnet.norm.bias,
        rnet.head.bias,
        rnet.tabm_k8.r1,
        rnet.tabm_k8.r2,
        rnet.tabm_k8.b1,
        rnet.tabm_k8.b2,
    ):
        assert id(p_nd) in no_wd_ids and id(p_nd) not in muon_ids

    # Live 1-step magnitude check: `muon_lr_scale=3.0` takes ~3.0x step vs `1.0`!
    m1 = torch.nn.Linear(16, 16, bias=False)
    m3 = torch.nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        m3.weight.copy_(m1.weight)
    opt1 = w3c.reset_sf_muon_post_ssl(
        None, m1, config=w3c.Wave3COptimizerHygieneConfig(enabled=True, muon_lr_scale=1.0)
    )
    opt3 = w3c.reset_sf_muon_post_ssl(
        None, m3, config=w3c.Wave3COptimizerHygieneConfig(enabled=True, muon_lr_scale=3.0)
    )
    g_fixed = torch.randn((16, 16))
    m1.weight.grad = g_fixed.clone()
    m3.weight.grad = g_fixed.clone()
    w0 = m1.weight.detach().clone()
    opt1.step()
    opt3.step()
    d1 = float((m1.weight.detach() - w0).norm().item())
    d3 = float((m3.weight.detach() - w0).norm().item())
    assert 2.8 < (d3 / max(d1, 1e-12)) < 3.2

    # 2. `SA-P0-02 / M3-P0-03`: `F4` `_softcap_rms` preserves cross-sectional dispersion!
    br = w3c.F4Arsenal32LiveBridgeAndSoftCapRMS(
        w3c.F4Wave3CConfig(enabled=True, hidden_dim=16, softcap_c=3.0)
    )
    x_disp = torch.stack(
        [
            torch.full((16,), 0.01),
            torch.full((16,), 1.0),
            torch.full((16,), 100.0),
        ]
    )
    y_disp = br._softcap_rms(x_disp)
    rms_out = y_disp.pow(2).mean(dim=-1).sqrt()
    assert float(rms_out[0].item()) < 0.02
    assert 0.90 < float(rms_out[1].item()) < 0.98
    assert 2.50 < float(rms_out[2].item()) < 3.00
    assert float((rms_out[2] / rms_out[0]).item()) > 200.0

    # 3. `SA-P0-03 / M3-P0-02`: `F5` `moe_res` on `model_f5`, frozen in eval, post-step maint!
    m_f5 = p2.build_canonical_family_model(
        "F5", market="US", hidden_dim=32, seed=91, device=torch.device("cpu")
    )
    h_f5 = w3c.attach_f5_wave3c_upgrades(
        m_f5,
        w3c.F5Wave3CConfig(enabled=True, hidden_dim=32, use_chunked_sparse_moe=True),
        tabm_in_dim=32 + 15,
    )
    try:
        assert hasattr(m_f5, "_w3c_f5_moe_res")
        moe_r = m_f5._w3c_f5_moe_res
        b_f5 = _make_canonical_batch(8, seed=91)
        m_f5.eval()
        assert moe_r.training is False
        bias0 = moe_r._balance_bias.detach().clone()
        m_f5(b_f5)
        h_f5.post_step_maintenance()
        assert torch.equal(moe_r._balance_bias.detach(), bias0), "MoE bias mutated in eval()!"
        m_f5.train()
        m_f5(b_f5)
        assert torch.equal(moe_r._balance_bias.detach(), bias0), "MoE bias mutated in forward()!"
        h_f5.post_step_maintenance()
        assert not torch.equal(moe_r._balance_bias.detach(), bias0)
    finally:
        h_f5.remove()
    assert not hasattr(m_f5, "_w3c_f5_moe_res")

    # 4. `SA-P0-04 / #824`: Queue same-day reject + `origin_batch` deep-clone + `F2` single-market!
    q = w3c.MaturedOriginQueue(min_lag_sessions=1)
    with pytest.raises(ValueError, match="CAUSAL_SAME_DAY_MATURITY_VIOLATION"):
        q.enqueue(w3c.MaturedOriginEntry(origin_day=18000, maturity_day=18000))
    ob_t = torch.ones((4, 4))
    q.enqueue(
        w3c.MaturedOriginEntry(
            origin_day=18000,
            maturity_day=18002,
            origin_batch={"px": ob_t},
            extra={"aux": ob_t},
        )
    )
    ob_t.fill_(99.0)
    pop_q = q.pop_matured(18002)
    assert len(pop_q) == 1
    assert float(pop_q[0].origin_batch["px"].max().item()) == 1.0
    assert float(pop_q[0].extra["aux"].max().item()) == 1.0

    class _DummySingleF2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones((4, 4)))
            self.register_buffer("buf", torch.zeros((4,)))

        def step_matured(self, state: dict[str, Any], **kw: Any) -> dict[str, Any]:
            _ = kw
            self.buf.add_(1.0)
            return {
                "h_mem": state["h_mem"] + 2.0,
                "step_count": int(state["step_count"]) + 1,
                "last_plasticity_consolidation": torch.ones((2,)),
            }

    dm_s = _DummySingleF2()
    h_dm = w3c.attach_f2_wave3c_upgrades(
        dm_s, w3c.F2Wave3CConfig(enabled=True, hidden_dim=16, use_ecd_oscillator=False)
    )
    try:
        st_s = dm_s.step_matured(
            {
                "h_mem": torch.zeros((4, 4)),
                "step_count": 7,
                "last_fm8_partition_ids": torch.tensor([17, 17, 17, 17], dtype=torch.int64),
            },
            lag2_verified=True,
        )
        assert st_s["step_count"] == 8 and "last_plasticity_consolidation" in st_s
        assert float(dm_s.buf.sum().item()) == 4.0
    finally:
        h_dm.remove()

    # 5. `SA-P0-05 / M3-P0-04/05`: F1 FFN spectral guard, F2 Ito-OU & padded ECD, centered PLE-Q!
    class _F1FFNDummy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate = torch.nn.Parameter(torch.eye(16) * 5.0)
            self.w_up = torch.nn.Parameter(torch.eye(16) * 5.0)
            self.w_down = torch.nn.Parameter(torch.eye(16) * 5.0)
            self.contrast_proj = torch.nn.Parameter(torch.eye(16) * 5.0)

    d_f1 = _F1FFNDummy()
    assert w3c.apply_f1_spectral_weight_guard_(d_f1, max_sigma=2.0) == 4
    assert float(torch.linalg.svdvals(d_f1.w_gate.detach().to(torch.float64))[0].item()) <= 2.005

    ecd_ou = w3c.F2ExactExponentialCayleyDuhamel(16)
    with torch.no_grad():
        ecd_ou.gamma_raw.fill_(-12.0)  # gamma clamped to 1e-4 (slow mode!)
        ecd_ou.input_proj.weight.copy_(torch.eye(16))
    z_ou, _ = ecd_ou.step(torch.zeros((4, 16)), torch.ones((4, 16)), dt=1.0)
    # Ito-OU gain `sqrt(-expm1(-2e-4)) ~= 0.01414` (vs old `tau_eff = 1.0` -> 5000x variance!)
    assert float(z_ou.abs().max().item()) < 0.03

    x_sym = torch.tensor([[-3.0], [3.0]], dtype=torch.float32)
    ple_sym = w3c.compute_ple_q_8bin_embeddings_v2(
        torch.zeros((2, 0)), x_channel_a_blom=x_sym, n_bins=8
    )
    n_lo = float(ple_sym[0].norm().item())
    n_hi = float(ple_sym[1].norm().item())
    assert abs(n_lo - n_hi) < 1e-5, f"Centered PLE-Q tail asymmetry: {n_lo} vs {n_hi}"

    # 6. `#824 §5.3`: `F3MaturedRLSLinear` exact `0-ULP` FM-8 partition isolation!
    cfg_iso = w3c.F3Wave3CConfig(enabled=True, hidden_dim=16, rls_dim=8)
    rls_1 = w3c.F3MaturedRLSLinear(cfg_iso)
    rls_2 = w3c.F3MaturedRLSLinear(cfg_iso)
    rls_2.load_state_dict(rls_1.state_dict())
    with torch.no_grad():
        rls_1.out_proj.weight.fill_(0.1)
        rls_1.innov_proj.weight.fill_(0.1)
        rls_2.out_proj.weight.fill_(0.1)
        rls_2.innov_proj.weight.fill_(0.1)
    gen_iso = torch.Generator(device="cpu").manual_seed(92)
    x_iso = torch.randn((8, 16), generator=gen_iso)
    e_iso = torch.randn((8,), generator=gen_iso) * 0.02
    fm8_iso = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
    e_iso_p = e_iso.clone()
    e_iso_p[4:] = 50.0
    x_iso_p = x_iso.clone()
    x_iso_p[4:] = 25.0
    rls_1.update_matured(x_iso, e_iso, fm8_partition_ids=fm8_iso)
    rls_2.update_matured(x_iso_p, e_iso_p, fm8_partition_ids=fm8_iso)
    o1, i1 = rls_1(x_iso, fm8_partition_ids=fm8_iso)
    o2, i2 = rls_2(x_iso, fm8_partition_ids=fm8_iso)
    assert torch.equal(o1[:4], o2[:4]) and torch.equal(i1[:4], i2[:4])
    assert not torch.equal(o1[4:], o2[4:])

    # 7. `#842 [ASTRA4-C01..C04]`: Post-`st_pc_out` descent guard, state-dependent F2 energy,
    #    exact rotating 2x2 SO(2) Duhamel composition, strict PLE-Q allowlist/missing mask,
    #    single WSD clock parity with `W:671-708`, and live F4/F5 consumer gradients!
    # C01a: `st_pc_out = -10*I` inverting descent MUST be rejected (`delta_out == 0`, `e_rep == e0`)
    adp_c1 = w3c.F2ThreeLevelLIBypassAndPhase(w3c.F2Wave3CConfig(enabled=True, hidden_dim=16))
    with torch.no_grad():
        adp_c1.st_pc_pred.weight.copy_(torch.eye(16))
        adp_c1.st_pc_out.weight.copy_(-10.0 * torch.eye(16))
    h_c1 = torch.ones((4, 16))
    x_c1 = torch.zeros((4, 16))
    e0_c1 = 0.5 * (x_c1 - adp_c1.st_pc_pred(h_c1)).to(torch.float64).pow(2).mean(dim=-1)
    dh_c1, er_c1 = adp_c1.compute_k2_student_t_pc(h_c1, x_c1)
    assert float(dh_c1.abs().max().item()) == 0.0
    assert float((er_c1.to(torch.float64) - e0_c1).abs().max().item()) < 1e-6

    # C01b: `_structural_energy` genuinely depends on candidate state (not constant `ood_energy`!)
    m_f2_e = p2.build_canonical_family_model(
        "F2", market="US", hidden_dim=32, seed=94, device=torch.device("cpu")
    )
    h_f2_e = w3c.attach_f2_wave3c_upgrades(
        m_f2_e, w3c.F2Wave3CConfig(enabled=True, hidden_dim=32, use_ecd_oscillator=False)
    )
    try:
        ood0 = torch.full((4,), 0.25)
        e_lo = m_f2_e._structural_energy(
            {"pred_return": torch.full((4, 4), 0.01), "alpha": torch.full((4, 4), 0.01)},
            ood_energy=ood0,
        )
        e_hi = m_f2_e._structural_energy(
            {"pred_return": torch.full((4, 4), 2.0), "alpha": torch.full((4, 4), 2.0)},
            ood_energy=ood0,
        )
        assert float((e_hi - e_lo).min().item()) > 0.5
    finally:
        h_f2_e.remove()

    # C02: Exact rotating `2x2` `SO(2)` Duhamel composition with nonzero constant `u` (`< 1e-5`)!
    ecd_rot = w3c.F2ExactExponentialCayleyDuhamel(16, max_radius=100.0)
    with torch.no_grad():
        ecd_rot.omega_raw.fill_(0.7)
        ecd_rot.gamma_raw.fill_(-0.5)
        ecd_rot.input_proj.weight.copy_(torch.eye(16))
    z_r0 = torch.randn((4, 16), generator=gen_iso) * 0.1
    u_r0 = torch.randn((4, 16), generator=gen_iso) * 0.2
    z_a1, _ = ecd_rot.step(z_r0, u_r0, dt=1.0)
    z_a2, _ = ecd_rot.step(z_a1, u_r0, dt=2.0)
    z_b1, _ = ecd_rot.step(z_r0, u_r0, dt=3.0)
    assert float((z_a2.detach() - z_b1.detach()).abs().max().item()) < 1e-5

    # C03: Unknown positive `pid=99` emits exact `0.0`, and missing `Ch-A` in `PLE-Q` emits `0.0`!
    xp_c3 = torch.randn((4, 3), generator=gen_iso)
    pid_c3 = torch.tensor([17, 17, 99, 99], dtype=torch.int64)
    ple_c3 = w3c.compute_ple_q_8bin_embeddings_v2(
        xp_c3, x_channel_a_blom=torch.ones((4, 2)), fm8_partition_ids=pid_c3, active_fm8_codes=(17,)
    )
    assert float(ple_c3[2:].abs().max().item()) == 0.0
    ple_obs = w3c.compute_ple_q_8bin_embeddings_v2(
        xp_c3,
        x_channel_a_blom=torch.zeros((4, 2)),
        ch_a_observed_mask=torch.zeros((4, 2), dtype=torch.bool),
    )
    assert float(ple_obs[:, 3 * 8 :].abs().max().item()) == 0.0

    # C04: Exact single WSD clock parity with `W:671-708` + live F4/F5 consumer gradients!
    from mars_titan.models.mmarrs.wave4_innovations_sota import compute_wsd_lr_multiplier

    for st_chk in (0, 755, 756, 999):
        m_u = w3c.compute_wsd_1_minus_sqrt_lr_mult(
            st_chk, 1000, warmup_steps=0, cooldown_frac=0.25, min_lr_ratio=0.05
        )
        m_w = compute_wsd_lr_multiplier(
            st_chk,
            1000,
            warmup_frac=0.0,
            cooldown_frac=0.25,
            decay_shape="1-sqrt",
            min_lr_ratio=0.05,
        )
        assert abs(m_u - m_w) < 1e-15

    # Live F4 bridge (`beta_logit`) & F5 TabM (`r1`, `w1`) consumer gradients strictly nonzero!
    m_f4_g = p2.build_canonical_family_model(
        "F4", market="US", hidden_dim=32, seed=95, device=torch.device("cpu")
    )
    h_f4_g = w3c.attach_f4_wave3c_upgrades(m_f4_g, w3c.F4Wave3CConfig(enabled=True, hidden_dim=32))
    try:
        out_f4_g = m_f4_g(_make_canonical_batch(6, seed=95))
        d_f4 = out_f4_g[0] if isinstance(out_f4_g, tuple) else out_f4_g
        hd_f4 = d_f4["final_hidden"] if "final_hidden" in d_f4 else d_f4["hidden"]
        hd_f4.pow(2).mean().backward()
        assert m_f4_g._w3c_f4_bridge.beta_logit.grad is not None
        assert float(m_f4_g._w3c_f4_bridge.beta_logit.grad.abs().item()) > 0.0
    finally:
        h_f4_g.remove()

    tabm_g = w3c.F5TabMK8EpistemicAndDCFilter(
        in_dim=16, config=w3c.F5Wave3CConfig(enabled=True, hidden_dim=16)
    )
    out_tm = tabm_g(torch.randn((6, 16), generator=gen_iso))
    out_tm["mu_a"].pow(2).mean().backward()
    assert tabm_g.r1.grad is not None and float(tabm_g.r1.grad.abs().max().item()) > 0.0
    assert tabm_g.w1.grad is not None and float(tabm_g.w1.grad.abs().max().item()) > 0.0


def test_t6c_m_p0_01_muon_3d_zero_init_exclusion_and_unconditional_fp32_knobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`T6C-M-P0-01`: Exclude 3D & zero-init tensors from Muon + lock FP32 knobs unconditionally."""
    import mars_titan.ops.blackwell_async_concurrency as bac

    assert w3c.StrictFP32Linear(8, 8, zero_init=True)._v15_zero_init is True
    assert w3c.StrictFP32Linear(8, 8, zero_init=False)._v15_zero_init is False

    class _TrunkHolder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate = torch.nn.Parameter(torch.randn((16, 16)))

    class _MixedWave3CNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = _TrunkHolder()
            self.tabm_k8 = w3c.F5TabMK8EpistemicAndDCFilter(
                in_dim=16, config=w3c.F5Wave3CConfig(enabled=True, hidden_dim=16)
            )
            self._w3c_f2_adapter = w3c.F2ThreeLevelLIBypassAndPhase(
                w3c.F2Wave3CConfig(enabled=True, hidden_dim=16)
            )
            self._w3c_f5_ple_v2 = w3c.F5PLEQNumericResidualV2(
                w3c.F5Wave3CConfig(enabled=True, hidden_dim=16, in_prices_dim=4, in_ch_a_dim=2)
            )
            self._w3c_f5_moe_res = w3c.F5ChunkedSparseMoEResidual(
                w3c.F5Wave3CConfig(
                    enabled=True,
                    hidden_dim=16,
                    use_chunked_sparse_moe=True,
                    moe_num_experts=8,
                    moe_d_ff=32,
                )
            )

    net = _MixedWave3CNet()
    calls = {"fp32_knobs": 0}
    orig_knobs = bac.enforce_strict_ieee_fp32_knobs

    def _spy_knobs(*args: Any, **kwargs: Any) -> dict[str, str | None]:
        calls["fp32_knobs"] += 1
        return orig_knobs(*args, **kwargs)

    monkeypatch.setattr(bac, "enforce_strict_ieee_fp32_knobs", _spy_knobs)

    # 1. Verify exact Muon vs AdamW routing on 3D MoE + zero-init residual projections.
    opt_sf = w3c.reset_sf_muon_post_ssl(
        None,
        net,
        config=w3c.Wave3COptimizerHygieneConfig(enabled=True, wsd_cooldown_frac=0.25),
        optimizer_kind="sf_muon_pe_k5",
        total_sft_steps=40,
    )
    assert calls["fp32_knobs"] == 1
    muon_ids = {id(p) for g in opt_sf.param_groups if g.get("use_muon") for p in g["params"]}
    adam_decay_ids = {
        id(p)
        for g in opt_sf.param_groups
        if (not g.get("use_muon")) and float(g["weight_decay"]) > 0.0
        for p in g["params"]
    }
    # Ordinary 2D non-zero-init matrices MUST remain on Muon!
    assert id(net.trunk.w_gate) in muon_ids
    assert id(net.tabm_k8.w1) in muon_ids
    assert id(net._w3c_f2_adapter.st_pc_pred.weight) in muon_ids
    assert id(net._w3c_f5_ple_v2.gate_proj.weight) in muon_ids
    # 3D MoE tensors & zero-init residual weights MUST stay OFF Muon (in AdamW decay)!
    for p_off in (
        net._w3c_f5_moe_res.w_down,
        net._w3c_f5_moe_res.w_gate,
        net._w3c_f5_moe_res.w_val,
        net._w3c_f2_adapter.st_pc_out.weight,
        net._w3c_f2_adapter.mkt_bypass.weight,
        net._w3c_f2_adapter.sec_bypass.weight,
        net._w3c_f2_adapter.so2_phase_proj.weight,
        net._w3c_f5_ple_v2.out_proj.weight,
        net.tabm_k8.res_linear.weight,
    ):
        assert id(p_off) not in muon_ids
        assert id(p_off) in adam_decay_ids

    # 2. Verify unconditional FP32 knob enforcement across cooldown=0, steps=0, and adamw!
    m_small = torch.nn.Linear(8, 8)
    for opt_kind, cd_frac, sft_steps in (
        ("sf_muon_pe_k5", 0.0, 40),
        ("sf_muon_pe_k5", 0.25, 0),
        ("adamw", 0.0, 0),
    ):
        before = calls["fp32_knobs"]
        w3c.reset_sf_muon_post_ssl(
            None,
            m_small,
            config=w3c.Wave3COptimizerHygieneConfig(enabled=True, wsd_cooldown_frac=cd_frac),
            optimizer_kind=opt_kind,
            total_sft_steps=sft_steps,
        )
        assert calls["fp32_knobs"] == before + 1, (
            f"T6C-M-P0-01: enforce_strict_ieee_fp32_knobs skipped for "
            f"({opt_kind}, cooldown={cd_frac}, steps={sft_steps})!"
        )


def test_t6c_m_p0_02_strict_fm8_allowlist_and_observed_mask_fail_closed() -> None:
    """`T6C-M-P0-02`: Reject illegal/duplicate FM-8 codes & misshaped/non-bool PLE-Q masks."""
    cfg_factories = (
        lambda c: w3c.F1Wave3CConfig(enabled=True, active_fm8_codes=c),
        lambda c: w3c.F2Wave3CConfig(enabled=True, active_fm8_codes=c),
        lambda c: w3c.F3Wave3CConfig(enabled=True, active_fm8_codes=c),
        lambda c: w3c.F4Wave3CConfig(enabled=True, active_fm8_codes=c),
        lambda c: w3c.F5Wave3CConfig(enabled=True, active_fm8_codes=c),
    )
    bad_codes_list: tuple[Any, ...] = (
        (),
        (0,),
        (17, 17),
        (17, 99),
        (True,),
        (17.0,),
        None,
    )
    xp = torch.randn((4, 2), dtype=torch.float32)
    xca = torch.randn((4, 2), dtype=torch.float32)
    pid = torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    for bad_codes in bad_codes_list:
        for make_cfg in cfg_factories:
            with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
                make_cfg(bad_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            w3c.compute_ple_q_8bin_embeddings_v2(
                xp, fm8_partition_ids=pid, active_fm8_codes=bad_codes
            )
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            w3c._fm8_masked_mean_fp64(xp, fm8_partition_ids=pid, active_fm8_codes=bad_codes)

    # Misshaped & non-bool observed masks MUST fail closed (never silently ignored!).
    with pytest.raises(ValueError, match="INVALID_OBSERVED_MASK_SHAPE"):
        w3c.compute_ple_q_8bin_embeddings_v2(
            xp, feature_observed_mask=torch.zeros((4, 1), dtype=torch.bool)
        )
    with pytest.raises(TypeError, match="INVALID_OBSERVED_MASK_DTYPE"):
        w3c.compute_ple_q_8bin_embeddings_v2(
            xp, feature_observed_mask=torch.zeros((4, 2), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="INVALID_OBSERVED_MASK_SHAPE"):
        w3c.compute_ple_q_8bin_embeddings_v2(
            xp,
            x_channel_a_blom=xca,
            ch_a_observed_mask=torch.zeros((4, 1), dtype=torch.bool),
        )
    with pytest.raises(TypeError, match="INVALID_OBSERVED_MASK_DTYPE"):
        w3c.compute_ple_q_8bin_embeddings_v2(
            xp,
            x_channel_a_blom=xca,
            ch_a_observed_mask=torch.ones((4, 2), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="INVALID_OBSERVED_MASK"):
        w3c.compute_ple_q_8bin_embeddings_v2(
            xp,
            x_channel_a_blom=None,
            ch_a_observed_mask=torch.ones((4, 2), dtype=torch.bool),
        )


@settings(
    derandomize=True,
    database=None,
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    codes=st.lists(
        st.integers(min_value=-5, max_value=120),
        min_size=0,
        max_size=5,
    )
)
def test_t6c_m_p0_02_hypothesis_fm8_allowlist_property(codes: list[int]) -> None:
    """Deterministic Hypothesis property test for `validate_active_fm8_codes` + PLE-Q / configs."""
    t_codes = tuple(codes)
    is_valid = (
        len(t_codes) > 0
        and len(set(t_codes)) == len(t_codes)
        and all(c in w3c.FM8_LEGAL_CODES for c in t_codes)
    )
    xp = torch.ones((2, 2), dtype=torch.float32)
    if is_valid:
        assert w3c.validate_active_fm8_codes(t_codes) == t_codes
        cfg_f3 = w3c.F3Wave3CConfig(enabled=True, hidden_dim=8, rls_dim=4, active_fm8_codes=t_codes)
        assert cfg_f3.active_fm8_codes == t_codes
        out_p = w3c.compute_ple_q_8bin_embeddings_v2(
            xp, fm8_partition_ids=torch.tensor([t_codes[0], t_codes[0]]), active_fm8_codes=t_codes
        )
        assert out_p.shape == (2, 16)
    else:
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            w3c.validate_active_fm8_codes(t_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            w3c.F5Wave3CConfig(enabled=True, active_fm8_codes=t_codes)
        with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
            w3c.compute_ple_q_8bin_embeddings_v2(xp, active_fm8_codes=t_codes)


def _build_pure_ecd_f2_harness(
    *, hidden_dim: int = 2, ecd_table_cap: int = 65536
) -> tuple[torch.nn.Module, w3c.Wave3CUpgradeHandle]:
    """Minimal F2 harness isolating pure ECD residual (`h_out = h_in + ecd_res`)."""

    class _PureECDF2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros((1,)))

        def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
            return {"final_hidden": batch["u"].clone()}

    m = _PureECDF2()
    cfg = w3c.F2Wave3CConfig(
        enabled=True,
        hidden_dim=hidden_dim,
        use_ecd_oscillator=True,
        ecd_table_cap=ecd_table_cap,
    )
    handle = w3c.attach_f2_wave3c_upgrades(m, cfg)
    adp = handle.module
    assert isinstance(adp, w3c.F2ThreeLevelLIBypassAndPhase)
    assert adp.ecd is not None
    with torch.no_grad():
        adp.mkt_bypass.weight.zero_()
        adp.sec_bypass.weight.zero_()
        adp.so2_phase_proj.weight.zero_()
        adp.st_pc_out.weight.zero_()
        adp.ecd.input_proj.weight.copy_(torch.eye(hidden_dim, dtype=torch.float32))
        adp.ecd.out_proj.weight.copy_(torch.eye(hidden_dim, dtype=torch.float32))
    return m, handle


def test_t6c_m_p0_03_f2_ecd_fm8_partition_isolation_collision_and_reset() -> None:
    """`T6C-M-P0-03`: Exact `0-ULP` FM-8 ECD partition isolation, collision guard & tag reset."""
    # 0. When ECD is OFF, zero bytes allocated (`_ecd_table`, `_ecd_part_tag`, `_ecd_uid_tag` None).
    adp_off = w3c.F2ThreeLevelLIBypassAndPhase(
        w3c.F2Wave3CConfig(enabled=True, hidden_dim=8, use_ecd_oscillator=False)
    )
    assert adp_off._ecd_table is None
    assert adp_off._ecd_part_tag is None
    assert adp_off._ecd_uid_tag is None

    # 1. Exact Astra repro (both default `cap=65536` and forced single-slot collision `cap=2`!):
    #    Write `(code=35, UID=1, u=1)` -> query `(code=17, UID=1, u=0)` => exact `[0.0, 0.0]`!
    for cap_e in (65536, 2):
        m, h = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=cap_e)
        try:
            out_cn = m(
                {
                    "u": torch.ones((1, 2), dtype=torch.float32),
                    "asset_ids": torch.tensor([1], dtype=torch.int64),
                    "fm8_partition_id": torch.tensor([35], dtype=torch.int64),
                }
            )["final_hidden"]
            assert float(out_cn.abs().max().item()) > 1.0
            out_us = m(
                {
                    "u": torch.zeros((1, 2), dtype=torch.float32),
                    "asset_ids": torch.tensor([1], dtype=torch.int64),
                    "fm8_partition_id": torch.tensor([17], dtype=torch.int64),
                }
            )["final_hidden"]
            assert torch.equal(out_us, torch.zeros((1, 2), dtype=torch.float32)), (
                f"T6C-M-P0-03: CN->US ECD leak at cap={cap_e}: got {out_us.tolist()}"
            )
            # Reset clears BOTH table values and partition/uid tags back to `-1`!
            m.reset_memory()
            adp = h.module
            assert isinstance(adp, w3c.F2ThreeLevelLIBypassAndPhase)
            assert adp._ecd_table is not None and float(adp._ecd_table.abs().sum().item()) == 0.0
            assert adp._ecd_part_tag is not None and bool((adp._ecd_part_tag == -1).all())
            assert adp._ecd_uid_tag is not None and bool((adp._ecd_uid_tag == -1).all())
        finally:
            h.remove()

    # 2. Simultaneously active `(code=17, UID=1)` and `(code=35, UID=1)` in the SAME session:
    #    massive CN shock (`+1000`) MUST NOT perturb US by even 1 ULP across 2 sessions!
    m_solo, h_solo = _build_pure_ecd_f2_harness(hidden_dim=4, ecd_table_cap=65536)
    m_mix, h_mix = _build_pure_ecd_f2_harness(hidden_dim=4, ecd_table_cap=65536)
    try:
        u1_us = torch.tensor([[0.5, -0.3, 0.2, 0.7]], dtype=torch.float32)
        u2_us = torch.tensor([[-0.2, 0.4, -0.1, 0.3]], dtype=torch.float32)
        m_solo(
            {
                "u": u1_us,
                "asset_ids": torch.tensor([1], dtype=torch.int64),
                "fm8_partition_id": torch.tensor([17], dtype=torch.int64),
            }
        )
        y2_solo = m_solo(
            {
                "u": u2_us,
                "asset_ids": torch.tensor([1], dtype=torch.int64),
                "fm8_partition_id": torch.tensor([17], dtype=torch.int64),
            }
        )["final_hidden"]

        u1_mix = torch.cat([u1_us, torch.full((1, 4), 1000.0, dtype=torch.float32)], dim=0)
        u2_mix = torch.cat([u2_us, torch.full((1, 4), -500.0, dtype=torch.float32)], dim=0)
        aids_mix = torch.tensor([1, 1], dtype=torch.int64)
        fm8_mix = torch.tensor([17, 35], dtype=torch.int64)
        m_mix({"u": u1_mix, "asset_ids": aids_mix, "fm8_partition_id": fm8_mix})
        y2_mix = m_mix({"u": u2_mix, "asset_ids": aids_mix, "fm8_partition_id": fm8_mix})[
            "final_hidden"
        ]
        assert torch.equal(y2_mix[:1], y2_solo), (
            "T6C-M-P0-03: Simultaneous (code=35, UID=1) perturbed (code=17, UID=1)!"
        )
    finally:
        h_solo.remove()
        h_mix.remove()

    # 3. Same-session slot collision MUST raise fail-closed, while padded `asset_ids <= 0` pass
    #    cleanly and keep slot `0` permanently zero / `-1`.
    m_col, h_col = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=2)
    try:
        with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
            m_col(
                {
                    "u": torch.ones((2, 2), dtype=torch.float32),
                    "asset_ids": torch.tensor([1, 2], dtype=torch.int64),
                    "fm8_partition_id": torch.tensor([17, 17], dtype=torch.int64),
                }
            )
        # Multiple padded rows (`0, -1`) + 1 valid row (`1`) MUST NOT collide & keep slot 0 clean!
        out_pad = m_col(
            {
                "u": torch.ones((3, 2), dtype=torch.float32),
                "asset_ids": torch.tensor([0, -1, 1], dtype=torch.int64),
                "fm8_partition_id": torch.tensor([17, 17, 17], dtype=torch.int64),
            }
        )["final_hidden"]
        assert torch.equal(out_pad[:2], torch.ones((2, 2), dtype=torch.float32))
        adp_c = h_col.module
        assert isinstance(adp_c, w3c.F2ThreeLevelLIBypassAndPhase)
        assert adp_c._ecd_table is not None and float(adp_c._ecd_table[0].abs().sum().item()) == 0.0
        assert adp_c._ecd_part_tag is not None and int(adp_c._ecd_part_tag[0]) == -1
        assert adp_c._ecd_uid_tag is not None and int(adp_c._ecd_uid_tag[0]) == -1
    finally:
        h_col.remove()


@settings(
    derandomize=True,
    database=None,
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    p_write=st.sampled_from(w3c.FM8_LEGAL_CODES),
    p_read=st.sampled_from(w3c.FM8_LEGAL_CODES),
    uid=st.integers(min_value=1, max_value=100_000),
    cap_e=st.sampled_from((2, 16, 65536)),
)
def test_t6c_m_p0_03_hypothesis_ecd_partition_isolation_property(
    p_write: int,
    p_read: int,
    uid: int,
    cap_e: int,
) -> None:
    """Deterministic Hypothesis test: `p_write != p_read` => exact `0-ULP` zero state bleed."""
    m, h = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=cap_e)
    try:
        m(
            {
                "u": torch.ones((1, 2), dtype=torch.float32),
                "asset_ids": torch.tensor([uid], dtype=torch.int64),
                "fm8_partition_id": torch.tensor([p_write], dtype=torch.int64),
            }
        )
        out_r = m(
            {
                "u": torch.zeros((1, 2), dtype=torch.float32),
                "asset_ids": torch.tensor([uid], dtype=torch.int64),
                "fm8_partition_id": torch.tensor([p_read], dtype=torch.int64),
            }
        )["final_hidden"]
        if p_write != p_read:
            assert torch.equal(out_r, torch.zeros((1, 2), dtype=torch.float32))
        else:
            assert float(out_r.abs().max().item()) > 0.0
    finally:
        h.remove()


def test_t6d_m_p0_01_f2_ecd_disjoint_partition_slots_no_eviction_and_pre_capture() -> None:
    """`T6D-M-P0-01`: Disjoint per-partition slots kill `(23,1)` vs `(17,5959)` foreign eviction."""
    # 1. Exact Astra Turn-06D reproducer at default `ecd_table_cap=65536`:
    #    `(23,1) -> (17,5958) -> (23,1)` vs `(23,1) -> (17,5959) -> (23,1)` MUST be 0-ULP equal
    #    and non-zero (previously `(17,5959)` collided on slot 4 and wiped `(23,1)` to `[0, 0]`!).
    outs_by_foreign_uid: dict[int, torch.Tensor] = {}
    for foreign_uid in (5958, 5959):
        m, h = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=65536)
        try:
            m(
                {
                    "u": torch.ones((1, 2), dtype=torch.float32),
                    "asset_ids": torch.tensor([1], dtype=torch.int64),
                    "fm8_partition_id": torch.tensor([23], dtype=torch.int64),
                }
            )
            m(
                {
                    "u": torch.full((1, 2), 99.0, dtype=torch.float32),
                    "asset_ids": torch.tensor([foreign_uid], dtype=torch.int64),
                    "fm8_partition_id": torch.tensor([17], dtype=torch.int64),
                }
            )
            out_orig = (
                m(
                    {
                        "u": torch.zeros((1, 2), dtype=torch.float32),
                        "asset_ids": torch.tensor([1], dtype=torch.int64),
                        "fm8_partition_id": torch.tensor([23], dtype=torch.int64),
                    }
                )["final_hidden"]
                .detach()
                .clone()
            )
            outs_by_foreign_uid[foreign_uid] = out_orig
        finally:
            h.remove()
    assert float(outs_by_foreign_uid[5958].abs().max().item()) > 0.4
    assert torch.equal(outs_by_foreign_uid[5959], outs_by_foreign_uid[5958]), (
        f"T6D-M-P0-01 foreign eviction detected: 5958={outs_by_foreign_uid[5958].tolist()} "
        f"vs 5959={outs_by_foreign_uid[5959].tolist()}"
    )

    # 2. Full `9 x 15,300 = 137,700` strictly distinct slots across all 9 canonical FM-8 codes!
    for cap_cfg in (15301, 65536):
        adp = w3c.F2ThreeLevelLIBypassAndPhase(
            w3c.F2Wave3CConfig(
                enabled=True,
                hidden_dim=4,
                use_ecd_oscillator=True,
                ecd_table_cap=cap_cfg,
            )
        )
        expected_span = cap_cfg - 1
        assert adp._ecd_slots_per_part == expected_span
        assert adp.ecd_table_cap == 1 + len(w3c.FM8_LEGAL_CODES) * expected_span
        # Expanded VRAM footprint accounting matches exact allocated buffers!
        expected_bytes = adp.ecd_table_cap * (4 * 4 + 2 * 8)
        assert adp.ecd_table_bytes() == expected_bytes

        uids_one = torch.arange(1, 15_301, dtype=torch.int64)
        all_uids = uids_one.repeat(len(w3c.FM8_LEGAL_CODES))
        all_parts = torch.tensor(w3c.FM8_LEGAL_CODES, dtype=torch.int64).repeat_interleave(15_300)
        _, _, valid_aid, slots = adp.resolve_ecd_slots(
            all_uids, all_parts, n_a=int(all_uids.numel()), device=torch.device("cpu")
        )
        assert bool(valid_aid.all())
        assert int(slots.min().item()) == 1
        assert int(slots.max().item()) < adp.ecd_table_cap
        assert int(torch.unique(slots).numel()) == 9 * 15_300

    # 3. OFF mode reports exact `0` ECD bytes; pre-capture validator checks capacity & clashes!
    adp_off = w3c.F2ThreeLevelLIBypassAndPhase(
        w3c.F2Wave3CConfig(enabled=True, hidden_dim=8, use_ecd_oscillator=False)
    )
    assert adp_off.ecd_table_bytes() == 0

    adp_small = w3c.F2ThreeLevelLIBypassAndPhase(
        w3c.F2Wave3CConfig(enabled=True, hidden_dim=4, use_ecd_oscillator=True, ecd_table_cap=16)
    )
    # Cross-partition same-UID (`(23,1)` + `(17,1)`) passes cleanly even at small `cap=16`!
    adp_small.validate_ecd_batch_pre_capture(
        torch.tensor([1, 1, 15], dtype=torch.int64),
        torch.tensor([23, 17, 17], dtype=torch.int64),
    )
    # Exceeding per-partition capacity (`uid=16 > span=15`) fails closed before capture!
    with pytest.raises(ValueError, match="ECD_UID_EXCEEDS_PARTITION_CAPACITY"):
        adp_small.validate_ecd_batch_pre_capture(
            torch.tensor([1, 16], dtype=torch.int64),
            torch.tensor([17, 17], dtype=torch.int64),
        )
    # Same-partition wraparound collision fails closed even with `strict_uid_capacity=False`!
    with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
        adp_small.validate_ecd_batch_pre_capture(
            torch.tensor([1, 16], dtype=torch.int64),
            torch.tensor([17, 17], dtype=torch.int64),
            strict_uid_capacity=False,
        )
    # Duplicate `(17, 5)` in same session fails closed!
    with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
        adp_small.validate_ecd_batch_pre_capture(
            torch.tensor([5, 5], dtype=torch.int64),
            torch.tensor([17, 17], dtype=torch.int64),
        )


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    p_orig=st.sampled_from(w3c.FM8_LEGAL_CODES),
    p_foreign=st.sampled_from(w3c.FM8_LEGAL_CODES),
    uid_orig=st.integers(min_value=1, max_value=100_000),
    uid_foreign=st.integers(min_value=1, max_value=100_000),
    cap_e=st.sampled_from((2, 16, 15301)),
)
def test_t6d_m_p0_01_hypothesis_ecd_zero_foreign_eviction_property(
    p_orig: int,
    p_foreign: int,
    uid_orig: int,
    uid_foreign: int,
    cap_e: int,
) -> None:
    """Deterministic Hypothesis property: foreign partition writes NEVER evict original state."""
    if p_orig == p_foreign:
        return
    m_clean, h_clean = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=cap_e)
    m_inter, h_inter = _build_pure_ecd_f2_harness(hidden_dim=2, ecd_table_cap=cap_e)
    try:
        b_write = {
            "u": torch.ones((1, 2), dtype=torch.float32),
            "asset_ids": torch.tensor([uid_orig], dtype=torch.int64),
            "fm8_partition_id": torch.tensor([p_orig], dtype=torch.int64),
        }
        b_foreign = {
            "u": torch.full((1, 2), 999.0, dtype=torch.float32),
            "asset_ids": torch.tensor([uid_foreign], dtype=torch.int64),
            "fm8_partition_id": torch.tensor([p_foreign], dtype=torch.int64),
        }
        b_read = {
            "u": torch.zeros((1, 2), dtype=torch.float32),
            "asset_ids": torch.tensor([uid_orig], dtype=torch.int64),
            "fm8_partition_id": torch.tensor([p_orig], dtype=torch.int64),
        }
        m_clean(b_write)
        y_clean = m_clean(b_read)["final_hidden"].detach().clone()

        m_inter(b_write)
        m_inter(b_foreign)
        y_inter = m_inter(b_read)["final_hidden"].detach().clone()

        assert float(y_clean.abs().max().item()) > 0.0
        assert torch.equal(y_inter, y_clean)
    finally:
        h_clean.remove()
        h_inter.remove()


def test_t6e_m_p0_01_ecd_cap_ge_2_and_malformed_partition_vector_rejection() -> None:
    """`T6E-M-P0-01`: Require `ecd_table_cap >= 2` when ECD enabled + reject bad FM-8 shapes."""
    # 1. `ecd_table_cap < 2` fails closed whenever `use_ecd_oscillator=True`!
    for en_flag in (True, False):
        with pytest.raises(ValueError, match="ecd_table_cap must be >= 2"):
            w3c.F2Wave3CConfig(
                enabled=en_flag,
                hidden_dim=4,
                use_ecd_oscillator=True,
                ecd_table_cap=1,
            )
    cfg_ok = w3c.F2Wave3CConfig(
        enabled=True, hidden_dim=4, use_ecd_oscillator=True, ecd_table_cap=2
    )
    assert cfg_ok.ecd_table_cap == 2

    # 2. `_extract_fm8_ids` fails closed on malformed lengths/shapes/types instead of `None`!
    for bad_batch in (
        {"fm8_partition_ids": torch.tensor([17, 22], dtype=torch.int64)},
        {"fm8_partition_id": torch.tensor([17, 22, 17, 22, 35], dtype=torch.int64)},
        {"fm8_partition_ids": torch.tensor([[17], [22], [17], [22]], dtype=torch.int64)},
        {"fm8_partition_id": [17, 17, 17, 17]},
    ):
        with pytest.raises(ValueError, match="INVALID_FM8_PARTITION_IDS"):
            w3c._extract_fm8_ids(bad_batch, n_rows=4)
    assert w3c._extract_fm8_ids({}, n_rows=4) is None
    assert w3c._extract_fm8_ids({"fm8_partition_ids": None}, n_rows=4) is None

    # 3. `validate_ecd_batch_pre_capture` & `resolve_ecd_slots` reject malformed shapes/lengths!
    adp = w3c.F2ThreeLevelLIBypassAndPhase(
        w3c.F2Wave3CConfig(enabled=True, hidden_dim=4, use_ecd_oscillator=True, ecd_table_cap=16)
    )
    aids_4 = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    for bad_part in (
        torch.tensor([17, 17], dtype=torch.int64),
        torch.tensor([17, 17, 17, 17, 17], dtype=torch.int64),
        torch.tensor([[17], [17], [17], [17]], dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="INVALID_FM8_PARTITION_IDS"):
            adp.validate_ecd_batch_pre_capture(aids_4, bad_part)
        with pytest.raises(ValueError, match="INVALID_FM8_PARTITION_IDS"):
            adp.resolve_ecd_slots(aids_4, bad_part, n_a=4, device=torch.device("cpu"))
    # Empty `asset_ids` with non-empty `fm8_partition_ids` also fails closed!
    with pytest.raises(ValueError, match="INVALID_FM8_PARTITION_IDS"):
        adp.validate_ecd_batch_pre_capture(
            torch.empty((0,), dtype=torch.int64),
            torch.tensor([17], dtype=torch.int64),
        )
    # 2D `asset_ids` rejected!
    with pytest.raises(ValueError, match="INVALID_ASSET_IDS"):
        adp.validate_ecd_batch_pre_capture(torch.tensor([[1, 2], [3, 4]], dtype=torch.int64))

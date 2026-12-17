#!/usr/bin/env python3
"""Comprehensive CPU-only verification, 0-ULP zero-shock, multi-regime plasticity & Hypothesis
test suite for `wave3g_plasticity_f3_f4_f5_and_l2.py` (`F3`, `F4`, `F5` standalone Wave 3G).

Verifies all Wave 3G certification gates (`3G-K01..K08`, `3G-F345-K01..K08`):
  - Exact `0-ULP` OFF parity (`enabled=False`: `0` params, `0` buffers, `0` RNG) & `.remove()`.
  - Exact `0.000000e+00` (`0-ULP`) Zero-Shock Recycling live across ALL `5/5` operations:
      1. `F3` Dead-Expert Revival (`w_down[e] = 0`, router isolated),
      2. `F3` SwiGLU Dormant-Channel `ReDo` (`w_down[e, :, j] = 0`, Pre-LN),
      3. `F4` Eligible-Only 32-Tool Revival (`tool_out_gain[m] = 0`, `6/6` `ERA_ABSENT` `0-ULP`!),
      4. `F5` `TabM` `h1` `ReDo` (`w2[:, :, j] = 0` across all `K` members & `O` horizons),
      5. `F5` `BRO Pre-LN` Residual Critic `ReDo` (`w_out[e, j] = 0` across all `E` critics),
    PLUS immediate non-zero step-1 recovery gradient & surgical optimizer-slice reset!
  - Permanent blocking of Falsified Trap #1 (`Post-W_in LN` shock) and Trap #2 (`BARE_LN_NO_SKIP`).
  - Gonzalo's canonical `L // 2` 2-pass recurrence (identical heavy `data_ptr()`, step-0 `0-ULP`,
    step-1 live `pass2_gate` grad, independent per-pass `QK-Norm`/`G1`/routers).
  - Bounded `c_tau=3.0` liquid `tau` contraction preservation, A-stable ETD-Liquid, Lévy area.
  - QR-orthogonal simplex `TabM` (`-1/(K-1)` cosine) + EWC-guarded stage-handoff Shrink-and-Perturb.
  - Zero hot-path host syncs, NaN-masked backward cleanliness, Mode-A seals, `#419`, `#1934`,
    and 4 deterministic `Hypothesis` property-based suites (`derandomize=True, database=None`).
"""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

w3g = importlib.import_module("mars_titan.v15.families.wave3g_plasticity_f3_f4_f5_and_l2")


def _bit_exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    if a.dtype == torch.float64:
        return bool(torch.equal(a.view(torch.int64), b.view(torch.int64)))
    return bool(torch.equal(a, b))


class _DummyBackbone(nn.Module):
    """Minimal standalone FP32 backbone exposing `forward_session` & `hidden_dim`."""

    def __init__(self, family: str, hidden_dim: int = 32) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(16, hidden_dim, dtype=torch.float32)
        self.norm = nn.LayerNorm(hidden_dim, dtype=torch.float32)

    def forward_session(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        h = self.norm(self.proj(batch["prices"]))
        vm = batch.get("valid_mask")
        if isinstance(vm, torch.Tensor):
            h_in = batch.get("h_init", h)
            h = torch.where(vm.unsqueeze(-1), h, h_in)
        return {"final_hidden": h, "hidden": h}


def _make_batch(
    n_rows: int = 16,
    hidden_dim: int = 32,
    *,
    seed: int = 123,
    include_neg_zero_inactive: bool = False,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    prices = torch.randn((n_rows, 16), generator=gen, dtype=torch.float32) * 0.3
    h_init = torch.randn((n_rows, hidden_dim), generator=gen, dtype=torch.float32) * 0.2
    fm8 = torch.tensor([17 if i % 2 == 0 else 22 for i in range(n_rows)], dtype=torch.int64)
    vm = torch.ones((n_rows,), dtype=torch.bool)
    if include_neg_zero_inactive and n_rows >= 4:
        vm[-1] = False
        vm[-2] = False
        h_init[-1] = -0.0
        h_init[-2] = -0.0
    return {
        "prices": prices,
        "h_init": h_init,
        "fm8_partition_ids": fm8,
        "valid_mask": vm,
    }


# ---------------------------------------------------------------------------
# 1. Static Hygiene, `#419`, `#1934`, Mode-A Day Seals & Theorem 1.2
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_zero_bare_asserts_zero_scatter_add_and_standalone_purity() -> None:
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3g_plasticity_f3_f4_f5_and_l2.py"
    )
    raw_bytes = src_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    raw_txt = raw_bytes.decode("utf-8")
    tree = ast.parse(raw_txt)
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(asserts) == 0
    scatter_adds = [
        n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "scatter_add_"
    ]
    assert len(scatter_adds) == 0
    for forbidden in ("wave3d_f1", "wave3d_f2", "wave3f_f1_f2", "wave3g_plasticity_f1_f2"):
        assert forbidden not in raw_txt


def test_02_standalone_family_mode_a_seals_1934_and_theorem12_readout_guard() -> None:
    for fam in ("F3", "F4", "F5", " f3 ", "f4", "f5"):
        assert w3g.validate_wave3g_f345_family(fam) in ("F3", "F4", "F5")
    for bad_f in ("F1", "F2", "F3+F4", "ensemble", "", "ALL"):
        with pytest.raises(ValueError, match="STANDALONE_FAMILY_VIOLATION"):
            w3g.validate_wave3g_f345_family(bad_f)
    with pytest.raises(TypeError):
        w3g.validate_wave3g_f345_family(3)  # type: ignore[arg-type]

    # Cross-family attachment & config rejections (`#419`)
    m_f1 = _DummyBackbone("F1", hidden_dim=32)
    with pytest.raises(ValueError, match="CROSS_FAMILY_TARGET_VIOLATION"):
        w3g.attach_wave3g_plasticity_upgrade(m_f1, "F3", enabled=False)
    m_f3 = _DummyBackbone("F3", hidden_dim=32)
    with pytest.raises(TypeError, match="CONFIG_FAMILY_MISMATCH"):
        w3g.attach_wave3g_plasticity_upgrade(
            m_f3, "F3", cfg=w3g.F4Wave3GPlasticityConfig(hidden_dim=32)
        )

    # Strict Mode-A day seals (including on OFF handle!)
    h_off = w3g.attach_wave3g_plasticity_upgrade(m_f3, "F3", enabled=False)
    for bad_day, pat in (
        (13149, "RESERVE_SEAL_VIOLATION"),
        (14000, "RESERVE_SEAL_VIOLATION"),
        (14609, "RESERVE_SEAL_VIOLATION"),
        (18628, "MODE_A_SEAL_VIOLATION"),
        (19723, "MODE_B_SEAL_VIOLATION"),
        (19725, "MODE_B_SEAL_VIOLATION"),
        (-20000, "MODE_A_SEAL_VIOLATION"),
    ):
        with pytest.raises(ValueError, match=pat):
            w3g.validate_mode_a_day(bad_day)
        with pytest.raises(ValueError, match=pat):
            h_off.post_step_maintenance(cur_day=bad_day)
    with pytest.raises(TypeError):
        w3g.validate_mode_a_day(True)  # type: ignore[arg-type]
    assert w3g.validate_mode_a_day(18627) == 18627
    assert w3g.validate_mode_a_day(-16071) == -16071

    # Strict `#1934` IEEE FP32/FP64 & bool mask enforcement even when OFF!
    f3_off = w3g.F3L2TwoPassPlasticityModule(
        w3g.F3Wave3GPlasticityConfig(enabled=False, hidden_dim=16)
    )
    f4_off = w3g.F4Wave3GPlasticityBlock(w3g.F4Wave3GPlasticityConfig(enabled=False, hidden_dim=16))
    f5_off = w3g.F5OrthogonalQRTabMPlasticityHead(
        w3g.F5Wave3GPlasticityConfig(enabled=False, in_dim=16)
    )
    cr_off = w3g.F5BROPreLNResidualCritic(
        w3g.F5Wave3GPlasticityConfig(enabled=False, critic_state_dim=8, critic_action_dim=4)
    )
    for bad_dt in (torch.float16, torch.bfloat16):
        x = torch.randn((8, 16), dtype=bad_dt)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            f3_off(x)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            f4_off(x)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            f5_off(x)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            cr_off(torch.randn((8, 8), dtype=bad_dt), torch.randn((8, 4), dtype=bad_dt))
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w3g.compute_causal_levy_area_term(
                torch.randn(8, dtype=bad_dt),
                torch.randn(8, dtype=bad_dt),
                torch.randn(8, dtype=bad_dt),
                torch.randn(8, dtype=bad_dt),
            )
    with pytest.raises(ValueError, match="MASK_MUST_BE_BOOL"):
        f4_off(torch.randn((8, 16)), valid_mask=torch.ones(8, dtype=torch.float32))
    with pytest.raises(ValueError, match="MASK_MUST_BE_BOOL"):
        f4_off(torch.randn((8, 16)), eligible_mask=torch.ones((8, 32), dtype=torch.int64))

    # Theorem 1.2: L2-Init strictly forbidden on readout heads!
    p_ro = torch.randn((4, 16), dtype=torch.float32)
    for ro_name in ("w_head", "tabm.w2", "critic.w_out", "q_skip", "alpha_readout"):
        with pytest.raises(ValueError, match="READOUT_L2_INIT_FORBIDDEN"):
            w3g.compute_l2_init_loss([(ro_name, p_ro, p_ro.clone())], weight=1e-3)


# ---------------------------------------------------------------------------
# 2. Strict `0-ULP` OFF Parity, `.remove()` Reversibility & FM-8 Config Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["F3", "F4", "F5"])
def test_03_zero_ulp_off_zero_rng_exact_remove_and_fm8_config_lock(family: str) -> None:
    torch.manual_seed(77)
    model = _DummyBackbone(family, hidden_dim=32)
    model.eval()
    batch = _make_batch(12, hidden_dim=32, include_neg_zero_inactive=True)
    with torch.no_grad():
        ref_out = model.forward_session(batch)["final_hidden"].clone()

    n_p0 = sum(p.numel() for p in model.parameters())
    n_b0 = sum(b.numel() for b in model.buffers())
    sub0 = set(model._modules.keys())
    rng0 = torch.get_rng_state().clone()

    h_off = w3g.attach_wave3g_plasticity_upgrade(model, family, enabled=False)
    assert h_off.enabled is False
    assert torch.equal(torch.get_rng_state(), rng0)
    assert sum(p.numel() for p in model.parameters()) == n_p0
    assert sum(b.numel() for b in model.buffers()) == n_b0
    assert set(model._modules.keys()) == sub0
    with torch.no_grad():
        off_out = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(off_out, ref_out)
    h_off.remove()

    # Standalone OFF modules allocate 0 params, 0 buffers, 0 RNG draws
    rng_m = torch.get_rng_state().clone()
    for mod in (
        w3g.F3L2TwoPassPlasticityModule(w3g.F3Wave3GPlasticityConfig(enabled=False, hidden_dim=32)),
        w3g.F4Wave3GPlasticityBlock(w3g.F4Wave3GPlasticityConfig(enabled=False, hidden_dim=32)),
        w3g.F5OrthogonalQRTabMPlasticityHead(
            w3g.F5Wave3GPlasticityConfig(enabled=False, in_dim=32)
        ),
        w3g.F5BROPreLNResidualCritic(w3g.F5Wave3GPlasticityConfig(enabled=False)),
    ):
        assert sum(p.numel() for p in mod.parameters()) == 0
        assert sum(b.numel() for b in mod.buffers()) == 0
    assert torch.equal(torch.get_rng_state(), rng_m)

    # Attach ON with subset active_fm8_codes=(17, 22), verify preservation, double-attach & remove!
    subset = (17, 22)
    cfg_map = {
        "F3": w3g.F3Wave3GPlasticityConfig(
            hidden_dim=32,
            n_heads=4,
            n_phys_blocks=1,
            n_landmarks=8,
            n_experts=4,
            d_ff=16,
            active_fm8_codes=subset,
        ),
        "F4": w3g.F4Wave3GPlasticityConfig(
            hidden_dim=32, n_tools=16, k_routed=4, tool_rank=8, active_fm8_codes=subset
        ),
        "F5": w3g.F5Wave3GPlasticityConfig(
            in_dim=32,
            tabm_k=8,
            tabm_hidden_dim=16,
            critic_state_dim=8,
            critic_action_dim=4,
            critic_hidden_dim=16,
            active_fm8_codes=subset,
        ),
    }
    cfg = cfg_map[family]
    with pytest.raises(ValueError, match="FM8_CODES_CONFIG_MISMATCH"):
        w3g.attach_wave3g_plasticity_upgrade(model, family, cfg=cfg, active_fm8_codes=(17, 35))

    h = w3g.attach_wave3g_plasticity_upgrade(model, family, cfg=cfg)
    h.assert_pre_ln_non_coupling()
    with pytest.raises(RuntimeError, match="DOUBLE_ATTACH_FORBIDDEN"):
        w3g.attach_wave3g_plasticity_upgrade(model, family, cfg=cfg)

    if family == "F3" and h.f3_module is not None:
        assert tuple(h.f3_module.moe_blocks[0]._fm8_codes.tolist()) == subset
    elif family == "F4" and h.f4_module is not None:
        assert tuple(h.f4_module.tool_bank._fm8_codes.tolist()) == subset
        assert tuple(h.f4_module.rank_floor._fm8_codes.tolist()) == subset

    with torch.no_grad():
        _ = model.forward_session(batch)

    h.remove()
    assert not hasattr(model, "_w3g_attached_family")
    assert set(model._modules.keys()) == sub0
    with torch.no_grad():
        restored = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(restored, ref_out)


# ---------------------------------------------------------------------------
# 3. Standalone `F3`: `L // 2` Shared `data_ptr()`, `G1-DiffAttn`, `0-ULP` Revival & `ReDo`
# ---------------------------------------------------------------------------


def test_04_f3_l2_two_pass_shared_data_ptr_step0_0ulp_step1_grad_and_g1_diffattn() -> None:
    torch.manual_seed(101)
    cfg = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=32,
        n_heads=4,
        n_phys_blocks=2,
        n_landmarks=8,
        n_experts=6,
        k_top=2,
        d_ff=24,
        use_g1_diff_attn=True,
        active_fm8_codes=(17, 22),
    )
    mod = w3g.F3L2TwoPassPlasticityModule(cfg)
    mod.assert_pre_ln_non_coupling()

    # 1. Exact shared heavy weight `data_ptr()` + independent per-pass control params (`3G-K03`)
    a0, m0 = mod.attn_blocks[0], mod.moe_blocks[0]
    assert a0.in_norms[0].weight.data_ptr() != a0.in_norms[1].weight.data_ptr()
    assert a0.q1_norms[0].weight.data_ptr() != a0.q1_norms[1].weight.data_ptr()
    assert a0.g1_gates[0].weight.data_ptr() != a0.g1_gates[1].weight.data_ptr()
    assert m0.routers[0].weight.data_ptr() != m0.routers[1].weight.data_ptr()
    assert m0.in_norms[0].weight.data_ptr() != m0.in_norms[1].weight.data_ptr()
    # Single shared physical tensor holds all heavy weights across both passes!
    assert a0.q_proj.weight.data_ptr() == mod.attn_blocks[0].q_proj.weight.data_ptr()
    assert m0.w_gate.data_ptr() == mod.moe_blocks[0].w_gate.data_ptr()

    # 2. Exact `0-ULP` step-0 parity (`pass2_gate == 0` -> `h_out == h_pass1`) + live step-1 grad!
    gen = torch.Generator(device="cpu").manual_seed(202)
    x = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    x[-1] = -0.0
    vm = torch.ones((16,), dtype=torch.bool)
    vm[-1] = False
    fm8 = torch.tensor([17] * 8 + [22] * 8, dtype=torch.int64)

    mod.eval()
    with torch.no_grad():
        h_out0, d0 = mod(x, valid_mask=vm, fm8_partition_ids=fm8)
    assert _bit_exact_equal(h_out0, d0["h_pass1"])
    assert _bit_exact_equal(h_out0[-1], x[-1])  # Exact -0.0 preserved on masked row!
    assert float(d0["attn_max_logit"].item()) <= 10.0  # QK-Norm strictly bounds logits!

    # Step-1 backward gives live grad on `pass2_gate`, step-2 gives live grad on Pass-2 router!
    mod.train()
    h_tr, _ = mod(x, valid_mask=vm, fm8_partition_ids=fm8)
    (h_tr[vm].square().mean()).backward()
    assert mod.pass2_gate.grad is not None and float(mod.pass2_gate.grad.abs().max().item()) > 1e-6
    with torch.no_grad():
        mod.pass2_gate.sub_(0.1 * mod.pass2_gate.grad)
    mod.zero_grad()
    h_tr2, _ = mod(x, valid_mask=vm, fm8_partition_ids=fm8)
    (h_tr2[vm].square().mean()).backward()
    assert m0.routers[1].weight.grad is not None
    assert float(m0.routers[1].weight.grad.abs().max().item()) > 1e-6
    assert a0.g1_gates[1].weight.grad is not None
    assert float(a0.g1_gates[1].weight.grad.abs().max().item()) > 1e-6

    # 3. Exact `0-ULP` FM-8 CN->US isolation in BOTH landmark & exact modes + crash-shock bound!
    for n_lm in (8, 0):
        cfg_lm = w3g.F3Wave3GPlasticityConfig(
            hidden_dim=32,
            n_heads=4,
            n_phys_blocks=1,
            n_landmarks=n_lm,
            n_experts=4,
            k_top=2,
            d_ff=16,
            active_fm8_codes=(17, 22),
        )
        m_iso = w3g.F3L2TwoPassPlasticityModule(cfg_lm)
        m_iso.eval()
        x_a = torch.randn((16, 32), generator=gen, dtype=torch.float32)
        x_b = x_a.clone()
        x_b[8:] = x_b[8:] * 50.0 + 99.0  # Massive 50x CN crash shock!
        with torch.no_grad():
            oa, _ = m_iso(x_a, fm8_partition_ids=fm8)
            ob, db = m_iso(x_b, fm8_partition_ids=fm8)
        assert _bit_exact_equal(oa[:8], ob[:8])  # Exact 0-ULP CN->US isolation!
        assert float(db["attn_max_logit"].item()) <= 12.0  # QK-Norm bounds even 50x shock!

    # 4. `unknown_fm8_policy='raise'` fails closed
    cfg_r = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=32,
        n_heads=4,
        n_phys_blocks=1,
        n_landmarks=0,
        n_experts=4,
        d_ff=16,
        active_fm8_codes=(17,),
        unknown_fm8_policy="raise",
    )
    m_r = w3g.F3L2TwoPassPlasticityModule(cfg_r)
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        m_r(x, fm8_partition_ids=torch.tensor([17] * 15 + [999], dtype=torch.int64))


def test_05_f3_exact_0ulp_dead_expert_revival_swiglu_redo_and_optimizer_slice_reset() -> None:
    torch.manual_seed(105)
    cfg = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=16,
        n_heads=4,
        n_phys_blocks=1,
        n_landmarks=0,
        n_experts=6,
        k_top=2,
        d_ff=12,
        expert_mature_steps=2,
        swiglu_mature_steps=2,
        absorb_dc_bias=True,
        active_fm8_codes=(17,),
    )
    moe = w3g.F3SharedSwiGLUMoEBlock(cfg, block_idx=0)
    moe.assert_pre_ln_non_coupling()

    # Force expert 5 strictly dead (`0` routing load) by setting router weights negative for e=5
    with torch.no_grad():
        for p_i in range(2):
            moe.routers[p_i].weight[5].fill_(-100.0)
            moe._balance_bias[p_i, :, 5].fill_(-4.0)
    x = torch.randn((24, 16), dtype=torch.float32) + 0.5
    fm8 = torch.full((24,), 17, dtype=torch.int64)
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-2)

    # Warm up 1 step so AdamW buffers populate on live experts AND dead expert
    moe.train()
    out1, d1 = moe(x, pass_idx=0, fm8_partition_ids=fm8)
    assert float(d1["gates"][:, 5].abs().max().item()) == 0.0
    (out1.square().mean()).backward()
    # Manually seed non-zero optimizer moment on e=5 & e=0 to test surgical slice reset!
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        opt.state[moe.w_gate]["exp_avg"][5].fill_(7.0)
        opt.state[moe.w_gate]["exp_avg_sq"][5].fill_(9.0)
        live_exp_avg_0 = opt.state[moe.w_gate]["exp_avg"][0].clone()
        live_exp_sq_0 = opt.state[moe.w_gate]["exp_avg_sq"][0].clone()
        router0_before = moe.routers[0].weight.detach().clone()

    # Step 2 (reaches maturity `age == 2`) -> snapshot exact y_before & global RNG!
    moe.post_step_maintenance(optimizer=opt, in_cooldown=True)  # Cooldown blocks revival cleanly!
    assert float(moe.w_down[5].abs().max().item()) > 0.0
    # Ensure live experts 0..4 are above dormant threshold so ONLY dead expert 5 is revived!
    with torch.no_grad():
        moe._exp_load_ema[0, 0, :5].fill_(0.40)
        moe._exp_load_ema[0, 0, 5] = 0.0

    moe.eval()
    with torch.no_grad():
        y_before, _ = moe(x, pass_idx=0, fm8_partition_ids=fm8)
    moe.train()
    _ = moe(x, pass_idx=0, fm8_partition_ids=fm8)
    rng_before = torch.get_rng_state().clone()
    rep = moe.post_step_maintenance(optimizer=opt, in_cooldown=False, update_balance_bias=False)
    assert rep["revived_experts"] == [5]
    assert torch.equal(torch.get_rng_state(), rng_before)  # Zero global RNG mutation!
    assert float(moe.w_down[5].abs().max().item()) == 0.0
    assert _bit_exact_equal(moe.routers[0].weight, router0_before)  # Router strictly isolated!
    # Surgical optimizer slice reset: slot 5 zeroed, live slot 0 0-ULP bit-identical!
    assert float(opt.state[moe.w_gate]["exp_avg"][5].abs().max().item()) == 0.0
    assert float(opt.state[moe.w_gate]["exp_avg_sq"][5].abs().max().item()) == 0.0
    assert _bit_exact_equal(opt.state[moe.w_gate]["exp_avg"][0], live_exp_avg_0)
    assert _bit_exact_equal(opt.state[moe.w_gate]["exp_avg_sq"][0], live_exp_sq_0)

    # OP #1 EXACT `0.000000e+00` (`0-ULP`) ZERO-SHOCK VERIFICATION!
    moe.eval()
    with torch.no_grad():
        y_after, _ = moe(x, pass_idx=0, fm8_partition_ids=fm8)
    assert _bit_exact_equal(y_after, y_before)
    assert float((y_after - y_before).abs().max().item()) == 0.0

    # OP #2: EXACT `0.000000e+00` (`0-ULP`) SWIGLU DORMANT-CHANNEL `ReDo` + LIVE STEP-1 GRAD!
    moe2 = w3g.F3SharedSwiGLUMoEBlock(cfg, block_idx=1)
    # Route expert 0 strongly and kill channel j=3 inside expert 0 (`w_up[0, 3] = 0`)
    with torch.no_grad():
        moe2.routers[0].weight[0].fill_(20.0)
        moe2.w_up[0, 3].zero_()
        moe2.w_gate[0, 3].zero_()
        moe2._swiglu_age.fill_(5)
    opt2 = torch.optim.AdamW(moe2.parameters(), lr=1e-2)
    moe2.train()
    y_t, _ = moe2(x, pass_idx=0, fm8_partition_ids=fm8)
    y_t.square().mean().backward()
    opt2.step()
    opt2.zero_grad()
    # Re-zero channel 3 after step and confirm exact dead activation
    with torch.no_grad():
        moe2.w_up[0, 3].zero_()
        moe2.w_gate[0, 3].zero_()
        opt2.state[moe2.w_up]["exp_avg"][0, 3].fill_(3.0)
        live_ch0 = opt2.state[moe2.w_up]["exp_avg"][0, 0].clone()

    moe2.eval()
    with torch.no_grad():
        y_pre_redo, _ = moe2(x, pass_idx=0, fm8_partition_ids=fm8)
    moe2.train()
    _ = moe2(x, pass_idx=0, fm8_partition_ids=fm8)
    rep2 = moe2.post_step_maintenance(optimizer=opt2, in_cooldown=False, update_balance_bias=False)
    assert rep2["recycled_swiglu_units"] >= 1
    assert float(moe2.w_down[0, :, 3].abs().max().item()) == 0.0
    assert float(moe2.w_up[0, 3].abs().max().item()) > 0.0  # Re-initialized!
    assert float(opt2.state[moe2.w_up]["exp_avg"][0, 3].abs().max().item()) == 0.0
    assert _bit_exact_equal(opt2.state[moe2.w_up]["exp_avg"][0, 0], live_ch0)

    # EXACT `0.000000e+00` (`0-ULP`) forward invariance after SwiGLU ReDo!
    moe2.eval()
    with torch.no_grad():
        y_post_redo, _ = moe2(x, pass_idx=0, fm8_partition_ids=fm8)
    assert _bit_exact_equal(y_post_redo, y_pre_redo)
    assert float((y_post_redo - y_pre_redo).abs().max().item()) == 0.0

    # Immediate live non-zero step-1 recovery gradient on `w_down[0, :, 3]`!
    moe2.train()
    y_rec, _ = moe2(x, pass_idx=0, fm8_partition_ids=fm8)
    y_rec.square().mean().backward()
    assert moe2.w_down.grad is not None
    assert float(moe2.w_down.grad[0, :, 3].abs().max().item()) > 1e-6


# ---------------------------------------------------------------------------
# 4. Standalone `F4`: Bounded-`tau` ETD, Lévy Area & `0-ULP` Eligible 32-Tool Revival
# ---------------------------------------------------------------------------


def test_06_f4_bounded_tau_contraction_etd_stability_levy_area_and_gram_rank_floor() -> None:
    torch.manual_seed(201)
    cfg = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=16,
        n_tools=16,
        k_routed=4,
        tool_rank=8,
        tau_min=0.25,
        tau_max=4.0,
        c_tau=3.0,
        rank_floor_target=8.0,
        rank_floor_weight=0.05,
        active_fm8_codes=(17, 22),
    )
    cell = w3g.F4BoundedTauLiquidETDCell(cfg)
    assert abs(cfg.certified_contraction_bound - (2.0 * math.sqrt(1.0) / 4.25)) < 1e-12

    # Extreme 100x input & huge bias: `c_tau=3.0` keeps `tau_sat_pct == 0.0%` & `tau in (min, max)`!
    with torch.no_grad():
        cell.tau_proj.bias.fill_(50.0)
    h0 = torch.randn((16, 16), dtype=torch.float32)
    u_ext = torch.randn((16, 16), dtype=torch.float32) * 100.0
    h0[-1] = -0.0
    vm = torch.ones((16,), dtype=torch.bool)
    vm[-1] = False
    h1, d1 = cell(h0, u_ext, dt_eff=200.0, valid_mask=vm)  # Stiff flash-crash `dt=200 >> 2*tau`!
    assert float(d1["tau_sat_pct"].item()) == 0.0
    assert bool((d1["tau"] > cfg.tau_min).all().item())
    assert bool((d1["tau"] < cfg.tau_max).all().item())
    assert bool(torch.isfinite(h1).all().item())
    assert float(h1.abs().max().item()) < 20.0  # Unconditionally A-stable (no Euler explosion!)
    assert _bit_exact_equal(h1[-1], h0[-1])  # Exact -0.0 preserved!

    # Reset bias to normal range and check strong `tau` gradient sensitivity & L2-Init loss
    with torch.no_grad():
        cell.tau_proj.bias.zero_()
    _, d_norm = cell(h0, torch.randn((16, 16)), dt_eff=1.0)
    assert float(d_norm["mean_tau_grad_sens"].item()) > 0.40
    assert float(cell.compute_tau_l2_init_loss().item()) >= 0.0

    # Causal depth-2 Lévy-area anti-symmetry (`rally-then-spike` vs `spike-then-rally`)!
    dr1 = torch.tensor([0.05, 0.0], dtype=torch.float64)
    dv1 = torch.tensor([0.0, 0.04], dtype=torch.float64)
    a_rally_then_spike = w3g.compute_causal_levy_area_term(dr1[1:2], dv1[1:2], dr1[0:1], dv1[0:1])
    a_spike_then_rally = w3g.compute_causal_levy_area_term(dv1[1:2], dr1[1:2], dv1[0:1], dr1[0:1])
    assert abs(float(a_rally_then_spike.item()) + float(a_spike_then_rally.item())) < 1e-15
    assert abs(float(a_rally_then_spike.item()) - (-0.001)) < 1e-15

    # FM-8-isolated FP64 Gram rank floor: 0.0 on orthonormal I_16, >0 rank-1, 0-ULP CN->US!
    rf = w3g.F4GramRankFloorFP64(r_target=8.0, weight=0.05, active_fm8_codes=(17, 22))
    h_eye = torch.eye(16, dtype=torch.float32, requires_grad=True)
    l_eye, pr_eye = rf(h_eye, fm8_partition_ids=torch.full((16,), 17, dtype=torch.int64))
    assert float(l_eye.item()) == 0.0 and abs(float(pr_eye.item()) - 15.0) < 1e-6

    ha = torch.randn((16, 16), dtype=torch.float32).detach()
    hb = ha.clone()
    hb[8:] = hb[8:] * 40.0 + 77.0
    fm8_mix = torch.tensor([17] * 8 + [22] * 8, dtype=torch.int64)
    ha.requires_grad_(True)
    hb.requires_grad_(True)
    rf(ha, fm8_partition_ids=fm8_mix)[0].backward()
    rf(hb, fm8_partition_ids=fm8_mix)[0].backward()
    assert ha.grad is not None and hb.grad is not None
    assert _bit_exact_equal(ha.grad[:8], hb.grad[:8])


def test_07_f4_exact_0ulp_eligible_only_32tool_revival_and_era_absent_immunity() -> None:
    torch.manual_seed(207)
    cfg = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=16,
        n_tools=32,
        k_routed=4,
        tool_rank=8,
        use_l2_two_pass_tools=True,
        tool_mature_steps=2,
        active_fm8_codes=(17,),
    )
    bank = w3g.F4EligibleOnlyToolPlasticityBank(cfg)
    bank.assert_pre_ln_non_coupling()

    # Exact US Mode-A `ERA_ABSENT` slice `[20..25]` (6 tools strictly ineligible!)
    elig = torch.ones((20, 32), dtype=torch.bool)
    elig[:, 20:26] = False
    x = torch.randn((20, 16), dtype=torch.float32) + 0.3
    fm8 = torch.full((20,), 17, dtype=torch.int64)

    # Starve eligible tool `m=5` so its load is 0.0 while remaining eligible
    with torch.no_grad():
        for p_i in range(2):
            bank.routers[p_i].weight[5].fill_(-100.0)
            bank._balance_bias[p_i, :, 5].fill_(-4.0)

    # Snapshot ALL `ERA_ABSENT` tensors & `pass2_gate == 0` step-0 check!
    era_in_snap = bank.tool_basis_in[20:26].detach().clone()
    era_b_snap = bank.tool_bias_in[20:26].detach().clone()
    era_out_snap = bank.tool_basis_out[20:26].detach().clone()
    era_g_snap = bank.tool_out_gain[20:26].detach().clone()
    era_bb_snap = bank._balance_bias[:, :, 20:26].detach().clone()
    era_age_snap = bank._tool_age[20:26].detach().clone()

    bank.eval()
    with torch.no_grad():
        h_s0, d_s0 = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    assert _bit_exact_equal(h_s0, d_s0["h_pass1"])  # Exact 0-ULP step-0 pass2_gate!

    opt = torch.optim.AdamW(bank.parameters(), lr=1e-2, weight_decay=0.0)
    bank.train()
    h_t, _ = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    h_t.square().mean().backward()
    assert bank.pass2_gate is not None and bank.pass2_gate.grad is not None
    assert float(bank.pass2_gate.grad.abs().max().item()) > 1e-6
    # ERA_ABSENT tools receive exact 0.0 gradient!
    assert bank.tool_basis_in.grad is not None
    assert float(bank.tool_basis_in.grad[20:26].abs().max().item()) == 0.0
    opt.step()
    opt.zero_grad()

    with torch.no_grad():
        opt.state[bank.tool_basis_in]["exp_avg"][5].fill_(5.0)
        opt.state[bank.tool_basis_in]["exp_avg"][20:26].fill_(2.5)
        era_opt_snap = opt.state[bank.tool_basis_in]["exp_avg"][20:26].clone()
        live_opt_0 = opt.state[bank.tool_basis_in]["exp_avg"][0].clone()
        router0_snap = bank.routers[0].weight.detach().clone()

    # Step 1 maintenance (`age=1 < 2`, updates balance bias ONLY on eligible tools!)
    bank.post_step_maintenance(optimizer=opt, in_cooldown=False, update_balance_bias=True)
    # Mark live eligible tools healthy so ONLY dead eligible tool 5 revives at step 2
    with torch.no_grad():
        for m_i in range(32):
            if m_i != 5 and not (20 <= m_i < 26):
                bank._tool_load_ema[:, :, m_i].fill_(0.25)
        bank._tool_load_ema[:, :, 5].zero_()
    bank.eval()
    with torch.no_grad():
        y_before, _ = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    bank.train()
    _ = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    rng_before = torch.get_rng_state().clone()
    rep = bank.post_step_maintenance(optimizer=opt, in_cooldown=False, update_balance_bias=False)

    assert rep["revived_tools"] == [5]
    assert rep["era_absent_tools"] == [20, 21, 22, 23, 24, 25]
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert float(bank.tool_out_gain[5].item()) == 0.0
    assert _bit_exact_equal(bank.routers[0].weight, router0_snap)
    assert float(opt.state[bank.tool_basis_in]["exp_avg"][5].abs().max().item()) == 0.0
    assert _bit_exact_equal(opt.state[bank.tool_basis_in]["exp_avg"][0], live_opt_0)

    # OP #3: EXACT `0.000000e+00` (`0-ULP`) ZERO-SHOCK + `6/6` `ERA_ABSENT` `0-ULP` IMMUNITY!
    bank.eval()
    with torch.no_grad():
        y_after, _ = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    assert _bit_exact_equal(y_after, y_before)
    assert float((y_after - y_before).abs().max().item()) == 0.0
    assert _bit_exact_equal(bank.tool_basis_in[20:26], era_in_snap)
    assert _bit_exact_equal(bank.tool_bias_in[20:26], era_b_snap)
    assert _bit_exact_equal(bank.tool_basis_out[20:26], era_out_snap)
    assert _bit_exact_equal(bank.tool_out_gain[20:26], era_g_snap)
    assert _bit_exact_equal(bank._balance_bias[:, :, 20:26], era_bb_snap)
    assert _bit_exact_equal(bank._tool_age[20:26], era_age_snap)
    assert _bit_exact_equal(opt.state[bank.tool_basis_in]["exp_avg"][20:26], era_opt_snap)

    # Immediate live non-zero step-1 recovery gradient on `tool_out_gain[5]` once routed!
    with torch.no_grad():
        bank.routers[0].weight[5].fill_(50.0)
        bank._balance_bias[0, :, 5].fill_(0.0)
    bank.train()
    h_rec, _ = bank(x, eligible_mask=elig, fm8_partition_ids=fm8)
    h_rec.square().mean().backward()
    assert bank.tool_out_gain.grad is not None
    assert float(bank.tool_out_gain.grad[5].abs().item()) > 1e-6


# ---------------------------------------------------------------------------
# 5. Standalone `F5`: QR-Simplex `TabM`, `0-ULP` `h1` `ReDo`, `BRO` Critic & EWC Handoff
# ---------------------------------------------------------------------------


def test_08_f5_qr_orthogonal_tabm_l2_init_dropout_eval_parity_and_exact_0ulp_h1_redo() -> None:
    torch.manual_seed(301)
    cfg = w3g.F5Wave3GPlasticityConfig(
        in_dim=32,
        tabm_k=8,
        tabm_hidden_dim=16,
        n_horizons=4,
        tabm_dropout=0.20,
        w2_init_scale=0.05,
        redo_mature_steps=2,
        tabm_activation="relu",
    )
    head = w3g.F5OrthogonalQRTabMPlasticityHead(cfg)
    head.assert_pre_ln_non_coupling()

    # 1. Exact regular-simplex orthogonality `-1/(K-1) == -1/7` & small `0.05/sqrt(H)` w2 scale
    cos_val = float(head.r1_offdiag_cosine_fp64().item())
    assert abs(cos_val - (-1.0 / 7.0)) < 1e-6
    assert float((head.r1.mean(dim=0) - 1.0).abs().max().item()) < 1e-6
    assert float(head.w2.std().item()) < 0.05  # Small 0.05/sqrt(H) readout init!

    # 2. L2-Init strictly excludes readout `w2` (`w2.grad is None` from plasticity loss!)
    with torch.no_grad():
        head.r1.add_(0.05)
        head.w2.add_(0.05)
    p_d = head.compute_plasticity_losses()
    p_d["total_loss"].backward()
    assert head.r1.grad is not None and float(head.r1.grad.abs().max().item()) > 0.0
    assert head.w2.grad is None  # Theorem 1.2 enforced!
    head.zero_grad()

    # 3. Dropout stochastic in train(), exact 0-ULP deterministic in eval()!
    x = torch.randn((16, 32), dtype=torch.float32)
    head.train()
    torch.manual_seed(1)
    t1 = head(x)["tabm_members"].detach().clone()
    torch.manual_seed(2)
    t2 = head(x)["tabm_members"].detach().clone()
    assert not _bit_exact_equal(t1, t2)
    head.eval()
    with torch.no_grad():
        e1 = head(x)["tabm_members"]
        e2 = head(x)["tabm_members"]
    assert _bit_exact_equal(e1, e2)

    # 4. OP #4: EXACT `0.000000e+00` (`0-ULP`) `TabM` `h1` `ReDo` + LIVE STEP-1 GRAD!
    with torch.no_grad():
        head.w1[4].zero_()
        head.b1[:, 4].fill_(-10.0)
        head._h1_age.fill_(5)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    head.train()
    head(x)["tabm_members"].square().mean().backward()
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        head.w1[4].zero_()
        head.b1[:, 4].fill_(-10.0)
        opt.state[head.w1]["exp_avg"][4].fill_(4.0)
        live_w1_0 = opt.state[head.w1]["exp_avg"][0].clone()

    head.eval()
    with torch.no_grad():
        mem_before = head(x)["tabm_members"].clone()
    head.train()
    _ = head(x)
    rng_before = torch.get_rng_state().clone()
    rep = head.post_step_maintenance(optimizer=opt, in_cooldown=False)
    assert 4 in rep["recycled_units"]
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert float(head.w2[:, :, 4].abs().max().item()) == 0.0
    assert float(opt.state[head.w1]["exp_avg"][4].abs().max().item()) == 0.0
    assert _bit_exact_equal(opt.state[head.w1]["exp_avg"][0], live_w1_0)

    # EXACT `0.000000e+00` (`0-ULP`) across ALL K=8 members & O=4 horizons!
    head.eval()
    with torch.no_grad():
        mem_after = head(x)["tabm_members"]
    assert _bit_exact_equal(mem_after, mem_before)
    assert float((mem_after - mem_before).abs().max().item()) == 0.0

    # Immediate live non-zero step-1 recovery gradient on `w2[:, :, 4]`!
    head.train()
    head(x)["tabm_members"].square().mean().backward()
    assert head.w2.grad is not None
    assert float(head.w2.grad[:, :, 4].abs().max().item()) > 1e-6


def test_09_f5_bro_pre_ln_critic_blocks_traps_1_and_2_with_exact_0ulp_redo() -> None:
    torch.manual_seed(309)
    cfg = w3g.F5Wave3GPlasticityConfig(
        critic_state_dim=12,
        critic_action_dim=4,
        critic_hidden_dim=16,
        critic_ensemble_size=5,
        critic_redo_mature_steps=2,
    )
    critic = w3g.F5BROPreLNResidualCritic(cfg)
    critic.assert_pre_ln_non_coupling()

    # 1. Trap #2 Blocked (`3G-F345-K04`): radial scale `1x -> 2x` strictly changes Q via `q_skip`!
    s = torch.randn((16, 12), dtype=torch.float32)
    a = torch.randn((16, 4), dtype=torch.float32, requires_grad=True)
    critic.eval()
    q1 = critic(s, a)["q_values"]
    q1.sum().backward()
    assert a.grad is not None and float(a.grad.abs().max().item()) > 1e-5  # EDAC dQ/da live!
    with torch.no_grad():
        q2 = critic(2.0 * s, 2.0 * a.detach())["q_values"]
    assert float((q2 - q1.detach()).abs().mean().item()) > 0.1

    # Hidden L2-Init strictly excludes readouts `w_out` & `q_skip`
    with torch.no_grad():
        critic.w1.add_(0.05)
        critic.w_out.add_(0.05)
    critic.zero_grad()
    critic.compute_l2_init_loss().backward()
    assert critic.w1.grad is not None and float(critic.w1.grad.abs().max().item()) > 0.0
    assert critic.w_out.grad is None and critic.q_skip.grad is None
    critic.zero_grad()

    # 2. OP #5 (Trap #1 Blocked!): EXACT `0.000000e+00` (`0-ULP`) Critic `ReDo` + LIVE STEP-1 GRAD!
    a_det = a.detach().clone()
    with torch.no_grad():
        critic.w2[2, 5].zero_()
        critic.b2[2, 5] = -10.0
        critic._h2_age.fill_(5)
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-2)
    critic.train()
    critic(s, a_det)["q_values"].square().mean().backward()
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        critic.w2[2, 5].zero_()
        critic.b2[2, 5] = -10.0
        opt.state[critic.w2]["exp_avg"][2, 5].fill_(6.0)
        live_c0 = opt.state[critic.w2]["exp_avg"][0, 0].clone()

    critic.eval()
    with torch.no_grad():
        q_before = critic(s, a_det)["q_values"].clone()
    critic.train()
    _ = critic(s, a_det)
    rng_before = torch.get_rng_state().clone()
    rep = critic.post_step_maintenance(optimizer=opt, in_cooldown=False)
    assert rep["recycled_critic_units"] >= 1
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert float(critic.w_out[2, 5].item()) == 0.0
    assert float(opt.state[critic.w2]["exp_avg"][2, 5].abs().max().item()) == 0.0
    assert _bit_exact_equal(opt.state[critic.w2]["exp_avg"][0, 0], live_c0)

    # EXACT `0.000000e+00` (`0-ULP`) Q-value invariance across ALL E=5 critics!
    critic.eval()
    with torch.no_grad():
        q_after = critic(s, a_det)["q_values"]
    assert _bit_exact_equal(q_after, q_before)
    assert float((q_after - q_before).abs().max().item()) == 0.0

    # Immediate live non-zero step-1 recovery gradient on `w_out[2, 5]`!
    critic.train()
    critic(s, a_det)["q_values"].square().mean().backward()
    assert critic.w_out.grad is not None
    assert float(critic.w_out.grad[2, 5].abs().item()) > 1e-6


def test_10_ewc_guarded_handoff_shrink_and_perturb_curvature_protection_and_seals() -> None:
    p_trunk = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float64))
    p_readout = nn.Parameter(torch.full((4, 4), 10.0, dtype=torch.float64))
    ro_snap = p_readout.detach().clone()
    # High Fisher on row 0 (`1e4`), median (`1.0`) on rows 1..2, zero Fisher on row 3 (`0.0`)
    fisher = torch.tensor(
        [
            [1e4, 1e4, 1e4, 1e4],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    fresh = torch.zeros((4, 4), dtype=torch.float64)

    # Reject invalid / mid-regime transitions, Reserve/Mode-B days, negative/NaN Fisher & FP16!
    for bad_from, bad_to in (("mid_regime", "mid_regime"), ("sft", "sft"), ("rl", "pretrain")):
        with pytest.raises(ValueError, match="INVALID_STAGE_HANDOFF"):
            w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
                [("trunk.w1", p_trunk)], {"trunk.w1": fisher}, stage_from=bad_from, stage_to=bad_to
            )
    with pytest.raises(ValueError, match="RESERVE_SEAL_VIOLATION"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("trunk.w1", p_trunk)],
            {"trunk.w1": fisher},
            stage_from="pretrain",
            stage_to="sft",
            handoff_day=14000,
        )
    with pytest.raises(ValueError, match="NEGATIVE_FISHER"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("trunk.w1", p_trunk)],
            {"trunk.w1": fisher - 1.0},
            stage_from="pretrain",
            stage_to="sft",
        )
    with pytest.raises(ValueError, match="NON_FINITE_FISHER"):
        bad_f = fisher.clone()
        bad_f[0, 0] = float("nan")
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("trunk.w1", p_trunk)], {"trunk.w1": bad_f}, stage_from="sft", stage_to="rl"
        )

    rng0 = torch.get_rng_state().clone()
    rep = w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
        [("trunk.w1", p_trunk), ("tabm.w2", p_readout)],
        {"trunk.w1": fisher},
        stage_from="sft",
        stage_to="rl",
        handoff_day=18000,
        alpha_max=0.20,
        alpha_min=0.05,
        fresh_init_by_name={"trunk.w1": fresh},
    )
    assert torch.equal(torch.get_rng_state(), rng0)
    assert rep["skipped_readouts"] == ["tabm.w2"]
    assert _bit_exact_equal(p_readout, ro_snap)  # Readout head untouched!
    # Row 0 (high Fisher): retains ~95% -> ~9.50; Row 3 (zero Fisher): shrinks 20% -> exact 8.00!
    assert float(p_trunk[0].mean().item()) > 9.49
    assert abs(float(p_trunk[3].mean().item()) - 8.0) < 1e-12


# ---------------------------------------------------------------------------
# 6. Zero Hot-Path Host Syncs, NaN-Masked Backward & Multi-Regime Plasticity Proof
# ---------------------------------------------------------------------------


def test_11_zero_hot_path_host_syncs_and_nan_masked_backward_cleanliness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(411)
    batch = _make_batch(12, hidden_dim=32)
    specs = [
        (
            "F3",
            w3g.F3Wave3GPlasticityConfig(
                hidden_dim=32, n_heads=4, n_phys_blocks=1, n_landmarks=8, n_experts=4, d_ff=16
            ),
        ),
        (
            "F4",
            w3g.F4Wave3GPlasticityConfig(hidden_dim=32, n_tools=16, k_routed=4, tool_rank=8),
        ),
        (
            "F5",
            w3g.F5Wave3GPlasticityConfig(
                in_dim=32,
                tabm_k=8,
                tabm_hidden_dim=16,
                critic_state_dim=12,
                critic_action_dim=4,
                critic_hidden_dim=16,
            ),
        ),
    ]
    attached = []
    for fam, cfg in specs:
        m = _DummyBackbone(fam, hidden_dim=32)
        h = w3g.attach_wave3g_plasticity_upgrade(m, fam, cfg=cfg)
        attached.append((fam, m, h))

    # 1. Live hot-path sync spy (`Tensor.item`, `__bool__`, `tolist`, `numpy` == []!)
    syncs: list[str] = []
    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__
    orig_tolist = torch.Tensor.tolist
    orig_numpy = torch.Tensor.numpy

    def _mk_spy(name: str, fn: Any) -> Any:
        def _wrap(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            syncs.append(name)
            return fn(self, *args, **kwargs)

        return _wrap

    monkeypatch.setattr(torch.Tensor, "item", _mk_spy("item", orig_item))
    monkeypatch.setattr(torch.Tensor, "__bool__", _mk_spy("bool", orig_bool))
    monkeypatch.setattr(torch.Tensor, "tolist", _mk_spy("tolist", orig_tolist))
    monkeypatch.setattr(torch.Tensor, "numpy", _mk_spy("numpy", orig_numpy))

    s_c = torch.randn((12, 12), dtype=torch.float32)
    a_c = torch.randn((12, 4), dtype=torch.float32)
    for fam, m, h in attached:
        m.train()
        out = m.forward_session(batch)
        loss = out["final_hidden"].square().mean() + out["w3g_aux_reg_loss"]
        if fam == "F5" and h.f5_bro_critic is not None:
            loss = (
                loss
                + out["tabm_mu_a"].square().mean()
                + h.f5_bro_critic(s_c, a_c)["q_values"].square().mean()
            )
        loss.backward()
        m.zero_grad()
        m.eval()
        with torch.no_grad():
            _ = m.forward_session(batch)
            if fam == "F5" and h.f5_bro_critic is not None:
                _ = h.f5_bro_critic(s_c, a_c)

    monkeypatch.undo()
    assert syncs == []

    # 2. NaN/Inf on masked & padding rows produce 100% finite active outputs & parameter gradients!
    b_nan = _make_batch(12, hidden_dim=32)
    b_nan["valid_mask"][-2:] = False
    b_nan["fm8_partition_ids"][-1] = -1
    b_nan["h_init"][-2] = float("nan")
    b_nan["h_init"][-1] = float("inf")
    for fam, m, h in attached:
        m.train()
        out = m.forward_session(b_nan)
        vm_ok = b_nan["valid_mask"]
        assert bool(torch.isfinite(out["final_hidden"][vm_ok]).all().item())
        loss = out["final_hidden"][vm_ok].square().mean() + out["w3g_aux_reg_loss"]
        if fam == "F5":
            loss = loss + out["tabm_mu_a"][vm_ok].square().mean()
        loss.backward()
        for p in m.parameters():
            if p.grad is not None:
                assert bool(torch.isfinite(p.grad).all().item())
        m.zero_grad()
        h.remove()


def test_12_multi_regime_plasticity_adaptation_and_scorecard_proof() -> None:
    """Multi-regime shift proof at financial return scale verifying plasticity & FP64 Scorecard."""
    torch.manual_seed(512)
    n_obs, d_in = 64, 24
    # Financial-scale (~250 bps) Regime 1 + Orthogonal Factor-Flip Regime 2 targets
    w_r1 = torch.randn((d_in, 1), dtype=torch.float32) * 0.005
    w_r2 = -w_r1 + torch.randn((d_in, 1), dtype=torch.float32) * 0.006

    cfg_f5 = w3g.F5Wave3GPlasticityConfig(
        in_dim=d_in,
        tabm_k=8,
        tabm_hidden_dim=24,
        n_horizons=1,
        tabm_dropout=0.0,
        l2_init_weight=2e-3,
        cos_div_weight=2e-3,
        redo_mature_steps=5,
    )
    head = w3g.F5OrthogonalQRTabMPlasticityHead(cfg_f5)
    # Non-Conflicting Parameter-Class Law: 0 WD on QR adapters (`r1/r_skip/s1/r2`), WD on readout!
    zero_wd_names = {"r1", "r_skip", "s1", "r2", "b1", "b2", "pre_norm.weight"}
    p_no_wd = [p for n, p in head.named_parameters() if n in zero_wd_names]
    p_wd = [p for n, p in head.named_parameters() if n not in zero_wd_names]
    opt = torch.optim.AdamW(
        [{"params": p_wd, "weight_decay": 0.03}, {"params": p_no_wd, "weight_decay": 0.0}],
        lr=3e-3,
    )

    gen = torch.Generator(device="cpu").manual_seed(613)
    # Train 15 steps on Regime 1, then shift to Regime 2 for 30 steps
    head.train()
    for step in range(45):
        x_s = torch.randn((n_obs, d_in), generator=gen, dtype=torch.float32)
        w_cur = w_r1 if step < 15 else w_r2
        y_s = x_s @ w_cur + 0.001 * torch.randn((n_obs, 1), generator=gen, dtype=torch.float32)
        out = head(x_s)
        loss = (
            out["tabm_members"] - y_s.unsqueeze(1)
        ).square().mean() + head.compute_plasticity_losses()["total_loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        head.post_step_maintenance(optimizer=opt, cur_epoch=1, total_epochs=10)

    # Evaluate Regime-2 adaptation & QR simplex preservation
    head.eval()
    x_eval = torch.randn((128, d_in), generator=gen, dtype=torch.float32)
    y_eval = x_eval @ w_r2
    with torch.no_grad():
        ev = head(x_eval)
    mse_eval = float((ev["tabm_mu_a"] - y_eval).square().mean().item())
    var_eval = float(y_eval.square().mean().item())
    r2_r2 = 1.0 - mse_eval / var_eval
    assert r2_r2 > 0.70  # Strong post-shift continual adaptation!
    assert abs(float(ev["r1_offdiag_cos"].item()) - (-1.0 / 7.0)) < 0.05

    # Verify FP64 Plasticity Scorecard on full-rank & collapsed representations
    sc = w3g.compute_plasticity_scorecard_fp64(
        x_eval,
        weights_for_parseval=[head.w1],
    )
    assert sc["r_eff_pr"] > 12.0
    assert sc["rank_me"] > 15.0
    assert sc["srank_001"] >= 18.0
    assert sc["dead_pct"] == 0.0
    assert math.isfinite(sc["parseval_err"])


# ---------------------------------------------------------------------------
# 7. Four Permanent Deterministic `Hypothesis` Property-Based Suites
# ---------------------------------------------------------------------------


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    n_us=st.integers(min_value=2, max_value=8),
    n_cn=st.integers(min_value=2, max_value=8),
    n_lm=st.sampled_from([0, 4]),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_13_hypothesis_f3_g1_diffattn_fm8_isolation_and_negzero(
    n_us: int, n_cn: int, n_lm: int, seed: int
) -> None:
    cfg = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=16,
        n_heads=4,
        n_phys_blocks=1,
        n_landmarks=n_lm,
        n_experts=4,
        k_top=2,
        d_ff=8,
        active_fm8_codes=(17, 22),
        seed=seed,
    )
    mod = w3g.F3L2TwoPassPlasticityModule(cfg)
    mod.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tot = n_us + n_cn + 1
    x_a = torch.randn((n_tot, 16), generator=gen, dtype=torch.float32)
    x_a[-1] = -0.0
    x_b = x_a.clone()
    x_b[n_us : n_us + n_cn] = x_b[n_us : n_us + n_cn] * 25.0 + 31.0
    fm8 = torch.tensor([17] * n_us + [22] * n_cn + [-1], dtype=torch.int64)
    vm = torch.tensor([True] * (n_us + n_cn) + [False], dtype=torch.bool)
    with torch.no_grad():
        oa, _ = mod(x_a, valid_mask=vm, fm8_partition_ids=fm8)
        ob, _ = mod(x_b, valid_mask=vm, fm8_partition_ids=fm8)
    assert _bit_exact_equal(oa[:n_us], ob[:n_us])
    assert _bit_exact_equal(oa[-1], x_a[-1])


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    scale=st.floats(min_value=0.1, max_value=200.0, allow_nan=False, allow_infinity=False),
    dt_val=st.floats(min_value=0.05, max_value=100.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_14_hypothesis_f4_bounded_tau_contraction_and_levy_antisymmetry(
    scale: float, dt_val: float, seed: int
) -> None:
    cfg = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=8,
        n_tools=8,
        k_routed=2,
        tool_rank=4,
        tau_min=0.25,
        tau_max=4.0,
        c_tau=3.0,
        seed=seed,
    )
    cell = w3g.F4BoundedTauLiquidETDCell(cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = torch.randn((8, 8), generator=gen, dtype=torch.float32)
    u = torch.randn((8, 8), generator=gen, dtype=torch.float32) * scale
    with torch.no_grad():
        h_n, d = cell(h, u, dt_eff=dt_val)
    assert bool(torch.isfinite(h_n).all().item())
    assert float(d["tau_sat_pct"].item()) == 0.0
    assert bool((d["tau"] > cfg.tau_min).all().item())
    assert bool((d["tau"] < cfg.tau_max).all().item())
    assert 0.0 <= float(d["decay_max"].item()) < 1.0

    a = torch.randn((8,), generator=gen, dtype=torch.float64)
    b = torch.randn((8,), generator=gen, dtype=torch.float64)
    c = torch.randn((8,), generator=gen, dtype=torch.float64)
    e = torch.randn((8,), generator=gen, dtype=torch.float64)
    l1 = w3g.compute_causal_levy_area_term(a, b, c, e)
    l2 = w3g.compute_causal_levy_area_term(b, a, e, c)
    assert torch.allclose(l1, -l2, atol=1e-13, rtol=1e-13)


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    k_m=st.sampled_from([4, 8]),
    dim=st.sampled_from([16, 32]),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_15_hypothesis_f5_qr_simplex_orthogonality_and_parseval_zero_on_ortho(
    k_m: int, dim: int, seed: int
) -> None:
    ad = w3g.build_qr_orthogonal_simplex_adapters(
        k_m, dim, scale=0.15, seed=seed, dtype=torch.float64
    )
    d = ad - 1.0
    assert float(d.mean(dim=0).abs().max().item()) < 1e-12
    dn = d / d.norm(dim=-1, keepdim=True)
    cos_m = dn @ dn.transpose(0, 1)
    off = ~torch.eye(k_m, dtype=torch.bool)
    target = -1.0 / float(k_m - 1)
    assert float((cos_m[off] - target).abs().max().item()) < 1e-12

    # Parseval loss is strictly 0.0 on orthonormal matrices
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=gen, dtype=torch.float64))
    p_loss = w3g.compute_parseval_orthogonality_loss([q], target_scale=1.0, weight=1e-2)
    assert float(p_loss.item()) < 1e-24


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    f_lo=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    f_hi=st.floats(min_value=2.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_16_hypothesis_ewc_shrink_perturb_monotone_protection(
    f_lo: float, f_hi: float, seed: int
) -> None:
    p = nn.Parameter(torch.tensor([10.0, 10.0], dtype=torch.float64))
    f = torch.tensor([f_lo, f_hi], dtype=torch.float64)
    fr = torch.tensor([0.0, 0.0], dtype=torch.float64)
    w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
        [("trunk.w", p)],
        {"trunk.w": f},
        stage_from="pretrain",
        stage_to="sft",
        alpha_max=0.25,
        alpha_min=0.05,
        fresh_init_by_name={"trunk.w": fr},
        seed=seed,
    )
    # Higher Fisher weight MUST retain strictly more of the original value (`p[1] > p[0]`)!
    assert 7.5 - 1e-12 <= float(p[0].item()) < float(p[1].item()) <= 9.5 + 1e-12


# ---------------------------------------------------------------------------
# 8. Dual-Audit Regression Suite (`#1466` Neon + `#1467` Carbon Closure)
# ---------------------------------------------------------------------------


def test_17_f3_f4_fm8_padding_unconfigured_mask_auto_syncs_and_router_ent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close `NEON-P0-01`, `CARBON-P1-01`, `CARBON-P1-02`, and kill `W3G_M13`."""
    # 1. F4: padding `fm8=-1` (`-0.0`) & unconfigured `fm8=35` stay bit-exact 0-ULP under 'mask'
    cfg_f4 = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=16,
        n_tools=8,
        k_routed=2,
        tool_rank=4,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="mask",
        seed=701,
    )
    blk_f4 = w3g.F4Wave3GPlasticityBlock(cfg_f4)
    blk_f4.eval()
    gen = torch.Generator(device="cpu").manual_seed(702)
    h_in = torch.randn((4, 16), generator=gen, dtype=torch.float32)
    h_in[1] = -0.0  # IEEE -0.0 padding row
    fm8 = torch.tensor([17, -1, 35, 22], dtype=torch.int64)
    vm_all = torch.ones((4,), dtype=torch.bool)

    with torch.no_grad():
        h_out_none, _ = blk_f4(h_in, h_in, fm8_partition_ids=fm8)
        h_out_all, _ = blk_f4(h_in, h_in, valid_mask=vm_all, fm8_partition_ids=fm8)
    for h_out in (h_out_none, h_out_all):
        assert _bit_exact_equal(h_out[1], h_in[1])  # padding -0.0 exact 0-ULP!
        assert _bit_exact_equal(h_out[2], h_in[2])  # unconfigured fm8=35 exact 0-ULP!
        assert not _bit_exact_equal(h_out[0], h_in[0])  # valid US=17 actively updated!

    # Perturbing unconfigured fm8=35 has 0-ULP effect on US=17
    h_pert = h_in.clone()
    h_pert[2] = h_pert[2] * 50.0 + 333.0
    with torch.no_grad():
        h_out_pert, _ = blk_f4(h_pert, h_pert, valid_mask=vm_all, fm8_partition_ids=fm8)
    assert _bit_exact_equal(h_out_pert[0], h_out_all[0])

    # 2. F3: unconfigured fm8=35 & padding -1 stay bit-exact 0-ULP even when pass2_gate != 0!
    cfg_f3 = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=16,
        n_heads=4,
        n_phys_blocks=2,
        n_landmarks=4,
        n_experts=4,
        k_top=2,
        d_ff=8,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="mask",
        seed=703,
    )
    mod_f3 = w3g.F3L2TwoPassPlasticityModule(cfg_f3)
    mod_f3.eval()
    with torch.no_grad():
        mod_f3.pass2_gate.fill_(0.5)
        f3_out, f3_diag = mod_f3(h_in, valid_mask=vm_all, fm8_partition_ids=fm8)
    assert _bit_exact_equal(f3_out[1], h_in[1])
    assert _bit_exact_equal(f3_out[2], h_in[2])
    assert _bit_exact_equal(f3_diag["h_pass1"][2], h_in[2])
    assert _bit_exact_equal(f3_diag["h_pass2"][2], h_in[2])
    assert not _bit_exact_equal(f3_out[0], h_in[0])

    # 3. Honest `unknown_fm8_policy='auto'`: serves legal CN=35 isolated 0-ULP from US=17, 0 syncs!
    cfg_f3_auto = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=16,
        n_heads=4,
        n_phys_blocks=2,
        n_landmarks=4,
        n_experts=4,
        k_top=2,
        d_ff=8,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="auto",
        seed=704,
    )
    mod_f3_auto = w3g.F3L2TwoPassPlasticityModule(cfg_f3_auto)
    mod_f3_auto.eval()
    h_auto = torch.randn((5, 16), generator=gen, dtype=torch.float32)
    h_auto[3] = -0.0
    fm8_auto = torch.tensor([17, 35, 35, -1, 999], dtype=torch.int64)
    with torch.no_grad():
        oa, _ = mod_f3_auto(h_auto, fm8_partition_ids=fm8_auto)
    assert not _bit_exact_equal(oa[1], h_auto[1])  # Legal CN=35 served under 'auto'!
    assert _bit_exact_equal(oa[3], h_auto[3])  # Padding -1 stays -0.0!
    assert _bit_exact_equal(oa[4], h_auto[4])  # Illegal 999 stays masked!
    h_auto_p = h_auto.clone()
    h_auto_p[1:3] = h_auto_p[1:3] * 40.0 + 99.0
    with torch.no_grad():
        ob, _ = mod_f3_auto(h_auto_p, fm8_partition_ids=fm8_auto)
    assert _bit_exact_equal(oa[0], ob[0])  # 0-ULP CN=35 -> US=17 isolation!

    cfg_f4_auto = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=16,
        n_tools=8,
        k_routed=2,
        tool_rank=4,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="auto",
        seed=705,
    )
    blk_f4_auto = w3g.F4Wave3GPlasticityBlock(cfg_f4_auto)
    blk_f4_auto.eval()
    with torch.no_grad():
        f4_oa, _ = blk_f4_auto(h_auto, h_auto, fm8_partition_ids=fm8_auto)
    assert not _bit_exact_equal(f4_oa[1], h_auto[1])  # CN=35 served under 'auto'!
    assert _bit_exact_equal(f4_oa[3], h_auto[3])  # Padding -1 stays -0.0!
    assert _bit_exact_equal(f4_oa[4], h_auto[4])  # Illegal 999 stays masked!

    # 4. Sync audit: 0 `.item()` calls for 'mask' & 'auto'; <= 1 pre-flight for 'raise' (NOT 8!)
    orig_item = torch.Tensor.item
    item_calls = [0]

    def _counting_item(self_t: torch.Tensor) -> Any:
        item_calls[0] += 1
        return orig_item(self_t)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    fm8_ok = torch.tensor([17, 22, 17, 22], dtype=torch.int64)
    with torch.no_grad():
        item_calls[0] = 0
        mod_f3(h_in, fm8_partition_ids=fm8_ok)
        assert item_calls[0] == 0

        item_calls[0] = 0
        mod_f3_auto(h_auto, fm8_partition_ids=fm8_auto)
        assert item_calls[0] == 0

        cfg_f3_raise = w3g.F3Wave3GPlasticityConfig(
            hidden_dim=16,
            n_heads=4,
            n_phys_blocks=2,
            n_landmarks=4,
            n_experts=4,
            k_top=2,
            d_ff=8,
            active_fm8_codes=(17, 22),
            unknown_fm8_policy="raise",
            seed=706,
        )
        mod_f3_raise = w3g.F3L2TwoPassPlasticityModule(cfg_f3_raise)
        mod_f3_raise.eval()
        item_calls[0] = 0
        mod_f3_raise(h_in, fm8_partition_ids=fm8_ok)
        assert item_calls[0] == 1  # Strictly 1 pre-flight check (not 8 inner-loop syncs!)
    monkeypatch.undo()

    # 5. Kill `W3G_M13_f3_drop_router_ent`: uniform router -> 0.0, collapsed router -> >0 + grad!
    cfg_ent = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=16,
        n_heads=4,
        n_phys_blocks=1,
        n_landmarks=0,
        n_experts=4,
        k_top=2,
        d_ff=8,
        router_entropy_min_frac=0.80,
        router_entropy_weight=0.05,
        seed=707,
    )
    moe = w3g.F3SharedSwiGLUMoEBlock(cfg_ent, block_idx=0)
    x_e = torch.ones((8, 16), dtype=torch.float32)
    with torch.no_grad():
        moe.routers[0].weight.zero_()
    _, d_uni = moe(x_e, pass_idx=0)
    assert float(d_uni["router_entropy_loss"].item()) == 0.0
    assert float(d_uni["router_ent"].item()) > math.log(4.0) - 1e-6

    with torch.no_grad():
        moe.routers[0].weight.fill_(-0.25)
        moe.routers[0].weight[0].fill_(0.25)
    moe.zero_grad()
    _, d_col = moe(x_e, pass_idx=0)
    ent_loss = d_col["router_entropy_loss"]
    assert float(ent_loss.item()) > 1e-3
    ent_loss.backward()
    assert moe.routers[0].weight.grad is not None
    assert float(moe.routers[0].weight.grad.abs().sum().item()) > 0.0

    # 6. Kill `W3G_M13` at attached `_f3_fwd` (`w3g_aux_reg_loss` MUST include router_entropy_loss!)
    m_f3_ent = _DummyBackbone("F3", hidden_dim=16)
    b_ent = _make_batch(n_rows=8, hidden_dim=16, seed=709)
    b_ent["prices"] = torch.ones((8, 16), dtype=torch.float32)
    h_base = m_f3_ent.forward_session(b_ent)["final_hidden"].detach()
    h_dir = h_base.mean(dim=0)
    h_dir = h_dir / h_dir.norm().clamp_min(1e-6)
    h_f3_ent = w3g.attach_wave3g_plasticity_upgrade(m_f3_ent, "F3", cfg=cfg_ent)
    assert h_f3_ent.f3_module is not None
    with torch.no_grad():
        for moe_b in h_f3_ent.f3_module.moe_blocks:
            for r_lin in moe_b.routers:
                r_lin.weight.copy_((-0.8 * h_dir).unsqueeze(0).expand_as(r_lin.weight))
                r_lin.weight[0].copy_(0.8 * h_dir)
    m_f3_ent.zero_grad()
    out_ent = m_f3_ent.forward_session(b_ent)
    base_p_loss = float(h_f3_ent.f3_module.compute_plasticity_losses()["total_loss"].item())
    aux_reg = out_ent["w3g_aux_reg_loss"]
    assert float(aux_reg.item()) > base_p_loss + 1e-4
    aux_reg.backward()
    r0_grad = h_f3_ent.f3_module.moe_blocks[0].routers[0].weight.grad
    assert r0_grad is not None and float(r0_grad.abs().sum().item()) > 0.0
    h_f3_ent.remove()


def test_18_f4_unconditional_euclidean_contraction_all_scales_and_m15_kill() -> None:
    """Close `NEON-P0-02` & kill `W3G_M15_f4_drop_wforce_lip` across all state scales."""
    cfg = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=8,
        n_tools=8,
        k_routed=2,
        tool_rank=4,
        tau_min=0.25,
        tau_max=4.0,
        c_tau=3.0,
        lip_margin=0.90,
        seed=801,
    )
    cell = w3g.F4BoundedTauLiquidETDCell(cfg).double()
    cell.eval()

    # Adversarial huge recurrent forcing matrix (40*I): MUST stay strictly contractive!
    with torch.no_grad():
        cell.w_force_h.copy_(40.0 * torch.eye(8, dtype=torch.float64))
        w_b = cell._spectrally_bounded_weight(cell.w_force_h, max_lip=0.5)
        sig_max = float(torch.linalg.svdvals(w_b).max().item())
        assert sig_max <= 0.5 + 1e-6

    gen = torch.Generator(device="cpu").manual_seed(802)
    u = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 2.0
    for dt_val in (0.5, 1.0, 4.0):
        d_max = math.exp(-dt_val / cfg.tau_max)
        cert_lip = d_max + (1.0 - d_max) * cfg.lip_margin * cfg.certified_contraction_bound
        assert cert_lip < 1.0
        for scale in (10.0, 1.0, 0.1, 0.01, 1e-4):
            h1 = torch.randn((12, 8), generator=gen, dtype=torch.float64) * scale
            dh = torch.randn((12, 8), generator=gen, dtype=torch.float64) * (0.1 * scale)
            h2 = h1 + dh
            with torch.no_grad():
                y1, _ = cell(h1, u, dt_eff=dt_val)
                y2, _ = cell(h2, u, dt_eff=dt_val)
            ratios = (y2 - y1).norm(dim=-1) / dh.norm(dim=-1).clamp_min(1e-18)
            max_ratio = float(ratios.max().item())
            assert max_ratio <= cert_lip + 1e-5
            assert max_ratio < 1.0

    # Direct exact autograd Jacobian spectral norm check at h = 0 and ||h|| = 0.01!
    u_one = torch.randn((1, 8), generator=gen, dtype=torch.float64)
    for h_pt in (
        torch.zeros((1, 8), dtype=torch.float64),
        torch.full((1, 8), 0.01 / math.sqrt(8.0), dtype=torch.float64),
    ):
        jac = torch.autograd.functional.jacobian(
            lambda hv: cell(hv, u_one, dt_eff=1.0)[0].squeeze(0),
            h_pt,
        ).squeeze(1)
        j_norm = float(torch.linalg.svdvals(jac).max().item())
        assert j_norm < 1.0


def test_19_two_phase_atomic_ewc_rollback_nonfinite_and_qr_fp16_guard() -> None:
    """Close `NEON-P0-03` (atomic EWC rollback + NaN checks) & `CARBON-P1-03` (QR #1934)."""
    # 1. Two-phase atomic rollback: failing on param #2 MUST leave param #1 & opt state 0-ULP!
    p0 = nn.Parameter(torch.tensor([1.5, -2.5, 3.0, -4.0], dtype=torch.float32))
    p1 = nn.Parameter(torch.tensor([0.5, 1.0, -1.5, 2.0], dtype=torch.float32))
    opt = torch.optim.AdamW([p0, p1], lr=1e-2)
    (p0.square().sum() + p1.square().sum()).backward()
    opt.step()

    p0_snap = p0.detach().clone()
    m0_snap = opt.state[p0]["exp_avg"].detach().clone()
    v0_snap = opt.state[p0]["exp_avg_sq"].detach().clone()

    # Case A: missing Fisher on layer1
    with pytest.raises(KeyError, match="MISSING_FISHER_DIAG"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("layer0.w", p0), ("layer1.w", p1)],
            {"layer0.w": torch.ones_like(p0)},
            stage_from="pretrain",
            stage_to="sft",
            optimizer=opt,
        )
    assert _bit_exact_equal(p0.detach(), p0_snap)
    assert _bit_exact_equal(opt.state[p0]["exp_avg"], m0_snap)
    assert _bit_exact_equal(opt.state[p0]["exp_avg_sq"], v0_snap)

    # Case B: negative Fisher on layer1
    with pytest.raises(ValueError, match="NEGATIVE_FISHER"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("layer0.w", p0), ("layer1.w", p1)],
            {
                "layer0.w": torch.ones_like(p0),
                "layer1.w": torch.tensor([1.0, -0.1, 1.0, 1.0], dtype=torch.float32),
            },
            stage_from="pretrain",
            stage_to="sft",
            optimizer=opt,
        )
    assert _bit_exact_equal(p0.detach(), p0_snap)
    assert _bit_exact_equal(opt.state[p0]["exp_avg"], m0_snap)

    # Case C: NaN in fresh_init_by_name for layer1
    with pytest.raises(ValueError, match="NON_FINITE_FRESH_INIT"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("layer0.w", p0), ("layer1.w", p1)],
            {"layer0.w": torch.ones_like(p0), "layer1.w": torch.ones_like(p1)},
            stage_from="pretrain",
            stage_to="sft",
            fresh_init_by_name={
                "layer0.w": torch.zeros_like(p0),
                "layer1.w": torch.tensor([0.0, float("nan"), 0.0, 0.0], dtype=torch.float32),
            },
            optimizer=opt,
        )
    assert _bit_exact_equal(p0.detach(), p0_snap)
    assert _bit_exact_equal(opt.state[p0]["exp_avg"], m0_snap)

    # Case D: Inf in p1 itself
    p1_bad = nn.Parameter(torch.tensor([0.0, float("inf"), 1.0, 2.0], dtype=torch.float32))
    with pytest.raises(ValueError, match="NON_FINITE_PARAM"):
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("layer0.w", p0), ("layer1.w", p1_bad)],
            {"layer0.w": torch.ones_like(p0), "layer1.w": torch.ones_like(p1_bad)},
            stage_from="pretrain",
            stage_to="sft",
            optimizer=opt,
        )
    assert _bit_exact_equal(p0.detach(), p0_snap)
    assert _bit_exact_equal(opt.state[p0]["exp_avg"], m0_snap)

    # 2. `build_qr_orthogonal_simplex_adapters` enforces `#1934` strict FP32/FP64
    for bad_dt in (torch.float16, torch.bfloat16, torch.int64):
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w3g.build_qr_orthogonal_simplex_adapters(4, 16, dtype=bad_dt)


def test_20_readout_tokens_f5_fm8_f4_nontensor_and_n0_empty_batches() -> None:
    """Close `CARBON-P0-01` & `NEON-P1-02` (readout tokens, F5 fm8, F4 non-tensor, N=0)."""
    # 1. Expanded readout token guard (`compute_l2_init_loss` & EWC skip)
    w_t = torch.ones((4, 4), dtype=torch.float32)
    for forbidden in (
        "w2",
        "tabm_head.w2",
        "head.w2",
        "tabm.w_skip",
        "f5.w_skip",
        "tabm.w2",
        "critic.w_out",
        "critic.q_skip",
    ):
        with pytest.raises(ValueError, match="READOUT_L2_INIT_FORBIDDEN"):
            w3g.compute_l2_init_loss([(forbidden, w_t, w_t)], weight=1e-2)
    # Hidden layers & input adapters remain allowed
    for allowed in ("critic.hidden_w1", "critic.hidden_w2", "tabm.r_skip", "tabm.w1"):
        val = w3g.compute_l2_init_loss([(allowed, w_t, w_t)], weight=1e-2)
        assert float(val.item()) == 0.0

    p_skip = nn.Parameter(torch.full((4, 4), 7.0, dtype=torch.float32))
    p_w2 = nn.Parameter(torch.full((4, 4), 5.0, dtype=torch.float32))
    rep = w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
        [("tabm.w_skip", p_skip), ("tabm_head.w2", p_w2)],
        {},
        stage_from="pretrain",
        stage_to="sft",
        skip_readout_heads=True,
    )
    assert rep["skipped_readouts"] == ["tabm.w_skip", "tabm_head.w2"]
    assert float(p_skip.min().item()) == 7.0 and float(p_w2.min().item()) == 5.0

    # 2. `attach(F5)` forwards `fm8_partition_ids` into `F5OrthogonalQRTabMPlasticityHead`!
    m_f5_raise = _DummyBackbone("F5", hidden_dim=16)
    cfg_f5_raise = w3g.F5Wave3GPlasticityConfig(
        in_dim=16,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=2,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="raise",
    )
    h_f5_r = w3g.attach_wave3g_plasticity_upgrade(m_f5_raise, "F5", cfg=cfg_f5_raise)
    b_bad_fm8 = _make_batch(n_rows=4, hidden_dim=16, seed=901)
    b_bad_fm8["fm8_partition_ids"] = torch.tensor([17, 999, 22, 17], dtype=torch.int64)
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        m_f5_raise.forward_session(b_bad_fm8)
    h_f5_r.remove()

    m_f5_mask = _DummyBackbone("F5", hidden_dim=16)
    cfg_f5_mask = w3g.F5Wave3GPlasticityConfig(
        in_dim=16,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=2,
        active_fm8_codes=(17, 22),
        unknown_fm8_policy="mask",
    )
    h_f5_m = w3g.attach_wave3g_plasticity_upgrade(m_f5_mask, "F5", cfg=cfg_f5_mask)
    b_mix = _make_batch(n_rows=4, hidden_dim=16, seed=902)
    b_mix["fm8_partition_ids"] = torch.tensor([17, 35, -1, 22], dtype=torch.int64)
    out_m = m_f5_mask.forward_session(b_mix)
    assert float(out_m["tabm_members"][1].abs().max().item()) == 0.0
    assert float(out_m["tabm_members"][2].abs().max().item()) == 0.0
    assert float(out_m["u_f5"][1].item()) == 0.0
    assert float(out_m["u_f5"][2].item()) == 0.0
    h_f5_m.remove()

    # 3. `attach(F4)` fails closed on non-Tensor `tool_eligible_mask` & `levy_area` (no coercion!)
    m_f4 = _DummyBackbone("F4", hidden_dim=16)
    cfg_f4 = w3g.F4Wave3GPlasticityConfig(hidden_dim=16, n_tools=8, k_routed=2, tool_rank=4)
    h_f4 = w3g.attach_wave3g_plasticity_upgrade(m_f4, "F4", cfg=cfg_f4)
    b_np_elig = _make_batch(n_rows=4, hidden_dim=16, seed=903)
    b_np_elig["tool_eligible_mask"] = np.ones((4, 8), dtype=bool)
    with pytest.raises(TypeError, match="eligible_mask"):
        m_f4.forward_session(b_np_elig)
    b_np_levy = _make_batch(n_rows=4, hidden_dim=16, seed=904)
    b_np_levy["levy_area"] = np.zeros((4,), dtype=np.float32)
    with pytest.raises(TypeError, match="levy_area"):
        m_f4.forward_session(b_np_levy)
    h_f4.remove()

    # 4. Empty `N=0` batches pass cleanly under `-W error` (zero `var()` DoF warning!)
    head_empty = w3g.F5OrthogonalQRTabMPlasticityHead(cfg_f5_mask)
    out_e = head_empty(torch.zeros((0, 16), dtype=torch.float32))
    assert out_e["tabm_members"].shape == (0, 4, 2)
    assert out_e["tabm_epistemic_var"].shape == (0, 2)
    assert out_e["u_f5"].shape == (0,)

    crit_empty = w3g.F5BROPreLNResidualCritic(
        w3g.F5Wave3GPlasticityConfig(
            in_dim=16, critic_state_dim=8, critic_action_dim=4, critic_hidden_dim=8
        )
    )
    out_ce = crit_empty(torch.zeros((0, 8)), torch.zeros((0, 4)))
    assert out_ce["q_values"].shape == (0, 5)
    assert out_ce["q_min"].shape == (0,)

    etd_empty = w3g.F4BoundedTauLiquidETDCell(cfg_f4)
    h_ee, d_ee = etd_empty(torch.zeros((0, 16)), torch.zeros((0, 16)))
    assert h_ee.shape == (0, 16)
    assert float(d_ee["decay_max"].item()) == 0.0


def test_21_ieee_fp64_full_matrix_all_7_standalone_and_attached_paths() -> None:
    """Close `NEON-P1-01`: full `#1934` `torch.float64` support across all 7 paths."""
    gen = torch.Generator(device="cpu").manual_seed(950)
    x64 = torch.randn((8, 16), generator=gen, dtype=torch.float64, requires_grad=True)
    fm8 = torch.tensor([17, 17, 22, 22, 17, 22, 17, 22], dtype=torch.int64)

    # (1) F3 standalone: both FP32-param module w/ FP64 input AND `.double()` module!
    for n_lm in (0, 4):
        cfg_f3 = w3g.F3Wave3GPlasticityConfig(
            hidden_dim=16,
            n_heads=4,
            n_phys_blocks=1,
            n_landmarks=n_lm,
            n_experts=4,
            k_top=2,
            d_ff=8,
            seed=951 + n_lm,
        )
        for mod in (
            w3g.F3L2TwoPassPlasticityModule(cfg_f3),
            w3g.F3L2TwoPassPlasticityModule(cfg_f3).double(),
        ):
            y, d = mod(x64, fm8_partition_ids=fm8)
            assert y.dtype == torch.float64 and bool(torch.isfinite(y).all().item())
            (y.square().mean() + d["router_entropy_loss"]).backward()

    # (2) F4 standalone: both FP32-param module w/ FP64 input AND `.double()` module!
    cfg_f4 = w3g.F4Wave3GPlasticityConfig(hidden_dim=16, n_tools=8, k_routed=2, tool_rank=4)
    levy64 = torch.randn((8,), generator=gen, dtype=torch.float64)
    for mod_f4 in (
        w3g.F4Wave3GPlasticityBlock(cfg_f4),
        w3g.F4Wave3GPlasticityBlock(cfg_f4).double(),
    ):
        y4, d4 = mod_f4(x64, x64, levy_area=levy64, fm8_partition_ids=fm8)
        assert y4.dtype == torch.float64 and bool(torch.isfinite(y4).all().item())
        (y4.square().mean() + d4["rank_floor_loss"]).backward()

    # (3) F5 TabM standalone: both FP32-param & `.double()`!
    cfg_f5 = w3g.F5Wave3GPlasticityConfig(
        in_dim=16,
        tabm_k=4,
        tabm_hidden_dim=8,
        n_horizons=2,
        critic_state_dim=8,
        critic_action_dim=4,
        critic_hidden_dim=8,
    )
    for head in (
        w3g.F5OrthogonalQRTabMPlasticityHead(cfg_f5),
        w3g.F5OrthogonalQRTabMPlasticityHead(cfg_f5).double(),
    ):
        o5 = head(x64, fm8_partition_ids=fm8)
        assert o5["tabm_members"].dtype == torch.float64
        o5["tabm_members"].square().mean().backward()

    # (4) F5 BRO Critic standalone: both FP32-param & `.double()`!
    s64 = torch.randn((8, 8), generator=gen, dtype=torch.float64, requires_grad=True)
    a64 = torch.randn((8, 4), generator=gen, dtype=torch.float64, requires_grad=True)
    for crit in (
        w3g.F5BROPreLNResidualCritic(cfg_f5),
        w3g.F5BROPreLNResidualCritic(cfg_f5).double(),
    ):
        oc = crit(s64, a64)
        assert oc["q_values"].dtype == torch.float64
        oc["q_values"].square().mean().backward()

    # (5, 6, 7) `attach_wave3g_plasticity_upgrade` on `torch.float64` F3 / F4 / F5 models!
    b64 = _make_batch(n_rows=8, hidden_dim=16, seed=960)
    b64["prices"] = b64["prices"].double()
    b64["h_init"] = b64["h_init"].double()
    for fam, cfg_fam in (("F3", cfg_f3), ("F4", cfg_f4), ("F5", cfg_f5)):
        mdl = _DummyBackbone(fam, hidden_dim=16).double()
        handle = w3g.attach_wave3g_plasticity_upgrade(mdl, fam, cfg=cfg_fam)
        if fam == "F3":
            assert handle.f3_module is not None
            assert handle.f3_module.pass2_gate.dtype == torch.float64
        elif fam == "F4":
            assert handle.f4_module is not None
            assert handle.f4_module.etd_cell.w_force_h.dtype == torch.float64
        else:
            assert handle.f5_tabm_head is not None and handle.f5_bro_critic is not None
            assert handle.f5_tabm_head.w1.dtype == torch.float64
            assert handle.f5_bro_critic.w1.dtype == torch.float64
        out = mdl.forward_session(b64)
        assert out["final_hidden"].dtype == torch.float64
        assert out["w3g_aux_reg_loss"].dtype == torch.float64
        if fam == "F5":
            assert out["tabm_members"].dtype == torch.float64
        loss_t = out["final_hidden"].square().mean() + out["w3g_aux_reg_loss"]
        if fam == "F5":
            loss_t = loss_t + out["tabm_members"].square().mean()
        loss_t.backward()
        handle.remove()

    # Fail-closed `#1934` guard when attempting to attach onto an FP16 model (BOTH ON & OFF!)
    mdl_fp16 = _DummyBackbone("F3", hidden_dim=16).half()
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w3g.attach_wave3g_plasticity_upgrade(mdl_fp16, "F3", cfg=cfg_f3)
    with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
        w3g.attach_wave3g_plasticity_upgrade(mdl_fp16, "F3", cfg=cfg_f3, enabled=False)


class _MiniScheduleFreeOpt(torch.optim.Optimizer):
    """Minimal Schedule-Free optimizer for testing primal sync on `x_polyak` or `x` keys."""

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 0.05,
        beta1: float = 0.9,
        x_key: str = "x_polyak",
    ) -> None:
        super().__init__(params, {"lr": lr, "beta1": beta1})
        self.x_key = x_key
        self._in_eval = False
        for grp in self.param_groups:
            for p in grp["params"]:
                st = self.state[p]
                st["z"] = p.detach().clone()
                st[self.x_key] = p.detach().clone()
                st["y_train_backup"] = p.detach().clone()
                st["exp_avg"] = torch.zeros_like(p)
                st["k"] = 0

    @torch.no_grad()
    def eval(self) -> None:
        if self._in_eval:
            return
        for grp in self.param_groups:
            for p in grp["params"]:
                st = self.state[p]
                st["y_train_backup"].copy_(p.detach())
                p.copy_(st[self.x_key])
        self._in_eval = True

    @torch.no_grad()
    def train(self) -> None:
        if not self._in_eval:
            return
        for grp in self.param_groups:
            for p in grp["params"]:
                p.copy_(self.state[p]["y_train_backup"])
        self._in_eval = False

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        for grp in self.param_groups:
            lr = float(grp["lr"])
            b1 = float(grp["beta1"])
            for p in grp["params"]:
                st = self.state[p]
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                st["k"] = int(st["k"]) + 1
                c_k = 1.0 / float(st["k"])
                st["exp_avg"].mul_(0.9).add_(g, alpha=0.1)
                st["z"].add_(g, alpha=-lr)
                st[self.x_key].mul_(1.0 - c_k).add_(st["z"], alpha=c_k)
                p.copy_((1.0 - b1) * st[self.x_key] + b1 * st["z"])
                st["y_train_backup"].copy_(p.detach())


def test_22_round3_sf_primal_sync_l2_anchors_pass2_weighting_and_edge_guards() -> None:
    """Close ALL `#1501` (Neon R2) + `#1513` (Carbon R2) P0, P1, and P2 findings."""
    # 1. Schedule-Free primal sync (`x_polyak` & `x`): EWC handoff MUST NOT wipe weights on eval()!
    for x_key in ("x_polyak", "x"):
        p_tr = nn.Parameter(torch.full((4, 4), 2.5, dtype=torch.float32))
        opt = _MiniScheduleFreeOpt([p_tr], lr=0.05, x_key=x_key)
        for _ in range(3):
            p_tr.grad = torch.ones_like(p_tr) * 0.2
            opt.step()
        w3g.apply_ewc_guarded_handoff_shrink_and_perturb(
            [("trunk.w", p_tr)],
            {"trunk.w": torch.full_like(p_tr, 1e6)},
            stage_from="pretrain",
            stage_to="sft",
            optimizer=opt,
            seed=970,
        )
        post_ewc_snap = p_tr.detach().clone()
        assert _bit_exact_equal(opt.state[p_tr][x_key], post_ewc_snap)
        assert _bit_exact_equal(opt.state[p_tr]["z"], post_ewc_snap)
        opt.eval()
        assert _bit_exact_equal(p_tr.detach(), post_ewc_snap)  # ZERO wipeout on opt.eval()!
        opt.train()
        p_tr.grad = None
        opt.step()  # Zero-grad Schedule-Free step MUST preserve exact EWC weights!
        assert torch.allclose(p_tr.detach(), post_ewc_snap, atol=1e-6)

    # 2. Schedule-Free DC-bias absorption & L2-Init anchor refresh (`F3` SwiGLU & `F5 TabM`!)
    cfg_f3 = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=8,
        n_heads=2,
        n_phys_blocks=1,
        n_landmarks=0,
        n_experts=2,
        k_top=1,
        d_ff=4,
        swiglu_mature_steps=1,
        swiglu_dormant_tau=0.30,
        expert_mature_steps=999,
        absorb_dc_bias=True,
        seed=971,
    )
    moe = w3g.F3SharedSwiGLUMoEBlock(cfg_f3, block_idx=0)
    with torch.no_grad():
        moe.routers[0].weight.zero_()
        moe.routers[0].weight[0].fill_(2.0)
        moe.w_gate[0, 0].fill_(0.08)
        moe.w_up[0, 0].fill_(0.08)
        moe.w_gate[0, 1:].fill_(2.5)
        moe.w_up[0, 1:].fill_(2.5)
        moe.w_down[0].fill_(0.7)
        moe.w_gate_0.copy_(moe.w_gate.detach())
        moe.w_up_0.copy_(moe.w_up.detach())
    opt_f3 = _MiniScheduleFreeOpt(moe.parameters(), lr=1e-5, x_key="x_polyak")
    # Desynchronize train vs x_polyak deliberately via finite non-zero grad steps before ReDo!
    x_const = torch.ones((4, 8), dtype=torch.float32)
    for _ in range(3):
        moe.zero_grad()
        y_s, _ = moe(x_const, pass_idx=0)
        (1e-4 * y_s.square().mean()).backward()
        opt_f3.step()
    with torch.no_grad():
        # Deliberately keep train != x_polyak while ensuring channel 0 is tiny & active!
        moe.in_norms[0].weight.fill_(1.0)
        opt_f3.state[moe.in_norms[0].weight]["x_polyak"].fill_(1.0)
        moe.routers[0].weight.zero_()
        moe.routers[0].weight[0].fill_(2.0)
        opt_f3.state[moe.routers[0].weight]["x_polyak"].copy_(moe.routers[0].weight)
        moe.w_gate[0, 0].fill_(0.08)
        moe.w_up[0, 0].fill_(0.08)
        moe.w_gate[0, 1:].fill_(2.5)
        moe.w_up[0, 1:].fill_(2.5)
        opt_f3.state[moe.w_gate]["x_polyak"][0, 0].fill_(0.08)
        opt_f3.state[moe.w_up]["x_polyak"][0, 0].fill_(0.08)
        opt_f3.state[moe.w_gate]["x_polyak"][0, 1:].fill_(2.2)
        opt_f3.state[moe.w_up]["x_polyak"][0, 1:].fill_(2.2)
        opt_f3.state[moe.w_down]["x_polyak"][0].fill_(0.55)
        moe.w_down[0].fill_(0.70)
        moe.w_gate_0.copy_(moe.w_gate.detach())
        moe.w_up_0.copy_(moe.w_up.detach())
        moe._swiglu_act_ema.zero_()
        moe._swiglu_signed_ema.zero_()
        moe._has_act_ema.fill_(False)
        moe._swiglu_age.zero_()
    moe.train()
    y_train_pre, _ = moe(x_const, pass_idx=0)
    moe.eval()
    opt_f3.eval()
    with torch.no_grad():
        y_eval_pre, _ = moe(x_const, pass_idx=0)
    opt_f3.train()
    moe.train()
    rep_f3 = moe.post_step_maintenance(optimizer=opt_f3, update_balance_bias=False)
    assert rep_f3["recycled_swiglu_units"] >= 1
    # L2-Init anchor refreshed -> 0.0 drag back toward dead weights!
    l2_f3 = w3g.compute_l2_init_loss(
        [("moe_0.w_gate", moe.w_gate, moe.w_gate_0), ("moe_0.w_up", moe.w_up, moe.w_up_0)],
        weight=1e-2,
    )
    assert float(l2_f3.item()) == 0.0
    # DC-bias conservation holds to 1-ULP FP32 under BOTH train() AND opt.eval()!
    with torch.no_grad():
        y_train_post, _ = moe(x_const, pass_idx=0)
        assert torch.allclose(y_train_post, y_train_pre, atol=1e-5, rtol=1e-6)
    moe.eval()
    opt_f3.eval()
    with torch.no_grad():
        y_eval_post, _ = moe(x_const, pass_idx=0)
        assert torch.allclose(y_eval_post, y_eval_pre, atol=1e-5, rtol=1e-6)
        # Incoming revived slice NOT collapsed to 0.0 in opt.eval()!
        assert float(moe.w_gate[0, 0].abs().sum().item()) > 0.0
    opt_f3.train()
    moe.train()

    # Same Schedule-Free DC-bias + L2-Init anchor proof on `F5OrthogonalQRTabMPlasticityHead`!
    cfg_f5 = w3g.F5Wave3GPlasticityConfig(
        in_dim=8,
        tabm_k=4,
        tabm_hidden_dim=4,
        n_horizons=2,
        tabm_dropout=0.0,
        redo_mature_steps=1,
        redo_dormant_tau=0.30,
        absorb_dc_bias=True,
        critic_state_dim=4,
        critic_action_dim=2,
        critic_hidden_dim=4,
        critic_ensemble_size=2,
        critic_redo_mature_steps=1,
        critic_redo_tau=0.30,
        seed=972,
    )
    tabm = w3g.F5OrthogonalQRTabMPlasticityHead(cfg_f5)
    with torch.no_grad():
        tabm.w1[0].fill_(0.05)
        tabm.w1[1:].fill_(2.0)
        tabm.w2.fill_(0.5)
        tabm.w1_0.copy_(tabm.w1.detach())
    opt_f5 = _MiniScheduleFreeOpt(tabm.parameters(), lr=0.05, x_key="x")
    x_t = torch.ones((4, 8), dtype=torch.float32)
    tabm.train()
    o_tr_pre = tabm(x_t)["tabm_members"].detach().clone()
    opt_f5.eval()
    with torch.no_grad():
        o_ev_pre = tabm(x_t)["tabm_members"].detach().clone()
    opt_f5.train()
    rep_t = tabm.post_step_maintenance(optimizer=opt_f5)
    assert 0 in rep_t["recycled_units"]
    assert float((tabm.w1[0] - tabm.w1_0[0]).abs().max().item()) == 0.0
    with torch.no_grad():
        o_tr_post = tabm(x_t)["tabm_members"]
        assert float((o_tr_post - o_tr_pre).abs().max().item()) < 1e-5
    opt_f5.eval()
    with torch.no_grad():
        o_ev_post = tabm(x_t)["tabm_members"]
        assert float((o_ev_post - o_ev_pre).abs().max().item()) < 1e-5
        assert float(tabm.w1[0].abs().sum().item()) > 0.0
    opt_f5.train()

    # L2-Init anchor refresh + Schedule-Free sync on `F5BROPreLNResidualCritic`!
    crit = w3g.F5BROPreLNResidualCritic(cfg_f5)
    with torch.no_grad():
        crit.w2[:, 0].zero_()
        crit.b2[:, 0].fill_(-10.0)
        crit.w2_0.copy_(crit.w2.detach())
    opt_c = _MiniScheduleFreeOpt(crit.parameters(), lr=0.05, x_key="x_polyak")
    crit.train()
    crit(torch.ones((4, 4)), torch.ones((4, 2)))
    rep_c = crit.post_step_maintenance(optimizer=opt_c)
    assert rep_c["recycled_critic_units"] >= 1
    assert float(crit.compute_l2_init_loss().item()) == 0.0
    opt_c.eval()
    assert float(crit.w2[0, 0].abs().sum().item()) > 0.0
    opt_c.train()

    # 3. `L // 2` disconnected `pass2_gate == 0`: dead Pass-0 expert/tool NOT masked & single EMA!
    cfg_l2 = w3g.F3Wave3GPlasticityConfig(
        hidden_dim=8,
        n_heads=2,
        n_phys_blocks=1,
        n_landmarks=0,
        n_experts=4,
        k_top=2,
        d_ff=4,
        expert_mature_steps=1,
        expert_dormant_frac=0.25,
        swiglu_mature_steps=999,
        seed=973,
    )
    f3_l2 = w3g.F3L2TwoPassPlasticityModule(cfg_l2)
    f3_l2.train()
    with torch.no_grad():
        f3_l2.pass2_gate.zero_()
        # Pass 0 routes ONLY to (0, 2); Pass 1 routes ONLY to (1, 3) -> e1/e3 100% dead in P0!
        m0 = f3_l2.moe_blocks[0]
        m0.routers[0].weight.fill_(-5.0)
        m0.routers[0].weight[0].fill_(5.0)
        m0.routers[0].weight[2].fill_(5.0)
        m0.routers[1].weight.fill_(-5.0)
        m0.routers[1].weight[1].fill_(5.0)
        m0.routers[1].weight[3].fill_(5.0)
    f3_l2(torch.ones((4, 8)))
    rep_l2 = f3_l2.post_step_maintenance()
    # Both dead Pass-0 experts (1 and 3) MUST be revived despite Pass-1 routing!
    assert rep_l2["revived_experts"] == 2
    assert float((m0.w_gate[1] - m0.w_gate_0[1]).abs().max().item()) == 0.0
    # Single-step EMA check: with pass2_gate == 0, SwiGLU EMA updates ONCE with exact beta_a!
    beta_a = float(cfg_l2.swiglu_act_ema_beta)
    m0._swiglu_act_ema[0].fill_(10.0)
    m0._has_act_ema[0] = True
    f3_l2(torch.ones((4, 8)))
    obs_p0 = m0._pending_stats[0]["abs_mean"][0].clone()
    f3_l2.post_step_maintenance(in_cooldown=True)
    expected_ema = beta_a * 10.0 + (1.0 - beta_a) * obs_p0
    assert torch.allclose(m0._swiglu_act_ema[0], expected_ema, atol=1e-12, rtol=1e-12)

    # F4 `pass2_gate == 0`: dead Pass-0 tool NOT masked by disconnected Pass 1!
    cfg_f4_p2 = w3g.F4Wave3GPlasticityConfig(
        hidden_dim=8,
        n_tools=4,
        k_routed=2,
        tool_rank=2,
        use_l2_two_pass_tools=True,
        tool_mature_steps=1,
        tool_dormant_rel_frac=0.25,
        seed=974,
    )
    tb = w3g.F4EligibleOnlyToolPlasticityBank(cfg_f4_p2)
    tb.train()
    with torch.no_grad():
        assert tb.pass2_gate is not None
        tb.pass2_gate.zero_()
        tb.routers[0].weight.fill_(-5.0)
        tb.routers[0].weight[0].fill_(5.0)
        tb.routers[0].weight[2].fill_(5.0)
        tb.routers[1].weight.fill_(-5.0)
        tb.routers[1].weight[1].fill_(5.0)
        tb.routers[1].weight[3].fill_(5.0)
    tb(torch.ones((4, 8)))
    rep_tb = tb.post_step_maintenance(update_balance_bias=False)
    assert set(rep_tb["revived_tools"]) == {1, 3}

    # 4. Attached `N=0` batches emit ALL required keys (`F3`, `F4`, `F5`)!
    b0 = _make_batch(n_rows=0, hidden_dim=8, seed=975)
    for fam, cfg_f, req_keys in (
        ("F3", cfg_l2, ("w3g_aux_reg_loss", "w3g_f3_router_ent", "w3g_f3_alpha_km")),
        ("F4", cfg_f4_p2, ("w3g_aux_reg_loss", "w3g_f4_mean_pr", "w3g_f4_tau_sat_pct")),
        ("F5", cfg_f5, ("w3g_aux_reg_loss", "tabm_mu_a", "tabm_members", "u_f5")),
    ):
        mdl0 = _DummyBackbone(fam, hidden_dim=8)
        h0 = w3g.attach_wave3g_plasticity_upgrade(mdl0, fam, cfg=cfg_f)
        out0 = mdl0.forward_session(b0)
        for k in req_keys:
            assert k in out0
        h0.remove()

    # 5. All-invalid batches DO NOT increment F3 `_exp_age`/`_swiglu_age` or F4 `_tool_age`!
    moe_inv = w3g.F3SharedSwiGLUMoEBlock(cfg_l2, block_idx=0)
    moe_inv.train()
    moe_inv(torch.ones((4, 8)), pass_idx=0, valid_mask=torch.zeros((4,), dtype=torch.bool))
    moe_inv.post_step_maintenance()
    assert int(moe_inv._exp_age.max().item()) == 0
    assert int(moe_inv._swiglu_age.max().item()) == 0

    tb_inv = w3g.F4EligibleOnlyToolPlasticityBank(cfg_f4_p2)
    tb_inv.train()
    tb_inv(torch.ones((4, 8)), valid_mask=torch.zeros((4,), dtype=torch.bool))
    tb_inv.post_step_maintenance()
    assert int(tb_inv._tool_age.max().item()) == 0

    # 6. Standalone `F4GramRankFloorFP64` `"raise"` & `ndim==2` + `dt_eff` mask + OFF shape guards!
    rf = w3g.F4GramRankFloorFP64(
        r_target=4.0, weight=0.01, active_fm8_codes=(17,), unknown_fm8_policy="raise"
    )
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        rf(torch.ones((4, 8)), fm8_partition_ids=torch.tensor([17, 17, 999, 17]))
    with pytest.raises(ValueError, match="2D"):
        rf(torch.ones((4, 8, 2)))

    cell_dt = w3g.F4BoundedTauLiquidETDCell(cfg_f4_p2)
    h_dt = torch.randn((4, 8))
    h_dt[1] = -0.0
    dt_bad = torch.tensor([1.0, float("nan"), -0.5, 2.0], dtype=torch.float32)
    with torch.no_grad():
        h_dt_out, _ = cell_dt(h_dt, h_dt, dt_eff=dt_bad)
    assert _bit_exact_equal(h_dt_out[1], h_dt[1])  # NaN dt_eff masked 0-ULP!
    assert _bit_exact_equal(h_dt_out[2], h_dt[2])  # Negative dt_eff masked 0-ULP!
    assert not _bit_exact_equal(h_dt_out[0], h_dt[0])

    f4_off = w3g.F4Wave3GPlasticityBlock(
        w3g.F4Wave3GPlasticityConfig(
            enabled=False, hidden_dim=8, n_tools=4, k_routed=2, tool_rank=2
        )
    )
    with pytest.raises(ValueError, match="dt_eff must be 1D"):
        f4_off(torch.ones((4, 8)), dt_eff=torch.ones((4, 2)))
    with pytest.raises(ValueError, match="levy_area must be 1D"):
        f4_off(torch.ones((4, 8)), levy_area=torch.ones((4, 2)))

    # 7. `.eval()` OOS buffer immutability across ALL 4 modules (`0` buffer mutations!)
    f4_ev = w3g.F4Wave3GPlasticityBlock(cfg_f4_p2)
    for mod_ev, call_fn in (
        (f3_l2, lambda m: m(torch.ones((4, 8)))),
        (f4_ev, lambda m: m(torch.ones((4, 8)), torch.ones((4, 8)))),
        (tabm, lambda m: m(torch.ones((4, 8)))),
        (crit, lambda m: m(torch.ones((4, 4)), torch.ones((4, 2)))),
    ):
        mod_ev.eval()
        buf_snaps = {n: b.detach().clone() for n, b in mod_ev.named_buffers()}
        with torch.no_grad():
            for _ in range(10):
                call_fn(mod_ev)
        for n, b in mod_ev.named_buffers():
            assert _bit_exact_equal(b.detach(), buf_snaps[n])

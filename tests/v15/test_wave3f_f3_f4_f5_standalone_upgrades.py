#!/usr/bin/env python3
"""Comprehensive CPU-only verification & deterministic Hypothesis test suite for
`wave3f_f3_f4_f5_standalone_upgrades.py` (`F3`, `F4`, `F5` standalone Wave 3F upgrades).

Verifies:
  - Strict `0-ULP` reversible OFF (`enabled=False` -> `0` params, `0` buffers, `0` RNG draws)
    and `.remove()` exact restoration across BOTH Mode 1 (`w3d_handle=None`) & Mode 2
    (wrapping frozen Wave 3D packs) on `F3`, `F4`, and `F5`.
  - Strict standalone family isolation (`#419`), double-attach fail-closed, `#1934` IEEE FP32/FP64
    enforcement, bool mask hygiene, and `0` bare `assert`s in module AST.
  - `F3` vol-scaled RLS (`rls_ridge=8.0, gamma_rls=0.05, lambda in [0.92, 0.995]`), causal
    `alpha_rls in {0.0, 0.5, 1.0}` isolated replay, and non-mutating z-loss stability diagnostic.
  - `F4` `k_loops=1`, `use_triton` CPU-safe fallback, `router_lr_scale=0.50`, `u^F4=log(1+v_tool)`,
    single owner of `dt_eff` vol clock (zero `sqrt(dt) * sigma` double-scaling), and FM-8-isolated
    FP64 `F4GramRankFloorRegularizer`.
  - `F5` fixed `0.85*mse_mem + 0.15*mse_mu` TabM loss + controlled ablation flag + exact
    `mse_mem == mse_mu + member_dispersion_var` identity, `0.05/sqrt(H)` `w2` init, `Dropout(0.20)`
    (`0-ULP` eval parity), `tabm_head.w1` moved OFF `10x` Muon -> AdamW `WD=0.03`, native
    epistemic variance/consensus, and strictly causal (`mat_day < cur_day`) `1/sigma^2` EB
    amplitude calibration (`0.0` RankIC drift, FM-8 isolated, scale invariant).
  - 4 deterministic `Hypothesis` property-based suites (`derandomize=True, database=None`).
"""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

w3d_f3 = importlib.import_module("mars_titan.v15.families.wave3d_f3_arch_learning_pieces")
w3d_f4 = importlib.import_module("mars_titan.v15.families.wave3d_f4_arch_learning_pieces")
w3d_f5 = importlib.import_module("mars_titan.v15.families.wave3d_f5_arch_learning_pieces")
w3f = importlib.import_module("mars_titan.v15.families.wave3f_f3_f4_f5_standalone_upgrades")


def _bit_exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    if a.dtype == torch.float64:
        return bool(torch.equal(a.view(torch.int64), b.view(torch.int64)))
    return bool(torch.equal(a, b))


class _DummyBackbone(nn.Module):
    """Minimal deterministic FP32 standalone backbone exposing `forward_session` & `core`."""

    def __init__(self, family: str, hidden_dim: int = 32, in_prices: int = 16) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(in_prices, hidden_dim, dtype=torch.float32)
        self.core = nn.Module()
        self.core.hidden_dim = int(hidden_dim)
        self.core.fusion_norm = nn.LayerNorm(hidden_dim, dtype=torch.float32)
        self.core.trunk_ffn = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)

    def forward_session(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        px = batch["prices"]
        h0 = self.proj(px)
        h1 = self.core.fusion_norm(h0)
        h2 = h1 + 0.1 * torch.tanh(self.core.trunk_ffn(h1))
        vm = batch.get("valid_mask")
        if isinstance(vm, torch.Tensor):
            h_in = batch.get("h_init", h0)
            h2 = torch.where(vm.unsqueeze(-1), h2, h_in)
        return {"final_hidden": h2, "hidden": h2}


def _make_session_batch(
    n_rows: int = 16,
    hidden_dim: int = 32,
    ch_a_dim: int = 15,
    *,
    seed: int = 123,
    include_neg_zero_inactive: bool = False,
    dt_days: float = 1.0,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    prices = torch.randn((n_rows, 16), generator=gen, dtype=torch.float32) * 0.2
    h_init = torch.randn((n_rows, hidden_dim), generator=gen, dtype=torch.float32) * 0.3
    ctx = torch.randn((n_rows, 12), generator=gen, dtype=torch.float32) * 0.2
    adv = torch.exp(torch.randn((n_rows,), generator=gen, dtype=torch.float32) + 14.0)
    sig = torch.linspace(0.010, 0.040, n_rows, dtype=torch.float32)
    ch_a = torch.randn((n_rows, ch_a_dim), generator=gen, dtype=torch.float32) * 0.2
    fm8 = torch.tensor(
        [17 if i % 2 == 0 else 22 for i in range(n_rows)],
        dtype=torch.int64,
    )
    vm = torch.ones((n_rows,), dtype=torch.bool)
    if include_neg_zero_inactive and n_rows >= 4:
        vm[-1] = False
        vm[-2] = False
        h_init[-1] = -0.0
        h_init[-2] = -0.0
    return {
        "prices": prices,
        "h_init": h_init,
        "context": ctx,
        "adv_usd": adv,
        "sigma_o2o": sig,
        "dds_sigma": sig,
        "channel_a_features": ch_a,
        "fm8_partition_ids": fm8,
        "valid_mask": vm,
        "session_dt_days": dt_days,
    }


def _spearman_rank_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = torch.argsort(torch.argsort(a.to(torch.float64))).to(torch.float64)
    rb = torch.argsort(torch.argsort(b.to(torch.float64))).to(torch.float64)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = torch.sqrt(ra.square().sum() * rb.square().sum()).clamp_min(1e-18)
    return float((ra * rb).sum() / denom)


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Standalone Isolation (`#419`), & `#1934` IEEE FP32/FP64
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_zero_bare_asserts_and_zero_cross_family_imports() -> None:
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3f_f3_f4_f5_standalone_upgrades.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if len(asserts) != 0:
        pytest.fail(f"Found forbidden bare assert statements: {len(asserts)}")
    raw_txt = src_path.read_text(encoding="utf-8")
    for forbidden in ("wave3d_f1", "wave3d_f2"):
        if forbidden in raw_txt:
            pytest.fail(f"Forbidden cross-family reference found: {forbidden}")


def test_02_standalone_family_validation_and_cross_family_rejections() -> None:
    for fam in ("F3", "F4", "F5", " f3 ", "f4", "f5"):
        assert w3f.validate_wave3f_f345_family(fam) in ("F3", "F4", "F5")
    for bad in ("F1", "F2", "F3+F4", "ensemble", "", "ALL"):
        with pytest.raises(ValueError, match="STANDALONE_FAMILY_VIOLATION"):
            w3f.validate_wave3f_f345_family(bad)

    m_f1 = _DummyBackbone("F1", hidden_dim=32)
    with pytest.raises(ValueError, match="CROSS_FAMILY_TARGET_VIOLATION"):
        w3f.attach_wave3f_family_upgrade(m_f1, "F3", enabled=False)

    m_f3 = _DummyBackbone("F3", hidden_dim=32)
    with pytest.raises(TypeError, match="CONFIG_FAMILY_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m_f3, "F3", cfg=w3f.F4Wave3FConfig(hidden_dim=32))

    fake_handle = SimpleNamespace(family="F4", w3d_module=None)
    with pytest.raises(ValueError, match="CROSS_FAMILY_HANDLE_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m_f3, "F3", w3d_handle=fake_handle, enabled=False)


def test_03_strict_ieee_fp32_fp64_and_bool_mask_rejections() -> None:
    for bad_dt in (torch.float16, torch.bfloat16):
        x = torch.randn((8,), dtype=bad_dt)
        y = torch.randn((8,), dtype=bad_dt)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w3f.compute_f3_vol_scaled_residual(x, y)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w3f.compute_f4_tool_uncertainty_u(x)
        rf_off = w3f.F4GramRankFloorRegularizer(w3f.F4GramRankFloorConfig(enabled=False))
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            rf_off(torch.randn((8, 16), dtype=bad_dt))
        eb_off = w3f.F5CausalEBAmplitudeCalibrator(w3f.F5CausalEBConfig(enabled=False))
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            eb_off.predict(x)
        tabm_off = w3f.F5Wave3FRegularizedTabMHead(enabled=False, in_dim=16)
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            tabm_off(torch.randn((8, 16), dtype=bad_dt))
        with pytest.raises(ValueError, match="STRICT_IEEE_FP32_FP64_VIOLATION"):
            w3f.compute_f5_tabm_channel_a_loss(
                torch.randn((8, 4, 1), dtype=bad_dt), torch.randn((8, 1), dtype=bad_dt)
            )

    with pytest.raises(ValueError, match="MASK_MUST_BE_BOOL"):
        w3f.compute_f3_vol_scaled_residual(
            torch.randn(8),
            torch.randn(8),
            valid_mask=torch.ones(8, dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="MASK_MUST_BE_BOOL"):
        w3f.compute_f4_tool_uncertainty_u(
            torch.rand(8), valid_mask=torch.ones(8, dtype=torch.int64)
        )


# ---------------------------------------------------------------------------
# 2. Strict `0-ULP` OFF & Attach-Then-Remove Reversibility (`F3`, `F4`, `F5`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["F3", "F4", "F5"])
def test_04_zero_ulp_off_zero_params_zero_buffers_zero_rng_all_families(
    family: str,
) -> None:
    torch.manual_seed(77)
    model = _DummyBackbone(family, hidden_dim=32)
    model.eval()
    batch = _make_session_batch(12, hidden_dim=32, ch_a_dim=15, include_neg_zero_inactive=True)
    with torch.no_grad():
        ref_out = model.forward_session(batch)["final_hidden"].clone()

    n_params_before = sum(p.numel() for p in model.parameters())
    n_bufs_before = sum(b.numel() for b in model.buffers())
    submods_before = set(model._modules.keys())
    rng_before = torch.get_rng_state().clone()

    handle = w3f.attach_wave3f_family_upgrade(model, family, enabled=False)

    assert handle.enabled is False
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert sum(p.numel() for p in model.parameters()) == n_params_before
    assert sum(b.numel() for b in model.buffers()) == n_bufs_before
    assert set(model._modules.keys()) == submods_before
    assert handle.get_param_groups(base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0) == []

    with torch.no_grad():
        off_out = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(off_out, ref_out)
    handle.reset_memory()
    handle.post_step_maintenance()
    handle.remove()

    # Standalone sub-modules also enforce 0-param, 0-buffer, 0-RNG OFF!
    rng_m = torch.get_rng_state().clone()
    rf_off = w3f.F4GramRankFloorRegularizer(w3f.F4GramRankFloorConfig(enabled=False))
    eb_off = w3f.F5CausalEBAmplitudeCalibrator(w3f.F5CausalEBConfig(enabled=False))
    tabm_off = w3f.F5Wave3FRegularizedTabMHead(enabled=False, in_dim=32)
    assert torch.equal(torch.get_rng_state(), rng_m)
    for mod in (rf_off, eb_off, tabm_off):
        assert sum(p.numel() for p in mod.parameters()) == 0
        assert sum(b.numel() for b in mod.buffers()) == 0


@pytest.mark.parametrize("family", ["F3", "F4", "F5"])
def test_05_attach_then_remove_exact_zero_ulp_reversibility_and_double_attach_guard(
    family: str,
) -> None:
    torch.manual_seed(91)
    model = _DummyBackbone(family, hidden_dim=32)
    model.eval()
    batch = _make_session_batch(12, hidden_dim=32, ch_a_dim=15, include_neg_zero_inactive=True)
    with torch.no_grad():
        ref_out = model.forward_session(batch)["final_hidden"].clone()

    cfg_map = {
        "F3": w3f.F3Wave3FConfig(hidden_dim=32, rls_dim=16, n_landmarks=8, rank_floor_target=8.0),
        "F4": w3f.F4Wave3FConfig(hidden_dim=32, tool_rank=8, k_routed=4, rank_floor_target=8.0),
        "F5": w3f.F5Wave3FConfig(
            hidden_dim=32, in_ch_a_dim=15, tabm_k=8, tabm_hidden_dim=16, n_landmarks=8
        ),
    }
    handle = w3f.attach_wave3f_family_upgrade(model, family, cfg=cfg_map[family], enabled=True)
    with pytest.raises(RuntimeError, match="DOUBLE_ATTACH_FORBIDDEN"):
        w3f.attach_wave3f_family_upgrade(model, family, cfg=cfg_map[family], enabled=True)

    with torch.no_grad():
        _ = model.forward_session(batch)

    handle.remove()
    assert not hasattr(model, "_w3f_attached_family")
    with torch.no_grad():
        restored_out = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(restored_out, ref_out)

    # Clean re-attach works after `.remove()`
    h2 = w3f.attach_wave3f_family_upgrade(model, family, cfg=cfg_map[family], enabled=True)
    h2.remove()
    with torch.no_grad():
        restored_out2 = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(restored_out2, ref_out)


# ---------------------------------------------------------------------------
# 3. Standalone `F3` Wave 3F Upgrade Proofs (Vol-Scaled RLS, alpha_rls, Z-Loss)
# ---------------------------------------------------------------------------


def test_06_f3_vol_scaled_rls_alpha_ablation_and_z_loss_stability() -> None:
    torch.manual_seed(101)
    model = _DummyBackbone("F3", hidden_dim=32)
    cfg = w3f.F3Wave3FConfig(
        hidden_dim=32,
        rls_dim=16,
        n_landmarks=8,
        rls_ridge=8.0,
        gamma_rls_init=0.05,
        rls_lambda_min=0.92,
        rls_lambda_max=0.995,
        alpha_rls=1.0,
        z_loss_runner_scale=1.0,
    )
    h = w3f.attach_wave3f_family_upgrade(model, "F3", cfg=cfg, enabled=True)
    assert h.w3d_module is not None
    rls = h.w3d_module.rls
    assert abs(float(rls.config.rls_ridge) - 8.0) < 1e-12
    assert abs(float(rls.config.rls_lambda_min) - 0.92) < 1e-12
    assert abs(float(rls.config.rls_lambda_max) - 0.995) < 1e-12
    assert abs(float(rls.gamma_rls.item()) - 0.05) < 1e-6

    batch = _make_session_batch(16, hidden_dim=32, include_neg_zero_inactive=True)
    _ = model.forward_session(batch)
    origin_h = h.aux_state["last_origin_h"].clone()
    y_mat = torch.randn(16, dtype=torch.float32) * 0.04
    pred_orig = torch.randn(16, dtype=torch.float32) * 0.01

    # Causality violation rejected fail-closed!
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        h.step_matured(
            origin_h=origin_h,
            matured_y=y_mat,
            origin_pred=pred_orig,
            origin_sigma=batch["sigma_o2o"],
            valid_mask=batch["valid_mask"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            mat_day=18000,
            cur_day=18000,
        )

    # Legal strictly causal lag-2 matured update populates RLS weights!
    w_rls = h.step_matured(
        origin_h=origin_h,
        matured_y=y_mat,
        origin_pred=pred_orig,
        origin_sigma=batch["sigma_o2o"],
        valid_mask=batch["valid_mask"],
        fm8_partition_ids=batch["fm8_partition_ids"],
        mat_day=17998,
        cur_day=18000,
    )
    assert float(w_rls.abs().max().item()) > 0.0

    model.eval()
    with torch.no_grad():
        h.set_alpha_rls(1.0, reset_memory=False)
        out_a1 = model.forward_session(batch)
        h.set_alpha_rls(0.5, reset_memory=False)
        out_a05 = model.forward_session(batch)
        h.set_alpha_rls(0.0, reset_memory=False)
        out_a0 = model.forward_session(batch)

    h1 = out_a1["final_hidden"]
    h05 = out_a05["final_hidden"]
    h0 = out_a0["final_hidden"]
    # Exact alpha_rls interpolation on active rows + bit-exact -0.0 on inactive rows!
    assert torch.allclose(h05, h0 + 0.5 * (h1 - h0), atol=1e-6, rtol=1e-5)
    assert float((h1 - h0).abs().max().item()) > 1e-6
    assert float(out_a0["w3f_f3_rls_delta_norm_ratio"].item()) == 0.0
    assert _bit_exact_equal(h0[-1], batch["h_init"][-1])
    assert _bit_exact_equal(h05[-1], batch["h_init"][-1])

    # `set_alpha_rls(..., reset_memory=True)` isolates causal RLS replay!
    h.set_alpha_rls(0.5, reset_memory=True)
    assert float(rls._w_rls_fm8.abs().max().item()) == 0.0

    # Non-mutating z-loss stability diagnostic
    model.train()
    out_tr = model.forward_session(batch)
    router_ps = [
        p for n, p in h.w3d_module.named_parameters() if "router" in n.lower() and p.requires_grad
    ]
    assert len(router_ps) > 0
    for p in router_ps:
        assert p.grad is None
    main_loss = out_tr["final_hidden"].square().mean()
    z_diag = w3f.diagnose_f3_z_loss_stability(
        out_tr["w3f_f3_z_loss_raw"],
        router_ps,
        main_loss=main_loss,
        z_loss_runner_scale=1.0,
        max_grad_ratio=0.50,
    )
    for p in router_ps:
        assert p.grad is None  # Strictly non-mutating!
    assert abs(float(z_diag["effective_coeff"]) - 1e-4) < 1e-12
    assert math.isfinite(float(z_diag["z_grad_norm"]))
    assert float(z_diag["z_grad_norm"]) > 0.0
    assert math.isfinite(float(z_diag["grad_norm_ratio"]))

    # Verify exact AS6-08 optimizer param groups for F3
    groups = h.get_param_groups(base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0)
    muon_gs = [g for g in groups if g.get("use_muon", False)]
    assert len(muon_gs) == 1
    assert abs(muon_gs[0]["lr"] * muon_gs[0]["weight_decay"] - 2e-4 * 1e-2) < 1e-15
    assert muon_gs[0]["muon_lr_scale"] == 1.0
    assert muon_gs[0]["modular_duality"] is False
    h.remove()


def test_07_f3_mode2_wraps_existing_w3d_bundle_and_restores_exact_state() -> None:
    torch.manual_seed(102)
    w3d_mod = w3d_f3.F3Wave3DArchBundle(
        w3d_f3.F3Wave3DConfig(
            enabled=True,
            family="F3",
            hidden_dim=32,
            n_phys_blocks=1,
            num_loops=2,
            min_loops=2,
            n_heads=4,
            n_landmarks=8,
            d_ff=32,
            rls_dim=16,
            rls_ridge=1.0,
            rls_lambda_min=0.85,
            rls_lambda_max=0.992,
            rank_floor_target=8.0,
        )
    )
    model = _DummyBackbone("F3", hidden_dim=32)
    model.add_module("w3d_f3_core", w3d_mod)
    orig_fwd = model.forward_session

    def _w3d_wrap(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        out = orig_fwd(batch)
        h_new, d = w3d_mod(
            out["final_hidden"],
            adv_usd=batch["adv_usd"],
            valid_mask=batch["valid_mask"],
            fm8_partition_ids=batch["fm8_partition_ids"],
        )
        out["final_hidden"] = h_new
        out["w3d_aux_reg_loss"] = d["rank_floor_loss"].float() + 0.001 * d["z_loss"].float()
        return out

    model.forward_session = _w3d_wrap  # type: ignore[method-assign]
    w3d_handle = SimpleNamespace(family="F3", w3d_module=w3d_mod)

    batch = _make_session_batch(12, hidden_dim=32)
    model.eval()
    with torch.no_grad():
        pre_out = model.forward_session(batch)["final_hidden"].clone()

    h = w3f.attach_wave3f_family_upgrade(
        model,
        "F3",
        cfg=w3f.F3Wave3FConfig(hidden_dim=32, alpha_rls=0.5),
        w3d_handle=w3d_handle,
    )
    assert abs(float(w3d_mod.rls.config.rls_ridge) - 8.0) < 1e-12
    assert abs(float(w3d_mod.rls.gamma_rls.item()) - 0.05) < 1e-6
    h.remove()
    assert abs(float(w3d_mod.rls.config.rls_ridge) - 1.0) < 1e-12
    assert abs(float(w3d_mod.rls.gamma_rls.item()) - 0.5) < 1e-6
    with torch.no_grad():
        post_out = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(post_out, pre_out)


# ---------------------------------------------------------------------------
# 4. Standalone `F4` Wave 3F Upgrade Proofs (k_loops=1, router_lr=0.50, u^F4, dt_eff, Rank Floor)
# ---------------------------------------------------------------------------


def test_08_f4_kloops1_router_lr_050_u_tool_single_dt_owner_and_gram_rank_floor() -> None:
    torch.manual_seed(201)
    model = _DummyBackbone("F4", hidden_dim=32)
    cfg = w3f.F4Wave3FConfig(
        hidden_dim=32,
        tool_rank=8,
        k_routed=4,
        k_loops=1,
        use_triton=True,
        router_lr_scale=0.50,
        dt_clock_owner="ode_vol_only",
        rank_floor_target=12.0,
        rank_floor_weight=0.01,
    )
    h = w3f.attach_wave3f_family_upgrade(model, "F4", cfg=cfg, enabled=True)
    assert h.w3d_module is not None
    assert h.w3d_module.cfg.k_loops == 1
    assert h.w3d_module.inner_gate.cfg.k_loops == 1
    # On CPU, `use_triton` cleanly falls back to False
    assert h.w3d_module.cfg.use_triton is False

    # Verify `router_lr_scale=0.50` & exact AS6-08 (strictly 2D Muon!)
    groups = h.get_param_groups(base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0)
    by_name = {g["name"]: g for g in groups}
    assert "f4_routers_low_lr" in by_name
    assert abs(by_name["f4_routers_low_lr"]["lr"] - 2e-4 * 0.50) < 1e-15
    assert by_name["f4_routers_low_lr"]["weight_decay"] == 0.0
    assert by_name["f4_muon_2d"]["muon_lr_scale"] == 1.0
    assert by_name["f4_muon_2d"]["modular_duality"] is False
    assert all(p.ndim == 2 for p in by_name["f4_muon_2d"]["params"])
    assert (
        abs(by_name["f4_muon_2d"]["lr"] * by_name["f4_muon_2d"]["weight_decay"] - 2e-4 * 1e-2)
        < 1e-15
    )

    # Single owner `dt_eff` (`ode_vol_only`): `session_dt_days` 1.0 -> 4.0 has 0-ULP effect!
    model.eval()
    b_dt1 = _make_session_batch(16, hidden_dim=32, dt_days=1.0, include_neg_zero_inactive=True)
    b_dt4 = {**b_dt1, "session_dt_days": 4.0}
    with torch.no_grad():
        out1 = model.forward_session(b_dt1)
        out4 = model.forward_session(b_dt4)
    assert _bit_exact_equal(out1["final_hidden"], out4["final_hidden"])
    assert out1["w3f_f4_dt_clock_owner"] == "ode_vol_only"
    assert "w3f_f4_u_tool" in out1 and "u_f4" in out1
    assert out1["u_f4"].shape == (16,)
    assert bool((out1["u_f4"] >= 0.0).all().item())
    assert float(out1["u_f4"][-1].item()) == 0.0  # masked row zero!
    assert "w3f_f4_rank_floor_loss" in out1 and "w3f_f4_mean_pr" in out1

    # Verify live gradient flows through `F4GramRankFloorRegularizer`
    model.train()
    out_tr = model.forward_session(b_dt1)
    assert out_tr["w3f_aux_reg_loss"].requires_grad
    h.remove()

    # `calendar_dt_only`: changing `sigma_o2o` is 0-ULP while `session_dt_days` changes output!
    cfg_cal = w3f.F4Wave3FConfig(
        hidden_dim=32,
        tool_rank=8,
        k_routed=4,
        k_loops=1,
        dt_clock_owner="calendar_dt_only",
    )
    h_cal = w3f.attach_wave3f_family_upgrade(model, "F4", cfg=cfg_cal, enabled=True)
    model.eval()
    b_sig_hi = {
        **b_dt1,
        "sigma_o2o": b_dt1["sigma_o2o"] * 4.0,
        "dds_sigma": b_dt1["dds_sigma"] * 4.0,
    }
    with torch.no_grad():
        o_c1 = model.forward_session(b_dt1)["final_hidden"]
        o_c2 = model.forward_session(b_sig_hi)["final_hidden"]
        o_c4 = model.forward_session(b_dt4)["final_hidden"]
    assert _bit_exact_equal(o_c1, o_c2)
    assert not _bit_exact_equal(o_c1, o_c4)
    h_cal.remove()


def test_09_f4_gram_rank_floor_one_sided_zero_penalty_and_fm8_isolation() -> None:
    rf = w3f.F4GramRankFloorRegularizer(
        w3f.F4GramRankFloorConfig(enabled=True, r_target=8.0, weight=0.05)
    )
    # 1. High-rank orthonormal rows -> centered I_16 has exact PR == 15.0 >= 8 -> EXACT 0.0 loss!
    h_full = torch.eye(16, dtype=torch.float32, requires_grad=True)
    fm8_us = torch.full((16,), 17, dtype=torch.int64)
    loss_hi, diag_hi = rf(h_full, fm8_partition_ids=fm8_us)
    assert float(loss_hi.item()) == 0.0
    assert abs(float(diag_hi["mean_pr"].item()) - 15.0) < 1e-6
    loss_hi.backward()
    assert h_full.grad is not None and float(h_full.grad.abs().max().item()) == 0.0

    # 2. Rank-1 collapsed rows -> strictly positive loss & live finite non-zero grad!
    gen = torch.Generator(device="cpu").manual_seed(7)
    u = torch.randn((16, 1), generator=gen)
    v = torch.randn((1, 16), generator=gen)
    h_r1 = (u @ v).clone().detach().requires_grad_(True)
    loss_r1, diag_r1 = rf(h_r1, fm8_partition_ids=fm8_us)
    assert float(loss_r1.item()) > 0.0
    assert float(diag_r1["mean_pr"].item()) < 1.1
    loss_r1.backward()
    assert h_r1.grad is not None and bool(torch.isfinite(h_r1.grad).all().item())
    assert float(h_r1.grad.abs().max().item()) > 0.0

    # 3. Constant rows (`centered == 0`) -> finite grad, zero NaN!
    h_const = torch.ones((8, 16), dtype=torch.float32, requires_grad=True)
    loss_c, _ = rf(h_const, fm8_partition_ids=torch.full((8,), 17, dtype=torch.int64))
    assert math.isfinite(float(loss_c.item()))
    loss_c.backward()
    assert h_const.grad is not None and bool(torch.isfinite(h_const.grad).all().item())

    # 4. Exact 0-ULP FM-8 isolation: perturbing CN=22 rows NEVER affects US=17 gradient!
    h_mix_a = torch.randn((16, 16), generator=gen).detach()
    h_mix_b = h_mix_a.clone()
    h_mix_b[8:] = h_mix_b[8:] * 50.0 + 123.0  # Massive CN perturbation
    fm8_mix = torch.tensor([17] * 8 + [22] * 8, dtype=torch.int64)
    ha = h_mix_a.clone().requires_grad_(True)
    hb = h_mix_b.clone().requires_grad_(True)
    rf(ha, fm8_partition_ids=fm8_mix)[0].backward()
    rf(hb, fm8_partition_ids=fm8_mix)[0].backward()
    assert ha.grad is not None and hb.grad is not None
    assert _bit_exact_equal(ha.grad[:8], hb.grad[:8])


def test_10_f4_mode2_wraps_existing_w3d_block_and_restores_exact_config() -> None:
    torch.manual_seed(202)
    w3d_mod = w3d_f4.F4Wave3DBreakthroughBlock(
        w3d_f4.F4Wave3DBlockConfig(
            enabled=True, family="F4", hidden_dim=32, k_loops=2, tool_rank=8, k_routed=4
        )
    )
    model = _DummyBackbone("F4", hidden_dim=32)
    model.add_module("w3d_f4_core", w3d_mod)
    orig_fwd = model.forward_session

    def _w3d_wrap(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        out = orig_fwd(batch)
        dt_f4 = max(1.0, float(batch.get("session_dt_days", 1.0)))
        sig = batch["dds_sigma"] * math.sqrt(dt_f4) if batch.get("dds_sigma") is not None else None
        f4_out = w3d_mod(
            out["final_hidden"],
            batch["prices"],
            batch["context"],
            adv_usd=batch["adv_usd"],
            sigma_dds=sig,
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
        out["final_hidden"] = f4_out["h_eff"]
        return out

    model.forward_session = _w3d_wrap  # type: ignore[method-assign]
    w3d_handle = SimpleNamespace(family="F4", w3d_module=w3d_mod)
    batch = _make_session_batch(12, hidden_dim=32, dt_days=4.0)
    model.eval()
    with torch.no_grad():
        pre = model.forward_session(batch)["final_hidden"].clone()

    h = w3f.attach_wave3f_family_upgrade(
        model,
        "F4",
        cfg=w3f.F4Wave3FConfig(hidden_dim=32, k_loops=1),
        w3d_handle=w3d_handle,
    )
    assert w3d_mod.cfg.k_loops == 1
    with torch.no_grad():
        o1 = model.forward_session({**batch, "session_dt_days": 1.0})
        o4 = model.forward_session({**batch, "session_dt_days": 4.0})
    assert _bit_exact_equal(o1["final_hidden"], o4["final_hidden"])
    assert "u_f4" in o1
    h.remove()
    assert w3d_mod.cfg.k_loops == 2
    with torch.no_grad():
        post = model.forward_session(batch)["final_hidden"]
    assert _bit_exact_equal(post, pre)


# ---------------------------------------------------------------------------
# 5. Standalone `F5` Wave 3F Upgrade Proofs (Fixed TabM Loss, w2/Dropout, w1 AdamW, EB)
# ---------------------------------------------------------------------------


def test_11_f5_inverted_tabm_loss_cure_exact_identity_and_controlled_ablation() -> None:
    torch.manual_seed(301)
    members = torch.randn((32, 8, 4), dtype=torch.float64, requires_grad=True)
    targets = torch.randn((32, 4), dtype=torch.float64)
    vm = torch.ones((32,), dtype=torch.bool)
    vm[-3:] = False
    r1 = torch.full((8, 16), 1.15, dtype=torch.float32, requires_grad=True)
    r_skip = torch.full((8, 16), 0.90, dtype=torch.float32, requires_grad=True)

    d85 = w3f.compute_f5_tabm_channel_a_loss(
        members,
        targets,
        valid_mask=vm,
        individual_loss_weight=0.85,
        r1=r1,
        r_skip=r_skip,
        anchor_pull_weight=1e-3,
    )
    d15 = w3f.compute_f5_tabm_channel_a_loss(
        members,
        targets,
        valid_mask=vm,
        individual_loss_weight=0.15,
        anchor_pull_weight=0.0,
    )
    d85_no_ap = w3f.compute_f5_tabm_channel_a_loss(
        members,
        targets,
        valid_mask=vm,
        individual_loss_weight=0.85,
        anchor_pull_weight=0.0,
    )

    # Exact MSE algebraic identity: mse_mem == mse_mu + member_dispersion_var
    l_mem = float(d85_no_ap["loss_member_mean"].item())
    l_mu = float(d85_no_ap["loss_ensemble_mean"].item())
    disp = float(d85_no_ap["member_dispersion_var"].item())
    assert abs((l_mem - l_mu) - disp) < 1e-12
    # Exact controlled ablation delta: L(0.85) - L(0.15) == 0.70 * Var_K(members)
    assert (
        abs((float(d85_no_ap["loss_total"].item()) - float(d15["loss_total"].item())) - 0.70 * disp)
        < 1e-12
    )
    assert float(d85["anchor_pull_loss"].item()) > 0.0

    # Live gradients flow into members AND anchor-pull parameters
    d85["loss_total"].backward()
    assert members.grad is not None and float(members.grad.abs().max().item()) > 0.0
    assert r1.grad is not None and float(r1.grad.abs().max().item()) > 0.0
    assert r_skip.grad is not None and float(r_skip.grad.abs().max().item()) > 0.0


def test_12_f5_w2_init_dropout_eval_parity_w1_off_muon_and_causal_eb_calibration() -> None:
    torch.manual_seed(302)
    model = _DummyBackbone("F5", hidden_dim=32)
    cfg = w3f.F5Wave3FConfig(
        hidden_dim=32,
        in_ch_a_dim=15,
        tabm_k=8,
        tabm_hidden_dim=16,
        n_landmarks=8,
        w2_init_scale=0.05,
        tabm_dropout=0.20,
        tabm_w1_lr_scale=1.0,
        tabm_w1_weight_decay=0.03,
        eb_enabled=True,
        eb_apply_in_eval=True,
        eb_n0=10.0,
    )
    h = w3f.attach_wave3f_family_upgrade(model, "F5", cfg=cfg, enabled=True)
    tabm = h.f5_tabm_head
    assert tabm is not None and tabm.w2 is not None and tabm.w1 is not None

    # 1. `0.05 / sqrt(H)` `w2` initialization bound!
    h_dim = int(tabm.w2.shape[-1])
    assert float(tabm.w2.abs().max().item()) <= (0.05 / math.sqrt(float(h_dim))) + 1e-7

    # 2. `Dropout(0.20)` stochastic in train(), exact 0-ULP deterministic in eval()!
    batch = _make_session_batch(16, hidden_dim=32, ch_a_dim=15, include_neg_zero_inactive=True)
    model.train()
    torch.manual_seed(1)
    tr1 = model.forward_session(batch)["tabm_mu_a"].detach().clone()
    torch.manual_seed(2)
    tr2 = model.forward_session(batch)["tabm_mu_a"].detach().clone()
    assert not _bit_exact_equal(tr1, tr2)  # Stochastic dropout active in train()!

    model.eval()
    with torch.no_grad():
        ev1 = model.forward_session(batch)
        ev2 = model.forward_session(batch)
    assert _bit_exact_equal(ev1["tabm_mu_a"], ev2["tabm_mu_a"])  # 0-ULP deterministic in eval!
    assert (
        "w3f_f5_u_epistemic" in ev1
        and "w3f_f5_dir_consensus" in ev1
        and "w3f_f5_member_dispersion" in ev1
    )

    # 3. `tabm_head.w1` moved OFF `10x` Muon -> AdamW `1x` LR with `WD=0.03`!
    groups = h.get_param_groups(base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0)
    by_name = {g["name"]: g for g in groups}
    assert "f5_tabm_w1_adamw_decay" in by_name
    w1_grp = by_name["f5_tabm_w1_adamw_decay"]
    assert w1_grp["use_muon"] is False
    assert abs(w1_grp["lr"] - 2e-4) < 1e-15
    assert abs(w1_grp["weight_decay"] - 0.03) < 1e-15
    assert any(id(p) == id(tabm.w1) for p in w1_grp["params"])
    if "f5_muon_2d" in by_name:
        muon_g = by_name["f5_muon_2d"]
        assert not any(id(p) == id(tabm.w1) for p in muon_g["params"])
        assert muon_g["muon_lr_scale"] == 1.0
        assert muon_g["modular_duality"] is False
        assert abs(muon_g["lr"] * muon_g["weight_decay"] - 2e-4 * 1e-2) < 1e-15
        assert all(p.ndim == 2 for p in muon_g["params"])

    # 4. `handle.compute_channel_a_loss` handles both 1D horizon-0 and 2D 4-horizon targets!
    model.train()
    out_tr = model.forward_session(batch)
    l_1d = h.compute_channel_a_loss(out_tr, torch.randn(16), valid_mask=batch["valid_mask"])
    l_4d = h.compute_channel_a_loss(out_tr, torch.randn((16, 4)), valid_mask=batch["valid_mask"])
    l_ab = h.compute_channel_a_loss(
        out_tr,
        torch.randn((16, 4)),
        valid_mask=batch["valid_mask"],
        individual_loss_weight=0.15,
    )
    assert l_1d is not None and l_4d is not None and l_ab is not None
    assert abs(float(l_4d["individual_loss_weight"].item()) - 0.85) < 1e-12
    assert abs(float(l_ab["individual_loss_weight"].item()) - 0.15) < 1e-12

    # 5. Strictly causal `1/sigma^2` EB amplitude calibration cures `2.5x` over-amplification!
    gen = torch.Generator(device="cpu").manual_seed(404)
    n_obs = 64
    fm8_us = torch.full((n_obs,), 17, dtype=torch.int64)
    vm_all = torch.ones((n_obs,), dtype=torch.bool)
    sig_obs = torch.full((n_obs,), 0.02, dtype=torch.float32)
    for t_day in range(18000, 18030):
        true_signal = torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.004
        y_real = true_signal + torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.015
        mu_overamp = 2.5 * true_signal  # 2.5x over-amplified -> Bayes optimal scale = 0.40!
        h.step_matured(
            matured_y=y_real,
            origin_pred=mu_overamp,
            origin_sigma=sig_obs,
            valid_mask=vm_all,
            fm8_partition_ids=fm8_us,
            mat_day=t_day - 2,
            cur_day=t_day,
        )

    assert h.f5_eb_calibrator is not None
    scales = h.f5_eb_calibrator.get_partition_scales_fp64()
    us_idx = w3f.FM8_LEGAL_CODES.index(17)
    cn_idx = w3f.FM8_LEGAL_CODES.index(22)
    us_scale = float(scales[us_idx].item())
    cn_scale = float(scales[cn_idx].item())
    assert 0.25 < us_scale < 0.70  # Rapidly shrunk from 1.0 toward 0.40!
    assert abs(cn_scale - 1.0) < 1e-12  # 0-ULP FM-8 isolation: CN untouched!

    # In eval(), `tabm_mu_a` gets EB-calibrated while `tabm_mu_a_raw` stays intact!
    model.eval()
    with torch.no_grad():
        ev_cal = model.forward_session(batch)
    raw_us = ev_cal["tabm_mu_a_raw"][0, 0]  # row 0 is US=17
    cal_us = ev_cal["tabm_mu_a"][0, 0]
    assert torch.allclose(cal_us, raw_us * us_scale, atol=1e-6, rtol=1e-5)
    # In train(), `tabm_mu_a` remains un-scaled raw for clean optimization!
    model.train()
    tr_cal = model.forward_session(batch)
    assert _bit_exact_equal(tr_cal["tabm_mu_a"], tr_cal["tabm_mu_a_raw"])

    # Mode-2 reversibility check on frozen `attach_f5_wave3d_arch_pieces`
    h.remove()
    m2 = _DummyBackbone("F5", hidden_dim=32)
    f5_w3d_h = w3d_f5.attach_f5_wave3d_arch_pieces(
        m2,
        w3d_f5.F5Wave3DConfig(
            enabled=True,
            hidden_dim=32,
            in_ch_a_dim=15,
            tabm_k=8,
            tabm_hidden_dim=16,
            n_landmarks=8,
        ),
    )
    m2.eval()
    with torch.no_grad():
        pre_f5 = m2.forward_session(batch)["tabm_mu_a"].clone()
    wrap_h = SimpleNamespace(family="F5", f5_handle=f5_w3d_h, w3d_module=m2.w3d_f5_tabm_head)
    h_m2 = w3f.attach_wave3f_family_upgrade(m2, "F5", cfg=cfg, w3d_handle=wrap_h, enabled=True)
    h_m2.remove()
    with torch.no_grad():
        post_f5 = m2.forward_session(batch)["tabm_mu_a"]
    assert _bit_exact_equal(post_f5, pre_f5)
    f5_w3d_h.remove()


# ---------------------------------------------------------------------------
# 6. Four Permanent Deterministic `Hypothesis` Property-Based Suites
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(
    n_rows=st.integers(min_value=4, max_value=24),
    scale_c=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_13_hypothesis_f3_vol_scaled_residual_scale_invariance_and_bounds(
    n_rows: int, scale_c: float, seed: int
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y = torch.randn((n_rows,), generator=gen, dtype=torch.float64) * 0.02
    p = torch.randn((n_rows,), generator=gen, dtype=torch.float64) * 0.01
    # Keep sigma inside unclamped interior `[0.016, 0.05]` so c*sigma stays in `[0.004, 0.20]`
    sig = torch.empty((n_rows,), dtype=torch.float64).uniform_(0.016, 0.05, generator=gen)
    r1, m1 = w3f.compute_f3_vol_scaled_residual(
        y, p, origin_sigma=sig, sigma_floor=0.001, sigma_ceil=1.0, resid_clip=5.0
    )
    r2, m2 = w3f.compute_f3_vol_scaled_residual(
        y * scale_c,
        p * scale_c,
        origin_sigma=sig * scale_c,
        sigma_floor=0.001,
        sigma_ceil=1.0,
        resid_clip=5.0,
    )
    assert torch.equal(m1, m2)
    assert torch.allclose(r1, r2, atol=1e-12, rtol=1e-12)
    assert bool((r1.abs() <= 5.0 + 1e-12).all().item())


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(
    n_rows=st.integers(min_value=4, max_value=20),
    d_dim=st.sampled_from([8, 16]),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_14_hypothesis_f4_u_tool_and_gram_rank_floor_properties(
    n_rows: int, d_dim: int, seed: int
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_a = torch.rand((n_rows, 1), generator=gen, dtype=torch.float64) * 3.0
    v_b = v_a + torch.rand((n_rows, 1), generator=gen, dtype=torch.float64) * 2.0
    vm = torch.rand((n_rows,), generator=gen) > 0.25
    u_a = w3f.compute_f4_tool_uncertainty_u(v_a, valid_mask=vm)
    u_b = w3f.compute_f4_tool_uncertainty_u(v_b, valid_mask=vm)
    assert bool((u_a >= 0.0).all().item())
    assert bool((u_b >= u_a - 1e-12).all().item())  # Monotone in v_tool!
    assert bool((u_a[~vm] == 0.0).all().item())

    rf = w3f.F4GramRankFloorRegularizer(
        w3f.F4GramRankFloorConfig(enabled=True, r_target=float(d_dim // 2), weight=0.02)
    )
    h = torch.randn((n_rows, d_dim), generator=gen, dtype=torch.float32, requires_grad=True)
    fm8 = torch.tensor([17 if i % 2 == 0 else 22 for i in range(n_rows)], dtype=torch.int64)
    loss, diag = rf(h, valid_mask=vm, fm8_partition_ids=fm8)
    assert math.isfinite(float(loss.item())) and float(loss.item()) >= 0.0
    assert math.isfinite(float(diag["mean_pr"].item())) and float(diag["mean_pr"].item()) >= 0.0
    loss.backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(
    n_rows=st.integers(min_value=4, max_value=24),
    k_mem=st.sampled_from([4, 8]),
    w_lo=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
    w_hi=st.floats(min_value=0.55, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_15_hypothesis_f5_tabm_mse_identity_and_convex_monotonicity(
    n_rows: int, k_mem: int, w_lo: float, w_hi: float, seed: int
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    members = torch.randn((n_rows, k_mem, 2), generator=gen, dtype=torch.float64)
    targets = torch.randn((n_rows, 2), generator=gen, dtype=torch.float64)
    vm = torch.ones((n_rows,), dtype=torch.bool)
    vm[-1] = False

    out_lo = w3f.compute_f5_tabm_channel_a_loss(
        members, targets, valid_mask=vm, individual_loss_weight=w_lo
    )
    out_hi = w3f.compute_f5_tabm_channel_a_loss(
        members, targets, valid_mask=vm, individual_loss_weight=w_hi
    )
    disp = float(out_hi["member_dispersion_var"].item())
    diff = float(out_hi["loss_total"].item()) - float(out_lo["loss_total"].item())
    assert disp >= -1e-15
    assert abs(diff - (w_hi - w_lo) * disp) < 1e-11
    assert diff >= -1e-12  # Higher member weight always >= lower member weight under MSE!


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(
    n_rows=st.integers(min_value=8, max_value=24),
    scale_c=st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_16_hypothesis_f5_causal_eb_scale_invariance_zero_rankic_drift_and_negzero(
    n_rows: int, scale_c: float, seed: int
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = w3f.F5CausalEBConfig(
        enabled=True,
        n0=20.0,
        min_matured_sessions=1,
        sigma_floor=0.001,
        sigma_ceil=1.0,
    )
    eb1 = w3f.F5CausalEBAmplitudeCalibrator(cfg)
    eb2 = w3f.F5CausalEBAmplitudeCalibrator(cfg)

    mu = torch.randn((n_rows,), generator=gen, dtype=torch.float64) * 0.01
    y = 0.5 * mu + torch.randn((n_rows,), generator=gen, dtype=torch.float64) * 0.02
    sig = torch.empty((n_rows,), dtype=torch.float64).uniform_(0.01, 0.05, generator=gen)
    fm8 = torch.full((n_rows,), 17, dtype=torch.int64)
    vm = torch.ones((n_rows,), dtype=torch.bool)
    vm[-1] = False

    s1 = eb1.update_matured(
        mu,
        y,
        origin_sigma=sig,
        valid_mask=vm,
        fm8_partition_ids=fm8,
        mat_day=100,
        cur_day=102,
    )
    s2 = eb2.update_matured(
        mu * scale_c,
        y * scale_c,
        origin_sigma=sig * scale_c,
        valid_mask=vm,
        fm8_partition_ids=fm8,
        mat_day=100,
        cur_day=102,
    )
    # Exact scale invariance of posterior scale!
    assert torch.allclose(s1, s2, atol=1e-12, rtol=1e-12)

    # Exact 0.000000 RankIC drift within FM-8 partition + bit-exact -0.0 preservation on masked row!
    mu_test = torch.linspace(-0.03, 0.03, n_rows, dtype=torch.float32)
    mu_test[-1] = -0.0
    mu_cal, _ = eb1.predict(mu_test, fm8_partition_ids=fm8, valid_mask=vm)
    assert _bit_exact_equal(mu_cal[-1], mu_test[-1])
    rho_raw = _spearman_rank_corr(mu_test[:-1], y[:-1])
    rho_cal = _spearman_rank_corr(mu_cal[:-1], y[:-1])
    assert abs(rho_raw - rho_cal) < 1e-12


def test_17_f5_causal_eb_flips_negative_oos_r2_positive_with_zero_rankic_drift() -> None:
    gen = torch.Generator(device="cpu").manual_seed(909)
    cal = w3f.F5CausalEBAmplitudeCalibrator(
        w3f.F5CausalEBConfig(enabled=True, n0=15.0, min_scale=0.05, max_scale=2.0)
    )
    n_obs = 64
    fm8 = torch.full((n_obs,), 17, dtype=torch.int64)
    vm = torch.ones((n_obs,), dtype=torch.bool)
    sig = torch.full((n_obs,), 0.02, dtype=torch.float32)

    # Warm up strictly causally over 40 matured days (2.5x over-amplified F5 alpha)
    for d in range(18000, 18040):
        s_true = torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.004
        y_d = s_true + torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.015
        mu_raw = 2.5 * s_true
        cal.update_matured(
            mu_raw,
            y_d,
            origin_sigma=sig,
            valid_mask=vm,
            fm8_partition_ids=fm8,
            mat_day=d - 2,
            cur_day=d,
        )

    # Evaluate OOS on 20 fresh sessions: raw R^2 is deeply negative, EB R^2 flips strictly positive!
    ys, raws, cals = [], [], []
    for _ in range(20):
        s_true = torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.004
        y_d = s_true + torch.randn((n_obs,), generator=gen, dtype=torch.float32) * 0.015
        mu_raw = 2.5 * s_true
        mu_cal, _ = cal.predict(mu_raw, fm8_partition_ids=fm8, valid_mask=vm)
        assert abs(_spearman_rank_corr(mu_raw, y_d) - _spearman_rank_corr(mu_cal, y_d)) < 1e-12
        ys.append(y_d)
        raws.append(mu_raw)
        cals.append(mu_cal)

    y_all = torch.cat(ys).to(torch.float64)
    raw_all = torch.cat(raws).to(torch.float64)
    cal_all = torch.cat(cals).to(torch.float64)
    v0 = float(y_all.square().mean().item())
    r2_raw = 1.0 - float((y_all - raw_all).square().mean().item()) / v0
    r2_cal = 1.0 - float((y_all - cal_all).square().mean().item()) / v0
    assert r2_raw < 0.0
    assert r2_cal > 0.0
    assert r2_cal > r2_raw + 0.01


# ---------------------------------------------------------------------------
# 7. Audit Closure Locks (`M4-CARBON-P1-01..02` & `W3F-M4-NEON-P1-01..03` + `M4M08`)
# ---------------------------------------------------------------------------


def test_18_m4_carbon_p1_01_f5_eb_session_scaled_prior_top64_warmup_and_decay() -> None:
    """Locks session-scaled EB prior precision (`lam_eb = n0 * s_xx / n_eff`) matching M1:1650."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    cfg = w3f.F5CausalEBConfig(
        enabled=True,
        beta0=1.0,
        n0=252.0,
        min_matured_sessions=20,
        min_scale=0.05,
        max_scale=2.0,
    )
    cal = w3f.F5CausalEBAmplitudeCalibrator(cfg)
    us_idx = w3f.FM8_LEGAL_CODES.index(17)
    n_obs = 64
    fm8 = torch.full((n_obs,), 17, dtype=torch.int64)
    vm = torch.ones((n_obs,), dtype=torch.bool)
    sig = torch.full((n_obs,), 0.025, dtype=torch.float64)  # 250 bps daily vol

    # 500 realistic Top-64 sessions under `w2_init_scale=0.05` (`8 bps` predictions):
    # total raw Fisher `s_xx ~= 32.7 << 252.0`!
    for step in range(500):
        day = 17500 + step
        mu = torch.randn((n_obs,), generator=gen, dtype=torch.float64) * 0.0008
        y = 0.32 * mu + torch.randn((n_obs,), generator=gen, dtype=torch.float64) * 0.0001
        scales = cal.update_matured(
            mu,
            y,
            origin_sigma=sig,
            valid_mask=vm,
            fm8_partition_ids=fm8,
            origin_day=day - 4,
            mat_day=day - 2,
            cur_day=day,
        )
        if step < 19:
            # Strict warmup identity before `min_matured_sessions=20`!
            assert abs(float(scales[us_idx].item()) - 1.0) < 1e-15

    s_xx = float(cal._s_xx[us_idx].item())
    s_xy = float(cal._s_xy[us_idx].item())
    n_eff = float(cal._n_eff[us_idx].item())
    assert 15.0 < s_xx < 80.0  # Confirms realistic small-Fisher Top-64 regime (`<< n0=252`)
    assert abs(n_eff - 500.0) < 1e-12

    lam_eb = 252.0 * (s_xx / 500.0)
    expected_beta = (s_xy + lam_eb * 1.0) / (s_xx + lam_eb)
    got_beta = float(cal.get_partition_scales_fp64()[us_idx].item())
    assert abs(got_beta - expected_beta) < 1e-12
    # Must shrink cleanly toward ~0.55 (NOT freeze at ~0.92 under raw Fisher `s_xx + 252`)!
    assert 0.45 < got_beta < 0.65

    # Exact `s_xx == 0.0` safety (zero predictions for 25 days -> identity `beta0=1.0`, no NaN)
    cal_zero = w3f.F5CausalEBAmplitudeCalibrator(cfg)
    z = torch.zeros((n_obs,), dtype=torch.float64)
    for step in range(25):
        cal_zero.update_matured(
            z,
            z,
            origin_sigma=sig,
            valid_mask=vm,
            fm8_partition_ids=fm8,
            mat_day=18000 + step,
            cur_day=18002 + step,
        )
    z_beta = float(cal_zero.get_partition_scales_fp64()[us_idx].item())
    assert math.isfinite(z_beta) and abs(z_beta - 1.0) < 1e-15

    # Exponential decay (`decay < 1.0`) uses `_n_eff` consistently (stays bounded as T grows)
    cal_dec = w3f.F5CausalEBAmplitudeCalibrator(
        w3f.F5CausalEBConfig(enabled=True, n0=50.0, min_matured_sessions=5, decay=0.95)
    )
    for step in range(100):
        mu = torch.full((16,), 0.001, dtype=torch.float64)
        y = torch.full((16,), 0.0004, dtype=torch.float64)
        cal_dec.update_matured(
            mu,
            y,
            origin_sigma=torch.full((16,), 0.02, dtype=torch.float64),
            fm8_partition_ids=torch.full((16,), 17, dtype=torch.int64),
            mat_day=18000 + step,
            cur_day=18002 + step,
        )
    neff_dec = float(cal_dec._n_eff[us_idx].item())
    expected_neff = (1.0 - 0.95**100) / (1.0 - 0.95)
    assert abs(neff_dec - expected_neff) < 1e-10
    dec_beta = float(cal_dec.get_partition_scales_fp64()[us_idx].item())
    expected_dec_beta = (neff_dec / (neff_dec + 50.0)) * 0.40 + (50.0 / (neff_dec + 50.0)) * 1.0
    assert abs(dec_beta - expected_dec_beta) < 1e-12


def test_19_m4_carbon_p1_02_unified_step_matured_and_mode_a_day_seals_kills_m4m08() -> None:
    """Locks unified `step_matured` defaults, Mode-A/Reserve day seals, and kills mutant `M4M08`."""
    n_rows = 12
    mu = torch.randn((n_rows,), dtype=torch.float32) * 0.01
    y = torch.randn((n_rows,), dtype=torch.float32) * 0.02
    sig = torch.full((n_rows,), 0.02, dtype=torch.float32)
    aids = torch.arange(n_rows, dtype=torch.int64)

    # 1. Direct `F5CausalEBAmplitudeCalibrator.update_matured` causality & day seals (kills M4M08!)
    for enabled in (True, False):
        eb = w3f.F5CausalEBAmplitudeCalibrator(w3f.F5CausalEBConfig(enabled=enabled))
        for bad_kw, err_pat in (
            ({"mat_day": 18000, "cur_day": 18000}, "CAUSALITY_VIOLATION"),
            ({"mat_day": 18001, "cur_day": 18000}, "CAUSALITY_VIOLATION"),
            ({"origin_day": 18000, "mat_day": 18000, "cur_day": 18002}, "CAUSALITY_VIOLATION"),
            ({"origin_day": 18001, "cur_day": 18000}, "CAUSALITY_VIOLATION"),
            ({"mat_day": 14000, "cur_day": 14612}, "RESERVE_SEAL_VIOLATION"),
            ({"origin_day": 13148, "mat_day": 14610, "cur_day": 14612}, "RESERVE_SEAL_VIOLATION"),
            ({"mat_day": 18626, "cur_day": 18628}, "MODE_A_SEAL_VIOLATION"),
            ({"mat_day": 18625, "cur_day": 19725}, "MODE_B_SEAL_VIOLATION"),
            ({"origin_day": -20000, "mat_day": -16000, "cur_day": -15998}, "MODE_A_SEAL_VIOLATION"),
        ):
            with pytest.raises(ValueError, match=err_pat):
                eb.update_matured(mu, y, origin_sigma=sig, **bad_kw)
        with pytest.raises(TypeError):
            eb.update_matured(mu, y, mat_day=True, cur_day=18000)  # type: ignore[arg-type]

    # 2. Unified `Wave3FFamilyHandle.step_matured` contract (`valid_mask=None`,
    #    `fm8_partition_ids=None`, `asset_ids`, `origin_day`) + day seals across F3/F4/F5!
    batch = _make_session_batch(n_rows, hidden_dim=32, ch_a_dim=15)
    for fam, cfg in (
        ("F3", w3f.F3Wave3FConfig(hidden_dim=32, rls_dim=16, n_landmarks=8)),
        ("F4", w3f.F4Wave3FConfig(hidden_dim=32, tool_rank=8, k_routed=4)),
        (
            "F5",
            w3f.F5Wave3FConfig(
                hidden_dim=32, in_ch_a_dim=15, tabm_k=8, tabm_hidden_dim=16, n_landmarks=8
            ),
        ),
    ):
        for en in (True, False):
            m = _DummyBackbone(fam, hidden_dim=32)
            h = w3f.attach_wave3f_family_upgrade(m, fam, cfg=cfg, enabled=en)
            if en:
                _ = m.forward_session(batch)
            origin_h = h.aux_state.get("last_origin_h")
            # Legal unified call omitting `valid_mask` & `fm8_partition_ids` + passing
            # `asset_ids` & `origin_day` succeeds cleanly!
            _ = h.step_matured(
                origin_h=origin_h,
                matured_y=y,
                origin_pred=mu,
                origin_sigma=sig,
                asset_ids=aids,
                origin_day=17996,
                mat_day=17998,
                cur_day=18000,
            )
            # Fail-closed Reserve, Mode-B, and Causality seals even when OFF!
            with pytest.raises(ValueError, match="RESERVE_SEAL_VIOLATION"):
                h.step_matured(
                    origin_h=origin_h,
                    matured_y=y,
                    origin_pred=mu,
                    mat_day=14000,
                    cur_day=14612,
                )
            with pytest.raises(ValueError, match="MODE_B_SEAL_VIOLATION"):
                h.step_matured(
                    origin_h=origin_h,
                    matured_y=y,
                    origin_pred=mu,
                    mat_day=18625,
                    cur_day=19725,
                )
            with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
                h.step_matured(
                    origin_h=origin_h,
                    matured_y=y,
                    origin_pred=mu,
                    origin_day=17998,
                    mat_day=17998,
                    cur_day=18000,
                )
            h.remove()


def test_20_w3f_m4_neon_p1_01_preserve_cfg_active_fm8_codes_and_reject_mismatch() -> None:
    """Locks preservation of `cfg.active_fm8_codes` when `active_fm8_codes` kwarg is omitted."""
    subset = (17, 22)
    # F3
    m3 = _DummyBackbone("F3", hidden_dim=32)
    c3 = w3f.F3Wave3FConfig(hidden_dim=32, rls_dim=16, n_landmarks=8, active_fm8_codes=subset)
    h3 = w3f.attach_wave3f_family_upgrade(m3, "F3", cfg=c3)
    assert h3.w3d_module is not None
    assert tuple(h3.w3d_module.rls._fm8_codes.tolist()) == subset
    assert tuple(h3.w3d_module.loop_driver._fm8_codes.tolist()) == subset
    assert tuple(h3.w3d_module.rank_floor._fm8_codes.tolist()) == subset
    h3.remove()
    with pytest.raises(ValueError, match="FM8_CODES_CONFIG_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m3, "F3", cfg=c3, active_fm8_codes=(17, 35))

    # F4
    m4 = _DummyBackbone("F4", hidden_dim=32)
    c4 = w3f.F4Wave3FConfig(hidden_dim=32, tool_rank=8, k_routed=4, active_fm8_codes=subset)
    h4 = w3f.attach_wave3f_family_upgrade(m4, "F4", cfg=c4)
    assert h4.f4_rank_floor is not None
    assert tuple(h4.f4_rank_floor._fm8_codes.tolist()) == subset
    h4.remove()
    with pytest.raises(ValueError, match="FM8_CODES_CONFIG_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m4, "F4", cfg=c4, active_fm8_codes=(17, 35))

    # F5 (both omitted and explicitly matching `[17, 22]`)
    m5 = _DummyBackbone("F5", hidden_dim=32)
    c5 = w3f.F5Wave3FConfig(
        hidden_dim=32,
        in_ch_a_dim=15,
        tabm_k=8,
        tabm_hidden_dim=16,
        n_landmarks=8,
        active_fm8_codes=subset,
    )
    h5 = w3f.attach_wave3f_family_upgrade(m5, "F5", cfg=c5)
    assert h5.f5_eb_calibrator is not None
    assert tuple(h5.f5_eb_calibrator._fm8_codes.tolist()) == subset
    h5.remove()
    h5_match = w3f.attach_wave3f_family_upgrade(m5, "F5", cfg=c5, active_fm8_codes=[17, 22])
    assert h5_match.f5_eb_calibrator is not None
    assert tuple(h5_match.f5_eb_calibrator._fm8_codes.tolist()) == subset
    h5_match.remove()
    with pytest.raises(ValueError, match="FM8_CODES_CONFIG_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m5, "F5", cfg=c5, active_fm8_codes=(17, 35))

    # Default cfg=None with explicit active_fm8_codes propagates cleanly
    h5_def = w3f.attach_wave3f_family_upgrade(m5, "F5", active_fm8_codes=subset, enabled=False)
    assert h5_def.cfg is not None and h5_def.cfg.active_fm8_codes == subset


def test_21_w3f_m4_neon_p1_02_f4_explicit_none_key_shadowing_and_dt_validation() -> None:
    """Locks explicit-`None` key fallback & fail-closed `session_dt_days` validation in `F4`."""
    n_rows = 12
    rv = torch.linspace(0.012, 0.032, n_rows, dtype=torch.float32)

    # 1. Explicit-None `sigma_o2o` & `dds_sigma` MUST fall back to `realized_vol`, and
    #    explicit-None `session_dt_days` MUST default cleanly to `1.0`!
    b_shadow = {
        "sigma_o2o": None,
        "dds_sigma": None,
        "realized_vol": rv,
        "session_dt_days": None,
    }
    b_out, dt_p = w3f.resolve_f4_single_owner_clock_inputs(
        b_shadow,
        dt_clock_owner="ode_vol_only",
        n_rows=n_rows,
        device=torch.device("cpu"),
    )
    assert _bit_exact_equal(b_out["dds_sigma"], rv)
    assert torch.allclose(dt_p, torch.clamp(rv / 0.018, 0.5, 2.0), atol=1e-7, rtol=1e-6)

    # Live attached F4 model produces 0-ULP identical output with shadowed vs direct `sigma_o2o`!
    torch.manual_seed(512)
    m4 = _DummyBackbone("F4", hidden_dim=32)
    h4 = w3f.attach_wave3f_family_upgrade(
        m4,
        "F4",
        cfg=w3f.F4Wave3FConfig(hidden_dim=32, tool_rank=8, k_routed=4, k_loops=1),
    )
    m4.eval()
    base_b = _make_session_batch(n_rows, hidden_dim=32)
    b_direct = {**base_b, "sigma_o2o": rv, "dds_sigma": None, "realized_vol": None}
    b_fallback = {
        **base_b,
        "sigma_o2o": None,
        "dds_sigma": None,
        "realized_vol": rv,
        "session_dt_days": None,
    }
    with torch.no_grad():
        o_dir = m4.forward_session(b_direct)["final_hidden"]
        o_fb = m4.forward_session(b_fallback)["final_hidden"]
    assert _bit_exact_equal(o_dir, o_fb)
    h4.remove()

    # 2. `calendar_dt_only` bounds `dt_scale` to `[0.5, 2.0]` BEFORE multiplying `0.018`!
    b_cal, dt_cal = w3f.resolve_f4_single_owner_clock_inputs(
        {"session_dt_days": 1e12, "sigma_o2o": rv},
        dt_clock_owner="calendar_dt_only",
        n_rows=n_rows,
        device=torch.device("cpu"),
    )
    assert bool(torch.isfinite(b_cal["dds_sigma"]).all().item())
    assert torch.allclose(b_cal["dds_sigma"], torch.full((n_rows,), 0.036), atol=1e-7)
    assert torch.allclose(dt_cal, torch.full((n_rows,), 2.0), atol=1e-7)

    # 3. Fail-closed `session_dt_days` validation (rejects NaN, Inf, <=0, bool, str)
    for bad_dt in (float("inf"), float("-inf"), float("nan"), 0.0, -2.5):
        with pytest.raises(ValueError, match="session_dt_days"):
            w3f.resolve_f4_single_owner_clock_inputs(
                {"session_dt_days": bad_dt},
                dt_clock_owner="calendar_dt_only",
                n_rows=n_rows,
                device=torch.device("cpu"),
            )
    for bad_type in (True, "4.0"):
        with pytest.raises(TypeError, match="session_dt_days"):
            w3f.resolve_f4_single_owner_clock_inputs(
                {"session_dt_days": bad_type},
                dt_clock_owner="ode_vol_only",
                n_rows=n_rows,
                device=torch.device("cpu"),
            )


def test_22_w3f_m4_neon_p1_03_f5_eb_predict_unknown_fm8_raise_and_zero_hot_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locks `unknown_fm8_policy='raise'` in `eb.predict()` and `0` host syncs on hot paths."""
    eb_raise = w3f.F5CausalEBAmplitudeCalibrator(
        w3f.F5CausalEBConfig(
            enabled=True,
            active_fm8_codes=(17, 22),
            unknown_fm8_policy="raise",
        )
    )
    mu = torch.linspace(-0.02, 0.02, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="UNKNOWN_FM8_PARTITION_CODE"):
        eb_raise.predict(mu, fm8_partition_ids=torch.tensor([17, 999, 22, 17], dtype=torch.int64))
    # Padding (-1) and masked (valid_mask=False) unknown rows do NOT trigger raise!
    vm_mask = torch.tensor([True, False, True, True], dtype=torch.bool)
    mu_ok, _ = eb_raise.predict(
        mu,
        fm8_partition_ids=torch.tensor([17, 999, -1, 22], dtype=torch.int64),
        valid_mask=vm_mask,
    )
    assert mu_ok.shape == (4,)

    # Live `Tensor.item` & `Tensor.__bool__` hot-path sync spy across F3, F4, F5 (`0` syncs!)
    batch = _make_session_batch(12, hidden_dim=32, ch_a_dim=15)
    models_and_handles = []
    for fam, cfg in (
        ("F3", w3f.F3Wave3FConfig(hidden_dim=32, rls_dim=16, n_landmarks=8)),
        ("F4", w3f.F4Wave3FConfig(hidden_dim=32, tool_rank=8, k_routed=4)),
        (
            "F5",
            w3f.F5Wave3FConfig(
                hidden_dim=32, in_ch_a_dim=15, tabm_k=8, tabm_hidden_dim=16, n_landmarks=8
            ),
        ),
    ):
        m = _DummyBackbone(fam, hidden_dim=32)
        h = w3f.attach_wave3f_family_upgrade(m, fam, cfg=cfg, enabled=True)
        m.eval()
        models_and_handles.append((m, h))

    sync_calls: list[str] = []
    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__

    def _spy_item(self: torch.Tensor) -> Any:
        sync_calls.append("item")
        return orig_item(self)

    def _spy_bool(self: torch.Tensor) -> bool:
        sync_calls.append("bool")
        return orig_bool(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "__bool__", _spy_bool)
    with torch.no_grad():
        for m, _ in models_and_handles:
            _ = m.forward_session(batch)
    monkeypatch.undo()

    for _, h in models_and_handles:
        h.remove()
    assert sync_calls == []

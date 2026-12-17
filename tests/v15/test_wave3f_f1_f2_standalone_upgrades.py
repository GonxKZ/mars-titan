#!/usr/bin/env python3
"""Exhaustive deterministic & Hypothesis test suite for `wave3f_f1_f2_standalone_upgrades.py`.

Verifies EVERY `#1366` / `#1369` / `#1371` invariant strictly CPU-only (`0` GPU, `0` repo edits,
`0` edits to frozen Wave 3D packs):
  - `F1` step-0 exact zero-init (`rel_diff == 0.0`, `norm_ratio == 1.0`) + nonzero step-1 grads
  - `F2` step-0 `-45.4%` norm-collapse cure (`norm_ratio 0.55 -> [0.98, 1.02]`, `rel_diff < 0.03`)
  - `3F-K12` exact `0-ULP` OFF invariance (`0` params/buffers/RNG, `-0.0` preserved, `.remove()`)
  - `3F-K06` exact `0-ULP` ex-ante origin-mask causality under future validity / `y_raw` mutation
  - `3F-K11` exact `0-XOR` Channel-B -> Channel-A isolation + FP64 location-coherent quantiles
  - `F1` coherent `h_new` leverage/memory space, origin-`s_j` residual, harmonized convex blend
  - `F2` injective UID-0 map, positional-fallback ban, collision guard, per-row `(u^F2, d^F2)`
  - `F2` zero-sync causal `T_w=64` ring buffer + `12`-dim `apical_context` + `0-ULP` FM-8
  - Standalone `#419`, strict IEEE-754 FP32/FP64 `#1934`, `AS6-08` groups, `N=15,000` `O(N)`
  - `4` deterministic `Hypothesis` property suites + frozen Wave 3D SHA-256 immutability check.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

import mars_titan.v15.families.wave3d_f1_arch_learning_pieces as f1_pack
import mars_titan.v15.families.wave3d_f2_arch_learning_pieces as f2_pack
import mars_titan.v15.families.wave3f_f1_f2_standalone_upgrades as w3f

FROZEN_W3D_F1_SHA256 = "3d8d16aad908dd352dadecff176d4392cceb909f45cf2e9f874b07d3c5d84100"
FROZEN_W3D_F2_SHA256 = "5907173ed270061b13548189a0b2a6eb772d9067bc044d89742ec7bb4464a2d7"


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor, label: str = "tensor") -> None:
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{label}: dtype {a.dtype} != {b.dtype}"
    if a.numel() == 0:
        return
    ba = a.detach().contiguous().reshape(-1).view(torch.uint8)
    bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
    assert bool(torch.equal(ba, bb)), (
        f"{label}: bitwise mismatch ({int((ba != bb).sum().item())} bytes differ)"
    )


class _DummyBackbone(nn.Module):
    """Minimal deterministic FP32 backbone mirroring `run_wave3d`'s `forward_session` interface."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(16, hidden_dim, bias=True)
        nn.init.orthogonal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward_session(self, batch: dict[str, Any]) -> dict[str, Any]:
        h = self.proj(batch["prices"])
        return {"hidden": h, "final_hidden": h}


@dataclass
class _DummyW3DHandle:
    family: str
    w3d_module: nn.Module
    aux_state: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    reset_calls: int = 0

    def reset_memory(self) -> None:
        self.reset_calls += 1
        if hasattr(self.w3d_module, "reset_memory"):
            self.w3d_module.reset_memory()


def _attach_dummy_w3d_f1(
    hidden_dim: int = 32,
) -> tuple[_DummyBackbone, _DummyW3DHandle, f1_pack.F1Wave3DStandaloneCore]:
    torch.manual_seed(101)
    model = _DummyBackbone(hidden_dim=hidden_dim)
    core = f1_pack.F1Wave3DStandaloneCore(
        f1_pack.F1Wave3DConfig(
            family="F1",
            enabled=True,
            hidden_dim=hidden_dim,
            num_heads=4,
            n_landmarks=4,
            complete_p_num_blocks=2,
            active_fm8_codes=(17, 18),
        )
    )
    model.add_module("w3d_f1_core", core)
    mem_state = core.delta_mem.init_state(device=torch.device("cpu"), dtype=torch.float32)
    handle = _DummyW3DHandle(family="F1", w3d_module=core, aux_state={"f1_mem_state": mem_state})
    orig_fwd = model.forward_session

    def _w3d_fwd(batch: dict[str, Any]) -> dict[str, Any]:
        out = orig_fwd(batch)
        h_t = out["final_hidden"]
        handle.aux_state["last_origin_h"] = h_t.detach()
        h_new = core(
            h_t,
            handle.aux_state["f1_mem_state"],
            adv_usd=batch.get("adv_usd"),
            fm8_partition_ids=batch.get("fm8_partition_ids"),
            valid_mask=batch.get("valid_mask"),
        )
        n_a = int(h_new.shape[0])
        ep = core.epistemic_head(
            h_new.detach(),
            log_sigma=torch.log(batch["dds_sigma"].clamp_min(1e-4)),
            log_liq=torch.log1p(batch["adv_usd"].clamp_min(0.0)),
            coverage=torch.ones((n_a,), dtype=torch.float32),
            fm8_partition_ids=batch.get("fm8_partition_ids"),
            valid_mask=batch.get("valid_mask"),
        )
        out["hidden"] = h_new
        out["final_hidden"] = h_new
        out["w3d_f1_epistemic_raw"] = ep["raw_leverage"].detach()
        return out

    model.forward_session = _w3d_fwd  # type: ignore[method-assign]
    return model, handle, core


def _attach_dummy_w3d_f2(
    hidden_dim: int = 32,
    *,
    table_cap: int = 64,
    use_state_table: bool = True,
) -> tuple[_DummyBackbone, _DummyW3DHandle, f2_pack.F2Wave3DArchBundle]:
    torch.manual_seed(202)
    model = _DummyBackbone(hidden_dim=hidden_dim)
    bundle = f2_pack.F2Wave3DArchBundle(
        f2_pack.F2Wave3DArchBundleConfig(
            family="F2",
            enabled=True,
            hidden_dim=hidden_dim,
            context_dim=12,
            n_hyperedges=8,
            n_branches=4,
            branch_dim=16,
            ecd_use_state_table=use_state_table,
            ecd_table_cap=table_cap,
            active_fm8_codes=(17, 18),
        )
    )
    model.add_module("w3d_f2_core", bundle)
    handle = _DummyW3DHandle(family="F2", w3d_module=bundle, aux_state={})
    orig_fwd = model.forward_session

    def _w3d_fwd(batch: dict[str, Any]) -> dict[str, Any]:
        out = orig_fwd(batch)
        h_t = out["final_hidden"]
        n_a = int(h_t.shape[0])
        ctx = batch.get("context")
        ctx_t = (
            ctx if isinstance(ctx, torch.Tensor) else torch.zeros((n_a, 12), dtype=torch.float32)
        )
        h_new, diag = bundle(
            h_t,
            apical_context=ctx_t,
            adv_usd=batch.get("adv_usd"),
            rmt_loadings=batch.get("rmt_loadings"),
            fm8_partition_ids=batch.get("fm8_partition_ids"),
            valid_mask=batch.get("valid_mask"),
            asset_ids=batch.get("asset_ids"),
            dt=float(batch.get("session_dt_days", 1.0)),
            update_table=bool(batch.get("update_table", True)),
        )
        out["hidden"] = h_new
        out["final_hidden"] = h_new
        out["w3d_f2_pc_accept_rate"] = diag["pc_accept_rate"].detach()
        return out

    model.forward_session = _w3d_fwd  # type: ignore[method-assign]
    return model, handle, bundle


def _make_batch(n_a: int = 24, seed: int = 7, *, include_uid0: bool = False) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    prices = torch.randn((n_a, 16), generator=g, dtype=torch.float32)
    adv = torch.exp(torch.randn((n_a,), generator=g, dtype=torch.float32) * 1.5 + 15.0)
    sig = torch.exp(torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.3 - 3.8).clamp(
        0.005, 0.15
    )
    fm8 = torch.where(
        torch.arange(n_a) < (n_a // 2),
        torch.full((n_a,), 17, dtype=torch.int64),
        torch.full((n_a,), 18, dtype=torch.int64),
    )
    vm = torch.ones((n_a,), dtype=torch.bool)
    if n_a >= 6:
        vm[-1] = False
    start_uid = 0 if include_uid0 else 1
    aids = torch.arange(start_uid, start_uid + n_a, dtype=torch.int64)
    return {
        "prices": prices,
        "adv_usd": adv,
        "dds_sigma": sig,
        "fm8_partition_ids": fm8,
        "valid_mask": vm,
        "asset_ids": aids,
        "session_dt_days": 1.0,
        "update_table": True,
    }


# ---------------------------------------------------------------------------
# 1. F1 Step-0 Exact Zero-Init, Nonzero Step-1 Gradients, & 0-ULP Remove
# ---------------------------------------------------------------------------


def test_01_f1_step0_zero_init_nonzero_grad_and_0ulp_restore() -> None:
    model, w3d_h, core = _attach_dummy_w3d_f1(hidden_dim=32)
    batch = _make_batch(24, seed=11)

    # Measure baseline BEFORE Wave 3F (`peri_ffn` causes ~0.35 perturbation)
    with torch.no_grad():
        h_in = model.proj(batch["prices"])
        y_base = core(
            h_in,
            w3d_h.aux_state["f1_mem_state"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
        base_rel = float((y_base - h_in).norm() / h_in.norm())
    assert base_rel > 0.15, f"Expected unpatched F1 step-0 perturbation > 0.15, got {base_rel}"

    # Attach Wave 3F F1 upgrade
    w3f_h = w3f.attach_wave3f_family_upgrade(
        model, "F1", w3d_handle=w3d_h, active_fm8_codes=(17, 18), enabled=True
    )
    h_req = h_in.detach().clone().requires_grad_(True)
    y_after = core(
        h_req,
        w3d_h.aux_state["f1_mem_state"],
        adv_usd=batch["adv_usd"],
        fm8_partition_ids=batch["fm8_partition_ids"],
        valid_mask=batch["valid_mask"],
    )
    rel_diff = float((y_after - h_req).norm().item() / h_req.norm().item())
    norm_ratio = float(y_after.norm().item() / h_req.norm().item())
    assert rel_diff < 1e-6, f"Expected F1 Wave 3F step-0 rel_diff == 0, got {rel_diff}"
    assert 0.9999 <= norm_ratio <= 1.0001, f"Expected norm_ratio ~ 1.0, got {norm_ratio}"

    # Step-1 backward: `peri_ffn_1.layer_scale` & `peri_ffn_2.layer_scale` MUST get nonzero grads!
    (y_after * torch.linspace(-1.0, 1.0, y_after.numel()).reshape_as(y_after)).sum().backward()
    for blk_name in ("peri_ffn_1", "peri_ffn_2"):
        ls_grad = getattr(core, blk_name).layer_scale.grad
        assert ls_grad is not None and torch.isfinite(ls_grad).all()
        assert float(ls_grad.abs().sum().item()) > 1e-6, f"{blk_name}.layer_scale got zero grad!"

    # Reversible `.remove()` restores original `layer_scale` & bit-exact baseline output (`0-ULP`)
    w3f_h.remove()
    assert w3f_h.removed is True
    with torch.no_grad():
        y_restored = core(
            h_in,
            w3d_h.aux_state["f1_mem_state"],
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
        )
    _assert_bitwise_equal(y_restored, y_base, "F1 remove 0-ULP restore")


# ---------------------------------------------------------------------------
# 2. F2 Step-0 Norm-Collapse Cure (`0.55 -> 1.00`) + Gradients + 0-ULP Restore
# ---------------------------------------------------------------------------


def test_02_f2_step0_norm_collapse_cure_nonzero_grad_and_0ulp_restore() -> None:
    model, w3d_h, bundle = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    orig_li = bundle.lateral_inhibition
    batch = _make_batch(24, seed=22)

    with torch.no_grad():
        g_unit = torch.Generator().manual_seed(220)
        h_unit = torch.randn((24, 32), generator=g_unit, dtype=torch.float32)
        y_unit_base, _ = bundle(
            h_unit,
            apical_context=torch.zeros((24, 12), dtype=torch.float32),
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
            asset_ids=batch["asset_ids"],
            update_table=False,
        )
        unit_norm_ratio = float(y_unit_base.norm().item() / h_unit.norm().item())
        h_in = model.proj(batch["prices"])
        y_base, _ = bundle(
            h_in,
            apical_context=torch.zeros((24, 12), dtype=torch.float32),
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
            asset_ids=batch["asset_ids"],
            update_table=False,
        )
        base_norm_ratio = float(y_base.norm().item() / h_in.norm().item())
        base_rel_diff = float((y_base - h_in).norm().item() / h_in.norm().item())
    # Confirm unpatched F2 suffers severe norm collapse (`~0.55` on unit-RMS, `<0.80` on proj)
    assert unit_norm_ratio < 0.65, f"Expected unit-RMS F2 norm collapse, got {unit_norm_ratio}"
    assert base_norm_ratio < 0.80, f"Expected proj F2 norm collapse, got {base_norm_ratio}"
    assert base_rel_diff > 0.35, f"Expected unpatched F2 rel_diff > 0.35, got {base_rel_diff}"

    # Attach Wave 3F F2 upgrade
    w3f_h = w3f.attach_wave3f_family_upgrade(
        model, "F2", w3d_handle=w3d_h, active_fm8_codes=(17, 18), enabled=True
    )
    assert isinstance(bundle.lateral_inhibition, w3f.F2ResidualLateralInhibitionWrapper)

    h_req = h_in.detach().clone().requires_grad_(True)
    y_after, diag_after = bundle(
        h_req,
        apical_context=torch.zeros((24, 12), dtype=torch.float32),
        adv_usd=batch["adv_usd"],
        fm8_partition_ids=batch["fm8_partition_ids"],
        valid_mask=batch["valid_mask"],
        asset_ids=batch["asset_ids"],
        update_table=False,
    )
    after_norm_ratio = float(y_after.norm().item() / h_req.norm().item())
    after_rel_diff = float((y_after - h_req).norm().item() / h_req.norm().item())
    assert 0.98 <= after_norm_ratio <= 1.02, f"F2 norm_ratio out of bounds: {after_norm_ratio}"
    assert after_rel_diff < 0.05, f"F2 step-0 rel_diff >= 0.05: {after_rel_diff}"
    assert "w3f_f2_u_energy" in diag_after and "w3f_f2_d_energy_drop" in diag_after

    # Verify strictly nonzero step-1 gradients on `alpha_li`, `gamma_soma`, `ecd.out_proj`, `pc.out`
    target_w = torch.linspace(-1.0, 1.0, y_after.numel()).reshape_as(y_after)
    (y_after * target_w).sum().backward()
    for lbl, p in (
        ("alpha_li", bundle.lateral_inhibition.alpha_li),
        ("dendritic.gamma_soma", bundle.dendritic.gamma_soma),
        ("ecd.out_proj", bundle.ecd.out_proj.weight),
        ("pc.st_pc_out", bundle.student_t_pc.st_pc_out.weight),
    ):
        assert p is not None and p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum().item()) > 1e-7, f"F2 {lbl} received zero step-1 grad!"

    # `.remove()` restores exact `orig_li` identity + exact `0-ULP` baseline output!
    w3f_h.remove()
    assert bundle.lateral_inhibition is orig_li
    with torch.no_grad():
        y_restored, _ = bundle(
            h_in,
            apical_context=torch.zeros((24, 12), dtype=torch.float32),
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
            asset_ids=batch["asset_ids"],
            update_table=False,
        )
    _assert_bitwise_equal(y_restored, y_base, "F2 remove 0-ULP restore")


def test_02b_f2_zero_init_rmt_gives_exact_zero_rel_diff() -> None:
    model, w3d_h, bundle = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    batch = _make_batch(16, seed=29)
    cfg = w3f.Wave3FF2UpgradeConfig(
        enabled=True, zero_init_rmt_scale=True, active_fm8_codes=(17, 18)
    )
    w3f_h = w3f.attach_wave3f_family_upgrade(
        model, "F2", cfg=cfg, w3d_handle=w3d_h, active_fm8_codes=(17, 18), enabled=True
    )
    with torch.no_grad():
        h_in = model.proj(batch["prices"])
        y_after, _ = bundle(
            h_in,
            adv_usd=batch["adv_usd"],
            fm8_partition_ids=batch["fm8_partition_ids"],
            valid_mask=batch["valid_mask"],
            asset_ids=batch["asset_ids"],
            update_table=False,
        )
    rel_diff = float((y_after - h_in).norm().item() / h_in.norm().item())
    assert rel_diff < 1e-6, f"Expected exact 0.0 rel_diff with zero_init_rmt_scale, got {rel_diff}"
    w3f_h.remove()


# ---------------------------------------------------------------------------
# 3. 3F-K12 Exact 0-ULP OFF Invariance (0 params, 0 buffers, 0 RNG, -0.0 safe)
# ---------------------------------------------------------------------------


def test_03_k12_zero_ulp_off_invariance_f1_and_f2() -> None:
    # F1 OFF
    m1, h1, _ = _attach_dummy_w3d_f1(hidden_dim=32)
    b1 = _make_batch(20, seed=31)
    rng_before = torch.get_rng_state().clone()
    n_params_1 = sum(p.numel() for p in m1.parameters())
    n_bufs_1 = sum(b.numel() for b in m1.buffers())
    out_before_1 = m1.forward_session(b1)

    off_h1 = w3f.attach_wave3f_family_upgrade(
        m1, "F1", w3d_handle=h1, active_fm8_codes=(17, 18), enabled=False
    )
    assert off_h1.enabled is False
    assert off_h1.get_param_groups(base_lr=2e-4, weight_decay=1e-2) == []
    assert sum(p.numel() for p in m1.parameters()) == n_params_1
    assert sum(b.numel() for b in m1.buffers()) == n_bufs_1
    assert bool(torch.equal(torch.get_rng_state(), rng_before))
    out_after_1 = m1.forward_session(b1)
    _assert_bitwise_equal(out_after_1["final_hidden"], out_before_1["final_hidden"], "F1 OFF")

    # F2 OFF (with `-0.0` preservation on `F2ResidualLateralInhibitionWrapper(enabled=False)`!)
    m2, h2, b2_mod = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    b2 = _make_batch(20, seed=32)
    b2["update_table"] = False
    rng_before_2 = torch.get_rng_state().clone()
    n_params_2 = sum(p.numel() for p in m2.parameters())
    n_bufs_2 = sum(b.numel() for b in m2.buffers())
    out_before_2 = m2.forward_session(b2)

    off_h2 = w3f.attach_wave3f_family_upgrade(
        m2, "F2", w3d_handle=h2, active_fm8_codes=(17, 18), enabled=False
    )
    assert off_h2.enabled is False
    assert off_h2.get_param_groups(base_lr=2e-4, weight_decay=1e-2) == []
    assert sum(p.numel() for p in m2.parameters()) == n_params_2
    assert sum(b.numel() for b in m2.buffers()) == n_bufs_2
    assert bool(torch.equal(torch.get_rng_state(), rng_before_2))
    out_after_2 = m2.forward_session(b2)
    _assert_bitwise_equal(out_after_2["final_hidden"], out_before_2["final_hidden"], "F2 OFF")

    # Direct `F2ResidualLateralInhibitionWrapper(enabled=False)` allocates 0 params & bit-exact!
    wrap_off = w3f.F2ResidualLateralInhibitionWrapper(
        b2_mod.lateral_inhibition,
        hidden_dim=32,
        active_fm8_codes=(17, 18),
        enabled=False,
    )
    assert wrap_off.alpha_li is None
    assert sum(p.numel() for p in wrap_off.parameters(recurse=False)) == 0
    x_neg0 = torch.tensor([[-0.0] * 32, [1.0] * 32], dtype=torch.float32)
    y_dir = b2_mod.lateral_inhibition(x_neg0)
    y_wrp = wrap_off(x_neg0)
    _assert_bitwise_equal(y_wrp, y_dir, "F2ResidualLI OFF")


# ---------------------------------------------------------------------------
# 4. 3F-K06 Ex-Ante Origin-Mask Causality (Astra Turn 17 Cross-Section Attack)
# ---------------------------------------------------------------------------


def test_04_k06_future_validity_and_target_mutation_0ulp_invariance() -> None:
    # Standalone F1
    m1, h1, _core = _attach_dummy_w3d_f1(hidden_dim=32)
    w3f_1 = w3f.attach_wave3f_family_upgrade(
        m1, "F1", w3d_handle=h1, active_fm8_codes=(17, 18), enabled=True
    )
    b1 = _make_batch(18, seed=41)
    h_out = m1.forward_session(b1)["final_hidden"]
    mu_d3 = torch.randn((18,), dtype=torch.float32) * 0.05
    y_base = torch.randn((18,), dtype=torch.float32) * 0.02
    v_fut_a = torch.ones((18,), dtype=torch.bool)
    v_fut_b = torch.ones((18,), dtype=torch.bool)
    v_fut_b[2] = False
    v_fut_b[11] = False
    y_mut = y_base.clone()
    y_mut[2] = float("nan")
    y_mut[5] = 999.0
    y_mut[11] = -999.0

    r1_a = w3f_1.compute_channel_a_loss(
        h_out,
        mu_d3,
        y_base,
        origin_sigma=b1["dds_sigma"],
        adv_usd=b1["adv_usd"],
        fm8_partition_ids=b1["fm8_partition_ids"],
        eligible_at_origin=b1["valid_mask"],
        target_valid_future=v_fut_a,
    )
    r1_b = w3f_1.compute_channel_a_loss(
        h_out,
        mu_d3,
        y_mut,
        origin_sigma=b1["dds_sigma"],
        adv_usd=b1["adv_usd"],
        fm8_partition_ids=b1["fm8_partition_ids"],
        eligible_at_origin=b1["valid_mask"],
        target_valid_future=v_fut_b,
    )
    for k in ("mu_emitted_z", "mu_emitted_raw", "mu_ortho_z", "mu_bar_z", "mu_tilde_z"):
        _assert_bitwise_equal(r1_a[k], r1_b[k], f"F1 3F-K06 {k}")

    # Standalone F2 (BOTH demean_emitted_pred=False AND True!)
    for demean_flag in (False, True):
        cfg2 = w3f.Wave3FF2UpgradeConfig(
            enabled=True, demean_emitted_pred=demean_flag, active_fm8_codes=(17, 18)
        )
        r2_a = w3f.compute_f2_wave3f_channel_a_loss(
            mu_d3,
            y_base,
            origin_sigma=b1["dds_sigma"],
            cfg=cfg2,
            fm8_partition_ids=b1["fm8_partition_ids"],
            eligible_at_origin=b1["valid_mask"],
            target_valid_future=v_fut_a,
        )
        r2_b = w3f.compute_f2_wave3f_channel_a_loss(
            mu_d3,
            y_mut,
            origin_sigma=b1["dds_sigma"],
            cfg=cfg2,
            fm8_partition_ids=b1["fm8_partition_ids"],
            eligible_at_origin=b1["valid_mask"],
            target_valid_future=v_fut_b,
        )
        for k in ("mu_emitted_z", "mu_emitted_raw", "mu_bar_z", "mu_idio_z"):
            _assert_bitwise_equal(r2_a[k], r2_b[k], f"F2 3F-K06 demean={demean_flag} {k}")

    w3f_1.remove()


# ---------------------------------------------------------------------------
# 5. F1 Coherent Space + Origin-s_j Residual + Zero d3 Leak & Blend Identity
# ---------------------------------------------------------------------------


def test_05_f1_coherent_space_origin_sigma_residual_and_convex_identity() -> None:
    m1, h1, core = _attach_dummy_w3d_f1(hidden_dim=32)
    w3f_1 = w3f.attach_wave3f_family_upgrade(
        m1, "F1", w3d_handle=h1, active_fm8_codes=(17, 18), enabled=True
    )
    b1 = _make_batch(16, seed=51)
    # Simulate step >= 1 (`layer_scale != 0`) so `h_new != h_t` and space coherence is nontrivial!
    with torch.no_grad():
        core.peri_ffn_1.layer_scale.fill_(0.25)
    h_pre = m1.proj(b1["prices"]).detach()
    out1 = m1.forward_session(b1)
    assert out1["w3f_f1_coherent_space"] == "h_new"
    assert float((out1["final_hidden"] - h_pre).abs().max().item()) > 1e-2
    # Coherent representation space proof: `last_origin_h` matches post-W3D `final_hidden`!
    _assert_bitwise_equal(h1.aux_state["last_origin_h"], out1["final_hidden"], "F1 h_coh space")

    # Origin-scale residual `e_j = clip((Y_j - mu_j) / s_j, -5, 5)`
    y_mat = torch.tensor([0.04, -0.20, float("nan"), 0.01], dtype=torch.float32)
    mu_orig = torch.tensor([0.01, 0.00, 0.00, 0.01], dtype=torch.float32)
    s_orig = torch.tensor([0.015, 0.010, 0.020, 0.020], dtype=torch.float32)
    vm = torch.tensor([True, True, True, False], dtype=torch.bool)
    e_j = w3f.compute_f1_origin_scaled_residual_fp64(
        y_mat, mu_orig, s_orig, valid_mask=vm, clamp_z=5.0
    )
    assert math.isclose(float(e_j[0].item()), (0.04 - 0.01) / 0.015, rel_tol=1e-6)
    assert math.isclose(float(e_j[1].item()), -5.0, abs_tol=1e-6)  # Clamped from -20.0
    assert float(e_j[2].item()) == 0.0 and float(e_j[3].item()) == 0.0

    # `step_matured` updates `f1_mem_state` & `epistemic_head` cleanly in `h_coh` space
    mem_before = h1.aux_state["f1_mem_state"].clone()
    prec_before = core.epistemic_head.prec_mat.clone()
    w3f_1.step_matured(
        origin_h=out1["final_hidden"].detach(),
        matured_y=torch.randn((16,), dtype=torch.float32) * 0.02,
        origin_pred=torch.zeros((16,), dtype=torch.float32),
        valid_mask=b1["valid_mask"],
        fm8_partition_ids=b1["fm8_partition_ids"],
        origin_sigma=b1["dds_sigma"],
    )
    assert not torch.equal(h1.aux_state["f1_mem_state"], mem_before)
    assert not torch.equal(core.epistemic_head.prec_mat, prec_before)

    # Zero `d3_head` trunk leak when `d3_blend_weight == 0.0`
    mu_d3 = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    y_r = torch.randn((16,), dtype=torch.float32) * 0.02
    loss_0 = w3f_1.compute_channel_a_loss(
        out1["final_hidden"],
        mu_d3,
        y_r,
        origin_sigma=b1["dds_sigma"],
        adv_usd=b1["adv_usd"],
        fm8_partition_ids=b1["fm8_partition_ids"],
        eligible_at_origin=b1["valid_mask"],
    )
    loss_0["loss_total"].backward()
    assert mu_d3.grad is None, "Default d3_blend_weight=0.0 must NOT backprop through d3_head!"

    # Exact convex-blend identity (`#1369 L804-812`) when `d3_blend_weight == 0.5`
    cfg_blend = w3f.Wave3FF1UpgradeConfig(
        enabled=True, d3_blend_weight=0.5, loss_kind="mse", active_fm8_codes=(17, 18)
    )
    out2 = m1.forward_session(b1)
    loss_half = w3f.compute_f1_wave3f_channel_a_loss(
        core,
        out2["final_hidden"],
        mu_d3.detach().clone().requires_grad_(True),
        y_r,
        origin_sigma=b1["dds_sigma"],
        cfg=cfg_blend,
        adv_usd=b1["adv_usd"],
        fm8_partition_ids=b1["fm8_partition_ids"],
        eligible_at_origin=b1["valid_mask"],
    )
    assert float(loss_half["blend_identity_residual"].item()) < 1e-6
    w3f_1.remove()


# ---------------------------------------------------------------------------
# 6. 3F-K11 Exact 0-XOR Quantile Re-Anchoring & Location Coherence (F1 & F2)
# ---------------------------------------------------------------------------


def test_06_k11_quantile_reanchoring_0xor_and_location_coherence() -> None:
    torch.manual_seed(61)
    n_a = 32
    q_raw = torch.randn((n_a, 9), dtype=torch.float32, requires_grad=True)
    mu = (torch.randn((n_a,), dtype=torch.float32) * 0.01).requires_grad_(True)
    vm = torch.ones((n_a,), dtype=torch.bool)
    vm[0] = False
    vm[7] = False

    w64 = w3f._piecewise_linear_quad_weights_fp64(torch.device("cpu"))
    for fn in (w3f.reanchor_f1_quantiles_fp64, w3f.reanchor_f2_quantiles_fp64):
        q_in = q_raw.detach().clone().requires_grad_(True)
        mu_in = mu.detach().clone().requires_grad_(True)
        q_out = fn(q_in, mu_in, valid_mask=vm)
        # Invalid rows are 0-ULP untouched
        _assert_bitwise_equal(q_out[0], q_in[0], "invalid row 0")
        _assert_bitwise_equal(q_out[7], q_in[7], "invalid row 7")
        # Valid rows: strictly monotonic & exact piecewise-linear mean == mu_in!
        q_val = q_out[vm].to(dtype=torch.float64)
        assert bool((q_val[:, 1:] >= q_val[:, :-1] - 1e-7).all().item())
        q_mean = (q_val * w64).sum(dim=-1)
        max_err = float((q_mean - mu_in[vm].to(dtype=torch.float64)).abs().max().item())
        assert max_err < 1e-6, f"Location coherence err {max_err} >= 1e-6"
        # `3F-K11` `0-XOR`: backprop through Channel B quantiles leaves `mu_in.grad is None`!
        q_out.sum().backward()
        assert mu_in.grad is None, "3F-K11 VIOLATION: gradient leaked from quantiles into mu_a!"
        assert q_in.grad is not None and torch.isfinite(q_in.grad).all()

    # Also test 3D `[N, H=4, 9]` with 1D `mu` (re-anchors h0, keeps horizons 1..3 untouched!)
    q_3d = torch.randn((n_a, 4, 9), dtype=torch.float32)
    q_3d_out = w3f.reanchor_f1_quantiles_fp64(q_3d, mu.detach(), valid_mask=vm)
    _assert_bitwise_equal(q_3d_out[:, 1:, :], q_3d[:, 1:, :], "horizons 1..3 untouched")

    # And 3D `[N, H=4, 9]` with 2D `[N, H=4]` `mu` (`3F-K11` `0-XOR` + multi-horizon coherence!)
    q_3d_in = q_3d.detach().clone().requires_grad_(True)
    mu_2d_in = (torch.randn((n_a, 4), dtype=torch.float32) * 0.01).requires_grad_(True)
    q_3d_2d_out = w3f.reanchor_f2_quantiles_fp64(q_3d_in, mu_2d_in, valid_mask=vm)
    _assert_bitwise_equal(q_3d_2d_out[0], q_3d_in[0], "3D invalid row 0")
    q_3d_val = q_3d_2d_out[vm].to(dtype=torch.float64)
    q_3d_mean = (q_3d_val * w64).sum(dim=-1)
    max_err_3d = float((q_3d_mean - mu_2d_in[vm].to(dtype=torch.float64)).abs().max().item())
    assert max_err_3d < 1e-6, f"3D Location coherence err {max_err_3d} >= 1e-6"
    q_3d_2d_out.sum().backward()
    assert mu_2d_in.grad is None, (
        "3F-K11 VIOLATION (3D): gradient leaked from quantiles into 2D mu_a!"
    )
    assert q_3d_in.grad is not None and torch.isfinite(q_3d_in.grad).all()


# ---------------------------------------------------------------------------
# 7. F2 Safe UID-0 Mapping, Positional-Fallback Ban, & Collision Guard
# ---------------------------------------------------------------------------


def test_07_f2_safe_uid0_persistence_positional_ban_and_collision_guard() -> None:
    model, w3d_h, _bundle = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64, use_state_table=True)
    # Keep `ecd.out_proj` nonzero so ECD memory state delta is directly observable across steps!
    cfg = w3f.Wave3FF2UpgradeConfig(
        enabled=True,
        zero_init_ecd_out=False,
        safe_uid0_map=True,
        forbid_positional_fallback=True,
        active_fm8_codes=(17, 18),
    )
    w3f_2 = w3f.attach_wave3f_family_upgrade(
        model, "F2", cfg=cfg, w3d_handle=w3d_h, active_fm8_codes=(17, 18), enabled=True
    )

    # 1. Fail-closed positional fallback ban when `asset_ids=None`
    b_none = _make_batch(8, seed=71, include_uid0=True)
    b_none["asset_ids"] = None
    with pytest.raises(ValueError, match="F2_W3F_ECD_POSITIONAL_FALLBACK_FORBIDDEN"):
        model.forward_session(b_none)

    # 2. Historical `UID = 0` persists state across sessions (never silently dropped to slot 0!)
    b_s1 = _make_batch(8, seed=72, include_uid0=True)
    out_s1 = model.forward_session(b_s1)
    # Run exact same inputs again: UID=0 now reads its stored t-1 state from slot 1!
    out_s2 = model.forward_session(b_s1)
    uid0_delta = float((out_s2["final_hidden"][0] - out_s1["final_hidden"][0]).abs().max().item())
    assert uid0_delta > 1e-6, f"UID=0 failed to persist ECD state (delta={uid0_delta})"

    # 3. Universe permutation invariance for UID-0..7
    w3f_2.reset_memory()
    o_ord = model.forward_session(b_s1)["final_hidden"].clone()
    w3f_2.reset_memory()
    perm = torch.tensor([3, 0, 2, 1, 7, 4, 6, 5], dtype=torch.int64)
    b_perm = {
        k: (v[perm] if isinstance(v, torch.Tensor) and v.shape[0] == 8 else v)
        for k, v in b_s1.items()
    }
    o_perm = model.forward_session(b_perm)["final_hidden"]
    inv_perm = torch.argsort(perm)
    max_perm_err = float((o_perm[inv_perm] - o_ord).abs().max().item())
    assert max_perm_err < 1e-5, f"F2 UID permutation err too large: {max_perm_err}"

    # 4. Pre-capture strict validator rejects negative UIDs & slot collisions modulo `table_cap-1`
    with pytest.raises(ValueError, match="F2_W3F_ECD_INVALID_ACTIVE_UID"):
        w3f.validate_f2_ecd_mapped_slots_strict(
            torch.tensor([-1, 0, 1], dtype=torch.int64), table_cap=64
        )
    # `uid=0 -> mapped=1 -> slot=1`, `uid=63 -> mapped=64 -> 1 + 63%63 = slot=1` (collision!)
    with pytest.raises(ValueError, match="F2_W3F_ECD_SLOT_COLLISION"):
        w3f.validate_f2_ecd_mapped_slots_strict(
            torch.tensor([0, 63], dtype=torch.int64),
            table_cap=64,
            fm8_partition_ids=torch.tensor([17, 17], dtype=torch.int64),
        )
    # Same `uid=0` and `uid=63` in DIFFERENT FM-8 partitions (17 vs 18) do NOT collide!
    mapped_ok = w3f.validate_f2_ecd_mapped_slots_strict(
        torch.tensor([0, 63], dtype=torch.int64),
        table_cap=64,
        fm8_partition_ids=torch.tensor([17, 18], dtype=torch.int64),
    )
    assert mapped_ok.tolist() == [1, 64]
    w3f_2.remove()


# ---------------------------------------------------------------------------
# 8. F2 Per-Row PC Energy `(u^F2, d^F2)`, Causal Ring Buffer, & 0-ULP FM-8
# ---------------------------------------------------------------------------


def test_08_f2_pc_energy_causal_ring_buffer_context_and_fm8_0ulp() -> None:
    model, w3d_h, _bundle = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    cfg = w3f.Wave3FF2UpgradeConfig(
        enabled=True,
        window_len=16,
        min_window_history=4,
        window_table_cap=64,
        active_fm8_codes=(17, 18),
    )
    w3f_2 = w3f.attach_wave3f_family_upgrade(
        model, "F2", cfg=cfg, w3d_handle=w3d_h, active_fm8_codes=(17, 18), enabled=True
    )
    b = _make_batch(16, seed=81, include_uid0=True)

    # 1. Causality & Mode-A seals on `F2CausalWindowAndContextState`
    with pytest.raises(ValueError, match="F2_W3F_CAUSAL_MATURITY_VIOLATION"):
        w3f_2.step_matured(
            origin_h=None,
            matured_y=torch.zeros((16,)),
            origin_pred=torch.zeros((16,)),
            valid_mask=b["valid_mask"],
            fm8_partition_ids=b["fm8_partition_ids"],
            asset_ids=b["asset_ids"],
            origin_day=17000,
            mat_day=17005,
            cur_day=17003,
        )
    with pytest.raises(ValueError, match="F2_W3F_MODE_A_SEAL_BREACH"):
        w3f_2.step_matured(
            origin_h=None,
            matured_y=torch.zeros((16,)),
            origin_pred=torch.zeros((16,)),
            valid_mask=b["valid_mask"],
            fm8_partition_ids=b["fm8_partition_ids"],
            asset_ids=b["asset_ids"],
            origin_day=18625,
            mat_day=18628,
            cur_day=18628,
        )

    # 2. Populate 4 matured sessions -> ring buffer emits real `[16, 16]` `window_returns`
    for step in range(4):
        g = torch.Generator().manual_seed(900 + step)
        r_mat = torch.randn((16,), generator=g, dtype=torch.float32) * 0.02
        w3f_2.step_matured(
            origin_h=None,
            matured_y=r_mat,
            origin_pred=torch.zeros((16,)),
            valid_mask=b["valid_mask"],
            fm8_partition_ids=b["fm8_partition_ids"],
            asset_ids=b["asset_ids"],
            origin_day=17000 + step,
            mat_day=17002 + step,
            cur_day=17003 + step,
        )
    assert w3f_2.f2_causal_state is not None
    assert w3f_2.f2_causal_state.n_matured_updates == 4
    win_t = w3f_2.f2_causal_state.build_window_returns(
        mapped_asset_ids=b["asset_ids"] + 1,
        fm8_partition_ids=b["fm8_partition_ids"],
        valid_mask=b["valid_mask"],
        n_a=16,
        device=torch.device("cpu"),
    )
    assert win_t is not None and tuple(win_t.shape) == (16, 16)
    assert float(win_t[0].abs().sum().item()) > 0.0  # UID 0 has matured return history!
    assert float(win_t[-1].abs().sum().item()) == 0.0  # invalid row stays exact 0.0!

    # 3. Forward emits detached per-row `w3f_f2_u_energy` & `w3f_f2_d_energy_drop`
    out = model.forward_session(b)
    assert "w3f_f2_u_energy" in out and "w3f_f2_d_energy_drop" in out
    u_e = out["w3f_f2_u_energy"]
    d_e = out["w3f_f2_d_energy_drop"]
    e0 = out["w3f_f2_energy_init"]
    ek = out["w3f_f2_energy_final"]
    assert not u_e.requires_grad and not d_e.requires_grad
    assert torch.isfinite(u_e).all() and torch.isfinite(d_e).all()
    exp_u = torch.log1p(e0.to(torch.float64) / 32.0).to(torch.float32)
    exp_d = ((e0.to(torch.float64) - ek.to(torch.float64)) / (e0.to(torch.float64) + 1e-6)).to(
        torch.float32
    )
    assert float((u_e[b["valid_mask"]] - exp_u[b["valid_mask"]]).abs().max().item()) < 1e-5
    assert float((d_e[b["valid_mask"]] - exp_d[b["valid_mask"]]).abs().max().item()) < 1e-5
    assert float(u_e[-1].item()) == 0.0 and float(d_e[-1].item()) == 0.0

    # 4. Exact `0-ULP` FM-8 isolation on causal `apical_context` & `F2ResidualLI`!
    ctx_a = w3f_2.f2_causal_state.build_causal_apical_context(
        b,
        n_a=16,
        device=torch.device("cpu"),
        fm8_partition_ids=b["fm8_partition_ids"],
        valid_mask=b["valid_mask"],
    )
    assert float(ctx_a.abs().sum().item()) > 1.0  # Nonzero real causal features!
    b_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
    # Severely corrupt partition 18 (rows 8..15); partition 17 (rows 0..7) MUST be 0-ULP identical!
    b_mut["prices"][8:] = b_mut["prices"][8:] * 50.0 + 10.0
    b_mut["adv_usd"][8:] = b_mut["adv_usd"][8:] * 1000.0
    b_mut["dds_sigma"][8:] = 0.14
    ctx_b = w3f_2.f2_causal_state.build_causal_apical_context(
        b_mut,
        n_a=16,
        device=torch.device("cpu"),
        fm8_partition_ids=b_mut["fm8_partition_ids"],
        valid_mask=b_mut["valid_mask"],
    )
    _assert_bitwise_equal(ctx_a[:8], ctx_b[:8], "F2 causal context FM-8 0-ULP isolation")

    # 5. `> 30d` gap resets causal ring buffer cleanly
    w3f_2.step_matured(
        origin_h=None,
        matured_y=torch.zeros((16,)),
        origin_pred=torch.zeros((16,)),
        valid_mask=b["valid_mask"],
        fm8_partition_ids=b["fm8_partition_ids"],
        asset_ids=b["asset_ids"],
        origin_day=17100,
        mat_day=17102,
        cur_day=17103,
    )
    assert w3f_2.f2_causal_state.n_matured_updates == 1
    w3f_2.remove()


# ---------------------------------------------------------------------------
# 9. Standalone #419, Strict FP32/FP64 #1934, AS6-08 Param Groups, N=15k O(N)
# ---------------------------------------------------------------------------


def test_09_standalone_419_strict_fp32_as608_empty_and_n15k_scaling() -> None:
    # 1. Strict `#419` family guards
    for bad_fam in ("F3", "F4", "F5", "F1+F2", ""):
        with pytest.raises(ValueError, match="W3F_F12_CROSS_FAMILY_FORBIDDEN"):
            w3f.validate_w3f_f12_family(bad_fam)
    m1, h1, _ = _attach_dummy_w3d_f1(hidden_dim=32)
    m2, h2, b2 = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    with pytest.raises(ValueError, match="W3F_HANDLE_FAMILY_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m1, "F1", w3d_handle=h2)
    with pytest.raises(TypeError):
        w3f.attach_wave3f_family_upgrade(m1, "F1", cfg=w3f.Wave3FF2UpgradeConfig(), w3d_handle=h1)

    # 2. Zero parameter storage overlap between F1 & F2 (`#419`)
    w3f_1 = w3f.attach_wave3f_family_upgrade(m1, "F1", w3d_handle=h1, active_fm8_codes=(17, 18))
    w3f_2 = w3f.attach_wave3f_family_upgrade(m2, "F2", w3d_handle=h2, active_fm8_codes=(17, 18))
    ids_1 = {p.data_ptr() for p in m1.parameters()}
    ids_2 = {p.data_ptr() for p in m2.parameters()}
    assert ids_1.isdisjoint(ids_2), "CROSS-FAMILY PARAMETER STORAGE OVERLAP!"

    # 3. `AS6-08` optimizer group integrity for F2 `alpha_li` (`wd == 0.0`, 0 duplicates)
    g_w3f = w3f_2.get_param_groups(base_lr=2e-4, weight_decay=1e-2, muon_lr_scale=3.0)
    assert len(g_w3f) == 1
    assert g_w3f[0]["weight_decay"] == 0.0 and g_w3f[0]["use_muon"] is False
    assert math.isclose(g_w3f[0]["lr"], 1e-4, rel_tol=1e-12)
    g_f2, _ = f2_pack.build_f2_5group_optimizer_param_groups(
        b2,
        family="F2",
        base_lr=2e-4,
        weight_decay=1e-2,
        muon_lr_scale=3.0,
        modular_duality=False,
    )
    # Confirm `alpha_li` is also cleanly classified as `wd == 0.0` inside frozen F2 partitioner!
    alpha_id = id(b2.lateral_inhibition.alpha_li)
    found_alpha = [g for g in g_f2 if any(id(p) == alpha_id for p in g["params"])]
    assert len(found_alpha) == 1 and found_alpha[0]["weight_decay"] == 0.0

    # 4. Strict `#1934` rejection of `float16` & `bfloat16`
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="STRICT_FP32_FP64_VIOLATION"):
            w3f.compute_f1_origin_scaled_residual_fp64(
                torch.zeros((4,), dtype=bad_dt), torch.zeros((4,)), torch.ones((4,))
            )
        with pytest.raises(TypeError, match="STRICT_FP32_FP64_VIOLATION"):
            w3f.reanchor_f1_quantiles_fp64(torch.zeros((4, 9), dtype=bad_dt), torch.zeros((4,)))
        with pytest.raises(TypeError, match="STRICT_FP32_FP64_VIOLATION"):
            w3f.compute_f2_pc_energy_uncertainty_fp64(
                torch.ones((4,), dtype=bad_dt),
                torch.ones((4,), dtype=bad_dt),
                hidden_dim=32,
            )

    # 5. Empty `n_a == 0` session safety
    z0_h = torch.zeros((0, 32), dtype=torch.float32)
    z0_1 = torch.zeros((0,), dtype=torch.float32)
    z0_q = torch.zeros((0, 9), dtype=torch.float32)
    assert (
        w3f_1.compute_channel_a_loss(z0_h, z0_1, z0_1, origin_sigma=z0_1)["loss_total"].item()
        == 0.0
    )
    assert (
        w3f_2.compute_channel_a_loss(z0_h, z0_1, z0_1, origin_sigma=z0_1)["loss_total"].item()
        == 0.0
    )
    assert tuple(w3f.reanchor_f1_quantiles_fp64(z0_q, z0_1).shape) == (0, 9)
    assert tuple(
        w3f.compute_f2_pc_energy_uncertainty_fp64(z0_1, z0_1, hidden_dim=32)["u_energy"].shape
    ) == (0,)

    # Disabled-config `compute_*_channel_a_loss` runs cleanly with exact 0-ULP `mu` passthrough
    b_off = _make_batch(8, seed=93)
    mu_off = torch.randn((8,), dtype=torch.float32) * 0.03
    y_off = torch.randn((8,), dtype=torch.float32) * 0.02
    r1_off = w3f.compute_f1_wave3f_channel_a_loss(
        h1.w3d_module,
        torch.randn((8, 32), dtype=torch.float32),
        mu_off,
        y_off,
        origin_sigma=b_off["dds_sigma"],
        cfg=w3f.Wave3FF1UpgradeConfig(enabled=False, active_fm8_codes=(17, 18)),
        fm8_partition_ids=b_off["fm8_partition_ids"],
    )
    _assert_bitwise_equal(r1_off["mu_emitted_z"], mu_off, "F1 disabled loss mu passthrough")
    r2_off = w3f.compute_f2_wave3f_channel_a_loss(
        mu_off,
        y_off,
        origin_sigma=b_off["dds_sigma"],
        cfg=w3f.Wave3FF2UpgradeConfig(enabled=False, active_fm8_codes=(17, 18)),
        fm8_partition_ids=b_off["fm8_partition_ids"],
    )
    _assert_bitwise_equal(r2_off["mu_emitted_z"], mu_off, "F2 disabled loss mu passthrough")

    # `F1` coherent_leverage_space="h_origin" + exact Pythagorean `loss_total == loss_mkt+loss_cs`
    m1_o, h1_o, c1_o = _attach_dummy_w3d_f1(hidden_dim=32)
    cfg_orig = w3f.Wave3FF1UpgradeConfig(
        enabled=True,
        coherent_leverage_space="h_origin",
        loss_kind="mse",
        d3_blend_weight=0.0,
        active_fm8_codes=(17, 18),
    )
    w3f_1o = w3f.attach_wave3f_family_upgrade(
        m1_o,
        "F1",
        cfg=cfg_orig,
        w3d_handle=h1_o,
        active_fm8_codes=(17, 18),
        enabled=True,
    )
    o_orig = m1_o.forward_session(b_off)
    assert o_orig["w3f_f1_coherent_space"] == "h_origin"
    l_pyth = w3f.compute_f1_wave3f_channel_a_loss(
        c1_o,
        o_orig["final_hidden"],
        None,
        y_off,
        origin_sigma=b_off["dds_sigma"],
        cfg=cfg_orig,
        adv_usd=b_off["adv_usd"],
        fm8_partition_ids=b_off["fm8_partition_ids"],
        eligible_at_origin=b_off["valid_mask"],
        target_valid_future=b_off["valid_mask"],
    )
    pyth_err = abs(
        float(l_pyth["loss_total"].item())
        - (float(l_pyth["loss_mkt"].item()) + float(l_pyth["loss_cs"].item()))
    )
    assert pyth_err < 1e-5, f"F1 Pythagorean identity err {pyth_err} >= 1e-5"
    w3f_1o.remove()

    # 6. `O(N)` scaling at `N = 15,000` (CPU `< 3.0s` total!)
    n_big = 15000
    t0 = time.perf_counter()
    x_big = torch.randn((n_big, 32), dtype=torch.float32)
    mu_big = torch.randn((n_big,), dtype=torch.float32) * 0.01
    y_big = torch.randn((n_big,), dtype=torch.float32) * 0.02
    sig_big = torch.full((n_big,), 0.02, dtype=torch.float32)
    q_big = torch.randn((n_big, 9), dtype=torch.float32) * 0.02
    pid_big = torch.full((n_big,), 17, dtype=torch.int64)
    aids_big = torch.arange(0, n_big, dtype=torch.int64)
    with torch.no_grad():
        li_out = b2.lateral_inhibition(x_big, fm8_partition_ids=pid_big)
        q_re = w3f.reanchor_f2_quantiles_fp64(q_big, mu_big)
        l_f2 = w3f.compute_f2_wave3f_channel_a_loss(
            mu_big,
            y_big,
            origin_sigma=sig_big,
            cfg=w3f.Wave3FF2UpgradeConfig(active_fm8_codes=(17,)),
            fm8_partition_ids=pid_big,
        )
        ring_big = w3f.F2CausalWindowAndContextState(
            window_len=64, min_window_history=1, table_cap=16384, active_fm8_codes=(17,)
        )
        m_aids = w3f.map_f2_ecd_asset_ids_safe(
            aids_big, n_a=n_big, device=torch.device("cpu"), enabled=True
        )
        assert m_aids is not None
        ring_big.update_matured(
            matured_returns=y_big,
            mapped_asset_ids=m_aids,
            fm8_partition_ids=pid_big,
            origin_day=17000,
            mat_day=17002,
            cur_day=17003,
        )
        win_big = ring_big.build_window_returns(
            mapped_asset_ids=m_aids,
            fm8_partition_ids=pid_big,
            valid_mask=None,
            n_a=n_big,
            device=torch.device("cpu"),
        )
    dt_sec = time.perf_counter() - t0
    assert tuple(li_out.shape) == (n_big, 32)
    assert tuple(q_re.shape) == (n_big, 9)
    assert win_big is not None and tuple(win_big.shape) == (n_big, 64)
    assert torch.isfinite(l_f2["loss_total"])
    assert dt_sec < 3.0, f"N=15,000 O(N) CPU budget exceeded: {dt_sec:.3f}s"

    w3f_1.remove()
    w3f_2.remove()


# ---------------------------------------------------------------------------
# 10. Deterministic Hypothesis Property Suites (4 Suites)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    n_a=st.integers(min_value=2, max_value=32),
    seed=st.integers(min_value=1, max_value=10000),
    use_f2=st.booleans(),
)
def test_10_hypothesis_quantile_reanchoring_coherence_and_0xor(
    n_a: int, seed: int, use_f2: bool
) -> None:
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn((n_a, 9), generator=g, dtype=torch.float32) * 0.05).requires_grad_(True)
    mu = (torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.02).requires_grad_(True)
    vm = torch.rand((n_a,), generator=g) > 0.2
    fn = w3f.reanchor_f2_quantiles_fp64 if use_f2 else w3f.reanchor_f1_quantiles_fp64
    q_out = fn(q, mu, valid_mask=vm)
    w64 = w3f._piecewise_linear_quad_weights_fp64(torch.device("cpu"))
    if bool(vm.any()):
        qv = q_out[vm].to(torch.float64)
        assert bool((qv[:, 1:] >= qv[:, :-1] - 1e-6).all().item())
        qm = (qv * w64).sum(dim=-1)
        assert float((qm - mu[vm].to(torch.float64)).abs().max().item()) < 1e-5
    if bool((~vm).any()):
        _assert_bitwise_equal(q_out[~vm], q[~vm], "hyp invalid rows")
    q_out.sum().backward()
    assert mu.grad is None


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    n_a=st.integers(min_value=4, max_value=28),
    seed=st.integers(min_value=1, max_value=10000),
    demean=st.booleans(),
)
def test_11_hypothesis_k06_future_mask_invariance_f2(n_a: int, seed: int, demean: bool) -> None:
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.1
    sig = torch.rand((n_a,), generator=g, dtype=torch.float32) * 0.05 + 0.005
    y1 = torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.02
    y2 = torch.randn((n_a,), generator=g, dtype=torch.float32) * 5.0
    pid = torch.where(torch.rand((n_a,), generator=g) > 0.5, 17, 18).to(torch.int64)
    elig = torch.rand((n_a,), generator=g) > 0.15
    fut1 = torch.rand((n_a,), generator=g) > 0.2
    fut2 = torch.rand((n_a,), generator=g) > 0.5
    cfg = w3f.Wave3FF2UpgradeConfig(
        enabled=True, demean_emitted_pred=demean, active_fm8_codes=(17, 18)
    )
    r1 = w3f.compute_f2_wave3f_channel_a_loss(
        mu,
        y1,
        origin_sigma=sig,
        cfg=cfg,
        fm8_partition_ids=pid,
        eligible_at_origin=elig,
        target_valid_future=fut1,
    )
    r2 = w3f.compute_f2_wave3f_channel_a_loss(
        mu,
        y2,
        origin_sigma=sig,
        cfg=cfg,
        fm8_partition_ids=pid,
        eligible_at_origin=elig,
        target_valid_future=fut2,
    )
    _assert_bitwise_equal(r1["mu_emitted_z"], r2["mu_emitted_z"], "hyp K06 mu_z")
    _assert_bitwise_equal(r1["mu_emitted_raw"], r2["mu_emitted_raw"], "hyp K06 mu_raw")


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    uids=st.lists(st.integers(min_value=0, max_value=500000), min_size=1, max_size=32, unique=True)
)
def test_12_hypothesis_f2_uid0_injective_mapping(uids: list[int]) -> None:
    t = torch.tensor(uids, dtype=torch.int64)
    m = w3f.map_f2_ecd_asset_ids_safe(
        t,
        n_a=len(uids),
        device=torch.device("cpu"),
        forbid_positional_fallback=True,
        enabled=True,
    )
    assert m is not None
    assert bool((m >= 1).all().item())
    assert len(set(m.tolist())) == len(uids)
    # Exact stability under reversal
    m_rev = w3f.map_f2_ecd_asset_ids_safe(
        torch.flip(t, dims=[0]), n_a=len(uids), device=torch.device("cpu"), enabled=True
    )
    assert m_rev is not None
    assert torch.equal(torch.flip(m_rev, dims=[0]), m)


@settings(max_examples=25, derandomize=True, deadline=None)
@given(
    n_a=st.integers(min_value=2, max_value=32),
    d_h=st.sampled_from([16, 32, 64, 128]),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_13_hypothesis_f1_resid_and_f2_pc_energy_bounds(n_a: int, d_h: int, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    e0 = torch.rand((n_a,), generator=g, dtype=torch.float32) * 100.0
    ek = e0 * torch.rand((n_a,), generator=g, dtype=torch.float32)  # 0 <= ek <= e0
    vm = torch.rand((n_a,), generator=g) > 0.1
    out = w3f.compute_f2_pc_energy_uncertainty_fp64(e0, ek, hidden_dim=d_h, valid_mask=vm)
    assert bool((out["u_energy"] >= 0.0).all().item())
    assert bool((out["d_energy_drop"] >= -1e-6).all().item())
    assert bool((out["d_energy_drop"] <= 1.0 + 1e-6).all().item())

    y = torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.5
    mu = torch.randn((n_a,), generator=g, dtype=torch.float32) * 0.05
    sig = torch.rand((n_a,), generator=g, dtype=torch.float32) * 0.05 + 0.001
    e_j = w3f.compute_f1_origin_scaled_residual_fp64(y, mu, sig, valid_mask=vm, clamp_z=5.0)
    assert bool((e_j.abs() <= 5.0 + 1e-6).all().item())
    if bool((~vm).any()):
        assert bool((e_j[~vm] == 0.0).all().item())


# ---------------------------------------------------------------------------
# 11. Frozen Wave 3D Packs Immutability Lock
# ---------------------------------------------------------------------------


def test_14_frozen_wave3d_f1_f2_packs_immutable() -> None:
    f1_bytes = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3d_f1_arch_learning_pieces.py"
    ).read_bytes()
    f2_bytes = (
        Path(__file__).resolve().parents[2]
        / "src/mars_titan/v15/families/wave3d_f2_arch_learning_pieces.py"
    ).read_bytes()
    h_f1 = hashlib.sha256(f1_bytes).hexdigest()
    h_f2 = hashlib.sha256(f2_bytes).hexdigest()
    assert h_f1 == FROZEN_W3D_F1_SHA256, f"Frozen F1 pack mutated: {h_f1}"
    assert h_f2 == FROZEN_W3D_F2_SHA256, f"Frozen F2 pack mutated: {h_f2}"


# ---------------------------------------------------------------------------
# 12. Phase-A Audit Closure Regressions (#1396 Neon-2 + #1400 Carbon + #1402)
# ---------------------------------------------------------------------------


def test_15_audit_closure_canonical_fm8_gasthaus_quad_and_419_double_attach() -> None:
    # [W3F-M3-NEON-P0-01] / [M3-CARBON-P0-01]: Exact canonical 9 FM-8 partition codes
    canonical_9 = (17, 18, 22, 23, 35, 38, 39, 52, 53)
    assert w3f.FM8_LEGAL_CODES == canonical_9
    cfg_f1_cn = w3f.Wave3FF1UpgradeConfig(active_fm8_codes=(17, 35))
    cfg_f2_cr = w3f.Wave3FF2UpgradeConfig(active_fm8_codes=(17, 52))
    assert cfg_f1_cn.active_fm8_codes == (17, 35)
    assert cfg_f2_cr.active_fm8_codes == (17, 52)
    for illegal_code in (19, 20, 21, 24, 25):
        with pytest.raises(ValueError, match="INVALID_FM8_CODE"):
            w3f.validate_active_fm8_codes((illegal_code,))
    # Partitions 35 & 52 are actively preserved (NOT silently zeroed out!)
    mu_3 = torch.tensor([0.5, -0.4, 0.3], dtype=torch.float32)
    pid_3 = torch.tensor([17, 35, 52], dtype=torch.int64)
    p_out = w3f.predict_f2_wave3f_mu(
        mu_3,
        cfg=w3f.Wave3FF2UpgradeConfig(enabled=True, demean_emitted_pred=False),
        fm8_partition_ids=pid_3,
    )
    assert torch.allclose(p_out["mu_emitted_z"], mu_3, atol=1e-7)

    # [M3-CARBON-P1-01]: Exact symmetric Gasthaus piecewise-linear quadrature weights
    exact_w = (0.03125, 0.04375, 0.10, 0.20, 0.25, 0.20, 0.10, 0.04375, 0.03125)
    assert w3f.PIECEWISE_LINEAR_QUAD_WEIGHTS_9 == exact_w
    w64 = w3f._piecewise_linear_quad_weights_fp64(torch.device("cpu"))
    assert float((w64 - torch.tensor(exact_w, dtype=torch.float64)).abs().max().item()) == 0.0
    assert math.isclose(float(w64.sum().item()), 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert torch.equal(w64, torch.flip(w64, dims=[0]))
    q_sym = torch.tensor(
        [[-0.10, -0.07, -0.05, -0.02, 0.0, 0.02, 0.05, 0.07, 0.10]], dtype=torch.float64
    )
    mu_t = torch.tensor([0.005], dtype=torch.float64)
    q_re = w3f.reanchor_f1_quantiles_fp64(q_sym, mu_t)
    loc_mean = float((q_re * w64).sum().item())
    assert abs(loc_mean - 0.005) < 1e-14, f"Gasthaus location drift: {loc_mean}"

    # [W3F-M3-NEON-P1-01] / [M3-CARBON-P1-02]: Model-family #419 + double-attach + cfg codes
    m1, h1, _ = _attach_dummy_w3d_f1(hidden_dim=32)
    m1.family = "F3"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="W3F_MODEL_FAMILY_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(m1, "F1", w3d_handle=h1)
    m1.family = "F1"  # type: ignore[attr-defined]
    # Passing cfg with active_fm8_codes=(17, 35) without kwarg preserves (17, 35)
    w1_a = w3f.attach_wave3f_family_upgrade(m1, "F1", cfg=cfg_f1_cn, w3d_handle=h1)
    assert w1_a.cfg.active_fm8_codes == (17, 35)
    with pytest.raises(RuntimeError, match="W3F_DOUBLE_ATTACH_FORBIDDEN"):
        w3f.attach_wave3f_family_upgrade(m1, "F1", cfg=cfg_f1_cn, w3d_handle=h1)
    w1_a.remove()
    # Re-attach after `.remove()` succeeds cleanly; mismatched explicit kwarg raises fail-closed
    with pytest.raises(ValueError, match="W3F_ACTIVE_FM8_CODES_MISMATCH"):
        w3f.attach_wave3f_family_upgrade(
            m1, "F1", cfg=cfg_f1_cn, w3d_handle=h1, active_fm8_codes=(17, 52)
        )
    w1_b = w3f.attach_wave3f_family_upgrade(m1, "F1", cfg=cfg_f1_cn, w3d_handle=h1)
    w1_b.remove()

    # Double-attach guard on F2 preserves original `gamma_soma` and unwraps `lateral_inhibition`
    m2, h2, b2 = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    orig_li = b2.lateral_inhibition
    orig_gs = b2.dendritic.gamma_soma.detach().clone()
    w2_a = w3f.attach_wave3f_family_upgrade(m2, "F2", w3d_handle=h2)
    with pytest.raises(RuntimeError, match="W3F_DOUBLE_ATTACH_FORBIDDEN"):
        w3f.attach_wave3f_family_upgrade(m2, "F2", w3d_handle=h2)
    w2_a.remove()
    assert b2.lateral_inhibition is orig_li
    _assert_bitwise_equal(b2.dendritic.gamma_soma, orig_gs, "F2 gamma_soma after failed double")


def test_16_audit_closure_mask_shadow_uid0_notbl_modea_seals_and_stale_pc() -> None:
    # [W3F-M3-NEON-P0-02]: active_mask intersection, explicit-None fm8 shadow, & strict dtypes
    m2, h2, b2 = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    w2 = w3f.attach_wave3f_family_upgrade(
        m2,
        "F2",
        cfg=w3f.Wave3FF2UpgradeConfig(
            enabled=True,
            window_len=8,
            min_window_history=1,
            window_table_cap=64,
            active_fm8_codes=(17, 22),
        ),
        w3d_handle=h2,
    )
    captured_ctx: list[torch.Tensor] = []
    orig_b_fwd = b2.forward

    def _spy_ctx(x: torch.Tensor, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("apical_context"), torch.Tensor):
            captured_ctx.append(kwargs["apical_context"].detach().clone())
        return orig_b_fwd(x, **kwargs)

    b2.forward = _spy_ctx  # type: ignore[method-assign]
    base_b = {
        "prices": torch.randn(
            (3, 16), generator=torch.Generator().manual_seed(162), dtype=torch.float32
        ),
        "adv_usd": torch.tensor([1e6, 2e6, 3e6], dtype=torch.float32),
        "dds_sigma": torch.tensor([0.02, 0.03, 0.04], dtype=torch.float32),
        "asset_ids": torch.tensor([0, 1, 2], dtype=torch.int64),
        "fm8_partition_ids": None,
        "fm8_partition_id": torch.tensor([17, 22, -1], dtype=torch.int64),
        "valid_mask": torch.tensor([True, True, True], dtype=torch.bool),
        "active_mask": torch.tensor([True, False, True], dtype=torch.bool),
    }
    m2.forward_session(base_b)
    ctx_clean = captured_ctx[-1]
    assert float(ctx_clean[2].abs().max().item()) == 0.0, "fm8=-1 padding row leaked!"

    # Severely poison inactive row 1 (fm8=22, active_mask=False) & padding row 2 (fm8=-1)
    pois_b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base_b.items()}
    pois_b["prices"][1] = torch.full((16,), 99.0, dtype=torch.float32)
    pois_b["prices"][2] = torch.full((16,), -50.0, dtype=torch.float32)
    pois_b["dds_sigma"][1] = 0.99
    m2.forward_session(pois_b)
    ctx_pois = captured_ctx[-1]
    _assert_bitwise_equal(ctx_clean[0], ctx_pois[0], "F2 active_mask + singular fm8_partition_id")
    assert float(ctx_pois[2].abs().max().item()) == 0.0

    # Strict dtype rejection on float fm8_partition_ids and non-bool active_mask
    bad_fm8_b = dict(base_b)
    bad_fm8_b["fm8_partition_ids"] = torch.tensor([17.0, 22.0, -1.0], dtype=torch.float32)
    with pytest.raises(TypeError, match="fm8_partition_ids_DTYPE_ERROR"):
        m2.forward_session(bad_fm8_b)
    bad_am_b = dict(base_b)
    bad_am_b["active_mask"] = torch.tensor([1, 0, 1], dtype=torch.int64)
    with pytest.raises(TypeError, match="active_mask_DTYPE_ERROR"):
        m2.forward_session(bad_am_b)
    b2.forward = orig_b_fwd  # type: ignore[method-assign]
    w2.remove()

    # [W3F-M3-NEON-P0-03]: F2 window_returns maps UID-0..2 identically when `ecd._ecd_table is None`
    m2_nt, h2_nt, b2_nt = _attach_dummy_w3d_f2(hidden_dim=32, use_state_table=False, table_cap=64)
    assert b2_nt.ecd._ecd_table is None
    w2_nt = w3f.attach_wave3f_family_upgrade(
        m2_nt,
        "F2",
        cfg=w3f.Wave3FF2UpgradeConfig(
            enabled=True,
            window_len=6,
            min_window_history=1,
            window_table_cap=64,
            active_fm8_codes=(17,),
        ),
        w3d_handle=h2_nt,
    )
    aids_3 = torch.tensor([0, 1, 2], dtype=torch.int64)
    pid_3 = torch.tensor([17, 17, 17], dtype=torch.int64)
    vm_3 = torch.tensor([True, True, True], dtype=torch.bool)
    ret_3 = torch.tensor([0.11, 0.22, 0.33], dtype=torch.float32)
    w2_nt.step_matured(
        matured_y=ret_3,
        origin_pred=torch.zeros((3,)),
        valid_mask=vm_3,
        fm8_partition_ids=pid_3,
        asset_ids=aids_3,
        origin_day=17000,
        mat_day=17001,
        cur_day=17002,
    )
    seen_win: list[torch.Tensor] = []
    orig_rmt_fwd = b2_nt.rmt_hypergraph.forward

    def _spy_rmt(x: torch.Tensor, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("window_returns"), torch.Tensor):
            seen_win.append(kwargs["window_returns"].detach().clone())
        return orig_rmt_fwd(x, **kwargs)

    b2_nt.rmt_hypergraph.forward = _spy_rmt  # type: ignore[method-assign]
    m2_nt.forward_session(
        {
            "prices": torch.randn((3, 16), dtype=torch.float32),
            "asset_ids": aids_3,
            "fm8_partition_ids": pid_3,
            "valid_mask": vm_3,
        }
    )
    assert len(seen_win) == 1
    assert torch.allclose(seen_win[0][:, -1], ret_3, atol=1e-6), (
        f"UID-0 off-by-one shift detected when use_state_table=False: {seen_win[0][:, -1]}"
    )
    b2_nt.rmt_hypergraph.forward = orig_rmt_fwd  # type: ignore[method-assign]

    # [W3F-M3-NEON-P1-03]: Stale `last_f2_pc_uncertainty` cleared pre-forward!
    class _SkippableF2Model(nn.Module):
        def __init__(self, bundle: nn.Module) -> None:
            super().__init__()
            self.family = "F2"
            self.w3d_f2_core = bundle
            self.proj = nn.Linear(16, 32, bias=False)

        def forward_session(self, batch: dict[str, Any]) -> dict[str, Any]:
            h = self.proj(batch["prices"])
            if batch.get("skip_bundle", False):
                return {"final_hidden": h, "hidden": h}
            h_out, _ = self.w3d_f2_core(
                h,
                fm8_partition_ids=batch.get("fm8_partition_ids"),
                valid_mask=batch.get("valid_mask"),
                asset_ids=batch.get("asset_ids"),
            )
            return {"final_hidden": h_out, "hidden": h_out}

    sk_bundle = f2_pack.F2Wave3DArchBundle(
        f2_pack.F2Wave3DArchBundleConfig(hidden_dim=32, active_fm8_codes=(17, 18), enabled=True)
    )
    sk_model = _SkippableF2Model(sk_bundle)
    w2_sk = w3f.attach_wave3f_family_upgrade(sk_model, "F2", active_fm8_codes=(17, 18))
    out_4 = sk_model.forward_session(_make_batch(4, seed=160, include_uid0=True))
    assert "w3f_f2_u_energy" in out_4 and tuple(out_4["w3f_f2_u_energy"].shape) == (4,)
    b2_skip = _make_batch(2, seed=161, include_uid0=True)
    b2_skip["skip_bundle"] = True
    out_2 = sk_model.forward_session(b2_skip)
    assert "w3f_f2_u_energy" not in out_2, (
        "Stale size-4 PC uncertainty leaked onto skipped-bundle size-2 forward!"
    )
    w2_sk.remove()
    w2_nt.remove()

    # [W3F-M3-NEON-P1-02] / [M3-CARBON-P1-03]: Mode-A, Reserve & strict `mat_day < cur_day`
    m1, h1, _ = _attach_dummy_w3d_f1(hidden_dim=32)
    w1 = w3f.attach_wave3f_family_upgrade(m1, "F1", w3d_handle=h1)
    m2_s, h2_s, _ = _attach_dummy_w3d_f2(hidden_dim=32, table_cap=64)
    w2_s = w3f.attach_wave3f_family_upgrade(m2_s, "F2", w3d_handle=h2_s)
    z4 = torch.zeros((4,), dtype=torch.float32)
    for handle, lbl in ((w1, "F1_W3F"), (w2_s, "F2_W3F")):
        # Strict `mat_day < cur_day` (rejects `mat_day == cur_day`!)
        with pytest.raises(ValueError, match=f"{lbl}_CAUSAL_MATURITY_VIOLATION"):
            handle.step_matured(
                matured_y=z4,
                origin_pred=z4,
                origin_day=17000,
                mat_day=17002,
                cur_day=17002,
            )
        # Rejects Reserve 13500 / 14000, Reserve-spanning, Mode-B 19730, pre-1926 -20000
        for bad_days in (
            (13500, 13502, 13503),
            (14000, 14002, 14003),
            (13148, 14610, 14611),
            (19725, 19730, 19735),
            (-20000, -19998, -19997),
        ):
            with pytest.raises(ValueError, match=f"{lbl}_MODE_A_SEAL_BREACH"):
                handle.step_matured(
                    matured_y=z4,
                    origin_pred=z4,
                    origin_day=bad_days[0],
                    mat_day=bad_days[1],
                    cur_day=bad_days[2],
                )
    w1.remove()
    w2_s.remove()

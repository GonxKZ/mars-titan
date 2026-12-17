#!/usr/bin/env python3
"""Hostile First-Principles Verification Suite for ``wave3h_contrastive_mtl_5families.py``.

Covers all #1526 + #1491 (R1/R2) contracts on CPU-only FP32/FP64:
- Mode-A / Reserve / EVAL / Mode-B / path-firewall / FM-8 seals (active even when OFF)
- #1934 FP32/FP64 purity & ambient ``torch.amp.autocast(bfloat16)`` immunity
- ``enabled=False`` 0-ULP (-0.0 bit-exact), 0 params, 0 buffers, 0 RNG draws + ``.remove()``
- Pillar A: ``PolarRDVolRnCLoss3H`` exact Euler 0-homogeneity & FM-8 0-ULP isolation
- Pillar A: ``AffineTangentPreferenceLoss3H`` (Theorem A4) >10,000x var-drift cut & F5 spread freeze
- Pillar B: ``PLEHARSkipFiLMHead3H`` exact 0-ULP stop-grad, Linear-HAR extrapolation, O2O=ID1+ON1
- Pillar B: ``SharedExpertCAGradStep3H`` exact FP64 dual parity & Asym-PCGrad guaranteed descent
- Zero hot-path host sync spy across every module and loss
- Pre-layer NaN/Inf sanitization on masked rows (``fm8=-1``, ``valid_mask=False``, ``ERA_ABSENT``)
  and empty ``N == 0`` batches
- All 5/5 standalone families (``F1..F5``) FP64 invariants (``SO(2)``, ``L//2 pass2_gate``,
  ``F4 +50*sigma`` contraction, ``F5 -1/7`` QR-simplex) & ``#419`` isolation
- Tier-1 non-vacuous ``Z3 5.5.0`` universal SMT proofs & ``scoringrules 0.11.0`` (< 1e-12) parity
- 3 deterministic Hypothesis property suites (``derandomize=True, database=None``)
"""

from __future__ import annotations

import ast
import math
import pathlib
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

import mars_titan.v15.families.wave3h_contrastive_mtl_5families as w3h

torch.set_num_threads(1)


# ==============================================================================
# Helper Toy Standalone Models (Strictly Isolated F1..F5, No Cross-Mixing)
# ==============================================================================


class _StandaloneFamilyTensorModel(nn.Module):
    def __init__(self, family: str, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = dim
        self.lin = nn.Linear(dim, dim, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        *,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        x_har: Tensor | None = None,
        era_present_mask: Tensor | None = None,
    ) -> Tensor:
        _ = (fm8_ids, valid_mask, x_har, era_present_mask)
        return self.lin(x)


class _StandaloneFamilyDictModel(nn.Module):
    def __init__(self, family: str, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = dim
        self.lin = nn.Linear(dim, dim, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        *,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        x_har: Tensor | None = None,
        era_present_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _ = (fm8_ids, valid_mask, x_har, era_present_mask)
        return {"h": self.lin(x)}


class _IdentityPassModel(nn.Module):
    """Returns input verbatim to test literal -0.0 0-ULP OFF and .remove() bit-identity."""

    def __init__(self, family: str, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.family = family
        self.hidden_dim = dim
        self.dummy = nn.Parameter(torch.zeros(1, dtype=dtype))

    def forward(
        self,
        x: Tensor,
        *,
        fm8_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        x_har: Tensor | None = None,
        era_present_mask: Tensor | None = None,
    ) -> Tensor:
        _ = (fm8_ids, valid_mask, x_har, era_present_mask)
        return x


def _bit_equal(a: Tensor, b: Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    int_dt = torch.int64 if a.dtype == torch.float64 else torch.int32
    return bool(torch.equal(a.contiguous().view(int_dt), b.contiguous().view(int_dt)))


@contextmanager
def _forbid_host_syncs():
    """Fail immediately if any Tensor host sync (.item/.tolist/.cpu/.numpy/__bool__) is called."""
    orig_item = Tensor.item
    orig_tolist = Tensor.tolist
    orig_cpu = Tensor.cpu
    orig_numpy = Tensor.numpy
    orig_bool = Tensor.__bool__

    def _boom(name: str):
        def _fn(self: Tensor, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"HOT_PATH_HOST_SYNC_FORBIDDEN: Tensor.{name}() called!")

        return _fn

    Tensor.item = _boom("item")  # type: ignore[method-assign]
    Tensor.tolist = _boom("tolist")  # type: ignore[method-assign]
    Tensor.cpu = _boom("cpu")  # type: ignore[method-assign]
    Tensor.numpy = _boom("numpy")  # type: ignore[method-assign]
    Tensor.__bool__ = _boom("__bool__")  # type: ignore[method-assign]
    try:
        yield
    finally:
        Tensor.item = orig_item  # type: ignore[method-assign]
        Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        Tensor.cpu = orig_cpu  # type: ignore[method-assign]
        Tensor.numpy = orig_numpy  # type: ignore[method-assign]
        Tensor.__bool__ = orig_bool  # type: ignore[method-assign]


# ==============================================================================
# Test 01: Mode-A / Reserve / EVAL / Mode-B / Path-Firewall / Bool Seals
# ==============================================================================


def test_01_mode_a_reserve_eval_path_seals_and_off_enforcement() -> None:
    # Valid Mode-A days pass
    assert w3h.validate_mode_a_epoch_day(13148) == 13148
    assert w3h.validate_mode_a_epoch_day(14610) == 14610
    assert w3h.validate_mode_a_epoch_day(w3h.TRAIN_END_EPOCH_DAY) == 17149
    assert w3h.validate_mode_a_epoch_day(w3h.DEV_END_EPOCH_DAY) == 18627

    # Reserve, EVAL, Mode-B, and bool disguised as int rejected
    for bad_day in (13149, 14000, 14609, 18628, 19723, 20000):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epoch_day(bad_day)
    with pytest.raises(TypeError):
        w3h.validate_mode_a_epoch_day(True)

    # Vectorized Reserve-bridging & negative maturity rejected
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days([13148], maturity_days=[14610])
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days([15000], maturity_days=[14999])
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days([15000, 14000])

    # Path firewall
    assert (
        w3h.validate_path_firewall("panels/US/mode_a_dev.parquet") == "panels/US/mode_a_dev.parquet"
    )
    for bad_p in (
        "data/mode_b/us.parquet",
        "lake_2024/test.parquet",
        "holdout_2024.parquet",
        "artifacts/scaler_train.json",
        "reserve_2006/foo.parquet",
        "eval_2021/bar.parquet",
    ):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_path_firewall(bad_p)

    # Non-bool enabled and illegal FM-8 codes fail closed
    with pytest.raises(TypeError):
        w3h.PolarRDVolRnCConfig(enabled="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        w3h.CAGradConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(w3h.Wave3HContrastiveMTLError):
        w3h.validate_fm8_codes_tuple((17, 999))
    with pytest.raises(w3h.Wave3HContrastiveMTLError):
        w3h.validate_fm8_codes_tuple((17, 17))

    # Mode-A seal STILL enforced when enabled=False!
    rnc_off = w3h.PolarRDVolRnCLoss3H(w3h.PolarRDVolRnCConfig(enabled=False, in_dim=8))
    pref_off = w3h.AffineTangentPreferenceLoss3H(w3h.AffineTangentPreferenceConfig(enabled=False))
    ple_off = w3h.PLEHARSkipFiLMHead3H(w3h.PLEHARSkipFiLMConfig(enabled=False, in_dim=8, har_dim=4))
    h = torch.randn(4, 8)
    y = torch.randn(4)
    sig = torch.ones(4) * 0.02
    with pytest.raises(w3h.Wave3HSealError):
        rnc_off(h, y, sig, epoch_day=13149)
    with pytest.raises(w3h.Wave3HSealError):
        pref_off(y, y, epoch_day=19723)
    with pytest.raises(w3h.Wave3HSealError):
        ple_off(h, torch.randn(4, 4), sig, epoch_day=18628)


# ==============================================================================
# Test 02: #1934 Precision Purity & Ambient autocast(bfloat16) Immunity
# ==============================================================================


def test_02_precision_1934_and_ambient_autocast_bfloat16_immunity() -> None:
    # Reject float16/bfloat16 configs & inputs even when enabled=False
    with pytest.raises(w3h.Wave3HPrecisionError):
        w3h.PolarRDVolRnCConfig(dtype=torch.float16)
    with pytest.raises(w3h.Wave3HPrecisionError):
        w3h.F3Wave3HConfig(dtype=torch.bfloat16)

    rnc_off = w3h.PolarRDVolRnCLoss3H(w3h.PolarRDVolRnCConfig(enabled=False, in_dim=8))
    with pytest.raises(w3h.Wave3HPrecisionError):
        rnc_off(torch.randn(4, 8, dtype=torch.bfloat16), torch.randn(4), torch.ones(4))

    # Reject fp16/bf16 model on attach EVEN WHEN enabled=False!
    m_fp16 = _StandaloneFamilyTensorModel("F3", 16, dtype=torch.float32).to(torch.float16)
    with pytest.raises(w3h.Wave3HPrecisionError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(m_fp16, "F3", enabled=False)

    # Ambient torch.amp.autocast(bfloat16) immunity across ALL Pillars & F1..F5
    torch.manual_seed(11)
    h = torch.randn(12, 16, dtype=torch.float32)
    har = torch.randn(12, 8, dtype=torch.float32)
    y = torch.randn(12, dtype=torch.float32) * 0.02
    sig = torch.full((12,), 0.02, dtype=torch.float32)
    mu_z = torch.randn(12, dtype=torch.float32)

    rnc = w3h.PolarRDVolRnCLoss3H(w3h.PolarRDVolRnCConfig(in_dim=16, proj_dim=8))
    pref = w3h.AffineTangentPreferenceLoss3H(w3h.AffineTangentPreferenceConfig())
    ple = w3h.PLEHARSkipFiLMHead3H(w3h.PLEHARSkipFiLMConfig(in_dim=16, hidden_dim=16, har_dim=8))
    f_mods: list[nn.Module] = [
        w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(hidden_dim=16)),
        w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=16)),
        w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(hidden_dim=16)),
        w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=16)),
        w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(hidden_dim=16)),
    ]

    ref_rnc = rnc(h, y, sig)["loss"]
    ref_pref = pref(mu_z, y / sig)["loss"]
    ref_ple = ple(h, har, sig)["ret"]
    ref_fs = [m(h, x_har=har)["h_out"] for m in f_mods]

    # Spy inside inner nn.Linear layers to prove autocast is genuinely OFF (not bfloat16!)
    inner_dtypes: list[tuple[bool, torch.dtype]] = []

    def _ac_spy(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> None:
        inner_dtypes.append((torch.is_autocast_enabled("cpu"), out.dtype))

    h1 = rnc.proj[0].register_forward_hook(_ac_spy)  # type: ignore[index]
    h2 = ple.in_proj.register_forward_hook(_ac_spy)  # type: ignore[union-attr]
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ac_rnc = rnc(h, y, sig)["loss"]
            ac_pref = pref(mu_z, y / sig)["loss"]
            ac_ple = ple(h, har, sig)["ret"]
            ac_fs = [m(h, x_har=har)["h_out"] for m in f_mods]
    finally:
        h1.remove()
        h2.remove()

    assert len(inner_dtypes) == 2
    for ac_on, dt in inner_dtypes:
        assert ac_on is False
        assert dt == torch.float32
    assert ac_rnc.dtype == torch.float32 and _bit_equal(ac_rnc, ref_rnc)
    assert ac_pref.dtype == torch.float32 and _bit_equal(ac_pref, ref_pref)
    assert ac_ple.dtype == torch.float32 and _bit_equal(ac_ple, ref_ple)
    for ref_f, ac_f in zip(ref_fs, ac_fs, strict=True):
        assert ac_f.dtype == torch.float32 and _bit_equal(ac_f, ref_f)


# ==============================================================================
# Test 03: enabled=False 0-ULP (-0.0 Bit-Exact), 0 Params/Buffers, 0 RNG Draws
# ==============================================================================


def test_03_enabled_false_zero_ulp_neg0_zero_params_buffers_rng() -> None:
    torch.manual_seed(77)
    t_rng_before = torch.get_rng_state().clone()
    np.random.seed(77)
    np_rng_before = np.random.get_state()[1].copy()

    mods: list[nn.Module] = [
        w3h.PolarRDVolRnCLoss3H(w3h.PolarRDVolRnCConfig(enabled=False, in_dim=16)),
        w3h.AffineTangentPreferenceLoss3H(w3h.AffineTangentPreferenceConfig(enabled=False)),
        w3h.PLEHARSkipFiLMHead3H(w3h.PLEHARSkipFiLMConfig(enabled=False, in_dim=16, har_dim=8)),
        w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(enabled=False, hidden_dim=16)),
        w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(enabled=False, hidden_dim=16)),
        w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(enabled=False, hidden_dim=16)),
        w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(enabled=False, hidden_dim=16)),
        w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(enabled=False, hidden_dim=16)),
    ]
    for m in mods:
        assert sum(p.numel() for p in m.parameters()) == 0
        assert sum(b.numel() for b in m.buffers()) == 0

    # Zero RNG consumed by any enabled=False constructor!
    assert torch.equal(torch.get_rng_state(), t_rng_before)
    assert np.array_equal(np.random.get_state()[1], np_rng_before)

    # Literal -0.0 preservation (0-ULP bit-exact!) in both FP32 and FP64
    for dt in (torch.float32, torch.float64):
        h_neg0 = torch.tensor([[-0.0, 1.5, -0.0, -2.5] * 4, [-0.0, -0.0, 3.0, 0.0] * 4], dtype=dt)
        fb_ret = torch.full((2, 5), -0.0, dtype=dt)
        fb_str = torch.full((2, 3), -0.0, dtype=dt)
        ple_off = w3h.PLEHARSkipFiLMHead3H(
            w3h.PLEHARSkipFiLMConfig(enabled=False, in_dim=16, har_dim=8, dtype=dt)
        )
        out_ple = ple_off(
            h_neg0,
            torch.zeros(2, 8, dtype=dt),
            torch.ones(2, dtype=dt),
            fallback_ret=fb_ret,
            fallback_str=fb_str,
        )
        assert _bit_equal(out_ple["ret"], fb_ret)
        assert _bit_equal(out_ple["str"], fb_str)

        for fm in mods[3:]:
            out_f = fm(h_neg0)
            assert _bit_equal(out_f["h_out"], h_neg0)


# ==============================================================================
# Test 04: PolarRDVolRnCLoss3H — Zero Radial Grad & Exact 0-ULP FM-8 Isolation
# ==============================================================================


def test_04_polar_rd_vol_rnc_zero_radial_grad_and_fm8_0ulp_isolation() -> None:
    torch.manual_seed(42)
    n_us, n_cn, d = 16, 16, 12
    n = n_us + n_cn
    cfg = w3h.PolarRDVolRnCConfig(
        in_dim=d,
        proj_dim=8,
        noise_band_sigma=0.25,
        vicreg_weight=0.0,
        dtype=torch.float64,
    )
    rnc = w3h.PolarRDVolRnCLoss3H(cfg)
    h0 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    y = torch.randn(n, dtype=torch.float64) * 0.04
    sig = torch.full((n,), 0.02, dtype=torch.float64)
    fm8 = torch.tensor([17] * n_us + [35] * n_cn, dtype=torch.int64)

    out = rnc(h0, y, sig, fm8_ids=fm8)
    loss = out["loss"]
    assert float(loss.item()) > 0.0
    (g_h,) = torch.autograd.grad(loss, h0)
    assert float(g_h.norm().item()) > 1e-5

    # Exact Euler 0-homogeneity: <grad_h L_rnc, h> == 0 per row!
    radial_dots = (g_h * h0.detach()).sum(dim=-1).abs()
    assert float(radial_dots.max().item()) < 1e-13

    # Positive radial scaling leaves loss invariant
    out_scaled = rnc(h0.detach() * 7.5, y, sig, fm8_ids=fm8)
    assert abs(float(out_scaled["loss"].item()) - float(loss.item())) < 1e-13

    # Exact 0-ULP FM-8 isolation: mutate CN values AND set CN to NaN -> US grad bit-identical!
    h_mut = h0.detach().clone()
    h_mut[n_us:] = h_mut[n_us:] * 99.0 + 123.0
    h_mut.requires_grad_(True)
    y_mut = y.clone()
    y_mut[n_us:] = -y_mut[n_us:] * 5.0
    (g_mut,) = torch.autograd.grad(rnc(h_mut, y_mut, sig, fm8_ids=fm8)["loss"], h_mut)
    assert _bit_equal(g_mut[:n_us], g_h[:n_us])

    h_nan = h0.detach().clone()
    h_nan[n_us:] = float("nan")
    h_nan.requires_grad_(True)
    (g_nan,) = torch.autograd.grad(rnc(h_nan, y, sig, fm8_ids=fm8)["loss"], h_nan)
    assert _bit_equal(g_nan[:n_us], g_h[:n_us])
    assert torch.isfinite(g_nan).all()

    # Noise-band zeroing: all targets within 0.25*sigma -> exact 0.0 loss
    y_tiny = torch.linspace(-0.002, 0.002, n, dtype=torch.float64)  # max gap = 0.20*sigma < 0.25
    out_nb = rnc(h0.detach(), y_tiny, sig, fm8_ids=fm8)
    assert float(out_nb["loss"].item()) == 0.0

    # Student-t precision_weights & VICReg option
    cfg_v = w3h.PolarRDVolRnCConfig(in_dim=d, proj_dim=8, vicreg_weight=0.1, dtype=torch.float64)
    rnc_v = w3h.PolarRDVolRnCLoss3H(cfg_v)
    pw = torch.linspace(0.2, 1.0, n, dtype=torch.float64)
    out_v = rnc_v(h0.detach().requires_grad_(True), y, sig, fm8_ids=fm8, precision_weights=pw)
    assert float(out_v["vicreg_loss"].item()) > 0.0
    assert float(out_v["loss"].item()) > float(out_v["rnc_loss"].item())


# ==============================================================================
# Test 05: Theorem A4 Affine-Tangent Preference — Exact Analytic Parity & Drift
# ==============================================================================


def test_05_theorem_a4_affine_tangent_pref_fp64_drift_and_f5_spread_freeze() -> None:
    torch.manual_seed(123)
    n = 32
    mu = torch.randn(n, dtype=torch.float64, requires_grad=True)
    y_z = torch.randn(n, dtype=torch.float64)
    cfg = w3h.AffineTangentPreferenceConfig(beta=2.5, margin_gamma=0.08, min_target_gap=0.25)
    pref = w3h.AffineTangentPreferenceLoss3H(cfg)

    out = pref(mu, y_z)
    (g_tan,) = torch.autograd.grad(out["loss"], mu)

    # Verify closed-form g_raw matches autograd of exact pairwise logistic loss to < 1e-14!
    dy = y_z.unsqueeze(1) - y_z.unsqueeze(0)
    w_raw = torch.where(dy > 0.25, dy.clamp_max(3.0), torch.zeros_like(dy))
    w_norm = w_raw / w_raw.sum().clamp_min(1e-12)
    l_dpo = (
        w_norm * torch.nn.functional.softplus(-2.5 * (mu.unsqueeze(1) - mu.unsqueeze(0)) + 0.08)
    ).sum()
    (g_dpo,) = torch.autograd.grad(l_dpo, mu)
    assert float((out["g_raw"] - g_dpo).abs().max().item()) < 1e-14

    # Theorem A4 exact guarantees (both uncorrelated mu & realistic SFT-correlated mu > 0.95 cos!)
    mu_c = mu.detach() - mu.detach().mean()
    assert float(g_tan.mean().abs().item()) < 1e-14
    assert float((g_tan * mu_c).sum().abs().item()) < 1e-14
    assert float(out["rank_cos"].item()) > 0.85

    mu_sft = (0.35 * y_z + 0.85 * mu.detach()).detach().requires_grad_(True)
    out_sft = pref(mu_sft, y_z)
    assert float(out_sft["rank_cos"].item()) > 0.95
    assert float(out_sft["mean_drift"].item()) < 1e-14
    assert float(out_sft["var_drift"].item()) < 1e-14

    # > 10,000x step variance-drift reduction vs Naive DPO!
    eps = 1e-4
    v0 = float(mu.detach().var().item())
    dpo_rel = abs(float((mu.detach() - eps * g_dpo).var().item()) / v0 - 1.0)
    tan_rel = abs(float((mu.detach() - eps * g_tan).var().item()) / v0 - 1.0)
    assert dpo_rel / max(tan_rel, 1e-30) > 10_000.0

    # Multi-session & FM-8 0-ULP isolation
    fm8 = torch.tensor([17] * 16 + [35] * 16, dtype=torch.int64)
    sess = torch.tensor([0] * 8 + [1] * 8 + [0] * 16, dtype=torch.int64)
    g_base = pref(mu.detach(), y_z, session_ids=sess, fm8_ids=fm8)["g_perp"]
    mu_mut = mu.detach().clone()
    mu_mut[16:] = 50.0 * mu_mut[16:] - 10.0
    g_mut = pref(mu_mut, y_z, session_ids=sess, fm8_ids=fm8)["g_perp"]
    assert _bit_equal(g_mut[:16], g_base[:16])

    # F5 Epistemic-Spread-Frozen Tangent Preference: exact 0.0 gradient on member spread!
    pref_f5 = w3h.AffineTangentPreferenceLoss3H(
        w3h.AffineTangentPreferenceConfig(freeze_epistemic_spread=True)
    )
    members = torch.randn(n, 8, dtype=torch.float64, requires_grad=True)
    out_f5 = pref_f5(members.mean(dim=-1), y_z, tabm_members=members)
    (g_mem,) = torch.autograd.grad(out_f5["loss"], members)
    # Every member k gets identical shift -> zero spread change!
    mem_step = members.detach() - 1e-2 * g_mem
    spread_diff = (
        (mem_step.std(dim=-1, unbiased=False) - members.detach().std(dim=-1, unbiased=False))
        .abs()
        .max()
    )
    assert float(spread_diff.item()) < 1e-14


# ==============================================================================
# Test 06: PLEHARSkipFiLMHead3H — 0-ULP Stop-Grad, HAR Extrapolation, O2O=ID1+ON1
# ==============================================================================


def test_06_ple_harskip_film_stopgrad_0ulp_and_extrapolation() -> None:
    torch.manual_seed(7)
    cfg = w3h.PLEHARSkipFiLMConfig(
        in_dim=12,
        hidden_dim=16,
        har_dim=6,
        n_struct_targets=3,
        n_multi_horizons=2,
        gate_bias_sh=0.5,
        dtype=torch.float64,
    )
    head = w3h.PLEHARSkipFiLMHead3H(cfg)
    x = torch.randn(20, 12, dtype=torch.float64)
    har = torch.randn(20, 6, dtype=torch.float64)
    sig = torch.full((20,), 0.02, dtype=torch.float64)

    out0 = head(x, har, sig)
    # Step-0 zero-init FiLM identity: gamma == 1.0, beta == 0.0 exact!
    assert float((out0["film_gamma"] - 1.0).abs().max().item()) == 0.0
    assert float(out0["film_beta"].abs().max().item()) == 0.0
    # Decoupled O2O == ID1 + ON1 exact identity!
    assert (
        float(
            (out0["ret_z"][:, 0] - (out0["ret_z"][:, 1] + out0["ret_z"][:, 2])).abs().max().item()
        )
        < 1e-15
    )

    # Step-1 live FiLM grad check
    head.zero_grad(set_to_none=True)
    o0_b = head(x, har, sig)
    (o0_b["ret_z"].pow(2).mean() + o0_b["str"].pow(2).mean()).backward()
    assert float(head.film_net[-1].weight.grad.norm().item()) > 0.0  # type: ignore[union-attr]

    # Activate post-step-1 nonzero FiLM weights so stop-grad is genuinely tested (kills M10!)
    with torch.no_grad():
        head.film_net[-1].weight.normal_(std=0.2)  # type: ignore[union-attr]

    # Exact 0-ULP stop-grad: scaling return loss 1x -> 100x leaves structural branch grads 0-ULP!
    head.zero_grad(set_to_none=True)
    o1 = head(x, har, sig)
    (1.0 * o1["ret_z"].pow(2).mean() + o1["str"].pow(2).mean()).backward()
    g_har_1 = head.har_skip.weight.grad.clone()  # type: ignore[union-attr]
    g_str_1 = head.head_str.weight.grad.clone()  # type: ignore[union-attr]
    g_exp_1 = head.exp_struct.w_down.weight.grad.clone()  # type: ignore[union-attr]

    head.zero_grad(set_to_none=True)
    o2 = head(x, har, sig)
    (100.0 * o2["ret_z"].pow(2).mean() + o2["str"].pow(2).mean()).backward()
    assert _bit_equal(head.har_skip.weight.grad, g_har_1)  # type: ignore[arg-type]
    assert _bit_equal(head.head_str.weight.grad, g_str_1)  # type: ignore[arg-type]
    assert _bit_equal(head.exp_struct.w_down.weight.grad, g_exp_1)  # type: ignore[arg-type]

    # Extrapolation-proof Linear-HAR Skip under +5*sigma COVID regime shift!
    w_true = torch.tensor([[1.5, -0.5, 0.8, 0.0, 0.2, -0.1]] * 3, dtype=torch.float64).T
    with torch.no_grad():
        head.har_skip.weight.copy_(w_true.T)
        head.har_skip.bias.zero_()
        head.head_str.weight.zero_()
        head.head_str.bias.zero_()
    har_covid = torch.randn(32, 6, dtype=torch.float64) + 5.0
    y_covid = har_covid @ w_true
    pred_covid = head(
        torch.randn(32, 12, dtype=torch.float64),
        har_covid,
        torch.full((32,), 0.05, dtype=torch.float64),
    )["str"]
    assert float((pred_covid - y_covid).abs().max().item()) < 1e-13


# ==============================================================================
# Test 07: SharedExpertCAGradStep3H — Exact FP64 Dual & Asym-PCGrad Descent
# ==============================================================================


def test_07_shared_expert_cagrad_and_asym_pcgrad_exact_geometry() -> None:
    # Construct opposing gradients g_r = [1, 0], g_s = [-8, 6] (cos = -0.8, ||g_s|| = 10*||g_r||)
    p_sh = nn.Parameter(torch.zeros(2, dtype=torch.float64))
    p_priv = nn.Parameter(torch.zeros(2, dtype=torch.float64))
    v_r = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v_s = torch.tensor([-8.0, 6.0], dtype=torch.float64)

    # 1. CAGrad(c=0.5)
    cag = w3h.SharedExpertCAGradStep3H(w3h.CAGradConfig(enabled=True, c=0.5, mode="cagrad"))
    loss_r = (p_sh * v_r).sum() + (p_priv * v_r).sum()
    loss_s = (p_sh * v_s).sum() + (p_priv * v_s).sum()
    info = cag.backward(loss_r, loss_s, shared_params=[p_sh])
    assert bool(info["is_conflict"].item()) is True
    assert abs(float(info["cos_ret_str"].item()) - (-0.8)) < 1e-14
    assert abs(float(info["grad_norm_ratio"].item()) - 10.0) < 1e-14
    assert p_sh.grad is not None and p_priv.grad is not None
    # Private param receives pure untouched sum v_r + v_s
    assert float((p_priv.grad - (v_r + v_s)).abs().max().item()) < 1e-14
    # Exact analytical CAGrad(c=0.5) match
    g0 = 0.5 * (v_r + v_s)
    diff = v_r - v_s
    w_exp = torch.clamp((-v_s * diff).sum() / diff.pow(2).sum(), 0.0, 1.0)
    gw = w_exp * v_r + (1.0 - w_exp) * v_s
    g_exp = g0 + (0.5 * g0.norm() / gw.norm()) * gw
    assert float((p_sh.grad - g_exp).abs().max().item()) < 1e-14

    # 2. Asym Return-Protected PCGrad (Theorem B1 guaranteed descent <g_out, g_r> >= ||g_r||^2!)
    p_sh.grad = None
    p_priv.grad = None
    asym = w3h.SharedExpertCAGradStep3H(
        w3h.CAGradConfig(enabled=True, mode="asym_return_pcgrad", asym_struct_cap_ratio=0.5)
    )
    loss_r2 = (p_sh * v_r).sum()
    loss_s2 = (p_sh * v_s).sum()
    asym.backward(loss_r2, loss_s2, shared_params=[p_sh])
    assert p_sh.grad is not None
    assert float((p_sh.grad * v_r).sum().item()) >= float(v_r.pow(2).sum().item()) - 1e-14
    assert float((p_sh.grad - v_r).norm().item()) <= 0.5 * float(v_r.norm().item()) + 1e-14

    # 3. enabled=False -> standard sum backward
    p_sh.grad = None
    off_step = w3h.SharedExpertCAGradStep3H(w3h.CAGradConfig(enabled=False))
    off_step.backward((p_sh * v_r).sum(), (p_sh * v_s).sum(), shared_params=[p_sh])
    assert p_sh.grad is not None
    assert float((p_sh.grad - (v_r + v_s)).abs().max().item()) < 1e-14


# ==============================================================================
# Test 08: Zero Hot-Path Host Sync Spy Across ALL Modules & Losses
# ==============================================================================


def test_08_zero_hot_path_host_sync_spy() -> None:
    torch.manual_seed(99)
    n, d = 24, 16
    h = torch.randn(n, d, requires_grad=True)
    har = torch.randn(n, 8)
    y = torch.randn(n) * 0.03
    sig = torch.full((n,), 0.02)
    mu_z = torch.randn(n, requires_grad=True)
    fm8 = torch.tensor([17] * 12 + [35] * 8 + [-1] * 4, dtype=torch.int64)
    sess = torch.tensor([0] * 12 + [1] * 12, dtype=torch.int64)
    vm = torch.tensor([True] * 20 + [False] * 4, dtype=torch.bool)

    rnc = w3h.PolarRDVolRnCLoss3H(w3h.PolarRDVolRnCConfig(in_dim=d, proj_dim=8, vicreg_weight=0.05))
    pref = w3h.AffineTangentPreferenceLoss3H(w3h.AffineTangentPreferenceConfig())
    ple = w3h.PLEHARSkipFiLMHead3H(w3h.PLEHARSkipFiLMConfig(in_dim=d, hidden_dim=d, har_dim=8))
    cag = w3h.SharedExpertCAGradStep3H(w3h.CAGradConfig(enabled=True))
    f_mods: list[nn.Module] = [
        w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(hidden_dim=d)),
        w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=d)),
        w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(hidden_dim=d)),
        w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=d)),
        w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(hidden_dim=d)),
    ]

    with _forbid_host_syncs():
        o_rnc = rnc(h, y, sig, session_ids=sess, fm8_ids=fm8, valid_mask=vm)
        o_rnc["loss"].backward()

        o_pref = pref(mu_z, y / sig, session_ids=sess, fm8_ids=fm8, valid_mask=vm)
        o_pref["loss"].backward()

        o_ple = ple(h.detach(), har, sig, fm8_ids=fm8, valid_mask=vm)
        l_r = o_ple["ret_z"].pow(2).mean()
        l_s = o_ple["str"].pow(2).mean()
        cag.backward(l_r, l_s, shared_params=ple.shared_params())

        for fm in f_mods:
            o_f = fm(h.detach(), x_har=har, fm8_ids=fm8, valid_mask=vm)
            (o_f["h_out"].pow(2).mean() + o_f["str_pred"].pow(2).mean()).backward()


# ==============================================================================
# Test 09: Pre-Layer NaN Sanitization on Masked Rows & Empty N == 0 Batches
# ==============================================================================


def test_09_nan_masked_rows_finite_grads_and_empty_n0_batches() -> None:
    torch.manual_seed(5)
    n, d = 12, 16
    h = torch.randn(n, d, dtype=torch.float64)
    har = torch.randn(n, 8, dtype=torch.float64)
    y = torch.randn(n, dtype=torch.float64) * 0.03
    sig = torch.full((n,), 0.02, dtype=torch.float64)
    mu_z = torch.randn(n, dtype=torch.float64)
    fm8 = torch.tensor([17] * 8 + [-1] * 4, dtype=torch.int64)
    # Poison masked rows with NaN / +Inf
    h[8:] = float("nan")
    har[8:] = float("inf")
    y[8:] = float("nan")
    sig[8:] = float("nan")
    mu_z[8:] = float("nan")
    h.requires_grad_(True)
    mu_z.requires_grad_(True)

    rnc = w3h.PolarRDVolRnCLoss3H(
        w3h.PolarRDVolRnCConfig(in_dim=d, proj_dim=8, vicreg_weight=0.1, dtype=torch.float64)
    )
    o_rnc = rnc(h, y, sig, fm8_ids=fm8)
    assert torch.isfinite(o_rnc["loss"])
    o_rnc["loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    for p in rnc.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    pref = w3h.AffineTangentPreferenceLoss3H(w3h.AffineTangentPreferenceConfig())
    o_pref = pref(
        mu_z,
        torch.where(fm8 > 0, y / sig, torch.tensor(float("nan"), dtype=torch.float64)),
        fm8_ids=fm8,
    )
    assert torch.isfinite(o_pref["loss"])
    o_pref["loss"].backward()
    assert mu_z.grad is not None and torch.isfinite(mu_z.grad).all()

    ple = w3h.PLEHARSkipFiLMHead3H(
        w3h.PLEHARSkipFiLMConfig(in_dim=d, hidden_dim=d, har_dim=8, dtype=torch.float64)
    )
    o_ple = ple(h.detach(), har, sig, fm8_ids=fm8)
    assert torch.isfinite(o_ple["ret"]).all() and torch.isfinite(o_ple["str"]).all()
    (o_ple["ret_z"].pow(2).mean() + o_ple["str"].pow(2).mean()).backward()
    for p in ple.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    for fam, mod in (
        (
            "F1",
            w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(hidden_dim=d, dtype=torch.float64)),
        ),
        (
            "F2",
            w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=d, dtype=torch.float64)),
        ),
        (
            "F3",
            w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(hidden_dim=d, dtype=torch.float64)),
        ),
        (
            "F4",
            w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=d, dtype=torch.float64)),
        ),
        (
            "F5",
            w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(hidden_dim=d, dtype=torch.float64)),
        ),
    ):
        o_f = mod(h.detach(), x_har=har, fm8_ids=fm8)
        # Valid rows finite; masked rows untouched by NaN gradients
        assert torch.isfinite(o_f["h_out"][:8]).all(), fam
        assert torch.isfinite(o_f["str_pred"]).all(), fam
        (o_f["h_out"][:8].pow(2).mean() + o_f["str_pred"].pow(2).mean()).backward()
        for p in mod.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), fam

    # Empty N == 0 batches across all modules & attached models
    h0 = torch.zeros(0, d, dtype=torch.float64)
    har0 = torch.zeros(0, 8, dtype=torch.float64)
    y0 = torch.zeros(0, dtype=torch.float64)
    assert float(rnc(h0, y0, y0)["loss"].item()) == 0.0
    assert float(pref(y0, y0)["loss"].item()) == 0.0
    assert ple(h0, har0, y0)["ret"].shape == (0, 5)
    for fam in w3h.VALID_FAMILIES:
        dm = _StandaloneFamilyDictModel(fam, d, dtype=torch.float64)
        handle = w3h.attach_wave3h_contrastive_mtl_upgrade(dm, fam)
        od = dm(h0, x_har=har0)
        assert od["h"].shape == (0, d)
        assert "w3h_z_str" in od and "w3h_str_pred" in od
        if fam == "F5":
            assert "w3h_tabm_members" in od and "w3h_u_f5" in od
        handle.remove()


# ==============================================================================
# Test 10: All 5/5 Standalone Families FP64 Invariants + Step-0 / Step-1
# ==============================================================================


def test_10_all_5_standalone_families_fp64_invariants_and_step0_step1() -> None:
    torch.manual_seed(314)
    n, d = 16, 16
    h = torch.randn(n, d, dtype=torch.float64)
    har = torch.randn(n, 8, dtype=torch.float64)

    # F1: Structural-FiLM write-gate 0-ULP step-0 & live step-1 grad
    f1 = w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(hidden_dim=d, dtype=torch.float64))
    wl = torch.randn(n, d, dtype=torch.float64)
    o1 = f1(h, write_logit=wl, x_har=har)
    assert float((o1["h_out"] - h).abs().max().item()) == 0.0
    assert float((o1["write_alpha"] - torch.sigmoid(wl)).abs().max().item()) == 0.0
    (o1["write_alpha"].pow(2).mean() + o1["h_out"].pow(2).mean()).backward()
    assert float(f1.write_film.weight.grad.norm().item()) > 0.0  # type: ignore[union-attr]
    assert float(f1.res_proj.weight.grad.norm().item()) > 0.0  # type: ignore[union-attr]

    # F2: SO(2) |det - 1| < 1e-14 & Apical Dendritic FiLM 0-ULP step-0 + live step-1 grad
    f2 = w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=d, dtype=torch.float64))
    o2 = f2(h, x_har=har)
    assert float(o2["so2_det_err"].item()) < 1e-14
    assert float((o2["h_out"] - h).abs().max().item()) == 0.0
    assert float(o2["student_t_precision"].min().item()) > 0.0
    o2["h_out"].pow(2).mean().backward()
    assert float(f2.apical_film.weight.grad.norm().item()) > 0.0  # type: ignore[union-attr]

    # F3: Aux-free PLE + L//2 Single-Zero pass2_gate 0-ULP step-0 + live step-1 + eval immutability
    f3 = w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(hidden_dim=d, dtype=torch.float64))
    o3 = f3(h, x_har=har)
    assert float((o3["h_out"] - h).abs().max().item()) == 0.0
    o3["h_out"].pow(2).mean().backward()
    assert float(f3.pass2_gate.grad.norm().item()) > 0.0  # type: ignore[union-attr]
    f3.eval()
    bias_snap = f3.router_bias.clone()
    for _ in range(5):
        _ = f3(torch.randn(n, d, dtype=torch.float64))
    assert _bit_equal(f3.router_bias, bias_snap)

    # F4: Bounded c_tau=3.0 contraction under +50*sigma shock + ERA_ABSENT 0-ULP!
    f4 = w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=d, dtype=torch.float64))
    eta = torch.randn(n, d, dtype=torch.float64)
    era_m = torch.tensor([True] * 10 + [False] * 6, dtype=torch.bool)
    h_era = h.clone()
    h_era[10:] = -0.0
    o4 = f4(h_era, eta_base=eta, x_har=har, era_present_mask=era_m)
    assert float((o4["h_out"][:10] - h_era[:10]).abs().max().item()) == 0.0
    assert _bit_equal(o4["h_out"][10:], h_era[10:])  # ERA_ABSENT literal -0.0 0-ULP!
    tau_base = f4.compute_bounded_tau(eta, torch.zeros_like(eta))
    assert float((o4["tau_eff"][:10] - tau_base[:10]).abs().max().item()) == 0.0
    assert abs(float(o4["contraction_limit"].item()) - (2.0 * math.sqrt(0.25 * 4.0) / 4.25)) < 1e-14
    # Adversarial +50*sigma shock with large tau_film weights STILL strictly in [0.25, 4.0]!
    with torch.no_grad():
        f4.tau_film.weight.fill_(10.0)  # type: ignore[union-attr]
    tau_shock = f4.compute_bounded_tau(eta, torch.full_like(eta, 50.0))
    assert float(tau_shock.min().item()) >= 0.25 and float(tau_shock.max().item()) <= 4.0

    # F5: TabM K=8 QR-Simplex -1/7 orthogonality < 1e-14 EVEN UNDER LARGE FiLM WEIGHTS!
    f5 = w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(hidden_dim=d, dtype=torch.float64))
    o5 = f5(h, x_har=har)
    assert float((o5["h_out"] - h).abs().max().item()) == 0.0
    assert float(o5["simplex_err"].item()) < 1e-14
    (o5["tabm_adapters"].pow(2).mean() + o5["h_out"].pow(2).mean()).backward()
    assert float(f5.radial_film.weight.grad.norm().item()) > 0.0  # type: ignore[union-attr]
    with torch.no_grad():
        f5.radial_film.weight.normal_(std=5.0)  # type: ignore[union-attr]
        f5.radial_film.bias.normal_(std=3.0)  # type: ignore[union-attr]
    o5_shock = f5(h, x_har=har)
    assert float(o5_shock["simplex_err"].item()) < 1e-14


# ==============================================================================
# Test 11: Reversible attach/remove 0-ULP & #419 Cross-Family Isolation
# ==============================================================================


def test_11_reversible_attach_remove_0ulp_and_419_family_isolation() -> None:
    d = 16
    x_neg0 = torch.randn(8, d, dtype=torch.float64)
    x_neg0[0, :] = -0.0

    for fam in w3h.VALID_FAMILIES:
        # 1. enabled=False -> 0 params, 0 buffers, 0 RNG, literal -0.0 0-ULP!
        m_id = _IdentityPassModel(fam, d, dtype=torch.float64)
        rng_s = torch.get_rng_state().clone()
        h_off = w3h.attach_wave3h_contrastive_mtl_upgrade(m_id, fam, enabled=False)
        assert not h_off.enabled
        assert torch.equal(torch.get_rng_state(), rng_s)
        assert _bit_equal(m_id(x_neg0), x_neg0)
        h_off.remove()
        h_off.remove()  # idempotent!

        # 2. enabled=True -> live attach, unconfigured legal CN=35 preserved 0-ULP, .remove() 0-ULP!
        m_t = _StandaloneFamilyTensorModel(fam, d, dtype=torch.float64)
        ref_out = m_t(x_neg0)
        fm8_mixed = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)
        handle = w3h.attach_wave3h_contrastive_mtl_upgrade(
            m_t, fam, active_fm8_codes=(17,), enabled=True
        )
        assert handle.enabled and handle.module is not None
        # Attached module matches float64 dtype of target model!
        for p in handle.module.parameters():
            assert p.dtype == torch.float64
        out_att = m_t(x_neg0, fm8_ids=fm8_mixed)
        # Legal unconfigured CN=35 rows MUST be preserved 0-ULP (never wiped to 0.0!)
        assert _bit_equal(out_att[4:], ref_out[4:])
        # Pillar A helper callable through handle
        loss_d = handle.compute_contrastive_and_pref_losses(
            out_att,
            torch.randn(8, dtype=torch.float64),
            torch.randn(8, dtype=torch.float64) * 0.03,
            torch.full((8,), 0.02, dtype=torch.float64),
            fm8_ids=fm8_mixed,
        )
        assert torch.isfinite(loss_d["total_loss"])
        # Double attach forbidden (#419)
        with pytest.raises(w3h.Wave3HFamilyIsolationError):
            w3h.attach_wave3h_contrastive_mtl_upgrade(m_t, fam)
        # .remove() restores literal 0-ULP exact original model!
        handle.remove()
        handle.remove()
        assert _bit_equal(m_t(x_neg0), ref_out)

    # #419 cross-family mismatch & FM8_CODES_CONFIG_MISMATCH rejected
    m_f1 = _StandaloneFamilyTensorModel("F1", d)
    with pytest.raises(w3h.Wave3HFamilyIsolationError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(m_f1, "F2")
    with pytest.raises(w3h.Wave3HFamilyIsolationError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(m_f1, "F1", cfg=w3h.F5Wave3HConfig(hidden_dim=d))
    with pytest.raises(w3h.Wave3HContrastiveMTLError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(
            m_f1,
            "F1",
            cfg=w3h.F1Wave3HConfig(hidden_dim=d, active_fm8_codes=(17,)),
            active_fm8_codes=(17, 35),
        )


# ==============================================================================
# Test 12: Tier-1 Active Z3 5.5.0 Non-Vacuous SMT Proofs & scoringrules Parity
# ==============================================================================


def test_12_tier1_z3_non_vacuous_smt_proofs_and_scoringrules_parity() -> None:
    z3_res = w3h.verify_wave3h_z3_proofs()
    assert z3_res["T1_premises_sat"] is True
    assert z3_res["T1_negation_unsat"] is True
    assert z3_res["T2_premises_sat"] is True
    assert z3_res["T2_asym_negation_unsat"] is True
    assert z3_res["T2_naive_negative_transfer_sat"] is True
    assert z3_res["T3_premises_sat"] is True
    assert z3_res["T3_negation_unsat"] is True
    assert z3_res["all_verified"] is True

    rng = np.random.default_rng(2026)
    y_true = rng.normal(0.0, 0.02, size=512)
    prob_up = np.clip(0.5 + 8.0 * y_true + rng.normal(0.0, 0.05, size=512), 0.01, 0.99)
    mu = rng.normal(0.0, 0.005, size=512)
    sigma = np.full(512, 0.02, dtype=np.float64)
    sr_res = w3h.verify_wave3h_scoringrules_parity(y_true, prob_up, mu=mu, sigma=sigma)
    assert sr_res["brier_abs_diff"] < 1e-12
    assert sr_res["crps_abs_diff"] < 1e-12


# ==============================================================================
# Tests 13–15: Deterministic Hypothesis Property Tests
# ==============================================================================


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    n=st.integers(min_value=4, max_value=18),
    seed=st.integers(min_value=0, max_value=10000),
    beta=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_13_hypothesis_theorem_a4_universal_zero_drift(n: int, seed: int, beta: float) -> None:
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(n, generator=g, dtype=torch.float64, requires_grad=True)
    y_z = torch.randn(n, generator=g, dtype=torch.float64) * 2.0
    pref = w3h.AffineTangentPreferenceLoss3H(
        w3h.AffineTangentPreferenceConfig(beta=beta, margin_gamma=0.05, min_target_gap=0.1)
    )
    out = pref(mu, y_z)
    assert float(out["mean_drift"].item()) < 1e-13
    assert float(out["var_drift"].item()) < 1e-13
    assert float(out["rank_cos"].item()) >= -1e-12


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    shock=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_14_hypothesis_f4_contraction_and_f5_qr_simplex(shock: float, seed: int) -> None:
    torch.manual_seed(seed)
    f4 = w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=8, dtype=torch.float64))
    with torch.no_grad():
        f4.tau_film.weight.normal_(std=2.0)  # type: ignore[union-attr]
    eta = torch.full((4, 8), shock, dtype=torch.float64)
    z_s = torch.full((4, 8), shock, dtype=torch.float64)
    tau = f4.compute_bounded_tau(eta, z_s)
    assert float(tau.min().item()) >= 0.25 and float(tau.max().item()) <= 4.0

    f5 = w3h.F5Wave3HContrastiveMTLModule(w3h.F5Wave3HConfig(hidden_dim=8, dtype=torch.float64))
    with torch.no_grad():
        f5.radial_film.weight.normal_(std=2.0)  # type: ignore[union-attr]
    o5 = f5(torch.randn(4, 8, dtype=torch.float64) + 0.01 * shock)
    assert float(o5["simplex_err"].item()) < 1e-13


@settings(max_examples=20, deadline=None, derandomize=True, database=None)
@given(
    scale=st.floats(min_value=0.05, max_value=25.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_15_hypothesis_polar_rnc_radial_invariance(scale: float, seed: int) -> None:
    torch.manual_seed(seed)
    rnc = w3h.PolarRDVolRnCLoss3H(
        w3h.PolarRDVolRnCConfig(in_dim=8, proj_dim=4, vicreg_weight=0.0, dtype=torch.float64)
    )
    h = torch.randn(8, 8, dtype=torch.float64)
    y = torch.randn(8, dtype=torch.float64) * 0.05
    sig = torch.full((8,), 0.02, dtype=torch.float64)
    l1 = float(rnc(h, y, sig)["loss"].item())
    h_sc = (h * scale).detach().requires_grad_(True)
    o2 = rnc(h_sc, y, sig)
    assert abs(float(o2["loss"].item()) - l1) < 1e-12
    (g_sc,) = torch.autograd.grad(o2["loss"], h_sc)
    assert float((g_sc * h_sc.detach()).sum(dim=-1).abs().max().item()) < 1e-12


# ==============================================================================
# Test 16: unknown_fm8_policy="raise" & Static AST / Hygiene Gate
# ==============================================================================


def test_16_unknown_fm8_raise_policy_and_static_ast_hygiene() -> None:
    d = 16
    h = torch.randn(4, d)
    har = torch.randn(4, 8)
    y = torch.randn(4)
    sig = torch.ones(4) * 0.02
    bad_fm8 = torch.tensor([17, 17, 999, 17], dtype=torch.int64)

    for fn in (
        lambda: w3h.PolarRDVolRnCLoss3H(
            w3h.PolarRDVolRnCConfig(in_dim=d, unknown_fm8_policy="raise")
        )(h, y, sig, fm8_ids=bad_fm8),
        lambda: w3h.AffineTangentPreferenceLoss3H(
            w3h.AffineTangentPreferenceConfig(unknown_fm8_policy="raise")
        )(y, y, fm8_ids=bad_fm8),
        lambda: w3h.PLEHARSkipFiLMHead3H(
            w3h.PLEHARSkipFiLMConfig(in_dim=d, hidden_dim=d, har_dim=8, unknown_fm8_policy="raise")
        )(h, har, sig, fm8_ids=bad_fm8),
        lambda: w3h.F1Wave3HContrastiveMTLModule(
            w3h.F1Wave3HConfig(hidden_dim=d, unknown_fm8_policy="raise")
        )(h, fm8_ids=bad_fm8),
        lambda: w3h.F2Wave3HContrastiveMTLModule(
            w3h.F2Wave3HConfig(hidden_dim=d, unknown_fm8_policy="raise")
        )(h, fm8_ids=bad_fm8),
        lambda: w3h.F3Wave3HContrastiveMTLModule(
            w3h.F3Wave3HConfig(hidden_dim=d, unknown_fm8_policy="raise")
        )(h, fm8_ids=bad_fm8),
        lambda: w3h.F4Wave3HContrastiveMTLModule(
            w3h.F4Wave3HConfig(hidden_dim=d, unknown_fm8_policy="raise")
        )(h, fm8_ids=bad_fm8),
        lambda: w3h.F5Wave3HContrastiveMTLModule(
            w3h.F5Wave3HConfig(hidden_dim=d, unknown_fm8_policy="raise")
        )(h, fm8_ids=bad_fm8),
    ):
        with pytest.raises(w3h.Wave3HContrastiveMTLError):
            fn()

    # Static AST & byte-hygiene audit of production module
    src_path = pathlib.Path(w3h.__file__)
    raw = src_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    banned_tok = "co" + "lab"
    assert banned_tok not in text.lower()
    tree = ast.parse(text)
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == []
    # AST & raw-text forbidden primitive check
    forbidden_attrs = {
        "scatter_add",
        "scatter_add_",
        "scatter_reduce",
        "scatter_reduce_",
        "index_put_",
        "half",
        "bfloat16",
    }
    bad_attrs = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
    ]
    assert bad_attrs == []
    for forbidden in ("scatter_add", "scatter_reduce", "index_put_", ".half(", ".bfloat16("):
        assert forbidden not in text


def test_17_r2_audit_closures_and_all_6_mutant_kills() -> None:
    """Close ALL Neon R1 P0-01..06, P1-01..04, P2-01 & kill M06/M08/M13/M14/M15/M16."""
    torch.manual_seed(1701)
    # P0-01 + M06: Exact VICReg off-diagonal covariance & Euler radial orthogonality with vicreg>0
    d = 12
    n = 32
    base = torch.randn(n, 1, dtype=torch.float64)
    h_corr = base.expand(n, d) * 0.8 + 0.6 * torch.randn(n, d, dtype=torch.float64)
    rnc = w3h.PolarRDVolRnCLoss3H(
        w3h.PolarRDVolRnCConfig(in_dim=d, proj_dim=8, vicreg_weight=0.1, dtype=torch.float64)
    )
    same_g = torch.ones((n, n), dtype=torch.bool)
    ok_all = torch.ones((n,), dtype=torch.bool)
    hc = h_corr - h_corr.mean(dim=0, keepdim=True)
    cov_gt = (hc.T @ hc) / (n - 1.0)
    off_gt = (cov_gt.pow(2).sum() - cov_gt.diagonal().pow(2).sum()) / float(d)
    var_gt = torch.relu(1.0 - torch.sqrt(cov_gt.diagonal() + rnc.config.eps)).mean()
    vic_code = rnc._within_group_vicreg(h_corr, same_g, ok_all)
    assert (
        abs(float(vic_code.item()) - float((var_gt + rnc.config.vicreg_cov_weight * off_gt).item()))
        < 1e-11
    )
    assert float(off_gt.item()) > 1.0  # Kills M06 if off_cov is zeroed!
    # Euler radial orthogonality with vicreg_weight > 0
    h_rad = torch.randn(16, d, dtype=torch.float64, requires_grad=True)
    y_rad = torch.randn(16, dtype=torch.float64) * 0.05
    s_rad = torch.full((16,), 0.02, dtype=torch.float64)
    out_rad = rnc(h_rad, y_rad, s_rad)
    (g_rad,) = torch.autograd.grad(out_rad["loss"], h_rad)
    assert float((g_rad * h_rad.detach()).sum(dim=-1).abs().max().item()) < 1e-11

    # P0-02: SharedExpertCAGradStep3H preserves multi-microbatch grad_accum!
    for mode in ("cagrad", "asym_return_pcgrad"):
        w_sh = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
        w_pr = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
        cag = w3h.SharedExpertCAGradStep3H(w3h.CAGradConfig(enabled=True, mode=mode))
        x1, x2 = torch.randn(4, 4, dtype=torch.float64), torch.randn(4, 4, dtype=torch.float64)
        l_r1 = ((x1 @ w_sh) + (x1 @ w_pr)).pow(2).sum()
        l_s1 = (-(x1 @ w_sh) + 0.5 * (x1 @ w_pr)).pow(2).sum()
        cag.backward(l_r1, l_s1, shared_params=[w_sh])
        g_mb0 = w_sh.grad.detach().clone()
        l_r2 = ((x2 @ w_sh) + (x2 @ w_pr)).pow(2).sum()
        l_s2 = (-(x2 @ w_sh) + 0.5 * (x2 @ w_pr)).pow(2).sum()
        cag.backward(l_r2, l_s2, shared_params=[w_sh])
        g_accum = w_sh.grad.detach().clone()
        # Compare vs fresh single MB2
        w_sh2 = torch.nn.Parameter(w_sh.detach().clone())
        w_pr2 = torch.nn.Parameter(w_pr.detach().clone())
        cag.backward(
            ((x2 @ w_sh2) + (x2 @ w_pr2)).pow(2).sum(),
            (-(x2 @ w_sh2) + 0.5 * (x2 @ w_pr2)).pow(2).sum(),
            shared_params=[w_sh2],
        )
        assert float((g_accum - (g_mb0 + w_sh2.grad)).abs().max().item()) < 1e-12

    # P0-03 + M13 + M14: F1/F2 shared_params live grads, full F2 theta, F1 stopgrad, F2 SO(2)
    f1 = w3h.F1Wave3HContrastiveMTLModule(w3h.F1Wave3HConfig(hidden_dim=16, dtype=torch.float64))
    with torch.no_grad():
        f1.res_proj.weight.fill_(0.1)  # type: ignore[union-attr]
        f1.write_film.weight.fill_(0.1)  # type: ignore[union-attr]
    h16 = torch.randn(8, 16, dtype=torch.float64)
    o1 = f1(h16, write_logit=torch.randn(8, 16, dtype=torch.float64))
    # M13 kill: write_alpha alone MUST have ZERO grad into slots_str (stop-grad on z_str.detach()!)
    (g_str_wa,) = torch.autograd.grad(
        o1["write_alpha"].sum(), f1.slots_str, retain_graph=True, allow_unused=True
    )
    assert g_str_wa is None or float(g_str_wa.abs().max().item()) == 0.0
    # P0-03 F1: h_out drives live gradient into shared_params() == [slots_sh]!
    (g_sh_h,) = torch.autograd.grad(o1["h_out"].pow(2).sum(), f1.slots_sh)
    assert float(g_sh_h.abs().max().item()) > 1e-6

    f2 = w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=16, dtype=torch.float64))
    with torch.no_grad():
        f2.apical_film.weight.fill_(0.1)  # type: ignore[union-attr]
    o2 = f2(h16)
    # M14 kill: exact SO(2) orthogonality ||h_rot|| == ||h|| (explicitly verifies rotation matrix!)
    th = f2.theta.detach()
    c_th, s_th = torch.cos(th), torch.sin(th)
    rot_e = c_th * h16[:, 0::2] - s_th * h16[:, 1::2]
    rot_o = s_th * h16[:, 0::2] + c_th * h16[:, 1::2]
    h_rot_ref = torch.stack([rot_e, rot_o], dim=-1).reshape(8, 16)
    assert float((o2["z_str"] - rot_e).abs().max().item()) < 1e-13
    assert float((h_rot_ref.norm(dim=-1) - h16.norm(dim=-1)).abs().max().item()) < 1e-13
    # P0-03 F2: BOTH theta[:4] AND theta[4:] get live grads from h_out!
    (g_th,) = torch.autograd.grad(o2["h_out"].pow(2).sum(), f2.theta)
    assert float(g_th[:4].abs().max().item()) > 1e-6
    assert float(g_th[4:].abs().max().item()) > 1e-6

    # M15 kill: F3 pass2_film actually modulates pass-2 when pass2_gate != 0
    f3 = w3h.F3Wave3HContrastiveMTLModule(w3h.F3Wave3HConfig(hidden_dim=16, dtype=torch.float64))
    with torch.no_grad():
        f3.pass2_gate.fill_(0.5)  # type: ignore[union-attr]
        f3.pass2_film.weight.fill_(0.2)  # type: ignore[union-attr]
    o3_a = f3(h16)
    with torch.no_grad():
        f3.pass2_film.weight.zero_()  # type: ignore[union-attr]
    o3_b = f3(h16)
    assert float((o3_a["h_out"] - o3_b["h_out"]).abs().max().item()) > 1e-4

    # M16 + P1-01 kill: F4 compute_bounded_tau enforces c_tau*tanh clamping & #1934 + no autocast!
    f4 = w3h.F4Wave3HContrastiveMTLModule(w3h.F4Wave3HConfig(hidden_dim=16, dtype=torch.float64))
    big_eta = torch.full((4, 16), 50.0, dtype=torch.float64)
    z_zero = torch.zeros_like(big_eta)
    tau_big = f4.compute_bounded_tau(big_eta, z_zero)
    tau_cap = f4.config.tau_min + (f4.config.tau_max - f4.config.tau_min) * float(
        torch.sigmoid(torch.tensor(f4.config.c_tau, dtype=torch.float64)).item()
    )
    assert abs(float(tau_big.max().item()) - tau_cap) < 1e-10  # Kills dropping c_tau*tanh!
    with pytest.raises(w3h.Wave3HPrecisionError):
        f4.compute_bounded_tau(
            torch.zeros((4, 16), dtype=torch.float16), torch.zeros((4, 16), dtype=torch.float16)
        )

    # M08 + P2-01 kill: freeze_epistemic_spread nonzero mean grad & zero-init mu=0
    pref = w3h.AffineTangentPreferenceLoss3H(
        w3h.AffineTangentPreferenceConfig(freeze_epistemic_spread=True)
    )
    tm = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
    y_p = torch.linspace(-2.0, 2.0, 8, dtype=torch.float64)
    p_out = pref(tm.mean(dim=-1), y_p, tabm_members=tm)
    (g_tm,) = torch.autograd.grad(p_out["loss"], tm)
    assert float(g_tm.abs().max().item()) > 1e-6  # Nonzero member grad!
    # Identical across K members (zero spread change)!
    assert float((g_tm - g_tm[:, :1]).abs().max().item()) < 1e-12
    # P2-01: mu_z == 0 produces live g_perp == g_c with 0 mean/var drift!
    mu0 = torch.zeros(8, dtype=torch.float64, requires_grad=True)
    p0 = pref(mu0, y_p)
    assert float(p0["g_perp"].norm().item()) > 1e-4

    # P0-04: Whole-token family check (TitansModel ok for F1; TitansF1Model rejected for F2)
    class TitansModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(16, 16)

        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return self.lin(x)

    class TitansF1Model(TitansModel):
        pass

    h_ok = w3h.attach_wave3h_contrastive_mtl_upgrade(TitansModel(), "F1")
    h_ok.remove()
    with pytest.raises(w3h.Wave3HFamilyIsolationError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(TitansF1Model(), "F2")

    # P0-05: 32-iter NFKC+unquote path firewall, -16071 floor, MaskedArray rejection
    for bad_p in (
        "%6d%6f%64%65%5f%62/us.parquet",
        "data/mode\uff3fb/us.parquet",
        "data/eval.parquet",
        "data/reserve_2007.parquet",
        "data/holdout_2025.parquet",
        "data/scaler-train.json",
        "data/omni_5fam.parquet",
        "../secret/train.parquet",
        "data/post_2020.parquet",
        "data/train.parquet\x00.txt",
        "data/train.parquet\n",
    ):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_path_firewall(bad_p)
    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_day(-999999)
    with pytest.raises(TypeError):
        w3h.validate_mode_a_epoch_days(np.ma.array([17000, 17001], mask=[False, True]))

    # P0-06 + P1-01/02: fm8_partition_ids hook, NaN y mask, detached last_outputs, FM8 subcfg
    tm_f1 = TitansModel()
    with pytest.raises(w3h.Wave3HContrastiveMTLError):
        w3h.attach_wave3h_contrastive_mtl_upgrade(
            tm_f1,
            "F1",
            active_fm8_codes=(17,),
            rnc_cfg=w3h.PolarRDVolRnCConfig(in_dim=16, active_fm8_codes=(17, 35)),
            enabled=False,
        )
    hf1 = w3h.attach_wave3h_contrastive_mtl_upgrade(tm_f1, "F1", active_fm8_codes=(17,))
    with torch.no_grad():
        hf1.module.res_proj.weight.fill_(0.2)  # type: ignore[union-attr]
    x_in = torch.randn(4, 16)
    base_y = tm_f1.lin(x_in)
    cn_ids = torch.tensor([35, 35, 35, 35], dtype=torch.int64)
    out_cn = tm_f1(x_in, fm8_partition_ids=cn_ids)
    assert float((out_cn - base_y).abs().max().item()) == 0.0
    assert hf1.last_outputs["h_out"].requires_grad is False  # Detached (zero VRAM graph leak!)
    # NaN y[0] MUST produce zero grad on mu_z[0]
    mu_req = torch.randn(6, requires_grad=True)
    y_nan = torch.tensor([float("nan"), 0.01, -0.02, 0.03, -0.01, 0.02])
    sig_ok = torch.full((6,), 0.02)
    ld = hf1.compute_contrastive_and_pref_losses(
        torch.randn(6, 16), mu_req, y_nan, sig_ok, fm8_ids=torch.full((6,), 17, dtype=torch.int64)
    )
    (g_mu,) = torch.autograd.grad(ld["total_loss"], mu_req)
    assert float(g_mu[0].item()) == 0.0
    hf1.remove()

    # P1-03: scoringrules rejects float16 / MaskedArray / sigma <= 0
    with pytest.raises(w3h.Wave3HPrecisionError):
        w3h.verify_wave3h_scoringrules_parity(
            np.array([0.01, -0.01], dtype=np.float16), np.array([0.6, 0.4], dtype=np.float64)
        )
    with pytest.raises(w3h.Wave3HContrastiveMTLError):
        w3h.verify_wave3h_scoringrules_parity(
            np.array([0.01, -0.01]),
            np.array([0.6, 0.4]),
            mu=np.zeros(2),
            sigma=np.array([-0.02, 0.02]),
        )


def test_18_r3_f2_step0_full_theta_and_mutant_kills() -> None:
    """Close Neon/Carbon #1594/#1597 P0-1/P1s: F2 step-0 full theta, firewall, 4 mutant kills."""
    # 1. P0-1: F2 AT STEP-0 (zero-init apical_film, NO manual gate edits!) MUST have non-zero grad
    # on BOTH theta[:d//4] AND theta[d//4:]!
    torch.manual_seed(1801)
    f2_s0 = w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=16, dtype=torch.float64))
    h_s0 = torch.randn(8, 16, dtype=torch.float64)
    o_s0 = f2_s0(h_s0)
    assert torch.equal(o_s0["h_out"].view(torch.int64), h_s0.view(torch.int64))
    loss_s0 = (
        o_s0["h_out"].pow(2).sum() + o_s0["z_str"].pow(2).sum() + o_s0["str_pred"].pow(2).sum()
    )
    loss_s0.backward()
    assert f2_s0.theta.grad is not None
    assert float(f2_s0.theta.grad[:4].norm().item()) > 1e-5
    assert float(f2_s0.theta.grad[4:].norm().item()) > 1e-5

    # 2. P1-1: Hyphenated rescued-fp32 and per-asset-session-rescued blocked!
    for bad_p in ("data/rescued-fp32.parquet", "data/per-asset-session-rescued.parquet"):
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_path_firewall(bad_p)

    # 3. Kill W3H_CMTL_M1_AUTOCAST (L409): ambient autocast(bfloat16) MUST match FP32 to 0-ULP!
    f2_ac = w3h.F2Wave3HContrastiveMTLModule(w3h.F2Wave3HConfig(hidden_dim=16, dtype=torch.float32))
    with torch.no_grad():
        f2_ac.apical_film.weight.fill_(0.05)  # type: ignore[union-attr]
    h32 = torch.randn(8, 16, dtype=torch.float32)
    ref_ac = f2_ac(h32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        got_ac = f2_ac(h32)
    assert got_ac["h_out"].dtype == torch.float32
    assert got_ac["str_pred"].dtype == torch.float32
    assert torch.equal(got_ac["h_out"].view(torch.int32), ref_ac["h_out"].view(torch.int32))
    assert torch.equal(got_ac["str_pred"].view(torch.int32), ref_ac["str_pred"].view(torch.int32))

    # 4. Kill W3H_CMTL_M3_MASKED_ARR: np.ma.MaskedArray MUST be rejected!
    ma_f = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False], dtype=np.float64)
    with pytest.raises((TypeError, w3h.Wave3HPrecisionError)):
        w3h.verify_wave3h_scoringrules_parity(ma_f, np.array([0.2, 0.5, 0.8], dtype=np.float64))
    ma_i = np.ma.masked_array([15000, 15001], mask=[False, True], dtype=np.int64)
    with pytest.raises((TypeError, w3h.Wave3HPrecisionError, w3h.Wave3HContrastiveMTLError)):
        w3h.validate_mode_a_epoch_days(ma_i)

    # 5. Kill CMTL-M05 (L599): temperature <= 0 rejected!
    for bad_t in (0.0, -0.1):
        with pytest.raises(w3h.Wave3HContrastiveMTLError):
            w3h.PolarRDVolRnCConfig(temperature=bad_t)

    # 6. Kill CMTL-M03 (L1552): F1Wave3HConfig(family="F2") rejected (#419)!
    with pytest.raises(w3h.Wave3HFamilyIsolationError):
        w3h.F1Wave3HConfig(family="F2")  # type: ignore[arg-type]


def test_wave3h_cmtl_window2_continuous_expanding_protocol_mode():
    """Verify Window-2 continuous_expanding in Wave 3H Contrastive MTL 5 families."""
    gfc_od = np.array([13140, 13149, 13500, 14609], dtype=np.int64)
    gfc_md = np.array([14620, 13155, 13510, 14615], dtype=np.int64)

    with pytest.raises(w3h.Wave3HSealError):
        w3h.validate_mode_a_epoch_days(gfc_od, maturity_days=gfc_md)

    ok_od = w3h.validate_mode_a_epoch_days(
        gfc_od,
        maturity_days=gfc_md,
        protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert np.array_equal(ok_od, gfc_od)

    for pm in (w3h.PROTOCOL_MODE_RESERVE_SEALED, w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING):
        for bad in (-16072, 18628, 19723):
            with pytest.raises(w3h.Wave3HSealError):
                w3h.validate_mode_a_epoch_day(bad, protocol_mode=pm)
        with pytest.raises(w3h.Wave3HSealError):
            w3h.validate_mode_a_epoch_days(
                np.array([15005], dtype=np.int64),
                maturity_days=np.array([15000], dtype=np.int64),
                protocol_mode=pm,
            )
    with pytest.raises(w3h.Wave3HSealError, match="INVALID_PROTOCOL_MODE"):
        w3h.validate_mode_a_epoch_day(15000, protocol_mode="invalid_mode")

    # Standalone F5 module forward accepts GFC day 13500 under continuous_expanding
    mod = w3h.F5Wave3HContrastiveMTLModule(
        w3h.F5Wave3HConfig(
            hidden_dim=16,
            har_dim=4,
            protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
        )
    )
    out = mod(torch.randn(4, 16, dtype=torch.float32), epoch_day=13500)
    assert bool(torch.isfinite(out["h_out"]).all())

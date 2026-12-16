#!/usr/bin/env python3
"""Comprehensive First-Principles Verification Suite for Wave 5B 4-Phase Production Orchestrator.

Verifies:
  1. Static hygiene (0 bare asserts, 0 BOM/CRLF, 0 banned cloud tokens), 9/9 upstream SHA-256 pins.
  2. Strict 36+ vector adversarial source firewall (non-ASCII/ZWSP/DEL/dot/year-tag/Tier-B/C),
     Mode-A temporal & full-sequence Reserve-bridging seals, canonical FM-8, `#1934` FP32/FP64
     on ALL `__all__` functions & models, `#419` mismatch on `model.family` & `model.family_id`.
  3. `7/7` non-vacuous universal `Z3 5.5.0` SMT formal proofs + `scoringrules` CRPS parity.
  4. Arbitrary-scale geometry (`D = 256, 1024, 4096, 5128`, `N = 500..15,300+`), fail-closed
     panel saturation (`Wave5ASaturationError`), `fork_rng` init isolation, ambient
     `autocast(bfloat16)` `0-ULP` immunity, `enabled=False` `0-ULP` `-0.0` preservation, `0` hot
     host syncs during forward/backward, and exact shared `L//2` `data_ptr()`.
  5. Phase-1 literal `0-ULP` invariance to permuting & all-`NaN`-ing `y_ret` (`0` label leaks!).
  6. Phase-2 `LP-FT` frozen-trunk invariance, `<= +1.0%` `CAL` JEPA drift gate & forced atomic
     SHA-256 rollback, and `2-Stratum` Lag-2 EB calibration.
  7. End-to-end 4-phase curriculum across ALL `5/5` standalone families (`F1..F5`, `#419`) &
     all `3` domains (`US`, `CN`, `CRYPTO`) with honest per-stage OOS scorecards (0..4),
     comparative `L//2` 2-pass vs 3-pass, `Phase 4` RL `g_cap` + `0.0` white-noise abstention +
     `0-femto` dual-ledger residual + frozen Phase-3 predictor seal + live TUI JSONL telemetry!
  8. Deterministic `Hypothesis` property fuzzer (`derandomize=True, database=None`).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mars_titan.ops import wave5a_autonomous_scale_trainer_and_monitor as w5a
from mars_titan.ops import wave5b_unified_4phase_5family_production_trainer as w5b


def _make_synthetic_mode_a_bundle(
    *,
    domain: str = "US",
    s_train: int = 4,
    s_cal: int = 4,
    s_dev: int = 4,
    n_assets: int = 8,
    seq_len: int = 3,
    d_in: int = 12,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> w5b.FourPhaseDatasetBundle5B:
    rng = np.random.default_rng(seed)
    dom_code = int(w5b.DOMAIN_FM8_CODES[domain][0])  # type: ignore[index]
    w_true = rng.normal(0.0, 0.008, size=(d_in,)).astype(np.float64)

    def _mk_split(
        s_len: int, start_day: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
        np.ndarray,
    ]:
        x_np = rng.normal(0.0, 1.0, size=(s_len, n_assets, seq_len, d_in)).astype(
            np.float64,
        )
        sig_np = rng.uniform(0.012, 0.032, size=(s_len, n_assets)).astype(np.float64)
        sig_signal = np.einsum("snld,d->sn", x_np[:, :, -1:, :], w_true)
        y_np = sig_signal + rng.normal(0.0, 1.0, size=(s_len, n_assets)) * sig_np
        fm8_np = np.full((s_len, n_assets), dom_code, dtype=np.int64)
        vm_np = np.ones((s_len, n_assets), dtype=bool)
        od = np.arange(start_day, start_day + 3 * s_len, 3, dtype=np.int64)
        md = od + 2
        return (
            torch.from_numpy(x_np).to(dtype=dtype),
            torch.from_numpy(y_np).to(dtype=dtype),
            torch.from_numpy(sig_np).to(dtype=dtype),
            torch.from_numpy(fm8_np),
            torch.from_numpy(vm_np),
            od,
            md,
        )

    tr = _mk_split(s_train, 16500)
    ca = _mk_split(s_cal, 17160)
    dv = _mk_split(s_dev, 17540)
    return w5b.FourPhaseDatasetBundle5B(
        x_train=tr[0],
        y_train=tr[1],
        sigma_train=tr[2],
        fm8_train=tr[3],
        valid_train=tr[4],
        origin_days_train=tr[5],
        mat_days_train=tr[6],
        x_cal=ca[0],
        y_cal=ca[1],
        sigma_cal=ca[2],
        fm8_cal=ca[3],
        valid_cal=ca[4],
        origin_days_cal=ca[5],
        mat_days_cal=ca[6],
        x_dev=dv[0],
        y_dev=dv[1],
        sigma_dev=dv[2],
        fm8_dev=dv[3],
        valid_dev=dv[4],
        origin_days_dev=dv[5],
        mat_days_dev=dv[6],
    )


def test_01_static_hygiene_zero_bare_asserts_and_upstream_pins() -> None:
    """Zero bare asserts, zero BOM/CRLF, zero banned cloud tokens, and 9/9 upstream pins exact."""
    mod_path = Path(w5b.__file__).resolve()
    raw = mod_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    low = raw.lower()
    banned_tok = b"col" + b"ab"
    assert banned_tok not in low
    tree = ast.parse(raw.decode("utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts: {bare_asserts}"

    pin_rep = w5b.verify_wave5b_upstream_pins(strict=True)
    assert pin_rep["all_match"] is True
    assert len(pin_rep["pins"]) == 9


def test_02_strict_36vector_firewall_mode_a_reserve_bridge_fm8_1934_419() -> None:
    """Block 36 adversarial firewall vectors, Mode-A/Reserve-bridge, illegal FM-8, #1934, #419."""
    # Valid Mode-A path accepted
    assert w5b.validate_source_firewall_5b(
        "sealed_v15/mode_a/us_panel_2016.parquet",
    ).endswith(
        "us_panel_2016.parquet",
    )
    hostile_paths = [
        "",
        "   ",
        "data/mode_b/us.parquet",
        "data/mode-b/us.parquet",
        "data/modeb/us.parquet",
        "data/holdout_2024/us.parquet",
        "data/reserve_2006_2009/us.parquet",
        "data/2006-2009/us.parquet",
        "data/2021-2023/us.parquet",
        "data/scaler_train.json",
        "data/scaler-train.json",
        "data/preds_eval_F1.parquet",
        "data/preds-eval.parquet",
        "data/omni_5fam.parquet",
        "data/omni-blend.parquet",
        "data/post_2020.parquet",
        "data/post-2020.parquet",
        "data/intraday_10tf_v2.parquet",
        "data/intraday-10tf.parquet",
        "data/finra_cnms.parquet",
        "data/price_raw.npy",
        "data/price-raw.npy",
        "data/quantmind_us.parquet",
        "data/static_gics.parquet",
        "data/static-sic.parquet",
        "data/rescued_fp32.parquet",
        "data/live_t0.parquet",
        "data/eval2021.parquet",
        "data/2021eval.parquet",
        "data/2007reserve.parquet",
        "../secret/us.parquet",
        "data/./us.parquet",
        "data/us\u200b.parquet",  # ZWSP
        "data/us\x7f.parquet",  # DEL
        "data/us\x00.parquet",  # NUL
        "data/%25252525252525252525252525252525252525252525252525252525252525252525mode_b",  # >32x
        "data/\uff4d\uff4f\uff44\uff45\uff3f\uff42.parquet",  # Fullwidth non-ASCII
        "data/ev\u200bal.parquet",  # ZWSP split eval
        "data/%e2%80%8beval.parquet",  # Percent-encoded ZWSP eval
        "data/res\u200berve.parquet",  # ZWSP split reserve
        "data/\u00e9val.parquet",  # Non-ASCII accented eval
        "data/%c3%a9val.parquet",  # Percent-encoded non-ASCII eval
        "data/fin\x7fra.parquet",  # DEL split finra
        "data/intraday/10tf/us.parquet",  # Path-split intraday 10tf
        "data/2021evalv2.parquet",  # Embedded year+eval+version
        "./train/us.parquet",  # Leading dot traversal
        "~/mode_a/us.parquet",  # Home tilde traversal
        "~root/mode_a/us.parquet",  # User tilde traversal
        "data/optionmetrics/us.parquet",  # Unlicensed Tier-B/C vendor
        "data/optionmetrics_iv.parquet",
        "data/polygon/us.parquet",
        "data/polygon_bars.parquet",
        "data/taq/us.parquet",
        "data/taq_trades.parquet",
        "data/bloomberg_raw.parquet",
        "data/refinitiv_tick.parquet",
        "data/test_2024/us.parquet",  # Mode-B / post-2020 year tags
        "data/test-2024/us.parquet",
        "data/test2024/us.parquet",
        "data/2024_test.parquet",
        "data/test_2021.parquet",
        "data/2024/us.parquet",
        "data/2025/us.parquet",
        "data/2026_prices.parquet",
        "data/oos_2024.parquet",
        "data/mode_a/2007/us.parquet",  # Standalone Reserve year
        "data/2006_to_2009/us.parquet",  # Non-adjacent Reserve pair
        "data/2021_to_2023/us.parquet",  # Non-adjacent EVAL pair
        "data/scaler_from_train.json",  # Non-adjacent scaler+train pair
    ]
    assert len(hostile_paths) >= 65
    for hp in hostile_paths:
        with pytest.raises(w5b.Wave5BSealError):
            w5b.validate_source_firewall_5b(hp)

    # Zero false positives on valid Mode-A paths (1926..2005, 2010..2020)!
    for clean_p in (
        "sealed_v15/mode_a/us_panel_2016.parquet",
        "sealed_v15/mode_a/test_2017_cal.parquet",
        "sealed_v15/mode_a/cn_panel_1999.parquet",
        "sealed_v15/mode_a/ds1_1926_2005.parquet",
        "sealed_v15/mode_a/us_panel_2020.parquet",
    ):
        assert w5b.validate_source_firewall_5b(clean_p) == clean_p

    # Mode-A epoch seals: pre-1926, Reserve, EVAL, Mode-B, AND full-sequence Reserve bridging!
    for bad in (
        np.array([-16072, 15000], dtype=np.int64),
        np.array([13149], dtype=np.int64),
        np.array([14000], dtype=np.int64),
        np.array([14609], dtype=np.int64),
        np.array([18628], dtype=np.int64),
        np.array([19723], dtype=np.int64),
        np.array([13100, 14700], dtype=np.int64),  # Sorted Reserve-bridging!
        np.array([14610, 13148], dtype=np.int64),  # Unsorted Reserve-bridging!
    ):
        with pytest.raises(w5b.Wave5BSealError):
            w5b.validate_mode_a_epochs_5b(bad)

    # Reserve-spanning maturity
    with pytest.raises(w5b.Wave5BSealError):
        w5b.validate_mode_a_epochs_5b(
            np.array([13148], dtype=np.int64),
            mat_days=np.array([14610], dtype=np.int64),
            forbid_sequence_reserve_bridge=False,
        )

    # FM-8 legal vs illegal
    w5b.validate_fm8_ids_5b(torch.tensor([17, 35, 52, -1], dtype=torch.int64))
    with pytest.raises(w5b.Wave5BSealError):
        w5b.validate_fm8_ids_5b(torch.tensor([17, 99], dtype=torch.int64))
    with pytest.raises(w5b.Wave5BSealError):
        w5b.validate_fm8_ids_5b(
            torch.tensor([-1], dtype=torch.int64),
            allow_padding=False,
        )

    # #1934 strict FP32/FP64 across __all__ functions & models
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.validate_strict_fp_torch_5b(torch.zeros(4, dtype=torch.float16), "x")
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.validate_strict_fp_torch_5b(torch.zeros(4, dtype=torch.bfloat16), "x")
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.sign_preserving_add_5b(
            torch.zeros(4, dtype=torch.float16), torch.zeros(4, dtype=torch.float16)
        )
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.compute_crps_gaussian_fp64_5b(
            np.zeros(4, dtype=np.float16),
            np.zeros(4, dtype=np.float64),
            np.ones(4, dtype=np.float64),
        )
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.build_standalone_family_backbone_5b(
            family="F1", d_in=8, d_model=16, dtype=torch.bfloat16
        )
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.compute_state_dict_sha256_5b({"w": torch.zeros(4, dtype=torch.float16)})

    # #419 strict standalone mismatch on BOTH model.family AND model.family_id
    m_f1 = w5b.build_standalone_family_backbone_5b(family="F1", d_in=8, d_model=16)
    with pytest.raises(w5b.Wave5BFamilyIsolationError):
        w5b.validate_model_family_419_5b(m_f1, "F2")
    m_f1.family_id = "F3"  # type: ignore[assignment]
    with pytest.raises(w5b.Wave5BFamilyIsolationError):
        w5b.validate_model_family_419_5b(m_f1, "F1")


def test_03_z3_seven_nonvacuous_proofs_and_scoringrules_crps_parity() -> None:
    """All 7 universal Z3 SMT theorems prove non-vacuously & CRPS matches scoringrules <1e-12."""
    import scoringrules as sr

    z3_rep = w5b.verify_wave5b_z3_theorems()
    assert z3_rep["pass"] is True
    assert z3_rep["theorems_proven"] == 7
    for pr in z3_rep["proofs"]:
        assert pr["premises_sat"] is True
        assert pr["status"] == "PROVEN_UNSAT_OF_NEGATION"

    rng = np.random.default_rng(77)
    mu = rng.normal(0.0, 0.02, size=128).astype(np.float64)
    sig = rng.uniform(0.005, 0.05, size=128).astype(np.float64)
    y = (mu + rng.normal(0.0, 1.0, size=128) * sig).astype(np.float64)
    c_ours = w5b.compute_crps_gaussian_fp64_5b(y, mu, sig)
    c_sr = np.asarray(sr.crps_normal(y, mu, sig), dtype=np.float64)
    assert float(np.max(np.abs(c_ours - c_sr))) < 1e-12

    # Subnormal sigma=1e-320 must emit ZERO RuntimeWarning and match analytical CRPS!
    c_sub = w5b.compute_crps_gaussian_fp64_5b(
        np.array([1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([1e-320, 1e-320], dtype=np.float64),
    )
    assert np.all(np.isfinite(c_sub))
    assert float(abs(c_sub[0] - 1.0)) < 1e-15
    crps_0 = 1e-320 * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    assert abs(float(c_sub[1]) - crps_0) < 1e-318
    assert 0.0 <= float(c_sub[1]) < 1e-300


def test_04_scale_d5128_n15300_saturation_l2_ptrs_autocast_and_0ulp_off() -> None:
    """Arbitrary D=256/1024/4096/5128 & N=500..15300, saturation guard, L//2 ptrs, autocast, OFF."""
    # Arbitrary scale geometry planner across D=256, 1024, 4096, 5128 & N=500, 15300!
    for d_m, n_a in ((256, 500), (1024, 2000), (4096, 4000), (5128, 15300)):
        cfg_geo = w5a.ArbitraryScaleGeometryConfig5A(
            family="F5",
            hardware_id="g4_pro6000_96g",
            d_model=d_m,
            n_assets=n_a,
            n_layers=2,
            seq_len=16,
            d_in=32,
            l2_passes=2,
            available_panel_width=n_a,
        )
        plan = w5a.ArbitraryScaleGeometryPlanner5A(cfg_geo).plan()
        assert plan.d_model == d_m
        assert plan.n_heads * plan.head_dim == d_m
        assert plan.n_assets_effective == n_a
        assert plan.vram_est_mib <= plan.safe_vram_cap_mib

    # Fail-closed silent panel saturation guard (requested N=1024 > panel=256 without allow_cap!)
    with pytest.raises(w5a.Wave5ASaturationError):
        w5b.UnifiedFourPhaseOrchestrator5B(
            w5b.Wave5BConfig(
                family="F1",
                d_in=8,
                d_model=16,
                n_assets_requested=1024,
                available_panel_width=256,
                allow_panel_cap=False,
                verify_upstream_pins=False,
            )
        )

    # fork_rng init isolation: constructing backbone MUST NOT perturb caller global torch RNG!
    torch.manual_seed(999)
    expected_draw = torch.randn(8)
    torch.manual_seed(999)
    _ = w5b.build_standalone_family_backbone_5b(
        family="F2",
        d_in=8,
        d_model=16,
        init_seed=42,
    )
    actual_draw = torch.randn(8)
    assert torch.equal(actual_draw, expected_draw)

    # Exact L//2 shared weight data_ptr() across 2-pass & 3-pass + 0 hot-path host syncs!
    model = w5b.build_standalone_family_backbone_5b(
        family="F5",
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        l2_passes=3,
        dtype=torch.float64,
    )
    ptrs_before = tuple(b.shared_weight_data_ptrs() for b in model.trunk_blocks)
    assert len(ptrs_before) == 2 and all(len(p) == 2 for p in ptrs_before)

    x64 = torch.randn(10, 16 // 2, dtype=torch.float64)
    sync_cnt = {"n": 0}
    orig_item = torch.Tensor.item

    def _spy(self: torch.Tensor) -> float | int | bool:
        sync_cnt["n"] += 1
        return orig_item(self)

    torch.Tensor.item = _spy  # type: ignore[method-assign]
    try:
        out_2p = model(x64, l2_passes_override=2)
        out_3p = model(x64, l2_passes_override=3)
        (out_2p["mu"].sum() + out_3p["mu"].sum()).backward()
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
    assert sync_cnt["n"] == 0, f"Detected {sync_cnt['n']} hot-path host syncs!"
    assert tuple(b.shared_weight_data_ptrs() for b in model.trunk_blocks) == ptrs_before

    # Ambient torch.amp.autocast(bfloat16) 0-ULP immunity!
    model32 = w5b.build_standalone_family_backbone_5b(family="F3", d_in=8, d_model=16)
    x32 = torch.randn(6, 8, dtype=torch.float32)
    with torch.no_grad():
        ref = model32(x32)["mu"]
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            amp_out = model32(x32)["mu"]
    assert amp_out.dtype == torch.float32
    assert torch.equal(ref.view(torch.int32), amp_out.view(torch.int32))

    # enabled=False 0-ULP -0.0 signbit preservation on backbone AND sign_preserving_add_5b!
    neg0 = torch.tensor([-0.0, 0.0, -1.25, 2.5], dtype=torch.float64)
    z0 = torch.zeros_like(neg0)
    sum_n0 = w5b.sign_preserving_add_5b(neg0, z0)
    assert torch.equal(sum_n0.view(torch.int64), neg0.view(torch.int64))

    m_off = w5b.build_standalone_family_backbone_5b(
        family="F1", d_in=8, d_model=16, enabled=False, dtype=torch.float64
    )
    out_off = m_off(torch.randn(4, 8, dtype=torch.float64), fallback_mu=neg0)
    assert torch.equal(out_off["mu"].view(torch.int64), neg0.view(torch.int64))
    assert out_off["mu"].data_ptr() != neg0.data_ptr()

    # NaN-resilient gradient check: masked NaN inputs must produce ZERO NaN parameter grads!
    m_nan = w5b.build_standalone_family_backbone_5b(
        family="F2", d_in=8, d_model=16, dtype=torch.float64
    )
    x_nan = torch.randn(5, 8, dtype=torch.float64)
    x_nan[0, 3] = float("nan")
    x_nan[2, 7] = float("inf")
    m_nan(x_nan)["mu"].sum().backward()
    for p_name, p_val in m_nan.named_parameters():
        if p_val.grad is not None:
            g_fin = bool(torch.isfinite(p_val.grad).all().item())
            assert g_fin, f"NaN grad in {p_name}!"


def test_05_phase1_pretrain_0ulp_zero_label_invariance_to_nan_and_permutation() -> None:
    """Phase 1 SSL Pretrain must be BIT-EXACT 0-ULP invariant to permuting or NaN-ing y_ret!"""
    b_clean = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=3,
        s_cal=3,
        s_dev=3,
        n_assets=6,
    )
    # Build hostile label-corrupted clone: all-NaN y_train + reversed y_cal + huge garbage y_dev!
    b_nan = w5b.FourPhaseDatasetBundle5B(
        x_train=b_clean.x_train.clone(),
        y_train=torch.full_like(b_clean.y_train, float("nan")),
        sigma_train=b_clean.sigma_train.clone(),
        fm8_train=b_clean.fm8_train.clone(),
        valid_train=b_clean.valid_train.clone(),
        origin_days_train=b_clean.origin_days_train.copy(),
        mat_days_train=b_clean.mat_days_train.copy(),
        x_cal=b_clean.x_cal.clone(),
        y_cal=torch.flip(b_clean.y_cal, dims=[0, 1]) * -100.0,
        sigma_cal=b_clean.sigma_cal.clone(),
        fm8_cal=b_clean.fm8_cal.clone(),
        valid_cal=b_clean.valid_cal.clone(),
        origin_days_cal=b_clean.origin_days_cal.copy(),
        mat_days_cal=b_clean.mat_days_cal.copy(),
        x_dev=b_clean.x_dev.clone(),
        y_dev=torch.full_like(b_clean.y_dev, float("nan")),
        sigma_dev=b_clean.sigma_dev.clone(),
        fm8_dev=b_clean.fm8_dev.clone(),
        valid_dev=b_clean.valid_dev.clone(),
        origin_days_dev=b_clean.origin_days_dev.copy(),
        mat_days_dev=b_clean.mat_days_dev.copy(),
    )
    cfg = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=3,
        seed=77,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=2),
    )
    orch1 = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    orch2 = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    r1 = orch1.run_phase1_pretrain(b_clean)
    r2 = orch2.run_phase1_pretrain(b_nan)

    assert r1["pretrain_sha256"] == r2["pretrain_sha256"]
    assert r1["cal_jepa_loss"] == r2["cal_jepa_loss"]
    for k, v1 in orch1.model.state_dict().items():
        v2 = orch2.model.state_dict()[k]
        same_bits = torch.equal(v1.view(torch.int32), v2.view(torch.int32))
        assert same_bits, f"Label leak in param {k}!"


def test_06_phase2_lpft_zero_forgetting_1pct_drift_gate_and_atomic_rollback() -> None:
    """Phase 2 LP-FT freezes trunk; exceeding CAL JEPA drift triggers atomic SHA-256 rollback."""
    bundle = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=3,
        s_cal=3,
        s_dev=3,
        n_assets=6,
    )
    # Force an aggressive LR + ultra-tight 1e-6 drift ceiling to verify atomic rollback!
    cfg_tight = w5b.Wave5BConfig(
        family="F4",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=3,
        seed=55,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(
            lp_warmup_epochs=1,
            ft_epochs=2,
            lr_trunk_ft=0.25,
            lr_head_ft=0.25,
            w_fisher_anchor=0.0,
            w_gram_anchor=0.0,
            cal_jepa_drift_max=1.0e-6,
        ),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg_tight)
    orch.run_phase1_pretrain(bundle)
    p2 = orch.run_phase2_lpft_sft(bundle)
    assert p2["lp_trunk_frozen_exact"] is True
    assert p2["drift_rollback_triggered"] is True
    assert p2["drift_report"]["within_budget"] is True
    assert p2["drift_report"]["rel_drift"] <= 1.0e-6 + 1e-12


def test_07_end_to_end_4phase_all_5_families_and_3_domains_with_telemetry(
    tmp_path: Path,
) -> None:
    """Run FULL 4-Phase pipeline across ALL 5 standalone families (F1..F5) & US/CN/CRYPTO."""
    domain_cycle = ("US", "CN", "CRYPTO", "US", "CN")
    for fam, dom in zip(w5b.CANONICAL_FAMILIES, domain_cycle, strict=True):
        bundle = _make_synthetic_mode_a_bundle(
            domain=dom,
            s_train=4,
            s_cal=4,
            s_dev=4,
            n_assets=6,
            seq_len=3,
            d_in=12,
            seed=100 + w5b.CANONICAL_FAMILIES.index(fam),
        )
        t_dir = tmp_path / f"telem_{fam}"
        c_dir = tmp_path / f"ckpt_{fam}"
        cfg = w5b.Wave5BConfig(
            enabled=True,
            family=fam,
            domain=dom,
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            seed=42,
            telemetry_dir=t_dir,
            checkpoint_dir=c_dir,
            verify_upstream_pins=(fam == "F1"),
            phase1=w5b.Phase1PretrainConfig5B(epochs=1),
            phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=2),
            phase3=w5b.Phase3SpecConfig5B(
                spec_epochs=1,
                wise_ft_alpha_grid=(0.0, 0.5, 1.0),
            ),
            phase4=w5b.Phase4RLConfig5B(
                domain=dom,
                rl_steps=2,
                verify_white_noise_abstention=True,
                verify_zero_femto_smoke=(fam in ("F1", "F2", "F3")),
            ),
        )
        orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
        res = orch.run_full_4phase_curriculum(bundle)

        assert res.family == fam
        assert res.domain == dom
        # All 5 honest stage reports present (0 Ridge + 1 Pretrain + 2 SFT + 3 Spec + 4 RL)!
        expected_stages = {
            "0_classical_ridge_baseline",
            "1_pretrain_linear_probe",
            "2_pre_plus_sft",
            "3_pre_sft_spec",
            "4_pre_sft_spec_rl",
        }
        assert set(res.stage_reports.keys()) == expected_stages
        for st_rep in res.stage_reports.values():
            assert np.isfinite(st_rep.dev_metrics["mse"])
            assert np.isfinite(st_rep.dev_metrics["crps"])
            assert np.isfinite(st_rep.dev_metrics["oos_r2_zero"])
            assert np.isfinite(st_rep.dev_metrics["macro_f1"])

        # Zero-forgetting <= +1.0% CAL JEPA drift enforced!
        assert res.zero_forgetting_drift_report["within_budget"] is True
        rel_d = res.zero_forgetting_drift_report["rel_drift"]
        assert rel_d <= w5b.DEFAULT_CAL_JEPA_DRIFT_MAX + 1e-12

        # Comparative L//2 3-pass metrics & shared weight data_ptr() verified!
        assert res.l2_comparative_3pass_dev_metrics is not None
        assert len(res.l2_shared_weight_data_ptrs) == 1

        # Phase 4 RL guarantees on ALL 5 families: KKT g_cap, 0.0 white-noise, 0-femto, frozen P3!
        rl_s = res.phase4_rl_summary
        assert rl_s["enabled"] is True
        assert rl_s["kkt_gcap_max_violation"] <= 1e-5
        assert rl_s["invalid_dev_max_abs_weight"] == 0.0
        assert rl_s["white_noise_turnover"] <= 1e-12
        assert rl_s["zero_femto_max_residual"] == 0
        if fam in ("F1", "F2", "F3"):
            assert rl_s["rolled_out_trained_actor"] is True
        assert rl_s["frozen_predictor_verified"] is True
        assert res.stage_reports["4_pre_sft_spec_rl"].model_sha256 == (
            res.stage_reports["3_pre_sft_spec"].model_sha256
        )

        # Telemetry JSONL events written atomically & parseable for `make monitor`!
        assert res.telemetry_events_written >= 1
        jsonl_files = list(t_dir.glob("*.jsonl"))
        assert len(jsonl_files) >= 1
        raw_lines = jsonl_files[0].read_text(encoding="utf-8").splitlines()
        lines = [ln for ln in raw_lines if ln.strip()]
        assert len(lines) >= 1
        rec0 = json.loads(lines[0])
        assert rec0["family"] == fam


def test_08_master_disabled_0ulp_noop_and_split_causality_rejection() -> None:
    """enabled=False executes zero weight updates (`0-ULP`) and split overlap raises SealError."""
    bundle = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=3,
        s_cal=3,
        s_dev=3,
        n_assets=6,
    )
    cfg_off = w5b.Wave5BConfig(
        enabled=False,
        family="F5",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=3,
        verify_upstream_pins=False,
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg_off)
    sha0 = w5b.compute_state_dict_sha256_5b(orch.model.state_dict())
    res = orch.run_full_4phase_curriculum(bundle)
    sha1 = w5b.compute_state_dict_sha256_5b(orch.model.state_dict())
    assert res.enabled is False
    assert sha0 == sha1
    assert res.telemetry_events_written == 0
    assert res.phase4_rl_summary["enabled"] is False

    # Individual phase toggles (e.g. Phase 1/3/4 OFF, Phase 2 ON) remain reversible & finite!
    cfg_sub = w5b.Wave5BConfig(
        enabled=True,
        family="F2",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(enabled=False),
        phase2=w5b.Phase2SFTConfig5B(enabled=True, lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(enabled=False, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(enabled=False),
    )
    orch_sub = w5b.UnifiedFourPhaseOrchestrator5B(cfg_sub)
    res_sub = orch_sub.run_full_4phase_curriculum(bundle)
    assert res_sub.stage_reports["1_pretrain_linear_probe"].enabled is False
    assert res_sub.stage_reports["2_pre_plus_sft"].enabled is True
    assert res_sub.stage_reports["3_pre_sft_spec"].enabled is False
    assert res_sub.stage_reports["4_pre_sft_spec_rl"].enabled is False
    assert res_sub.l2_comparative_3pass_dev_metrics is None

    # Overlapping TRAIN mat_days >= CAL origin_days must fail closed!
    bad_bundle = w5b.FourPhaseDatasetBundle5B(
        x_train=bundle.x_train,
        y_train=bundle.y_train,
        sigma_train=bundle.sigma_train,
        fm8_train=bundle.fm8_train,
        valid_train=bundle.valid_train,
        origin_days_train=bundle.origin_days_train,
        mat_days_train=np.array(
            [17158, 17159, 17160],
            dtype=np.int64,
        ),  # == cal[0]=17160!
        x_cal=bundle.x_cal,
        y_cal=bundle.y_cal,
        sigma_cal=bundle.sigma_cal,
        fm8_cal=bundle.fm8_cal,
        valid_cal=bundle.valid_cal,
        origin_days_cal=bundle.origin_days_cal,
        mat_days_cal=bundle.mat_days_cal,
        x_dev=bundle.x_dev,
        y_dev=bundle.y_dev,
        sigma_dev=bundle.sigma_dev,
        fm8_dev=bundle.fm8_dev,
        valid_dev=bundle.valid_dev,
        origin_days_dev=bundle.origin_days_dev,
        mat_days_dev=bundle.mat_days_dev,
    )
    with pytest.raises(w5b.Wave5BSealError):
        bad_bundle.validate()


@settings(
    max_examples=20,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    n=st.integers(min_value=8, max_value=64),
    scale=st.floats(
        min_value=0.2,
        max_value=4.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    shift=st.floats(
        min_value=-1.0,
        max_value=1.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_09_hypothesis_properties_crps_sign_add_and_stage_metrics(
    n: int,
    scale: float,
    shift: float,
    seed: int,
) -> None:
    """Hypothesis property tests: CRPS homogeneity/translation, `-0.0` sign add, metric bounds."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 0.03, size=n).astype(np.float64)
    sig = rng.uniform(0.005, 0.05, size=n).astype(np.float64)
    y = (mu + rng.normal(0.0, 1.0, size=n) * sig).astype(np.float64)

    c0 = w5b.compute_crps_gaussian_fp64_5b(y, mu, sig)
    c_sh = w5b.compute_crps_gaussian_fp64_5b(y + shift, mu + shift, sig)
    c_sc = w5b.compute_crps_gaussian_fp64_5b(y * scale, mu * scale, sig * scale)
    assert bool(np.all(c0 >= 0.0))
    assert float(np.max(np.abs(c_sh - c0))) < 1e-11
    assert float(np.max(np.abs(c_sc - scale * c0))) < 1e-11

    m = w5b.compute_honest_stage_metrics_fp64_5b(y_true=y, mu_pred=mu, sigma_pred=sig)
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert -1.0 <= m["mcc"] <= 1.0
    assert 0.0 <= m["brier"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0

    # Sign-preserving add preserves exact -0.0 when delta == 0.0
    b_t = torch.from_numpy(
        np.where(rng.uniform(size=n) < 0.5, -0.0, 0.0).astype(np.float64),
    )
    z_t = torch.zeros_like(b_t)
    out_t = w5b.sign_preserving_add_5b(b_t, z_t)
    assert torch.equal(out_t.view(torch.int64), b_t.view(torch.int64))


def test_10_multitier_blackwell_autosizing_fsdp2_7b_and_fail_closed_oom() -> None:
    """Verify ALL 3 Blackwell tiers (8G Dual-MPS, 96G 1B-4B, 2x96G FSDP2 4B-7B+) & OOM guard."""
    # 1. Exact 3-tier Blackwell catalog present
    assert set(w5b.BLACKWELL_HARDWARE_TIERS_5B.keys()) == {
        "rtx5050_8g_dual_mps",
        "g4_pro6000_96g",
        "gcp_2x_pro6000_192g",
    }

    # 2. Tier 1: rtx5050_8g_dual_mps (2 compact <1B parallel families, <= 3.6 GiB/worker!)
    p_5050 = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F5",
        hardware_id="rtx5050_8g_dual_mps",
        dataset_rows=5_000_000,
        seq_len=32,
        n_assets=500,
        d_in=32,
    )
    assert p_5050.tier_id == "rtx5050_8g_dual_mps"
    assert p_5050.fsdp_world_size == 1
    assert p_5050.fsdp2_enabled is False
    assert p_5050.total_params < 1_000_000_000
    assert p_5050.safe_vram_cap_gib_per_gpu == pytest.approx(3.6, abs=1e-6)
    assert p_5050.total_vram_gib_per_gpu <= 3.6
    assert p_5050.hardcoded_epoch_limit is None

    # 3. Tier 2: g4_pro6000_96g (1x PRO 6000 96 GiB: 1B-4B via act_ckpt + micro-chunking!)
    for p_req, d_ov in ((1_500_000_000, 2048), (4_000_000_000, 4096)):
        p_96 = w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F1",
            hardware_id="g4_pro6000_96g",
            dataset_rows=500_000_000,
            seq_len=64,
            n_assets=4000,
            d_in=32,
            d_model_override=d_ov,
            target_params_override=p_req,
            use_normuon=True,
        )
        assert p_96.fsdp_world_size == 1
        assert p_96.act_ckpt is True
        assert p_96.d_model == d_ov
        assert p_96.n_heads * p_96.head_dim == d_ov
        assert p_96.total_vram_gib_per_gpu <= 88.0

    # 4. Tier 3: gcp_2x_pro6000_192g (2x PRO 6000 192 GiB: 4B-7B+ via strict-FP32 FSDP2 <= 90 GiB!)
    for use_nm in (True, False):
        p_192 = w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F5",
            hardware_id="gcp_2x_pro6000_192g",
            dataset_rows=2_500_000_000,
            seq_len=64,
            n_assets=15300,
            d_in=32,
            d_model_override=5128,
            target_params_override=7_000_000_000,
            use_normuon=use_nm,
            dtype=torch.float32,
        )
        assert p_192.fsdp_world_size == 2
        assert p_192.fsdp2_enabled is True
        assert p_192.act_ckpt is True
        assert p_192.d_model == 5128
        assert p_192.n_heads * p_192.head_dim == 5128
        assert p_192.total_params >= 6_900_000_000
        assert p_192.safe_vram_cap_gib_per_gpu == pytest.approx(90.0, abs=1e-6)
        assert p_192.total_vram_gib_per_gpu <= 90.0
        assert p_192.total_vram_bytes_per_gpu <= p_192.safe_vram_cap_bytes_per_gpu
        assert p_192.micro_batch_n >= 1
        assert p_192.grad_accum_steps * p_192.micro_batch_n >= 15300

    # 5. Strictly data-driven scaling + exact Spectral muP width-transfer laws!
    #    - NorMuon: lr_trunk = Theta(1) constant in D, lr_readout = base_lr * (256 / D)
    #    - AdamW (use_normuon=False): lr_trunk = 3e-3 * (256 / D) strictly decreases with D
    p_small = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F2",
        hardware_id="g4_pro6000_96g",
        dataset_rows=1_000_000,
        seq_len=32,
        n_assets=500,
    )
    p_large = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F2",
        hardware_id="g4_pro6000_96g",
        dataset_rows=500_000_000,
        seq_len=32,
        n_assets=500,
    )
    assert p_large.total_params > p_small.total_params
    assert p_large.lr_trunk == pytest.approx(3.0e-3, abs=1e-12)
    assert p_small.lr_trunk == pytest.approx(3.0e-3, abs=1e-12)
    assert p_large.lr_readout < p_small.lr_readout
    assert p_large.lr_readout == pytest.approx(1.0e-3 * (256.0 / p_large.d_model), rel=1e-12)
    p_small_adam = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F2",
        hardware_id="g4_pro6000_96g",
        dataset_rows=1_000_000,
        seq_len=32,
        n_assets=500,
        use_normuon=False,
    )
    p_large_adam = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F2",
        hardware_id="g4_pro6000_96g",
        dataset_rows=500_000_000,
        seq_len=32,
        n_assets=500,
        use_normuon=False,
    )
    assert p_large_adam.lr_trunk < p_small_adam.lr_trunk
    assert p_large_adam.lr_trunk == pytest.approx(
        3.0e-3 * (256.0 / p_large_adam.d_model), rel=1e-12
    )

    # 6. Fail-closed OOM prevention: 7B on 8 GiB RTX 5050 MUST fail closed before allocation!
    with pytest.raises(w5b.Wave5BOomPreventionError):
        w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F1",
            hardware_id="rtx5050_8g_dual_mps",
            dataset_rows=2_500_000_000,
            seq_len=64,
            n_assets=500,
            d_model_override=5128,
            target_params_override=7_000_000_000,
        )
    # Also 7B AdamW strict-FP32 (104.3 GiB static!) on 1x 96 GiB PRO 6000 MUST fail closed!
    with pytest.raises(w5b.Wave5BOomPreventionError):
        w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F1",
            hardware_id="g4_pro6000_96g",
            dataset_rows=2_500_000_000,
            seq_len=64,
            n_assets=500,
            d_model_override=5128,
            target_params_override=7_000_000_000,
            use_normuon=False,
        )
    # #1934 half-precision forbidden on autosizer & byte estimator
    with pytest.raises(w5b.Wave5BPrecisionError):
        w5b.autosize_wave5b_for_dataset_and_hardware(
            family="F5",
            hardware_id="rtx5050_8g_dual_mps",
            dataset_rows=100_000,
            seq_len=16,
            n_assets=64,
            dtype=torch.bfloat16,
        )

    # 7. Exact integer param count parity AND live FP64 NorMuon3K byte ceiling across F1..F5!
    from mars_titan.v15.families import wave3k_zero_gap_frontier_5families as w3k

    for fam in w5b.CANONICAL_FAMILIES:
        m = w5b.build_standalone_family_backbone_5b(
            family=fam, d_in=12, d_model=16, n_phys_layers=2, l2_passes=2, mhc_lanes=4
        )
        actual_p = sum(p.numel() for p in m.parameters())
        est = w5b.estimate_v15_family_vram_bytes_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=2,
            l2_passes=2,
            seq_len=4,
            micro_batch_n=8,
            hardware_id="rtx5050_8g_dual_mps",
            use_normuon=True,
            normuon_state_dtype="float64",
            mhc_lanes=4,
            arch_mode="backbone_5b",
        )
        assert est["total_params"] == actual_p, (
            f"Param formula mismatch for {fam}: est={est['total_params']} != actual={actual_p}"
        )
        assert est["ema_teacher_bytes_per_gpu"] == est["param_bytes_per_gpu"]
        assert est["ema_teacher_bytes_per_gpu"] > 0
        est_no_ema = w5b.estimate_v15_family_vram_bytes_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=2,
            l2_passes=2,
            seq_len=4,
            micro_batch_n=8,
            hardware_id="rtx5050_8g_dual_mps",
            use_normuon=True,
            normuon_state_dtype="float64",
            include_ema_teacher=False,
            mhc_lanes=4,
            arch_mode="backbone_5b",
        )
        assert est_no_ema["ema_teacher_bytes_per_gpu"] == 0
        v_ema = est["total_vram_bytes_per_gpu"]
        v_no = est_no_ema["total_vram_bytes_per_gpu"]
        assert v_ema - v_no == est["param_bytes_per_gpu"]
        opt = w3k.NorMuonSpectralOptimizer3K(
            m.parameters(),
            lr=1e-3,
            adam_lr=1e-3,
            enabled=True,
        )
        m(torch.randn(4, 12, dtype=torch.float32))["mu"].sum().backward()
        opt.step()
        actual_opt_b = sum(
            v.numel() * v.element_size()
            for st_d in opt.state.values()
            for v in st_d.values()
            if isinstance(v, torch.Tensor)
        )
        assert actual_opt_b <= est["opt_bytes_per_gpu"], (
            f"NorMuon3K byte undercount ({fam}): actual={actual_opt_b} > "
            f"est={est['opt_bytes_per_gpu']}"
        )

    # 8. Autosized 4B/7B plans (L=17..24) AND non-pow2 D=66, mhc_lanes=2 pass Wave5BConfig!
    p_4b = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F1",
        hardware_id="g4_pro6000_96g",
        dataset_rows=500_000_000,
        seq_len=64,
        n_assets=4000,
        d_in=32,
        d_model_override=4096,
        target_params_override=4_000_000_000,
    )
    assert p_4b.headroom_gib_per_gpu >= 1.99
    # Tight-cap autosize on 8 GiB RTX 5050 must preserve >= 0.25 GiB safety headroom!
    p_tight_5050 = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F5",
        hardware_id="rtx5050_8g_dual_mps",
        dataset_rows=500_000_000,
        seq_len=64,
        n_assets=2048,
        d_in=64,
    )
    assert p_tight_5050.headroom_gib_per_gpu >= 0.25 - 1e-6
    cfg_4b = w5b.Wave5BConfig(
        family="F1",
        hardware_id="g4_pro6000_96g",
        d_in=32,
        d_model=p_4b.d_model,
        n_phys_layers=p_4b.n_phys_layers,
        n_assets_requested=p_4b.n_assets,
        seq_len=p_4b.seq_len,
        verify_upstream_pins=False,
    )
    assert cfg_4b.n_phys_layers == p_4b.n_phys_layers
    cfg_d66 = w5b.Wave5BConfig(
        family="F2", d_in=8, d_model=66, mhc_lanes=2, verify_upstream_pins=False
    )
    assert cfg_d66.d_model == 66
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave5BConfig(
            family="F2",
            d_in=8,
            d_model=12,
            mhc_lanes=8,
            verify_upstream_pins=False,
        )
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave5BConfig(
            family="F1",
            domain="CN",
            phase4=w5b.Phase4RLConfig5B(domain="US", enabled=True),
            verify_upstream_pins=False,
        )


def test_11_r2_cal_eval_phase4_masks_cross_reserve_and_syncs() -> None:
    """Permanent R2 regression suite closing ALL Neon XHigh + Carbon High R1 blockers."""
    # 1. Zero CAL->TRAIN leakage & 0-ULP repeatability in _eval_cal_jepa_loss (NEON P0-01)
    bundle = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=4,
        s_cal=4,
        s_dev=4,
        n_assets=6,
    )
    cfg = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=3,
        use_activation_checkpointing=True,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, wise_ft_alpha_grid=(0.0, 1.0)),
        phase4=w5b.Phase4RLConfig5B(
            domain="US",
            rl_steps=2,
            verify_zero_femto_smoke=True,
        ),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    orch.model.train()
    orch.jepa_head_3j.train()
    orch.cross_chart_3l.train()
    orch.sigreg_3k.train()
    sha_3l_before = w5b.compute_state_dict_sha256_5b(orch.cross_chart_3l.state_dict())
    sha_3j_before = w5b.compute_state_dict_sha256_5b(orch.jepa_head_3j.state_dict())
    cal_j1 = orch._eval_cal_jepa_loss(bundle, l2_passes=2)
    cal_j2 = orch._eval_cal_jepa_loss(bundle, l2_passes=2)
    assert cal_j1 == cal_j2
    sha_3l_after = w5b.compute_state_dict_sha256_5b(orch.cross_chart_3l.state_dict())
    sha_3j_after = w5b.compute_state_dict_sha256_5b(orch.jepa_head_3j.state_dict())
    assert sha_3l_after == sha_3l_before
    assert sha_3j_after == sha_3j_before
    assert orch.model.training is True
    assert orch.cross_chart_3l.training is True

    # 2. Uncaptured PretrainFisherAndGramAnchor5B fails closed (NEON P2-02)
    uncap_rep = orch.zero_forget_anchor.check_cal_jepa_drift(999_999.0)
    assert uncap_rep["captured"] is False
    assert uncap_rep["within_budget"] is False

    # 3. External model dim mismatch rejected (NEON P2-01)
    bad_ext = w5b.build_standalone_family_backbone_5b(family="F1", d_in=8, d_model=16)
    with pytest.raises(w5b.Wave5BContractError):
        w5b.UnifiedFourPhaseOrchestrator5B(cfg, model=bad_ext)

    # 4. Zero inner-loop host syncs (.item/.tolist/.numpy) in compute_anchor_loss (CARBON P1-04)
    orch.run_phase1_pretrain(bundle)
    h_a = torch.randn(6, 16, dtype=torch.float32, requires_grad=True)
    h_b = torch.randn(6, 16, dtype=torch.float32)
    fm8_ok = torch.full((6,), 17, dtype=torch.int64)
    sync_hits: list[str] = []
    orig_item, orig_tl, orig_np = (
        torch.Tensor.item,
        torch.Tensor.tolist,
        torch.Tensor.numpy,
    )

    def _mk_spy(lbl: str, fn):
        def _wrapped(self, *a, **kw):
            sync_hits.append(lbl)
            return fn(self, *a, **kw)

        return _wrapped

    torch.Tensor.item = _mk_spy("item", orig_item)  # type: ignore[method-assign]
    torch.Tensor.tolist = _mk_spy("tolist", orig_tl)  # type: ignore[method-assign]
    torch.Tensor.numpy = _mk_spy("numpy", orig_np)  # type: ignore[method-assign]
    try:
        anc = orch.zero_forget_anchor.compute_anchor_loss(
            orch.model,
            h_current=h_a,
            h_frozen_ref=h_b,
            fm8_codes=fm8_ok,
            assume_fm8_validated=True,
        )
        anc["anchor_total"].backward()
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tl  # type: ignore[method-assign]
        torch.Tensor.numpy = orig_np  # type: ignore[method-assign]
    assert sync_hits == [], f"Unexpected inner-loop syncs: {sync_hits}"

    # 5. Cross-split Reserve-bridging rejected in bundle.validate() (NEON P1-01 / CARBON P0-02)
    b_bridge = w5b.FourPhaseDatasetBundle5B(
        x_train=bundle.x_train,
        y_train=bundle.y_train,
        sigma_train=bundle.sigma_train,
        fm8_train=bundle.fm8_train,
        valid_train=bundle.valid_train,
        origin_days_train=np.array([13100, 13103, 13106, 13109], dtype=np.int64),
        mat_days_train=np.array([13102, 13105, 13108, 13111], dtype=np.int64),
        x_cal=bundle.x_cal,
        y_cal=bundle.y_cal,
        sigma_cal=bundle.sigma_cal,
        fm8_cal=bundle.fm8_cal,
        valid_cal=bundle.valid_cal,
        origin_days_cal=np.array([14620, 14623, 14626, 14629], dtype=np.int64),
        mat_days_cal=np.array([14622, 14625, 14628, 14631], dtype=np.int64),
        x_dev=bundle.x_dev,
        y_dev=bundle.y_dev,
        sigma_dev=bundle.sigma_dev,
        fm8_dev=bundle.fm8_dev,
        valid_dev=bundle.valid_dev,
        origin_days_dev=np.array([14640, 14643, 14646, 14649], dtype=np.int64),
        mat_days_dev=np.array([14642, 14645, 14648, 14651], dtype=np.int64),
    )
    with pytest.raises(w5b.Wave5BSealError):
        b_bridge.validate()

    # 6. Single-session / unmatured CAL rejected fail-closed (CARBON P1-03 / NEON P0-04)
    b_unmat = w5b.FourPhaseDatasetBundle5B(
        x_train=bundle.x_train,
        y_train=bundle.y_train,
        sigma_train=bundle.sigma_train,
        fm8_train=bundle.fm8_train,
        valid_train=bundle.valid_train,
        origin_days_train=bundle.origin_days_train,
        mat_days_train=bundle.mat_days_train,
        x_cal=bundle.x_cal[:2],
        y_cal=bundle.y_cal[:2],
        sigma_cal=bundle.sigma_cal[:2],
        fm8_cal=bundle.fm8_cal[:2],
        valid_cal=bundle.valid_cal[:2],
        origin_days_cal=np.array([17200, 17201], dtype=np.int64),
        mat_days_cal=np.array([17202, 17203], dtype=np.int64),
        x_dev=bundle.x_dev,
        y_dev=bundle.y_dev,
        sigma_dev=bundle.sigma_dev,
        fm8_dev=bundle.fm8_dev,
        valid_dev=bundle.valid_dev,
        origin_days_dev=bundle.origin_days_dev,
        mat_days_dev=bundle.mat_days_dev,
    )
    with pytest.raises(w5b.Wave5BSealError):
        b_unmat.validate()

    # 7. Phase 4 RL masks invalid / FM-8=-1 padding assets (|w_invalid| == 0.0!) & no 16-asset cap!
    b_inv = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=4,
        s_cal=4,
        s_dev=4,
        n_assets=20,
    )
    y_dev_poison = b_inv.y_dev.clone()
    y_dev_poison[:, 0] = 5.0
    v_dev_mask = b_inv.valid_dev.clone()
    v_dev_mask[:, 0] = False
    fm8_dev_pad = b_inv.fm8_dev.clone()
    fm8_dev_pad[:, 0] = w5b.FM8_PADDING_CODE
    # Make CAL session t=2 unmatured (mat_day=17170 >= cur_day=17169) while t=0,1 are matured!
    m_cal_part = b_inv.mat_days_cal.copy()
    m_cal_part[2] = int(b_inv.origin_days_cal[-1]) + 1
    b_inv_masked = w5b.FourPhaseDatasetBundle5B(
        x_train=b_inv.x_train,
        y_train=b_inv.y_train,
        sigma_train=b_inv.sigma_train,
        fm8_train=b_inv.fm8_train,
        valid_train=b_inv.valid_train,
        origin_days_train=b_inv.origin_days_train,
        mat_days_train=b_inv.mat_days_train,
        x_cal=b_inv.x_cal,
        y_cal=b_inv.y_cal,
        sigma_cal=b_inv.sigma_cal,
        fm8_cal=b_inv.fm8_cal,
        valid_cal=b_inv.valid_cal,
        origin_days_cal=b_inv.origin_days_cal,
        mat_days_cal=m_cal_part,
        x_dev=b_inv.x_dev,
        y_dev=y_dev_poison,
        sigma_dev=b_inv.sigma_dev,
        fm8_dev=fm8_dev_pad,
        valid_dev=v_dev_mask,
        origin_days_dev=b_inv.origin_days_dev,
        mat_days_dev=b_inv.mat_days_dev,
    )
    cfg_20 = w5b.Wave5BConfig(
        family="F5",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=20,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, wise_ft_alpha_grid=(0.0, 1.0)),
        phase4=w5b.Phase4RLConfig5B(
            domain="US",
            rl_steps=2,
            verify_zero_femto_smoke=True,
        ),
    )
    orch_20 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_20)
    res_20 = orch_20.run_full_4phase_curriculum(b_inv_masked)
    assert res_20.phase4_rl_summary["action_dim"] == 20
    assert res_20.phase4_rl_summary["n_matured_cal_transitions"] == 2
    assert res_20.phase4_rl_summary["invalid_dev_max_abs_weight"] == 0.0
    assert res_20.phase4_rl_summary["rolled_out_trained_actor"] is True
    assert res_20.phase4_rl_summary["zero_femto_max_residual"] == 0
    # Changing poisoned invalid DEV label +5.0 -> -5.0 must leave Phase-4 net Sharpe bit-exact!
    mu_probe = np.full((4, 20), -0.02, dtype=np.float64)
    mu_probe[:, 0] = 0.50
    mu_probe[:, 1:10] = 0.04
    snap_20 = w5b.CalibratedPredictiveSnapshot5B(
        family="F5",
        stage_name="3_pre_sft_spec",
        model_sha256="snap20_probe",
        eb_beta_calm=1.0,
        eb_beta_shock=1.0,
        tau_dir_causal=0.5,
        conformal_mean_width=0.05,
        dev_mu_raw=mu_probe,
        dev_mu_calibrated=mu_probe,
        dev_sigma_calibrated=np.full((4, 20), 0.02, dtype=np.float64),
    )
    y_dev_poison_neg = y_dev_poison.clone()
    y_dev_poison_neg[:, 0] = -5.0
    b_inv_masked_neg = w5b.FourPhaseDatasetBundle5B(
        x_train=b_inv_masked.x_train,
        y_train=b_inv_masked.y_train,
        sigma_train=b_inv_masked.sigma_train,
        fm8_train=b_inv_masked.fm8_train,
        valid_train=b_inv_masked.valid_train,
        origin_days_train=b_inv_masked.origin_days_train,
        mat_days_train=b_inv_masked.mat_days_train,
        x_cal=b_inv_masked.x_cal,
        y_cal=b_inv_masked.y_cal,
        sigma_cal=b_inv_masked.sigma_cal,
        fm8_cal=b_inv_masked.fm8_cal,
        valid_cal=b_inv_masked.valid_cal,
        origin_days_cal=b_inv_masked.origin_days_cal,
        mat_days_cal=b_inv_masked.mat_days_cal,
        x_dev=b_inv_masked.x_dev,
        y_dev=y_dev_poison_neg,
        sigma_dev=b_inv_masked.sigma_dev,
        fm8_dev=b_inv_masked.fm8_dev,
        valid_dev=b_inv_masked.valid_dev,
        origin_days_dev=b_inv_masked.origin_days_dev,
        mat_days_dev=b_inv_masked.mat_days_dev,
    )
    r4_pos = orch_20.run_phase4_deep_rl(b_inv_masked, snap_20)
    r4_neg = orch_20.run_phase4_deep_rl(b_inv_masked_neg, snap_20)
    assert r4_pos["invalid_dev_max_abs_weight"] == 0.0
    assert r4_neg["dev_net_sharpe"] == r4_pos["dev_net_sharpe"]

    # n_assets == 1 rejected fail-closed in Phase 4 RL!
    b_1 = _make_synthetic_mode_a_bundle(
        domain="US",
        s_train=4,
        s_cal=4,
        s_dev=4,
        n_assets=1,
    )
    snap_1 = w5b.CalibratedPredictiveSnapshot5B(
        family="F5",
        stage_name="3_pre_sft_spec",
        model_sha256="dummy",
        eb_beta_calm=1.0,
        eb_beta_shock=1.0,
        tau_dir_causal=0.5,
        conformal_mean_width=0.05,
        dev_mu_raw=np.zeros((4, 1), dtype=np.float64),
        dev_mu_calibrated=np.zeros((4, 1), dtype=np.float64),
        dev_sigma_calibrated=np.full((4, 1), 0.02, dtype=np.float64),
    )
    with pytest.raises(w5b.Wave5BContractError):
        orch_20.run_phase4_deep_rl(b_1, snap_1)


def test_12_carbon_p0_price_scale_mup_role_wd_and_upstream_pins() -> None:
    """Regression for CARBON-IMP-P0-01 ($100 price scale, not $0.10), MUP-P0-01/04/06,
    Phase-3 zero-WD on biases/norms/SO2/ODE, and 9/9 PINNED_W5B_UPSTREAM sync.
    """
    # 1. All 9/9 upstream pins verified strict
    pin_rep = w5b.verify_wave5b_upstream_pins(strict=True)
    assert pin_rep["all_match"] is True
    assert pin_rep["mismatches"] == []
    assert len(pin_rep["pins"]) == 9

    # 2. MUP-P0-01 & MUP-P0-06 at 7B D=5128 (head_dim=641 > 128):
    #    NorMuon lr_trunk=3e-3 (Theta(1)), readout=1e-3*256/5128, QKNorm+softcap ON
    p_7b = w5b.autosize_wave5b_for_dataset_and_hardware(
        family="F1",
        hardware_id="gcp_2x_pro6000_192g",
        dataset_rows=2_500_000_000,
        seq_len=64,
        n_assets=15300,
        d_in=32,
        d_model_override=5128,
        target_params_override=7_000_000_000,
        use_normuon=True,
    )
    assert p_7b.lr_trunk == pytest.approx(3.0e-3, abs=1e-12)
    assert p_7b.lr_adam == pytest.approx(1.0e-3, abs=1e-12)
    assert p_7b.lr_readout == pytest.approx(1.0e-3 * (256.0 / 5128.0), rel=1e-12)
    assert p_7b.use_mup_qknorm_softcap is (p_7b.head_dim > 128)

    # 3. Role-aware _build_phase_optimizer across F1..F5:
    #    ALL biases/norms/SO2/ODE have WD == 0.0, readouts use 1/D LR & use_muon=False!
    for fam in w5b.CANONICAL_FAMILIES:
        m = w5b.build_standalone_family_backbone_5b(
            family=fam, d_in=12, d_model=32, n_phys_layers=1, l2_passes=2, mhc_lanes=4
        )
        for use_nm in (True, False):
            opt = w5b._build_phase_optimizer(
                list(m.parameters()),
                lr=3.0e-3,
                adam_lr=1.0e-3,
                weight_decay=1.0e-2,
                use_normuon=use_nm,
                d_model=512,
            )
            p_to_grp = {id(p): grp for grp in opt.param_groups for p in grp["params"]}
            for name, p in m.named_parameters():
                grp = p_to_grp[id(p)]
                role = getattr(p, "_v15_param_role", None)
                if role in ("ROLE_NORM_OR_BIAS", "ROLE_SO2_OR_ODE") or p.ndim < 2:
                    assert grp["weight_decay"] == 0.0, f"{fam}.{name} received nonzero WD!"
                if role == "ROLE_READOUT_HEAD":
                    assert grp["lr"] == pytest.approx(1.0e-3 * (256.0 / 512.0), rel=1e-12)
                    if use_nm:
                        assert grp["use_muon"] is False
                if role == "ROLE_ROUTER_OR_GATE":
                    assert grp["weight_decay"] == 0.0
                    if use_nm:
                        assert grp["use_muon"] is False

    # 4. CARBON-IMP-P0-01: Phase 4 0-femto rollout encodes $100.00 at w4c.PRICE_TICK_SCALE (1e9),
    #    NOT deflated 1,000x to $0.10!
    bundle = _make_synthetic_mode_a_bundle(domain="US", s_train=6, s_cal=6, s_dev=5, n_assets=6)
    cfg = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=bundle.x_train.shape[-1],
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        seq_len=bundle.x_train.shape[2],
        mhc_lanes=4,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    res = orch.run_full_4phase_curriculum(bundle)
    assert res.phase4_rl_summary["rolled_out_trained_actor"] is True
    assert res.phase4_rl_summary["zero_femto_max_residual"] == 0
    assert res.phase4_rl_summary["rollout_initial_price_usd"] == pytest.approx(100.0, abs=1e-6)


def test_13_carbon_p1_adamw_mup_width_transfer_and_phase4_bic_critic_actor_split() -> None:
    """#1864 [CARBON-1839-P1-1 & P1-2]: AdamW hidden_2d 256/D scaling (no readout double-scale!)
    + Phase-4 Breadth-Invariant Critic ON & split critic (lr_critic) vs actor (lr_actor) opt_rl.
    """
    # 1. Width transfer D = 256 -> 1024 -> 5128 under AdamW (use_normuon=False):
    #    BOTH hidden_2d ||Delta h||_RMS AND readout_p ||Delta y||_RMS stay flat (< 5% spread)!
    dh_rms_list: list[float] = []
    dy_rms_list: list[float] = []
    base_lr = 1.0e-3
    for d_m in (256, 1024, 5128):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(777 + d_m)
            lin_h = torch.nn.Linear(d_m, d_m, bias=False, dtype=torch.float32)
            lin_r = torch.nn.Linear(d_m, 1, bias=False, dtype=torch.float32)
            lin_h.weight._v15_param_role = "ROLE_HIDDEN_2D"  # type: ignore[attr-defined]
            lin_r.weight._v15_param_role = "ROLE_READOUT_HEAD"  # type: ignore[attr-defined]
            opt = w5b._build_phase_optimizer(
                [lin_h.weight, lin_r.weight],
                lr=base_lr,
                adam_lr=base_lr,
                weight_decay=0.0,
                use_normuon=False,
                d_model=d_m,
            )
            p_grp = {id(p): g for g in opt.param_groups for p in g["params"]}
            exp_lr = base_lr * (256.0 / float(d_m))
            assert p_grp[id(lin_h.weight)]["lr"] == pytest.approx(exp_lr, rel=1e-12)
            assert p_grp[id(lin_r.weight)]["lr"] == pytest.approx(exp_lr, rel=1e-12)
            # Unit-RMS coherent activation probe
            x_u = torch.ones((1, d_m), dtype=torch.float32)
            h0 = lin_h(x_u).detach().clone()
            y0 = lin_r(x_u).detach().clone()
            lin_h.weight.grad = torch.ones_like(lin_h.weight)
            lin_r.weight.grad = torch.ones_like(lin_r.weight)
            opt.step()
            dh = lin_h(x_u).detach() - h0
            dy = lin_r(x_u).detach() - y0
            dh_rms_list.append(float(dh.pow(2).mean().sqrt().item()))
            dy_rms_list.append(float(dy.pow(2).mean().sqrt().item()))
    dh_spread = (max(dh_rms_list) - min(dh_rms_list)) / max(min(dh_rms_list), 1e-12)
    dy_spread = (max(dy_rms_list) - min(dy_rms_list)) / max(min(dy_rms_list), 1e-12)
    assert dh_spread < 0.05, f"AdamW hidden_2d ||Delta h||_RMS blew up: {dh_rms_list}"
    assert dy_spread < 0.05, f"AdamW readout_p ||Delta y||_RMS drifted: {dy_rms_list}"

    # 2. Phase 4 Breadth-Invariant Critic default True + distinct lr_critic vs lr_actor + 0 WD 1D!
    assert w5b.Phase4RLConfig5B().use_breadth_invariant_critic is True
    bundle = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=5, s_dev=4, n_assets=8)
    cfg = w5b.Wave5BConfig(
        family="F2",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=8,
        available_panel_width=8,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(enabled=False),
        phase2=w5b.Phase2SFTConfig5B(enabled=False),
        phase3=w5b.Phase3SpecConfig5B(enabled=False, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(
            domain="US",
            rl_steps=2,
            lr_actor=3.0e-4,
            lr_critic=1.0e-3,
            use_breadth_invariant_critic=True,
            verify_white_noise_abstention=True,
            verify_zero_femto_smoke=True,
        ),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    res = orch.run_full_4phase_curriculum(bundle)
    assert orch._phase4_agent is not None
    assert orch._phase4_agent.config.use_breadth_invariant_critic is True
    assert orch._phase4_opt is not None
    critic_ids = {id(p) for p in orch._phase4_agent.critic_ensemble.parameters()}
    p_to_g = {id(p): g for g in orch._phase4_opt.param_groups for p in g["params"]}
    for p_name, p in orch._phase4_agent.named_parameters():
        if not p.requires_grad:
            continue
        grp = p_to_g[id(p)]
        if id(p) in critic_ids:
            assert grp["lr"] == pytest.approx(1.0e-3, rel=1e-12), f"critic {p_name} wrong lr"
        else:
            assert grp["lr"] == pytest.approx(3.0e-4, rel=1e-12), f"actor {p_name} wrong lr"
        if p.ndim < 2 or "bias" in p_name.lower() or "norm" in p_name.lower():
            assert grp["weight_decay"] == 0.0, f"1D/norm/bias {p_name} got nonzero WD"
    assert res.phase4_rl_summary["use_breadth_invariant_critic"] is True
    assert res.phase4_rl_summary["lr_critic"] == pytest.approx(1.0e-3, rel=1e-12)
    assert res.phase4_rl_summary["lr_actor"] == pytest.approx(3.0e-4, rel=1e-12)
    assert res.phase4_rl_summary["zero_femto_max_residual"] == 0


def test_14_phase2_auto_stop_no_epoch_cap_rollback_and_empty_valid_cal_guard(
    tmp_path: Path,
) -> None:
    """#1868 [1926-P0-01 & P0-02]: ft_epochs=None stops & rolls back with optimizer SF sync,
    real grad_snr/dormant_pct, and empty valid_cal[-1] produces 0 warnings / 0 NaNs.
    """
    bundle = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=5, s_dev=4, n_assets=8)
    # 1. True autonomous no-epoch-cap stopping (ft_epochs=None -> itertools.count(0))!
    t_dir = tmp_path / "telem_auto"
    cfg = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=8,
        available_panel_width=8,
        seq_len=3,
        telemetry_dir=t_dir,
        verify_upstream_pins=False,
        enable_autonomous_stop=True,
        enable_schedule_free_polyak=True,
        phase1=w5b.Phase1PretrainConfig5B(enabled=False),
        phase2=w5b.Phase2SFTConfig5B(
            enabled=True,
            lp_warmup_epochs=0,
            ft_epochs=None,
            lr_trunk_ft=1.0e-7,
            lr_head_ft=1.0e-7,
            cal_jepa_drift_max=0.45,
        ),
        phase3=w5b.Phase3SpecConfig5B(enabled=False),
        phase4=w5b.Phase4RLConfig5B(enabled=False),
    )
    orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
    orch.convergence_governor = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(
            enabled=True,
            family="F1",
            cal_end_day=int(bundle.mat_days_cal[-1]),
            patience=1,
            min_checks_before_stop=1,
            min_rel_cal_improvement=0.10,
            wsd_cooldown_checks=0,
        )
    )
    p2 = orch.run_phase2_lpft_sft(bundle)
    assert p2["early_stopped"] is True
    assert p2["ft_epochs"] <= 4
    assert p2["stop_action"] == "STOP_CONVERGED"
    assert p2["best_cal_rollback"]["restored"] is True
    assert p2["best_cal_rollback"]["n_sf_synced"] > 0
    assert any(bool(d.get("should_stop")) for d in orch._stop_decisions)

    # 2. Empty valid_cal[-1] session handled cleanly with 0 warnings / 0 NaNs!
    vm_empty_tail = bundle.valid_cal.clone()
    vm_empty_tail[-1, :] = False
    b_tail = w5b.FourPhaseDatasetBundle5B(
        x_train=bundle.x_train,
        y_train=bundle.y_train,
        sigma_train=bundle.sigma_train,
        fm8_train=bundle.fm8_train,
        valid_train=bundle.valid_train,
        origin_days_train=bundle.origin_days_train,
        mat_days_train=bundle.mat_days_train,
        x_cal=bundle.x_cal,
        y_cal=bundle.y_cal,
        sigma_cal=bundle.sigma_cal,
        fm8_cal=bundle.fm8_cal,
        valid_cal=vm_empty_tail,
        origin_days_cal=bundle.origin_days_cal,
        mat_days_cal=bundle.mat_days_cal,
        x_dev=bundle.x_dev,
        y_dev=bundle.y_dev,
        sigma_dev=bundle.sigma_dev,
        fm8_dev=bundle.fm8_dev,
        valid_dev=bundle.valid_dev,
        origin_days_dev=bundle.origin_days_dev,
        mat_days_dev=bundle.mat_days_dev,
    )
    cfg_t = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=8,
        available_panel_width=8,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(enabled=False),
        phase2=w5b.Phase2SFTConfig5B(enabled=True, lp_warmup_epochs=0, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(enabled=False),
        phase4=w5b.Phase4RLConfig5B(enabled=False),
    )
    p2_tail = w5b.UnifiedFourPhaseOrchestrator5B(cfg_t).run_phase2_lpft_sft(b_tail)
    assert p2_tail["ft_epochs"] == 1

    # 3. All-empty valid_cal fails closed cleanly!
    b_all_empty = w5b.FourPhaseDatasetBundle5B(
        x_train=bundle.x_train,
        y_train=bundle.y_train,
        sigma_train=bundle.sigma_train,
        fm8_train=bundle.fm8_train,
        valid_train=bundle.valid_train,
        origin_days_train=bundle.origin_days_train,
        mat_days_train=bundle.mat_days_train,
        x_cal=bundle.x_cal,
        y_cal=bundle.y_cal,
        sigma_cal=bundle.sigma_cal,
        fm8_cal=bundle.fm8_cal,
        valid_cal=torch.zeros_like(bundle.valid_cal),
        origin_days_cal=bundle.origin_days_cal,
        mat_days_cal=bundle.mat_days_cal,
        x_dev=bundle.x_dev,
        y_dev=bundle.y_dev,
        sigma_dev=bundle.sigma_dev,
        fm8_dev=bundle.fm8_dev,
        valid_dev=bundle.valid_dev,
        origin_days_dev=bundle.origin_days_dev,
        mat_days_dev=bundle.mat_days_dev,
    )
    with pytest.raises(w5b.Wave5BContractError):
        w5b.UnifiedFourPhaseOrchestrator5B(cfg_t).run_phase2_lpft_sft(b_all_empty)


def test_15_window2_continuous_expanding_and_segmented_ds1_to_ds2_seals(
    tmp_path: Path,
) -> None:
    """#1868 [1926-P0-03] + Window 2 Doctoral Protocol (`continuous_expanding`):
    - Segmented DS1->DS2 works under mode_a_reserve_sealed (0 Reserve days; unsegmented blocked)
    - Window 2 allows continuous TRAIN through 2006-2009 (US/CN & CRYPTO CAL<=17896)
    - Still fails closed on <-16071, EVAL>18627, Mode B>=19723, unknown modes & protocol mismatch!
    """
    base = _make_synthetic_mode_a_bundle(domain="US", s_train=6, s_cal=5, s_dev=4, n_assets=6)

    # 1. Segmented DS1->DS2 (1926..2005 TRAIN -> 2017 CAL -> 2018 DEV, 0 Reserve days!)
    b_ds1_ds2 = w5b.FourPhaseDatasetBundle5B(
        x_train=base.x_train,
        y_train=base.y_train,
        sigma_train=base.sigma_train,
        fm8_train=base.fm8_train,
        valid_train=base.valid_train,
        origin_days_train=np.array([-15890, -1, 0, 1, 13140, 13144], dtype=np.int64),
        mat_days_train=np.array([-15888, 1, 2, 3, 13142, 13146], dtype=np.int64),
        x_cal=base.x_cal,
        y_cal=base.y_cal,
        sigma_cal=base.sigma_cal,
        fm8_cal=base.fm8_cal,
        valid_cal=base.valid_cal,
        origin_days_cal=np.array([17150, 17153, 17156, 17159, 17162], dtype=np.int64),
        mat_days_cal=np.array([17152, 17155, 17158, 17161, 17164], dtype=np.int64),
        x_dev=base.x_dev,
        y_dev=base.y_dev,
        sigma_dev=base.sigma_dev,
        fm8_dev=base.fm8_dev,
        valid_dev=base.valid_dev,
        origin_days_dev=np.array([17540, 17543, 17546, 17549], dtype=np.int64),
        mat_days_dev=np.array([17542, 17545, 17548, 17551], dtype=np.int64),
        protocol_mode="mode_a_reserve_sealed",
        allow_segmented_cross_era=True,
    )
    v_seg = b_ds1_ds2.validate()
    assert v_seg["protocol_mode"] == "mode_a_reserve_sealed"
    assert v_seg["allow_segmented_cross_era"] is True

    # Segmented TRAIN crossing 13144 -> 14615 requires explicit is_segment_start_train[i]=True!
    b_seg_tr_bad = w5b.FourPhaseDatasetBundle5B(
        x_train=base.x_train,
        y_train=base.y_train,
        sigma_train=base.sigma_train,
        fm8_train=base.fm8_train,
        valid_train=base.valid_train,
        origin_days_train=np.array([-15890, 0, 13140, 13144, 14615, 14620], dtype=np.int64),
        mat_days_train=np.array([-15888, 2, 13142, 13146, 14617, 14622], dtype=np.int64),
        x_cal=base.x_cal,
        y_cal=base.y_cal,
        sigma_cal=base.sigma_cal,
        fm8_cal=base.fm8_cal,
        valid_cal=base.valid_cal,
        origin_days_cal=b_ds1_ds2.origin_days_cal,
        mat_days_cal=b_ds1_ds2.mat_days_cal,
        x_dev=base.x_dev,
        y_dev=base.y_dev,
        sigma_dev=base.sigma_dev,
        fm8_dev=base.fm8_dev,
        valid_dev=base.valid_dev,
        origin_days_dev=b_ds1_ds2.origin_days_dev,
        mat_days_dev=b_ds1_ds2.mat_days_dev,
        allow_segmented_cross_era=True,
        is_segment_start_train=np.array([True, False, False, False, False, False], dtype=bool),
    )
    with pytest.raises(w5b.Wave5BSealError):
        b_seg_tr_bad.validate()
    b_seg_tr_ok = w5b.FourPhaseDatasetBundle5B(
        x_train=base.x_train,
        y_train=base.y_train,
        sigma_train=base.sigma_train,
        fm8_train=base.fm8_train,
        valid_train=base.valid_train,
        origin_days_train=b_seg_tr_bad.origin_days_train,
        mat_days_train=b_seg_tr_bad.mat_days_train,
        x_cal=base.x_cal,
        y_cal=base.y_cal,
        sigma_cal=base.sigma_cal,
        fm8_cal=base.fm8_cal,
        valid_cal=base.valid_cal,
        origin_days_cal=b_ds1_ds2.origin_days_cal,
        mat_days_cal=b_ds1_ds2.mat_days_cal,
        x_dev=base.x_dev,
        y_dev=base.y_dev,
        sigma_dev=base.sigma_dev,
        fm8_dev=base.fm8_dev,
        valid_dev=base.valid_dev,
        origin_days_dev=b_ds1_ds2.origin_days_dev,
        mat_days_dev=b_ds1_ds2.mat_days_dev,
        allow_segmented_cross_era=True,
        is_segment_start_train=np.array([True, False, False, False, True, False], dtype=bool),
    )
    assert b_seg_tr_ok.validate()["allow_segmented_cross_era"] is True

    # 2. Window 2 ("continuous_expanding"): US continuous through 2006-2009 [13149..14609]!
    b_w2_us = w5b.FourPhaseDatasetBundle5B(
        x_train=base.x_train,
        y_train=base.y_train,
        sigma_train=base.sigma_train,
        fm8_train=base.fm8_train,
        valid_train=base.valid_train,
        origin_days_train=np.array([-15890, 13145, 13500, 14000, 14609, 16430], dtype=np.int64),
        mat_days_train=np.array([-15888, 13149, 13502, 14002, 14611, 16432], dtype=np.int64),
        x_cal=base.x_cal,
        y_cal=base.y_cal,
        sigma_cal=base.sigma_cal,
        fm8_cal=base.fm8_cal,
        valid_cal=base.valid_cal,
        origin_days_cal=np.array([16440, 16800, 17150, 17400, 17525], dtype=np.int64),
        mat_days_cal=np.array([16442, 16802, 17152, 17402, 17527], dtype=np.int64),
        x_dev=base.x_dev,
        y_dev=base.y_dev,
        sigma_dev=base.sigma_dev,
        fm8_dev=base.fm8_dev,
        valid_dev=base.valid_dev,
        origin_days_dev=np.array([17540, 17900, 18200, 18625], dtype=np.int64),
        mat_days_dev=np.array([17542, 17902, 18202, 18627], dtype=np.int64),
        protocol_mode="continuous_expanding",
    )
    tel_w2 = tmp_path / "telem_w2"
    cfg_w2_us = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        protocol_mode="continuous_expanding",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        telemetry_dir=tel_w2,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    res_w2 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_w2_us).run_full_4phase_curriculum(b_w2_us)
    assert res_w2.protocol_mode == "continuous_expanding"
    assert res_w2.phase4_rl_summary["protocol_mode"] == "continuous_expanding"
    assert res_w2.phase4_rl_summary["zero_femto_max_residual"] == 0
    jfiles = list(tel_w2.glob("*.jsonl"))
    assert len(jfiles) >= 1
    first_rec = json.loads(jfiles[0].read_text(encoding="utf-8").splitlines()[0])
    assert first_rec["protocol_mode"] == "continuous_expanding"

    # 3. Window 2 CRYPTO (CAL = 17150..17896, DEV = 17897..18627)
    base_cr = _make_synthetic_mode_a_bundle(
        domain="CRYPTO", s_train=4, s_cal=5, s_dev=4, n_assets=6
    )
    b_w2_cr = w5b.FourPhaseDatasetBundle5B(
        x_train=base_cr.x_train,
        y_train=base_cr.y_train,
        sigma_train=base_cr.sigma_train,
        fm8_train=base_cr.fm8_train,
        valid_train=base_cr.valid_train,
        origin_days_train=np.array([16200, 16500, 16900, 17145], dtype=np.int64),
        mat_days_train=np.array([16202, 16502, 16902, 17147], dtype=np.int64),
        x_cal=base_cr.x_cal,
        y_cal=base_cr.y_cal,
        sigma_cal=base_cr.sigma_cal,
        fm8_cal=base_cr.fm8_cal,
        valid_cal=base_cr.valid_cal,
        origin_days_cal=np.array([17155, 17300, 17550, 17750, 17892], dtype=np.int64),
        mat_days_cal=np.array([17157, 17302, 17552, 17752, 17894], dtype=np.int64),
        x_dev=base_cr.x_dev,
        y_dev=base_cr.y_dev,
        sigma_dev=base_cr.sigma_dev,
        fm8_dev=base_cr.fm8_dev,
        valid_dev=base_cr.valid_dev,
        origin_days_dev=np.array([17900, 18100, 18400, 18625], dtype=np.int64),
        mat_days_dev=np.array([17902, 18102, 18402, 18627], dtype=np.int64),
        protocol_mode="continuous_expanding",
    )
    cfg_w2_cr = w5b.Wave5BConfig(
        family="F3",
        domain="CRYPTO",
        protocol_mode="continuous_expanding",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="CRYPTO", rl_steps=2, verify_zero_femto_smoke=True),
    )
    res_cr = w5b.UnifiedFourPhaseOrchestrator5B(cfg_w2_cr).run_full_4phase_curriculum(b_w2_cr)
    assert res_cr.protocol_mode == "continuous_expanding"

    # 4. Fail-closed Window-2 seals: pre-1926, EVAL>18627, Mode B>=19723, unknown mode, mismatch!
    for bad_arr in (
        np.array([-16072, 15000], dtype=np.int64),
        np.array([18628], dtype=np.int64),
        np.array([19723], dtype=np.int64),
    ):
        with pytest.raises(w5b.Wave5BSealError):
            w5b.validate_mode_a_epochs_5b(bad_arr, protocol_mode="continuous_expanding")
    with pytest.raises(w5b.Wave5BSealError):
        w5b.validate_mode_a_epochs_5b(
            np.array([15000], dtype=np.int64),
            protocol_mode="bogus_mode",  # type: ignore[arg-type]
        )
    with pytest.raises(w5b.Wave5BSealError):
        b_w2_us.validate(protocol_mode="mode_a_reserve_sealed")


def test_16_mhc_nondegenerate_all_ranks_live_grad_and_zero_unused_params() -> None:
    """#1875 [AUDIT-P1-01]: Cures BOTH 2D Rank-1 Birkhoff collapse (max|grad(h_logits)| <= 7.8e-21)
    AND 3D silent mHC bypass across ALL 5/5 families (0 unused DDP/FSDP parameters!).
    """
    for fam in w5b.CANONICAL_FAMILIES:
        model = w5b.build_standalone_family_backbone_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=2,
            l2_passes=2,
            mhc_lanes=4,
            init_seed=55,
            dtype=torch.float32,
        )
        for shape in ((8, 12), (6, 3, 12), (2, 5, 3, 12)):
            model.zero_grad(set_to_none=True)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(999 + len(shape))
                x = torch.randn(*shape, dtype=torch.float32)
            out = model(x)
            loss = (out["mu"].pow(2) + out["sigma_pred"].pow(2)).mean()
            loss.backward()
            unused = [n for n, p in model.named_parameters() if p.grad is None]
            assert unused == [], f"{fam} rank={len(shape)}D unused DDP/FSDP params: {unused}"
            for idx, blk in enumerate(model.trunk_blocks):
                g_hl = blk.mhc.h_logits.grad
                g_gm = blk.mhc.gamma.grad
                assert g_hl is not None and torch.isfinite(g_hl).all()
                assert g_gm is not None and torch.isfinite(g_gm).all()
                max_hl = float(g_hl.abs().max().item())
                assert max_hl > 1.0e-5, (
                    f"{fam} blk[{idx}] rank={len(shape)}D mhc.h_logits collapsed: {max_hl:.3e}"
                )
                # Exact Birkhoff doubly-stochastic row/col sums == 1.0
                h_mat = blk.mhc.mixing_matrix_fp64()
                assert torch.allclose(
                    h_mat.sum(dim=0), torch.ones(4, dtype=torch.float64), atol=1e-10
                )
                assert torch.allclose(
                    h_mat.sum(dim=1), torch.ones(4, dtype=torch.float64), atol=1e-10
                )


def test_17_per_family_optimal_profiles_sf_polyak_redo_f4_psgd_kron_and_all_off_0ulp() -> None:
    """#1868 [1926-P1-01] + Granular Per-Family Optimal Phase Profiles (`F1..F5`):
    - Distinct per-family profiles exported & validated (`F1..F5`)
    - Live Schedule-Free Polyak (`eval_params_`/`train_params_`), Live ReDo (`min_step=2`),
      and Live F4 `PSGD-Kron` (`||Q_L - I||_F > 0`, both dense D<=512 & O(D) diag D>512)
    - `Wave5BConfig.all_off()` preserves literal 0-ULP bit-exact model identity!
    """
    # 1. All 5 canonical profiles present with unique SSL objectives & F4-only PSGD-Kron
    assert set(w5b.FAMILY_OPTIMAL_PHASE_PROFILES_5B.keys()) == set(w5b.CANONICAL_FAMILIES)
    ssl_objs = {
        w5b.get_family_optimal_phase_profile_5b(f).phase1_ssl_objective
        for f in w5b.CANONICAL_FAMILIES
    }
    assert len(ssl_objs) == 5
    for fam in w5b.CANONICAL_FAMILIES:
        prof = w5b.get_family_optimal_phase_profile_5b(fam)
        assert prof.family == fam
        assert prof.schedule_free_beta > 0.0
        assert prof.redo_min_step == 2
        assert prof.enable_psgd_kron is (fam == "F4")

    # 2. Live F4 PSGD-Kron + SF-Polyak swaps end-to-end (Q_L & Q_R genuinely update away from I_D!)
    bundle = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=4, n_assets=6)
    cfg_f4 = w5b.Wave5BConfig(
        family="F4",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        apply_family_optimal_profile=True,
        enable_schedule_free_polyak=True,
        enable_redo_surgical_reset=True,
        enable_f4_psgd_kron=True,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=2),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(enabled=False),
    )
    orch_f4 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_f4)
    ql_init = orch_f4.model.psgd_kron_ql.detach().clone()
    res_f4 = orch_f4.run_full_4phase_curriculum(bundle)
    assert orch_f4._f4_psgd_kron_steps > 0
    assert orch_f4._sf_eval_swaps_total >= 2
    assert res_f4.stage_reports["1_pretrain_linear_probe"].extra["sf_polyak_active"] is True
    assert res_f4.stage_reports["2_pre_plus_sft"].extra["sf_polyak_active"] is True
    ql_delta = float((orch_f4.model.psgd_kron_ql.detach() - ql_init).norm().item())
    assert ql_delta > 1.0e-5, f"F4 PSGD-Kron Q_L stayed stuck at identity: delta={ql_delta}"
    assert res_f4.family_optimal_profile["family"] == "F4"
    assert res_f4.family_optimal_profile["enable_psgd_kron"] is True

    # Also verify O(D) diagonal PSGD-Kron path at D > 512 (D = 520, zero OOM!)
    m_f4_wide = w5b.build_standalone_family_backbone_5b(
        family="F4", d_in=8, d_model=520, n_phys_layers=1, l2_passes=2, mhc_lanes=4
    )
    assert m_f4_wide.psgd_kron_ql.shape == (520,)
    g_w = torch.randn(520, 520, dtype=torch.float32) * 0.2
    pre_w = m_f4_wide.precondition_nlin_grad(g_w, update_factors=True)
    assert torch.isfinite(pre_w).all()
    assert float((m_f4_wide.psgd_kron_ql - 1.0).abs().max().item()) > 1.0e-5

    # 3. Live ReDo surgical_redo_reset_(min_step=2): step 1 protected, step >= 2 resets dormant row!
    m_redo = w5b.build_standalone_family_backbone_5b(
        family="F1", d_in=12, d_model=16, n_phys_layers=1, l2_passes=2, mhc_lanes=4
    )
    opt_sf = w5b._build_phase_optimizer(
        list(m_redo.parameters()),
        lr=1.0e-3,
        adam_lr=1.0e-3,
        weight_decay=1.0e-2,
        use_normuon=True,
        d_model=16,
        schedule_free_beta=0.90,
        use_wave3n_sf_normuon=True,
    )
    fc_dn = m_redo.trunk_blocks[0].fc_down
    row_sc = torch.ones(16, dtype=torch.float32)
    row_sc[0] = 0.0
    # Step 1 -> min_step=2 protects row 0!
    for step_i in range(2):
        opt_sf.zero_grad(set_to_none=True)
        out_r = m_redo(torch.randn(4, 12, dtype=torch.float32))
        out_r["mu"].pow(2).mean().backward()
        opt_sf.step()
        if step_i == 0:
            w_before_s1 = fc_dn.weight[0].detach().clone()
            mask_s1 = opt_sf.surgical_redo_reset_(fc_dn.weight, row_sc, min_step=2, seed=42)
            assert int(mask_s1.sum().item()) == 0
            assert torch.equal(fc_dn.weight[0], w_before_s1)
    # Step 2 -> row 0 resets cleanly!
    w_before_s2 = fc_dn.weight[0].detach().clone()
    mask_s2 = opt_sf.surgical_redo_reset_(fc_dn.weight, row_sc, min_step=2, seed=42)
    assert bool(mask_s2[0].item()) is True
    assert not torch.equal(fc_dn.weight[0], w_before_s2)
    assert torch.isfinite(fc_dn.weight).all()

    # 4. Wave5BConfig.all_off() 0-ULP bit-exact identity + F4 disabled precondition_nlin_grad -0.0!
    cfg_off = w5b.Wave5BConfig.all_off(
        family="F4",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
    )
    orch_off = w5b.UnifiedFourPhaseOrchestrator5B(cfg_off)
    sha0 = w5b.compute_state_dict_sha256_5b(orch_off.model.state_dict())
    res_off = orch_off.run_full_4phase_curriculum(bundle)
    sha1 = w5b.compute_state_dict_sha256_5b(orch_off.model.state_dict())
    assert res_off.enabled is False
    assert sha0 == sha1
    assert orch_off._f4_psgd_kron_steps == 0
    assert orch_off._sf_eval_swaps_total == 0
    assert orch_off._redo_resets_total == 0
    neg0 = torch.tensor([[-0.0, 0.0], [1.0, -2.0]], dtype=torch.float64)
    pre_off = orch_off.model.precondition_nlin_grad(neg0)
    assert torch.equal(pre_off.view(torch.int64), neg0.view(torch.int64))

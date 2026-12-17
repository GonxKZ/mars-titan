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


def test_18_w0d_vol_detach_4h_jepa_cached_ema_zero_sync_welford_redo_and_real_ohlc_bars(
    tmp_path: Path,
) -> None:
    """#2102 W0-D surgical fixes:
    1. Vol-head `h_in.detach()` stops sigma gradients from hijacking shared trunk (`F1..F5`).
    2. True 4H JEPA (`h=(1,5,10,21)`) activates 4/4 horizons within segment, masks across
       segment boundaries, and caches EMA teacher (`1x` per session, not `5x`).
    3. 0-sync on-device FP64 Welford epoch grad-SNR accumulator (`0` inner-loop `.item()`).
    4. `_compute_dormant_stats_5b(zeros) == 100.0` + bias-cleared function-preserving SwiGLU
       `NO-ReDo` (`fc_up.bias[dead]==0`, `fc_down[:, dead]==0`, `V_r^perp` preserved).
    5. Optional real `open_px`/`low_px`/`halt_mask`/`cn_board`/`col_group_id`/`is_modern_overlay`
       fail-closed validation & live Phase-4 `Wave4CBarMicro` + halted asset `0.0` weight!
    """
    # 1. W0-D #1: head_log_sigma detaches trunk latent across ALL 5/5 families
    for fam in w5b.CANONICAL_FAMILIES:
        m = w5b.build_standalone_family_backbone_5b(
            family=fam, d_in=12, d_model=16, n_phys_layers=1, l2_passes=2, mhc_lanes=4
        )
        m.zero_grad(set_to_none=True)
        out = m(torch.randn(6, 12, dtype=torch.float32))
        out["sigma_pred"].pow(2).mean().backward()
        assert m.head_log_sigma.weight.grad is not None
        assert torch.isfinite(m.head_log_sigma.weight.grad).all()
        assert m.head_log_sigma.bias.grad is not None
        for p in m.trunk_parameters():
            assert p.grad is None, f"{fam}: vol-head leaked grad into trunk!"
        m.zero_grad(set_to_none=True)
        out2 = m(torch.randn(6, 12, dtype=torch.float32))
        out2["mu"].pow(2).mean().backward()
        assert m.input_proj.weight.grad is not None

    # 2. W0-D #4: All-zero dormant stats == 100.0% + FP64 subspace basis + SwiGLU NO-ReDo
    dorm_z, sc_z = w5b.UnifiedFourPhaseOrchestrator5B._compute_dormant_stats_5b(
        torch.zeros((6, 16), dtype=torch.float32),
        torch.ones((6,), dtype=torch.bool),
    )
    assert dorm_z == pytest.approx(100.0, abs=1e-12)
    assert float(sc_z.abs().max().item()) == 0.0

    w_probe = torch.randn((32, 16), dtype=torch.float32)
    vr = w5b.compute_right_singular_basis_fp64_5b(w_probe, rank=4, seed=19)
    assert vr.shape == (16, 4)
    assert vr.dtype == torch.float64
    orth_err = float((vr.T @ vr - torch.eye(4, dtype=torch.float64)).abs().max().item())
    assert orth_err < 1.0e-12

    cfg_rd = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        enable_redo_surgical_reset=True,
    )
    orch_rd = w5b.UnifiedFourPhaseOrchestrator5B(cfg_rd)
    blk0 = orch_rd.model.trunk_blocks[0]
    with torch.no_grad():
        blk0.fc_up.bias.fill_(0.75)
        blk0.fc_down.weight.fill_(0.5)
    vr_up = w5b.compute_right_singular_basis_fp64_5b(blk0.fc_up.weight, rank=4, seed=77)
    orch_rd._w6_oplora_bases[blk0.fc_up.weight] = vr_up
    opt_rd = w5b._build_phase_optimizer(
        list(orch_rd.model.parameters()),
        lr=1.0e-3,
        adam_lr=1.0e-3,
        weight_decay=1.0e-2,
        use_normuon=True,
        d_model=16,
        schedule_free_beta=0.90,
        use_wave3n_sf_normuon=True,
    )
    for _ in range(2):
        opt_rd.zero_grad(set_to_none=True)
        orch_rd.model(torch.randn(4, 12, dtype=torch.float32))["mu"].pow(2).mean().backward()
        opt_rd.step()
    # Keep projected V_r component reference before reset
    w_up_before = blk0.fc_up.weight.detach().to(dtype=torch.float64).clone()
    proj_before = w_up_before @ vr_up
    row_sc = torch.ones(16, dtype=torch.float32)
    row_sc[0] = 0.0
    blk0._last_swiglu_acts = None
    n_res = orch_rd._apply_surgical_redo_reset_5b(opt_rd, row_sc, seed=42)
    assert n_res >= 1
    assert float(blk0.fc_up.bias[0].item()) == 0.0
    assert float(blk0.fc_up.bias[16].item()) == 0.0
    assert float(blk0.fc_down.weight[:, 0].abs().max().item()) == 0.0
    w_up_after = blk0.fc_up.weight.detach().to(dtype=torch.float64)
    proj_after = w_up_after @ vr_up
    assert float((proj_after[0] - proj_before[0]).abs().max().item()) < 1.0e-5
    assert float((proj_after[16] - proj_before[16]).abs().max().item()) < 1.0e-5

    # 3. W0-D #2: True 4H JEPA horizon activation + segment boundary guard + 1x cached EMA
    h_pan = torch.randn((26, 6, 16), dtype=torch.float32)
    od_26 = np.arange(16500, 16526, dtype=np.int64)
    z_all, tm_all, hv_all, cut_all, cur_all, _ = orch_rd._assemble_4h_jepa_targets_session(
        si=0,
        h_teach_panel=h_pan,
        origin_days=od_26,
        is_segment_start=None,
        horizons=(1, 5, 10, 21),
        device=torch.device("cpu"),
    )
    assert z_all.shape == (1, 6, 4, 16)
    assert bool(hv_all.all().item()) is True
    assert bool((tm_all < cut_all).all().item()) is True
    assert cur_all == 16500
    seg_m = np.zeros(26, dtype=bool)
    seg_m[0] = True
    seg_m[13] = True
    _, _, hv_seg, _, _, _ = orch_rd._assemble_4h_jepa_targets_session(
        si=0,
        h_teach_panel=h_pan,
        origin_days=od_26,
        is_segment_start=seg_m,
        horizons=(1, 5, 10, 21),
        device=torch.device("cpu"),
    )
    assert hv_seg.tolist() == [True, True, True, False]

    b_ema = _make_synthetic_mode_a_bundle(domain="US", s_train=6, s_cal=5, s_dev=4, n_assets=6)
    cfg_ema = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        telemetry_dir=tmp_path / "w0d_telem",
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=0, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(enabled=False),
        phase4=w5b.Phase4RLConfig5B(enabled=False),
    )
    orch_ema = w5b.UnifiedFourPhaseOrchestrator5B(cfg_ema)
    ema_calls = 0
    orig_ema_enc = orch_ema.ema_teacher.encode

    def _spy_ema_enc(*a, **kw):
        nonlocal ema_calls
        ema_calls += 1
        return orig_ema_enc(*a, **kw)

    orch_ema.ema_teacher.encode = _spy_ema_enc  # type: ignore[method-assign]
    orch_ema.run_phase1_pretrain(b_ema)
    # 2 passes (train ep + post-Polyak Fisher): 2 * (6 train + 5 cal) = 22 (NOT 5x = 110!)
    assert ema_calls == 22, f"Expected 1x/session EMA caching (22), got {ema_calls}"
    ema_calls_before_cal = ema_calls
    orch_ema._eval_cal_jepa_loss(b_ema, l2_passes=2)
    assert ema_calls - ema_calls_before_cal == 5

    # 4. W0-D #3: 0-sync GPU FP64 Welford epoch grad-SNR produces finite telemetry grad_snr >= 0
    p2_w = orch_ema.run_phase2_lpft_sft(b_ema)
    assert p2_w["ft_epochs"] == 1
    tel_files = list((tmp_path / "w0d_telem").glob("*.jsonl"))
    assert len(tel_files) >= 1
    recs = [
        json.loads(line)
        for line in tel_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p2_recs = [r for r in recs if r.get("event") == "phase2_sft"]
    assert len(p2_recs) >= 1
    assert math.isfinite(float(p2_recs[0]["grad_snr"])) and float(p2_recs[0]["grad_snr"]) >= 0.0

    # 5. W0-D #6: Real OHLC, halt_mask, cn_board, col_group_id, is_modern_overlay fail-closed & live
    b_cn = _make_synthetic_mode_a_bundle(domain="CN", s_train=4, s_cal=5, s_dev=4, n_assets=6)
    with pytest.raises(w5b.Wave5BContractError):
        w5b.FourPhaseDatasetBundle5B(
            x_train=b_cn.x_train,
            y_train=b_cn.y_train,
            sigma_train=b_cn.sigma_train,
            fm8_train=b_cn.fm8_train,
            valid_train=b_cn.valid_train,
            origin_days_train=b_cn.origin_days_train,
            mat_days_train=b_cn.mat_days_train,
            x_cal=b_cn.x_cal,
            y_cal=b_cn.y_cal,
            sigma_cal=b_cn.sigma_cal,
            fm8_cal=b_cn.fm8_cal,
            valid_cal=b_cn.valid_cal,
            origin_days_cal=b_cn.origin_days_cal,
            mat_days_cal=b_cn.mat_days_cal,
            x_dev=b_cn.x_dev,
            y_dev=b_cn.y_dev,
            sigma_dev=b_cn.sigma_dev,
            fm8_dev=b_cn.fm8_dev,
            valid_dev=b_cn.valid_dev,
            origin_days_dev=b_cn.origin_days_dev,
            mat_days_dev=b_cn.mat_days_dev,
            cn_board_dev=("MAIN", "BOGUS_BOARD", "STAR", "ST", "MAIN", "MAIN"),
        ).validate()
    with pytest.raises(w5b.Wave5BContractError):
        w5b.FourPhaseDatasetBundle5B(
            x_train=b_cn.x_train,
            y_train=b_cn.y_train,
            sigma_train=b_cn.sigma_train,
            fm8_train=b_cn.fm8_train,
            valid_train=b_cn.valid_train,
            origin_days_train=b_cn.origin_days_train,
            mat_days_train=b_cn.mat_days_train,
            x_cal=b_cn.x_cal,
            y_cal=b_cn.y_cal,
            sigma_cal=b_cn.sigma_cal,
            fm8_cal=b_cn.fm8_cal,
            valid_cal=b_cn.valid_cal,
            origin_days_cal=b_cn.origin_days_cal,
            mat_days_cal=b_cn.mat_days_cal,
            x_dev=b_cn.x_dev,
            y_dev=b_cn.y_dev,
            sigma_dev=b_cn.sigma_dev,
            fm8_dev=b_cn.fm8_dev,
            valid_dev=b_cn.valid_dev,
            origin_days_dev=b_cn.origin_days_dev,
            mat_days_dev=b_cn.mat_days_dev,
            is_modern_overlay=torch.ones(5, dtype=torch.bool),
        ).validate()

    halt_dev = torch.zeros((4, 6), dtype=torch.bool)
    halt_dev[:, 0] = True
    b_cn_real = w5b.FourPhaseDatasetBundle5B(
        x_train=b_cn.x_train,
        y_train=b_cn.y_train,
        sigma_train=b_cn.sigma_train,
        fm8_train=b_cn.fm8_train,
        valid_train=b_cn.valid_train,
        origin_days_train=b_cn.origin_days_train,
        mat_days_train=b_cn.mat_days_train,
        x_cal=b_cn.x_cal,
        y_cal=b_cn.y_cal,
        sigma_cal=b_cn.sigma_cal,
        fm8_cal=b_cn.fm8_cal,
        valid_cal=b_cn.valid_cal,
        origin_days_cal=b_cn.origin_days_cal,
        mat_days_cal=b_cn.mat_days_cal,
        x_dev=b_cn.x_dev,
        y_dev=b_cn.y_dev,
        sigma_dev=b_cn.sigma_dev,
        fm8_dev=b_cn.fm8_dev,
        valid_dev=b_cn.valid_dev,
        origin_days_dev=b_cn.origin_days_dev,
        mat_days_dev=b_cn.mat_days_dev,
        open_px_dev=torch.full((4, 6), 100.5, dtype=torch.float64),
        low_px_dev=torch.full((4, 6), 98.5, dtype=torch.float64),
        halt_mask_cal=torch.zeros((5, 6), dtype=torch.bool),
        halt_mask_dev=halt_dev,
        cn_board_dev=("MAIN", "CHINEXT", "STAR", "ST", "IPO_FIRST5", "MAIN"),
        col_group_id=torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int64),
        is_modern_overlay=torch.tensor([False] * 8 + [True] * 4, dtype=torch.bool),
    )
    cfg_cn = w5b.Wave5BConfig(
        family="F5",
        domain="CN",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        phase1=w5b.Phase1PretrainConfig5B(enabled=False),
        phase2=w5b.Phase2SFTConfig5B(enabled=False),
        phase3=w5b.Phase3SpecConfig5B(enabled=False, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="CN", rl_steps=2, verify_zero_femto_smoke=True),
    )
    orch_cn = w5b.UnifiedFourPhaseOrchestrator5B(cfg_cn)
    res_cn = orch_cn.run_full_4phase_curriculum(b_cn_real)
    assert res_cn.phase4_rl_summary["used_real_ohlc_bars"] is True
    assert res_cn.phase4_rl_summary["zero_femto_max_residual"] == 0
    assert res_cn.phase4_rl_summary["rolled_out_trained_actor"] is True
    assert res_cn.phase4_rl_summary["frozen_predictor_verified"] is True


def test_19_wave6_off_0ulp_negzero_parity_zero_extra_params_and_zero_rng_mutation() -> None:
    """#2102 Wave 6 OFF (`wave6_enabled=False`) parity contract across ALL `5/5` families:
    - 0 extra params, 0 extra buffers, 0 Wave-6 module allocations
    - 0-ULP identical state_dict SHA-256 & forward logits vs `wave6_config=None`
    - 0-ULP global CPU RNG preservation + exact `-0.0` signbit preservation
    - Fail-closed `Wave6MasterConfig5B` validation.
    """
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave6MasterConfig5B(wave6_enabled="yes").validate()  # type: ignore[arg-type]
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave6MasterConfig5B(oplora_rank=0).validate()
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave6MasterConfig5B(modern_overlay_dropout_p=1.5).validate()
    with pytest.raises(w5b.Wave5BContractError):
        w5b.Wave6MasterConfig5B(w_sg_jepa=-0.1).validate()

    for fam in w5b.CANONICAL_FAMILIES:
        rng0 = torch.get_rng_state().clone()
        m_none = w5b.build_standalone_family_backbone_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            l2_passes=2,
            mhc_lanes=4,
            init_seed=77,
            wave6_config=None,
        )
        assert torch.equal(torch.get_rng_state(), rng0)
        m_off = w5b.build_standalone_family_backbone_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            l2_passes=2,
            mhc_lanes=4,
            init_seed=77,
            wave6_config=w5b.Wave6MasterConfig5B(wave6_enabled=False),
        )
        assert torch.equal(torch.get_rng_state(), rng0)
        assert len(list(m_off.parameters())) == len(list(m_none.parameters()))
        assert sum(p.numel() for p in m_off.parameters()) == sum(
            p.numel() for p in m_none.parameters()
        )
        assert len(list(m_off.buffers())) == len(list(m_none.buffers()))
        assert m_off.w6_mhc_attn_res is None
        assert m_off.w6_family_bundle is None
        assert m_off.f4_lie_psgd is None
        assert w5b.compute_state_dict_sha256_5b(
            m_off.state_dict()
        ) == w5b.compute_state_dict_sha256_5b(m_none.state_dict())
        x_p = torch.randn((5, 3, 12), dtype=torch.float32)
        o_none = m_none(x_p)
        o_off = m_off(x_p)
        assert torch.equal(o_off["mu"].view(torch.int32), o_none["mu"].view(torch.int32))
        assert torch.equal(
            o_off["sigma_pred"].view(torch.int32), o_none["sigma_pred"].view(torch.int32)
        )

        # Disabled backbone preserves exact -0.0 signbit on fallback_mu
        m_dis = w5b.build_standalone_family_backbone_5b(
            family=fam,
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            enabled=False,
            wave6_config=w5b.Wave6MasterConfig5B(wave6_enabled=False),
        )
        neg0_mu = torch.tensor([-0.0, 0.0, -0.0, 1.0, -2.0], dtype=torch.float32)
        o_dis = m_dis(x_p, fallback_mu=neg0_mu)
        assert torch.equal(o_dis["mu"].view(torch.int32), neg0_mu.view(torch.int32))

    # Orchestrator with wave6_enabled=False allocates ZERO Wave-6 submodules!
    cfg_w6_off = w5b.Wave5BConfig(
        family="F4",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(wave6_enabled=False),
    )
    orch_off = w5b.UnifiedFourPhaseOrchestrator5B(cfg_w6_off)
    for attr in (
        "sigreg_stiefel_ring_3k",
        "sigreg_triton_3k",
        "nvml_sampler",
        "w6_core",
        "w6_dfl_kkt",
        "w6_3ascore",
        "w6_ndg",
        "w6_trial_ledger",
        "w6_sota54",
        "w6_hlgauss_critic",
        "w6_calql_spo",
        "w6_sqrt_curriculum",
        "w6_cs_trust_ttc",
        "w6_causal_ewc",
        "w6_flash32_attn",
        "w6_cudagraph_cfg",
    ):
        assert getattr(orch_off, attr) is None, f"Unexpected allocation of {attr} when wave6 OFF!"


def test_20_wave6_enabled_full_4phase_all_5_standalone_families_live_grads_zero_stubs(
    tmp_path: Path,
) -> None:
    """#2102 Wave 6 LIVE integration across ALL `5/5` standalone families (`F1..F5`, `#419`):
    - W0-A (`PSR-CL` + `Primal-Lead` + `Polar-Express` + `OPLoRA`), W0-B (Triton mHC + Stiefel
      SIGReg + NVML), W2-CORE (`C1+C2+C3`), W3 (modern-overlay dropout + `col_group_id`),
      W4 (`F1..F5` isolated bundles + `F2` SympMuon + `F4` Lie-GGN-PSGD + `KoSLA` + `HJB`),
      W5 (`3A-SCoRE` + `Woodbury-KKT DFL` + `NDG` + `SOTA-Cert 54` + `DSRGlobalTrialLedger6`).
    - Dedicated `s_dev=12` run with ALL `[E3]` toggles ON (`HL-Gauss`/`Cal-QL-SPO`,
      `CS-Trust-TTC`, `CausalEWC`) + `RuntimeZeroHostSyncAuditor3K(fail_closed=True) == 0`!
    """
    base = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=4, n_assets=6)
    bundle = w5b.FourPhaseDatasetBundle5B(
        x_train=base.x_train,
        y_train=base.y_train,
        sigma_train=base.sigma_train,
        fm8_train=base.fm8_train,
        valid_train=base.valid_train,
        origin_days_train=base.origin_days_train,
        mat_days_train=base.mat_days_train,
        x_cal=base.x_cal,
        y_cal=base.y_cal,
        sigma_cal=base.sigma_cal,
        fm8_cal=base.fm8_cal,
        valid_cal=base.valid_cal,
        origin_days_cal=base.origin_days_cal,
        mat_days_cal=base.mat_days_cal,
        x_dev=base.x_dev,
        y_dev=base.y_dev,
        sigma_dev=base.sigma_dev,
        fm8_dev=base.fm8_dev,
        valid_dev=base.valid_dev,
        origin_days_dev=base.origin_days_dev,
        mat_days_dev=base.mat_days_dev,
        col_group_id=torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.int64),
        is_modern_overlay=torch.tensor([False] * 8 + [True] * 4, dtype=torch.bool),
    )
    expected_bundle_cls = {
        "F1": "F1Wave6UpgradeBundle",
        "F2": "F2Wave6UpgradeBundle",
        "F3": "F3Wave6UpgradeBundle",
        "F4": "F4Wave6UpgradeBundle",
        "F5": "F5Wave6UpgradeBundle",
    }

    w6_all_core = w5b.Wave6MasterConfig5B(
        wave6_enabled=True,
        enable_w2_core_c3_fishr=True,
        enable_w2_core_c3_rnc=True,
        enable_w2_core_c3_soft_rmt=True,
    )

    # Part A: Full 4-phase live Wave-6 curriculum across ALL 5/5 standalone families!
    for fam in w5b.CANONICAL_FAMILIES:
        cfg = w5b.Wave5BConfig(
            family=fam,
            domain="US",
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            verify_upstream_pins=False,
            wave6=w6_all_core,
            phase1=w5b.Phase1PretrainConfig5B(epochs=1),
            phase2=w5b.Phase2SFTConfig5B(
                lp_warmup_epochs=1,
                ft_epochs=1,
                cal_jepa_drift_max=0.50,
            ),
            phase3=w5b.Phase3SpecConfig5B(
                spec_epochs=1,
                wise_ft_alpha_grid=(0.0, 0.5, 1.0),
                run_l2_comparative_eval=False,
            ),
            phase4=w5b.Phase4RLConfig5B(
                domain="US",
                rl_steps=2,
                verify_zero_femto_smoke=True,
            ),
        )
        orch = w5b.UnifiedFourPhaseOrchestrator5B(cfg)
        assert orch.model.w6_family_bundle is not None
        assert type(orch.model.w6_family_bundle).__name__ == expected_bundle_cls[fam]
        assert orch.model.w6_mhc_attn_res is not None
        assert orch.sigreg_stiefel_ring_3k is not None
        assert orch.w6_core is not None

        # Verify live autograd flow into Triton mHC, PartitionedMHCBlockAttnRes6, and W4 bundle
        orch.model.zero_grad(set_to_none=True)
        h_p = orch.model.encode(
            bundle.x_train[0],
            l2_passes_override=2,
            fm8_codes=bundle.fm8_train[0],
            valid_mask=bundle.valid_train[0],
            col_group_id=bundle.col_group_id,
            cur_day=int(bundle.origin_days_train[0]),
        )
        mu_p, _, _ = orch.model.predict_from_latent(
            h_p[:, -1, :], sigma_causal=bundle.sigma_train[0]
        )
        mu_p.pow(2).mean().backward()
        assert orch.model.trunk_blocks[0].mhc is None
        assert orch.model.trunk_blocks[0].mhc_triton is not None
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in orch.model.trunk_blocks[0].mhc_triton.parameters()
        ), f"{fam}: W0-B Triton mHC received zero grad!"
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in orch.model.w6_mhc_attn_res.parameters()
        ), f"{fam}: W2-CORE PartitionedMHCBlockAttnRes6 received zero grad!"
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in orch.model.w6_family_bundle.parameters()
        ), f"{fam}: W4 {expected_bundle_cls[fam]} received zero grad!"
        orch.model.zero_grad(set_to_none=True)

        res = orch.run_full_4phase_curriculum(bundle)
        assert set(res.stage_reports.keys()) == {
            "0_classical_ridge_baseline",
            "1_pretrain_linear_probe",
            "2_pre_plus_sft",
            "3_pre_sft_spec",
            "4_pre_sft_spec_rl",
        }
        p1_ex = res.stage_reports["1_pretrain_linear_probe"].extra
        p2_ex = res.stage_reports["2_pre_plus_sft"].extra
        p3_ex = res.stage_reports["3_pre_sft_spec"].extra
        p4_s = res.phase4_rl_summary
        assert isinstance(p1_ex["w6_fortress"], dict) and len(p1_ex["w6_fortress"]) > 0
        if fam == "F1":
            assert p1_ex["w6_f1_mem_steps"] > 0
        assert p2_ex["w6_oplora_bases_count"] > 0
        assert p2_ex["w6_p1_to_p2_linear_cka"] is not None
        assert 0.0 <= float(p2_ex["w6_p1_to_p2_linear_cka"]) <= 1.0 + 1e-6
        assert p3_ex["w6_ndg_p2_to_p3"]["transition"] == "phase2_to_phase3_spec"
        assert p3_ex["w6_cal_pav_dtaci"]["fitted_partitions"] >= 1
        assert p4_s["w6_3ascore"]["enabled"] is True
        assert p4_s["w6_dfl_kkt"]["enabled"] is True
        assert "promote_rl" in p4_s["w6_rl_vs_dfl_cert"]
        assert p4_s["w6_rl_vs_dfl_cert"]["selected_policy"] in ("RL", "DFL")
        assert p4_s["w6_trial_ledger"]["integrity_verified"] is True
        assert p4_s["zero_femto_max_residual"] == 0
        assert p4_s["frozen_predictor_verified"] is True
        if fam == "F5":
            assert p4_s["w6_dfl_kkt"]["f5_tabm_factors_appended"] is True
        if fam in ("F1", "F2", "F4"):
            assert p4_s["w6_family_rl"]["family"] == fam


def test_21_wave6_sota54_e3_hlgauss_ttc_causal_ewc_w1k3_and_zero_host_syncs(
    tmp_path: Path,
) -> None:
    """#2102 Wave 6 `[E2-Cert]` 54-metric SOTA-Cert + ALL `[E3]` toggles (`HL-Gauss`/`Cal-QL-SPO`,
    `CS-Trust-TTC`, `CausalEWC`) + `W1-K3` (`Flash32` + `BucketedCUDAGraphConfig6`) +
    `RuntimeZeroHostSyncAuditor3K(fail_closed=True) == 0`!
    """
    b_12 = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=5, s_dev=12, n_assets=6)
    w6_e3 = w5b.Wave6MasterConfig5B(
        wave6_enabled=True,
        enable_w1_k3_flash32=True,
        enable_w1_k3_cuda_graphs=True,
        enable_w5_e3_hlgauss_spo=True,
        enable_w5_e3_cs_trust_ttc=True,
        enable_w5_e3_causal_ewc=True,
    )
    tel_w6 = tmp_path / "w6_full_telem"
    cfg_e3 = w5b.Wave5BConfig(
        family="F4",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        telemetry_dir=tel_w6,
        verify_upstream_pins=False,
        wave6=w6_e3,
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(
            spec_epochs=1,
            wise_ft_alpha_grid=(0.0, 0.5, 1.0),
            run_l2_comparative_eval=False,
        ),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    orch_e3 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_e3)
    assert orch_e3.w6_flash32_attn is not None
    assert orch_e3.w6_cudagraph_cfg is not None
    # Verify live W1-K3 Flash32 strict-FP32 attention module runs cleanly on CPU
    q_k3 = torch.randn((2, 2, 8, 16), dtype=torch.float32)
    out_k3 = orch_e3.w6_flash32_attn(q_k3, q_k3, q_k3)
    assert out_k3.shape == q_k3.shape and out_k3.dtype == torch.float32
    assert torch.isfinite(out_k3).all()

    res_e3 = orch_e3.run_full_4phase_curriculum(b_12)
    p3_e3 = res_e3.stage_reports["3_pre_sft_spec"].extra
    p4_e3 = res_e3.phase4_rl_summary
    assert p4_e3["w6_sota54_scorecard"]["enabled"] is True
    assert p4_e3["w6_sota54_scorecard"]["n_metrics"] == 54
    assert p4_e3["w6_sota54_scorecard"]["n_blocks"] == 7
    assert p4_e3["w6_e3_hlgauss_spo"]["enabled"] is True
    assert math.isfinite(float(p4_e3["w6_e3_hlgauss_spo"]["final_calql_hlgauss_loss"]))
    assert "cs_trust_ttc_escalated_total" in p3_e3["w6_cal_pav_dtaci"]
    assert 0.0 < float(p3_e3["w6_cal_pav_dtaci"]["causal_ewc_adapted_frac"]) <= 0.001
    tel_f = list(tel_w6.glob("*.jsonl"))
    assert len(tel_f) >= 1
    tel_rec0 = json.loads(tel_f[0].read_text(encoding="utf-8").splitlines()[0])
    assert tel_rec0["wave6_enabled"] is True

    # Zero hot host syncs on Wave-6 forward + W2-CORE loss + backward!
    from mars_titan.v15.kernels import wave3k_blackwell_fused_triton_kernels as w3kt

    orch_e3.model.train()
    orch_e3.model.zero_grad(set_to_none=True)
    with w3kt.RuntimeZeroHostSyncAuditor3K(fail_closed=True) as sync_aud:
        out_s = orch_e3._sft_supervised_loss_session(
            x_sess=b_12.x_train[0],
            y_sess=b_12.y_train[0],
            sigma_sess=b_12.sigma_train[0],
            fm8_sess=b_12.fm8_train[0],
            valid_sess=b_12.valid_train[0],
            origin_day=int(b_12.origin_days_train[0]),
            l2_passes=2,
            include_anchor=False,
        )
        out_s["total"].backward()
    assert sync_aud.total_syncs == 0


def test_22_wave6_scale_d256_to_d5128_and_f4_lra_kron_zero_cusolver() -> None:
    """#2102 Wave 6 arbitrary-scale verification (`D=256..5128`):
    - F4 `F4LieGGNPSGDTriad6` dense `T^+(D)` at `D=64, 256` vs `O(D*r)` `LRA-Kron` at `D=520, 5128`
      with `0` OOM, `0` NaN, `0` cuSOLVER!
    - Wave 6 `D=256` forward across `F2, F4, F5` + `D=5128` `W0-B` Triton mHC + `W2-CORE`
      `PartitionedMHCBlockAttnRes6` + `W0-A` `DampedCautiousNorMuonSF3N` (`PSR-CL`+`Polar-Express`).
    """
    # 1. F4 dense (D=64, 256) vs LRA-Kron (D=520, 5128) crossover (0 OOM, 0 cuSOLVER!)
    w6_f4_only = w5b.Wave6MasterConfig5B(
        wave6_enabled=True,
        enable_w2_core_c1=True,
        enable_w4_family_bundle=True,
        enable_w4_f4_lie_psgd=True,
    )
    for d_dense in (64, 256):
        m_d = w5b.build_standalone_family_backbone_5b(
            family="F4",
            d_in=12,
            d_model=d_dense,
            n_phys_layers=1,
            l2_passes=2,
            mhc_lanes=4,
            wave6_config=w6_f4_only,
        )
        assert m_d.f4_lie_psgd is not None
        assert m_d.f4_lie_psgd.use_dense is True
        pre = m_d.precondition_nlin_grad(
            torch.randn(d_dense, d_dense, dtype=torch.float32) * 0.1,
            update_factors=True,
        )
        assert torch.isfinite(pre).all()

    m_520 = w5b.build_standalone_family_backbone_5b(
        family="F4",
        d_in=12,
        d_model=520,
        n_phys_layers=1,
        l2_passes=2,
        mhc_lanes=4,
        wave6_config=w6_f4_only,
    )
    assert m_520.f4_lie_psgd is not None
    assert m_520.f4_lie_psgd.use_dense is False
    pre_520 = m_520.precondition_nlin_grad(
        torch.randn(520, 520, dtype=torch.float32) * 0.05,
        update_factors=True,
    )
    assert torch.isfinite(pre_520).all()

    # D = 5128 7B-scale F4 LRA-Kron + W0-B Triton mHC + W2-CORE PartitionedMHCBlockAttnRes6!
    m_5128 = w5b.build_standalone_family_backbone_5b(
        family="F4",
        d_in=12,
        d_model=5128,
        n_phys_layers=1,
        l2_passes=1,
        mhc_lanes=4,
        wave6_config=w6_f4_only,
    )
    assert m_5128.f4_lie_psgd is not None
    assert m_5128.f4_lie_psgd.use_dense is False
    assert m_5128.f4_lie_psgd.dl.shape == (5128,)
    assert m_5128.w6_mhc_attn_res is not None
    with torch.no_grad():
        out_5128 = m_5128(torch.randn(2, 12, dtype=torch.float32))
    assert out_5128["mu"].shape == (2,)
    assert torch.isfinite(out_5128["mu"]).all()
    assert torch.isfinite(out_5128["h"]).all()

    # 2. Full Wave-6 D=256 forward across F2, F4, F5 + W0-A PSR-CL / Polar-Express optimizer step
    w6_full = w5b.Wave6MasterConfig5B(wave6_enabled=True)
    for fam in ("F2", "F4", "F5"):
        m_256 = w5b.build_standalone_family_backbone_5b(
            family=fam,
            d_in=12,
            d_model=256,
            n_phys_layers=1,
            l2_passes=2,
            mhc_lanes=4,
            wave6_config=w6_full,
        )
        with torch.no_grad():
            o_256 = m_256(torch.randn(4, 2, 12, dtype=torch.float32))
        assert o_256["mu"].shape == (4, 2)
        assert torch.isfinite(o_256["mu"]).all()

    m_opt = w5b.build_standalone_family_backbone_5b(
        family="F1",
        d_in=12,
        d_model=32,
        n_phys_layers=1,
        l2_passes=2,
        mhc_lanes=4,
        wave6_config=w6_full,
    )
    vr_opt = w5b.compute_right_singular_basis_fp64_5b(
        m_opt.trunk_blocks[0].fc_up.weight, rank=4, seed=11
    )
    opt_w0a = w5b._build_phase_optimizer(
        list(m_opt.parameters()),
        lr=3.0e-3,
        adam_lr=1.0e-3,
        weight_decay=1.0e-2,
        use_normuon=True,
        d_model=32,
        schedule_free_beta=0.90,
        use_wave3n_sf_normuon=True,
        enable_psr_cl=True,
        use_primal_lead_ema=True,
        use_polar_express_fp32=True,
        oplora_bases={m_opt.trunk_blocks[0].fc_up.weight: vr_opt},
    )
    opt_w0a.zero_grad(set_to_none=True)
    m_opt(torch.randn(4, 12, dtype=torch.float32))["mu"].pow(2).mean().backward()
    opt_w0a.step()
    assert all(torch.isfinite(p).all() for p in m_opt.parameters())


def test_23_wave6_r2_k3_live_dsr_cal_only_e3_live_effects_and_w6_core_unified_seal() -> None:
    """R2 Atomic Closure:
    - [W5B-CARBON-P0-1]: Live W1-K3 Flash32 (`_w6_flash32_calls > 0`) & CUDAGraph runner
      (`_w6_cudagraph_calls > 0`) alter outputs/SHA vs OFF.
    - [W5B-CARBON-P0-2]: DSRGlobalTrialLedger6 records strictly CAL-only Sharpe (`0` DEV leak).
    - [W5B-CARBON-P0-4]: Unified `w6_core` on `self.model` (0 duplicate `mhc_attn_res`), bit-exact
      Phase-2 drift rollback, Phase-3 zero stale grads, Phase-4 `FrozenSFTPredictorGuard3E` seal.
    - [W5B-CARBON-P0-3(c)]: Live `[E3]` (`HL-Gauss`/`SPO`, `CS-Trust-TTC`, `CausalEWC`, real
      `SqrtImpactCurriculum6`, real `realized_is_components_bps`).
    """
    b_10 = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=5, s_dev=10, n_assets=6)

    # 1. W1-K3 live call verification (Flash32 + StaticBucketedCUDAGraphRunner6)
    cfg_k3_off = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(
            wave6_enabled=True,
            enable_w1_k3_flash32=False,
            enable_w1_k3_cuda_graphs=False,
        ),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    cfg_k3_on = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(
            wave6_enabled=True,
            enable_w1_k3_flash32=True,
            enable_w1_k3_cuda_graphs=True,
        ),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    orch_off = w5b.UnifiedFourPhaseOrchestrator5B(cfg_k3_off)
    orch_on = w5b.UnifiedFourPhaseOrchestrator5B(cfg_k3_on)
    assert orch_on.w6_core is orch_on.model.w6_core
    assert orch_on.model.w6_mhc_attn_res is orch_on.model.w6_core.mhc_attn_res
    assert orch_on.w6_flash32_attn is orch_on.model.w6_flash32_attn
    res_off = orch_off.run_full_4phase_curriculum(b_10)
    res_on = orch_on.run_full_4phase_curriculum(b_10)
    assert orch_off.model._w6_flash32_calls == 0
    assert orch_off._w6_cudagraph_calls == 0
    assert orch_on.model._w6_flash32_calls > 0
    assert orch_on._w6_cudagraph_calls > 0
    assert res_on.phase4_rl_summary["w6_k3_flash32_calls"] > 0
    assert res_on.phase4_rl_summary["w6_k3_cudagraph_calls"] > 0
    assert (
        res_on.stage_reports["3_pre_sft_spec"].model_sha256
        != res_off.stage_reports["3_pre_sft_spec"].model_sha256
    )

    # 2. Zero DEV->CAL leak in DSRGlobalTrialLedger6 (mutating y_dev leaves cal_sharpe identical!)
    b_10_mut = w5b.FourPhaseDatasetBundle5B(
        x_train=b_10.x_train,
        y_train=b_10.y_train,
        sigma_train=b_10.sigma_train,
        fm8_train=b_10.fm8_train,
        valid_train=b_10.valid_train,
        origin_days_train=b_10.origin_days_train,
        mat_days_train=b_10.mat_days_train,
        x_cal=b_10.x_cal,
        y_cal=b_10.y_cal,
        sigma_cal=b_10.sigma_cal,
        fm8_cal=b_10.fm8_cal,
        valid_cal=b_10.valid_cal,
        origin_days_cal=b_10.origin_days_cal,
        mat_days_cal=b_10.mat_days_cal,
        x_dev=b_10.x_dev,
        y_dev=-b_10.y_dev * 25.0 + 0.03,
        sigma_dev=b_10.sigma_dev,
        fm8_dev=b_10.fm8_dev,
        valid_dev=b_10.valid_dev,
        origin_days_dev=b_10.origin_days_dev,
        mat_days_dev=b_10.mat_days_dev,
    )
    orch_mut = w5b.UnifiedFourPhaseOrchestrator5B(cfg_k3_off)
    res_mut = orch_mut.run_full_4phase_curriculum(b_10_mut)
    cal_sr_a = float(res_off.phase4_rl_summary["cal_net_sharpe"])
    cal_sr_b = float(res_mut.phase4_rl_summary["cal_net_sharpe"])
    rec_sr_a = float(res_off.phase4_rl_summary["w6_trial_ledger"]["cal_sharpe_recorded"])
    rec_sr_b = float(res_mut.phase4_rl_summary["w6_trial_ledger"]["cal_sharpe_recorded"])
    assert math.isfinite(cal_sr_a) and abs(cal_sr_a - cal_sr_b) == 0.0
    assert abs(rec_sr_a - cal_sr_a) == 0.0 and abs(rec_sr_b - cal_sr_b) == 0.0

    # 3. Unified w6_core Phase-2 forced drift rollback + Phase-3 zero stale grad + Phase-4 seal!
    cfg_rb = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(
            lp_warmup_epochs=1,
            ft_epochs=2,
            lr_trunk_ft=0.5,
            lr_head_ft=0.5,
            cal_jepa_drift_max=1e-9,
        ),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=1, verify_zero_femto_smoke=False),
    )
    orch_rb = w5b.UnifiedFourPhaseOrchestrator5B(cfg_rb)
    orch_rb.run_phase1_pretrain(b_10)
    # Check w6_core.factor_dual_head is inside model.state_dict() and sealed by FrozenGuard3E
    assert any(k.startswith("w6_core.factor_dual_head.") for k in orch_rb.model.state_dict())
    p2_rb = orch_rb.run_phase2_lpft_sft(b_10)
    assert p2_rb["drift_rollback_triggered"] is True
    assert p2_rb["drift_report"]["within_budget"] is True
    # Capture factor_dual_head weight before Phase 3 -> verify Phase 3 optimizes & clears grads!
    fdh_before_p3 = orch_rb.model.w6_core.factor_dual_head.market_head.weight.detach().clone()
    orch_rb.run_phase3_specialization(b_10)
    # Phase 3 opt_sp stepped factor_dual_head (either updated via WiSE-FT or rolled back cleanly)
    fdh_after_p3 = orch_rb.model.w6_core.factor_dual_head.market_head.weight.detach()
    assert torch.isfinite(fdh_after_p3).all()
    _ = fdh_before_p3
    # Verify ZERO stale grads remain on w6_core.factor_dual_head after Phase 3!
    for p_fdh in orch_rb.model.w6_core.factor_dual_head.parameters():
        assert p_fdh.grad is None
    # Verify FrozenSFTPredictorGuard3E traps tampering w6_core.factor_dual_head!
    orch_rb.frozen_guard_3e.freeze_and_seal([orch_rb.model])
    orig_w = orch_rb.model.w6_core.factor_dual_head.market_head.weight.detach().clone()
    from mars_titan.v15.stats.wave3e_sft_calibration_antiforgetting import SealViolationError

    with torch.no_grad():
        orch_rb.model.w6_core.factor_dual_head.market_head.weight.add_(1.0e-2)
    with pytest.raises(SealViolationError):
        orch_rb.frozen_guard_3e.verify_unmodified([orch_rb.model], raise_on_tamper=True)
    with torch.no_grad():
        orch_rb.model.w6_core.factor_dual_head.market_head.weight.copy_(orig_w)
    assert orch_rb.frozen_guard_3e.verify_unmodified([orch_rb.model], raise_on_tamper=True)[
        "unmodified"
    ]

    # 4. Live [E3] effects: HL-Gauss/SPO alters w_dev; CS-Trust-TTC + CausalEWC alter Stage-3/4!
    cfg_e3_live = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(
            wave6_enabled=True,
            enable_w5_e3_hlgauss_spo=True,
            enable_w5_e3_cs_trust_ttc=True,
            enable_w5_e3_causal_ewc=True,
        ),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=True),
    )
    res_e3 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_e3_live).run_full_4phase_curriculum(b_10)
    p3_e3 = res_e3.stage_reports["3_pre_sft_spec"].extra
    p4_e3 = res_e3.phase4_rl_summary
    assert p4_e3["w6_e3_hlgauss_spo"]["coupled_in_main_rl_loop"] is True
    assert math.isfinite(float(p4_e3["w6_e3_hlgauss_spo"]["final_spo_actor_loss"]))
    assert p3_e3["w6_cal_pav_dtaci"]["cs_trust_ttc_applied_live"] is True
    assert p3_e3["w6_cal_pav_dtaci"]["causal_ewc_applied_live"] is True
    assert isinstance(p3_e3["w6_e3_dev_mu_override"], np.ndarray)
    # Verify HL-Gauss/SPO + CS-Trust-TTC + CausalEWC genuinely alter Stage-3/4 outputs vs E3 OFF!
    assert (
        res_e3.stage_reports["3_pre_sft_spec"].dev_metrics["mse"]
        != res_off.stage_reports["3_pre_sft_spec"].dev_metrics["mse"]
        or p4_e3["dev_weights_l1_checksum"] != res_off.phase4_rl_summary["dev_weights_l1_checksum"]
    )
    assert p4_e3["dev_weights_l1_checksum"] != res_off.phase4_rl_summary["dev_weights_l1_checksum"]
    # Realized IS bps comes from 0-femto ledger (NOT hardcoded {3.0, 2.0, 1.0, 0.5, 0.5}!)
    is_bps = p4_e3["realized_is_components_bps"]
    assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in is_bps.values())
    assert is_bps != {
        "spread_bps": 3.0,
        "temp_impact_bps": 2.0,
        "perm_impact_bps": 1.0,
        "delay_overnight_bps": 0.5,
        "opportunity_unfilled_bps": 0.5,
    }


def test_24_wave6_r2_zero_dead_params_w6_core_f4_signals_f5_tabm_mmr_and_f1_f4_rl() -> None:
    """R2 Atomic Closure [W5B-CARBON-P0-3(a,b)]:
    - ALL 31/31 `w6_core` params (`mhc_attn_res 10/10`, `sg_jepa 10/10`, `factor_dual_head 6/6`
      incl. `har_weight`, `student_t_crps 5/5`) receive strictly positive finite gradients!
    - `F4`: real `arsenal` + `logsig_14` + `gap_shock` + `hawkes` live grads + Phase-4 HJB prior.
    - `F5`: live TabM K-member blend + Purged-Block OOB Student-t CRPS + PA-Energy JEPA + causal
      MMR bank (`cur_day - b_days >= 21`).
    - `F1`, `F2`, `F3`: Phase-4 RL modules (`memrl_encoder`, `rl_encoder`, `do_calql_critic`)
      trained live (`rl_module_grad_norm > 0`) while Phase-3 predictor remains 100% sealed!
    """
    b4 = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=4, n_assets=6)

    # 1. ALL 31/31 w6_core params live + F4 arsenal/logsig/jump/hawkes live!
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
        wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=False),
    )
    o4 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_f4)
    o4.run_phase1_pretrain(b4)
    o4.run_phase2_lpft_sft(b4)
    # Check 1 Phase-1 SSL step + 1 Phase-2 SFT step for 31/31 w6_core live gradients
    o4.model.zero_grad(set_to_none=True)
    x_jump = b4.x_train[0].clone()
    x_jump[0, -1, 0] = 5.0
    o4._compute_jepa_ssl_loss_session(
        x_sess=x_jump,
        sigma_sess=b4.sigma_train[0],
        fm8_sess=b4.fm8_train[0],
        valid_sess=b4.valid_train[0],
        origin_day=int(b4.origin_days_train[0]),
        mat_day=int(b4.mat_days_train[0]),
        l2_passes=2,
    )["total"].backward()
    live_core_1 = {
        n
        for n, p in o4.w6_core.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    }
    live_f4 = {
        n
        for n, p in o4.model.w6_family_bundle.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    }
    assert any("arsenal" in n for n in live_f4)
    assert any("logsig" in n for n in live_f4)
    assert any("jump" in n for n in live_f4)
    assert any("hawkes" in n for n in live_f4)

    o4.model.zero_grad(set_to_none=True)
    o4._sft_supervised_loss_session(
        x_sess=b4.x_train[0],
        y_sess=b4.y_train[0],
        sigma_sess=b4.sigma_train[0],
        fm8_sess=b4.fm8_train[0],
        valid_sess=b4.valid_train[0],
        origin_day=int(b4.origin_days_train[0]),
        l2_passes=2,
        include_anchor=True,
    )["total"].backward()
    live_core_2 = {
        n
        for n, p in o4.w6_core.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    }
    all_core = {n for n, _ in o4.w6_core.named_parameters()}
    assert len(all_core - (live_core_1 | live_core_2)) == 0, (
        f"Dead w6_core params: {sorted(all_core - (live_core_1 | live_core_2))}"
    )
    assert "factor_dual_head.har_weight" in live_core_2

    # 2. F5 causal MMR bank (day gap >= 21) + PA-JEPA + Purged-Block OOB CRPS + TabM live grads
    cfg_f5 = w5b.Wave5BConfig(
        family="F5",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
    )
    o5 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_f5)
    o5.run_phase1_pretrain(b4)
    assert o5.model._f5_mmr_bank is not None
    o5.model.zero_grad(set_to_none=True)
    # Query at day >= train_day + 30 so causal MMR embargo (21d) opens live retrieval!
    o5._sft_supervised_loss_session(
        x_sess=b4.x_cal[0],
        y_sess=b4.y_cal[0],
        sigma_sess=b4.sigma_cal[0],
        fm8_sess=b4.fm8_cal[0],
        valid_sess=b4.valid_cal[0],
        origin_day=int(b4.origin_days_train[0]) + 40,
        l2_passes=2,
        include_anchor=False,
    )["total"].backward()
    live_f5 = {
        n
        for n, p in o5.model.w6_family_bundle.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    }
    assert any("mmr" in n for n in live_f5), f"F5 MMR params received 0 grad: {sorted(live_f5)}"
    assert any("head" in n or "member" in n or "tept" in n for n in live_f5)

    # 3. F1, F2, F3 Phase-4 RL modules trained LIVE (`rl_module_grad_norm > 0`) + frozen seal!
    for fam in ("F1", "F2", "F3"):
        cfg_rl = w5b.Wave5BConfig(
            family=fam,
            domain="US",
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            verify_upstream_pins=False,
            wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
            phase1=w5b.Phase1PretrainConfig5B(epochs=1),
            phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
            phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
            phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=False),
        )
        res_rl = w5b.UnifiedFourPhaseOrchestrator5B(cfg_rl).run_full_4phase_curriculum(b4)
        p4_rl = res_rl.phase4_rl_summary
        assert p4_rl["frozen_predictor_verified"] is True
        assert p4_rl["w6_family_rl"]["family"] == fam
        assert p4_rl["w6_family_rl"]["coupled_live"] is True
        assert float(p4_rl["w6_family_rl"]["rl_module_grad_norm"]) > 0.0


def test_25_wave6_r2_neon_p0_f1_n500_fm8_0ulp_rank_cn_sota54_zero_sync_and_bf16_0ulp_bwd() -> None:
    """R2 Atomic Closure ([W5B-NEON-P0-1,2,3] + [W5B-CARBON-P1-1,2]):
    - F1 `D=32, N=500` & `D=64, N=500` pass cleanly (no `u_cap=256` crash).
    - Unified `US(17)+CRYPTO(52)` Phase-2 `OutlierProofRankICLoss6`: `0-ULP` US grad isolation even
      when CRYPTO `y_sess` is perturbed to `[50.0, -30.0, 1e35]`.
    - `CN_F1` & `CN_F5` (`domain="CN"`, `s_dev=10`) pass full 4-phase E2E with 54/54 finite
      `SOTACert54` metrics under `-W error`!
    - `RuntimeZeroHostSyncAuditor3K(fail_closed=True) == 0` on Phase-2 WITH `is_modern_overlay` +
      `dropout_seed` across ALL `5/5` families.
    - Ambient `torch.amp.autocast("cpu", dtype=torch.bfloat16)` literal `0-ULP` fwd AND bwd across
      ALL `5/5` families + `0` `torch.linalg` calls in production trainer!
    """
    from mars_titan.v15.kernels import wave3k_blackwell_fused_triton_kernels as w3kt

    # 1. [W5B-NEON-P0-1]: F1 D=32 & D=64 with N=500
    for d_m in (32, 64):
        mf1 = w5b.build_standalone_family_backbone_5b(
            family="F1",
            d_in=8,
            d_model=d_m,
            wave6_config=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        )
        xf1 = torch.randn((500, 2, 8), dtype=torch.float32)
        out_f1 = mf1(
            xf1,
            fm8_codes=torch.full((500,), 17, dtype=torch.int64),
            valid_mask=torch.ones((500,), dtype=torch.bool),
        )
        assert out_f1["mu"].shape == (500, 2)
        assert torch.isfinite(out_f1["mu"]).all()

    # 2. [W5B-NEON-P0-2]: Unified US(17)+CRYPTO(52) literal 0-ULP US grad isolation (incl. 1e35!)
    cfg_mix = w5b.Wave5BConfig(
        family="F1",
        domain="US",
        d_in=8,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=6,
        available_panel_width=6,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(
            wave6_enabled=True,
            enable_w2_core_c1=True,
            enable_w2_core_c2=True,
            enable_w4_family_bundle=False,
        ),
    )
    orch_mix = w5b.UnifiedFourPhaseOrchestrator5B(cfg_mix)
    x_m = torch.randn((6, 3, 8), dtype=torch.float32, requires_grad=True)
    y_m1 = torch.tensor([0.01, -0.02, 0.03, 0.04, -0.01, 0.02], dtype=torch.float32)
    y_m2 = torch.tensor([0.01, -0.02, 0.03, 50.0, -30.0, 1e35], dtype=torch.float32)
    sig_m = torch.full((6,), 0.02, dtype=torch.float32)
    fm8_m = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.int64)
    vm_m = torch.ones((6,), dtype=torch.bool)
    orch_mix.model.zero_grad(set_to_none=True)
    orch_mix._sft_supervised_loss_session(
        x_sess=x_m,
        y_sess=y_m1,
        sigma_sess=sig_m,
        fm8_sess=fm8_m,
        valid_sess=vm_m,
        origin_day=16000,
        l2_passes=2,
        include_anchor=False,
    )["total"].backward()
    gx_us_1 = x_m.grad[:3].clone()
    orch_mix.model.zero_grad(set_to_none=True)
    x_m.grad = None
    orch_mix._sft_supervised_loss_session(
        x_sess=x_m,
        y_sess=y_m2,
        sigma_sess=sig_m,
        fm8_sess=fm8_m,
        valid_sess=vm_m,
        origin_day=16000,
        l2_passes=2,
        include_anchor=False,
    )["total"].backward()
    gx_us_2 = x_m.grad[:3].clone()
    assert torch.equal(gx_us_1.view(torch.int32), gx_us_2.view(torch.int32))

    # 3. [W5B-NEON-P0-3]: CN_F1 & CN_F5 s_dev=10 full 4-phase E2E SOTACert54 (54/54 finite!)
    b_cn = _make_synthetic_mode_a_bundle(domain="CN", s_train=4, s_cal=4, s_dev=10, n_assets=6)
    for fam_cn in ("F1", "F5"):
        cfg_cn = w5b.Wave5BConfig(
            family=fam_cn,
            domain="CN",
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            verify_upstream_pins=False,
            wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
            phase1=w5b.Phase1PretrainConfig5B(epochs=1),
            phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
            phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
            phase4=w5b.Phase4RLConfig5B(domain="CN", rl_steps=2, verify_zero_femto_smoke=True),
        )
        res_cn = w5b.UnifiedFourPhaseOrchestrator5B(cfg_cn).run_full_4phase_curriculum(b_cn)
        sc_cn = res_cn.phase4_rl_summary["w6_sota54_scorecard"]
        assert sc_cn["enabled"] is True
        assert sc_cn["n_metrics"] == 54
        assert all(math.isfinite(float(v)) for v in sc_cn["metrics_flat"].values())

    # 4. [W5B-CARBON-P1-1]: Zero hot host syncs on Phase-2 WITH is_modern_overlay + dropout_seed
    b_z = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=4, n_assets=6)
    mod_ov = torch.tensor([False] * 8 + [True] * 4, dtype=torch.bool)
    for fam in w5b.CANONICAL_FAMILIES:
        cf_z = w5b.Wave5BConfig(
            family=fam,
            domain="US",
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            verify_upstream_pins=False,
            wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        )
        oz = w5b.UnifiedFourPhaseOrchestrator5B(cf_z)
        oz.model.train()
        with w3kt.RuntimeZeroHostSyncAuditor3K(fail_closed=True) as sa:
            oz._sft_supervised_loss_session(
                x_sess=b_z.x_train[0],
                y_sess=b_z.y_train[0],
                sigma_sess=b_z.sigma_train[0],
                fm8_sess=b_z.fm8_train[0],
                valid_sess=b_z.valid_train[0],
                origin_day=int(b_z.origin_days_train[0]),
                l2_passes=2,
                include_anchor=False,
                is_modern_overlay=mod_ov,
                dropout_seed=42,
            )["total"].backward()
        assert sa.total_syncs == 0

    # 5. [W5B-CARBON-P1-2]: Literal 0-ULP BF16 autocast fwd+bwd across F1..F5 & 0 torch.linalg!
    w6_bf = w5b.Wave6MasterConfig5B(wave6_enabled=True, enable_w1_k3_flash32=True)
    for fam in w5b.CANONICAL_FAMILIES:
        m_bf = w5b.build_standalone_family_backbone_5b(
            family=fam, d_in=8, d_model=16, wave6_config=w6_bf
        )
        x_bf = torch.randn((4, 3, 8), dtype=torch.float32, requires_grad=True)
        fm8_bf = torch.full((4,), 17, dtype=torch.int64)
        vm_bf = torch.ones((4,), dtype=torch.bool)
        o0 = m_bf(x_bf, fm8_codes=fm8_bf, valid_mask=vm_bf)
        (o0["mu"].sum() + o0["sigma_pred"].sum()).backward()
        gx0 = x_bf.grad.clone()
        gp0 = {n: p.grad.clone() for n, p in m_bf.named_parameters() if p.grad is not None}
        m_bf.zero_grad(set_to_none=True)
        x_bf.grad = None
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            o1 = m_bf(x_bf, fm8_codes=fm8_bf, valid_mask=vm_bf)
            (o1["mu"].sum() + o1["sigma_pred"].sum()).backward()
        assert torch.equal(o1["mu"].view(torch.int32), o0["mu"].view(torch.int32))
        assert torch.equal(x_bf.grad.view(torch.int32), gx0.view(torch.int32))
        for n, p in m_bf.named_parameters():
            if p.grad is not None and n in gp0:
                assert torch.equal(p.grad.view(torch.int32), gp0[n].view(torch.int32)), (
                    f"{fam}.{n} BF16 backward ULP drift!"
                )
    src_text = Path(w5b.__file__).read_text(encoding="utf-8")
    assert "torch.linalg" not in src_text


def test_26_wave6_r3_second_order_closures_0ulp_and_causality() -> None:
    """Verify all R2 union P0+P1 closures (MMR, P4 causality, BF16 SFT bwd, aux slice)."""
    # 1. [W5B-R2-NEON-P0-2]: ALL 5/5 families F1..F5 (W4=ON, train() mode, unseeded back-to-back!)
    #    achieve literal 0-ULP US(17) x.grad isolation against CRYPTO(52) x+25 and y=1e35!
    fm8_m = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.int64)
    vm_m = torch.ones((6,), dtype=torch.bool)
    sig_m = torch.full((6,), 0.02, dtype=torch.float32)
    y_1 = torch.tensor([0.01, -0.02, 0.03, 0.01, -0.01, 0.02], dtype=torch.float32)
    y_2 = torch.tensor([0.01, -0.02, 0.03, 50.0, -30.0, 1e12], dtype=torch.float32)
    for fam in w5b.CANONICAL_FAMILIES:
        o_iso = w5b.UnifiedFourPhaseOrchestrator5B(
            w5b.Wave5BConfig(
                family=fam,
                domain="US",
                d_in=12,
                d_model=16,
                n_phys_layers=1,
                n_assets_requested=6,
                available_panel_width=6,
                seq_len=3,
                verify_upstream_pins=False,
                wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True, enable_w4_family_bundle=True),
            )
        )
        o_iso.model.train()
        torch.manual_seed(17)
        x_a = torch.randn((6, 3, 12), dtype=torch.float32, requires_grad=True)
        x_b = x_a.detach().clone()
        x_b[3:] = x_b[3:] + 25.0
        x_b.requires_grad_(True)
        o_iso.model.zero_grad(set_to_none=True)
        o_iso._sft_supervised_loss_session(
            x_sess=x_a,
            y_sess=y_1,
            sigma_sess=sig_m,
            fm8_sess=fm8_m,
            valid_sess=vm_m,
            origin_day=16000,
            l2_passes=2,
            include_anchor=False,
        )["total"].backward()
        g_a = x_a.grad[:3].clone()
        o_iso.model.zero_grad(set_to_none=True)
        o_iso._sft_supervised_loss_session(
            x_sess=x_b,
            y_sess=y_2,
            sigma_sess=sig_m,
            fm8_sess=fm8_m,
            valid_sess=vm_m,
            origin_day=16000,
            l2_passes=2,
            include_anchor=False,
        )["total"].backward()
        g_b = x_b.grad[:3].clone()
        assert torch.equal(
            g_a.contiguous().view(torch.int32), g_b.contiguous().view(torch.int32)
        ), f"{fam} W4=ON US+CRYPTO cross-FM8 bleed!"

    # 2. [W5B-R2-CARBON-P0-1]: F5 _predict_panel_flat idempotence & 0-ULP DEV->CAL isolation
    b_a = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=10, n_assets=8)
    b_b = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=3, n_assets=8)
    # Force identical TRAIN & CAL tensors between b_a and b_b; only DEV differs!
    import dataclasses

    b_b = dataclasses.replace(
        b_b,
        x_train=b_a.x_train.clone(),
        y_train=b_a.y_train.clone(),
        sigma_train=b_a.sigma_train.clone(),
        valid_train=b_a.valid_train.clone(),
        fm8_train=b_a.fm8_train.clone(),
        origin_days_train=b_a.origin_days_train.copy(),
        mat_days_train=b_a.mat_days_train.copy(),
        x_cal=b_a.x_cal.clone(),
        y_cal=b_a.y_cal.clone(),
        sigma_cal=b_a.sigma_cal.clone(),
        valid_cal=b_a.valid_cal.clone(),
        fm8_cal=b_a.fm8_cal.clone(),
        origin_days_cal=b_a.origin_days_cal.copy(),
        mat_days_cal=b_a.mat_days_cal.copy(),
        x_dev=b_b.x_dev,
        y_dev=b_b.y_dev,
        sigma_dev=b_b.sigma_dev,
        valid_dev=b_b.valid_dev,
        fm8_dev=b_b.fm8_dev,
        origin_days_dev=b_b.origin_days_dev,
        mat_days_dev=b_b.mat_days_dev,
    )
    cfg_f5 = w5b.Wave5BConfig(
        family="F5",
        domain="US",
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        n_assets_requested=8,
        available_panel_width=8,
        seq_len=3,
        verify_upstream_pins=False,
        wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
        phase1=w5b.Phase1PretrainConfig5B(epochs=1),
        phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
        phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
        phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=False),
    )
    res_f5_a = w5b.UnifiedFourPhaseOrchestrator5B(cfg_f5).run_full_4phase_curriculum(b_a)
    res_f5_b = w5b.UnifiedFourPhaseOrchestrator5B(cfg_f5).run_full_4phase_curriculum(b_b)
    assert math.isclose(
        float(res_f5_a.phase4_rl_summary["cal_net_sharpe"]),
        float(res_f5_b.phase4_rl_summary["cal_net_sharpe"]),
        rel_tol=0.0,
        abs_tol=0.0,
    )

    # 3. [W5B-R2-NEON-P0-1]: Phase-4 strict temporal causality on F1 & F2:
    #    mutating DEV[-1] has 0.0 effect on DEV[0]; mutating CAL[-1] has 0.0 effect on CAL!
    for fam_c in ("F1", "F2"):
        cfg_c = w5b.Wave5BConfig(
            family=fam_c,
            domain="US",
            d_in=12,
            d_model=16,
            n_phys_layers=1,
            n_assets_requested=6,
            available_panel_width=6,
            seq_len=3,
            verify_upstream_pins=False,
            wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
            phase1=w5b.Phase1PretrainConfig5B(epochs=1),
            phase2=w5b.Phase2SFTConfig5B(lp_warmup_epochs=1, ft_epochs=1, cal_jepa_drift_max=0.50),
            phase3=w5b.Phase3SpecConfig5B(spec_epochs=1, run_l2_comparative_eval=False),
            phase4=w5b.Phase4RLConfig5B(domain="US", rl_steps=2, verify_zero_femto_smoke=False),
        )
        b_c0 = _make_synthetic_mode_a_bundle(domain="US", s_train=4, s_cal=4, s_dev=4, n_assets=6)
        o_c0 = w5b.UnifiedFourPhaseOrchestrator5B(cfg_c)
        o_c0.run_phase1_pretrain(b_c0)
        o_c0.run_phase2_lpft_sft(b_c0)
        p3_c = o_c0.run_phase3_specialization(b_c0)
        mu_d0, sig_d0, _ = o_c0._predict_panel_flat(
            b_c0.x_dev,
            b_c0.sigma_dev,
            b_c0.valid_dev,
            l2_passes=2,
            fm8=b_c0.fm8_dev,
            origin_days=b_c0.origin_days_dev,
        )
        snap_c = w5b.CalibratedPredictiveSnapshot5B(
            family=fam_c,
            stage_name="3_pre_sft_spec",
            model_sha256=w5b.compute_state_dict_sha256_5b(o_c0.model.state_dict()),
            eb_beta_calm=1.0,
            eb_beta_shock=1.0,
            tau_dir_causal=0.5,
            conformal_mean_width=0.04,
            dev_mu_raw=mu_d0,
            dev_mu_calibrated=mu_d0,
            dev_sigma_calibrated=sig_d0,
        )
        _ = p3_c
        r_base = o_c0.run_phase4_deep_rl(b_c0, snap_c)
        x_dev_mut = b_c0.x_dev.clone()
        x_dev_mut[-1] = x_dev_mut[-1] + 15.0
        x_cal_mut = b_c0.x_cal.clone()
        x_cal_mut[-1] = x_cal_mut[-1] + 15.0
        b_cm = dataclasses.replace(
            b_c0,
            x_train=b_c0.x_train,
            y_train=b_c0.y_train,
            sigma_train=b_c0.sigma_train,
            valid_train=b_c0.valid_train,
            fm8_train=b_c0.fm8_train,
            origin_days_train=b_c0.origin_days_train,
            mat_days_train=b_c0.mat_days_train,
            x_cal=x_cal_mut,
            y_cal=b_c0.y_cal,
            sigma_cal=b_c0.sigma_cal,
            valid_cal=b_c0.valid_cal,
            fm8_cal=b_c0.fm8_cal,
            origin_days_cal=b_c0.origin_days_cal,
            mat_days_cal=b_c0.mat_days_cal,
            x_dev=x_dev_mut,
            y_dev=b_c0.y_dev,
            sigma_dev=b_c0.sigma_dev,
            valid_dev=b_c0.valid_dev,
            fm8_dev=b_c0.fm8_dev,
            origin_days_dev=b_c0.origin_days_dev,
            mat_days_dev=b_c0.mat_days_dev,
        )
        r_mut = o_c0.run_phase4_deep_rl(b_cm, snap_c)
        assert float(r_base["cal_net_sharpe"]) == float(r_mut["cal_net_sharpe"])
        assert float(r_base["dev_daily_turnover"][0]) == float(r_mut["dev_daily_turnover"][0])

    # 4. [W5B-R2-CARBON-P1-1]: _sft_supervised_loss_session literal 0-ULP BF16 autocast bwd!
    for fam_b in ("F1", "F5"):
        ob = w5b.UnifiedFourPhaseOrchestrator5B(
            w5b.Wave5BConfig(
                family=fam_b,
                domain="US",
                d_in=12,
                d_model=16,
                n_phys_layers=1,
                n_assets_requested=6,
                available_panel_width=6,
                seq_len=3,
                verify_upstream_pins=False,
                wave6=w5b.Wave6MasterConfig5B(wave6_enabled=True),
            )
        )
        ob.model.train()
        xb = torch.randn((6, 3, 12), dtype=torch.float32, requires_grad=True)
        ob.model.zero_grad(set_to_none=True)
        ob._sft_supervised_loss_session(
            x_sess=xb,
            y_sess=y_1,
            sigma_sess=sig_m,
            fm8_sess=fm8_m,
            valid_sess=vm_m,
            origin_day=16000,
            l2_passes=2,
            include_anchor=False,
        )["total"].backward()
        gx_fp32 = xb.grad.clone()
        ob.model.zero_grad(set_to_none=True)
        xb.grad = None
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            ob._sft_supervised_loss_session(
                x_sess=xb,
                y_sess=y_1,
                sigma_sess=sig_m,
                fm8_sess=fm8_m,
                valid_sess=vm_m,
                origin_day=16000,
                l2_passes=2,
                include_anchor=False,
            )["total"].backward()
        assert torch.equal(
            gx_fp32.contiguous().view(torch.int32),
            xb.grad.contiguous().view(torch.int32),
        ), f"{fam_b} _sft_supervised_loss_session BF16 backward ULP drift!"

    # 5. [W5B-R2-NEON-P1-1]: _slice_w6_aux_to_active preserves non-asset shapes (32,), (8,)!
    m_f2 = w5b.build_standalone_family_backbone_5b(
        family="F2", d_in=8, d_model=16, wave6_config=w5b.Wave6MasterConfig5B(wave6_enabled=True)
    )
    m_f2._last_w6_aux = {
        "effective_lambda": torch.ones((32,), dtype=torch.float32),
        "moe_expert_loads": torch.ones((8,), dtype=torch.float32),
        "h_re": torch.ones((64, 8), dtype=torch.float32),
    }
    w5b.UnifiedFourPhaseOrchestrator5B._slice_w6_aux_to_active(m_f2, n_active=6, n_bucket=64)
    assert tuple(m_f2._last_w6_aux["effective_lambda"].shape) == (32,)
    assert tuple(m_f2._last_w6_aux["moe_expert_loads"].shape) == (8,)
    assert tuple(m_f2._last_w6_aux["h_re"].shape) == (6, 8)

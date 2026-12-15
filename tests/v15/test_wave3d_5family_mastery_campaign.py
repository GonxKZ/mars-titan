#!/usr/bin/env python3
"""Comprehensive CPU-Only Verification Suite for `run_wave3d_5family_mastery_campaign.py`."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

import scripts.run_wave3d_5family_mastery_campaign as w3d_run  # noqa: E402


def _make_synthetic_session(
    day_int: int,
    *,
    n_assets: int = 8,
    seed: int = 42,
    ch_a_dim: int = 15,
    ch_b_dim: int = 12,
    ch_c_dim: int = 5,
) -> dict[str, Any]:
    """Deterministic Mode-A synthetic session with structured predictable alpha + FP labels."""
    rng = np.random.default_rng(int(seed) + int(day_int))
    aids = np.arange(1, n_assets + 1, dtype=np.int64)
    px_close = 40.0 + 10.0 * rng.uniform(0.5, 2.0, size=(n_assets,))
    rv = rng.uniform(0.012, 0.028, size=(n_assets,))
    adv = np.linspace(5e7, 2e6, n_assets, dtype=np.float64)

    ch_a = rng.normal(0.0, 1.0, size=(n_assets, ch_a_dim)).astype(np.float32)
    ch_b = rng.normal(0.0, 0.8, size=(n_assets, ch_b_dim)).astype(np.float32)
    ch_c = rng.normal(0.0, 0.8, size=(n_assets, ch_c_dim)).astype(np.float32)
    # Mild predictable cross-sectional signal + macro shock so learning is genuinely testable
    o2o = (
        0.004 * ch_a[:, 0]
        - 0.003 * ch_a[:, 1]
        + float(rng.normal(0.0, 0.008))
        + rng.normal(0.0, 0.012, size=(n_assets,))
    ).astype(np.float64)
    gap = o2o * 0.3
    y_h4 = np.stack([o2o, o2o * 1.4, o2o * 1.8, o2o * 2.4], axis=-1).astype(np.float32)
    v_h4 = np.ones((n_assets, 4), dtype=bool)
    mat_h4 = np.array([day_int + 2, day_int + 6, day_int + 11, day_int + 22], dtype=np.int64)

    prices = rng.normal(0.0, 1.0, size=(n_assets, 16)).astype(np.float32)
    prices[:, 10] = rv.astype(np.float32)
    # First-passage labels (0=surv, 1=up, 2=down)
    bar = 1.5 * rv
    fp_oc = np.where(o2o > bar, 1, np.where(o2o < -bar, 2, 0)).astype(np.int64)
    fp_hs = np.where(fp_oc > 0, 0, 1).astype(np.int64)
    fp_vc = np.stack([rv.astype(np.float32), np.full(n_assets, 0.5, dtype=np.float32)], axis=-1)

    return {
        "day_int": int(day_int),
        "asset_ids": torch.from_numpy(aids),
        "fm8_partition_ids": torch.full((n_assets,), 17, dtype=torch.int64),
        "prices": torch.from_numpy(prices),
        "fundamentals": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "macro": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "news": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "charts": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "physics": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "context": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 12)).astype(np.float32)),
        "exposures": torch.from_numpy(rng.normal(0.0, 0.3, (n_assets, 6)).astype(np.float32)),
        "rmt_loadings": torch.from_numpy(rng.normal(0.0, 0.3, (n_assets, 5)).astype(np.float32)),
        "mod_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * n_assets, dtype=torch.float32),
        "close_px": torch.from_numpy(px_close.astype(np.float32)),
        "open_px": torch.from_numpy((px_close * (1.0 + gap)).astype(np.float32)),
        "high_px": torch.from_numpy((px_close * np.exp(rv * 1.4)).astype(np.float32)),
        "low_px": torch.from_numpy((px_close * np.exp(-rv * 1.4)).astype(np.float32)),
        "realized_vol": torch.from_numpy(rv.astype(np.float32)),
        "dds_sigma": torch.from_numpy(rv.astype(np.float32)),
        "adv_usd": torch.from_numpy(adv.astype(np.float32)),
        "session_dt_days": torch.tensor(1.0, dtype=torch.float32),
        "target_returns": torch.from_numpy(o2o[:, None].astype(np.float32)),
        "target_valid_mask": torch.ones((n_assets,), dtype=torch.bool),
        "y_h4": torch.from_numpy(y_h4),
        "valid_h4": torch.from_numpy(v_h4),
        "mat_days_h4": torch.from_numpy(mat_h4),
        "fp_outcome": torch.from_numpy(fp_oc),
        "fp_hit_step": torch.from_numpy(fp_hs),
        "fp_valid": torch.ones((n_assets,), dtype=torch.bool),
        "fp_vol_clock_2": torch.from_numpy(fp_vc),
        "channel_a_features": torch.from_numpy(ch_a),
        "channel_b_features": torch.from_numpy(ch_b),
        "channel_c_features": torch.from_numpy(ch_c),
    }


def _make_synthetic_mode_a_splits(
    *, n_assets: int = 8, n_train: int = 12, n_dev: int = 10
) -> dict[str, list[dict[str, Any]]]:
    train_days = list(range(17120, 17120 + n_train))  # strictly <= 17149
    dev_days = list(range(17540, 17540 + n_dev))  # strictly in [17150, 18627]
    return {
        "train": [_make_synthetic_session(d, n_assets=n_assets, seed=11) for d in train_days],
        "dev": [_make_synthetic_session(d, n_assets=n_assets, seed=44) for d in dev_days],
    }


def test_01_ast_hygiene_zero_bare_asserts_and_pure_stdlib_dry_run_both_blackwells() -> None:
    """Zero bare asserts, zero top-level torch/numpy, `--dry-run` `<= 45 MiB` on 5050 & G4."""
    src_path = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3d_5family_mastery_campaign.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts: {bare_asserts}"

    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert "torch" not in top_imports and "numpy" not in top_imports

    # Subprocess `--dry-run` on BOTH `rtx5050_8g` (Top-64) AND `g4_pro6000_96g` (Full-US 5,835)
    for hw_key, breadth, mps_w in (("rtx5050_8g", 64, 1), ("g4_pro6000_96g", 5835, 5)):
        proc = subprocess.run(
            [
                sys.executable,
                str(src_path),
                "--dry-run",
                "--hardware-profile",
                hw_key,
                "--breadth",
                str(breadth),
                "--mps-workers",
                str(mps_w),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        man = json.loads(proc.stdout)
        assert man["dry_run"] is True
        assert man["hardware_profile"] == hw_key
        assert man["seals"]["torch_imported_in_dry_run"] is False
        assert man["seals"]["numpy_imported_in_dry_run"] is False
        assert float(man["peak_rss_mib"]) <= 45.0
        assert len(man["wave3d_family_packs"]) == 5
        for fam in w3d_run.CANONICAL_FAMILIES:
            pack_info = man["wave3d_family_packs"][fam]
            assert pack_info["exists"] is True
            assert len(pack_info["sha256"]) == 64
            assert pack_info["sha256_matches_pinned"] is True
        # Verify AS6-08 lr_muon * wd_muon == base_lr * wd
        rates = man["as6_08_effective_rates"]
        assert abs(rates["muon_lr"] * rates["muon_wd"] - rates["lr_wd_product"]) < 1e-15
        if hw_key == "g4_pro6000_96g":
            assert man["wave_schedule"][0]["mps_active_thread_pct"] == 20
            sdp = man["wave_schedule"][0]["sdp_deterministic_lock"]
            assert sdp["enable_mem_efficient_sdp"] is False and sdp["enable_math_sdp"] is True


def test_02_strict_mode_a_seals_standalone_419_and_hardware_caps_fail_closed(
    tmp_path: Path,
) -> None:
    """Mode-A temporal seals, banned sources, `#419` isolation, & hardware caps fail closed."""

    class _PoisonPayload:
        def __init__(self) -> None:
            self.touched = False

        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            self.touched = True
            raise AssertionError("POISON_MATERIALIZED")

    poison = _PoisonPayload()
    for bad_day, match_str in (
        (13500, "RESERVE_2006_2009_SEAL_VIOLATION"),
        (18628, "EVAL_SEAL_VIOLATION"),
        (19723, "MODE_B_SEAL_VIOLATION"),
        (17150, "TRAIN_WINDOW_SEAL_VIOLATION"),
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match=match_str):
            w3d_run.validate_wave3d_mode_a_splits(
                {
                    "train": [{"day_int": bad_day, "prices": poison}],
                    "dev": [{"day_int": 17540, "prices": poison}],
                }
            )
    assert poison.touched is False

    # DEV below 17150 or above 18627 rejected
    with pytest.raises(w3d_run.Wave3DSealError, match="DEV_WINDOW_SEAL_VIOLATION"):
        w3d_run.validate_wave3d_mode_a_splits(
            {"train": [{"day_int": 17100}], "dev": [{"day_int": 17149}]}
        )

    # Banned sources & path traversal rejected fail-closed
    for bad_src in (
        "scaler_train.json",
        "us_mode_b_2024.parquet",
        "blocks/US/intraday_10tf_v2.npy",
        "quantmind_csr_us.parquet",
        "../secret/data.npy",
    ):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run.validate_source_names_fail_closed([bad_src])

    # `#419` cross-family mixing veto
    for bad_fam in ("F1+F2", "ensemble", "F6", ""):
        with pytest.raises(ValueError, match="STANDALONE_FAMILY_VIOLATION"):
            w3d_run.validate_standalone_family(bad_fam)

    # Hardware caps: RTX 5050 blocks N=512 & MPS>1; G4 PRO 6000 allows N=5835 & 5 MPS workers
    with pytest.raises(w3d_run.Wave3DSealError, match="RTX5050_DISK_BREADTH_SEAL"):
        w3d_run.Wave3DCampaignConfig(hardware_profile="rtx5050_8g", breadth=512, out_dir=tmp_path)
    with pytest.raises(w3d_run.Wave3DSealError, match="MPS_UNSUPPORTED_ON_HARDWARE"):
        w3d_run.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g", breadth=64, mps_workers=2, out_dir=tmp_path
        )
    cfg_g4 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g", breadth=5835, mps_workers=5, out_dir=tmp_path
    )
    assert cfg_g4.hardware_spec()["hard_vram_cap_mib"] == 86016.0


def test_03_strict_fp32_1934_and_pt214_sdp_determinism_lock() -> None:
    """Unified 9-knob PyTorch 2.14 FP32 policy + SDP math-only lock passes runtime audit."""
    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    prof = v15b.V15HyperProfiler(enabled=True, enable_cuda_events=False)
    try:
        rec = w3d_run.enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=True, profiler=prof)
        assert rec["runtime_audit"]["pass"] is True
        assert rec["fp32_policy"]["deterministic_algorithms"] is True
        assert rec["fp32_policy"]["allow_tf32_matmul"] is False
        assert rec["fp32_policy"]["allow_tf32_cudnn"] is False
        sdp = rec["sdp_policy"]
        if "mem_efficient_sdp_enabled" in sdp:
            assert sdp["mem_efficient_sdp_enabled"] is False
        if "math_sdp_enabled" in sdp:
            assert sdp["math_sdp_enabled"] is True
    finally:
        prof.close()


def test_04_autosize_v15_plans_and_heterogeneous_wave_pack_both_hardware_profiles(
    tmp_path: Path,
) -> None:
    """`AutoSize-V15` generates verified standalone plans + `<= 90%`-cap waves on 5050 & G4."""
    splits_64 = _make_synthetic_mode_a_splits(n_assets=64, n_train=20, n_dev=8)
    cfg_5050 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        breadth=64,
        hidden_dim=128,
        mps_workers=1,
        data_source="synthetic",
        out_dir=tmp_path / "as_5050",
    )
    as_5050 = w3d_run.build_wave3d_autosize_plans(cfg_5050, splits_64)
    assert as_5050["hardware_profile_id"] == "RTX5050_8G"
    assert len(as_5050["plans_by_family"]) == 5
    for fam in w3d_run.CANONICAL_FAMILIES:
        pf = as_5050["plans_by_family"][fam]
        assert "capacity_feasible" in pf and "auto_promotion_allowed" in pf
        assert "binding_constraints" in pf
    assert as_5050["heterogeneous_wave_pack"]["all_waves_within_90pct_cap"] is True

    splits_1024 = _make_synthetic_mode_a_splits(n_assets=128, n_train=20, n_dev=8)
    cfg_g4 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        breadth=1024,
        hidden_dim=128,
        mps_workers=5,
        data_source="synthetic",
        out_dir=tmp_path / "as_g4",
    )
    as_g4 = w3d_run.build_wave3d_autosize_plans(cfg_g4, splits_1024)
    assert as_g4["hardware_profile_id"] == "G4_96G"
    assert as_g4["heterogeneous_wave_pack"]["all_waves_within_90pct_cap"] is True
    assert as_g4["heterogeneous_wave_pack"]["fits_single_gpu"] is True


def test_05_zero_ulp_off_invariance_and_as6_08_optimizer_bijection_all_5_families(
    tmp_path: Path,
) -> None:
    """Exact `0-ULP` OFF invariance + `AS6-08` `lr_muon * wd_muon == base_lr * wd` on `5/5`."""
    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=4)
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    dev = torch.device("cpu")
    w3d_run.enforce_wave3d_strict_fp32_and_sdp_policy(torch, use_mps=False)

    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        breadth=8,
        hidden_dim=32,
        epochs=1,
        optimizer="sf_muon_pe_k5",
        base_lr=2e-4,
        weight_decay=1e-2,
        muon_lr_scale=3.0,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "opt_chk",
    )

    for fam in w3d_run.CANONICAL_FAMILIES:
        # 1. Exact `0-ULP` OFF invariance
        rec_off = w3d_run.verify_wave3d_zero_ulp_off_invariance(
            fam,
            splits["dev"][0],
            cfg=cfg,
            device=dev,
            enrichment_meta=enrich,
            active_fm8_codes=(17,),
        )
        assert rec_off["zero_ulp_off_verified"] is True
        assert rec_off["max_abs_diff"] == 0.0

        # 2. Exact `AS6-08` optimizer bijection + live step on Wave 3D enabled bundle
        bnd = w3d_run._build_base_family_bundle_for_wave3d(
            fam,
            seed=42,
            cfg=cfg,
            device=dev,
            enrichment_meta=enrich,
            active_fm8_codes=(17,),
            wave3d_enabled=True,
        )
        try:
            opt, opt_rec = w3d_run.build_wave3d_family_optimizer(
                bnd["model"],
                bnd["w3d_handle"],
                extra_a_params=list(bnd["decoupled_head"].params_channel_a()),
                cfg=cfg,
            )
            assert opt_rec["bijection_ok"] is True
            assert opt_rec["as6_08_ok"] is True
            assert opt_rec["as6_08_max_product_err"] < 1e-12
            assert opt_rec["muon_param_tensors"] > 0
            # Verify live forward + backward + optimizer step produces finite grads on Wave 3D core
            import mars_titan.v15.campaigns.mode_a_campaign_runtime as w3

            out_m, _ = w3._forward_standalone_wave3(
                bnd["model"],
                splits["train"][0],
                state=None,
                device=dev,
                family=fam,
                active_fm8_codes=(17,),
                titans_table_cap=64,
            )
            loss_chk = (
                out_m["tabm_mu_a"].pow(2).mean()
                if (fam == "F5" and "tabm_mu_a" in out_m)
                else out_m["hidden"].pow(2).mean()
            )
            loss_chk.backward()
            w3d_mod = bnd["w3d_handle"].w3d_module
            assert w3d_mod is not None
            nonzero_grads = [
                n
                for n, p in w3d_mod.named_parameters()
                if p.grad is not None and float(p.grad.abs().max().item()) > 0.0
            ]
            assert len(nonzero_grads) > 0, f"No live gradients reached Wave 3D core for {fam}!"
            opt.step()
            bnd["w3d_handle"].post_step_maintenance()
        finally:
            bnd["w3d_handle"].remove()


def test_06_all_5_families_paired_before_vs_after_synthetic_campaign_with_profiler(
    tmp_path: Path,
) -> None:
    """Full `5/5` paired BEFORE vs AFTER campaign + `V15HyperProfiler` + RFC-8259 artifacts."""
    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=10, n_dev=10)
    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=w3d_run.CANONICAL_FAMILIES,
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=2,
        grad_accum_steps=4,
        optimizer="sf_muon_pe_k5",
        use_autosize=True,
        use_profiler=True,
        run_paired_before_after=True,
        wave3d_enabled=True,
        verify_zero_ulp_off=True,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "e2e_5fam",
    )
    report = w3d_run.run_wave3d_mastery_campaign(cfg, injected_splits=splits)
    assert report["campaign_integrity_pass"] is True
    assert report["integrity_failures"] == []
    assert len(report["runs"]) == 5
    assert [r["family"] for r in report["runs"]] == list(w3d_run.CANONICAL_FAMILIES)
    assert report["data_meta"]["seal_receipt"]["mode_a_sealed"] is True

    for r in report["runs"]:
        fam_r = r["family"]
        expected_w = int(report["autosize_bundle"]["plans_by_family"][fam_r]["width_d"])
        assert r["standalone_419_isolated"] is True
        assert r["zero_ulp_off_receipt"]["zero_ulp_off_verified"] is True
        assert r["zero_ulp_off_receipt"]["zero_rng_drift_verified"] is True
        assert r["zero_ulp_off_receipt"]["reversible_remove_0ulp_verified"] is True
        for arm_k in ("before_baseline", "after_wave3d"):
            arm = r[arm_k]
            assert arm["effective_hidden_dim"] == expected_w
            assert arm["optimizer_receipt"]["as6_08_ok"] is True
            assert arm["optimizer_receipt"]["bijection_ok"] is True
            assert arm["profiler_summary"]["enabled"] is True
            assert "train_epoch" in arm["profiler_summary"]["spans"]
            assert "eval_dev" in arm["profiler_summary"]["spans"]
            assert arm["profiler_summary"]["anomalies_by_code"].get("NON_FINITE_LOSS", 0) == 0
            assert arm["profiler_summary"]["anomalies_by_code"].get("NON_FINITE_TENSOR", 0) == 0
            m = arm["oos_metrics"]
            for mk in ("oos_mse", "oos_rank_ic", "oos_r2", "oos_brier3", "oos_crps", "oos_sr"):
                assert isinstance(m[mk], float) and math.isfinite(m[mk]), (
                    f"{r['family']} {arm_k} {mk}"
                )
            assert m["oos_crps"] > 0.0
            assert isinstance(m["oos_fp_nll"], float) and math.isfinite(m["oos_fp_nll"])
            assert len(arm["epoch_trace"]) == 2
            assert arm["epoch_trace"][-1]["r_eff_pr"] > 1.0
        delta = r["paired_delta_after_minus_before"]
        assert isinstance(delta["delta_oos_mse"], float) and math.isfinite(delta["delta_oos_mse"])
        assert isinstance(delta["daily_mse_paired_t_stat"], float)
        assert isinstance(delta["daily_mse_paired_t_stat_hac_nw2"], float)

    # Verify atomic JSON & Markdown artifacts, `.sha256` sidecars, & embedded `artifacts` key
    art = report["artifacts"]
    j_path = Path(art["report_json"])
    m_path = Path(art["report_md"])
    j_sha_sidecar = Path(art["report_json_sha256_sidecar"])
    m_sha_sidecar = Path(art["report_md_sha256_sidecar"])
    assert j_path.is_file() and m_path.is_file()
    assert j_sha_sidecar.is_file() and m_sha_sidecar.is_file()
    assert hashlib.sha256(j_path.read_bytes()).hexdigest() == art["report_json_sha256"]
    assert hashlib.sha256(m_path.read_bytes()).hexdigest() == art["report_md_sha256"]
    assert j_sha_sidecar.read_text(encoding="utf-8").startswith(art["report_json_sha256"])
    assert m_sha_sidecar.read_text(encoding="utf-8").startswith(art["report_md_sha256"])
    reloaded = json.loads(j_path.read_text(encoding="utf-8"))
    assert reloaded["schema"] == "mars_titan_v15_wave3d_mastery_report_v1"
    assert reloaded["campaign_integrity_pass"] is True
    assert (
        "artifacts" in reloaded
        and reloaded["artifacts"]["report_md_sha256"] == art["report_md_sha256"]
    )
    assert "Paired BEFORE (Baseline) vs AFTER (Wave 3D)" in m_path.read_text(encoding="utf-8")


def test_07_real_disk_panel_mode_a_smoke_all_5_families_and_v15b_slab_receipt(
    tmp_path: Path,
) -> None:
    """Live Mode-A sealed disk panel smoke across ALL `5/5` `F1..F5` (`breadth=64`) + `.v15b`."""
    sealed_us = (
        w3d_run.DEFAULT_SEALED_ROOT
        / "dataset_v14_complete"
        / "panels"
        / "US"
        / "session_epochs.npy"
    )
    if not sealed_us.is_file():
        pytest.skip("Sealed Mode-A US panel not present on this host")

    # Build a small certified `.v15b` slab to verify live `.v15b` payload-SHA256 provenance too!
    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    slab_path = tmp_path / "mode_a_smoke.v15b"
    days_s = np.arange(17120, 17126, dtype=np.int64)
    prov = v15b.V15BProvenance(
        dataset_sha256="a" * 64,
        sanitizer_version="v15.2",
        market="US",
        era="modern_recent",
        max_epoch_day=int(days_s.max()),
        breadth=64,
        actual_train_end_day=int(days_s.max()),
        storage_layout="dense",
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        source_names=("sealed_v15_mode_a_us",),
    )
    v15b.write_v15b_slab(
        slab_path,
        provenance=prov,
        epoch_days=days_s,
        gpu_neural={"prices": np.zeros((len(days_s), 64, 16), dtype=np.float32)},
        cpu_eval_tape={"open_px": np.ones((len(days_s), 64), dtype=np.float64)},
    )

    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=w3d_run.CANONICAL_FAMILIES,
        seeds=(42,),
        breadth=64,
        hidden_dim=32,
        epochs=1,
        grad_accum_steps=3,
        optimizer="sf_muon_pe_k5",
        use_autosize=False,
        use_profiler=True,
        run_paired_before_after=True,
        wave3d_enabled=True,
        verify_zero_ulp_off=True,
        data_source="disk_panel",
        sealed_root=w3d_run.DEFAULT_SEALED_ROOT,
        v15b_path=slab_path,
        max_train_sessions=6,
        max_dev_sessions=6,
        device="cpu",
        out_dir=tmp_path / "disk_smoke_5fam",
    )
    rep = w3d_run.run_wave3d_mastery_campaign(cfg)
    assert rep["campaign_integrity_pass"] is True
    seal = rep["data_meta"]["seal_receipt"]
    assert seal["train_max_day"] <= w3d_run.MODE_A_TRAIN_MAX_DAY
    assert w3d_run.MODE_A_DEV_START_DAY <= seal["dev_min_day"] <= seal["dev_max_day"] <= 18627
    assert rep["data_meta"]["v15b_receipt"]["max_epoch_day"] == 17125
    assert rep["data_meta"]["v15b_receipt"]["payload_sha256_verified"] is True
    assert len(rep["runs"]) == 5
    for r in rep["runs"]:
        assert r["zero_ulp_off_receipt"]["zero_ulp_off_verified"] is True
        assert math.isfinite(r["before_baseline"]["oos_metrics"]["oos_mse"])
        assert math.isfinite(r["after_wave3d"]["oos_metrics"]["oos_mse"])
        assert r["after_wave3d"]["oos_metrics"]["oos_crps"] > 0.0


def test_08_kill_m13_m18_as6_08_g5_optimizer_and_nontautological_zero_ulp_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent kills for `M13` (`1x`/`9x` Muon), `Neon P0-03`/`G5`, and `M18` (poisoned OFF)."""
    # 1. Kill M13: verifier MUST reject silent 1x Muon LR, 9x double-scaled Muon LR, & 1D Muon!
    p2d = torch.nn.Parameter(torch.randn(8, 8))
    fake_opt_1x = type(
        "_FakeOpt",
        (),
        {
            "param_groups": [
                {
                    "params": [p2d],
                    "lr": 2e-4,  # 1x instead of 3x!
                    "weight_decay": 1e-2,
                    "use_muon": True,
                    "muon_lr_scale": 1.0,
                }
            ]
        },
    )()
    with pytest.raises(w3d_run.Wave3DSealError, match="AS6_08_MUON_SCALE_MISMATCH"):
        w3d_run.verify_optimizer_as6_08_invariants(
            fake_opt_1x,
            expected_trainable_ids={id(p2d)},
            base_lr=2e-4,
            weight_decay=1e-2,
            muon_lr_scale=3.0,
            optimizer_kind="sf_muon_pe_k5",
        )

    fake_opt_9x = type(
        "_FakeOpt",
        (),
        {
            "param_groups": [
                {
                    "params": [p2d],
                    "lr": 6e-4,
                    "weight_decay": 1e-2 / 3.0,
                    "use_muon": True,
                    "muon_lr_scale": 3.0,  # Double-scaling -> 9x!
                }
            ]
        },
    )()
    with pytest.raises(w3d_run.Wave3DSealError, match="MUON_DOUBLE_SCALING_VIOLATION"):
        w3d_run.verify_optimizer_as6_08_invariants(
            fake_opt_9x,
            expected_trainable_ids={id(p2d)},
            base_lr=2e-4,
            weight_decay=1e-2,
            muon_lr_scale=3.0,
            optimizer_kind="sf_muon_pe_k5",
        )

    # 2. Kill Neon P0-03 & Carbon P0-02 (`#1003 G5`): exact dot-segment/leaf routing!
    p_wh = torch.nn.Parameter(torch.randn(8, 8))
    p_wo = torch.nn.Parameter(torch.randn(8, 8))
    p_we = torch.nn.Parameter(torch.randn(8, 8))
    p_lnp = torch.nn.Parameter(torch.randn(8, 8))
    p_zero = torch.nn.Parameter(torch.zeros(8, 8))
    p_rin = torch.nn.Parameter(torch.randn(4, 8))
    p_fused = torch.nn.Parameter(torch.randn(8, 8))
    p_qproj = torch.nn.Parameter(torch.randn(8, 8))
    p_sn = torch.nn.Parameter(torch.randn(8, 8))
    p_norm = torch.nn.Parameter(torch.ones(8))

    groups = w3d_run._classify_generic_as6_08_groups(
        [
            ("trunk.w_hidden.weight", p_wh),
            ("trunk.w_out_proj.weight", p_wo),
            ("trunk.w_expert_0.weight", p_we),
            ("trunk.layer_norm_proj.weight", p_lnp),
            ("trunk.zero_out.weight", p_zero),
            ("core.enc_tabm_skip.r_in", p_rin),
            ("neuromod_memory.fused_proj.weight", p_fused),
            ("delta_mem.q_proj.weight", p_qproj),
            ("sn_h.weight", p_sn),
            ("trunk.pre_norm.weight", p_norm),
        ],
        seen_ids=set(),
        base_lr=2e-4,
        weight_decay=1e-2,
        muon_lr_scale=3.0,
    )
    by_name = {g["name"]: {id(p) for p in g["params"]} for g in groups}
    assert {id(p_wh), id(p_wo), id(p_we), id(p_lnp)} == by_name["base_muon_2d"]
    assert {id(p_zero), id(p_fused), id(p_qproj), id(p_sn)} == by_name["base_adamw_decay"]
    assert {id(p_rin), id(p_norm)} == by_name["base_adamw_no_decay"]

    # 3. Kill M18: poisoning `attach_wave3d_standalone_core(enabled=False)` MUST fail verifier!
    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=4)
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        breadth=8,
        hidden_dim=32,
        epochs=1,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "m18_chk",
    )
    orig_attach = w3d_run.attach_wave3d_standalone_core

    def _poisoned_attach(model: Any, family: str, **kwargs: Any) -> Any:
        h = orig_attach(model, family, **kwargs)
        if not kwargs.get("wave3d_enabled", True):
            orig_f = model.forward_session

            def _bad_fwd(*a: Any, **kw: Any) -> Any:
                res = orig_f(*a, **kw)
                out_d = res[0] if isinstance(res, tuple) else res
                h_k = "final_hidden" if "final_hidden" in out_d else "hidden"
                out_d[h_k] = out_d[h_k] + 1e-3
                return res

            model.forward_session = _bad_fwd
            h.restore_callbacks.append(lambda: setattr(model, "forward_session", orig_f))
        return h

    monkeypatch.setattr(w3d_run, "attach_wave3d_standalone_core", _poisoned_attach)
    with pytest.raises(w3d_run.Wave3DSealError, match="ZERO_ULP_OFF_BREACH"):
        w3d_run.verify_wave3d_zero_ulp_off_invariance(
            "F1",
            splits["dev"][0],
            cfg=cfg,
            device=torch.device("cpu"),
            enrichment_meta=enrich,
            active_fm8_codes=(17,),
        )
    monkeypatch.undo()

    # 4. Kill Carbon R2 P0-03: `F4`/`F5` `before_baseline` strictly 2D-only Muon (`0` 3D Muon)!
    p3d = torch.nn.Parameter(torch.randn(4, 8, 8))
    p2d_ok = torch.nn.Parameter(torch.randn(8, 8))
    for fam_2d in ("F4", "F5"):
        g_2d = w3d_run._classify_generic_as6_08_groups(
            [("experts.w3d", p3d), ("trunk.w_hidden.weight", p2d_ok)],
            seen_ids=set(),
            base_lr=2e-4,
            weight_decay=1e-2,
            muon_lr_scale=3.0,
            family=fam_2d,
        )
        m_ids = {id(p) for g in g_2d if g.get("use_muon") for p in g["params"]}
        assert id(p2d_ok) in m_ids and id(p3d) not in m_ids
        bnd_off = w3d_run._build_base_family_bundle_for_wave3d(
            fam_2d,
            seed=42,
            cfg=cfg,
            device=torch.device("cpu"),
            enrichment_meta=enrich,
            active_fm8_codes=(17,),
            wave3d_enabled=False,
        )
        try:
            opt_off, _ = w3d_run.build_wave3d_family_optimizer(
                bnd_off["model"],
                bnd_off["w3d_handle"],
                extra_a_params=list(bnd_off["decoupled_head"].params_channel_a()),
                cfg=cfg,
            )
            for g in opt_off.param_groups:
                if g.get("use_muon", False):
                    assert all(int(p.ndim) == 2 for p in g["params"])
        finally:
            bnd_off["w3d_handle"].remove()

    # 5. Kill Neon R2 P0-02: `use_autosize=True` applies solved `muon_hidden_lr / base_lr_adamw`!
    cfg_as = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        muon_lr_scale=3.0,
        use_autosize=True,
        use_profiler=False,
        run_paired_before_after=False,
        wave3d_enabled=False,
        verify_zero_ulp_off=False,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "as_muon_scale",
    )
    fake_as_plan = {
        "width_d": 32,
        "base_lr_adamw": 1.5e-4,
        "weight_decay": 1.2e-2,
        "muon_hidden_lr": 1.5e-3,  # exact 10.0x solved ratio, NOT cfg.muon_lr_scale=3.0!
    }
    res_as = w3d_run.run_single_family_arm_wave3d(
        "F1",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits=splits,
        cfg=cfg_as,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
        autosize_plan=fake_as_plan,
    )
    assert abs(float(res_as["optimizer_receipt"]["muon_lr_scale"]) - 10.0) < 1e-9
    assert res_as["optimizer_receipt"]["as6_08_ok"] is True


def test_09_kill_m15_m16_m17_f5_anchoring_lag2_queue_crps_hac_and_fp_snr_scale(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Permanent kills for `M15`, `M16`, `M17`, `R2M03` (live wiring), & `FP-CAL-V2` SNR scale."""
    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam
    import mars_titan.v15.stats.wave3c_reliability_ortho_and_fp as w3c_rel

    # 1. Kill M15 & Carbon P0-06: F5 anchoring with `d3_mu_a=None` + `EXACT_W_PL_9Q`!
    w_pl = torch.tensor(w3d_run.EXACT_W_PL_9Q, dtype=torch.float64)
    mu_tabm = torch.tensor([[0.25, -0.10, 0.05, 0.02], [-0.30, 0.15, 0.01, -0.04]])
    q_raw = torch.linspace(-0.5, 0.5, 9).view(1, 1, 9).expand(2, 4, 9).clone() + 12.345
    q_anchored = w3c_fam.anchor_f5_channel_b_quantiles(
        mu_tabm, q_raw, None, quadrature_weights=w_pl
    )
    mean_pl = (q_anchored.to(dtype=torch.float64) * w_pl).sum(dim=-1)
    assert float((mean_pl - mu_tabm.to(dtype=torch.float64)).abs().max().item()) < 1e-5
    # Verify exact invariance to any shift in unused d3_mu_a
    q_anchored_2 = w3c_fam.anchor_f5_channel_b_quantiles(
        mu_tabm, q_raw + 77.7, None, quadrature_weights=w_pl
    )
    assert float((q_anchored - q_anchored_2).abs().max().item()) < 1e-5

    # 2. Kill M16: lag-2 queue blocks same-day & t+1 pops + `_resolve_h0_maturity_day` rejects -1!
    q = w3c_fam.MaturedOriginQueue(min_lag_sessions=2)
    q.enqueue(
        w3c_fam.MaturedOriginEntry(
            origin_day=17120,
            maturity_day=17122,
            origin_session_idx=0,
            maturity_session_idx=2,
            matured_targets=torch.zeros(4),
            origin_preds=torch.zeros(4),
        )
    )
    assert q.pop_matured(17120, current_session_idx=0) == []
    assert q.pop_matured(17122, current_session_idx=1) == []
    assert len(q.pop_matured(17122, current_session_idx=2)) == 1
    with pytest.raises(w3d_run.Wave3DSealError, match="INVALID_H_O2O_MATURITY_DAY"):
        w3d_run._resolve_h0_maturity_day({"mat_days_h4": torch.tensor([-1, -1, -1, -1])}, 17120)

    # 3. Kill M17 + Carbon P0-05: exact positive CRPS, fail-closed on None, ex-ante flat_band, HAC!
    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=6)
    dev_s = splits["dev"]
    preds = [np.zeros((8,), dtype=np.float64) for _ in dev_s]
    q9s = [np.tile(np.linspace(-0.04, 0.04, 9), (8, 1)) for _ in dev_s]
    m1 = w3d_run.evaluate_oos_validation_metrics_fp64(dev_s, preds, q9s, s_train=0.02)
    assert m1["oos_crps"] > 1e-4
    assert abs(m1["brier3_flat_band_ex_ante"] - max(0.0025, 0.25 * 0.02)) < 1e-12
    # Fail closed if CRPS returns None (never coerce to 0.0!)
    orig_crps_fn = w3c_rel.compute_crps_issued_9q_fp64
    monkeypatch.setattr(
        w3c_rel,
        "compute_crps_issued_9q_fp64",
        lambda *a, **kw: {"crps_issued": None, "n_obs": 0},
    )
    with pytest.raises(w3d_run.Wave3DSealError, match="OOS_CRPS_COMPUTATION_FAILED"):
        w3d_run.evaluate_oos_validation_metrics_fp64(dev_s, preds, q9s, s_train=0.02)
    monkeypatch.setattr(w3c_rel, "compute_crps_issued_9q_fp64", orig_crps_fn)

    # Paired delta HAC + negative RankIC NEVER marked healthy!
    d_bad = w3d_run.compute_paired_before_after_delta(
        {
            "oos_mse": 0.02,
            "oos_rank_ic": -0.15,
            "oos_r2": -0.10,
            "oos_brier3": 0.5,
            "oos_crps": 0.05,
            "oos_sr": 0.0,
            "daily_mse_series": [0.02, 0.02, 0.02, 0.02],
            "daily_n_obs_series": [8, 8, 8, 8],
        },
        {
            "oos_mse": 0.015,
            "oos_rank_ic": -0.20,
            "oos_r2": -0.10,
            "oos_brier3": 0.45,
            "oos_crps": 0.04,
            "oos_sr": 0.0,
            "daily_mse_series": [0.014, 0.016, 0.014, 0.016],
            "daily_n_obs_series": [8, 8, 8, 8],
        },
    )
    assert d_bad["healthy_signal_quality"] is False
    assert d_bad["wave3d_healthy_oos_improvement"] is False
    assert math.isfinite(d_bad["daily_mse_paired_t_stat_hac_nw2"])

    # 4. Kill Neon P0-01: FP-CAL-V2 receives `mu_a = mu_a_z * s_train`, so scaling `sig_dds` 4x
    # changes `mu_a / sigma_dds` (NOT cancelled out!)
    fp_v2 = w3c_rel.build_channel_b_first_passage_v2(
        dim_b=12, hidden_dim=16, num_steps=2, include_mu_a_snr=True, include_vol_clock_2=True
    )
    gen_fp = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in fp_v2.parameters():
            p.copy_(torch.randn(p.shape, generator=gen_fp, dtype=p.dtype) * 0.5)
    x_b = torch.randn(8, 12, generator=gen_fp)
    mu_z = torch.full((8,), 2.0)
    s_tr = 0.02
    sig1 = torch.full((8,), 0.02)
    sig4 = torch.full((8,), 0.08)
    o1 = fp_v2(x_b, vol_clock_2=torch.ones(8, 2), mu_a=mu_z * s_tr, sigma_dds=sig1)
    o4 = fp_v2(x_b, vol_clock_2=torch.ones(8, 2), mu_a=mu_z * s_tr, sigma_dds=sig4)
    assert float((o1["p_up_steps"] - o4["p_up_steps"]).abs().max().item()) > 1e-4

    # 5. Live-wiring kills (`#1147 NEON-TEST-01`): kill `R2M03` (`eval_dev` `mu_a = mu_z*s_train`),
    # live `M15` (`F5` `anchor_f5_channel_b_quantiles`), and live `M16` (`min_lag_sessions=2`)!
    live_splits = _make_synthetic_mode_a_splits(n_assets=6, n_train=8, n_dev=8)
    for sk in ("train", "dev"):
        for sess in live_splits[sk]:
            sess["dds_sigma"] = torch.full((6,), 0.50, dtype=torch.float32)  # >> s_train!
            sess["realized_vol"] = torch.full((6,), 0.50, dtype=torch.float32)

    anchor_calls: list[dict[str, Any]] = []
    orig_anchor = w3c_fam.anchor_f5_channel_b_quantiles

    def _spy_anchor(tabm_mu: Any, q_b: Any, d3_mu: Any, **kw: Any) -> Any:
        anchor_calls.append({"d3_mu_is_none": d3_mu is None, "kw": kw})
        return orig_anchor(tabm_mu, q_b, d3_mu, **kw)

    lag_vals: list[int] = []
    orig_q_cls = w3c_fam.MaturedOriginQueue

    class _SpyQueue(orig_q_cls):
        def __init__(self, *a: Any, **kw: Any) -> None:
            lag_vals.append(int(kw.get("min_lag_sessions", a[0] if a else -1)))
            super().__init__(*a, **kw)

    fp_eval_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    fp_train_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_build_bnd = w3d_run._build_base_family_bundle_for_wave3d

    def _spy_build_bnd(*a: Any, **kw: Any) -> dict[str, Any]:
        bnd = orig_build_bnd(*a, **kw)
        fp_m = bnd["fp_head_b"]
        d3_m = bnd["decoupled_head"]
        last_mu_z: dict[str, torch.Tensor] = {}
        orig_d3_fwd = d3_m.forward
        orig_fp_fwd = fp_m.forward
        orig_fp_nll = fp_m.compute_censored_nll_v2

        def _wrap_d3(*da: Any, **dkw: Any) -> Any:
            out = orig_d3_fwd(*da, **dkw)
            last_mu_z["val"] = out.mu_a[:, 0].detach().clone()
            return out

        def _wrap_fp_fwd(*fa: Any, **fkw: Any) -> Any:
            if "mu_a" in fkw and "val" in last_mu_z:
                fp_eval_pairs.append((fkw["mu_a"].detach().clone(), last_mu_z["val"]))
            return orig_fp_fwd(*fa, **fkw)

        def _wrap_fp_nll(*fa: Any, **fkw: Any) -> Any:
            if "mu_a" in fkw and "val" in last_mu_z:
                fp_train_pairs.append((fkw["mu_a"].detach().clone(), last_mu_z["val"]))
            return orig_fp_nll(*fa, **fkw)

        d3_m.forward = _wrap_d3
        fp_m.forward = _wrap_fp_fwd
        fp_m.compute_censored_nll_v2 = _wrap_fp_nll
        return bnd

    monkeypatch.setattr(w3c_fam, "anchor_f5_channel_b_quantiles", _spy_anchor)
    monkeypatch.setattr(w3c_fam, "MaturedOriginQueue", _SpyQueue)
    monkeypatch.setattr(w3d_run, "_build_base_family_bundle_for_wave3d", _spy_build_bnd)

    cfg_live = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F3",),
        breadth=6,
        hidden_dim=16,
        epochs=1,
        use_autosize=False,
        use_profiler=False,
        run_paired_before_after=False,
        wave3d_enabled=False,
        verify_zero_ulp_off=False,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "live_wiring",
    )
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    r_f3 = w3d_run.run_single_family_arm_wave3d(
        "F3",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits=live_splits,
        cfg=cfg_live,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    assert lag_vals and all(v == 2 for v in lag_vals)
    assert len(fp_eval_pairs) >= 8 and len(fp_train_pairs) >= 1
    s_tr_live = float(r_f3["s_train"])
    nonzero_checked = 0
    for mu_sent, mu_z_ref in fp_eval_pairs + fp_train_pairs:
        assert torch.allclose(mu_sent, mu_z_ref * s_tr_live, atol=1e-6)
        if float(mu_z_ref.abs().max().item()) > 1e-4:
            nonzero_checked += 1
            assert not torch.allclose(mu_sent, mu_z_ref * 0.50, atol=1e-5)
    assert nonzero_checked >= 4

    # Also spy live F5 `anchor_f5_channel_b_quantiles` in BOTH train_epoch & eval_dev!
    w3d_run.run_single_family_arm_wave3d(
        "F5",
        seed=42,
        arm_label="after_wave3d",
        wave3d_enabled=True,
        splits=live_splits,
        cfg=cfg_live,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    assert len(anchor_calls) >= 10
    assert all(c["d3_mu_is_none"] is True for c in anchor_calls)


def test_10_kill_train_dev_and_dev_eval_maturity_leaks_and_2d_mat_days(tmp_path: Path) -> None:
    """Permanent kills for `Carbon P0-01` & `Neon P0-04`: `TRAIN->DEV`, `#993`, & 2-D mat_days."""
    # Build TRAIN ending right at 17149 so final 2 sessions mature at 17150/17151 (> 17149)
    tr_days = [17144, 17145, 17146, 17147, 17148, 17149]
    dv_days = [18622, 18623, 18624, 18625, 18626, 18627]
    tr_clean = [_make_synthetic_session(d, n_assets=8, seed=11) for d in tr_days]
    dv_clean = [_make_synthetic_session(d, n_assets=8, seed=44) for d in dv_days]
    # Mark final DEV session with panel-tail sentinel 19723 (`#993`) AND test 2-D `[N, 4]` mat_days!
    dv_clean[-1]["mat_days_h4"] = torch.full((8, 4), 19723, dtype=torch.int64)
    tr_clean[0]["mat_days_h4"] = tr_clean[0]["mat_days_h4"].unsqueeze(0).expand(8, 4).clone()

    tr_poison = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in tr_clean
    ]
    dv_poison = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in dv_clean
    ]
    # Poison unmatured TRAIN tail (`day=17149, mat=17151`) & DEV tail (`mat=19723`) with +1e3!
    tr_poison[-1]["y_h4"][:, 0] = 1000.0
    dv_poison[-1]["y_h4"][:, 0] = 1000.0

    s_clean = w3d_run._compute_s_train_robust_fp64(tr_clean, train_cutoff_day=17149)
    s_poison = w3d_run._compute_s_train_robust_fp64(tr_poison, train_cutoff_day=17149)
    assert s_clean == s_poison

    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        grad_accum_steps=2,
        use_autosize=False,
        use_profiler=False,
        run_paired_before_after=False,
        wave3d_enabled=False,
        verify_zero_ulp_off=False,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "mat_leak_chk",
    )
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    r_c = w3d_run.run_single_family_arm_wave3d(
        "F1",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits={"train": tr_clean, "dev": dv_clean},
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    r_p = w3d_run.run_single_family_arm_wave3d(
        "F1",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits={"train": tr_poison, "dev": dv_poison},
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    assert r_c["epoch_trace"][0]["train_loss_a"] == r_p["epoch_trace"][0]["train_loss_a"]
    assert r_c["oos_metrics"]["oos_mse"] == r_p["oos_metrics"]["oos_mse"]
    assert r_c["oos_metrics"]["n_dev_obs"] == r_p["oos_metrics"]["n_dev_obs"]

    # Round-3 kills (`#1115 P0-01` + `#1147 P0-03`):
    # (a) Full-DEV tail `fp_mat_day = -1` returns `None` cleanly (NEVER crashes or falls through!)
    assert (
        w3d_run._resolve_fp_maturity_day(
            {
                "fp_mat_day": torch.tensor(-1, dtype=torch.int64),
                "mat_days_h4": torch.tensor([18629, 18633, 18638, 18649], dtype=torch.int64),
            },
            18627,
        )
        is None
    )
    # (b) `#1093 T6D-M-P0-02`: Reserve-intersecting (`13147->13149`) & spanning (`->14610`) -> None!
    assert (
        w3d_run._resolve_h0_maturity_day(
            {"mat_days_h4": torch.tensor([13149, 13153, 13158, 13169], dtype=torch.int64)},
            13147,
        )
        is None
    )
    assert (
        w3d_run._resolve_h0_maturity_day(
            {"mat_days_h4": torch.tensor([14610, 14614, 14619, 14630], dtype=torch.int64)},
            13147,
        )
        is None
    )
    # Verify Reserve-intersecting 2005 tail NEVER contaminates `_compute_s_train_robust_fp64`!
    s_2005 = _make_synthetic_session(13147, n_assets=8, seed=11)
    s_2005["mat_days_h4"] = torch.tensor([13149, 13153, 13158, 13169], dtype=torch.int64)
    s_2005["y_h4"][:, 0] = 999.0
    s_with_res = w3d_run._compute_s_train_robust_fp64([s_2005, *tr_clean], train_cutoff_day=17149)
    assert s_with_res == s_clean
    # (c) `#975 T6C-M-P0-06`: missing/None maturity returns `None` (NEVER fabricates +2/+6!)
    assert w3d_run._resolve_h0_maturity_day({"day_int": 17120}, 17120) is None
    assert w3d_run._resolve_fp_maturity_day({"day_int": 17120}, 17120) is None
    assert w3d_run._resolve_h0_maturity_day({"mat_day_h4_0": 17122}, 17120) == 17122
    # (d) `#1147 P0-03`: 2D `mat_days_h4` with row 0 = -1 and row 1 = 19723 MUST raise!
    with pytest.raises(w3d_run.Wave3DSealError, match="INVALID_H_O2O_MATURITY_DAY"):
        w3d_run._resolve_h0_maturity_day(
            {
                "mat_days_h4": torch.tensor(
                    [[-1, 17126, 17131, 17142], [19723, 19723, 19723, 19723]]
                )
            },
            17120,
        )


def test_11_kill_seals_v15b_tamper_f2_eval_idempotence_and_synthetic_cli(tmp_path: Path) -> None:
    """Permanent kills for `Neon P0-02/P0-06` & `Carbon P0-04/P0-07`."""
    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    # 1. Extra split keys (`eval`, `mode_b`, `reserve`) rejected fail-closed!
    with pytest.raises(w3d_run.Wave3DSealError, match="ILLEGAL_SPLIT_KEYS"):
        w3d_run.validate_wave3d_mode_a_splits(
            {
                "train": [{"day_int": 17100}],
                "dev": [{"day_int": 17540}],
                "mode_b": [{"day_int": 19723}],
            }
        )

    # 2. Delimiter-obfuscated / URL-encoded / null-byte banned sources & scalar string rejected!
    for bad in (
        "scaler-train.json",
        "us-mode-b-2024.parquet",
        "intraday_traj_v2.npy",
        "rescued_prices.parquet",
        "sector_taxonomy.csv",
        "static-gics-map.json",
        "v15/%2e%2e/clean.parquet",
        "clean\x00.parquet",
        "%EF%BD%93caler_train.json",
        "a/%EF%BC%8E%EF%BC%8E/x.npy",
        "scaler\u200b_train.json",
        "%20",
        " %20 ",
    ):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run.validate_source_names_fail_closed([bad])
    with pytest.raises(w3d_run.Wave3DSealError, match="SOURCE_NAMES_MUST_BE_SEQUENCE"):
        w3d_run.validate_source_names_fail_closed("sealed_v15_mode_a_us")  # type: ignore[arg-type]

    # Non-monotonic `cal_stage2`/`cal_rl` rejected (`#1147 P0-03`)!
    with pytest.raises(w3d_run.Wave3DSealError, match="CAL_STAGE2_DAYS_NOT_STRICTLY_INCREASING"):
        w3d_run.validate_wave3d_mode_a_splits(
            {
                "train": [{"day_int": 17100}],
                "dev": [{"day_int": 17540}],
                "cal_stage2": [{"day_int": 17500}, {"day_int": 17400}],
            }
        )

    # 3. `np.int64` OK; `MIN_VALID_EPOCH_DAY`, `MaskedArray`, `u64`, `fp16`, `object`, `longdouble`!
    assert w3d_run.validate_epoch_day_sealed(np.int64(17120), role="train") == 17120
    with pytest.raises(w3d_run.Wave3DSealError, match="PRE_DS1_EPOCH_DAY_VIOLATION"):
        w3d_run.validate_epoch_day_sealed(-20000, role="train")
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run.validate_epoch_day_sealed(np.ma.array(17120, mask=False), role="train")
    with pytest.raises(w3d_run.Wave3DSealError, match="UNSIGNED_INT64_OVERFLOW"):
        w3d_run.validate_epoch_day_sealed(np.uint64((1 << 64) - 1), role="train")
    for bad_payload, pat in (
        ({"day_int": 17100, "prices": torch.zeros((4, 16), dtype=torch.float16)}, "1934"),
        ({"day_int": 17100, "prices": np.array([1.0], dtype=object)}, "OBJECT_DTYPE"),
        ({"day_int": 17100, "prices": np.array([1.0], dtype=np.longdouble)}, "1934"),
        ({"day_int": 17100, "extra": [np.ma.array(1.0, mask=True)]}, "MASKED_ARRAY"),
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match=pat):
            w3d_run.validate_wave3d_mode_a_splits(
                {"train": [bad_payload], "dev": [{"day_int": 17540}]}
            )

    # 4. `T04-P0-01` & `#1115 P0-02`: strict Tensor/ndarray 1D shape/dtype checks (NO silent drop!)
    for bad_mask in (
        torch.tensor([1.0, float("nan"), 0.0, 1.0]),
        np.array([1.0, float("nan"), 0.0, 1.0], dtype=np.float32),
        torch.ones((4, 1), dtype=torch.bool),
        torch.ones((3,), dtype=torch.bool),
        [True, False, True, True],
    ):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run._extract_valid_mask_1d({"valid_mask": bad_mask}, 4, torch.device("cpu"), torch)
    assert bool(
        torch.equal(
            w3d_run._extract_valid_mask_1d(
                {"valid_mask": np.array([True, False, True, False], dtype=bool)},
                4,
                torch.device("cpu"),
                torch,
            ),
            torch.tensor([True, False, True, False], dtype=torch.bool),
        )
    )
    for bad_fm8 in (
        torch.tensor([17.0, 18.7, float("nan"), 17.0]),
        np.array([17.0, 18.0, 17.0, 17.0], dtype=np.float32),
        torch.full((4, 1), 17, dtype=torch.int64),
        torch.full((2,), 17, dtype=torch.int64),
        [17, 17, 17, 17],
    ):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run._extract_fm8_ids_1d(
                {"fm8_partition_ids": bad_fm8}, 4, torch.device("cpu"), torch
            )
    assert bool(
        torch.equal(
            w3d_run._extract_fm8_ids_1d(
                {"fm8_partition_ids": np.array([17, 22, 17, 22], dtype=np.int64)},
                4,
                torch.device("cpu"),
                torch,
            ),
            torch.tensor([17, 22, 17, 22], dtype=torch.int64),
        )
    )

    # 5. `v15b_slab` enforces RTX 5050 breadth seal, requires `v15b_path`, & rejects 1-byte tamper!
    with pytest.raises(w3d_run.Wave3DSealError, match="RTX5050_DISK_BREADTH_SEAL"):
        w3d_run.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g",
            data_source="v15b_slab",
            breadth=5835,
            v15b_path=tmp_path / "x.v15b",
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="V15B_SLAB_PATH_REQUIRED"):
        w3d_run.Wave3DCampaignConfig(
            hardware_profile="rtx5050_8g", data_source="v15b_slab", breadth=64, v15b_path=None
        )
    slab_p = tmp_path / "tamper.v15b"
    days_s = np.arange(17120, 17124, dtype=np.int64)
    v15b.write_v15b_slab(
        slab_p,
        provenance=v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v15.2",
            market="US",
            era="modern_recent",
            max_epoch_day=int(days_s.max()),
            breadth=64,
            actual_train_end_day=int(days_s.max()),
            storage_layout="dense",
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("sealed_v15_mode_a_us",),
        ),
        epoch_days=days_s,
        gpu_neural={"prices": np.ones((len(days_s), 64, 16), dtype=np.float32)},
        cpu_eval_tape={"open_px": np.ones((len(days_s), 64), dtype=np.float64)},
    )
    raw_b = bytearray(slab_p.read_bytes())
    raw_b[-1] ^= 0xFF
    slab_p.write_bytes(bytes(raw_b))
    cfg_tamp = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        data_source="v15b_slab",
        breadth=64,
        v15b_path=slab_p,
        out_dir=tmp_path / "tamp_out",
    )
    with pytest.raises((v15b.V15BIntegrityError, v15b.V15BFormatError, w3d_run.Wave3DSealError)):
        w3d_run.load_mode_a_splits_for_wave3d(cfg_tamp)

    # 5b. Kill `#1115 P0-04`: `data_source="v15b_slab"` materializes DIRECTLY from `.v15b` (both
    # `dense` AND `active_csr`) with NONEXISTENT `sealed_root` (ZERO disk fallback!)
    days_all = np.array(
        [17120, 17121, 17122, 17123, 17124, 17540, 17541, 17542, 17543, 17544], dtype=np.int64
    )
    n_t = len(days_all)
    n_b = 64
    mat_arr = np.stack([days_all + 2, days_all + 6, days_all + 11, days_all + 22], axis=-1).astype(
        np.int64
    )
    rng_v = np.random.default_rng(77)
    dense_p = tmp_path / "mode_a_dense.v15b"
    v15b.write_v15b_slab(
        dense_p,
        provenance=v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v15.2",
            market="US",
            era="modern_recent",
            max_epoch_day=int(days_all.max()),
            breadth=n_b,
            actual_train_end_day=17124,
            storage_layout="dense",
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("sealed_v15_mode_a_us",),
        ),
        epoch_days=days_all,
        gpu_neural={
            "prices": rng_v.normal(0.0, 1.0, size=(n_t, n_b, 16)).astype(np.float32),
            "y_h4": rng_v.normal(0.0, 0.02, size=(n_t, n_b, 4)).astype(np.float32),
            "valid_h4": np.ones((n_t, n_b, 4), dtype=bool),
        },
        cpu_eval_tape={"mat_days_h4": mat_arr},
    )
    cfg_dense = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        data_source="v15b_slab",
        breadth=n_b,
        v15b_path=dense_p,
        sealed_root=tmp_path / "definitely_missing_sealed_root",
        out_dir=tmp_path / "dense_out",
    )
    sp_dense, meta_dense = w3d_run.load_mode_a_splits_for_wave3d(cfg_dense)
    assert meta_dense["data_source"] == "v15b_slab"
    assert meta_dense["v15b_receipt"]["materialized_from_v15b_slab"] is True
    assert len(sp_dense["train"]) == 5 and len(sp_dense["dev"]) == 5

    # Active-CSR `.v15b` slab materialization + breadth mismatch fail-closed!
    csr_p = tmp_path / "mode_a_csr.v15b"
    row_ptr = np.arange(0, (n_t + 1) * n_b, n_b, dtype=np.int64)
    v15b.write_v15b_slab(
        csr_p,
        provenance=v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v15.2",
            market="US",
            era="modern_recent",
            max_epoch_day=int(days_all.max()),
            breadth=n_b,
            actual_train_end_day=17124,
            storage_layout="active_csr",
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("sealed_v15_mode_a_us",),
        ),
        epoch_days=days_all,
        meta_arrays={"row_ptr": row_ptr},
        gpu_neural={
            "prices": rng_v.normal(0.0, 1.0, size=(n_t * n_b, 16)).astype(np.float32),
            "y_h4": rng_v.normal(0.0, 0.02, size=(n_t * n_b, 4)).astype(np.float32),
            "valid_h4": np.ones((n_t * n_b, 4), dtype=bool),
            "asset_ids": np.tile(np.arange(1, n_b + 1, dtype=np.int64), n_t),
        },
        cpu_eval_tape={"mat_days_h4": mat_arr},
    )
    cfg_csr = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        data_source="v15b_slab",
        breadth=n_b,
        v15b_path=csr_p,
        sealed_root=tmp_path / "definitely_missing_sealed_root",
        out_dir=tmp_path / "csr_out",
    )
    sp_csr, meta_csr = w3d_run.load_mode_a_splits_for_wave3d(cfg_csr)
    assert len(sp_csr["train"]) == 5 and len(sp_csr["dev"]) == 5
    assert meta_csr["v15b_receipt"]["storage_layout"] == "active_csr"
    with pytest.raises(w3d_run.Wave3DSealError, match="V15B_BREADTH_MISMATCH"):
        w3d_run.load_mode_a_splits_for_wave3d(
            w3d_run.Wave3DCampaignConfig(
                hardware_profile="rtx5050_8g",
                data_source="v15b_slab",
                breadth=256,
                v15b_path=dense_p,
                sealed_root=tmp_path / "definitely_missing_sealed_root",
                out_dir=tmp_path / "bad_b_out",
            )
        )

    # 6. `F2` `model.eval()` stateless idempotence (0-ULP across repeated eval calls!)
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as w3

    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=4)
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    cfg_f2 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F2",),
        breadth=8,
        hidden_dim=32,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "f2_idem",
    )
    bnd_f2 = w3d_run._build_base_family_bundle_for_wave3d(
        "F2",
        seed=42,
        cfg=cfg_f2,
        device=torch.device("cpu"),
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
        wave3d_enabled=True,
    )
    try:
        bnd_f2["model"].eval()
        with torch.no_grad():
            o_a, _ = w3._forward_standalone_wave3(
                bnd_f2["model"],
                splits["dev"][0],
                state=None,
                device=torch.device("cpu"),
                family="F2",
                active_fm8_codes=(17,),
                titans_table_cap=64,
            )
            o_b, _ = w3._forward_standalone_wave3(
                bnd_f2["model"],
                splits["dev"][0],
                state=None,
                device=torch.device("cpu"),
                family="F2",
                active_fm8_codes=(17,),
                titans_table_cap=64,
            )
        assert bool(torch.equal(o_a["hidden"], o_b["hidden"]))
    finally:
        bnd_f2["w3d_handle"].remove()

    # 7. Standalone `data_source="synthetic"` runs cleanly with `injected_splits=None`!
    cfg_syn = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        use_autosize=False,
        use_profiler=False,
        run_paired_before_after=False,
        wave3d_enabled=True,
        verify_zero_ulp_off=False,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "syn_cli",
    )
    rep_syn = w3d_run.run_wave3d_mastery_campaign(cfg_syn)
    assert rep_syn["campaign_integrity_pass"] is True
    assert rep_syn["data_meta"]["data_source"] == "synthetic"


@settings(derandomize=True, database=None, max_examples=30, deadline=None)
@given(
    day=st.integers(min_value=-25000, max_value=25000),
    base_lr=st.floats(min_value=1e-6, max_value=1e-2, allow_nan=False, allow_infinity=False),
    wd=st.floats(min_value=0.0, max_value=0.1, allow_nan=False, allow_infinity=False),
    m_scale=st.floats(min_value=1.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    fam=st.sampled_from(w3d_run.CANONICAL_FAMILIES),
)
def test_12_hypothesis_deterministic_seals_and_as6_08_properties(
    day: int, base_lr: float, wd: float, m_scale: float, fam: str
) -> None:
    """Deterministic `Hypothesis` suite: Mode-A seals + LIVE productive `AS6-08` classifier."""
    legal_train = (w3d_run.MIN_VALID_EPOCH_DAY <= day <= w3d_run.MODE_A_TRAIN_MAX_DAY) and not (
        w3d_run.RESERVE_2006_START_DAY <= day <= w3d_run.RESERVE_2009_END_DAY
    )
    if legal_train:
        assert w3d_run.validate_epoch_day_sealed(day, role="train") == day
    else:
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run.validate_epoch_day_sealed(day, role="train")

    # Exercise productive `_classify_generic_as6_08_groups` + `verify_optimizer_as6_08_invariants`!
    p2d = torch.nn.Parameter(torch.ones(4, 4))
    p3d = torch.nn.Parameter(torch.ones(2, 4, 4))
    p_mem = torch.nn.Parameter(torch.ones(4, 4))
    p_rg = torch.nn.Parameter(torch.ones(4, 4))
    p_fc1 = torch.nn.Parameter(torch.ones(4, 4))
    p_rin = torch.nn.Parameter(torch.ones(4, 4))
    p_bias = torch.nn.Parameter(torch.ones(4))
    named = [
        ("trunk.w_hidden.weight", p2d),
        ("experts.w3d", p3d),
        ("memory_bank.q_proj.weight", p_mem),
        ("memory_bank.router_asset_gates.weight", p_rg),
        ("enc_tabm_skip.fc1.weight", p_fc1),
        ("enc_tabm_skip.r_in", p_rin),
        ("trunk.bias", p_bias),
    ]
    seen: set[int] = set()
    groups = w3d_run._classify_generic_as6_08_groups(
        named,
        seen_ids=seen,
        base_lr=base_lr,
        weight_decay=wd,
        muon_lr_scale=m_scale,
        family=fam,
    )
    by_name = {g["name"]: {id(p) for p in g["params"]} for g in groups}
    assert id(p2d) in by_name["base_muon_2d"]
    assert id(p_fc1) in by_name["base_muon_2d"]
    assert (id(p3d) in by_name["base_muon_2d"]) == (fam not in ("F4", "F5"))
    assert id(p_mem) in by_name["base_adamw_decay"]
    assert id(p_rg) in by_name["base_adamw_decay"]
    assert id(p_rin) in by_name["base_adamw_no_decay"]
    assert id(p_bias) in by_name["base_adamw_no_decay"]

    fake_opt = type("_Opt", (), {"param_groups": groups})()
    rec = w3d_run.verify_optimizer_as6_08_invariants(
        fake_opt,
        expected_trainable_ids=seen,
        base_lr=base_lr,
        weight_decay=wd,
        muon_lr_scale=m_scale,
        optimizer_kind="sf_muon_pe_k5",
        family=fam,
    )
    assert rec["bijection_ok"] is True and rec["as6_08_ok"] is True
    assert rec["as6_08_max_product_err"] <= 1e-12


def test_13_kill_neon_r2_p0_01_f1_masked_nan_backward_and_profiler_code(tmp_path: Path) -> None:
    """Kill `#1147 P0-01` & Turn-07 `P1-05` (+inf pre-clamp) + `P0-04` (pre-backbone mask)."""
    splits = _make_synthetic_mode_a_splits(n_assets=8, n_train=8, n_dev=8)
    # Inject routine delisted/missing masked NaN AND valid `+inf` target in train[0] & dev[0]!
    splits["train"][0]["y_h4"][0, 0] = float("nan")
    splits["train"][0]["valid_h4"][0, 0] = False
    splits["train"][0]["y_h4"][1, 0] = float("inf")
    splits["train"][0]["valid_h4"][1, 0] = True
    splits["dev"][0]["y_h4"][0, 0] = float("nan")
    splits["dev"][0]["valid_h4"][0, 0] = False

    cfg = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        grad_accum_steps=2,
        optimizer="adamw",
        use_autosize=False,
        use_profiler=True,
        run_paired_before_after=False,
        wave3d_enabled=True,
        verify_zero_ulp_off=False,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "f1_masked_nan",
    )
    rep = w3d_run.run_wave3d_mastery_campaign(cfg, injected_splits=splits)
    assert rep["campaign_integrity_pass"] is True
    assert rep["integrity_failures"] == []
    arm = rep["runs"][0]["after_wave3d"]
    assert arm["profiler_summary"]["anomalies_by_code"].get("NON_FINITE_TENSOR", 0) == 0
    assert arm["profiler_summary"]["anomalies_by_code"].get("NON_FINITE_LOSS", 0) == 0
    assert math.isfinite(float(arm["oos_metrics"]["oos_mse"]))

    # Verify `+inf` target with `valid_h4=True` is EXCLUDED pre-clamp (bit-exact vs `valid=False`)
    splits_ref = _make_synthetic_mode_a_splits(n_assets=8, n_train=8, n_dev=8)
    splits_ref["train"][0]["y_h4"][0, 0] = float("nan")
    splits_ref["train"][0]["valid_h4"][0, 0] = False
    splits_ref["train"][0]["y_h4"][1, 0] = 0.0
    splits_ref["train"][0]["valid_h4"][1, 0] = False
    splits_ref["dev"][0]["y_h4"][0, 0] = float("nan")
    splits_ref["dev"][0]["valid_h4"][0, 0] = False
    rep_ref = w3d_run.run_wave3d_mastery_campaign(
        dataclasses.replace(cfg, out_dir=tmp_path / "f1_inf_ref"), injected_splits=splits_ref
    )
    assert (
        rep["runs"][0]["after_wave3d"]["epoch_trace"][0]["train_loss_a"]
        == rep_ref["runs"][0]["after_wave3d"]["epoch_trace"][0]["train_loss_a"]
    )


def test_14_turn07_kills_maturity_slab_geom_seals_masks_pairing_sharpe_hac_brier(
    tmp_path: Path,
) -> None:
    """Permanent kills for Turn-07 `P0-01..06` + `P1-01..02`."""
    from collections import UserList, deque

    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    # --- P0-01: Per-asset 1-D maturity vector (`mat_day_h4_0` / `fp_mat_day`), scalar H4, cutoffs
    s0 = _make_synthetic_session(17120, n_assets=8, seed=11)
    s0.pop("mat_days_h4")
    s0["mat_day_h4_0"] = torch.tensor([17122, 17540, 17122, 17122, 17122, 17122, 17122, 17122])
    assert w3d_run._resolve_h0_maturity_day(s0, 17120) == 17540
    # Reserve or 19723 in later asset -> censored to None
    s0_res = dict(
        s0, mat_day_h4_0=torch.tensor([13148, 13149, 13148, 13148, 13148, 13148, 13148, 13148])
    )
    assert w3d_run._resolve_h0_maturity_day(s0_res, 13146) is None
    s0_mb = dict(
        s0, mat_day_h4_0=torch.tensor([17122, 19723, 17122, 17122, 17122, 17122, 17122, 17122])
    )
    assert w3d_run._resolve_h0_maturity_day(s0_mb, 17120) is None
    # Scalar `mat_days_h4=17122` has NO FP horizon column (matches `[17122]`)!
    assert w3d_run._resolve_h0_maturity_day({"mat_days_h4": 17122}, 17120) == 17122
    assert w3d_run._resolve_fp_maturity_day({"mat_days_h4": 17122}, 17120) is None
    assert w3d_run._resolve_fp_maturity_day({"mat_days_h4": torch.tensor([17122])}, 17120) is None
    # Manual cutoffs exceeding Mode-A seals fail closed!
    sp_ok = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=6)
    with pytest.raises(w3d_run.Wave3DSealError, match="TRAIN_WINDOW_SEAL_VIOLATION"):
        w3d_run._compute_s_train_robust_fp64(sp_ok["train"], train_cutoff_day=17150)
    with pytest.raises(w3d_run.Wave3DSealError, match="EVAL_SEAL_VIOLATION"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            sp_ok["dev"],
            [np.zeros(8) for _ in sp_ok["dev"]],
            [np.tile(np.linspace(-0.04, 0.04, 9), (8, 1)) for _ in sp_ok["dev"]],
            dev_cutoff_day=18628,
        )

    # --- P0-02: CSR `row_ptr` bounds (`0 < diff <= B`), dense breadth, layout, uint64, masked slab
    class _FakeSlab:
        def __init__(self, prov: Any, arrs: dict[str, Any]) -> None:
            self.provenance = prov
            self._arrs = arrs

        def keys(self) -> tuple[str, ...]:
            return tuple(self._arrs.keys())

        def array(self, k: str) -> Any:
            return self._arrs[k]

    def _mk_prov(layout: str = "active_csr", breadth: int = 64) -> Any:
        return v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v15.2",
            market="US",
            era="modern_recent",
            max_epoch_day=17543,
            breadth=breadth,
            actual_train_end_day=17123,
            storage_layout=layout,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("sealed_v15_mode_a_us",),
        )

    cfg_b64 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        data_source="v15b_slab",
        breadth=64,
        v15b_path=tmp_path / "dummy.v15b",
        out_dir=tmp_path / "slab_geom",
    )
    days4 = np.array([17120, 17123, 17540, 17543], dtype=np.int64)
    mat4 = np.stack([days4 + 2, days4 + 6, days4 + 11, days4 + 22], axis=-1).astype(np.int64)
    base_csr = {
        "day_int": days4,
        "row_ptr": np.array([0, 64, 129, 192, 256], dtype=np.int64),  # seg 1 has 65 > B=64!
        "asset_ids": np.tile(np.arange(1, 65, dtype=np.int64), 4),
        "prices": np.ones((256, 16), dtype=np.float32),
        "y_h4": np.ones((256, 4), dtype=np.float32) * 0.01,
        "valid_h4": np.ones((256, 4), dtype=bool),
        "mat_days_h4": mat4,
    }
    for bad_prov, bad_arrs, pat in (
        (_mk_prov("active_csr"), base_csr, "V15B_CSR_ROW_PTR_BOUNDS_VIOLATION"),
        (
            _mk_prov("active_csr"),
            {**base_csr, "row_ptr": np.array([0.0, 64.0, 128.0, 192.0, 256.0])},
            "V15B_META_NON_INTEGER_DTYPE",
        ),
        (
            _mk_prov("active_csr"),
            {**base_csr, "row_ptr": np.array([[0, 64, 128, 192, 256]], dtype=np.int64)},
            "V15B_META_MUST_BE_1D",
        ),
        (_mk_prov("weird_layout"), base_csr, "V15B_UNKNOWN_STORAGE_LAYOUT"),
        (
            _mk_prov("dense"),
            {
                "day_int": days4,
                "prices": np.ones((4, 65, 16), dtype=np.float32),  # 65 != breadth 64!
                "y_h4": np.ones((4, 65, 4), dtype=np.float32),
                "valid_h4": np.ones((4, 65, 4), dtype=bool),
                "mat_days_h4": mat4,
            },
            "V15B_DENSE_BREADTH_MISMATCH",
        ),
        (
            _mk_prov("dense"),
            {
                "day_int": np.array([17120, 17123, 17540, (1 << 64) - 1], dtype=np.uint64),
                "prices": np.ones((4, 64, 16), dtype=np.float32),
                "y_h4": np.ones((4, 64, 4), dtype=np.float32),
                "valid_h4": np.ones((4, 64, 4), dtype=bool),
                "mat_days_h4": mat4,
            },
            "UNSIGNED_INT64_OVERFLOW",
        ),
        (
            _mk_prov("dense"),
            {
                "day_int": days4,
                "prices": np.ma.array(np.ones((4, 64, 16), dtype=np.float32), mask=False),
                "y_h4": np.ones((4, 64, 4), dtype=np.float32),
                "valid_h4": np.ones((4, 64, 4), dtype=bool),
                "mat_days_h4": mat4,
            },
            "MASKED_ARRAY_FORBIDDEN",
        ),
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match=pat):
            w3d_run._materialize_mode_a_splits_from_v15b_slab(
                _FakeSlab(bad_prov, bad_arrs),
                cfg_b64,
                v15b_receipt={},
                np_mod=np,
                torch_mod=torch,
            )

    # --- P0-04 A: active_mask=False*64 with NO valid_mask MUST NOT resurrect 64 assets!
    days_m = np.array([17120, 17121, 17122, 17123, 17540, 17541, 17542, 17543], dtype=np.int64)
    mat_m = np.stack([days_m + 2, days_m + 6, days_m + 11, days_m + 22], axis=-1).astype(np.int64)
    active_m = np.ones((len(days_m), 64), dtype=bool)
    active_m[-1, :] = False  # final DEV session all inactive!
    sp_nores, _ = w3d_run._materialize_mode_a_splits_from_v15b_slab(
        _FakeSlab(
            _mk_prov("dense"),
            {
                "day_int": days_m,
                "prices": np.ones((len(days_m), 64, 16), dtype=np.float32),
                "y_h4": np.ones((len(days_m), 64, 4), dtype=np.float32) * 0.01,
                "valid_h4": np.ones((len(days_m), 64, 4), dtype=bool),
                "active_mask": active_m,
                "mat_days_h4": mat_m,
            },
        ),
        cfg_b64,
        v15b_receipt={},
        np_mod=np,
        torch_mod=torch,
    )
    assert not bool(sp_nores["dev"][-1]["valid_mask"].any().item())
    assert not bool(
        w3d_run._extract_valid_mask_1d(
            {
                "valid_mask": torch.ones(4, dtype=torch.bool),
                "active_mask": torch.zeros(4, dtype=torch.bool),
            },
            4,
            torch.device("cpu"),
            torch,
        )
        .any()
        .item()
    )

    # --- P0-03: deque, UserList, MaskedArray subclass, np.ma.masked, structured dtype, AMEX, etc.
    class _SubMA(np.ma.MaskedArray):
        pass

    for bad_src in ("AMEX_daily.parquet", "intraday__traj__v2.npy", "%FF_bad.parquet"):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run.validate_source_names_fail_closed([bad_src])
    for bad_obj in (
        deque([np.array([1.0], dtype=object)]),
        UserList([np.ma.array([1.0], mask=[True])]),
        [_SubMA([1.0], mask=[False])],
        [np.ma.masked],
        np.zeros(2, dtype=np.dtype([("a", "f4"), ("b", "i4")])),
    ):
        with pytest.raises(w3d_run.Wave3DSealError):
            w3d_run.validate_wave3d_mode_a_splits(
                {"train": [{"day_int": 17100, "extra": bad_obj}], "dev": [{"day_int": 17540}]}
            )

    # --- P0-04 B: `valid_h4` `(8,4,1)` rejected & F1..F4 adapter rejects bad mask BEFORE orig_fwd!
    s_bad_vh = _make_synthetic_session(17120, n_assets=8, seed=11)
    s_bad_vh["valid_h4"] = torch.ones((8, 4, 1), dtype=torch.bool)
    with pytest.raises(w3d_run.Wave3DSealError, match="GEOMETRY_MISMATCH"):
        w3d_run.validate_wave3d_mode_a_splits(
            {"train": [s_bad_vh], "dev": [_make_synthetic_session(17540, n_assets=8, seed=44)]}
        )

    class _SpyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward_session(self, batch: dict[str, Any], *a: Any, **kw: Any) -> dict[str, Any]:
            self.calls += 1
            return {"hidden": torch.zeros((8, 32))}

    spy_m = _SpyBackbone()
    cfg_f1 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        breadth=8,
        hidden_dim=32,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "pre_fwd_mask",
    )
    h_spy = w3d_run.attach_wave3d_standalone_core(
        spy_m,
        "F1",
        cfg=cfg_f1,
        hidden_dim=32,
        ch_a_dim=15,
        active_fm8_codes=(17,),
        device=torch.device("cpu"),
        wave3d_enabled=True,
    )
    try:
        bad_batch = _make_synthetic_session(17540, n_assets=8, seed=44)
        bad_batch["valid_mask"] = torch.ones((8, 1), dtype=torch.bool)  # wrong ndim!
        with pytest.raises(w3d_run.Wave3DSealError, match="VALID_MASK_INVALID_SHAPE"):
            spy_m.forward_session(bad_batch)
        assert spy_m.calls == 0  # Backbone NEVER called or mutated before rejection!
    finally:
        h_spy.remove()

    # --- P0-05: NaN quantile on eligible asset FAILS CLOSED (no BEFORE/AFTER winner inversion!)
    dev4 = [_make_synthetic_session(17540 + i, n_assets=4, seed=44 + i) for i in range(4)]
    p_good = [np.zeros(4, dtype=np.float64) for _ in dev4]
    q_bad = [np.tile(np.linspace(-0.04, 0.04, 9), (4, 1)) for _ in dev4]
    q_bad[0][0, 0] = float("nan")
    with pytest.raises(w3d_run.Wave3DSealError, match="NON_FINITE_ELIGIBLE_PREDICTION"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dev4, p_good, q_bad, s_train=0.02, dev_cutoff_day=17550
        )
    # Also reject mismatched daily_mse lengths, mismatched n_obs, and mismatched eval_panel_sha256!
    base_m = {
        "oos_mse": 0.01,
        "oos_rank_ic": 0.1,
        "oos_r2": 0.05,
        "oos_brier3": 0.3,
        "oos_crps": 0.02,
        "oos_sr": 1.0,
        "eval_panel_sha256": "a" * 64,
        "daily_days_series": [17540, 17541, 17542, 17543],
        "daily_mse_series": [0.01, 0.01, 0.01, 0.01],
        "daily_n_obs_series": [4, 4, 4, 4],
    }
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_OBSERVATION_SET_MISMATCH"):
        w3d_run.compute_paired_before_after_delta(base_m, {**base_m, "eval_panel_sha256": "b" * 64})
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_SERIES_LENGTH_MISMATCH"):
        w3d_run.compute_paired_before_after_delta(
            {
                k: v
                for k, v in base_m.items()
                if k != "eval_panel_sha256" and k != "daily_days_series"
            },
            {
                **{
                    k: v
                    for k, v in base_m.items()
                    if k != "eval_panel_sha256" and k != "daily_days_series"
                },
                "daily_mse_series": [0.01, 0.01, 0.01],
            },
        )

    # --- P0-06: Sharpe weights strictly ex-ante (flipping asset 0 future validity keeps asset 1 w!)
    dev_sr_a = [_make_synthetic_session(17540 + i, n_assets=3, seed=50 + i) for i in range(4)]
    dev_sr_b = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in dev_sr_a
    ]
    for s_a, s_b in zip(dev_sr_a, dev_sr_b, strict=True):
        s_a["y_h4"][:, 0] = torch.tensor([0.0, 0.10, 0.0], dtype=torch.float32)
        s_b["y_h4"][:, 0] = torch.tensor([0.0, 0.10, 0.0], dtype=torch.float32)
        s_a["valid_h4"][:, 0] = torch.tensor([True, True, True], dtype=torch.bool)
        s_b["valid_h4"][:, 0] = torch.tensor([False, True, True], dtype=torch.bool)
    preds_sr = [np.array([0.03, 0.0, -0.01], dtype=np.float64) for _ in dev_sr_a]
    preds_sr[1] = np.array([0.04, 0.0, -0.01], dtype=np.float64)  # ensure std > 0
    q9_sr = [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in dev_sr_a]
    sr_a = w3d_run.evaluate_oos_validation_metrics_fp64(
        dev_sr_a, preds_sr, q9_sr, s_train=0.02, dev_cutoff_day=17550
    )["oos_sr"]
    sr_b = w3d_run.evaluate_oos_validation_metrics_fp64(
        dev_sr_b, preds_sr, q9_sr, s_train=0.02, dev_cutoff_day=17550
    )["oos_sr"]
    assert abs(sr_a - sr_b) < 1e-12

    # --- P1-01: Exact weighted NW-HAC witness (`-10.5492499104`, NOT `-525.03`) + zero-var flag
    dm_b = {
        "oos_mse": 0.01,
        "oos_rank_ic": 0.1,
        "oos_r2": 0.05,
        "oos_brier3": 0.3,
        "oos_crps": 0.02,
        "oos_sr": 1.0,
        "daily_mse_series": [0.010, 0.010, 0.010, 0.010],
        "daily_n_obs_series": [64, 128, 64, 128],
    }
    dm_a = {
        **dm_b,
        "oos_mse": 0.0086633333,
        "daily_mse_series": [0.008, 0.009, 0.008, 0.00899],
    }
    res_hac = w3d_run.compute_paired_before_after_delta(dm_b, dm_a)
    assert abs(float(res_hac["daily_mse_paired_t_stat_hac_nw2"]) - (-10.5492499104)) < 1e-7
    dm_const = {**dm_b, "oos_mse": 0.005, "daily_mse_series": [0.005, 0.005, 0.005, 0.005]}
    res_zvar = w3d_run.compute_paired_before_after_delta(dm_b, dm_const)
    assert res_zvar["paired_t_iid_degenerate_zero_var"] is True
    assert res_zvar["daily_mse_paired_t_stat"] is None
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_OBS_WEIGHTS_NEGATIVE"):
        w3d_run.compute_paired_before_after_delta(
            {**dm_b, "daily_n_obs_series": [64, -1, 64, 128]},
            {**dm_a, "daily_n_obs_series": [64, -1, 64, 128]},
        )

    # --- P1-02: Coherent tied-boundary Brier3 (`0.0002`, NOT `1.9602`)!
    b3_hi = w3d_run._compute_brier3_from_quantiles_fp64(
        np.array([0.005]), np.full((1, 9), 0.005), flat_band=0.005, np_mod=np
    )
    b3_lo = w3d_run._compute_brier3_from_quantiles_fp64(
        np.array([-0.005]), np.full((1, 9), -0.005), flat_band=0.005, np_mod=np
    )
    assert abs(b3_hi - 0.0002) < 1e-12 and abs(b3_lo - 0.0002) < 1e-12


def test_15_turn07_kills_integrity_syncs_waves_pinning_off_bits_as6_nan_sdp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Permanent kills for Turn-07 `P0-07..09` + `P1-03..06`."""
    # --- P0-07 & P1-06: Integrity gate rejects empty, missing arm, 0-updates, & `code=None`!
    cfg_ig = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1", "F5"),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "ig_chk",
    )
    assert "EMPTY_CAMPAIGN_RUNS" in w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [])
    bad_arm = {
        "optimizer_receipt": {"bijection_ok": True, "as6_08_ok": True},
        "training_receipt": {
            "total_active_sessions": 0,
            "total_backward_calls": 0,
            "total_optimizer_steps": 0,
            "w3d_fwd_calls": 0,
            "f5_tabm_train_steps": 0,
            "f5_tabm_dev_steps": 0,
        },
        "epoch_trace": [
            {
                "epoch": 1,
                "train_active_sessions": 0,
                "train_backward_calls": 0,
                "train_optimizer_steps": 0,
                "train_loss_a": 0.0,
                "train_loss_b": 0.0,
                "train_loss_fp": 0.0,
            }
        ],
        "oos_metrics": {
            "n_dev_obs": 8,
            "eval_panel_sha256": "a" * 64,
            "oos_mse": 0.01,
            "oos_rank_ic": 0.1,
            "oos_r2": 0.05,
            "oos_brier3": 0.3,
            "oos_crps": 0.02,
            "oos_sr": 0.5,
        },
        "profiler_summary": {"anomalies": [{"code": None, "kind": "NON_FINITE_TENSOR"}]},
    }
    ig_fails = w3d_run.evaluate_campaign_integrity_failures(
        cfg_ig,
        [
            {
                "family": "F5",
                "seed": 42,
                "zero_ulp_off_receipt": {
                    "zero_ulp_off_verified": True,
                    "zero_rng_drift_verified": True,
                    "zero_state_mutation_verified": True,
                    "reversible_remove_0ulp_verified": True,
                },
                "before_baseline": bad_arm,
                "after_wave3d": bad_arm,
                "paired_delta_after_minus_before": {"delta_oos_mse": 0.0},
            }
        ],
    )
    assert any("NO_EFFECTIVE_TRAINING_UPDATES" in f for f in ig_fails)
    assert any("F5_TABM_NOT_CONSUMED" in f for f in ig_fails)
    assert any("CRITICAL_ANOMALY_NON_FINITE_TENSOR" in f for f in ig_fails)
    assert any("F1/s42:MISSING_REQUESTED_RUN" in f for f in ig_fails)
    # Zero matured TRAIN sessions fails closed in `_compute_s_train_robust_fp64`!
    tr_nomat = [_make_synthetic_session(17120, n_assets=8, seed=11)]
    tr_nomat[0].pop("mat_days_h4")
    with pytest.raises(w3d_run.Wave3DSealError, match="NO_MATURED_TRAIN_OBSERVATIONS"):
        w3d_run._compute_s_train_robust_fp64(tr_nomat, train_cutoff_day=17120)

    # --- P0-08: AST proves ZERO `.cpu()`/`.numpy()`/`.item()` inside train/dev session loops!
    src_text = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3d_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    run_arm_fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_single_family_arm_wave3d"
    )
    loop_syncs: list[tuple[int, str]] = []
    for node in ast.walk(run_arm_fn):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple):
            t_names = [e.id for e in node.target.elts if isinstance(e, ast.Name)]
            if "s_t_cpu" in t_names or "s_d_cpu" in t_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in ("cpu", "numpy", "item"):
                        loop_syncs.append((sub.lineno, sub.attr))
    assert loop_syncs == [], f"Hot-loop host syncs found: {loop_syncs}"

    # --- P0-09: AutoSize waves enforced, `capacity_feasible=False` rejected, 2x GPU splits cuda:0/1
    cfg_2x = w3d_run.Wave3DCampaignConfig(
        hardware_profile="g4_2x_pro6000_192g",
        families=w3d_run.CANONICAL_FAMILIES,
        breadth=64,
        mps_workers=5,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "waves_2x",
    )
    fake_bundle_infeas = {
        "plans_by_family": {
            f: {"capacity_feasible": (f != "F3"), "single_worker_peak_vram_gib": 20.0}
            for f in w3d_run.CANONICAL_FAMILIES
        },
        "heterogeneous_wave_pack": {
            "all_waves_within_90pct_cap": True,
            "per_gpu_ceiling_gib": 84.0,
            "waves": [
                {
                    "wave_index": 1,
                    "gpus": [{"gpu_index": 0, "families": ["F1", "F2", "F3"], "used_gib": 60.0}],
                },
                {
                    "wave_index": 2,
                    "gpus": [{"gpu_index": 0, "families": ["F4", "F5"], "used_gib": 40.0}],
                },
            ],
        },
    }
    with pytest.raises(w3d_run.Wave3DSealError, match="AUTOSIZE_CAPACITY_INFEASIBLE"):
        w3d_run.plan_wave3d_execution_waves(
            cfg_2x, fake_bundle_infeas, device=torch.device("cpu"), torch_mod=torch
        )

    fake_bundle_2w = {
        "plans_by_family": {
            f: {"capacity_feasible": True, "single_worker_peak_vram_gib": 20.0}
            for f in w3d_run.CANONICAL_FAMILIES
        },
        "heterogeneous_wave_pack": {
            "all_waves_within_90pct_cap": True,
            "per_gpu_ceiling_gib": 84.0,
            "waves": [
                {
                    "wave_index": 1,
                    "gpus": [
                        {"gpu_index": 0, "families": ["F1", "F2"], "used_gib": 40.0},
                        {"gpu_index": 1, "families": ["F3"], "used_gib": 20.0},
                    ],
                },
                {
                    "wave_index": 2,
                    "gpus": [{"gpu_index": 1, "families": ["F4", "F5"], "used_gib": 40.0}],
                },
            ],
        },
    }
    fake_cuda = type(
        "_FakeTorch",
        (),
        {
            "cuda": type(
                "_C",
                (),
                {
                    "is_available": staticmethod(lambda: True),
                    "device_count": staticmethod(lambda: 2),
                    "get_device_capability": staticmethod(lambda _d=0: (12, 0)),
                },
            )
        },
    )()
    waves_2gpu = w3d_run.plan_wave3d_execution_waves(
        cfg_2x, fake_bundle_2w, device=type("_Dev", (), {"type": "cuda"})(), torch_mod=fake_cuda
    )
    assert len(waves_2gpu) == 2
    assert len(waves_2gpu[0]) == 3 and len(waves_2gpu[1]) == 2  # NEVER 5 simultaneous!
    devs_assigned = {s["device_str"] for w in waves_2gpu for s in w}
    assert devs_assigned == {"cuda:0", "cuda:1"}

    # --- P1-03: Effective pinned SHA-256 rejection on dry-run AND pack loader!
    monkeypatch.setitem(w3d_run.WAVE3D_CERTIFIED_PACK_SHA256, "F1", "0" * 64)
    with pytest.raises(w3d_run.Wave3DSealError, match="WAVE3D_PACK_SHA256_MISMATCH"):
        w3d_run.build_pure_stdlib_dry_run_manifest(cfg_ig)
    with pytest.raises(w3d_run.Wave3DSealError, match="WAVE3D_PACK_SHA256_MISMATCH"):
        w3d_run._load_wave3d_family_module("F1")
    monkeypatch.undo()

    # --- P1-04: Bit-exact `-0.0` vs `+0.0` AND same-shape param/buffer mutation caught!
    assert not w3d_run._tensors_bit_identical(
        torch.tensor([0.0], dtype=torch.float32), torch.tensor([-0.0], dtype=torch.float32), torch
    )
    m_mut = torch.nn.Linear(4, 4)
    m_mut.register_buffer("buf_x", torch.zeros(4))
    rp, rb = w3d_run._snapshot_module_state_bits(m_mut)
    with torch.no_grad():
        m_mut.buf_x.fill_(1e-6)
    with pytest.raises(w3d_run.Wave3DSealError, match="ZERO_ULP_OFF_BUFFER_BIT_MUTATED"):
        w3d_run._assert_module_state_bit_identical(m_mut, rp, rb, label="test", torch_mod=torch)

    # --- P1-05: NaN LR / WD / muon_lr_scale rejected fail-closed!
    p_d = torch.nn.Parameter(torch.ones(4, 4))
    fake_o = type(
        "_O", (), {"param_groups": [{"params": [p_d], "lr": 1e-4, "weight_decay": 1e-2}]}
    )()
    for bad_kw in (
        {"base_lr": float("nan"), "weight_decay": 1e-2, "muon_lr_scale": 3.0},
        {"base_lr": 1e-4, "weight_decay": float("nan"), "muon_lr_scale": 3.0},
        {"base_lr": 1e-4, "weight_decay": 1e-2, "muon_lr_scale": float("nan")},
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match="AS6_08_NON_FINITE_HYPERPARAMS"):
            w3d_run.verify_optimizer_as6_08_invariants(
                fake_o, expected_trainable_ids={id(p_d)}, optimizer_kind="sf_muon_pe_k5", **bad_kw
            )

    # --- P1-06: Unconditional SDP check rejects incompatible getter even when profiler is OFF!
    class _BadCudaBe:
        enable_mem_efficient_sdp = staticmethod(lambda _v: None)
        enable_flash_sdp = staticmethod(lambda _v: None)
        enable_math_sdp = staticmethod(lambda _v: None)
        mem_efficient_sdp_enabled = staticmethod(lambda: True)  # stuck True!
        flash_sdp_enabled = staticmethod(lambda: False)
        math_sdp_enabled = staticmethod(lambda: True)

    monkeypatch.setattr(torch.backends, "cuda", _BadCudaBe(), raising=False)
    with pytest.raises(w3d_run.Wave3DSealError, match="SDP_POLICY_BREACH"):
        w3d_run.enforce_wave3d_strict_fp32_and_sdp_policy(torch, profiler=None)


def test_16_turn08_and_neon_hold_complete_regression_and_mutation_kills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Permanent kills for ALL Codex Turn-08 (`#1233`) + Neon-2 (`#1232`) defects & `G1..G6`."""
    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    # --- 1. T08-P0-01 + G5 + G6: Contradictory concurrent maturity aliases & per-asset FP aliases!
    s_con = _make_synthetic_session(17120, n_assets=8, seed=11)
    s_con["mat_days_h4"] = torch.tensor([17122, 17126, 17131, 17142], dtype=torch.int64)
    s_con["mat_day_h4_0"] = torch.tensor(
        [17122, 17540, 17122, 17122, 17122, 17122, 17122, 17122], dtype=torch.int64
    )
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_H0_MATURITY_ALIASES"):
        w3d_run._resolve_h0_maturity_day(s_con, 17120)
    # Contradictory Reserve / 19723 across H0 aliases also rejected!
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_H0_MATURITY_ALIASES"):
        w3d_run._resolve_h0_maturity_day(
            {
                "mat_days_h4": torch.tensor([17122, 17126, 17131, 17142], dtype=torch.int64),
                "mat_day_h4_0": torch.tensor([17122, 19723, 17122, 17122], dtype=torch.int64),
            },
            17120,
        )
    # Consistent concurrent H0 aliases succeed!
    assert (
        w3d_run._resolve_h0_maturity_day(
            {
                "mat_days_h4": torch.tensor([17122, 17126, 17131, 17142], dtype=torch.int64),
                "mat_day_h4_0": torch.full((8,), 17122, dtype=torch.int64),
            },
            17120,
        )
        == 17122
    )
    # Contradictory concurrent `fp_mat_day` vs `fp_mat_day_int` rejected!
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_FP_MATURITY_ALIASES"):
        w3d_run._resolve_fp_maturity_day(
            {
                "fp_mat_day": torch.tensor([17126, 17126, 17126, 17126], dtype=torch.int64),
                "fp_mat_day_int": torch.tensor([17126, 17540, 17126, 17126], dtype=torch.int64),
            },
            17120,
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_FP_MATURITY_ALIASES"):
        w3d_run._resolve_fp_maturity_day({"fp_mat_day": None, "fp_mat_day_int": 17126}, 17120)
    # G5 permanent kill: per-asset `fp_mat_day` / `fp_mat_day_int` vector checks EVERY element!
    for fp_k in ("fp_mat_day", "fp_mat_day_int"):
        assert (
            w3d_run._resolve_fp_maturity_day(
                {fp_k: torch.tensor([17122, 17540, 17122, 17122], dtype=torch.int64)}, 17120
            )
            == 17540
        )
        assert (
            w3d_run._resolve_fp_maturity_day(
                {fp_k: torch.tensor([13148, 13149, 13148, 13148], dtype=torch.int64)}, 13146
            )
            is None
        )
        assert (
            w3d_run._resolve_fp_maturity_day(
                {fp_k: torch.tensor([17122, 19723, 17122, 17122], dtype=torch.int64)}, 17120
            )
            is None
        )
        assert (
            w3d_run._resolve_fp_maturity_day(
                {fp_k: torch.tensor([17122, -1, 17122, 17122], dtype=torch.int64)}, 17120
            )
            is None
        )

    # --- 2. T08-P0-02 + N2-P1-01 + T08-P0-05 CSR `asset_ids` + G6 ---
    class _SlabBox:
        def __init__(self, prov: Any, arrs: dict[str, Any]) -> None:
            self.provenance = prov
            self._arrs = arrs

        def keys(self) -> tuple[str, ...]:
            return tuple(self._arrs.keys())

        def array(self, k: str) -> Any:
            return self._arrs[k]

    def _prov(layout: str, breadth: int, max_day: int = 17543) -> Any:
        return v15b.V15BProvenance(
            dataset_sha256="a" * 64,
            sanitizer_version="v15.2",
            market="US",
            era="modern_recent",
            max_epoch_day=max_day,
            breadth=breadth,
            actual_train_end_day=17123,
            storage_layout=layout,
            code_sha256="b" * 64,
            config_sha256="c" * 64,
            source_names=("sealed_v15_mode_a_us",),
        )

    cfg_csr64 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        data_source="v15b_slab",
        breadth=64,
        v15b_path=tmp_path / "c64.v15b",
        out_dir=tmp_path / "c64_out",
    )
    days_4 = np.array([17120, 17123, 17540, 17543], dtype=np.int64)
    flat_mat = np.full((256,), 17122, dtype=np.int64)
    flat_mat[1] = 17540  # asset 1 in session 0 leaks DEV -> MUST NOT mature at cutoff 17123!
    flat_mat[64:128] = 17125
    flat_mat[128:192] = 17542
    flat_mat[192:256] = 17545
    # CSR missing both `asset_ids` and `col_idx` fails closed!
    with pytest.raises(w3d_run.Wave3DSealError, match="V15B_CSR_MISSING_STABLE_ASSET_IDS"):
        w3d_run._materialize_mode_a_splits_from_v15b_slab(
            _SlabBox(
                _prov("active_csr", 64),
                {
                    "day_int": days_4,
                    "row_ptr": np.array([0, 64, 128, 192, 256], dtype=np.int64),
                    "prices": np.ones((256, 16), dtype=np.float32),
                    "y_h4": np.full((256, 4), 0.01, dtype=np.float32),
                    "valid_h4": np.ones((256, 4), dtype=bool),
                    "mat_days_h4": flat_mat,
                },
            ),
            cfg_csr64,
            v15b_receipt={},
            np_mod=np,
            torch_mod=torch,
        )
    # Flat CSR `mat_days_h4 (256,)` canonicalizes to `(64, 1)` -> NO matured TRAIN rows at 17123!
    with pytest.raises(w3d_run.Wave3DSealError, match="NO_MATURED_TRAIN_OBSERVATIONS"):
        w3d_run._materialize_mode_a_splits_from_v15b_slab(
            _SlabBox(
                _prov("active_csr", 64),
                {
                    "day_int": days_4,
                    "row_ptr": np.array([0, 64, 128, 192, 256], dtype=np.int64),
                    "col_idx": np.tile(np.arange(64, dtype=np.int64), 4),
                    "prices": np.ones((256, 16), dtype=np.float32),
                    "y_h4": np.full((256, 4), 0.01, dtype=np.float32),
                    "valid_h4": np.ones((256, 4), dtype=bool),
                    "mat_days_h4": flat_mat,
                },
            ),
            cfg_csr64,
            v15b_receipt={},
            np_mod=np,
            torch_mod=torch,
        )
    # Direct flat `(64,)` `mat_days_h4` in session dict rejected as ambiguous!
    with pytest.raises(w3d_run.Wave3DSealError, match="AMBIGUOUS_FLAT_MAT_DAYS_H4"):
        w3d_run._resolve_h0_maturity_day(
            {"mat_days_h4": torch.full((64,), 17122, dtype=torch.int64)}, 17120
        )
    # `[W3D-R4-NEON-P1-01]`: Valid CSR slab with `nnz_total == n_sess == 6` & `fp_eta (6, 1)`!
    days_6 = np.array([17116, 17119, 17123, 17540, 17543, 17546], dtype=np.int64)
    mat_6 = np.stack([days_6 + 2, days_6 + 6, days_6 + 11, days_6 + 22], axis=-1).astype(np.int64)
    sp_csr1, _ = w3d_run._materialize_mode_a_splits_from_v15b_slab(
        _SlabBox(
            _prov("active_csr", 64, max_day=17546),
            {
                "day_int": days_6,
                "row_ptr": np.arange(7, dtype=np.int64),
                "asset_ids": np.arange(1, 7, dtype=np.int64),
                "prices": np.ones((6, 16), dtype=np.float32),
                "y_h4": np.full((6, 4), 0.01, dtype=np.float32),
                "valid_h4": np.ones((6, 4), dtype=bool),
                "mat_days_h4": mat_6,
                "fp_eta": np.full((6, 1), 0.03, dtype=np.float32),
            },
        ),
        cfg_csr64,
        v15b_receipt={},
        np_mod=np,
        torch_mod=torch,
    )
    assert tuple(sp_csr1["train"][0]["fp_eta"].shape) == (1,)

    # --- 3. T08-P0-05: Duplicate `(day, PID, UID)`, non-canonical PID `99`, padding PID `-1` ---
    dev_dup = [_make_synthetic_session(17540 + i, n_assets=3, seed=60 + i) for i in range(3)]
    for sd in dev_dup:
        sd["asset_ids"] = torch.tensor([1, 1, 2], dtype=torch.int64)
    with pytest.raises(w3d_run.Wave3DSealError, match="DUPLICATE_ELIGIBLE_OBSERVATION_IDENTITY"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dev_dup,
            [np.array([0.03, 0.03, 0.01]) for _ in dev_dup],
            [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in dev_dup],
            s_train=0.02,
            dev_cutoff_day=17550,
        )
    # Non-canonical PID `99` rejected fail-closed!
    dev_pid99 = [_make_synthetic_session(17540 + i, n_assets=3, seed=70 + i) for i in range(2)]
    dev_pid99[0]["fm8_partition_ids"] = torch.tensor([17, 99, 17], dtype=torch.int64)
    with pytest.raises(w3d_run.Wave3DSealError, match="NON_CANONICAL_FM8_PARTITION_ID"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dev_pid99,
            [np.zeros(3) for _ in dev_pid99],
            [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in dev_pid99],
            s_train=0.02,
            dev_cutoff_day=17550,
        )
    # Padding PID `-1` excluded from observations even with `valid_mask=True`!
    dev_pad = [_make_synthetic_session(17540 + i, n_assets=3, seed=75 + i) for i in range(2)]
    for sd in dev_pad:
        sd["fm8_partition_ids"] = torch.tensor([17, -1, 22], dtype=torch.int64)
        sd["valid_mask"] = torch.ones(3, dtype=torch.bool)
        sd["active_mask"] = torch.ones(3, dtype=torch.bool)
        sd["valid_h4"] = torch.ones((3, 4), dtype=torch.bool)
    res_pad = w3d_run.evaluate_oos_validation_metrics_fp64(
        dev_pad,
        [np.array([0.01, float("nan"), -0.01]) for _ in dev_pad],  # padded row NaN ignored!
        [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in dev_pad],
        s_train=0.02,
        dev_cutoff_day=17550,
    )
    assert res_pad["n_dev_obs"] == 4  # 2 eligible assets * 2 days (padding -1 excluded!)

    # --- 4. [W3D-R4-NEON-P0-02]: Attached F5 MUST honor `active_mask=False` (0 edits to F5!) ---
    sp_f5 = _make_synthetic_mode_a_splits(n_assets=8, n_train=6, n_dev=6)
    cfg_f5 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F5",),
        breadth=8,
        hidden_dim=32,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "f5_mask_chk",
    )
    b_f5 = w3d_run._build_base_family_bundle_for_wave3d(
        "F5",
        seed=42,
        cfg=cfg_f5,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
        wave3d_enabled=True,
    )
    try:
        m_f5 = b_f5["model"]
        m_f5.eval()
        base_b = sp_f5["dev"][0]
        b_false = {**base_b, "valid_mask": torch.zeros(8, dtype=torch.bool)}
        b_false.pop("active_mask", None)
        b_act_only = {**base_b, "active_mask": torch.zeros(8, dtype=torch.bool)}
        b_act_only.pop("valid_mask", None)
        b_both = {
            **base_b,
            "valid_mask": torch.ones(8, dtype=torch.bool),
            "active_mask": torch.zeros(8, dtype=torch.bool),
        }
        b_all_true = {
            **base_b,
            "valid_mask": torch.ones(8, dtype=torch.bool),
            "active_mask": torch.ones(8, dtype=torch.bool),
        }
        with torch.no_grad():
            o_false = m_f5.forward_session(b_false)
            o_act = m_f5.forward_session(b_act_only)
            o_both = m_f5.forward_session(b_both)
            o_true = m_f5.forward_session(b_all_true)
        assert torch.equal(o_act["tabm_mu_a"], o_false["tabm_mu_a"])
        assert torch.equal(o_both["tabm_mu_a"], o_false["tabm_mu_a"])
        assert not torch.equal(o_both["tabm_mu_a"], o_true["tabm_mu_a"])
    finally:
        b_f5["w3d_handle"].remove()

    # --- 5. [W3D-R4-NEON-P0-03] + T08-P0-08: uint64 overflow, string `<U4`, 2D fm8, 0 `.item()` ---
    tr_ok = _make_synthetic_session(17120, n_assets=8, seed=11)
    dv_ok = _make_synthetic_session(17540, n_assets=8, seed=44)
    u64_big = torch.full((8,), (1 << 63) + 5, dtype=torch.uint64)
    for bad_k, bad_v, pat in (
        ("asset_ids", u64_big, "UNSIGNED_INT64_OVERFLOW"),
        ("fp_outcome", u64_big, "UNSIGNED_INT64_OVERFLOW"),
        ("mat_days_h4", u64_big.unsqueeze(1), "UNSIGNED_INT64_OVERFLOW"),
        ("asset_ids", np.array([f"A{i}" for i in range(8)], dtype="<U4"), "NON_INTEGER_DTYPE"),
        ("fm8_partition_id", torch.full((8, 2), 17, dtype=torch.int64), "GEOMETRY_MISMATCH"),
    ):
        s_mut = dict(tr_ok)
        s_mut[bad_k] = bad_v
        with pytest.raises(w3d_run.Wave3DSealError, match=pat):
            w3d_run.validate_wave3d_mode_a_splits({"train": [s_mut], "dev": [dv_ok]})
    # Hot extractor MUST reject `torch.uint64` directly (`0` transitive `.item()` syncs!)
    with pytest.raises(w3d_run.Wave3DSealError, match="FM8_UINT64_FORBIDDEN_IN_HOT_PATH"):
        w3d_run._extract_fm8_ids_1d(
            {"fm8_partition_ids": torch.full((8,), 17, dtype=torch.uint64)},
            8,
            torch.device("cpu"),
            torch,
        )
    # Pre-loop CPU preparation casts valid `torch.uint64` FM-8 to `int64` with 0 hot `.item()`!
    pre_s = w3d_run._prepare_cpu_session_for_streaming(
        {**tr_ok, "fm8_partition_ids": torch.full((8,), 17, dtype=torch.uint64)}, torch
    )
    assert pre_s["fm8_partition_ids"].dtype == torch.int64
    moved_s = w3d_run._move_session_to_device(pre_s, torch.device("cpu"), torch)
    assert w3d_run._extract_fm8_ids_1d(moved_s, 8, torch.device("cpu"), torch).dtype == torch.int64

    # --- 6. [W3D-R4-NEON-P0-04] + [W3D-R4-NEON-P1-02] (`T07M03` depth-9 kill) ---
    dv2 = [_make_synthetic_session(17540 + i, n_assets=4, seed=80 + i) for i in range(2)]
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dv2,
            [np.ma.array(np.zeros(4), mask=[True, False, False, False]), np.zeros(4)],
            [np.tile(np.linspace(-0.04, 0.04, 9), (4, 1)) for _ in dv2],
            dev_cutoff_day=17550,
        )
    tr_ma = dict(tr_ok)
    tr_ma["y_h4"] = np.ma.array(np.full((8, 4), 0.01, dtype=np.float32), mask=False)
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run._compute_s_train_robust_fp64([tr_ma], train_cutoff_day=17130)
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run.compute_paired_before_after_delta(
            {
                "oos_mse": 0.01,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": np.ma.array([0.01, 0.01], mask=[True, False]),
            },
            {
                "oos_mse": 0.01,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": [0.01, 0.01],
            },
        )
    # Depth-9 nesting kills `T07M03`!
    deep_obj: Any = 1
    for _ in range(9):
        deep_obj = [deep_obj]
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTAINER_NESTING_TOO_DEEP"):
        w3d_run.validate_wave3d_mode_a_splits(
            {"train": [{"day_int": 17100, "extra": deep_obj}], "dev": [{"day_int": 17540}]}
        )

    # --- 7. T08-P0-07 + T08-P1-06 + G3: Integrity gate catches ALL contradictory receipts! ---
    cfg_ig1 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F5",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "ig_full",
    )

    def _mk_clean_arm(arm_k: str, mse_v: float, fp_v: float | None = 0.42) -> dict[str, Any]:
        return {
            "family": "F5",
            "seed": 42,
            "arm": arm_k,
            "wave3d_enabled": arm_k == "after_wave3d",
            "optimizer_receipt": {"bijection_ok": True, "as6_08_ok": True},
            "training_receipt": {
                "total_active_sessions": 4,
                "total_backward_calls": 4,
                "total_optimizer_steps": 4,
                "w3d_fwd_calls": 0,
                "f5_tabm_train_steps": 4 if arm_k == "after_wave3d" else 0,
                "f5_tabm_dev_steps": 4 if arm_k == "after_wave3d" else 0,
            },
            "epoch_trace": [
                {
                    "epoch": 1,
                    "train_active_sessions": 4,
                    "train_backward_calls": 4,
                    "train_optimizer_steps": 4,
                    "train_loss_a": 0.1,
                    "train_loss_b": 0.1,
                    "train_loss_fp": 0.1,
                }
            ],
            "oos_metrics": {
                "n_dev_sessions": 4,
                "n_dev_obs": 32,
                "eval_panel_sha256": "a" * 64,
                "oos_mse": mse_v,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_fp_nll": fp_v,
                "oos_sr": 0.5,
            },
            "profiler_summary": {"anomalies": []},
        }

    def _mk_clean_run(fp_b: float | None = 0.42, fp_a: float | None = 0.40) -> dict[str, Any]:
        return {
            "family": "F5",
            "seed": 42,
            "zero_ulp_off_receipt": {
                "zero_ulp_off_verified": True,
                "zero_rng_drift_verified": True,
                "zero_state_mutation_verified": True,
                "reversible_remove_0ulp_verified": True,
            },
            "before_baseline": _mk_clean_arm("before_baseline", 0.010, fp_b),
            "after_wave3d": _mk_clean_arm("after_wave3d", 0.008, fp_a),
            "paired_delta_after_minus_before": {
                "delta_oos_mse": -0.002,
                "delta_oos_mse_pct": -20.0,
                "delta_oos_rank_ic": 0.0,
                "delta_oos_r2": 0.0,
                "delta_oos_brier3": 0.0,
                "delta_oos_crps": 0.0,
                "delta_oos_fp_nll": (fp_a - fp_b)
                if (fp_a is not None and fp_b is not None)
                else None,
                "delta_oos_sr": 0.0,
                "wave3d_lowered_oos_mse": True,
                "healthy_signal_quality": True,
                "wave3d_healthy_oos_improvement": True,
            },
        }

    assert w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [_mk_clean_run()]) == []
    # Legitimately unavailable FP (`None`) passes!
    assert w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [_mk_clean_run(None, None)]) == []
    # Missing arm (`G3` kill!), swapped arm label, wrong family/seed, empty delta, NaN delta/FP,
    # and `{"code": "WARN", "kind": "VRAM_CAP_EXCEEDED"}` (`T08-P1-06`) ALL fail!
    r_no_arm = _mk_clean_run()
    r_no_arm["after_wave3d"] = None
    assert any(
        "REQUIRED_ARM_MISSING" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_no_arm])
    )
    r_swap = _mk_clean_run()
    r_swap["after_wave3d"]["arm"] = "before_baseline"
    assert any(
        "ARM_LABEL_MISMATCH" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_swap])
    )
    r_bad_fs = _mk_clean_run()
    r_bad_fs["after_wave3d"]["family"] = "F1"
    r_bad_fs["after_wave3d"]["seed"] = 137
    f_fs = w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_bad_fs])
    assert any("ARM_FAMILY_MISMATCH" in f for f in f_fs) and any(
        "ARM_SEED_MISMATCH" in f for f in f_fs
    )
    r_ed = _mk_clean_run()
    r_ed["paired_delta_after_minus_before"] = {}
    assert any(
        "PAIRED_DELTA_MISSING" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_ed])
    )
    r_nd = _mk_clean_run()
    r_nd["paired_delta_after_minus_before"]["delta_oos_mse"] = float("nan")
    assert any(
        "NON_FINITE_DELTA_OOS_MSE" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_nd])
    )
    r_nfp = _mk_clean_run()
    r_nfp["after_wave3d"]["oos_metrics"]["oos_fp_nll"] = float("nan")
    assert any(
        "NON_FINITE_OOS_FP_NLL" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_nfp])
    )
    r_anom = _mk_clean_run()
    r_anom["after_wave3d"]["profiler_summary"]["anomalies"] = [
        {"code": "WARN", "kind": "VRAM_CAP_EXCEEDED"}
    ]
    assert any(
        "CRITICAL_ANOMALY_VRAM_CAP_EXCEEDED" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig1, [r_anom])
    )

    # --- 8. T08-P0-09 + G2: Aggregate VRAM budget reconciliation, NaN, dup GPU, explicit cuda:1 ---
    cfg_g4 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="g4_pro6000_96g",
        families=("F1", "F2"),
        breadth=64,
        mps_workers=2,
        data_source="synthetic",
        device="cuda:1",
        out_dir=tmp_path / "wave_budget",
    )
    fake_2g = type(
        "_FakeTorch2G",
        (),
        {
            "cuda": type(
                "_C2",
                (),
                {
                    "is_available": staticmethod(lambda: True),
                    "device_count": staticmethod(lambda: 2),
                    "get_device_capability": staticmethod(lambda _d=0: (12, 0)),
                },
            )
        },
    )()
    bundle_tight = {
        "plans_by_family": {
            "F1": {"capacity_feasible": True, "single_worker_peak_vram_gib": 37.5},
            "F2": {"capacity_feasible": True, "single_worker_peak_vram_gib": 37.5},
        },
        "heterogeneous_wave_pack": {
            "all_waves_within_90pct_cap": True,
            "per_gpu_ceiling_gib": 75.6,
            "waves": [
                {
                    "wave_index": 1,
                    "gpus": [{"gpu_index": 0, "families": ["F1", "F2"], "used_gib": 75.0}],
                }
            ],
        },
    }
    w_tight = w3d_run.plan_wave3d_execution_waves(
        cfg_g4,
        bundle_tight,
        device=type("_Dev1", (), {"type": "cuda", "index": 1})(),
        torch_mod=fake_2g,
    )
    assert len(w_tight) == 1 and len(w_tight[0]) == 2
    assert all(s["worker_vram_cap_mib"] > 0.0 for s in w_tight[0])  # kills G2 zero-budget mutant!
    assert sum(s["worker_vram_cap_mib"] for s in w_tight[0]) <= 77414.4 + 1e-6  # NEVER 88,320!
    assert {s["device_str"] for s in w_tight[0]} == {"cuda:1"}  # honors explicit `cuda:1`!
    # Duplicate GPU entries with 3 families and `mps_workers=2` consolidate & split into 2 waves!
    cfg_g4_3 = dataclasses.replace(cfg_g4, families=("F1", "F2", "F3"), device="cpu")
    bundle_dup_g = {
        "plans_by_family": {
            f: {"capacity_feasible": True, "single_worker_peak_vram_gib": 20.0}
            for f in ("F1", "F2", "F3")
        },
        "heterogeneous_wave_pack": {
            "all_waves_within_90pct_cap": True,
            "per_gpu_ceiling_gib": 75.6,
            "waves": [
                {
                    "wave_index": 1,
                    "gpus": [
                        {"gpu_index": 0, "families": ["F1", "F2"], "used_gib": 40.0},
                        {"gpu_index": 0, "families": ["F3"], "used_gib": 20.0},
                    ],
                }
            ],
        },
    }
    w_dup = w3d_run.plan_wave3d_execution_waves(
        cfg_g4_3, bundle_dup_g, device=torch.device("cpu"), torch_mod=torch
    )
    assert len(w_dup) == 2 and all(len(w) <= 2 for w in w_dup)
    assert all(sum(s["mps_pct"] for s in w) <= 100 for w in w_dup)
    # Reject `used_gib=NaN`, empty waves, and Hopper `(9, 0)` on assigned GPU!
    with pytest.raises(w3d_run.Wave3DSealError, match="WAVE_GPU_USED_GIB_INVALID"):
        w3d_run.plan_wave3d_execution_waves(
            cfg_g4,
            {
                **bundle_tight,
                "heterogeneous_wave_pack": {
                    "all_waves_within_90pct_cap": True,
                    "per_gpu_ceiling_gib": 75.6,
                    "waves": [
                        {
                            "wave_index": 1,
                            "gpus": [
                                {"gpu_index": 0, "families": ["F1", "F2"], "used_gib": float("nan")}
                            ],
                        }
                    ],
                },
            },
            device=torch.device("cpu"),
            torch_mod=torch,
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="AUTOSIZE_WAVE_PACK_EMPTY_WAVES"):
        w3d_run.plan_wave3d_execution_waves(
            cfg_g4,
            {
                **bundle_tight,
                "heterogeneous_wave_pack": {
                    "all_waves_within_90pct_cap": True,
                    "per_gpu_ceiling_gib": 75.6,
                    "waves": [],
                },
            },
            device=torch.device("cpu"),
            torch_mod=torch,
        )
    fake_hopper = type(
        "_FakeHopper",
        (),
        {
            "cuda": type(
                "_CH",
                (),
                {
                    "is_available": staticmethod(lambda: True),
                    "device_count": staticmethod(lambda: 2),
                    "get_device_capability": staticmethod(
                        lambda d=0: (12, 0) if d == 0 else (9, 0)
                    ),
                },
            )
        },
    )()
    with pytest.raises(w3d_run.Wave3DSealError, match="NON_BLACKWELL_GPU_REJECTED"):
        w3d_run.plan_wave3d_execution_waves(
            cfg_g4,
            bundle_tight,
            device=type("_Dev1", (), {"type": "cuda", "index": 1})(),
            torch_mod=fake_hopper,
        )

    # --- 9. T08-P1-01 + N2-P0-01 + T08-P1-02 + G4: Constant-diff HAC, None Markdown, sub-1e-12 ---
    for n_const, w_const in (
        (2, [64, 128]),
        (6, [10, 20, 30, 40, 50, 60]),
        (7, [1, 2, 3, 5, 7, 11, 13]),
    ):
        m_b_c = [0.10] * n_const
        m_a_c = [0.10 - 0.015625] * n_const
        res_c = w3d_run.compute_paired_before_after_delta(
            {
                "oos_mse": 0.10,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": m_b_c,
                "daily_n_obs_series": w_const,
            },
            {
                "oos_mse": 0.10 - 0.015625,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": m_a_c,
                "daily_n_obs_series": w_const,
            },
        )
        assert res_c["daily_mse_paired_t_stat"] is None
        assert res_c["daily_mse_paired_t_stat_hac_nw2"] is None
        assert res_c["paired_t_iid_degenerate_zero_var"] is True
        assert res_c["paired_t_hac_degenerate_zero_var"] is True
    # `[W3D-R4-NEON-P0-01]`: `render_wave3d_markdown_report` handles `None` & `NaN` with 0 crashes!
    md_out = w3d_run.render_wave3d_markdown_report(
        {
            "hardware_profile": "rtx5050_8g",
            "hardware_spec": {"gpu_name": "RTX 5050"},
            "breadth": 8,
            "hidden_dim": 32,
            "epochs": 1,
            "optimizer": "sf_muon_pe_k5",
            "runs": [
                {
                    "family": "F1",
                    "seed": 42,
                    "before_baseline": {
                        "oos_metrics": {"oos_mse": None, "oos_fp_nll": float("nan")}
                    },
                    "after_wave3d": {"oos_metrics": {"oos_mse": 0.008, "oos_fp_nll": None}},
                    "paired_delta_after_minus_before": {
                        "delta_oos_mse_pct": None,
                        "daily_mse_paired_t_stat": None,
                    },
                }
            ],
        }
    )
    assert "| `F1` | 42 | N/A | 8.000000e-03 | N/A |" in md_out and "| N/A |" in md_out
    # `T08-P1-02`: Narrow FP64 quantile interval `1e-14` matches exact oracle `0.5928`!
    q_narrow = np.array(
        [[-0.04, -0.03, -0.02, -0.005 - 1e-14, -0.005, -0.005, -0.005, 0.02, 0.03]],
        dtype=np.float64,
    )
    b3_narrow = w3d_run._compute_brier3_from_quantiles_fp64(
        np.array([0.005], dtype=np.float64), q_narrow, flat_band=0.005, np_mod=np
    )
    assert abs(b3_narrow - 0.5928) < 1e-12

    # --- 10. G1 path-pinning kill: wrong resolved module path rejected fail-closed! ---
    from mars_titan.v15.campaigns.registry import resolve_v15_module_name

    fake_mod = type("_FakeMod", (), {"__file__": str(tmp_path / "wrong_f1.py")})()
    monkeypatch.setitem(
        sys.modules, resolve_v15_module_name(w3d_run.WAVE3D_FAMILY_MODULE_MAP["F1"]), fake_mod
    )
    with pytest.raises(w3d_run.Wave3DSealError, match="WAVE3D_PACK_IMPORT_PATH_MISMATCH"):
        w3d_run._load_wave3d_family_module("F1")
    monkeypatch.undo()

    # --- 11. T08-P0-07 live F5 DEV missing `tabm_members` + T08-P0-08 AST `0` `.item()` in hot FM8
    src_r = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3d_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    tree_r = ast.parse(src_r)
    fm8_fn = next(
        n for n in tree_r.body if isinstance(n, ast.FunctionDef) and n.name == "_extract_fm8_ids_1d"
    )
    fm8_syncs = [
        sub.attr
        for sub in ast.walk(fm8_fn)
        if isinstance(sub, ast.Attribute) and sub.attr in ("item", "cpu", "numpy", "tolist")
    ]
    assert fm8_syncs == [], f"Transitive syncs in _extract_fm8_ids_1d: {fm8_syncs}"

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as w3

    orig_fwd_w3 = w3._forward_standalone_wave3

    def _drop_tabm_members_in_eval(model: Any, *args: Any, **kwargs: Any) -> Any:
        out, st = orig_fwd_w3(model, *args, **kwargs)
        if not model.training and isinstance(out, dict):
            out = {k: v for k, v in out.items() if k != "tabm_members"}
        return out, st

    monkeypatch.setattr(w3, "_forward_standalone_wave3", _drop_tabm_members_in_eval)
    with pytest.raises(w3d_run.Wave3DSealError, match="F5_WAVE3D_TABM_HEAD_NOT_CONSUMED_EVAL"):
        w3d_run.run_single_family_arm_wave3d(
            "F5",
            seed=42,
            arm_label="after_wave3d",
            wave3d_enabled=True,
            splits=sp_f5,
            cfg=dataclasses.replace(cfg_f5, epochs=1),
            device=torch.device("cpu"),
            enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
            active_fm8_codes=(17,),
            autosize_plan=None,
        )
    monkeypatch.undo()


def test_17_turn09_p0_p1_and_g3_g6_permanent_kills(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Permanent kills for Turn-09 (`#1256`) `P0-T09-01..02`, `P1-T09-01..06`, & `G3/G6`."""
    import mars_titan.ops.wave3c_baremetal_turbo_v15b_and_profiler as v15b

    # --- 1. P0-T09-01: Excluded padding maturity MUST NOT shift observations, ΔMSE, s_train, or FP!
    def _mk_pad_mat_dev(pad_mat_day: int) -> list[dict[str, Any]]:
        out_dev: list[dict[str, Any]] = []
        for idx, d in enumerate((17540, 17541, 17542, 17543)):
            s = _make_synthetic_session(d, n_assets=3, seed=90 + idx)
            s["asset_ids"] = torch.tensor([1, 2, 3], dtype=torch.int64)
            s["fm8_partition_ids"] = torch.tensor([17, -1, 22], dtype=torch.int64)
            s["valid_mask"] = torch.tensor([True, False, True], dtype=torch.bool)
            s["active_mask"] = torch.tensor([True, False, True], dtype=torch.bool)
            s["valid_h4"] = torch.ones((3, 4), dtype=torch.bool)
            ret0 = [0.05, 0.0, -0.01] if idx == 0 else [0.01, 0.0, 0.035]
            s["y_h4"][:, 0] = torch.tensor(ret0, dtype=torch.float32)
            m_row = d + 2
            mat2d = torch.tensor(
                [
                    [m_row, d + 2, d + 11, d + 22],
                    [
                        pad_mat_day if idx == 0 else m_row,
                        pad_mat_day if idx == 0 else d + 2,
                        d + 11,
                        d + 22,
                    ],
                    [m_row, d + 2, d + 11, d + 22],
                ],
                dtype=torch.int64,
            )
            s["mat_days_h4"] = mat2d
            out_dev.append(s)
        return out_dev

    p_b = [np.array([0.03, 0.03, 0.01], dtype=np.float64) for _ in range(4)]
    p_a = [np.array([0.01, 0.01, 0.035], dtype=np.float64) for _ in range(4)]
    q_u = [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in range(4)]
    dev_m1 = _mk_pad_mat_dev(17542)
    dev_m2 = _mk_pad_mat_dev(17545)  # late padding row ONLY -> MUST NOT censor day 17540!
    dev_m3 = _mk_pad_mat_dev(19723)  # Mode-B sentinel on padding row ONLY -> MUST NOT censor!
    m1_b = w3d_run.evaluate_oos_validation_metrics_fp64(dev_m1, p_b, q_u, dev_cutoff_day=17544)
    m1_a = w3d_run.evaluate_oos_validation_metrics_fp64(dev_m1, p_a, q_u, dev_cutoff_day=17544)
    m2_b = w3d_run.evaluate_oos_validation_metrics_fp64(dev_m2, p_b, q_u, dev_cutoff_day=17544)
    m2_a = w3d_run.evaluate_oos_validation_metrics_fp64(dev_m2, p_a, q_u, dev_cutoff_day=17544)
    m3_b = w3d_run.evaluate_oos_validation_metrics_fp64(dev_m3, p_b, q_u, dev_cutoff_day=17544)
    assert m1_b["n_dev_obs"] == 6 and m2_b["n_dev_obs"] == 6 and m3_b["n_dev_obs"] == 6
    assert abs((m1_a["oos_mse"] - m1_b["oos_mse"]) - (m2_a["oos_mse"] - m2_b["oos_mse"])) < 1e-15
    assert (m2_a["oos_mse"] - m2_b["oos_mse"]) > 0.0  # winner NEVER flips on padding change!
    # Eligible row late maturity MUST STILL censor the session (`6 -> 4`)!
    dev_late_elig = _mk_pad_mat_dev(17542)
    dev_late_elig[0]["mat_days_h4"][0, 0] = 17545
    m_late = w3d_run.evaluate_oos_validation_metrics_fp64(
        dev_late_elig, p_b, q_u, dev_cutoff_day=17544
    )
    assert m_late["n_dev_obs"] == 4
    # Same padding immunity in TRAIN `s_train`!
    tr_pad1 = _make_synthetic_session(17120, n_assets=3, seed=101)
    tr_pad1["fm8_partition_ids"] = torch.tensor([17, -1, 22], dtype=torch.int64)
    tr_pad1["valid_mask"] = torch.tensor([True, False, True], dtype=torch.bool)
    tr_pad1["active_mask"] = torch.tensor([True, False, True], dtype=torch.bool)
    tr_pad1["mat_days_h4"] = torch.tensor(
        [[17122, 17126, 17131, 17142], [17122, 17126, 17131, 17142], [17122, 17126, 17131, 17142]],
        dtype=torch.int64,
    )
    tr_pad2 = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in tr_pad1.items()}
    tr_pad2["mat_days_h4"][1, 0] = 17545  # late padding row ONLY
    assert w3d_run._compute_s_train_robust_fp64(
        [tr_pad1], train_cutoff_day=17123
    ) == w3d_run._compute_s_train_robust_fp64([tr_pad2], train_cutoff_day=17123)

    # --- 2. P0-T09-02: Null plural `fm8_partition_ids=None` MUST NOT collapse `fm8_partition_id`!
    batch_null_pl = {
        "fm8_partition_ids": None,
        "fm8_partition_id": torch.tensor([17, -1, 22], dtype=torch.int64),
        "valid_mask": torch.tensor([True, True, True], dtype=torch.bool),
    }
    got_fm8 = w3d_run._extract_fm8_ids_1d(batch_null_pl, 3, torch.device("cpu"), torch)
    got_vm = w3d_run._extract_valid_mask_1d(batch_null_pl, 3, torch.device("cpu"), torch)
    assert torch.equal(got_fm8, torch.tensor([17, -1, 22], dtype=torch.int64))
    assert torch.equal(got_vm, torch.tensor([True, False, True], dtype=torch.bool))
    pre_null_pl = w3d_run._prepare_cpu_session_for_streaming(batch_null_pl, torch)
    assert torch.equal(
        pre_null_pl["fm8_partition_ids"], torch.tensor([17, -1, 22], dtype=torch.int64)
    )

    # --- 3. P1-T09-01: `prov.actual_train_end_day` mismatch fails closed in `.v15b` materializer!
    class _SlabEnd:
        def __init__(self, prov: Any, arrs: dict[str, Any]) -> None:
            self.provenance = prov
            self._arrs = arrs

        def keys(self) -> tuple[str, ...]:
            return tuple(self._arrs.keys())

        def array(self, k: str) -> Any:
            return self._arrs[k]

    days_over = np.array([17120, 17123, 17126, 17540], dtype=np.int64)
    mat_over = np.stack(
        [days_over + 2, days_over + 6, days_over + 11, days_over + 22], axis=-1
    ).astype(np.int64)
    prov_over = v15b.V15BProvenance(
        dataset_sha256="a" * 64,
        sanitizer_version="v15.2",
        market="US",
        era="modern_recent",
        max_epoch_day=17540,
        breadth=64,
        actual_train_end_day=17123,  # declares 17123, yet slab contains TRAIN day 17126!
        storage_layout="dense",
        code_sha256="b" * 64,
        config_sha256="c" * 64,
        source_names=("sealed_v15_mode_a_us",),
    )
    with pytest.raises(
        w3d_run.Wave3DSealError, match="V15B_TRAIN_DAY_EXCEEDS_ACTUAL_TRAIN_END_DAY"
    ):
        w3d_run._materialize_mode_a_splits_from_v15b_slab(
            _SlabEnd(
                prov_over,
                {
                    "day_int": days_over,
                    "prices": np.ones((4, 64, 16), dtype=np.float32),
                    "y_h4": np.full((4, 64, 4), 0.01, dtype=np.float32),
                    "valid_h4": np.ones((4, 64, 4), dtype=bool),
                    "mat_days_h4": mat_over,
                },
            ),
            w3d_run.Wave3DCampaignConfig(
                hardware_profile="rtx5050_8g",
                data_source="v15b_slab",
                breadth=64,
                v15b_path=tmp_path / "over.v15b",
                out_dir=tmp_path / "over_out",
            ),
            v15b_receipt={},
            np_mod=np,
            torch_mod=torch,
        )

    # --- 4. P1-T09-02: `eval_panel_sha256` seals ex-ante unobserved PID & FP support!
    dv_ex_a = [_make_synthetic_session(17540 + i, n_assets=3, seed=110 + i) for i in range(2)]
    dv_ex_b = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in dv_ex_a
    ]
    for s_a, s_b in zip(dv_ex_a, dv_ex_b, strict=True):
        s_a["valid_h4"][:, 0] = torch.tensor([True, False, True], dtype=torch.bool)
        s_b["valid_h4"][:, 0] = torch.tensor([True, False, True], dtype=torch.bool)
    dv_ex_a[0]["fm8_partition_ids"] = torch.tensor([17, 17, 17], dtype=torch.int64)
    dv_ex_b[0]["fm8_partition_ids"] = torch.tensor([17, 22, 17], dtype=torch.int64)  # unobserved!
    p2 = [np.array([0.02, 0.01, -0.01]) for _ in range(2)]
    q2 = [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in range(2)]
    ev_a = w3d_run.evaluate_oos_validation_metrics_fp64(dv_ex_a, p2, q2, dev_cutoff_day=17550)
    ev_b = w3d_run.evaluate_oos_validation_metrics_fp64(dv_ex_b, p2, q2, dev_cutoff_day=17550)
    assert ev_a["eval_panel_sha256"] != ev_b["eval_panel_sha256"]
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_OBSERVATION_SET_MISMATCH"):
        w3d_run.compute_paired_before_after_delta(ev_a, ev_b)

    # --- 5. P1-T09-03 + G3: Victory flags, non-null FP delta on None operands, & individual kills!
    cfg_ig = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F5",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "ig_t09",
    )

    def _clean_arm(
        arm_k: str, fam_k: str, mse_v: float, fp_v: float | None = None
    ) -> dict[str, Any]:
        return {
            "family": fam_k,
            "seed": 42,
            "arm": arm_k,
            "wave3d_enabled": arm_k == "after_wave3d",
            "optimizer_receipt": {"bijection_ok": True, "as6_08_ok": True},
            "training_receipt": {
                "total_active_sessions": 4,
                "total_backward_calls": 4,
                "total_optimizer_steps": 4,
                "w3d_fwd_calls": 4 if (fam_k != "F5" and arm_k == "after_wave3d") else 0,
                "f5_tabm_train_steps": 4 if (fam_k == "F5" and arm_k == "after_wave3d") else 0,
                "f5_tabm_dev_steps": 4 if (fam_k == "F5" and arm_k == "after_wave3d") else 0,
            },
            "epoch_trace": [
                {
                    "epoch": 1,
                    "train_active_sessions": 4,
                    "train_backward_calls": 4,
                    "train_optimizer_steps": 4,
                    "train_loss_a": 0.1,
                    "train_loss_b": 0.1,
                    "train_loss_fp": 0.1,
                }
            ],
            "oos_metrics": {
                "n_dev_sessions": 4,
                "n_dev_obs": 32,
                "eval_panel_sha256": "a" * 64,
                "oos_mse": mse_v,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_fp_nll": fp_v,
                "oos_sr": 0.5,
            },
            "profiler_summary": {"anomalies": []},
        }

    def _clean_run(
        fam_k: str = "F5",
        mse_b: float = 0.010,
        mse_a: float = 0.008,
        fp_b: float | None = None,
        fp_a: float | None = None,
    ) -> dict[str, Any]:
        low_b = mse_a < mse_b
        return {
            "family": fam_k,
            "seed": 42,
            "zero_ulp_off_receipt": {
                "zero_ulp_off_verified": True,
                "zero_rng_drift_verified": True,
                "zero_state_mutation_verified": True,
                "reversible_remove_0ulp_verified": True,
            },
            "before_baseline": _clean_arm("before_baseline", fam_k, mse_b, fp_b),
            "after_wave3d": _clean_arm("after_wave3d", fam_k, mse_a, fp_a),
            "paired_delta_after_minus_before": {
                "delta_oos_mse": mse_a - mse_b,
                "delta_oos_mse_pct": 100.0 * (mse_a - mse_b) / max(abs(mse_b), 1e-18),
                "delta_oos_rank_ic": 0.0,
                "delta_oos_r2": 0.0,
                "delta_oos_brier3": 0.0,
                "delta_oos_crps": 0.0,
                "delta_oos_fp_nll": (fp_a - fp_b)
                if (fp_a is not None and fp_b is not None)
                else None,
                "delta_oos_sr": 0.0,
                "wave3d_lowered_oos_mse": low_b,
                "healthy_signal_quality": True,
                "wave3d_healthy_oos_improvement": low_b,
            },
        }

    assert w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [_clean_run()]) == []
    # Tampered victory flags (`MSE 0.010->0.012`, `delta=+0.002`, yet victory flags True) rejected!
    r_fake_win = _clean_run(mse_b=0.010, mse_a=0.012)
    r_fake_win["paired_delta_after_minus_before"]["wave3d_lowered_oos_mse"] = True
    r_fake_win["paired_delta_after_minus_before"]["wave3d_healthy_oos_improvement"] = True
    assert any(
        "PAIRED_VICTORY_FLAG_MISMATCH" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [r_fake_win])
    )
    # Non-null `delta_oos_fp_nll=300` when both operands are `None` rejected!
    r_fake_fp = _clean_run(fp_b=None, fp_a=None)
    r_fake_fp["paired_delta_after_minus_before"]["delta_oos_fp_nll"] = 300.0
    assert any(
        "PAIRED_DELTA_FP_NON_NULL_WITHOUT_OPERANDS" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [r_fake_fp])
    )
    # G3 individual counter & `wave3d_enabled` kills!
    r_en = _clean_run()
    r_en["after_wave3d"]["wave3d_enabled"] = False
    assert any(
        "ARM_WAVE3D_ENABLED_MISMATCH" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [r_en])
    )
    for tr_k in (
        "total_active_sessions",
        "total_backward_calls",
        "total_optimizer_steps",
        "f5_tabm_train_steps",
        "f5_tabm_dev_steps",
    ):
        r_mut = _clean_run()
        r_mut["after_wave3d"]["training_receipt"][tr_k] = 0
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [r_mut])) > 0
    for ep_k in ("train_active_sessions", "train_backward_calls", "train_optimizer_steps"):
        r_mut = _clean_run()
        r_mut["after_wave3d"]["epoch_trace"][0][ep_k] = 0
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_ig, [r_mut])) > 0
    cfg_ig_f1 = dataclasses.replace(cfg_ig, families=("F1",))
    r_f1_0 = _clean_run(fam_k="F1")
    r_f1_0["after_wave3d"]["training_receipt"]["w3d_fwd_calls"] = 0
    assert any(
        "WAVE3D_MODULE_NOT_CONSUMED" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_ig_f1, [r_f1_0])
    )

    # --- 6. P1-T09-04: CLI `main()` MUST return non-zero when `campaign_integrity_pass=False`!
    monkeypatch.setattr(
        w3d_run,
        "run_wave3d_mastery_campaign",
        lambda _cfg: {
            "schema": "mars_titan_v15_wave3d_mastery_report_v1",
            "campaign_integrity_pass": False,
            "integrity_failures": ["F1/s42/after_wave3d:CRITICAL_ANOMALY_VRAM_CAP_EXCEEDED"],
            "hardware_profile": "rtx5050_8g",
            "paired_summary": {"total_runs": 1},
            "artifacts": {},
            "elapsed_sec": 0.01,
        },
    )
    rc_fail = w3d_run.main(["--data-source", "synthetic", "--families", "F1", "--breadth", "8"])
    cli_out = json.loads(capsys.readouterr().out)
    assert rc_fail != 0 and cli_out["campaign_integrity_pass"] is False
    assert "F1/s42/after_wave3d:CRITICAL_ANOMALY_VRAM_CAP_EXCEEDED" in cli_out["integrity_failures"]
    monkeypatch.undo()

    # --- 7. P1-T09-05: Identically zero diffs (`0/0` @ n=2,6,7) return `None` + both flags True!
    for n_z, w_z in ((2, [64, 128]), (6, [10, 20, 30, 40, 50, 60]), (7, [1, 2, 3, 5, 7, 11, 13])):
        m_same = [0.05] * n_z
        res_z0 = w3d_run.compute_paired_before_after_delta(
            {
                "oos_mse": 0.05,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": m_same,
                "daily_n_obs_series": w_z,
            },
            {
                "oos_mse": 0.05,
                "oos_rank_ic": 0.1,
                "oos_r2": 0.05,
                "oos_brier3": 0.3,
                "oos_crps": 0.02,
                "oos_sr": 1.0,
                "daily_mse_series": m_same,
                "daily_n_obs_series": w_z,
            },
        )
        assert res_z0["daily_mse_paired_t_stat"] is None
        assert res_z0["daily_mse_paired_t_stat_hac_nw2"] is None
        assert res_z0["paired_t_iid_degenerate_zero_var"] is True
        assert res_z0["paired_t_hac_degenerate_zero_var"] is True

    # --- 8. P1-T09-06: Scalar MaskedArray veto + legitimate ndarray `daily_days_series`!
    ma_sc = np.ma.array(0.02, mask=False)
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dv_ex_a, p2, q2, s_train=ma_sc, dev_cutoff_day=17550
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dv_ex_a, p2, q2, cost_bps_one_way=np.ma.array(5.0, mask=False), dev_cutoff_day=17550
        )
    ok_m = {
        "oos_mse": 0.01,
        "oos_rank_ic": 0.1,
        "oos_r2": 0.05,
        "oos_brier3": 0.3,
        "oos_crps": 0.02,
        "oos_sr": 1.0,
        "daily_days_series": np.array([17540, 17541], dtype=np.int64),
        "daily_mse_series": [0.01, 0.02],
    }
    # Legitimate NumPy ndarray `daily_days_series` works cleanly (0 ValueError!)
    d_nd = w3d_run.compute_paired_before_after_delta(
        ok_m, {**ok_m, "daily_mse_series": [0.008, 0.015]}
    )
    assert math.isfinite(float(d_nd["daily_mse_paired_t_stat"]))
    for sc_k in (
        "oos_mse",
        "oos_rank_ic",
        "oos_r2",
        "oos_brier3",
        "oos_crps",
        "oos_sr",
        "oos_fp_nll",
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
            w3d_run.compute_paired_before_after_delta({**ok_m, sc_k: ma_sc}, ok_m)

    # --- 9. G6 permanent kills: same-max contradictory aliases & explicit `None` semantics!
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_H0_MATURITY_ALIASES"):
        w3d_run._resolve_h0_maturity_day(
            {
                "mat_days_h4": torch.tensor(
                    [[17122, 17126, 17131, 17142], [17125, 17129, 17134, 17145]], dtype=torch.int64
                ),
                "mat_day_h4_0": torch.tensor([17125, 17122], dtype=torch.int64),  # same max 17125!
            },
            17120,
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_H0_MATURITY_ALIASES"):
        w3d_run._resolve_h0_maturity_day({"mat_days_h4": None, "mat_day_h4_0": 17122}, 17120)
    assert (
        w3d_run._resolve_fp_maturity_day(
            {
                "fp_mat_day": None,
                "mat_days_h4": torch.tensor([17122, 17126, 17131, 17142], dtype=torch.int64),
            },
            17120,
        )
        is None
    )


def test_18_turn10_p0_p1_p2_and_complementary_mutation_kills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Permanent kills for Turn-10 (`#1270`) `P0-T10-01`, `P1-T10-01..05`, `P2`, & §6 kills."""
    # --- 1. P0-T10-01: Exhaustive 2,560 coherent PASS + 2,560 contradiction REJECT + schedule ---
    h4_1d = np.array([17122, 17126, 17131, 17142], dtype=np.int64)
    h4_2d = np.tile(h4_1d, (3, 1))
    h0_1d = np.array([17122, 17122, 17122], dtype=np.int64)
    h0_2d = h0_1d.reshape(3, 1)
    h0_bad_1d = np.array([17122, 17540, 17122], dtype=np.int64)
    h0_bad_2d = h0_bad_1d.reshape(3, 1)
    coh_pairs: tuple[tuple[Any, Any], ...] = (
        (h4_1d, h0_1d),
        (h4_1d, 17122),
        (np.array(17122, dtype=np.int64), h0_1d),
        (h4_2d, h0_1d),
        (h4_2d, h0_2d),
    )
    bad_pairs: tuple[tuple[Any, Any], ...] = (
        (h4_1d, h0_bad_1d),
        (h4_1d, 17540),
        (np.array(17540, dtype=np.int64), h0_1d),
        (h4_2d, h0_bad_1d),
        (h4_2d, h0_bad_2d),
    )
    n_elig_pass = 0
    n_excl_pass = 0
    n_contra_rej = 0
    for mask_bits in range(512):
        vm = np.array([bool((mask_bits >> i) & 1) for i in range(3)], dtype=bool)
        am = np.array([bool((mask_bits >> (3 + i)) & 1) for i in range(3)], dtype=bool)
        fm = np.array(
            [17 if ((mask_bits >> (6 + i)) & 1) else -1 for i in range(3)], dtype=np.int64
        )
        any_elig = bool(np.any(vm & am & (fm != -1)))
        base_s = {"day_int": 17120, "valid_mask": vm, "active_mask": am, "fm8_partition_ids": fm}
        for a_val, b_val in coh_pairs:
            res = w3d_run._resolve_h0_maturity_day(
                {**base_s, "mat_days_h4": a_val, "mat_day_h4_0": b_val}, 17120
            )
            if any_elig:
                assert res == 17122
                n_elig_pass += 1
            else:
                assert res is None
                n_excl_pass += 1
        for a_val, b_val in bad_pairs:
            with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_H0_MATURITY_ALIASES"):
                w3d_run._resolve_h0_maturity_day(
                    {**base_s, "mat_days_h4": a_val, "mat_day_h4_0": b_val}, 17120
                )
            n_contra_rej += 1
    assert n_elig_pass == 845 and n_excl_pass == 1715 and n_contra_rej == 2560

    # Same uniform-vs-vector parity on FP maturity aliases when session is completely excluded!
    all_excl_fp = {
        "day_int": 17120,
        "valid_mask": np.array([False, False, False], dtype=bool),
        "fm8_partition_ids": np.array([17, -1, 22], dtype=np.int64),
        "fp_mat_day": 17126,
        "fp_mat_day_int": np.array([17126, 17126, 17126], dtype=np.int64),
    }
    assert w3d_run._resolve_fp_maturity_day(all_excl_fp, 17120) is None
    with pytest.raises(w3d_run.Wave3DSealError, match="CONTRADICTORY_FP_MATURITY_ALIASES"):
        w3d_run._resolve_fp_maturity_day(
            {**all_excl_fp, "fp_mat_day_int": np.array([17126, 17540, 17126], dtype=np.int64)},
            17120,
        )

    # Real training schedule parity: 7 TRAIN sessions (4 leading all-excluded), `grad_accum_steps=4`
    def _mk_sched_splits(use_2d_mat: bool) -> dict[str, list[dict[str, Any]]]:
        tr_l: list[dict[str, Any]] = []
        for idx in range(7):
            d = 17116 + idx
            s = _make_synthetic_session(d, n_assets=4, seed=210 + idx)
            if idx < 4:
                s["valid_mask"] = torch.zeros((4,), dtype=torch.bool)
                s["active_mask"] = torch.zeros((4,), dtype=torch.bool)
            m1d = torch.tensor([d + 2, d + 6, d + 11, d + 22], dtype=torch.int64)
            s["mat_days_h4"] = m1d.unsqueeze(0).expand(4, 4).clone() if use_2d_mat else m1d
            tr_l.append(s)
        dv_l = [_make_synthetic_session(17540 + i, n_assets=4, seed=220 + i) for i in range(4)]
        return {"train": tr_l, "dev": dv_l}

    cfg_sched = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F1",),
        seeds=(42,),
        breadth=4,
        hidden_dim=32,
        override_hidden_dim=True,
        epochs=1,
        grad_accum_steps=4,
        optimizer="adamw",
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "sched_parity",
    )
    res_1d = w3d_run.run_single_family_arm_wave3d(
        "F1",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits=_mk_sched_splits(use_2d_mat=False),
        cfg=cfg_sched,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
        autosize_plan=None,
    )
    res_2d = w3d_run.run_single_family_arm_wave3d(
        "F1",
        seed=42,
        arm_label="before_baseline",
        wave3d_enabled=False,
        splits=_mk_sched_splits(use_2d_mat=True),
        cfg=cfg_sched,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
        autosize_plan=None,
    )
    for k_rec in ("total_active_sessions", "total_backward_calls", "total_optimizer_steps"):
        assert res_1d["training_receipt"][k_rec] == res_2d["training_receipt"][k_rec] == 1
    assert res_1d["epoch_trace"][0]["train_loss_a"] == res_2d["epoch_trace"][0]["train_loss_a"]

    # --- 2. P1-T10-01: Matured FP obs & `FP:` hash independent of H0-empty / H0-unmatured days! ---
    def _mk_fp_dev_pair(
        day1_fp_valid: list[bool], *, day1_h0_unmatured: bool = False
    ) -> list[dict[str, Any]]:
        out_d: list[dict[str, Any]] = []
        for idx, d in enumerate((17540, 17541)):
            s = _make_synthetic_session(d, n_assets=3, seed=240 + idx)
            s["asset_ids"] = torch.tensor([1, 2, 3], dtype=torch.int64)
            s["fm8_partition_ids"] = torch.tensor([17, 17, 17], dtype=torch.int64)
            s["valid_mask"] = torch.tensor([True, True, True], dtype=torch.bool)
            s["active_mask"] = torch.tensor([True, True, True], dtype=torch.bool)
            s["fp_outcome"] = torch.tensor([1, 2, 0], dtype=torch.int64)
            s["fp_hit_step"] = torch.tensor([1, 2, 3], dtype=torch.int64)
            s["fp_mat_day"] = d + 2
            if idx == 0:
                s["valid_h4"][:, 0] = torch.tensor([True, True, True], dtype=torch.bool)
                s["fp_valid"] = torch.tensor([True, True, False], dtype=torch.bool)
            else:
                s["valid_h4"][:, 0] = torch.tensor([False, False, False], dtype=torch.bool)
                s["fp_valid"] = torch.tensor(day1_fp_valid, dtype=torch.bool)
                if day1_h0_unmatured:
                    s["mat_days_h4"] = torch.tensor(
                        [17560, d + 2, d + 11, d + 22], dtype=torch.int64
                    )
            out_d.append(s)
        return out_d

    p_fp2 = [np.array([0.02, 0.01, -0.01], dtype=np.float64) for _ in range(2)]
    q_fp2 = [np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)) for _ in range(2)]
    pu_good = [
        np.full((3, 5), 0.08, dtype=np.float64),
        np.array(
            [
                [0.05, 0.50, 0.05, 0.05, 0.05],
                [0.05, 0.05, 0.05, 0.05, 0.05],
                [0.05, 0.05, 0.05, 0.05, 0.05],
            ],
            dtype=np.float64,
        ),
    ]
    pd_good = [
        np.full((3, 5), 0.08, dtype=np.float64),
        np.array(
            [
                [0.05, 0.05, 0.05, 0.05, 0.05],
                [0.05, 0.05, 0.50, 0.05, 0.05],
                [0.05, 0.05, 0.05, 0.05, 0.05],
            ],
            dtype=np.float64,
        ),
    ]
    ps_good = [
        np.full((3,), 0.20, dtype=np.float64),
        np.array([0.05, 0.05, 0.50], dtype=np.float64),
    ]
    pu_alt = [pu_good[0], np.full((3, 5), 0.06, dtype=np.float64)]
    pd_alt = [pd_good[0], np.full((3, 5), 0.06, dtype=np.float64)]
    ps_alt = [ps_good[0], np.full((3,), 0.40, dtype=np.float64)]

    dv_fp_b = _mk_fp_dev_pair([True, False, True])
    dv_fp_a = _mk_fp_dev_pair([False, True, True])
    ev_fp_b = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fp_b,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_good,
        fp_p_down_steps=pd_good,
        fp_p_surv=ps_good,
    )
    ev_fp_b_alt = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fp_b,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_alt,
        fp_p_down_steps=pd_alt,
        fp_p_surv=ps_alt,
    )
    ev_fp_a = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fp_a,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_good,
        fp_p_down_steps=pd_good,
        fp_p_surv=ps_good,
    )
    # Day 1 has 0 H0 obs, yet FP preds change `oos_fp_nll` & `fp_valid` changes `eval_panel_sha256`!
    assert abs(float(ev_fp_b["oos_fp_nll"]) - float(ev_fp_b_alt["oos_fp_nll"])) > 1e-3
    assert ev_fp_b["eval_panel_sha256"] != ev_fp_a["eval_panel_sha256"]
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_OBSERVATION_SET_MISMATCH"):
        w3d_run.compute_paired_before_after_delta(ev_fp_b, ev_fp_a)
    # Day 1 H0 NOT matured (`17560 > 17550`) yet FP matured (`17543 <= 17550`) STILL scores FP!
    dv_fp_unm = _mk_fp_dev_pair([True, False, True], day1_h0_unmatured=True)
    ev_fp_u1 = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fp_unm,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_good,
        fp_p_down_steps=pd_good,
        fp_p_surv=ps_good,
    )
    ev_fp_u2 = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fp_unm,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_alt,
        fp_p_down_steps=pd_alt,
        fp_p_surv=ps_alt,
    )
    assert abs(float(ev_fp_u1["oos_fp_nll"]) - float(ev_fp_u2["oos_fp_nll"])) > 1e-3

    # --- 3. P1-T10-02 + P1-T10-03 + P1-T10-04 + §6 individual flags + §6 AFTER masked scalar ---
    cfg_t10 = w3d_run.Wave3DCampaignConfig(
        hardware_profile="rtx5050_8g",
        families=("F5",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        data_source="synthetic",
        device="cpu",
        out_dir=tmp_path / "ig_t10",
    )

    def _mk_t10_run(
        mse_b: float = 0.010,
        mse_a: float = 0.008,
        fp_b: float | None = 0.42,
        fp_a: float | None = 0.40,
    ) -> dict[str, Any]:
        def _arm(ak: str, mv: float, fv: float | None) -> dict[str, Any]:
            return {
                "family": "F5",
                "seed": 42,
                "arm": ak,
                "wave3d_enabled": ak == "after_wave3d",
                "optimizer_receipt": {"bijection_ok": True, "as6_08_ok": True},
                "training_receipt": {
                    "total_active_sessions": 4,
                    "total_backward_calls": 4,
                    "total_optimizer_steps": 4,
                    "w3d_fwd_calls": 0,
                    "f5_tabm_train_steps": 4 if ak == "after_wave3d" else 0,
                    "f5_tabm_dev_steps": 4 if ak == "after_wave3d" else 0,
                },
                "epoch_trace": [
                    {
                        "epoch": 1,
                        "train_active_sessions": 4,
                        "train_backward_calls": 4,
                        "train_optimizer_steps": 4,
                        "train_loss_a": 0.1,
                        "train_loss_b": 0.1,
                        "train_loss_fp": 0.1,
                    }
                ],
                "oos_metrics": {
                    "n_dev_sessions": 4,
                    "n_dev_obs": 32,
                    "eval_panel_sha256": "a" * 64,
                    "oos_mse": mv,
                    "oos_rank_ic": 0.1,
                    "oos_r2": 0.05,
                    "oos_brier3": 0.3,
                    "oos_crps": 0.02,
                    "oos_fp_nll": fv,
                    "oos_sr": 0.5,
                },
                "profiler_summary": {"anomalies": []},
            }

        low_b = mse_a < mse_b
        return {
            "family": "F5",
            "seed": 42,
            "zero_ulp_off_receipt": {
                "zero_ulp_off_verified": True,
                "zero_rng_drift_verified": True,
                "zero_state_mutation_verified": True,
                "reversible_remove_0ulp_verified": True,
            },
            "before_baseline": _arm("before_baseline", mse_b, fp_b),
            "after_wave3d": _arm("after_wave3d", mse_a, fp_a),
            "paired_delta_after_minus_before": {
                "delta_oos_mse": mse_a - mse_b,
                "delta_oos_mse_pct": 100.0 * (mse_a - mse_b) / max(abs(mse_b), 1e-18),
                "delta_oos_rank_ic": 0.0,
                "delta_oos_r2": 0.0,
                "delta_oos_brier3": 0.0,
                "delta_oos_crps": 0.0,
                "delta_oos_fp_nll": (fp_a - fp_b)
                if (fp_a is not None and fp_b is not None)
                else None,
                "delta_oos_sr": 0.0,
                "wave3d_lowered_oos_mse": low_b,
                "healthy_signal_quality": True,
                "wave3d_healthy_oos_improvement": low_b,
            },
        }

    assert w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [_mk_t10_run()]) == []

    # P1-T10-02: MaskedArray `eval_panel_sha256` rejected in BOTH pairing AND integrity gate!
    masked_sha = np.ma.array("b" * 64, mask=True)
    ok_pair_m = {
        "eval_panel_sha256": "a" * 64,
        "oos_mse": 0.01,
        "oos_rank_ic": 0.1,
        "oos_r2": 0.05,
        "oos_brier3": 0.3,
        "oos_crps": 0.02,
        "oos_sr": 1.0,
        "daily_mse_series": [0.01, 0.02],
    }
    with pytest.raises(w3d_run.Wave3DSealError, match="INVALID_EVAL_PANEL_SHA256"):
        w3d_run.compute_paired_before_after_delta(
            ok_pair_m, {**ok_pair_m, "eval_panel_sha256": masked_sha}
        )
    with pytest.raises(w3d_run.Wave3DSealError, match="INVALID_EVAL_PANEL_SHA256"):
        w3d_run.compute_paired_before_after_delta(
            ok_pair_m, {**ok_pair_m, "eval_panel_sha256": "g" * 64}
        )
    r_msha = _mk_t10_run()
    r_msha["after_wave3d"]["oos_metrics"]["eval_panel_sha256"] = masked_sha
    f_msha = w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_msha])
    assert any("PAIRED_EVAL_PANEL_MISMATCH" in f for f in f_msha)

    # P1-T10-03: Receipt vs `epoch_trace` sum mismatch AND bool/float/str counters rejected!
    for tr_k, code_sub in (
        ("total_active_sessions", "TRAINING_RECEIPT_ACTIVE_SESSIONS_MISMATCH"),
        ("total_backward_calls", "TRAINING_RECEIPT_BACKWARD_CALLS_MISMATCH"),
        ("total_optimizer_steps", "TRAINING_RECEIPT_OPTIMIZER_STEPS_MISMATCH"),
    ):
        r_sum = _mk_t10_run()
        r_sum["after_wave3d"]["training_receipt"][tr_k] = 999
        assert any(
            code_sub in f for f in w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_sum])
        )
    for bad_cnt in (True, 1.9, "4"):
        r_bc1 = _mk_t10_run()
        r_bc1["after_wave3d"]["training_receipt"]["total_optimizer_steps"] = bad_cnt
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_bc1])) > 0
        r_bc2 = _mk_t10_run()
        r_bc2["after_wave3d"]["epoch_trace"][0]["train_optimizer_steps"] = bad_cnt
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_bc2])) > 0
        r_bc3 = _mk_t10_run()
        r_bc3["after_wave3d"]["training_receipt"]["f5_tabm_train_steps"] = bad_cnt
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_bc3])) > 0
        r_bc4 = _mk_t10_run()
        r_bc4["after_wave3d"]["oos_metrics"]["n_dev_obs"] = bad_cnt
        assert len(w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_bc4])) > 0

    # P1-T10-04: Tampered `delta_oos_mse_pct=300.0` AND each of the 6 paired deltas rejected!
    r_pct = _mk_t10_run()
    r_pct["paired_delta_after_minus_before"]["delta_oos_mse_pct"] = 300.0
    assert any(
        "PAIRED_DELTA_MSE_PCT_INCONSISTENT" in f
        for f in w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_pct])
    )
    for dk in (
        "delta_oos_mse",
        "delta_oos_rank_ic",
        "delta_oos_r2",
        "delta_oos_brier3",
        "delta_oos_crps",
        "delta_oos_sr",
    ):
        r_dk = _mk_t10_run()
        r_dk["paired_delta_after_minus_before"][dk] = 1.2345
        assert any(
            f"PAIRED_{dk.upper()}_INCONSISTENT" in f
            for f in w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_dk])
        )

    # §6 individual victory/health flag kills (flip ONE flag at a time!)
    for flg_k in (
        "wave3d_lowered_oos_mse",
        "healthy_signal_quality",
        "wave3d_healthy_oos_improvement",
    ):
        r_fl = _mk_t10_run()
        r_fl["paired_delta_after_minus_before"][flg_k] = not r_fl[
            "paired_delta_after_minus_before"
        ][flg_k]
        assert any(
            f"PAIRED_VICTORY_FLAG_MISMATCH({flg_k})" in f
            for f in w3d_run.evaluate_campaign_integrity_failures(cfg_t10, [r_fl])
        )

    # §6 AFTER-arm masked scalar kill for ALL 7 OOS metrics (including `oos_mse`!)
    ma_sc = np.ma.array(0.02, mask=False)
    for sc_k in (
        "oos_mse",
        "oos_rank_ic",
        "oos_r2",
        "oos_brier3",
        "oos_crps",
        "oos_sr",
        "oos_fp_nll",
    ):
        with pytest.raises(w3d_run.Wave3DSealError, match="MASKED_ARRAY_FORBIDDEN"):
            w3d_run.compute_paired_before_after_delta(ok_pair_m, {**ok_pair_m, sc_k: ma_sc})

    # --- 4. P1-T10-05: Pre-JSON finiteness validation in `_mps_worker_entrypoint`! ---
    r_mps_nan = _mk_t10_run(fp_b=0.42, fp_a=float("nan"))
    r_mps_nan["paired_delta_after_minus_before"]["delta_oos_fp_nll"] = None
    monkeypatch.setattr(w3d_run, "resolve_wave3d_device", lambda _c, _t: torch.device("cpu"))
    monkeypatch.setattr(
        w3d_run,
        "load_mode_a_splits_for_wave3d",
        lambda _c: (
            {"train": [_make_synthetic_session(17120, n_assets=4, seed=250)], "dev": []},
            {"enrichment_meta": {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}},
        ),
    )
    monkeypatch.setattr(w3d_run, "_run_family_seed_pair", lambda *_a, **_kw: r_mps_nan)
    mps_out_bad = tmp_path / "mps_nan_worker.json"
    w3d_run._mps_worker_entrypoint(
        {
            "cfg": cfg_t10,
            "family": "F5",
            "device_str": "cpu",
            "mps_pct": 100,
            "out_file": str(mps_out_bad),
        }
    )
    loaded_bad = json.loads(mps_out_bad.read_text(encoding="utf-8"))
    assert loaded_bad["runs"][0]["after_wave3d"]["oos_metrics"]["oos_fp_nll"] is None
    f_mps_bad = w3d_run.evaluate_campaign_integrity_failures(cfg_t10, loaded_bad["runs"])
    assert any("NON_FINITE_OOS_FP_NLL" in f for f in f_mps_bad)
    # Clean run through `_mps_worker_entrypoint` produces ZERO failures!
    monkeypatch.setattr(w3d_run, "_run_family_seed_pair", lambda *_a, **_kw: _mk_t10_run())
    mps_out_ok = tmp_path / "mps_ok_worker.json"
    w3d_run._mps_worker_entrypoint(
        {
            "cfg": cfg_t10,
            "family": "F5",
            "device_str": "cpu",
            "mps_pct": 100,
            "out_file": str(mps_out_ok),
        }
    )
    loaded_ok = json.loads(mps_out_ok.read_text(encoding="utf-8"))
    assert w3d_run.evaluate_campaign_integrity_failures(cfg_t10, loaded_ok["runs"]) == []
    monkeypatch.undo()

    # --- 5. P2: Scale-relative zero-var floor (`[0, 1e-18]` -> `t_IID=1.0`, `t_HAC=2.0`)! ---
    res_tiny = w3d_run.compute_paired_before_after_delta(
        {
            "oos_mse": 0.0,
            "oos_rank_ic": 0.1,
            "oos_r2": 0.05,
            "oos_brier3": 0.3,
            "oos_crps": 0.02,
            "oos_sr": 1.0,
            "daily_mse_series": [0.0, 0.0],
            "daily_n_obs_series": [1, 1],
        },
        {
            "oos_mse": 0.5e-18,
            "oos_rank_ic": 0.1,
            "oos_r2": 0.05,
            "oos_brier3": 0.3,
            "oos_crps": 0.02,
            "oos_sr": 1.0,
            "daily_mse_series": [0.0, 1e-18],
            "daily_n_obs_series": [1, 1],
        },
    )
    assert res_tiny["paired_t_iid_degenerate_zero_var"] is False
    assert res_tiny["paired_t_hac_degenerate_zero_var"] is False
    assert abs(float(res_tiny["daily_mse_paired_t_stat"]) - 1.0) < 1e-12
    assert abs(float(res_tiny["daily_mse_paired_t_stat_hac_nw2"]) - 2.0) < 1e-12

    # --- 6. §6 PID in observed hash, PID in portfolio turnover, PID in identity, FP support, F5 ---
    # (a) PID in OBS hash: changing legal PID on an OBSERVED row changes `eval_panel_sha256`!
    dv_p1 = [_make_synthetic_session(17540 + i, n_assets=3, seed=260 + i) for i in range(2)]
    dv_p2 = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in dv_p1
    ]
    for s1, s2 in zip(dv_p1, dv_p2, strict=True):
        s1["asset_ids"] = torch.tensor([1, 2, 3], dtype=torch.int64)
        s2["asset_ids"] = torch.tensor([1, 2, 3], dtype=torch.int64)
        s1["valid_h4"][:, 0] = torch.tensor([True, True, True], dtype=torch.bool)
        s2["valid_h4"][:, 0] = torch.tensor([True, True, True], dtype=torch.bool)
        s1["fm8_partition_ids"] = torch.tensor([17, 17, 17], dtype=torch.int64)
        s2["fm8_partition_ids"] = torch.tensor([17, 17, 17], dtype=torch.int64)
    dv_p2[0]["fm8_partition_ids"] = torch.tensor([22, 17, 17], dtype=torch.int64)  # observed row!
    ev_p1 = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_p1, p_fp2, q_fp2, dev_cutoff_day=17550, cost_bps_one_way=50.0
    )
    ev_p2 = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_p2, p_fp2, q_fp2, dev_cutoff_day=17550, cost_bps_one_way=50.0
    )
    assert ev_p1["eval_panel_sha256"] != ev_p2["eval_panel_sha256"]

    # (b) PID in portfolio/turnover: moving UID=1 from PID=17 to PID=22 incurs extra turnover cost!
    dv_t_same = [_make_synthetic_session(17540 + i, n_assets=2, seed=270 + i) for i in range(3)]
    dv_t_diff = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in s.items()}
        for s in dv_t_same
    ]
    for idx, (s1, s2) in enumerate(zip(dv_t_same, dv_t_diff, strict=True)):
        s1["asset_ids"] = torch.tensor([1, 2], dtype=torch.int64)
        s2["asset_ids"] = torch.tensor([1, 2], dtype=torch.int64)
        s1["valid_h4"][:, 0] = torch.tensor([True, True], dtype=torch.bool)
        s2["valid_h4"][:, 0] = torch.tensor([True, True], dtype=torch.bool)
        s1["y_h4"][:, 0] = torch.tensor([0.02 + 0.005 * idx, -0.01], dtype=torch.float32)
        s2["y_h4"][:, 0] = s1["y_h4"][:, 0].clone()
        s1["fm8_partition_ids"] = torch.tensor([17, 17], dtype=torch.int64)
        s2["fm8_partition_ids"] = torch.tensor([17 if idx % 2 == 0 else 22, 17], dtype=torch.int64)
    p_t3 = [np.array([0.03, -0.03], dtype=np.float64) for _ in range(3)]
    q_t3 = [np.tile(np.linspace(-0.04, 0.04, 9), (2, 1)) for _ in range(3)]
    ev_ts = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_t_same, p_t3, q_t3, dev_cutoff_day=17550, cost_bps_one_way=80.0
    )
    ev_td = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_t_diff, p_t3, q_t3, dev_cutoff_day=17550, cost_bps_one_way=80.0
    )
    # Exact FP64 oracle: `same` turnover=[1,0,0] vs `diff` turnover=[1,1,1] (PID in portfolio key!)
    net_same = np.array([0.007, 0.0175, 0.020], dtype=np.float64)
    net_diff = np.array([0.007, 0.0095, 0.012], dtype=np.float64)
    exp_sr_s = float(np.mean(net_same) / np.std(net_same, ddof=1) * math.sqrt(252.0))
    exp_sr_d = float(np.mean(net_diff) / np.std(net_diff, ddof=1) * math.sqrt(252.0))
    assert abs(ev_ts["oos_sr"] - exp_sr_s) < 1e-6 and abs(ev_td["oos_sr"] - exp_sr_d) < 1e-6
    assert abs(ev_td["oos_sr"] - ev_ts["oos_sr"]) > 1.0

    # (c) Composite `(PID, UID)` uniqueness: same UID across distinct PIDs allowed, dup rejected!
    dv_uid_ok = [_make_synthetic_session(17540, n_assets=2, seed=280)]
    dv_uid_ok[0]["asset_ids"] = torch.tensor([1, 1], dtype=torch.int64)
    dv_uid_ok[0]["fm8_partition_ids"] = torch.tensor([17, 22], dtype=torch.int64)
    ev_uid_ok = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_uid_ok, [p_t3[0]], [q_t3[0]], dev_cutoff_day=17550
    )
    assert ev_uid_ok["n_dev_obs"] == 2

    # `P1-T11-01`: Identical `EX:` universe & shared UID across PIDs — kills `OBS`-only PID drop!
    def _obs_only(mask: list[bool]) -> dict[str, Any]:
        s = dict(dv_uid_ok[0])
        s["valid_h4"] = s["valid_h4"].clone()
        s["valid_h4"][:, 0] = torch.tensor(mask, dtype=torch.bool)
        return w3d_run.evaluate_oos_validation_metrics_fp64(
            [s], p_t3[:1], q_t3[:1], dev_cutoff_day=17550
        )

    left = _obs_only([True, False])
    right = _obs_only([False, True])
    assert left["eval_panel_sha256"] != right["eval_panel_sha256"]
    with pytest.raises(w3d_run.Wave3DSealError, match="PAIRED_OBSERVATION_SET_MISMATCH"):
        w3d_run.compute_paired_before_after_delta(left, right)

    dv_uid_dup = [
        {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in dv_uid_ok[0].items()}
    ]
    dv_uid_dup[0]["fm8_partition_ids"] = torch.tensor([17, 17], dtype=torch.int64)
    with pytest.raises(w3d_run.Wave3DSealError, match="DUPLICATE_ELIGIBLE_OBSERVATION_IDENTITY"):
        w3d_run.evaluate_oos_validation_metrics_fp64(
            dv_uid_dup, [p_t3[0]], [q_t3[0]], dev_cutoff_day=17550
        )

    # (d) FP support on H0-observed days changes `eval_panel_sha256` & fails pairing!
    dv_fpo_a = _mk_fp_dev_pair([True, False, True])
    dv_fpo_b = _mk_fp_dev_pair([False, True, True])
    for s_o in (dv_fpo_a[1], dv_fpo_b[1]):
        s_o["valid_h4"][:, 0] = torch.tensor([True, True, True], dtype=torch.bool)
    ev_fpo_a = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fpo_a,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_good,
        fp_p_down_steps=pd_good,
        fp_p_surv=ps_good,
    )
    ev_fpo_b = w3d_run.evaluate_oos_validation_metrics_fp64(
        dv_fpo_b,
        p_fp2,
        q_fp2,
        dev_cutoff_day=17550,
        fp_p_up_steps=pu_good,
        fp_p_down_steps=pd_good,
        fp_p_surv=ps_good,
    )
    assert ev_fpo_a["eval_panel_sha256"] != ev_fpo_b["eval_panel_sha256"]

    # (e) F5 wrapper rejects invalid `fm8_partition_ids` pre-backbone (0 calls) & masks `-1`!
    class _SpyF5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 32
            self.proj = torch.nn.Linear(16, 32)
            self.seen_vm: list[torch.Tensor] = []
            self.seen_am: list[torch.Tensor] = []
            self.seen_fm8: list[torch.Tensor] = []
            self.calls = 0

        def forward_session(
            self, batch: dict[str, Any], state: Any = None, **_kw: Any
        ) -> tuple[dict[str, Any], Any]:
            self.calls += 1
            if "valid_mask" in batch:
                self.seen_vm.append(batch["valid_mask"].detach().clone())
            if "active_mask" in batch:
                self.seen_am.append(batch["active_mask"].detach().clone())
            if batch.get("fm8_partition_ids") is not None:
                self.seen_fm8.append(batch["fm8_partition_ids"].detach().clone())
            return {"hidden": self.proj(batch["prices"])}, state

    spy_f5 = _SpyF5Model()
    f5_handle = w3d_run.attach_wave3d_standalone_core(
        spy_f5,
        "F5",
        cfg=cfg_t10,
        hidden_dim=32,
        ch_a_dim=15,
        active_fm8_codes=(17, 22),
        device=torch.device("cpu"),
        wave3d_enabled=True,
    )
    try:
        s_f5_bad_dt = _make_synthetic_session(17120, n_assets=3, seed=290)
        s_f5_bad_dt["fm8_partition_ids"] = torch.tensor([17.0, 22.0, 17.0], dtype=torch.float32)
        with pytest.raises(w3d_run.Wave3DSealError, match="FM8_IDS_NON_INTEGER_DTYPE"):
            spy_f5.forward_session(s_f5_bad_dt)
        s_f5_bad_sh = _make_synthetic_session(17120, n_assets=3, seed=290)
        s_f5_bad_sh["fm8_partition_ids"] = torch.tensor([17, 22], dtype=torch.int64)
        with pytest.raises(w3d_run.Wave3DSealError, match="FM8_IDS_INVALID_SHAPE"):
            spy_f5.forward_session(s_f5_bad_sh)
        assert spy_f5.calls == 0
        s_f5_pad = _make_synthetic_session(17120, n_assets=3, seed=291)
        s_f5_pad["fm8_partition_ids"] = None
        s_f5_pad["fm8_partition_id"] = torch.tensor([17, -1, 22], dtype=torch.int64)
        s_f5_pad["valid_mask"] = torch.tensor([True, True, True], dtype=torch.bool)
        s_f5_pad["active_mask"] = torch.tensor([True, True, True], dtype=torch.bool)
        spy_f5.forward_session(s_f5_pad)
        assert spy_f5.calls == 1
        assert torch.equal(spy_f5.seen_vm[-1], torch.tensor([True, False, True], dtype=torch.bool))
        assert torch.equal(spy_f5.seen_am[-1], torch.tensor([True, False, True], dtype=torch.bool))
        assert torch.equal(spy_f5.seen_fm8[-1], torch.tensor([17, -1, 22], dtype=torch.int64))
    finally:
        f5_handle.remove()

    # --- 7. Live Blackwell PT 2.14+cu130 fix (`#1295`): FP32 policy enforced BEFORE 1st forward!
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as w3_mod

    orig_enforce = w3d_run.enforce_wave3d_strict_fp32_and_sdp_policy
    orig_fwd_w3 = w3_mod._forward_standalone_wave3
    call_order: list[str] = []

    def _spy_enforce(*args: Any, **kwargs: Any) -> dict[str, Any]:
        call_order.append("enforce")
        return orig_enforce(*args, **kwargs)

    def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
        call_order.append("fwd")
        return orig_fwd_w3(*args, **kwargs)

    monkeypatch.setattr(w3d_run, "enforce_wave3d_strict_fp32_and_sdp_policy", _spy_enforce)
    monkeypatch.setattr(w3_mod, "_forward_standalone_wave3", _spy_fwd)
    s_z0 = _make_synthetic_session(17120, n_assets=4, seed=295)
    z0_rec = w3d_run.verify_wave3d_zero_ulp_off_invariance(
        "F1",
        s_z0,
        cfg=dataclasses.replace(cfg_t10, families=("F1",), breadth=4, hidden_dim=32),
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
        hidden_dim_override=32,
    )
    assert z0_rec["zero_ulp_off_verified"] is True
    assert call_order and call_order[0] == "enforce" and "fwd" in call_order
    # `_mps_worker_entrypoint` also enforces FP32 policy BEFORE `_run_family_seed_pair`!
    mps_order: list[str] = []
    monkeypatch.setattr(
        w3d_run,
        "enforce_wave3d_strict_fp32_and_sdp_policy",
        lambda *_a, **_kw: mps_order.append("enforce") or {},
    )
    monkeypatch.setattr(w3d_run, "resolve_wave3d_device", lambda _c, _t: torch.device("cpu"))
    monkeypatch.setattr(
        w3d_run,
        "load_mode_a_splits_for_wave3d",
        lambda _c: (
            {"train": [s_z0], "dev": []},
            {"enrichment_meta": {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}},
        ),
    )

    def _spy_pair(*_a: Any, **_kw: Any) -> dict[str, Any]:
        mps_order.append("pair")
        return _mk_t10_run()

    monkeypatch.setattr(w3d_run, "_run_family_seed_pair", _spy_pair)
    w3d_run._mps_worker_entrypoint(
        {
            "cfg": cfg_t10,
            "family": "F5",
            "device_str": "cpu",
            "mps_pct": 100,
            "out_file": str(tmp_path / "mps_fp32_order.json"),
        }
    )
    assert mps_order == ["enforce", "pair"]
    monkeypatch.undo()

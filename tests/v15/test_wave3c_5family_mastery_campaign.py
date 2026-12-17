#!/usr/bin/env python3
"""Unit & End-to-End Tests for `run_wave3c_5family_mastery_campaign.py`."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import mars_titan.v15.campaigns.mode_a_campaign_runtime as w3  # noqa: E402
import mars_titan.v15.data_pipeline.wave3c_symmetric_sector_and_signals as w3c_sig  # noqa: E402
import scripts.run_wave3c_5family_mastery_campaign as w3c_run  # noqa: E402


def _make_synthetic_session(
    day_int: int,
    *,
    n_assets: int = 8,
    seed: int = 42,
    ch_a_dim: int = 15,
    ch_b_dim: int = 12,
    ch_c_dim: int = 5,
) -> dict[str, Any]:
    """Build deterministic Mode-A synthetic session matching real Wave 3B/3C contract."""
    rng = np.random.default_rng(int(seed) + int(day_int))
    aids = np.arange(1, n_assets + 1, dtype=np.int64)
    px_close = 40.0 + 10.0 * rng.uniform(0.5, 2.0, size=(n_assets,))
    rv = rng.uniform(0.012, 0.028, size=(n_assets,))
    adv = np.linspace(5e7, 2e6, n_assets, dtype=np.float64)
    o2c = rng.normal(0.0005, 0.012, size=(n_assets,))
    gap = rng.normal(0.0002, 0.006, size=(n_assets,))
    o2o = (1.0 + o2c) * (1.0 + gap) - 1.0
    y_h4 = np.stack([o2o, o2o * 1.5, o2o * 2.0, o2o * 3.0], axis=-1).astype(np.float32)
    v_h4 = np.ones((n_assets, 4), dtype=bool)
    mat_h4 = np.array([day_int + 2, day_int + 6, day_int + 11, day_int + 22], dtype=np.int64)

    prices = rng.normal(0.0, 1.0, size=(n_assets, 16)).astype(np.float32)
    prices[:, 10] = rv.astype(np.float32)
    return {
        "day_int": int(day_int),
        "asset_ids": torch.from_numpy(aids),
        "fm8_partition_ids": torch.full((n_assets,), 17, dtype=torch.int64),
        "prices": torch.from_numpy(prices),
        "fundamentals": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "macro": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "news": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "charts": torch.zeros((n_assets, 8), dtype=torch.float32),
        "physics": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 8)).astype(np.float32)),
        "context": torch.from_numpy(rng.normal(0.0, 0.5, (n_assets, 12)).astype(np.float32)),
        "exposures": torch.from_numpy(rng.normal(0.0, 0.3, (n_assets, 6)).astype(np.float32)),
        "rmt_loadings": torch.from_numpy(rng.normal(0.0, 0.3, (n_assets, 5)).astype(np.float32)),
        "mod_mask": torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 1.0]] * n_assets, dtype=torch.float32),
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
        "sim_real_c2c_ret": torch.from_numpy(o2c.astype(np.float32)),
        "sim_real_o2c_ret": torch.from_numpy(o2c.astype(np.float32)),
        "sim_real_gap_ret": torch.from_numpy(gap.astype(np.float32)),
        "sim_real_open_quality_flags_u16": torch.zeros((n_assets,), dtype=torch.int32),
        "channel_a_features": torch.from_numpy(
            rng.normal(0.0, 0.8, (n_assets, ch_a_dim)).astype(np.float32)
        ),
        "channel_b_features": torch.from_numpy(
            rng.normal(0.0, 0.8, (n_assets, ch_b_dim)).astype(np.float32)
        ),
        "channel_c_features": torch.from_numpy(
            rng.normal(0.0, 0.8, (n_assets, ch_c_dim)).astype(np.float32)
        ),
    }


def _make_synthetic_mode_a_splits(
    *,
    n_assets: int = 8,
    include_pre2006_gap: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Create strictly Mode-A (`<= 18627`, `0` Reserve) splits + pre-2000 DS1 SSL sessions."""
    train_days: list[int] = []
    if include_pre2006_gap:
        # 6 sessions in 2005 (<= 13148) + 12 sessions in 2016 (17100..17111) -> >30d gap!
        train_days.extend(range(13130, 13136))
    train_days.extend(range(17115, 17133))
    c2_days = list(range(17160, 17184))  # 24 sessions in cal_stage2 [17157..17335]
    crl_days = list(range(17340, 17364))  # 24 sessions in cal_rl [17338..17521] (>=2d purge!)
    dev_days = list(range(17540, 17596))  # 56 sessions in dev [17533..18627]
    ds1_days = list(range(10800, 10840))  # 40 pre-2000 DS1 sessions (<= 10956)

    splits = {
        "train": [_make_synthetic_session(d, n_assets=n_assets, seed=11) for d in train_days],
        "cal_stage2": [_make_synthetic_session(d, n_assets=n_assets, seed=22) for d in c2_days],
        "cal_rl": [_make_synthetic_session(d, n_assets=n_assets, seed=33) for d in crl_days],
        "dev": [_make_synthetic_session(d, n_assets=n_assets, seed=44) for d in dev_days],
    }
    ds1_sessions = [_make_synthetic_session(d, n_assets=n_assets, seed=7) for d in ds1_days]
    ssl_sessions = ds1_sessions + list(splits["train"])
    return splits, ssl_sessions


def test_ast_zero_bare_asserts_and_pure_stdlib_dry_run_subprocess(tmp_path: Path) -> None:
    """Verify ZERO bare `assert`s + pure-stdlib `--dry-run` (`< 50 MiB`, NO torch/numpy!)."""
    src_path = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3c_5family_mastery_campaign.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Forbidden bare asserts in runner: {bare_asserts}"

    # Verify zero top-level torch/numpy imports
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert "torch" not in top_imports and "numpy" not in top_imports

    # Real subprocess `--dry-run` across all 3 history modes + `--wave3c-all-off` + `zero_retrain`
    for hmode in ("recent_1008", "modern_1764", "full_3264"):
        proc = subprocess.run(
            [
                sys.executable,
                str(src_path),
                "--dry-run",
                "--history-mode",
                hmode,
                "--families",
                "F1,F2,F3,F4,F5",
                "--seeds",
                "42,137",
                "--out-dir",
                str(tmp_path / hmode),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads(proc.stdout)
        assert manifest["dry_run"] is True
        assert manifest["history_mode"] == hmode
        assert manifest["seals"]["torch_imported_in_dry_run"] is False
        assert manifest["seals"]["numpy_imported_in_dry_run"] is False
        assert manifest["seals"]["standalone_419_enforced"] is True
        assert manifest["seals"]["mode_a_max_day"] == 18627
        assert manifest["seals"]["cal_stage2_to_cal_rl_purge_days"] >= 2
        assert len(manifest["wave_schedule"]) == 5
        assert float(manifest["peak_rss_mib"]) < 60.0

    # `--wave3c-all-off` turns EVERY Wave 3C switch False cleanly
    cfg_off = w3c_run.parse_wave3c_config(["--dry-run", "--wave3c-all-off"])
    sw_off = cfg_off.effective_switches()
    assert sw_off.wave3c_all_off is True
    assert sw_off.use_scr_v15 is False
    assert sw_off.use_sym_cha_v2 is False
    assert sw_off.use_ortho_3l is False
    assert sw_off.use_fp_cal_v2 is False
    assert sw_off.use_chb_cal_v2 is False
    assert sw_off.use_lp_ft is False
    assert sw_off.use_wsd_cooldown is False
    assert sw_off.f2_ecd is False
    assert sw_off.f5_chunked_moe is False

    # `--mode zero_retrain_3c0` requires `--source-dir` fail-closed
    with pytest.raises(ValueError, match="--source-dir"):
        w3c_run.parse_wave3c_config(["--mode", "zero_retrain_3c0", "--dry-run"])


def test_fail_closed_banned_sources_mode_b_reserve_and_sha256_tamper(tmp_path: Path) -> None:
    """Verify fail-closed bans on survivorship sources, AMEX, Mode-B, Reserve, & SHA-256 tamper."""
    for banned in (
        "QuantMind_CSR_sector.parquet",
        "static_gics_table.csv",
        "US/intraday_10tf_v2/feat.npy",
        "scaler_train.json",
        "price_raw.npy",
    ):
        with pytest.raises(RuntimeError, match="BANNED_SOURCE_VETO"):
            w3c_run.assert_no_banned_sources_static(source_names=[banned])
    with pytest.raises(RuntimeError, match="BANNED_EXCHANGE_VETO"):
        w3c_run.assert_no_banned_sources_static(exchange_values=["NYSE", "AMEX"])
    with pytest.raises(ValueError, match="DISCOVERY_MARKET_SEAL_BREACH"):
        w3c_run.parse_wave3c_config(["--market", "CN", "--dry-run"])
    with pytest.raises(ValueError, match="STANDALONE_FAMILY_VIOLATION"):
        w3c_run.parse_wave3c_config(["--families", "F1+F2", "--dry-run"])

    # Tampered `.sha256` sidecar raises fail-closed
    f_p = tmp_path / "dummy.txt"
    w3c_run.atomic_write_text_with_sha256(f_p, "hello")
    assert w3c_run.verify_sha256_sidecar(f_p) == w3c_run.sha256_file(f_p)
    f_p.write_text("tampered!", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA256_MISMATCH"):
        w3c_run.verify_sha256_sidecar(f_p)

    # Reserve day (`13500`) inside splits fails closed inside `attach_wave3c_signals_and_fp_v2`
    splits_bad, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_bad["train"][0]["day_int"] = 13500
    cfg_bad = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_bad",
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="RESERVE_2006_2009"):
        w3c_run.attach_wave3c_signals_and_fp_v2(
            splits_bad,
            cfg=cfg_bad,
            actual_train_end_day=17149,
            np_mod=np,
            torch_mod=torch,
        )


def test_zero_ulp_off_invariance_all_5_standalone_families(tmp_path: Path) -> None:
    """Prove `verify_wave3c_zero_ulp_off_invariance` passes literal `0-ULP` across `F1..F5`."""
    sample = _make_synthetic_session(17120, n_assets=8, seed=99)
    cfg = w3c_run.Wave3CMasteryConfig(
        families=("F1", "F2", "F3", "F4", "F5"),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "zulp",
    )
    base_w3 = w3c_run._build_base_w3_config(cfg, w3=w3)
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        res = w3c_run.verify_wave3c_zero_ulp_off_invariance(
            fam,
            sample,
            cfg=cfg,
            base_w3_cfg=base_w3,
            device=torch.device("cpu"),
            active_fm8_codes=(17,),
        )
        assert res["pass"] is True
        assert res["wave3c_zero_ulp_pass"] is True


def test_zero_retrain_3c0_end_to_end_synthetic_proof(tmp_path: Path) -> None:
    """End-to-end Rung `3C-0` Zero-Retrain Proof on frozen checkpoints + ALL Wave 3C metrics."""
    splits, _ = _make_synthetic_mode_a_splits(n_assets=8)
    cfg = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "frozen_3b",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_3c0",
    )
    base_w3 = w3c_run._build_base_w3_config(cfg, w3=w3, use_ch_b_first_passage_legacy=True)
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}

    # Build 2 synthetic frozen 3B snapshots (`ep1`, `ep8`) with distinct deterministic weights
    snaps: dict[int, dict[str, Any]] = {}
    for ep_k, sd_k in ((1, 42), (8, 43)):
        b_tmp = w3.build_standalone_family_bundle(
            "F1",
            seed=sd_k,
            cfg=base_w3,
            device=torch.device("cpu"),
            enrichment_meta=enrich,
        )
        snaps[ep_k] = {
            "model_state_dict": {
                k: v.detach().clone() for k, v in b_tmp["model"].state_dict().items()
            },
            "decoupled_head_state_dict": {
                k: v.detach().clone() for k, v in b_tmp["decoupled_head"].state_dict().items()
            },
            "fp_head_b_state_dict": (
                {k: v.detach().clone() for k, v in b_tmp["fp_head_b"].state_dict().items()}
                if b_tmp.get("fp_head_b") is not None
                else None
            ),
        }

    report = w3c_run.run_zero_retrain_3c0(
        cfg,
        injected_splits=splits,
        injected_snapshots={("F1", 42): snaps},
        injected_enrichment_meta=enrich,
    )
    assert report["mode"] == "zero_retrain_3c0"
    assert report["max_day_loaded"] <= 18627
    assert report["enrichment_meta"]["scr_v15_attached"] is True
    assert report["enrichment_meta"]["fp_v2_attached"] is True
    assert len(report["runs"]) == 1

    r0 = report["runs"][0]
    assert r0["family"] == "F1"
    assert r0["evaluated_epochs"]["epoch_A"] in (1, 8)
    assert r0["evaluated_epochs"]["epoch_B_dist"] in (1, 8)
    assert r0["evaluated_epochs"]["epoch_B_fp"] in (1, 8)
    assert r0["ortho_3l_v1"]["orthogonality_max_abs"] < 1e-11
    assert r0["cal_rl_h_o2o_meta"]["t58_neon_02_h_o2o_cal_rl_applied"] is True
    assert r0["all_0_femto_verified"] is True
    assert r0["gp01_filtered_embargoed_cscv"]["horizon_bars"] == 2
    assert r0["gp01_filtered_embargoed_cscv"]["embargo_bars"] == 2
    assert "dsr_family_within_run_neff" in r0["dual_honest_dsr_ortho_3l"]
    assert r0["chb_cal_v2"]["crps_issued_9q_raw"] is not None
    assert r0["chb_cal_v2"]["crps_issued_9q_conformal"] is not None
    assert r0["chb_cal_v2"]["crps_gaussian_exact_legacy_bridge"] is not None
    assert r0["fp_cal_v2_dev_metrics"] is not None
    assert "brier3_sum_lo" in r0["fp_cal_v2_dev_metrics"]
    assert r0["thm9_coherence_diagnostic"] is not None
    assert r0["thm9_coherence_diagnostic"]["applied"] is False
    assert "per_regime" in r0["regime_ex_ante"]
    assert "per_regime" in r0["regime_realized"]
    # Atomic JSON + Markdown + SHA-256 receipts written to disk!
    assert Path(report["artifacts"]["report_json"]).is_file()
    assert Path(report["artifacts"]["report_md"]).is_file()
    w3c_run.verify_sha256_sidecar(Path(report["artifacts"]["report_json"]))


def test_full_train_wave3c_end_to_end_f2_full3264_and_f5_and_all_off(tmp_path: Path) -> None:
    """End-to-end `full_train` across `F2` (`full_3264` >30d gap + DS1 cap), `F5`, & `all-off`."""
    # 1. `F2` with `full_3264` (`2005 -> 2016` gap reset + DS1 stratified SSL + LP-FT + WSD + ECD!)
    splits_f2, ssl_f2 = _make_synthetic_mode_a_splits(n_assets=8, include_pre2006_gap=True)
    cfg_f2 = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F2",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        history_mode="full_3264",
        epochs=2,
        snapshot_epochs=(1, 2),
        ssl_epochs=1,
        w_pre2000=0.03,
        max_ds1_step_ratio=1.0,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_f2",
    )
    rep_f2 = w3c_run.run_full_train_wave3c(
        cfg_f2,
        injected_splits=splits_f2,
        injected_ssl_sessions=ssl_f2,
        injected_enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
    )
    assert rep_f2["mode"] == "full_train"
    assert rep_f2["enrichment_meta"]["calendar_policy"] == "HISTORY_SHRUNK"
    assert rep_f2["enrichment_meta"]["charts_geom_8_waked"] is True
    assert rep_f2["enrichment_meta"]["fp_v2_attached"] is True
    r_f2 = rep_f2["runs"][0]
    ssl_p = r_f2["train_summary"]["ssl_summary"]["ds1_stratified_plans"][0]
    assert ssl_p["ds1_to_ds2_step_ratio"] <= 1.0 + 1e-9
    assert r_f2["all_0_femto_verified"] is True
    assert r_f2["fp_cal_v2_dev_metrics"] is not None

    # 2. `F5` with `F5TabMK8` + `F5 Q_B` centering + `F5ChunkedSparseMoEResidual`
    splits_f5, ssl_f5 = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_f5 = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F5",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        history_mode="recent_1008",
        epochs=2,
        snapshot_epochs=(1, 2),
        ssl_epochs=0,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_f5",
    )
    rep_f5 = w3c_run.run_full_train_wave3c(
        cfg_f5,
        injected_splits=splits_f5,
        injected_ssl_sessions=ssl_f5,
        injected_enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
    )
    assert rep_f5["runs"][0]["family"] == "F5"
    assert rep_f5["runs"][0]["all_0_femto_verified"] is True

    # 3. `--wave3c-all-off` control run executes cleanly with ALL Wave 3C switches False!
    splits_off, ssl_off = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_off = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=0,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_off",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True).effective(),
    )
    rep_off = w3c_run.run_full_train_wave3c(
        cfg_off,
        injected_splits=splits_off,
        injected_ssl_sessions=ssl_off,
        injected_enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
    )
    assert rep_off["wave3c_switches"]["wave3c_all_off"] is True
    assert rep_off["runs"][0]["all_0_femto_verified"] is True


def test_w3c_run_01_to_06_and_724_regression_guards(tmp_path: Path) -> None:
    """Regression proofs for ALL Slice-B catches (`W3C-RUN-01..06` + `#724` + `#725 §2`)."""
    # 1. `W3C-RUN-01` + `#740`: Default `hidden_dim == 128`, sealed root & `--max-train-sessions`!
    assert w3c_run.Wave3CMasteryConfig().hidden_dim == 128
    assert w3c_run.parse_wave3c_config(["--dry-run"]).hidden_dim == 128
    assert w3c_run.DEFAULT_SEALED_ROOT == Path(
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed"
    )
    cfg_smoke_cli = w3c_run.parse_wave3c_config(["--dry-run", "--max-train-sessions", "32"])
    assert cfg_smoke_cli.max_train_sessions == 32
    assert w3c_run.build_dry_run_manifest(cfg_smoke_cli)["max_train_sessions"] == 32

    src_128 = tmp_path / "frozen_3b_128"
    (src_128 / "checkpoints").mkdir(parents=True, exist_ok=True)
    splits_128, _ = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_build_128 = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=src_128,
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=128,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_128",
    )
    base_128 = w3c_run._build_base_w3_config(
        cfg_build_128, w3=w3, use_ch_b_first_passage_legacy=True
    )
    enrich_128 = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_128 = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_128, device=torch.device("cpu"), enrichment_meta=enrich_128
    )
    snap_128 = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_128["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_128["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_128["fp_head_b"].state_dict().items()
        },
    }
    # Pass intentionally mismatched `hidden_dim=64`: `run_zero_retrain_3c0` MUST infer `128`!
    cfg_mismatch = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=src_128,
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_128_inferred",
    )
    rep_128 = w3c_run.run_zero_retrain_3c0(
        cfg_mismatch,
        injected_splits=splits_128,
        injected_snapshots={("F1", 42): {1: snap_128}},
        injected_enrichment_meta=enrich_128,
    )
    assert rep_128["hidden_dim"] == 128
    assert rep_128["runs"][0]["eval_cudagraph_summary"]["eval_status"] == "disabled"
    assert rep_128["runs"][0]["eval_cudagraph_summary"]["mat_eval_status"] == "disabled"

    # 2. Fail-closed `T58_NEON_04_PURGE_BREACH < 2d` & Mode-B (`19723`) seal in `attach_wave3c`!
    splits_purge, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_purge["cal_rl"][0]["day_int"] = int(splits_purge["cal_stage2"][-1]["day_int"]) + 1
    cfg_s = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_seal",
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="T58_NEON_04_PURGE_BREACH"):
        w3c_run.attach_wave3c_signals_and_fp_v2(
            splits_purge, cfg=cfg_s, actual_train_end_day=17149, np_mod=np, torch_mod=torch
        )
    splits_mb, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_mb["dev"][-1]["day_int"] = 19723
    with pytest.raises((RuntimeError, ValueError)):
        w3c_run.attach_wave3c_signals_and_fp_v2(
            splits_mb, cfg=cfg_s, actual_train_end_day=17149, np_mod=np, torch_mod=torch
        )

    # 3. `W3C-RUN-04` + `W3C-RUN-03` + `#724 §1` static AST checks on runner hot loops!
    src_text = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3c_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in ("_predict_split_wave3c", "_run_online_conformal_v2_on_dev"):
        fn_node = fns[fn_name]
        for loop_node in [n for n in ast.walk(fn_node) if isinstance(n, ast.For)]:
            for call_n in ast.walk(loop_node):
                if (
                    isinstance(call_n, ast.Call)
                    and isinstance(call_n.func, ast.Attribute)
                    and call_n.func.attr == "item"
                ):
                    raise AssertionError(
                        f"W3C-RUN-04: Forbidden .item() in {fn_name} loop at line {call_n.lineno}"
                    )
    assert "_grad_l2_norm_fp64" not in src_text
    assert "crps_piecewise_linear_exact" in src_text
    assert "0.625 * q_cal_flat[:, 0] + 0.375 * q_cal_flat[:, 1]" in src_text
    assert 'getattr(opt_a, "_wsd_phase_counts", None) is None' in src_text
    # `#740` Blackwell speedup wiring checks (`EVAL_CG`, `MAT_CG`, lag-2 F1 guard, GPU pre-staging)
    assert "_Wave3EvalCUDAGraphRunner" in src_text
    assert "_Wave3MaturedCUDAGraphRunner" in src_text
    assert "_prestage_splits_to_device_wave3c" in src_text
    assert 'st_call.pop("last_batch_prices_id", None)' in src_text

    # 4. `W3C-RUN-06`: Missing FP / empty valid sessions stay `NaN` (NEVER masked as `0.0` loss!)
    splits_nan, _ = _make_synthetic_mode_a_splits(n_assets=6)
    c2_s = splits_nan["cal_stage2"][:4]
    dummy_pred = {
        "preds": [np.zeros((6,), dtype=np.float64) for _ in c2_s],
        "quantiles": [np.zeros((6, 9), dtype=np.float64) for _ in c2_s],
        "fp_p_up_steps": None,
    }
    l_res = w3c_run._compute_cal_stage2_3clock_losses(
        c2_s, dummy_pred, use_raw_h_o2o=True, np_mod=np
    )
    assert bool(np.all(np.isnan(l_res["loss_b_fp"]))), (
        "W3C-RUN-06: Missing FP predictions must produce NaN (not 0.0) in 3-clock loss!"
    )

    # 5. `W3C-RUN-05` + `W3C-RUN-02` (`M8` exact kill!) + `#724 §1` + `#740` telemetry!
    splits_tail, _ = _make_synthetic_mode_a_splits(n_assets=8)
    # Construct SSL stream where ALL THREE reset clauses fire uniquely (`M8` kill!):
    # - DS1 `[10937..10956]` -> DS2 `10959`: gap <= 22 <= 30 & monotonic -> ONLY `src_tag` switch!
    # - DS2 `[10959..10966]` -> DS1 `[10937..10956]`: backward day -> `cur_d < prev_ssl_day`!
    # - DS2 `10966` -> DS2 `17115`: same src_tag -> ONLY `gap > 30`!
    ds1_tail = [_make_synthetic_session(d, n_assets=8, seed=7) for d in range(10937, 10957)]
    ds2_bridge = [_make_synthetic_session(d, n_assets=8, seed=9) for d in range(10959, 10967)]
    ds2_tail = ds2_bridge + list(splits_tail["train"])
    ssl_tail = ds1_tail + ds2_tail
    end_d = max(int(s["day_int"]) for s in splits_tail["train"])
    for s in splits_tail["train"]:
        # Force EVERY train session to mature strictly AFTER `actual_train_end_day`!
        s["mat_days_h4"] = torch.tensor([end_d + 5, end_d + 9, end_d + 14, end_d + 25])
    cfg_tail = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=64,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=1,
        w_pre2000=0.03,
        optimizer="sf_muon_pe_k5",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_tail",
    )
    rep_tail = w3c_run.run_full_train_wave3c(
        cfg_tail,
        injected_splits=splits_tail,
        injected_ssl_sessions=ssl_tail,
        injected_enrichment_meta={
            "channel_a_dim": 15,
            "channel_b_dim": 12,
            "channel_c_dim": 5,
            "actual_train_end_day": end_d,
        },
    )
    ts_tail = rep_tail["runs"][0]["train_summary"]
    assert ts_tail["epoch_trace"][0]["train_loss_a"] == 0.0, (
        "W3C-RUN-05: Unmatured train-tail sessions MUST contribute 0.0 Channel-A loss!"
    )
    assert ts_tail["epoch_trace"][0]["train_loss_b_crps"] == 0.0, (
        "W3C-RUN-05: Unmatured train-tail sessions MUST contribute 0.0 Channel-B CRPS loss!"
    )
    # Exact expected SSL resets from deterministic schedule (`M8` kill: every switch + gap counts!)
    plan_exp = w3c_sig.plan_ds1_stratified_ssl_epoch(
        np.array([int(s["day_int"]) for s in ds1_tail], dtype=np.int64),
        len(ds2_tail),
        epoch_idx=0,
        target_ds1_mass=0.03,
        max_ds1_to_ds2_step_ratio=1.0,
        seed=42,
        enabled=True,
    )
    sched_exp = w3c_sig.interleave_ds1_ds2_indices(
        plan_exp.selected_ds1_indices,
        np.arange(len(ds2_tail), dtype=np.int64),
        accum_steps=4,
    )
    exp_resets = 0
    src_only_switches = 0
    p_day: int | None = None
    p_tag: str | None = None
    for tag_i, idx_i in sched_exp:
        d_i = int((ds1_tail[idx_i] if tag_i == "ds1" else ds2_tail[idx_i])["day_int"])
        tag_sw = p_tag is not None and tag_i != p_tag
        back_d = p_day is not None and d_i < p_day
        gap_d = p_day is not None and (d_i - p_day) > 30
        if tag_sw or back_d or gap_d:
            exp_resets += 1
        if tag_sw and not back_d and not gap_d:
            src_only_switches += 1
        p_day = d_i
        p_tag = tag_i
    assert src_only_switches >= 1, "Test schedule must exercise pure src_tag switch (gap <= 30)!"
    assert ts_tail["ssl_summary"]["ssl_segment_resets"] == exp_resets, (
        f"W3C-RUN-02 (M8): Expected exact ssl_segment_resets={exp_resets}, "
        f"got {ts_tail['ssl_summary']['ssl_segment_resets']}"
    )
    cg_tail = ts_tail["cudagraph_summary"]
    assert cg_tail["enabled"] is False
    assert cg_tail["sft_status"] == "disabled"
    assert cg_tail["mat_train_status"] == "disabled"
    assert cg_tail["eval_val_status"] == "disabled"
    assert cg_tail["mat_val_status"] == "disabled"
    assert rep_tail["runs"][0]["eval_cudagraph_summary"]["eval_status"] == "disabled"
    assert rep_tail["runs"][0]["eval_cudagraph_summary"]["mat_eval_status"] == "disabled"


def test_w3c_cg_01_to_05_f3_f4_f5_and_holiday_state_schema_invariance(tmp_path: Path) -> None:
    """Hostile regression proofs for `W3C-CG-01..05` (F3/F4 E2E, F5 MoE, holiday CG schema)."""
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam

    # 1. `W3C-CG-05`: `torch.device("cuda")` (`index=None`) MUST match `cuda:0` tensor!
    t_cpu = torch.zeros((2,))
    assert w3c_run._is_tensor_on_target_device(t_cpu, torch.device("cpu"), torch) is True
    assert w3c_run._is_tensor_on_target_device(t_cpu, torch.device("cuda"), torch) is False

    class _DevStub:
        def __init__(self, dev: torch.device) -> None:
            self.device = dev

    class _FakeTorch:
        Tensor = _DevStub

    t_cuda0 = _DevStub(torch.device("cuda:0"))
    assert w3c_run._is_tensor_on_target_device(t_cuda0, torch.device("cuda"), _FakeTorch) is True
    assert w3c_run._is_tensor_on_target_device(t_cuda0, torch.device("cuda:0"), _FakeTorch) is True
    assert w3c_run._is_tensor_on_target_device(t_cuda0, torch.device("cuda:1"), _FakeTorch) is False
    assert w3c_run._is_tensor_on_target_device(t_cuda0, torch.device("cpu"), _FakeTorch) is False

    # 2. `W3C-CG-02`: Explicit stream barriers before `with ctx_eval` & BOTH `with ctx_stream:`!
    src_text = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3c_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    assert src_text.count("eval_stream.wait_stream(torch.cuda.current_stream(device))") >= 2
    assert src_text.count("lane_stream.wait_stream(torch.cuda.current_stream(device))") >= 2

    # 3. `W3C-CG-04`: ALL 5 families (`F1..F5`) MUST maintain exact `_copy_tensor_tree_inplace`
    #    state-dict schema invariance across 0-entry holiday skips AND 2-entry catch-up pops!
    splits_h, _ = _make_synthetic_mode_a_splits(n_assets=6)
    enrich_h = {
        "channel_a_dim": 15,
        "channel_b_dim": 12,
        "channel_c_dim": 5,
        "s0_a_h_o2o": 0.02,
    }
    cfg_h = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F1", "F2", "F3", "F4", "F5"),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=0,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_hol",
    )
    w3c_meta_h = w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_h,
        cfg=cfg_h,
        actual_train_end_day=max(int(s["day_int"]) for s in splits_h["train"]),
        attach_neural_inputs=True,
        np_mod=np,
        torch_mod=torch,
    )
    enrich_h.update(w3c_meta_h)
    base_h = w3c_run._build_base_w3_config(cfg_h, w3=w3)
    dev_cpu = torch.device("cpu")
    all_s = splits_h["train"]
    fm8_h = w3._extract_active_fm8_codes(all_s)
    tcap_h = w3._compute_titans_table_cap(all_s, breadth=6)
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        b_f = w3c_run.build_wave3c_family_bundle(
            fam,
            seed=42,
            cfg=cfg_h,
            base_w3_cfg=base_h,
            device=dev_cpu,
            enrichment_meta=enrich_h,
            active_fm8_codes=fm8_h,
        )
        try:
            eval_fn, mat_fn, _, _ = w3c_run._build_wave3c_eval_and_mat_runners(
                b_f,
                s_train=0.02,
                cfg=cfg_h,
                base_w3_cfg=base_h,
                device=dev_cpu,
                active_fm8_codes=fm8_h,
                eff_titans_cap=tcap_h,
                stream=None,
                mat_stage="mat_eval",
                w3=w3,
                camp=camp,
                w3c_fam=w3c_fam,
                torch_mod=torch,
            )
            b_f["model"].eval()
            for xm in b_f.get("w3c_extra_mods", ()):
                xm.eval()
            st: Any = None
            hist: list[tuple[dict[str, Any], torch.Tensor, Any, Any]] = []
            st_mat_ref: Any = None
            st_fwd_ref: Any = None
            for step_i in range(5):
                s_i = all_s[step_i]
                if step_i >= 2:
                    o_s, o_mu, o_x0, o_reg = hist[step_i - 2]
                    ent = w3c_fam.MaturedOriginEntry(
                        origin_day=int(o_s["day_int"]),
                        maturity_day=int(s_i["day_int"]),
                        origin_session_idx=step_i - 2,
                        maturity_session_idx=step_i,
                        origin_x0=o_x0,
                        origin_reg=o_reg,
                        origin_batch=o_s,
                        origin_preds=o_mu,
                        matured_targets=torch.zeros((6, 1), dtype=torch.float32),
                        asset_ids=o_s["asset_ids"],
                    )
                    m_b = w3c_run._mat_entry_to_batch_wave3c(
                        ent, family=fam, w3c_handle=b_f["wave3c_handle"], torch_mod=torch
                    )
                    st = mat_fn(st, m_b, ent.matured_targets, ent.origin_preds)
                    if step_i == 3:
                        st_mat_ref = w3._clone_tensor_tree(st, torch_mod=torch)
                outs, st = eval_fn(s_i, st)
                if step_i == 3:
                    st_fwd_ref = w3._clone_tensor_tree(st, torch_mod=torch)
                hist.append(
                    (
                        s_i,
                        outs[4].detach().clone().unsqueeze(-1),
                        st.get("last_x0") if isinstance(st, dict) else None,
                        st.get("last_regime_vec") if isinstance(st, dict) else None,
                    )
                )
            # Holiday skip (0 pops): `st_fwd_ref` enters EVAL_CG expecting `st_mat_ref` schema!
            assert w3._copy_tensor_tree_inplace(
                w3._clone_tensor_tree(st_mat_ref, torch_mod=torch), st_fwd_ref, torch_mod=torch
            ), f"W3C-CG-04 holiday schema mismatch for {fam}!"
            # 2-entry catch-up pop: entry #1 output enters MAT_CG expecting `st_fwd_ref` schema!
            o1_s, o1_mu, o1_x0, o1_reg = hist[2]
            o2_s, o2_mu, o2_x0, o2_reg = hist[3]
            e1 = w3c_fam.MaturedOriginEntry(
                origin_day=int(o1_s["day_int"]),
                maturity_day=int(all_s[5]["day_int"]),
                origin_session_idx=2,
                maturity_session_idx=4,
                origin_x0=o1_x0,
                origin_reg=o1_reg,
                origin_batch=o1_s,
                origin_preds=o1_mu,
                matured_targets=torch.zeros((6, 1), dtype=torch.float32),
                asset_ids=o1_s["asset_ids"],
            )
            e2 = w3c_fam.MaturedOriginEntry(
                origin_day=int(o2_s["day_int"]),
                maturity_day=int(all_s[5]["day_int"]),
                origin_session_idx=3,
                maturity_session_idx=5,
                origin_x0=o2_x0,
                origin_reg=o2_reg,
                origin_batch=o2_s,
                origin_preds=o2_mu,
                matured_targets=torch.zeros((6, 1), dtype=torch.float32),
                asset_ids=o2_s["asset_ids"],
            )
            mb1 = w3c_run._mat_entry_to_batch_wave3c(
                e1, family=fam, w3c_handle=b_f["wave3c_handle"], torch_mod=torch
            )
            mb2 = w3c_run._mat_entry_to_batch_wave3c(
                e2, family=fam, w3c_handle=b_f["wave3c_handle"], torch_mod=torch
            )
            st_m1 = mat_fn(st_fwd_ref, mb1, e1.matured_targets, e1.origin_preds)
            assert w3._copy_tensor_tree_inplace(
                w3._clone_tensor_tree(st_fwd_ref, torch_mod=torch), st_m1, torch_mod=torch
            ), f"W3C-CG-04 2-entry catch-up schema mismatch (entry #2 in) for {fam}!"
            st_m2 = mat_fn(st_m1, mb2, e2.matured_targets, e2.origin_preds)
            assert w3._copy_tensor_tree_inplace(
                w3._clone_tensor_tree(st_mat_ref, torch_mod=torch), st_m2, torch_mod=torch
            ), f"W3C-CG-04 2-entry catch-up schema mismatch (after 2 pops) for {fam}!"
            # Also verify `.train()` strips `last_x0_grad` cleanly:
            b_f["model"].train()
            _, st_tr = w3._forward_standalone_wave3(
                b_f["model"],
                all_s[4],
                state=st_m2,
                device=dev_cpu,
                family=fam,
                active_fm8_codes=fm8_h,
                titans_table_cap=tcap_h,
            )
            st_tr_clean = w3c_run._strip_ephemeral_grad_state(
                w3._detach_state_tree(st_tr, torch_mod=torch)
            )
            assert not (isinstance(st_tr_clean, dict) and "last_x0_grad" in st_tr_clean)
            assert w3._copy_tensor_tree_inplace(
                w3._clone_tensor_tree(st_mat_ref, torch_mod=torch), st_tr_clean, torch_mod=torch
            ), f"W3C-CG-04 train->eval state schema mismatch for {fam}!"
        finally:
            if b_f.get("wave3c_handle") is not None:
                b_f["wave3c_handle"].remove()

    # 4. `W3C-CG-01`: Full E2E `full_train` on `F3` & `F4` (zero `asset_ids` TypeError on F3!)
    splits_34, ssl_34 = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_34 = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F3", "F4"),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=0,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_f3_f4",
    )
    rep_34 = w3c_run.run_full_train_wave3c(
        cfg_34,
        injected_splits=splits_34,
        injected_ssl_sessions=ssl_34,
        injected_enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
    )
    assert [r["family"] for r in rep_34["runs"]] == ["F3", "F4"]
    assert all(r["all_0_femto_verified"] is True for r in rep_34["runs"])

    # 5. `W3C-CG-03` + `SA-P0-03`: When explicitly enabled (`f5_chunked_moe=True`),
    #    `F5ChunkedSparseMoEResidual` registers on `model_f5._w3c_f5_moe_res` (no orphan!),
    #    trains, saves inside `model_state_dict`, stays read-only in eval, and
    #    `_unique_root_modules` NEVER duplicates `f5_tabm_k8` or `moe_res`!
    splits_f5, ssl_f5 = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_f5 = w3c_run.Wave3CMasteryConfig(
        mode="full_train",
        families=("F5",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        epochs=2,
        snapshot_epochs=(1, 2),
        ssl_epochs=1,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_f5_moe",
        switches=w3c_run.Wave3CSwitches(f5_chunked_moe=True),
    )
    enrich_f5: dict[str, Any] = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5}
    enrich_f5.update(
        w3c_run.attach_wave3c_signals_and_fp_v2(
            splits_f5,
            cfg=cfg_f5,
            actual_train_end_day=max(int(s["day_int"]) for s in splits_f5["train"]),
            attach_neural_inputs=True,
            np_mod=np,
            torch_mod=torch,
        )
    )
    base_f5 = w3c_run._build_base_w3_config(cfg_f5, w3=w3)
    fm8_f5 = w3._extract_active_fm8_codes(splits_f5["train"])
    b_f5 = w3c_run.build_wave3c_family_bundle(
        "F5",
        seed=42,
        cfg=cfg_f5,
        base_w3_cfg=base_f5,
        device=dev_cpu,
        enrichment_meta=enrich_f5,
        active_fm8_codes=fm8_f5,
    )
    try:
        extra_f5 = b_f5["w3c_extra_mods"]
        assert len(extra_f5) == 0
        moe_res = getattr(b_f5["model"], "_w3c_f5_moe_res", None)
        assert moe_res is not None
        assert moe_res in set(b_f5["model"].modules())
        dedup_f5 = w3c_run._unique_root_modules(
            b_f5["model"], (*extra_f5, moe_res, b_f5["f5_tabm_k8"], b_f5["f5_tabm_head"])
        )
        assert b_f5["f5_tabm_k8"] not in dedup_f5
        assert moe_res not in dedup_f5
        tr_f5 = w3c_run._train_single_family_seed_wave3c(
            b_f5,
            splits=splits_f5,
            ssl_sessions=ssl_f5,
            s_train=0.02,
            cfg=cfg_f5,
            base_w3_cfg=base_f5,
            device=dev_cpu,
            enrichment_meta=enrich_f5,
            active_fm8_codes=fm8_f5,
        )
        assert float(moe_res.w_down.detach().abs().max().item()) > 0.0, (
            "W3C-CG-03: F5ChunkedSparseMoEResidual w_down MUST receive gradient updates in SFT!"
        )
        snaps_f5 = tr_f5["_in_memory_snapshots"]
        assert "_w3c_f5_moe_res.w_down" in snaps_f5[2]["model_state_dict"]
        assert moe_res.training is False
        bias_before = moe_res._balance_bias.detach().clone()
        w3c_run._predict_split_wave3c(
            b_f5,
            splits_f5["cal_stage2"][:6],
            s_train=0.02,
            cfg=cfg_f5,
            base_w3_cfg=base_f5,
            device=dev_cpu,
            active_fm8_codes=fm8_f5,
        )
        assert moe_res.training is False
        assert torch.equal(bias_before, moe_res._balance_bias.detach()), (
            "W3C-CG-03: F5ChunkedSparseMoEResidual._balance_bias MUST NOT mutate in eval!"
        )
    finally:
        if b_f5.get("wave3c_handle") is not None:
            b_f5["wave3c_handle"].remove()


# ---------------------------------------------------------------------------
# Round-3 Triple-Astra (`#761` / `#758`) Regression Kill-Tests (12 Targeted Proofs)
# ---------------------------------------------------------------------------


def test_t59_p0_01_default_auto_device_and_breadth_fail_closed(tmp_path: Path) -> None:
    """`T59-P0-01` + `P1-15`: `device='auto'`, fail-closed breadth, PRO 6000 VRAM, config SHA."""
    import dataclasses

    cfg_auto = w3c_run.parse_wave3c_config([])
    assert cfg_auto.device == "auto"
    base_auto = w3c_run._build_base_w3_config(cfg_auto, w3=w3)
    assert base_auto.device in ("cuda", "cpu")

    # PRO 6000 `max_vram_mib > 5400` constructs cleanly without breaking locked `W:506`
    cfg_pro = dataclasses.replace(cfg_auto, device="cpu", max_vram_mib=48000.0)
    base_pro = w3c_run._build_base_w3_config(cfg_pro, w3=w3)
    assert base_pro.max_vram_mib == 5400.0

    # Disk runs MUST fail closed on unsupported breadths `4000` / `15000` (NEVER map to 64!)
    for bad_b in (4000, 15000):
        cfg_bad = dataclasses.replace(
            cfg_auto,
            breadth=bad_b,
            device="cpu",
            out_dir=tmp_path / f"bad_{bad_b}",
        )
        with pytest.raises(ValueError, match="UNSUPPORTED_BREADTH"):
            w3c_run._build_base_w3_config(cfg_bad, w3=w3)
        with pytest.raises(ValueError, match="UNSUPPORTED_BREADTH"):
            w3c_run.run_full_train_wave3c(cfg_bad)

    # `T59-P1-15`: `config_sha256` hashes `muon_lr_scale`, `cold_start_dev`, `max_vram_mib`, device.
    h0 = cfg_auto.config_sha256()
    assert dataclasses.replace(cfg_auto, muon_lr_scale=5.0).config_sha256() != h0
    assert dataclasses.replace(cfg_auto, cold_start_dev=True).config_sha256() != h0
    assert dataclasses.replace(cfg_auto, max_vram_mib=4096.0).config_sha256() != h0
    assert dataclasses.replace(cfg_auto, device="cpu").config_sha256() != h0


def test_t59_p0_02_sealed_loader_poison_array_and_3c0_override_veto(tmp_path: Path) -> None:
    """`T59-P0-02` + `P1-16`: Poison-array physical read seal + `3C-0` override/source veto."""
    # Construct synthetic epoch timeline containing pre2006, Reserve, post2009, EVAL, AND Mode B!
    epochs_all = np.array(
        list(range(13120, 13149))  # 29 pre-2006 rows
        + [13500, 14000, 14609]  # 3 FORBIDDEN Reserve rows
        + list(range(14610, 14645))  # 35 post-2009 rows
        + [18628, 19000, 19723],  # 3 FORBIDDEN EVAL / Mode-B rows
        dtype=np.int64,
    )
    forbidden_idx = {
        i for i, d in enumerate(epochs_all.tolist()) if (13149 <= d <= 14609) or (d > 18627)
    }

    class _PoisonPanelArray:
        def __init__(self, data: np.ndarray, bad_rows: set[int]) -> None:
            self._data = data
            self._bad_rows = bad_rows
            self.shape = data.shape

        def __getitem__(self, key: Any) -> np.ndarray:
            row_key = key[0] if isinstance(key, tuple) else key
            if isinstance(row_key, slice):
                touched = set(range(*row_key.indices(self._data.shape[0])))
            elif isinstance(row_key, int):
                touched = {row_key if row_key >= 0 else self._data.shape[0] + row_key}
            else:
                touched = set(np.asarray(row_key, dtype=np.int64).reshape(-1).tolist())
            hit = touched & self._bad_rows
            if hit:
                raise RuntimeError(f"POISON_FORBIDDEN_ROW_DEREFERENCE: rows={sorted(hit)}")
            return self._data[key]

    class _FakeLoader:
        def __init__(self) -> None:
            self.seen_max_day = -1
            self.seen_min_day = 10**9
            self._vals = np.ones((epochs_all.size, 4), dtype=np.float64)

        def _load_npy(self, relpath: str, *, mmap_mode: str | None = "r") -> Any:
            _ = mmap_mode
            if relpath.endswith("session_epochs.npy"):
                return epochs_all
            return _PoisonPanelArray(self._vals, forbidden_idx)

        def _load_flat_panel_market(
            self,
            market: str,
            *,
            max_assets: int,
            min_day: int | None,
            max_day: int,
            max_sessions: int,
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            _ = (max_assets, min_day, max_day, max_sessions, kwargs)
            base = f"dataset_v14_complete/panels/{market}"
            ep = np.asarray(self._load_npy(f"{base}/session_epochs.npy"), dtype=np.int64)
            px = self._load_npy(f"{base}/close_adj.npy")
            # Simulate `P:938` dereferencing ALL exposed rows!
            _ = np.asarray(px[:], dtype=np.float64)
            if ep.size:
                self.seen_min_day = min(self.seen_min_day, int(ep.min()))
                self.seen_max_day = max(self.seen_max_day, int(ep.max()))
            return [{"day_int": int(d)} for d in ep.tolist()]

    # Under `modern_1764`: pre-2006 returns [] (`P1-16`) AND post-2009 never touches forbidden rows!
    ldr_mod = _FakeLoader()
    w3c_run._install_physical_mode_a_slice_guard(ldr_mod, history_mode="modern_1764", np_mod=np)
    assert (
        ldr_mod._load_flat_panel_market(
            "US", max_assets=64, min_day=None, max_day=13148, max_sessions=0
        )
        == []
    )
    post_s = ldr_mod._load_flat_panel_market(
        "US", max_assets=64, min_day=14610, max_day=18627, max_sessions=0
    )
    assert len(post_s) == 35
    assert ldr_mod.seen_min_day == 14610 and ldr_mod.seen_max_day <= 18627

    # Under `full_3264`: pre-2006 exposes ONLY `<= 13148` AND Reserve-straddling query (`M02` kill)
    # strictly skips Reserve `13149..14609` without touching ANY forbidden row!
    ldr_full = _FakeLoader()
    w3c_run._install_physical_mode_a_slice_guard(ldr_full, history_mode="full_3264", np_mod=np)
    pre_s = ldr_full._load_flat_panel_market(
        "US", max_assets=64, min_day=None, max_day=13148, max_sessions=0
    )
    assert len(pre_s) == 29 and ldr_full.seen_max_day == 13148
    straddle_s = ldr_full._load_flat_panel_market(
        "US", max_assets=64, min_day=13120, max_day=14645, max_sessions=0
    )
    straddle_days = [int(s["day_int"]) for s in straddle_s]
    assert straddle_days and all(not (13149 <= d <= 14609) for d in straddle_days)
    assert any(d <= 13148 for d in straddle_days) and any(d >= 14610 for d in straddle_days)

    # `3C-0` `override_layer0` veto on quarantined intraday10tf / disabled symmetric OHLCV
    cfg_3c0 = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "clean_3b",
        families=("F1",),
        seeds=(42,),
        breadth=64,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_veto",
    )
    with pytest.raises(RuntimeError, match="BANNED_SOURCE_VETO"):
        w3c_run._build_base_w3_config(
            cfg_3c0, w3=w3, override_layer0={"use_intraday10tf_3channel": True}
        )
    with pytest.raises(RuntimeError, match="BANNED_SOURCE_VETO"):
        w3c_run._build_base_w3_config(
            cfg_3c0, w3=w3, override_layer0={"use_symmetric_ohlcv_3channel": False}
        )

    # Real `source_dir` containing banned token (`quantmind`) fails closed in `attach_wave3c`!
    splits_ok, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_poison_src = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "quantmind_csr_leak",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_psrc",
    )
    with pytest.raises(RuntimeError):
        w3c_run.attach_wave3c_signals_and_fp_v2(
            splits_ok, cfg=cfg_poison_src, actual_train_end_day=17149, np_mod=np, torch_mod=torch
        )


def test_t59_p0_03_future_universe_prefix_zero_xor_and_fp_priors(tmp_path: Path) -> None:
    """`T59-P0-03` + `P1-16`: Adding DEV-only ticker gives `0-XOR` earlier features/priors/eta."""
    splits_a, _ = _make_synthetic_mode_a_splits(n_assets=6, include_pre2006_gap=True)
    splits_b, _ = _make_synthetic_mode_a_splits(n_assets=6, include_pre2006_gap=True)
    # Append brand-new DEV-only ticker `uid=999` with extreme values ONLY to `splits_b["dev"]`!
    overrides_999: dict[str, float] = {
        "asset_ids": 999.0,
        "close_px": 500.0,
        "open_px": 495.0,
        "high_px": 550.0,
        "low_px": 450.0,
        "realized_vol": 0.15,
        "dds_sigma": 0.15,
        "adv_usd": 9e8,
    }
    for s_dv in splits_b["dev"]:
        for k_t, v_t in list(s_dv.items()):
            if not (isinstance(v_t, torch.Tensor) and v_t.ndim >= 1 and int(v_t.shape[0]) == 6):
                continue
            if k_t in overrides_999 and v_t.ndim == 1:
                extra = torch.tensor([overrides_999[k_t]], dtype=v_t.dtype)
            elif k_t in (
                "channel_a_features",
                "channel_b_features",
                "channel_c_features",
                "prices",
            ):
                extra = torch.zeros((1, int(v_t.shape[1])), dtype=v_t.dtype)
            else:
                extra = v_t[:1].clone()
            s_dv[k_t] = torch.cat([v_t, extra], dim=0)

    end_tr = max(int(s["day_int"]) for s in splits_a["train"])
    cfg_p3 = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        history_mode="full_3264",
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_p3",
    )
    meta_a = w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_a, cfg=cfg_p3, actual_train_end_day=end_tr, np_mod=np, torch_mod=torch
    )
    meta_b = w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_b, cfg=cfg_p3, actual_train_end_day=end_tr, np_mod=np, torch_mod=torch
    )

    for sp_name in ("train", "cal_stage2", "cal_rl"):
        for sa, sb in zip(splits_a[sp_name], splits_b[sp_name], strict=True):
            assert np.array_equal(sa["soft_clusters"], sb["soft_clusters"])
            for tk in ("channel_a_features", "channel_b_features", "exposures", "rmt_loadings"):
                assert torch.equal(sa[tk], sb[tk]), f"T59-P0-03 leak in {sp_name}.{tk}!"

    assert np.array_equal(meta_a["_jeffreys_priors_fp64"], meta_b["_jeffreys_priors_fp64"])
    probe_cr = np.linspace(0.05, 1.5, 12, dtype=np.float64)
    assert np.array_equal(
        meta_a["_eta_table"].lookup(probe_cr), meta_b["_eta_table"].lookup(probe_cr)
    )

    # `T59-P1-16`: Overnight `sig_gap` zeroed on first post->30d gap session (`day 17115`)!
    first_post_gap = next(s for s in splits_a["train"] if int(s["day_int"]) == 17115)
    assert float(first_post_gap["fp_vol_clock_2"][:, 1].abs().max().item()) == 0.0

    # `#838 [SB-P0-03] + M04` kill: Real `disk_panel` pre-warmup `active_mask` is `0-XOR`
    # invariant to adding a DEV-only ticker (`uid=7`) that was Top-5 in pre-warmup!
    dp_root = tmp_path / "disk_panel_p03"
    p_dir = dp_root / "dataset_v14_complete/panels/US"
    p_dir.mkdir(parents=True, exist_ok=True)
    # 5 pre-warmup days (17100..17104), 2 train days (17105..17106), 2 dev days (17540..17541)
    ep_disk = np.array([17100, 17101, 17102, 17103, 17104, 17105, 17106, 17540, 17541], np.int64)
    t_d, u_d = ep_disk.size, 8
    act_d = np.ones((t_d, u_d), dtype=bool)
    dv_d = np.tile(np.array([1e7, 9e6, 8e6, 7e6, 6e6, 1e5, 9.5e6, 2e5], np.float64), (t_d, 1))
    px_d = np.full((t_d, u_d), 50.0, dtype=np.float64)
    np.save(p_dir / "session_epochs.npy", ep_disk)
    np.save(p_dir / "active_mask.npy", act_d)
    np.save(p_dir / "dollar_vol_raw.npy", dv_d)
    for fn_p in ("open_adj.npy", "high_adj.npy", "low_adj.npy", "close_adj.npy"):
        np.save(p_dir / fn_p, px_d)
    ord_a = [
        _make_synthetic_session(17105, n_assets=5, seed=1),
        _make_synthetic_session(17106, n_assets=5, seed=2),
        _make_synthetic_session(17540, n_assets=5, seed=3),
        _make_synthetic_session(17541, n_assets=5, seed=4),
    ]
    ord_b = [
        {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s.items()} for s in ord_a
    ]
    # Add DEV-only `uid=7` (col index 6, high pre-warmup DV `9.5e6`!) ONLY to `ord_b` DEV!
    for s_dv in ord_b[2:]:
        s_dv["asset_ids"] = torch.tensor([1, 2, 3, 4, 7], dtype=torch.int64)
    pan_a = w3c_run._build_panel_arrays_for_sessions(
        ord_a, sealed_root=dp_root, market="US", breadth=5, np_mod=np
    )
    pan_b = w3c_run._build_panel_arrays_for_sessions(
        ord_b, sealed_root=dp_root, market="US", breadth=5, np_mod=np
    )
    assert pan_a["source"] == "disk_panel" and pan_b["source"] == "disk_panel"
    for r_i in range(5):
        uids_a = sorted(
            int(pan_a["uniq_uids"][c]) for c in np.nonzero(pan_a["active_mask"][r_i])[0]
        )
        uids_b = sorted(
            int(pan_b["uniq_uids"][c]) for c in np.nonzero(pan_b["active_mask"][r_i])[0]
        )
        assert uids_a == uids_b == [1, 2, 3, 4, 7], f"SB-P0-03 pre-warmup leak at row {r_i}!"


def test_t59_p0_04_planner_future_target_and_open_flag_zero_xor() -> None:
    """`T59-P0-04`: Perturbing `target_valid_mask` & `open_quality_flags_u16` -> `0-XOR`."""
    import mars_titan.v15.campaigns.exact_gp_gatheral_planner as gp_mod
    import mars_titan.v15.campaigns.fast_eval_and_astra4_diagnostics as fe

    clean_s = [_make_synthetic_session(17540 + i, n_assets=8, seed=40) for i in range(12)]
    for s in clean_s:
        s["feature_valid_asof"] = torch.ones((8,), dtype=torch.bool)
    pois_s = [
        {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s.items()}
        for s in clean_s
    ]
    for s in pois_s:
        # Poison future `target_valid_mask` & future `t+1` `sim_real_open_quality_flags_u16`!
        s["target_valid_mask"][:4] = False
        s["sim_real_open_quality_flags_u16"][:4] = w3c_run.TAPE_OO_1_NON_EXEC_OPEN_MASK

    rng = np.random.default_rng(404)
    scores = [rng.normal(0.002, 0.01, size=(8,)).astype(np.float64) for _ in range(12)]

    cache_clean = fe.CanonicalPartitionCache.from_sessions(
        clean_s, market="US", ow_impact_mode=1, sim_real_price_tape=True
    )
    cache_pois = fe.CanonicalPartitionCache.from_sessions(
        pois_s, market="US", ow_impact_mode=1, sim_real_price_tape=True
    )
    w_n_clean = w3c_run._causal_prox_topk_rollout(
        cache_clean, clean_s, scores, lambda_tc=1.0, np_mod=np
    )
    w_n_pois = w3c_run._causal_prox_topk_rollout(
        cache_pois, pois_s, scores, lambda_tc=1.0, np_mod=np
    )
    for wc, wp in zip(w_n_clean, w_n_pois, strict=True):
        assert np.array_equal(wc, wp), "T59-P0-04: Naive Top-K leaked future target_valid_mask!"

    v_clean = w3c_run._make_causal_gp_planner_views(clean_s)
    v_pois = w3c_run._make_causal_gp_planner_views(pois_s)
    gp_cfg = gp_mod.GPGatheralPlannerConfig(
        portfolio_mode="long_only", risk_aversion_gamma=5.0, cost_safety_margin=1.0, cost_mult=2.0
    )
    w_g_clean = gp_mod.rollout_gp_gatheral_weights(v_clean, scores, cfg=gp_cfg)
    w_g_pois = gp_mod.rollout_gp_gatheral_weights(v_pois, scores, cfg=gp_cfg)
    for wc, wp in zip(w_g_clean, w_g_pois, strict=True):
        assert np.array_equal(wc, wp), "T59-P0-04: GP planner leaked future t+1 open quality flags!"


def test_t59_p0_05_06_ho2o_drift_regime_lag2_and_cal_rl_locked_planner(tmp_path: Path) -> None:
    """`T59-P0-05/06`: `0` `O_{t+2}` drift leak, lag-2 ex-ante regime, `cal_rl`-locked planner."""
    import mars_titan.v15.campaigns.exact_gp_gatheral_planner as gp_mod
    import mars_titan.v15.stats.wave3c_reliability_ortho_and_fp as w3c_rel

    # 1. `T59-P0-05`: Perturbing future `O_{t+2}` (`open_px` at t=4) leaves GP weights 0..3 `0-XOR`.
    s_a = [_make_synthetic_session(17340 + i, n_assets=8, seed=55) for i in range(10)]
    s_b = [
        {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s.items()} for s in s_a
    ]
    s_b[4]["open_px"] = s_b[4]["open_px"] * 1.80
    s_b[4]["sim_real_gap_ret"] = s_b[4]["sim_real_gap_ret"] + 0.80
    va, meta_a = w3c_run._make_h_o2o_cal_rl_planner_views(s_a, w3=w3, w3c_rel=w3c_rel, np_mod=np)
    vb, _ = w3c_run._make_h_o2o_cal_rl_planner_views(s_b, w3=w3, w3c_rel=w3c_rel, np_mod=np)
    assert meta_a["t59_p0_05_causal_c2c_drift_preserved"] is True
    rng = np.random.default_rng(505)
    sc = [rng.normal(0.005, 0.015, size=(8,)).astype(np.float64) for _ in range(10)]
    gp_cfg = gp_mod.GPGatheralPlannerConfig(
        portfolio_mode="long_only", risk_aversion_gamma=5.0, cost_safety_margin=1.0, cost_mult=2.0
    )
    wa = gp_mod.rollout_gp_gatheral_weights(va, sc, cfg=gp_cfg)
    wb = gp_mod.rollout_gp_gatheral_weights(vb, sc, cfg=gp_cfg)
    for t_chk in range(4):
        assert np.array_equal(wa[t_chk], wb[t_chk]), f"T59-P0-05 O_{{t+2}} leak at t={t_chk}!"

    # 2. `T59-P0-06`: Replacing DEV with 100% halted sessions NEVER alters `sel_planner` or
    #    `cand_gp01_elig` (strictly `cal_rl`-locked!), AND zero-fill fails certification!
    splits_1, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_2, _ = _make_synthetic_mode_a_splits(n_assets=6)
    for s_dv in splits_2["dev"]:
        # Halt ALL assets in C++20 fill execution -> 0 fills on DEV!
        s_dv["sim_real_open_quality_flags_u16"].fill_(w3c_run.TAPE_OO_1_NON_EXEC_OPEN_MASK)

    cfg = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src3b",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_p06",
    )
    base_w3 = w3c_run._build_base_w3_config(cfg, w3=w3, use_ch_b_first_passage_legacy=True)
    enrich = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_1,
        cfg=cfg,
        actual_train_end_day=max(int(s["day_int"]) for s in splits_1["train"]),
        attach_neural_inputs=False,
        np_mod=np,
        torch_mod=torch,
    )
    w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_2,
        cfg=cfg,
        actual_train_end_day=max(int(s["day_int"]) for s in splits_2["train"]),
        attach_neural_inputs=False,
        np_mod=np,
        torch_mod=torch,
    )
    b1 = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_w3, device=torch.device("cpu"), enrichment_meta=enrich
    )
    # `M06` kill: Give `decoupled_head.head_a` clean positive alpha (`~+5%` raw = `2.5 * s_train`)
    # while keeping `head_b` calibrated so `splits_1` gets `cal_gp01_eligible=True` AND `>0` real
    # GP fills on DEV, while 100%-halted `splits_2` gets `0` DEV fills (exposing ANY DEV-peek!).
    gen_m6 = torch.Generator(device="cpu").manual_seed(606)
    head_a = b1["decoupled_head"].head_a
    a_last = head_a[-1] if isinstance(head_a, torch.nn.Sequential) else head_a
    with torch.no_grad():
        a_last.weight.copy_(
            torch.randn(a_last.weight.shape, generator=gen_m6, dtype=a_last.weight.dtype) * 0.8
        )
        if a_last.bias is not None:
            a_last.bias.fill_(2.5)
    snap = {
        "model_state_dict": {k: v.detach().clone() for k, v in b1["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b1["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b1["fp_head_b"].state_dict().items()
        },
    }
    ev1 = w3c_run._evaluate_wave3c_family_stack(
        b1,
        snapshots_by_epoch={1: snap},
        splits=splits_1,
        s_train=0.02,
        cfg=cfg,
        base_w3_cfg=base_w3,
        device=torch.device("cpu"),
        zero_ulp_off_verified=True,
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    ev2 = w3c_run._evaluate_wave3c_family_stack(
        b1,
        snapshots_by_epoch={1: snap},
        splits=splits_2,
        s_train=0.02,
        cfg=cfg,
        base_w3_cfg=base_w3,
        device=torch.device("cpu"),
        zero_ulp_off_verified=True,
        enrichment_meta=enrich,
        active_fm8_codes=(17,),
    )
    assert ev1["regime_ex_ante_lag_bars"] == 2
    assert ev1["selected_planner_raw"] == ev2["selected_planner_raw"]
    assert ev1["selected_planner_ortho_3l"] == ev2["selected_planner_ortho_3l"]
    for ck in ev1["candidates_2x_summary"]:
        assert (
            ev1["candidates_2x_summary"][ck]["gp01_eligible"]
            == ev2["candidates_2x_summary"][ck]["gp01_eligible"]
        )
    # Zero-fill DEV run MUST fail material-entry certification without flipping locked policy!
    assert ev1["selected_planner_raw"] == "gp_gatheral_repaired"
    assert ev1["gp01_dev_certified_raw"] is True
    assert ev2["gp01_dev_certified_raw"] is False
    assert ev2["international_sota_raw"]["checks"]["gp01_active_participation_pass"] is False


def test_t59_p0_07_and_750_mat_cg_grad_preservation_f1_dds_pad_and_ssl_cg(tmp_path: Path) -> None:
    """`T59-P0-07` + `#750`: MAT capture offset guard, F1 `_dds_ema_dir` pad, warmup & SSL stash."""
    # 1. `T59-P0-07`: Exact `allow_capture=(mat_calls_ep >= 1 and step_i % accum == 0)` in `R`!
    src_r = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3c_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    assert "allow_capture=(mat_calls_ep >= 1 and step_i % accum == 0)" in src_r
    assert [bool(1 >= 1 and off % 8 == 0) for off in range(8)] == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]

    # 2. `#750` F1 `_dds_ema_dir` padding cure (`23 -> 0` recaptures!)
    st_f1 = {
        "mem_3_fm8": {
            17: {
                "asset_ids": torch.arange(1, 9, dtype=torch.int64),
                "B_fast": torch.ones((8, 16), dtype=torch.float32),
                "B_fast_mom": torch.zeros((8, 16), dtype=torch.float32),
                "B_med": torch.zeros((8, 16), dtype=torch.float32),
                "B_slow": torch.zeros((8, 16), dtype=torch.float32),
                "_dds_ema_dir": torch.ones((8, 3, 16), dtype=torch.float32),
            }
        }
    }
    w3c_run._pad_titans_state_to_cap_wave3c(st_f1, 64, w3=w3, torch_mod=torch)
    dds_p = st_f1["mem_3_fm8"][17]["_dds_ema_dir"]
    assert dds_p.shape == (64, 3, 16)
    assert float(dds_p[:8].min().item()) == 1.0 and float(dds_p[8:].abs().max().item()) == 0.0

    # 3. `#761` Bonus warmup fix: `is_segment_start=True` on `dev[0]` does NOT wipe warmup!
    splits_w, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_w["dev"][0]["is_segment_start"] = True
    cfg_w = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_warm",
    )
    base_w = w3c_run._build_base_w3_config(cfg_w, w3=w3)
    b_w = w3c_run.build_wave3c_family_bundle(
        "F1",
        seed=42,
        cfg=cfg_w,
        base_w3_cfg=base_w,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
    )
    try:
        # Continuous `warmup -> dev` (`17534..17539 -> 17540`, gap=1 <= 30) with
        # `dev[0]["is_segment_start"] = True` MUST NOT reset memory!
        cont_warm = [_make_synthetic_session(17534 + i, n_assets=6, seed=33) for i in range(6)]
        pred_w = w3c_run._predict_split_wave3c(
            b_w,
            splits_w["dev"][:8],
            s_train=0.02,
            cfg=cfg_w,
            base_w3_cfg=base_w,
            device=torch.device("cpu"),
            active_fm8_codes=(17,),
            warmup_sessions=cont_warm,
        )
        assert pred_w["segment_gap_resets"] == 0, "Continuous warmup->dev MUST NOT reset memory!"
        # Genuine >30d gap (`13135 -> 17115`) MUST trigger exact 1 reset!
        gap_seq = [
            _make_synthetic_session(13135, n_assets=6),
            _make_synthetic_session(17115, n_assets=6),
        ]
        pred_g = w3c_run._predict_split_wave3c(
            b_w,
            gap_seq,
            s_train=0.02,
            cfg=cfg_w,
            base_w3_cfg=base_w,
            device=torch.device("cpu"),
            active_fm8_codes=(17,),
        )
        assert pred_g["segment_gap_resets"] == 1
    finally:
        b_w["wave3c_handle"].remove()

    # 4. `#750` `SSL_CG` stash-and-add preserves `g0 + g1` to exact `0-ULP`!
    lin = torch.nn.Linear(4, 2, bias=False)
    g0 = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.5, -0.5]], dtype=torch.float32)
    g1 = torch.tensor([[0.25, -0.5, 0.75, 1.0], [2.0, -1.5, 0.5, 3.0]], dtype=torch.float32)
    lin.weight.grad = g0.clone()

    class _MockSSLRunner:
        disabled = False

        def __init__(self) -> None:
            self._schema_runners: dict[Any, Any] = {}
            self.saw_allow_capture = False

        def try_step(self, s_d: Any, st: Any, sc: Any, *, allow_capture: bool) -> Any:
            _ = (s_d, sc)
            assert allow_capture is True
            assert lin.weight.grad is not None and float(lin.weight.grad.abs().max().item()) == 0.0
            self.saw_allow_capture = True
            lin.weight.grad.copy_(g1)
            return (torch.zeros(()), torch.zeros(()), torch.zeros((1,)), st, {})

    mock_r = _MockSSLRunner()
    s_fake = {"prices": torch.zeros((4, 4))}
    w3c_run._run_ssl_step_with_cg_stash(
        mock_r,
        lambda *_a: None,
        s_fake,
        {"ok": True},
        torch.tensor(1.0),
        step_i=1,
        accum=8,
        ssl_mods=[lin],
        ssl_all_params=list(lin.parameters()),
        eff_titans_cap=16,
        w3=w3,
        torch_mod=torch,
    )
    assert mock_r.saw_allow_capture is True
    assert torch.equal(lin.weight.grad, g0 + g1), "SSL_CG stash-and-add lost g0!"


def test_t59_p0_09_invalid_matured_valid_propagation_and_conformal_nan(tmp_path: Path) -> None:
    """`T59-P0-09`: Invalid matured rows -> `0-ULP` F3 RLS state & `0` conformal updates."""
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam
    import mars_titan.v15.stats.wave3c_reliability_ortho_and_fp as w3c_rel

    cfg = w3c_run.Wave3CMasteryConfig(
        families=("F3",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_p09",
    )
    base_w3 = w3c_run._build_base_w3_config(cfg, w3=w3)
    b_f3 = w3c_run.build_wave3c_family_bundle(
        "F3",
        seed=42,
        cfg=cfg,
        base_w3_cfg=base_w3,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
    )
    try:
        s0 = _make_synthetic_session(17120, n_assets=6, seed=9)
        _, st0 = w3._forward_standalone_wave3(
            b_f3["model"], s0, state=None, device=torch.device("cpu"), family="F3"
        )
        rls = b_f3["wave3c_handle"].module.rls
        g_pre, w_pre = rls._g_mat.clone(), rls._w_cur.clone()
        ent_inv = w3c_fam.MaturedOriginEntry(
            origin_day=17120,
            maturity_day=17122,
            origin_session_idx=0,
            maturity_session_idx=2,
            origin_x0=st0["last_x0"].detach().clone(),
            origin_reg=st0.get("last_regime_vec"),
            origin_batch=s0,
            origin_preds=torch.zeros((6, 1)),
            matured_targets=torch.full((6, 1), 1.0e6),
            asset_ids=s0["asset_ids"],
            matured_valid=torch.zeros((6,), dtype=torch.bool),
        )
        w3c_run._step_matured_wave3c(
            "F3",
            b_f3["model"],
            b_f3["wave3_handle"],
            b_f3["wave3c_handle"],
            st0,
            ent_inv,
            cur_day=17122,
            cur_session_idx=2,
            active_fm8_codes=(17,),
            eff_titans_cap=32,
            device=torch.device("cpu"),
            w3=w3,
            camp=camp,
            torch_mod=torch,
        )
        assert torch.equal(rls._g_mat, g_pre) and torch.equal(rls._w_cur, w_pre)
    finally:
        b_f3["wave3c_handle"].remove()

    # Conformal `realized_by_day` masks invalid `valid_h4==False` rows to `NaN` -> 0 updates!
    dev_inv = [_make_synthetic_session(17540 + i, n_assets=6, seed=91) for i in range(10)]
    for s in dev_inv:
        s["valid_h4"].fill_(False)
        s["y_h4"].fill_(999.0)
    pred_inv = {
        "preds": [np.zeros((6,), dtype=np.float64) for _ in dev_inv],
        "quantiles": [
            np.repeat(np.asarray(w3c_run.GAUSSIAN_Z_9, dtype=np.float64)[None, :] * 0.02, 6, axis=0)
            for _ in dev_inv
        ],
        "sigmas": [np.full((6,), 0.02, dtype=np.float64) for _ in dev_inv],
    }
    cres = w3c_run._run_online_conformal_v2_on_dev(
        dev_inv, pred_inv, use_raw_h_o2o=True, enabled=True, core_k=4, w3c_rel=w3c_rel, np_mod=np
    )
    assert cres["n_updates_core"] == 0 and cres["n_updates_tail"] == 0


def test_t59_p0_10_11_multihorizon_k8_member_csmfr_ssl_and_w3_maint_counts(tmp_path: Path) -> None:
    """`T59-P0-10/11`: 4-horizon grads, F5 K8 member loss=0.5, CS-MFR SSL, exact maint counts."""
    import mars_titan.v15.families.wave3b_clean_validated_upgrades as w3b_up

    # 1. `T59-P0-10`: F5 K8 member `[-1,+1,...]` (`mean==0`) vs `y==0` -> per-member loss `== 0.5`!
    mem = torch.ones((4, 8, 4), dtype=torch.float32, requires_grad=True)
    sign_k = torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]).view(1, 8, 1)
    mem_sym = mem * sign_k
    y_z = torch.zeros((4, 4), dtype=torch.float32)
    v_h = torch.ones((4, 4), dtype=torch.bool)
    sig_1 = torch.ones((4,), dtype=torch.float32)
    mat_1 = torch.tensor([17100, 17105, 17110, 17121], dtype=torch.int64)
    l_k8 = (
        sum(
            w3b_up.compute_matched_scale_4horizon_channel_a_loss(
                mem_sym[:, k_i, :],
                y_z,
                v_h,
                sigma_ref=sig_1,
                mat_days_h4=mat_1,
                actual_train_end_day=17149,
            )
            for k_i in range(8)
        )
        / 8.0
    )
    # Horizon 0 contributes 0.5*(1)^2 = 0.5; horizons 1..3 contribute positive Huber -> > 0.5!
    assert float(l_k8.item()) >= 0.5
    l_k8.backward()
    assert mem.grad is not None and float(mem.grad.abs().min().item()) > 0.0

    # 2. `T59-P0-10` Multi-horizon sensitivity (`5d, 10d, 21d`) in live `_train_single_family_seed`!
    splits_m, ssl_m = _make_synthetic_mode_a_splits(n_assets=6)
    splits_m["train"] = splits_m["train"][:4]
    end_d = 17200  # All 4 horizons matured!
    for s in splits_m["train"]:
        s["mat_days_h4"] = torch.tensor([end_d - 20, end_d - 15, end_d - 10, end_d - 1])
    cfg_m = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=0,
        optimizer="adamw",
        grad_accum_steps=4,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_mh",
    )
    base_m = w3c_run._build_base_w3_config(cfg_m, w3=w3)
    enrich_m = {
        "channel_a_dim": 15,
        "channel_b_dim": 12,
        "channel_c_dim": 5,
        "actual_train_end_day": end_d,
    }

    def _run_and_get_ch_a_w(h_perturb: int | None) -> torch.Tensor:
        sp_c = {
            k: [
                {kk: (vv.clone() if isinstance(vv, torch.Tensor) else vv) for kk, vv in s.items()}
                for s in v
            ]
            for k, v in splits_m.items()
        }
        if h_perturb is not None:
            for s in sp_c["train"]:
                s["y_h4"][:, h_perturb] += 0.5
        b = w3c_run.build_wave3c_family_bundle(
            "F1",
            seed=42,
            cfg=cfg_m,
            base_w3_cfg=base_m,
            device=torch.device("cpu"),
            enrichment_meta=enrich_m,
            active_fm8_codes=(17,),
        )
        try:
            w3c_run._train_single_family_seed_wave3c(
                b,
                splits=sp_c,
                ssl_sessions=[],
                s_train=0.02,
                cfg=cfg_m,
                base_w3_cfg=base_m,
                device=torch.device("cpu"),
                enrichment_meta=enrich_m,
                active_fm8_codes=(17,),
            )
            return torch.cat(
                [p.detach().reshape(-1).clone() for p in b["decoupled_head"].params_channel_a()]
            )
        finally:
            b["wave3c_handle"].remove()

    w_ref = _run_and_get_ch_a_w(None)
    for h_idx in (1, 2, 3):
        w_p = _run_and_get_ch_a_w(h_idx)
        assert not torch.equal(w_ref, w_p), f"T59-P0-10: Horizon {h_idx} had ZERO SFT gradient!"

    # 3. `T59-P0-11`: BOTH `w3_handle` & `w3c_handle` maintenance fire exact == total opt steps
    #    in BOTH SSL (with CS-MFR!) & SFT!
    cfg_mt = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        epochs=1,
        snapshot_epochs=(1,),
        ssl_epochs=1,
        w_pre2000=0.0,
        optimizer="adamw",
        grad_accum_steps=2,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_maint",
    )
    base_mt = w3c_run._build_base_w3_config(cfg_mt, w3=w3)
    b_mt = w3c_run.build_wave3c_family_bundle(
        "F1",
        seed=42,
        cfg=cfg_mt,
        base_w3_cfg=base_mt,
        device=torch.device("cpu"),
        enrichment_meta=enrich_m,
        active_fm8_codes=(17,),
    )
    try:
        cnts = {"w3": 0, "w3c": 0}
        orig_w3_m = b_mt["wave3_handle"].post_step_maintenance
        orig_w3c_m = b_mt["wave3c_handle"].post_step_maintenance

        def _cnt_w3(*a: Any, **kw: Any) -> Any:
            cnts["w3"] += 1
            return orig_w3_m(*a, **kw)

        def _cnt_w3c(*a: Any, **kw: Any) -> Any:
            cnts["w3c"] += 1
            return orig_w3c_m(*a, **kw)

        b_mt["wave3_handle"].post_step_maintenance = _cnt_w3
        b_mt["wave3c_handle"].post_step_maintenance = _cnt_w3c
        tr_mt = w3c_run._train_single_family_seed_wave3c(
            b_mt,
            splits=splits_m,
            ssl_sessions=splits_m["train"],
            s_train=0.02,
            cfg=cfg_mt,
            base_w3_cfg=base_mt,
            device=torch.device("cpu"),
            enrichment_meta=enrich_m,
            active_fm8_codes=(17,),
        )
        assert tr_mt["ssl_summary"]["use_csmfr_ssl"] is True
        exp_opt = 2 + 2  # 4 sessions / accum=2 in SSL + 4 sessions / accum=2 in SFT!
        assert cnts["w3"] == exp_opt and cnts["w3c"] == exp_opt
    finally:
        b_mt["wave3c_handle"].remove()


def test_t59_p0_12_off_fp64_scaling_and_full_parity(tmp_path: Path) -> None:
    """`T59-P0-12`: Exact `FP64(mu) * FP64(scale)` (`0-ULP` vs FP32 cast drift) & OFF RNG parity."""
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam

    s0 = _make_synthetic_session(17120, n_assets=6, seed=12)
    cfg = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_p12",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True).effective(),
    )
    base_w3 = w3c_run._build_base_w3_config(cfg, w3=w3)
    res_z = w3c_run.verify_wave3c_zero_ulp_off_invariance(
        "F1", s0, cfg=cfg, base_w3_cfg=base_w3, device=torch.device("cpu"), active_fm8_codes=(17,)
    )
    assert res_z["pass"] is True

    b_off = w3c_run.build_wave3c_family_bundle(
        "F1",
        seed=42,
        cfg=cfg,
        base_w3_cfg=base_w3,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
    )
    try:
        eval_fn, _, _, _ = w3c_run._build_wave3c_eval_and_mat_runners(
            b_off,
            s_train=0.02,
            cfg=cfg,
            base_w3_cfg=base_w3,
            device=torch.device("cpu"),
            active_fm8_codes=(17,),
            eff_titans_cap=32,
            stream=None,
            mat_stage="mat_eval",
            w3=w3,
            camp=camp,
            w3c_fam=w3c_fam,
            torch_mod=torch,
        )
        # `M11` kill: Nonzero `decoupled_head` weights ensure `mu_t != 0` so FP32 vs FP64 differs!
        gen_m11 = torch.Generator(device="cpu").manual_seed(1111)
        with torch.no_grad():
            for p_d3 in b_off["decoupled_head"].parameters():
                p_d3.copy_(torch.randn(p_d3.shape, generator=gen_m11, dtype=p_d3.dtype) * 0.35)
        b_off["model"].eval()
        with torch.no_grad():
            outs, _ = eval_fn(s0, None)
        mu_sc_got, _, _, _, mu_t_got = outs[0], outs[1], outs[2], outs[3], outs[4]
        assert float(mu_t_got.abs().max().item()) > 1e-4, "M11: mu_t must be nonzero!"
        assert mu_sc_got.dtype == torch.float64
        expected_fp64 = mu_t_got.to(dtype=torch.float64) * s0["dds_sigma"].to(dtype=torch.float64)
        assert torch.equal(mu_sc_got, expected_fp64), "T59-P0-12: mu_sc was not exact FP64 product!"
    finally:
        b_off["wave3c_handle"].remove()


def test_t59_p0_16_f5_singular_fm8_key_and_3clock_location_alignment(tmp_path: Path) -> None:
    """`T59-P0-16`: F5 singular `fm8_partition_id` `0-XOR` + `ep_a != ep_b_dist` location align."""
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam

    # 1. Singular `"fm8_partition_id"` key on F5 `_eval_step_w3c`: CN=35 poison -> `0-ULP` on US=17!
    cfg_f5 = w3c_run.Wave3CMasteryConfig(
        families=("F5",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_f5_fm8",
    )
    base_f5 = w3c_run._build_base_w3_config(cfg_f5, w3=w3)
    b_f5 = w3c_run.build_wave3c_family_bundle(
        "F5",
        seed=42,
        cfg=cfg_f5,
        base_w3_cfg=base_f5,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17, 35),
    )
    try:
        eval_fn, _, _, _ = w3c_run._build_wave3c_eval_and_mat_runners(
            b_f5,
            s_train=0.02,
            cfg=cfg_f5,
            base_w3_cfg=base_f5,
            device=torch.device("cpu"),
            active_fm8_codes=(17, 35),
            eff_titans_cap=32,
            stream=None,
            mat_stage="mat_eval",
            w3=w3,
            camp=camp,
            w3c_fam=w3c_fam,
            torch_mod=torch,
        )
        b_f5["model"].eval()
        for xm in b_f5.get("w3c_extra_mods", ()):
            xm.eval()
        s_a = _make_synthetic_session(17120, n_assets=6, seed=16)
        s_a.pop("fm8_partition_ids", None)
        s_a["fm8_partition_id"] = torch.tensor([17, 17, 17, 17, 35, 35], dtype=torch.int64)
        s_b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s_a.items()}
        s_b["prices"][4:] += 50.0
        s_b["channel_a_features"][4:] += 50.0
        b_f5["f5_tabm_k8"].reset_memory()
        with torch.no_grad():
            o_a, _ = eval_fn(s_a, None)
        dc_a = b_f5["f5_tabm_k8"]._dc_ema.detach().clone()
        b_f5["f5_tabm_k8"].reset_memory()
        with torch.no_grad():
            o_b, _ = eval_fn(s_b, None)
        dc_b = b_f5["f5_tabm_k8"]._dc_ema.detach().clone()
        assert torch.equal(o_a[0][:4], o_b[0][:4]), (
            "T59-P0-16: CN=35 leaked into US=17 via fm8 key!"
        )
        # `M12` kill: Directly verify US=17 slot of per-FM8 `_dc_ema` is nonzero & `0-ULP` equal!
        us_slot = b_f5["f5_tabm_k8"]._dc_codes.index(17)
        cn_slot = b_f5["f5_tabm_k8"]._dc_codes.index(35)
        assert float(dc_a[us_slot].abs().max().item()) > 0.0
        assert torch.equal(dc_a[us_slot], dc_b[us_slot]), (
            "M12: CN=35 leaked into US=17 _dc_ema via singular fm8_partition_id key!"
        )
        assert not torch.equal(dc_a[cn_slot], dc_b[cn_slot])
    finally:
        b_f5["wave3c_handle"].remove()

    # 2. `ep_a != ep_b_dist` 3-clock location alignment: shifted `ep_b_dist` re-anchors onto `ep_a`!
    splits_3c, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_3c = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src3c",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_3c_loc",
        switches=w3c_run.Wave3CSwitches(use_ortho_3l=False, use_chb_cal_v2=False),
    )
    base_3c = w3c_run._build_base_w3_config(cfg_3c, w3=w3, use_ch_b_first_passage_legacy=True)
    enrich_3c = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_3c,
        cfg=cfg_3c,
        actual_train_end_day=max(int(s["day_int"]) for s in splits_3c["train"]),
        attach_neural_inputs=False,
        np_mod=np,
        torch_mod=torch,
    )
    b_3c = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_3c, device=torch.device("cpu"), enrichment_meta=enrich_3c
    )
    snap_1 = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_3c["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_3c["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_3c["fp_head_b"].state_dict().items()
        },
    }
    snap_2 = {
        k: {kk: (vv.clone() + (0.001 if k == "model_state_dict" else 0.0)) for kk, vv in v.items()}
        for k, v in snap_1.items()
    }
    z9 = np.asarray(w3c_run.GAUSSIAN_Z_9, dtype=np.float64)[None, :]
    orig_pred = w3c_run._predict_split_wave3c
    call_ep = {"idx": 0}

    def _mock_pred(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        is_ep1 = call_ep["idx"] < 3
        call_ep["idx"] += 1
        is_c2 = len(sessions) == len(splits_3c["cal_stage2"]) and int(
            sessions[0]["day_int"]
        ) == int(splits_3c["cal_stage2"][0]["day_int"])
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            if is_ep1:
                # ep1: perfect mean (`ep_a == 1`), HUGE spread (loses `ep_b_dist` on `cal_stage2`)!
                preds_o.append(yt.copy())
                qs_o.append(yt[:, None] + 1.0 * z9)
            else:
                # ep2: shifted mean on DEV (`+0.50`) + tight spread (`ep_b_dist == 2`)!
                bias = 0.0 if is_c2 else 0.50
                preds_o.append(yt + bias + (0.2 if is_c2 else 0.0))
                qs_o.append((yt + bias)[:, None] + 0.002 * z9)
            sigs_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    w3c_run._predict_split_wave3c = _mock_pred  # type: ignore[assignment]
    try:
        ev_3c = w3c_run._evaluate_wave3c_family_stack(
            b_3c,
            snapshots_by_epoch={1: snap_1, 2: snap_2},
            splits=splits_3c,
            s_train=0.02,
            cfg=cfg_3c,
            base_w3_cfg=base_3c,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enrich_3c,
            active_fm8_codes=(17,),
        )
    finally:
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]
    assert ev_3c["evaluated_epochs"]["epoch_A"] == 1
    assert ev_3c["evaluated_epochs"]["epoch_B_dist"] == 2
    assert (
        ev_3c["chb_cal_v2"]["crps_issued_9q_location_aligned"]
        < ev_3c["chb_cal_v2"]["crps_issued_9q_raw"] * 0.25
    )


def test_t59_p0_17_sota_scorecard_perfect_oracle_passes_and_missing_fails(tmp_path: Path) -> None:
    """`T59-P0-17`: Perfect oracle passes SOTA `rank_ic/icir/oos_r2` + honest `3C-0` receipts."""
    splits_o, _ = _make_synthetic_mode_a_splits(n_assets=8)
    cfg_o = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src_o",
        families=("F1",),
        seeds=(42,),
        breadth=8,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_oracle",
    )
    base_o = w3c_run._build_base_w3_config(cfg_o, w3=w3, use_ch_b_first_passage_legacy=True)
    enrich_o = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_o = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_o, device=torch.device("cpu"), enrichment_meta=enrich_o
    )
    snap_o = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_o["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_o["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_o["fp_head_b"].state_dict().items()
        },
    }
    z9 = np.asarray(w3c_run.GAUSSIAN_Z_9, dtype=np.float64)[None, :]
    orig_pred = w3c_run._predict_split_wave3c

    def _oracle_pred(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            rng_o = np.random.default_rng(17000 + int(s["day_int"]))
            # Tiny deterministic noise gives realistic daily IC variance (`std > 0` -> finite ICIR!)
            yp = yt + rng_o.normal(0.0, 0.004, size=yt.shape)
            preds_o.append(yp)
            qs_o.append(yp[:, None] + 0.004 * z9)
            sigs_o.append(np.full((yt.size,), 0.004, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.004, dtype=np.float64))
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    w3c_run._predict_split_wave3c = _oracle_pred  # type: ignore[assignment]
    try:
        rep_o = w3c_run.run_zero_retrain_3c0(
            cfg_o,
            injected_splits=splits_o,
            injected_snapshots={("F1", 42): {1: snap_o}},
            injected_enrichment_meta=enrich_o,
        )
    finally:
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]

    assert "zero_ulp_off_receipts" in rep_o and rep_o["zero_ulp_off_receipts"]["F1"]["pass"] is True
    r0 = rep_o["runs"][0]
    st = r0["dev_prediction_stats"]
    assert st["rank_ic_raw"] is not None and st["rank_ic_raw"] > 0.85
    assert st["icir_raw"] is not None and st["icir_raw"] > 1.0
    assert st["r2_zero_raw"] is not None and st["r2_zero_raw"] > 0.85
    assert r0["international_sota_raw"]["checks"]["rank_ic_gt_0_0439"] is True
    assert r0["international_sota_raw"]["checks"]["icir_gt_0_300"] is True
    assert r0["international_sota_raw"]["checks"]["oos_r2_gt_0_0079"] is True
    # `3C-0` MUST NOT hardcode `"HEALTHY_GENERALIZATION"`!
    assert r0["mem_gate_regime_label"] == "NOT_EVALUATED_3C0"
    assert r0["international_sota_raw"]["checks"]["zero_mem_overfit_underfit_pass"] is False


def test_t59_p1_snapshot_order_lp_frozen_bytes_and_modality_mask(tmp_path: Path) -> None:
    """`T59-P1-01/10/12/13`: Fail-closed snap/sidecar, LP `0`-byte trunk, `modality_mask`, ES05."""
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    # 1. `P1-12`: Missing `.sha256` sidecar fails closed & fallback ckpt reads real `epoch=7`!
    src_fb = tmp_path / "fb_3b"
    ck_dir = src_fb / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    fb_p = ck_dir / "US_F1_s42_wave3.pt"
    torch.save({"epoch": 7, "model_state_dict": {}}, fb_p)
    with pytest.raises(RuntimeError, match="SHA256_SIDECAR_MISSING"):
        w3c_run._discover_frozen_3b_snapshots(src_fb, market="US", family="F1", seed=42)
    camp.atomic_torch_save_with_sha256({"epoch": 7, "model_state_dict": {}}, fb_p)
    disc_fb = w3c_run._discover_frozen_3b_snapshots(src_fb, market="US", family="F1", seed=42)
    assert list(disc_fb.keys()) == [7]

    # 2. `P1-12`: `_load_snap` fails closed when an active module's state_dict is `None`!
    splits_p1, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_p1 = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=src_fb,
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_p1_snap",
    )
    base_p1 = w3c_run._build_base_w3_config(cfg_p1, w3=w3, use_ch_b_first_passage_legacy=True)
    enrich_p1 = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_p1 = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_p1, device=torch.device("cpu"), enrichment_meta=enrich_p1
    )
    bad_snap = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_p1["model"].state_dict().items()},
        "decoupled_head_state_dict": None,  # Active `d3_head` missing -> MUST fail closed!
    }
    with pytest.raises(RuntimeError, match="SNAPSHOT_STATE_DICT_MISSING"):
        w3c_run._evaluate_wave3c_family_stack(
            b_p1,
            snapshots_by_epoch={1: bad_snap},
            splits=splits_p1,
            s_train=0.02,
            cfg=cfg_p1,
            base_w3_cfg=base_p1,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enrich_p1,
            active_fm8_codes=(17,),
        )

    # 3. `P1-10`: Canonical `"modality_mask"` col 4 updated & `era_tags["charts"] == 0`!
    for s in splits_p1["train"]:
        s["modality_mask"] = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 1.0]] * 6, dtype=torch.float32)
        s["era_tags"] = {"prices": 0, "charts": 2}
    w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_p1,
        cfg=cfg_p1,
        actual_train_end_day=max(int(s["day_int"]) for s in splits_p1["train"]),
        attach_neural_inputs=True,
        np_mod=np,
        torch_mod=torch,
    )
    assert float(splits_p1["train"][-1]["modality_mask"][:, 4].max().item()) > 0.0
    assert splits_p1["train"][-1]["era_tags"]["charts"] == 0

    # 4. `P1-01`: LP-FT epoch 1 frozen trunk has `0`-byte drift even with `weight_decay=0.1`!
    splits_lp, _ = _make_synthetic_mode_a_splits(n_assets=6)
    splits_lp["train"] = splits_lp["train"][:4]
    cfg_lp = w3c_run.Wave3CMasteryConfig(
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        epochs=2,
        snapshot_epochs=(1, 2),
        ssl_epochs=0,
        optimizer="adamw",
        weight_decay=0.1,
        grad_accum_steps=2,
        use_cudagraph=False,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_lp",
    )
    base_lp = w3c_run._build_base_w3_config(cfg_lp, w3=w3)
    b_lp = w3c_run.build_wave3c_family_bundle(
        "F1",
        seed=42,
        cfg=cfg_lp,
        base_w3_cfg=base_lp,
        device=torch.device("cpu"),
        enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
        active_fm8_codes=(17,),
    )
    try:
        trunk_init = {n: p.detach().cpu().clone() for n, p in b_lp["model"].named_parameters()}
        tr_lp = w3c_run._train_single_family_seed_wave3c(
            b_lp,
            splits=splits_lp,
            ssl_sessions=[],
            s_train=0.02,
            cfg=cfg_lp,
            base_w3_cfg=base_lp,
            device=torch.device("cpu"),
            enrichment_meta={"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5},
            active_fm8_codes=(17,),
        )
        ep1_sd = tr_lp["_in_memory_snapshots"][1]["model_state_dict"]
        for pname, p0 in trunk_init.items():
            assert torch.equal(p0, ep1_sd[pname]), (
                f"T59-P1-01: Frozen LP trunk param {pname} drifted during epoch 1!"
            )
    finally:
        b_lp["wave3c_handle"].remove()

    # 5. `P1-13`: `_piecewise_linear_mean_9q_fp64` exact on tied knots (`q01 == q05 == -0.02`)!
    q_tied = np.full((3, 9), -0.02, dtype=np.float64)
    assert abs(float(w3c_run._piecewise_linear_mean_9q_fp64(q_tied, np)[0]) - (-0.02)) < 1e-15


def test_round4_m4_sb_p0_01_to_04_adaptive_corek_pro6000_breadth_ssl_rank_and_fp18(
    tmp_path: Path,
) -> None:
    """`#822/#838`: Adaptive `core_k`, PRO 6000 `breadth>256`, SSL rank, `w_h4_eff`, FP18."""
    # 1. `[M4-P0-01 / SB-P0-01]`: Adaptive `core_k` (`64 @ 256`, `256 @ 1024`, `500 @ 4000`)
    #    AND Kish-weighted `cal_stage2` `loss_a` gives Core-64 `90%` / Tail-192 `10%` at `N=256`!
    assert w3c_run._resolve_wave3c_core_k(64) == 64
    assert w3c_run._resolve_wave3c_core_k(256) == 64
    assert w3c_run._resolve_wave3c_core_k(1024) == 256
    assert w3c_run._resolve_wave3c_core_k(4000) == 500
    s256 = _make_synthetic_session(17160, n_assets=256, seed=256)
    s256["adv_usd"] = torch.linspace(256e6, 1e6, 256, dtype=torch.float32)  # 0..63 = Core64
    y256 = torch.zeros((256, 4), dtype=torch.float32)
    s256["y_h4"] = y256
    s256["valid_h4"] = torch.ones((256, 4), dtype=torch.bool)
    p_tail_err = np.zeros((256,), dtype=np.float64)
    p_tail_err[64:] = 1.0  # Pure Tail-192 error = 1.0, Core-64 error = 0.0!
    q_zero = np.zeros((256, 9), dtype=np.float64)
    c2_k = w3c_run._compute_cal_stage2_3clock_losses(
        [s256],
        {"preds": [p_tail_err], "quantiles": [q_zero]},
        use_raw_h_o2o=True,
        core_k=w3c_run._resolve_wave3c_core_k(256),
        np_mod=np,
    )
    # Under `90/10` Kish weighting, pure Tail-192 error=1.0 -> `loss_a == 0.10` (vs `0.75` uniform!)
    assert abs(float(c2_k["loss_a"][0]) - 0.10) < 1e-12

    # 2. `[M4-P0-02]`: PRO 6000 (`max_vram_mib > 5400`) accepts `breadth=512..15000` on disk,
    #    RTX 5050 (`5400`) rejects `4000`, AND `_install_physical_mode_a_slice_guard` overrides
    #    `max_assets` to `target_breadth=512` (never truncating `breadth > 256` to `64`)!
    cfg_pro = w3c_run.Wave3CMasteryConfig(
        breadth=1024,
        max_vram_mib=86016.0,
        device="cpu",
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_pro",
    )
    base_pro = w3c_run._build_base_w3_config(cfg_pro, w3=w3)
    assert base_pro.layer0.breadth == 256

    class _CapLoader:
        def __init__(self) -> None:
            self.seen_max_assets = 0

        def _load_npy(self, relpath: str, *, mmap_mode: str | None = "r") -> np.ndarray:
            _ = (relpath, mmap_mode)
            return np.array([17100, 17101, 17102], dtype=np.int64)

        def _load_flat_panel_market(
            self, market: str, *, max_assets: int, **kw: Any
        ) -> list[dict[str, Any]]:
            _ = (market, kw)
            self.seen_max_assets = int(max_assets)
            return [{"day_int": 17100}]

    cldr = _CapLoader()
    w3c_run._install_physical_mode_a_slice_guard(
        cldr, history_mode="recent_1008", np_mod=np, target_breadth=512
    )
    cldr._load_flat_panel_market("US", max_assets=256, min_day=14610, max_day=18627, max_sessions=0)
    assert cldr.seen_max_assets == 512

    # 3. `[M4-P0-03 / SB-P0-02]`: SSL uses feasible `RankPreservingGramCovRegularizer` (not primal!)
    src_r = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3c_5family_mastery_campaign.py"
    ).read_text(encoding="utf-8")
    assert "compute_primal_cov_rank_floor_loss" not in src_r
    assert "rank_reg(h_ssl, fm8_partition_id=fm8_ssl)" in src_r

    # 4. `[SB-P0-04]`: `has_finite_fp_clock` requires `>= 18` finite FP days (10 falls back).
    assert "int(np.sum(np.isfinite(arr))) >= 18" in src_r
    assert "* w_samp_t + aux_reg" not in src_r
    assert "* w_samp_t\n                    + aux_reg" not in src_r


def test_hypothesis_t6c_slice_b_quadrature_core_k_vram_and_epoch_seals() -> None:
    """Permanent deterministic `Hypothesis` invariants for Slice-B P0-04, P0-05 & P0-07."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, database=None, max_examples=25, deadline=None)
    @given(
        base=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        gaps=st.lists(
            st.floats(min_value=0.0, max_value=0.1, allow_nan=False, allow_infinity=False),
            min_size=8,
            max_size=8,
        ),
        shift=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def _prop_quadrature(base: float, gaps: list[float], shift: float) -> None:
        knots = np.cumsum([base, *gaps], dtype=np.float64)
        q = knots[None, :]
        m_got = float(w3c_run._piecewise_linear_mean_9q_fp64(q, np)[0])
        # Exact continuous integral over [0, 1] with linear continuation on [0, 0.01] & [0.99, 1]
        p = np.asarray(w3c_run.QUANTILE_LEVELS_9, dtype=np.float64)
        slope_lo = (knots[1] - knots[0]) / (p[1] - p[0])
        q_at_0 = knots[0] - slope_lo * p[0]
        slope_hi = (knots[-1] - knots[-2]) / (p[-1] - p[-2])
        q_at_1 = knots[-1] + slope_hi * (1.0 - p[-1])
        u_all = np.concatenate([[0.0], p, [1.0]])
        q_all = np.concatenate([[q_at_0], knots, [q_at_1]])
        m_exact = float(np.sum(0.5 * (q_all[:-1] + q_all[1:]) * np.diff(u_all)))
        assert abs(m_got - m_exact) < 1e-12
        m_shift = float(w3c_run._piecewise_linear_mean_9q_fp64(q + shift, np)[0])
        assert abs(m_shift - (m_got + shift)) < 1e-12

    @settings(derandomize=True, database=None, max_examples=30, deadline=None)
    @given(
        breadth=st.integers(min_value=4, max_value=15300),
        bad_vram=st.one_of(
            st.floats(min_value=86016.01, max_value=1e9, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-1e6, max_value=0.0, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
            st.just(float("inf")),
        ),
    )
    def _prop_breadth_and_vram(breadth: int, bad_vram: float) -> None:
        ck = w3c_run._resolve_wave3c_core_k(breadth)
        assert 1 <= ck <= min(breadth, 500)
        assert w3c_run._is_disk_breadth_supported(breadth, max_vram_mib=86016.0) is True
        assert w3c_run._is_disk_breadth_supported(breadth, max_vram_mib=bad_vram) is False

    @settings(derandomize=True, database=None, max_examples=25, deadline=None)
    @given(
        days=st.lists(st.integers(min_value=10000, max_value=20500), min_size=1, max_size=32),
        hi_u64=st.integers(min_value=(1 << 63), max_value=(1 << 64) - 1),
        endian=st.sampled_from(["<u8", ">u8"]),
    )
    def _prop_epoch_seal(days: list[int], hi_u64: int, endian: str) -> None:
        arr_i64 = np.asarray(days, dtype=np.int64)
        sel = w3c_run._compute_physical_sealed_row_selector(
            arr_i64, min_day=None, max_day=20500, np_mod=np
        )
        kept = arr_i64[sel]
        for d in kept.tolist():
            assert d <= w3c_run.DEV_END_DAY
            assert not (w3c_run.RESERVE_2006_START_DAY <= d <= w3c_run.RESERVE_2009_END_DAY)
        bad_u64 = np.array([hi_u64, 17533], dtype=endian)
        with pytest.raises(ValueError, match="EPOCH_UINT_OVERFLOW"):
            w3c_run._compute_physical_sealed_row_selector(
                bad_u64, min_day=None, max_day=18627, np_mod=np
            )

    _prop_quadrature()
    _prop_breadth_and_vram()
    _prop_epoch_seal()


def test_t6c_slice_b_p0_02_04_05_06_07_08_kill_suite(tmp_path: Path) -> None:
    """Exact deterministic kill-tests for ALL 6 `#975/#981` Slice-B P0s + P1 fixes."""
    import dataclasses

    import mars_titan.v15.families.wave3c_standalone_5family_upgrades as w3c_fam

    # --- 1. `T6C-M-P0-02` (`R:1519`): Forward `active_fm8_codes` to ALL 5 families & reject bad ---
    cfg_base = w3c_run.Wave3CMasteryConfig(
        breadth=64,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_t6c",
    )
    for fam, key in (
        ("F1", "f1_cfg"),
        ("F2", "f2_cfg"),
        ("F3", "f3_cfg"),
        ("F4", "f4_cfg"),
        ("F5", "f5_cfg"),
    ):
        res_cfg = w3c_run._build_family_w3c_cfg(
            fam, cfg=cfg_base, ch_a_dim=15, active_fm8_codes=(17, 35), w3c_fam=w3c_fam
        )
        assert res_cfg[key].active_fm8_codes == (17, 35)
        for bad_codes in ((0,), (17, 17), (17, 99), ()):
            with pytest.raises(ValueError, match="INVALID_FM8_CODES"):
                w3c_run._build_family_w3c_cfg(
                    fam, cfg=cfg_base, ch_a_dim=15, active_fm8_codes=bad_codes, w3c_fam=w3c_fam
                )

    # --- 2. `T6C-M-P0-04`: `mmap_mode=None` lazy-before-slice seal + `<u8`/`>u8` uint64 block ---
    epochs_all = np.array(
        list(range(13120, 13149))
        + [13500, 14000, 14609]
        + list(range(14610, 14645))
        + [18628, 19000, 19723],
        dtype=np.int64,
    )
    bad_rows = {29, 30, 31, 67, 68, 69}

    class _LazyPoison:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape

        def __getitem__(self, key: Any) -> np.ndarray:
            rk = key[0] if isinstance(key, tuple) else key
            if isinstance(rk, slice):
                touched = set(range(*rk.indices(self._data.shape[0])))
            else:
                touched = set(np.asarray(rk, dtype=np.int64).reshape(-1).tolist())
            hit = touched & bad_rows
            if hit:
                raise RuntimeError(f"POISON_FORBIDDEN_ROW_DEREFERENCE: rows={sorted(hit)}")
            return self._data[key]

    class _StrictMmapLoader:
        def __init__(self) -> None:
            self._vals = np.ones((epochs_all.size, 4), dtype=np.float64)
            self.seen_max_assets: list[int] = []

        def _load_npy(self, relpath: str, *, mmap_mode: str | None = "r") -> Any:
            if relpath.endswith("session_epochs.npy"):
                return epochs_all
            if mmap_mode is None:
                raise RuntimeError(f"POISON_FORBIDDEN_ROW_DEREFERENCE: rows={sorted(bad_rows)}")
            return _LazyPoison(self._vals)

        def _load_flat_panel_market(
            self, market: str, *, max_assets: int, **kw: Any
        ) -> list[dict[str, Any]]:
            _ = kw
            self.seen_max_assets.append(int(max_assets))
            base = f"dataset_v14_complete/panels/{market}"
            ep = np.asarray(self._load_npy(f"{base}/session_epochs.npy", mmap_mode=None))
            px = self._load_npy(f"{base}/close_adj.npy", mmap_mode=None)
            assert isinstance(px, np.ndarray) and px.shape[0] == ep.shape[0]
            return [{"day_int": int(d)} for d in ep.tolist()]

    ldr_m = _StrictMmapLoader()
    w3c_run._install_physical_mode_a_slice_guard(ldr_m, history_mode="modern_1764", np_mod=np)
    rows_ok = ldr_m._load_flat_panel_market(
        "US", max_assets=64, min_day=14610, max_day=18627, max_sessions=0
    )
    assert len(rows_ok) == 35

    for endian in ("<u8", ">u8"):
        u64_bad = np.array([2**64 - 1, 17533], dtype=endian)
        with pytest.raises(ValueError, match="EPOCH_UINT_OVERFLOW"):
            w3c_run._compute_physical_sealed_row_selector(
                u64_bad, min_day=None, max_day=18627, np_mod=np
            )
    with pytest.raises(TypeError, match="EPOCH_DAYS_MASKED_ARRAY_FORBIDDEN"):
        w3c_run._compute_physical_sealed_row_selector(
            np.ma.array([17533, 17534], mask=[False, True]),
            min_day=None,
            max_day=18627,
            np_mod=np,
        )
    with pytest.raises(TypeError, match="EPOCH_DAYS_BOOL_FORBIDDEN"):
        w3c_run._compute_physical_sealed_row_selector(
            [True, 17533], min_day=None, max_day=18627, np_mod=np
        )

    # --- 3. `T6C-M-P0-05`: Exact `max_assets=4..15300`, padded UID `0`, finite VRAM <= 86016 ---
    for req_b in (4, 31, 63, 64, 96, 256, 1024, 4000, 15300):
        ldr_b = _StrictMmapLoader()
        w3c_run._install_physical_mode_a_slice_guard(
            ldr_b, history_mode="modern_1764", np_mod=np, target_breadth=req_b
        )
        ldr_b._load_flat_panel_market(
            "US", max_assets=64, min_day=14610, max_day=18627, max_sessions=0
        )
        assert ldr_b.seen_max_assets == [req_b]
    assert w3c_run._resolve_wave3c_core_k(4) == 4
    assert w3c_run._resolve_wave3c_core_k(31) == 31
    assert w3c_run._resolve_wave3c_core_k(63) == 63

    for bad_v in (86017.0, float("nan"), float("inf"), 0.0, -5.0):
        with pytest.raises(ValueError, match="VRAM_CEILING_POLICY_BREACH"):
            w3c_run.Wave3CMasteryConfig(max_vram_mib=bad_v)

    # Padded UID `0` & `-1` MUST NOT trigger `KeyError` in `attach_wave3c_signals_and_fp_v2`!
    splits_pad, _ = _make_synthetic_mode_a_splits(n_assets=6)
    for lst in splits_pad.values():
        for s in lst:
            s["asset_ids"] = torch.tensor([1, 2, 3, 4, 0, -1], dtype=torch.int64)
    w3c_run.attach_wave3c_signals_and_fp_v2(
        splits_pad,
        cfg=dataclasses.replace(cfg_base, breadth=6),
        actual_train_end_day=max(int(s["day_int"]) for s in splits_pad["train"]),
        attach_neural_inputs=True,
        np_mod=np,
        torch_mod=torch,
    )
    assert bool(splits_pad["train"][0]["fp_valid"][4].item()) is False
    assert bool(splits_pad["train"][0]["fp_valid"][5].item()) is False
    assert float(np.abs(splits_pad["train"][0]["soft_clusters"][4]).max()) == 0.0

    # --- 4. `T6C-M-P0-06`: Missing/contradictory maturity, `fp_mat_day=-1`, `mat <= cutoff` ---
    s_contrad = _make_synthetic_session(17000, n_assets=6)
    s_contrad["mat_day_h4_0"] = 17000
    s_contrad["mat_days_h4"] = torch.tensor([17006, 17010, 17015, 17025], dtype=torch.int64)
    assert w3c_run._resolve_session_h4_maturity_day(s_contrad, torch_mod=torch) is None
    s_contrad["mat_day_h4_0"] = None
    assert w3c_run._resolve_session_h4_maturity_day(s_contrad, torch_mod=torch) is None

    # `#993` Live RTX 5050 DEV-tail catch: `cur_day=18625/18626/18627`, `mat_day=18627/18629/19723`!
    import mars_titan.v15.stats.wave3c_reliability_ortho_and_fp as w3c_rel

    s_dt0 = _make_synthetic_session(18625, n_assets=6, seed=21)
    s_dt0["mat_days_h4"] = torch.tensor([18627, 18631, 18636, 18647], dtype=torch.int64)
    s_dt1 = _make_synthetic_session(18626, n_assets=6, seed=22)
    s_dt1["mat_days_h4"] = torch.tensor([18629, 18633, 18638, 18649], dtype=torch.int64)
    s_dt2 = _make_synthetic_session(18627, n_assets=6, seed=23)
    s_dt2["mat_days_h4"] = torch.tensor([19723, 19723, 19723, 19723], dtype=torch.int64)
    q_tail_base = [
        np.repeat(
            np.array([[-0.04, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.04]]),
            6,
            axis=0,
        )
        for _ in range(3)
    ]
    pred_tail = {
        "preds": [np.zeros((6,), dtype=np.float64) for _ in range(3)],
        "quantiles": [q.copy() for q in q_tail_base],
        "sigmas": [np.full((6,), 0.01, dtype=np.float64) for _ in range(3)],
    }
    conf_tail_on = w3c_run._run_online_conformal_v2_on_dev(
        [s_dt0, s_dt1, s_dt2],
        pred_tail,
        use_raw_h_o2o=True,
        enabled=True,
        core_k=4,
        w3c_rel=w3c_rel,
        np_mod=np,
    )
    assert len(conf_tail_on["quantiles_issued"]) == 3
    for q_out in conf_tail_on["quantiles_issued"]:
        assert q_out.shape == (6, 9)
        assert bool(np.all(np.isfinite(q_out)))
        assert bool(np.all(np.diff(q_out, axis=-1) >= -1e-12))
    assert conf_tail_on["n_updates_core"] == 1  # ONLY 18625->18627 matured; 18629/19723 skipped!
    conf_tail_off = w3c_run._run_online_conformal_v2_on_dev(
        [s_dt0, s_dt1, s_dt2],
        pred_tail,
        use_raw_h_o2o=True,
        enabled=False,
        core_k=4,
        w3c_rel=w3c_rel,
        np_mod=np,
    )
    for q_ref_t, q_off_t in zip(q_tail_base, conf_tail_off["quantiles_issued"], strict=True):
        assert np.array_equal(q_ref_t.view(np.uint64), q_off_t.view(np.uint64))

    s_missing = _make_synthetic_session(17000, n_assets=6)
    s_missing.pop("mat_days_h4", None)
    s_missing.pop("mat_day_h4_0", None)
    assert w3c_run._resolve_session_h4_maturity_day(s_missing, torch_mod=torch) is None

    s_fp_neg = _make_synthetic_session(17000, n_assets=6)
    s_fp_neg["fp_mat_day"] = torch.tensor(-1, dtype=torch.int64)
    s_fp_neg["fp_mat_day_int"] = -1
    assert w3c_run._resolve_session_fp_maturity_day(s_fp_neg, torch_mod=torch) is None

    # Exact 2-session late-label calibration reproducer (`mat=17339 > CAL_STAGE2_END_DAY=17335`)!
    s_c0 = _make_synthetic_session(17330, n_assets=6, seed=1)
    s_c0["y_h4"][:, 0] = 0.0
    s_c0["mat_days_h4"] = torch.tensor([17332, 17336, 17341, 17352], dtype=torch.int64)
    s_c1_neg = _make_synthetic_session(17334, n_assets=6, seed=2)
    s_c1_neg["y_h4"][:, 0] = -0.02
    s_c1_neg["mat_days_h4"] = torch.tensor([17339, 17343, 17348, 17359], dtype=torch.int64)
    s_c1_pos = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s_c1_neg.items()}
    s_c1_pos["y_h4"][:, 0] = +0.02
    p_m1 = {
        "preds": [np.full((6,), -0.01), np.full((6,), -0.01)],
        "quantiles": [np.zeros((6, 9)), np.zeros((6, 9))],
    }
    p_p1 = {
        "preds": [np.full((6,), +0.01), np.full((6,), +0.01)],
        "quantiles": [np.zeros((6, 9)), np.zeros((6, 9))],
    }
    l_neg_m1 = w3c_run._compute_cal_stage2_3clock_losses(
        [s_c0, s_c1_neg], p_m1, use_raw_h_o2o=True, np_mod=np
    )
    l_pos_m1 = w3c_run._compute_cal_stage2_3clock_losses(
        [s_c0, s_c1_pos], p_m1, use_raw_h_o2o=True, np_mod=np
    )
    l_pos_p1 = w3c_run._compute_cal_stage2_3clock_losses(
        [s_c0, s_c1_pos], p_p1, use_raw_h_o2o=True, np_mod=np
    )
    assert np.isnan(l_neg_m1["loss_a"][1]) and np.isnan(l_pos_m1["loss_a"][1])
    assert np.isnan(l_neg_m1["loss_b_dist"][1]) and np.isnan(l_pos_m1["loss_b_dist"][1])
    assert float(l_neg_m1["loss_a"][0]) == float(l_pos_m1["loss_a"][0])
    assert abs(float(l_pos_m1["loss_a"][0]) - float(l_pos_p1["loss_a"][0])) < 1e-15

    # --- 5. `T6C-M-P0-07`: Exact `-0.0015625` mean + literal `0-ULP` master-OFF quantiles! ---
    q_asym = np.array([[-0.10, -0.04, -0.03, -0.01, 0.0, 0.01, 0.03, 0.04, 0.05]], dtype=np.float64)
    assert abs(float(w3c_run._piecewise_linear_mean_9q_fp64(q_asym, np)[0]) - (-0.0015625)) < 1e-15

    # Master-OFF `wave3c_all_off=True` preserves ALL 9/9 FP64 quantile words `0-ULP`!
    splits_off, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_all_off = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src_off",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_all_off",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True),
    )
    base_off = w3c_run._build_base_w3_config(cfg_all_off, w3=w3, use_ch_b_first_passage_legacy=True)
    enr_off = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_off = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_off, device=torch.device("cpu"), enrichment_meta=enr_off
    )
    snap_off = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_off["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_off["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_off["fp_head_b"].state_dict().items()
        },
    }
    orig_pred = w3c_run._predict_split_wave3c
    q_ref_off: list[np.ndarray] = []

    def _asym_pred(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            rng_o = np.random.default_rng(700 + int(s["day_int"]))
            yp = yt + rng_o.normal(0.0, 0.004, size=yt.shape)
            qt = np.repeat(q_asym, yt.size, axis=0) + yp[:, None]
            preds_o.append(yp)
            qs_o.append(qt)
            sigs_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
        q_ref_off.clear()
        q_ref_off.extend(qs_o)
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    w3c_run._predict_split_wave3c = _asym_pred  # type: ignore[assignment]
    try:
        ev_off = w3c_run._evaluate_wave3c_family_stack(
            b_off,
            snapshots_by_epoch={1: snap_off},
            splits=splits_off,
            s_train=0.02,
            cfg=cfg_all_off,
            base_w3_cfg=base_off,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_off,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [{"train_loss_a": 0.1, "val_loss_cal_stage2": 0.001}],
            },
        )
    finally:
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]

    # Exact `0-ULP` on raw vs location-aligned vs conformal CRPS under master-OFF!
    chb = ev_off["chb_cal_v2"]
    assert chb["crps_issued_9q_location_aligned"] == chb["crps_issued_9q_raw"]
    assert chb["crps_issued_9q_conformal"] == chb["crps_issued_9q_raw"]
    # `T6C-M-P0-08`: Mismatched `train_summary` (missing `train_mse_raw_return`) -> NOT HEALTHY!
    assert ev_off["mem_gate_regime_label"] == "UNVERIFIED_INCOMPLETE_EVIDENCE"

    # --- 6. `T6C-M-P0-08`: Receipt propagation, CAL_ACCOUNTING abort, naive!=GP, RankIC<0 ---
    # 6a. Baseline OFF `pass=False` MUST propagate into outer `pass=False`!
    orig_w3_off = w3._verify_zero_ulp_off_invariance
    w3._verify_zero_ulp_off_invariance = lambda *a, **k: {"family": "F1", "pass": False}  # type: ignore[assignment]
    try:
        res_bad_off = w3c_run.verify_wave3c_zero_ulp_off_invariance(
            "F1",
            splits_off["train"][0],
            cfg=cfg_all_off,
            base_w3_cfg=base_off,
            device=torch.device("cpu"),
            active_fm8_codes=(17,),
        )
    finally:
        w3._verify_zero_ulp_off_invariance = orig_w3_off  # type: ignore[assignment]
    assert res_bad_off["pass"] is False

    # 6b. Calibration C++20 `all_0_femto_verified=False` MUST abort GP & naive selection!
    import mars_titan.v15.campaigns.exact_gp_gatheral_planner as gp_mod
    import mars_titan.v15.campaigns.fast_eval_and_astra4_diagnostics as fe

    cache_crl = fe.CanonicalPartitionCache.from_sessions(
        splits_off["cal_rl"], market="US", ow_impact_mode=1, sim_real_price_tape=True
    )
    crl_views = w3c_run._make_causal_gp_planner_views(splits_off["cal_rl"])
    crl_scores = [np.linspace(-0.01, 0.01, 6, dtype=np.float64) for _ in splits_off["cal_rl"]]
    orig_exec = fe.execute_cpp20_batch_soa_verified
    fe.execute_cpp20_batch_soa_verified = (  # type: ignore[assignment]
        lambda c, ws, **k: (
            [{"cpp20_ann_sharpe": 1.0, "step_returns": np.zeros(len(ws[0]))} for _ in ws],
            {"all_0_femto_verified": False},
        )
    )
    try:
        with pytest.raises(RuntimeError, match="CAL_ACCOUNTING"):
            w3c_run._calibrate_gp_planner_causal_h_o2o(
                crl_views,
                crl_scores,
                cache_crl=cache_crl,
                seed=42,
                weight_postprocessor=None,
                gp_mod=gp_mod,
                fe=fe,
            )
    finally:
        fe.execute_cpp20_batch_soa_verified = orig_exec  # type: ignore[assignment]

    # 6c. Negative `RankIC = -0.99` MUST NOT get `HEALTHY_GENERALIZATION`, & missing stats raise!
    def _neg_ic_pred(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            yp = -yt  # RankIC == -1.0!
            preds_o.append(yp)
            qs_o.append(np.repeat(q_asym, yt.size, axis=0) + yp[:, None])
            sigs_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    # Also force GP calibration to fail both GP gates so naive planner is selected!
    orig_g1 = gp_mod.evaluate_gp01_certification_gate
    orig_g2 = gp_mod.evaluate_gp01_v2_material_entry_gate
    w3c_run._predict_split_wave3c = _neg_ic_pred  # type: ignore[assignment]
    gp_mod.evaluate_gp01_certification_gate = (  # type: ignore[assignment]
        lambda w_seq, **k: {"gp01_passed": False, "mean_gross_exposure": 0.0}
    )
    gp_mod.evaluate_gp01_v2_material_entry_gate = (  # type: ignore[assignment]
        lambda w_seq, **k: {"gp01_v2_passed": False, "mean_gross_exposure": 0.0}
    )
    try:
        ev_neg = w3c_run._evaluate_wave3c_family_stack(
            b_off,
            snapshots_by_epoch={1: snap_off},
            splits=splits_off,
            s_train=0.02,
            cfg=cfg_all_off,
            base_w3_cfg=base_off,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_off,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [
                    {
                        "epoch": 1,
                        "train_mse_raw_return": 0.001,
                        "val_mse_raw_return": 0.001,
                        "val_loss_cal_stage2": 0.001,
                    }
                ],
            },
        )
    finally:
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]
        gp_mod.evaluate_gp01_certification_gate = orig_g1  # type: ignore[assignment]
        gp_mod.evaluate_gp01_v2_material_entry_gate = orig_g2  # type: ignore[assignment]

    assert ev_neg["mem_gate_regime_label"] == "UNVERIFIED_OR_OVERFIT"
    assert ev_neg["selected_planner_raw"] == "naive_prox_topk"
    assert ev_neg["selected_planner_gp01_certified_raw"] is False
    assert ev_neg["international_sota_raw"]["checks"]["gp01_active_participation_pass"] is False

    # 6d. Missing OR None/NaN predictive-stat keys MUST fail closed!
    orig_stats = w3._compute_stratum_prediction_stats
    w3._compute_stratum_prediction_stats = lambda *a, **k: {}  # type: ignore[assignment]
    w3c_run._predict_split_wave3c = _asym_pred  # type: ignore[assignment]
    try:
        with pytest.raises(KeyError, match="SCORECARD_KEY_MISSING"):
            w3c_run._evaluate_wave3c_family_stack(
                b_off,
                snapshots_by_epoch={1: snap_off},
                splits=splits_off,
                s_train=0.02,
                cfg=cfg_all_off,
                base_w3_cfg=base_off,
                device=torch.device("cpu"),
                zero_ulp_off_verified=True,
                enrichment_meta=enr_off,
                active_fm8_codes=(17,),
            )
        w3._compute_stratum_prediction_stats = (  # type: ignore[assignment]
            lambda *a, **k: {"rank_ic_mean": None, "rank_ic_ir": None, "oos_r2_raw": 0.0}
        )
        with pytest.raises(ValueError, match="SCORECARD_VALUE_INVALID"):
            w3c_run._evaluate_wave3c_family_stack(
                b_off,
                snapshots_by_epoch={1: snap_off},
                splits=splits_off,
                s_train=0.02,
                cfg=cfg_all_off,
                base_w3_cfg=base_off,
                device=torch.device("cpu"),
                zero_ulp_off_verified=True,
                enrichment_meta=enr_off,
                active_fm8_codes=(17,),
            )
    finally:
        w3._compute_stratum_prediction_stats = orig_stats  # type: ignore[assignment]
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]

    # 6e. `#975 §4.3 P1`: `all_grid_failed_gp01` MUST be False when only GP-01-v2 succeeds!
    orig_g1_p1 = gp_mod.evaluate_gp01_certification_gate
    orig_g2_p1 = gp_mod.evaluate_gp01_v2_material_entry_gate
    gp_mod.evaluate_gp01_certification_gate = (  # type: ignore[assignment]
        lambda w_seq, **k: {"gp01_passed": False, "mean_gross_exposure": 0.5}
    )
    gp_mod.evaluate_gp01_v2_material_entry_gate = (  # type: ignore[assignment]
        lambda w_seq, **k: {"gp01_v2_passed": True, "mean_gross_exposure": 0.5}
    )
    try:
        _, gp_v2_meta = w3c_run._calibrate_gp_planner_causal_h_o2o(
            crl_views,
            crl_scores,
            cache_crl=cache_crl,
            seed=42,
            weight_postprocessor=None,
            gp_mod=gp_mod,
            fe=fe,
            gamma_grid=(10.0,),
            safety_margin_grid=(1.5,),
        )
    finally:
        gp_mod.evaluate_gp01_certification_gate = orig_g1_p1  # type: ignore[assignment]
        gp_mod.evaluate_gp01_v2_material_entry_gate = orig_g2_p1  # type: ignore[assignment]
    assert gp_v2_meta["selection_tier"] == "gp01_v2"
    assert gp_v2_meta["all_grid_failed_gp01"] is False
    assert gp_v2_meta["all_grid_failed_gp01_v1"] is True


def test_t6d_slice_b_p0_02_03_and_p1_kill_suite(tmp_path: Path) -> None:
    """Exact kill-tests for `#1063/#1064` Turn-06D Part-3b (`T6D-M-P0-02`, `03`, `§5` P1s)."""
    # --- 1. `T6D-M-P0-02`: Reject ALL Reserve-intersecting H4 & FP maturities (`13149..14609`) ---
    cases_res = [
        (13143, 13147, 13147),
        (13147, 13149, None),
        (13147, 14000, None),
        (13147, 14609, None),
        (13147, 14610, None),
        (17000, 17006, 17006),
        (18627, 19723, 19723),  # `#993` live DEV-tail preserved cleanly
    ]
    for orig_d, mat_d, expected in cases_res:
        s_h4 = _make_synthetic_session(orig_d, n_assets=4, seed=10)
        s_h4["mat_day_h4_0"] = mat_d
        s_h4["mat_days_h4"] = torch.tensor(
            [mat_d, mat_d + 4, mat_d + 9, mat_d + 20], dtype=torch.int64
        )
        assert w3c_run._resolve_session_h4_maturity_day(s_h4, torch_mod=torch) == expected

        s_fp = _make_synthetic_session(orig_d, n_assets=4, seed=11)
        s_fp["fp_mat_day_int"] = mat_d
        s_fp["fp_mat_day"] = torch.tensor(mat_d, dtype=torch.int64)
        assert w3c_run._resolve_session_fp_maturity_day(s_fp, torch_mod=torch) == expected

    # --- 2. `§5 P1`: Reject `np.bool_(True)` in mixed epoch-day sequence ---
    with pytest.raises(TypeError, match="EPOCH_DAYS_BOOL_FORBIDDEN"):
        w3c_run._compute_physical_sealed_row_selector(
            [np.bool_(True), 17533], min_day=None, max_day=18627, np_mod=np
        )

    # --- 3. `T6D-M-P0-03`: Equal-weight `loss_a_unweighted` matches train MSE (`1.0x`) ---
    n_b, k_core = 256, 64
    s_eq = _make_synthetic_session(17250, n_assets=n_b, seed=31)
    s_eq["mat_days_h4"] = torch.tensor([17252, 17256, 17261, 17272], dtype=torch.int64)
    s_eq["adv_usd"] = torch.linspace(float(n_b), 1.0, n_b, dtype=torch.float32) * 1e6
    s_eq["y_h4"][:, 0] = 0.0
    s_eq["valid_h4"][:, 0] = True
    p_core_err = np.zeros((n_b,), dtype=np.float64)
    p_core_err[:k_core] = 0.01  # e^2 = 1e-4 exclusively on core!
    pred_eq = {
        "preds": [p_core_err],
        "quantiles": [np.zeros((n_b, 9), dtype=np.float64)],
    }
    res_eq = w3c_run._compute_cal_stage2_3clock_losses(
        [s_eq],
        pred_eq,
        use_raw_h_o2o=True,
        core_k=k_core,
        calibration_cutoff_day=17335,
        np_mod=np,
    )
    e2 = 1e-4
    # Weighted checkpoint objective stays 0.9 * e^2 (3.60x); unweighted matches (K/N)*e^2 (1.00x)!
    assert abs(float(res_eq["loss_a"][0]) - (0.9 * e2)) < 1e-15
    assert abs(float(res_eq["loss_a_unweighted"][0]) - ((k_core / n_b) * e2)) < 1e-15

    # --- 4. `T6D-M-P0-03` + `§5 P1`: Selected-epoch lookup, tail MSE, & strict `is True` ---
    splits_t6d, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_t6d = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src_t6d",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_t6d",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True),
    )
    base_t6d = w3c_run._build_base_w3_config(cfg_t6d, w3=w3, use_ch_b_first_passage_legacy=True)
    enr_t6d = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_t6d = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_t6d, device=torch.device("cpu"), enrichment_meta=enr_t6d
    )
    snap_t6d = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_t6d["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_t6d["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_t6d["fp_head_b"].state_dict().items()
        },
    }

    def _pos_ic_pred(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            yp = yt.copy()  # RankIC == +1.0!
            preds_o.append(yp)
            qs_o.append(np.repeat(yp[:, None], 9, axis=1))
            sigs_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    orig_pred = w3c_run._predict_split_wave3c
    w3c_run._predict_split_wave3c = _pos_ic_pred  # type: ignore[assignment]
    try:
        # 4a. Fourfold equal-weight tail deterioration (`val_mse_raw_return=0.0012` vs `0.0003`)
        #     with misleading low core-weighted `val_loss_cal_stage2=0.00016` -> OVERFIT!
        ev_tail_bad = w3c_run._evaluate_wave3c_family_stack(
            b_t6d,
            snapshots_by_epoch={1: snap_t6d},
            splits=splits_t6d,
            s_train=0.02,
            cfg=cfg_t6d,
            base_w3_cfg=base_t6d,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_t6d,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [
                    {
                        "epoch": 1,
                        "train_mse_raw_return": 0.000300,
                        "val_mse_raw_return": 0.001200,
                        "val_loss_cal_stage2": 0.000160,
                    }
                ]
            },
        )
        assert ev_tail_bad["mem_gate_regime_label"] == "UNVERIFIED_OR_OVERFIT"

        # 4b. Selected `ep_a=1` fails while unrelated appended `epoch=2` is healthy -> OVERFIT!
        ev_ep1_bad = w3c_run._evaluate_wave3c_family_stack(
            b_t6d,
            snapshots_by_epoch={1: snap_t6d},
            splits=splits_t6d,
            s_train=0.02,
            cfg=cfg_t6d,
            base_w3_cfg=base_t6d,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_t6d,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [
                    {
                        "epoch": 1,
                        "train_mse_raw_return": 0.000300,
                        "val_mse_raw_return": 0.001200,
                        "val_loss_cal_stage2": 0.000160,
                    },
                    {
                        "epoch": 2,
                        "train_mse_raw_return": 0.000300,
                        "val_mse_raw_return": 0.000300,
                        "val_loss_cal_stage2": 0.000300,
                    },
                ]
            },
        )
        assert ev_ep1_bad["mem_gate_regime_label"] == "UNVERIFIED_OR_OVERFIT"

        # 4c. Missing selected-epoch row (`ep_a=1`, only `epoch=2` present) -> INCOMPLETE!
        ev_miss_ep = w3c_run._evaluate_wave3c_family_stack(
            b_t6d,
            snapshots_by_epoch={1: snap_t6d},
            splits=splits_t6d,
            s_train=0.02,
            cfg=cfg_t6d,
            base_w3_cfg=base_t6d,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_t6d,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [
                    {
                        "epoch": 2,
                        "train_mse_raw_return": 0.000300,
                        "val_mse_raw_return": 0.000300,
                    }
                ]
            },
        )
        assert ev_miss_ep["mem_gate_regime_label"] == "UNVERIFIED_INCOMPLETE_EVIDENCE"

        # 4d. Matched healthy selected `ep_a=1` + `RankIC > 0` -> HEALTHY_GENERALIZATION!
        ev_ok = w3c_run._evaluate_wave3c_family_stack(
            b_t6d,
            snapshots_by_epoch={1: snap_t6d},
            splits=splits_t6d,
            s_train=0.02,
            cfg=cfg_t6d,
            base_w3_cfg=base_t6d,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_t6d,
            active_fm8_codes=(17,),
            train_summary={
                "epoch_trace": [
                    {
                        "epoch": 1,
                        "train_mse_raw_return": 0.000300,
                        "val_mse_raw_return": 0.000300,
                    }
                ]
            },
        )
        assert ev_ok["mem_gate_regime_label"] == "HEALTHY_GENERALIZATION"

        # 4e. `§5 P1`: Non-bool truthy DEV accounting (`"False"` / `1`) MUST fail `all_0_femto`!
        import mars_titan.v15.campaigns.fast_eval_and_astra4_diagnostics as fe

        orig_exec_fe = fe.execute_cpp20_batch_soa_verified
        for fake_truthy in ("False", 1):

            def _fake_dev_audit(cache_arg: Any, ws: Any, _ft: Any = fake_truthy, **k: Any) -> Any:
                worlds_o, aud_o = orig_exec_fe(cache_arg, ws, **k)
                # Calibration uses `splits_t6d["cal_rl"]` (len=10); DEV uses `splits_t6d["dev"]`!
                if int(cache_arg.n_steps) == len(splits_t6d["dev"]):
                    aud_bad = dict(aud_o)
                    aud_bad["all_0_femto_verified"] = _ft
                    return worlds_o, aud_bad
                return worlds_o, aud_o

            fe.execute_cpp20_batch_soa_verified = _fake_dev_audit  # type: ignore[assignment]
            try:
                ev_bad_aud = w3c_run._evaluate_wave3c_family_stack(
                    b_t6d,
                    snapshots_by_epoch={1: snap_t6d},
                    splits=splits_t6d,
                    s_train=0.02,
                    cfg=cfg_t6d,
                    base_w3_cfg=base_t6d,
                    device=torch.device("cpu"),
                    zero_ulp_off_verified=True,
                    enrichment_meta=enr_t6d,
                    active_fm8_codes=(17,),
                )
                assert ev_bad_aud["all_0_femto_verified"] is False
            finally:
                fe.execute_cpp20_batch_soa_verified = orig_exec_fe  # type: ignore[assignment]

        # 4f. `#1081` Live real-disk `Rung 3C-1` catch: `cal_stage2` tail day `17336 > 17335`
        #     (`cal_rl` starts `17338`) MUST NOT crash `Ortho3LevelCalibrator.fit` or 3-clock!
        splits_17336 = {k: list(v) for k, v in splits_t6d.items()}
        s_17336 = _make_synthetic_session(17336, n_assets=6, seed=99)
        s_17336["mat_days_h4"] = torch.tensor([17338, 17342, 17347, 17358], dtype=torch.int64)
        splits_17336["cal_stage2"].append(s_17336)
        cfg_o3l_17336 = w3c_run.Wave3CMasteryConfig(
            mode="zero_retrain_3c0",
            source_dir=tmp_path / "src_17336",
            families=("F1",),
            seeds=(42,),
            breadth=6,
            hidden_dim=32,
            device="cpu",
            use_cudagraph=False,
            sealed_root=tmp_path / "no_disk",
            out_dir=tmp_path / "out_17336",
            switches=w3c_run.Wave3CSwitches(use_ortho_3l=True),
        )
        ev_17336 = w3c_run._evaluate_wave3c_family_stack(
            b_t6d,
            snapshots_by_epoch={1: snap_t6d},
            splits=splits_17336,
            s_train=0.02,
            cfg=cfg_o3l_17336,
            base_w3_cfg=base_t6d,
            device=torch.device("cpu"),
            zero_ulp_off_verified=True,
            enrichment_meta=enr_t6d,
            active_fm8_codes=(17,),
        )
        assert ev_17336["ortho_3l_v1"]["orthogonality_max_abs"] < 1e-11
        assert ev_17336["evaluated_epochs"]["epoch_A"] == 1
    finally:
        w3c_run._predict_split_wave3c = orig_pred  # type: ignore[assignment]


def test_t6e_slice_b_p0_01_02_and_p1_kill_suite(tmp_path: Path) -> None:
    """Exact kill-tests for `#1119/#1123` Turn-06E Part-3b (`T6E-M-P0-01`, `02`, & `R:945` P1)."""
    # --- 1. `T6E-M-P0-01`: Runner pre-capture F2 ECD validator catches collisions/oversized IDs ---
    splits_f2, ssl_f2 = _make_synthetic_mode_a_splits(n_assets=4)
    cfg_f2 = w3c_run.Wave3CMasteryConfig(
        families=("F2",),
        seeds=(42,),
        breadth=4,
        hidden_dim=32,
        epochs=1,
        ssl_epochs=0,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_t6e_f2",
        switches=w3c_run.Wave3CSwitches(f2_ecd=True),
    )
    base_f2 = w3c_run._build_base_w3_config(cfg_f2, w3=w3, use_ch_b_first_passage_legacy=False)
    enr_f2 = {"channel_a_dim": 15, "channel_b_dim": 12, "channel_c_dim": 5, "s0_a_h_o2o": 0.02}
    b_f2 = w3c_run.build_wave3c_family_bundle(
        "F2",
        seed=42,
        cfg=cfg_f2,
        base_w3_cfg=base_f2,
        device=torch.device("cpu"),
        enrichment_meta=enr_f2,
        active_fm8_codes=(17,),
    )
    # Valid clean sessions pass preflight cleanly
    w3c_run._preflight_f2_ecd_sessions_pre_capture(b_f2, (ssl_f2, *splits_f2.values()))

    # Colliding `[1, 1, 2, 3]` in ANY split (SSL, train, cal_stage2, cal_rl, dev) -> REJECTED!
    for split_lbl in ("ssl", "train", "cal_stage2", "cal_rl", "dev"):
        sp_mut = {k: [dict(s) for s in v] for k, v in splits_f2.items()}
        ssl_mut = [dict(s) for s in ssl_f2]
        target_s = ssl_mut[0] if split_lbl == "ssl" else sp_mut[split_lbl][0]
        target_s["asset_ids"] = torch.tensor([1, 1, 2, 3], dtype=torch.int64)
        with pytest.raises(ValueError, match="ECD_SAME_SESSION_SLOT_COLLISION"):
            w3c_run._train_single_family_seed_wave3c(
                b_f2,
                splits=sp_mut,
                ssl_sessions=ssl_mut,
                s_train=0.02,
                cfg=cfg_f2,
                base_w3_cfg=base_f2,
                device=torch.device("cpu"),
                enrichment_meta=enr_f2,
                active_fm8_codes=(17,),
            )

    # Oversized `[65536, 1, 2, 3]` -> REJECTED (`ECD_UID_EXCEEDS_PARTITION_CAPACITY`)!
    sp_over = {k: [dict(s) for s in v] for k, v in splits_f2.items()}
    sp_over["dev"][0]["asset_ids"] = torch.tensor([65536, 1, 2, 3], dtype=torch.int64)
    with pytest.raises(ValueError, match="ECD_UID_EXCEEDS_PARTITION_CAPACITY"):
        w3c_run._preflight_f2_ecd_sessions_pre_capture(b_f2, (ssl_f2, *sp_over.values()))

    # Malformed `fm8_partition_ids` length -> REJECTED (`INVALID_FM8_PARTITION_IDS_SHAPE`)!
    sp_bad_part = {k: [dict(s) for s in v] for k, v in splits_f2.items()}
    sp_bad_part["train"][0]["fm8_partition_ids"] = torch.tensor([17, 17], dtype=torch.int64)
    with pytest.raises(ValueError, match="INVALID_FM8_PARTITION_IDS_SHAPE"):
        w3c_run._preflight_f2_ecd_sessions_pre_capture(b_f2, (ssl_f2, *sp_bad_part.values()))

    # Master-OFF `wave3c_all_off=True` bypass stays intact!
    cfg_f2_off = w3c_run.Wave3CMasteryConfig(
        families=("F2",),
        seeds=(42,),
        breadth=4,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_t6e_f2_off",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True),
    )
    b_f2_off = w3c_run.build_wave3c_family_bundle(
        "F2",
        seed=42,
        cfg=cfg_f2_off,
        base_w3_cfg=base_f2,
        device=torch.device("cpu"),
        enrichment_meta=enr_f2,
        active_fm8_codes=(17,),
    )
    w3c_run._preflight_f2_ecd_sessions_pre_capture(b_f2_off, (ssl_f2, *sp_over.values()))

    # --- 2. `T6E-M-P0-02`: Scale-free `val > 3.0 * train` catches small-MSE 4x deterioration! ---
    splits_t6e, _ = _make_synthetic_mode_a_splits(n_assets=6)
    cfg_t6e = w3c_run.Wave3CMasteryConfig(
        mode="zero_retrain_3c0",
        source_dir=tmp_path / "src_t6e",
        families=("F1",),
        seeds=(42,),
        breadth=6,
        hidden_dim=32,
        device="cpu",
        use_cudagraph=False,
        sealed_root=tmp_path / "no_disk",
        out_dir=tmp_path / "out_t6e_gate",
        switches=w3c_run.Wave3CSwitches(wave3c_all_off=True),
    )
    base_t6e = w3c_run._build_base_w3_config(cfg_t6e, w3=w3, use_ch_b_first_passage_legacy=True)
    b_t6e = w3.build_standalone_family_bundle(
        "F1", seed=42, cfg=base_t6e, device=torch.device("cpu"), enrichment_meta=enr_f2
    )
    snap_t6e = {
        "model_state_dict": {k: v.detach().clone() for k, v in b_t6e["model"].state_dict().items()},
        "decoupled_head_state_dict": {
            k: v.detach().clone() for k, v in b_t6e["decoupled_head"].state_dict().items()
        },
        "fp_head_b_state_dict": {
            k: v.detach().clone() for k, v in b_t6e["fp_head_b"].state_dict().items()
        },
    }

    def _pos_pred_t6e(bundle: Any, sessions: Any, **kw: Any) -> dict[str, Any]:
        _ = (bundle, kw)
        preds_o, qs_o, sigs_o, epis_o = [], [], [], []
        for s in sessions:
            yt = s["y_h4"][:, 0].detach().cpu().numpy().astype(np.float64)
            yp = yt.copy()
            preds_o.append(yp)
            qs_o.append(np.repeat(yp[:, None], 9, axis=1))
            sigs_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
            epis_o.append(np.full((yt.size,), 0.01, dtype=np.float64))
        return {
            "preds": preds_o,
            "quantiles": qs_o,
            "sigmas": sigs_o,
            "epistemic": epis_o,
            "fp_p_up_steps": None,
            "fp_p_down_steps": None,
            "fp_p_surv_terminal": None,
        }

    orig_pred_e = w3c_run._predict_split_wave3c
    w3c_run._predict_split_wave3c = _pos_pred_t6e  # type: ignore[assignment]
    try:
        # All 4 Astra small-MSE 4x cases (incl. sub-1e-8 full precision) -> UNVERIFIED_OR_OVERFIT!
        for tr_m, vl_m, exp_lbl in (
            (0.00001875, 0.00007500, "UNVERIFIED_OR_OVERFIT"),
            (0.000021875, 0.00008750, "UNVERIFIED_OR_OVERFIT"),
            (0.000024183, 0.000096732, "UNVERIFIED_OR_OVERFIT"),
            (1e-10, 4e-10, "UNVERIFIED_OR_OVERFIT"),
            (0.00001875, 0.00005625, "HEALTHY_GENERALIZATION"),  # exact 3.0x control
            (0.00001875, 0.00001875, "HEALTHY_GENERALIZATION"),  # equal-loss control
        ):
            ev_g = w3c_run._evaluate_wave3c_family_stack(
                b_t6e,
                snapshots_by_epoch={1: snap_t6e},
                splits=splits_t6e,
                s_train=0.02,
                cfg=cfg_t6e,
                base_w3_cfg=base_t6e,
                device=torch.device("cpu"),
                zero_ulp_off_verified=True,
                enrichment_meta=enr_f2,
                active_fm8_codes=(17,),
                train_summary={
                    "epoch_trace": [
                        {"epoch": 1, "train_mse_raw_return": tr_m, "val_mse_raw_return": vl_m}
                    ]
                },
            )
            assert ev_g["mem_gate_regime_label"] == exp_lbl
    finally:
        w3c_run._predict_split_wave3c = orig_pred_e  # type: ignore[assignment]

    # --- 3. `P1 R:945`: Fail closed `EMPTY_CAL_STAGE2_AFTER_CUTOFF` when all cal_stage2 > 17335 ---
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    orig_w3_load = w3._load_mode_a_discovery_splits
    w3._load_mode_a_discovery_splits = (  # type: ignore[assignment]
        lambda _cfg: {
            "splits": {
                "train": [{"day_int": 17100}],
                "cal_stage2": [{"day_int": 17336}],
                "cal_rl": [{"day_int": 17340}],
                "dev": [{"day_int": 17540}],
            }
        }
    )
    try:
        with pytest.raises(RuntimeError, match="EMPTY_CAL_STAGE2_AFTER_CUTOFF"):
            w3c_run._load_mode_a_discovery_splits_sealed(
                cfg_t6e, base_t6e, w3=w3, camp=camp, np_mod=np
            )
        w3._load_mode_a_discovery_splits = (  # type: ignore[assignment]
            lambda _cfg: {
                "splits": {
                    "train": [{"day_int": 17100}],
                    "cal_stage2": [{"day_int": 17330}, {"day_int": 17335}, {"day_int": 17336}],
                    "cal_rl": [{"day_int": 17340}],
                    "dev": [{"day_int": 17540}],
                }
            }
        )
        ok_loaded = w3c_run._load_mode_a_discovery_splits_sealed(
            cfg_t6e, base_t6e, w3=w3, camp=camp, np_mod=np
        )
        assert [s["day_int"] for s in ok_loaded["splits"]["cal_stage2"]] == [17330, 17335]
    finally:
        w3._load_mode_a_discovery_splits = orig_w3_load  # type: ignore[assignment]

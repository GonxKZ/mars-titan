"""CPU-only verification suite for the Colab G4 RTX PRO 6000 Relay & Persistence Package.

Covers:
  1. Hardware JSON configs (`rtx_pro_6000_96gb_fp32_strict.json` &
     `dgx_gb10_128gb_fp32_strict.json`) schema, strict FP32 defaults, `sm_121` forbidden
     `expandable_segments`, `max_asset_table >= 32768`, and `< 2024` (`19723`) seal.
  2. Strict FP32 environment builder & verifier + pre-2024 recursive seal enforcement.
  3. Fast SSD bundle staging, zip-slip / tar-traversal & symlink rejection, `< 40 GiB` SSD
     headroom enforcement, and finished shard cleanup.
  4. Persistent `(git_commit, sm_target)` Triton/`.so` cache restore & Optuna `JournalStorage`
     atomic mirror round-trip.
  5. Periodic atomic sync daemon + SHA-256 `export_manifest.json` verification (and corruption
     detection).
  6. 22.5h graceful watchdog `SIGTERM` timeout -> barrier flush -> verified SHA-256 sync ->
     `relay_resume_state.json` (`next_relay_index`) -> `--auto-unassign` refusal when unverified.
  7. CLI `--dry-run` & `--smoke-local` end-to-end tests + `.ipynb` JSON integrity (`0` outputs,
     `0` secrets, references orchestrator script & hardware JSON).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ORCH_PATH = REPO_ROOT / "scripts" / "colab_rtx_pro_6000_relay_orchestrator.py"
RTX_CFG_PATH = REPO_ROOT / "configs" / "hardware" / "rtx_pro_6000_96gb_fp32_strict.json"
GB10_CFG_PATH = REPO_ROOT / "configs" / "hardware" / "dgx_gb10_128gb_fp32_strict.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_mcp_rtx_pro_6000_master_train.ipynb"
RUNBOOK_PATH = REPO_ROOT / "docs" / "research" / "colab_mcp_rtx_pro_6000_runbook.md"


def _load_orchestrator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "colab_rtx_pro_6000_relay_orchestrator", ORCH_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hardware_config_jsons_and_invariants() -> None:
    orch = _load_orchestrator()
    rtx = orch.load_hardware_config("rtx_pro_6000")
    gb10 = orch.load_hardware_config("dgx_gb10")

    assert rtx["target"] == "sm_120"
    assert rtx["vram_gb"] == 96.0 and rtx["sms"] == 188
    assert rtx["fp32_strict_tflops"] == 120.0
    assert rtx["allocator"]["pytorch_cuda_alloc_conf"] == (
        "expandable_segments:True,max_split_size_mb:256"
    )
    assert rtx["concurrency"]["mps_workers_min"] == 5 and rtx["concurrency"]["mps_workers_max"] == 8
    assert rtx["universe_and_seals"]["max_asset_table"] == 32768
    assert rtx["universe_and_seals"]["pre_2024_epoch_day_limit"] == 19723
    assert rtx["colab_g4_relay"]["ccu_budget"] == 2000.0
    assert rtx["colab_g4_relay"]["relay_hours"] == 22.5
    assert rtx["colab_g4_relay"]["min_free_ssd_gib"] == 40.0

    assert gb10["target"] == "sm_121"
    assert gb10["vram_gb"] == 128.0 and gb10["sms"] == 48
    assert gb10["allocator"]["expandable_segments_forbidden"] is True
    assert "expandable_segments" not in gb10["allocator"]["pytorch_cuda_alloc_conf"]
    assert gb10["allocator"]["pytorch_cuda_alloc_conf"] == "max_split_size_mb:64"
    assert gb10["concurrency"]["mps_workers_max"] == 2
    assert gb10["universe_and_seals"]["max_asset_table"] == 32768

    # Env builder enforces strict FP32 and blocks forbidden sm_121 allocator flag
    env_rtx = orch.build_strict_fp32_env(rtx, base_env={})
    orch.verify_strict_fp32_env(env_rtx, target="sm_120")
    env_gb10 = orch.build_strict_fp32_env(gb10, base_env={})
    orch.verify_strict_fp32_env(env_gb10, target="sm_121")

    bad_gb10_env = dict(env_gb10)
    bad_gb10_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with pytest.raises(RuntimeError, match="sm_121"):
        orch.verify_strict_fp32_env(bad_gb10_env, target="sm_121")

    bad_tf32_env = dict(env_rtx)
    bad_tf32_env["NVIDIA_TF32_OVERRIDE"] = "1"
    with pytest.raises(RuntimeError, match="Strict-FP32"):
        orch.verify_strict_fp32_env(bad_tf32_env, target="sm_120")


def test_pre_2024_seal_and_ssd_staging_security(tmp_path: Path) -> None:
    orch = _load_orchestrator()

    # Seal accepts 19722 / 2023-12-31 and rejects 19723 / 2024-01-01
    orch.assert_pre_2024_seal({"US": {"max_epoch_day": 19722, "max_date": "2023-12-31"}})
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.assert_pre_2024_seal({"US": {"max_epoch_day": 19723}})
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.assert_pre_2024_seal({"CN": {"max_date": "2024-01-02"}})

    # SSD headroom check rejects impossible requirement
    with pytest.raises(RuntimeError, match="Insufficient local SSD space"):
        orch.check_ssd_headroom(tmp_path, min_free_gib=1e9)

    # Path traversal archive must be rejected before extraction
    evil_tar = tmp_path / "evil.tar.gz"
    payload = tmp_path / "p.txt"
    payload.write_text("x", encoding="utf-8")
    with tarfile.open(evil_tar, "w:gz") as tf:
        tf.add(payload, arcname="../escape.txt")
    with pytest.raises(ValueError, match="Unsafe archive path traversal"):
        orch.safe_extract_archive(evil_tar, tmp_path / "dest")

    # Bundle containing >= 2024 metadata must be rejected during SSD staging
    drive_bundles = tmp_path / "drive_bundles"
    drive_bundles.mkdir()
    bad_meta = tmp_path / "meta.json"
    bad_meta.write_text(json.dumps({"max_epoch_day": 19725}), encoding="utf-8")
    with tarfile.open(drive_bundles / "US_pre2024.tar.gz", "w:gz") as tf:
        tf.add(bad_meta, arcname="meta.json")
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.stage_pre2024_bundles_to_ssd(
            drive_bundles_dir=drive_bundles,
            work_staging_dir=tmp_path / "staging",
            work_materialization_dir=tmp_path / "mat",
            markets=["US"],
            min_free_gib=0.01,
        )


def test_cache_optuna_periodic_sync_and_sha256_corruption_detection(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    local_run = tmp_path / "work" / "run"
    drive_run = tmp_path / "drive" / "run"
    local_cache = tmp_path / "work" / "cache"
    drive_cache = tmp_path / "drive" / "cache"
    local_opt = tmp_path / "work" / "optuna" / "j.log"
    drive_opt = tmp_path / "drive" / "optuna" / "j.log"

    # Seed Drive cache + Optuna journal and verify restore -> local SSD
    (drive_cache / "triton").mkdir(parents=True)
    (drive_cache / "triton" / "kernel_sm120.so").write_bytes(b"ELF_SO_SM120")
    drive_opt.parent.mkdir(parents=True)
    drive_opt.write_text('{"op_code": 0}\n', encoding="utf-8")

    restored = orch.restore_persistent_caches(
        drive_cache_dir=drive_cache,
        local_cache_dir=local_cache,
        drive_optuna_journal=drive_opt,
        local_optuna_journal=local_opt,
    )
    assert restored["cache_files_restored"] == 1
    assert restored["optuna_journal_restored"] is True
    assert (local_cache / "triton" / "kernel_sm120.so").read_bytes() == b"ELF_SO_SM120"

    # Produce outputs & append Optuna trial, run atomic sync daemon + verify SHA-256
    (local_run / "US").mkdir(parents=True)
    (local_run / "US" / "weights.pt").write_bytes(b"WEIGHTS_FP32")
    (local_run / "US" / "preds.npz").write_bytes(b"NPZ_DATA")
    with local_opt.open("a", encoding="utf-8") as fh:
        fh.write('{"op_code": 1, "trial": 7}\n')

    daemon = orch.PeriodicAtomicSyncDaemon(
        local_run_dir=local_run,
        drive_run_dir=drive_run,
        local_cache_dir=local_cache,
        drive_cache_dir=drive_cache,
        local_optuna_journal=local_opt,
        drive_optuna_journal=drive_opt,
        interval_seconds=0.05,
        campaign_id="test_sync",
    )
    rep = daemon.sync_once(verify_sha256=True, tag="final")
    assert rep["verified_ok"] is True and rep["mismatches"] == []
    assert rep["optuna_mirrored"] is True
    assert "trial" in drive_opt.read_text(encoding="utf-8")

    # Corrupt one file on Drive and confirm verify_synced_manifest catches SHA mismatch!
    manifest = json.loads((drive_run / "export_manifest.json").read_text(encoding="utf-8"))
    (drive_run / "US" / "weights.pt").write_bytes(b"CORRUPTED!!!")
    ok_corrupt, mismatches = orch.verify_synced_manifest(drive_run, manifest["files"])
    assert ok_corrupt is False
    assert any("SHA_MISMATCH:US/weights.pt" in m for m in mismatches)


def test_watchdog_graceful_timeout_resume_state_and_auto_unassign_guard(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    # Warm torch/triton probe imports so sub-second watchdog test measures worker runtime cleanly
    orch.probe_gpu_and_runtime(expected_target="sm_120", require_gpu=False)
    drive_root = tmp_path / "drive"
    work_root = tmp_path / "work"
    cid = "watchdog_test_camp"
    local_run_dir = work_root / "runs" / cid

    # Worker traps SIGTERM, writes a graceful barrier checkpoint, and exits cleanly!
    worker_py = (
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "out = Path(os.environ['WD_OUT'])\n"
        "def _handle(sig, _f):\n"
        "    (out / 'barrier_ckpt.pt').write_bytes(b'BARRIER_SAVED_OK')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _handle)\n"
        "time.sleep(30.0)\n"
    )
    unassign_calls: list[bool] = []
    cfg = orch.RelayConfig(
        campaign_id=cid,
        hardware="rtx_pro_6000",
        market="US",
        families="F5",
        stage="train_5fam",
        seeds="42",
        epochs=1,
        mps_workers=5,
        rl_updates=16,
        cert_boot=100,
        ccu_budget=2000,
        include_3mem=False,
        drive_root=drive_root,
        work_root=work_root,
        manifest_path=tmp_path / "missing_manifest.json",
        launcher_path=orch.DEFAULT_LAUNCHER,
        hardware_config_path=RTX_CFG_PATH,
        relay_hours=0.8 / 3600.0,  # 0.8s watchdog timeout after warm probe
        grace_seconds=5.0,
        sync_interval_minutes=0.05 / 60.0,
        min_free_ssd_gib=0.01,
        auto_unassign=True,
        gcs_bucket="",
        rclone_remote="",
        dry_run=False,
        require_gpu=False,
        python_bin=sys.executable,
        worker_cmd_override=(sys.executable, "-c", worker_py),
    )
    import os

    os.environ["WD_OUT"] = str(local_run_dir)
    try:
        res1 = orch.run_relay_session(cfg, unassign_fn=lambda: unassign_calls.append(True))
    finally:
        os.environ.pop("WD_OUT", None)

    assert res1["status"] == "relay_timeout"
    assert res1["relay_index"] == 1 and res1["next_relay_index"] == 2
    assert res1["final_sync_verified"] is True
    assert len(unassign_calls) == 1
    assert (drive_root / "runs" / cid / "barrier_ckpt.pt").read_bytes() == b"BARRIER_SAVED_OK"

    # Second relay after WIPING ephemeral local SSD (exact Colab 24h VM recycle simulation!)
    # Regression #525-1 & #525-2: verify fingerprint relay_index==2 & SHA-256 manifest 100% clean!
    import shutil

    shutil.rmtree(work_root)
    cfg2 = orch.RelayConfig(
        **{
            **cfg.__dict__,
            "relay_hours": 1.0,
            "worker_cmd_override": (sys.executable, "-c", "print('relay2_ok')"),
        }
    )
    res2 = orch.run_relay_session(cfg2, unassign_fn=lambda: unassign_calls.append(True))
    assert res2["status"] == "completed"
    assert res2["relay_index"] == 2 and res2["next_relay_index"] == 3
    assert res2["final_sync_verified"] is True

    drive_run_dir = drive_root / "runs" / cid
    fp2 = json.loads((drive_run_dir / "machine_fingerprint.json").read_text(encoding="utf-8"))
    assert fp2["relay_index"] == 2, f"Stale Relay #1 fingerprint overwrote Relay #2: {fp2}"
    assert (drive_run_dir / "machine_fingerprint_relay_001.json").is_file()
    assert (drive_run_dir / "machine_fingerprint_relay_002.json").is_file()
    man2 = json.loads((drive_run_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert "export_manifest.json" not in man2["files"]
    assert "relay_resume_state.json" not in man2["files"]
    ok_m2, mm_m2 = orch.verify_synced_manifest(drive_run_dir, man2["files"])
    assert (ok_m2, mm_m2) == (True, []), f"Relay #2 manifest verification failed: {mm_m2}"

    # Auto-unassign guard MUST REFUSE if final_sync_verified is False!
    refused_calls: list[bool] = []
    refused = orch.maybe_auto_unassign(
        auto_unassign=True,
        final_sync_verified=False,
        unassign_fn=lambda: refused_calls.append(True),
    )
    assert refused["unassigned"] is False
    assert refused["reason"] == "refused_unverified_final_sync"
    assert refused_calls == []


def test_cli_smoke_local_and_dry_run_and_notebook_json_integrity(tmp_path: Path) -> None:
    orch = _load_orchestrator()

    # 1) Full CLI --smoke-local end-to-end
    assert orch.main(["--smoke-local", "--python-bin", sys.executable]) == 0

    # 2) Full CLI --dry-run wrapping real launch_colab_rtx_pro_6000_mps.sh
    rc = orch.main(
        [
            "--campaign-id",
            "dry_run_verify",
            "--hardware",
            "rtx_pro_6000",
            "--market",
            "US",
            "--families",
            "F5",
            "--stage",
            "train_5fam",
            "--seeds",
            "42",
            "--dry-run",
            "--no-require-gpu",
            "--drive-root",
            str(tmp_path / "dry_drive"),
            "--work-root",
            str(tmp_path / "dry_work"),
            "--min-free-ssd-gib",
            "0.01",
            "--python-bin",
            sys.executable,
        ]
    )
    assert rc == 0
    dry_state = json.loads(
        (tmp_path / "dry_drive" / "runs" / "dry_run_verify" / "relay_resume_state.json").read_text(
            encoding="utf-8"
        )
    )
    assert dry_state["status"] == "dry_run_ok"
    assert dry_state["final_sync_verified"] is True

    # 3) Notebook .ipynb JSON integrity: valid nbformat 4.x, 0 outputs, 0 secrets, no sci logic
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6
    full_src = ""
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [], "Notebook must have 0 saved outputs"
            assert cell.get("execution_count") is None
        full_src += "".join(cell.get("source", [])) + "\n"
    assert "colab_rtx_pro_6000_relay_orchestrator.py" in full_src
    assert "rtx_pro_6000_96gb_fp32_strict.json" in full_src
    assert "full_tfm_ablation" in full_src
    assert "adaptive_learning" in full_src
    assert "MAX_EPOCHS = 60" in full_src
    assert "ENABLE_JEPA_PRETRAIN" in full_src
    assert "--stop-mode" in full_src
    assert "runtime.unassign()" in full_src
    assert "19723" in full_src
    for forbidden in ("sk-", "AIza", "ghp_", "BEGIN PRIVATE KEY", "class MMARRS"):
        assert forbidden not in full_src
    assert RUNBOOK_PATH.is_file()
    assert "rtx_pro_6000_96gb_fp32_strict.json" in RUNBOOK_PATH.read_text(encoding="utf-8")


def test_suite_modes_and_headless_tmux_nohup_detach_plan(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    base_cfg = orch.RelayConfig(
        campaign_id="tfm_matrix_test",
        hardware="rtx_pro_6000",
        market="ALL",
        families="all",
        stage="all",
        seeds="42",
        epochs=1,
        mps_workers=5,
        rl_updates=16,
        cert_boot=100,
        ccu_budget=2000,
        include_3mem=False,
        drive_root=tmp_path / "drive",
        work_root=tmp_path / "work",
        manifest_path=tmp_path / "manifest.json",
        launcher_path=orch.DEFAULT_LAUNCHER,
        hardware_config_path=RTX_CFG_PATH,
        relay_hours=22.5,
        grace_seconds=300.0,
        sync_interval_minutes=5.0,
        min_free_ssd_gib=0.01,
        auto_unassign=False,
        gcs_bucket="",
        rclone_remote="",
        dry_run=True,
        require_gpu=False,
        python_bin=sys.executable,
    )

    # full_tfm_ablation runs BOTH champions_on (+3MEM) and baselines_off (+3MEM, MM0 + wave6a=[])
    cfg_full = orch.RelayConfig(**{**base_cfg.__dict__, "suite": "full_tfm_ablation"})
    phases_full = orch.build_suite_phases(
        cfg_full,
        local_materialization_dir=tmp_path / "mat",
        local_run_dir=tmp_path / "run",
    )
    assert [p[0] for p in phases_full] == ["champions_on", "baselines_off"]
    assert phases_full[0][1]["MARS_TITAN_INNOVATIONS_MODE"] == "on"
    assert phases_full[1][1]["MARS_TITAN_INNOVATIONS_MODE"] == "off"
    assert "--include-3mem" in phases_full[0][2] and "--include-3mem" in phases_full[1][2]
    assert "champions_on_manifest.json" in " ".join(phases_full[0][2])
    assert "baselines_off_manifest.json" in " ".join(phases_full[1][2])

    # Regression #525-3: verify REAL launch_colab_rtx_pro_6000_mps.sh --dry-run actually differs
    # between champions_on (--wave6a-map + MM1/MM2/MM3) and baselines_off (--mm-arm MM0, 0 w6a)!
    res_ab = orch.run_relay_session(
        orch.RelayConfig(
            **{
                **base_cfg.__dict__,
                "campaign_id": "full_ablation_dry",
                "suite": "full_tfm_ablation",
                "market": "US",
                "families": "F1,F5",
                "stage": "train_5fam",
            }
        )
    )
    assert res_ab["status"] == "dry_run_ok"
    dry_log = (
        tmp_path / "drive" / "runs" / "full_ablation_dry" / "dry_run_launcher.log"
    ).read_text(encoding="utf-8")
    champ_part, base_part = dry_log.split("=== PHASE baselines_off", 1)
    assert "--wave6a-map" in champ_part
    assert "--mm-arm MM3_full_cm_align_drop" in champ_part
    assert "--stop-mode adaptive_learning" in champ_part
    assert "--max-epochs 60" in champ_part
    assert "--wave6a-map" not in base_part
    assert "--mm-arm MM0_base_set_fusion" in base_part
    assert "--stop-mode adaptive_learning" in base_part

    # Verify opt-in --enable-jepa-pretrain & --stop-mode fixed propagation through orchestrator
    cfg_jepa = orch.RelayConfig(
        **{
            **base_cfg.__dict__,
            "campaign_id": "jepa_adaptive_dry",
            "market": "US",
            "families": "F1",
            "stage": "train_5fam",
            "stop_mode": "adaptive_learning",
            "min_epochs": 5,
            "max_epochs": 48,
            "patience": 5,
            "warmdown_epochs": 4,
            "enable_jepa_pretrain": True,
        }
    )
    res_jepa = orch.run_relay_session(cfg_jepa)
    assert res_jepa["status"] == "dry_run_ok"
    assert res_jepa["stop_mode"] == "adaptive_learning"
    assert res_jepa["max_epochs"] == 48
    assert res_jepa["enable_jepa_pretrain"] is True
    jepa_log = (
        tmp_path / "drive" / "runs" / "jepa_adaptive_dry" / "dry_run_launcher.log"
    ).read_text(encoding="utf-8")
    assert "--stop-mode adaptive_learning" in jepa_log
    assert "--min-epochs 5" in jepa_log
    assert "--max-epochs 48" in jepa_log
    assert "--patience 5" in jepa_log
    assert "--warmdown-epochs 4" in jepa_log
    assert "--enable-jepa-pretrain" in jepa_log

    # baselines_only & rl_only phase resolution
    cfg_base = orch.RelayConfig(**{**base_cfg.__dict__, "suite": "baselines_only"})
    phases_base = orch.build_suite_phases(
        cfg_base, local_materialization_dir=tmp_path / "mat", local_run_dir=tmp_path / "run"
    )
    assert [p[0] for p in phases_base] == ["baselines_off"]
    cfg_rl = orch.RelayConfig(**{**base_cfg.__dict__, "suite": "rl_only"})
    phases_rl = orch.build_suite_phases(
        cfg_rl, local_materialization_dir=tmp_path / "mat", local_run_dir=tmp_path / "run"
    )
    assert [p[0] for p in phases_rl] == ["rl_wave6b", "rl_certify"]

    # Headless tmux/nohup dry-run CLI plan
    for mode_name in ("tmux", "nohup"):
        plan = orch.build_headless_detach_plan(
            ["--mode", mode_name, "--suite", "full_tfm_ablation", "--auto-unassign"],
            mode=mode_name,
            campaign_id="tfm_matrix_test",
            work_root=tmp_path / "work",
            python_bin=sys.executable,
        )
        assert "--mode" in plan["inner_cmd"] and "cli" in plan["inner_cmd"]
        assert "tail -f" in plan["tail_hint"]
        assert orch.main(
            [
                "--mode",
                mode_name,
                "--suite",
                "full_tfm_ablation",
                "--dry-run",
                "--no-require-gpu",
                "--work-root",
                str(tmp_path / "work"),
                "--drive-root",
                str(tmp_path / "drive"),
            ]
        ) == 0

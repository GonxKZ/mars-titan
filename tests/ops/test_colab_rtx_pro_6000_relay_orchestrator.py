"""CPU-only verification suite for Dual-Node Colab G4 RTX PRO 6000 Relay Orchestrator & Notebooks.

Covers:
  1. Hardware JSON configs (`rtx_pro_6000_96gb_fp32_strict.json` &
     `dgx_gb10_128gb_fp32_strict.json`), strict FP32 env builder/verifier, and pre-2024 seal.
  2. Dual-node zero-collision isolation (`node_a_us` vs `node_b_cn`): ZERO overlapping writable
     paths (Drive, SSD, Triton/Inductor cache, Optuna JournalStorage, checkpoints, locked
     manifests, export manifests, GCS/rclone targets, tmux/nohup logs) + FM-8 market enforcement.
  3. 96 GB GDDR7 (`sm_120`) VRAM packing guard (`<= 86 GB / 96 GB`, `>= 10 GB` headroom across
     `D=256..1536+`) + per-node CCU/wall-time estimator (`--estimate-budget`).
  4. Fast SSD staging security (zip-slip/traversal rejection, `<2024` bundle seal, SSD headroom).
  5. Persistent cache restore + Optuna `JournalStorage` mirror + periodic atomic sync daemon +
     SHA-256 corruption detection + artifact completeness audit.
  6. Cross-relay resume state across ephemeral SSD wipe (`relay_timeout` -> wipe -> Relay #2 ->
     `completed`, preserving `node`, `next_relay_index`, fingerprints) + `--auto-unassign` refusal
     on unverified sync.
  7. ALL 3 notebooks (`colab_rtx_pro_6000_node_a_us.ipynb`, `colab_rtx_pro_6000_node_b_cn.ipynb`,
     `colab_mcp_rtx_pro_6000_master_train.ipynb`): valid nbformat 4, 0 saved outputs, 0 secrets,
     0 `/home/gpic/` or `scratch/` paths, monitoring dashboard, brutal benchmark, Wave-6/7 toggles.
  8. CLI flag contract parity against REAL `scripts/launch_colab_rtx_pro_6000_mps.sh` and
     `scripts/train_and_certify_5families_fp32.py` (ZERO unknown CLI arg bugs!).
  9. `--merge-nodes` SHA-256 verification (happy path + brutal benchmark aggregation + corruption
     fail-closed + FM-8 cross-market fail-closed + `<2024` seal fail-closed + `0` weights mixed!).
 10. End-to-end dry-run smoke execution for BOTH `node_a_us` and `node_b_cn` + `--smoke-local`.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mars_titan.evaluation.rtx_pro_6000_brutal_benchmark import (
    build_synthetic_multicrisis_panel,
    evaluate_directory_brutal_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ORCH_PATH = REPO_ROOT / "scripts" / "colab_rtx_pro_6000_relay_orchestrator.py"
LAUNCHER_PATH = REPO_ROOT / "scripts" / "launch_colab_rtx_pro_6000_mps.sh"
STAGE6_PATH = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
RTX_CFG_PATH = REPO_ROOT / "configs" / "hardware" / "rtx_pro_6000_96gb_fp32_strict.json"
GB10_CFG_PATH = REPO_ROOT / "configs" / "hardware" / "dgx_gb10_128gb_fp32_strict.json"
NOTEBOOK_MASTER = REPO_ROOT / "notebooks" / "colab_mcp_rtx_pro_6000_master_train.ipynb"
NOTEBOOK_NODE_A = REPO_ROOT / "notebooks" / "colab_rtx_pro_6000_node_a_us.ipynb"
NOTEBOOK_NODE_B = REPO_ROOT / "notebooks" / "colab_rtx_pro_6000_node_b_cn.ipynb"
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
    assert rtx["universe_and_seals"]["max_asset_table"] == 32768
    assert rtx["universe_and_seals"]["pre_2024_epoch_day_limit"] == 19723

    assert gb10["target"] == "sm_121"
    assert gb10["allocator"]["expandable_segments_forbidden"] is True
    assert "expandable_segments" not in gb10["allocator"]["pytorch_cuda_alloc_conf"]

    env_rtx = orch.build_strict_fp32_env(rtx, base_env={}, node_id="node_a_us")
    orch.verify_strict_fp32_env(env_rtx, target="sm_120")
    assert env_rtx["MARS_TITAN_NODE_ID"] == "node_a_us"

    env_gb10 = orch.build_strict_fp32_env(gb10, base_env={})
    orch.verify_strict_fp32_env(env_gb10, target="sm_121")

    bad_gb10 = dict(env_gb10)
    bad_gb10["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with pytest.raises(RuntimeError, match="sm_121"):
        orch.verify_strict_fp32_env(bad_gb10, target="sm_121")

    bad_tf32 = dict(env_rtx)
    bad_tf32["NVIDIA_TF32_OVERRIDE"] = "1"
    with pytest.raises(RuntimeError, match="Strict-FP32"):
        orch.verify_strict_fp32_env(bad_tf32, target="sm_120")


def test_dual_node_zero_collision_and_fm8_isolation_and_vram_packing(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    drive_root = tmp_path / "shared_drive"
    work_root = tmp_path / "local_ssd"

    # FM-8 node-market binding: node_a_us owns US exclusively, node_b_cn owns CN exclusively
    assert orch.resolve_effective_market("node_a_us", "ALL") == "US"
    assert orch.resolve_effective_market("node_a_us", "US") == "US"
    assert orch.resolve_effective_market("node_b_cn", "ALL") == "CN"
    assert orch.resolve_effective_market("node_b_cn", "CN") == "CN"
    with pytest.raises(ValueError, match="FM-8"):
        orch.resolve_effective_market("node_a_us", "CN")
    with pytest.raises(ValueError, match="FM-8"):
        orch.resolve_effective_market("node_b_cn", "US")

    layout_a = orch.resolve_node_isolation_layout(
        drive_root=drive_root,
        work_root=work_root,
        campaign_id="camp_w7",
        node="node_a_us",
        cache_key="99c9e68d-sm_120",
        market="ALL",
    )
    layout_b = orch.resolve_node_isolation_layout(
        drive_root=drive_root,
        work_root=work_root,
        campaign_id="camp_w7",
        node="node_b_cn",
        cache_key="99c9e68d-sm_120",
        market="ALL",
    )
    ver = orch.assert_dual_node_zero_collision(layout_a, layout_b)
    assert ver["zero_collision_verified"] is True
    assert layout_a.drive_node_root == drive_root / "node_a_us"
    assert layout_b.drive_node_root == drive_root / "node_b_cn"
    assert layout_a.drive_locked_manifest == (
        drive_root / "node_a_us" / "locked_full_dataset_manifest_US.json"
    )
    assert layout_b.drive_locked_manifest == (
        drive_root / "node_b_cn" / "locked_full_dataset_manifest_CN.json"
    )
    assert layout_a.remote_subpath == "node_a_us/camp_w7"
    assert layout_b.remote_subpath == "node_b_cn/camp_w7"

    # Headless tmux/nohup plans for Node A and Node B never collide either
    plan_a = orch.build_headless_detach_plan(
        ["--node", "node_a_us", "--mode", "tmux"],
        mode="tmux",
        campaign_id="camp_w7",
        work_root=work_root,
        python_bin=sys.executable,
        node="node_a_us",
    )
    plan_b = orch.build_headless_detach_plan(
        ["--node", "node_b_cn", "--mode", "tmux"],
        mode="tmux",
        campaign_id="camp_w7",
        work_root=work_root,
        python_bin=sys.executable,
        node="node_b_cn",
    )
    assert plan_a["session_name"] != plan_b["session_name"]
    assert plan_a["log_path"] != plan_b["log_path"]

    # 96 GB GDDR7 sm_120 VRAM packing guard (#598): strictly <= 84 GB (>= 12 GB floor) for
    # FULL US (4213..6000) & CN (810) across D=256..2048, auto-disabling preload ->
    # ZeroCopySessionStore, forcing gradient_checkpointing for D>=768, and stepping down W!
    for mkt, n_ass in (("US", 4213), ("US", 6000), ("CN", 810)):
        for d_val in (256, 512, 768, 1024, 1280, 1536, 2048):
            vp = orch.compute_sm120_vram_packing_plan(
                hardware="rtx_pro_6000",
                market=mkt,
                hidden_dim=d_val,
                requested_mps_workers=8,
                target_vram_util=0.85,
                gpu_preload_sessions=True,
                n_assets_override=n_ass,
            )
            assert vp["est_packed_vram_gb"] <= 84.0
            assert vp["est_headroom_gb"] >= 12.0
            assert vp["within_headroom_guard"] is True
            assert vp["recommended_mps_workers"] >= 1
            if d_val >= 768:
                assert vp["gradient_checkpointing"] is True
            if vp["preload_disabled_by_guard"]:
                assert vp["gpu_preload_sessions"] is False
                assert vp["session_streaming_backend"] == "ZeroCopySessionStore"

    # Explicit US D=1536, N=6000 wide-model stress check: triggers ALL 3 zero-OOM fallbacks
    vp_wide = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="US",
        hidden_dim=1536,
        requested_mps_workers=5,
        target_vram_util=0.85,
        gpu_preload_sessions=True,
        n_assets_override=6000,
    )
    assert vp_wide["raw_unadjusted_vram_gb"] > 84.0
    assert vp_wide["preload_disabled_by_guard"] is True
    assert vp_wide["gpu_preload_sessions"] is False
    assert vp_wide["session_streaming_backend"] == "ZeroCopySessionStore"
    assert vp_wide["gradient_checkpointing"] is True
    assert vp_wide["recommended_mps_workers"] < 5
    assert vp_wide["est_packed_vram_gb"] <= 84.0 and vp_wide["est_headroom_gb"] >= 12.0

    # Per-node CCU / wall-time estimator works for BOTH nodes via CLI --estimate-budget
    assert orch.main(["--estimate-budget", "--node", "node_a_us", "--market", "US"]) == 0
    assert orch.main(["--estimate-budget", "--node", "node_b_cn", "--market", "CN"]) == 0


def test_pre_2024_seal_and_ssd_staging_security(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    orch.assert_pre_2024_seal({"US": {"max_epoch_day": 19722, "max_date": "2023-12-31"}})
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.assert_pre_2024_seal({"US": {"max_epoch_day": 19723}})
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.assert_pre_2024_seal({"CN": {"max_date": "2024-01-02"}})

    with pytest.raises(RuntimeError, match="Insufficient local SSD space"):
        orch.check_ssd_headroom(tmp_path, min_free_gib=1e9)

    evil_tar = tmp_path / "evil.tar.gz"
    payload = tmp_path / "p.txt"
    payload.write_text("x", encoding="utf-8")
    with tarfile.open(evil_tar, "w:gz") as tf:
        tf.add(payload, arcname="../escape.txt")
    with pytest.raises(ValueError, match="Unsafe archive path traversal"):
        orch.safe_extract_archive(evil_tar, tmp_path / "dest")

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
    local_run = tmp_path / "work" / "node_a_us" / "run"
    drive_run = tmp_path / "drive" / "node_a_us" / "run"
    local_cache = tmp_path / "work" / "node_a_us" / "cache"
    drive_cache = tmp_path / "drive" / "node_a_us" / "cache"
    local_opt = tmp_path / "work" / "node_a_us" / "optuna" / "j.log"
    drive_opt = tmp_path / "drive" / "node_a_us" / "optuna" / "j.log"
    drive_locked = tmp_path / "drive" / "node_a_us" / "locked_full_dataset_manifest_US.json"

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

    (local_run / "US" / "run_artifacts" / "F5").mkdir(parents=True)
    (local_run / "US" / "run_artifacts" / "F5" / "best_model.pt").write_bytes(b"BEST_FP32")
    (local_run / "US" / "run_artifacts" / "F5" / "swa_model.pt").write_bytes(b"SWA_FP32")
    (local_run / "US" / "run_artifacts" / "F5" / "last_checkpoint.pt").write_bytes(b"LAST_FP32")
    (local_run / "US" / "run_artifacts" / "F5" / "config.json").write_text("{}", encoding="utf-8")
    (local_run / "US" / "autosize_hpo").mkdir(parents=True)
    (local_run / "US" / "autosize_hpo" / "locked_full_dataset_manifest_US.json").write_text(
        json.dumps({"dataset_sha256": "abc123", "max_epoch_day": 19720}), encoding="utf-8"
    )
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
        node="node_a_us",
        effective_market="US",
        drive_locked_manifest=drive_locked,
    )
    rep = daemon.sync_once(verify_sha256=True, tag="final")
    assert rep["verified_ok"] is True and rep["mismatches"] == []
    assert rep["optuna_mirrored"] is True
    assert rep["locked_manifest_mirrored"] is True
    assert drive_locked.is_file()

    manifest = json.loads((drive_run / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifact_completeness"]["counts"]["best_model_pt"] == 1
    assert manifest["artifact_completeness"]["counts"]["swa_model_pt"] == 1
    assert manifest["artifact_completeness"]["counts"]["last_checkpoint_pt"] == 1

    # Corrupt 1 file and verify SHA-256 detection catches it
    (drive_run / "US" / "run_artifacts" / "F5" / "best_model.pt").write_bytes(b"CORRUPTED!!!")
    ok_corrupt, mismatches = orch.verify_synced_manifest(drive_run, manifest["files"])
    assert ok_corrupt is False
    assert any("SHA_MISMATCH:US/run_artifacts/F5/best_model.pt" in m for m in mismatches)


def test_cross_relay_resume_state_and_auto_unassign_guard(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    orch.probe_gpu_and_runtime(expected_target="sm_120", require_gpu=False)
    drive_root = tmp_path / "drive"
    work_root = tmp_path / "work"
    cid = "watchdog_dual_camp"
    local_run_dir = work_root / "node_a_us" / "runs" / cid

    worker_py = (
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "out = Path(os.environ['WD_OUT'])\n"
        "def _handle(sig, _f):\n"
        "    (out / 'last_checkpoint.pt').write_bytes(b'BARRIER_CKPT_OK')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _handle)\n"
        "time.sleep(30.0)\n"
    )
    unassign_calls: list[bool] = []
    cfg = orch.RelayConfig(
        campaign_id=cid,
        node="node_a_us",
        hardware="rtx_pro_6000",
        market="US",
        families="F5",
        stage="train_5fam",
        seeds="42",
        epochs=0,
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
        relay_hours=0.8 / 3600.0,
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
    os.environ["WD_OUT"] = str(local_run_dir)
    try:
        res1 = orch.run_relay_session(cfg, unassign_fn=lambda: unassign_calls.append(True))
    finally:
        os.environ.pop("WD_OUT", None)

    assert res1["status"] == "relay_timeout"
    assert res1["node"] == "node_a_us" and res1["effective_market"] == "US"
    assert res1["max_epochs_safety"] == 500
    assert res1["relay_index"] == 1 and res1["next_relay_index"] == 2
    assert res1["final_sync_verified"] is True
    assert len(unassign_calls) == 1
    drive_run_dir = drive_root / "node_a_us" / "runs" / cid
    assert (drive_run_dir / "last_checkpoint.pt").read_bytes() == b"BARRIER_CKPT_OK"

    # Wipe ephemeral SSD (exact Colab 24h VM recycle simulation) and run Relay #2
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
    fp2 = json.loads((drive_run_dir / "machine_fingerprint.json").read_text(encoding="utf-8"))
    assert fp2["relay_index"] == 2 and fp2["node"] == "node_a_us"
    assert (drive_run_dir / "machine_fingerprint_relay_001.json").is_file()
    assert (drive_run_dir / "machine_fingerprint_relay_002.json").is_file()
    man2 = json.loads((drive_run_dir / "export_manifest.json").read_text(encoding="utf-8"))
    ok_m2, mm_m2 = orch.verify_synced_manifest(drive_run_dir, man2["files"])
    assert (ok_m2, mm_m2) == (True, [])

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


def test_all_three_notebooks_validation_and_runbook() -> None:
    orch = _load_orchestrator()
    res_a = orch.validate_notebook_file(
        NOTEBOOK_NODE_A, expected_node="node_a_us", expected_market="US"
    )
    res_b = orch.validate_notebook_file(
        NOTEBOOK_NODE_B, expected_node="node_b_cn", expected_market="CN"
    )
    res_m = orch.validate_notebook_file(NOTEBOOK_MASTER, expected_node="single")
    for res in (res_a, res_b, res_m):
        assert res["nbformat"] == 4
        assert res["outputs_clean"] is True
        assert res["secrets_clean"] is True
        assert res["paths_clean"] is True
        assert res["ast_clean"] is True
        assert res["total_cells"] >= 9

    # Node B explicitly declares CN T+1 + 10bps stamp duty + CSI 300 invariants + Wave-7F/8E
    nb_b_txt = NOTEBOOK_NODE_B.read_text(encoding="utf-8")
    assert "T+1" in nb_b_txt and "10.0" in nb_b_txt and "CSI_300" in nb_b_txt
    assert "MAX_EPOCHS_SAFETY = 500" in nb_b_txt
    assert "ENABLE_INTERLOOP = True" in nb_b_txt
    assert "ENABLE_CONSCIOUSNESS = True" in nb_b_txt
    assert "ENABLE_RIEMANNIAN_GAUGE = True" in nb_b_txt
    assert "MASTER_V8_DIR" in nb_b_txt and "AUTO_BUILD_MASTER_V8" in nb_b_txt
    for tok in (
        "F2_holonic_multiscale",
        "F4_arsenal32",
        "F5_apex_holonic",
        "F5_apex_arsenal32",
        "F5_apex_noise_disentangled",
        "F5_apex_ultimate_sota",
        "F1_interloop",
        "F5_apex_interloop",
        "F1_conscious",
        "F5_apex_conscious",
        "F1_gauge",
        "F5_apex_gauge",
        "build_master_multimodal_dataset_v8.py",
    ):
        assert tok in nb_b_txt

    nb_a_txt = NOTEBOOK_NODE_A.read_text(encoding="utf-8")
    assert "MAX_EPOCHS_SAFETY = 500" in nb_a_txt
    assert "ENABLE_INTERLOOP = True" in nb_a_txt
    assert "ENABLE_CONSCIOUSNESS = True" in nb_a_txt
    assert "ENABLE_RIEMANNIAN_GAUGE = True" in nb_a_txt
    for tok in (
        "F2_holonic_multiscale",
        "F5_apex_arsenal32",
        "F5_apex_ultimate_sota",
        "F5_apex_interloop",
        "F5_apex_conscious",
        "F5_apex_gauge",
        "build_master_multimodal_dataset_v8.py",
    ):
        assert tok in nb_a_txt

    nb_m_txt = NOTEBOOK_MASTER.read_text(encoding="utf-8")
    assert "ENABLE_INTERLOOP = True" in nb_m_txt
    assert "ENABLE_CONSCIOUSNESS = True" in nb_m_txt
    assert "ENABLE_RIEMANNIAN_GAUGE = True" in nb_m_txt
    assert "F5_apex_ultimate_sota" in nb_m_txt and "F5_apex_interloop" in nb_m_txt
    assert "F5_apex_conscious" in nb_m_txt and "F5_apex_gauge" in nb_m_txt

    assert RUNBOOK_PATH.is_file()
    rb_txt = RUNBOOK_PATH.read_text(encoding="utf-8")
    for tok in (
        "colab_rtx_pro_6000_node_a_us.ipynb",
        "colab_rtx_pro_6000_node_b_cn.ipynb",
        "--merge-nodes",
        "--max-epochs-safety 500",
        "--enable-interloop",
        "--enable-consciousness",
        "--enable-riemannian-gauge",
        "--master-v8-dir",
        "build_master_multimodal_dataset_v8.py",
        "InstitutionalMultiRegimeRLEnv",
        "F5_apex_ultimate_sota",
        "F5_apex_interloop",
        "F5_apex_conscious",
        "F5_apex_gauge",
        "rtx_pro_6000_brutal_benchmark.py",
        "rtx_pro_6000_96gb_fp32_strict.json",
    ):
        assert tok in rb_txt
    assert "/home/gpic/" not in rb_txt


def test_cli_flag_contract_parity_with_launcher_and_stage6(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    cfg = orch.RelayConfig(
        campaign_id="cli_parity_test",
        node="node_a_us",
        suite="full_tfm_ablation",
        hardware="rtx_pro_6000",
        market="US",
        families="all",
        stage="all",
        seeds="42",
        epochs=0,
        mps_workers=5,
        rl_updates=16,
        cert_boot=100,
        ccu_budget=2000,
        include_3mem=True,
        drive_root=tmp_path / "drive",
        work_root=tmp_path / "work",
        manifest_path=tmp_path / "m.json",
        launcher_path=LAUNCHER_PATH,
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
        enable_autosize=True,
        enable_jepa_pretrain=True,
        enable_noise_purity=True,
        enable_negative_aware=True,
        enable_wave7_noise_rejection=True,
        enable_interloop=True,
        enable_consciousness=True,
        enable_riemannian_gauge=True,
        enable_wave6b_rl=True,
        enable_wave6c_post=True,
        master_v8_dir=tmp_path / "v8_mock",
        gpu_preload_sessions=True,
        target_vram_util=0.85,
        gross_floor=0.65,
        allow_over_budget=True,
    )
    # 1) Live parity against REAL launch_colab_rtx_pro_6000_mps.sh: ZERO unknown CLI arg bugs!
    phases = orch.build_suite_phases(
        cfg, local_materialization_dir=tmp_path / "mat", local_run_dir=tmp_path / "run"
    )
    assert [p[0] for p in phases] == ["champions_on", "baselines_off"]

    emitted_live: set[str] = set()
    for _, _, cmd in phases:
        for tok in cmd:
            if tok.startswith("--"):
                emitted_live.add(tok)

    launcher_flags = orch.introspect_launcher_flags(LAUNCHER_PATH)
    unknown_in_launcher = sorted(emitted_live - launcher_flags)
    assert unknown_in_launcher == [], (
        f"Unknown CLI args emitted to real {LAUNCHER_PATH.name}: {unknown_in_launcher}"
    )

    # 1b) Introspected forwarding against an older launcher WITHOUT Wave-8 flags skips them safely
    old_launcher = tmp_path / "old_launcher.sh"
    old_launcher.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
        "  --node-id) shift 2 ;;\n"
        "  --suite) shift 2 ;;\n"
        "  --max-epochs-safety) shift 2 ;;\n"
        "  --gross-floor) shift 2 ;;\n"
        "  --target-vram-util) shift 2 ;;\n"
        "  --innovations-off) shift ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    cfg_old = orch.RelayConfig(**{**cfg.__dict__, "launcher_path": old_launcher})
    old_phases = orch.build_suite_phases(
        cfg_old, local_materialization_dir=tmp_path / "mat", local_run_dir=tmp_path / "run_old"
    )
    for _, _, old_cmd in old_phases:
        for w8_flag in (
            "--master-v8-dir",
            "--enable-consciousness",
            "--no-enable-consciousness",
            "--enable-riemannian-gauge",
            "--no-enable-riemannian-gauge",
        ):
            assert w8_flag not in old_cmd

    # 2) Strict Wave-7/8 (#586 + #589 + #699/#700) full contract check: ALL locked flags emitted!
    strict_phases = orch.build_suite_phases(
        cfg,
        local_materialization_dir=tmp_path / "mat",
        local_run_dir=tmp_path / "run_strict",
        strict_contract=True,
    )
    strict_on = strict_phases[0][2]
    strict_off = strict_phases[1][2]
    for tok in (
        "--node-id",
        "node_a_us",
        "--suite",
        "full_tfm_ablation",
        "--max-epochs-safety",
        "500",
        "--gross-floor",
        "0.65",
        "--target-vram-util",
        "0.85",
        "--gpu-preload-sessions",
        "--enable-noise-purity",
        "--enable-jepa-pretrain",
        "--enable-negative-aware",
        "--enable-wave7-noise-rejection",
        "--enable-interloop",
        "--enable-consciousness",
        "--enable-riemannian-gauge",
        "--master-v8-dir",
        "--enable-wave6b-rl",
        "--enable-wave6c-post",
        "--enable-autosize",
    ):
        assert tok in strict_on, f"Missing {tok} in strict champions_on command"
    for tok in (
        "--innovations-off",
        "--no-enable-noise-purity",
        "--no-enable-negative-aware",
        "--no-enable-wave7-noise-rejection",
        "--no-enable-interloop",
        "--no-enable-consciousness",
        "--no-enable-riemannian-gauge",
        "--no-enable-wave6b-rl",
        "--no-enable-wave6c-post",
    ):
        assert tok in strict_off, f"Missing {tok} in strict baselines_off command"
    assert "--enable-jepa-pretrain" not in strict_off
    assert "--master-v8-dir" not in strict_off

    # 3) Parity report cleanly audits both real launcher and Stage-6 script
    parity = orch.check_launcher_cli_parity(LAUNCHER_PATH, STAGE6_PATH)
    assert parity["launcher_supported_count"] >= 30
    assert set(parity["wave7_contract_flags"]) == set(orch.WAVE7_LOCKED_LAUNCHER_FLAGS)
    assert parity["launcher_full_wave7_parity"] is True, parity["missing_in_launcher"]
    assert parity["stage6_full_wave7_parity"] is True, parity["missing_in_stage6"]
    stage6_txt = STAGE6_PATH.read_text(encoding="utf-8")
    for baseline_s6_flag in (
        "--stop-mode",
        "--enable-jepa-pretrain",
        "--enable-negative-aware",
        "--enable-interloop",
        "--enable-consciousness",
        "--enable-riemannian-gauge",
        "--master-v8-dir",
        "--enable-wave6b-rl",
        "--enable-wave6c-post",
        "--innovations-off",
    ):
        assert baseline_s6_flag in stage6_txt

    # 4) Matched baseline toggle (--innovations-off) disables ALL Wave-6/7/8 innovations cleanly
    cfg_off = orch.RelayConfig(**{**cfg.__dict__, "innovations_off": True})
    phases_off = orch.build_suite_phases(
        cfg_off,
        local_materialization_dir=tmp_path / "mat",
        local_run_dir=tmp_path / "run_off",
        strict_contract=True,
    )
    assert [p[0] for p in phases_off] == ["baselines_off"]
    cmd_off = phases_off[0][2]
    assert "--innovations-off" in cmd_off
    assert "--no-enable-negative-aware" in cmd_off
    assert "--no-enable-noise-purity" in cmd_off
    assert "--no-enable-wave7-noise-rejection" in cmd_off
    assert "--no-enable-interloop" in cmd_off
    assert "--no-enable-consciousness" in cmd_off
    assert "--no-enable-riemannian-gauge" in cmd_off
    assert "--no-enable-wave6b-rl" in cmd_off
    assert "--no-enable-wave6c-post" in cmd_off
    assert "--enable-jepa-pretrain" not in cmd_off
    assert "--master-v8-dir" not in cmd_off


def test_merge_nodes_sha256_fm8_isolation_and_brutal_benchmark_aggregation(tmp_path: Path) -> None:
    orch = _load_orchestrator()
    drive_root = tmp_path / "shared_drive"
    cid = "dual_merge_camp"

    def _seed_verified_node(node: str, market: str, sr2_on: float, sr2_off: float) -> Path:
        run_dir = drive_root / node / "runs" / cid
        for phase, innov_off, sr2 in (
            ("champions_on", False, sr2_on),
            ("baselines_off", True, sr2_off),
        ):
            m_dir = run_dir / phase / market
            (m_dir / "preds_npz").mkdir(parents=True, exist_ok=True)
            (m_dir / "certification").mkdir(parents=True, exist_ok=True)
            (m_dir / "run_artifacts" / "F5").mkdir(parents=True, exist_ok=True)
            (m_dir / "run_artifacts" / "F5" / "best_model.pt").write_bytes(
                f"{market}_{phase}_WEIGHTS".encode()
            )
            gz_p = m_dir / f"train_{market}_F5_super_champ_fp32_strict.jsonl.gz"
            with gzip.open(gz_p, "wt", encoding="utf-8") as gz:
                gz.write(
                    json.dumps(
                        {
                            "market": market,
                            "regime": f"{market}_FULL",
                            "champion_id": "F5_super_champ",
                            "seed": 42,
                            "innovations_off": innov_off,
                            "oos_rank_ic": 0.082 if not innov_off else 0.055,
                            "oos_sr_1x": sr2 + 1.2,
                            "oos_sr_2x": sr2,
                            "oos_max_dd_2x": 0.032,
                            "mean_gross_exposure": 0.88,
                            "epochs_run": 19,
                            "stop_reason": "wsd_warmdown_completed",
                            "max_epoch_day": 19720,
                        }
                    )
                    + "\n"
                )
            cert_p = (
                m_dir / "certification" / f"stage6_certification_{market}_FULL_fp32_strict.json"
            )
            cert_p.write_text(
                json.dumps(
                    {
                        "market": market,
                        "regime": f"{market}_FULL",
                        "max_epoch_day": 19720,
                        "models": {"F5_super_champ": {"scorecard": {"passed": 14}}},
                    }
                ),
                encoding="utf-8",
            )

        # Seed locked dataset manifest + real Wave-7E brutal benchmark JSON inside node dir
        (run_dir / f"locked_full_dataset_manifest_{market}.json").write_text(
            json.dumps({"dataset_sha256": f"sha_{market}_locked", "max_epoch_day": 19720}),
            encoding="utf-8",
        )
        panel = build_synthetic_multicrisis_panel(
            model_id="F5_super_champ", market=market, signal_strength=0.0050, seed=42
        )
        np.savez(
            run_dir / "champions_on" / market / "preds_npz" / f"s6_{market}_F5.npz",
            ev_pred=panel.ev_pred,
            ev_y=panel.ev_y,
            ev_bounds=panel.ev_bounds,
            ev_day=panel.ev_day,
            ev_vol=panel.ev_vol,
            ev_adv=panel.ev_adv,
            ev_exp=panel.ev_exp,
            ev_aid=panel.ev_aid,
            gate_weight=panel.gate_weight,
        )
        evaluate_directory_brutal_benchmark(
            run_dir=run_dir, market=market, gross_floor=0.65, n_boot_spa=120
        )

        # Build verified export_manifest.json via PeriodicAtomicSyncDaemon
        sync = orch.sync_directory_atomic(run_dir, run_dir, compute_sha256=True)
        orch.atomic_write_json(
            run_dir / "export_manifest.json",
            {
                "schema_version": "2.1.0",
                "campaign_id": cid,
                "node": node,
                "market": market,
                "pre_2024_epoch_day_limit": 19723,
                "verified_ok": True,
                "mismatches": [],
                "file_count": len(sync["entries"]),
                "total_bytes": sync["total_bytes"],
                "files": sync["entries"],
            },
        )
        return run_dir

    dir_a = _seed_verified_node("node_a_us", "US", sr2_on=8.5, sr2_off=5.1)
    dir_b = _seed_verified_node("node_b_cn", "CN", sr2_on=4.2, sr2_off=2.0)

    # 1) Happy path --merge-nodes via CLI
    assert orch.main(
        ["--merge-nodes", "--campaign-id", cid, "--drive-root", str(drive_root)]
    ) == 0
    merged_dir = drive_root / "merged" / cid
    lb_json = json.loads((merged_dir / "unified_phd_leaderboard.json").read_text(encoding="utf-8"))
    lb_md = (merged_dir / "unified_phd_leaderboard.md").read_text(encoding="utf-8")
    assert lb_json["fm8_weights_isolated"] is True
    assert lb_json["weights_mixed_count"] == 0
    assert lb_json["node_a_us"]["sha256_verified"] is True
    assert lb_json["node_b_cn"]["sha256_verified"] is True
    assert lb_json["summary"]["us_entries"] == 2
    assert lb_json["summary"]["cn_entries"] == 2
    assert lb_json["summary"]["paired_ablation_entries"] == 2
    assert lb_json["summary"]["us_brutal_models"] == 1
    assert lb_json["summary"]["cn_brutal_models"] == 1
    assert "Wave-7E Brutal Zero-Cheating Benchmark Scorecard" in lb_md
    # ZERO .pt weights copied into merged_dir (FM-8 strict!)
    assert list(merged_dir.rglob("*.pt")) == []

    # 2) SHA-256 corruption in Node B MUST FAIL CLOSED
    bad_pt = dir_b / "champions_on" / "CN" / "run_artifacts" / "F5" / "best_model.pt"
    orig_bytes = bad_pt.read_bytes()
    bad_pt.write_bytes(b"TAMPERED_BYTE")
    with pytest.raises(RuntimeError, match="SHA-256 verification FAILED"):
        orch.merge_dual_node_exports(drive_root=drive_root, campaign_id=cid)
    bad_pt.write_bytes(orig_bytes)

    # 3) FM-8 violation (foreign CN file inside Node A) MUST FAIL CLOSED
    man_a = json.loads((dir_a / "export_manifest.json").read_text(encoding="utf-8"))
    foreign_p = dir_a / "CN" / "leaked.txt"
    foreign_p.parent.mkdir(parents=True, exist_ok=True)
    foreign_p.write_text("bad", encoding="utf-8")
    man_a["files"]["CN/leaked.txt"] = {"sha256": orch.sha256_file(foreign_p), "size_bytes": 3}
    orch.atomic_write_json(dir_a / "export_manifest.json", man_a)
    with pytest.raises(ValueError, match="FM-8 isolation violation"):
        orch.merge_dual_node_exports(drive_root=drive_root, campaign_id=cid)


def test_dual_node_dry_run_smoke_for_both_node_a_us_and_node_b_cn(tmp_path: Path) -> None:
    orch = _load_orchestrator()

    # 1) Full CLI --smoke-local end-to-end
    assert orch.main(["--smoke-local", "--python-bin", sys.executable]) == 0

    # 2) Real launcher --dry-run for BOTH node_a_us (US) AND node_b_cn (CN) simultaneously isolated
    drive_root = tmp_path / "dual_drive"
    work_root = tmp_path / "dual_work"
    for node_name, mkt in (("node_a_us", "US"), ("node_b_cn", "CN")):
        rc = orch.main(
            [
                "--campaign-id",
                "dual_dry_verify",
                "--node",
                node_name,
                "--market",
                mkt,
                "--suite",
                "full_tfm_ablation",
                "--hardware",
                "rtx_pro_6000",
                "--families",
                "F1,F5",
                "--stage",
                "train_5fam",
                "--seeds",
                "42",
                "--max-epochs-safety",
                "500",
                "--gross-floor",
                "0.65",
                "--gpu-preload-sessions",
                "--target-vram-util",
                "0.85",
                "--enable-noise-purity",
                "--enable-jepa-pretrain",
                "--enable-negative-aware",
                "--enable-wave7-noise-rejection",
                "--enable-interloop",
                "--enable-wave6b-rl",
                "--enable-wave6c-post",
                "--dry-run",
                "--no-require-gpu",
                "--drive-root",
                str(drive_root),
                "--work-root",
                str(work_root),
                "--min-free-ssd-gib",
                "0.01",
                "--python-bin",
                sys.executable,
            ]
        )
        assert rc == 0, f"Dry-run failed for {node_name}/{mkt}"
        run_dir = drive_root / node_name / "runs" / "dual_dry_verify"
        state = json.loads((run_dir / "relay_resume_state.json").read_text(encoding="utf-8"))
        assert state["status"] == "dry_run_ok"
        assert state["node"] == node_name
        assert state["effective_market"] == mkt
        assert state["max_epochs_safety"] == 500
        assert state["enable_interloop"] is True
        assert state["final_sync_verified"] is True

        dry_log = (run_dir / "dry_run_launcher.log").read_text(encoding="utf-8")
        champ_part, base_part = dry_log.split("=== PHASE baselines_off", 1)
        assert "--stop-mode adaptive_learning" in champ_part
        assert "--max-epochs 500" in champ_part
        assert "--enable-jepa-pretrain" in champ_part
        assert "--enable-negative-aware" in champ_part
        assert "--enable-interloop" in champ_part
        assert "--innovations-off" in base_part
        assert "--enable-negative-aware" not in base_part
        assert "--no-enable-interloop" in base_part
        assert "--enable-jepa-pretrain" not in base_part
        # Verify strict zero-collision: Node A dry-run NEVER touches CN, Node B NEVER touches US
        other_mkt = "CN" if mkt == "US" else "US"
        assert f"[MARKET={mkt}]" in champ_part
        assert f"[MARKET={other_mkt}]" not in dry_log


def test_verifier_595_p1_regressions_gross_floor_vram_packing_and_telemetry_skip(
    tmp_path: Path,
) -> None:
    orch = _load_orchestrator()

    # P1-1: RelayConfig MUST reject gross_floor < 0.65 or > 1.0
    for bad_gf in (0.10, 0.64, 1.20):
        with pytest.raises(ValueError, match="gross_floor"):
            orch.RelayConfig(
                campaign_id="bad_gf",
                hardware="rtx_pro_6000",
                market="US",
                families="F5",
                stage="train_5fam",
                seeds="42",
                epochs=0,
                mps_workers=5,
                rl_updates=16,
                cert_boot=100,
                ccu_budget=2000,
                include_3mem=False,
                drive_root=tmp_path / "d",
                work_root=tmp_path / "w",
                manifest_path=tmp_path / "m.json",
                launcher_path=LAUNCHER_PATH,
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
                gross_floor=bad_gf,
            )

    # P1-3: estimate_node_campaign_budget wires compute_sm120_vram_packing_plan WITHOUT clamping
    # and auto-adjusts recommended_mps_workers at D=1536 so packed VRAM stays <= 86 GB!
    est = orch.estimate_node_campaign_budget(
        node="node_a_us",
        market="US",
        hardware="rtx_pro_6000",
        suite="full_tfm_ablation",
        hidden_dim_nominal=1536,
        mps_workers=5,
        enable_autosize=True,
        gpu_preload_sessions=True,
        target_vram_util=0.85,
    )
    assert est["vram_packing_plan"]["hidden_dim"] == 1536
    assert est["vram_packing_plan"]["gradient_checkpointing"] is True
    assert est["vram_packing_plan"]["session_streaming_backend"] == "ZeroCopySessionStore"
    assert est["recommended_mps_workers"] < 5
    assert est["est_packed_vram_gb"] <= 84.0
    assert est["est_requested_unadjusted_vram_gb"] > 84.0  # Unclamped exceedance exposed!
    assert est["within_headroom_guard"] is True
    assert est["models_champions_on"] == 29
    assert est["models_frontier_variants"] == 6
    assert est["models_interloop_variants"] == 5
    assert est["models_conscious_variants"] == 5
    assert est["models_gauge_variants"] == 5
    assert est["enable_interloop"] is True
    assert est["enable_consciousness"] is True
    assert est["enable_riemannian_gauge"] is True
    assert len(orch._ALL_TFM_CHAMPION_IDS) == 29
    for req_cid in (
        "F5_apex_noise_disentangled",
        "F5_apex_ultimate_sota",
        "F1_interloop",
        "F2_interloop",
        "F3_interloop",
        "F4_interloop",
        "F5_apex_interloop",
        "F1_conscious",
        "F2_conscious",
        "F3_conscious",
        "F4_conscious",
        "F5_apex_conscious",
        "F1_gauge",
        "F2_gauge",
        "F3_gauge",
        "F4_gauge",
        "F5_apex_gauge",
    ):
        assert req_cid in orch._ALL_TFM_CHAMPION_IDS
    ab_man = orch.write_suite_ablation_manifest(tmp_path / "ab.json", innovations_on=True)
    ab_data = json.loads(ab_man.read_text(encoding="utf-8"))
    for req_cid in orch._ALL_TFM_CHAMPION_IDS:
        assert req_cid in ab_data["US"]["families"]
        assert req_cid in ab_data["CN"]["families"]

    # P1-4: _collect_node_leaderboard_rows MUST skip epoch_telemetry.jsonl.gz (no 'unknown' row)
    run_dir = tmp_path / "node_a_run"
    tel_dir = run_dir / "champions_on" / "US" / "run_artifacts" / "F5"
    tel_dir.mkdir(parents=True)
    tel_p = tel_dir / "epoch_telemetry.jsonl.gz"
    with gzip.open(tel_p, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps({"epoch": 1, "val_rank_ic": 0.07, "eRank": 42.0}) + "\n")
    rel = tel_p.relative_to(run_dir).as_posix()
    rows, _ = orch._collect_node_leaderboard_rows(
        run_dir=run_dir,
        expected_market="US",
        files_map={rel: {"size_bytes": tel_p.stat().st_size, "sha256": orch.sha256_file(tel_p)}},
    )
    assert rows == [], f"Telemetry log leaked into OOS leaderboard: {rows}"

    # Wave-7F/7H telemetry capture in _collect_node_leaderboard_rows
    il_gz = run_dir / "champions_on" / "US" / "train_US_F5_apex_interloop.jsonl.gz"
    with gzip.open(il_gz, "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps(
                {
                    "market": "US",
                    "regime": "US_2013",
                    "champion_id": "F5_apex_interloop",
                    "seed": 42,
                    "oos_rank_ic": 0.088,
                    "oos_net_sharpe_1x": 7.1,
                    "oos_net_sharpe_2x": 5.8,
                    "oos_mean_gross_exposure": 0.91,
                    "oos_interloop_mean_depth": 2.35,
                    "oos_interloop_lcka": 0.791,
                    "max_epoch_day": 19720,
                }
            )
            + "\n"
        )
    rel_il = il_gz.relative_to(run_dir).as_posix()
    il_rows, _ = orch._collect_node_leaderboard_rows(
        run_dir=run_dir,
        expected_market="US",
        files_map={
            rel_il: {"size_bytes": il_gz.stat().st_size, "sha256": orch.sha256_file(il_gz)}
        },
    )
    assert len(il_rows) == 1
    assert il_rows[0]["mean_oos_sr_2x"] == 5.8
    assert il_rows[0]["mean_gross_exposure"] == 0.91
    assert il_rows[0]["mean_interloop_depth"] == 2.35
    assert il_rows[0]["mean_interloop_lcka"] == 0.791

    # Wave-7J optional --external-multimodal-dir CLI + fail-closed FM-8 / missing / seal checks
    ext_mm = tmp_path / "ext_mm_data"
    (ext_mm / "US").mkdir(parents=True)
    man_us = ext_mm / "US" / "external_multimodal_manifest_US.json"
    man_us.write_text(
        json.dumps(
            {
                "market": "US",
                "max_epoch_day": 19720,
                "gates_passed": True,
                "dataset_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )
    ns = orch.parse_args(["--node", "node_a_us", "--external-multimodal-dir", str(ext_mm)])
    assert ns.external_multimodal_dir == ext_mm
    ver_ok = orch.verify_external_multimodal_dir(ext_mm, markets=["US"])
    assert ver_ok["US"]["max_epoch_day"] == 19720

    # Cross-market dir (US dir requested with CN) MUST fail closed with FM-8 ValueError
    with pytest.raises(ValueError, match="FM-8"):
        orch.verify_external_multimodal_dir(ext_mm / "US", markets=["CN"])
    # Missing/empty dir MUST fail closed with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="missing"):
        orch.verify_external_multimodal_dir(tmp_path / "nonexistent_ext_mm", markets=["US"])
    # Missing `market` key MUST fail closed with FM-8 ValueError
    man_us.write_text(
        json.dumps({"max_epoch_day": 19720, "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="FM-8"):
        orch.verify_external_multimodal_dir(ext_mm, markets=["US"])
    # Missing `max_epoch_day` key MUST fail closed with Pre-2024 ValueError
    man_us.write_text(
        json.dumps({"market": "US", "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.verify_external_multimodal_dir(ext_mm, markets=["US"])
    # `max_epoch_day >= 19723` MUST fail closed with Pre-2024 ValueError
    man_us.write_text(
        json.dumps({"market": "US", "max_epoch_day": 19725, "gates_passed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.verify_external_multimodal_dir(ext_mm, markets=["US"])


def test_redteam_661_p0_2_per_worker_preload_vram_and_manifest_hijack_guard(tmp_path: Path) -> None:
    orch = _load_orchestrator()

    # 1) P0-2A: US D=256, L=4, W=5 with gpu_preload_sessions=True MUST budget W * preload
    #    (5 * 16 GB) & auto-disable --gpu-preload-sessions -> ZeroCopySessionStore!
    vp_us_d256 = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="US",
        hidden_dim=256,
        backbone_layers=4,
        requested_mps_workers=5,
        target_vram_util=0.85,
        gpu_preload_sessions=True,
    )
    assert vp_us_d256["raw_unadjusted_vram_gb"] > 100.0, vp_us_d256
    assert vp_us_d256["preload_disabled_by_guard"] is True
    assert vp_us_d256["gpu_preload_sessions"] is False
    assert vp_us_d256["session_streaming_backend"] == "ZeroCopySessionStore"
    assert vp_us_d256["preload_vram_gb"] == 0.0
    assert vp_us_d256["est_packed_vram_gb"] <= 84.0
    assert vp_us_d256["within_headroom_guard"] is True

    # CN W=2, D=256 fits with preload=True AND MUST budget 2 * 3.8 = 7.6 GB total preload!
    vp_cn_w2 = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="CN",
        hidden_dim=256,
        backbone_layers=4,
        requested_mps_workers=2,
        target_vram_util=0.85,
        gpu_preload_sessions=True,
    )
    assert vp_cn_w2["gpu_preload_sessions"] is True
    assert vp_cn_w2["recommended_mps_workers"] == 2
    assert vp_cn_w2["per_worker_preload_vram_gb"] == pytest.approx(3.8, abs=0.02)
    assert vp_cn_w2["preload_vram_gb"] == pytest.approx(7.6, abs=0.05)
    assert vp_cn_w2["est_packed_vram_gb"] == pytest.approx(
        2.0 * (vp_cn_w2["per_worker_vram_gb"] + 3.8), abs=0.1
    )

    # #661 repro: US D=768, L=8, W=4 — checkpointing discount ONLY on activations (0.547x),
    # NEVER on weights/AdamW, and NEVER when gradient_checkpointing=False!
    vp_d768_off = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="US",
        hidden_dim=768,
        backbone_layers=8,
        requested_mps_workers=4,
        target_vram_util=0.85,
        gpu_preload_sessions=False,
        gradient_checkpointing=False,
    )
    vp_d768_on = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="US",
        hidden_dim=768,
        backbone_layers=8,
        requested_mps_workers=4,
        target_vram_util=0.85,
        gpu_preload_sessions=False,
        gradient_checkpointing=True,
    )
    assert vp_d768_off["gradient_checkpointing"] is False
    assert vp_d768_on["gradient_checkpointing"] is True
    assert vp_d768_on["selective_ckpt_act_factor"] == pytest.approx(0.547, abs=1e-6)
    assert vp_d768_off["weights_and_opt_vram_gb"] == vp_d768_on["weights_and_opt_vram_gb"]
    assert vp_d768_on["activations_vram_gb"] == pytest.approx(
        vp_d768_off["activations_vram_gb"] * 0.547, abs=0.05
    )
    assert vp_d768_off["per_worker_vram_gb"] > vp_d768_on["per_worker_vram_gb"]
    assert vp_d768_off["recommended_mps_workers"] < 4
    assert vp_d768_on["recommended_mps_workers"] <= 3  # 4 workers would exceed 84.0 GB!
    assert vp_d768_off["est_packed_vram_gb"] <= 84.0
    assert vp_d768_on["est_packed_vram_gb"] <= 84.0

    # 2) P0-2B: mirror_locked_dataset_manifest MUST NEVER overwrite champion manifest with
    #    newer baselines_off / innovations_off manifest under full_tfm_ablation!
    local_run = tmp_path / "run_ablation"
    fname = "locked_full_dataset_manifest_US.json"
    champ_p = local_run / "champions_on" / "US" / "autosize_hpo" / fname
    base_p = local_run / "baselines_off" / "US" / "autosize_hpo" / fname
    champ_p.parent.mkdir(parents=True)
    base_p.parent.mkdir(parents=True)
    champ_p.write_text(
        json.dumps(
            {
                "mode": "locked_full_dataset_autosize_hpo",
                "innovations_off": False,
                "dataset_sha256": "champ_on_sha_111",
                "max_epoch_day": 19720,
            }
        ),
        encoding="utf-8",
    )
    base_p.write_text(
        json.dumps(
            {
                "mode": "baselines_off",
                "innovations_off": True,
                "dataset_sha256": "baselines_off_sha_999",
                "max_epoch_day": 19720,
            }
        ),
        encoding="utf-8",
    )
    # Force baselines_off mtime strictly NEWER than champions_on (exact #661 hijack sequence!)
    st_c = champ_p.stat()
    os.utime(base_p, (st_c.st_atime + 120.0, st_c.st_mtime + 120.0))

    drive_locked = tmp_path / "drive_node_a" / "locked_full_dataset_manifest_US.json"
    m_res = orch.mirror_locked_dataset_manifest(
        local_run, drive_locked, effective_market="US"
    )
    assert m_res["mirrored"] is True
    assert m_res["skipped_baselines_off"] == 1
    assert "champions_on" in m_res["source"]
    assert "baselines_off" not in m_res["source"]
    mirrored_data = json.loads(drive_locked.read_text(encoding="utf-8"))
    assert mirrored_data["dataset_sha256"] == "champ_on_sha_111"
    assert mirrored_data["innovations_off"] is False

    # If ONLY baselines_off or innovations_off manifest exists, MUST NOT mirror or overwrite!
    only_base_run = tmp_path / "only_base_run"
    ob_p = only_base_run / "US" / "autosize_hpo" / "locked_full_dataset_manifest_US.json"
    ob_p.parent.mkdir(parents=True)
    ob_p.write_text(
        json.dumps({"innovations_off": True, "dataset_sha256": "bad", "max_epoch_day": 19720}),
        encoding="utf-8",
    )
    m_skip = orch.mirror_locked_dataset_manifest(
        only_base_run, drive_locked, effective_market="US"
    )
    assert m_skip["mirrored"] is False
    assert m_skip["skipped_baselines_off"] == 1
    kept = json.loads(drive_locked.read_text(encoding="utf-8"))
    assert kept["dataset_sha256"] == "champ_on_sha_111"

    # 3) P0-2C: full_tfm_ablation MUST NOT leak external multimodal env into baselines_off
    ext_mm = tmp_path / "ext_mm_leak_check"
    (ext_mm / "US").mkdir(parents=True)
    (ext_mm / "US" / "external_multimodal_manifest_US.json").write_text(
        json.dumps(
            {
                "market": "US",
                "max_epoch_day": 19720,
                "gates_passed": True,
                "dataset_sha256": "x",
            }
        ),
        encoding="utf-8",
    )
    rc = orch.main(
        [
            "--campaign-id",
            "ext_leak_check",
            "--node",
            "node_a_us",
            "--market",
            "US",
            "--suite",
            "full_tfm_ablation",
            "--hardware",
            "rtx_pro_6000",
            "--families",
            "F1",
            "--stage",
            "train_5fam",
            "--seeds",
            "42",
            "--external-multimodal-dir",
            str(ext_mm),
            "--dry-run",
            "--no-require-gpu",
            "--drive-root",
            str(tmp_path / "leak_drive"),
            "--work-root",
            str(tmp_path / "leak_work"),
            "--min-free-ssd-gib",
            "0.01",
            "--python-bin",
            sys.executable,
        ]
    )
    assert rc == 0
    dry_txt = (
        tmp_path / "leak_drive" / "node_a_us" / "runs" / "ext_leak_check" / "dry_run_launcher.log"
    ).read_text(encoding="utf-8")
    champ_txt, base_txt = dry_txt.split("=== PHASE baselines_off", 1)
    assert "--external-multimodal-dir" in champ_txt
    assert "--external-multimodal-dir" not in base_txt


def test_wave8e_master_v8_fail_closed_auto_build_zero_collision_and_baselines_off_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = _load_orchestrator()

    # 1) Fail-closed verify_master_v8_dir: valid US/CN, cross-market FM-8, missing, >=19723, gates
    v8_root = tmp_path / "master_v8"
    for mkt in ("US", "CN"):
        (v8_root / mkt).mkdir(parents=True)
        (v8_root / mkt / f"master_v8_manifest_{mkt}.json").write_text(
            json.dumps(
                {
                    "schema_version": "master_multimodal_v8_sota_v1",
                    "market": mkt,
                    "max_epoch_day": 19720,
                    "max_date": "2023-12-29",
                    "gates_passed": True,
                    "dataset_sha256": f"sha_v8_{mkt}",
                    "total_v8_features": 80,
                }
            ),
            encoding="utf-8",
        )

    ver_us = orch.verify_master_v8_dir(v8_root, markets=["US"])
    assert ver_us["US"]["max_epoch_day"] == 19720
    assert ver_us["US"]["total_v8_features"] == 80
    ver_cn = orch.verify_master_v8_dir(v8_root, markets=["CN"])
    assert ver_cn["CN"]["dataset_sha256"] == "sha_v8_CN"

    # Cross-market FM-8 violations MUST fail closed
    with pytest.raises(ValueError, match="FM-8"):
        orch.verify_master_v8_dir(v8_root / "US", markets=["CN"])
    with pytest.raises(ValueError, match="FM-8"):
        orch.verify_master_v8_dir(v8_root / "CN", markets=["US"])
    # Missing directory MUST fail closed
    with pytest.raises(FileNotFoundError, match="missing"):
        orch.verify_master_v8_dir(tmp_path / "nonexistent_v8", markets=["US"])

    man_us = v8_root / "US" / "master_v8_manifest_US.json"
    orig_us = man_us.read_text(encoding="utf-8")
    try:
        # Missing market key -> FM-8 ValueError
        man_us.write_text(
            json.dumps({"max_epoch_day": 19720, "gates_passed": True}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="FM-8"):
            orch.verify_master_v8_dir(v8_root, markets=["US"])
        # Missing / bool / >= 19723 max_epoch_day or 2024+ max_date -> Pre-2024 ValueError
        for bad in (
            {"market": "US", "gates_passed": True},
            {"market": "US", "max_epoch_day": True, "gates_passed": True},
            {"market": "US", "max_epoch_day": 19723, "gates_passed": True},
            {
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2024-01-01",
                "gates_passed": True,
            },
        ):
            man_us.write_text(json.dumps(bad), encoding="utf-8")
            with pytest.raises(ValueError, match="Pre-2024"):
                orch.verify_master_v8_dir(v8_root, markets=["US"])
        # gates_passed != True -> RuntimeError
        for bad_g in (False, "true", 1):
            man_us.write_text(
                json.dumps({"market": "US", "max_epoch_day": 19720, "gates_passed": bad_g}),
                encoding="utf-8",
            )
            with pytest.raises(RuntimeError, match="failed prefit gates"):
                orch.verify_master_v8_dir(v8_root, markets=["US"])
    finally:
        man_us.write_text(orig_us, encoding="utf-8")

    # 2) Per-node Master v8 auto-build CLI enforces FM-8 & zero collision between Node A & Node B
    cmd_a = orch.build_master_v8_command_for_node(
        python_bin=sys.executable,
        node="node_a_us",
        markets=["US"],
        output_dir=tmp_path / "d" / "node_a_us" / "master_v8",
        cache_dir=tmp_path / "d" / "node_a_us" / "master_v8_cache",
    )
    cmd_b = orch.build_master_v8_command_for_node(
        python_bin=sys.executable,
        node="node_b_cn",
        markets=["CN"],
        output_dir=tmp_path / "d" / "node_b_cn" / "master_v8",
        cache_dir=tmp_path / "d" / "node_b_cn" / "master_v8_cache",
    )
    assert "build_master_multimodal_dataset_v8.py" in cmd_a[1]
    assert "--strict-fail-on-2024" in cmd_a and "--skip-sec-edgar" not in cmd_a
    assert "--strict-fail-on-2024" in cmd_b and "--skip-sec-edgar" in cmd_b
    with pytest.raises(ValueError, match="FM-8"):
        orch.build_master_v8_command_for_node(
            python_bin=sys.executable,
            node="node_a_us",
            markets=["CN"],
            output_dir=tmp_path / "x",
            cache_dir=tmp_path / "xc",
        )
    with pytest.raises(ValueError, match="FM-8"):
        orch.build_master_v8_command_for_node(
            python_bin=sys.executable,
            node="node_b_cn",
            markets=["US"],
            output_dir=tmp_path / "y",
            cache_dir=tmp_path / "yc",
        )

    # 3) Dual-node (Node A US & Node B CN) full dry-runs with Wave-8A/8B/8D flags + ambient env
    #    prove MARS_TITAN_MASTER_V8_DIR & --master-v8-dir are active in champions_on and
    #    100% stripped in baselines_off!
    drive_root = tmp_path / "w8_dual_drive"
    work_root = tmp_path / "w8_dual_work"
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_MASTER_V8_DIR", str(v8_root))
        for node_name, mkt in (("node_a_us", "US"), ("node_b_cn", "CN")):
            rc = orch.main(
                [
                    "--campaign-id",
                    "w8e_dry_verify",
                    "--node",
                    node_name,
                    "--market",
                    mkt,
                    "--suite",
                    "full_tfm_ablation",
                    "--hardware",
                    "rtx_pro_6000",
                    "--families",
                    "F1,F5_apex_conscious,F5_apex_gauge",
                    "--stage",
                    "train_5fam",
                    "--seeds",
                    "42",
                    "--enable-interloop",
                    "--enable-consciousness",
                    "--enable-riemannian-gauge",
                    "--master-v8-dir",
                    str(v8_root),
                    "--dry-run",
                    "--no-require-gpu",
                    "--drive-root",
                    str(drive_root),
                    "--work-root",
                    str(work_root),
                    "--min-free-ssd-gib",
                    "0.01",
                    "--python-bin",
                    sys.executable,
                ]
            )
            assert rc == 0, f"Wave-8E dry-run failed for {node_name}/{mkt}"
            run_dir = drive_root / node_name / "runs" / "w8e_dry_verify"
            st = json.loads((run_dir / "relay_resume_state.json").read_text(encoding="utf-8"))
            assert st["status"] == "dry_run_ok"
            assert st["enable_consciousness"] is True
            assert st["enable_riemannian_gauge"] is True
            assert st["master_v8_dir"] == str(v8_root)
            assert st["master_v8_verified"][mkt]["max_epoch_day"] == 19720

            dry_txt = (run_dir / "dry_run_launcher.log").read_text(encoding="utf-8")
            c_txt, b_txt = dry_txt.split("=== PHASE baselines_off", 1)
            assert "--master-v8-dir" in c_txt
            assert "--enable-consciousness" in c_txt
            assert "--enable-riemannian-gauge" in c_txt
            assert "--master-v8-dir" not in b_txt
            assert "--no-enable-consciousness" in b_txt
            assert "--no-enable-riemannian-gauge" in b_txt
            assert "--enable-consciousness" not in b_txt
            assert "--enable-riemannian-gauge" not in b_txt
            assert "--innovations-off" in b_txt

    # 4) --auto-build-master-v8 dry-run plans strictly isolated per-node Master v8 paths
    rc_ab = orch.main(
        [
            "--campaign-id",
            "w8e_autobuild_dry",
            "--node",
            "node_b_cn",
            "--market",
            "CN",
            "--suite",
            "champions",
            "--hardware",
            "rtx_pro_6000",
            "--families",
            "F1",
            "--stage",
            "train_5fam",
            "--seeds",
            "42",
            "--auto-build-master-v8",
            "--dry-run",
            "--no-require-gpu",
            "--drive-root",
            str(drive_root),
            "--work-root",
            str(work_root),
            "--min-free-ssd-gib",
            "0.01",
            "--python-bin",
            sys.executable,
        ]
    )
    assert rc_ab == 0
    st_ab = json.loads(
        (drive_root / "node_b_cn" / "runs" / "w8e_autobuild_dry" / "relay_resume_state.json")
        .read_text(encoding="utf-8")
    )
    assert st_ab["auto_build_master_v8"] is True
    assert st_ab["master_v8_auto_build"]["markets_planned"] == ["CN"]
    assert "node_b_cn/master_v8" in st_ab["master_v8_auto_build"]["output_dir"]
    assert "node_a_us" not in st_ab["master_v8_auto_build"]["output_dir"]




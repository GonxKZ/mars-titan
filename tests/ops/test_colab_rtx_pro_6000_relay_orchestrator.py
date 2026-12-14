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
    assert gb10["usable_vram_gb"] == 54.0
    assert gb10["concurrency"]["use_cuda_mps"] is False
    assert gb10["concurrency"]["mps_workers_default"] == 1
    assert gb10["concurrency"]["mps_workers_max"] == 1
    assert gb10["concurrency"]["max_mps_workers"] == 1
    assert gb10["allocator"]["expandable_segments_allowed"] is True
    assert gb10["allocator"]["expandable_segments_forbidden"] is False
    assert gb10["allocator"]["pytorch_cuda_alloc_conf"] == (
        "expandable_segments:True,garbage_collection_threshold:0.6"
    )

    env_rtx = orch.build_strict_fp32_env(rtx, base_env={}, node_id="node_a_us")
    orch.verify_strict_fp32_env(env_rtx, target="sm_120")
    assert env_rtx["MARS_TITAN_NODE_ID"] == "node_a_us"
    assert env_rtx["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,garbage_collection_threshold:0.6"
    )

    env_gb10 = orch.build_strict_fp32_env(gb10, base_env={})
    orch.verify_strict_fp32_env(env_gb10, target="sm_121")
    assert env_gb10["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,garbage_collection_threshold:0.6"
    )

    bad_gb10 = dict(env_gb10)
    bad_gb10["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
    with pytest.raises(RuntimeError, match="sm_121"):
        orch.verify_strict_fp32_env(bad_gb10, target="sm_121")

    bad_rtx = dict(env_rtx)
    bad_rtx["PYTORCH_CUDA_ALLOC_CONF"] = ""
    with pytest.raises(RuntimeError, match="sm_120"):
        orch.verify_strict_fp32_env(bad_rtx, target="sm_120")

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
    # C02 contract: a 0-prediction "completed" US run MUST fail closed (`artifact_complete_ok=False`
    # and `final_sync_verified=False`), while SHA-256 sync integrity remains `True`!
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
    assert res2["final_sync_verified"] is False
    fp2 = json.loads((drive_run_dir / "machine_fingerprint.json").read_text(encoding="utf-8"))
    assert fp2["relay_index"] == 2 and fp2["node"] == "node_a_us"
    assert (drive_run_dir / "machine_fingerprint_relay_001.json").is_file()
    assert (drive_run_dir / "machine_fingerprint_relay_002.json").is_file()
    man2 = json.loads((drive_run_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert man2["sha256_verified_ok"] is True
    assert man2["artifact_complete_ok"] is False
    assert man2["verified_ok"] is False
    ok_m2, mm_m2 = orch.verify_synced_manifest(drive_run_dir, man2["files"])
    assert (ok_m2, mm_m2) == (True, [])

    # Positive C02 control (fresh campaign with real worker emitting checkpoint + valid .npz +
    # certification JSON) MUST pass BOTH `artifact_complete_ok=True` and `final_sync_verified=True`!
    shutil.rmtree(work_root)
    cid_complete = f"{cid}_complete"
    local_run_dir_c = work_root / "node_a_us" / "runs" / cid_complete
    drive_run_dir_c = drive_root / "node_a_us" / "runs" / cid_complete
    worker_complete_py = (
        "import os, numpy as np\n"
        "from pathlib import Path\n"
        "out = Path(os.environ['WD_OUT'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'best_model.pt').write_bytes(b'BEST_MODEL_OK')\n"
        "np.savez(out / 'F5_super_champ.npz', ev_pred=np.array([0.01], dtype=np.float32))\n"
        "(out / 'stage6_certification_US.json').write_text('{\"ok\": true}', encoding='utf-8')\n"
    )
    cfg3 = orch.RelayConfig(
        **{
            **cfg.__dict__,
            "campaign_id": cid_complete,
            "relay_hours": 1.0,
            "run_brutal_benchmark": False,
            "worker_cmd_override": (sys.executable, "-c", worker_complete_py),
        }
    )
    os.environ["WD_OUT"] = str(local_run_dir_c)
    try:
        res3 = orch.run_relay_session(cfg3, unassign_fn=lambda: unassign_calls.append(True))
    finally:
        os.environ.pop("WD_OUT", None)
    assert res3["status"] == "completed"
    assert res3["final_sync_verified"] is True
    man3 = json.loads((drive_run_dir_c / "export_manifest.json").read_text(encoding="utf-8"))
    assert man3["sha256_verified_ok"] is True
    assert man3["artifact_complete_ok"] is True
    assert man3["verified_ok"] is True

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
        'case "$1" in\n'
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
    assert orch.main(["--merge-nodes", "--campaign-id", cid, "--drive-root", str(drive_root)]) == 0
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
    assert est["models_champions_on"] == 37
    assert est["models_frontier_variants"] == 7
    assert est["models_interloop_variants"] == 5
    assert est["models_conscious_variants"] == 5
    assert est["models_gauge_variants"] == 5
    assert est["models_apex_synthesis_variants"] == 6
    assert est["models_omni_variants"] == 1
    assert est["enable_interloop"] is True
    assert est["enable_consciousness"] is True
    assert est["enable_riemannian_gauge"] is True
    assert est["enable_apex_synthesis"] is True
    assert est["enable_completedp"] is True
    assert est["enable_10tf_fusion"] is False
    assert est["enable_obsessive_quant_toolkit"] is False
    assert len(orch._ALL_TFM_CHAMPION_IDS) == 37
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
        files_map={rel_il: {"size_bytes": il_gz.stat().st_size, "sha256": orch.sha256_file(il_gz)}},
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
    assert vp_us_d256["per_worker_preload_vram_gb"] == pytest.approx(0.02, abs=1e-6)
    assert vp_us_d256["preload_vram_gb"] == pytest.approx(
        0.02 * vp_us_d256["recommended_mps_workers"], abs=1e-3
    )
    assert vp_us_d256["est_packed_vram_gb"] <= 84.0
    assert vp_us_d256["within_headroom_guard"] is True

    # CN W=2, D=256 fits with preload=True: Master v9 uses 2 * 4.5 = 9.0 GB (v8: 2 * 3.8 = 7.6 GB)
    vp_cn_w2 = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="CN",
        hidden_dim=256,
        backbone_layers=4,
        requested_mps_workers=2,
        target_vram_util=0.85,
        gpu_preload_sessions=True,
    )
    assert vp_cn_w2["dataset_version"] == "v9"
    assert vp_cn_w2["phys_dim"] == 224
    assert vp_cn_w2["gpu_preload_sessions"] is True
    assert vp_cn_w2["recommended_mps_workers"] == 2
    assert vp_cn_w2["per_worker_preload_vram_gb"] == pytest.approx(4.5, abs=0.02)
    assert vp_cn_w2["preload_vram_gb"] == pytest.approx(9.0, abs=0.05)
    assert vp_cn_w2["est_packed_vram_gb"] == pytest.approx(
        2.0 * (vp_cn_w2["per_worker_vram_gb"] + 4.5), abs=0.1
    )

    vp_cn_w2_v8 = orch.compute_sm120_vram_packing_plan(
        hardware="rtx_pro_6000",
        market="CN",
        hidden_dim=256,
        backbone_layers=4,
        requested_mps_workers=2,
        target_vram_util=0.85,
        gpu_preload_sessions=True,
        dataset_version="v8",
    )
    assert vp_cn_w2_v8["dataset_version"] == "v8"
    assert vp_cn_w2_v8["phys_dim"] == 169
    assert vp_cn_w2_v8["per_worker_preload_vram_gb"] == pytest.approx(3.8, abs=0.02)
    assert vp_cn_w2_v8["preload_vram_gb"] == pytest.approx(7.6, abs=0.05)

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
    m_res = orch.mirror_locked_dataset_manifest(local_run, drive_locked, effective_market="US")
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
    m_skip = orch.mirror_locked_dataset_manifest(only_base_run, drive_locked, effective_market="US")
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
        (
            drive_root / "node_b_cn" / "runs" / "w8e_autobuild_dry" / "relay_resume_state.json"
        ).read_text(encoding="utf-8")
    )
    assert st_ab["auto_build_master_v8"] is True
    assert st_ab["master_v8_auto_build"]["markets_planned"] == ["CN"]
    assert "node_b_cn/master_v8" in st_ab["master_v8_auto_build"]["output_dir"]
    assert "node_a_us" not in st_ab["master_v8_auto_build"]["output_dir"]


def test_w9f_p2_1_v9_auto_build_routing_schema_mismatch_and_strict_gates(tmp_path: Path) -> None:
    """Regressions for Wave-9F P2-1 (master_v9 routing & schema check) + P2 strict gates_passed."""
    orch = _load_orchestrator()

    # 1) Dual-node isolation layout includes distinct master_v9 dirs with zero collision
    la = orch.resolve_node_isolation_layout(
        drive_root=tmp_path / "d",
        work_root=tmp_path / "w",
        campaign_id="w9f_iso",
        node="node_a_us",
        cache_key="k",
        market="US",
    )
    lb = orch.resolve_node_isolation_layout(
        drive_root=tmp_path / "d",
        work_root=tmp_path / "w",
        campaign_id="w9f_iso",
        node="node_b_cn",
        cache_key="k",
        market="CN",
    )
    assert la.drive_master_v9_dir == tmp_path / "d" / "node_a_us" / "master_v9"
    assert lb.drive_master_v9_dir == tmp_path / "d" / "node_b_cn" / "master_v9"
    assert orch.assert_dual_node_zero_collision(la, lb)["zero_collision_verified"] is True

    # 2) Frozen v8 in Drive's master_v8/ MUST NOT be silently reused when v9 auto-build requested!
    drive_root = tmp_path / "v9_drive"
    work_root = tmp_path / "v9_work"
    for node_name, mkt in (("node_a_us", "US"), ("node_b_cn", "CN")):
        frozen_v8_dir = drive_root / node_name / "master_v8" / mkt
        frozen_v8_dir.mkdir(parents=True, exist_ok=True)
        (frozen_v8_dir / f"master_v8_manifest_{mkt}.json").write_text(
            json.dumps(
                {
                    "schema_version": "master_multimodal_v8_sota_v1",
                    "market": mkt,
                    "max_epoch_day": 19720,
                    "max_date": "2023-12-29",
                    "gates_passed": True,
                    "dataset_sha256": f"frozen_v8_{mkt}",
                }
            ),
            encoding="utf-8",
        )
        rc = orch.main(
            [
                "--campaign-id",
                f"w9f_v9_autobuild_{mkt}",
                "--node",
                node_name,
                "--market",
                mkt,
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
                "--master-dataset-version",
                "v9",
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
        assert rc == 0
        st_path = (
            drive_root / node_name / "runs" / f"w9f_v9_autobuild_{mkt}" / "relay_resume_state.json"
        )
        st = json.loads(st_path.read_text(encoding="utf-8"))
        ab = st["master_v8_auto_build"]
        assert ab["enabled"] is True
        assert ab["dataset_version"] == "v9"
        assert ab["expected_schema_version"] == "master_multimodal_v9_sota_v1"
        assert ab["markets_planned"] == [mkt]
        assert f"{node_name}/master_v9" in ab["output_dir"]
        assert f"{node_name}/master_v8" not in ab["output_dir"]
        assert "build_master_multimodal_dataset_v9.py" in ab["cmd"][1]

    # 3) Schema mismatch refusal: pointing --master-v8-dir at frozen v8 while requesting v9
    #    auto-build MUST fail closed with ValueError (refusing reuse & refusing overwrite)!
    with pytest.raises(ValueError, match="schema_version mismatch"):
        orch.verify_master_v8_dir(
            drive_root / "node_a_us" / "master_v8",
            markets=["US"],
            expected_schema_version="master_multimodal_v9_sota_v1",
        )
    with pytest.raises(ValueError, match="schema_version mismatch"):
        orch.main(
            [
                "--campaign-id",
                "w9f_v9_mismatch",
                "--node",
                "node_a_us",
                "--market",
                "US",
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
                "--master-dataset-version",
                "v9",
                "--master-v8-dir",
                str(drive_root / "node_a_us" / "master_v8"),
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

    # 4) Existing valid v9 manifest in master_v9/ IS reused cleanly when schema_version matches!
    v9_existing = drive_root / "node_a_us" / "master_v9" / "US"
    v9_existing.mkdir(parents=True, exist_ok=True)
    (v9_existing / "master_v8_manifest_US.json").write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v9_sota_v1",
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2023-12-29",
                "gates_passed": True,
                "dataset_sha256": "valid_v9_sha",
            }
        ),
        encoding="utf-8",
    )
    rc_reuse = orch.main(
        [
            "--campaign-id",
            "w9f_v9_reuse_ok",
            "--node",
            "node_a_us",
            "--market",
            "US",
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
            "--master-dataset-version",
            "v9",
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
    assert rc_reuse == 0
    st_reuse = json.loads(
        (
            drive_root / "node_a_us" / "runs" / "w9f_v9_reuse_ok" / "relay_resume_state.json"
        ).read_text(encoding="utf-8")
    )
    assert st_reuse["master_v8_auto_build"]["reused_existing"] is True
    assert "node_a_us/master_v9" in st_reuse["master_v8_auto_build"]["output_dir"]

    # 5) P2 Polish: verify_external_multimodal_dir rejects non-True gates_passed & bool max_epoch
    ext_dir = tmp_path / "ext_strict" / "US"
    ext_dir.mkdir(parents=True)
    ext_man = ext_dir / "external_multimodal_manifest_US.json"
    for bad_g in ("false", "0", 1, False, None):
        ext_man.write_text(
            json.dumps({"market": "US", "max_epoch_day": 19720, "gates_passed": bad_g}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="prefit gates"):
            orch.verify_external_multimodal_dir(ext_dir.parent, markets=["US"])
    for bad_ep in (False, True):
        ext_man.write_text(
            json.dumps({"market": "US", "max_epoch_day": bad_ep, "gates_passed": True}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Pre-2024"):
            orch.verify_external_multimodal_dir(ext_dir.parent, markets=["US"])

    # 6) Forged universe_index_US.npz in verify_master_v8_dir MUST fail closed!
    np.savez(
        v9_existing / "universe_index_US.npz",
        session_epochs=np.asarray([19720, 19723], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.verify_master_v8_dir(drive_root / "node_a_us" / "master_v9", markets=["US"])

    # 7) All 3 notebooks route v9 auto-build to master_v9 & enforce expected_schema!
    for nb_p in (NOTEBOOK_NODE_A, NOTEBOOK_NODE_B, NOTEBOOK_MASTER):
        nb_txt = nb_p.read_text(encoding="utf-8")
        assert "master_v9" in nb_txt
        assert "master_multimodal_v9_sota_v1" in nb_txt
        assert "master_multimodal_v8_sota_v1" in nb_txt
        assert "actual_schema == expected_schema" in nb_txt
        res = orch.validate_notebook_file(nb_p)
        assert res["outputs_clean"] is True and res["ast_clean"] is True
        assert res["secrets_clean"] is True and res["paths_clean"] is True


def test_wave9g_gb10_unified_memory_guard_v9_mps_packing_and_alloc_conf_propagation() -> None:
    """Wave-9G regressions: Master v9 215d/224d MPS packing, GB10 cap, & CUDA VMM propagation."""
    import ast as _ast

    orch = _load_orchestrator()
    expected_alloc = "expandable_segments:True,garbage_collection_threshold:0.6"

    # 1) Master v9 (215d US / 224d CN) MPS packing across D=256..2048 strictly <= 84 GB on sm_120
    #    with explicit Host-RAM budgeting (LazyMemmap ~1.8 GB/w vs eager ~20 GB/w US)
    assert orch.FULL_HISTORY_PRELOAD_GB == {"US": 19.5, "CN": 4.5}
    for mkt, exp_phys, exp_eager_pre in (("US", 215, 19.5), ("CN", 224, 4.5)):
        for d_val in (256, 384, 512, 768, 1024, 1280, 1536, 2048):
            vp = orch.compute_sm120_vram_packing_plan(
                hardware="rtx_pro_6000",
                market=mkt,
                hidden_dim=d_val,
                requested_mps_workers=8,
                target_vram_util=0.85,
                gpu_preload_sessions=False,
                dataset_version="v9",
            )
            assert vp["dataset_version"] == "v9"
            assert vp["phys_dim"] == exp_phys
            assert vp["eager_preload_per_worker_gb"] == pytest.approx(exp_eager_pre, abs=0.01)
            assert vp["per_worker_preload_vram_gb"] == pytest.approx(0.02, abs=1e-6)
            assert vp["session_streaming_backend"] == "ZeroCopySessionStore"
            assert vp["est_packed_vram_gb"] <= 84.0, (mkt, d_val, vp)
            assert vp["est_headroom_gb"] >= 12.0, (mkt, d_val, vp)
            assert vp["within_headroom_guard"] is True
            assert vp["host_ram_backend"] == "LazyMemmapSessionSequence"
            assert vp["est_total_host_ram_gb"] == vp["est_total_host_ram_lazy_gb"]
            assert vp["est_total_host_ram_eager_gb"] > vp["est_total_host_ram_lazy_gb"]
            # Eager host RAM scales by W * full_preload_gb (~19.5 GB/w US, ~4.5 GB/w CN)
            vp_eager_host = orch.compute_sm120_vram_packing_plan(
                hardware="rtx_pro_6000",
                market=mkt,
                hidden_dim=d_val,
                requested_mps_workers=8,
                target_vram_util=0.85,
                gpu_preload_sessions=False,
                dataset_version="v9",
                use_lazy_memmap_host=False,
            )
            assert vp_eager_host["host_ram_backend"] == "eager_host_preload"
            assert vp_eager_host["est_total_host_ram_gb"] == vp["est_total_host_ram_eager_gb"]

    # 2) DGX GB10 (sm_121) unified-memory anti-freeze guard across D=256..2048:
    #    W=1, preload=False (ZeroCopy 0.02 GB), max_allowed_vram_gb <= 54.0, US D>=256 ckpt=True
    for mkt in ("US", "CN"):
        for d_val in (256, 384, 512, 768, 1024, 1280, 1536, 2048):
            gb = orch.compute_sm120_vram_packing_plan(
                hardware="dgx_gb10",
                market=mkt,
                hidden_dim=d_val,
                requested_mps_workers=5,
                target_vram_util=0.85,
                gpu_preload_sessions=True,
                dataset_version="v9",
            )
            assert gb["recommended_mps_workers"] == 1
            assert gb["max_safe_mps_workers"] == 1
            assert gb["gpu_preload_sessions"] is False
            assert gb["preload_disabled_by_guard"] is True
            assert gb["session_streaming_backend"] == "ZeroCopySessionStore"
            assert gb["max_allowed_vram_gb"] <= 54.0
            assert gb["est_packed_vram_gb"] <= 54.0
            assert gb["within_headroom_guard"] is True
            if mkt == "US" and d_val >= 256:
                assert gb["gradient_checkpointing"] is True
            if mkt == "CN" and d_val < 768:
                assert gb["gradient_checkpointing"] is False

    # 3) PYTORCH_CUDA_ALLOC_CONF propagation across env, launcher, all 3 notebooks, and trainer
    for hw_name in ("rtx_pro_6000", "dgx_gb10"):
        hw_cfg = orch.load_hardware_config(hw_name)
        env = orch.build_strict_fp32_env(hw_cfg, base_env={})
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == expected_alloc
        orch.verify_strict_fp32_env(env, target=str(hw_cfg["target"]))

    launcher_txt = LAUNCHER_PATH.read_text(encoding="utf-8")
    assert f'PYTORCH_CUDA_ALLOC_CONF="{expected_alloc}"' in launcher_txt
    assert "USABLE_VRAM_GB=54" in launcher_txt
    assert 'preload_gb = 19.5 if mkt == "US" else 4.5' in launcher_txt

    for nb_p in (NOTEBOOK_NODE_A, NOTEBOOK_NODE_B, NOTEBOOK_MASTER):
        nb_txt = nb_p.read_text(encoding="utf-8")
        assert expected_alloc in nb_txt
        res = orch.validate_notebook_file(nb_p)
        assert res["outputs_clean"] is True and res["ast_clean"] is True

    # 4) Stage-6 trainer top-level allocator default, --cuda-memory-fraction, auto grad_ckpt, &
    #    ZERO inner-loop empty_cache() + split-fusion gc.collect()
    s6_spec = importlib.util.spec_from_file_location("stage6_w9g_check", STAGE6_PATH)
    assert s6_spec is not None and s6_spec.loader is not None
    s6 = importlib.util.module_from_spec(s6_spec)
    sys.modules[s6_spec.name] = s6
    s6_spec.loader.exec_module(s6)

    assert s6.DEFAULT_PYTORCH_CUDA_ALLOC_CONF == expected_alloc
    assert s6.resolve_cuda_memory_fraction(0.0, hardware_target="sm_121", market="US") == 0.45
    assert s6.resolve_cuda_memory_fraction(0.0, hardware_target="sm_121", market="CN") == 0.55
    assert s6.resolve_cuda_memory_fraction(0.0, hardware_target="sm_120", market="US") is None
    assert s6.resolve_cuda_memory_fraction(0.60, hardware_target="sm_121", market="US") == 0.60
    with pytest.raises(ValueError, match="cuda-memory-fraction"):
        s6.resolve_cuda_memory_fraction(1.2, hardware_target="sm_121", market="US")
    with pytest.raises(ValueError, match="cuda-memory-fraction"):
        s6.resolve_cuda_memory_fraction(-0.1, hardware_target="sm_121", market="US")

    # Auto SelectiveCkpt on sm_121 US D>=256, explicit opt-out respected
    assert (
        s6.resolve_gradient_checkpointing(
            None, hardware_target="sm_121", market="US", hidden_dim=256, env={}
        )
        is True
    )
    assert (
        s6.resolve_gradient_checkpointing(
            False, hardware_target="sm_121", market="US", hidden_dim=256, env={}
        )
        is False
    )
    assert (
        s6.resolve_gradient_checkpointing(
            None, hardware_target="sm_121", market="CN", hidden_dim=256, env={}
        )
        is False
    )
    assert (
        s6.resolve_gradient_checkpointing(
            None, hardware_target="sm_120", market="US", hidden_dim=256, env={}
        )
        is False
    )

    ns_def = s6.parse_args([])
    assert ns_def.cuda_memory_fraction == 0.0
    assert ns_def.gradient_checkpointing is None
    ns_ov = s6.parse_args(["--cuda-memory-fraction", "0.45", "--no-gradient-checkpointing"])
    assert ns_ov.cuda_memory_fraction == pytest.approx(0.45)
    assert ns_ov.gradient_checkpointing is False

    # Verify setdefault(PYTORCH_CUDA_ALLOC_CONF) appears BEFORE `import torch` in trainer AST
    s6_src = STAGE6_PATH.read_text(encoding="utf-8")
    tree = _ast.parse(s6_src)
    setdefault_line = next(
        node.lineno
        for node in _ast.walk(tree)
        if isinstance(node, _ast.Call)
        and isinstance(node.func, _ast.Attribute)
        and node.func.attr == "setdefault"
        and any(
            isinstance(a, _ast.Constant) and a.value == "PYTORCH_CUDA_ALLOC_CONF" for a in node.args
        )
    )
    import_torch_line = next(
        node.lineno
        for node in tree.body
        if isinstance(node, _ast.Import) and any(al.name == "torch" for al in node.names)
    )
    assert setdefault_line < import_torch_line

    # Verify `gc.collect()` is present in both split-fusion helpers
    fn_map = {n.name: n for n in tree.body if isinstance(n, _ast.FunctionDef)}
    for fn_name in ("attach_external_multimodal_to_splits", "attach_master_v8_to_splits"):
        has_gc = any(
            isinstance(c, _ast.Call)
            and isinstance(c.func, _ast.Attribute)
            and c.func.attr == "collect"
            for c in _ast.walk(fn_map[fn_name])
        )
        assert has_gc, f"{fn_name} missing gc.collect() cleanup!"


def test_wave11_master_v10_dual_era_orchestration_5fam_isolation_and_8_notebooks(
    tmp_path: Path,
) -> None:
    """Wave-11: Master v10/v10_continuo fail-closed schema+era, dual-era, 5-fam, & 8 notebooks."""
    import ast as _ast

    orch = _load_orchestrator()

    # 1) Master v10 (Modern 2000-2023) & v10_continuo (Continuous 1926-2023) schema + era checks
    #    including `matriz_entrenamiento/` layout and fail-closed schema/era mismatch refusal!
    v10_mod = tmp_path / "dataset_v10_moderno_2000_2023"
    v10_mod_us = v10_mod / "US" / "matriz_entrenamiento"
    v10_mod_us.mkdir(parents=True)
    (v10_mod_us / "master_v8_manifest_US.json").write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v10_sota_v1",
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2023-12-29",
                "gates_passed": True,
                "dataset_sha256": "a1" * 32,
                "dataset_era_mode": "moderno_2000_2023",
                "continuous_century_extension": None,
            }
        ),
        encoding="utf-8",
    )
    meta_mod = orch.verify_master_v8_dir(v10_mod, markets=["US"], expected_dataset_version="v10")
    assert meta_mod["US"]["schema_version"] == "master_multimodal_v10_sota_v1"
    assert meta_mod["US"]["dataset_era_mode"] == "moderno_2000_2023"
    assert meta_mod["US"]["has_continuous_century_extension"] is False

    # Fail-closed refusals on v10 modern: wrong schema version OR missing continuous extension
    with pytest.raises(ValueError, match="era mismatch"):
        orch.verify_master_v8_dir(v10_mod, markets=["US"], expected_dataset_version="v10_continuo")
    with pytest.raises(ValueError, match="schema_version mismatch"):
        orch.verify_master_v8_dir(v10_mod, markets=["US"], expected_dataset_version="v9")
    with pytest.raises(ValueError, match="schema_version mismatch"):
        orch.verify_master_v8_dir(v10_mod, markets=["US"], expected_dataset_version="v8")

    v10_cont = tmp_path / "dataset_v10_continuo_1926_2023"
    v10_cont_us = v10_cont / "US" / "matriz_entrenamiento"
    v10_cont_us.mkdir(parents=True)
    (v10_cont_us / "master_v8_manifest_US.json").write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v10_sota_v1",
                "market": "US",
                "max_epoch_day": 19720,
                "max_date": "2023-12-29",
                "gates_passed": True,
                "dataset_sha256": "b2" * 32,
                "dataset_era_mode": "continuo_1926_2023",
                "continuous_century_extension": "continuous_century_US_1926_1999.npz",
            }
        ),
        encoding="utf-8",
    )
    meta_cont = orch.verify_master_v8_dir(
        v10_cont, markets=["US"], expected_dataset_version="v10_continuo"
    )
    assert meta_cont["US"]["schema_version"] == "master_multimodal_v10_sota_v1"
    assert meta_cont["US"]["dataset_era_mode"] == "continuo_1926_2023"
    assert meta_cont["US"]["has_continuous_century_extension"] is True
    # Fail-closed era mismatch: v10 modern MUST refuse a v10_continuo dataset!
    with pytest.raises(ValueError, match="era mismatch"):
        orch.verify_master_v8_dir(v10_cont, markets=["US"], expected_dataset_version="v10")
    # Fail-closed <2024 seal violation on v10_continuo
    bad_v10 = tmp_path / "bad_v10" / "US"
    bad_v10.mkdir(parents=True)
    (bad_v10 / "master_v8_manifest_US.json").write_text(
        json.dumps(
            {
                "schema_version": "master_multimodal_v10_sota_v1",
                "market": "US",
                "max_epoch_day": 19723,
                "gates_passed": True,
                "dataset_sha256": "cc" * 32,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Pre-2024"):
        orch.verify_master_v8_dir(bad_v10.parent, markets=["US"], expected_dataset_version="v10")

    # 2) Dual-era orchestration (`--dual-era-mode both`) across Node A US & Node B CN
    drive_root = tmp_path / "drive"
    work_root = tmp_path / "work"
    cfg_us_both = orch.RelayConfig(
        campaign_id="w11_dual_era_smoke",
        node="node_a_us",
        hardware="rtx_pro_6000",
        suite="full_tfm_ablation",
        market="US",
        families="all",
        stage="all",
        seeds="42",
        epochs=0,
        mps_workers=5,
        rl_updates=100,
        cert_boot=100,
        ccu_budget=2000,
        include_3mem=True,
        manifest_path=REPO_ROOT / "docs" / "research" / "rtx_pro_6000_champions_manifest.json.gz",
        launcher_path=LAUNCHER_PATH,
        hardware_config_path=RTX_CFG_PATH,
        drive_root=drive_root,
        work_root=work_root,
        relay_hours=22.5,
        grace_seconds=300,
        sync_interval_minutes=5.0,
        min_free_ssd_gib=1.0,
        auto_unassign=False,
        gcs_bucket="",
        rclone_remote="",
        python_bin=sys.executable,
        dry_run=True,
        require_gpu=False,
        master_dataset_version="v10",
        dual_era_mode="both",
        master_v10_modern_dir=v10_mod,
        master_v10_continuo_dir=v10_cont,
        max_pre2000_assets=4213,
        max_pre2000_sessions=0,
    )
    phases = orch.build_suite_phases(
        cfg_us_both,
        local_materialization_dir=work_root / "node_a_us" / "data",
        local_run_dir=work_root / "node_a_us" / "runs" / cfg_us_both.campaign_id,
    )
    phase_names = [p[0] for p in phases]
    assert phase_names == [
        "era_moderno_2000_2023__champions_on",
        "era_continuo_1926_2023__champions_on",
        "baselines_off",
    ]
    _, env_mod, cmd_mod = phases[0]
    _, env_cont, cmd_cont = phases[1]
    _, env_base, cmd_base = phases[2]
    assert "--master-dataset-version" in cmd_mod
    assert cmd_mod[cmd_mod.index("--master-dataset-version") + 1] == "v10"
    assert str(v10_mod) in cmd_mod
    assert "MARS_TITAN_MAX_PRE2000_ASSETS" not in env_mod

    assert cmd_cont[cmd_cont.index("--master-dataset-version") + 1] == "v10_continuo"
    assert str(v10_cont) in cmd_cont
    assert env_cont["MARS_TITAN_MAX_PRE2000_ASSETS"] == "4213"

    assert "--innovations-off" in cmd_base
    assert "--master-v8-dir" not in cmd_base
    assert "--master-dataset-version" not in cmd_base
    assert "MARS_TITAN_MAX_PRE2000_ASSETS" not in env_base

    # Budget estimation for v10 modern vs dual-era both across Node A (US 253d) & Node B (CN 262d)
    for node_id, mkt_id, exp_phys in (("node_a_us", "US", 253), ("node_b_cn", "CN", 262)):
        est_mod = orch.estimate_node_campaign_budget(
            node=node_id,
            market=mkt_id,
            hardware="rtx_pro_6000",
            dataset_version="v10",
            dual_era_mode="moderno_2000_2023",
        )
        est_both = orch.estimate_node_campaign_budget(
            node=node_id,
            market=mkt_id,
            hardware="rtx_pro_6000",
            dataset_version="v10",
            dual_era_mode="both",
            max_pre2000_assets=4213,
            max_pre2000_sessions=0,
        )
        assert est_mod["vram_packing_plan"]["phys_dim"] == exp_phys
        assert est_both["vram_packing_plan"]["phys_dim"] == exp_phys
        assert est_both["dual_era_mode"] == "both"
        assert est_both["eras_planned"] == ["moderno_2000_2023", "continuo_1926_2023"]
        assert est_both["est_packed_vram_gb"] <= 84.0
        assert est_both["est_wall_hours"] > est_mod["est_wall_hours"]

    # FM-8 isolated v10 builder CLI
    v10_cmd_us = orch.build_master_v10_command_for_node(
        python_bin=sys.executable,
        node="node_a_us",
        markets=["US"],
        v10_dir=tmp_path / "v10_core",
        century_dir=tmp_path / "century",
        lake_dir=tmp_path / "lake",
        out_modern_dir=v10_mod,
        out_continuous_dir=v10_cont,
    )
    assert "build_two_complete_datasets_v10.py" in " ".join(v10_cmd_us)
    with pytest.raises(ValueError, match="FM-8"):
        orch.build_master_v10_command_for_node(
            python_bin=sys.executable,
            node="node_a_us",
            markets=["CN"],
            v10_dir=tmp_path / "v10_core",
            century_dir=tmp_path / "century",
            lake_dir=tmp_path / "lake",
            out_modern_dir=v10_mod,
            out_continuous_dir=v10_cont,
        )

    # 3) Zero-collision isolation across ALL 7 parallel nodes (2 market + 5 family nodes!)
    all_parallel_nodes = (
        "node_a_us",
        "node_b_cn",
        "node_f1_titans",
        "node_f2_holographic",
        "node_f3_mmarrs",
        "node_f4_cognitive",
        "node_f5_apex_3mem",
    )
    layouts = {
        nid: orch.resolve_node_isolation_layout(
            drive_root=drive_root,
            work_root=work_root,
            campaign_id="w11_7node",
            node=nid,
            cache_key="sm120_fp32_v10",
            market=("US" if nid == "node_a_us" else ("CN" if nid == "node_b_cn" else "ALL")),
        )
        for nid in all_parallel_nodes
    }
    for idx_a, na in enumerate(all_parallel_nodes):
        wa = set(layouts[na].writable_paths())
        for nb in all_parallel_nodes[idx_a + 1 :]:
            wb = set(layouts[nb].writable_paths())
            assert wa.isdisjoint(wb), f"Write collision between {na} and {nb}: {wa & wb}"

    # 4) Validate ALL 8 Colab notebooks (3 market/master + 5 per-family) & exact 29/29 partition!
    nb_dir = REPO_ROOT / "notebooks"
    nb_specs = (
        (NOTEBOOK_MASTER, "single", None, True),
        (NOTEBOOK_NODE_A, "node_a_us", "US", True),
        (NOTEBOOK_NODE_B, "node_b_cn", "CN", True),
        (nb_dir / "colab_rtx_pro_6000_f1_titans.ipynb", "node_f1_titans", None, False),
        (nb_dir / "colab_rtx_pro_6000_f2_holographic.ipynb", "node_f2_holographic", None, False),
        (nb_dir / "colab_rtx_pro_6000_f3_mmarrs.ipynb", "node_f3_mmarrs", None, False),
        (nb_dir / "colab_rtx_pro_6000_f4_cognitive.ipynb", "node_f4_cognitive", None, False),
        (nb_dir / "colab_rtx_pro_6000_f5_apex_3mem.ipynb", "node_f5_apex_3mem", None, False),
    )
    fam_models_seen: list[str] = []
    for nb_p, exp_node, exp_mkt, req_29 in nb_specs:
        assert nb_p.is_file(), f"Missing notebook: {nb_p}"
        res = orch.validate_notebook_file(
            nb_p,
            expected_node=exp_node,
            expected_market=exp_mkt,
            require_all_29_matrix_tokens=req_29,
        )
        assert res["outputs_clean"] is True
        assert res["ast_clean"] is True
        assert res["secrets_clean"] is True
        assert res["paths_clean"] is True
        nb_txt = nb_p.read_text(encoding="utf-8")
        assert "/home/" not in nb_txt
        nb_json = json.loads(nb_txt)
        nb_src = "\n".join("".join(c.get("source", [])) for c in nb_json["cells"])
        for tok in (
            "DATASET_VERSION",
            "v10_continuo",
            "DUAL_ERA_MODE",
            "4213",
            "2048",
            "ENABLE_COMPLETEDP = True",
            "--enable-completedp",
            "ENABLE_APEX_SYNTHESIS = True",
            "--enable-apex-synthesis",
            "ENABLE_10TF_FUSION = False",
            "--enable-10tf-fusion",
            "ENABLE_OBSESSIVE_QUANT_TOOLKIT = False",
            "--enable-obsessive-quant-toolkit",
            "CRYPTO",
            'STOP_MODE = "adaptive_learning"',
            "GROSS_FLOOR = 0.65",
        ):
            assert tok in nb_src, f"Missing {tok!r} in {nb_p.name}"

        if exp_node.startswith("node_f"):
            cell1_src = "".join(nb_json["cells"][1]["source"])
            tree = _ast.parse(cell1_src)
            assigns: dict[str, Any] = {}
            for st in tree.body:
                if isinstance(st, _ast.Assign) and len(st.targets) == 1:
                    tgt = st.targets[0]
                    if isinstance(tgt, _ast.Name) and isinstance(st.value, _ast.Constant):
                        assigns[tgt.id] = st.value.value
            assert assigns["NODE"] == exp_node
            assert assigns["ENABLE_COMPLETEDP"] is True
            assert assigns["ENABLE_APEX_SYNTHESIS"] is True
            assert assigns["ENABLE_10TF_FUSION"] is False
            assert assigns["ENABLE_OBSESSIVE_QUANT_TOOLKIT"] is False
            fams = [x.strip() for x in str(assigns["FAMILIES"]).split(",") if x.strip()]
            fam_models_seen.extend(fams)
            if exp_node == "node_f5_apex_3mem":
                assert assigns["INCLUDE_3MEM"] is True
                assert "MARS_TITAN_OMNI_5FAM_APEX" in fams
                fam_models_seen.extend(["3MEM_M5_baseline", "3MEM_M7_crown", "3MEM_M8_super_crown"])
            else:
                assert assigns["INCLUDE_3MEM"] is False

    # Exact 37/37 zero-overlap partition matching train_and_certify EXTENDED_CHAMPION_ORDER!
    s6_spec = importlib.util.spec_from_file_location("stage6_w11_37_check", STAGE6_PATH)
    assert s6_spec is not None and s6_spec.loader is not None
    s6_mod = importlib.util.module_from_spec(s6_spec)
    sys.modules[s6_spec.name] = s6_mod
    s6_spec.loader.exec_module(s6_mod)
    assert len(fam_models_seen) == 37
    assert len(set(fam_models_seen)) == 37
    assert set(fam_models_seen) == set(s6_mod.EXTENDED_CHAMPION_ORDER)
    assert set(orch._ALL_TFM_CHAMPION_IDS) == set(s6_mod.EXTENDED_CHAMPION_ORDER)

    # Verify CRYPTO market budget & FM-8 binding (node_a_us still rejects CRYPTO!)
    est_crypto = orch.estimate_node_campaign_budget(
        node="node_f5_apex_3mem",
        market="CRYPTO",
        hardware="rtx_pro_6000",
        dataset_version="v10",
    )
    assert est_crypto["effective_market"] == "CRYPTO"
    assert est_crypto["est_packed_vram_gb"] <= 84.0
    with pytest.raises(ValueError, match="FM-8"):
        orch.resolve_effective_market("node_a_us", "CRYPTO")

    # Verify --enable-completedp/apex/10tf/obsessive flags in champions vs baselines
    assert "--enable-completedp" in cmd_mod and "--enable-apex-synthesis" in cmd_mod
    assert "--no-enable-10tf-fusion" in cmd_mod
    assert "--no-enable-obsessive-quant-toolkit" in cmd_mod
    assert "--no-enable-completedp" in cmd_base and "--no-enable-apex-synthesis" in cmd_base
    assert "--no-enable-10tf-fusion" in cmd_base
    assert "--no-enable-obsessive-quant-toolkit" in cmd_base

    # Runbook documents Master v10.1 dual-era, unbiased D=256..2048+, & 8 notebooks (0 /home/)
    rb_txt = RUNBOOK_PATH.read_text(encoding="utf-8")
    assert "/home/" not in rb_txt
    for tok in (
        "master_multimodal_v10_sota_v1",
        "dataset_v10_moderno_2000_2023",
        "dataset_v10_continuo_1926_2023",
        "MARS_TITAN_MAX_PRE2000_ASSETS=4213",
        "UnbiasedFullDatasetScalingCalibrator",
        "colab_rtx_pro_6000_f1_titans.ipynb",
        "colab_rtx_pro_6000_f5_apex_3mem.ipynb",
    ):
        assert tok in rb_txt, f"Missing {tok!r} in runbook"

"""CPU-only verification suite for Dual-Stage Blackwell Scale-Up (5050 -> RTX PRO 6000 / B200)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from mars_titan.ops.blackwell_dual_stage_scale import (
    CANONICAL_FAMILIES,
    CANONICAL_HORIZONS,
    CANONICAL_MARKETS,
    CANONICAL_MODALITIES,
    MODE_B_FORBIDDEN_EXCLUDES,
    PROFILER_OVERHEAD_BYTES,
    SECRETS_FORBIDDEN_EXCLUDES,
    DualStageSyncFilter,
    UnsupportedTrainerFlagError,
    V15FullStackCapabilities,
    assert_zero_dropped_capabilities,
    auto_select_dual_stage_fp32_plan,
    build_deterministic_fp32_ddp_env,
    build_gcs_sync_command,
    build_rclone_sync_command,
    build_resume_manifest,
    build_zero_loss_trainer_flags,
    can_safely_unassign_runtime,
    compute_2x_equivalent_grad_accum,
    inspect_job_resume_state,
    inspect_trainer_supported_flags,
    plan_dual_stage_fp32_vram,
    resolve_dual_stage_tier,
    run_zero_ftz_preflight_gate,
    simulate_fp32_grad_accum_vs_ddp_parity,
    validate_dual_stage_blackwell_hardware,
    validate_trainer_flags_supported,
    verify_ddp_effective_batch_parity,
    verify_resume_manifest,
    write_sync_ok_marker,
)
from mars_titan.ops.blackwell_fp32_profile import UnsupportedHardwareError
from mars_titan.v15.contracts.types import SealViolationError

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOUD_LAUNCHER = REPO_ROOT / "scripts" / "launch_v15_cloud_and_colab_autosize.sh"
RANK_WORKER = REPO_ROOT / "scripts" / "launch_v15_rank_worker.py"
DUAL_STAGE_MOD = REPO_ROOT / "src" / "mars_titan" / "ops" / "blackwell_dual_stage_scale.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "mars_titan_v15_colab_and_gcp_master.ipynb"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def test_zero_bare_asserts_in_dual_stage_module_and_worker() -> None:
    """Production scale module and rank worker contain zero bare `assert` statements."""
    for py_path in (DUAL_STAGE_MOD, RANK_WORKER):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare == [], f"Forbidden bare assert in {py_path.name} at lines {bare}"


def test_hardware_allowlist_accepts_all_verified_blackwell_tiers(tmp_path: Path) -> None:
    """Verify exact admission & non-colliding caches across RTX 5050, Colab/GCP G4 1x/2x, B200."""
    v5050 = validate_dual_stage_blackwell_hardware(
        device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        compute_capability=(12, 0),
        vram_gb=8.0,
        sm_count=20,
        num_gpus=1,
        is_wddm2=True,
        cache_root=tmp_path,
    )
    assert v5050.tier.tier_id == "rtx_5050_8gb_wddm2"
    assert v5050.hardware_target == "sm_120_rtx5050"
    assert v5050.tier.usable_vram_gib_per_gpu == Fraction(27, 5)

    v_colab = validate_dual_stage_blackwell_hardware(
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
        sm_count=188,
        num_gpus=1,
        is_colab=True,
        cache_root=tmp_path,
    )
    assert v_colab.tier.tier_id == "colab_g4_1x_rtx_pro_6000_96gb"
    assert v_colab.hardware_target == "sm_120"

    v_g4_48 = validate_dual_stage_blackwell_hardware(
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
        sm_count=188,
        num_gpus=1,
        is_colab=False,
        cache_root=tmp_path,
    )
    assert v_g4_48.tier.tier_id == "gcp_g4_1x_rtx_pro_6000_96gb"

    v_g4_96 = validate_dual_stage_blackwell_hardware(
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
        sm_count=188,
        num_gpus=2,
        is_colab=False,
        cache_root=tmp_path,
    )
    assert v_g4_96.tier.tier_id == "gcp_g4_2x_rtx_pro_6000_192gb"
    assert v_g4_96.tier.aggregate_phys_vram_gib == Fraction(192, 1)

    v_b200 = validate_dual_stage_blackwell_hardware(
        device_name="NVIDIA B200",
        compute_capability=(10, 0),
        vram_gb=180.0,
        sm_count=148,
        num_gpus=1,
        cache_root=tmp_path,
    )
    assert v_b200.tier.tier_id == "gcp_a4_1x_b200_180gb"
    assert v_b200.hardware_target == "sm_100"

    # Distinct Blackwell SKUs MUST NEVER share Inductor/Triton caches.
    assert v5050.cache_key != v_g4_48.cache_key
    assert v_g4_48.cache_key != v_b200.cache_key
    assert v5050.cache_key != v_b200.cache_key


@pytest.mark.parametrize(
    "name,cc,vram,sms",
    [
        ("NVIDIA H100 80GB HBM3", (9, 0), 80.0, 132),
        ("NVIDIA H200 SXM", (9, 0), 141.0, 132),
        ("NVIDIA L4", (8, 9), 24.0, 58),
        ("NVIDIA L40S", (8, 9), 48.0, 142),
        ("Tesla T4", (7, 5), 16.0, 40),
        ("NVIDIA A100-SXM4-80GB", (8, 0), 80.0, 108),
        ("NVIDIA A10G", (8, 6), 24.0, 80),
        ("Tesla V100-SXM2-16GB", (7, 0), 16.0, 80),
        ("NVIDIA GeForce RTX 4090", (8, 9), 24.0, 128),
        ("NVIDIA GeForce RTX 3090", (8, 6), 24.0, 82),
        ("NVIDIA GeForce RTX 5060", (12, 0), 8.0, 30),
        ("NVIDIA GeForce RTX 5070", (12, 0), 12.0, 48),
        ("NVIDIA GeForce RTX 5080", (12, 0), 16.0, 84),
        ("NVIDIA GeForce RTX 5090", (12, 0), 32.0, 170),
        ("cpu", (0, 0), 0.0, 0),
    ],
)
def test_hardware_allowlist_hard_aborts_non_blackwell_and_cpu(
    name: str, cc: tuple[int, int], vram: float, sms: int
) -> None:
    """Hopper/Ada/Ampere/Turing/Volta/unverified-sm120/CPU MUST hard-abort fail closed."""
    with pytest.raises(UnsupportedHardwareError):
        validate_dual_stage_blackwell_hardware(
            device_name=name,
            compute_capability=cc,
            vram_gb=vram,
            sm_count=sms,
        )


def test_hardware_allowlist_rejects_invalid_gpu_counts_and_bad_tier_aliases() -> None:
    """Rejects 2x RTX 5050, 2x Colab G4, archived GB10 when disabled, and non-Blackwell aliases."""
    with pytest.raises(UnsupportedHardwareError):
        validate_dual_stage_blackwell_hardware(
            device_name="NVIDIA GeForce RTX 5050 Laptop GPU",
            compute_capability=(12, 0),
            vram_gb=8.0,
            sm_count=20,
            num_gpus=2,
        )
    with pytest.raises(UnsupportedHardwareError):
        validate_dual_stage_blackwell_hardware(
            device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
            compute_capability=(12, 0),
            vram_gb=96.0,
            sm_count=188,
            num_gpus=2,
            is_colab=True,
        )
    with pytest.raises(UnsupportedHardwareError):
        validate_dual_stage_blackwell_hardware(
            device_name="NVIDIA GB10",
            compute_capability=(12, 1),
            vram_gb=128.0,
            sm_count=48,
            allow_archived_gb10=False,
        )
    for bad_alias in ("l4", "t4", "h100", "h200", "a100", "v100", "rtx_4090", "rtx_5090", "cpu"):
        with pytest.raises(UnsupportedHardwareError):
            resolve_dual_stage_tier(bad_alias)


@pytest.mark.parametrize("bad_hw", ["l4", "t4", "v100", "a10g", "l40s", "rtx_4090", "h200"])
def test_cloud_launcher_explicitly_blocks_l4_t4_v100_ada_ampere_as_prohibido(bad_hw: str) -> None:
    """Cloud/Colab launcher rejects L4/T4/V100/Ada/Ampere with explicit PROHIBIDO exit 2."""
    proc = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--hardware",
            bad_hw,
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 2
    assert "PROHIBIDO" in proc.stderr


def test_zero_ftz_preflight_gate_dry_run_and_missing_file_guard(tmp_path: Path) -> None:
    """Zero-FTZ PTX pre-flight gate verifies real gate file presence & fails closed if missing."""
    res = run_zero_ftz_preflight_gate(repo_root=REPO_ROOT, dry_run=True)
    assert res.passed is True
    assert res.dry_run is True
    assert res.gate_test_path.endswith("test_strict_fp32_ptx_gate.py")

    with pytest.raises(FileNotFoundError, match="ZERO_FTZ_PREFLIGHT_MISSING"):
        run_zero_ftz_preflight_gate(repo_root=tmp_path, dry_run=True)


def test_exact_byte_for_byte_fp32_vram_budget_identity_and_all_tiers() -> None:
    """Byte-exact Fraction FP32 accounting across RTX 5050, Colab/GCP G4 1x/2x, B200, and GB10."""
    for fam in CANONICAL_FAMILIES:
        # Stage-1 RTX 5050 WDDM2 (5.40 GiB): D=128..512 GO, 500M/1B/4B NO-GO fail-closed.
        p_d512 = plan_dual_stage_fp32_vram(
            "rtx_5050",
            fam,
            scale_preset="stage1_d512",
            optimizer_mode="sf_muon_wsd_bema_28b",
            profiler_mode="lightweight",
        )
        assert p_d512.feasible is True, f"{fam} D=512 should fit RTX 5050 WDDM2"
        exact_sum = (
            p_d512.weights_bytes_per_gpu
            + p_d512.grads_bytes_per_gpu
            + p_d512.optimizer_state_vram_bytes_per_gpu
            + p_d512.frozen_shadowed_bytes_per_gpu
            + p_d512.bema_ring_bytes_per_gpu
            + p_d512.activations_bytes_per_gpu
            + p_d512.workspace_and_ctx_bytes_per_gpu
            + p_d512.profiler_overhead_bytes_per_gpu
        )
        assert exact_sum == p_d512.per_gpu_total_vram_bytes
        assert p_d512.profiler_overhead_bytes_per_gpu == PROFILER_OVERHEAD_BYTES["lightweight"]

        for huge in ("500m", "1b", "4b"):
            p_5050_huge = auto_select_dual_stage_fp32_plan("rtx_5050", fam, huge)
            assert p_5050_huge.feasible is False
            assert p_5050_huge.bottleneck_resource == "vram"

        # Colab/GCP G4 1x RTX PRO 6000 (84 GiB): 500M & 1B fit on-GPU 28 B/p; 4B via BEMA offload.
        for tier_1x in ("colab_g4", "g4-standard-48"):
            p_500m = auto_select_dual_stage_fp32_plan(tier_1x, fam, "500m")
            p_1b = auto_select_dual_stage_fp32_plan(tier_1x, fam, "1b")
            p_4b = auto_select_dual_stage_fp32_plan(tier_1x, fam, "4b")
            assert p_500m.feasible is True and p_500m.optimizer_mode == "sf_muon_wsd_bema_28b"
            assert p_1b.feasible is True and p_1b.optimizer_mode == "sf_muon_wsd_bema_28b"
            assert p_4b.feasible is True and p_4b.per_gpu_total_vram_gib <= 84.0
            assert p_4b.bema_cpu_offload is True or p_4b.host_offload_gib > 0.0

        # GCP G4 2x RTX PRO 6000 (192 GiB, 84 GiB/GPU cap): replicated DDP 4B MUST fail >84 GiB,
        # while auto-planner fits 4B cleanly via FSDP <= 84 GiB/GPU!
        p_2x_ddp_4b = plan_dual_stage_fp32_vram(
            "g4-standard-96",
            fam,
            scale_preset="4b",
            sharding_mode="ddp",
            optimizer_mode="sf_muon_wsd_bema_28b",
        )
        assert p_2x_ddp_4b.feasible is False
        assert p_2x_ddp_4b.per_gpu_usable_vram_gib == pytest.approx(84.0)

        p_2x_auto_4b = auto_select_dual_stage_fp32_plan("g4-standard-96", fam, "4b")
        assert p_2x_auto_4b.feasible is True
        assert p_2x_auto_4b.sharding_mode in ("fsdp", "zero2")
        assert p_2x_auto_4b.per_gpu_total_vram_gib <= 84.0

        # GCP A4 1x B200 (160 GiB usable): 4B fits fully on-GPU 28 B/p with ZERO host offload!
        p_b200_4b = auto_select_dual_stage_fp32_plan("b200_a4", fam, "4b")
        assert p_b200_4b.feasible is True
        assert p_b200_4b.optimizer_mode == "sf_muon_wsd_bema_28b"
        assert p_b200_4b.host_offload_gib == 0.0

    # Unified GB10 MUST forbid BEMA CPU offload fail closed.
    p_gb10_bad = plan_dual_stage_fp32_vram(
        "dgx_gb10",
        "F1",
        scale_preset="500m",
        optimizer_mode="sf_muon_bema_cpu_offload",
        bema_cpu_offload=True,
    )
    assert p_gb10_bad.feasible is False
    assert p_gb10_bad.bottleneck_resource == "unified_memory"


def test_1x_vs_2x_rtx_pro_6000_ddp_effective_batch_and_gradient_parity() -> None:
    """Proves 1x (grad_accum=2k) == 2x DDP (grad_accum=k) exact batch & FP32 gradient parity."""
    mb2, ga2 = compute_2x_equivalent_grad_accum(micro_batch_1x=2, grad_accum_1x=4)
    assert (mb2, ga2) == (2, 2)

    ver_ok = verify_ddp_effective_batch_parity(
        world_size_a=1,
        micro_batch_a=2,
        grad_accum_a=4,
        world_size_b=2,
        micro_batch_b=mb2,
        grad_accum_b=ga2,
    )
    assert ver_ok.parity_exact is True
    assert ver_ok.effective_batch_a == 8 and ver_ok.effective_batch_b == 8

    ver_bad = verify_ddp_effective_batch_parity(
        world_size_a=1,
        micro_batch_a=2,
        grad_accum_a=4,
        world_size_b=2,
        micro_batch_b=2,
        grad_accum_b=4,
    )
    assert ver_bad.parity_exact is False
    assert "EFFECTIVE_BATCH_MISMATCH" in ver_bad.reason

    with pytest.raises(ValueError, match="EFFECTIVE_BATCH_INDIVISIBLE"):
        compute_2x_equivalent_grad_accum(micro_batch_1x=2, grad_accum_1x=3)

    ddp_env = build_deterministic_fp32_ddp_env(world_size=2, profiler_mode="extreme")
    assert ddp_env["NVIDIA_TF32_OVERRIDE"] == "0"
    assert ddp_env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert ddp_env["NCCL_ALGO"] == "Ring"
    assert ddp_env["TORCH_NCCL_BLOCKING_WAIT"] == "1"
    assert ddp_env["MARS_TITAN_PROFILER_MODE"] == "extreme"

    sim = simulate_fp32_grad_accum_vs_ddp_parity(micro_batch=4, grad_accum_1x=4)
    assert sim["parity_ok"] is True
    assert sim["all_fp32"] is True
    assert sim["all_finite"] is True
    assert float(sim["max_abs_grad_diff"]) <= 1e-6


def test_zero_dropped_capabilities_and_live_trainer_parse_args_parity(tmp_path: Path) -> None:
    """Zero dropped families/datasets/markets/horizons/modalities/SSL/SFT/RL on scale-up."""
    s1 = V15FullStackCapabilities(profiler_mode="extreme")
    s2 = V15FullStackCapabilities(profiler_mode="lightweight")
    assert len(s1.families) == 5 and s1.families == CANONICAL_FAMILIES
    assert len(s1.horizons) == 12 and s1.horizons == CANONICAL_HORIZONS
    assert len(s1.modalities) == 5 and s1.modalities == CANONICAL_MODALITIES
    assert s1.markets == CANONICAL_MARKETS
    assert_zero_dropped_capabilities(s1, s2)

    # Dropping SSL, SFT+RL, CRYPTO, or 10TF horizon fusion MUST fail closed.
    for bad_s2 in (
        V15FullStackCapabilities(enable_ssl_jepa=False),
        V15FullStackCapabilities(enable_posttrain_sft_rl=False),
        V15FullStackCapabilities(markets=("US", "CN")),
        V15FullStackCapabilities(enable_10tf_fusion=False),
        V15FullStackCapabilities(optimizer_mode="legacy"),
    ):
        with pytest.raises(ValueError, match="CAPABILITY_REGRESSION_ON_SCALE_UP"):
            assert_zero_dropped_capabilities(s1, bad_s2)

    # Live CLI dry-run via cloud launcher on 2x RTX PRO 6000 in shard_workers mode across
    # ALL_WITH_CRYPTO + dual + F1..F5 + OMNI_5FAM, verified directly against trainer parse_args.
    out_dir = tmp_path / "g4_96_shard_full"
    proc = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--dataset",
            "dual",
            "--hardware",
            "g4-standard-96",
            "--distributed-mode",
            "shard_workers",
            "--stage",
            "train_certify",
            "--market",
            "ALL_WITH_CRYPTO",
            "--families",
            "F1,F2,F3,F4,F5,OMNI_5FAM",
            "--seeds",
            "42",
            "--data-root",
            str(tmp_path / "mode_a_data"),
            "--out-dir",
            str(out_dir),
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"g4-96 shard_workers failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[V15 Zero-FTZ Gate OK]" in proc.stdout

    r0 = json.loads((out_dir / "rank0" / "rank_plan.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "rank1" / "rank_plan.json").read_text(encoding="utf-8"))
    assert r0["distributed_mode"] == "shard_workers" and r1["distributed_mode"] == "shard_workers"
    assert len(r0["assigned_jobs"]) + len(r1["assigned_jobs"]) == 18  # 3 markets x 6 families

    # Verify EVERY emitted trainer command parses cleanly via train_and_certify_5families_fp32.py
    trainer_path = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    spec = importlib.util.spec_from_file_location("_trainer_dual_stage_cli", trainer_path)
    assert spec is not None and spec.loader is not None
    trainer_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer_mod
    spec.loader.exec_module(trainer_mod)

    seen_markets: set[str] = set()
    seen_omni = False
    for plan in (r0, r1):
        for job, cmd in zip(plan["assigned_jobs"], plan["commands"], strict=True):
            seen_markets.add(job["market"])
            ns = trainer_mod.parse_args(cmd[2:])
            assert ns.precision == "fp32_strict"
            assert ns.v15_dataset_world == "dual"
            assert ns.v15_native_mode is True
            assert ns.v15_denoise_v2 is True
            assert ns.v15_wave3_arch is True
            assert ns.v15_frontier_all is True
            assert ns.v15_jepa_world_warmstart is True
            assert ns.v15_posttrain_sft_rl is True
            assert ns.v15_posttrain_mode == "sft_rl"
            assert ns.enable_10tf_fusion is True
            assert ns.enable_obsessive_quant_toolkit is True
            assert ns.optimizer_mode == "muon_fp32_cwd"
            assert ns.loss_balancer_mode == "famo"
            expected_etblom = job["family"] in ("F3", "F5", "OMNI_5FAM")
            assert ns.v15_expert_tied_loop is expected_etblom
            if job["family"] == "OMNI_5FAM":
                seen_omni = True
                assert ns.champions == "MARS_TITAN_OMNI_5FAM_APEX"

    assert seen_markets == {"US", "CN", "CRYPTO"}
    assert seen_omni is True
    # Also verify direct build_zero_loss_trainer_flags output (including OMNI_5FAM ET-BLoM!)
    assert "--v15-expert-tied-loop" in build_zero_loss_trainer_flags("F5", s1)
    assert "--v15-expert-tied-loop" in build_zero_loss_trainer_flags("OMNI_5FAM", s1)
    assert "--v15-expert-tied-loop" not in build_zero_loss_trainer_flags("F1", s1)


def test_disconnect_immune_resume_manifest_sync_filters_and_tamper_detection(
    tmp_path: Path,
) -> None:
    """Atomic resume manifest, SHA-256 tamper kill, Mode-B/secret exclusion, and --resume."""
    run_dir = tmp_path / "run_g4_pro6000"
    ckpt = run_dir / "rank0" / "US_F1_super_champ_s42" / "artifacts" / "last_checkpoint.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"deterministic_fp32_checkpoint_payload_v15")

    manifest_p = build_resume_manifest(
        run_dir,
        tier_id="gcp_g4_1x_rtx_pro_6000_96gb",
        git_sha="f4508c0f",
        completed_jobs=["US_F1_super_champ_s42"],
        pending_jobs=["US_F2_super_champ_s42"],
    )
    assert manifest_p.is_file()
    assert Path(f"{manifest_p}.sha256").is_file()
    assert Path(f"{ckpt}.sha256").is_file()

    ver = verify_resume_manifest(run_dir)
    assert ver.valid is True
    assert ver.verified_files == 1
    assert ver.completed_jobs == ("US_F1_super_champ_s42",)

    # Unassign MUST fail closed before _SYNC_OK.json is written.
    ok_before, reason_before = can_safely_unassign_runtime(run_dir)
    assert ok_before is False and reason_before == "MISSING_SYNC_OK_MARKER"

    write_sync_ok_marker(
        run_dir,
        remote_dest="gs://mars-titan-mode-a/runs/run_g4_pro6000",
        sync_backend="gcloud_storage",
    )
    ok_after, reason_after = can_safely_unassign_runtime(run_dir)
    assert ok_after is True and reason_after == "ok"

    # 1-byte tamper in checkpoint MUST invalidate both resume manifest and safe unassign!
    raw = bytearray(ckpt.read_bytes())
    raw[-1] ^= 0xFF
    ckpt.write_bytes(bytes(raw))
    ver_bad = verify_resume_manifest(run_dir)
    assert ver_bad.valid is False
    assert any("last_checkpoint.pt" in c for c in ver_bad.corrupted_files)
    ok_tamper, _ = can_safely_unassign_runtime(run_dir)
    assert ok_tamper is False

    # Mode B OR secret file inside run_dir MUST fail closed with SealViolationError!
    for forbidden_rel in (
        "leak/holdout_2024_slice.npz",
        "leak/modeB_eval.json",
        ".env",
        "keys/id_rsa.pem",
        "cfg/rclone.conf",
        "auth/service_account_credentials.json",
    ):
        bad_dir = tmp_path / f"bad_{hashlib.sha256(forbidden_rel.encode()).hexdigest()[:8]}"
        bad_file = bad_dir / forbidden_rel
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("forbidden", encoding="utf-8")
        with pytest.raises(SealViolationError):
            build_resume_manifest(bad_dir, tier_id="colab_g4", git_sha="f4508c0f")

    # Sync commands exclude ALL Mode-B and secret patterns on both rclone & GCS.
    flt = DualStageSyncFilter()
    rx = re.compile(flt.build_gcs_exclude_regex())
    for must_block in (
        "ckpt.tmp",
        "eval_holdout_2024.npz",
        "modeB_predictions.npz",
        "mode_b/out.json",
        ".env",
        "sub/.env.local",
        "tls/server.key",
        "tls/cert.pem",
        "rclone.conf",
        "gcp_credentials.json",
        "oauth_token.json",
    ):
        allowed, _ = flt.check_relpath(must_block)
        assert allowed is False, f"Sync filter failed to block {must_block!r}"
        assert rx.search(must_block) is not None, f"GCS regex failed to block {must_block!r}"

    rcmd = build_rclone_sync_command(run_dir, "gdrive2:mars-titan-v15/runs/test")
    for pat in (*MODE_B_FORBIDDEN_EXCLUDES, *SECRETS_FORBIDDEN_EXCLUDES):
        assert pat in rcmd
    gcmd_gcloud = build_gcs_sync_command(run_dir, "gs://mars-titan-v15/runs/test", cli="gcloud")
    gcmd_gsutil = build_gcs_sync_command(run_dir, "gs://mars-titan-v15/runs/test", cli="gsutil")
    assert gcmd_gcloud[:3] == ["gcloud", "storage", "rsync"]
    assert gcmd_gsutil[:3] == ["gsutil", "-m", "rsync"]

    # Rank worker --resume skips already-certified completed jobs & catches corrupted checkpoints.
    rw_out = tmp_path / "rw_resume_test"
    done_cert = rw_out / "rank0" / "US_F1_super_champ_s42" / "cert" / "cert_summary.json"
    done_cert.parent.mkdir(parents=True, exist_ok=True)
    done_cert.write_text(json.dumps({"status": "ok", "passed": True}) + "\n", encoding="utf-8")
    done_cert_sha = hashlib.sha256(done_cert.read_bytes()).hexdigest()
    Path(f"{done_cert}.sha256").write_text(f"{done_cert_sha}  {done_cert.name}\n", encoding="utf-8")
    p_res = subprocess.run(
        [
            sys.executable,
            str(RANK_WORKER),
            "--dataset",
            "ds2",
            "--markets",
            "US",
            "--families",
            "F1,F2",
            "--seeds",
            "42",
            "--data-root",
            str(tmp_path / "mode_a_data"),
            "--out-dir",
            str(rw_out),
            "--resume",
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_res.returncode == 0, f"rank_worker --resume failed:\n{p_res.stdout}\n{p_res.stderr}"
    rplan = json.loads((rw_out / "rank0" / "rank_plan.json").read_text(encoding="utf-8"))
    assert rplan["completed_jobs"] == ["US_F1_super_champ_s42"]
    assert rplan["pending_jobs"] == ["US_F2_super_champ_s42"]
    assert len(rplan["commands"]) == 1
    assert (rw_out / "rank0" / "resume_manifest.json").is_file()
    assert (rw_out / "rank0" / "resume_manifest.json.sha256").is_file()


def test_rclone_ignore_case_and_expanded_mode_b_secret_filters(tmp_path: Path) -> None:
    """#326 CRITICAL-1 & HIGH-4: case-insensitive rclone + expanded Mode-B & secret filters."""
    flt = DualStageSyncFilter()
    rx = re.compile(flt.build_gcs_exclude_regex())

    hostile_paths = (
        # Uppercase case-sensitivity & directory-exclude bypass vectors (#326 CRITICAL-1)
        "MODE_B/us_eval.npz",
        "nested/MODE_B/deep_eval.npz",
        "nested/2025/us_panel.npz",
        "nested/Holdout/cn_panel.npz",
        "nested/SECRETS/config.json",
        "config/.ENV",
        "keys/SERVER.PEM",
        "auth/API_SECRET.json",
        "cfg/RCLONE.CONF",
        "auth/OAUTH_TOKEN.json",
        # Expanded Mode-B post-2024 & secret vectors (#326 HIGH-4)
        "eval/returns_2025.npz",
        "eval/live_2026_q1.npz",
        "eval/holdout_eval.npz",
        "auth/gcp-service-account.json",
        "auth/openai_api_key.txt",
        "auth/my_apikey.json",
        "auth/apple_key.p8",
    )
    for rel in hostile_paths:
        allowed, _ = flt.check_relpath(rel)
        assert allowed is False, f"DualStageSyncFilter missed hostile path {rel!r}"
        assert rx.search(rel) is not None, f"GCS exclude regex missed hostile path {rel!r}"

    src = tmp_path / "rclone_src"
    dst = tmp_path / "rclone_dst"
    src.mkdir(parents=True)
    clean_file = src / "rank0" / "metrics_mode_a.json"
    clean_file.parent.mkdir(parents=True)
    clean_file.write_text('{"ok": true}\n', encoding="utf-8")
    for rel in hostile_paths:
        fp = src / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("FORBIDDEN_PAYLOAD", encoding="utf-8")

    rcmd = build_rclone_sync_command(src, str(dst))
    assert "--ignore-case" in rcmd
    for required_pat in (
        "*2025*",
        "*2026*",
        "*holdout*",
        "*service-account*",
        "*api_key*",
        "*apikey*",
        "*.p8",
    ):
        assert required_pat in rcmd

    if shutil.which("rclone"):
        proc = subprocess.run(
            rcmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 0, f"local rclone copy failed: {proc.stderr}"
        assert (dst / "rank0" / "metrics_mode_a.json").is_file()
        for rel in hostile_paths:
            assert not (dst / rel).exists(), f"rclone leaked forbidden path {rel!r}"


def test_ddp_same_job_both_ranks_and_fail_closed_trainer_flag_validation(tmp_path: Path) -> None:
    """#326 CRITICAL-2: g4-standard-96 DDP runs BOTH ranks on 1 job & validates trainer flags."""
    default_trainer = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    supported_default = inspect_trainer_supported_flags(default_trainer)
    assert "--precision" in supported_default
    assert "--grad-accum" not in supported_default

    with pytest.raises(UnsupportedTrainerFlagError, match="UNSUPPORTED_TRAINER_FLAG"):
        validate_trainer_flags_supported(
            default_trainer,
            ["--distributed-mode", "--micro-batch", "--grad-accum", "--profiler-mode"],
        )

    # 1. Requesting DDP/profiler on a trainer that lacks those flags MUST fail closed (never drop!)
    out_fail = tmp_path / "g4_96_ddp_fail_closed"
    p_fail = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--dataset",
            "ds2",
            "--hardware",
            "g4-standard-96",
            "--distributed-mode",
            "ddp",
            "--micro-batch",
            "2",
            "--grad-accum",
            "4",
            "--profiler-mode",
            "extreme",
            "--stage",
            "train_certify",
            "--market",
            "US",
            "--families",
            "F1",
            "--seeds",
            "42",
            "--data-root",
            str(tmp_path / "mode_a_data"),
            "--out-dir",
            str(out_fail),
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_fail.returncode != 0
    assert "UNSUPPORTED_TRAINER_FLAG" in p_fail.stderr

    # 2. With a DDP/ZeRO-2-capable trainer script, 1 single job (US, F1, s42) MUST assign to BOTH
    #    rank0 AND rank1 (0 idle GPUs!) and forward EVERY scaling & profiler flag verbatim!
    ddp_trainer = tmp_path / "mock_ddp_zero2_trainer.py"
    ddp_trainer.write_text(
        "\n".join(
            [
                "import argparse",
                "def parse_args(argv=None):",
                "    p = argparse.ArgumentParser()",
                "    p.add_argument('--regimes', default='')",
                "    p.add_argument('--champions', default='')",
                "    p.add_argument('--seeds', default='')",
                "    p.add_argument('--precision', default='fp32_strict')",
                "    p.add_argument('--hardware-target', default='auto')",
                "    p.add_argument('--epochs', type=int, default=1)",
                "    p.add_argument('--device', default='cpu')",
                "    p.add_argument('--v15-dataset-world', default='ds2')",
                "    p.add_argument('--materialization-root', default='')",
                "    p.add_argument('--artifact-dir', default='')",
                "    p.add_argument('--out-gz', default='')",
                "    p.add_argument('--npz-dir', default='')",
                "    p.add_argument('--cert-dir', default='')",
                "    p.add_argument('--distributed-mode', default='ddp')",
                "    p.add_argument('--sharding', default='zero2')",
                "    p.add_argument('--micro-batch', type=int, default=2)",
                "    p.add_argument('--grad-accum', type=int, default=2)",
                "    p.add_argument('--profiler-mode', default='off')",
                "    return p.parse_known_args(argv)[0]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_ddp = tmp_path / "g4_96_ddp_single_job"
    p_ddp = subprocess.run(
        [
            "bash",
            str(CLOUD_LAUNCHER),
            "--dataset",
            "ds2",
            "--hardware",
            "g4-standard-96",
            "--distributed-mode",
            "ddp",
            "--sharding",
            "zero2",
            "--micro-batch",
            "2",
            "--grad-accum",
            "4",
            "--profiler-mode",
            "extreme",
            "--trainer-script",
            str(ddp_trainer),
            "--stage",
            "train_certify",
            "--market",
            "US",
            "--families",
            "F1",
            "--seeds",
            "42",
            "--data-root",
            str(tmp_path / "mode_a_data"),
            "--out-dir",
            str(out_ddp),
            "--dry-run",
            "--allow-cpu-dry-run",
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_ddp.returncode == 0, f"DDP dry-run failed:\n{p_ddp.stdout}\n{p_ddp.stderr}"

    r0 = json.loads((out_ddp / "rank0" / "rank_plan.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_ddp / "rank1" / "rank_plan.json").read_text(encoding="utf-8"))
    assert len(r0["assigned_jobs"]) == 1 and len(r1["assigned_jobs"]) == 1
    assert r0["assigned_jobs"] == r1["assigned_jobs"]
    assert r0["distributed_mode"] == "ddp" and r1["distributed_mode"] == "ddp"
    assert r0["sharding"] == "zero2" and r1["sharding"] == "zero2"
    assert r0["micro_batch"] == 2 and r1["micro_batch"] == 2
    assert r0["grad_accum"] == 2 and r1["grad_accum"] == 2
    assert r0["effective_batch"] == 8 and r1["effective_batch"] == 8
    assert r0["profiler_mode"] == "extreme" and r1["profiler_mode"] == "extreme"
    for plan in (r0, r1):
        cmd = plan["commands"][0]
        assert "--distributed-mode" in cmd and cmd[cmd.index("--distributed-mode") + 1] == "ddp"
        assert "--sharding" in cmd and cmd[cmd.index("--sharding") + 1] == "zero2"
        assert "--micro-batch" in cmd and cmd[cmd.index("--micro-batch") + 1] == "2"
        assert "--grad-accum" in cmd and cmd[cmd.index("--grad-accum") + 1] == "2"
        assert "--profiler-mode" in cmd and cmd[cmd.index("--profiler-mode") + 1] == "extreme"
        assert "ddp_jobs/US_F1_super_champ_s42" in cmd[cmd.index("--cert-dir") + 1]


def test_truncated_sha256_sidecars_and_failed_or_unsigned_cert_summary(tmp_path: Path) -> None:
    """#326 HIGH-5 & HIGH-6: 0-byte sidecars never crash; failed/unsigned certs never skip."""
    # 1. Unsigned cert_summary.json -> certified_complete MUST be False
    job_unsigned = tmp_path / "job_unsigned"
    c_un = job_unsigned / "cert" / "cert_summary.json"
    c_un.parent.mkdir(parents=True)
    c_un.write_text(json.dumps({"status": "ok", "passed": True}) + "\n", encoding="utf-8")
    st_un = inspect_job_resume_state(job_unsigned)
    assert st_un.certified_complete is False

    # 2. Signed FAILED cert_summary.json -> certified_complete MUST be False
    job_failed = tmp_path / "job_failed"
    c_fail = job_failed / "cert" / "cert_summary.json"
    c_fail.parent.mkdir(parents=True)
    c_fail.write_text(json.dumps({"status": "FAILED", "passed": False}) + "\n", encoding="utf-8")
    Path(f"{c_fail}.sha256").write_text(
        f"{hashlib.sha256(c_fail.read_bytes()).hexdigest()}  cert_summary.json\n",
        encoding="utf-8",
    )
    st_fail = inspect_job_resume_state(job_failed)
    assert st_fail.certified_complete is False

    # 3. 0-byte truncated .sha256 sidecars on cert_summary & last_checkpoint -> ZERO IndexError!
    job_trunc = tmp_path / "job_trunc"
    c_tr = job_trunc / "cert" / "cert_summary.json"
    c_tr.parent.mkdir(parents=True)
    c_tr.write_text(json.dumps({"status": "ok", "passed": True}) + "\n", encoding="utf-8")
    Path(f"{c_tr}.sha256").write_text("", encoding="utf-8")
    ck_tr = job_trunc / "artifacts" / "last_checkpoint.pt"
    ck_tr.parent.mkdir(parents=True)
    ck_tr.write_bytes(b"weights")
    Path(f"{ck_tr}.sha256").write_text("", encoding="utf-8")
    st_tr = inspect_job_resume_state(job_trunc)
    assert st_tr.certified_complete is False
    assert st_tr.has_valid_last_checkpoint is False
    assert str(ck_tr) in st_tr.corrupted_checkpoints

    # 4. 0-byte resume_manifest.json.sha256 & _SYNC_OK.json.sha256 -> valid=False (ZERO IndexError)
    run_dir = tmp_path / "run_trunc_sidecars"
    ck = run_dir / "rank0" / "US_F1_super_champ_s42" / "artifacts" / "last_checkpoint.pt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"payload")
    mpath = build_resume_manifest(run_dir, tier_id="colab_g4", git_sha="f4508c0f")
    write_sync_ok_marker(
        run_dir,
        remote_dest="gdrive2:mars-titan-v15/runs/r",
        sync_backend="rclone",
    )
    Path(f"{run_dir / '_SYNC_OK.json'}.sha256").write_text("   \n", encoding="utf-8")
    ok_sync, reason_sync = can_safely_unassign_runtime(run_dir)
    assert ok_sync is False and reason_sync == "SYNC_OK_SHA256_MISMATCH"

    Path(f"{mpath}.sha256").write_text("", encoding="utf-8")
    ver_trunc = verify_resume_manifest(run_dir)
    assert ver_trunc.valid is False
    assert "ROOT_MANIFEST_SHA256_MISMATCH" in ver_trunc.errors


def test_host_offload_ring_bytes_consistency_when_bema_flag_false() -> None:
    """#326 minor edge note: muon_cpu_offload_8b with bema_cpu_offload=False still accounts ring."""
    plan = plan_dual_stage_fp32_vram(
        "g4-standard-48",
        "F1",
        scale_preset="1b",
        optimizer_mode="muon_cpu_offload_8b",
        bema_cpu_offload=False,
    )
    assert plan.host_offload_bytes_total > 0
    assert plan.bema_ring_bytes_per_gpu > 0

    plan_gb10 = plan_dual_stage_fp32_vram(
        "dgx_gb10",
        "F1",
        scale_preset="500m",
        optimizer_mode="muon_cpu_offload_8b",
        bema_cpu_offload=False,
    )
    assert plan_gb10.feasible is False
    assert plan_gb10.bottleneck_resource == "unified_memory"


def test_colab_notebook_cell5_sync_before_sync_ok_marker_and_unassign_gate(tmp_path: Path) -> None:
    """#326 CRITICAL-3: Notebook Cell 5 syncs FIRST (check=True), THEN writes _SYNC_OK.json."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    cell5 = code_cells[-1]
    assert "_atomic_write_sync_marker" not in cell5
    assert "write_sync_ok_marker" in cell5
    assert "can_safely_unassign_runtime" in cell5

    tree = ast.parse(cell5, filename=f"{NOTEBOOK_PATH.name}:cell5")
    push_fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_push_verified_checkpoints"
    )
    call_lines: dict[str, list[int]] = {}
    for node in ast.walk(push_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            call_lines.setdefault(node.func.id, []).append(node.lineno)
    assert "build_rclone_sync_command" in call_lines
    assert "build_gcs_sync_command" in call_lines
    assert "write_sync_ok_marker" in call_lines
    assert max(call_lines["build_rclone_sync_command"]) < min(call_lines["write_sync_ok_marker"])
    assert max(call_lines["build_gcs_sync_command"]) < min(call_lines["write_sync_ok_marker"])

    # Live behavioral execution of Cell 5's _push_verified_checkpoints:
    # A failed rclone upload MUST leave ZERO _SYNC_OK.json and block can_safely_unassign_runtime!
    run_dir = tmp_path / "nb_run"
    ck = run_dir / "rank0" / "US_F1_super_champ_s42" / "artifacts" / "last_checkpoint.pt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"fp32_weights")

    fn_mod = ast.Module(
        body=[
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_clear_local_sync_marker", "_push_verified_checkpoints")
        ],
        type_ignores=[],
    )

    class _FailSubprocess:
        @staticmethod
        def run(cmd: list[str], *, check: bool = False, **_kw: object) -> None:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    class _OkSubprocess:
        calls: list[list[str]] = []

        @classmethod
        def run(cls, cmd: list[str], *, check: bool = False, **_kw: object) -> None:
            cls.calls.append(list(cmd))

    class _FakeShutil:
        @staticmethod
        def which(name: str) -> str | None:
            return "/usr/bin/rclone" if name == "rclone" else None

    ns_fail: dict[str, object] = {
        "os": os,
        "json": json,
        "shutil": _FakeShutil,
        "subprocess": _FailSubprocess,
        "run_dir": run_dir,
        "remote_run": "gdrive2:mars-titan-v15/runs/nb_run",
        "HARDWARE_PROFILE": "colab_g4",
        "CAMPAIGN_ID": "nb_run",
        "GCS_URI": "",
        "DRY_RUN": False,
        "build_resume_manifest": build_resume_manifest,
        "verify_resume_manifest": verify_resume_manifest,
        "build_rclone_sync_command": build_rclone_sync_command,
        "build_gcs_sync_command": build_gcs_sync_command,
        "write_sync_ok_marker": write_sync_ok_marker,
        "can_safely_unassign_runtime": can_safely_unassign_runtime,
    }
    exec(compile(fn_mod, "<cell5_fail>", "exec"), ns_fail)  # noqa: S102
    with pytest.raises(subprocess.CalledProcessError):
        ns_fail["_push_verified_checkpoints"]("completed")  # type: ignore[operator]
    assert not (run_dir / "_SYNC_OK.json").exists()
    ok_fail, reason_fail = can_safely_unassign_runtime(run_dir)
    assert ok_fail is False and reason_fail == "MISSING_SYNC_OK_MARKER"

    # Succeeding rclone upload writes canonical _SYNC_OK.json + .sha256 AFTER rclone copy!
    _OkSubprocess.calls.clear()
    ns_ok = dict(ns_fail)
    ns_ok["subprocess"] = _OkSubprocess
    exec(compile(fn_mod, "<cell5_ok>", "exec"), ns_ok)  # noqa: S102
    marker = ns_ok["_push_verified_checkpoints"]("running")  # type: ignore[operator]
    assert (run_dir / "_SYNC_OK.json").is_file()
    assert (run_dir / "_SYNC_OK.json.sha256").is_file()
    assert isinstance(marker, dict) and len(str(marker.get("manifest_sha256", ""))) == 64
    assert _OkSubprocess.calls[0][:2] == ["rclone", "copy"]
    assert "--ignore-case" in _OkSubprocess.calls[0]
    ok_pass, reason_pass = can_safely_unassign_runtime(run_dir)
    assert ok_pass is True and reason_pass == "ok"

"""CPU-only unit & integration tests for scripts/sync_and_classify_v14_drive.py.

Covers:
  - Classification across all 11 canonical families (F1..F5, 3MEM, OMNI_5FAM_APEX,
    V12_5 + V12_5_SCALE_LADDER/<size>/, V12_6, V12_7, RIVALS_SOTA) & variations
  - PRE + POST NPZ, final checkpoint, config, telemetry, kernel decision, and train.log
    discovery for both Colab (with `/content/work/...` path rebasing) and DGX + Rivals
  - Same-filesystem hardlinking without duplicating multi-GB checkpoints
  - Idempotent & incremental updates preserving previously archived models
  - SHA256SUMS.txt integrity verification & tamper / receipt-mismatch detection
  - INDEX.json and INDEX.md generation with PRE vs POST metrics & deltas
  - Disk-space guard (`< 25 GiB` root floor and `--max-local-gib` cap)
  - Safe `rclone copy` Drive sync (never `sync`/delete) & selective `--pull-colab-runs`
  - Read-only `--dry-run` check against the live local DGX completed jobs (when present)
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import stat
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "sync_and_classify_v14_drive.py"

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
GIB = 1024**3


def _load_archiver() -> Any:
    spec = importlib.util.spec_from_file_location("sync_and_classify_v14_drive", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sync_and_classify_v14_drive"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def arch() -> Any:
    return _load_archiver()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_bytes(path: Path, data: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "bytes": len(data), "sha256": _sha256_bytes(data)}


def _write_gz_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for row in rows:
            gz.write(json.dumps(row) + "\n")
    return path


def _ok_disk_usage(_path: Path) -> DiskUsage:
    return DiskUsage(total=1000 * GIB, used=500 * GIB, free=500 * GIB)


def _create_campaign_run_fixture(
    node_dir: Path,
    *,
    node: str,
    campaign_id: str,
    hardware: str,
    sm_tag: str,
    jobs: list[dict[str, Any]],
    record_colab_prefix: str | None = None,
) -> Path:
    """Populate a realistic `campaign_v13` node dir (DGX or Colab) with all artifact types."""
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "kernels").mkdir(parents=True, exist_ok=True)
    (node_dir / "logs").mkdir(parents=True, exist_ok=True)
    (node_dir / "telemetry").mkdir(parents=True, exist_ok=True)

    kdec = node_dir / "kernels" / f"decision_{sm_tag}.json"
    kdec.write_text(
        json.dumps({"arch_tag": sm_tag, "campaign_id": campaign_id, "ok": True}, indent=2),
        encoding="utf-8",
    )

    def _recorded(p: Path) -> str:
        if record_colab_prefix:
            rel = p.relative_to(node_dir).as_posix()
            return f"{record_colab_prefix.rstrip('/')}/{rel}"
        return str(p)

    worker_log_lines: list[str] = []
    receipt_lines: list[str] = []
    t_cursor = 1_796_090_000.0

    for idx, spec in enumerate(jobs):
        model_id = spec["model_id"]
        market = spec.get("market", "CN")
        arm = spec.get("arm", "moderno")
        seed = int(spec.get("seed", 42))
        kind = spec.get("kind", "family")
        status = spec.get("status", "done")
        worker = spec.get("worker", "w0")
        size = spec.get("size")
        job_id = spec.get("job_id") or f"{node}__{model_id}__{market}__{arm}__s{seed}"
        record_id = spec.get("record_id") or f"{job_id}__rec_{idx}"

        t_start = t_cursor
        t_end = t_cursor + 120.0
        t_cursor += 200.0

        # Create PRE and POST NPZs + final checkpoint
        pre_npz = node_dir / "npz" / market / f"{record_id}.npz"
        post_npz = node_dir / "npz" / market / f"{record_id}__posttrain_aligned.npz"
        pre_rec = _write_bytes(pre_npz, f"PRE_NPZ:{record_id}".encode())
        post_rec = _write_bytes(post_npz, f"POST_NPZ:{record_id}".encode())

        if kind == "family":
            run_dir = node_dir / "checkpoints" / job_id / record_id
            ckpt_name = spec.get("ckpt_name", "swa_model.pt")
            ckpt_path = run_dir / ckpt_name
            ckpt_rec = _write_bytes(ckpt_path, f"CKPT:{record_id}".encode())
            _write_bytes(run_dir / "last_checkpoint.pt", b"RESUME_OPTIMIZER_STATE")
            (run_dir / "config.json").write_text(
                json.dumps(
                    {
                        "champion_id": model_id,
                        "hidden_dim": spec.get("hidden_dim", 384),
                        "market": market,
                        "seed": seed,
                        "precision": "fp32_strict",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            ep_tel = _write_gz_jsonl(
                run_dir / "epoch_telemetry.jsonl.gz",
                [{"epoch": 1, "val_ic": 0.08, "job_id": job_id}],
            )
            trainer_ep_tel = _recorded(ep_tel)
        elif kind == "command":
            ckpt_rec = None
            trainer_ep_tel = None
            log_file = node_dir / "logs" / f"{job_id}.log"
            log_file.write_text(f"[RIVAL][START] {job_id}\n[RIVAL][DONE] {job_id}\n")
        else:
            ckpt_path = node_dir / "checkpoints" / f"{record_id}.best.pt"
            ckpt_rec = _write_bytes(ckpt_path, f"V12_CKPT:{record_id}".encode())
            _write_bytes(
                node_dir / "checkpoints" / job_id / (size or "default") / "last_checkpoint.pt",
                b"V12_LAST_STATE",
            )
            trainer_ep_tel = None

        # Telemetry shards matching this job's worker + time window
        _write_gz_jsonl(
            node_dir / "telemetry" / f"steps-{worker}-{idx:06d}.jsonl.gz",
            [{"kind": "step", "job_id": job_id, "worker": worker, "ts": t_start + 10.0}],
        )
        _write_gz_jsonl(
            node_dir / "telemetry" / f"host-{worker}-{idx:06d}.jsonl.gz",
            [{"kind": "host", "job_id": job_id, "worker": worker, "ts": t_start + 15.0}],
        )

        # Worker log lines
        if kind == "family":
            worker_log_lines.extend(
                [
                    f"[V13][KERNELS] hardware={hardware} n=5451 d=384 ok=True",
                    f"[S6][{market}_2013][{model_id}][s{seed}][fp32_strict] ep=5 val=+0.091",
                ]
            )
        elif kind != "command":
            worker_log_lines.extend(
                [
                    f"[V13][KERNELS] hardware={hardware} n=5451 d=384 ok=True",
                    f"[V12.5][START] {record_id} | total=17.47M",
                    f"[V12.5][DONE] {record_id} | PRE: IC=0.088 | POST: IC=0.084 F1=0.44",
                ]
            )

        # Optional scale-ladder extra candidates
        candidates_map: dict[str, Any] = {}
        for cand_size, cand_info in (spec.get("ladder_candidates") or {}).items():
            cand_rid = f"v12_5__{model_id}__{cand_size}__{market}__{arm}__s{seed}"
            cand_entry: dict[str, Any] = {
                "status": cand_info.get("status", "finished"),
                "val_score": cand_info.get("val_score", 0.08),
                "epochs_run": cand_info.get("epochs_run", 6),
                "best_val_epoch": 5,
                "record_id": cand_rid,
                "config": {"d_model": cand_info.get("d_model", 384), "size": cand_size},
            }
            if cand_info.get("with_artifacts", True):
                c_pre = node_dir / "npz" / market / f"{cand_rid}.npz"
                c_post = node_dir / "npz" / market / f"{cand_rid}__posttrain_aligned.npz"
                c_ckpt = node_dir / "checkpoints" / f"{cand_rid}.best.pt"
                _write_bytes(c_pre, f"LADDER_PRE:{cand_rid}".encode())
                _write_bytes(c_post, f"LADDER_POST:{cand_rid}".encode())
                _write_bytes(c_ckpt, f"LADDER_CKPT:{cand_rid}".encode())
                cand_entry["npz_path"] = _recorded(c_pre)
                cand_entry["post_npz_path"] = _recorded(c_post)
                cand_entry["best_checkpoint"] = _recorded(c_ckpt)
            candidates_map[cand_size] = cand_entry

        receipt: dict[str, Any] = {
            "receipt_version": 1,
            "campaign_id": campaign_id,
            "node": node,
            "worker": worker,
            "hardware": hardware,
            "job_id": job_id,
            "record_id": record_id,
            "model_id": model_id,
            "market": market,
            "arm": arm,
            "seed": seed,
            "size": size,
            "status": status,
            "dry_run": bool(spec.get("dry_run", False)),
            "attempt": int(spec.get("attempt", 1)),
            "started_epoch": t_start,
            "ended_epoch": t_end,
            "wall_s": float(spec.get("wall_s", 120.0)),
            "elapsed_total_s": float(spec.get("wall_s", 120.0)),
            "best_val_score": float(spec.get("val_score", 0.095)),
            "best_val_epoch": 6,
            "epochs_run": 10,
            "pretrain_epochs_run": 3,
            "converged": status == "done",
            "stop_reason": "patience",
            "trainer": f"mock_trainer.{kind}",
            "job": {
                "job_id": job_id,
                "kind": kind,
                "model_id": model_id,
                "market": market,
                "arm": arm,
                "seed": seed,
                "node": node,
                "params": spec.get("params") or {},
            },
            "model_config": spec.get("model_config") or {"d_model": 384, "n_layers": 3},
            "sizing": {"candidates": [size or "384"], "source": "mock"},
            "params_millions": {"total": 17.5, "trainable": 17.5, "active": 6.8},
            "budget": {
                "ccu_rate": float(spec.get("ccu_rate", 0.0)),
                "ccu_session": float(spec.get("ccu_session", 0.0)),
                "ccu_total": float(spec.get("ccu_total", 0.0)),
                "ccu_budget": 500.0 if spec.get("ccu_rate", 0.0) else None,
                "ccu_remaining": 480.0 if spec.get("ccu_rate", 0.0) else None,
            },
            "kernels": {"environment": {"detected_profile": f"GPU_{sm_tag.upper()}"}},
            "metrics_pre": spec.get(
                "metrics_pre",
                {
                    "oos_rank_ic": 0.0880,
                    "oos_icir": 0.78,
                    "oos_f1_pos": 0.0,
                    "oos_mcc": 0.0,
                    "oos_ece": 0.0215,
                    "oos_crps": 0.0084,
                    "oos_sr_1x": 1.45,
                    "oos_sr_2x": -1.20,
                    "oos_max_dd_1x": 0.035,
                },
            ),
            "metrics_post": spec.get(
                "metrics_post",
                {
                    "oos_rank_ic": 0.0840,
                    "oos_icir": 0.75,
                    "oos_f1_pos": 0.4420,
                    "oos_mcc": 0.0560,
                    "oos_ece": 0.0115,
                    "oos_crps": 0.0077,
                    "oos_sr_1x": 2.55,
                    "oos_sr_2x": 0.95,
                    "oos_max_dd_1x": 0.030,
                },
            ),
            "posttrain_alignment": {"prob_mode": "blend_cdf_native", "alpha0": 0.65},
            "fp32_strict": {"allow_tf32_cudnn": False, "allow_tf32_matmul": False},
            "candidates": candidates_map,
        }
        if kind != "command":
            receipt["checkpoint"] = {**ckpt_rec, "path": _recorded(Path(ckpt_rec["path"]))}
            receipt["npz"] = {
                "pre": {**pre_rec, "path": _recorded(pre_npz)},
                "post": {**post_rec, "path": _recorded(post_npz)},
            }
            if trainer_ep_tel:
                receipt["trainer_epoch_telemetry"] = trainer_ep_tel
        else:
            receipt["log"] = _recorded(node_dir / "logs" / f"{job_id}.log")
            receipt["metrics_pre"] = {}
            receipt["metrics_post"] = {}

        receipt_lines.append(json.dumps(receipt))

    (node_dir / "logs" / "worker-0.log").write_text("\n".join(worker_log_lines) + "\n")
    (node_dir / "receipts.jsonl").write_text("\n".join(receipt_lines) + "\n")
    return node_dir


def _create_rival_run_fixture(
    rivals_root: Path,
    *,
    cli_name: str,
    rival_name: str,
    market: str = "CN",
    dataset_arm: str = "v13_moderno_2000",
    seed: int = 42,
    tag: str = "",
    with_post_npz: bool = True,
    extra_pkl: bool = True,
) -> Path:
    suffix = f"__{tag}" if tag else ""
    run_dir = rivals_root / market / dataset_arm / f"{rival_name}__s{seed}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    _write_bytes(ckpt_dir / "best.pt", f"RIVAL_BEST:{rival_name}".encode())
    _write_bytes(ckpt_dir / "last.pt", b"RIVAL_LAST_RESUME")
    _write_bytes(run_dir / "scaler.pt", b"RIVAL_SCALER")
    if extra_pkl:
        _write_bytes(ckpt_dir / f"{cli_name}_model.pkl", f"PKL:{cli_name}".encode())
    (run_dir / "config.json").write_text(
        json.dumps({"rival_id": rival_name, "identity": {"seed": seed, "market": market}}),
        encoding="utf-8",
    )
    (run_dir / "telemetry.jsonl").write_text(
        json.dumps({"event": "done", "rival": rival_name, "val_ic": 0.064}) + "\n",
        encoding="utf-8",
    )
    npz_path = (
        rivals_root / "npz" / market / f"RIVAL__{rival_name}__{dataset_arm}__s{seed}{suffix}.npz"
    )
    npz_rec = _write_bytes(npz_path, f"RIVAL_NPZ:{rival_name}".encode())
    if with_post_npz:
        post_path = npz_path.with_name(f"{npz_path.stem}__posttrain_aligned.npz")
        _write_bytes(post_path, f"RIVAL_POST_NPZ:{rival_name}".encode())

    receipt = {
        "receipt_version": 1,
        "status": "done",
        "rival": rival_name,
        "cli_name": cli_name,
        "market": market,
        "dataset_arm": dataset_arm,
        "seed": seed,
        "tag": tag,
        "best_val_ic": 0.0639,
        "best_epoch": 6,
        "epochs": 10,
        "elapsed_total_s": 850.5,
        "device": "cpu",
        "n_parameters": 0,
        "hyperparameters": {"backend": cli_name, "max_depth": 8},
        "val": {"ic": 0.0639, "icir": 0.56},
        "cal": {"ic": 0.0522, "icir": 0.56},
        "eval": {"ic": 0.0391, "icir": 0.38, "ic_std": 0.10, "nonfinite_predictions": 0},
        "npz": npz_rec,
        "run_dir": str(run_dir),
        "telemetry": str(run_dir / "telemetry.jsonl"),
        "fp32_strict": {"allow_tf32_cudnn": False, "allow_tf32_matmul": False},
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# 1. Classification across all 11 families + variations + scale ladder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "kind", "size", "market", "arm", "seed", "expected_leaf", "expected_var"),
    [
        (
            "F1_apex_synthesis",
            "family",
            None,
            "CN",
            "moderno",
            42,
            "F1_family/F1_apex_synthesis/CN__moderno/seed_42",
            "apex_synthesis",
        ),
        (
            "F1_apex_synthesis__NO_quant34_v2",
            "family",
            None,
            "CN",
            "continuo",
            101,
            "F1_family/F1_apex_synthesis__NO_quant34_v2/CN__continuo/seed_101",
            "ablation:NO_quant34_v2",
        ),
        (
            "F1_apex_synthesis__LR_SPEC",
            "family",
            None,
            "US",
            "moderno",
            7,
            "F1_family/F1_apex_synthesis__LR_SPEC/US__moderno/seed_7",
            "lr_policy:SPEC",
        ),
        (
            "F2_holonic_apex",
            "family",
            None,
            "US",
            "continuo",
            42,
            "F2_family/F2_holonic_apex/US__continuo/seed_42",
            "holonic_apex",
        ),
        (
            "F3_apex_synthesis",
            "family",
            None,
            "CN",
            "moderno",
            42,
            "F3_family/F3_apex_synthesis/CN__moderno/seed_42",
            "apex_synthesis",
        ),
        (
            "F4_arsenal32",
            "family",
            None,
            "US",
            "moderno",
            42,
            "F4_family/F4_arsenal32/US__moderno/seed_42",
            "arsenal32",
        ),
        (
            "F5_apex_noise_disentangled",
            "family",
            None,
            "CN",
            "continuo",
            42,
            "F5_family/F5_apex_noise_disentangled/CN__continuo/seed_42",
            "apex_noise_disentangled",
        ),
        (
            "3MEM_M8_apex_synthesis",
            "family",
            None,
            "US",
            "continuo",
            42,
            "3MEM_family/3MEM_M8_apex_synthesis/US__continuo/seed_42",
            "M8_apex_synthesis",
        ),
        (
            "MARS_TITAN_OMNI_5FAM_APEX",
            "family",
            None,
            "CN",
            "moderno",
            42,
            "OMNI_5FAM_APEX/MARS_TITAN_OMNI_5FAM_APEX/CN__moderno/seed_42",
            "MARS_TITAN_OMNI_5FAM_APEX",
        ),
        (
            "F5_OMNI_cross_check",
            "family",
            None,
            "US",
            "moderno",
            42,
            "OMNI_5FAM_APEX/F5_OMNI_cross_check/US__moderno/seed_42",
            "F5_OMNI_cross_check",
        ),
        (
            "V12_5_SYMPLECTIC_FISHER_MCJEPA",
            "v12_5",
            "S_17M",
            "CN",
            "moderno",
            42,
            "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA/CN__moderno/seed_42",
            "SYMPLECTIC_FISHER_MCJEPA",
        ),
        (
            "V12_5_SCALE_LADDER",
            "v12_5_ladder",
            "M_135M",
            "CN",
            "moderno",
            42,
            "V12_5_family/V12_5_SCALE_LADDER/M_135M/CN__moderno/seed_42",
            "scale_ladder:M_135M",
        ),
        (
            "V12_5_SCALE_LADDER__XXL_7_27B",
            "v12_5_ladder",
            None,
            "US",
            "continuo",
            42,
            "V12_5_family/V12_5_SCALE_LADDER/XXL_7_27B/US__continuo/seed_42",
            "scale_ladder:XXL_7_27B",
        ),
        (
            "V12_6_DUALPATH",
            "v12_6",
            "D256",
            "CN",
            "continuo",
            42,
            "V12_6_family/V12_6_DUALPATH/CN__continuo/seed_42",
            "DUALPATH",
        ),
        (
            "V12_7_DFL_PARETO_APEX",
            "v12_7",
            "PARETO_APEX",
            "US",
            "moderno",
            42,
            "V12_7_family/V12_7_DFL_PARETO_APEX/US__moderno/seed_42",
            "DFL_PARETO_APEX",
        ),
        (
            "RIVAL_lightgbm",
            "command",
            None,
            "CN",
            "v13_moderno_2000",
            42,
            "RIVALS_SOTA/RIVAL_lightgbm/CN__moderno/seed_42",
            "lightgbm",
        ),
        (
            "RIVAL_master_official",
            "command",
            None,
            "US",
            "v13_continuo_1926",
            101,
            "RIVALS_SOTA/RIVAL_master_official/US__continuo/seed_101",
            "master_official",
        ),
    ],
)
def test_classify_all_11_families_and_variations(
    arch: Any,
    model_id: str,
    kind: str,
    size: str | None,
    market: str,
    arm: str,
    seed: int,
    expected_leaf: str,
    expected_var: str,
) -> None:
    cls = arch.classify_model(model_id, market=market, arm=arm, seed=seed, kind=kind, size=size)
    assert cls.relative_leaf.as_posix() == expected_leaf
    assert cls.variation == expected_var
    assert cls.family in arch.CANONICAL_FAMILIES


# ---------------------------------------------------------------------------
# 2. Full end-to-end staging across all 11 families (Colab + DGX + Rivals)
# ---------------------------------------------------------------------------


def test_end_to_end_classify_stage_hardlink_index_and_sha256(arch: Any, tmp_path: Path) -> None:
    dgx_root = tmp_path / "campaign_v14_dgx"
    colab_root = tmp_path / "colab_mirror"
    rivals_root = tmp_path / "rivals_v14" / "runs"
    staging_dir = tmp_path / "v14_classified_archive"

    # DGX node: V12.5, V12.6, V12.7, RIVAL_lightgbm command job, plus a failed job & dry-run job
    _create_campaign_run_fixture(
        dgx_root / "v14-dgx-companion" / "dgx",
        node="dgx",
        campaign_id="v14-dgx-companion",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_5_SYMPLECTIC_FISHER_MCJEPA",
                "kind": "v12_5",
                "size": "S_17M",
                "market": "CN",
                "arm": "moderno",
                "seed": 42,
            },
            {
                "model_id": "V12_6_DUALPATH",
                "kind": "v12_6",
                "size": "D256",
                "market": "CN",
                "arm": "continuo",
                "seed": 42,
            },
            {
                "model_id": "V12_7_DFL_PARETO_APEX",
                "kind": "v12_7",
                "size": "PARETO_APEX",
                "market": "US",
                "arm": "moderno",
                "seed": 42,
            },
            {
                "model_id": "RIVAL_lightgbm",
                "kind": "command",
                "market": "CN",
                "arm": "moderno",
                "seed": 42,
            },
            # Incomplete & dry-run jobs must be skipped
            {
                "model_id": "V12_5_BASE_NO_INNOV",
                "kind": "v12_5",
                "size": "S_17M",
                "market": "US",
                "arm": "continuo",
                "seed": 42,
                "status": "paused",
            },
            {
                "model_id": "V12_5_SYMPLECTIC_FISHER",
                "kind": "v12_5",
                "size": "S_17M",
                "market": "US",
                "arm": "continuo",
                "seed": 7,
                "dry_run": True,
            },
        ],
    )

    # Matching rival run directory for RIVAL_lightgbm + standalone RIVAL_ridge
    _create_rival_run_fixture(
        rivals_root, cli_name="lightgbm", rival_name="LightGBM", market="CN", seed=42
    )
    _create_rival_run_fixture(
        rivals_root,
        cli_name="ridge",
        rival_name="Ridge",
        market="US",
        dataset_arm="v13_continuo_1926",
        seed=42,
        with_post_npz=False,
        extra_pkl=False,
    )

    # Colab nodes f1..f5 with `/content/work/runs/...` recorded paths!
    colab_specs = {
        "f1": [
            {"model_id": "F1_apex_synthesis", "kind": "family", "market": "CN", "arm": "moderno"}
        ],
        "f2": [
            {"model_id": "F2_holonic_apex", "kind": "family", "market": "CN", "arm": "continuo"}
        ],
        "f3": [
            {"model_id": "F3_apex_synthesis", "kind": "family", "market": "US", "arm": "moderno"},
            {
                "model_id": "V12_5_SCALE_LADDER",
                "kind": "v12_5_ladder",
                "size": "M_135M",
                "market": "CN",
                "arm": "moderno",
                "seed": 42,
                "ladder_candidates": {
                    "S_17M": {"status": "finished", "val_score": 0.081, "d_model": 384},
                    "M_135M": {"status": "finished", "val_score": 0.099, "d_model": 768},
                    "L_1_1B": {"status": "oom", "val_score": None, "with_artifacts": False},
                },
            },
        ],
        "f4": [{"model_id": "F4_arsenal32", "kind": "family", "market": "US", "arm": "continuo"}],
        "f5": [
            {
                "model_id": "F5_apex_synthesis",
                "kind": "family",
                "market": "CN",
                "arm": "moderno",
                "ccu_rate": 11.2,
                "ccu_session": 12.5,
                "ccu_total": 12.5,
            },
            {
                "model_id": "3MEM_M8_apex_synthesis",
                "kind": "family",
                "market": "CN",
                "arm": "continuo",
            },
            {
                "model_id": "MARS_TITAN_OMNI_5FAM_APEX",
                "kind": "family",
                "market": "US",
                "arm": "moderno",
                "ccu_rate": 11.2,
                "ccu_session": 15.0,
                "ccu_total": 15.0,
            },
        ],
    }
    for node_name, node_jobs in colab_specs.items():
        _create_campaign_run_fixture(
            colab_root / "v14-4u-20261201" / node_name,
            node=node_name,
            campaign_id="v14-4u-20261201",
            hardware="rtx_pro_6000",
            sm_tag="sm_120",
            jobs=node_jobs,
            record_colab_prefix=f"/content/work/runs/v14-4u-20261201/{node_name}",
        )

    report = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[dgx_root, colab_root],
        rivals_roots=[rivals_root],
        colab_pull_dir=tmp_path / ".colab_pull",
        local_only=True,
        do_verify=True,
        disk_usage_fn=_ok_disk_usage,
    )

    assert report["ok"] is True
    idx = report["index"]
    # 3 DGX V12 + 2 Rivals (lightgbm merged + ridge) + 8 Colab + 1 ladder rung S_17M = 14
    assert idx["summary"]["total_models"] == 14
    assert idx["summary"]["families_populated"] == 11
    assert idx["summary"]["sha256_verified_all"] is True
    assert idx["summary"]["checkpoints_present"] == 14
    assert idx["summary"]["pre_npz_present"] == 14
    # Every model except standalone Ridge (with_post_npz=False) has a post NPZ -> 13
    assert idx["summary"]["post_npz_present"] == 13

    # All 11 canonical families populated
    for fam in arch.CANONICAL_FAMILIES:
        assert idx["families"][fam]["count"] >= 1, f"Family {fam} missing"

    # Verify V12_5_SCALE_LADDER/<size>/ (winner M_135M + trained S_17M; OOM L_1_1B skipped)
    lad_win = (
        staging_dir / "V12_5_family" / "V12_5_SCALE_LADDER" / "M_135M" / "CN__moderno" / "seed_42"
    )
    lad_s17 = (
        staging_dir / "V12_5_family" / "V12_5_SCALE_LADDER" / "S_17M" / "CN__moderno" / "seed_42"
    )
    lad_oom = staging_dir / "V12_5_family" / "V12_5_SCALE_LADDER" / "L_1_1B"
    assert (lad_win / "receipt.json").is_file()
    assert (lad_s17 / "receipt.json").is_file()
    assert not lad_oom.exists()
    assert json.loads((lad_win / "receipt.json").read_text())["is_ladder_winner"] is True
    assert json.loads((lad_s17 / "receipt.json").read_text())["is_ladder_winner"] is False

    # Verify hardlinking on same filesystem (zero duplication of multi-GB checkpoints!)
    v125_leaf = (
        staging_dir / "V12_5_family" / "V12_5_SYMPLECTIC_FISHER_MCJEPA" / "CN__moderno" / "seed_42"
    )
    src_ckpt = (
        dgx_root
        / "v14-dgx-companion"
        / "dgx"
        / "checkpoints"
        / "dgx__V12_5_SYMPLECTIC_FISHER_MCJEPA__CN__moderno__s42__rec_0.best.pt"
    )
    dst_ckpt = v125_leaf / src_ckpt.name
    assert dst_ckpt.is_file()
    assert os.path.samefile(src_ckpt, dst_ckpt)
    assert dst_ckpt.stat().st_nlink >= 2

    # Verify leaf contents: checkpoint, config.json, PRE & POST NPZ, receipt.json, telemetry/,
    # kernel_decision_sm_121.json, train.log, SHA256SUMS.txt
    assert (v125_leaf / "config.json").is_file()
    assert (v125_leaf / "receipt.json").is_file()
    assert (v125_leaf / "kernel_decision_sm_121.json").is_file()
    assert (v125_leaf / "train.log").is_file()
    assert (v125_leaf / "SHA256SUMS.txt").is_file()
    assert list((v125_leaf / "telemetry").glob("steps-*.jsonl.gz"))
    assert list((v125_leaf / "telemetry").glob("host-*.jsonl.gz"))
    assert "V12.5" in (v125_leaf / "train.log").read_text()

    # Verify receipt PRE vs POST metrics + delta + source + CCU
    f5_leaf = staging_dir / "F5_family" / "F5_apex_synthesis" / "CN__moderno" / "seed_42"
    f5_receipt = json.loads((f5_leaf / "receipt.json").read_text())
    assert f5_receipt["source"] == "colab_f5"
    assert f5_receipt["hardware"] == "rtx_pro_6000"
    assert f5_receipt["ccu"]["ccu_rate"] == pytest.approx(11.2)
    assert f5_receipt["ccu"]["job_ccu_est"] > 0
    assert f5_receipt["metrics_delta"]["oos_f1_pos"] == pytest.approx(0.442, abs=1e-6)
    assert f5_receipt["metrics_delta"]["oos_rank_ic"] == pytest.approx(-0.004, abs=1e-6)
    assert (f5_leaf / "kernel_decision_sm_120.json").is_file()
    assert (f5_leaf / "telemetry" / "epoch_telemetry.jsonl.gz").is_file()
    # Resume optimizer blob must NOT be archived by default
    assert not (f5_leaf / "last_checkpoint.pt").exists()

    # Verify merged DGX + rivals_v14 entry for RIVAL_lightgbm
    lgb_leaf = staging_dir / "RIVALS_SOTA" / "RIVAL_lightgbm" / "CN__moderno" / "seed_42"
    assert (lgb_leaf / "best.pt").is_file()
    assert (lgb_leaf / "lightgbm_model.pkl").is_file()
    assert (lgb_leaf / "scaler.pt").is_file()
    assert (lgb_leaf / "kernel_decision_sm_121.json").is_file()
    assert (lgb_leaf / "telemetry" / "telemetry.jsonl").is_file()
    assert "[RIVAL][DONE]" in (lgb_leaf / "train.log").read_text()
    assert (lgb_leaf / "RIVAL__LightGBM__v13_moderno_2000__s42.npz").is_file()
    assert (lgb_leaf / "RIVAL__LightGBM__v13_moderno_2000__s42__posttrain_aligned.npz").is_file()

    # Verify INDEX.json and INDEX.md written & readable
    index_json = json.loads((staging_dir / "INDEX.json").read_text())
    index_md = (staging_dir / "INDEX.md").read_text()
    assert index_json["summary"]["total_models"] == 14
    assert "OMNI_5FAM_APEX" in index_md
    assert "V12_5_SCALE_LADDER/M_135M" in index_md
    assert "RIVALS_SOTA" in index_md


# ---------------------------------------------------------------------------
# 3. Idempotent & incremental preservation across runs
# ---------------------------------------------------------------------------


def test_idempotent_rerun_and_incremental_preservation(arch: Any, tmp_path: Path) -> None:
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    staging_dir = tmp_path / "archive"

    _create_campaign_run_fixture(
        src_a / "camp1" / "f1",
        node="f1",
        campaign_id="camp1",
        hardware="rtx_pro_6000",
        sm_tag="sm_120",
        jobs=[
            {"model_id": "F1_apex_synthesis", "kind": "family", "market": "CN", "arm": "moderno"}
        ],
    )
    _create_campaign_run_fixture(
        src_b / "camp2" / "dgx",
        node="dgx",
        campaign_id="camp2",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_5_SYMPLECTIC_FISHER_MCJEPA",
                "kind": "v12_5",
                "size": "S_17M",
                "market": "CN",
                "arm": "continuo",
            }
        ],
    )

    # First run: archive src_a
    r1 = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src_a],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        disk_usage_fn=_ok_disk_usage,
    )
    assert r1["total_catalog_entries"] == 1
    assert r1["catalog_changed"] is True
    ts_first = json.loads((staging_dir / "INDEX.json").read_text())["generated_utc"]

    # Second identical run: 0 files changed, catalog unchanged, timestamp preserved
    r2 = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src_a],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        disk_usage_fn=_ok_disk_usage,
    )
    assert r2["catalog_changed"] is False
    assert r2["files_changed_total"] == 0
    assert json.loads((staging_dir / "INDEX.json").read_text())["generated_utc"] == ts_first

    # Third incremental run: ONLY src_b passed -> src_a's prior archived leaf MUST remain intact!
    r3 = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src_b],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        do_verify=True,
        disk_usage_fn=_ok_disk_usage,
    )
    assert r3["total_catalog_entries"] == 2
    leaves = {e["leaf_rel"] for e in r3["index"]["entries"]}
    assert leaves == {
        "F1_family/F1_apex_synthesis/CN__moderno/seed_42",
        "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA/CN__continuo/seed_42",
    }


# ---------------------------------------------------------------------------
# 4. SHA256SUMS.txt integrity & tamper detection
# ---------------------------------------------------------------------------


def test_sha256sums_tamper_and_receipt_mismatch_detection(arch: Any, tmp_path: Path) -> None:
    src = tmp_path / "src"
    staging_dir = tmp_path / "archive"
    node_dir = _create_campaign_run_fixture(
        src / "camp" / "dgx",
        node="dgx",
        campaign_id="camp",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_6_DUALPATH",
                "kind": "v12_6",
                "size": "D256",
                "market": "CN",
                "arm": "moderno",
            }
        ],
    )

    arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        do_verify=True,
        disk_usage_fn=_ok_disk_usage,
    )
    leaf = staging_dir / "V12_6_family" / "V12_6_DUALPATH" / "CN__moderno" / "seed_42"
    assert arch.verify_leaf_sha256sums(leaf)["ok"] is True

    # Tamper with config.json inside leaf -> verify_leaf_sha256sums must fail closed
    (leaf / "config.json").write_text('{"tampered": true}\n', encoding="utf-8")
    vres = arch.verify_leaf_sha256sums(leaf)
    assert vres["ok"] is False
    assert any("sha256 mismatch" in err for err in vres["errors"])

    # Corrupt source NPZ vs declared SHA-256 in receipts.jsonl -> staging must fail closed
    pre_npz = next((node_dir / "npz" / "CN").glob("*rec_0.npz"))
    pre_npz.write_bytes(b"CORRUPTED_BYTES")
    with pytest.raises(arch.IntegrityError, match="SHA-256 mismatch"):
        arch.run_archiver(
            staging_dir=tmp_path / "archive_fresh",
            campaign_roots=[src],
            rivals_roots=[],
            colab_pull_dir=tmp_path / ".pull",
            local_only=True,
            disk_usage_fn=_ok_disk_usage,
        )


# ---------------------------------------------------------------------------
# 5. Disk-space guard (`< 25 GiB` floor & `--max-local-gib` cap)
# ---------------------------------------------------------------------------


def test_disk_guard_refuses_below_25_gib_and_enforces_max_local_gib(
    arch: Any, tmp_path: Path
) -> None:
    src = tmp_path / "src"
    staging_dir = tmp_path / "archive_refused"
    _create_campaign_run_fixture(
        src / "camp" / "dgx",
        node="dgx",
        campaign_id="camp",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_7_DFL_SYMP_MOE",
                "kind": "v12_7",
                "size": "SYMP_MOE",
                "market": "CN",
                "arm": "moderno",
            }
        ],
    )

    def _low_disk(_path: Path) -> DiskUsage:
        return DiskUsage(total=1000 * GIB, used=976 * GIB, free=int(24.5 * GIB))

    with pytest.raises(arch.DiskSpaceGuardError, match="25.00 GiB"):
        arch.run_archiver(
            staging_dir=staging_dir,
            campaign_roots=[src],
            rivals_roots=[],
            colab_pull_dir=tmp_path / ".pull",
            local_only=True,
            min_free_gib=25.0,
            disk_usage_fn=_low_disk,
        )
    # Must refuse BEFORE creating staging_dir
    assert not staging_dir.exists()

    # Enforce --max-local-gib on non-hardlinked bytes
    existing_blob = staging_dir / "non_hardlinked_payload.bin"
    existing_blob.parent.mkdir(parents=True, exist_ok=True)
    existing_blob.write_bytes(b"x" * (2 * 1024 * 1024))  # 2 MiB unique file (st_nlink == 1)

    with pytest.raises(arch.DiskSpaceGuardError, match="max-local-gib"):
        arch.check_disk_guard(
            staging_dir=staging_dir,
            min_free_gib=25.0,
            max_local_gib=0.001,  # ~1 MiB cap < 2 MiB existing
            disk_usage_fn=_ok_disk_usage,
        )

    # Hardlinked files (st_nlink > 1) must NOT count against --max-local-gib
    hardlink_dir = tmp_path / "hardlink_only"
    hardlink_dir.mkdir()
    orig = tmp_path / "orig_big.bin"
    orig.write_bytes(b"y" * (4 * 1024 * 1024))  # 4 MiB
    os.link(orig, hardlink_dir / "linked_big.bin")
    guard = arch.check_disk_guard(
        staging_dir=hardlink_dir,
        min_free_gib=25.0,
        max_local_gib=0.001,
        disk_usage_fn=_ok_disk_usage,
    )
    assert guard["ok"] is True
    assert guard["unique_local_gib"] == 0.0


# ---------------------------------------------------------------------------
# 6. Fake rclone Drive pull & incremental copy (NEVER deletes prior models!)
# ---------------------------------------------------------------------------


def _make_fake_rclone(tmp_path: Path, fake_drive_root: Path, log_path: Path) -> Path:
    """Create a fake `rclone` script supporting `lsf` and `copy` against a local directory."""
    script = tmp_path / "fake_rclone.py"
    script.write_text(
        f"""#!{sys.executable}
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

DRIVE_ROOT = Path({str(fake_drive_root)!r})
LOG_PATH = Path({str(log_path)!r})

args = sys.argv[1:]
with open(LOG_PATH, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

def map_remote(spec: str) -> Path:
    if ":" in spec:
        _, rel = spec.split(":", 1)
        return DRIVE_ROOT / rel.lstrip("/")
    return Path(spec)

cmd = args[0]
if cmd == "lsf":
    dirs_only = "--dirs-only" in args
    target = map_remote(args[-1])
    if not target.is_dir():
        sys.exit(1)
    for child in sorted(target.iterdir()):
        if dirs_only and not child.is_dir():
            continue
        print(child.name + ("/" if child.is_dir() else ""))
    sys.exit(0)

if cmd == "copy":
    src = map_remote(args[1])
    dst = map_remote(args[2])
    if not src.exists():
        sys.exit(1)
    includes = []
    files_from = None
    i = 3
    while i < len(args):
        if args[i] == "--include":
            includes.append(args[i + 1].lstrip("/"))
            i += 2
        elif args[i] == "--files-from-raw":
            files_from = Path(args[i + 1])
            i += 2
        else:
            i += 1
    dst.mkdir(parents=True, exist_ok=True)
    if files_from is not None:
        rels = [ln.strip() for ln in files_from.read_text().splitlines() if ln.strip()]
        for rel in rels:
            sp = src / rel
            if sp.is_file():
                dp = dst / rel
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)
        sys.exit(0)
    for dirpath, _, filenames in os.walk(src):
        for fn in filenames:
            sp = Path(dirpath) / fn
            rel = sp.relative_to(src).as_posix()
            if includes and not any(fnmatch.fnmatch(rel, pat) for pat in includes):
                continue
            dp = dst / rel
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)
    sys.exit(0)

sys.exit(2)
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_pull_colab_and_sync_drive_never_deletes_prior_models(arch: Any, tmp_path: Path) -> None:
    fake_drive = tmp_path / "fake_drive"
    rclone_log = tmp_path / "rclone_calls.jsonl"
    fake_rclone = _make_fake_rclone(tmp_path, fake_drive, rclone_log)

    # Seed remote Colab run `v14-4u-20261201/f1` on fake Drive
    remote_f1 = fake_drive / "mars-titan-v14" / "runs" / "v14-4u-20261201" / "f1"
    _create_campaign_run_fixture(
        remote_f1,
        node="f1",
        campaign_id="v14-4u-20261201",
        hardware="rtx_pro_6000",
        sm_tag="sm_120",
        jobs=[
            {
                "model_id": "F1_apex_synthesis",
                "kind": "family",
                "market": "CN",
                "arm": "moderno",
                "ccu_rate": 11.2,
                "ccu_total": 8.4,
            },
            # Failed job on Colab must NOT have its checkpoint pulled or archived
            {
                "model_id": "F1_gauge",
                "kind": "family",
                "market": "US",
                "arm": "moderno",
                "status": "failed",
            },
        ],
        record_colab_prefix="/content/work/runs/v14-4u-20261201/f1",
    )

    # Seed a pre-existing archived model on Drive that is NOT in local staging -> MUST survive!
    prior_drive_file = (
        fake_drive
        / "mars-titan-v14"
        / "final_classified_models"
        / "F2_family"
        / "F2_prior_legacy"
        / "CN__moderno"
        / "seed_42"
        / "legacy.pt"
    )
    _write_bytes(prior_drive_file, b"DO_NOT_DELETE_ME")

    staging_dir = tmp_path / "staging"
    pull_dir = tmp_path / ".colab_pull"
    report = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[],
        rivals_roots=[],
        colab_pull_dir=pull_dir,
        drive_remote="gdrive2:mars-titan-v14",
        colab_nodes=("f1",),
        do_pull_colab=True,
        do_sync_drive=True,
        do_verify=True,
        rclone_bin=str(fake_rclone),
        disk_usage_fn=_ok_disk_usage,
    )

    assert report["ok"] is True
    assert report["total_catalog_entries"] == 1
    assert report["sync_drive"]["synced"] is True

    # Confirm rclone NEVER invoked `sync`, `--delete*`, or `--copy-links`; uses `--skip-links`
    calls = [json.loads(ln) for ln in rclone_log.read_text().splitlines() if ln.strip()]
    assert calls
    for argv in calls:
        assert argv[0] in ("lsf", "copy")
        assert not any("delete" in tok.lower() for tok in argv)
        assert "--copy-links" not in argv
    assert "--skip-links" in report["sync_drive"]["command"]

    # Confirm prior Drive model was NEVER deleted and new F1 model + INDEX arrived on Drive
    assert prior_drive_file.is_file()
    drive_dest = fake_drive / "mars-titan-v14" / "final_classified_models"
    assert (drive_dest / "INDEX.json").is_file()
    assert (drive_dest / "INDEX.md").is_file()
    f1_drive_leaf = drive_dest / "F1_family" / "F1_apex_synthesis" / "CN__moderno" / "seed_42"
    assert (f1_drive_leaf / "swa_model.pt").is_file()
    assert (f1_drive_leaf / "SHA256SUMS.txt").is_file()
    assert not (drive_dest / "F1_family" / "F1_gauge").exists()
    # Confirm large resume blob was NOT pulled into colab_pull_dir
    assert not list(pull_dir.rglob("last_checkpoint.pt"))


def test_cli_flag_guards_and_dry_run_no_mutations(arch: Any, tmp_path: Path) -> None:
    # --local-only cannot be combined with --sync-drive or --pull-colab-runs
    rc = arch.main(
        [
            "--staging-dir",
            str(tmp_path / "st"),
            "--no-default-sources",
            "--local-only",
            "--sync-drive",
        ]
    )
    assert rc == 2

    # --dry-run with --sync-drive --pull-colab-runs --run-44metrics writes ZERO files
    staging_dir = tmp_path / "dry_staging"
    report = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".dry_pull",
        dry_run=True,
        do_pull_colab=True,
        do_sync_drive=True,
        do_run_44metrics=True,
        disk_usage_fn=_ok_disk_usage,
    )
    assert report["dry_run"] is True
    assert report["pull_colab"]["dry_run"] is True
    assert report["sync_drive"]["dry_run"] is True
    assert report["metrics44"]["dry_run"] is True
    assert not staging_dir.exists()


# ---------------------------------------------------------------------------
# 7. Read-only live DGX `--dry-run` verification (against real completed jobs)
# ---------------------------------------------------------------------------


def test_dry_run_against_real_live_dgx_completed_jobs(arch: Any, tmp_path: Path) -> None:
    live_receipts = arch.DEFAULT_DGX_CAMPAIGN_ROOT / "v14-dgx-companion" / "dgx" / "receipts.jsonl"
    if not live_receipts.is_file():
        pytest.skip("Live DGX campaign state not present on this machine")

    staging_dir = tmp_path / "live_dry_run_staging"
    report = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[arch.DEFAULT_DGX_CAMPAIGN_ROOT],
        rivals_roots=[arch.DEFAULT_RIVALS_ROOT],
        colab_pull_dir=tmp_path / ".live_pull",
        dry_run=True,
        local_only=True,
    )
    assert report["ok"] is True
    assert report["dry_run"] is True
    assert not staging_dir.exists()

    entries_by_leaf = {e["leaf_rel"]: e for e in report["index"]["entries"]}
    for expected_leaf in (
        "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA/CN__moderno/seed_42",
        "V12_5_family/V12_5_SYMPLECTIC_FISHER_MCJEPA/CN__continuo/seed_42",
    ):
        assert expected_leaf in entries_by_leaf
        e = entries_by_leaf[expected_leaf]
        assert e["source"] == "dgx"
        assert e["checkpoint_present"] is True
        assert e["config_present"] is True
        assert e["pre_npz_present"] is True
        assert e["post_npz_present"] is True
        assert e["telemetry_files_count"] > 0
        assert e["kernel_decision_file"] == "kernel_decision_sm_121.json"
        assert e["sha256_verified"] is True
        assert e["metrics_pre"].get("oos_rank_ic") is not None
        assert e["metrics_post"].get("oos_rank_ic") is not None
        assert "oos_f1_pos" in e["metrics_delta"]


# ---------------------------------------------------------------------------
# 8. Adversarial security, holdout_2024 seal, telemetry copy & completeness
# ---------------------------------------------------------------------------


def test_adversarial_path_traversal_absolute_and_symlink_escapes(arch: Any, tmp_path: Path) -> None:
    node_dir = tmp_path / "colab_pull" / "v14" / "f1"
    node_dir.mkdir(parents=True)
    (node_dir / "checkpoints").mkdir()
    (node_dir / "logs").mkdir()

    # Outside host file that a malicious Colab receipt attempts to exfiltrate
    outside_file = tmp_path / "outside_host_data.txt"
    outside_file.write_text("PRIVATE_HOST_CONTENTS\n", encoding="utf-8")

    # 1. Direct absolute host path outside node_dir -> must NOT resolve
    assert arch.resolve_artifact_path(outside_file, node_dir) is None
    assert arch._resolve_rival_path(outside_file, root=tmp_path / "rivals", market="CN") is None

    # 2. Parent traversal `..` inside Colab rebased path -> must NOT resolve
    assert (
        arch.resolve_artifact_path(
            "/content/work/runs/v14/f1/checkpoints/../../../../outside_host_data.txt",
            node_dir,
        )
        is None
    )
    assert (
        arch._extract_node_relative_path(
            "/content/work/runs/v14/f1/checkpoints/../../outside_host_data.txt"
        )
        is None
    )
    assert arch._extract_node_relative_path("/content/work/runs/v14/f1/checkpoints/a\nb.pt") is None

    # 3. Symlink file and symlink parent dir inside node_dir -> rejected by confinement & staging
    sym_ckpt = node_dir / "checkpoints" / "evil_escape.pt"
    os.symlink(outside_file, sym_ckpt)
    assert arch.resolve_artifact_path(sym_ckpt, node_dir) is None

    sym_dir = node_dir / "logs" / "escaped_dir"
    os.symlink(tmp_path, sym_dir)
    assert arch.resolve_artifact_path(sym_dir / "outside_host_data.txt", node_dir) is None

    with pytest.raises(arch.IntegrityError, match="symlink"):
        arch.stage_file_incremental(sym_ckpt, tmp_path / "dst" / "evil_escape.pt")

    # 4. Malicious SHA256SUMS.txt with traversal / absolute path / symlink in leaf -> fails closed
    leaf = tmp_path / "leaf"
    leaf.mkdir()
    good = leaf / "ok.txt"
    good.write_bytes(b"ok")
    os.symlink(outside_file, leaf / "sneaky_link.txt")
    outside_hash = _sha256_bytes(outside_file.read_bytes())
    (leaf / "SHA256SUMS.txt").write_text(
        f"{_sha256_bytes(b'ok')}  ok.txt\n"
        f"{outside_hash}  ../outside_host_data.txt\n"
        f"{outside_hash}  {outside_file}\n"
        f"{outside_hash}  sneaky_link.txt\n",
        encoding="utf-8",
    )
    vres = arch.verify_leaf_sha256sums(leaf)
    assert vres["ok"] is False
    assert any("unsafe relative path" in err for err in vres["errors"])
    assert any("symlink" in err for err in vres["errors"])

    # 5. Malicious remote campaign_id or node with `..` in pull_colab_runs -> fails closed
    with pytest.raises(arch.IntegrityError, match="unsafe campaign id"):
        arch.pull_colab_runs(
            drive_remote="gdrive2:mars-titan-v14",
            runs_subdir="runs",
            colab_pull_dir=tmp_path / ".pull",
            nodes=("f1",),
            campaign_id="../escape",
            rclone_bin="rclone",
            dry_run=True,
            staging_dir=tmp_path / "st",
            min_free_gib=25.0,
            max_local_gib=50.0,
            disk_usage_fn=_ok_disk_usage,
        )


def test_fail_closed_holdout_2024_and_credential_rejection(arch: Any, tmp_path: Path) -> None:
    node_dir = tmp_path / "camp" / "f1"
    node_dir.mkdir(parents=True)

    # Credential paths (rclone.conf, .env, client_secret.json, /etc/passwd) -> fail closed
    for bad_cred in (
        "/home/gpic/.config/rclone/rclone.conf",
        "/content/v13_rclone.conf",
        "/content/work/.env",
        "/content/work/runs/f1/checkpoints/client_secret.json",
        "/etc/passwd",
    ):
        with pytest.raises(arch.IntegrityError, match="SECURITY VIOLATION"):
            arch.resolve_artifact_path(bad_cred, node_dir)
        with pytest.raises(arch.IntegrityError, match="SECURITY VIOLATION"):
            arch._extract_node_relative_path(bad_cred)

    # Legitimate Kronos_Tokenizer name must NOT trigger credential false-positive
    assert arch._is_forbidden_credential_path("Kronos_Tokenizer_base.pt") is False

    # holdout_2024 in ANY path, root, receipt, or --files-from-raw -> fail closed
    with pytest.raises(arch.IntegrityError, match="holdout_2024"):
        arch.run_archiver(
            staging_dir=tmp_path / "staging",
            campaign_roots=[tmp_path / "dataset_v11_holdout_2024_moderno"],
            rivals_roots=[],
            colab_pull_dir=tmp_path / ".pull",
            local_only=True,
            disk_usage_fn=_ok_disk_usage,
        )

    with pytest.raises(arch.IntegrityError, match="holdout_2024"):
        arch.resolve_artifact_path(
            "/content/work/runs/f1/npz/CN/model__HOLDOUT_2024__s42.npz", node_dir
        )

    bad_receipts = node_dir / "receipts.jsonl"
    bad_receipts.write_text(
        json.dumps(
            {
                "status": "done",
                "job_id": "f1__F1_apex_synthesis__CN__moderno__s42",
                "npz": {
                    "pre": {"path": "/content/work/runs/f1/npz/CN/holdout_2024_leak.npz"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(arch.IntegrityError, match="holdout_2024"):
        arch._collect_remote_files_for_completed_receipts(bad_receipts)


def test_telemetry_shards_are_copied_not_hardlinked_preserving_sha256(
    arch: Any, tmp_path: Path
) -> None:
    src = tmp_path / "src"
    staging_dir = tmp_path / "archive"
    node_dir = _create_campaign_run_fixture(
        src / "camp" / "dgx",
        node="dgx",
        campaign_id="camp",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_5_SYMPLECTIC_FISHER_MCJEPA",
                "kind": "v12_5",
                "size": "S_17M",
                "market": "CN",
                "arm": "moderno",
                "seed": 42,
            }
        ],
    )

    arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        do_verify=True,
        disk_usage_fn=_ok_disk_usage,
    )

    leaf = (
        staging_dir / "V12_5_family" / "V12_5_SYMPLECTIC_FISHER_MCJEPA" / "CN__moderno" / "seed_42"
    )
    # Immutable checkpoint IS hardlinked (0 extra bytes)
    src_ckpt = next((node_dir / "checkpoints").glob("*.best.pt"))
    dst_ckpt = leaf / src_ckpt.name
    assert os.path.samefile(src_ckpt, dst_ckpt)
    assert dst_ckpt.stat().st_nlink >= 2

    # Shared rotating telemetry shards MUST be copied (st_nlink == 1), NOT hardlinked!
    src_steps = node_dir / "telemetry" / "steps-w0-000000.jsonl.gz"
    dst_steps = leaf / "telemetry" / "steps-w0-000000.jsonl.gz"
    assert dst_steps.is_file()
    assert not os.path.samefile(src_steps, dst_steps)
    assert dst_steps.stat().st_nlink == 1

    # Simulate a subsequent job appending to the active source shard -> sealed leaf stays intact!
    with gzip.open(src_steps, "at", encoding="utf-8") as gz:
        gz.write(json.dumps({"kind": "step", "job_id": "later_job", "ts": 1_796_099_999.0}) + "\n")
    assert arch.verify_leaf_sha256sums(leaf)["ok"] is True


def test_family_swa_and_best_pair_v12_7_records_telemetry_and_rclone_fallback(
    arch: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    staging_dir = tmp_path / "archive"

    # 1. Family job with BOTH swa_model.pt AND best_model.pt in artifact run_dir
    f1_node = _create_campaign_run_fixture(
        src / "camp" / "f1",
        node="f1",
        campaign_id="camp",
        hardware="rtx_pro_6000",
        sm_tag="sm_120",
        jobs=[
            {
                "model_id": "F1_apex_synthesis",
                "kind": "family",
                "market": "CN",
                "arm": "moderno",
                "ckpt_name": "swa_model.pt",
            }
        ],
        record_colab_prefix="/content/work/runs/camp/f1",
    )
    f1_run_dir = (
        f1_node
        / "checkpoints"
        / "f1__F1_apex_synthesis__CN__moderno__s42"
        / "f1__F1_apex_synthesis__CN__moderno__s42__rec_0"
    )
    _write_bytes(f1_run_dir / "best_model.pt", b"BEST_WEIGHTS_SIBLING")

    # Confirm Colab pull manifest requests BOTH swa_model.pt AND best_model.pt
    f1_remote_files = arch._collect_remote_files_for_completed_receipts(f1_node / "receipts.jsonl")
    assert any(p.endswith("/swa_model.pt") for p in f1_remote_files)
    assert any(p.endswith("/best_model.pt") for p in f1_remote_files)

    # 2. V12.7 job with records/{rid}.json and uncompressed telemetry/{rid}.jsonl
    v127_rid = "v12_7__PARETO_APEX__CN__moderno__s42"
    dgx_node = _create_campaign_run_fixture(
        src / "camp_dgx" / "dgx",
        node="dgx",
        campaign_id="camp_dgx",
        hardware="dgx_gb10",
        sm_tag="sm_121",
        jobs=[
            {
                "model_id": "V12_7_DFL_PARETO_APEX",
                "kind": "v12_7",
                "size": "PARETO_APEX",
                "market": "CN",
                "arm": "moderno",
                "record_id": v127_rid,
            }
        ],
    )
    (dgx_node / "records").mkdir(parents=True, exist_ok=True)
    (dgx_node / "records" / f"{v127_rid}.json").write_text(
        json.dumps({"record_id": v127_rid, "dfl_arch": "PARETO_APEX", "sharpe_lambda": 0.25}),
        encoding="utf-8",
    )
    (dgx_node / "telemetry" / f"{v127_rid}.jsonl").write_text(
        json.dumps({"epoch": 1, "dfl_loss": 0.123}) + "\n", encoding="utf-8"
    )

    v127_remote = arch._collect_remote_files_for_completed_receipts(dgx_node / "receipts.jsonl")
    assert f"records/{v127_rid}.json" in v127_remote
    assert f"telemetry/{v127_rid}.jsonl" in v127_remote

    # Confirm pull_colab_runs metadata pass includes /records/*.json and /telemetry/*.jsonl
    dry_pull = arch.pull_colab_runs(
        drive_remote="gdrive2:mars-titan-v14",
        runs_subdir="runs",
        colab_pull_dir=tmp_path / ".pull",
        nodes=("f3",),
        campaign_id="v14-4u-20261201",
        rclone_bin="rclone",
        dry_run=True,
        staging_dir=staging_dir,
        min_free_gib=25.0,
        max_local_gib=50.0,
        disk_usage_fn=_ok_disk_usage,
    )
    meta_cmd = dry_pull["planned_commands"][0]
    assert "/records/*.json" in meta_cmd
    assert "/telemetry/*.jsonl" in meta_cmd

    report = arch.run_archiver(
        staging_dir=staging_dir,
        campaign_roots=[src],
        rivals_roots=[],
        colab_pull_dir=tmp_path / ".pull",
        local_only=True,
        do_verify=True,
        disk_usage_fn=_ok_disk_usage,
    )
    assert report["ok"] is True

    # Family leaf archived BOTH swa_model.pt AND best_model.pt
    f1_leaf = staging_dir / "F1_family" / "F1_apex_synthesis" / "CN__moderno" / "seed_42"
    assert (f1_leaf / "swa_model.pt").is_file()
    assert (f1_leaf / "best_model.pt").is_file()
    assert arch.verify_leaf_sha256sums(f1_leaf)["ok"] is True

    # V12.7 leaf merged records/{rid}.json into config.json & copied telemetry/{rid}.jsonl
    v127_leaf = staging_dir / "V12_7_family" / "V12_7_DFL_PARETO_APEX" / "CN__moderno" / "seed_42"
    v127_cfg = json.loads((v127_leaf / "config.json").read_text())
    assert v127_cfg["dfl_arch"] == "PARETO_APEX"
    assert v127_cfg["sharpe_lambda"] == pytest.approx(0.25)
    dst_v127_tel = v127_leaf / "telemetry" / f"{v127_rid}.jsonl"
    assert dst_v127_tel.is_file()
    assert dst_v127_tel.stat().st_nlink == 1
    assert arch.verify_leaf_sha256sums(v127_leaf)["ok"] is True

    # 3. Verify systemd `rclone` PATH fallback
    monkeypatch.setattr(arch.shutil, "which", lambda _name: None)
    fallback_bin = arch.default_rclone_bin()
    assert fallback_bin in ("/home/gpic/.local/bin/rclone", "rclone")

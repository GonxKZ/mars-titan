"""Command line of the single V13 campaign launcher (CPU only, synthetic jobs)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "run_family_campaign_v13_fp32.py"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")])
    return env


def _run(args: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_env(),
        cwd=str(REPO_ROOT),
        check=False,
    )


def _base(tmp_path: Path, node: str) -> list[str]:
    return [
        "--node",
        node,
        "--hardware",
        "rtx_pro_6000",
        "--data-root",
        str(tmp_path / "data"),
        "--out-root",
        str(tmp_path / "out"),
        "--campaign-id",
        "c1",
        "--relay-hours",
        "22.5",
    ]


def _synthetic_queue(tmp_path: Path, n: int = 4) -> Path:
    spec = {
        "seed": 42,
        "extra_seeds": [],
        "models": [
            {
                "kind": "synthetic",
                "model_id": f"SYN{i}",
                "params": {"epochs": 2, "steps_per_epoch": 3},
                "markets": ["CN"],
                "arms": ["moderno"],
            }
            for i in range(n)
        ],
    }
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_help_lists_the_agreed_interface() -> None:
    out = _run(["--help"])
    assert out.returncode == 0, out.stderr
    for flag in (
        "--node",
        "--hardware",
        "--data-root",
        "--out-root",
        "--campaign-id",
        "--relay-hours",
        "--workers",
        "--ccu-rate",
        "--ccu-budget",
        "--dry-run",
        "--only",
        "--max-job-hours",
    ):
        assert flag in out.stdout, flag
    for choice in ("f1", "f2", "f3", "f4", "f5", "dgx", "rtx_pro_6000", "dgx_gb10"):
        assert choice in out.stdout, choice


def test_dry_run_plans_the_node_and_runs_synthetic_jobs_in_a_side_directory(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13.launcher import main

    code = main([*_base(tmp_path, "f3"), "--dry-run", "--only", "V12_5", "--dry-run-jobs", "2"])
    assert code == 0
    node_dir = tmp_path / "out" / "c1" / "f3"
    assert not (node_dir / "receipts.jsonl").exists()  # the real campaign is untouched
    assert not (node_dir / "queue").exists()
    dry = node_dir / "dry_run"
    status = json.loads((dry / "status.json").read_text(encoding="utf-8"))
    assert (
        status["dry_run"] is True
        and status["node"] == "f3"
        and status["hardware"] == "rtx_pro_6000"
    )
    assert status["queue"]["total"] == len(status["plan"]) > 2
    assert all("V12_5" in job["job_id"] for job in status["plan"])
    assert [job["tier"] for job in status["plan"]] == sorted(j["tier"] for j in status["plan"])
    assert status["queue"]["counts"]["done"] == 2
    assert {check["name"] for check in status["preflight"]} >= {
        "run_super_champion_trial",
        "train_one_v12_5",
        "session_store_v13",
    }
    receipts = (dry / "receipts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(receipts) == 2 and all(json.loads(r)["dry_run"] is True for r in receipts)
    assert (
        (dry / "telemetry").is_dir() and (dry / "checkpoints").is_dir() and (dry / "npz").is_dir()
    )


def test_two_worker_processes_share_the_queue_and_write_status(tmp_path: Path) -> None:
    queue_file = _synthetic_queue(tmp_path, n=5)
    out = _run(
        [
            *_base(tmp_path, "dgx"),
            "--workers",
            "2",
            "--queue-file",
            str(queue_file),
            "--ccu-rate",
            "13.08",
            "--ccu-budget",
            "100",
            "--status-interval",
            "1",
        ]
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    node_dir = tmp_path / "out" / "c1" / "dgx"
    for name in ("status.json", "receipts.jsonl", "telemetry", "checkpoints", "npz"):
        assert (node_dir / name).exists(), name
    receipts = [
        json.loads(line)
        for line in (node_dir / "receipts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(r["job"]["model_id"] for r in receipts) == [f"SYN{i}" for i in range(5)]
    assert all(r["status"] == "done" and r["epochs_run"] == 2 for r in receipts)
    assert {r["worker"] for r in receipts} <= {"w0", "w1"}
    status = json.loads((node_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "campaign_complete" and status["queue"]["counts"] == {"done": 5}
    assert status["workers_requested"] == 2 and len(status["workers"]) == 2
    assert status["budget"]["ccu_rate"] == pytest.approx(13.08)
    assert 0.0 <= status["budget"]["ccu_total"] < 100.0
    ledger = json.loads((node_dir / "ccu_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["sessions"]) == 1

    again = _run(
        [*_base(tmp_path, "dgx"), "--queue-file", str(queue_file), "--status-interval", "1"]
    )
    assert again.returncode == 0, again.stderr[-2000:]
    lines = (node_dir / "receipts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5  # nothing is repeated on a relaunch
    ledger = json.loads((node_dir / "ccu_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["sessions"]) == 2


def test_dgx_defaults_to_one_worker_and_needs_a_queue_file(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13.launcher import parse_args, resolve_workers

    ns = parse_args(
        [*_base(tmp_path, "dgx")[:2], "--hardware", "dgx_gb10", *_base(tmp_path, "dgx")[4:]]
    )
    assert resolve_workers(ns) == 1
    ns_colab = parse_args(_base(tmp_path, "f1"))
    assert resolve_workers(ns_colab) >= 1
    assert resolve_workers(parse_args([*_base(tmp_path, "f1"), "--workers", "3"])) == 3
    out = _run(_base(tmp_path, "dgx"))
    assert out.returncode != 0
    assert "queue" in (out.stderr + out.stdout).lower()


def test_the_sealed_holdout_is_refused_before_anything_is_created(tmp_path: Path) -> None:
    args = _base(tmp_path, "f1")
    args[args.index("--data-root") + 1] = str(tmp_path / "holdout_2024" / "x")
    out = _run([*args, "--dry-run"])
    assert out.returncode != 0
    assert "holdout_2024" in out.stderr + out.stdout
    assert not (tmp_path / "out").exists()


def test_lr_ab_flag_plans_two_arms_and_the_default_policy_is_spec(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13.launcher import build_knobs, parse_args, plan_jobs
    from mars_titan.training.campaign_v13.worker import DEFAULT_KNOBS

    assert DEFAULT_KNOBS["lr_policy"] == "spec" and DEFAULT_KNOBS["kernel_policy"] == "measured"
    assert (
        DEFAULT_KNOBS["allow_kernel_fallback"] is False and DEFAULT_KNOBS["blocks"] == "verificados"
    )
    ns = parse_args([*_base(tmp_path, "f3"), "--lr-ab", "F3_apex_synthesis", "--lr-ab-epochs", "2"])
    jobs = plan_jobs(ns)
    assert [job.params["lr_policy"] for job in jobs] == ["spec", "dgx10h"]
    assert {job.params["stop_after_epochs"] for job in jobs} == {2}
    assert {(job.market, job.arm) for job in jobs} == {("CN", "moderno")}
    flags = [
        "--blocks",
        "crypto_context,quant40",
        "--allow-kernel-fallback",
        "--kernel-policy",
        "always",
        "--knob",
        "gpu_preload_max_fraction=0",
        "--lr-policy",
        "dgx10h",
    ]
    knobs = build_knobs(parse_args([*_base(tmp_path, "f1"), *flags]), None)
    assert knobs["blocks"] == "crypto_context,quant40" and knobs["allow_kernel_fallback"] is True
    assert knobs["kernel_policy"] == "always" and knobs["gpu_preload_max_fraction"] == 0
    assert knobs["lr_policy"] == "dgx10h"
    out = _run([*_base(tmp_path, "f1"), "--dry-run", "--knob", "no_such_knob=1"])
    assert out.returncode != 0 and "no_such_knob" in out.stderr


def test_a_real_launch_without_any_session_store_stops_before_spawning_workers(
    tmp_path: Path,
) -> None:
    out = _run([*_base(tmp_path, "f1"), "--allow-cpu", "--only", "F1_apex_synthesis__CN"])
    assert out.returncode == 2
    assert "session store" in out.stderr and "CN/modern" in out.stderr
    assert not (tmp_path / "out" / "c1" / "f1" / "queue").exists()


def test_kernel_table_shapes_follow_the_planned_jobs_and_the_store(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13 import jobs as J
    from mars_titan.training.campaign_v13 import launcher as L
    from mars_titan.training.campaign_v13.worker import DEFAULT_KNOBS, market_rows

    data = tmp_path / "data"
    for market, rows in (("CN", 810), ("US", 4158)):
        folder = data / "store" / market / "modern"
        folder.mkdir(parents=True)
        sessions = [[0, 0, 400, 19000], [0, 400, 400 + rows, 19719]]
        (folder / "manifest.json").write_text(json.dumps({"sessions": sessions}), encoding="utf-8")
    assert (market_rows(data, "CN"), market_rows(data, "US")) == (810, 4158)
    assert market_rows(tmp_path / "nowhere", "US") == 4158  # nominal when no store is there

    widths = [256, 384, 512, 640, 768, 1024, 1280, 1536, 2048]
    shapes = L.planned_kernel_shapes(J.build_node_queue("f3"), DEFAULT_KNOBS, str(data))
    assert shapes == [(810, w) for w in widths] + [(4158, w) for w in widths]
    # One market, one explicit width: only what those jobs can use (and their smaller steps).
    ab = J.lr_policy_ab_queue("f5", "F5_apex_synthesis", hidden_dim=512)
    assert L.planned_kernel_shapes(ab, DEFAULT_KNOBS, str(data)) == [
        (810, 256),
        (810, 384),
        (810, 512),
    ]
    capped = L.planned_kernel_shapes(ab, dict(DEFAULT_KNOBS, max_width=384), str(data))
    assert capped == [(810, 256), (810, 384)]
    by_kind = {job.kind: job for job in J.build_node_queue("f3")}
    assert L.job_widths(by_kind[J.KIND_V12_5], DEFAULT_KNOBS) == {384}
    assert L.job_widths(by_kind[J.KIND_V12_5_LADDER], DEFAULT_KNOBS) == {384, 768, 1536, 2048}
    assert L.job_widths(by_kind[J.KIND_V12_6], DEFAULT_KNOBS) == {256}
    assert L.job_widths(by_kind[J.KIND_V12_7], DEFAULT_KNOBS) == {384}
    # A dry run gates its synthetic stand-ins at D = 512 whatever the model.
    v127 = [job for job in J.build_node_queue("f3") if job.kind == J.KIND_V12_7][:1]
    assert v127[0].market == "CN"
    assert L.planned_kernel_shapes(v127, DEFAULT_KNOBS, str(data), dry_run=True) == [
        (810, 384),
        (810, 512),
    ]


def test_a_failed_kernel_measurement_stops_the_launch_before_any_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mars_titan.training.campaign_v13 import launcher as L

    args = [
        *_base(tmp_path, "dgx"),
        "--queue-file",
        str(_synthetic_queue(tmp_path, 1)),
        "--workers",
        "1",
        "--status-interval",
        "0.2",
        "--host-interval",
        "0.2",
    ]
    monkeypatch.setattr(L, "_cuda_available", lambda: True)  # the launcher sees a GPU ...
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # ... the measuring process finds none
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")])
    )
    node = tmp_path / "out" / "c1" / "dgx"
    # A launch that selects no job has nothing to gate and measures nothing.
    assert L.main([*args, "--only", "no-such-job", "--campaign-id", "c0"]) == 0
    assert not (tmp_path / "out" / "c0" / "dgx" / "kernels" / "decision_request.json").exists()
    assert L.main(args) == 2
    err = capsys.readouterr().err
    assert "kernel measurement exited with 3" in err and "no worker was started" in err
    assert not (node / "workers").exists() and not (node / "status.json").exists()
    log = (node / "logs" / "kernel-decision.log").read_text(encoding="utf-8")
    assert "no CUDA device in the measuring process" in log
    request = json.loads((node / "kernels" / "decision_request.json").read_text(encoding="utf-8"))
    assert request["shapes"] == [[810, 512]] and request["remeasure"] is False
    # Accepted explicitly, the campaign runs and every worker gates the kernels by itself.
    assert L.main([*args, "--allow-kernel-fallback", "--remeasure-kernels"]) == 0
    status = json.loads((node / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "campaign_complete" and status["kernel_decision"] is None
    assert status["queue"]["counts"] == {"done": 1}
    request = json.loads((node / "kernels" / "decision_request.json").read_text(encoding="utf-8"))
    assert request["remeasure"] is True


def test_a_node_where_every_job_failed_is_not_reported_as_complete() -> None:
    from mars_titan.training.campaign_v13.launcher import final_state

    def state(**kw: Any) -> str:
        base: dict[str, Any] = dict(open_jobs=0, crashed=False, stopping=False, counts={})
        base.update(kw)
        return final_state(**base)

    assert state(counts={"done": 5}) == "campaign_complete"
    assert state(counts={"done": 4, "failed": 1}) == "campaign_complete"  # listed in the counts
    # Seen on a rehearsal with the wrong GPU (2026-11-30): the kernel gate refused all 17 jobs
    # and the node was reported as complete. Nothing trained means the node is broken.
    assert state(counts={"failed": 17}) == "all_jobs_failed"
    assert state(open_jobs=3, stopping=True, counts={"paused": 3}) == "relay_complete"
    assert state(open_jobs=3, crashed=True, counts={"failed": 2}) == "workers_failed"
    assert state(open_jobs=2, counts={"pending": 2}) == "stopped_with_open_jobs"
    bootstrap = (REPO_ROOT / "scripts" / "colab_g4_bootstrap_v13.sh").read_text(encoding="utf-8")
    assert '"all_jobs_failed": "failed"' in bootstrap  # the watcher sees a failure, not an end


def test_ladder_sizes_can_leave_out_the_rung_that_does_not_fit(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13 import jobs as J
    from mars_titan.training.campaign_v13 import launcher as L

    f3 = _base(tmp_path, "f3")
    up_to_4b = "S_17M,M_135M,L_1_1B,XL_4B"
    plain = L.plan_jobs(L.parse_args(f3))
    limited = L.plan_jobs(L.parse_args([*f3, "--ladder-sizes", up_to_4b]))
    assert [job.job_id for job in limited] == [job.job_id for job in plain]
    ladders = [job for job in limited if job.kind == J.KIND_V12_5_LADDER]
    assert ladders and all(job.params["sizes"] == up_to_4b.split(",") for job in ladders)
    assert all(job.exclusive for job in ladders)
    for before, after in zip(plain, limited, strict=True):
        if before.kind != J.KIND_V12_5_LADDER:
            assert after == before  # nothing else changes
        else:
            assert before.params["sizes"] == list(J.V12_5_SCALE_LADDER)  # 7.27 B stays defined
            assert {k: v for k, v in after.params.items() if k != "sizes"} == {
                k: v for k, v in before.params.items() if k != "sizes"
            }
    # The order of the ladder is kept whatever the order of the flag.
    shuffled = L.plan_jobs(L.parse_args([*f3, "--ladder-sizes", "XL_4B,S_17M"]))
    assert [j.params["sizes"] for j in shuffled if j.kind == J.KIND_V12_5_LADDER][0] == [
        "S_17M",
        "XL_4B",
    ]
    for bad in ("XXXL_70B", "S_17M,S_17M"):
        with pytest.raises(ValueError, match="ladder-sizes"):
            L.plan_jobs(L.parse_args([*f3, "--ladder-sizes", bad]))


def test_hosted_nodes_and_skipped_jobs_shape_the_plan(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13 import launcher as L

    f3 = _base(tmp_path, "f3")
    plain = L.plan_jobs(L.parse_args(f3))
    ladder = [job.job_id for job in plain if "V12_5_SCALE_LADDER" in job.job_id]
    assert ladder  # the size ladder is part of the f3 queue
    # The main f3 session leaves the ladder to its own GPU; that session takes only one arm.
    without = L.plan_jobs(L.parse_args([*f3, "--skip", "V12_5_SCALE_LADDER"]))
    assert [job.job_id for job in without] == [
        job.job_id for job in plain if job.job_id not in ladder
    ]
    alone = L.parse_args([*f3, "--only", "V12_5_SCALE_LADDER__CN__moderno__s42"])
    assert [job.job_id for job in L.filter_only(L.plan_jobs(alone), alone.only)] == [
        "f3__V12_5_SCALE_LADDER__CN__moderno__s42"
    ]
    # One GPU hosting two families: both queues, tiers kept, ids untouched.
    both = L.plan_jobs(L.parse_args([*f3, "--extra-nodes", "f4", "--skip", "V12_5_SCALE_LADDER"]))
    f4 = L.plan_jobs(L.parse_args(_base(tmp_path, "f4")))
    assert sorted(job.job_id for job in both) == sorted(
        [job.job_id for job in without] + [job.job_id for job in f4]
    )
    assert [job.tier for job in both] == sorted(job.tier for job in both)
    assert {job.node for job in both[:8]} == {"f3", "f4"}
    # Skipping a job that another one waits for is refused instead of deadlocking the queue.
    with pytest.raises(ValueError, match="needed by"):
        L.plan_jobs(L.parse_args([*f3, "--skip", "f3__F3_apex_synthesis__CN__moderno__s42"]))
    with pytest.raises(ValueError):
        L.plan_jobs(L.parse_args([*f3, "--extra-nodes", "f3"]))


def test_block_ablation_flags_plan_a_baseline_and_one_job_per_block(tmp_path: Path) -> None:
    from mars_titan.training.campaign_v13 import launcher as L

    common = _base(tmp_path, "f5")
    flags = ["--ablate-blocks", "F5_apex_synthesis", "--ablate-list", "flows,macro"]
    base = L.plan_jobs(L.parse_args(common))
    planned = L.plan_jobs(L.parse_args([*common, *flags]))
    assert [job.job_id for job in planned[: len(base)]] == [job.job_id for job in base]
    extra = planned[len(base) :]
    assert [job.model_id for job in extra] == [
        "F5_apex_synthesis__NO_flows",
        "F5_apex_synthesis__NO_macro",
    ]
    # The baseline is the champion job the node already has: it is not planned twice.
    assert all(job.params["after"] == base[0].job_id and job.tier == 4 for job in extra)
    assert [job.order for job in planned] == list(range(len(planned)))

    only = L.plan_jobs(
        L.parse_args(
            [
                *common,
                *flags,
                "--ablate-only",
                "--ablate-market",
                "US",
                "--ablate-arm",
                "continuo",
                "--ablate-tier",
                "0",
            ]
        )
    )
    assert [job.job_id for job in only] == [
        "f5__F5_apex_synthesis__US__continuo__s42",
        "f5__F5_apex_synthesis__NO_flows__US__continuo__s42",
        "f5__F5_apex_synthesis__NO_macro__US__continuo__s42",
    ]
    assert {job.tier for job in only} == {0}

    # Without --ablate-list the blocks are the ones of --blocks.
    named = L.plan_jobs(
        L.parse_args(
            [*common, "--blocks", "flows", "--ablate-blocks", "F5_apex_synthesis", "--ablate-only"]
        )
    )
    assert [job.model_id for job in named] == ["F5_apex_synthesis", "F5_apex_synthesis__NO_flows"]
    marker = tmp_path / "data" / "blocks" / "CN" / "liquidity" / "VERIFIED.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"ok": True}), encoding="utf-8")
    verified = L.plan_jobs(
        L.parse_args([*common, "--ablate-blocks", "F5_apex_synthesis", "--ablate-only"])
    )
    assert [job.model_id for job in verified][1:] == ["F5_apex_synthesis__NO_liquidity"]
    # Nothing to ablate is an error, not an empty tier.
    with pytest.raises(ValueError, match="no feature block"):
        L.plan_jobs(
            L.parse_args([*common, "--blocks", "ninguno", "--ablate-blocks", "F5_apex_synthesis"])
        )
    with pytest.raises(ValueError, match="--ablate-blocks"):
        L.plan_jobs(L.parse_args([*common, "--ablate-only"]))
    done = _run([*common, "--blocks", "ninguno", "--ablate-blocks", "F5_apex_synthesis"])
    assert done.returncode == 2 and "no feature block" in done.stderr
    helped = _run(["--help"]).stdout
    for flag in ("--remeasure-kernels", "--ablate-blocks", "--ablate-list", "--ablate-only"):
        assert flag in helped


def test_the_launcher_hands_its_kernel_table_to_every_worker_and_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch

    from mars_titan.training.campaign_v13 import kernel_gate as KG
    from mars_titan.training.campaign_v13 import launcher as L
    from mars_titan.training.campaign_v13.worker import WorkerConfig, ensure_kernel_decision

    real_popen = subprocess.Popen
    requests: list[list[tuple[int, int]]] = []

    class MeasuringProcess:
        """Stands for the measuring process on a GPU: it writes the table and ends with 0."""

        def __init__(self, request_path: str) -> None:
            raw = json.loads(Path(request_path).read_text(encoding="utf-8"))
            shapes = [(int(n), int(d)) for n, d in raw["shapes"]]
            requests.append(shapes)
            ensure_kernel_decision(
                WorkerConfig.from_dict(raw["config"]),
                shapes,
                remeasure=bool(raw["remeasure"]),
                runtime=(torch.device("cpu"), None, {}),
                on_gpu=True,
                contention=lambda **_kw: dict(
                    exclusive=True, other_compute_processes=[], utilization_gpu_pct=0.0
                ),
                log=lambda _line: None,
            )

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

    def popen(cmd: list[str], *args: object, **kwargs: object) -> object:
        if L.KERNEL_FLAG in cmd:
            return MeasuringProcess(cmd[cmd.index(L.KERNEL_FLAG) + 1])
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(L, "_cuda_available", lambda: True)
    monkeypatch.setattr(L.subprocess, "Popen", popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")])
    )
    args = [
        *_base(tmp_path, "dgx"),
        "--queue-file",
        str(_synthetic_queue(tmp_path, 2)),
        "--workers",
        "2",
        "--status-interval",
        "0.2",
        "--host-interval",
        "0.2",
    ]
    node = tmp_path / "out" / "c1" / "dgx"
    assert L.main(args) == 0
    out = capsys.readouterr().out
    assert "[V13][KERNELS] table" in out and "shapes (N x D): 810x512" in out
    decision = json.loads((node / "kernels" / "decision.json").read_text(encoding="utf-8"))
    assert [(row["n"], row["d"]) for row in decision["rows"]] == [(810, 512)]
    assert requests == [[(810, 512)]]
    status = json.loads((node / "status.json").read_text(encoding="utf-8"))
    view = status["kernel_decision"]
    assert status["state"] == "campaign_complete" and view["shapes"] == [[810, 512]]
    assert view["measurements"] == 1 and view["gpu_exclusive"] == [True]
    assert {row["kernel"] for row in view["summary"]} == {spec.name for spec in KG.CATALOG}
    lines = (node / "receipts.jsonl").read_text(encoding="utf-8").splitlines()
    receipts = [json.loads(line) for line in lines]
    assert len(receipts) == 2 and {rec["status"] for rec in receipts} == {"done"}
    for rec in receipts:
        source = rec["kernels"]["gate"]["source"]
        assert source["kind"] == "campaign_decision"
        assert source["row_shape"] == {"n": 810, "d": 512}
        assert source["exact_shape"] is False  # the CPU stand-in gates a smaller shape
        assert source["measured_utc"] == decision["rows"][0]["measured_utc"]
    # The next relay finds the table and reuses it as it is.
    assert L.main(args) == 0
    again = json.loads((node / "kernels" / "decision.json").read_text(encoding="utf-8"))
    assert again["rows"] == decision["rows"] and len(again["measurements"]) == 1
    assert len(requests) == 2

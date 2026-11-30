"""Worker loop of the V13 campaign with the synthetic trainer (CPU only, tiny, real steps)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from mars_titan.training.campaign_v13 import jobs as J
from mars_titan.training.campaign_v13.budget import RelayBudget
from mars_titan.training.campaign_v13.queue import JobQueue
from mars_titan.training.campaign_v13.receipts import read_jsonl
from mars_titan.training.campaign_v13.telemetry import read_stream, stream_names
from mars_titan.training.campaign_v13.worker import CampaignPaths, WorkerConfig, run_worker


class Clock:
    """Simulated wall clock: the synthetic trainer advances it by its epoch duration."""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _jobs(n: int = 3, **params: Any) -> list[J.JobSpec]:
    base = dict(epochs=4, steps_per_epoch=3, sim_epoch_s=600.0)
    base.update(params)
    return [
        J.JobSpec(
            job_id=f"t__SYN{i}__CN__moderno__s42",
            node="f1",
            tier=0,
            order=i,
            kind=J.KIND_SYNTHETIC,
            model_id=f"SYN{i}",
            market="CN",
            arm="moderno",
            seed=42,
            params=dict(base),
        )
        for i in range(n)
    ]


def _config(tmp_path: Path, session: str, clock: Clock, **over: Any) -> WorkerConfig:
    base: dict[str, Any] = dict(
        node="f1",
        hardware="rtx_pro_6000",
        data_root=str(tmp_path / "data"),
        out_root=str(tmp_path / "out"),
        campaign_id="camp",
        session_id=session,
        session_start=clock.now,
        relay_hours=22.5,
        host_interval_s=0.05,
        query_gpu=False,
    )
    base.update(over)
    return WorkerConfig(**base)


def _launch(tmp_path: Path, session: str, clock: Clock, jobs: list[J.JobSpec], **over: Any):
    cfg = _config(tmp_path, session, clock, **over)
    paths = CampaignPaths.from_config(cfg)
    queue = JobQueue(paths.queue_dir, session_id=session)
    queue.sync(jobs)
    queue.recover_stale()
    budget = RelayBudget(
        session_start=cfg.session_start,
        relay_hours=cfg.relay_hours,
        max_job_hours=cfg.max_job_hours,
        ccu_rate=cfg.ccu_rate,
        ccu_budget=cfg.ccu_budget,
        stop_margin_s=cfg.stop_margin_s,
        clock=clock,
    )
    summary = run_worker(cfg, budget=budget)
    return summary, paths, queue


def test_the_worker_refuses_under_the_learning_hold(learning_hold: Any, tmp_path: Path) -> None:
    learning_hold(False)
    summary, paths, queue = _launch(tmp_path, "s1", Clock(), _jobs(2))
    assert summary["stop_reason"] == "learning_hold"
    assert (summary["done"], summary["failed"], summary["paused"]) == (0, 0, 0)
    assert set(queue.counts()) == {"pending"} and sum(queue.counts().values()) == 2
    assert not paths.receipts_path.exists()  # nothing was claimed, trained or written
    assert not paths.telemetry_dir.exists() and not paths.checkpoints_dir.exists()


def test_the_worker_stops_claiming_when_the_learning_hold_appears(
    learning_hold: Any, tmp_path: Path
) -> None:
    from mars_titan.training.campaign_v13.adapters import run_job

    hold = learning_hold(True)
    clock = Clock()
    cfg = _config(tmp_path, "s1", clock)
    paths = CampaignPaths.from_config(cfg)
    queue = JobQueue(paths.queue_dir, session_id="s1")
    queue.sync(_jobs(3))

    def runner(ctx: Any) -> Any:
        outcome = run_job(ctx)
        hold.write_text(json.dumps({"training_allowed": False}), encoding="utf-8")
        return outcome

    budget = RelayBudget(
        session_start=cfg.session_start,
        relay_hours=cfg.relay_hours,
        max_job_hours=cfg.max_job_hours,
        ccu_rate=cfg.ccu_rate,
        ccu_budget=cfg.ccu_budget,
        stop_margin_s=cfg.stop_margin_s,
        clock=clock,
    )
    summary = run_worker(cfg, runner=runner, budget=budget)
    # The job that was running finishes and is committed; the next one is never claimed.
    assert summary["stop_reason"] == "learning_hold" and summary["done"] == 1
    assert queue.counts() == {"done": 1, "pending": 2}
    assert [r["status"] for r in read_jsonl(paths.receipts_path)] == ["done"]


def test_synthetic_jobs_run_end_to_end_with_real_steps_and_receipts(tmp_path: Path) -> None:
    clock = Clock()
    summary, paths, queue = _launch(tmp_path, "s1", clock, _jobs(2))
    assert (
        summary["done"] == 2 and summary["failed"] == 0 and summary["stop_reason"] == "queue_empty"
    )
    assert queue.counts() == {"done": 2}
    receipts = read_jsonl(paths.receipts_path)
    assert [r["status"] for r in receipts] == ["done", "done"]
    rec = receipts[0]
    assert rec["job"]["model_id"] == "SYN0" and rec["market"] == "CN" and rec["arm"] == "moderno"
    assert rec["seed"] == 42 and rec["campaign_id"] == "camp" and rec["node"] == "f1"
    assert rec["epochs_run"] == 4 and rec["optimizer_steps"]["train"] == 12
    assert rec["stop_reason"] == "synthetic_epochs_completed" and rec["best_val_epoch"] >= 1
    assert rec["params_millions"]["total"] > 0.0
    assert rec["params_millions"]["trainable"] <= rec["params_millions"]["total"]
    assert set(rec["phase_seconds"]) >= {"pretrain", "train", "posttrain"}
    assert rec["ms_per_step"] > 0.0 and rec["sessions_per_s"] > 0.0
    assert {"vram_peak_alloc_mb", "vram_peak_reserved_mb"} <= set(rec["peaks"])
    assert rec["fp32_strict"] == {"allow_tf32_matmul": False, "allow_tf32_cudnn": False}
    assert rec["code_fingerprint"]["sha256"] and rec["data_fingerprint"]["source"] == "synthetic"
    ckpt = Path(rec["checkpoint"]["path"])
    assert ckpt.is_file() and paths.checkpoints_dir in ckpt.parents
    assert rec["checkpoint"]["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    for stage in ("pre", "post"):
        npz = Path(rec["npz"][stage]["path"])
        assert npz.is_file() and paths.npz_dir in npz.parents
        assert rec["npz"][stage]["sha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()
    assert "oos_rank_ic" in rec["metrics_pre"] and "oos_rank_ic" in rec["metrics_post"]
    streams = stream_names(paths.telemetry_dir)
    assert {"steps-w0", "epochs-w0", "host-w0", "events-w0"} <= set(streams)
    steps = [
        r for r in read_stream(paths.telemetry_dir, "steps-w0") if r["job_id"] == rec["job_id"]
    ]
    assert steps and {s["phase"] for s in steps} == {"train"}
    epochs = [
        r for r in read_stream(paths.telemetry_dir, "epochs-w0") if r["job_id"] == rec["job_id"]
    ]
    assert [e["epoch"] for e in epochs] == [1, 2, 3, 4]
    events = {e["event"] for e in read_stream(paths.telemetry_dir, "events-w0")}
    assert {"job_start", "job_end"} <= events
    beat = json.loads((paths.workers_dir / "worker-0.json").read_text(encoding="utf-8"))
    assert beat["worker"] == "w0"


def test_relay_deadline_pauses_with_a_checkpoint_and_the_relaunch_resumes(tmp_path: Path) -> None:
    clock = Clock()
    jobs = _jobs(3)
    # 4 epochs of 600 s per job. The relay lasts 1.25 h with a 300 s margin:
    # job 0 finishes at 2400 s; job 1 is stopped after its second epoch.
    summary, paths, queue = _launch(
        tmp_path, "s1", clock, jobs, relay_hours=1.25, stop_margin_s=300.0
    )
    assert summary["stop_reason"] == "relay_deadline"
    assert queue.counts() == {"done": 1, "paused": 1, "pending": 1}
    paused = queue.state(jobs[1].job_id)
    assert paused["stop_reason"] == "relay_deadline" and paused["epochs_run"] == 2
    assert Path(paused["checkpoint"]).is_file()
    first = read_jsonl(paths.receipts_path)
    assert [(r["job_id"], r["status"]) for r in first] == [
        (jobs[0].job_id, "done"),
        (jobs[1].job_id, "paused"),
    ]
    assert first[1]["final"] is False and first[1]["epochs_run"] == 2

    clock2 = Clock(clock.now + 3600.0)
    summary2, paths2, queue2 = _launch(tmp_path, "s2", clock2, jobs)
    assert summary2["done"] == 2 and queue2.counts() == {"done": 3}
    receipts = read_jsonl(paths2.receipts_path)
    assert [r["job_id"] for r in receipts[2:]] == [jobs[1].job_id, jobs[2].job_id]  # 0 is skipped
    resumed = receipts[2]
    assert resumed["status"] == "done" and resumed["resumed_from_epoch"] == 2
    assert resumed["epochs_run"] == 4 and resumed["attempt"] == 2
    assert resumed["optimizer_steps"]["train"] == 6  # only the two remaining epochs ran here
    assert resumed["optimizer_steps_total"] == 12
    assert resumed["elapsed_total_s"] == pytest.approx(2400.0, abs=1.0)


def test_ccu_budget_stops_the_node_before_it_is_exceeded(tmp_path: Path) -> None:
    clock = Clock()
    summary, paths, queue = _launch(
        tmp_path, "s1", clock, _jobs(3), ccu_rate=12.0, ccu_budget=10.0, stop_margin_s=60.0
    )
    assert summary["stop_reason"] == "ccu_budget"
    assert summary["budget"]["ccu_total"] < 10.0
    assert queue.counts().get("done", 0) == 1  # 2400 s cost 8 CCU, the next epoch would pass 10
    paused = [r for r in read_jsonl(paths.receipts_path) if r["status"] == "paused"]
    assert paused and paused[0]["stop_reason"] == "ccu_budget"


def test_job_soft_cap_finalises_the_job_instead_of_pausing_it(tmp_path: Path) -> None:
    clock = Clock()
    summary, paths, queue = _launch(tmp_path, "s1", clock, _jobs(2), max_job_hours=0.4)
    assert summary["done"] == 2 and queue.counts() == {"done": 2}
    for rec in read_jsonl(paths.receipts_path):
        assert rec["status"] == "done" and rec["final"] is True
        assert rec["stop_reason"] == "job_soft_cap" and rec["converged"] is False
        assert rec["epochs_run"] == 2  # 1200 s done, a third epoch would pass 1440 s
        assert Path(rec["npz"]["pre"]["path"]).is_file()


def test_a_failing_job_never_takes_the_node_down(tmp_path: Path) -> None:
    clock = Clock()
    jobs = _jobs(4)
    jobs[0] = J.JobSpec(**{**jobs[0].to_dict(), "params": {**jobs[0].params, "fail": "error"}})
    jobs[1] = J.JobSpec(**{**jobs[1].to_dict(), "params": {**jobs[1].params, "fail": "oom"}})
    summary, paths, queue = _launch(tmp_path, "s1", clock, jobs)
    assert summary["done"] == 2 and summary["failed"] == 2
    assert queue.state(jobs[0].job_id)["status"] == "failed"
    assert queue.state(jobs[0].job_id)["attempts"] == 2  # one retry for a plain error
    oom_state = queue.state(jobs[1].job_id)
    assert oom_state["status"] == "failed" and oom_state["attempts"] == 1
    receipts = read_jsonl(paths.receipts_path)
    failed = [r for r in receipts if r["status"] in ("failed", "interrupted")]
    assert len(failed) == 3
    assert "synthetic failure" in failed[0]["error"]["message"]
    assert "Traceback" in failed[0]["error"]["traceback"]
    oom = [r for r in receipts if r["job_id"] == jobs[1].job_id][0]
    assert oom["error"]["oom"] is True
    assert [e["action"] for e in oom["oom_events"]] == [
        "retry_with_grad_ckpt",
        "step_down",
        "give_up",
    ]
    assert [r["job_id"] for r in receipts if r["status"] == "done"] == [j.job_id for j in jobs[2:]]


def test_oom_step_down_is_written_into_the_receipt(tmp_path: Path) -> None:
    clock = Clock()
    jobs = _jobs(1, sizes=[64, 32, 16], oom_above=16)
    summary, paths, queue = _launch(tmp_path, "s1", clock, jobs)
    assert summary["done"] == 1
    rec = read_jsonl(paths.receipts_path)[0]
    assert rec["size"] == "16" and rec["gradient_checkpointing"] is True
    assert [(e["size"], e["action"]) for e in rec["oom_events"]] == [
        ("64", "retry_with_grad_ckpt"),
        ("64", "step_down"),
        ("32", "step_down"),
    ]
    assert not torch.backends.cuda.matmul.allow_tf32


def test_stale_claims_of_a_dead_session_are_recovered_on_relaunch(tmp_path: Path) -> None:
    clock = Clock()
    jobs = _jobs(2)
    cfg = _config(tmp_path, "dead", clock)
    paths = CampaignPaths.from_config(cfg)
    dead = JobQueue(paths.queue_dir, session_id="dead")
    dead.sync(jobs)
    assert dead.claim_next("w0") is not None  # never released
    summary, _, queue = _launch(tmp_path, "s2", clock, jobs)
    assert summary["done"] == 2 and queue.counts() == {"done": 2}
    state = queue.state(jobs[0].job_id)
    assert state["attempts"] == 2  # the interrupted attempt and the one that finished
    assert state["crashes"] == 0  # a clean finish clears the count of abrupt deaths


def test_paths_refuse_the_sealed_holdout(tmp_path: Path) -> None:
    clock = Clock()
    with pytest.raises(ValueError, match="holdout_2024"):
        CampaignPaths.from_config(_config(tmp_path, "s", clock, data_root="/x/holdout_2024/y"))
    with pytest.raises(ValueError, match="holdout_2024"):
        CampaignPaths.from_config(_config(tmp_path, "s", clock, out_root="/x/holdout_2024"))


def test_command_jobs_run_an_external_trainer_and_map_its_exit_codes(tmp_path: Path) -> None:
    script = tmp_path / "rival.py"
    script.write_text(
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[1]); mark = out / 'half'\n"
        "print('args', sys.argv[2:], flush=True)\n"
        "if sys.argv[2] == 'boom':\n"
        "    sys.exit(7)\n"
        "if not mark.exists():\n"
        "    mark.write_text('x'); sys.exit(3)\n"
        "(out / 'done').write_text('ok')\n",
        encoding="utf-8",
    )

    def job(i: int, tag: str) -> J.JobSpec:
        argv = ["{python}", str(script), "{out_dir}", tag, "{market}", "{dataset_arm}", "{seed}"]
        return J.JobSpec(
            job_id=f"t__RIVAL{i}__CN__moderno__s42",
            node="dgx",
            tier=0,
            order=i,
            kind=J.KIND_COMMAND,
            model_id=f"RIVAL{i}",
            market="CN",
            arm="moderno",
            seed=42,
            params=dict(argv=argv, poll_seconds=0.05, min_seconds=0.0),
        )

    clock = Clock()
    jobs = [job(0, "ok"), job(1, "boom")]
    summary, paths, queue = _launch(
        tmp_path, "s1", clock, jobs, node="dgx", knobs={"max_attempts": 1}
    )
    assert summary["paused"] == 1 and summary["failed"] == 1  # exit 3 pauses, exit 7 fails
    first = queue.state(jobs[0].job_id)
    assert first["status"] == "paused" and first["exit_code"] == 3
    assert queue.state(jobs[1].job_id)["status"] == "failed"
    summary2, paths2, queue2 = _launch(tmp_path, "s2", clock, jobs, node="dgx")
    assert summary2["done"] == 1 and queue2.state(jobs[0].job_id)["status"] == "done"
    done = [r for r in read_jsonl(paths2.receipts_path) if r["status"] == "done"][0]
    assert done["exit_code"] == 0 and done["attempt"] == 2
    assert (Path(done["external_out_dir"]) / "done").read_text(encoding="utf-8") == "ok"
    log = Path(done["log"]).read_text(encoding="utf-8")
    assert "'ok', 'CN', 'v13_moderno_2000', '42'" in log


def test_jobs_whose_session_store_is_not_there_wait_without_spending_an_attempt(
    tmp_path: Path,
) -> None:
    def job(i: int, kind: str, arm: str) -> J.JobSpec:
        return J.JobSpec(
            job_id=f"t__M{i}__CN__{arm}__s42",
            node="f1",
            tier=0,
            order=i,
            kind=kind,
            model_id=f"M{i}",
            market="CN",
            arm=arm,
            seed=42,
            params=dict(epochs=1, steps_per_epoch=2),
        )

    clock = Clock()
    jobs = [job(0, J.KIND_FAMILY, "continuo"), job(1, J.KIND_SYNTHETIC, "moderno")]
    summary, paths, queue = _launch(tmp_path, "s1", clock, jobs)
    assert summary["deferred"] == 1 and summary["done"] == 1 and summary["failed"] == 0
    waiting = queue.state(jobs[0].job_id)
    assert waiting["status"] == "pending" and waiting["attempts"] == 0
    assert waiting["stop_reason"] == "data_missing"
    assert waiting["missing_store"] == ["CN/modern", "CN/century"]
    assert [r["job_id"] for r in read_jsonl(paths.receipts_path)] == [jobs[1].job_id]
    events = read_stream(paths.telemetry_dir, "events-w0")
    assert any(e["event"] == "job_deferred_data_missing" for e in events)
    # The next relay looks again (here the store is still missing, so it waits again).
    summary2, _, queue2 = _launch(tmp_path, "s2", clock, jobs)
    assert summary2["deferred"] == 1 and queue2.state(jobs[0].job_id)["attempts"] == 0


def test_a_worker_applies_the_campaign_kernel_decision_and_refuses_one_it_cannot_use(
    tmp_path: Path,
) -> None:
    from mars_titan.training.campaign_v13 import kernel_gate as KG

    clock = Clock()
    paths = CampaignPaths.from_config(_config(tmp_path, "s1", clock))
    with KG.KernelMonitor() as monitor:
        rows = KG.measure_rows([(256, 64)], device=torch.device("cpu"), monitor=monitor)
    decision = dict(
        schema=KG.DECISION_SCHEMA,
        campaign_id="camp",
        node="f1",
        hardware="rtx_pro_6000",
        policy="measured",
        key=KG.decision_key("rtx_pro_6000", torch.device("cpu")),
        rows=[dict(row, exclusive=True, measured_utc="2026-11-29T21:00:00Z") for row in rows],
    )
    path = paths.kernels_dir / "decision.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(decision), encoding="utf-8")

    summary, paths, _queue = _launch(tmp_path, "s1", clock, _jobs(1), kernel_decision=str(path))
    assert summary["done"] == 1
    (rec,) = read_jsonl(paths.receipts_path)
    source = rec["kernels"]["gate"]["source"]
    assert source["kind"] == "campaign_decision" and source["exact_shape"] is True
    assert source["row_shape"] == {"n": 256, "d": 64}
    assert source["measured_utc"] == "2026-11-29T21:00:00Z"
    assert rec["kernels"]["shapes"][0]["shape"] == {"n": 256, "d": 64}

    # A table of another campaign, or no table where the launcher promised one: fail closed.
    path.write_text(json.dumps(dict(decision, campaign_id="another")), encoding="utf-8")
    with pytest.raises(RuntimeError, match="kernel decision"):
        _launch(tmp_path, "s2", clock, _jobs(1), kernel_decision=str(path))
    with pytest.raises(RuntimeError, match="kernel decision"):
        _launch(tmp_path, "s3", clock, _jobs(1), kernel_decision=str(tmp_path / "missing.json"))

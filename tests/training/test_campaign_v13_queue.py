"""File-backed job queue of the V13 campaign: atomic claims, resume and stale recovery."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

from mars_titan.training.campaign_v13 import jobs as J
from mars_titan.training.campaign_v13.queue import JobQueue


def _jobs(n: int = 6) -> list[J.JobSpec]:
    return [
        J.JobSpec(
            job_id=f"n__M{i}__CN__moderno__s42",
            node="n",
            tier=0 if i < 2 else 1,
            order=i,
            kind=J.KIND_SYNTHETIC,
            model_id=f"M{i}",
            market="CN" if i % 2 == 0 else "US",
            arm="moderno",
            seed=42,
            params={},
        )
        for i in range(n)
    ]


def _claim_all(root: str, worker: str, out: mp.Queue) -> None:
    queue = JobQueue(Path(root), session_id="s1")
    got = []
    while True:
        job = queue.claim_next(worker)
        if job is None:
            break
        got.append(job.job_id)
        queue.release(job.job_id, "done")
    out.put((worker, got))


def test_concurrent_processes_claim_every_job_exactly_once(tmp_path: Path) -> None:
    jobs = _jobs(40)
    JobQueue(tmp_path, session_id="s1").sync(jobs)
    ctx = mp.get_context("spawn")
    out: mp.Queue = ctx.Queue()
    procs = [ctx.Process(target=_claim_all, args=(str(tmp_path), f"w{i}", out)) for i in range(6)]
    for proc in procs:
        proc.start()
    results = [out.get(timeout=60) for _ in procs]
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0
    claimed = [job_id for _, got in results for job_id in got]
    assert sorted(claimed) == sorted(job.job_id for job in jobs)
    assert len(claimed) == len(set(claimed))
    assert JobQueue(tmp_path, session_id="s1").counts()["done"] == len(jobs)


def test_claims_follow_queue_order_and_skip_finished_jobs(tmp_path: Path) -> None:
    queue = JobQueue(tmp_path, session_id="s1")
    queue.sync(_jobs())
    first = queue.claim_next("w0")
    assert first is not None and first.order == 0
    assert queue.state(first.job_id)["status"] == "running"
    assert queue.state(first.job_id)["attempts"] == 1
    second = queue.claim_next("w1")
    assert second is not None and second.order == 1
    queue.release(first.job_id, "done", receipt_id="r0")
    queue.release(second.job_id, "paused", checkpoint="ck")
    again = queue.claim_next("w0")
    assert again is not None and again.job_id == second.job_id
    assert queue.state(again.job_id)["attempts"] == 2
    assert queue.state(again.job_id)["checkpoint"] == "ck"
    assert queue.state(first.job_id)["status"] == "done"


def test_relaunch_skips_done_and_resumes_paused_before_pending(tmp_path: Path) -> None:
    jobs = _jobs()
    first = JobQueue(tmp_path, session_id="s1")
    first.sync(jobs)
    a = first.claim_next("w0")
    b = first.claim_next("w0")
    c = first.claim_next("w0")
    assert a and b and c
    first.release(a.job_id, "done")
    first.release(b.job_id, "paused", checkpoint="x")
    # c stays claimed: the session dies without releasing it.
    second = JobQueue(tmp_path, session_id="s2")
    second.sync(jobs)
    recovered = second.recover_stale()
    assert recovered == [c.job_id]
    assert second.state(c.job_id)["status"] == "interrupted"
    assert second.state(c.job_id)["crashes"] == 1
    assert second.state(b.job_id)["crashes"] == 0
    order = []
    while (job := second.claim_next("w0")) is not None:
        order.append(job.job_id)
        second.release(job.job_id, "done")
    assert order == [j.job_id for j in jobs[1:]]
    assert second.counts() == {"done": len(jobs)}


def test_crash_loop_marks_the_job_failed_and_the_queue_moves_on(tmp_path: Path) -> None:
    jobs = _jobs(2)
    for n in range(3):
        queue = JobQueue(tmp_path, session_id=f"s{n}", max_crashes=3)
        queue.sync(jobs)
        queue.recover_stale()
        job = queue.claim_next("w0")
        assert job is not None and job.order == 0
    last = JobQueue(tmp_path, session_id="s9", max_crashes=3)
    last.sync(jobs)
    last.recover_stale()
    state = last.state(jobs[0].job_id)
    assert state["status"] == "failed" and state["reason"] == "crash_loop"
    nxt = last.claim_next("w0")
    assert nxt is not None and nxt.order == 1


def test_only_filter_and_arm_preference_stay_inside_the_top_tier(tmp_path: Path) -> None:
    queue = JobQueue(tmp_path, session_id="s1")
    queue.sync(_jobs())
    only = queue.claim_next("w0", only="M3")
    assert only is not None and only.model_id == "M3"
    queue.release(only.job_id, "done")
    preferred = queue.claim_next("w0", prefer=("US", "moderno"))
    assert preferred is not None and preferred.model_id == "M1"
    lower_tier_match = queue.claim_next("w0", prefer=("US", "moderno"))
    assert lower_tier_match is not None and lower_tier_match.model_id == "M0"


def test_exclusive_jobs_wait_for_an_idle_gpu_and_block_other_claims(tmp_path: Path) -> None:
    jobs = _jobs(4)
    jobs[2] = J.JobSpec(**{**jobs[2].to_dict(), "exclusive": True})
    queue = JobQueue(tmp_path, session_id="s1")
    queue.sync(jobs)
    # Jobs ahead of the exclusive job still run in parallel across workers
    first = queue.claim_next("w0")
    assert first is not None and first.order == 0
    second = queue.claim_next("w1")
    assert second is not None and second.order == 1
    # Once job 2 (exclusive) is the highest-priority pending job, finishing workers MUST drain
    # (return None) instead of starving it behind lower-priority job 3!
    queue.release(first.job_id, "done")
    assert queue.claim_next("w0") is None  # draining while w1 finishes job 1
    queue.release(second.job_id, "done")
    exclusive = queue.claim_next("w0")
    assert exclusive is not None and exclusive.order == 2
    assert queue.claim_next("w1") is None  # exclusive job blocks sibling claims
    queue.release(exclusive.job_id, "done")
    after = queue.claim_next("w1")
    assert after is not None and after.order == 3
    queue.release(after.job_id, "done")


def test_failed_jobs_can_be_reopened_and_states_survive_a_new_plan(tmp_path: Path) -> None:
    jobs = _jobs(3)
    queue = JobQueue(tmp_path, session_id="s1")
    queue.sync(jobs)
    job = queue.claim_next("w0")
    assert job is not None
    queue.release(job.job_id, "failed", reason="boom")
    assert queue.counts() == {"failed": 1, "pending": 2}
    queue.sync(list(reversed(jobs)))  # a new plan keeps the recorded states
    assert queue.state(job.job_id)["status"] == "failed"
    assert queue.reopen(statuses=("failed",)) == [job.job_id]
    assert queue.state(job.job_id)["status"] == "pending"


def test_a_job_waits_until_the_job_it_depends_on_is_final(tmp_path: Path) -> None:
    jobs = J.block_ablation_queue("f5", "F5_apex_synthesis", ["a", "b"])
    queue = JobQueue(tmp_path / "q1", session_id="s1")
    queue.sync(jobs)
    baseline = queue.claim_next("w0")
    assert baseline is not None and baseline.job_id == jobs[0].job_id
    assert queue.claim_next("w1") is None  # both ablations wait for their baseline
    queue.release(baseline.job_id, "paused", stop_reason="relay_deadline")
    again = queue.claim_next("w1")
    assert again is not None and again.job_id == jobs[0].job_id  # the baseline goes first
    queue.release(again.job_id, "done")
    first, second = queue.claim_next("w0"), queue.claim_next("w1")
    assert (first.job_id, second.job_id) == (jobs[1].job_id, jobs[2].job_id)

    # A baseline left out by --only: its ablations do not start without it.
    other = JobQueue(tmp_path / "q2", session_id="s1")
    other.sync(jobs)
    assert other.claim_next("w0", only="__NO_") is None
    # A baseline that failed for good does not hold them back (they size themselves).
    failed = other.claim_next("w0")
    other.release(failed.job_id, "failed", stop_reason="error")
    assert other.claim_next("w0", only="__NO_").job_id == jobs[1].job_id
    # A dependency that is not a job of this queue is ignored.
    alone = JobQueue(tmp_path / "q3", session_id="s1")
    alone.sync(jobs[1:2])
    assert alone.claim_next("w0").job_id == jobs[1].job_id

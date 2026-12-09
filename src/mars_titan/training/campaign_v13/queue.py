"""File-backed job queue with atomic claims.

Layout under the queue root:
  jobs.json            ordered plan of the node (rewritten atomically on every launch)
  state/<job>.json     one state file per job, written atomically by its claimant
  claims/<job>.claim   created with O_CREAT|O_EXCL: whoever creates it owns the job
  lock                 advisory lock that serialises claim decisions on one machine

Statuses: pending, running, paused, interrupted, done, failed. A relaunch skips done and failed
jobs and takes paused or interrupted ones again in their original position, so they resume from
their last checkpoint before any later job starts.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from mars_titan.training.campaign_v13.jobs import JobSpec, match_only

try:  # POSIX only; the queue still works without it because claims are O_EXCL files
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

FINAL_STATUSES: tuple[str, ...] = ("done", "failed")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON through a temporary file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class JobQueue:
    """Ordered jobs of one node shared by every worker process of a session."""

    def __init__(self, root: Path, *, session_id: str, max_crashes: int = 3) -> None:
        self.root = Path(root)
        self.session_id = str(session_id)
        self.max_crashes = int(max_crashes)
        self._jobs_path = self.root / "jobs.json"
        self._state_dir = self.root / "state"
        self._claim_dir = self.root / "claims"
        self._lock_path = self.root / "lock"
        for folder in (self.root, self._state_dir, self._claim_dir):
            folder.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ plan and state
    def sync(self, jobs: Sequence[JobSpec]) -> None:
        """Publish the plan of this launch; recorded job states are kept."""
        ordered = sorted(jobs, key=lambda job: (job.tier, job.order))
        with self._lock():
            write_json_atomic(self._jobs_path, [job.to_dict() for job in ordered])

    def jobs(self) -> list[JobSpec]:
        raw = read_json(self._jobs_path, default=[]) or []
        return [JobSpec.from_dict(item) for item in raw]

    def _state_path(self, job_id: str) -> Path:
        return self._state_dir / f"{job_id}.json"

    def state(self, job_id: str) -> dict[str, Any]:
        state = read_json(self._state_path(job_id), default=None)
        if not isinstance(state, dict):
            state = {}
        state.setdefault("job_id", job_id)
        state.setdefault("status", "pending")
        state.setdefault("attempts", 0)
        state.setdefault("crashes", 0)
        return state

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        """Merge fields into the state of a job and persist it atomically."""
        state = self.state(job_id)
        state.update(fields)
        state["updated_at"] = time.time()
        write_json_atomic(self._state_path(job_id), state)
        return state

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for job in self.jobs():
            status = str(self.state(job.job_id)["status"])
            out[status] = out.get(status, 0) + 1
        return out

    def reopen(self, statuses: Sequence[str] = ("failed",)) -> list[str]:
        """Put jobs in the given statuses back to pending (checkpoints are kept)."""
        reopened: list[str] = []
        with self._lock():
            for job in self.jobs():
                state = self.state(job.job_id)
                if state["status"] in statuses and not self._claim_path(job.job_id).exists():
                    self.update(
                        job.job_id, status="pending", crashes=0, reopened_from=state["status"]
                    )
                    reopened.append(job.job_id)
        return reopened

    # ------------------------------------------------------------------ claims
    def _claim_path(self, job_id: str) -> Path:
        return self._claim_dir / f"{job_id}.claim"

    def active_claims(self) -> dict[str, dict[str, Any]]:
        claims: dict[str, dict[str, Any]] = {}
        for path in sorted(self._claim_dir.glob("*.claim")):
            claims[path.name[: -len(".claim")]] = read_json(path, default={}) or {}
        return claims

    def _create_claim(self, job_id: str, worker: str) -> bool:
        payload = json.dumps(
            dict(
                job_id=job_id,
                worker=worker,
                session=self.session_id,
                pid=os.getpid(),
                host=socket.gethostname(),
                ts=time.time(),
            )
        ).encode("utf-8")
        try:
            fd = os.open(self._claim_path(job_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        return True

    def claim_next(
        self,
        worker: str,
        *,
        only: str | None = None,
        prefer: tuple[str, str] | None = None,
    ) -> JobSpec | None:
        """Atomically take the highest-priority job nobody owns, or None.

        prefer=(market, arm) picks a job on that arm when one exists in the highest tier that
        still has work, so a worker keeps its loaded sessions without breaking tier priority.
        """
        for _ in range(64):
            with self._lock():
                jobs = self.jobs()
                active = set(self.active_claims())
                by_id = {job.job_id: job for job in jobs}
                if any(by_id[j].exclusive for j in active if j in by_id):
                    return None
                candidates: list[JobSpec] = []
                for job in jobs:
                    if job.job_id in active or not match_only(job.job_id, only):
                        continue
                    state = self.state(job.job_id)
                    if state["status"] in FINAL_STATUSES:
                        continue
                    if state.get("deferred_session") == self.session_id:
                        continue  # paused by its own trainer: it continues in the next relay
                    needed = job.params.get("after")
                    if needed in by_id and self.state(needed)["status"] not in FINAL_STATUSES:
                        continue  # e.g. an ablation waits for its baseline (and its width)
                    if job.exclusive and active:
                        # Drain sibling workers instead of starving the highest-priority exclusive
                        # job (e.g. L_1_1B / XL_4B scale ladder) behind lower-priority jobs!
                        if not candidates:
                            return None
                        continue
                    candidates.append(job)
                if not candidates:
                    return None
                pick = candidates[0]
                if prefer is not None:
                    for job in candidates:
                        if job.tier != pick.tier:
                            break
                        if (job.market, job.arm) == tuple(prefer):
                            pick = job
                            break
                if not self._create_claim(pick.job_id, worker):
                    continue  # lost the race to a process that does not share the lock
                state = self.state(pick.job_id)
                if state["status"] in FINAL_STATUSES:
                    self._claim_path(pick.job_id).unlink(missing_ok=True)
                    continue
                self.update(
                    pick.job_id,
                    status="running",
                    attempts=int(state["attempts"]) + 1,
                    worker=worker,
                    session=self.session_id,
                    pid=os.getpid(),
                    host=socket.gethostname(),
                    claimed_at=time.time(),
                )
                return pick
        return None

    def release(self, job_id: str, status: str, **fields: Any) -> dict[str, Any]:
        """Record the outcome of a claimed job and free its claim.

        A job that ends or pauses cleanly made progress, so its count of abrupt deaths starts
        again: only consecutive deaths (a job that keeps killing its worker) reach max_crashes.
        """
        if status in ("done", "paused"):
            fields.setdefault("crashes", 0)
        state = self.update(job_id, status=status, released_at=time.time(), **fields)
        self._claim_path(job_id).unlink(missing_ok=True)
        return state

    def recover_stale(self) -> list[str]:
        """Free claims left by another session or by a dead process of this machine.

        The job becomes "interrupted" (resumable) or, after max_crashes such deaths, "failed" with
        reason "crash_loop" so one job can never hold the node forever.
        """
        recovered: list[str] = []
        host = socket.gethostname()
        with self._lock():
            order = {job.job_id: job.order for job in self.jobs()}
            for job_id, claim in self.active_claims().items():
                other_session = str(claim.get("session")) != self.session_id
                same_host = str(claim.get("host", host)) == host
                dead = same_host and not _pid_alive(int(claim.get("pid", -1) or -1))
                if not (other_session or dead):
                    continue
                state = self.state(job_id)
                if state["status"] == "running":
                    crashes = int(state["crashes"]) + 1
                    if crashes >= self.max_crashes:
                        self.update(job_id, status="failed", reason="crash_loop", crashes=crashes)
                    else:
                        self.update(job_id, status="interrupted", crashes=crashes)
                self._claim_path(job_id).unlink(missing_ok=True)
                recovered.append(job_id)
        return sorted(recovered, key=lambda job_id: order.get(job_id, 1 << 30))

    # ------------------------------------------------------------------ locking
    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        if fcntl is None:
            yield
            return
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        locked = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
            except OSError:
                locked = False  # filesystem without flock: O_EXCL claims still guarantee uniqueness
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

"""Relay deadline, per-job soft cap and CCU accounting.

All decisions are pure functions of an injectable clock, so they are testable without waiting.
A stop is always requested early enough to finish the current unit of work and write its
checkpoint: now + next unit + margin must stay before the limit.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mars_titan.training.campaign_v13.queue import read_json, write_json_atomic


@dataclass
class RelayBudget:
    """Wall-clock and CCU budget of one relay session (shared by all its workers)."""

    session_start: float
    relay_hours: float
    max_job_hours: float | None = None
    ccu_rate: float = 0.0
    ccu_budget: float | None = None
    ccu_prior: float = 0.0
    stop_margin_s: float = 600.0
    stop_file: Path | None = None
    clock: Callable[[], float] = time.time
    _requested: str | None = field(default=None, init=False, repr=False)

    @property
    def deadline(self) -> float:
        return float(self.session_start) + float(self.relay_hours) * 3600.0

    def elapsed_s(self) -> float:
        return max(0.0, float(self.clock()) - float(self.session_start))

    def elapsed_h(self) -> float:
        return self.elapsed_s() / 3600.0

    def remaining_s(self) -> float:
        return self.deadline - float(self.clock())

    def ccu_session(self) -> float:
        return self.elapsed_h() * float(self.ccu_rate)

    def ccu_total(self) -> float:
        return float(self.ccu_prior) + self.ccu_session()

    def ccu_remaining(self) -> float | None:
        if self.ccu_budget is None:
            return None
        return float(self.ccu_budget) - self.ccu_total()

    def request_stop(self, reason: str) -> None:
        """Ask for a clean stop (signal handler, lost parent, operator)."""
        if self._requested is None:
            self._requested = str(reason)

    def stop_reason(self, *, next_unit_s: float = 0.0) -> str | None:
        """Why the relay must stop before starting a unit of next_unit_s seconds, or None."""
        if self._requested is not None:
            return self._requested
        if self.stop_file is not None and Path(self.stop_file).exists():
            return "stop_file"
        need_s = max(0.0, float(next_unit_s)) + float(self.stop_margin_s)
        if float(self.clock()) + need_s >= self.deadline:
            return "relay_deadline"
        if self.ccu_budget is not None and self.ccu_rate > 0.0:
            projected = self.ccu_total() + float(self.ccu_rate) * need_s / 3600.0
            if projected >= float(self.ccu_budget):
                return "ccu_budget"
        return None

    def job_stop_reason(self, *, job_elapsed_s: float, next_unit_s: float = 0.0) -> str | None:
        """Relay stop first, then the per-job soft cap (cumulative over resumes)."""
        reason = self.stop_reason(next_unit_s=next_unit_s)
        if reason is not None:
            return reason
        if self.max_job_hours is not None:
            cap_s = float(self.max_job_hours) * 3600.0
            if float(job_elapsed_s) + max(0.0, float(next_unit_s)) >= cap_s:
                return "job_soft_cap"
        return None

    def snapshot(self) -> dict[str, Any]:
        return dict(
            session_start_epoch=float(self.session_start),
            deadline_epoch=self.deadline,
            relay_hours=float(self.relay_hours),
            elapsed_h=self.elapsed_h(),
            remaining_h=self.remaining_s() / 3600.0,
            stop_margin_s=float(self.stop_margin_s),
            max_job_hours=self.max_job_hours,
            ccu_rate=float(self.ccu_rate),
            ccu_budget=self.ccu_budget,
            ccu_prior=float(self.ccu_prior),
            ccu_session=self.ccu_session(),
            ccu_total=self.ccu_total(),
            ccu_remaining=self.ccu_remaining(),
            stop_reason=self.stop_reason(),
        )


class CcuLedger:
    """CCU spent per relay session of a node, so the budget holds across relays."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _load(self) -> dict[str, Any]:
        raw = read_json(self.path, default=None)
        if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), dict):
            return {"sessions": {}}
        return raw

    def record(self, session_id: str, *, hours: float, rate: float) -> None:
        raw = self._load()
        raw["sessions"][str(session_id)] = dict(
            hours=float(hours),
            rate=float(rate),
            ccu=float(hours) * float(rate),
            updated=time.time(),
        )
        write_json_atomic(self.path, raw)

    def prior_ccu(self, session_id: str) -> float:
        sessions = self._load()["sessions"]
        return float(sum(v["ccu"] for k, v in sessions.items() if k != str(session_id)))

    def total_ccu(self) -> float:
        return float(sum(v["ccu"] for v in self._load()["sessions"].values()))

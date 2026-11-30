"""Relay deadline, per-job soft cap and CCU accounting of the V13 campaign."""

from __future__ import annotations

from pathlib import Path

import pytest

from mars_titan.training.campaign_v13.budget import CcuLedger, RelayBudget


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _budget(clock: Clock, **kw) -> RelayBudget:
    base = dict(session_start=clock.now, relay_hours=2.0, stop_margin_s=600.0, clock=clock)
    base.update(kw)
    return RelayBudget(**base)


def test_relay_deadline_stops_with_the_margin_and_predicts_the_next_unit() -> None:
    clock = Clock()
    budget = _budget(clock)
    assert budget.stop_reason() is None
    clock.now += 2.0 * 3600 - 601
    assert budget.stop_reason() is None
    assert budget.stop_reason(next_unit_s=30.0) == "relay_deadline"
    clock.now += 2
    assert budget.stop_reason() == "relay_deadline"
    assert budget.remaining_s() == pytest.approx(599.0)


def test_job_soft_cap_is_reported_separately_from_the_relay_stop() -> None:
    clock = Clock()
    budget = _budget(clock, max_job_hours=0.5)
    assert budget.job_stop_reason(job_elapsed_s=1700.0) is None
    assert budget.job_stop_reason(job_elapsed_s=1700.0, next_unit_s=200.0) == "job_soft_cap"
    assert budget.job_stop_reason(job_elapsed_s=1801.0) == "job_soft_cap"
    clock.now += 3 * 3600
    assert budget.job_stop_reason(job_elapsed_s=10.0) == "relay_deadline"


def test_ccu_counter_stops_before_the_budget_is_exceeded() -> None:
    clock = Clock()
    budget = _budget(clock, relay_hours=100.0, ccu_rate=10.0, ccu_budget=25.0, ccu_prior=5.0)
    assert budget.ccu_session() == 0.0
    assert budget.ccu_total() == 5.0
    clock.now += 1.5 * 3600
    assert budget.ccu_session() == pytest.approx(15.0)
    assert budget.stop_reason() is None
    clock.now += 0.34 * 3600  # 18.4 CCU this session, margin of 600 s costs 1.67 CCU
    assert budget.stop_reason() == "ccu_budget"
    assert budget.ccu_total() < 25.0
    assert budget.ccu_remaining() == pytest.approx(25.0 - budget.ccu_total())


def test_stop_file_and_explicit_request_stop_the_relay(tmp_path: Path) -> None:
    clock = Clock()
    stop = tmp_path / "STOP"
    budget = _budget(clock, stop_file=stop)
    assert budget.stop_reason() is None
    stop.write_text("now", encoding="utf-8")
    assert budget.stop_reason() == "stop_file"
    stop.unlink()
    budget.request_stop("signal")
    assert budget.stop_reason() == "signal"


def test_ledger_accumulates_ccu_across_relays(tmp_path: Path) -> None:
    path = tmp_path / "ccu_ledger.json"
    ledger = CcuLedger(path)
    assert ledger.prior_ccu("s1") == 0.0
    ledger.record("s1", hours=2.0, rate=13.08)
    ledger.record("s1", hours=3.0, rate=13.08)  # same session: replaced, not added
    ledger.record("s2", hours=1.0, rate=13.08)
    again = CcuLedger(path)
    assert again.prior_ccu("s2") == pytest.approx(3.0 * 13.08)
    assert again.prior_ccu("s3") == pytest.approx(4.0 * 13.08)
    assert again.total_ccu() == pytest.approx(4.0 * 13.08)


def test_snapshot_is_json_ready() -> None:
    clock = Clock()
    budget = _budget(clock, ccu_rate=13.08, ccu_budget=500.0, max_job_hours=6.0)
    clock.now += 3600
    snap = budget.snapshot()
    assert snap["elapsed_h"] == pytest.approx(1.0)
    assert snap["ccu_session"] == pytest.approx(13.08)
    assert snap["deadline_epoch"] == pytest.approx(1000.0 + 7200.0)
    assert snap["stop_reason"] is None

"""Size ladder of the V13 campaign: equal short stretches, validation-only selection."""

from __future__ import annotations

from typing import Any

import pytest

from mars_titan.training.campaign_v13.ladder import (
    LadderConfig,
    StretchOutcome,
    propose_width_candidates,
    run_size_ladder,
)


class FakeTrainer:
    """Deterministic candidates: validation score grows with epochs up to a ceiling."""

    def __init__(self, ceilings: dict[int, float], *, converge_at: int = 9) -> None:
        self.ceilings = ceilings
        self.converge_at = converge_at
        self.epochs: dict[int, int] = {}
        self.calls: list[tuple[int, int | None]] = []
        self.eval_metric: dict[int, float] = {size: 0.0 for size in ceilings}

    def __call__(self, size: int, until_epoch: int | None) -> StretchOutcome:
        self.calls.append((size, until_epoch))
        if self.ceilings[size] != self.ceilings[size]:  # NaN ceiling = out of memory
            return StretchOutcome(status="oom", val_score=float("-inf"), epochs_run=0)
        target = self.converge_at if until_epoch is None else until_epoch
        self.epochs[size] = max(self.epochs.get(size, 0), target)
        done = self.epochs[size]
        score = self.ceilings[size] * (1.0 - 0.5**done)
        finished = until_epoch is None or done >= self.converge_at
        return StretchOutcome(
            status="finished" if finished else "paused",
            val_score=score,
            epochs_run=done,
            detail={"eval_metric": self.eval_metric[size]},
        )


def test_every_candidate_trains_the_same_stretch_then_the_best_continue() -> None:
    trainer = FakeTrainer({256: 0.02, 384: 0.05, 512: 0.04})
    result = run_size_ladder(
        [256, 384, 512], run_stretch=trainer, config=LadderConfig(stretch_epochs=2, keep=(2, 1))
    )
    assert trainer.calls[:3] == [(256, 2), (384, 2), (512, 2)]
    assert trainer.calls[3:5] == [(384, 4), (512, 4)]
    assert trainer.calls[5:] == [(384, None)]
    assert result.status == "finished" and result.winner == 384
    assert result.final is not None and result.final.epochs_run == 9


def test_losers_are_recorded_with_their_scores_and_rung() -> None:
    trainer = FakeTrainer({256: 0.02, 384: 0.05, 512: 0.04})
    result = run_size_ladder(
        [256, 384, 512], run_stretch=trainer, config=LadderConfig(stretch_epochs=1, keep=(2, 1))
    )
    assert [r["rung"] for r in result.rungs] == [0, 1]
    rung0 = {row["size"]: row for row in result.rungs[0]["candidates"]}
    assert set(rung0) == {"256", "384", "512"}
    assert rung0["256"]["kept"] is False and rung0["384"]["kept"] is True
    assert rung0["256"]["val_score"] == pytest.approx(0.01)
    assert result.rungs[1]["eliminated"] == ["512"]
    assert result.losers == {"256": "rung_0_validation", "512": "rung_1_validation"}


def test_selection_ignores_everything_but_validation() -> None:
    plain = FakeTrainer({256: 0.02, 384: 0.05, 512: 0.04})
    poisoned = FakeTrainer({256: 0.02, 384: 0.05, 512: 0.04})
    poisoned.eval_metric = {256: 1e9, 384: -1e9, 512: 5e8}  # held-out numbers must not matter
    cfg = LadderConfig(stretch_epochs=2, keep=(2, 1))
    a = run_size_ladder([256, 384, 512], run_stretch=plain, config=cfg)
    b = run_size_ladder([256, 384, 512], run_stretch=poisoned, config=cfg)
    assert a.winner == b.winner == 384
    assert plain.calls == poisoned.calls
    strip = [[(c["size"], c["val_score"], c["kept"]) for c in r["candidates"]] for r in a.rungs]
    assert strip == [
        [(c["size"], c["val_score"], c["kept"]) for c in r["candidates"]] for r in b.rungs
    ]


def test_out_of_memory_candidates_drop_out_and_are_noted() -> None:
    trainer = FakeTrainer({256: 0.02, 384: 0.05, 512: float("nan")})
    result = run_size_ladder(
        [256, 384, 512], run_stretch=trainer, config=LadderConfig(stretch_epochs=1, keep=(2, 1))
    )
    assert result.winner == 384
    assert result.losers["512"] == "oom"


def test_a_ladder_with_no_usable_candidate_fails_cleanly_also_when_resumed() -> None:
    nan = float("nan")
    trainer = FakeTrainer({256: nan, 384: nan})
    cfg = LadderConfig(stretch_epochs=1, keep=(2, 1))
    first = run_size_ladder([256, 384], run_stretch=trainer, config=cfg)
    assert first.status == "failed" and first.stop_reason == "no_candidate"
    assert first.winner is None and first.losers == {"256": "oom", "384": "oom"}
    # The worker retries the job with the saved state (seen on the Colab G4, 2026-11-30: every
    # size too slow for a probe limit, then "list index out of range" on the second attempt).
    calls = len(trainer.calls)
    again = run_size_ladder([256, 384], run_stretch=trainer, config=cfg, state=first.state)
    assert again.status == "failed" and again.stop_reason == "no_candidate"
    assert again.losers == first.losers and len(trainer.calls) == calls


def test_a_stop_request_pauses_the_ladder_and_it_resumes_where_it_left() -> None:
    trainer = FakeTrainer({256: 0.02, 384: 0.05, 512: 0.04})
    cfg = LadderConfig(stretch_epochs=2, keep=(2, 1))
    stops = iter([None, None, "relay_deadline"])
    saved: list[dict[str, Any]] = []
    first = run_size_ladder(
        [256, 384, 512],
        run_stretch=trainer,
        config=cfg,
        should_stop=lambda: next(stops, "relay_deadline"),
        on_state=saved.append,
    )
    assert first.status == "paused" and first.stop_reason == "relay_deadline"
    assert first.winner is None
    calls_before = len(trainer.calls)
    second = run_size_ladder(
        [256, 384, 512], run_stretch=trainer, config=cfg, state=saved[-1], on_state=saved.append
    )
    assert second.status == "finished" and second.winner == 384
    resumed = trainer.calls[calls_before:]
    assert (256, 2) not in resumed  # the finished part of rung 0 is not repeated
    assert resumed[-1] == (384, None)


def test_single_candidate_goes_straight_to_the_full_run() -> None:
    trainer = FakeTrainer({384: 0.05})
    result = run_size_ladder([384], run_stretch=trainer, config=LadderConfig())
    assert trainer.calls == [(384, None)]
    assert result.winner == 384 and result.rungs == []


def test_width_candidates_centre_on_the_calibrator_recommendation() -> None:
    calibration = {
        "recommended_width": 512,
        "recommended_widths_ladder": [256, 384, 512, 640, 768, 1024],
    }
    assert propose_width_candidates(calibration, max_candidates=3) == [384, 512, 640]
    assert propose_width_candidates(calibration, max_candidates=1) == [512]
    edge = {"recommended_width": 256, "recommended_widths_ladder": [256, 384, 512]}
    assert propose_width_candidates(edge, max_candidates=3) == [256, 384]
    assert propose_width_candidates(calibration, max_candidates=3, max_width=512) == [384, 512]


def test_geometric_candidates_span_a_quarter_to_the_recommendation() -> None:
    ladder = [256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048]
    cal = {"recommended_width": 1280, "recommended_widths_ladder": ladder}
    assert propose_width_candidates(cal, max_candidates=3, geometry="geometric") == [
        256,
        640,
        1280,
    ]
    big = {"recommended_width": 2048, "recommended_widths_ladder": ladder}
    assert propose_width_candidates(big, max_candidates=3, geometry="geometric") == [
        512,
        1024,
        2048,
    ]
    assert propose_width_candidates(big, max_candidates=1, geometry="geometric") == [2048]
    # a cap applies before halving; values below the ladder collapse onto its first step
    assert propose_width_candidates(
        big, max_candidates=3, max_width=1024, geometry="geometric"
    ) == [256, 512, 1024]
    small = {"recommended_width": 384, "recommended_widths_ladder": ladder}
    assert propose_width_candidates(small, max_candidates=3, geometry="geometric") == [256, 384]
    with pytest.raises(ValueError):
        propose_width_candidates(cal, geometry="spiral")

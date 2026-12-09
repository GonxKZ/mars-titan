"""Size ladder: equal short stretches on all the data, selection on validation only.

Every candidate trains the same stretch (in epochs over the whole training split), candidates
are ranked by their validation score, the best continue for another equal stretch, and the last
one standing trains until its own automatic stop. Losers stay in the record with their scores.
The ladder never reads calibration or evaluation numbers: its only input per candidate is the
validation score returned by the stretch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

USABLE = ("finished", "paused")


@dataclass(frozen=True)
class LadderConfig:
    stretch_epochs: int = 2
    keep: tuple[int, ...] = (2, 1)


@dataclass
class StretchOutcome:
    """Result of training one candidate up to a target epoch.

    status: "finished" (its automatic stop fired), "paused" (target epoch reached),
    "interrupted" (budget stop before the target), "oom" or "failed".
    """

    status: str
    val_score: float
    epochs_run: int
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class LadderResult:
    status: str  # finished | paused | failed
    winner: Any | None
    final: StretchOutcome | None
    rungs: list[dict[str, Any]]
    losers: dict[str, str]
    stop_reason: str | None = None
    state: dict[str, Any] = field(default_factory=dict)


def _score(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else float("-inf")


def propose_width_candidates(
    calibration: Mapping[str, Any],
    *,
    max_candidates: int = 3,
    max_width: int | None = None,
    geometry: str = "neighbours",
) -> list[int]:
    """Candidate widths from the calibrator recommendation.

    "neighbours": the recommendation, then one step below, then one above (a narrow window).
    "geometric": the recommendation, then about half and about a quarter of it (each snapped
    down to the calibrator ladder). The formula-based recommendation grows with the amount of
    data and has not been validated at this scale, so the geometric set lets validation choose
    between a small, a medium and the recommended size at about 1.3x the cost of the largest.
    """
    if geometry not in ("neighbours", "geometric"):
        raise ValueError(f"unknown ladder geometry {geometry!r}; valid: neighbours, geometric")
    ladder = sorted({int(w) for w in calibration.get("recommended_widths_ladder", ())})
    rec = int(calibration["recommended_width"])
    if max_width is not None:
        ladder = [w for w in ladder if w <= int(max_width)]
        rec = min(rec, int(max_width))
    if rec not in ladder:
        below = [w for w in ladder if w <= rec]
        rec = below[-1] if below else (ladder[0] if ladder else rec)
    if not ladder:
        return [rec]
    limit = max(1, int(max_candidates))
    if geometry == "geometric":
        chosen = [rec]
        for step in range(1, limit):
            target = rec / float(2**step)
            below_target = [w for w in ladder if w <= target]
            pick = below_target[-1] if below_target else ladder[0]
            if pick not in chosen:
                chosen.append(pick)
        return sorted(chosen)
    centre = ladder.index(rec)
    radius = limit // 2  # a window around the recommendation; it never slides at the edges
    picked: list[int] = []
    for offset in (0, -1, 1, -2, 2, -3, 3):
        pos = centre + offset
        if abs(offset) <= radius and 0 <= pos < len(ladder) and len(picked) < limit:
            picked.append(ladder[pos])
    return sorted(picked)


def run_size_ladder(
    candidates: Sequence[Any],
    *,
    run_stretch: Callable[[Any, int | None], StretchOutcome],
    config: LadderConfig,
    should_stop: Callable[[], str | None] | None = None,
    state: Mapping[str, Any] | None = None,
    on_state: Callable[[dict[str, Any]], None] | None = None,
    key: Callable[[Any], str] = str,
) -> LadderResult:
    """Run the ladder; pass the last saved state to continue after a pause."""
    if not candidates:
        raise ValueError("the size ladder needs at least one candidate")
    keys = [key(c) for c in candidates]
    by_key = dict(zip(keys, candidates, strict=True))
    st: dict[str, Any] = json.loads(json.dumps(state)) if state else {}
    st.setdefault("rung", 0)
    st.setdefault("alive", list(keys))
    st.setdefault("rung_outcomes", {})
    st.setdefault("rungs", [])
    st.setdefault("losers", {})
    st["alive"] = [k for k in st["alive"] if k in by_key]
    if not st["alive"]:
        # a resumed ladder with no candidate left (all were losers before the pause or the
        # retry): the same clean failure as the first time, never an IndexError
        return LadderResult("failed", None, None, st["rungs"], st["losers"], "no_candidate", st)

    def emit() -> None:
        if on_state is not None:
            on_state(json.loads(json.dumps(st)))

    def paused(reason: str | None, winner: Any | None = None) -> LadderResult:
        emit()
        return LadderResult("paused", winner, None, st["rungs"], st["losers"], reason, st)

    while len(st["alive"]) > 1:
        rung = int(st["rung"])
        target = int(config.stretch_epochs) * (rung + 1)
        for cand in list(st["alive"]):
            if cand in st["rung_outcomes"]:
                continue
            reason = should_stop() if should_stop is not None else None
            if reason:
                return paused(reason)
            out = run_stretch(by_key[cand], target)
            if out.status == "interrupted":
                return paused(str(out.detail.get("stop_reason", "interrupted")))
            st["rung_outcomes"][cand] = dict(
                status=out.status, val_score=_score(out.val_score), epochs_run=int(out.epochs_run)
            )
            emit()
        outcomes = st["rung_outcomes"]
        usable = [k for k in st["alive"] if outcomes[k]["status"] in USABLE]
        for cand in st["alive"]:
            if cand not in usable:
                st["losers"][cand] = str(outcomes[cand]["status"])
        ranked = sorted(usable, key=lambda k: (-outcomes[k]["val_score"], keys.index(k)))
        n_keep = config.keep[rung] if rung < len(config.keep) else 1
        kept = ranked[: max(1, int(n_keep))]
        eliminated = [k for k in ranked if k not in kept]
        for cand in eliminated:
            st["losers"][cand] = f"rung_{rung}_validation"
        st["rungs"].append(
            dict(
                rung=rung,
                target_epochs=target,
                candidates=[dict(size=k, kept=k in kept, **outcomes[k]) for k in st["alive"]],
                eliminated=eliminated,
            )
        )
        st["alive"] = [k for k in keys if k in kept]
        st["rung"] = rung + 1
        st["rung_outcomes"] = {}
        emit()
        if not st["alive"]:
            return LadderResult("failed", None, None, st["rungs"], st["losers"], "no_candidate", st)

    winner = by_key[st["alive"][0]]
    reason = should_stop() if should_stop is not None else None
    if reason:
        return paused(reason, winner)
    final = run_stretch(winner, None)
    emit()
    if final.status == "interrupted":
        reason = str(final.detail.get("stop_reason", "interrupted"))
        return LadderResult("paused", winner, final, st["rungs"], st["losers"], reason, st)
    if final.status not in USABLE:
        st["losers"][st["alive"][0]] = str(final.status)
        emit()
        return LadderResult("failed", winner, final, st["rungs"], st["losers"], final.status, st)
    return LadderResult("finished", winner, final, st["rungs"], st["losers"], None, st)

"""Tests for the chunk planner of the v13 full-history panel builder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_full_history_panel_v13 import plan_chunks  # noqa: E402


@pytest.mark.parametrize(
    ("n", "chunk_new", "warmup", "tail"),
    [
        (4372, 1244, 756, 5),
        (6037, 1244, 756, 5),
        (100, 30, 10, 2),
        (10, 50, 5, 5),
        (2100, 700, 0, 0),
    ],
)
def test_kept_ranges_cover_every_session_exactly_once(n, chunk_new, warmup, tail):
    chunks = plan_chunks(n, chunk_new=chunk_new, warmup=warmup, tail=tail)
    covered = []
    for ch in chunks:
        assert 0 <= ch["build_start"] <= ch["keep_start"] < ch["keep_end"] <= ch["build_end"] <= n
        assert ch["build_start"] == max(0, ch["keep_start"] - warmup)
        assert ch["build_end"] == min(n, ch["keep_end"] + tail)
        covered.extend(range(ch["keep_start"], ch["keep_end"]))
    assert covered == list(range(n))


def test_no_tiny_trailing_chunk():
    chunks = plan_chunks(1300, chunk_new=1244, warmup=756, tail=5)
    assert len(chunks) == 1
    assert chunks[0]["keep_end"] == 1300


def test_last_chunk_reaches_the_true_end_without_tail_clipping():
    chunks = plan_chunks(6037, chunk_new=1244, warmup=756, tail=5)
    assert chunks[-1]["keep_end"] == 6037
    assert chunks[-1]["build_end"] == 6037
    assert all(c["build_end"] - c["build_start"] <= 1244 + 756 + 5 + 1244 // 4 for c in chunks)


@pytest.mark.parametrize("bad", [(0, 10, 1, 1), (10, 0, 1, 1), (10, 5, -1, 1), (10, 5, 1, -1)])
def test_invalid_arguments_are_rejected(bad):
    n, chunk_new, warmup, tail = bad
    with pytest.raises(ValueError):
        plan_chunks(n, chunk_new=chunk_new, warmup=warmup, tail=tail)


def test_one_chunk_covering_everything_is_a_single_pass():
    from build_full_history_panel_v13 import plan_chunks

    chunks = plan_chunks(6037, chunk_new=7000, warmup=0, tail=0)
    assert chunks == [{"keep_start": 0, "keep_end": 6037, "build_start": 0, "build_end": 6037}]


def test_marker_save_writes_a_small_file_instead_of_a_pickle(tmp_path):
    from build_full_history_panel_v13 import _marker_save

    target = tmp_path / "panel.pt.tmp"
    _marker_save({"big": list(range(1000))}, target)
    assert target.is_file() and target.stat().st_size < 200

"""Tests for the v13 feature screening helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from validate_features_v13 import _Acc, rank_ic_columns  # noqa: E402


def test_rank_ic_matches_scipy_and_skips_constant_columns():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.standard_normal(n)
    x = rng.standard_normal((n, 5))
    x[:, 1] = y * 0.5 + rng.standard_normal(n)  # informative
    x[:, 2] = 3.0  # broadcast column: no cross-sectional IC
    x[:, 3] = np.round(x[:, 3])  # ties
    got = rank_ic_columns(x, y)
    for j in (0, 1, 3, 4):
        want = spearmanr(x[:, j], y)[0]
        assert abs(got[j] - want) < 1e-12
    assert np.isnan(got[2])
    assert np.isnan(rank_ic_columns(x[:5], y[:5])).all()


def test_accumulator_flags_a_label_leak_and_not_noise():
    rng = np.random.default_rng(1)
    acc = _Acc(3)
    for day in range(120):
        y = rng.standard_normal(200) * 0.02
        x = rng.standard_normal((200, 3))
        x[:, 2] = y + rng.standard_normal(200) * 0.01  # tomorrow's return leaked into a feature
        acc.add(x, y, quarter=8000 + day // 30)
    rows = acc.table(leak_threshold=0.10)
    assert [r["leakage_flag"] for r in rows] == [False, False, True]
    assert rows[2]["ic_mean"] > 0.5 and abs(rows[0]["ic_mean"]) < 0.03
    assert rows[2]["pct_positive_quarters"] == 1.0
    assert rows[0]["ic_days"] == 120 and rows[0]["nonfinite_cells"] == 0


def test_market_wide_channel_leaking_tomorrows_market_move_is_flagged_in_time():
    rng = np.random.default_rng(2)
    acc = _Acc(3)
    for day in range(200):
        mkt = rng.standard_normal() * 0.01  # tomorrow's market-wide move
        y = mkt + rng.standard_normal(150) * 0.02
        x = rng.standard_normal((150, 3))
        x[:, 1] = rng.standard_normal()  # honest market-wide channel (same value for every asset)
        x[:, 2] = mkt * 50.0  # market-wide channel that already knows tomorrow
        acc.add(x, y, quarter=8000 + day // 50)
    rows = acc.table(leak_threshold=0.10, ts_leak_threshold=0.15)
    assert rows[0]["ts_sessions"] == 0 and not rows[0]["ts_leakage_flag"]  # per-asset channel
    assert rows[1]["broadcast_fraction"] == 1.0 and not rows[1]["ts_leakage_flag"]
    assert rows[2]["ts_leakage_flag"] and rows[2]["ts_corr_next_mean_label"] > 0.5
    assert np.isnan(rows[2]["ic_mean"])  # no cross-sectional IC for a broadcast channel

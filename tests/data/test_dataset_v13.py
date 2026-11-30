"""Tests for the v13 dataset layer: historical stream equivalence and split cuts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mars_titan.data.dataset_v13 import (
    iter_continuous_century_sessions,
    load_v13_splits,
    split_bounds,
)
from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits
from mars_titan.data.session_store_v13 import SessionStoreWriter

DIMS = dict(
    prices_dim=24,
    fundamentals_dim=19,
    macro_dim=18,
    news_dim=8,
    charts_dim=16,
    physics_dim=40,
    context_dim=8,
    exposures_dim=4,
    rmt_dim=5,
)
REG_NAMES = [f"v10_reg_{k}" for k in range(6)]


def _modern_session(rng: np.random.Generator, day: int, n: int = 20) -> dict[str, torch.Tensor]:
    return {
        "day_int": torch.tensor(day, dtype=torch.int64),
        "asset_ids": torch.arange(n, dtype=torch.int64),
        "prices": torch.from_numpy(rng.standard_normal((n, 24)).astype(np.float32)),
        "fundamentals": torch.from_numpy(rng.standard_normal((n, 19)).astype(np.float32)),
        "macro": torch.from_numpy(rng.standard_normal((n, 18)).astype(np.float32)),
        "news": torch.from_numpy(rng.standard_normal((n, 8)).astype(np.float32)),
        "charts": torch.from_numpy(rng.standard_normal((n, 16)).astype(np.float32)),
        "physics_v4": torch.from_numpy(rng.standard_normal((n, 40)).astype(np.float32)),
        "high_snr_context": torch.from_numpy(rng.standard_normal((n, 8)).astype(np.float32)),
        "exposures": torch.from_numpy(rng.standard_normal((n, 4)).astype(np.float32)),
        "rmt_loadings": torch.from_numpy(rng.standard_normal((n, 5)).astype(np.float32)),
        "modality_mask": torch.ones((n, 5), dtype=torch.bool),
        "modality_age": torch.ones((n, 5), dtype=torch.float32),
        "realized_vol": torch.full((n,), 0.02),
        "adv_usd": torch.full((n,), 1e7),
        "target_returns": torch.zeros((n, 6)),
        "horizon_mask": torch.ones((n, 6)),
        "target_valid_mask": torch.ones(n, dtype=torch.bool),
    }


def _century_payload(rng: np.random.Generator, n_sessions: int = 30) -> dict:
    names = [f"H{k:03d}" for k in range(60)] + ["T0003", "T0007"]  # two tickers continue
    sessions = []
    for i in range(n_sessions):
        n = int(rng.integers(18, 50))
        assets = list(rng.permutation(names)[:n])
        x = rng.standard_normal((n, 9 + 6)).astype(np.float32) * 3.0
        x[rng.random((n, 15)) < 0.05] = np.nan
        y = (rng.standard_normal(n) * 0.2).astype(np.float32)
        y[rng.random(n) < 0.1] = np.nan
        day = 10_000 + i
        date = np.datetime64("1970-01-01") + np.timedelta64(day, "D")
        sessions.append(
            {
                "date": str(date),
                "day_int": day,
                "assets": assets,
                "x": torch.from_numpy(x),
                "y": torch.from_numpy(y),
            }
        )
    return {"market": "US", "sessions": sessions, "regime_feature_names": REG_NAMES}


def _splits(rng: np.random.Generator) -> dict:
    return {
        "market": "US",
        "tickers": [f"T{k:04d}" for k in range(20)],
        "dims": dict(DIMS),
        "daily_v9_dims": (6, 10),
        "daily_v9_regime_names": [
            REG_NAMES[2],
            "other_a",
            REG_NAMES[0],
            "other_b",
            REG_NAMES[5],
            "other_c",
        ],
        "train": [_modern_session(rng, 10_957 + k) for k in range(3)],
        "val": [],
        "cal": [],
        "eval": [],
    }


@pytest.mark.parametrize("cap", [0, 25])
def test_stream_matches_reference_prepend_bit_for_bit(tmp_path, cap):
    rng = np.random.default_rng(11)
    payload = _century_payload(rng)
    pt = tmp_path / "century.pt"
    torch.save(payload, pt)
    base = _splits(np.random.default_rng(5))
    ref = prepend_continuous_century_to_splits(
        {**base, "train": list(base["train"])},
        pt,
        market="US",
        max_pre_sessions=0,
        max_assets_per_session=cap,
    )
    n_pre = int(ref["continuous_century_prepended"])
    want = ref["train"][:n_pre]
    got = list(
        iter_continuous_century_sessions(
            payload,
            market="US",
            dims=base["dims"],
            modern_tickers=base["tickers"],
            first_modern_session=base["train"][0],
            daily_v9_dims=base["daily_v9_dims"],
            daily_v9_regime_names=base["daily_v9_regime_names"],
            max_assets_per_session=cap,
        )
    )
    assert n_pre > 0 and len(got) == n_pre
    for a, b in zip(got, want, strict=True):
        assert set(a) == set(b)
        for key in a:
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
            assert a[key].numpy().tobytes() == b[key].numpy().tobytes(), key


def test_split_bounds_follow_the_reference_rule():
    assert split_bounds(2100) == (1608, 1728, 1848)
    assert split_bounds(6037) == (5545, 5665, 5785)
    assert split_bounds(300) == (1, 1, 48)


def test_load_v13_splits_cuts_and_prepends(tmp_path):
    rng = np.random.default_rng(3)
    root = tmp_path / "store" / "US"
    wm = SessionStoreWriter(root / "modern", meta={"market": "US", "splits_meta": {"dims": DIMS}})
    for k in range(600):
        wm.append(_modern_session(rng, 11_000 + k, n=17))
    wm.close()
    wc = SessionStoreWriter(root / "century", meta={"market": "US"})
    for k in range(40):
        wc.append(_modern_session(rng, 9_000 + k, n=16))
    wc.close()

    a = load_v13_splits("US", "v13_moderno_2000", tmp_path, purge_sessions=0, embargo_sessions=0)
    assert (len(a["train"]), len(a["val"]), len(a["cal"]), len(a["eval"])) == (108, 120, 120, 252)
    assert a["continuous_century_prepended"] == 0 and a["dims"] == DIMS
    assert int(a["eval"][-1]["day_int"]) == 11_599

    b = load_v13_splits("US", "v13_continuo_1926", tmp_path, purge_sessions=0, embargo_sessions=0)
    assert len(b["train"]) == 148 and b["continuous_century_prepended"] == 40
    days = b["train"].day_ints()
    assert np.all(np.diff(days) > 0) and int(days[0]) == 9_000 and int(days[40]) == 11_000
    assert len(b["train"][:-5]) == 143

    with pytest.raises(ValueError):
        load_v13_splits("US", "v10_modern_2000", tmp_path)
    with pytest.raises(ValueError):
        load_v13_splits("US", "v14_crypto_24x7", tmp_path)


def test_purge_drops_the_last_session_before_each_boundary_and_never_touches_eval(tmp_path):
    rng = np.random.default_rng(8)
    wm = SessionStoreWriter(
        tmp_path / "store" / "CN" / "modern", meta={"market": "CN", "splits_meta": {"dims": DIMS}}
    )
    for k in range(600):
        wm.append(_modern_session(rng, 12_000 + k, n=17))
    wm.close()
    ref = load_v13_splits("CN", "v13_moderno_2000", tmp_path, purge_sessions=0, embargo_sessions=0)
    cut_p1_e0 = load_v13_splits(
        "CN", "v13_moderno_2000", tmp_path, purge_sessions=1, embargo_sessions=0
    )
    assert cut_p1_e0["purge_sessions"] == 1
    assert cut_p1_e0["embargo_sessions"] == 0
    assert (
        len(cut_p1_e0["train"]),
        len(cut_p1_e0["val"]),
        len(cut_p1_e0["cal"]),
        len(cut_p1_e0["eval"]),
    ) == (107, 119, 119, 252)
    assert np.array_equal(cut_p1_e0["eval"].day_ints(), ref["eval"].day_ints())
    for name in ("train", "val", "cal"):
        assert np.array_equal(cut_p1_e0[name].day_ints(), ref[name].day_ints()[:-1])

    cut = load_v13_splits("CN", "v13_moderno_2000", tmp_path)  # default: purge=1, embargo=5
    assert cut["purge_sessions"] == 1
    assert cut["embargo_sessions"] == 5
    assert (len(cut["train"]), len(cut["val"]), len(cut["cal"]), len(cut["eval"])) == (
        102,
        114,
        114,
        252,
    )
    assert np.array_equal(cut["eval"].day_ints(), ref["eval"].day_ints())
    for name in ("train", "val", "cal"):
        assert np.array_equal(cut[name].day_ints(), ref[name].day_ints()[:-6])
    # the label of the last kept session + 5-session embargo is realised strictly before next split
    assert int(cut["train"].day_ints()[-1]) + 6 < int(cut["val"].day_ints()[0])
    assert int(cut["val"].day_ints()[-1]) + 6 < int(cut["cal"].day_ints()[0])
    assert int(cut["cal"].day_ints()[-1]) + 6 < int(cut["eval"].day_ints()[0])
    assert cut["dataset_sha256"] != ref["dataset_sha256"]
    assert cut["dataset_sha256"] != cut_p1_e0["dataset_sha256"]
    with pytest.raises(ValueError):
        load_v13_splits("CN", "v13_moderno_2000", tmp_path, purge_sessions=-1)
    with pytest.raises(ValueError):
        load_v13_splits("CN", "v13_moderno_2000", tmp_path, embargo_sessions=-1)


def test_bridged_tape_is_accepted_only_up_to_the_first_modern_session():
    rng = np.random.default_rng(21)
    base = _splits(np.random.default_rng(5))
    # label warm-up: the first valid modern session is epoch day 11_100 (2000-05-23)
    base["train"] = [_modern_session(np.random.default_rng(9), 11_100 + k) for k in range(3)]
    payload = _century_payload(rng, n_sessions=6)  # days 10_000..10_005, all before the cut
    extra = _century_payload(rng, n_sessions=4)["sessions"]
    for k, s in enumerate(extra):  # bridge: 2000-01-04.., after the cut, before day 11_100
        day = 10_960 + k
        s["day_int"] = day
        s["date"] = str(np.datetime64("1970-01-01") + np.timedelta64(day, "D"))
    payload["sessions"] = payload["sessions"] + extra
    kwargs = dict(
        market="US",
        dims=base["dims"],
        modern_tickers=base["tickers"],
        first_modern_session=base["train"][0],
        daily_v9_dims=base["daily_v9_dims"],
        daily_v9_regime_names=base["daily_v9_regime_names"],
    )
    with pytest.raises(ValueError):  # dates past the cut without a declared bridge end
        list(iter_continuous_century_sessions(payload, **kwargs))
    payload["tape_end_exclusive"] = str(np.datetime64("1970-01-01") + np.timedelta64(11_100, "D"))
    got = list(iter_continuous_century_sessions(payload, **kwargs))
    days = [int(s["day_int"]) for s in got]
    assert days == sorted(days) and days[-1] == 10_963 and len(got) == 10
    payload["tape_end_exclusive"] = "2000-01-03"  # not the first modern session: fail closed
    with pytest.raises(ValueError):
        list(iter_continuous_century_sessions(payload, **kwargs))

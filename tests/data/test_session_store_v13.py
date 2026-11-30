"""Round-trip and laziness tests for the v13 disk-backed session store."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mars_titan.data.session_store_v13 import (
    SessionSequence,
    SessionStore,
    SessionStoreWriter,
)


def _session(rng: np.random.Generator, day: int, n: int, *, legacy_keys: bool = False) -> dict:
    phys = rng.standard_normal((n, 12)).astype(np.float32)
    phys[:, 3:9] = 0.0  # zero-padded modality block
    phys[0, 10] = np.nan
    phys[:, 11] = -0.0  # negative zero must survive bit-for-bit
    sess = {
        "day_int": torch.tensor(day, dtype=torch.int64),
        "asset_ids": torch.from_numpy(rng.permutation(5000)[:n].astype(np.int64)),
        "prices": torch.from_numpy(rng.standard_normal((n, 4)).astype(np.float32)),
        "news": torch.zeros((n, 3), dtype=torch.float32),
        "physics_v4": torch.from_numpy(phys),
        "modality_mask": torch.from_numpy(rng.random((n, 5)) > 0.5),
        "realized_vol": torch.from_numpy(rng.random(n).astype(np.float32)),
        "tf": torch.from_numpy(rng.standard_normal((n, 2, 3)).astype(np.float32)),
        "regime": torch.from_numpy(rng.standard_normal(6).astype(np.float32)),
    }
    if not legacy_keys:
        sess["target_valid_mask"] = torch.from_numpy(rng.random(n) > 0.1)
    return sess


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return a.numpy().tobytes() == b.numpy().tobytes()


@pytest.fixture
def written(tmp_path):
    rng = np.random.default_rng(7)
    sessions = [
        _session(rng, 9000 + d, int(rng.integers(16, 60)), legacy_keys=d < 9) for d in range(40)
    ]
    writer = SessionStoreWriter(tmp_path / "store", chunk_rows=300, meta={"market": "XX"})
    for s in sessions:
        writer.append(s)
    manifest = writer.close()
    return tmp_path / "store", sessions, manifest


def test_round_trip_is_bit_exact_for_every_key(written):
    root, sessions, manifest = written
    store = SessionStore(root)
    assert len(store) == len(sessions) == manifest["n_sessions"]
    assert len(manifest["chunks"]) > 3  # several chunks, including a schema change
    for i, want in enumerate(sessions):
        got = store.get(i)
        assert set(got) == set(want)
        for key, val in want.items():
            assert _bit_equal(got[key], val), (i, key)


def test_zero_columns_are_not_written_to_disk(written):
    root, _sessions, manifest = written
    km = manifest["chunks"][0]["keys"]
    assert km["news"]["support"] == []
    assert km["physics_v4"]["support"] != "all"
    assert 11 in km["physics_v4"]["support"]  # -0.0 column kept
    assert 10 in km["physics_v4"]["support"]  # NaN column kept
    assert not set(km["physics_v4"]["support"]) & {3, 4, 5, 6, 7, 8}
    data = np.load(root / manifest["chunks"][0]["dir"] / "news.npy")
    assert data.shape[1] == 0


def test_sequence_index_slice_iter_and_concat(written):
    root, sessions, _ = written
    store = SessionStore(root)
    seq = SessionSequence.from_store(store)
    assert len(seq) == len(sessions)
    assert _bit_equal(seq[-1]["prices"], sessions[-1]["prices"])
    head = seq[:-5]
    assert isinstance(head, SessionSequence) and len(head) == len(sessions) - 5
    assert _bit_equal(head[3]["physics_v4"], sessions[3]["physics_v4"])
    window = seq[10:22]
    assert [int(s["day_int"]) for s in window] == [9010 + k for k in range(12)]
    both = seq[30:] + seq[:4]
    assert len(both) == 14
    assert int(both[10]["day_int"]) == 9000
    assert np.array_equal(both.day_ints()[:3], np.array([9030, 9031, 9032]))
    assert both.n_rows() == sum(int(s["asset_ids"].shape[0]) for s in sessions[30:] + sessions[:4])
    with pytest.raises(IndexError):
        _ = seq[len(sessions)]


def test_transforms_apply_lazily_and_do_not_touch_the_store(written):
    root, sessions, _ = written
    store = SessionStore(root)

    def add_flag(sess):
        sess["extra"] = torch.ones(sess["asset_ids"].shape[0], 2)
        return sess

    seq = SessionSequence.from_store(store, transforms=[add_flag])
    assert seq[5]["extra"].shape == (sessions[5]["asset_ids"].shape[0], 2)
    assert "extra" not in store.get(5)
    assert seq[2:4][0]["extra"].shape[1] == 2


def test_writer_rejects_out_of_order_and_post_2023_sessions(tmp_path):
    rng = np.random.default_rng(1)
    writer = SessionStoreWriter(tmp_path / "s")
    writer.append(_session(rng, 100, 20))
    with pytest.raises(ValueError):
        writer.append(_session(rng, 100, 20))
    with pytest.raises(RuntimeError):
        writer.append(_session(rng, 19723, 20))


def test_file_hashes_detect_corruption(written):
    root, _, manifest = written
    store = SessionStore(root)
    assert store.verify_files() > 0
    victim = root / manifest["chunks"][1]["dir"] / "prices.npy"
    raw = bytearray(victim.read_bytes())
    raw[-1] ^= 0xFF
    victim.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError):
        SessionStore(root).verify_files()

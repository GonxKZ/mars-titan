"""Tests for the v13 feature-block join (physics and adapter-key modes)."""

from __future__ import annotations

import hashlib
import json
import pickle

import numpy as np
import pytest
import torch

from mars_titan.data.dataset_v13 import (
    BlockAugmenter,
    available_blocks,
    build_block_transforms,
    load_v13_splits,
)
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter

T, N = 40, 12
EPOCHS = np.arange(15_000, 15_000 + T, dtype=np.int64)
TICKERS = [f"T{k:03d}" for k in range(N)]


def _write_block(root, name, feats, mask, *, epochs=EPOCHS, verified=True):
    bdir = root / "blocks" / "US" / name
    bdir.mkdir(parents=True)
    np.save(bdir / "features.npy", feats)
    np.save(bdir / "mask.npy", mask)
    files = {}
    for fname in ("features.npy", "mask.npy"):
        files[fname] = {"sha256": hashlib.sha256((bdir / fname).read_bytes()).hexdigest()}
    man = {
        "feature_names": [f"{name}_{k}" for k in range(feats.shape[-1])],
        "session_epochs_sha256": hashlib.sha256(epochs.astype("<i8").tobytes()).hexdigest(),
        "files": files,
    }
    (bdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    if verified:
        (bdir / "VERIFIED.json").write_text("{}", encoding="utf-8")
    return bdir


def _session(rng, day, ids, phys_dim=6):
    n = len(ids)
    return {
        "day_int": torch.tensor(day, dtype=torch.int64),
        "asset_ids": torch.tensor(ids, dtype=torch.int64),
        "physics_v4": torch.from_numpy(rng.standard_normal((n, phys_dim)).astype(np.float32)),
        "prices": torch.from_numpy(rng.standard_normal((n, 3)).astype(np.float32)),
        "target_valid_mask": torch.ones(n, dtype=torch.bool),
    }


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(0)
    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", EPOCHS.astype(np.int32))
    (gdir / "tickers.json").write_text(json.dumps(TICKERS), encoding="utf-8")
    cf = rng.standard_normal((T, 5)).astype(np.float32)
    cm = (rng.random((T, 5)) > 0.3).astype(np.uint8)
    cf[cm == 0] = 0.0
    qf = rng.standard_normal((T, N, 4)).astype(np.float32)
    qm = (rng.random((T, N, 4)) > 0.2).astype(np.uint8)
    qf[qm == 0] = 0.0
    tf = rng.standard_normal((T, N, 2, 3)).astype(np.float32)
    tm = (rng.random((T, N, 2)) > 0.5).astype(np.uint8)
    _write_block(tmp_path, "crypto_context", cf, cm)
    _write_block(tmp_path, "quant40", qf, qm)
    _write_block(tmp_path, "intraday_10tf", tf, tm, verified=False)
    return tmp_path, {"c": (cf, cm), "q": (qf, qm), "t": (tf, tm)}


def test_only_verified_blocks_are_listed(root):
    path, _ = root
    assert available_blocks(path, "US") == ["crypto_context", "quant40"]
    assert available_blocks(path, "US", verified_only=False) == [
        "crypto_context",
        "quant40",
        "intraday_10tf",
    ]
    assert [type(t) for t in build_block_transforms("US", path, scale="none")] == [BlockAugmenter]
    assert build_block_transforms("CN", path) == []
    with pytest.raises(ValueError):
        build_block_transforms("US", path, ["nope"])


def test_physics_mode_appends_features_then_mask_in_order(root):
    path, arrs = root
    rng = np.random.default_rng(1)
    aug = build_block_transforms("US", path, ["quant40", "crypto_context"], scale="none")[0]
    assert [b.name for b in aug.blocks] == ["crypto_context", "quant40"]  # canonical order
    assert aug.extra_physics_dim == 5 + 5 + 4 + 4
    ids = [7, 0, 11, 3]
    base = _session(rng, int(EPOCHS[9]), ids)
    want_phys = base["physics_v4"].clone()
    out = aug(dict(base))
    cf, cm = arrs["c"]
    qf, qm = arrs["q"]
    want = np.concatenate(
        [
            want_phys.numpy(),
            np.repeat(cf[9][None], 4, 0),
            np.repeat(cm[9][None], 4, 0).astype(np.float32),
            qf[9, ids],
            qm[9, ids].astype(np.float32),
        ],
        axis=1,
    )
    assert out["physics_v4"].dtype == torch.float32
    assert out["physics_v4"].numpy().tobytes() == want.tobytes()
    assert aug.layout["quant40"]["physics_offset"] == 10


def test_sessions_and_assets_outside_the_grid_get_exact_zeros_and_mask_zero(root):
    path, arrs = root
    rng = np.random.default_rng(2)
    aug = build_block_transforms("US", path, scale="none")[0]
    old = aug(_session(rng, 9_000, [0, 1, 10_050]))  # historical day, not in the grid
    assert torch.count_nonzero(old["physics_v4"][:, 6:]) == 0
    mixed = aug(_session(rng, int(EPOCHS[3]), [2, 10_050, 5]))  # one historical-only asset
    q = mixed["physics_v4"][:, 6 + 10 :]
    assert torch.count_nonzero(q[1]) == 0
    assert q[0, :4].numpy().tobytes() == arrs["q"][0][3, 2].tobytes()
    c = mixed["physics_v4"][:, 6 : 6 + 5]
    assert c[1].numpy().tobytes() == arrs["c"][0][3].tobytes()  # market context reaches every row


def test_keys_mode_emits_adapter_keys_with_original_shapes(root):
    path, arrs = root
    rng = np.random.default_rng(3)
    aug = build_block_transforms(
        "US", path, ["crypto_context", "quant40", "intraday_10tf"], mode="keys", scale="none"
    )[0]
    assert aug.extra_physics_dim == 10  # only the session-level block goes to physics
    ids = [4, 9]
    out = aug(_session(rng, int(EPOCHS[20]), ids))
    assert out["physics_v4"].shape == (2, 16)
    assert out["obsessive_quant_features"].numpy().tobytes() == arrs["q"][0][20, ids].tobytes()
    assert out["obsessive_quant_mask"].shape == (2, 4)
    assert out["multires_10tf_features"].shape == (2, 2, 3)
    assert out["multires_10tf_observed_mask"].shape == (2, 2)
    want_m = arrs["t"][1][20, ids].astype(np.float32)
    assert out["multires_10tf_observed_mask"].numpy().tobytes() == want_m.tobytes()


def test_grid_mismatch_fails_closed(root, tmp_path):
    path, arrs = root
    bad = path / "blocks" / "US" / "quantmind"
    _write_block(path, "quantmind", arrs["q"][0], arrs["q"][1], epochs=EPOCHS + 1)
    assert bad.is_dir()
    with pytest.raises(ValueError):
        build_block_transforms("US", path, ["quantmind"], scale="none")


def test_load_v13_splits_updates_dims_layout_and_fingerprint(root):
    path, arrs = root
    rng = np.random.default_rng(4)
    dims = {"physics_dim": 6, "prices_dim": 3}
    writer = SessionStoreWriter(
        path / "store" / "US" / "modern",
        meta={"market": "US", "splits_meta": {"dims": dims, "dataset_sha256": "abc"}},
    )
    for k in range(T - 1):
        writer.append(_session(rng, int(EPOCHS[k]), list(range(N))))
    writer.close()
    plain = load_v13_splits("US", "v13_moderno_2000", path)
    with_blocks = load_v13_splits(
        "US", "v13_moderno_2000", path, transforms=build_block_transforms("US", path, scale="none")
    )
    assert plain["dims"]["physics_dim"] == 6 and "block_layout" not in plain
    assert with_blocks["dims"]["physics_dim"] == 6 + 18
    assert with_blocks["block_layout"]["crypto_context"]["physics_offset"] == 6
    assert with_blocks["block_layout"]["quant40"]["physics_offset"] == 16
    assert with_blocks["dataset_sha256"] != plain["dataset_sha256"]
    assert with_blocks["base_dataset_sha256"] == "abc"
    sess = with_blocks["eval"][-1]
    assert sess["physics_v4"].shape == (N, 24)
    qf = arrs["q"][0]
    assert sess["physics_v4"][:, 16:20].numpy().tobytes() == qf[T - 2].tobytes()
    assert (
        load_v13_splits("US", "v13_moderno_2000", path)["dataset_sha256"] == plain["dataset_sha256"]
    )


def test_store_and_augmenter_pickle_without_copying_arrays(root):
    path, _ = root
    rng = np.random.default_rng(5)
    writer = SessionStoreWriter(path / "s", meta={"market": "US"})
    for k in range(5):
        writer.append(_session(rng, 100 + k, [0, 1, 2]))
    writer.close()
    store = SessionStore(path / "s")
    first = store.get(0)
    clone = pickle.loads(pickle.dumps(store))
    assert clone.get(0)["physics_v4"].numpy().tobytes() == first["physics_v4"].numpy().tobytes()
    aug = build_block_transforms("US", path, scale="none")[0]
    blob = pickle.dumps(aug)
    assert len(blob) < 20_000  # paths and metadata only, never the arrays
    again = pickle.loads(blob)
    s = _session(rng, int(EPOCHS[1]), [1, 2])
    a = aug(dict(s))["physics_v4"]
    b = again(dict(s))["physics_v4"]
    assert a.numpy().tobytes() == b.numpy().tobytes()


def test_block_with_its_own_calendar_joins_by_day(root):
    path, _ = root
    rng = np.random.default_rng(6)
    hist = np.arange(9_000, 9_030, dtype=np.int64)  # historical calendar, not the panel grid
    hf = rng.standard_normal((30, 3)).astype(np.float32)
    hm = np.ones((30, 3), dtype=np.uint8)
    bdir = _write_block(path, "century_regime", hf, hm, epochs=hist)
    np.save(bdir / "session_epochs.npy", hist)
    aug = build_block_transforms("US", path, ["century_regime"], scale="none")[0]
    assert aug.layout["century_regime"]["on_panel_grid"] is False
    old = aug(_session(rng, 9_007, [10_001, 10_002]))
    assert old["physics_v4"][:, 6:9].numpy().tobytes() == np.repeat(hf[7][None], 2, 0).tobytes()
    assert old["physics_v4"][:, 9:].numpy().tobytes() == np.ones((2, 3), np.float32).tobytes()
    modern = aug(_session(rng, int(EPOCHS[5]), [0, 1]))
    assert torch.count_nonzero(modern["physics_v4"][:, 6:]) == 0


def test_per_asset_block_with_other_asset_order_fails_closed(root):
    path, arrs = root
    bdir = path / "blocks" / "US" / "quant40"
    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    man["tickers_sha256"] = "0" * 64
    (bdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(ValueError):
        build_block_transforms("US", path, ["quant40"], scale="none")
    good = hashlib.sha256((path / "grid" / "US" / "tickers.json").read_bytes()).hexdigest()
    man["tickers_sha256"] = good
    (bdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert build_block_transforms("US", path, ["quant40"], scale="none")[0].extra_physics_dim == 8

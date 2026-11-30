"""Tests for the train-only robust scalers of the v13 feature blocks."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from fit_block_scalers_v13 import fit_block_scaler, robust_center_scale  # noqa: E402

from mars_titan.data.dataset_v13 import (  # noqa: E402
    SCALER_FILE,
    FeatureBlock,
    build_block_transforms,
)

T, N = 300, 20
EPOCHS = np.arange(16_000, 16_000 + T, dtype=np.int64)
FIT_BEFORE = int(EPOCHS[200])


def _block(root, name, feats, mask):
    bdir = root / "blocks" / "US" / name
    bdir.mkdir(parents=True, exist_ok=True)
    np.save(bdir / "features.npy", feats)
    np.save(bdir / "mask.npy", mask)
    files = {
        f: {"sha256": hashlib.sha256((bdir / f).read_bytes()).hexdigest()}
        for f in ("features.npy", "mask.npy")
    }
    man = {
        "feature_names": [f"{name}_{k}" for k in range(feats.shape[-1])],
        "session_epochs_sha256": hashlib.sha256(EPOCHS.astype("<i8").tobytes()).hexdigest(),
        "files": files,
    }
    (bdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return bdir


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(0)
    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", EPOCHS.astype(np.int32))
    (gdir / "tickers.json").write_text(json.dumps([f"T{k}" for k in range(N)]), encoding="utf-8")
    qf = (
        rng.standard_normal((T, N, 3)) * np.array([0.002, 1.0, 50.0]) + np.array([0.01, 0, 5])
    ).astype(np.float32)
    qm = (rng.random((T, N, 3)) > 0.2).astype(np.uint8)
    qf[qm == 0] = 0.0
    tf = (rng.standard_normal((T, N, 2, 3)) * 7.0).astype(np.float32)
    tm = (rng.random((T, N, 2)) > 0.4).astype(np.uint8)
    tf[np.repeat(tm[..., None], 3, axis=-1) == 0] = 0.0
    return (
        tmp_path,
        _block(tmp_path, "quant40", qf, qm),
        _block(tmp_path, "intraday_10tf", tf, tm),
        qf,
        qm,
    )


def _fit(bdir, **kw):
    blk = FeatureBlock(bdir, grid_epochs=EPOCHS, n_assets=N)
    res = fit_block_scaler(blk, EPOCHS, fit_before_day=FIT_BEFORE, **kw)
    (bdir / SCALER_FILE).write_text(json.dumps(res), encoding="utf-8")
    return res


def test_robust_center_scale_falls_back_without_dividing_by_zero():
    rng = np.random.default_rng(1)
    med, sc, how = robust_center_scale(rng.standard_normal(5000) * 3.0 + 2.0)
    assert how == "mad" and abs(med - 2.0) < 0.2 and abs(sc - 3.0) < 0.2
    spiky = np.zeros(1000)
    spiky[:100] = rng.standard_normal(100)
    assert robust_center_scale(spiky)[2] == "std"  # MAD and IQR are both zero here
    assert robust_center_scale(np.full(500, 4.0)) == (4.0, 1.0, "constant")


def test_scaler_is_fitted_only_before_the_validation_period(root):
    path, qdir, _tdir, qf, qm = root
    a = _fit(qdir)
    assert a["last_session_day"] < FIT_BEFORE and a["rule"] == ["mad", "mad", "mad"]
    # rewriting every value from the fit boundary onwards (same file hash is not needed here)
    feats = np.load(qdir / "features.npy")
    feats[200:] = feats[200:] * 1000.0 + 77.0
    np.save(qdir / "features.npy", feats)
    blk = FeatureBlock(qdir, grid_epochs=EPOCHS, n_assets=N)
    b = fit_block_scaler(blk, EPOCHS, fit_before_day=FIT_BEFORE)
    assert a["center"] == b["center"] and a["scale"] == b["scale"]
    assert abs(a["scale"][0] - 0.002) < 0.0005 and abs(a["scale"][2] - 50.0) < 10.0


def test_physics_mode_standardises_observed_cells_and_keeps_masked_zeros(root):
    path, qdir, _tdir, qf, qm = root
    sc = _fit(qdir)
    aug = build_block_transforms("US", path, ["quant40"])[0]
    ids = [3, 19, 0]
    sess = {
        "day_int": torch.tensor(int(EPOCHS[250]), dtype=torch.int64),
        "asset_ids": torch.tensor(ids, dtype=torch.int64),
        "physics_v4": torch.zeros((3, 2), dtype=torch.float32),
    }
    out = aug(sess)["physics_v4"].numpy()
    c = np.asarray(sc["center"], dtype=np.float32)
    s = np.asarray(sc["scale"], dtype=np.float32)
    raw, obs = qf[250, ids], qm[250, ids] > 0
    want = np.where(obs, (raw - c[None]) / s[None], np.float32(0.0)).astype(np.float32)
    assert out[:, 2:5].tobytes() == want.tobytes()
    assert out[:, 5:8].tobytes() == qm[250, ids].astype(np.float32).tobytes()
    assert np.abs(out[:, 2:5][obs]).max() < 12.0 and (out[:, 2:5][~obs] == 0).all()
    assert aug.layout["quant40"]["scaler_sha256"] != ""
    raw_aug = build_block_transforms("US", path, ["quant40"], scale="none")[0]
    assert raw_aug.fingerprint() != aug.fingerprint()


def test_mask_per_timeframe_is_expanded_to_its_channels(root):
    path, _qdir, tdir, _qf, _qm = root
    sc = _fit(tdir)
    assert len(sc["center"]) == 6
    aug = build_block_transforms("US", path, ["intraday_10tf"])[0]
    sess = {
        "day_int": torch.tensor(int(EPOCHS[10]), dtype=torch.int64),
        "asset_ids": torch.arange(N, dtype=torch.int64),
        "physics_v4": torch.zeros((N, 1), dtype=torch.float32),
    }
    out = aug(sess)["physics_v4"].numpy()
    feats, mask = out[:, 1:7].reshape(N, 2, 3), out[:, 7:9]
    assert (feats[mask == 0] == 0).all() and np.abs(feats[mask > 0]).max() > 0


def test_missing_or_stale_scaler_fails_closed(root):
    path, qdir, _tdir, _qf, _qm = root
    with pytest.raises(FileNotFoundError):
        build_block_transforms("US", path, ["quant40"])
    sc = _fit(qdir)
    sc["features_sha256"] = "0" * 64
    (qdir / SCALER_FILE).write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(ValueError):
        build_block_transforms("US", path, ["quant40"])

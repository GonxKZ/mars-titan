"""Wave B zero-copy SessionStore, FeatureBlock CSR/overlay, and BlockAugmenter tests."""

from __future__ import annotations

import gc
import hashlib
import json
import pickle
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mars_titan.data.csr_block_v14 import (
    pack_mask_bits,
    unpack_mask_bits,
    unpack_mask_bits_f32,
    unpack_mask_bits_view,
    write_csr_feature_block,
)
from mars_titan.data.dataset_v13 import (
    BLOCK_ORDER,
    BlockAugmenter,
    FeatureBlock,
    build_block_transforms,
    epochs_sha256,
    load_v13_splits,
    materialize_physics_v4,
)
from mars_titan.data.session_store_v13 import (
    SessionSequence,
    SessionStore,
    SessionStoreWriter,
    _SlabPool,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_dense_block(
    block_dir: Path,
    *,
    epochs: np.ndarray,
    features: np.ndarray,
    mask: np.ndarray,
    feature_names: list[str],
    tickers: list[str] | None = None,
) -> None:
    block_dir.mkdir(parents=True, exist_ok=True)
    f32 = np.ascontiguousarray(features, dtype=np.float32)
    m8 = np.ascontiguousarray(mask, dtype=np.uint8)
    np.save(block_dir / "features.npy", f32)
    np.save(block_dir / "mask.npy", m8)
    np.save(block_dir / "session_epochs.npy", epochs.astype(np.int64))
    man: dict[str, Any] = {
        "session_epochs_sha256": epochs_sha256(epochs),
        "feature_names": feature_names,
        "files": {
            "features.npy": {"sha256": _sha256_file(block_dir / "features.npy")},
            "mask.npy": {"sha256": _sha256_file(block_dir / "mask.npy")},
            "session_epochs.npy": {"sha256": _sha256_file(block_dir / "session_epochs.npy")},
        },
    }
    if tickers is not None:
        man["tickers_sha256"] = _sha256_bytes(json.dumps(tickers).encode("utf-8"))
    (block_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def _write_scaler(block_dir: Path, center: np.ndarray, scale: np.ndarray) -> None:
    man = json.loads((block_dir / "manifest.json").read_text(encoding="utf-8"))
    sc = {
        "features_sha256": man["files"]["features.npy"]["sha256"],
        "center": [float(x) for x in center.tolist()],
        "scale": [float(x) for x in scale.tolist()],
    }
    (block_dir / "scaler_train.json").write_text(json.dumps(sc), encoding="utf-8")


def _dense_to_csr_arrays(
    features: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert `[T, N, *fshape]` / `[T, N, *mshape]` dense arrays to CSR payloads."""
    t_len, n_assets = int(features.shape[0]), int(features.shape[1])
    indptr = np.zeros(t_len + 1, dtype=np.int64)
    aids_l: list[np.ndarray] = []
    f_l: list[np.ndarray] = []
    m_l: list[np.ndarray] = []
    pos = 0
    for t in range(t_len):
        m_flat = mask[t].reshape(n_assets, -1)
        act = np.flatnonzero(m_flat.any(axis=1)).astype(np.int32)
        if act.size:
            aids_l.append(act)
            f_l.append(features[t, act])
            m_l.append(mask[t, act])
            pos += int(act.size)
        indptr[t + 1] = pos
    f_shape = features.shape[2:]
    m_shape = mask.shape[2:]
    if aids_l:
        return (
            indptr,
            np.concatenate(aids_l),
            np.concatenate(f_l, axis=0).astype(np.float32),
            np.concatenate(m_l, axis=0).astype(np.uint8),
        )
    return (
        indptr,
        np.zeros((0,), dtype=np.int32),
        np.zeros((0, *f_shape), dtype=np.float32),
        np.zeros((0, *m_shape), dtype=np.uint8),
    )


def test_slab_pool_zero_aliasing_slice_views_and_cross_thread_recycling() -> None:
    """_SlabPool never recycles while any tensor or slice view is live and is thread-safe."""
    pool = _SlabPool(max_slabs=2, max_slab_bytes=1024 * 1024)

    # 1. Holding a numpy view OR torch slice view keeps the backing slab alive (no premature reuse)
    a0, t0 = pool.acquire_f32((16, 32))
    t0.fill_(7.5)
    view = t0[2:5, 4:9]
    del t0
    gc.collect()
    assert len(pool._free_list()) == 0
    del a0
    gc.collect()
    assert len(pool._free_list()) == 0
    assert float(view[0, 0].item()) == 7.5

    # Dropping last view returns slab to free list
    del view
    gc.collect()
    assert len(pool._free_list()) == 1

    # 2. Holding 5 live tensors > max_slabs=2 has zero aliasing
    live = []
    for k in range(5):
        arr, ten = pool.acquire_f32((16, 32))
        arr.fill(float(k + 1))
        live.append(ten)
    assert [float(t[0, 0].item()) for t in live] == [1.0, 2.0, 3.0, 4.0, 5.0]
    del live, arr, ten
    gc.collect()
    assert len(pool._free_list()) == 2

    # 3. Cross-thread producer -> consumer recycling (PrefetchSessions pattern)
    q: queue.Queue[tuple[int, torch.Tensor] | None] = queue.Queue(maxsize=2)
    errors: list[BaseException] = []

    def _producer() -> None:
        try:
            for step in range(25):
                arr, ten = pool.acquire_f32((32, 64))
                arr.fill(float(step))
                q.put((step, ten))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            q.put(None)

    th = threading.Thread(target=_producer)
    th.start()
    seen = 0
    while True:
        item = q.get()
        if item is None:
            break
        step, ten = item
        assert float(ten[0, 0].item()) == float(step)
        assert float(ten[-1, -1].item()) == float(step)
        seen += 1
        del ten
    th.join()
    assert not errors and seen == 25

    # 4. Empty (0-row) and oversized (> max_slab_bytes) requests fall back cleanly
    a_empty, t_empty = pool.acquire_f32((0, 32))
    assert a_empty.shape == (0, 32) and tuple(t_empty.shape) == (0, 32)
    _, t_big = pool.acquire_f32((1024, 512))  # 2 MiB > 1 MiB cap
    assert tuple(t_big.shape) == (1024, 512)


def test_session_store_compiled_runs_bit_exact_and_pickle_safe(tmp_path: Path) -> None:
    """Compiled contiguous column runs match exact float32 bit patterns (incl. -0.0 & NaN)."""
    rng = np.random.default_rng(13)
    sessions = []
    for d in range(6):
        n = 40 + d * 7
        phys = np.zeros((n, 24), dtype=np.float32)
        phys[:, 0:5] = rng.standard_normal((n, 5)).astype(np.float32)
        phys[:, 7:11] = rng.standard_normal((n, 4)).astype(np.float32)
        phys[:, 14:19] = float(d + 1) * 0.25  # broadcast run 1
        phys[:, 21:23] = float(-d - 2) * 0.5  # broadcast run 2
        if d == 2:
            phys[0, 0] = np.float32(-0.0)
            phys[1, 7] = np.float32(np.nan)
        macro = np.broadcast_to(rng.standard_normal((1, 8)).astype(np.float32), (n, 8)).copy()
        sess = {
            "day_int": torch.tensor(18000 + d, dtype=torch.int64),
            "asset_ids": torch.arange(n, dtype=torch.int64),
            "physics_v4": torch.from_numpy(phys),
            "macro": torch.from_numpy(macro),
            "target_returns": torch.from_numpy(rng.standard_normal((n, 6)).astype(np.float32)),
            "tag": f"day_{d}",
        }
        sessions.append(sess)

    root = tmp_path / "store"
    writer = SessionStoreWriter(root, chunk_rows=100, dedup_broadcast=True)
    for s in sessions:
        writer.append(s)
    writer.close()

    store = SessionStore(root, max_open_chunks=2)
    assert store.verify_files() > 0
    unpickled = pickle.loads(pickle.dumps(store))
    for i, want in enumerate(sessions):
        for st in (store, unpickled):
            got = st.get(i)
            assert got["tag"] == want["tag"]
            assert int(got["day_int"].item()) == int(want["day_int"].item())
            assert torch.equal(got["asset_ids"], want["asset_ids"])
            for k in ("physics_v4", "macro", "target_returns"):
                g_np = got[k].numpy()
                w_np = want[k].numpy()
                assert np.array_equal(g_np.view(np.uint32), w_np.view(np.uint32)), f"{k}@{i}"
    # Negative index support
    assert int(store.get(-1)["day_int"].item()) == 18005


def test_csr_bitpack_unpack_view_and_f32_bit_exact() -> None:
    """unpack_mask_bits, unpack_mask_bits_view, and unpack_mask_bits_f32 match np.unpackbits."""
    rng = np.random.default_rng(77)
    for width in (1, 7, 8, 10, 13, 34, 74, 128):
        raw = rng.integers(0, 2, size=(513, width), dtype=np.uint8)
        packed = pack_mask_bits(raw)
        ref_u8 = np.ascontiguousarray(np.unpackbits(packed, axis=1, bitorder="little")[:, :width])
        assert np.array_equal(unpack_mask_bits(packed, width), ref_u8)
        assert np.array_equal(unpack_mask_bits_view(packed, width), ref_u8)
        f32 = unpack_mask_bits_f32(packed, width)
        assert f32.dtype == np.float32 and np.array_equal(f32, ref_u8.astype(np.float32))
        out = np.full((513, width), -1.0, dtype=np.float32)
        unpack_mask_bits_f32(packed, width, out=out)
        assert np.array_equal(out, ref_u8.astype(np.float32))
    # Empty NNZ=0
    empty_p = np.zeros((0, 2), dtype=np.uint8)
    assert unpack_mask_bits_view(empty_p, 10).shape == (0, 10)
    assert unpack_mask_bits_f32(empty_p, 10).shape == (0, 10)


def test_option1_csr_overlay_bit_exact_vs_flat_csr_and_fail_closed_guards(tmp_path: Path) -> None:
    """Option-1 CSR overlay matches flat merged CSR bit-for-bit and fails closed on tampering."""
    rng = np.random.default_rng(101)
    epochs = np.arange(19000, 19012, dtype=np.int64)
    eq_tickers = [f"EQ{i:02d}" for i in range(10)]
    crypto_tickers = [f"CR{i:02d}" for i in range(4)]
    all_tickers = eq_tickers + crypto_tickers
    t_len = len(epochs)
    n_eq, n_cr, n_all = len(eq_tickers), len(crypto_tickers), len(all_tickers)
    f_dim = 6

    # Grid files
    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(all_tickers), encoding="utf-8")

    # Build dense ground-truth panels: crypto starts at day index 5 (disjoint days + mixed days)
    f_all = np.zeros((t_len, n_all, f_dim), dtype=np.float32)
    m_all = np.zeros((t_len, n_all, f_dim), dtype=np.uint8)
    # Equity active on days 0..9 (day 10..11 are crypto-only!)
    for t in range(10):
        obs = rng.random((n_eq, f_dim)) > 0.25
        vals = rng.standard_normal((n_eq, f_dim)).astype(np.float32)
        f_all[t, :n_eq] = np.where(obs, vals, 0.0)
        m_all[t, :n_eq] = obs.astype(np.uint8)
    # Crypto active on days 5..11
    for t in range(5, t_len):
        obs = rng.random((n_cr, f_dim)) > 0.2
        vals = rng.standard_normal((n_cr, f_dim)).astype(np.float32)
        f_all[t, n_eq:] = np.where(obs, vals, 0.0)
        m_all[t, n_eq:] = obs.astype(np.uint8)

    fnames = [f"ch_{k}" for k in range(f_dim)]
    center = np.linspace(-0.2, 0.3, f_dim, dtype=np.float32)
    scale = np.linspace(0.8, 1.5, f_dim, dtype=np.float32)

    # (A) Option-2 Flat single-CSR block
    flat_dir = tmp_path / "blocks" / "US" / "quant34_v2"
    ip_f, ai_f, ff_f, mf_f = _dense_to_csr_arrays(f_all, m_all)
    write_csr_feature_block(
        flat_dir,
        indptr=ip_f,
        asset_ids=ai_f,
        features=ff_f,
        mask=mf_f,
        feature_names=fnames,
        session_epochs=epochs,
        n_assets=n_all,
        bitpack_mask=True,
        tickers=all_tickers,
    )
    _write_scaler(flat_dir, center, scale)

    # (B) Option-1 Parent equity CSR + `crypto_overlay/` sub-block (unpacked vs bitpacked)
    ov_parent_dir = tmp_path / "blocks" / "US" / "ta_stat_factor_v14"
    ip_e, ai_e, ff_e, mf_e = _dense_to_csr_arrays(f_all[:, :n_eq], m_all[:, :n_eq])
    write_csr_feature_block(
        ov_parent_dir,
        indptr=ip_e,
        asset_ids=ai_e,
        features=ff_e,
        mask=mf_e,
        feature_names=fnames,
        session_epochs=epochs,
        n_assets=n_eq,
        bitpack_mask=False,  # deliberately differ from overlay bitpack_mask=True
        tickers_subset=eq_tickers,
    )
    ov_sub_dir = ov_parent_dir / "crypto_overlay"
    # Crypto overlay covers only days 5..11 (subset calendar!)
    ip_c, ai_c, ff_c, mf_c = _dense_to_csr_arrays(f_all[5:, n_eq:], m_all[5:, n_eq:])
    write_csr_feature_block(
        ov_sub_dir,
        indptr=ip_c,
        asset_ids=ai_c,
        features=ff_c,
        mask=mf_c,
        feature_names=fnames,
        session_epochs=epochs[5:],
        n_assets=n_cr,
        bitpack_mask=True,
        tickers_subset=crypto_tickers,
    )
    man = json.loads((ov_parent_dir / "manifest.json").read_text(encoding="utf-8"))
    man["overlay_dir"] = "crypto_overlay"
    man["overlay_manifest_sha256"] = _sha256_file(ov_sub_dir / "manifest.json")
    (ov_parent_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    _write_scaler(ov_parent_dir, center, scale)

    tk_sha = _sha256_bytes(json.dumps(all_tickers).encode("utf-8"))
    blk_flat = FeatureBlock(
        flat_dir,
        grid_epochs=epochs,
        n_assets=n_all,
        grid_tickers_sha=tk_sha,
        grid_tickers=all_tickers,
    )
    blk_ov = FeatureBlock(
        ov_parent_dir,
        grid_epochs=epochs,
        n_assets=n_all,
        grid_tickers_sha=tk_sha,
        grid_tickers=all_tickers,
    )
    assert blk_ov.verify_files() >= 10

    # Bit-exact parity across equity-only, mixed, crypto-only, out-of-calendar, & out-of-panel IDs
    for day in (*epochs.tolist(), 18000):
        for aids in (
            np.arange(n_all, dtype=np.int64),
            np.array([0, 3, 9, 10, 12, 13, 99999, -1], dtype=np.int64),
            np.array([10, 11, 13], dtype=np.int64),
        ):
            ff, mf = blk_flat.rows(int(day), aids)
            fo, mo = blk_ov.rows(int(day), aids)
            assert np.array_equal(fo.view(np.uint32), ff.view(np.uint32))
            assert np.array_equal(mo.view(np.uint32), mf.view(np.uint32))

    # raw_session_rows() merges parent + overlay seamlessly
    for r in range(t_len):
        rf_f, rm_f = blk_flat.raw_session_rows(r)
        rf_o, rm_o = blk_ov.raw_session_rows(r)
        assert rf_o.shape == rf_f.shape and rm_o.shape == rm_f.shape
        assert np.array_equal(rf_o.view(np.uint32), rf_f.view(np.uint32))
        assert np.array_equal(rm_o.view(np.uint32), rm_f.view(np.uint32))

    # BlockAugmenter scaled output matches flat bit-for-bit!
    aug_flat = BlockAugmenter("US", tmp_path, ["quant34_v2"], mode="physics", scale="train_robust")
    aug_ov = BlockAugmenter(
        "US", tmp_path, ["ta_stat_factor_v14"], mode="physics", scale="train_robust"
    )
    assert "overlays" in aug_ov.layout["ta_stat_factor_v14"]
    assert "overlays" not in aug_flat.layout["quant34_v2"]
    for day in (int(epochs[2]), int(epochs[7]), int(epochs[11])):
        base_sess = {
            "day_int": torch.tensor(day, dtype=torch.int64),
            "asset_ids": torch.arange(n_all, dtype=torch.int64),
            "physics_v4": torch.ones((n_all, 3), dtype=torch.float32),
        }
        s_flat = aug_flat(dict(base_sess))
        s_ov = aug_ov(dict(base_sess))
        assert np.array_equal(
            s_ov["physics_v4"].numpy().view(np.uint32),
            s_flat["physics_v4"].numpy().view(np.uint32),
        )

    # --- Fail-closed security & integrity checks ---
    # 1. Tampered overlay_manifest_sha256
    bad_sha = dict(man, overlay_manifest_sha256="0" * 64)
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 2. Path traversal in overlay_dir
    bad_path = dict(man, overlay_dir="../quant34_v2")
    bad_path.pop("overlay_manifest_sha256", None)
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_path), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe overlay path"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 3. Overlapping asset coverage between parent and overlay
    (ov_parent_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    ov_overlap_dir = ov_parent_dir / "bad_overlap"
    write_csr_feature_block(
        ov_overlap_dir,
        indptr=ip_c,
        asset_ids=ai_c,
        features=ff_c,
        mask=mf_c,
        feature_names=fnames,
        session_epochs=epochs[5:],
        n_assets=n_cr,
        bitpack_mask=True,
        tickers_subset=[eq_tickers[0], *crypto_tickers[1:]],  # overlaps EQ00!
    )
    bad_ov = dict(man, overlay_dir="bad_overlap")
    bad_ov["overlay_manifest_sha256"] = _sha256_file(ov_overlap_dir / "manifest.json")
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_ov), encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps existing assets"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 4. Shape mismatch between parent and overlay
    ov_shape_dir = ov_parent_dir / "bad_shape"
    ip_s, ai_s, ff_s, mf_s = _dense_to_csr_arrays(f_all[5:, n_eq:, :2], m_all[5:, n_eq:, :2])
    write_csr_feature_block(
        ov_shape_dir,
        indptr=ip_s,
        asset_ids=ai_s,
        features=ff_s,
        mask=mf_s,
        feature_names=fnames[:2],
        session_epochs=epochs[5:],
        n_assets=n_cr,
        bitpack_mask=True,
        tickers_subset=crypto_tickers,
    )
    bad_sh = dict(man, overlay_dir="bad_shape")
    bad_sh["overlay_manifest_sha256"] = _sha256_file(ov_shape_dir / "manifest.json")
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_sh), encoding="utf-8")
    with pytest.raises(ValueError, match="shape mismatch"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 5. Tampered payload file inside overlay caught by verify_files()
    (ov_parent_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    blk_good = FeatureBlock(
        ov_parent_dir,
        grid_epochs=epochs,
        n_assets=n_all,
        grid_tickers_sha=tk_sha,
        grid_tickers=all_tickers,
    )

    # 6. Self-loop `overlay_dir: "."` rejected immediately (no recursive FD exhaustion)
    bad_self = dict(man, overlay_dir=".")
    bad_self.pop("overlay_manifest_sha256", None)
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_self), encoding="utf-8")
    with pytest.raises(ValueError, match="strict subdirectory"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 7. Nested overlay (`ov_blk._overlays` non-empty) rejected fail-closed
    # Split crypto tickers across mid_ov (first 2) and leaf_ov (last 2) so they don't overlap.
    ov_mid_dir = ov_parent_dir / "mid_ov"
    ip_c1, ai_c1, ff_c1, mf_c1 = _dense_to_csr_arrays(
        f_all[5:, n_eq : n_eq + 2], m_all[5:, n_eq : n_eq + 2]
    )
    write_csr_feature_block(
        ov_mid_dir,
        indptr=ip_c1,
        asset_ids=ai_c1,
        features=ff_c1,
        mask=mf_c1,
        feature_names=fnames,
        session_epochs=epochs[5:],
        n_assets=2,
        bitpack_mask=True,
        tickers_subset=crypto_tickers[:2],
    )
    ov_leaf_dir = ov_mid_dir / "leaf_ov"
    ip_c2, ai_c2, ff_c2, mf_c2 = _dense_to_csr_arrays(f_all[5:, n_eq + 2 :], m_all[5:, n_eq + 2 :])
    write_csr_feature_block(
        ov_leaf_dir,
        indptr=ip_c2,
        asset_ids=ai_c2,
        features=ff_c2,
        mask=mf_c2,
        feature_names=fnames,
        session_epochs=epochs[5:],
        n_assets=2,
        bitpack_mask=True,
        tickers_subset=crypto_tickers[2:],
    )
    mid_man = json.loads((ov_mid_dir / "manifest.json").read_text(encoding="utf-8"))
    mid_man["overlay_dir"] = "leaf_ov"
    mid_man["overlay_manifest_sha256"] = _sha256_file(ov_leaf_dir / "manifest.json")
    (ov_mid_dir / "manifest.json").write_text(json.dumps(mid_man), encoding="utf-8")
    bad_nested = dict(man, overlay_dir="mid_ov")
    bad_nested["overlay_manifest_sha256"] = _sha256_file(ov_mid_dir / "manifest.json")
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_nested), encoding="utf-8")
    with pytest.raises(ValueError, match="nested overlays"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # 8. Non-CSR overlay AND non-CSR parent with overlay both rejected fail-closed
    dense_ov_dir = ov_parent_dir / "dense_ov"
    _write_dense_block(
        dense_ov_dir,
        epochs=epochs,
        features=f_all,
        mask=m_all,
        feature_names=fnames,
        tickers=all_tickers,
    )
    bad_non_csr_ov = dict(man, overlay_dir="dense_ov")
    bad_non_csr_ov["overlay_manifest_sha256"] = _sha256_file(dense_ov_dir / "manifest.json")
    (ov_parent_dir / "manifest.json").write_text(json.dumps(bad_non_csr_ov), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a CSR block"):
        FeatureBlock(
            ov_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    dense_parent_dir = tmp_path / "blocks" / "US" / "dense_parent"
    _write_dense_block(
        dense_parent_dir,
        epochs=epochs,
        features=f_all,
        mask=m_all,
        feature_names=fnames,
        tickers=all_tickers,
    )
    dp_man = json.loads((dense_parent_dir / "manifest.json").read_text(encoding="utf-8"))
    dp_man["overlay_dir"] = "sub_ov"
    (dense_parent_dir / "manifest.json").write_text(json.dumps(dp_man), encoding="utf-8")
    with pytest.raises(ValueError, match="CSR parent block"):
        FeatureBlock(
            dense_parent_dir,
            grid_epochs=epochs,
            n_assets=n_all,
            grid_tickers_sha=tk_sha,
            grid_tickers=all_tickers,
        )

    # Restore valid manifest & verify tampered payload inside overlay fails verify_files()
    (ov_parent_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (ov_sub_dir / "features.npy").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        blk_good.verify_files()


def test_load_v13_splits_supports_standalone_crypto_24x7(tmp_path: Path) -> None:
    """load_v13_splits natively loads standalone CRYPTO/modern without requiring a century store."""
    epochs = np.arange(19000, 19020, dtype=np.int64)
    tickers = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    gdir = tmp_path / "grid" / "CRYPTO"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")

    store_root = tmp_path / "store" / "CRYPTO" / "modern"
    writer = SessionStoreWriter(
        store_root,
        chunk_rows=100,
        dedup_broadcast=True,
        meta={
            "market": "CRYPTO",
            "splits_meta": {"dims": {"physics_dim": 8}, "dataset_sha256": "cr247"},
        },
    )
    for d in epochs.tolist():
        n = len(tickers)
        writer.append(
            {
                "day_int": torch.tensor(int(d), dtype=torch.int64),
                "asset_ids": torch.arange(n, dtype=torch.int64),
                "physics_v4": torch.ones((n, 8), dtype=torch.float32),
                "target_returns": torch.zeros((n, 6), dtype=torch.float32),
                "is_crypto": torch.ones((n,), dtype=torch.bool),
            }
        )
    writer.close()

    for arm in ("v13_moderno_2000", "v14_crypto_24x7"):
        sp = load_v13_splits("CRYPTO", arm, data_root=tmp_path, purge_sessions=0)
        assert sp["market"] == "CRYPTO"
        assert sp["dataset_arm"] == arm
        assert sp["continuous_century_prepended"] == 0
        assert len(sp["train"]) + len(sp["val"]) + len(sp["cal"]) + len(sp["eval"]) >= 1
        assert bool(sp["eval"][0]["is_crypto"].all())

    with pytest.raises(ValueError, match="unknown dataset arm"):
        load_v13_splits("CRYPTO", "v13_continuo_1926", data_root=tmp_path)


def test_block_augmenter_prealloc_separate_broadcast_gpu_materialize_and_pickle(
    tmp_path: Path,
) -> None:
    """End-to-end 0-ULP parity across prealloc SessionSequence, standalone, separate_broadcast
    (CPU + CUDA GPU materialize_physics_v4), keys mode, century out-of-grid, and pickling."""
    assert "crypto_asset_derivs_v14" in BLOCK_ORDER

    rng = np.random.default_rng(2026)
    epochs = np.arange(19000, 19015, dtype=np.int64)
    tickers = [f"TK{i:03d}" for i in range(16)]
    t_len, n_all = len(epochs), len(tickers)

    gdir = tmp_path / "grid" / "US"
    gdir.mkdir(parents=True)
    np.save(gdir / "session_epochs.npy", epochs)
    (gdir / "tickers.json").write_text(json.dumps(tickers), encoding="utf-8")

    # Write SessionStore with base physics_v4 (10 dims, mixed asset+broadcast+zero)
    store_root = tmp_path / "store" / "US" / "modern"
    writer = SessionStoreWriter(
        store_root,
        chunk_rows=100,
        dedup_broadcast=True,
        meta={
            "market": "US",
            "splits_meta": {"dims": {"physics_dim": 10}, "dataset_sha256": "abc"},
        },
    )
    for t in range(t_len):
        # Mix full-panel and subset-panel sessions
        aids = (
            np.arange(n_all, dtype=np.int64) if (t % 2 == 0) else np.arange(2, 14, dtype=np.int64)
        )
        n = len(aids)
        phys = np.zeros((n, 10), dtype=np.float32)
        phys[:, 0:5] = rng.standard_normal((n, 5)).astype(np.float32)
        phys[:, 6:9] = float(t) * 0.1
        writer.append(
            {
                "day_int": torch.tensor(int(epochs[t]), dtype=torch.int64),
                "asset_ids": torch.from_numpy(aids),
                "physics_v4": torch.from_numpy(phys),
                "target_returns": torch.zeros((n, 6), dtype=torch.float32),
            }
        )
    writer.close()

    b_root = tmp_path / "blocks" / "US"

    # 1. Session-level block: crypto_context_v2 (4 feat + 4 mask)
    cc_f = rng.standard_normal((t_len, 4)).astype(np.float32)
    cc_m = (rng.random((t_len, 4)) > 0.2).astype(np.uint8)
    cc_f = np.where(cc_m > 0, cc_f, 0.0).astype(np.float32)
    _write_dense_block(
        b_root / "crypto_context_v2",
        epochs=epochs,
        features=cc_f,
        mask=cc_m,
        feature_names=[f"cc_{k}" for k in range(4)],
    )
    _write_scaler(
        b_root / "crypto_context_v2",
        np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32),
        np.array([1.2, 0.8, 1.5, 1.0], dtype=np.float32),
    )

    # 2. CSR 3-D block with tickers_subset + bitpack: intraday_10tf_v2 (10x4 feat, 10 mask)
    sub_tks = tickers[:10]
    tf_m = (rng.random((t_len, len(sub_tks), 10)) > 0.3).astype(np.uint8)
    tf_f = rng.standard_normal((t_len, len(sub_tks), 10, 4)).astype(np.float32)
    tf_f = np.where(tf_m[..., None] > 0, tf_f, 0.0).astype(np.float32)
    ip, ai, ff, mf = _dense_to_csr_arrays(tf_f, tf_m)
    write_csr_feature_block(
        b_root / "intraday_10tf_v2",
        indptr=ip,
        asset_ids=ai,
        features=ff,
        mask=mf,
        feature_names=[f"tf_{k}" for k in range(40)],
        session_epochs=epochs,
        n_assets=len(sub_tks),
        bitpack_mask=True,
        tickers_subset=sub_tks,
    )
    _write_scaler(
        b_root / "intraday_10tf_v2",
        rng.uniform(-0.5, 0.5, 40).astype(np.float32),
        rng.uniform(0.5, 2.0, 40).astype(np.float32),
    )

    # 3. CSR mask_width=1 block: quantmind_v2 (6 feat, 1 mask)
    qm_m = (rng.random((t_len, n_all, 1)) > 0.35).astype(np.uint8)
    qm_f = np.where(qm_m > 0, rng.standard_normal((t_len, n_all, 6)), 0.0).astype(np.float32)
    ip, ai, ff, mf = _dense_to_csr_arrays(qm_f, qm_m)
    write_csr_feature_block(
        b_root / "quantmind_v2",
        indptr=ip,
        asset_ids=ai,
        features=ff,
        mask=mf,
        feature_names=[f"qm_{k}" for k in range(6)],
        session_epochs=epochs,
        n_assets=n_all,
        bitpack_mask=False,
        tickers=tickers,
    )
    _write_scaler(
        b_root / "quantmind_v2",
        rng.uniform(-0.3, 0.3, 6).astype(np.float32),
        rng.uniform(0.7, 1.8, 6).astype(np.float32),
    )

    # 4. CSR exact 1:1 matching block: ta_stat_factor_v14 (12 feat, 12 mask, bitpacked)
    ta_m = (rng.random((t_len, n_all, 12)) > 0.1).astype(np.uint8)
    ta_m[:, :, 0] = 1  # guarantee all n_all rows active on every day -> triggers exact 1:1 path!
    ta_f = np.where(ta_m > 0, rng.standard_normal((t_len, n_all, 12)), 0.0).astype(np.float32)
    ip, ai, ff, mf = _dense_to_csr_arrays(ta_f, ta_m)
    write_csr_feature_block(
        b_root / "ta_stat_factor_v14",
        indptr=ip,
        asset_ids=ai,
        features=ff,
        mask=mf,
        feature_names=[f"ta_{k}" for k in range(12)],
        session_epochs=epochs,
        n_assets=n_all,
        bitpack_mask=True,
        tickers=tickers,
    )
    _write_scaler(
        b_root / "ta_stat_factor_v14",
        rng.uniform(-0.4, 0.4, 12).astype(np.float32),
        rng.uniform(0.6, 1.6, 12).astype(np.float32),
    )

    # 5. Session-level block: macro_global_v14 (8 feat + 8 mask)
    mg_f = rng.standard_normal((t_len, 8)).astype(np.float32)
    mg_m = (rng.random((t_len, 8)) > 0.15).astype(np.uint8)
    mg_f = np.where(mg_m > 0, mg_f, 0.0).astype(np.float32)
    _write_dense_block(
        b_root / "macro_global_v14",
        epochs=epochs,
        features=mg_f,
        mask=mg_m,
        feature_names=[f"mg_{k}" for k in range(8)],
    )
    _write_scaler(
        b_root / "macro_global_v14",
        rng.uniform(-0.2, 0.2, 8).astype(np.float32),
        rng.uniform(0.9, 1.4, 8).astype(np.float32),
    )

    # 6. Crypto derivs block in BLOCK_ORDER: crypto_asset_derivs_v14 (8 feat, 8 mask, subset)
    cd_sub = tickers[-4:]
    cd_m = (rng.random((t_len, 4, 8)) > 0.2).astype(np.uint8)
    cd_f = np.where(cd_m > 0, rng.standard_normal((t_len, 4, 8)), 0.0).astype(np.float32)
    ip, ai, ff, mf = _dense_to_csr_arrays(cd_f, cd_m)
    write_csr_feature_block(
        b_root / "crypto_asset_derivs_v14",
        indptr=ip,
        asset_ids=ai,
        features=ff,
        mask=mf,
        feature_names=[f"cd_{k}" for k in range(8)],
        session_epochs=epochs,
        n_assets=4,
        bitpack_mask=True,
        tickers_subset=cd_sub,
    )
    _write_scaler(
        b_root / "crypto_asset_derivs_v14",
        rng.uniform(-0.2, 0.2, 8).astype(np.float32),
        rng.uniform(0.8, 1.3, 8).astype(np.float32),
    )

    blks = [
        "crypto_context_v2",
        "intraday_10tf_v2",
        "quantmind_v2",
        "ta_stat_factor_v14",
        "macro_global_v14",
        "crypto_asset_derivs_v14",
    ]
    aug = build_block_transforms("US", tmp_path, blks, mode="physics", scale="train_robust")[0]
    aug_sb = build_block_transforms(
        "US", tmp_path, blks, mode="physics", scale="train_robust", separate_broadcast=True
    )[0]
    assert aug.fingerprint() != aug_sb.fingerprint()
    aug_unpickled = pickle.loads(pickle.dumps(aug))

    store = SessionStore(store_root)
    seq = SessionSequence.from_store(store, transforms=[aug])
    seq_sb = SessionSequence.from_store(store, transforms=[aug_sb])
    splits_sb = load_v13_splits(
        "US", "v13_moderno_2000", data_root=tmp_path, transforms=[aug_sb], purge_sessions=0
    )

    # Hold multiple sessions simultaneously to prove 0 aliasing across slab pool
    held_sessions = [seq[i] for i in range(6)]
    for i in range(6):
        raw = store.get(i)
        day = int(raw["day_int"].item())
        aids = raw["asset_ids"].numpy().astype(np.int64)
        # Naive reference assembly
        parts = [raw["physics_v4"].numpy()]
        for blk in aug.blocks:
            fb, mb = blk.rows(day, aids)
            parts.append(blk.scaled(fb, mb))
            parts.append(mb)
        ref_phys = np.concatenate(parts, axis=1)

        # Verify: held prealloc seq, standalone aug, pickled aug, separate_broadcast CPU & GPU
        s_standalone = aug(dict(raw))
        s_pickled = aug_unpickled(dict(raw))
        s_sb = seq_sb[i]
        assert "physics_v4_bcast" in s_sb
        assert tuple(s_sb["physics_v4_bcast"].shape) == (1, 24)  # (4+4) + (8+8)
        mat_shifted = materialize_physics_v4(s_sb, splits_sb["block_layout"])
        mat_unshifted = materialize_physics_v4(s_sb, aug_sb.layout)

        for label, got_t in (
            ("held_seq", held_sessions[i]["physics_v4"]),
            ("standalone", s_standalone["physics_v4"]),
            ("pickled", s_pickled["physics_v4"]),
            ("mat_shifted", mat_shifted),
            ("mat_unshifted", mat_unshifted),
        ):
            assert np.array_equal(got_t.numpy().view(np.uint32), ref_phys.view(np.uint32)), (
                f"{label} bit mismatch at session {i}"
            )
        if torch.cuda.is_available():
            gpu_sess = {
                "physics_v4": s_sb["physics_v4"].cuda(),
                "physics_v4_bcast": s_sb["physics_v4_bcast"].cuda(),
            }
            mat_gpu = materialize_physics_v4(gpu_sess, splits_sb["block_layout"])
            assert mat_gpu.is_cuda
            assert np.array_equal(mat_gpu.cpu().numpy().view(np.uint32), ref_phys.view(np.uint32))

    # Out-of-calendar historical century session gets exact +0.0 across all appended columns
    cent_sess = {
        "day_int": torch.tensor(10000, dtype=torch.int64),
        "asset_ids": torch.tensor([0, 1, 99999], dtype=torch.int64),
        "physics_v4": torch.ones((3, 10), dtype=torch.float32),
    }
    cent_out = aug(dict(cent_sess))["physics_v4"].numpy()
    assert np.array_equal(cent_out[:, :10], np.ones((3, 10), dtype=np.float32))
    assert np.array_equal(
        cent_out[:, 10:].view(np.uint32), np.zeros((3, aug.extra_physics_dim), dtype=np.uint32)
    )

    # Keys mode emits exact adapter shapes + session blocks into physics_v4
    aug_keys = build_block_transforms("US", tmp_path, blks, mode="keys", scale="train_robust")[0]
    s_keys = aug_keys(dict(store.get(0)))
    assert tuple(s_keys["multires_10tf_features"].shape) == (n_all, 10, 4)
    assert tuple(s_keys["multires_10tf_observed_mask"].shape) == (n_all, 10)
    assert tuple(s_keys["quantmind_features"].shape) == (n_all, 6)
    assert tuple(s_keys["quantmind_mask"].shape) == (n_all, 1)

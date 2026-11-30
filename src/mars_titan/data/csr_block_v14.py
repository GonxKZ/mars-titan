"""Sparse CSR feature-block writer, reader, scaler & verifier for Dataset V14.

Schema ``v14_csr_block_1`` stores per-asset feature blocks over active/observed cells only:

* ``indptr.npy``      int64 ``[T + 1]`` — row offsets into CSR payload (monotonic, ``indptr[0]=0``)
* ``asset_ids.npy``   int32 ``[NNZ]`` — strictly increasing block-local asset ids per session
* ``features.npy``    float32 ``[NNZ, *feat_shape]`` — strictly finite; exact ``0.0`` where masked
* ``mask.npy``        uint8 ``[NNZ, ceil(M/8)]`` (little-endian bit-packed) or ``[NNZ, *mshape]``
* ``session_epochs.npy`` int64 ``[T]`` — strictly increasing epoch days, strictly ``< 19723``
* ``tickers_subset.json`` (optional) — ordered ticker list when block covers a subset of the panel
* ``manifest.json``   SHA-256 digests, schema metadata, coverage, and zero-dead-column verification

Hard invariants (fail-closed):
* Strict IEEE FP32 features, uint8 0/1 (or bit-packed) masks.
* Strict ``< 2024-01-01`` (``day_int < 19723``) seal; ``holdout_2024`` paths are refused.
* Zero NaN/Inf, zero nonzero values where mask == 0, and optional fail-closed zero-dead-column gate.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    assert_pre2024_days,
    epoch_day_to_iso,
    refuse_sealed_path,
    sha256_file,
    tickers_sha256,
)

__all__ = [
    "CSR_BLOCK_SCHEMA_VERSION",
    "PRE_2024_EPOCH_DAY",
    "expand_mask_flat",
    "finalize_csr_feature_block",
    "pack_mask_bits",
    "unpack_mask_bits",
    "unpack_mask_bits_f32",
    "unpack_mask_bits_view",
    "write_csr_feature_block",
]

CSR_BLOCK_SCHEMA_VERSION: str = "v14_csr_block_1"


def pack_mask_bits(mask: np.ndarray) -> np.ndarray:
    """Pack a 2-D binary mask ``[NNZ, M]`` into little-endian ``uint8 [NNZ, ceil(M/8)]``."""
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"pack_mask_bits expects 2-D array [NNZ, M]; got shape {arr.shape}")
    if arr.size and int(arr.max()) > 1:
        raise ValueError("mask must contain only 0 and 1 before bit-packing")
    return np.ascontiguousarray(np.packbits(arr, axis=1, bitorder="little"))


def unpack_mask_bits_view(packed: np.ndarray, mask_width: int) -> np.ndarray:
    """SIMD-unpack little-endian ``uint8 [NNZ, ceil(M/8)]`` to ``uint8 [NNZ, M]`` view."""
    w = int(mask_width)
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"unpack_mask_bits expects 2-D array; got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0, w), dtype=np.uint8)
    unpacked = np.unpackbits(arr, axis=1, bitorder="little")
    if unpacked.shape[1] < w:
        raise ValueError(f"packed mask has {unpacked.shape[1]} bits < expected {w}")
    return unpacked if unpacked.shape[1] == w else unpacked[:, :w]


def unpack_mask_bits(packed: np.ndarray, mask_width: int) -> np.ndarray:
    """Unpack little-endian ``uint8 [NNZ, ceil(M/8)]`` back to contiguous ``uint8 [NNZ, M]``."""
    view = unpack_mask_bits_view(packed, mask_width)
    return view if view.flags.c_contiguous else np.ascontiguousarray(view)


def unpack_mask_bits_f32(
    packed: np.ndarray, mask_width: int, *, out: np.ndarray | None = None
) -> np.ndarray:
    """SIMD-unpack little-endian packed bits straight into float32 ``[NNZ, M]`` (0.0/1.0)."""
    view = unpack_mask_bits_view(packed, mask_width)
    if out is not None:
        np.copyto(out, view, casting="unsafe")
        return out
    return view.astype(np.float32)


def expand_mask_flat(
    m_2d: np.ndarray,
    feat_shape: tuple[int, ...],
    mask_shape: tuple[int, ...],
) -> np.ndarray:
    """Expand ``[NNZ, mask_width]`` binary mask to ``[NNZ, feat_width]`` bool array."""
    n = int(m_2d.shape[0])
    feat_width = int(np.prod(feat_shape)) if feat_shape else 1
    mask_width = int(np.prod(mask_shape)) if mask_shape else 1
    if m_2d.shape != (n, mask_width):
        raise ValueError(f"mask shape {m_2d.shape} does not match expected {(n, mask_width)}")
    m_bool = m_2d.astype(bool, copy=False)
    if mask_width == feat_width:
        return m_bool
    if mask_width == 1:
        return np.broadcast_to(m_bool, (n, feat_width))
    if feat_shape[:-1] == mask_shape and len(feat_shape) >= 2:
        rep = int(feat_shape[-1])
        return np.repeat(m_bool.reshape((n, *mask_shape)), rep, axis=-1).reshape(n, feat_width)
    raise ValueError(f"cannot align mask_shape={mask_shape} to feat_shape={feat_shape}")


def _epochs_sha256(epochs: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(epochs, dtype=np.int64).astype("<i8").tobytes()).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def finalize_csr_feature_block(
    out_dir: Path | str,
    *,
    feature_names: Sequence[str],
    session_epochs: np.ndarray | Sequence[int],
    feat_shape: Sequence[int],
    mask_shape: Sequence[int],
    n_assets: int,
    bitpack_mask: bool,
    tickers: Sequence[str] | None = None,
    tickers_subset: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    chunk_rows: int = 250_000,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Validate CSR block arrays already on disk in ``out_dir`` and write ``manifest.json``."""
    root = refuse_sealed_path(out_dir)
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    assert_pre2024_days(se, f"csr block {root.name}")
    f_shape = tuple(int(d) for d in feat_shape)
    m_shape = tuple(int(d) for d in mask_shape)
    f_width = int(np.prod(f_shape)) if f_shape else 1
    m_width = int(np.prod(m_shape)) if m_shape else 1
    names = [str(n) for n in feature_names]
    if len(set(names)) != len(names):
        raise ValueError("feature_names must be unique")
    if len(names) != f_width and (not f_shape or len(names) != f_shape[-1]):
        raise ValueError(
            f"feature_names len={len(names)} incompatible with feat_shape={f_shape}"
            f" (width={f_width})"
        )

    indptr = np.load(root / "indptr.npy", mmap_mode="r")
    aids = np.load(root / "asset_ids.npy", mmap_mode="r")
    feats = np.load(root / "features.npy", mmap_mode="r")
    mask = np.load(root / "mask.npy", mmap_mode="r")

    t_len = int(se.size)
    if indptr.dtype != np.int64 or indptr.shape != (t_len + 1,):
        raise ValueError(f"indptr must be int64 [{t_len + 1}]; got {indptr.dtype} {indptr.shape}")
    indptr_mem = np.asarray(indptr, dtype=np.int64)
    if int(indptr_mem[0]) != 0 or bool(np.any(np.diff(indptr_mem) < 0)):
        raise ValueError("indptr must start at 0 and be non-decreasing")
    nnz = int(indptr_mem[-1])
    if aids.dtype not in (np.int32, np.int64) or aids.shape != (nnz,):
        raise ValueError(f"asset_ids must be int32/int64 [{nnz}]; got {aids.dtype} {aids.shape}")
    if feats.dtype != np.float32 or feats.shape != (nnz, *f_shape):
        raise ValueError(
            f"features must be float32 {(nnz, *f_shape)}; got {feats.dtype} {feats.shape}"
        )
    if mask.dtype != np.uint8:
        raise ValueError(f"mask must be uint8; got {mask.dtype}")
    if bitpack_mask:
        packed_bytes = (m_width + 7) // 8
        if mask.shape != (nnz, packed_bytes):
            raise ValueError(
                f"bit-packed mask must have shape {(nnz, packed_bytes)}; got {mask.shape}"
            )
    else:
        if mask.shape != (nnz, *m_shape):
            raise ValueError(f"mask must have shape {(nnz, *m_shape)}; got {mask.shape}")

    # Verify per-session strictly increasing in-range asset_ids
    for t in range(t_len):
        lo, hi = int(indptr_mem[t]), int(indptr_mem[t + 1])
        if hi > lo:
            row_a = np.asarray(aids[lo:hi], dtype=np.int64)
            if int(row_a[0]) < 0 or int(row_a[-1]) >= int(n_assets):
                raise ValueError(f"session {t}: asset_id out of [0, {n_assets})")
            if row_a.size > 1 and bool(np.any(np.diff(row_a) <= 0)):
                raise ValueError(
                    f"session {t}: asset_ids must be strictly increasing within session"
                )

    # Chunked finite / mask / dead-column integrity scan
    obs_per_feat = np.zeros(f_width, dtype=np.int64)
    min_per_feat = np.full(f_width, np.inf, dtype=np.float64)
    max_per_feat = np.full(f_width, -np.inf, dtype=np.float64)
    step = max(1, int(chunk_rows))
    for lo in range(0, nnz, step):
        hi = min(nnz, lo + step)
        fc = np.asarray(feats[lo:hi], dtype=np.float32).reshape(hi - lo, f_width)
        if not bool(np.isfinite(fc).all()):
            raise ValueError(f"non-finite values in CSR features rows [{lo}:{hi})")
        mc_raw = np.asarray(mask[lo:hi], dtype=np.uint8)
        if bitpack_mask:
            mc_2d = unpack_mask_bits_view(mc_raw, m_width)
        else:
            mc_2d = mc_raw.reshape(hi - lo, m_width)
            if mc_2d.size and int(mc_2d.max()) > 1:
                raise ValueError(f"mask values > 1 in rows [{lo}:{hi})")
        obs = expand_mask_flat(mc_2d, f_shape, m_shape)
        if bool(np.any(fc[~obs] != 0.0)):
            raise ValueError(f"non-zero feature where mask==0 in rows [{lo}:{hi})")
        obs_per_feat += obs.sum(axis=0, dtype=np.int64)
        c_min = np.where(obs, fc, np.float32(np.inf)).min(axis=0).astype(np.float64)
        c_max = np.where(obs, fc, np.float32(-np.inf)).max(axis=0).astype(np.float64)
        np.minimum(min_per_feat, c_min, out=min_per_feat)
        np.maximum(max_per_feat, c_max, out=max_per_feat)

    dead_cols: list[str] = []
    const_cols: list[str] = []
    for j in range(f_width):
        col_label = names[j] if len(names) == f_width else f"ch_{j}"
        if int(obs_per_feat[j]) == 0:
            dead_cols.append(col_label)
        elif max_per_feat[j] - min_per_feat[j] <= 1e-12:
            const_cols.append(col_label)
    if not allow_dead_columns and (dead_cols or const_cols):
        raise ValueError(
            f"CSR block {root.name} failed zero-dead-column gate: "
            f"dead={dead_cols[:10]} (n={len(dead_cols)}), "
            f"constant={const_cols[:10]} (n={len(const_cols)})"
        )

    np.save(root / "session_epochs.npy", se.astype(np.int64))
    tracked_files = [
        "indptr.npy",
        "asset_ids.npy",
        "features.npy",
        "mask.npy",
        "session_epochs.npy",
    ]
    if tickers_subset is not None:
        sub_list = [str(t) for t in tickers_subset]
        if len(sub_list) != int(n_assets):
            raise ValueError(f"tickers_subset len={len(sub_list)} != n_assets={n_assets}")
        (root / "tickers_subset.json").write_text(json.dumps(sub_list), encoding="utf-8")
        tracked_files.append("tickers_subset.json")

    files_info = {
        fname: {"bytes": int((root / fname).stat().st_size), "sha256": sha256_file(root / fname)}
        for fname in tracked_files
    }
    total_grid_cells = max(1, t_len * int(n_assets) * f_width)
    manifest: dict[str, Any] = {
        "schema_version": CSR_BLOCK_SCHEMA_VERSION,
        "storage_format": "csr",
        "bitpack_mask": bool(bitpack_mask),
        "per_asset": True,
        "feature_names": names,
        "feat_shape": list(f_shape),
        "mask_shape": list(m_shape),
        "shape": [t_len, int(n_assets), *f_shape],
        "dtype_features": "float32",
        "dtype_mask": "uint8",
        "n_sessions": t_len,
        "n_assets": int(n_assets),
        "nnz": nnz,
        "min_session_epoch_day": int(se[0]),
        "max_session_epoch_day": int(se[-1]),
        "min_session_date": epoch_day_to_iso(int(se[0])),
        "max_session_date": epoch_day_to_iso(int(se[-1])),
        "pre2024_epoch_day_limit": PRE_2024_EPOCH_DAY,
        "session_epochs_sha256": _epochs_sha256(se),
        "observed_fraction": round(float(obs_per_feat.sum()) / float(total_grid_cells), 6),
        "observed_cells_per_feature": [int(x) for x in obs_per_feat.tolist()],
        "dead_columns": dead_cols,
        "constant_columns": const_cols,
        "files": files_info,
        "generated_utc": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
    }
    if tickers is not None:
        manifest["n_tickers"] = len(tickers)
        manifest["tickers_sha256"] = tickers_sha256(tickers)
        manifest["tickers_sha256_rule"] = "sha256(json.dumps(tickers).encode('utf-8'))"
    if tickers_subset is not None:
        manifest["tickers_subset_file"] = "tickers_subset.json"
        manifest["tickers_subset_sha256"] = tickers_sha256(tickers_subset)
    if extra:
        for k, v in extra.items():
            manifest.setdefault(k, v)
    _atomic_write_json(root / "manifest.json", manifest)
    return manifest


def write_csr_feature_block(
    out_dir: Path | str,
    *,
    indptr: np.ndarray,
    asset_ids: np.ndarray,
    features: np.ndarray,
    mask: np.ndarray,
    feature_names: Sequence[str],
    session_epochs: np.ndarray | Sequence[int],
    n_assets: int,
    bitpack_mask: bool = True,
    tickers: Sequence[str] | None = None,
    tickers_subset: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write a complete CSR feature block atomically and finalize its verified manifest."""
    root = refuse_sealed_path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ip = np.ascontiguousarray(indptr, dtype=np.int64)
    ai = np.ascontiguousarray(asset_ids, dtype=np.int32)
    f32 = np.ascontiguousarray(features, dtype=np.float32)
    m_raw = np.ascontiguousarray(mask, dtype=np.uint8)
    feat_shape = tuple(int(d) for d in f32.shape[1:])
    mask_shape = tuple(int(d) for d in m_raw.shape[1:])
    m_width = int(np.prod(mask_shape)) if mask_shape else 1
    use_pack = bool(bitpack_mask) and m_width > 1
    m_disk = pack_mask_bits(m_raw.reshape(m_raw.shape[0], m_width)) if use_pack else m_raw

    for fname, arr in (
        ("indptr.npy", ip),
        ("asset_ids.npy", ai),
        ("features.npy", f32),
        ("mask.npy", m_disk),
    ):
        tmp = root / f".{fname}.{os.getpid()}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, root / fname)

    return finalize_csr_feature_block(
        root,
        feature_names=feature_names,
        session_epochs=session_epochs,
        feat_shape=feat_shape,
        mask_shape=mask_shape,
        n_assets=n_assets,
        bitpack_mask=use_pack,
        tickers=tickers,
        tickers_subset=tickers_subset,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )

"""Disk-backed session store (v13): exact, memory-light storage of training sessions.

A *session* is the dict of tensors for one trading day (one row per active asset). Materialising
every session of the full history as Python lists needs tens of GB of host RAM per process, and
most of the pre-2000 rows are zero-padded modalities. The store keeps, per chunk of consecutive
sessions and per tensor key, a row-concatenated `.npy` array holding only the columns that are
not identically `+0` in that chunk ("column support"). A session is reconstructed bit-for-bit
on access, so data lives in the OS page cache (shared by all worker processes) instead of in
per-process heaps.

The store is generic: it does not know what the keys mean and never changes a value.
"""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

STORE_SCHEMA = "session_store_v13"
PRE_2024_EPOCH_DAY = 19723
ASSET_ID_KEY = "asset_ids"
DAY_KEY = "day_int"

SessionDict = dict[str, Any]
SessionTransform = Callable[[SessionDict], SessionDict]


class _SlabView(np.ndarray):
    """NumPy view that recycles its backing pre-faulted buffer ONLY once all refs/views die."""

    _raw_slab: np.ndarray | None
    _pool_ref: weakref.ref[_SlabPool] | None

    def __new__(
        cls,
        raw_slab: np.ndarray,
        shape: tuple[int, ...],
        pool_ref: weakref.ref[_SlabPool],
    ) -> _SlabView:
        n_elem = int(np.prod(shape)) if shape else 1
        obj = raw_slab[:n_elem].reshape(shape).view(cls)
        obj._raw_slab = raw_slab
        obj._pool_ref = pool_ref
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        # Derived views hold a NumPy `base` ref to the root `_SlabView`, keeping it alive
        # until the last slice/tensor view is freed; only the root recycles the backing slab.
        self._raw_slab = None
        self._pool_ref = None

    def __del__(self) -> None:
        slab = getattr(self, "_raw_slab", None)
        pref = getattr(self, "_pool_ref", None)
        if slab is None or pref is None:
            return
        pool = pref()
        if pool is not None:
            pool._release(slab)


class _SlabPool:
    """Thread-safe refcount-verified pool of pre-faulted float32 buffers (zero aliasing).

    Eliminates Linux `mmap`/`munmap` + minor page-fault cliffs on large (>32 MiB) per-session
    feature tensors while guaranteeing 0 aliasing across both single-thread loops and cross-thread
    producer/consumer prefetchers (`PrefetchSessions`): a slab is only returned to the free list
    inside `_SlabView.__del__` once every `torch.Tensor` and slice view referencing it is dead.
    """

    def __init__(self, *, max_slabs: int = 3, max_slab_bytes: int = 256 * 1024 * 1024) -> None:
        self._max_slabs = max(1, int(max_slabs))
        self._max_floats = max(1, int(max_slab_bytes) // 4)
        self._lock = threading.Lock()
        self._free: list[np.ndarray] = []
        self._self_ref: weakref.ref[_SlabPool] = weakref.ref(self)

    def _release(self, slab: np.ndarray) -> None:
        with self._lock:
            if len(self._free) < self._max_slabs:
                self._free.append(slab)

    def _free_list(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._free)

    def acquire_f32(self, shape: tuple[int, ...]) -> tuple[np.ndarray, torch.Tensor]:
        """Return `(np_view, torch_tensor)` sharing a pre-faulted float32 slab."""
        n_floats = int(np.prod(shape)) if shape else 1
        if n_floats <= 0 or n_floats > self._max_floats:
            arr = np.empty(shape, dtype=np.float32)
            return arr, torch.from_numpy(arr)
        raw: np.ndarray | None = None
        with self._lock:
            best_i = -1
            best_sz = 1 << 62
            for i, cand in enumerate(self._free):
                sz = int(cand.size)
                if sz >= n_floats and sz < best_sz:
                    best_sz = sz
                    best_i = i
            if best_i >= 0:
                raw = self._free.pop(best_i)
        if raw is None:
            cap = min(self._max_floats, max(n_floats, int(n_floats * 1.15) + 4096))
            raw = np.empty(cap, dtype=np.float32)
        owned = _SlabView(raw, shape, self._self_ref)
        tensor = torch.from_numpy(owned)
        # Expose plain ndarray view for fast C-contiguous NumPy indexing (root `owned` stays
        # alive via `tensor`'s storage owner reference).
        plain = tensor.numpy()
        return plain, tensor


def _compile_col_runs(cols: np.ndarray) -> tuple[tuple[int, int, int, int], ...] | None:
    """Compile strictly ascending column indices into `(dst_lo, dst_hi, src_lo, src_hi)` runs."""
    n = int(cols.size)
    if n == 0:
        return ()
    if n > 1 and bool(np.any(np.diff(cols) <= 0)):
        return None
    runs: list[tuple[int, int, int, int]] = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and int(cols[end]) == int(cols[end - 1]) + 1:
            end += 1
        d0 = int(cols[start])
        runs.append((d0, d0 + (end - start), start, end))
        start = end
    return tuple(runs)


def _compile_zero_runs(width: int, active_cols: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Contiguous column intervals in `[0, width)` that are identically zero."""
    if width <= 0:
        return ()
    if active_cols.size == width:
        return ()
    present = np.zeros(width, dtype=bool)
    if active_cols.size:
        present[active_cols] = True
    z_idx = np.flatnonzero(~present)
    if z_idx.size == 0:
        return ()
    runs: list[tuple[int, int]] = []
    start = 0
    n = int(z_idx.size)
    while start < n:
        end = start + 1
        while end < n and int(z_idx[end]) == int(z_idx[end - 1]) + 1:
            end += 1
        runs.append((int(z_idx[start]), int(z_idx[end - 1]) + 1))
        start = end
    return tuple(runs)


@dataclass(frozen=True)
class _CompiledKeySpec:
    key: str
    kind: str
    dtype: np.dtype[Any] | None = None
    width: int = 0
    tshape: tuple[int, ...] = ()
    is_all: bool = False
    has_bcast: bool = False
    is_full_bcast: bool = False
    a_cols: np.ndarray | None = None
    b_cols: np.ndarray | None = None
    s_cols: np.ndarray | None = None
    a_runs: tuple[tuple[int, int, int, int], ...] | None = None
    b_runs: tuple[tuple[int, int, int, int], ...] | None = None
    s_runs: tuple[tuple[int, int, int, int], ...] | None = None
    z_runs: tuple[tuple[int, int], ...] = ()


def _support_mask(arr2d: np.ndarray) -> np.ndarray:
    """Columns that are not identically +0 (NaN, -0.0 and any non-zero value keep a column)."""
    if arr2d.shape[0] == 0:
        return np.zeros(arr2d.shape[1], dtype=bool)
    if arr2d.dtype == np.bool_:
        return arr2d.any(axis=0)
    if np.issubdtype(arr2d.dtype, np.floating):
        return ((arr2d != 0) | np.isnan(arr2d) | np.signbit(arr2d)).any(axis=0)
    return (arr2d != 0).any(axis=0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _to_numpy(value: Any) -> np.ndarray | None:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return None


def _schema_of(session: Mapping[str, Any]) -> tuple[tuple[str, str, str, tuple[int, ...]], ...]:
    """Structural signature of a session: (key, kind, dtype, trailing shape) per key."""
    if ASSET_ID_KEY not in session:
        raise KeyError(f"session without {ASSET_ID_KEY!r}")
    n_assets = int(_to_numpy(session[ASSET_ID_KEY]).shape[0])
    sig = []
    for key in sorted(session):
        arr = _to_numpy(session[key])
        if arr is None:
            sig.append((key, "json", type(session[key]).__name__, ()))
        elif arr.ndim >= 1 and int(arr.shape[0]) == n_assets and key != DAY_KEY:
            sig.append((key, "asset", arr.dtype.str, tuple(int(d) for d in arr.shape[1:])))
        else:
            sig.append((key, "session", arr.dtype.str, tuple(int(d) for d in arr.shape)))
    return tuple(sig)


def _broadcast_mask_per_session(
    flat: np.ndarray, offsets: np.ndarray, cols: np.ndarray
) -> np.ndarray:
    """Bit-exact mask of columns in `cols` that are constant within every session of a chunk."""
    n_cols = int(cols.size)
    if n_cols == 0 or offsets.size < 2:
        return np.zeros(n_cols, dtype=bool)
    n_sessions = int(offsets.size) - 1
    has_multi_row = False
    sub = np.ascontiguousarray(flat[:, cols])
    itemsize = int(sub.dtype.itemsize)
    raw = sub.view(np.uint8).reshape(int(sub.shape[0]), n_cols, itemsize)
    is_bcast = np.ones(n_cols, dtype=bool)
    for i in range(n_sessions):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi - lo > 1:
            has_multi_row = True
            same = np.all(raw[lo:hi] == raw[lo : lo + 1], axis=(0, 2))
            is_bcast &= same
            if not bool(is_bcast.any()):
                return is_bcast
    if not has_multi_row:
        return np.zeros(n_cols, dtype=bool)
    return is_bcast


class SessionStoreWriter:
    """Append sessions in chronological order; call :meth:`close` to write the manifest."""

    def __init__(
        self,
        root: Path | str,
        *,
        chunk_rows: int = 400_000,
        meta: Mapping[str, Any] | None = None,
        dedup_broadcast: bool = False,
    ) -> None:
        self.root = Path(root)
        if (self.root / "manifest.json").exists():
            raise FileExistsError(f"store already finalised: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_rows = int(chunk_rows)
        if self.chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        self.dedup_broadcast = bool(dedup_broadcast)
        self._meta = dict(meta or {})
        self._buf: list[dict[str, Any]] = []
        self._buf_rows = 0
        self._buf_schema: tuple | None = None
        self._chunks: list[dict[str, Any]] = []
        self._sessions: list[list[int]] = []  # [chunk, row_lo, row_hi, day_int]
        self._last_day: int | None = None
        self._closed = False

    def append(self, session: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("writer is closed")
        schema = _schema_of(session)
        day = int(_to_numpy(session[DAY_KEY]).reshape(-1)[0]) if DAY_KEY in session else -1
        if day >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation: day_int={day} >= {PRE_2024_EPOCH_DAY}")
        if self._last_day is not None and day >= 0 and day <= self._last_day:
            raise ValueError(
                f"sessions must be strictly chronological: {day} after {self._last_day}"
            )
        if self._buf and (schema != self._buf_schema or self._buf_rows >= self.chunk_rows):
            self._flush()
        self._buf_schema = schema
        self._buf.append(dict(session))
        self._buf_rows += int(_to_numpy(session[ASSET_ID_KEY]).shape[0])
        if day >= 0:
            self._last_day = day

    def _flush(self) -> None:
        if not self._buf:
            return
        cid = len(self._chunks)
        cdir = self.root / f"chunk_{cid:05d}"
        cdir.mkdir(exist_ok=True)
        assert self._buf_schema is not None
        n_rows = [int(_to_numpy(s[ASSET_ID_KEY]).shape[0]) for s in self._buf]
        offsets = np.concatenate(([0], np.cumsum(n_rows))).astype(np.int64)
        keys_meta: dict[str, Any] = {}
        files: dict[str, str] = {}
        json_vals: dict[str, list[Any]] = {}
        for key, kind, dtype_str, tshape in self._buf_schema:
            if kind == "json":
                json_vals[key] = [s[key] for s in self._buf]
                keys_meta[key] = {"kind": "json"}
                continue
            arrs = [_to_numpy(s[key]) for s in self._buf]
            if kind == "asset":
                width = int(np.prod(tshape)) if tshape else 1
                flat = np.concatenate([a.reshape(a.shape[0], width) for a in arrs], axis=0)
                sup = _support_mask(flat)
                cols = np.nonzero(sup)[0].astype(np.int32)
                bcast_mask = (
                    _broadcast_mask_per_session(flat, offsets, cols)
                    if (self.dedup_broadcast and key != ASSET_ID_KEY and cols.size > 0)
                    else np.zeros(cols.size, dtype=bool)
                )
                if bool(bcast_mask.any()):
                    bcast_cols = cols[bcast_mask]
                    asset_cols = cols[~bcast_mask]
                    data = np.ascontiguousarray(flat[:, asset_cols])
                    np.save(cdir / f"{key}.npy", data)
                    bcast_data = np.zeros((len(self._buf), int(bcast_cols.size)), dtype=flat.dtype)
                    for si in range(len(self._buf)):
                        lo_s, hi_s = int(offsets[si]), int(offsets[si + 1])
                        if hi_s > lo_s:
                            bcast_data[si] = flat[lo_s, bcast_cols]
                    np.save(cdir / f"{key}__bcast.npy", bcast_data)
                    files[f"{key}__bcast.npy"] = _sha256_file(cdir / f"{key}__bcast.npy")
                    keys_meta[key] = {
                        "kind": "asset",
                        "dtype": dtype_str,
                        "trailing_shape": list(tshape),
                        "width": width,
                        "support": cols.tolist() if len(cols) < width else "all",
                        "asset_cols": asset_cols.tolist(),
                        "broadcast_cols": bcast_cols.tolist(),
                    }
                else:
                    data = np.ascontiguousarray(flat[:, cols])
                    np.save(cdir / f"{key}.npy", data)
                    keys_meta[key] = {
                        "kind": "asset",
                        "dtype": dtype_str,
                        "trailing_shape": list(tshape),
                        "width": width,
                        "support": cols.tolist() if len(cols) < width else "all",
                    }
            else:
                data = np.stack(arrs, axis=0)
                np.save(cdir / f"{key}.npy", data)
                keys_meta[key] = {"kind": "session", "dtype": dtype_str, "shape": list(tshape)}
            files[f"{key}.npy"] = _sha256_file(cdir / f"{key}.npy")
        if json_vals:
            (cdir / "json_values.json").write_text(json.dumps(json_vals), encoding="utf-8")
            files["json_values.json"] = _sha256_file(cdir / "json_values.json")
        for i, s in enumerate(self._buf):
            day = int(_to_numpy(s[DAY_KEY]).reshape(-1)[0]) if DAY_KEY in s else -1
            self._sessions.append([cid, int(offsets[i]), int(offsets[i + 1]), day])
        self._chunks.append(
            {
                "dir": cdir.name,
                "n_sessions": len(self._buf),
                "n_rows": int(offsets[-1]),
                "keys": keys_meta,
                "sha256": files,
            }
        )
        self._buf = []
        self._buf_rows = 0
        self._buf_schema = None

    def close(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("writer is closed")
        self._flush()
        manifest = {
            "schema": STORE_SCHEMA,
            "n_sessions": len(self._sessions),
            "n_rows": int(sum(c["n_rows"] for c in self._chunks)),
            "first_day": self._sessions[0][3] if self._sessions else None,
            "last_day": self._sessions[-1][3] if self._sessions else None,
            "meta": self._meta,
            "chunks": self._chunks,
            "sessions": self._sessions,
        }
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest), encoding="utf-8")
        tmp.replace(self.root / "manifest.json")
        self._closed = True
        return manifest


class SessionStore:
    """Read-only access to a finalised store; sessions are rebuilt bit-for-bit on demand."""

    def __init__(self, root: Path | str, *, max_open_chunks: int = 6) -> None:
        self.root = Path(root)
        man_p = self.root / "manifest.json"
        if not man_p.is_file():
            raise FileNotFoundError(f"store manifest not found: {man_p}")
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != STORE_SCHEMA:
            raise ValueError(f"unexpected store schema in {man_p}: {self.manifest.get('schema')!r}")
        self._sessions = np.asarray(self.manifest["sessions"], dtype=np.int64).reshape(-1, 4)
        if self._sessions.size and int(self._sessions[:, 3].max()) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation in store {self.root}")
        self._chunks = self.manifest["chunks"]
        n_chunks = len(self._chunks)
        chunk_first = np.zeros(n_chunks, dtype=np.int64)
        if self._sessions.size:
            cids = self._sessions[:, 0]
            for cid in range(n_chunks):
                chunk_first[cid] = int(np.searchsorted(cids, cid, side="left"))
        self._chunk_first = chunk_first
        self._max_open = max(1, int(max_open_chunks))
        self._open: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return int(self._sessions.shape[0])

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_open"] = OrderedDict()  # memory maps are reopened lazily in the receiving process
        return state

    @property
    def content_sha256(self) -> str:
        """Digest of every chunk file hash, in order: identifies the stored data exactly."""
        h = hashlib.sha256()
        for ch in self._chunks:
            for fname in sorted(ch["sha256"]):
                h.update(f"{ch['dir']}/{fname}:{ch['sha256'][fname]}\n".encode())
        return h.hexdigest()

    @property
    def meta(self) -> dict[str, Any]:
        return dict(self.manifest.get("meta") or {})

    @property
    def day_ints(self) -> np.ndarray:
        return self._sessions[:, 3].copy()

    @property
    def rows_per_session(self) -> np.ndarray:
        return (self._sessions[:, 2] - self._sessions[:, 1]).copy()

    def _chunk(self, cid: int) -> dict[str, Any]:
        hit = self._open.get(cid)
        if hit is not None:
            self._open.move_to_end(cid)
            return hit
        cmeta = self._chunks[cid]
        cdir = self.root / cmeta["dir"]
        arrays: dict[str, np.ndarray] = {}
        bcast: dict[str, np.ndarray] = {}
        specs: list[_CompiledKeySpec] = []
        for key, km in cmeta["keys"].items():
            kind = str(km["kind"])
            if kind == "json":
                specs.append(_CompiledKeySpec(key=key, kind="json"))
                continue
            arrays[key] = np.load(str(cdir / f"{key}.npy"), mmap_mode="r")
            if kind == "session":
                specs.append(_CompiledKeySpec(key=key, kind="session"))
                continue
            dtype = np.dtype(km["dtype"])
            width = int(km["width"])
            tshape = tuple(int(d) for d in km["trailing_shape"])
            if "broadcast_cols" in km:
                a_cols = np.asarray(km["asset_cols"], dtype=np.int64)
                b_cols = np.asarray(km["broadcast_cols"], dtype=np.int64)
                if b_cols.size:
                    bcast[key] = np.load(str(cdir / f"{key}__bcast.npy"), mmap_mode="r")
                active = (
                    np.concatenate((a_cols, b_cols))
                    if (a_cols.size and b_cols.size)
                    else (a_cols if a_cols.size else b_cols)
                )
                a_runs = _compile_col_runs(a_cols)
                b_runs = _compile_col_runs(b_cols)
                z_runs = _compile_zero_runs(width, active)
                is_full_bcast = (
                    a_cols.size == 0
                    and b_cols.size == width
                    and b_runs is not None
                    and len(b_runs) == 1
                    and b_runs[0] == (0, width, 0, width)
                )
                specs.append(
                    _CompiledKeySpec(
                        key=key,
                        kind="asset",
                        dtype=dtype,
                        width=width,
                        tshape=tshape,
                        has_bcast=True,
                        is_full_bcast=is_full_bcast,
                        a_cols=a_cols,
                        b_cols=b_cols,
                        a_runs=a_runs,
                        b_runs=b_runs,
                        z_runs=z_runs,
                    )
                )
            elif km["support"] == "all":
                specs.append(
                    _CompiledKeySpec(
                        key=key,
                        kind="asset",
                        dtype=dtype,
                        width=width,
                        tshape=tshape,
                        is_all=True,
                    )
                )
            else:
                s_cols = np.asarray(km["support"], dtype=np.int64)
                specs.append(
                    _CompiledKeySpec(
                        key=key,
                        kind="asset",
                        dtype=dtype,
                        width=width,
                        tshape=tshape,
                        s_cols=s_cols,
                        s_runs=_compile_col_runs(s_cols),
                        z_runs=_compile_zero_runs(width, s_cols),
                    )
                )
        loaded: dict[str, Any] = {
            "meta": cmeta,
            "arrays": arrays,
            "bcast": bcast,
            "specs": tuple(specs),
            "json": (
                json.loads((cdir / "json_values.json").read_text(encoding="utf-8"))
                if (cdir / "json_values.json").is_file()
                else {}
            ),
        }
        self._open[cid] = loaded
        while len(self._open) > self._max_open:
            self._open.popitem(last=False)
        return loaded

    @staticmethod
    def _fill_asset_2d(
        spec: _CompiledKeySpec,
        dst: np.ndarray,
        arr: np.ndarray,
        bcast_arr: np.ndarray | None,
        lo: int,
        hi: int,
        pos: int,
    ) -> None:
        """Write a single asset key's columns `[0:spec.width]` into `dst` (bit-exact)."""
        n_rows = hi - lo
        if n_rows <= 0:
            return
        for z0, z1 in spec.z_runs:
            dst[:, z0:z1] = 0
        if spec.has_bcast:
            if spec.a_cols is not None and spec.a_cols.size:
                block = arr[lo:hi]
                if spec.a_runs is not None:
                    for d0, d1, s0, s1 in spec.a_runs:
                        dst[:, d0:d1] = block[:, s0:s1]
                else:
                    dst[:, spec.a_cols] = block
            if spec.b_cols is not None and spec.b_cols.size and bcast_arr is not None:
                brow = bcast_arr[pos : pos + 1]
                if spec.b_runs is not None:
                    for d0, d1, s0, s1 in spec.b_runs:
                        dst[:, d0:d1] = brow[:, s0:s1]
                else:
                    dst[:, spec.b_cols] = brow
        elif spec.is_all:
            np.copyto(dst[:, : spec.width], arr[lo:hi])
        elif spec.s_cols is not None and spec.s_cols.size:
            block = arr[lo:hi]
            if spec.s_runs is not None:
                for d0, d1, s0, s1 in spec.s_runs:
                    dst[:, d0:d1] = block[:, s0:s1]
            else:
                dst[:, spec.s_cols] = block

    def _get_impl(
        self,
        index: int,
        *,
        extra_physics_cols: int = 0,
        physics_slab_pool: _SlabPool | None = None,
    ) -> tuple[SessionDict, int]:
        n = len(self)
        i = int(index)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"session index {index} out of range [0, {n})")
        srow = self._sessions[i]
        cid, lo, hi = int(srow[0]), int(srow[1]), int(srow[2])
        n_rows = hi - lo
        ch = self._chunk(cid)
        pos = i - int(self._chunk_first[cid])
        arrays = ch["arrays"]
        bcasts = ch["bcast"]
        json_map = ch["json"]
        out: SessionDict = {}
        phys_base_dim = -1
        for spec in ch["specs"]:
            key = spec.key
            kind = spec.kind
            if kind == "json":
                out[key] = json_map[key][pos]
                continue
            arr = arrays[key]
            if kind == "session":
                out[key] = torch.from_numpy(np.array(arr[pos], copy=True))
                continue
            dtype = spec.dtype
            width = spec.width
            assert dtype is not None
            if (
                extra_physics_cols > 0
                and physics_slab_pool is not None
                and key == "physics_v4"
                and dtype == np.float32
                and spec.tshape == (width,)
            ):
                full_np, full_t = physics_slab_pool.acquire_f32(
                    (n_rows, width + extra_physics_cols)
                )
                self._fill_asset_2d(spec, full_np, arr, bcasts.get(key), lo, hi, pos)
                out[key] = full_t
                phys_base_dim = width
                continue
            if spec.is_all and not spec.has_bcast:
                full = np.array(arr[lo:hi], dtype=dtype, copy=True)
            elif spec.is_full_bcast and n_rows > 0:
                full = np.empty((n_rows, width), dtype=dtype)
                full[:] = bcasts[key][pos : pos + 1]
            else:
                full = np.empty((n_rows, width), dtype=dtype)
                self._fill_asset_2d(spec, full, arr, bcasts.get(key), lo, hi, pos)
            out[key] = torch.from_numpy(full.reshape((n_rows, *spec.tshape)))
        return out, phys_base_dim

    def get(self, index: int) -> SessionDict:
        sess, _ = self._get_impl(index)
        return sess

    def _get_for_augmenter(
        self, index: int, *, extra_physics_cols: int, slab_pool: _SlabPool
    ) -> tuple[SessionDict, int]:
        return self._get_impl(
            index, extra_physics_cols=extra_physics_cols, physics_slab_pool=slab_pool
        )

    def verify_files(self) -> int:
        """Recompute every chunk file hash; returns the number of files checked."""
        n_ok = 0
        for cmeta in self._chunks:
            for fname, want in cmeta["sha256"].items():
                got = _sha256_file(self.root / cmeta["dir"] / fname)
                if got != want:
                    raise RuntimeError(f"hash mismatch in {cmeta['dir']}/{fname}")
                n_ok += 1
        return n_ok


class SessionSequence(Sequence[SessionDict]):
    """Lazy list-like view over one or more stores (index, slice, iterate, concatenate)."""

    def __init__(
        self,
        parts: Sequence[tuple[SessionStore, np.ndarray]],
        *,
        transforms: Sequence[SessionTransform] = (),
    ) -> None:
        self._parts = [(st, np.asarray(ix, dtype=np.int64)) for st, ix in parts if len(ix)]
        self._lens = np.asarray([len(ix) for _, ix in self._parts], dtype=np.int64)
        self._cum = np.concatenate(([0], np.cumsum(self._lens)))
        self._transforms = tuple(transforms)

    @classmethod
    def from_store(
        cls,
        store: SessionStore,
        start: int = 0,
        stop: int | None = None,
        *,
        transforms: Sequence[SessionTransform] = (),
    ) -> SessionSequence:
        end = len(store) if stop is None else int(stop)
        return cls([(store, np.arange(int(start), end, dtype=np.int64))], transforms=transforms)

    def __len__(self) -> int:
        return int(self._cum[-1])

    def _locate(self, i: int) -> tuple[SessionStore, int]:
        p = int(np.searchsorted(self._cum, i, side="right") - 1)
        store, ix = self._parts[p]
        return store, int(ix[i - int(self._cum[p])])

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            sel = np.arange(len(self), dtype=np.int64)[item]
            parts: list[tuple[SessionStore, np.ndarray]] = []
            for p, (store, ix) in enumerate(self._parts):
                lo, hi = int(self._cum[p]), int(self._cum[p + 1])
                loc = sel[(sel >= lo) & (sel < hi)] - lo
                if loc.size:
                    parts.append((store, ix[loc]))
            return SessionSequence(parts, transforms=self._transforms)
        n = len(self)
        i = int(item)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"session index {item} out of range [0, {n})")
        store, sidx = self._locate(i)
        if self._transforms:
            fn0 = self._transforms[0]
            if getattr(fn0, "_can_prealloc_physics", False):
                sess, base_dim = store._get_for_augmenter(
                    sidx,
                    extra_physics_cols=int(
                        getattr(fn0, "per_asset_extra_physics_dim", fn0.extra_physics_dim)  # type: ignore[attr-defined]
                    ),
                    slab_pool=fn0._get_slab_pool(),  # type: ignore[attr-defined]
                )
                if base_dim >= 0:
                    sess = fn0._augment_preallocated(sess, base_dim)  # type: ignore[attr-defined]
                    for fn in self._transforms[1:]:
                        sess = fn(sess)
                    return sess
                for fn in self._transforms:
                    sess = fn(sess)
                return sess
        sess = store.get(sidx)
        for fn in self._transforms:
            sess = fn(sess)
        return sess

    def __iter__(self) -> Iterator[SessionDict]:
        for i in range(len(self)):
            yield self[i]

    def __add__(self, other: SessionSequence) -> SessionSequence:
        if not isinstance(other, SessionSequence):
            return NotImplemented
        if other._transforms != self._transforms:
            raise ValueError("cannot concatenate sequences with different transforms")
        return SessionSequence([*self._parts, *other._parts], transforms=self._transforms)

    def day_ints(self) -> np.ndarray:
        if not self._parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([st.day_ints[ix] for st, ix in self._parts])

    def n_rows(self) -> int:
        return int(sum(int(st.rows_per_session[ix].sum()) for st, ix in self._parts))

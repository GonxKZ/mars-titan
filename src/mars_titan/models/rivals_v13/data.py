"""Data access of the V13 rivals: one chronological timeline, session features, causal windows.

Everything a rival sees for session `i` is built from sessions `<= i` of the timeline
(train, val, cal and eval one after another, so the first validation sessions keep the history
of the last train sessions). Nothing is filled in: an asset missing on a past day gets zeros
and a presence flag of 0.
"""

from __future__ import annotations

import ctypes
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from mars_titan.models.rivals_v13.common import SPLIT_NAMES, assert_days_sealed

ASSET_FEATURE_KEYS: tuple[str, ...] = ("prices", "fundamentals", "news", "charts", "physics_v4")
MARKET_CONTEXT_KEYS: tuple[str, ...] = ("macro", "high_snr_context")
_MODALITY_MASK_COL: dict[str, int] = {"prices": 0, "fundamentals": 1, "news": 3, "charts": 4}
DEFAULT_HOST_CACHE_MB: float = 1536.0
DEFAULT_ROBUST_SCALER_CHUNK_COLS: int = 64
INPUTS_DESCRIPTION = (
    "prices+fundamentals+news+charts+physics_v4+modality_mask por acción; "
    "media transversal de macro+high_snr_context como contexto de mercado"
)


def _day_of(session: Mapping[str, Any]) -> int:
    day = session["day_int"]
    return int(day.reshape(-1)[0]) if hasattr(day, "reshape") else int(day)


class Timeline:
    """Train, val, cal and eval as one chronological sequence of lazy sessions."""

    def __init__(self, splits: Mapping[str, Any]) -> None:
        self._parts = [splits[name] for name in SPLIT_NAMES]
        lens = [len(part) for part in self._parts]
        self._cum = np.concatenate(([0], np.cumsum(lens))).astype(np.int64)
        days: list[np.ndarray] = []
        for part in self._parts:
            if hasattr(part, "day_ints"):
                days.append(np.asarray(part.day_ints(), dtype=np.int64))
            else:
                days.append(np.asarray([_day_of(s) for s in part], dtype=np.int64))
        self.days = np.concatenate(days) if days else np.zeros(0, dtype=np.int64)
        assert_days_sealed(self.days, where="timeline")
        if self.days.size > 1 and bool(np.any(np.diff(self.days) <= 0)):
            raise ValueError("timeline sessions are not strictly chronological")
        self.market = str(splits.get("market", "")).upper()
        self.dataset_arm = str(splits.get("dataset_arm", ""))
        self.tickers: list[str] = [str(t) for t in (splits.get("tickers") or [])]
        self.dims: dict[str, int] = {k: int(v) for k, v in dict(splits.get("dims") or {}).items()}
        self.dataset_sha256 = str(splits.get("dataset_sha256", ""))
        self.blocks: list[str] = [str(b) for b in dict(splits.get("block_layout") or {})]
        self.purge_sessions = int(splits.get("purge_sessions", 0) or 0)
        self.century_sessions = int(splits.get("continuous_century_prepended", 0) or 0)

    def __len__(self) -> int:
        return int(self._cum[-1])

    def bounds(self, split: str) -> tuple[int, int]:
        k = SPLIT_NAMES.index(split)
        return int(self._cum[k]), int(self._cum[k + 1])

    def split_of(self, index: int) -> str:
        k = int(np.searchsorted(self._cum, int(index), side="right") - 1)
        return SPLIT_NAMES[k]

    def session(self, index: int) -> Mapping[str, Any]:
        i = int(index)
        if not 0 <= i < len(self):
            raise IndexError(f"session index {index} out of range [0, {len(self)})")
        k = int(np.searchsorted(self._cum, i, side="right") - 1)
        sess = self._parts[k][i - int(self._cum[k])]
        day = _day_of(sess)
        assert_days_sealed([day], where=f"session {i}")
        if day != int(self.days[i]):
            raise RuntimeError(f"session {i}: day_int {day} differs from the index {self.days[i]}")
        return sess

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(market=self.market, dataset_arm=self.dataset_arm)
        for name in SPLIT_NAMES:
            lo, hi = self.bounds(name)
            out[name] = dict(
                sessions=hi - lo,
                first_day=int(self.days[lo]) if hi > lo else None,
                last_day=int(self.days[hi - 1]) if hi > lo else None,
            )
        out["max_day"] = int(self.days.max()) if self.days.size else None
        out["dataset_sha256"] = self.dataset_sha256
        out["blocks"] = list(self.blocks)
        out["purge_sessions"] = self.purge_sessions
        out["century_sessions"] = self.century_sessions
        out["feature_dims"] = dict(self.dims)
        return out


@dataclass(frozen=True)
class SessionFeatures:
    """What a rival may read from one session, already as float32 arrays."""

    index: int
    day: int
    ids: np.ndarray  # [N] int64, session order
    x: np.ndarray  # [N, F] float32 asset features
    ctx: np.ndarray  # [M] float32 market context
    y: np.ndarray  # [N] float32 next-session return (non-finite -> 0, see valid)
    valid: np.ndarray  # [N] bool: the label can be used
    vol: np.ndarray  # [N] float32
    adv: np.ndarray  # [N] float32
    exp: np.ndarray  # [N, E] float32
    sorted_ids: np.ndarray  # ids in increasing order
    order: np.ndarray  # argsort of ids
    nonfinite_y: int
    investable: np.ndarray | None = None  # [N] bool: causal investability mask (V14)
    is_crypto: np.ndarray | None = None  # [N] bool: unified crypto asset tag (V14)

    @property
    def n_assets(self) -> int:
        return int(self.ids.shape[0])


def _np32(value: Any) -> np.ndarray:
    arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _tensor_np32_view(t: torch.Tensor) -> np.ndarray:
    """Zero-copy float32 NumPy view when already a CPU float32 tensor."""
    arr = t.detach().cpu().numpy() if t.is_cuda else t.detach().numpy()
    return arr if arr.dtype == np.float32 else arr.astype(np.float32, copy=False)


def _extract_feature_and_ctx_arrays(session: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Single-allocation SIMD NumPy fast path bit-exact to `extract_session_feature_tensors`."""
    mm_raw = session.get("modality_mask")
    mm_np = (
        _tensor_np32_view(mm_raw) if isinstance(mm_raw, torch.Tensor) and mm_raw.ndim == 2 else None
    )

    parts: list[tuple[str, np.ndarray]] = []
    n_rows = -1
    total_cols = 0
    for key in ASSET_FEATURE_KEYS:
        val = session.get(key)
        if isinstance(val, torch.Tensor) and val.ndim == 2:
            arr = _tensor_np32_view(val)
            if n_rows < 0:
                n_rows = int(arr.shape[0])
            parts.append((key, arr))
            total_cols += int(arr.shape[1])

    if mm_np is not None:
        if n_rows < 0:
            n_rows = int(mm_np.shape[0])
        total_cols += int(mm_np.shape[1])

    if n_rows < 0 or (not parts and mm_np is None):
        raise ValueError("Session dictionary contains no valid 2D feature tensors")

    x_out = np.empty((n_rows, total_cols), dtype=np.float32)
    col = 0
    for key, arr in parts:
        w = int(arr.shape[1])
        dst = x_out[:, col : col + w]
        dst[:] = arr
        np.nan_to_num(dst, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        m_col = _MODALITY_MASK_COL.get(key)
        if mm_np is not None and m_col is not None and int(mm_np.shape[1]) > m_col:
            inactive = ~(mm_np[:, m_col] > 0.5)
            if bool(inactive.any()):
                dst[inactive] = 0.0
        col += w

    if mm_np is not None:
        w_mm = int(mm_np.shape[1])
        x_out[:, col : col + w_mm] = mm_np

    ctx_parts: list[np.ndarray] = []
    for key in MARKET_CONTEXT_KEYS:
        val = session.get(key)
        if isinstance(val, torch.Tensor):
            arr = _tensor_np32_view(val).copy()
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if arr.ndim == 2 and arr.shape[0] > 0:
                pooled = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
            else:
                pooled = arr.reshape(-1)
            ctx_parts.append(pooled)
    if ctx_parts:
        ctx_out = np.ascontiguousarray(
            ctx_parts[0] if len(ctx_parts) == 1 else np.concatenate(ctx_parts, axis=0),
            dtype=np.float32,
        )
    elif n_rows > 0:
        ctx_out = np.ascontiguousarray(x_out.mean(axis=0, dtype=np.float64), dtype=np.float32)
    else:
        ctx_out = np.zeros((total_cols,), dtype=np.float32)
    return x_out, ctx_out


def extract_features(session: Mapping[str, Any], index: int) -> SessionFeatures:
    """Asset features and market context exactly as the rivals already in the repo read them."""
    x_arr, ctx_arr = _extract_feature_and_ctx_arrays(session)
    ids = np.ascontiguousarray(session["asset_ids"].detach().cpu().numpy(), dtype=np.int64)
    ids = ids.reshape(-1)
    y_t = session["target_returns"]
    y_raw = _np32(y_t[:, 0] if y_t.ndim == 2 else y_t).reshape(-1)
    valid = np.isfinite(y_raw)
    nonfinite = int((~valid).sum())
    hm = session.get("horizon_mask")
    if isinstance(hm, torch.Tensor) and hm.ndim == 2 and int(hm.shape[0]) == ids.shape[0]:
        valid &= hm[:, 0].detach().cpu().numpy() > 0
    tv = session.get("target_valid_mask")
    if isinstance(tv, torch.Tensor) and int(tv.numel()) == ids.shape[0]:
        valid &= tv.detach().cpu().numpy().astype(bool).reshape(-1)
    inv_t = session.get("is_investable_liq")
    if isinstance(inv_t, torch.Tensor) and int(inv_t.numel()) == ids.shape[0]:
        inv = inv_t.detach().cpu().numpy().astype(bool).reshape(-1)
    else:
        inv = np.ones(ids.shape[0], dtype=bool)
    ic_t = session.get("is_crypto")
    if isinstance(ic_t, torch.Tensor) and int(ic_t.numel()) == ids.shape[0]:
        is_crypto = ic_t.detach().cpu().numpy().astype(bool).reshape(-1)
    elif ic_t is not None and int(np.asarray(ic_t).size) == ids.shape[0]:
        is_crypto = np.asarray(ic_t, dtype=bool).reshape(-1)
    else:
        is_crypto = np.zeros(ids.shape[0], dtype=bool)
    order = np.argsort(ids, kind="stable")
    if ids.size > 1 and bool(np.any(np.diff(ids[order]) == 0)):
        raise ValueError(f"session {index}: repeated asset_ids, windows cannot be aligned")
    return SessionFeatures(
        index=int(index),
        day=_day_of(session),
        ids=ids,
        x=x_arr,
        ctx=ctx_arr.reshape(-1),
        y=np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0),
        valid=valid,
        vol=_np32(session["realized_vol"]).reshape(-1),
        adv=_np32(session["adv_usd"]).reshape(-1),
        exp=_np32(session["exposures"]),
        sorted_ids=ids[order],
        order=order,
        nonfinite_y=nonfinite,
        investable=inv,
        is_crypto=is_crypto,
    )


def _features_nbytes(feats: SessionFeatures) -> int:
    n = (
        int(feats.x.nbytes)
        + int(feats.ctx.nbytes)
        + int(feats.ids.nbytes)
        + int(feats.y.nbytes)
        + int(feats.valid.nbytes)
        + int(feats.vol.nbytes)
        + int(feats.adv.nbytes)
        + int(feats.exp.nbytes)
        + int(feats.sorted_ids.nbytes)
        + int(feats.order.nbytes)
    )
    if feats.investable is not None:
        n += int(feats.investable.nbytes)
    if feats.is_crypto is not None:
        n += int(feats.is_crypto.nbytes)
    return n


@dataclass
class RobustScaler:
    """Median/MAD scaling fitted on train sessions only, then clipped (Qlib RobustZScoreNorm).

    A column whose MAD is zero falls back to its standard deviation, and to no scaling when that
    is zero too, so sparse columns keep their values instead of saturating at the clip.
    """

    x_center: np.ndarray
    x_scale: np.ndarray
    ctx_center: np.ndarray
    ctx_scale: np.ndarray
    clip: float = 3.0
    fit_sessions: int = 0
    fit_rows: int = 0

    @staticmethod
    def _center_scale(
        sample: np.ndarray,
        *,
        chunk_cols: int = DEFAULT_ROBUST_SCALER_CHUNK_COLS,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bit-exact float64 Median/MAD/Std computed in bounded column chunks (< 300 MB peak)."""
        arr = np.asarray(sample)
        if arr.ndim != 2:
            s64 = np.asarray(arr, dtype=np.float64)
            center = np.median(s64, axis=0)
            std = s64.std(axis=0)
            s64 = s64 - center
            np.abs(s64, out=s64)
            mad = np.median(s64, axis=0) * 1.4826
            scale = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
            return center.astype(np.float32), scale.astype(np.float32)

        _, n_cols = arr.shape
        center_out = np.empty(n_cols, dtype=np.float32)
        scale_out = np.empty(n_cols, dtype=np.float32)
        step = max(1, int(chunk_cols))
        for c0 in range(0, n_cols, step):
            c1 = min(n_cols, c0 + step)
            s64 = np.ascontiguousarray(arr[:, c0:c1], dtype=np.float64)
            c_chunk = np.median(s64, axis=0)
            std_chunk = s64.std(axis=0)
            s64 -= c_chunk
            np.abs(s64, out=s64)
            mad_chunk = np.median(s64, axis=0) * 1.4826
            sc_chunk = np.where(
                mad_chunk > 1e-6, mad_chunk, np.where(std_chunk > 1e-6, std_chunk, 1.0)
            )
            center_out[c0:c1] = c_chunk.astype(np.float32)
            scale_out[c0:c1] = sc_chunk.astype(np.float32)
        return center_out, scale_out

    @classmethod
    def fit(
        cls,
        timeline: Timeline,
        *,
        seed: int,
        max_sessions: int = 512,
        max_rows_per_session: int = 1000,
        clip: float = 3.0,
        chunk_cols: int = DEFAULT_ROBUST_SCALER_CHUNK_COLS,
    ) -> RobustScaler:
        lo, hi = timeline.bounds("train")
        if hi <= lo:
            raise ValueError("no train sessions to fit the scaler")
        picks = np.unique(np.linspace(lo, hi - 1, num=min(max_sessions, hi - lo)).astype(np.int64))
        rng = np.random.default_rng([int(seed), 104729])
        xs: list[np.ndarray | None] = []
        ctxs: list[np.ndarray] = []
        total_rows = 0
        feat_dim = 0
        for i in picks.tolist():
            feats = extract_features(timeline.session(i), i)
            x = feats.x
            if x.shape[0] > max_rows_per_session:
                x = np.ascontiguousarray(
                    x[np.sort(rng.choice(x.shape[0], size=max_rows_per_session, replace=False))]
                )
            total_rows += int(x.shape[0])
            feat_dim = int(x.shape[1])
            xs.append(x)
            ctxs.append(feats.ctx)
        # Copy into one pre-allocated float32 buffer while releasing chunks immediately
        x_all = np.empty((total_rows, feat_dim), dtype=np.float32)
        off = 0
        for idx in range(len(xs)):
            chunk = xs[idx]
            assert chunk is not None
            n_r = int(chunk.shape[0])
            x_all[off : off + n_r] = chunk
            off += n_r
            xs[idx] = None
        del xs
        xc, xs_ = cls._center_scale(x_all, chunk_cols=chunk_cols)
        del x_all
        cc, cs = cls._center_scale(np.stack(ctxs, axis=0), chunk_cols=chunk_cols)
        return cls(xc, xs_, cc, cs, float(clip), int(len(picks)), int(total_rows))

    def transform_x(self, x: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
        """Bit-exact in-place single-allocation FP32 robust scaling + clip."""
        arr = np.asarray(x, dtype=np.float32)
        z = np.empty_like(arr, dtype=np.float32) if out is None else out
        np.subtract(arr, self.x_center, out=z)
        np.divide(z, self.x_scale, out=z)
        np.clip(z, -self.clip, self.clip, out=z)
        return z

    def transform_ctx(self, ctx: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
        """Bit-exact in-place single-allocation FP32 robust scaling + clip for market context."""
        arr = np.asarray(ctx, dtype=np.float32)
        z = np.empty_like(arr, dtype=np.float32) if out is None else out
        np.subtract(arr, self.ctx_center, out=z)
        np.divide(z, self.ctx_scale, out=z)
        np.clip(z, -self.clip, self.clip, out=z)
        return z

    def state(self) -> dict[str, Any]:
        return dict(
            x_center=torch.from_numpy(self.x_center.copy()),
            x_scale=torch.from_numpy(self.x_scale.copy()),
            ctx_center=torch.from_numpy(self.ctx_center.copy()),
            ctx_scale=torch.from_numpy(self.ctx_scale.copy()),
            clip=float(self.clip),
            fit_sessions=int(self.fit_sessions),
            fit_rows=int(self.fit_rows),
        )

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> RobustScaler:
        return cls(
            state["x_center"].numpy().astype(np.float32),
            state["x_scale"].numpy().astype(np.float32),
            state["ctx_center"].numpy().astype(np.float32),
            state["ctx_scale"].numpy().astype(np.float32),
            float(state["clip"]),
            int(state["fit_sessions"]),
            int(state["fit_rows"]),
        )


class SessionFeatureSource:
    """Sessions of the timeline as features, with a byte- and count-bounded LRU cache."""

    def __init__(
        self,
        timeline: Timeline,
        *,
        cache_sessions: int = 96,
        scaler: RobustScaler | None = None,
        max_cache_mb: float | None = DEFAULT_HOST_CACHE_MB,
    ) -> None:
        self.timeline = timeline
        self.scaler = scaler
        self._cap = max(2, int(cache_sessions))
        self.cache_capacity = self._cap
        self._max_cache_bytes = (
            int(max(float(max_cache_mb), 0.0) * 1024.0 * 1024.0)
            if max_cache_mb is not None and float(max_cache_mb) > 0.0
            else 0
        )
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, SessionFeatures] = OrderedDict()
        self._cache_bytes: OrderedDict[int, int] = OrderedDict()
        self._cached_bytes = 0
        first = self.get(0)
        self.feature_dim = int(first.x.shape[1])
        self.context_dim = int(first.ctx.shape[0])

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return int(self._cached_bytes)

    def _validate_dims(self, i: int, feats: SessionFeatures) -> None:
        if hasattr(self, "feature_dim") and (
            feats.x.shape[1] != self.feature_dim or feats.ctx.shape[0] != self.context_dim
        ):
            raise ValueError(
                f"session {i}: feature layout {feats.x.shape[1]}+{feats.ctx.shape[0]} differs "
                f"from {self.feature_dim}+{self.context_dim}"
            )

    def extract_raw_no_cache(self, index: int) -> SessionFeatures:
        """Pure stateless extraction of unscaled features (safe to call on a prefetch thread)."""
        i = int(index)
        feats = extract_features(self.timeline.session(i), i)
        self._validate_dims(i, feats)
        return feats

    def get_raw(self, index: int) -> tuple[SessionFeatures, bool]:
        """Return `(feats, already_scaled)` without polluting host cache or scaling on CPU."""
        i = int(index)
        with self._lock:
            hit = self._cache.get(i)
            if hit is not None:
                self._cache.move_to_end(i)
                self._cache_bytes.move_to_end(i)
                return hit, (self.scaler is not None)
        return self.extract_raw_no_cache(i), False

    def get(self, index: int) -> SessionFeatures:
        i = int(index)
        with self._lock:
            hit = self._cache.get(i)
            if hit is not None:
                self._cache.move_to_end(i)
                self._cache_bytes.move_to_end(i)
                return hit
        feats = extract_features(self.timeline.session(i), i)
        if self.scaler is not None:
            feats = SessionFeatures(
                **{
                    **feats.__dict__,
                    "x": self.scaler.transform_x(feats.x, out=feats.x),
                    "ctx": self.scaler.transform_ctx(feats.ctx, out=feats.ctx),
                }
            )
        self._validate_dims(i, feats)
        nbytes = _features_nbytes(feats)
        with self._lock:
            if i in self._cache:
                self._cached_bytes -= self._cache_bytes.pop(i, 0)
                self._cache.pop(i, None)
            self._cache[i] = feats
            self._cache_bytes[i] = nbytes
            self._cached_bytes += nbytes
            while len(self._cache) > self._cap or (
                self._max_cache_bytes > 0
                and self._cached_bytes > self._max_cache_bytes
                and len(self._cache) > 2
            ):
                evicted_k, _ = self._cache.popitem(last=False)
                self._cached_bytes -= self._cache_bytes.pop(evicted_k, 0)
        return feats


@dataclass(frozen=True)
class Window:
    """Causal window of one session: the last T sessions aligned to its assets."""

    index: int
    x: np.ndarray  # [N, T, F + 1]; last channel is the presence flag
    present: np.ndarray  # [N, T] bool
    ctx: np.ndarray  # [T, M]
    features: SessionFeatures


def _resolve_device_cache_mb(
    device: torch.device,
    max_device_cache_mb: float | None,
) -> float:
    """Auto-size GPU session cache from live free VRAM (512..4096 MiB) when unspecified."""
    if device.type != "cuda":
        return 0.0
    if max_device_cache_mb is not None:
        return max(float(max_device_cache_mb), 0.0)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        free_mb = float(free_bytes) / (1024.0 * 1024.0)
        return min(4096.0, max(512.0, free_mb * 0.15))
    except Exception:  # noqa: BLE001
        return 2048.0


class CausalWindowBuilder:
    """Windows `[N, T, F + 1]` of the T most recent sessions, aligned by `asset_ids`.

    Position `T - 1` is session `i` itself and position `T - 1 - k` is session `i - k`. An
    asset that did not trade on a past session keeps zeros and presence 0 there. Sessions after
    `i` are never read.

    On CUDA, sessions are staged via a reusable pinned host slab, scaled and presence-padded
    directly on GPU in strict IEEE FP32 (bit-exact `< 1e-6` vs CPU `RobustScaler`), and held
    in a VRAM-scaled LRU cache (`<= 4 GiB`, preventing `shuffle_block=64` thrashing).
    """

    def __init__(
        self,
        source: SessionFeatureSource,
        lookback: int,
        *,
        device: torch.device | str = "cpu",
        max_device_cache_mb: float | None = None,
    ) -> None:
        self.source = source
        self.lookback = max(1, int(lookback))
        self.feature_dim = source.feature_dim
        self.context_dim = source.context_dim
        self.input_dim = source.feature_dim + 1
        self.device = torch.device(device)
        # Entry layout: (ids, sorted_ids, order, padded_x, ctx, y, valid, n_valid_int)
        self._on_device: OrderedDict[int, tuple[Any, ...]] = OrderedDict()
        self._on_device_bytes: OrderedDict[int, int] = OrderedDict()
        self._cached_bytes = 0
        auto_sized = max_device_cache_mb is None
        resolved_mb = _resolve_device_cache_mb(self.device, max_device_cache_mb)
        self._device_cap = (
            max(int(source.cache_capacity), self.lookback + 1, 96)
            if (self.device.type == "cuda" and auto_sized)
            else int(source.cache_capacity)
        )
        self._max_device_bytes = (
            int(resolved_mb * 1024.0 * 1024.0) if self.device.type == "cuda" else 0
        )
        self._pin_slabs: list[torch.Tensor | None] = [None, None]
        self._pin_events: list[Any] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self.device.type == "cuda" else [None, None]
        )
        self._pin_in_flight: list[bool] = [False, False]
        self._pin_slot = 0
        self._prefetched: dict[int, tuple[SessionFeatures, bool]] = {}

        scaler = getattr(source, "scaler", None)
        if self.device.type == "cuda" and scaler is not None:
            self._gpu_x_center: torch.Tensor | None = torch.from_numpy(
                np.ascontiguousarray(scaler.x_center, dtype=np.float32)
            ).to(self.device)
            self._gpu_x_scale: torch.Tensor | None = torch.from_numpy(
                np.ascontiguousarray(scaler.x_scale, dtype=np.float32)
            ).to(self.device)
            self._gpu_ctx_center: torch.Tensor | None = torch.from_numpy(
                np.ascontiguousarray(scaler.ctx_center, dtype=np.float32)
            ).to(self.device)
            self._gpu_ctx_scale: torch.Tensor | None = torch.from_numpy(
                np.ascontiguousarray(scaler.ctx_scale, dtype=np.float32)
            ).to(self.device)
            self._gpu_clip: float = float(scaler.clip)
        else:
            self._gpu_x_center = None
            self._gpu_x_scale = None
            self._gpu_ctx_center = None
            self._gpu_ctx_scale = None
            self._gpu_clip = 0.0

    def is_cached_on_device(self, index: int) -> bool:
        return int(index) in self._on_device

    def uncached_window_indices(self, index: int) -> list[int]:
        """Return session indices needed for `window(index)` that are not yet in device cache."""
        i = int(index)
        lo = max(0, i - self.lookback + 1)
        return [j for j in range(lo, i + 1) if j not in self._on_device]

    def stage_prefetched(self, items: Mapping[int, tuple[SessionFeatures, bool]]) -> None:
        """Accept raw features pre-extracted on a background thread for upcoming window calls."""
        if items:
            self._prefetched.update(items)

    def clear_prefetched(self) -> None:
        self._prefetched.clear()

    def _copy_x_to_device(self, x_np: np.ndarray) -> torch.Tensor:
        """Copy float32 `[N, F]` to `self.device` via DMA-race-free double-buffered pinned slabs."""
        n_rows, n_cols = int(x_np.shape[0]), int(x_np.shape[1])
        need = n_rows * n_cols
        if self.device.type != "cuda" or need == 0:
            return torch.from_numpy(x_np).to(self.device, non_blocking=(self.device.type == "cuda"))
        slot = self._pin_slot
        if self._pin_in_flight[slot] and self._pin_events[slot] is not None:
            self._pin_events[slot].synchronize()
            self._pin_in_flight[slot] = False
        slab = self._pin_slabs[slot]
        if slab is None or int(slab.numel()) < need:
            cap = max(need, int(math.ceil(float(need) * 1.25)), 1)
            slab = torch.empty((cap,), dtype=torch.float32, pin_memory=True)
            self._pin_slabs[slot] = slab
        pin_view = slab[:need].view(n_rows, n_cols)
        if x_np.flags.c_contiguous and x_np.dtype == np.float32:
            ctypes.memmove(pin_view.data_ptr(), x_np.ctypes.data, need * 4)
        else:
            pin_view.copy_(torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)))
        out_gpu = pin_view.to(self.device, non_blocking=True)
        if self._pin_events[slot] is not None:
            self._pin_events[slot].record()
            self._pin_in_flight[slot] = True
        self._pin_slot = slot ^ 1
        return out_gpu

    def _device_session(self, index: int) -> tuple[Any, ...]:
        """`(ids, sorted_ids, order, padded_x, ctx, y, valid, n_valid)` cached on `self.device`."""
        hit = self._on_device.get(index)
        if hit is not None:
            self._on_device.move_to_end(index)
            self._on_device_bytes.move_to_end(index)
            return hit

        pref = self._prefetched.pop(index, None)
        if pref is not None:
            feats, already_scaled = pref
        elif self.device.type == "cuda" and hasattr(self.source, "get_raw"):
            feats, already_scaled = self.source.get_raw(index)
        else:
            feats = self.source.get(index)
            already_scaled = True

        n_assets = feats.n_assets
        n_valid = int(feats.valid.sum())
        nb = self.device.type == "cuda"

        if nb:
            from mars_titan.training.campaign_v13.telemetry import active_step_telemetry

            tel = active_step_telemetry()
            if tel is not None:
                tel.mark_h2d_start()
            try:
                raw_x_gpu = self._copy_x_to_device(feats.x)
                ids_g = torch.from_numpy(feats.ids).to(self.device, non_blocking=True)
                sids_g = torch.from_numpy(feats.sorted_ids).to(self.device, non_blocking=True)
                ord_g = torch.from_numpy(feats.order).to(self.device, non_blocking=True)
                ctx_g = torch.from_numpy(feats.ctx).to(self.device, non_blocking=True)
                y_g = torch.from_numpy(feats.y).to(self.device, non_blocking=True)
                val_g = torch.from_numpy(feats.valid).to(self.device, non_blocking=True)
            finally:
                if tel is not None:
                    tel.mark_h2d_end()
            padded = torch.empty(
                (n_assets, self.input_dim), dtype=torch.float32, device=self.device
            )
            dst_x = padded[:, : self.feature_dim]
            if (
                not already_scaled
                and self._gpu_x_center is not None
                and self._gpu_x_scale is not None
            ):
                torch.sub(raw_x_gpu, self._gpu_x_center, out=dst_x)
                dst_x.div_(self._gpu_x_scale)
                dst_x.clamp_(-self._gpu_clip, self._gpu_clip)
                assert self._gpu_ctx_center is not None and self._gpu_ctx_scale is not None
                ctx_g = (
                    (ctx_g - self._gpu_ctx_center)
                    .div_(self._gpu_ctx_scale)
                    .clamp_(-self._gpu_clip, self._gpu_clip)
                )
            else:
                dst_x.copy_(raw_x_gpu)
            padded[:, self.feature_dim].fill_(1.0)
            entry: tuple[Any, ...] = (ids_g, sids_g, ord_g, padded, ctx_g, y_g, val_g, n_valid)
        else:
            scaler = getattr(self.source, "scaler", None)
            x_arr = (
                scaler.transform_x(feats.x)
                if (not already_scaled and scaler is not None)
                else feats.x
            )
            ctx_arr = (
                scaler.transform_ctx(feats.ctx)
                if (not already_scaled and scaler is not None)
                else feats.ctx
            )
            padded = torch.empty((n_assets, self.input_dim), dtype=torch.float32)
            padded[:, : self.feature_dim] = torch.from_numpy(x_arr)
            padded[:, self.feature_dim].fill_(1.0)
            entry = (
                torch.from_numpy(feats.ids),
                torch.from_numpy(feats.sorted_ids),
                torch.from_numpy(feats.order),
                padded,
                torch.from_numpy(ctx_arr),
                torch.from_numpy(feats.y),
                torch.from_numpy(feats.valid),
                n_valid,
            )

        nbytes = sum(
            int(t.numel()) * int(t.element_size()) for t in entry if isinstance(t, torch.Tensor)
        )
        self._on_device[index] = entry
        self._on_device_bytes[index] = nbytes
        self._cached_bytes += nbytes
        while len(self._on_device) > self._device_cap or (
            self._max_device_bytes > 0
            and self._cached_bytes > self._max_device_bytes
            and len(self._on_device) > self.lookback
        ):
            evicted_k, _ = self._on_device.popitem(last=False)
            self._cached_bytes -= self._on_device_bytes.pop(evicted_k, 0)
        return entry

    def session_valid_count(self, index: int) -> int:
        """Number of valid labeled rows in session `index` (cached on device, zero CPU rescan)."""
        return int(self._device_session(int(index))[7])

    def window_tensors(self, index: int) -> dict[str, torch.Tensor]:
        """The same window as :meth:`window`, built on the device and time-major (0 host syncs).

        Returns `x` as `[T, N, F + 1]` (presence flag in the last channel) and `ctx` as
        `[T, M]`. Sessions stay cached on the device, so on GPU the alignment costs no host
        copies; the values are identical to the reference implementation in NumPy.
        """
        i = int(index)
        cur_ids, _, _, cur_x, cur_ctx, _, _, _ = self._device_session(i)
        n, t_len = int(cur_x.shape[0]), self.lookback
        # Allocate uninitialized output and zero only unused leading pad slots (halves HBM writes!)
        x = torch.empty((t_len, n, self.input_dim), dtype=torch.float32, device=self.device)
        ctx = torch.zeros((t_len, self.context_dim), dtype=torch.float32, device=self.device)
        zero_s = x.new_zeros(())
        x[t_len - 1].copy_(cur_x)
        ctx[t_len - 1].copy_(cur_ctx)
        filled_lo = t_len - 1
        for k in range(1, t_len):
            j = i - k
            if j < 0:
                break
            slot = t_len - 1 - k
            filled_lo = slot
            _, prev_sorted, prev_order, prev_x, prev_ctx, _, _, _ = self._device_session(j)
            ctx[slot].copy_(prev_ctx)
            if int(prev_x.shape[0]) == 0 or n == 0:
                x[slot].zero_()
                continue
            pos = torch.searchsorted(prev_sorted, cur_ids).clamp_(max=int(prev_sorted.shape[0]) - 1)
            hit = prev_sorted[pos] == cur_ids
            dst = x[slot]
            torch.index_select(prev_x, 0, prev_order[pos], out=dst)
            torch.where(hit.unsqueeze(-1), dst, zero_s, out=dst)
        if filled_lo > 0:
            x[:filled_lo].zero_()
        return dict(x=x, ctx=ctx)

    def window_batch(self, index: int) -> dict[str, torch.Tensor]:
        """Build `{x, ctx, y, valid}` directly from device cache with zero redundant CPU reads."""
        i = int(index)
        cur_entry = self._device_session(i)
        batch = self.window_tensors(i)
        batch["y"] = cur_entry[5]
        batch["valid"] = cur_entry[6]
        return batch

    def window(self, index: int) -> Window:
        i = int(index)
        cur = self.source.get(i)
        n, f, t_len = cur.n_assets, self.feature_dim, self.lookback
        x = np.zeros((n, t_len, f + 1), dtype=np.float32)
        present = np.zeros((n, t_len), dtype=bool)
        ctx = np.zeros((t_len, self.context_dim), dtype=np.float32)
        x[:, t_len - 1, :f] = cur.x
        x[:, t_len - 1, f] = 1.0
        present[:, t_len - 1] = True
        ctx[t_len - 1] = cur.ctx
        for k in range(1, t_len):
            j = i - k
            if j < 0:
                break
            prev = self.source.get(j)
            ctx[t_len - 1 - k] = prev.ctx
            if prev.n_assets == 0 or n == 0:
                continue
            pos = np.searchsorted(prev.sorted_ids, cur.ids)
            pos = np.minimum(pos, prev.n_assets - 1)
            hit = prev.sorted_ids[pos] == cur.ids
            if not bool(hit.any()):
                continue
            rows = np.nonzero(hit)[0]
            x[rows, t_len - 1 - k, :f] = prev.x[prev.order[pos[rows]]]
            x[rows, t_len - 1 - k, f] = 1.0
            present[rows, t_len - 1 - k] = True
        return Window(index=i, x=x, present=present, ctx=ctx, features=cur)


def epoch_order(n: int, *, seed: int, epoch: int, block: int, mode: str) -> np.ndarray:
    """Order of the train sessions of one epoch (every session exactly once).

    `block_shuffle` shuffles blocks of consecutive sessions and the sessions inside each block:
    random enough for SGD and local enough to read each stored session about once per epoch.
    """
    if mode == "chrono":
        return np.arange(int(n), dtype=np.int64)
    if mode != "block_shuffle":
        raise ValueError(f"unknown train order {mode!r}")
    rng = np.random.default_rng([int(seed), int(epoch), 7919])
    size = max(1, int(block))
    starts = np.arange(0, int(n), size, dtype=np.int64)
    rng.shuffle(starts)
    parts: list[np.ndarray] = []
    for start in starts.tolist():
        seg = np.arange(start, min(int(n), start + size), dtype=np.int64)
        rng.shuffle(seg)
        parts.append(seg)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def stack_rows(chunks: Sequence[np.ndarray], *, width: int | None = None) -> np.ndarray:
    if chunks:
        return np.concatenate(chunks, axis=0)
    return np.zeros((0,) if width is None else (0, width), dtype=np.float32)

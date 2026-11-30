"""Data access of the V13 rivals: one chronological timeline, session features, causal windows.

Everything a rival sees for session `i` is built from sessions `<= i` of the timeline
(train, val, cal and eval one after another, so the first validation sessions keep the history
of the last train sessions). Nothing is filled in: an asset missing on a past day gets zeros
and a presence flag of 0.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from mars_titan.models.rivals_v13.common import SPLIT_NAMES, assert_days_sealed

ASSET_FEATURE_KEYS: tuple[str, ...] = ("prices", "fundamentals", "news", "charts", "physics_v4")
MARKET_CONTEXT_KEYS: tuple[str, ...] = ("macro", "high_snr_context")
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


def extract_features(session: Mapping[str, Any], index: int) -> SessionFeatures:
    """Asset features and market context exactly as the rivals already in the repo read them."""
    from mars_titan.models.baselines.master_cross_stock_sota import (
        extract_session_feature_tensors,
    )

    x_t, ctx_t = extract_session_feature_tensors(session, device="cpu")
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
        x=_np32(x_t),
        ctx=_np32(ctx_t).reshape(-1),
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
    def _center_scale(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s64 = np.asarray(sample, dtype=np.float64)
        center = np.median(s64, axis=0)
        mad = np.median(np.abs(s64 - center), axis=0) * 1.4826
        std = s64.std(axis=0)
        scale = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
        return center.astype(np.float32), scale.astype(np.float32)

    @classmethod
    def fit(
        cls,
        timeline: Timeline,
        *,
        seed: int,
        max_sessions: int = 512,
        max_rows_per_session: int = 1000,
        clip: float = 3.0,
    ) -> RobustScaler:
        lo, hi = timeline.bounds("train")
        if hi <= lo:
            raise ValueError("no train sessions to fit the scaler")
        picks = np.unique(np.linspace(lo, hi - 1, num=min(max_sessions, hi - lo)).astype(np.int64))
        rng = np.random.default_rng([int(seed), 104729])
        xs: list[np.ndarray] = []
        ctxs: list[np.ndarray] = []
        for i in picks.tolist():
            feats = extract_features(timeline.session(i), i)
            x = feats.x
            if x.shape[0] > max_rows_per_session:
                x = x[np.sort(rng.choice(x.shape[0], size=max_rows_per_session, replace=False))]
            xs.append(x)
            ctxs.append(feats.ctx)
        x_all = np.concatenate(xs, axis=0)
        xc, xs_ = cls._center_scale(x_all)
        cc, cs = cls._center_scale(np.stack(ctxs, axis=0))
        return cls(xc, xs_, cc, cs, float(clip), int(len(picks)), int(x_all.shape[0]))

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.x_center) / self.x_scale
        return np.clip(z, -self.clip, self.clip).astype(np.float32, copy=False)

    def transform_ctx(self, ctx: np.ndarray) -> np.ndarray:
        z = (ctx - self.ctx_center) / self.ctx_scale
        return np.clip(z, -self.clip, self.clip).astype(np.float32, copy=False)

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
    """Sessions of the timeline as features, with a small cache of the most recent ones."""

    def __init__(
        self, timeline: Timeline, *, cache_sessions: int = 96, scaler: RobustScaler | None = None
    ) -> None:
        self.timeline = timeline
        self.scaler = scaler
        self._cap = max(2, int(cache_sessions))
        self.cache_capacity = self._cap
        self._cache: OrderedDict[int, SessionFeatures] = OrderedDict()
        first = self.get(0)
        self.feature_dim = int(first.x.shape[1])
        self.context_dim = int(first.ctx.shape[0])

    def get(self, index: int) -> SessionFeatures:
        i = int(index)
        hit = self._cache.get(i)
        if hit is not None:
            self._cache.move_to_end(i)
            return hit
        feats = extract_features(self.timeline.session(i), i)
        if self.scaler is not None:
            feats = SessionFeatures(
                **{
                    **feats.__dict__,
                    "x": self.scaler.transform_x(feats.x),
                    "ctx": self.scaler.transform_ctx(feats.ctx),
                }
            )
        if hasattr(self, "feature_dim") and (
            feats.x.shape[1] != self.feature_dim or feats.ctx.shape[0] != self.context_dim
        ):
            raise ValueError(
                f"session {i}: feature layout {feats.x.shape[1]}+{feats.ctx.shape[0]} differs "
                f"from {self.feature_dim}+{self.context_dim}"
            )
        self._cache[i] = feats
        while len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return feats


@dataclass(frozen=True)
class Window:
    """Causal window of one session: the last T sessions aligned to its assets."""

    index: int
    x: np.ndarray  # [N, T, F + 1]; last channel is the presence flag
    present: np.ndarray  # [N, T] bool
    ctx: np.ndarray  # [T, M]
    features: SessionFeatures


class CausalWindowBuilder:
    """Windows `[N, T, F + 1]` of the T most recent sessions, aligned by `asset_ids`.

    Position `T - 1` is session `i` itself and position `T - 1 - k` is session `i - k`. An
    asset that did not trade on a past session keeps zeros and presence 0 there. Sessions after
    `i` are never read.
    """

    def __init__(
        self,
        source: SessionFeatureSource,
        lookback: int,
        *,
        device: torch.device | str = "cpu",
        max_device_cache_mb: float = 512.0,
    ) -> None:
        self.source = source
        self.lookback = max(1, int(lookback))
        self.feature_dim = source.feature_dim
        self.context_dim = source.context_dim
        self.input_dim = source.feature_dim + 1
        self.device = torch.device(device)
        self._on_device: OrderedDict[int, tuple[torch.Tensor, ...]] = OrderedDict()
        self._on_device_bytes: OrderedDict[int, int] = OrderedDict()
        self._cached_bytes = 0
        self._device_cap = source.cache_capacity
        self._max_device_bytes = (
            int(max(float(max_device_cache_mb), 0.0) * 1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0
        )

    def _device_session(self, index: int) -> tuple[torch.Tensor, ...]:
        """`(ids, sorted ids, order, features + presence 1, context)` of a session on the device."""
        hit = self._on_device.get(index)
        if hit is not None:
            self._on_device.move_to_end(index)
            self._on_device_bytes.move_to_end(index)
            return hit
        feats = self.source.get(index)
        padded = torch.ones((feats.n_assets, self.input_dim), dtype=torch.float32)
        padded[:, : self.feature_dim] = torch.from_numpy(feats.x)
        nb = self.device.type == "cuda"
        entry = (
            torch.from_numpy(feats.ids).to(self.device, non_blocking=nb),
            torch.from_numpy(feats.sorted_ids).to(self.device, non_blocking=nb),
            torch.from_numpy(feats.order).to(self.device, non_blocking=nb),
            padded.to(self.device, non_blocking=nb),
            torch.from_numpy(feats.ctx).to(self.device, non_blocking=nb),
        )
        nbytes = sum(int(t.numel()) * int(t.element_size()) for t in entry)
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

    def window_tensors(self, index: int) -> dict[str, torch.Tensor]:
        """The same window as :meth:`window`, built on the device and time-major (0 host syncs).

        Returns `x` as `[T, N, F + 1]` (presence flag in the last channel) and `ctx` as
        `[T, M]`. Sessions stay cached on the device, so on GPU the alignment costs no host
        copies; the values are identical to the reference implementation in NumPy.
        """
        i = int(index)
        cur_ids, _, _, cur_x, cur_ctx = self._device_session(i)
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
            _, prev_sorted, prev_order, prev_x, prev_ctx = self._device_session(j)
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

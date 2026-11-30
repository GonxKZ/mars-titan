"""Dataset v13: full-history sessions served from disk-backed stores.

Two editions per market, both strictly pre-2024:

* `v13_moderno_2000`  - every modern session (US 2000-2023, CN 2006-2023);
* `v13_continuo_1926` - the same modern sessions preceded, without a gap, by the historical
  tape (US 1926-1999, CN 1992-2005), with no cap on assets per session.

Sessions are produced once by the reference code paths (panel assembly, external and master
attachments, historical conversion) and written to :mod:`mars_titan.data.session_store_v13`;
this module only cuts the chronological splits and exposes them as lazy sequences.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mars_titan.data.csr_block_v14 import (
    CSR_BLOCK_SCHEMA_VERSION,
    unpack_mask_bits,
)
from mars_titan.data.session_store_v13 import (
    SessionSequence,
    SessionStore,
    SessionTransform,
)

PRE_2024_EPOCH_DAY = 19723
DATASET_ARMS: tuple[str, ...] = ("v13_moderno_2000", "v13_continuo_1926")
N_VAL_SESSIONS = 120
N_CAL_SESSIONS = 120
N_EVAL_SESSIONS = 252
LABEL_HORIZON_SESSIONS = 1


def split_bounds(
    n_sessions: int,
    *,
    n_val: int = N_VAL_SESSIONS,
    n_cal: int = N_CAL_SESSIONS,
    n_eval: int = N_EVAL_SESSIONS,
) -> tuple[int, int, int]:
    """Indices `(i_val, i_cal, i_eval)` of the contiguous chronological cuts.

    Same rule as the reference loader: eval is the last `n_eval` sessions, preceded by cal,
    preceded by val; everything before is train.
    """
    i_ev = max(1, int(n_sessions) - int(n_eval))
    i_ca = max(1, i_ev - int(n_cal))
    i_va = max(1, i_ca - int(n_val))
    return i_va, i_ca, i_ev


def iter_continuous_century_sessions(
    payload: Mapping[str, Any],
    *,
    market: str,
    dims: Mapping[str, int],
    modern_tickers: Sequence[str],
    first_modern_session: Mapping[str, torch.Tensor],
    daily_v9_dims: Sequence[int] | None,
    daily_v9_regime_names: Sequence[str] | None,
    max_assets_per_session: int = 0,
    keep_unlabeled_traded: bool = False,
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream historical sessions in the modern tensor layout, one at a time.

    Arithmetic and ordering replicate `prepend_continuous_century_to_splits` (reference, eager)
    with `max_pre_sessions=0`; the only difference is that sessions are yielded instead of being
    accumulated in a list. Historical-only tickers receive ids from 10,000 upwards in order of
    first appearance, so ids are stable for the whole stream.
    """
    import datetime

    mkt = str(market).strip().upper()
    cut_date = "2000-01-01" if mkt == "US" else "2006-01-01"
    if str(payload.get("market", "")).upper() != mkt:
        raise ValueError(f"FM-8 mismatch: {payload.get('market')!r} != {mkt!r}")
    raw_sessions = list(payload.get("sessions") or [])
    raw_d0 = first_modern_session["day_int"]
    first_modern_day = int(raw_d0.item()) if isinstance(raw_d0, torch.Tensor) else int(raw_d0)

    epoch_ref = datetime.date(1970, 1, 1)
    # A tape that bridges the label warm-up of the modern panel declares where it ends
    # (`tape_end_exclusive` = first valid modern session); it must match the store exactly.
    tape_end = payload.get("tape_end_exclusive")
    if tape_end is not None:
        limit_date = str(tape_end)[:10]
        y_e, m_e, d_e = (int(p) for p in limit_date.split("-"))
        if (datetime.date(y_e, m_e, d_e) - epoch_ref).days != first_modern_day:
            raise ValueError(
                f"tape_end_exclusive={limit_date!r} is not the first modern session "
                f"(epoch day {first_modern_day})"
            )
    else:
        limit_date = cut_date
    eligible: list[tuple[int, Mapping[str, Any]]] = []
    for s in raw_sessions:
        d_str = str(s.get("date", ""))[:10]
        if d_str >= limit_date or d_str >= "2024-01-01":
            raise ValueError(f"historical tape leak: date={d_str!r} >= {limit_date!r}")
        if "day_int" in s:
            d_int = int(s["day_int"])
        else:
            y_i, m_i, d_i = (int(p) for p in d_str.split("-"))
            d_int = (datetime.date(y_i, m_i, d_i) - epoch_ref).days
        if d_int < first_modern_day and d_int < PRE_2024_EPOCH_DAY:
            eligible.append((d_int, s))

    px_dim = int(dims["prices_dim"])
    fd_dim = int(dims["fundamentals_dim"])
    mc_dim = int(dims["macro_dim"])
    nw_dim = int(dims["news_dim"])
    ch_dim = int(dims["charts_dim"])
    phys_dim = int(dims["physics_dim"])
    ctx_dim = int(dims["context_dim"])
    exp_dim = int(dims["exposures_dim"])
    rmt_dim = int(dims["rmt_dim"])

    mm_dtype = first_modern_session["modality_mask"].dtype
    has_mod_present = "modality_present" in first_modern_session
    has_high_snr = "high_snr_context" in first_modern_session
    has_ctx = "context" in first_modern_session
    has_tv_mask = bool(keep_unlabeled_traded)
    has_quality_flags = bool(keep_unlabeled_traded) and (
        "is_investable_liq" in first_modern_session
    )

    tick_to_id: dict[str, int] = {str(t): i for i, t in enumerate(modern_tickers)}
    next_hist_id = max(10_000, len(tick_to_id) + 100)
    cap_assets = int(max_assets_per_session)
    if cap_assets <= 0:
        cap_assets = int(os.environ.get("MARS_TITAN_MAX_PRE2000_ASSETS", "0"))

    d9 = daily_v9_dims
    r9_dim = int(d9[0]) if isinstance(d9, list | tuple) and len(d9) == 2 else 0
    a9_dim = int(d9[1]) if isinstance(d9, list | tuple) and len(d9) == 2 else 0
    v10_reg_start = (
        phys_dim - a9_dim - r9_dim if (r9_dim > 0 and phys_dim >= r9_dim + a9_dim) else -1
    )
    modern_reg_names = [str(n) for n in (daily_v9_regime_names or [])]
    cent_reg_names = [str(n) for n in (payload.get("regime_feature_names") or [])]
    if not cent_reg_names:
        from mars_titan.data.master_multimodal_fusion_v10_sota import V10_REGIME_NAMES

        cent_reg_names = list(V10_REGIME_NAMES)
    reg_col_pairs: list[tuple[int, int]] = []
    if v10_reg_start >= 0:
        if modern_reg_names and len(modern_reg_names) == r9_dim:
            mod_name_to_idx = {nm: idx for idx, nm in enumerate(modern_reg_names)}
            n_cr = len(cent_reg_names)
            for ci, cname in enumerate(cent_reg_names):
                di = mod_name_to_idx.get(cname)
                if di is not None:
                    reg_col_pairs.append((ci - n_cr, v10_reg_start + di))
        else:
            n_fb = min(len(cent_reg_names), r9_dim)
            for k in range(n_fb):
                reg_col_pairs.append((k - len(cent_reg_names), v10_reg_start + r9_dim - n_fb + k))

    for d_int, s in eligible:
        x_np = np.nan_to_num(
            np.asarray(
                s["x"].numpy() if isinstance(s["x"], torch.Tensor) else s["x"], dtype=np.float32
            ),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        y_np = np.asarray(
            s["y"].numpy() if isinstance(s["y"], torch.Tensor) else s["y"], dtype=np.float32
        )
        fin = np.isfinite(y_np)
        if keep_unlabeled_traded:
            if int(x_np.shape[0]) < 16:
                continue
            x_np = np.clip(x_np, -8.0, 8.0)
            y_valid = fin.copy()
            y_np = np.where(y_valid, np.clip(y_np, -0.5, 0.5), 0.0).astype(np.float32)
        else:
            if int(fin.sum()) < 16:
                continue
            x_np = np.clip(x_np[fin], -8.0, 8.0)
            y_np = np.clip(y_np[fin], -0.5, 0.5)
            y_valid = np.ones(len(y_np), dtype=bool)

        raw_assets = s.get("assets")
        if isinstance(raw_assets, list) and len(raw_assets) == len(fin):
            if keep_unlabeled_traded:
                act_assets = [str(tk) for tk in raw_assets]
            else:
                act_assets = [str(raw_assets[k]) for k in np.nonzero(fin)[0].tolist()]
            if cap_assets > 0 and len(act_assets) > cap_assets:
                det_pairs = sorted((tk, idx) for idx, tk in enumerate(act_assets))
                keep_idx = sorted(idx for _, idx in det_pairs[:cap_assets])
                x_np = x_np[keep_idx]
                y_np = y_np[keep_idx]
                y_valid = y_valid[keep_idx]
                act_assets = [act_assets[idx] for idx in keep_idx]
            n_a, in_d = x_np.shape
            aids = np.empty(n_a, dtype=np.int64)
            for idx_a, tk in enumerate(act_assets):
                aid = tick_to_id.get(tk)
                if aid is None:
                    aid = next_hist_id
                    tick_to_id[tk] = aid
                    next_hist_id += 1
                aids[idx_a] = aid
        else:
            if cap_assets > 0 and len(x_np) > cap_assets:
                x_np = x_np[:cap_assets]
                y_np = y_np[:cap_assets]
                y_valid = y_valid[:cap_assets]
            n_a, in_d = x_np.shape
            aids = np.arange(10_000, 10_000 + n_a, dtype=np.int64)

        px = np.zeros((n_a, px_dim), dtype=np.float32)
        px_k = min(px_dim, min(7, in_d))
        px[:, :px_k] = x_np[:, :px_k]

        mc = np.zeros((n_a, mc_dim), dtype=np.float32)
        if in_d > 7:
            mc_k = min(mc_dim, in_d - 7)
            mc[:, :mc_k] = x_np[:, 7 : 7 + mc_k]

        exp_s = np.zeros((n_a, exp_dim), dtype=np.float32)
        exp_k = min(exp_dim, min(7, in_d))
        exp_s[:, :exp_k] = x_np[:, :exp_k]

        ctx = np.zeros((n_a, ctx_dim), dtype=np.float32)
        ctx_src = np.concatenate([mc[:, : min(4, mc_dim)], exp_s[:, : min(4, exp_dim)]], axis=-1)
        ctx_k = min(ctx_dim, ctx_src.shape[1])
        ctx[:, :ctx_k] = ctx_src[:, :ctx_k]

        phys = np.zeros((n_a, phys_dim), dtype=np.float32)
        p_head = min(phys_dim, min(7, in_d))
        phys[:, :p_head] = x_np[:, :p_head]
        if in_d > 9 and reg_col_pairs:
            for src_rel, dst_col in reg_col_pairs:
                src_col = in_d + src_rel
                if 7 <= src_col < in_d and 0 <= dst_col < phys_dim:
                    phys[:, dst_col] = x_np[:, src_col]

        mm_np = np.zeros((n_a, 5), dtype=bool)
        mm_np[:, 0] = True
        mm_np[:, 2] = True
        mm_t = torch.from_numpy(mm_np).to(dtype=mm_dtype)

        r_vol = np.clip(np.abs(x_np[:, 5]) * 0.02 + 0.01, 1e-4, 0.5).astype(np.float32)
        y6 = np.zeros((n_a, 6), dtype=np.float32)
        y6[:, 0] = y_np.astype(np.float32)
        h_mask = np.zeros((n_a, 6), dtype=np.float32)
        h_mask[:, 0] = y_valid.astype(np.float32)
        ctx_t = torch.from_numpy(ctx)
        sess: dict[str, torch.Tensor] = {
            "day_int": torch.tensor(d_int, dtype=torch.int64),
            "asset_ids": torch.from_numpy(aids),
            "prices": torch.from_numpy(px),
            "fundamentals": torch.zeros((n_a, fd_dim), dtype=torch.float32),
            "macro": torch.from_numpy(mc),
            "news": torch.zeros((n_a, nw_dim), dtype=torch.float32),
            "charts": torch.zeros((n_a, ch_dim), dtype=torch.float32),
            "physics_v4": torch.from_numpy(phys),
            "exposures": torch.from_numpy(exp_s),
            "rmt_loadings": torch.zeros((n_a, rmt_dim), dtype=torch.float32),
            "modality_mask": mm_t,
            "modality_age": torch.ones((n_a, 5), dtype=torch.float32),
            "realized_vol": torch.from_numpy(r_vol),
            "adv_usd": torch.full((n_a,), 1e7, dtype=torch.float32),
            "target_returns": torch.from_numpy(y6),
            "horizon_mask": torch.from_numpy(h_mask),
        }
        if has_tv_mask:
            sess["target_valid_mask"] = torch.from_numpy(y_valid.astype(bool))
        if has_quality_flags:
            sess["price_raw"] = torch.zeros((n_a,), dtype=torch.float32)
            sess["vol_raw"] = torch.zeros((n_a,), dtype=torch.float32)
            sess["dollar_vol_raw"] = torch.zeros((n_a,), dtype=torch.float32)
            sess["is_investable_liq"] = torch.ones((n_a,), dtype=torch.bool)
            sess["is_microcap_spike_flag"] = torch.zeros((n_a,), dtype=torch.bool)
        if has_high_snr:
            sess["high_snr_context"] = ctx_t
        if has_ctx:
            sess["context"] = ctx_t
        if has_mod_present:
            sess["modality_present"] = mm_t.clone()
        yield sess


# --------------------------------------------------------------------------------------------
# Feature blocks: extra, separately materialised channels joined to each session on access.
# --------------------------------------------------------------------------------------------

BLOCK_ORDER: tuple[str, ...] = (
    "crypto_context",
    "crypto_context_v2",
    "quant40",
    "quant34_v2",
    "intraday_10tf",
    "intraday_10tf_v2",
    "intraday_traj",
    "intraday_traj_v2",
    "quantmind",
    "quantmind_v2",
    "century_regime",
    "century_regime_v2",
    "ta_stat_factor_v14",
    "macro_global_v14",
)
BLOCK_ADAPTER_KEYS: dict[str, tuple[str, str]] = {
    "quant40": ("obsessive_quant_features", "obsessive_quant_mask"),
    "quant34_v2": ("obsessive_quant_features", "obsessive_quant_mask"),
    "intraday_10tf": ("multires_10tf_features", "multires_10tf_observed_mask"),
    "intraday_10tf_v2": ("multires_10tf_features", "multires_10tf_observed_mask"),
    "intraday_traj": ("traj_features", "traj_mask"),
    "intraday_traj_v2": ("traj_features", "traj_mask"),
    "quantmind": ("quantmind_features", "quantmind_mask"),
    "quantmind_v2": ("quantmind_features", "quantmind_mask"),
}
VERIFIED_MARKER = "VERIFIED.json"
SCALER_FILE = "scaler_train.json"


def grid_dir(data_root: Path | str, market: str) -> Path:
    return Path(data_root) / "grid" / str(market).strip().upper()


def load_grid(data_root: Path | str, market: str) -> tuple[np.ndarray, list[str]]:
    """Canonical panel grid of a market: session epoch days and ticker order."""
    gdir = grid_dir(data_root, market)
    epochs = np.asarray(np.load(gdir / "session_epochs.npy"), dtype=np.int64)
    tickers = [str(t) for t in json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))]
    if epochs.ndim != 1 or epochs.size == 0 or not bool(np.all(np.diff(epochs) > 0)):
        raise ValueError(f"grid epochs of {market} must be a strictly increasing 1-D array")
    if int(epochs[-1]) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"seal violation in grid of {market}")
    return epochs, tickers


def epochs_sha256(epochs: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(epochs).astype("<i8").tobytes()).hexdigest()


def grid_tickers_sha256(data_root: Path | str, market: str) -> str:
    """SHA-256 of the canonical tickers.json bytes (the asset order every block must share)."""
    return hashlib.sha256((grid_dir(data_root, market) / "tickers.json").read_bytes()).hexdigest()


class FeatureBlock:
    """One block directory: dense `[T, (N,) *shape]` (v13) or sparse CSR `v14_csr_block_1`.

    Session-level blocks are `[T, K]`; per-asset blocks are either dense `[T, N, ...]` or CSR
    (`indptr.npy`, `asset_ids.npy`, `features.npy`, `mask.npy` with optional bit-packed mask and
    optional `tickers_subset.json` indirection). Rows are joined by epoch day through the block's
    own calendar, always checked against the manifest digest. Files are opened lazily as read-only
    memory maps (safe to pickle to worker processes).
    """

    def __init__(
        self,
        root: Path | str,
        *,
        grid_epochs: np.ndarray,
        n_assets: int,
        grid_tickers_sha: str | None = None,
        grid_tickers: Sequence[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.name = self.root.name
        man_p = self.root / "manifest.json"
        if not man_p.is_file():
            raise FileNotFoundError(f"block manifest not found: {man_p}")
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        if (self.root / "session_epochs.npy").is_file():
            blk_epochs = np.asarray(np.load(self.root / "session_epochs.npy"), dtype=np.int64)
        elif isinstance(self.manifest.get("session_epochs"), list):
            blk_epochs = np.asarray(self.manifest["session_epochs"], dtype=np.int64)
        else:
            blk_epochs = np.asarray(grid_epochs, dtype=np.int64)
        if str(self.manifest.get("session_epochs_sha256", "")) != epochs_sha256(blk_epochs):
            raise ValueError(f"block {self.name}: session calendar does not match its manifest")
        if blk_epochs.ndim != 1 or (
            blk_epochs.size > 1 and not bool(np.all(np.diff(blk_epochs) > 0))
        ):
            raise ValueError(f"block {self.name}: session calendar must be strictly increasing")
        if blk_epochs.size and int(blk_epochs[-1]) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation in block {self.name}")
        self.on_panel_grid = bool(np.array_equal(blk_epochs, np.asarray(grid_epochs)))
        self._day_to_row = {int(d): i for i, d in enumerate(blk_epochs.tolist())}
        self.is_csr = (
            str(self.manifest.get("storage_format", "")).lower() == "csr"
            or str(self.manifest.get("schema_version", "")) == CSR_BLOCK_SCHEMA_VERSION
        )
        self.bitpack_mask = bool(self.manifest.get("bitpack_mask", False))
        self._features: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._indptr: np.ndarray | None = None
        self._csr_aids: np.ndarray | None = None
        self._panel_to_block_id: np.ndarray | None = None
        t_len = int(blk_epochs.size)
        self.n_assets = int(n_assets)

        if self.is_csr:
            feat, mask, indptr, csr_aids = self._open_csr()
            if feat.dtype != np.float32 or mask.dtype != np.uint8:
                raise ValueError(f"block {self.name}: features must be float32 and mask uint8")
            if indptr.dtype != np.int64 or indptr.shape != (t_len + 1,):
                raise ValueError(
                    f"block {self.name}: indptr shape {indptr.shape} != ({t_len + 1},)"
                )
            nnz = int(indptr[-1])
            if (
                int(indptr[0]) != 0
                or int(feat.shape[0]) != nnz
                or int(mask.shape[0]) != nnz
                or int(csr_aids.shape[0]) != nnz
            ):
                raise ValueError(f"block {self.name}: CSR nnz mismatch across arrays")
            self.per_asset = True
            self.feat_shape = tuple(int(d) for d in self.manifest["feat_shape"])
            self.mask_shape = tuple(int(d) for d in self.manifest["mask_shape"])
            if tuple(int(d) for d in feat.shape[1:]) != self.feat_shape:
                raise ValueError(
                    f"block {self.name}: features shape {feat.shape[1:]} != {self.feat_shape}"
                )
            self.feat_width = int(np.prod(self.feat_shape)) if self.feat_shape else 1
            self.mask_width = int(np.prod(self.mask_shape)) if self.mask_shape else 1
            if self.bitpack_mask:
                want_bytes = (self.mask_width + 7) // 8
                if mask.shape != (nnz, want_bytes):
                    raise ValueError(
                        f"block {self.name}: packed mask shape {mask.shape} != {(nnz, want_bytes)}"
                    )
            elif tuple(int(d) for d in mask.shape[1:]) != self.mask_shape:
                raise ValueError(
                    f"block {self.name}: mask trailing shape {mask.shape[1:]} != {self.mask_shape}"
                )
            self.block_n_assets = int(self.manifest.get("n_assets", n_assets))
        else:
            feat, mask = self._open()
            if feat.dtype != np.float32 or mask.dtype != np.uint8:
                raise ValueError(f"block {self.name}: features must be float32 and mask uint8")
            if int(feat.shape[0]) != t_len or int(mask.shape[0]) != t_len:
                raise ValueError(f"block {self.name}: {feat.shape[0]} rows, calendar has {t_len}")
            self.per_asset = feat.ndim >= 3 and int(feat.shape[1]) == int(n_assets)
            lead = 2 if self.per_asset else 1
            if self.per_asset and int(mask.shape[1]) != int(n_assets):
                raise ValueError(f"block {self.name}: mask is not on the asset grid")
            self.feat_shape = tuple(int(d) for d in feat.shape[lead:])
            self.mask_shape = tuple(int(d) for d in mask.shape[lead:])
            self.feat_width = int(np.prod(self.feat_shape)) if self.feat_shape else 1
            self.mask_width = int(np.prod(self.mask_shape)) if self.mask_shape else 1
            self.block_n_assets = int(n_assets)

        if self.per_asset:
            sub_fname = self.manifest.get("tickers_subset_file")
            if sub_fname:
                sub_path = self.root / str(sub_fname)
                if not sub_path.is_file():
                    raise FileNotFoundError(f"block {self.name}: missing {sub_fname}")
                sub_tickers = [str(t) for t in json.loads(sub_path.read_text(encoding="utf-8"))]
                sub_sha = self.manifest.get("tickers_subset_sha256")
                if sub_sha is not None:
                    got_sha = hashlib.sha256(json.dumps(sub_tickers).encode("utf-8")).hexdigest()
                    if got_sha != str(sub_sha):
                        raise ValueError(f"block {self.name}: tickers_subset digest mismatch")
                if len(sub_tickers) != self.block_n_assets:
                    raise ValueError(
                        f"block {self.name}: subset len {len(sub_tickers)} != {self.block_n_assets}"
                    )
                if grid_tickers is None:
                    raise ValueError(
                        f"block {self.name}: grid_tickers required to map tickers_subset"
                    )
                sub_to_id = {tk: i for i, tk in enumerate(sub_tickers)}
                lut = np.full(int(n_assets), -1, dtype=np.int32)
                for pid, tk in enumerate(grid_tickers):
                    bid = sub_to_id.get(str(tk))
                    if bid is not None:
                        lut[pid] = bid
                self._panel_to_block_id = lut
            else:
                blk_tk = self.manifest.get("tickers_sha256")
                if blk_tk is not None and grid_tickers_sha is not None:
                    if str(blk_tk) != str(grid_tickers_sha):
                        raise ValueError(f"block {self.name}: asset order differs from the panel")
                elif not self.on_panel_grid:
                    raise ValueError(
                        f"block {self.name}: per-asset block with unverifiable asset order"
                    )
        files = self.manifest.get("files") or {}
        self.sha256 = {k: str(v.get("sha256", "")) for k, v in files.items()}
        self.feature_names = [str(n) for n in self.manifest.get("feature_names") or []]
        self.scaler_sha256 = ""
        self._center: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    def load_scaler(self) -> None:
        """Attach the train-only robust scaler of this block (fail closed if absent or stale)."""
        sc_p = self.root / SCALER_FILE
        if not sc_p.is_file():
            raise FileNotFoundError(f"block {self.name}: missing {SCALER_FILE}")
        raw = sc_p.read_bytes()
        sc = json.loads(raw.decode("utf-8"))
        if str(sc.get("features_sha256", "")) != self.sha256.get("features.npy", ""):
            raise ValueError(f"block {self.name}: scaler was fitted on other feature values")
        center = np.asarray(sc["center"], dtype=np.float32)
        scale = np.asarray(sc["scale"], dtype=np.float32)
        if center.shape != (self.feat_width,) or scale.shape != (self.feat_width,):
            raise ValueError(f"block {self.name}: scaler width does not match the block")
        if not bool(np.isfinite(center).all() and np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError(f"block {self.name}: scaler must be finite with positive scales")
        self._center, self._scale = center, scale
        self.scaler_sha256 = hashlib.sha256(raw).hexdigest()

    def expand_mask(self, m_out: np.ndarray) -> np.ndarray:
        """Per-feature observed mask [n, feat_width] from the stored mask layout."""
        n = int(m_out.shape[0])
        if self.mask_width == self.feat_width:
            return m_out
        if self.mask_width == 1:
            return np.broadcast_to(m_out, (n, self.feat_width))
        if self.feat_shape[:-1] == self.mask_shape and len(self.feat_shape) >= 2:
            rep = int(self.feat_shape[-1])
            return np.repeat(m_out.reshape((n, *self.mask_shape)), rep, axis=-1).reshape(
                n, self.feat_width
            )
        raise ValueError(f"block {self.name}: cannot align mask {self.mask_shape} to features")

    def _open(self) -> tuple[np.ndarray, np.ndarray]:
        if self._features is None or self._mask is None:
            self._features = np.load(self.root / "features.npy", mmap_mode="r")
            self._mask = np.load(self.root / "mask.npy", mmap_mode="r")
        return self._features, self._mask

    def _open_csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feat, mask = self._open()
        if self._indptr is None or self._csr_aids is None:
            self._indptr = np.load(self.root / "indptr.npy", mmap_mode="r")
            self._csr_aids = np.load(self.root / "asset_ids.npy", mmap_mode="r")
        return feat, mask, self._indptr, self._csr_aids

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_features"] = None
        state["_mask"] = None
        state["_indptr"] = None
        state["_csr_aids"] = None
        return state

    def raw_session_rows(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Return stored `(features [M, F], mask [M, K])` (float32) for session row `row`."""
        r = int(row)
        if self.is_csr:
            feat, mask, indptr, _aids = self._open_csr()
            lo, hi = int(indptr[r]), int(indptr[r + 1])
            if hi <= lo:
                return (
                    np.zeros((0, self.feat_width), dtype=np.float32),
                    np.zeros((0, self.mask_width), dtype=np.float32),
                )
            f_row = np.asarray(feat[lo:hi], dtype=np.float32).reshape(hi - lo, self.feat_width)
            m_raw = np.asarray(mask[lo:hi], dtype=np.uint8)
            m_unp = (
                unpack_mask_bits(m_raw, self.mask_width)
                if self.bitpack_mask
                else m_raw.reshape(hi - lo, self.mask_width)
            )
            return f_row, m_unp.astype(np.float32)
        feat, mask = self._open()
        f_row = np.asarray(feat[r], dtype=np.float32).reshape(-1, self.feat_width)
        m_row = np.asarray(mask[r], dtype=np.float32).reshape(f_row.shape[0], self.mask_width)
        return f_row, m_row

    def rows(self, day: int, asset_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Features [n, feat_width] and mask [n, mask_width] (float32) for the session of `day`.

        A day outside the block calendar and asset ids outside the panel give exact zeros with
        mask 0.
        """
        n = int(asset_ids.shape[0])
        f_out = np.zeros((n, self.feat_width), dtype=np.float32)
        m_out = np.zeros((n, self.mask_width), dtype=np.float32)
        row = self._day_to_row.get(int(day), -1)
        if row < 0 or n == 0:
            return f_out, m_out
        if self.is_csr:
            feat, mask, indptr, csr_aids = self._open_csr()
            lo, hi = int(indptr[row]), int(indptr[row + 1])
            if hi <= lo:
                return f_out, m_out
            in_panel = (asset_ids >= 0) & (asset_ids < self.n_assets)
            if not bool(in_panel.any()):
                return f_out, m_out
            if self._panel_to_block_id is not None:
                mapped = np.full(n, -1, dtype=np.int64)
                mapped[in_panel] = self._panel_to_block_id[asset_ids[in_panel]]
                ok = mapped >= 0
                q_aids = mapped[ok]
            else:
                ok = in_panel & (asset_ids < self.block_n_assets)
                q_aids = asset_ids[ok].astype(np.int64, copy=False)
            if q_aids.size == 0:
                return f_out, m_out
            row_aids = np.asarray(csr_aids[lo:hi], dtype=np.int64)
            pos = np.searchsorted(row_aids, q_aids)
            in_b = pos < row_aids.size
            hit = np.zeros(q_aids.size, dtype=bool)
            hit[in_b] = row_aids[pos[in_b]] == q_aids[in_b]
            if bool(hit.any()):
                ok_idx = np.nonzero(ok)[0]
                dst_idx = ok_idx[hit]
                csr_idx = lo + pos[hit]
                f_out[dst_idx] = np.asarray(feat[csr_idx], dtype=np.float32).reshape(
                    -1, self.feat_width
                )
                m_raw = np.asarray(mask[csr_idx], dtype=np.uint8)
                m_unp = (
                    unpack_mask_bits(m_raw, self.mask_width)
                    if self.bitpack_mask
                    else m_raw.reshape(-1, self.mask_width)
                )
                m_out[dst_idx] = m_unp.astype(np.float32)
            return f_out, m_out
        feat, mask = self._open()
        if not self.per_asset:
            f_out[:] = np.asarray(feat[row], dtype=np.float32).reshape(1, self.feat_width)
            m_out[:] = np.asarray(mask[row], dtype=np.float32).reshape(1, self.mask_width)
            return f_out, m_out
        ok = (asset_ids >= 0) & (asset_ids < self.n_assets)
        if bool(ok.any()):
            cols = asset_ids[ok]
            f_row = np.asarray(feat[row]).reshape(self.n_assets, self.feat_width)
            m_row = np.asarray(mask[row]).reshape(self.n_assets, self.mask_width)
            f_out[ok] = f_row[cols]
            m_out[ok] = m_row[cols].astype(np.float32)
        return f_out, m_out

    def scaled(self, f_out: np.ndarray, m_out: np.ndarray) -> np.ndarray:
        """Robust-standardised features; unobserved cells stay exactly zero."""
        if self._center is None or self._scale is None:
            return f_out
        obs = self.expand_mask(m_out) > 0
        z = (f_out - self._center[None, :]) / self._scale[None, :]
        return np.where(obs, z, np.float32(0.0)).astype(np.float32, copy=False)

    def verify_files(self) -> int:
        n_ok = 0
        for fname, want in self.sha256.items():
            h = hashlib.sha256()
            with (self.root / fname).open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            if h.hexdigest() != want:
                raise RuntimeError(f"block {self.name}: hash mismatch in {fname}")
            n_ok += 1
        return n_ok


class BlockAugmenter:
    """Session transform that joins feature blocks to a session, with explicit masks.

    `mode='physics'` appends, per block and in order, `[features | mask]` to `physics_v4` so every
    model (and every rival) receives exactly the same information. `mode='keys'` emits the
    adapter keys of `BLOCK_ADAPTER_KEYS` instead (session-level blocks always go to physics).
    Sessions outside the grid (historical tape) and assets outside the panel get zeros, mask 0.
    """

    def __init__(
        self,
        market: str,
        data_root: Path | str,
        blocks: Sequence[str],
        *,
        mode: str = "physics",
        scale: str = "train_robust",
    ) -> None:
        if mode not in ("physics", "keys"):
            raise ValueError(f"unknown block mode {mode!r}")
        if scale not in ("train_robust", "none"):
            raise ValueError(f"unknown block scale {scale!r}")
        self.market = str(market).strip().upper()
        self.mode = mode
        self.scale = scale
        epochs, tickers = load_grid(data_root, self.market)
        tk_sha = grid_tickers_sha256(data_root, self.market)
        root = Path(data_root) / "blocks" / self.market
        self.blocks = [
            FeatureBlock(
                root / name,
                grid_epochs=epochs,
                n_assets=len(tickers),
                grid_tickers_sha=tk_sha,
                grid_tickers=tickers,
            )
            for name in blocks
        ]
        self.layout: dict[str, dict[str, Any]] = {}
        offset = 0
        for blk in self.blocks:
            as_keys = mode == "keys" and blk.per_asset and blk.name in BLOCK_ADAPTER_KEYS
            entry: dict[str, Any] = {
                "per_asset": blk.per_asset,
                "on_panel_grid": blk.on_panel_grid,
                "feature_shape": list(blk.feat_shape),
                "mask_shape": list(blk.mask_shape),
                "sha256": dict(blk.sha256),
                "feature_names": list(blk.feature_names),
            }
            if as_keys:
                entry["keys"] = list(BLOCK_ADAPTER_KEYS[blk.name])
                entry["scaler_sha256"] = ""  # adapters receive raw values and compress them
            else:
                if scale == "train_robust":
                    blk.load_scaler()
                entry["scaler_sha256"] = blk.scaler_sha256
                entry["physics_offset"] = offset
                entry["physics_feature_width"] = blk.feat_width
                entry["physics_mask_width"] = blk.mask_width
                offset += blk.feat_width + blk.mask_width
            self.layout[blk.name] = entry
        self.extra_physics_dim = offset

    def fingerprint(self) -> str:
        blob = json.dumps({"mode": self.mode, "layout": self.layout}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def __call__(self, sess: dict[str, Any]) -> dict[str, Any]:
        raw_d = sess["day_int"]
        day = int(raw_d.item()) if isinstance(raw_d, torch.Tensor) else int(raw_d)
        aids = sess["asset_ids"].detach().cpu().numpy().astype(np.int64)
        parts: list[np.ndarray] = []
        for blk in self.blocks:
            f_blk, m_blk = blk.rows(day, aids)
            entry = self.layout[blk.name]
            if "keys" in entry:
                k_feat, k_mask = entry["keys"]
                n = int(aids.shape[0])
                sess[k_feat] = torch.from_numpy(f_blk.reshape((n, *blk.feat_shape)))
                sess[k_mask] = torch.from_numpy(m_blk.reshape((n, *blk.mask_shape)))
            else:
                parts.append(blk.scaled(f_blk, m_blk))
                parts.append(m_blk)
        if parts:
            phys = sess["physics_v4"]
            extra = torch.from_numpy(np.concatenate(parts, axis=1)).to(dtype=phys.dtype)
            sess["physics_v4"] = torch.cat((phys, extra), dim=-1)
        return sess


def available_blocks(
    data_root: Path | str, market: str, *, verified_only: bool = True
) -> list[str]:
    """Block names present for a market, in canonical order (verified ones by default)."""
    root = Path(data_root) / "blocks" / str(market).strip().upper()
    out: list[str] = []
    for name in BLOCK_ORDER:
        bdir = root / name
        if not (bdir / "manifest.json").is_file():
            continue
        if verified_only and not (bdir / VERIFIED_MARKER).is_file():
            continue
        out.append(name)
    return out


def build_block_transforms(
    market: str,
    data_root: Path | str,
    blocks: Sequence[str] | None = None,
    *,
    mode: str = "physics",
    scale: str = "train_robust",
) -> list[BlockAugmenter]:
    """Transforms that join feature blocks; `blocks=None` means every verified block.

    In physics mode each channel is standardised with a median / robust scale fitted only on
    sessions before the validation split (`scaler_train.json` of the block); masks are untouched.
    """
    names = list(blocks) if blocks is not None else available_blocks(data_root, market)
    unknown = [n for n in names if n not in BLOCK_ORDER]
    if unknown:
        raise ValueError(f"unknown blocks {unknown}; valid: {BLOCK_ORDER}")
    names = [n for n in BLOCK_ORDER if n in names]
    if not names:
        return []
    return [BlockAugmenter(market, data_root, names, mode=mode, scale=scale)]


def load_v13_splits(
    market: str,
    dataset_arm: str,
    data_root: Path | str,
    *,
    transforms: Sequence[SessionTransform] = (),
    purge_sessions: int = LABEL_HORIZON_SESSIONS,
) -> dict[str, Any]:
    """Return `train/val/cal/eval` as lazy sequences plus the split-level metadata.

    The label of session `t` is realised at the close of `t + 1`, so the last
    `purge_sessions` sessions before each boundary (train|val, val|cal, cal|eval) are left out of
    the earlier split: no label used for fitting, early stopping or calibration is realised
    inside the next split. The evaluation sessions are never changed by the purge.
    `purge_sessions=0` reproduces the reference cuts exactly.
    """
    purge = int(purge_sessions)
    if purge < 0:
        raise ValueError("purge_sessions must be >= 0")
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    if dataset_arm not in DATASET_ARMS:
        raise ValueError(f"unknown dataset arm {dataset_arm!r}; valid: {DATASET_ARMS}")
    root = Path(data_root) / "store" / mkt
    modern = SessionStore(root / "modern")
    meta = modern.meta
    if str(meta.get("market", "")).upper() != mkt:
        raise ValueError(f"FM-8 mismatch in store {root}: {meta.get('market')!r} != {mkt!r}")
    n = len(modern)
    i_va, i_ca, i_ev = split_bounds(n)
    tr = SessionSequence.from_store(modern, 0, max(0, i_va - purge), transforms=transforms)
    splits: dict[str, Any] = dict(meta.get("splits_meta") or {})
    splits["purge_sessions"] = purge
    splits["market"] = mkt
    splits["dataset_arm"] = dataset_arm
    splits["continuous_century_prepended"] = 0
    extra_phys = 0
    block_layout: dict[str, Any] = {}
    sha_parts = [str(splits.get("dataset_sha256", "")), dataset_arm, f"purge={purge}"]
    for fn in transforms:
        if isinstance(fn, BlockAugmenter):
            if fn.market != mkt:
                raise ValueError(f"block transform of {fn.market} used for market {mkt}")
            for name, entry in fn.layout.items():
                if name in block_layout:
                    raise ValueError(f"block {name} joined twice")
                shifted = dict(entry)
                if "physics_offset" in shifted:
                    shifted["physics_offset"] = (
                        int(splits["dims"]["physics_dim"])
                        + extra_phys
                        + int(entry["physics_offset"])
                    )
                block_layout[name] = shifted
            extra_phys += int(fn.extra_physics_dim)
            sha_parts.append(fn.fingerprint())
    if block_layout:
        splits["dims"] = dict(splits["dims"])
        splits["dims"]["physics_dim"] = int(splits["dims"]["physics_dim"]) + extra_phys
        splits["block_layout"] = block_layout
        splits["enrichment_mode"] = (
            f"{splits.get('enrichment_mode', '')}+BLOCKS[" + ",".join(block_layout) + "]"
        )
    if dataset_arm == "v13_continuo_1926":
        century = SessionStore(root / "century")
        if int(century.day_ints.max()) >= int(modern.day_ints.min()):
            raise RuntimeError("historical tape overlaps the modern sessions")
        tr = SessionSequence.from_store(century, transforms=transforms) + tr
        splits["continuous_century_prepended"] = len(century)
        splits["continuous_century_min_day"] = int(century.day_ints.min())
        splits["continuous_century_max_day"] = int(century.day_ints.max())
        splits["century_store_sha"] = century.content_sha256
    splits["train"] = tr
    splits["val"] = SessionSequence.from_store(
        modern, i_va, max(i_va, i_ca - purge), transforms=transforms
    )
    splits["cal"] = SessionSequence.from_store(
        modern, i_ca, max(i_ca, i_ev - purge), transforms=transforms
    )
    splits["eval"] = SessionSequence.from_store(modern, i_ev, n, transforms=transforms)
    for name in ("train", "val", "cal", "eval"):
        days = splits[name].day_ints()
        if days.size and int(days.max()) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation in split {name}")
    sha_parts.append(modern.content_sha256)
    sha_parts.append(str(splits.get("century_store_sha", "")))
    splits["base_dataset_sha256"] = str(splits.get("dataset_sha256", ""))
    splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()
    return splits

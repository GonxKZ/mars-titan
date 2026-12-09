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
    unpack_mask_bits_f32,
    unpack_mask_bits_view,
)
from mars_titan.data.session_store_v13 import (
    SessionSequence,
    SessionStore,
    SessionTransform,
    _SlabPool,
)

PRE_2024_EPOCH_DAY = 19723
WINDOW_2020_TRAIN_START_DAY = 18262  # 2020-01-01
WINDOW_2020_VAL_START_DAY = 18993  # 2022-01-01
WINDOW_2020_CAL_START_DAY = 19174  # 2022-07-01
WINDOW_2020_EVAL_START_DAY = 19358  # 2023-01-01
DATASET_ARMS: tuple[str, ...] = (
    "v13_moderno_2000",
    "v13_continuo_1926",
    "v14_crypto_24x7",
    "v14_window_2020_2023",
)
N_VAL_SESSIONS = 120
N_CAL_SESSIONS = 120
N_EVAL_SESSIONS = 252
LABEL_HORIZON_SESSIONS = 1
DEFAULT_EMBARGO_SESSIONS = 5


def scaler_filename_for_arm(dataset_arm: str | None = None) -> str:
    """Return the train-only scaler filename bound to `dataset_arm` (no cross-arm sharing)."""
    if str(dataset_arm or "").strip() == "v14_window_2020_2023":
        return "scaler_train__v14_window_2020_2023.json"
    return SCALER_FILE


def window_2020_2023_bounds(day_ints: np.ndarray) -> tuple[int, int, int, int, int]:
    """Chronological slice indices `(i_tr, i_va, i_ca, i_ev, i_end)` for `v14_window_2020_2023`.

    Enforces strict calendar boundaries (`2020-01-01..2021-12-31` train, `2022-01-01..2022-06-30`
    val, `2022-07-01..2022-12-31` cal, `2023-01-01..2023-12-31` eval OOS) with fail-closed
    strictly increasing day order (no `np.diff` wraparound, no duplicate days) and strict
    `< 2024-01-01` (`< 19723`) holdout sealing checked in original integer representation.
    """
    days = np.asarray(day_ints)
    if (
        days.ndim != 1
        or days.size == 0
        or days.dtype == np.bool_
        or not np.issubdtype(days.dtype, np.integer)
    ):
        raise ValueError("window_2020_2023_bounds requires a non-empty 1D integer day_ints array")
    max_day = int(np.max(days))
    if max_day >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"SEAL VIOLATION: store max day {max_day} >= {PRE_2024_EPOCH_DAY}")
    min_day = int(np.min(days))
    if min_day < -(1 << 63):
        raise ValueError(f"day_ints min value {min_day} out of int64 range")
    days_i64 = days.astype(np.int64, copy=False)
    if days_i64.size > 1 and not bool(np.all(days_i64[1:] > days_i64[:-1])):
        raise ValueError(
            "day_ints must be strictly increasing (no duplicates or inversions) for window slicing"
        )
    i_tr = int(np.searchsorted(days_i64, WINDOW_2020_TRAIN_START_DAY, side="left"))
    i_va = int(np.searchsorted(days_i64, WINDOW_2020_VAL_START_DAY, side="left"))
    i_ca = int(np.searchsorted(days_i64, WINDOW_2020_CAL_START_DAY, side="left"))
    i_ev = int(np.searchsorted(days_i64, WINDOW_2020_EVAL_START_DAY, side="left"))
    i_end = int(np.searchsorted(days_i64, PRE_2024_EPOCH_DAY, side="left"))
    return i_tr, i_va, i_ca, i_ev, i_end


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


def remap_store_asset_ids_to_grid_slots(
    asset_ids: np.ndarray,
    *,
    n_equity_tickers: int,
    n_crypto_tickers: int,
    crypto_id_offset: int,
) -> np.ndarray:
    """Remap shifted store `asset_ids` onto dense `[0 .. n_eq + n_crypto - 1]` grid slots (P0-2).

    - Dense stores (`crypto_id_offset == n_equity_tickers`): identity map.
    - Shifted legacy stores (`crypto_id_offset > n_equity_tickers`, e.g. `26845 -> 15400`):
      * `[0, n_eq)` -> unchanged equity grid slot
      * `[crypto_id_offset, crypto_id_offset + n_crypto)` -> `[n_eq, n_eq + n_crypto)`
      * `[n_eq, crypto_id_offset)` and out-of-range IDs (e.g. historical-only century IDs) -> `-1`
        so they never collide with crypto grid slots and receive exact zero features/mask.
    """
    n_eq = int(n_equity_tickers)
    n_cry = int(n_crypto_tickers)
    off = int(crypto_id_offset)
    if n_eq < 0 or n_cry < 0 or off < n_eq:
        raise ValueError(
            f"invalid asset_id remap parameters: n_eq={n_eq}, n_cry={n_cry}, offset={off}"
        )
    aids = np.asarray(asset_ids, dtype=np.int64)
    if off == n_eq:
        return aids
    out = np.full(aids.shape, -1, dtype=np.int64)
    is_eq = (aids >= 0) & (aids < n_eq)
    out[is_eq] = aids[is_eq]
    if n_cry > 0:
        is_cry = (aids >= off) & (aids < off + n_cry)
        out[is_cry] = n_eq + (aids[is_cry] - off)
    return out


def _reconstruct_chunk_col_1d(
    cdir: Path,
    cmeta: Mapping[str, Any],
    chunk_sessions: np.ndarray,
    key: str,
    dtype: Any,
) -> np.ndarray | None:
    """Reconstruct a 1D per-row chunk column including `dedup_broadcast` & zero-support layouts."""
    keys = cmeta.get("keys") or {}
    if key not in keys:
        return None
    km = keys[key] or {}
    n_rows = int(cmeta.get("n_rows", 0))
    if n_rows == 0:
        return np.zeros(0, dtype=dtype)
    sup = km.get("support")
    if isinstance(sup, list) and len(sup) == 0:
        return np.zeros(n_rows, dtype=dtype)
    bcast_cols = km.get("broadcast_cols") or []
    if len(bcast_cols) > 0:
        bc_p = cdir / f"{key}__bcast.npy"
        if not bc_p.is_file():
            return None
        bc_raw = np.load(bc_p, mmap_mode="r")
        # P0-2 fail-closed: require exact (n_sessions,) or (n_sessions, 1) shape (reject (1, 2))
        if bc_raw.ndim not in (1, 2) or (bc_raw.ndim == 2 and int(bc_raw.shape[1]) != 1):
            return None
        if int(bc_raw.shape[0]) != int(chunk_sessions.shape[0]):
            return None
        bc = np.asarray(bc_raw).reshape(-1)
        out = np.zeros(n_rows, dtype=dtype)
        for si in range(int(chunk_sessions.shape[0])):
            lo_s = int(chunk_sessions[si, 1])
            hi_s = int(chunk_sessions[si, 2])
            out[lo_s:hi_s] = bc[si]
        return out
    arr_p = cdir / f"{key}.npy"
    if not arr_p.is_file():
        return None
    raw = np.load(arr_p, mmap_mode="r")
    if raw.ndim == 2 and raw.shape[1] == 0:
        return np.zeros(n_rows, dtype=dtype)
    return np.asarray(raw, dtype=dtype).reshape(n_rows)


def _detect_shifted_asset_id_remap(
    data_root: Path | str,
    market: str,
    n_grid_assets: int,
) -> tuple[tuple[int, int, int] | None, bool, int | None, bool]:
    """Inspect `store/{market}/modern/manifest.json` for shifted crypto IDs (P0-2).

    Returns `(remap, dense_certified, n_equity_known, has_uncertified_crypto)` where:
      - `remap`: `(n_eq, n_cry, offset)` if `offset > n_eq` and `n_eq + n_cry == n_grid_assets`.
      - `dense_certified`: True iff manifest explicitly certifies dense slots aligned to the grid.
      - `n_equity_known`: `n_equity_tickers` if declared in `splits_meta`, else None.
      - `has_uncertified_crypto`: True iff sibling store declares crypto rows/merge WITHOUT
        certified dense alignment or valid shifted remap metadata (fails closed in FeatureBlock!).
    """
    mkt = str(market).strip().upper()
    if mkt == "CRYPTO":
        return None, True, 0, False
    modern_man_p = Path(data_root) / "store" / mkt / "modern" / "manifest.json"
    if not modern_man_p.is_file():
        return None, False, None, False
    try:
        mm = json.loads(modern_man_p.read_text(encoding="utf-8"))
        if not isinstance(mm, dict):
            return None, False, None, True
        raw_meta = mm.get("meta")
        meta = {} if raw_meta is None else raw_meta
        if not isinstance(meta, dict):
            return None, False, None, True
        raw_sm = meta.get("splits_meta")
        sm = {} if raw_sm is None else raw_sm
        if not isinstance(sm, dict):
            return None, False, None, True
    except (OSError, ValueError, TypeError):
        # P0-2 fail-closed: an existing but unreadable modern manifest MUST NOT clear ambiguity!
        return None, False, None, True

    # 11A P0-1: Guard all integer count metadata against non-int strings / bools (fail closed!).
    if "n_equity_tickers" in sm:
        raw_eq_k = sm["n_equity_tickers"]
        if isinstance(raw_eq_k, bool) or not isinstance(raw_eq_k, int):
            return None, False, None, True
        n_eq_known: int | None = int(raw_eq_k)
    else:
        n_eq_known = None

    if "n_crypto_tickers" in sm:
        raw_cry_k = sm["n_crypto_tickers"]
        if isinstance(raw_cry_k, bool) or not isinstance(raw_cry_k, int):
            return None, False, None, True
        n_cry_meta = int(raw_cry_k)
    else:
        n_cry_meta = 0

    if "crypto_id_offset" in sm:
        raw_off_k = sm["crypto_id_offset"]
        if isinstance(raw_off_k, bool) or not isinstance(raw_off_k, int):
            return None, False, None, True

    raw_rows_k = meta.get("crypto_unified_rows")
    if raw_rows_k is not None:
        if isinstance(raw_rows_k, bool) or not isinstance(raw_rows_k, int):
            return None, False, None, True
        cry_rows_meta = int(raw_rows_k)
    else:
        cry_rows_meta = 0

    has_crypto_in_store = (
        bool(meta.get("crypto_unified_merged", False))
        or cry_rows_meta > 0
        or n_cry_meta > 0
    )
    if not has_crypto_in_store:
        store_dir = modern_man_p.parent
        all_sessions = np.asarray(mm.get("sessions") or [], dtype=np.int64).reshape(-1, 4)
        saw_crypto = False
        saw_non_crypto = False
        out_of_range_cry = False
        n_g_int = max(0, int(n_grid_assets))
        seen_cry_mask = np.zeros(n_g_int, dtype=np.bool_)
        for cid, cmeta in enumerate(mm.get("chunks") or ()):
            n_rows_c = int(cmeta.get("n_rows", 0))
            if n_rows_c == 0:
                continue
            keys = cmeta.get("keys") or {}
            if "is_crypto" not in keys:
                saw_non_crypto = True
                continue
            cdir = store_dir / str(cmeta.get("dir", ""))
            ch_sess = (
                all_sessions[all_sessions[:, 0] == cid]
                if all_sessions.size > 0
                else np.zeros((0, 4), dtype=np.int64)
            )
            ic_arr = _reconstruct_chunk_col_1d(cdir, cmeta, ch_sess, "is_crypto", np.bool_)
            if ic_arr is None:
                has_crypto_in_store = True
                break
            if ic_arr.size == 0:
                continue
            if bool((~ic_arr).any()):
                saw_non_crypto = True
            if bool(ic_arr.any()):
                saw_crypto = True
                if saw_non_crypto or n_g_int < 2 or n_eq_known is not None:
                    has_crypto_in_store = True
                    break
                a_arr = _reconstruct_chunk_col_1d(cdir, cmeta, ch_sess, "asset_ids", np.int64)
                if a_arr is None or a_arr.size != ic_arr.size:
                    has_crypto_in_store = True
                    break
                c_aids = a_arr[ic_arr]
                if bool((c_aids < 0).any() or (c_aids >= n_g_int).any()):
                    out_of_range_cry = True
                    has_crypto_in_store = True
                    break
                seen_cry_mask[c_aids] = True
        if saw_crypto and not has_crypto_in_store:
            # P0-2 fail-closed: only clear ambiguity on a non-CRYPTO market if ZERO non-crypto
            # rows exist anywhere AND every single grid slot {0..n_grid_assets-1} (n>=2) is
            # bijectively covered by observed crypto asset_ids (Pigeonhole proof that n_eq == 0).
            is_full_bijective_pure_crypto = (
                (not saw_non_crypto)
                and (not out_of_range_cry)
                and n_g_int >= 2
                and n_eq_known is None
                and bool(seen_cry_mask.all())
            )
            if is_full_bijective_pure_crypto:
                tk_p = Path(data_root) / "grid" / mkt / "tickers.json"
                # P0-2 fail-closed: on a non-CRYPTO market, NEVER clear uncertified crypto
                # ambiguity when tickers.json is missing, unreadable, wrong length, or contains
                # ANY non-crypto ticker (e.g. ["AAPL", "MSFT"] or ["AAPL", "BTC-USD"])!
                if not tk_p.is_file():
                    is_full_bijective_pure_crypto = False
                else:
                    try:
                        tks_raw = json.loads(tk_p.read_text(encoding="utf-8"))
                        if isinstance(tks_raw, list) and len(tks_raw) == n_g_int and n_g_int > 0:
                            _csuf = ("USDT", "BUSD", "USDC", "FDUSD", "TUSD", "USDP", "-USD")

                            def _is_pure_crypto_sym(sym: object) -> bool:
                                u = str(sym).strip().upper()
                                return u.endswith(_csuf) or (
                                    u.startswith("COIN") and len(u) > 4 and u[4:].isdigit()
                                )

                            if not all(_is_pure_crypto_sym(t) for t in tks_raw):
                                is_full_bijective_pure_crypto = False
                        else:
                            is_full_bijective_pure_crypto = False
                    except (OSError, ValueError, TypeError):
                        is_full_bijective_pure_crypto = False
            if not is_full_bijective_pure_crypto:
                has_crypto_in_store = True
    # 11A P0-1: Reject ANY present dense_grid_slots_aligned value that is not literal True
    # (e.g. False, "false", 0, None) so corrupt flags NEVER certify dense layout!
    dense_explicit_false = (
        "dense_grid_slots_aligned" in sm and sm["dense_grid_slots_aligned"] is not True
    )
    if "n_equity_tickers" in sm and "n_crypto_tickers" in sm and "crypto_id_offset" in sm:
        raw_eq, raw_cry, raw_off = (
            sm["n_equity_tickers"],
            sm["n_crypto_tickers"],
            sm["crypto_id_offset"],
        )
        valid_int_counts = (
            isinstance(raw_eq, int)
            and not isinstance(raw_eq, bool)
            and isinstance(raw_cry, int)
            and not isinstance(raw_cry, bool)
            and isinstance(raw_off, int)
            and not isinstance(raw_off, bool)
        )
        if not valid_int_counts:
            return None, False, None, True
        n_eq_m, n_cry_m, off_m = int(raw_eq), int(raw_cry), int(raw_off)
        if (
            n_eq_m >= 0
            and n_cry_m > 0
            and off_m > n_eq_m
            and (n_eq_m + n_cry_m) == int(n_grid_assets)
        ):
            return (n_eq_m, n_cry_m, off_m), False, n_eq_m, False
        if (
            (not dense_explicit_false)
            and n_eq_m >= 0
            and n_cry_m >= 0
            and off_m == n_eq_m
            and (n_eq_m + n_cry_m) == int(n_grid_assets)
        ):
            return None, True, n_eq_m, False
        return None, False, None, bool(has_crypto_in_store or n_cry_m > 0)
    # 11A P0-1: On non-CRYPTO markets, NEVER certify dense alignment or clear ambiguity from
    # dense_grid_slots_aligned=True without explicit valid (n_equity, n_crypto, offset) counts
    # (strict parity with asset_uid.py:925-973)!
    return None, False, n_eq_known, bool(has_crypto_in_store)


def _infer_block_data_root_and_market(block_root: Path) -> tuple[Path, str] | None:
    """Infer `(data_root, market)` from `<data_root>/blocks/<market>/<block>[/<overlay>]`."""
    cur = block_root.resolve()
    for parent in (cur.parent, cur.parent.parent):
        if parent.parent.name == "blocks" and parent.name.upper() in ("US", "CN", "CRYPTO"):
            return parent.parent.parent, parent.name.upper()
    return None


def zero_ineligible_shiller_cape_session(
    sess: dict[str, Any],
    *,
    cape_physics_cols: Sequence[int] = (),
) -> dict[str, Any]:
    """Zero Shiller CAPE across macro/context/high_snr_context AND physics_v4 (5A-P0-1)."""
    out = dict(sess)
    raw_macro = out.get("macro")
    macro_c0 = (
        raw_macro[..., 0]
        if isinstance(raw_macro, torch.Tensor) and raw_macro.ndim >= 2 and raw_macro.shape[-1] > 0
        else None
    )
    phys = out.get("physics_v4")
    if isinstance(phys, torch.Tensor) and phys.ndim >= 2 and phys.shape[-1] > 7:
        p_dim = int(phys.shape[-1])
        cols_to_zero = {int(c) for c in cape_physics_cols if 0 <= int(c) < p_dim}
        if (
            macro_c0 is not None
            and macro_c0.shape == phys.shape[:-1]
            and bool((macro_c0 != 0.0).any())
        ):
            # 10A-P2-3: Compare in physics_v4's own dtype so float16 rounded CAPE copies match!
            macro_cmp = macro_c0.to(dtype=phys.dtype)
            for col in range(7, p_dim):
                if torch.equal(phys[..., col], macro_cmp):
                    cols_to_zero.add(col)
        if cols_to_zero:
            phys_clean = phys.clone()
            for col in sorted(cols_to_zero):
                phys_clean[..., col] = 0.0
            out["physics_v4"] = phys_clean
    for key in ("macro", "context", "high_snr_context"):
        t = out.get(key)
        if isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[-1] > 0:
            t_clean = t.clone()
            t_clean[..., 0] = 0.0
            out[key] = t_clean
    return out


zero_ineligible_shiller_cape_session._preserves_row_count = True  # type: ignore[attr-defined]
zero_ineligible_shiller_cape_session._preserves_fp32 = True  # type: ignore[attr-defined]


class _StrictPitCenturyShillerZeroer:
    """Picklable day-gated transform zeroing Shiller CAPE on century sessions only (P0-7)."""

    _preserves_row_count = True
    _preserves_fp32 = True

    def __init__(
        self,
        century_max_day: int,
        cape_physics_cols: Sequence[int] = (),
    ) -> None:
        self.century_max_day = int(century_max_day)
        self.cape_physics_cols = tuple(sorted({int(c) for c in cape_physics_cols}))

    def __call__(self, sess: dict[str, Any]) -> dict[str, Any]:
        raw_d = sess.get("day_int")
        if raw_d is None:
            raw_d = sess.get("session_day")
        if raw_d is None:
            # 5A-P0-1 fail-closed: undated session MUST NOT bypass strict-PIT Shiller CAPE zeroing!
            return zero_ineligible_shiller_cape_session(
                sess, cape_physics_cols=self.cape_physics_cols
            )
        if isinstance(raw_d, torch.Tensor):
            flat_d = raw_d.reshape(-1)
            if flat_d.numel() == 0:
                return zero_ineligible_shiller_cape_session(
                    sess, cape_physics_cols=self.cape_physics_cols
                )
            day = int(flat_d[0].item())
            if flat_d.numel() > 1 and not bool((flat_d == flat_d[0]).all()):
                return zero_ineligible_shiller_cape_session(
                    sess, cape_physics_cols=self.cape_physics_cols
                )
        elif isinstance(raw_d, np.ndarray):
            flat_np = raw_d.reshape(-1)
            if flat_np.size == 0:
                return zero_ineligible_shiller_cape_session(
                    sess, cape_physics_cols=self.cape_physics_cols
                )
            day = int(flat_np[0])
            if flat_np.size > 1 and not bool((flat_np == flat_np[0]).all()):
                return zero_ineligible_shiller_cape_session(
                    sess, cape_physics_cols=self.cape_physics_cols
                )
        else:
            day = int(raw_d)
        if day <= self.century_max_day:
            return zero_ineligible_shiller_cape_session(
                sess, cape_physics_cols=self.cape_physics_cols
            )
        return sess

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _StrictPitCenturyShillerZeroer)
            and self.century_max_day == other.century_max_day
            and self.cape_physics_cols == other.cape_physics_cols
        )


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
    strict_pit: bool = False,
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream historical sessions in the modern tensor layout, one at a time.

    Arithmetic and ordering replicate `prepend_continuous_century_to_splits` (reference, eager)
    with `max_pre_sessions=0`; the only difference is that sessions are yielded instead of being
    accumulated in a list. Historical-only tickers receive ids from 10,000 upwards in order of
    first appearance, so ids are stable for the whole stream.
    """
    import datetime

    mkt = str(market).strip().upper()
    cut_date = "2000-01-01"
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

        # P0-7 + 5A-P0-1 strict PIT: zero revised Shiller CAPE slot (`x[:, 7]`) BEFORE deriving
        # `macro[:, 0]`, `context[:, 0]`, AND `physics_v4` regime-fallback columns!
        if (
            strict_pit
            and in_d > 7
            and payload.get("shiller_cape_strict_pit_eligible", False) is not True
        ):
            x_np = x_np.copy()
            x_np[:, 7] = 0.0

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
    "crypto_asset_derivs_v14",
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
        asset_id_remap: tuple[int, int, int] | None = None,
    ) -> None:
        self.root = Path(root)
        self.name = self.root.name
        self._asset_id_remap: tuple[int, int, int] | None = None
        self._has_uncertified_crypto_store: bool = False
        self._n_equity_tickers_known: int | None = None
        if asset_id_remap is not None:
            n_eq_r, n_cry_r, off_r = (
                int(asset_id_remap[0]),
                int(asset_id_remap[1]),
                int(asset_id_remap[2]),
            )
            if n_eq_r < 0 or n_cry_r < 0 or off_r < n_eq_r:
                raise ValueError(f"block {self.name}: invalid asset_id_remap={asset_id_remap!r}")
            self._n_equity_tickers_known = n_eq_r
            if off_r > n_eq_r:
                self._asset_id_remap = (n_eq_r, n_cry_r, off_r)
        else:
            inferred_loc = _infer_block_data_root_and_market(self.root)
            if inferred_loc is not None:
                auto_remap, _, n_eq_m, has_uncert = _detect_shifted_asset_id_remap(
                    inferred_loc[0], inferred_loc[1], int(n_assets)
                )
                self._asset_id_remap = auto_remap
                self._n_equity_tickers_known = n_eq_m
                self._has_uncertified_crypto_store = has_uncert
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
            blk_epochs.size > 1 and bool((blk_epochs[:-1] >= blk_epochs[1:]).any())
        ):
            raise ValueError(f"block {self.name}: session calendar must be strictly increasing")
        if blk_epochs.size and int(np.max(blk_epochs)) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation in block {self.name}")
        self.on_panel_grid = bool(np.array_equal(blk_epochs, np.asarray(grid_epochs)))
        self._epochs = blk_epochs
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
        self._overlays: list[FeatureBlock] = []
        self._overlay_manifest_sha: dict[str, str] = {}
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

        if self.mask_width == self.feat_width:
            self._mask_rep = 0
        elif self.mask_width == 1:
            self._mask_rep = -1
        elif self.feat_shape[:-1] == self.mask_shape and len(self.feat_shape) >= 2:
            self._mask_rep = int(self.feat_shape[-1])
        else:
            self._mask_rep = -2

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

            # Option-1 CSR overlay sub-blocks (e.g. `overlay_dir: "crypto_overlay"`):
            # zero-spike disjoint asset overlays merged into `rows()` & `raw_session_rows()`.
            ov_names: list[str] = []
            ov_single = self.manifest.get("overlay_dir")
            if isinstance(ov_single, str) and ov_single:
                ov_names.append(ov_single)
            ov_list = self.manifest.get("overlay_dirs")
            if isinstance(ov_list, list):
                for item in ov_list:
                    s_item = str(item)
                    if s_item and s_item not in ov_names:
                        ov_names.append(s_item)
            if ov_names:
                if not self.is_csr:
                    raise ValueError(f"block {self.name}: CSR overlays require a CSR parent block")
                root_resolved = self.root.resolve()
                seen_ov_roots: set[Path] = set()
                covered = (
                    (self._panel_to_block_id >= 0).copy()
                    if self._panel_to_block_id is not None
                    else (np.arange(self.n_assets) < self.block_n_assets)
                )
                for ov_rel in ov_names:
                    rel_p = Path(ov_rel)
                    if rel_p.is_absolute() or ".." in rel_p.parts:
                        raise ValueError(f"block {self.name}: unsafe overlay path {ov_rel!r}")
                    ov_root = (self.root / rel_p).resolve()
                    if ov_root == root_resolved or not ov_root.is_relative_to(root_resolved):
                        raise ValueError(
                            f"block {self.name}: overlay must be a strict subdirectory: {ov_rel!r}"
                        )
                    if ov_root in seen_ov_roots:
                        raise ValueError(
                            f"block {self.name}: duplicate overlay directory {ov_rel!r}"
                        )
                    seen_ov_roots.add(ov_root)
                    ov_man_p = ov_root / "manifest.json"
                    if not ov_man_p.is_file():
                        raise FileNotFoundError(
                            f"block {self.name}: missing overlay manifest {ov_man_p}"
                        )
                    ov_man_sha = hashlib.sha256(ov_man_p.read_bytes()).hexdigest()
                    if (
                        ov_rel == ov_single
                        and self.manifest.get("overlay_manifest_sha256") is not None
                        and ov_man_sha != str(self.manifest["overlay_manifest_sha256"])
                    ):
                        raise ValueError(
                            f"block {self.name}: overlay {ov_rel!r} manifest sha256 mismatch"
                        )
                    ov_blk = FeatureBlock(
                        ov_root,
                        grid_epochs=grid_epochs,
                        n_assets=self.n_assets,
                        grid_tickers_sha=grid_tickers_sha,
                        grid_tickers=grid_tickers,
                    )
                    if not ov_blk.is_csr:
                        raise ValueError(
                            f"block {self.name}: overlay {ov_rel!r} must be a CSR block"
                        )
                    if ov_blk._overlays:
                        raise ValueError(
                            f"block {self.name}: nested overlays are not supported in {ov_rel!r}"
                        )
                    if not ov_blk.per_asset:
                        raise ValueError(
                            f"block {self.name}: overlay {ov_rel!r} must be a per-asset block"
                        )
                    if ov_blk.feat_shape != self.feat_shape or ov_blk.mask_shape != self.mask_shape:
                        raise ValueError(
                            f"block {self.name}: overlay {ov_rel!r} shape mismatch "
                            f"{ov_blk.feat_shape}/{ov_blk.mask_shape} != "
                            f"{self.feat_shape}/{self.mask_shape}"
                        )
                    ov_cov = (
                        ov_blk._panel_to_block_id >= 0
                        if ov_blk._panel_to_block_id is not None
                        else (np.arange(self.n_assets) < ov_blk.block_n_assets)
                    )
                    if bool((covered & ov_cov).any()):
                        raise ValueError(
                            f"block {self.name}: overlay {ov_rel!r} overlaps existing assets"
                        )
                    covered |= ov_cov
                    self._overlays.append(ov_blk)
                    self._overlay_manifest_sha[ov_rel] = ov_man_sha

        files = self.manifest.get("files") or {}
        self.sha256 = {k: str(v.get("sha256", "")) for k, v in files.items()}
        self.feature_names = [str(n) for n in self.manifest.get("feature_names") or []]
        self.scaler_sha256 = ""
        self.scaler_file = ""
        self.scaler_arm = ""
        self.scaler_meta: dict[str, Any] = {}
        self._center: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    def load_scaler(self, *, dataset_arm: str | None = None) -> None:
        """Attach the train-only robust scaler bound to `dataset_arm` (fail closed if stale)."""
        sc_file = scaler_filename_for_arm(dataset_arm)
        sc_p = self.root / sc_file
        if not sc_p.is_file():
            raise FileNotFoundError(
                f"block {self.name}: missing {sc_file} (dataset_arm={dataset_arm!r})"
            )
        raw = sc_p.read_bytes()
        sc = json.loads(raw.decode("utf-8"))
        if str(sc.get("features_sha256", "")) != self.sha256.get("features.npy", ""):
            raise ValueError(f"block {self.name}: scaler was fitted on other feature values")
        if str(dataset_arm or "").strip() == "v14_window_2020_2023":
            if str(sc.get("dataset_arm", "")) != "v14_window_2020_2023":
                raise ValueError(
                    f"block {self.name}: {sc_file} missing dataset_arm='v14_window_2020_2023'"
                )
            first_d = int(sc.get("first_session_day", -1))
            last_d = int(sc.get("last_session_day", PRE_2024_EPOCH_DAY))
            fit_min = int(sc.get("fit_min_epoch_day", -1))
            fit_before = int(sc.get("fit_before_epoch_day", PRE_2024_EPOCH_DAY))
            if fit_min != WINDOW_2020_TRAIN_START_DAY or first_d < WINDOW_2020_TRAIN_START_DAY:
                raise ValueError(
                    f"block {self.name}: {sc_file} leaks pre-2020 data "
                    f"(fit_min={fit_min}, first_day={first_d} < {WINDOW_2020_TRAIN_START_DAY})"
                )
            if last_d >= WINDOW_2020_VAL_START_DAY or fit_before > WINDOW_2020_VAL_START_DAY:
                raise ValueError(
                    f"block {self.name}: {sc_file} leaks 2022+ validation data "
                    f"(last_day={last_d}, fit_before={fit_before} >= {WINDOW_2020_VAL_START_DAY})"
                )
            if not str(sc.get("retained_train_days_sha256", "")).strip():
                raise ValueError(
                    f"block {self.name}: {sc_file} missing required retained_train_days_sha256"
                )
        center = np.asarray(sc["center"], dtype=np.float32)
        scale = np.asarray(sc["scale"], dtype=np.float32)
        if center.shape != (self.feat_width,) or scale.shape != (self.feat_width,):
            raise ValueError(f"block {self.name}: scaler width does not match the block")
        if not bool(np.isfinite(center).all() and np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError(f"block {self.name}: scaler must be finite with positive scales")
        self._center, self._scale = center, scale
        self.scaler_sha256 = hashlib.sha256(raw).hexdigest()
        self.scaler_file = sc_file
        self.scaler_arm = str(sc.get("dataset_arm", ""))
        self.scaler_meta = dict(sc)

    def expand_mask(self, m_out: np.ndarray) -> np.ndarray:
        """Per-feature observed mask [n, feat_width] from the stored mask layout."""
        n = int(m_out.shape[0])
        if self._mask_rep == 0:
            return m_out
        if self._mask_rep == -1:
            return np.broadcast_to(m_out, (n, self.feat_width))
        if self._mask_rep > 0:
            return np.repeat(m_out.reshape((n, *self.mask_shape)), self._mask_rep, axis=-1).reshape(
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

    def _scale_hit_inplace(
        self,
        f_buf: np.ndarray,
        m_u8: np.ndarray,
        center: np.ndarray | None,
        scale: np.ndarray | None,
    ) -> None:
        """In-place bit-exact IEEE FP32 robust scaling on `M <= N` hit rows (zero `np.repeat`)."""
        if center is None or scale is None or f_buf.shape[0] == 0:
            return
        np.subtract(f_buf, center, out=f_buf)
        np.divide(f_buf, scale, out=f_buf)
        z0 = np.float32(0.0)
        if self._mask_rep == 0:
            np.copyto(f_buf, z0, where=(m_u8 == 0))
        elif self._mask_rep == -1:
            z_rows = m_u8[:, 0] == 0
            if bool(z_rows.any()):
                f_buf[z_rows] = z0
        elif self._mask_rep > 0:
            m_hits = int(f_buf.shape[0])
            np.copyto(
                f_buf.reshape((m_hits, *self.mask_shape, self._mask_rep)),
                z0,
                where=(m_u8.reshape((m_hits, *self.mask_shape, 1)) == 0),
            )
        else:
            obs = self.expand_mask(m_u8) > 0
            np.copyto(f_buf, z0, where=~obs)

    def _scaled_session_row_1d(
        self,
        day: int,
        *,
        center: np.ndarray | None,
        scale: np.ndarray | None,
    ) -> np.ndarray | None:
        """Return contiguous `[feat_width + mask_width]` float32 1-D row for session blocks."""
        row = self._day_to_row.get(int(day), -1)
        if row < 0:
            return None
        feat, mask = self._open()
        fw, mw = self.feat_width, self.mask_width
        buf = np.empty(fw + mw, dtype=np.float32)
        f1 = buf[:fw]
        m1 = buf[fw:]
        np.copyto(f1, np.asarray(feat[row], dtype=np.float32).reshape(fw))
        m_u8 = np.asarray(mask[row], dtype=np.uint8).reshape(mw)
        np.copyto(m1, m_u8, casting="unsafe")
        if center is not None and scale is not None:
            self._scale_hit_inplace(f1.reshape(1, fw), m_u8.reshape(1, mw), center, scale)
        return buf

    def _fill_csr_layer_into(
        self,
        day: int,
        aids_i64: np.ndarray,
        aids_i32: np.ndarray | None,
        in_panel: np.ndarray,
        all_in_panel: bool,
        out_f: np.ndarray,
        out_m: np.ndarray,
        *,
        center: np.ndarray | None,
        scale: np.ndarray | None,
        zero_first: bool,
        out_np_slice: np.ndarray | None = None,
    ) -> bool:
        """Zero-copy CSR scatter + in-place hit-only scaling into `(out_f, out_m)`."""
        n = int(aids_i64.shape[0])
        row = self._day_to_row.get(int(day), -1)
        if row < 0 or n == 0:
            if zero_first:
                if out_np_slice is not None:
                    out_np_slice.fill(0.0)
                else:
                    out_f.fill(0.0)
                    out_m.fill(0.0)
            return False
        feat, mask, indptr, csr_aids = self._open_csr()
        lo, hi = int(indptr[row]), int(indptr[row + 1])
        m_len = hi - lo
        if m_len <= 0:
            if zero_first:
                if out_np_slice is not None:
                    out_np_slice.fill(0.0)
                else:
                    out_f.fill(0.0)
                    out_m.fill(0.0)
            return False

        # Fast path #1: exact 1:1 session asset alignment (skips zero(), searchsorted & scatter!)
        if (
            zero_first
            and all_in_panel
            and self._panel_to_block_id is None
            and self.block_n_assets == self.n_assets
            and m_len == n
            and aids_i32 is not None
            and csr_aids.dtype == np.int32
            and bool(np.array_equal(csr_aids[lo:hi], aids_i32))
        ):
            if self.bitpack_mask:
                m_u8 = unpack_mask_bits_view(mask[lo:hi], self.mask_width)
            else:
                m_u8 = np.asarray(mask[lo:hi], dtype=np.uint8).reshape(n, self.mask_width)
            if center is not None and scale is not None:
                # Scale contiguously in L2 cache (1 DRAM write to strided `out_f` instead of 3!)
                f_hit = np.array(feat[lo:hi], dtype=np.float32, copy=True).reshape(
                    n, self.feat_width
                )
                self._scale_hit_inplace(f_hit, m_u8, center, scale)
                np.copyto(out_f, f_hit)
            else:
                np.copyto(
                    out_f, np.asarray(feat[lo:hi], dtype=np.float32).reshape(n, self.feat_width)
                )
            np.copyto(out_m, m_u8, casting="unsafe")
            return True

        # General sparse/subset CSR path
        if zero_first:
            if out_np_slice is not None:
                out_np_slice.fill(0.0)
            else:
                out_f.fill(0.0)
                out_m.fill(0.0)
        if not all_in_panel and not bool(in_panel.any()):
            return False

        row_aids = csr_aids[lo:hi]
        aid_dtype = row_aids.dtype
        ok: np.ndarray | None
        if self._panel_to_block_id is not None:
            if all_in_panel:
                mapped = self._panel_to_block_id[aids_i64]
            else:
                mapped = np.full(n, -1, dtype=np.int32)
                mapped[in_panel] = self._panel_to_block_id[aids_i64[in_panel]]
            ok = mapped >= 0
            q_aids = mapped[ok]
        elif all_in_panel and self.block_n_assets >= self.n_assets:
            ok = None
            q_aids = aids_i32 if (aids_i32 is not None and aid_dtype == np.int32) else aids_i64
        else:
            ok = in_panel & (aids_i64 < self.block_n_assets)
            q_aids = aids_i64[ok]
        if q_aids.size == 0:
            return False
        if q_aids.dtype != aid_dtype:
            q_aids = q_aids.astype(aid_dtype, copy=False)

        pos = np.searchsorted(row_aids, q_aids)
        in_b = pos < m_len
        if bool(in_b.all()):
            hit = row_aids[pos] == q_aids
        else:
            hit = np.zeros(q_aids.size, dtype=bool)
            hit[in_b] = row_aids[pos[in_b]] == q_aids[in_b]
        n_hit = int(np.count_nonzero(hit))
        if n_hit == 0:
            return False

        local_pos = pos[hit]
        dst_idx: np.ndarray | None
        if ok is None:
            dst_idx = None if n_hit == n else np.flatnonzero(hit)
        else:
            dst_idx = np.flatnonzero(ok)[hit]

        # Contiguous sequential slice from mmap when dense (>=50% of session CSR rows hit)
        if (
            n_hit == m_len
            and int(local_pos[0]) == 0
            and int(local_pos[-1]) == m_len - 1
            and (m_len <= 1 or bool(np.all(np.diff(local_pos) == 1)))
        ):
            f_hit = np.array(feat[lo:hi], dtype=np.float32, copy=True).reshape(
                n_hit, self.feat_width
            )
            m_raw = np.asarray(mask[lo:hi], dtype=np.uint8)
        elif n_hit * 2 >= m_len:
            f_chunk = np.asarray(feat[lo:hi], dtype=np.float32).reshape(m_len, self.feat_width)
            f_hit = f_chunk[local_pos]
            m_chunk = np.asarray(mask[lo:hi], dtype=np.uint8)
            m_raw = m_chunk[local_pos]
        else:
            csr_idx = lo + local_pos
            f_hit = feat[csr_idx].reshape(n_hit, self.feat_width)
            if f_hit.dtype != np.float32:
                f_hit = f_hit.astype(np.float32)
            m_raw = np.asarray(mask[csr_idx], dtype=np.uint8)

        m_u8 = (
            unpack_mask_bits_view(m_raw, self.mask_width)
            if self.bitpack_mask
            else m_raw.reshape(n_hit, self.mask_width)
        )
        self._scale_hit_inplace(f_hit, m_u8, center, scale)
        if dst_idx is None:
            np.copyto(out_f, f_hit)
            np.copyto(out_m, m_u8, casting="unsafe")
        else:
            out_f[dst_idx] = f_hit
            out_m[dst_idx] = m_u8
        return True

    def _fill_into(
        self,
        day: int,
        aids_i64: np.ndarray,
        aids_i32: np.ndarray | None,
        in_panel: np.ndarray,
        all_in_panel: bool,
        out_f: np.ndarray,
        out_m: np.ndarray,
        *,
        scaled: bool,
        out_np_slice: np.ndarray | None = None,
    ) -> None:
        """Write this block (plus any Option-1 CSR overlays) directly into `(out_f, out_m)`."""
        center = self._center if scaled else None
        scale = self._scale if scaled else None
        n = int(aids_i64.shape[0])
        if not self.per_asset:
            row_1d = self._scaled_session_row_1d(day, center=center, scale=scale)
            if row_1d is None or n == 0:
                if out_np_slice is not None:
                    out_np_slice.fill(0.0)
                else:
                    out_f.fill(0.0)
                    out_m.fill(0.0)
                return
            if out_np_slice is not None:
                out_np_slice[:] = row_1d
            else:
                out_f[:] = row_1d[: self.feat_width]
                out_m[:] = row_1d[self.feat_width :]
            return

        if self.is_csr:
            self._fill_csr_layer_into(
                day,
                aids_i64,
                aids_i32,
                in_panel,
                all_in_panel,
                out_f,
                out_m,
                center=center,
                scale=scale,
                zero_first=True,
                out_np_slice=out_np_slice,
            )
            for ov in self._overlays:
                ov._fill_csr_layer_into(
                    day,
                    aids_i64,
                    aids_i32,
                    in_panel,
                    all_in_panel,
                    out_f,
                    out_m,
                    center=center,
                    scale=scale,
                    zero_first=False,
                    out_np_slice=None,
                )
            return

        # Dense per-asset v13 block
        if out_np_slice is not None:
            out_np_slice.fill(0.0)
        else:
            out_f.fill(0.0)
            out_m.fill(0.0)
        row = self._day_to_row.get(int(day), -1)
        if row < 0 or n == 0:
            return
        if all_in_panel or bool(in_panel.any()):
            feat, mask = self._open()
            cols = aids_i64 if all_in_panel else aids_i64[in_panel]
            f_row = np.asarray(feat[row]).reshape(self.n_assets, self.feat_width)
            m_row = np.asarray(mask[row]).reshape(self.n_assets, self.mask_width)
            f_hit = np.array(f_row[cols], dtype=np.float32, copy=True)
            m_u8 = np.asarray(m_row[cols], dtype=np.uint8)
            self._scale_hit_inplace(f_hit, m_u8, center, scale)
            if all_in_panel:
                np.copyto(out_f, f_hit)
                np.copyto(out_m, m_u8, casting="unsafe")
            else:
                out_f[in_panel] = f_hit
                out_m[in_panel] = m_u8

    def raw_session_rows(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Return stored `(features [M, F], mask [M, K])` (float32) for session row `row`.

        Includes rows from any registered Option-1 CSR overlays for the matching epoch day.
        """
        r = int(row)
        if self.is_csr:
            feat, mask, indptr, _aids = self._open_csr()
            lo, hi = int(indptr[r]), int(indptr[r + 1])
            if hi <= lo:
                f_row = np.zeros((0, self.feat_width), dtype=np.float32)
                m_row = np.zeros((0, self.mask_width), dtype=np.float32)
            else:
                f_row = np.asarray(feat[lo:hi], dtype=np.float32).reshape(hi - lo, self.feat_width)
                m_raw = np.asarray(mask[lo:hi], dtype=np.uint8)
                m_row = (
                    unpack_mask_bits_f32(m_raw, self.mask_width)
                    if self.bitpack_mask
                    else m_raw.reshape(hi - lo, self.mask_width).astype(np.float32)
                )
        else:
            feat, mask = self._open()
            f_row = np.asarray(feat[r], dtype=np.float32).reshape(-1, self.feat_width)
            m_row = np.asarray(mask[r], dtype=np.float32).reshape(f_row.shape[0], self.mask_width)
        if not self._overlays:
            return f_row, m_row
        day = int(self._epochs[r])
        f_parts = [f_row] if f_row.shape[0] > 0 else []
        m_parts = [m_row] if m_row.shape[0] > 0 else []
        for ov in self._overlays:
            ov_r = ov._day_to_row.get(day, -1)
            if ov_r >= 0:
                of, om = ov.raw_session_rows(ov_r)
                if of.shape[0] > 0:
                    f_parts.append(of)
                    m_parts.append(om)
        if not f_parts:
            return (
                np.zeros((0, self.feat_width), dtype=np.float32),
                np.zeros((0, self.mask_width), dtype=np.float32),
            )
        if len(f_parts) == 1:
            return f_parts[0], m_parts[0]
        return np.concatenate(f_parts, axis=0), np.concatenate(m_parts, axis=0)

    def rows(self, day: int, asset_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Features [n, feat_width] and mask [n, mask_width] (float32) for the session of `day`.

        A day outside the block calendar and asset ids outside the panel give exact zeros with
        mask 0. When configured with `asset_id_remap`, shifted legacy store IDs are transparently
        mapped onto dense grid slots before CSR/dense lookup (P0-2).
        """
        aids_i64 = np.asarray(asset_ids, dtype=np.int64)
        n = int(aids_i64.shape[0])
        f_out = np.empty((n, self.feat_width), dtype=np.float32)
        m_out = np.empty((n, self.mask_width), dtype=np.float32)
        if n == 0:
            return f_out, m_out
        if self._asset_id_remap is not None:
            n_eq_r, n_cry_r, off_r = self._asset_id_remap
            aids_i64 = remap_store_asset_ids_to_grid_slots(
                aids_i64,
                n_equity_tickers=n_eq_r,
                n_crypto_tickers=n_cry_r,
                crypto_id_offset=off_r,
            )
        elif self.per_asset and self._has_uncertified_crypto_store:
            # P0-2 fail-closed: an uncertified store with crypto rows can have legacy raw crypto
            # IDs starting at 0 that collide with equity slots even below n_equity_tickers!
            raise ValueError(
                f"block {self.name}: sibling modern store contains crypto rows without "
                "certified dense slot alignment or crypto_id_offset remap metadata; "
                "refusing ambiguous raw asset_id lookup (pass explicit asset_id_remap, P0-2)"
            )
        in_panel = (aids_i64 >= 0) & (aids_i64 < self.n_assets)
        all_in = bool(in_panel.all())
        aids_i32 = aids_i64.astype(np.int32) if all_in else None
        self._fill_into(
            int(day),
            aids_i64,
            aids_i32,
            in_panel,
            all_in,
            f_out,
            m_out,
            scaled=False,
        )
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
        ov_single = self.manifest.get("overlay_dir")
        ov_want = self.manifest.get("overlay_manifest_sha256")
        if isinstance(ov_single, str) and ov_single and ov_want is not None:
            got_ov = hashlib.sha256(
                (self.root / ov_single / "manifest.json").read_bytes()
            ).hexdigest()
            if got_ov != str(ov_want):
                raise RuntimeError(f"block {self.name}: hash mismatch in {ov_single}/manifest.json")
            n_ok += 1
        for ov in self._overlays:
            n_ok += ov.verify_files()
        return n_ok


def materialize_physics_v4(
    sess: Mapping[str, Any],
    block_layout: Mapping[str, Mapping[str, Any]],
) -> torch.Tensor:
    """Reconstruct canonical `[N, full_phys]` from `physics_v4` + `physics_v4_bcast` (CPU or GPU).

    When `sess` does not contain `physics_v4_bcast`, returns `sess["physics_v4"]` unchanged.
    Matches `BlockAugmenter(..., separate_broadcast=False)` bit-for-bit (`torch.equal == True`).
    """
    phys = sess["physics_v4"]
    bcast = sess.get("physics_v4_bcast")
    if bcast is None:
        return phys
    n = int(phys.shape[0])
    packed_dim = int(phys.shape[-1])
    bcast_dim = int(bcast.shape[-1])
    full_dim = packed_dim + bcast_dim
    # Determine base_dim from the smallest per-asset or bcast canonical offset
    phys_entries = [e for e in block_layout.values() if "physics_offset" in e]
    if not phys_entries:
        return phys
    pa_total = sum(
        int(e["physics_feature_width"]) + int(e["physics_mask_width"])
        for e in phys_entries
        if e.get("per_asset", True)
    )
    base_dim = packed_dim - pa_total
    if base_dim < 0:
        raise ValueError(
            f"physics_v4 width {packed_dim} smaller than per-asset block width {pa_total}"
        )
    min_off = min(int(e["physics_offset"]) for e in phys_entries)
    offset_delta = base_dim - min_off
    out = phys.new_empty((n, full_dim))
    if base_dim > 0:
        out[:, :base_dim] = phys[:, :base_dim]
    pa_cur = base_dim
    bc_cur = 0
    for entry in sorted(phys_entries, key=lambda e: int(e["physics_offset"])):
        off = int(entry["physics_offset"]) + offset_delta
        w = int(entry["physics_feature_width"]) + int(entry["physics_mask_width"])
        if entry.get("per_asset", True):
            out[:, off : off + w] = phys[:, pa_cur : pa_cur + w]
            pa_cur += w
        else:
            out[:, off : off + w] = bcast[:, bc_cur : bc_cur + w]
            bc_cur += w
    return out


class BlockAugmenter:
    """Session transform that joins feature blocks to a session, with explicit masks.

    `mode='physics'` appends, per block and in order, `[features | mask]` to `physics_v4` so every
    model (and every rival) receives exactly the same information. `mode='keys'` emits the
    adapter keys of `BLOCK_ADAPTER_KEYS` instead (session-level blocks always go to physics).
    When `separate_broadcast=True`, session-level blocks are emitted once per session in
    `sess['physics_v4_bcast']` (`[1, B]`) rather than replicated `N` times on CPU (reconstruct
    on GPU via :func:`materialize_physics_v4`).
    """

    def __init__(
        self,
        market: str,
        data_root: Path | str,
        blocks: Sequence[str],
        *,
        mode: str = "physics",
        scale: str = "train_robust",
        separate_broadcast: bool = False,
        dataset_arm: str | None = None,
        asset_id_remap: tuple[int, int, int] | None = None,
        fail_on_unmapped_shifted_crypto_id: bool = True,
    ) -> None:
        if mode not in ("physics", "keys"):
            raise ValueError(f"unknown block mode {mode!r}")
        if scale not in ("train_robust", "none"):
            raise ValueError(f"unknown block scale {scale!r}")
        self.market = str(market).strip().upper()
        self.mode = mode
        self.scale = scale
        self.separate_broadcast = bool(separate_broadcast)
        self.dataset_arm = str(dataset_arm).strip() if dataset_arm else None
        self._fail_on_unmapped_shifted_crypto_id = bool(fail_on_unmapped_shifted_crypto_id)
        epochs, tickers = load_grid(data_root, self.market)
        self._n_grid_assets = len(tickers)
        resolved_remap: tuple[int, int, int] | None = None
        dense_certified = False
        n_eq_known: int | None = None
        if asset_id_remap is not None:
            n_eq_r, n_cry_r, off_r = (
                int(asset_id_remap[0]),
                int(asset_id_remap[1]),
                int(asset_id_remap[2]),
            )
            if n_eq_r < 0 or n_cry_r < 0 or off_r < n_eq_r:
                raise ValueError(
                    f"BlockAugmenter({self.market}): invalid asset_id_remap={asset_id_remap!r}"
                )
            n_eq_known = n_eq_r
            if off_r > n_eq_r:
                resolved_remap = (n_eq_r, n_cry_r, off_r)
            else:
                dense_certified = True
        else:
            resolved_remap, dense_certified, n_eq_known, _ = _detect_shifted_asset_id_remap(
                data_root, self.market, self._n_grid_assets
            )
        self._asset_id_remap = resolved_remap
        self._dense_crypto_slots_certified = dense_certified
        self._n_equity_tickers_known = n_eq_known
        tk_sha = grid_tickers_sha256(data_root, self.market)
        root = Path(data_root) / "blocks" / self.market
        self.blocks = [
            FeatureBlock(
                root / name,
                grid_epochs=epochs,
                n_assets=len(tickers),
                grid_tickers_sha=tk_sha,
                grid_tickers=tickers,
                asset_id_remap=resolved_remap,
            )
            for name in blocks
        ]
        self.layout: dict[str, dict[str, Any]] = {}
        self._phys_plan: list[tuple[FeatureBlock, int, int, int]] = []
        self._bcast_plan: list[tuple[FeatureBlock, int, int, int]] = []
        self._key_plan: list[tuple[FeatureBlock, str, str]] = []
        offset = 0
        pa_offset = 0
        bc_offset = 0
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
            if blk._overlay_manifest_sha:
                entry["overlays"] = dict(blk._overlay_manifest_sha)
            if as_keys:
                k_feat, k_mask = BLOCK_ADAPTER_KEYS[blk.name]
                entry["keys"] = [k_feat, k_mask]
                entry["scaler_sha256"] = ""  # adapters receive raw values and compress them
                self._key_plan.append((blk, k_feat, k_mask))
            else:
                if scale == "train_robust":
                    blk.load_scaler(dataset_arm=self.dataset_arm)
                entry["scaler_sha256"] = blk.scaler_sha256
                if blk.scaler_file and blk.scaler_file != SCALER_FILE:
                    entry["scaler_file"] = blk.scaler_file
                    entry["scaler_arm"] = blk.scaler_arm
                entry["physics_offset"] = offset
                entry["physics_feature_width"] = blk.feat_width
                entry["physics_mask_width"] = blk.mask_width
                w = blk.feat_width + blk.mask_width
                if self.separate_broadcast and not blk.per_asset:
                    self._bcast_plan.append((blk, bc_offset, blk.feat_width, blk.mask_width))
                    bc_offset += w
                else:
                    self._phys_plan.append((blk, pa_offset, blk.feat_width, blk.mask_width))
                    pa_offset += w
                offset += w
            self.layout[blk.name] = entry
        self.extra_physics_dim = offset
        self.per_asset_extra_physics_dim = pa_offset
        self.bcast_extra_physics_dim = bc_offset
        self._slab_pool: _SlabPool | None = _SlabPool(max_slabs=3)
        self._can_prealloc_physics = self.per_asset_extra_physics_dim > 0
        self._preserves_row_count = True
        self._preserves_fp32 = True

    def _get_slab_pool(self) -> _SlabPool:
        if self._slab_pool is None:
            self._slab_pool = _SlabPool(max_slabs=3)
        return self._slab_pool

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_slab_pool"] = None
        return state

    def fingerprint(self) -> str:
        payload: dict[str, Any] = {"mode": self.mode, "layout": self.layout}
        if self.separate_broadcast:
            payload["separate_broadcast"] = True
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _fill_blocks_into(
        self,
        sess: dict[str, Any],
        day: int,
        aids_i64: np.ndarray,
        aids_i32: np.ndarray | None,
        in_panel: np.ndarray,
        all_in: bool,
        out_np: np.ndarray | None,
        out_t: torch.Tensor | None,
        base_dim: int,
    ) -> dict[str, Any]:
        do_scale = self.scale == "train_robust"
        n = int(aids_i64.shape[0])
        for blk, k_feat, k_mask in self._key_plan:
            f_blk = np.empty((n, blk.feat_width), dtype=np.float32)
            m_blk = np.empty((n, blk.mask_width), dtype=np.float32)
            blk._fill_into(day, aids_i64, aids_i32, in_panel, all_in, f_blk, m_blk, scaled=False)
            sess[k_feat] = torch.from_numpy(f_blk.reshape((n, *blk.feat_shape)))
            sess[k_mask] = torch.from_numpy(m_blk.reshape((n, *blk.mask_shape)))

        if self._phys_plan and out_np is not None:
            for blk, rel_off, fw, mw in self._phys_plan:
                c0 = base_dim + rel_off
                c_mid = c0 + fw
                c1 = c_mid + mw
                blk._fill_into(
                    day,
                    aids_i64,
                    aids_i32,
                    in_panel,
                    all_in,
                    out_np[:, c0:c_mid],
                    out_np[:, c_mid:c1],
                    scaled=do_scale,
                    out_np_slice=out_np[:, c0:c1],
                )

        if self._bcast_plan:
            bcast_np = np.zeros((1, self.bcast_extra_physics_dim), dtype=np.float32)
            for blk, rel_off, fw, mw in self._bcast_plan:
                row_1d = blk._scaled_session_row_1d(
                    day,
                    center=blk._center if do_scale else None,
                    scale=blk._scale if do_scale else None,
                )
                if row_1d is not None:
                    bcast_np[0, rel_off : rel_off + fw + mw] = row_1d
            sess["physics_v4_bcast"] = torch.from_numpy(bcast_np)
        return sess

    def _resolve_session_asset_ids(
        self, sess: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, bool]:
        raw_aids = sess["asset_ids"].detach().cpu().numpy().astype(np.int64, copy=False)
        is_crypto_t = sess.get("is_crypto")
        is_crypto_np = (
            is_crypto_t.detach().cpu().numpy().astype(bool, copy=False)
            if isinstance(is_crypto_t, torch.Tensor)
            else None
        )
        if self._asset_id_remap is not None:
            n_eq_r, n_cry_r, off_r = self._asset_id_remap
            aids_i64 = remap_store_asset_ids_to_grid_slots(
                raw_aids,
                n_equity_tickers=n_eq_r,
                n_crypto_tickers=n_cry_r,
                crypto_id_offset=off_r,
            )
            if is_crypto_np is not None and bool(is_crypto_np.any()):
                cry_mapped = aids_i64[is_crypto_np]
                bad = (cry_mapped < n_eq_r) | (cry_mapped >= n_eq_r + n_cry_r)
                if bool(bad.any()):
                    raise ValueError(
                        f"BlockAugmenter({self.market}): shifted crypto asset_ids "
                        f"{raw_aids[is_crypto_np][bad][:8].tolist()} failed remap "
                        f"(n_eq={n_eq_r}, n_cry={n_cry_r}, offset={off_r})"
                    )
        else:
            aids_i64 = raw_aids
            if (
                self._fail_on_unmapped_shifted_crypto_id
                and is_crypto_np is not None
                and bool(is_crypto_np.any())
            ):
                cry_ids = aids_i64[is_crypto_np]
                if not self._dense_crypto_slots_certified:
                    raise ValueError(
                        f"BlockAugmenter({self.market}): session carries is_crypto=True rows "
                        f"(sample asset_ids={cry_ids[:8].tolist()}) without certified dense slot "
                        "alignment or explicit asset_id_remap (prevents silent in-range aliasing "
                        "such as offset=4 on a 5-slot grid, P0-2)"
                    )
                lo_cry = (
                    self._n_equity_tickers_known
                    if self._n_equity_tickers_known is not None
                    else 0
                )
                bad = (cry_ids < lo_cry) | (cry_ids >= self._n_grid_assets)
                if bool(bad.any()):
                    raise ValueError(
                        f"BlockAugmenter({self.market}): unmapped shifted crypto asset_ids "
                        f"{cry_ids[bad][:8].tolist()} outside crypto range "
                        f"[{lo_cry}, {self._n_grid_assets}); pass "
                        "asset_id_remap=(n_equity, n_crypto, offset) or use dense slots"
                    )
        in_panel = (aids_i64 >= 0) & (aids_i64 < self._n_grid_assets)
        all_in = bool(in_panel.all())
        aids_i32 = aids_i64.astype(np.int32) if all_in else None
        return aids_i64, aids_i32, in_panel, all_in

    def _augment_preallocated(self, sess: dict[str, Any], base_dim: int) -> dict[str, Any]:
        """Fast path invoked by `SessionSequence` with pre-allocated full-width `physics_v4`."""
        raw_d = sess["day_int"]
        day = int(raw_d.item()) if isinstance(raw_d, torch.Tensor) else int(raw_d)
        aids_i64, aids_i32, in_panel, all_in = self._resolve_session_asset_ids(sess)
        out_t = sess["physics_v4"]
        out_np = out_t.numpy()
        return self._fill_blocks_into(
            sess, day, aids_i64, aids_i32, in_panel, all_in, out_np, out_t, base_dim
        )

    def __call__(self, sess: dict[str, Any]) -> dict[str, Any]:
        raw_d = sess["day_int"]
        day = int(raw_d.item()) if isinstance(raw_d, torch.Tensor) else int(raw_d)
        aids_i64, aids_i32, in_panel, all_in = self._resolve_session_asset_ids(sess)

        out_np: np.ndarray | None = None
        out_t: torch.Tensor | None = None
        base_dim = 0
        orig_dtype: torch.dtype | None = None
        if self._phys_plan:
            phys = sess["physics_v4"]
            orig_dtype = phys.dtype
            n = int(aids_i64.shape[0])
            base_dim = int(phys.shape[-1])
            total_w = base_dim + self.per_asset_extra_physics_dim
            out_np, out_t = self._get_slab_pool().acquire_f32((n, total_w))
            if base_dim > 0 and n > 0:
                phys_np = phys.detach().cpu().numpy()
                if phys_np.dtype != np.float32:
                    phys_np = phys_np.astype(np.float32)
                np.copyto(out_np[:, :base_dim], phys_np)
        self._fill_blocks_into(
            sess, day, aids_i64, aids_i32, in_panel, all_in, out_np, out_t, base_dim
        )
        if out_t is not None:
            sess["physics_v4"] = (
                out_t
                if (orig_dtype is None or orig_dtype == torch.float32)
                else out_t.to(dtype=orig_dtype)
            )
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
    separate_broadcast: bool = False,
    dataset_arm: str | None = None,
    asset_id_remap: tuple[int, int, int] | None = None,
    fail_on_unmapped_shifted_crypto_id: bool = True,
) -> list[BlockAugmenter]:
    """Transforms that join feature blocks; `blocks=None` means every verified block.

    In physics mode each channel is standardised with a median / robust scale fitted only on
    sessions before the validation split (`scaler_train.json` for modern/continuo, or
    `scaler_train__v14_window_2020_2023.json` for `v14_window_2020_2023`); masks are untouched.
    """
    names = list(blocks) if blocks is not None else available_blocks(data_root, market)
    unknown = [n for n in names if n not in BLOCK_ORDER]
    if unknown:
        raise ValueError(f"unknown blocks {unknown}; valid: {BLOCK_ORDER}")
    names = [n for n in BLOCK_ORDER if n in names]
    if not names:
        return []
    return [
        BlockAugmenter(
            market,
            data_root,
            names,
            mode=mode,
            scale=scale,
            separate_broadcast=separate_broadcast,
            dataset_arm=dataset_arm,
            asset_id_remap=asset_id_remap,
            fail_on_unmapped_shifted_crypto_id=fail_on_unmapped_shifted_crypto_id,
        )
    ]


def load_v13_splits(
    market: str,
    dataset_arm: str,
    data_root: Path | str,
    *,
    transforms: Sequence[SessionTransform] = (),
    purge_sessions: int = LABEL_HORIZON_SESSIONS,
    embargo_sessions: int = DEFAULT_EMBARGO_SESSIONS,
    strict_pit: bool = False,
) -> dict[str, Any]:
    """Return `train/val/cal/eval` as lazy sequences plus the split-level metadata.

    The label of session `t` is realised at the close of `t + 1`, so the last
    `purge_sessions + embargo_sessions` sessions before each boundary (`train|val`,
    `val|cal`, `cal|eval`) are excluded from the earlier split: `purge_sessions`
    eliminates direct label overlap and `embargo_sessions` (default 5) buffers
    autocorrelated rolling features across regime transitions (`ml4t-purging-embargo`).
    The evaluation sessions are never changed. Passing `purge_sessions=0,
    embargo_sessions=0` reproduces the raw unpurged reference cuts exactly.
    """
    purge = int(purge_sessions)
    if purge < 0:
        raise ValueError("purge_sessions must be >= 0")
    embargo = int(embargo_sessions)
    if embargo < 0:
        raise ValueError("embargo_sessions must be >= 0")
    gap = purge + embargo
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN", "CRYPTO"):
        raise ValueError(f"unsupported market {market!r}")
    valid_arms = (
        ("v13_moderno_2000", "v14_crypto_24x7")
        if mkt == "CRYPTO"
        else ("v13_moderno_2000", "v13_continuo_1926", "v14_window_2020_2023")
    )
    if dataset_arm not in valid_arms:
        raise ValueError(f"unknown dataset arm {dataset_arm!r}; valid: {valid_arms}")
    root = Path(data_root) / "store" / mkt
    modern = SessionStore(root / "modern")
    meta = modern.meta
    if str(meta.get("market", "")).upper() != mkt:
        raise ValueError(f"FM-8 mismatch in store {root}: {meta.get('market')!r} != {mkt!r}")
    n = len(modern)
    if dataset_arm == "v14_window_2020_2023":
        i_tr, i_va, i_ca, i_ev, i_end = window_2020_2023_bounds(modern.day_ints)
        tr_end = max(i_tr, i_va - gap)
        va_end = max(i_va, i_ca - gap)
        ca_end = max(i_ca, i_ev - gap)
        if min(tr_end - i_tr, va_end - i_va, ca_end - i_ca, i_end - i_ev) <= 0:
            raise ValueError(
                f"v14_window_2020_2023 requires non-empty train/val/cal/eval splits for {mkt} "
                f"after gap={gap}; got counts "
                f"({tr_end - i_tr}, {va_end - i_va}, {ca_end - i_ca}, {i_end - i_ev})"
            )
        tr = SessionSequence.from_store(modern, i_tr, tr_end, transforms=transforms)
    else:
        i_va, i_ca, i_ev = split_bounds(n)
        i_end = n
        tr_end = max(0, i_va - gap)
        va_end = max(i_va, i_ca - gap)
        ca_end = max(i_ca, i_ev - gap)
        tr = SessionSequence.from_store(modern, 0, tr_end, transforms=transforms)
    splits: dict[str, Any] = dict(meta.get("splits_meta") or {})
    splits["purge_sessions"] = purge
    splits["embargo_sessions"] = embargo
    splits["market"] = mkt
    splits["dataset_arm"] = dataset_arm
    splits["continuous_century_prepended"] = 0
    extra_phys = 0
    block_layout: dict[str, Any] = {}
    sha_parts = [
        str(splits.get("dataset_sha256", "")),
        dataset_arm,
        f"purge={purge}",
        f"embargo={embargo}",
    ]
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
        century_max_day = int(century.day_ints.max())
        if century_max_day >= int(modern.day_ints.min()):
            raise RuntimeError("historical tape overlaps the modern sessions")
        train_transforms: Sequence[SessionTransform] = transforms
        shiller_zeroed = False
        if strict_pit and century.meta.get("shiller_cape_strict_pit_eligible", False) is not True:
            # P0-7 + 5A-P0-1: PREPEND zeroer BEFORE all caller transforms so NO caller transform
            # (e.g. col_1 -= col_0) can read or copy revised Shiller CAPE before masking!
            cape_cols_meta = tuple(
                int(c) for c in (century.meta.get("shiller_cape_physics_cols") or ())
            )
            zeroer = _StrictPitCenturyShillerZeroer(
                century_max_day, cape_physics_cols=cape_cols_meta
            )
            train_transforms = (zeroer, *transforms)
            tr = SessionSequence.from_store(modern, 0, tr_end, transforms=train_transforms)
            shiller_zeroed = True
        tr = SessionSequence.from_store(century, transforms=train_transforms) + tr
        splits["continuous_century_prepended"] = len(century)
        splits["continuous_century_min_day"] = int(century.day_ints.min())
        splits["continuous_century_max_day"] = century_max_day
        splits["century_store_sha"] = century.content_sha256
        if strict_pit:
            splits["strict_pit"] = True
            splits["strict_pit_shiller_cape_zeroed"] = shiller_zeroed
            sha_parts.append(f"strict_pit=True:shiller_zeroed={int(shiller_zeroed)}")
    elif strict_pit:
        splits["strict_pit"] = True
        splits["strict_pit_shiller_cape_zeroed"] = False
        sha_parts.append("strict_pit=True")
    splits["train"] = tr
    splits["val"] = SessionSequence.from_store(modern, i_va, va_end, transforms=transforms)
    splits["cal"] = SessionSequence.from_store(modern, i_ca, ca_end, transforms=transforms)
    splits["eval"] = SessionSequence.from_store(modern, i_ev, i_end, transforms=transforms)
    if dataset_arm == "v14_window_2020_2023":
        splits["window_start_day"] = WINDOW_2020_TRAIN_START_DAY
        splits["window_end_day_exclusive"] = PRE_2024_EPOCH_DAY
        tr_days = splits["train"].day_ints()
        val_days = splits["val"].day_ints()
        if tr_days.size == 0 or int(tr_days.min()) < WINDOW_2020_TRAIN_START_DAY:
            raise RuntimeError("v14_window_2020_2023 train split violates 2020-01-01 lower bound")
        tr_max_day = int(tr_days.max())
        val_min_day = int(val_days.min())
        tr_days_sha = hashlib.sha256(tr_days.astype(np.int64, copy=False).tobytes()).hexdigest()
        splits["window_train_days_sha256"] = tr_days_sha
        for fn in transforms:
            if isinstance(fn, BlockAugmenter) and fn.scale == "train_robust":
                if fn.dataset_arm != "v14_window_2020_2023":
                    raise ValueError(
                        "SCALER LEAKAGE VIOLATION: v14_window_2020_2023 requires "
                        "build_block_transforms(..., dataset_arm='v14_window_2020_2023') "
                        f"bound to scaler_train__v14_window_2020_2023.json; got {fn.dataset_arm!r}"
                    )
                for blk in fn.blocks:
                    if not blk.scaler_sha256 or blk.scaler_arm != "v14_window_2020_2023":
                        raise ValueError(
                            f"SCALER LEAKAGE VIOLATION: block {blk.name!r} missing arm-bound "
                            "v14_window_2020_2023 scaler"
                        )
                    s_first = int(blk.scaler_meta.get("first_session_day", -1))
                    s_last = int(blk.scaler_meta.get("last_session_day", PRE_2024_EPOCH_DAY))
                    s_before = int(blk.scaler_meta.get("fit_before_epoch_day", PRE_2024_EPOCH_DAY))
                    if s_first < WINDOW_2020_TRAIN_START_DAY:
                        raise ValueError(
                            f"SCALER LEAKAGE VIOLATION: block {blk.name!r} scaler "
                            f"first_session_day={s_first} < {WINDOW_2020_TRAIN_START_DAY}"
                        )
                    if s_last > tr_max_day or s_last >= val_min_day or s_before > val_min_day:
                        raise ValueError(
                            f"SCALER LEAKAGE VIOLATION: block {blk.name!r} scaler "
                            f"last_day={s_last}/fit_before={s_before} leaks beyond retained "
                            f"train max_day={tr_max_day} (val_min={val_min_day})"
                        )
                    rec_tr_sha = str(blk.scaler_meta.get("retained_train_days_sha256", "")).strip()
                    if not rec_tr_sha or rec_tr_sha != tr_days_sha:
                        raise ValueError(
                            f"SCALER MISMATCH: block {blk.name!r} scaler was fitted on missing "
                            f"or different retained train days "
                            f"({rec_tr_sha[:12]!r} != {tr_days_sha[:12]!r})"
                        )
    for name in ("train", "val", "cal", "eval"):
        days = splits[name].day_ints()
        if days.size and int(days.max()) >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"seal violation in split {name}")
    scaler_digests = [
        f"{bname}:{entry.get('scaler_file', SCALER_FILE)}:{entry.get('scaler_sha256', '')}"
        for bname, entry in sorted(block_layout.items())
    ]
    splits["scaler_sha256"] = (
        hashlib.sha256("|".join(scaler_digests).encode("utf-8")).hexdigest()
        if scaler_digests
        else ""
    )
    if splits["scaler_sha256"]:
        sha_parts.append(splits["scaler_sha256"])
    sha_parts.append(modern.content_sha256)
    sha_parts.append(str(splits.get("century_store_sha", "")))
    splits["base_dataset_sha256"] = str(splits.get("dataset_sha256", ""))
    splits["dataset_sha256"] = hashlib.sha256("|".join(sha_parts).encode("utf-8")).hexdigest()
    return splits

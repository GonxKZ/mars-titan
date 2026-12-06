#!/usr/bin/env python3
"""Zero-waste atomic crypto merger for Dataset V14 (US & CN modern + century stores & blocks).

Appends the complete survivorship-free cryptocurrency universe (~431 unique coins: 416
non-USD-stablecoin spot incl. delisted & UST/USTC + 15 distinct UM-perp-only) as first-class
tagged assets (``is_crypto=True``) into an already-built V14 equity store & block tree WITHOUT
recomputing any equity rows or triggering multi-GB transient disk spikes:

  1. ``store/{MKT}/modern`` (atomic 1-chunk-at-a-time, ~450 MiB peak temp):
       - Pre-crypto chunks (0 crypto rows, e.g. US chunks 0..32): writes ONLY a 128-byte
         all-False empty ``is_crypto.npy`` (0 columns via SessionStore support mask!).
       - Crypto-active chunks (e.g. US chunks 33..78): vertically appends active crypto rows
         per session, copies session-level broadcast columns (``macro``, ``EXT40``,
         ``MASTER_V10``) verbatim so ``__bcast.npy`` dedup stays intact, verifies bit-exact
         0.0 mutation on EVERY equity row, verifies SHA-256, and atomically swaps 1 chunk at
         a time.
  2. ``store/{MKT}/century`` (0-byte payload, +6 KiB metadata):
       - Writes 128-byte empty ``is_crypto.npy`` per chunk so ``continuo = century + modern``
         shares the exact unified schema (``is_crypto=False`` on all historical century rows).
  3. Per-asset CSR blocks (default ``--csr-mode overlay``, ~416 MiB peak temp; or ``flat``):
       - ``quantmind_v2``: pins existing equity tickers via ``tickers_subset.json`` (0 bytes
         rewritten; crypto gets exact 0.0 + mask=0).
       - ``quant34_v2``, ``ta_stat_factor_v14``, ``intraday_10tf_v2``, ``intraday_traj_v2``:
         writes compact ``crypto_overlay/`` CSR sub-blocks (~416 MiB total) and registers
         ``overlay_dir`` + ``overlay_manifest_sha256`` in each block's ``manifest.json``.
       - ``crypto_asset_derivs_v14``: writes standalone 8-channel per-coin derivatives CSR
         block (~10.5 MiB, ``tickers_subset.json`` = crypto only, strict ``allow_dead=False``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    assert_pre2024_days,
    refuse_sealed_path,
    sha256_file,
)
from mars_titan.data.crypto_unified_v14 import (  # noqa: E402
    CRYPTO_ASSET_DERIVS_BLOCK_NAME,
    CRYPTO_ASSET_DERIVS_FEATURE_NAMES,
    UnifiedCryptoPanel,
    compute_crypto_asset_derivs_v14,
    compute_crypto_base_tensors,
    compute_crypto_causal_flags,
    compute_crypto_causal_targets,
    compute_crypto_per_asset_blocks,
    load_unified_crypto_panel,
    write_crypto_overlay_csr_blocks,
)
from mars_titan.data.csr_block_v14 import (  # noqa: E402
    pack_mask_bits,
)
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter  # noqa: E402
from mars_titan.v15.contracts.asset_uid import (  # noqa: E402
    UNKNOWN_LISTING_DATE_TOKEN,
    AssetRegistryV15,
    AssetUidCollisionError,
    build_crypto_asset_descriptor,
    build_equity_asset_descriptor,
    extract_canonical_crypto_listing_dates_from_store,
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"


class AssetIdCollisionError(ValueError):
    """Raised when crypto integer asset_ids overlap historical century or equity asset_ids."""


def inspect_century_asset_ids(century_store_dir: Path | str | None) -> set[int]:
    """Read-only scan of all unique integer `asset_ids` present in a century store."""
    if century_store_dir is None:
        return set()
    root = Path(century_store_dir)
    man_p = root / "manifest.json"
    if not man_p.is_file():
        return set()
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    used: set[int] = set()
    for cmeta in manifest.get("chunks", []):
        aid_p = root / cmeta["dir"] / "asset_ids.npy"
        if aid_p.is_file():
            arr = np.load(aid_p, mmap_mode="r").reshape(-1)
            if arr.size > 0:
                used.update(np.unique(arr).tolist())
    return used


def compute_collision_free_crypto_id_offset(
    n_eq_total: int,
    n_crypto: int,
    *,
    century_asset_ids: set[int] | None = None,
    crypto_id_offset: int | None = None,
    allow_auto_offset: bool = True,
) -> tuple[int, tuple[int, ...]]:
    """Enforce zero integer `asset_id` collisions between US/century and merged crypto rows.

    Closes the real V14 bug where `n_eq_total + c_act` (`15300..15730`) collided with
    331 US/century historical IDs (`15400` KF `1926-07-01` vs `COMBOUSDT` `2023`).

    Returns `(effective_offset, prevented_collisions_tuple)`.
    Raises `AssetIdCollisionError` if an explicit `crypto_id_offset` collides or if
    `allow_auto_offset=False` and `n_eq_total` collides with `century_asset_ids`.
    """
    n_eq = int(n_eq_total)
    n_c = int(n_crypto)
    if n_eq < 0 or n_c < 0:
        raise ValueError(f"n_eq_total ({n_eq}) and n_crypto ({n_c}) must be >= 0")

    base_offset = n_eq if crypto_id_offset is None else int(crypto_id_offset)
    if base_offset < n_eq:
        raise AssetIdCollisionError(
            f"crypto_id_offset={base_offset} < n_eq_total={n_eq} collides with modern equity IDs"
        )

    cen_ids = century_asset_ids or set()
    cand_range = set(range(base_offset, base_offset + n_c))
    overlap = tuple(sorted(cand_range & cen_ids))
    if not overlap:
        return base_offset, ()

    if crypto_id_offset is not None or not allow_auto_offset:
        raise AssetIdCollisionError(
            f"crypto asset_ids [{base_offset}..{base_offset + n_c - 1}] collide with "
            f"{len(overlap)} historical century asset_ids (sample: {list(overlap[:8])}); "
            "pass a disjoint crypto_id_offset or enable allow_auto_offset=True"
        )

    safe_offset = max(n_eq, max(cen_ids) + 1)
    return safe_offset, overlap


_EPOCH_ORIGIN = dt.date(1970, 1, 1)


def _epoch_day_to_iso(day_int: int) -> str:
    return (_EPOCH_ORIGIN + dt.timedelta(days=int(day_int))).isoformat()


def detect_panel_perp_only_symbols(panel: UnifiedCryptoPanel) -> frozenset[str]:
    """Resolve canonical market-independent UM-perpetual-only symbols for a panel (P0-1).

    Priority:
      1. Canonical `panel.metadata["um_perp_only_symbols"]` emitted by `crypto_unified_v14.py`
         from the full market-independent Binance universe (honored directly — even when empty —
         so US vs CN holiday filtering can NEVER flip a symbol between CRYPTO_PERP and CRYPTO_SPOT).
      2. Fallback for legacy synthetic panels omitting `"um_perp_only_symbols"`: infer symbols
         with `source_code == 2` (um_perp_1h) and ZERO spot/v11 rows (`0` or `1`). If the panel
         metadata declares `"n_um_perp_only_symbols"` and local inference observes a different
         count (e.g., a UM-perp-only symbol had zero prints on the target equity calendar), fail
         closed with `ValueError` rather than minting a wrong CRYPTO_SPOT UID.
    """
    raw_explicit = panel.metadata.get("um_perp_only_symbols")
    if "um_perp_only_symbols" in panel.metadata and raw_explicit is not None:
        return frozenset(str(s).strip().upper() for s in raw_explicit if s)
    declared_n = panel.metadata.get("n_um_perp_only_symbols")
    if declared_n is None:
        raise ValueError(
            "panel.metadata lacks both 'um_perp_only_symbols' and 'n_um_perp_only_symbols'; "
            "refusing to guess CRYPTO_PERP vs CRYPTO_SPOT from local target-market prints (P0-1)"
        )
    src = np.asarray(panel.source_code, dtype=np.int8)
    inferred: set[str] = set()
    if src.ndim == 2 and src.shape[1] == len(panel.symbols):
        has_perp = np.any(src == 2, axis=0)
        has_spot = np.any((src == 0) | (src == 1), axis=0)
        for j, sym in enumerate(panel.symbols):
            if bool(has_perp[j]) and not bool(has_spot[j]):
                inferred.add(str(sym).strip().upper())
    if int(declared_n) != len(inferred):
        raise ValueError(
            f"panel.metadata declares n_um_perp_only_symbols={int(declared_n)} without "
            f"canonical 'um_perp_only_symbols' list, while local target-market grid observed "
            f"{len(inferred)} perp-only symbols — cannot guarantee market-independent UIDs (P0-1)"
        )
    return frozenset(inferred)


def _resolve_canonical_crypto_listing_dates(
    panel: UnifiedCryptoPanel,
    *,
    traded_mask: np.ndarray | None = None,
    crypto_listing_dates_iso: Mapping[str, str] | Sequence[str] | None = None,
    crypto_store_dir: Path | str | None = None,
    crypto_tickers_path: Path | str | None = None,
) -> list[str]:
    """Derive market-independent canonical 24x7 UTC Binance listing dates per crypto symbol (P0-1).

    STRICT INVARIANT: NEVER derives crypto `listing_date_iso` from a target equity market's
    holiday-filtered `session_epochs` (US Thanksgiving vs CN National Day would assign two
    different permanent UIDs to the same Binance coin!). Priority:
      1. Explicit caller-supplied `crypto_listing_dates_iso` (mapping or aligned sequence).
      2. `panel.metadata["canonical_crypto_listing_dates_iso"]` (mapping symbol -> YYYY-MM-DD).
      3. Canonical 24x7 `store/CRYPTO/modern` + `grid/CRYPTO/tickers.json` scan (if present).
      4. ONLY if `panel.market.upper() == "CRYPTO"` (the panel itself IS on the 24x7 UTC grid):
         first observed UTC date in `panel.session_epochs`.
      5. Otherwise: explicit positional `UNKNOWN_LISTING_DATE_TOKEN` ("UNKNOWN"), guaranteeing
         identical permanent UIDs across US and CN merges even without an external 24x7 store!
    """
    n_c = len(panel.symbols)
    explicit_seq: list[str] | None = None
    explicit_map: dict[str, str] = {}
    if crypto_listing_dates_iso is not None:
        if isinstance(crypto_listing_dates_iso, Mapping):
            explicit_map = {
                str(k).strip().upper(): str(v).strip() for k, v in crypto_listing_dates_iso.items()
            }
        else:
            seq_list = [str(v).strip() for v in crypto_listing_dates_iso]
            if len(seq_list) != n_c:
                raise ValueError(
                    f"crypto_listing_dates_iso length {len(seq_list)} != n_crypto {n_c}"
                )
            explicit_seq = seq_list

    meta_map_raw = panel.metadata.get("canonical_crypto_listing_dates_iso")
    meta_map: dict[str, str] = (
        {str(k).strip().upper(): str(v).strip() for k, v in meta_map_raw.items()}
        if isinstance(meta_map_raw, Mapping)
        else {}
    )

    store_map: dict[str, str] = {}
    if crypto_store_dir is not None:
        c_dir = Path(crypto_store_dir)
        data_root_guess = c_dir.parents[2] if len(c_dir.parents) >= 3 else c_dir.parent
        store_map = extract_canonical_crypto_listing_dates_from_store(
            data_root_guess,
            crypto_store_dir=c_dir,
            crypto_tickers_path=crypto_tickers_path,
        )

    is_native_24x7_panel = str(panel.market).strip().upper() == "CRYPTO"
    se = np.asarray(panel.session_epochs, dtype=np.int64).reshape(-1)
    src = np.asarray(panel.source_code, dtype=np.int8)
    tr = None if traded_mask is None else np.asarray(traded_mask, dtype=bool)

    out: list[str] = []
    for j, sym in enumerate(panel.symbols):
        sym_u = str(sym).strip().upper()
        if explicit_seq is not None and explicit_seq[j]:
            out.append(explicit_seq[j])
            continue
        if sym_u in explicit_map and explicit_map[sym_u]:
            out.append(explicit_map[sym_u])
            continue
        if sym_u in meta_map and meta_map[sym_u]:
            out.append(meta_map[sym_u])
            continue
        if sym_u in store_map and store_map[sym_u]:
            out.append(store_map[sym_u])
            continue
        if is_native_24x7_panel:
            col_obs = (
                tr[:, j]
                if (tr is not None and tr.ndim == 2 and tr.shape[1] == n_c)
                else (src[:, j] >= 0)
            )
            nz = np.flatnonzero(col_obs)
            if nz.size == 0 and src.ndim == 2 and src.shape[1] == n_c:
                nz = np.flatnonzero(src[:, j] >= 0)
            if nz.size > 0:
                out.append(_epoch_day_to_iso(int(se[int(nz[0])])))
                continue
        out.append(UNKNOWN_LISTING_DATE_TOKEN)
    return out


def _extract_store_equity_listing_dates(
    modern_store_dir: Path,
    manifest: Mapping[str, Any],
    n_eq_total: int,
) -> list[str]:
    """Scan modern store once read-only to find first session ISO date per equity slot."""
    first_day: dict[int, int] = {}
    orig_sessions = np.asarray(manifest["sessions"], dtype=np.int64).reshape(-1, 4)
    for cid, cmeta in enumerate(manifest.get("chunks", [])):
        aid_p = modern_store_dir / cmeta["dir"] / "asset_ids.npy"
        if not aid_p.is_file():
            continue
        raw_aids = np.load(aid_p, mmap_mode="r")
        aids = (
            np.zeros(int(raw_aids.shape[0]), dtype=np.int64)
            if (raw_aids.ndim == 2 and raw_aids.shape[1] == 0)
            else raw_aids.reshape(-1)
        )
        s_idx = np.flatnonzero(orig_sessions[:, 0] == cid)
        if s_idx.size == 0 or aids.size == 0:
            continue
        s_ends = orig_sessions[s_idx, 2]
        s_days = orig_sessions[s_idx, 3]
        uniq_a, first_pos = np.unique(aids, return_index=True)
        sess_pos = np.searchsorted(s_ends, first_pos, side="right")
        for aid_v, sp in zip(uniq_a.tolist(), sess_pos.tolist(), strict=True):
            if 0 <= aid_v < n_eq_total and aid_v not in first_day:
                first_day[aid_v] = int(s_days[sp])
    return [
        _epoch_day_to_iso(first_day[i]) if i in first_day else UNKNOWN_LISTING_DATE_TOKEN
        for i in range(n_eq_total)
    ]


def resolve_store_asset_id_to_grid_slot(
    store_asset_ids: np.ndarray | Sequence[int],
    splits_meta: Mapping[str, Any],
) -> np.ndarray:
    """Map store `asset_ids` cleanly to dense grid/CSR slots `[0 .. n_unified - 1]` (P0-2).

    On shifted legacy stores (`crypto_id_offset > n_equity_tickers`), gap IDs `[n_eq, offset)`
    and out-of-range IDs map strictly to `-1` (never returned unchanged to collide with crypto!).
    """
    aids = np.asarray(store_asset_ids, dtype=np.int64)
    n_eq = int(splits_meta.get("n_equity_tickers", 0))
    n_cry = int(splits_meta.get("n_crypto_tickers", 0))
    offset = int(splits_meta.get("crypto_id_offset", n_eq))
    if offset == n_eq:
        return aids.copy()
    out = np.full(aids.shape, -1, dtype=np.int64)
    is_eq = (aids >= 0) & (aids < n_eq)
    out[is_eq] = aids[is_eq]
    if n_cry > 0:
        is_cry = (aids >= offset) & (aids < offset + n_cry)
        out[is_cry] = n_eq + (aids[is_cry] - offset)
    return out


def build_canonical_merge_registry(
    market: str,
    eq_tickers: Sequence[str],
    crypto_symbols: Sequence[str],
    *,
    perp_only_symbols: set[str] | frozenset[str] = frozenset(),
    eq_listing_dates_iso: Sequence[str] | None = None,
    crypto_listing_dates_iso: Sequence[str] | None = None,
) -> tuple[AssetRegistryV15, list[int], list[int]]:
    """Build canonical `AssetRegistryV15` shared identically with full-dataset auditor (P0-1)."""
    perp_u = {str(s).strip().upper() for s in perp_only_symbols}
    reg = AssetRegistryV15()
    eq_uids: list[int] = []
    cry_uids: list[int] = []
    n_eq = len(eq_tickers)

    for idx, tk in enumerate(eq_tickers):
        d_iso = (
            eq_listing_dates_iso[idx]
            if (eq_listing_dates_iso is not None and idx < len(eq_listing_dates_iso))
            else UNKNOWN_LISTING_DATE_TOKEN
        )
        desc = build_equity_asset_descriptor(
            market,
            str(tk),
            listing_date_iso=d_iso,
            legacy_asset_id=idx,
        )
        try:
            rec = reg.register(desc)
        except AssetUidCollisionError as exc:
            raise AssetIdCollisionError(str(exc)) from exc
        eq_uids.append(rec.asset_uid)

    for idx, sym_raw in enumerate(crypto_symbols):
        sym_u = str(sym_raw).strip().upper()
        d_iso = (
            crypto_listing_dates_iso[idx]
            if (crypto_listing_dates_iso is not None and idx < len(crypto_listing_dates_iso))
            else UNKNOWN_LISTING_DATE_TOKEN
        )
        desc = build_crypto_asset_descriptor(
            sym_u,
            listing_date_iso=d_iso,
            is_perp_only=(sym_u in perp_u),
            legacy_asset_id=n_eq + idx,
        )
        try:
            rec = reg.register(desc)
        except AssetUidCollisionError as exc:
            raise AssetIdCollisionError(str(exc)) from exc
        cry_uids.append(rec.asset_uid)

    return reg, eq_uids, cry_uids


def compute_canonical_asset_uids_for_merge(
    market: str,
    eq_tickers: Sequence[str],
    crypto_symbols: Sequence[str],
    *,
    perp_only_symbols: set[str] | frozenset[str] = frozenset(),
    eq_listing_dates_iso: Sequence[str] | None = None,
    crypto_listing_dates_iso: Sequence[str] | None = None,
) -> tuple[list[int], list[int]]:
    """Compute collision-free V15 62-bit BLAKE2b(digest_size=8) `asset_uid`s via canonical keys."""
    _, eq_uids, cry_uids = build_canonical_merge_registry(
        market,
        eq_tickers,
        crypto_symbols,
        perp_only_symbols=perp_only_symbols,
        eq_listing_dates_iso=eq_listing_dates_iso,
        crypto_listing_dates_iso=crypto_listing_dates_iso,
    )
    return eq_uids, cry_uids


DEFAULT_BINANCE_VISION = _STATE / "external_v13" / "binance_vision"
DEFAULT_BINANCE_DERIVS = _STATE / "external_v14" / "binance_derivs"
DEFAULT_V11_DAILY = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "precios_multiresolucion"
    / "1d"
    / "all_days.parquet"
)
DEFAULT_V11_MANIFEST = _STATE / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
DEFAULT_V11_FUNDING = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "derivados"
    / "funding_rate_pre2024.parquet"
)


@contextlib.contextmanager
def _exclusive_merge_lock(target_dir: Path, scope: str) -> Iterator[None]:
    """Acquire process-exclusive POSIX flock at a TMPDIR-independent path (7A-P0-1).

    Stored as a sibling dotfile next to the canonical resolved `target_dir` so two processes
    with different `TMPDIR` roots (or mount namespaces sharing the data volume) ALWAYS lock
    the EXACT same inode!
    """
    resolved = target_dir.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_path = resolved.parent / f".{resolved.name}.{scope}.v15_merge.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _validate_exact_fm8_market(val: Any, label: str) -> str:
    """Enforce exact canonical FM-8 market string without surrounding whitespace (7A-P0-2)."""
    if not isinstance(val, str) or val != val.strip() or val.upper() not in ("US", "CN"):
        raise ValueError(
            f"FM-8 invalid {label}={val!r}: expected exact 'US' or 'CN' with no whitespace "
            "(7A-P0-2)"
        )
    return val.upper()


def _arrays_bit_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare arrays with exact 0-bit float equality (distinguishing -0.0/+0.0 & NaN, 9A-P2-2)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        a_c = np.ascontiguousarray(a)
        b_c = np.ascontiguousarray(b)
        if a_c.dtype == np.float32:
            return bool(np.array_equal(a_c.view(np.uint32), b_c.view(np.uint32)))
        if a_c.dtype == np.float64:
            return bool(np.array_equal(a_c.view(np.uint64), b_c.view(np.uint64)))
        if a_c.dtype == np.float16:
            return bool(np.array_equal(a_c.view(np.uint16), b_c.view(np.uint16)))
    return bool(np.array_equal(a, b, equal_nan=True))


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=indent, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _tickers_sha256(tickers: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps([str(t) for t in tickers]).encode("utf-8")).hexdigest()


def _write_int64_column(
    chunk_dir: Path, key: str, values: np.ndarray
) -> tuple[dict[str, Any], str]:
    """Write a 1D int64 asset column .npy matching SessionStore schema."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.int64).reshape(-1))
    out_p = chunk_dir / f"{key}.npy"
    tmp_p = chunk_dir / f"{key}.{os.getpid()}.tmp.npy"
    np.save(tmp_p, arr)
    os.replace(tmp_p, out_p)
    km = {
        "kind": "asset",
        "dtype": arr.dtype.str,
        "trailing_shape": [],
        "width": 1,
        "support": "all",
    }
    return km, sha256_file(out_p)


def _write_empty_bool_column(chunk_dir: Path, key: str, n_rows: int) -> tuple[dict[str, Any], str]:
    """Write a 0-column empty bool .npy (128 bytes) matching SessionStore support=[] semantics."""
    arr = np.zeros((int(n_rows), 0), dtype=np.bool_)
    out_p = chunk_dir / f"{key}.npy"
    tmp_p = chunk_dir / f"{key}.{os.getpid()}.tmp.npy"
    np.save(tmp_p, arr)
    os.replace(tmp_p, out_p)
    km = {
        "kind": "asset",
        "dtype": arr.dtype.str,
        "trailing_shape": [],
        "width": 1,
        "support": [],
    }
    return km, sha256_file(out_p)


def _build_crypto_session_rows(
    *,
    eq_sess: Mapping[str, Any],
    cmeta_keys: Mapping[str, Any],
    pidx: int,
    n_eq_total: int,
    base: Mapping[str, np.ndarray],
    crypto_id_offset: int | None = None,
    crypto_asset_uids: np.ndarray | None = None,
    next_epoch_aligned: bool = True,
) -> dict[str, torch.Tensor] | None:
    """Build crypto-only row tensors matching ``eq_sess`` keys & broadcast columns exactly."""
    traded = np.asarray(base["traded_mask"][pidx], dtype=bool)
    c_act = np.nonzero(traded)[0]
    n_c = int(c_act.size)
    if n_c == 0:
        return None
    eff_offset = int(n_eq_total) if crypto_id_offset is None else int(crypto_id_offset)
    if eff_offset < int(n_eq_total):
        raise AssetIdCollisionError(
            f"crypto_id_offset={eff_offset} < n_eq_total={n_eq_total} collides with equity IDs"
        )

    phys_dim = int(eq_sess["physics_v4"].shape[-1])
    px_dim = int(eq_sess["prices"].shape[-1])
    fd_dim = int(eq_sess["fundamentals"].shape[-1])
    mc_dim = int(eq_sess["macro"].shape[-1])
    nw_dim = int(eq_sess["news"].shape[-1])
    ch_dim = int(eq_sess["charts"].shape[-1])
    exp_dim = int(eq_sess["exposures"].shape[-1])
    rmt_dim = int(eq_sess["rmt_loadings"].shape[-1])

    # Prices [n_c, px_dim]
    bp = np.asarray(base["base_prices"][pidx, c_act], dtype=np.float32)
    px = np.zeros((n_c, px_dim), dtype=np.float32)
    px_k = min(px_dim, int(bp.shape[-1]))
    px[:, :px_k] = bp[:, :px_k]

    # Macro [n_c, mc_dim]: verbatim broadcast copy from equity session row 0
    eq_mc = eq_sess["macro"].detach().cpu().numpy()
    mc = np.repeat(eq_mc[0:1, :mc_dim], n_c, axis=0).astype(np.float32)

    # Physics [n_c, phys_dim]: 80-dim crypto physics + verbatim equity session broadcast cols >= 80
    phys = np.zeros((n_c, phys_dim), dtype=np.float32)
    d2_s = np.asarray(base["d2_asset_31"][pidx, c_act], dtype=np.float32)
    v2_s = np.asarray(base["v2_full_33"][pidx, c_act], dtype=np.float32)
    np_s = np.asarray(base["noise_purity_16"][pidx, c_act], dtype=np.float32)
    core_80 = np.concatenate((d2_s, v2_s, np_s), axis=-1)
    p_k = min(phys_dim, int(core_80.shape[-1]))
    phys[:, :p_k] = core_80[:, :p_k]

    eq_phys = eq_sess["physics_v4"].detach().cpu().numpy()
    bcast_cols = cmeta_keys.get("physics_v4", {}).get("broadcast_cols") or []
    for col in bcast_cols:
        c_i = int(col)
        if p_k <= c_i < phys_dim:
            phys[:, c_i] = eq_phys[0, c_i]

    # Exposures & RMT loadings
    exp_src = np.asarray(base["exposures"][pidx, c_act], dtype=np.float32)
    exp_s = np.zeros((n_c, exp_dim), dtype=np.float32)
    exp_s[:, : min(exp_dim, exp_src.shape[-1])] = exp_src[:, : min(exp_dim, exp_src.shape[-1])]

    rmt_src = np.asarray(base["rmt_loadings"][pidx, c_act], dtype=np.float32)
    rmt_s = np.zeros((n_c, rmt_dim), dtype=np.float32)
    rmt_s[:, : min(rmt_dim, rmt_src.shape[-1])] = rmt_src[:, : min(rmt_dim, rmt_src.shape[-1])]

    # Targets & causal masks (8A-P0-3: require exact consecutive next-session epoch parity!)
    if next_epoch_aligned:
        y_row = np.asarray(base["target_y"][pidx, c_act], dtype=np.float32)
        tv = np.asarray(base["target_valid_mask"][pidx, c_act], dtype=bool) & np.isfinite(y_row)
    else:
        y_row = np.zeros(n_c, dtype=np.float32)
        tv = np.zeros(n_c, dtype=bool)
    y6 = np.zeros((n_c, int(eq_sess["target_returns"].shape[-1])), dtype=np.float32)
    y6[:, 0] = np.where(tv, y_row, np.float32(0.0)).astype(np.float32)
    h6 = np.zeros((n_c, int(eq_sess["horizon_mask"].shape[-1])), dtype=np.float32)
    h6[:, 0] = tv.astype(np.float32)

    mm_dtype = eq_sess["modality_mask"].dtype
    mm_t = torch.from_numpy(np.asarray(base["mod_mask"][pidx, c_act], dtype=bool)).to(
        dtype=mm_dtype
    )

    out: dict[str, torch.Tensor] = {
        "asset_ids": torch.from_numpy((eff_offset + c_act).astype(np.int64)),
        "prices": torch.from_numpy(px),
        "fundamentals": torch.zeros((n_c, fd_dim), dtype=torch.float32),
        "macro": torch.from_numpy(mc),
        "news": torch.zeros((n_c, nw_dim), dtype=torch.float32),
        "charts": torch.zeros((n_c, ch_dim), dtype=torch.float32),
        "physics_v4": torch.from_numpy(phys),
        "exposures": torch.from_numpy(exp_s),
        "rmt_loadings": torch.from_numpy(rmt_s),
        "modality_mask": mm_t,
        "modality_age": torch.ones(
            (n_c, int(eq_sess["modality_age"].shape[-1])), dtype=torch.float32
        ),
        "realized_vol": torch.from_numpy(
            np.asarray(base["realized_vol"][pidx, c_act], dtype=np.float32)
        ),
        "adv_usd": torch.from_numpy(np.asarray(base["adv_usd"][pidx, c_act], dtype=np.float32)),
        "target_returns": torch.from_numpy(y6),
        "horizon_mask": torch.from_numpy(h6),
        "target_valid_mask": torch.from_numpy(tv.astype(bool)),
        "price_raw": torch.from_numpy(np.asarray(base["price_raw"][pidx, c_act], dtype=np.float32)),
        "vol_raw": torch.from_numpy(np.asarray(base["vol_raw"][pidx, c_act], dtype=np.float32)),
        "dollar_vol_raw": torch.from_numpy(
            np.asarray(base["dollar_vol_raw"][pidx, c_act], dtype=np.float32)
        ),
        "is_investable_liq": torch.from_numpy(
            np.asarray(base["is_investable_liq"][pidx, c_act], dtype=bool)
        ),
        "is_microcap_spike_flag": torch.from_numpy(
            np.asarray(base["is_microcap_spike_flag"][pidx, c_act], dtype=bool)
        ),
        "is_crypto": torch.ones((n_c,), dtype=torch.bool),
    }
    def _build_ctx_tensor(eq_ctx_t: torch.Tensor, ctx_key: str) -> torch.Tensor:
        ctx_dim = int(eq_ctx_t.shape[-1])
        eq_ctx = eq_ctx_t.detach().cpu().numpy()
        ctx = np.zeros((n_c, ctx_dim), dtype=np.float32)
        # 8A-P1-1: Write non-broadcast exposure slots FIRST, then apply ALL declared broadcast
        # columns LAST so declared broadcast cols >= 4 are NEVER overwritten by crypto exposures!
        rem_start = min(4, ctx_dim)
        rem_k = min(ctx_dim - rem_start, exp_s.shape[-1])
        if rem_k > 0:
            ctx[:, rem_start : rem_start + rem_k] = exp_s[:, :rem_k]
        ctx_bc = cmeta_keys.get(ctx_key, {}).get("broadcast_cols") or [0, 1, 2, 3]
        for col in ctx_bc:
            ci = int(col)
            if 0 <= ci < ctx_dim:
                ctx[:, ci] = eq_ctx[0, ci]
        return torch.from_numpy(ctx)

    if "high_snr_context" in eq_sess:
        out["high_snr_context"] = _build_ctx_tensor(eq_sess["high_snr_context"], "high_snr_context")
    if "context" in eq_sess:
        # 7A-P1-2 + 8A-P1-1: ALWAYS build `context` from `eq_sess["context"]` & its own
        # broadcast_cols so distinct `context` vs `high_snr_context` values are preserved!
        out["context"] = _build_ctx_tensor(eq_sess["context"], "context")
    if "modality_present" in eq_sess:
        out["modality_present"] = mm_t.clone()
    if crypto_asset_uids is not None:
        out["asset_uid"] = torch.from_numpy(np.asarray(crypto_asset_uids[c_act], dtype=np.int64))
    if "asset_uids" in eq_sess and crypto_asset_uids is not None:
        out["asset_uids"] = torch.from_numpy(np.asarray(crypto_asset_uids[c_act], dtype=np.int64))
    return out


def merge_crypto_into_modern_store(
    modern_store_dir: Path | str,
    *,
    panel: UnifiedCryptoPanel,
    base_tensors: Mapping[str, np.ndarray],
    eq_tickers: Sequence[str],
    market: str = "US",
    century_store_dir: Path | str | None = None,
    crypto_id_offset: int | None = None,
    allow_auto_offset: bool = False,
    registry_output_path: Path | str | None = None,
    crypto_listing_dates_iso: Mapping[str, str] | Sequence[str] | None = None,
    crypto_store_dir: Path | str | None = None,
    crypto_tickers_path: Path | str | None = None,
    defer_commit: bool = False,
    prune_old_generations: bool = False,
    _lock_held: bool = False,
) -> dict[str, Any]:
    """Atomically merge crypto rows into ``store/{MKT}/modern`` 1 chunk at a time (~450 MiB peak).

    P0-1 + P0-2 + 2A-P1-3 + 7A-P0-1 + 7A-P0-2 Architecture:
      * Acquires an exclusive POSIX flock across the entire merge+publish+rollback lifecycle.
      * Validates exact FM-8 market parity (`panel.market == market == store.meta["market"]`).
      * ALWAYS writes EVERY chunk (both equity-only and crypto-active) into a brand-new immutable
        deterministic content-derived generation dir (`{cdir}__g{sha12}`) and NEVER overwrites
        or deletes pre-existing committed generation dirs or live chunk files!
    """
    root = refuse_sealed_path(modern_store_dir)
    mkt_u = _validate_exact_fm8_market(market, "target market")
    panel_mkt = _validate_exact_fm8_market(panel.market, "panel.market")
    if panel_mkt != mkt_u:
        raise ValueError(
            f"FM-8 market mismatch: panel.market={panel.market!r} != target market={market!r} "
            "(7A-P0-2)"
        )
    if not _lock_held:
        # 7A-P0-1: Use ONE canonical TMPDIR-independent lock key from `modern_dir.resolve()`
        # shared by BOTH merge_crypto_into_modern_store AND merge_crypto_into_market_v14!
        with _exclusive_merge_lock(root, "modern_store"):
            return merge_crypto_into_modern_store(
                modern_store_dir,
                panel=panel,
                base_tensors=base_tensors,
                eq_tickers=eq_tickers,
                market=market,
                century_store_dir=century_store_dir,
                crypto_id_offset=crypto_id_offset,
                allow_auto_offset=allow_auto_offset,
                registry_output_path=registry_output_path,
                crypto_listing_dates_iso=crypto_listing_dates_iso,
                crypto_store_dir=crypto_store_dir,
                crypto_tickers_path=crypto_tickers_path,
                defer_commit=defer_commit,
                prune_old_generations=prune_old_generations,
                _lock_held=True,
            )
    man_p = root / "manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    meta = dict(manifest.get("meta") or {})
    raw_store_mkt = meta.get("market")
    if (
        not isinstance(raw_store_mkt, str)
        or raw_store_mkt != raw_store_mkt.strip()
        or raw_store_mkt.upper() != mkt_u
    ):
        raise ValueError(
            f"FM-8 market mismatch: store meta market={raw_store_mkt!r} != target market={mkt_u!r} "
            "(7A-P0-2)"
        )
    meta["market"] = mkt_u
    if meta.get("crypto_unified_merged"):
        raise RuntimeError(f"store already crypto-merged (idempotency guard): {root}")
    live_chunk_dirs = {str(cm["dir"]) for cm in manifest.get("chunks") or []}

    n_eq_total = len(eq_tickers)
    # P0-2 fail-closed: NEVER write non-dense shifted store asset_ids outside [0..n_eq+n_crypto-1]
    if allow_auto_offset or (crypto_id_offset is not None and int(crypto_id_offset) != n_eq_total):
        raise ValueError(
            "Non-dense shifted store asset_ids (crypto_id_offset != n_eq_total or "
            "allow_auto_offset=True) are forbidden (P0-2): SessionStore/FeatureBlock readers "
            "(dataset_v13.py) index dense [0 .. n_eq + n_crypto - 1] grid slots directly. "
            "Use dense grid-aligned slots paired with the permanent 62-bit `asset_uid` column."
        )

    store = SessionStore(root, max_open_chunks=2)
    orig_sessions = np.asarray(manifest["sessions"], dtype=np.int64).reshape(-1, 4)
    assert_pre2024_days(orig_sessions[:, 3], f"merge store {root}")
    day_to_pidx = {int(d): i for i, d in enumerate(panel.session_epochs.tolist())}

    cen_ids = inspect_century_asset_ids(century_store_dir)
    dense_overlap = tuple(sorted(set(range(n_eq_total, n_eq_total + len(panel.symbols))) & cen_ids))
    eff_crypto_offset = n_eq_total
    prevented_collisions = dense_overlap

    perp_only = detect_panel_perp_only_symbols(panel)
    eq_listing_dates = _extract_store_equity_listing_dates(root, manifest, n_eq_total)
    cry_listing_dates = _resolve_canonical_crypto_listing_dates(
        panel,
        traded_mask=base_tensors.get("traded_mask"),
        crypto_listing_dates_iso=crypto_listing_dates_iso,
        crypto_store_dir=crypto_store_dir,
        crypto_tickers_path=crypto_tickers_path,
    )
    registry, eq_uids, cry_uids = build_canonical_merge_registry(
        market,
        eq_tickers,
        panel.symbols,
        perp_only_symbols=perp_only,
        eq_listing_dates_iso=eq_listing_dates,
        crypto_listing_dates_iso=cry_listing_dates,
    )
    eq_uids_np = np.asarray(eq_uids, dtype=np.int64)
    cry_uids_np = np.asarray(cry_uids, dtype=np.int64)
    reg_target_path: Path | None = (
        Path(registry_output_path) if registry_output_path is not None else None
    )
    reg_saved_path: str | None = str(reg_target_path) if reg_target_path is not None else None

    new_chunks: list[dict[str, Any]] = []
    new_sessions: list[list[int]] = []
    n_chunks_untouched = 0
    n_chunks_merged = 0
    total_crypto_rows = 0
    total_equity_rows = 0

    # Transactional MVCC / snapshot-isolated rollback tracking (2A-P1-3 + 6A-P2-1):
    # Merged chunks are written to brand-new immutable, deterministic content-derived
    # generation directories (`{cdir}__g{sha12}`) leaving EVERY live old chunk directory
    # 100% UNTOUCHED for active lazy-opening SessionStore readers!
    created_chunk_dirs: list[Path] = []
    obsolete_old_chunk_dirs: list[Path] = []
    untouched_added_files: list[Path] = []
    untouched_overwritten_backups: list[tuple[Path, Path]] = []
    active_stage_roots: list[Path] = []
    staged_tmp_files: list[Path] = []

    def _rollback_local_modern() -> None:
        for new_cdir in reversed(created_chunk_dirs):
            if new_cdir.exists():
                shutil.rmtree(new_cdir)
        for orig_f, bak_f in reversed(untouched_overwritten_backups):
            if bak_f.exists():
                os.replace(bak_f, orig_f)
        for added_f in untouched_added_files:
            if added_f.exists():
                added_f.unlink()
        for sr in active_stage_roots:
            if sr.exists():
                shutil.rmtree(sr)
        for tf in staged_tmp_files:
            if tf.exists():
                tf.unlink()

    committed_local = False
    try:
        for cid, cmeta in enumerate(manifest["chunks"]):
            cdir = root / cmeta["dir"]
            s_indices = np.flatnonzero(orig_sessions[:, 0] == cid)
            if s_indices.size == 0:
                new_chunks.append(cmeta)
                continue

            # Check if any session in this chunk has active crypto rows
            has_crypto = False
            for si in s_indices.tolist():
                pidx = day_to_pidx.get(int(orig_sessions[si, 3]), -1)
                if pidx >= 0 and bool(base_tensors["traded_mask"][pidx].any()):
                    has_crypto = True
                    break

            if not has_crypto:
                # 2A-P1-3 MVCC + 7A-P0-1: Copy/hardlink equity-only chunk into its own brand-new
                # immutable generation directory (NEVER mutating live `cdir` in place!)
                stage_u = root / f".stage_untouched_{cid:05d}_{os.getpid()}"
                if stage_u.exists():
                    shutil.rmtree(stage_u)
                stage_u.mkdir(parents=True)
                active_stage_roots.append(stage_u)
                for src_f in sorted(cdir.iterdir()):
                    if not src_f.is_file():
                        continue
                    if src_f.name in ("is_crypto.npy", "asset_uid.npy") or src_f.name.startswith(
                        "."
                    ):
                        continue
                    dst_f = stage_u / src_f.name
                    try:
                        os.link(src_f, dst_f)
                    except OSError:
                        shutil.copy2(src_f, dst_f)
                km_ic, sha_ic = _write_empty_bool_column(stage_u, "is_crypto", int(cmeta["n_rows"]))
                raw_ca = np.load(cdir / "asset_ids.npy", mmap_mode="r")
                chunk_aids = (
                    np.zeros(int(raw_ca.shape[0]), dtype=np.int64)
                    if (raw_ca.ndim == 2 and raw_ca.shape[1] == 0)
                    else raw_ca.reshape(-1).astype(np.int64)
                )
                # 9A-P0-5: Reject negative or out-of-range equity IDs BEFORE indexing eq_uids_np!
                if chunk_aids.size > 0 and (
                    int(chunk_aids.min()) < 0 or int(chunk_aids.max()) >= n_eq_total
                ):
                    raise ValueError(
                        f"untouched chunk {cid} has out-of-range equity asset_id outside "
                        f"[0, {n_eq_total}) (min={int(chunk_aids.min())}, "
                        f"max={int(chunk_aids.max())}) (9A-P0-5)"
                    )
                chunk_uids = eq_uids_np[chunk_aids]
                km_uid, sha_uid = _write_int64_column(stage_u, "asset_uid", chunk_uids)
                cmeta_new = dict(cmeta)
                cmeta_new["keys"] = dict(cmeta["keys"])
                cmeta_new["keys"]["is_crypto"] = km_ic
                cmeta_new["keys"]["asset_uid"] = km_uid
                cmeta_new["sha256"] = dict(cmeta["sha256"])
                cmeta_new["sha256"]["is_crypto.npy"] = sha_ic
                cmeta_new["sha256"]["asset_uid.npy"] = sha_uid
                ch_sessions_u = [
                    [
                        cid,
                        int(orig_sessions[si, 1]),
                        int(orig_sessions[si, 2]),
                        int(orig_sessions[si, 3]),
                    ]
                    for si in s_indices.tolist()
                ]
                chunk_sig_u = hashlib.sha256(
                    json.dumps(
                        {"sha256": cmeta_new["sha256"], "sessions": ch_sessions_u},
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()[:12]
                new_chunk_name_u = f"{cmeta['dir']}__g{chunk_sig_u}"
                new_chunk_dir_u = root / new_chunk_name_u
                if new_chunk_dir_u.exists():
                    if new_chunk_name_u in live_chunk_dirs:
                        raise RuntimeError(
                            f"refusing to overwrite pre-existing committed generation dir "
                            f"{new_chunk_dir_u} (7A-P0-1)"
                        )
                    # 8A-P1-10: Unreferenced orphan from interrupted merge; reclaim under lock!
                    shutil.rmtree(new_chunk_dir_u)
                os.replace(stage_u, new_chunk_dir_u)
                created_chunk_dirs.append(new_chunk_dir_u)
                active_stage_roots.remove(stage_u)
                obsolete_old_chunk_dirs.append(cdir)
                cmeta_new["dir"] = new_chunk_name_u
                new_chunks.append(cmeta_new)
                for row_s in ch_sessions_u:
                    new_sessions.append(row_s)
                    total_equity_rows += int(row_s[2] - row_s[1])
                n_chunks_untouched += 1
                continue

            # Stage merged chunk in isolated temporary writer
            stage_root = root / f".stage_chunk_{cid:05d}_{os.getpid()}"
            if stage_root.exists():
                shutil.rmtree(stage_root)
            active_stage_roots.append(stage_root)
            writer = SessionStoreWriter(stage_root, chunk_rows=10**9, dedup_broadcast=True)
            eq_snapshots: list[tuple[int, dict[str, Any]]] = []
            cmeta_keys = cmeta["keys"]
            for si in s_indices.tolist():
                eq_sess = store.get(si)
                n_eq_s = int(eq_sess["asset_ids"].shape[0])
                total_equity_rows += n_eq_s
                eq_slot_np = eq_sess["asset_ids"].detach().cpu().numpy().astype(np.int64)
                # 9A-P0-5: Reject negative or out-of-range equity IDs BEFORE indexing eq_uids_np!
                if eq_slot_np.size > 0 and (
                    int(eq_slot_np.min()) < 0 or int(eq_slot_np.max()) >= n_eq_total
                ):
                    raise ValueError(
                        f"active chunk {cid} session {si} has out-of-range equity asset_id "
                        f"outside [0, {n_eq_total}) (min={int(eq_slot_np.min())}, "
                        f"max={int(eq_slot_np.max())}) (9A-P0-5)"
                    )
                eq_uid_t = torch.from_numpy(eq_uids_np[eq_slot_np])
                pidx = day_to_pidx.get(int(orig_sessions[si, 3]), -1)
                next_epoch_aligned = False
                if (
                    pidx >= 0
                    and si + 1 < int(orig_sessions.shape[0])
                    and pidx + 1 < int(panel.session_epochs.size)
                ):
                    next_epoch_aligned = int(orig_sessions[si + 1, 3]) == int(
                        panel.session_epochs[pidx + 1]
                    )
                c_rows = (
                    _build_crypto_session_rows(
                        eq_sess=eq_sess,
                        cmeta_keys=cmeta_keys,
                        pidx=pidx,
                        n_eq_total=n_eq_total,
                        base=base_tensors,
                        crypto_id_offset=eff_crypto_offset,
                        crypto_asset_uids=cry_uids_np,
                        next_epoch_aligned=next_epoch_aligned,
                    )
                    if pidx >= 0
                    else None
                )
                merged_sess: dict[str, Any] = {}
                if c_rows is None:
                    for k, v in eq_sess.items():
                        merged_sess[k] = v
                    merged_sess["is_crypto"] = torch.zeros((n_eq_s,), dtype=torch.bool)
                    merged_sess["asset_uid"] = eq_uid_t
                else:
                    n_c_s = int(c_rows["asset_ids"].shape[0])
                    total_crypto_rows += n_c_s
                    for k, v in eq_sess.items():
                        if k == "day_int" or not isinstance(v, torch.Tensor):
                            merged_sess[k] = v
                        elif k in c_rows:
                            merged_sess[k] = torch.cat((v, c_rows[k].to(dtype=v.dtype)), dim=0)
                        else:
                            pad_shape = (n_c_s, *v.shape[1:])
                            merged_sess[k] = torch.cat(
                                (v, torch.zeros(pad_shape, dtype=v.dtype)), dim=0
                            )
                    merged_sess["is_crypto"] = torch.cat(
                        (
                            torch.zeros((n_eq_s,), dtype=torch.bool),
                            torch.ones((n_c_s,), dtype=torch.bool),
                        ),
                        dim=0,
                    )
                    merged_sess["asset_uid"] = torch.cat((eq_uid_t, c_rows["asset_uid"]), dim=0)
                eq_snapshots.append((n_eq_s, eq_sess))
                writer.append(merged_sess)

            stage_man = writer.close()
            if len(stage_man["chunks"]) != 1:
                raise RuntimeError(f"expected single staged chunk for cid={cid}")

            # Verify bit-exact 0.0 equity mutation BEFORE swapping chunk!
            stage_store = SessionStore(stage_root, max_open_chunks=1)
            stage_store.verify_files()
            for local_i, (n_eq_s, orig_s) in enumerate(eq_snapshots):
                chk_s = stage_store.get(local_i)
                ic_arr = chk_s["is_crypto"].numpy()
                if bool(ic_arr[:n_eq_s].any()) or not bool(ic_arr[n_eq_s:].all()):
                    raise RuntimeError(f"is_crypto mask corruption in staged chunk {cid}")
                for k, orig_v in orig_s.items():
                    if k == "day_int" or not isinstance(orig_v, torch.Tensor):
                        continue
                    if not _arrays_bit_equal(orig_v.numpy(), chk_s[k][:n_eq_s].numpy()):
                        raise RuntimeError(
                            f"equity mutation detected on key={k!r} in chunk {cid} "
                            f"session {local_i}"
                        )

            # Publish staged chunk into brand-new deterministic content-derived generation dir
            # (2A-P1-3 MVCC + 6A-P2-1 reproducible SHA-256 + 7A-P0-1 protect committed gens):
            stage_chunk_dir = stage_root / stage_man["chunks"][0]["dir"]
            chunk_sig = hashlib.sha256(
                json.dumps(
                    {
                        "sha256": stage_man["chunks"][0]["sha256"],
                        "sessions": stage_man["sessions"],
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
            new_chunk_name = f"{cmeta['dir']}__g{chunk_sig}"
            new_chunk_dir = root / new_chunk_name
            if new_chunk_dir.exists():
                if new_chunk_name in live_chunk_dirs:
                    raise RuntimeError(
                        f"refusing to overwrite pre-existing committed generation dir "
                        f"{new_chunk_dir} (7A-P0-1)"
                    )
                # 8A-P1-10: Unreferenced orphan from interrupted merge; reclaim under lock!
                shutil.rmtree(new_chunk_dir)
            os.replace(stage_chunk_dir, new_chunk_dir)
            created_chunk_dirs.append(new_chunk_dir)
            obsolete_old_chunk_dirs.append(cdir)
            shutil.rmtree(stage_root)
            active_stage_roots.remove(stage_root)

            ch_entry = dict(stage_man["chunks"][0])
            ch_entry["dir"] = new_chunk_name
            new_chunks.append(ch_entry)
            for s_row in stage_man["sessions"]:
                new_sessions.append([cid, int(s_row[1]), int(s_row[2]), int(s_row[3])])
            n_chunks_merged += 1

        # Stage manifest & registry metadata (2A-P1-3: NEVER published before all chunks succeed!)
        unified_tickers = [str(t) for t in eq_tickers] + list(panel.symbols)
        unified_uids = eq_uids + cry_uids
        splits_meta = dict(meta.get("splits_meta") or {})
        splits_meta["tickers"] = unified_tickers
        splits_meta["n_equity_tickers"] = n_eq_total
        splits_meta["n_crypto_tickers"] = len(panel.symbols)
        splits_meta["crypto_id_offset"] = int(eff_crypto_offset)
        splits_meta["dense_grid_slots_aligned"] = True
        splits_meta["identity_join_key"] = "asset_uid"
        splits_meta["n_century_legacy_id_overlaps"] = len(dense_overlap)
        splits_meta["n_century_id_collisions_prevented"] = len(prevented_collisions)
        splits_meta["asset_uids"] = unified_uids
        splits_meta["crypto_asset_uids"] = cry_uids
        splits_meta["um_perp_only_symbols"] = sorted(perp_only)
        splits_meta["equity_asset_uids_sha256"] = hashlib.sha256(
            json.dumps(eq_uids).encode("utf-8")
        ).hexdigest()
        if reg_saved_path is not None:
            splits_meta["asset_descriptor_registry_path"] = reg_saved_path
        meta["splits_meta"] = splits_meta
        meta["crypto_unified_merged"] = True
        meta["crypto_unified_meta"] = dict(panel.metadata)
        meta["crypto_unified_rows"] = int(total_crypto_rows)

        new_manifest = dict(manifest)
        new_manifest["n_sessions"] = len(new_sessions)
        new_manifest["n_rows"] = int(sum(int(c["n_rows"]) for c in new_chunks))
        new_manifest["meta"] = meta
        new_manifest["chunks"] = new_chunks
        new_manifest["sessions"] = new_sessions

        # Stage registry & manifest temp files AFTER all chunks succeed
        reg_tmp_p: Path | None = None
        if reg_target_path is not None:
            reg_target_path.parent.mkdir(parents=True, exist_ok=True)
            reg_tmp_p = reg_target_path.with_name(f"{reg_target_path.name}.{os.getpid()}.tmp")
            registry.save_json(reg_tmp_p)
            staged_tmp_files.append(reg_tmp_p)
        man_tmp_p = man_p.with_name(f"{man_p.name}.{os.getpid()}.tmp")
        man_tmp_p.write_text(json.dumps(new_manifest, sort_keys=True), encoding="utf-8")
        staged_tmp_files.append(man_tmp_p)

        staged_commits: dict[str, tuple[Path, Path]] = {"manifest": (man_tmp_p, man_p)}
        if reg_tmp_p is not None and reg_target_path is not None:
            staged_commits["registry"] = (reg_tmp_p, reg_target_path)

        if not defer_commit:
            reg_orig_bytes: bytes | None = None
            reg_existed = False
            if "registry" in staged_commits:
                _, reg_dst = staged_commits["registry"]
                reg_existed = reg_dst.is_file()
                if reg_existed:
                    reg_orig_bytes = reg_dst.read_bytes()
                os.replace(*staged_commits["registry"])
            try:
                os.replace(*staged_commits["manifest"])
            except Exception:
                if "registry" in staged_commits:
                    _, reg_dst = staged_commits["registry"]
                    if reg_existed and reg_orig_bytes is not None:
                        reg_dst.write_bytes(reg_orig_bytes)
                    elif reg_dst.exists():
                        reg_dst.unlink()
                raise
            committed_local = True
    except Exception:
        if not committed_local:
            _rollback_local_modern()
        raise

    if committed_local:
        for _, bak_f in untouched_overwritten_backups:
            if bak_f.exists():
                try:
                    bak_f.unlink()
                except OSError:
                    pass
        if prune_old_generations:
            for old_cdir in obsolete_old_chunk_dirs:
                if old_cdir.exists():
                    try:
                        shutil.rmtree(old_cdir)
                    except OSError:
                        pass

    rep: dict[str, Any] = {
        "store_dir": str(root),
        "n_sessions": len(new_sessions),
        "n_chunks_untouched": n_chunks_untouched,
        "n_chunks_merged": n_chunks_merged,
        "equity_rows": total_equity_rows,
        "crypto_rows": total_crypto_rows,
        "total_rows": new_manifest["n_rows"],
        "crypto_id_offset": int(eff_crypto_offset),
        "dense_grid_slots_aligned": True,
        "n_century_legacy_id_overlaps": len(dense_overlap),
        "n_century_id_collisions_prevented": len(prevented_collisions),
        "n_um_perp_only_symbols_detected": len(perp_only),
        "asset_descriptor_registry_path": reg_saved_path,
        "retained_old_chunk_dirs": (
            [] if prune_old_generations else [str(p) for p in obsolete_old_chunk_dirs]
        ),
    }
    if defer_commit:
        rep["_staged_commits"] = staged_commits
        rep["_rollback_state"] = {
            "created_chunk_dirs": created_chunk_dirs,
            "obsolete_old_chunk_dirs": obsolete_old_chunk_dirs,
            "untouched_added_files": untouched_added_files,
            "untouched_overwritten_backups": untouched_overwritten_backups,
        }
    return rep


def tag_century_store_is_crypto(
    century_store_dir: Path | str,
    *,
    defer_backup_cleanup: list[tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    """Add 0-column empty ``is_crypto.npy`` (128 B/chunk, all-False) atomically to century store."""
    root = refuse_sealed_path(century_store_dir)
    man_p = root / "manifest.json"
    if not man_p.is_file():
        return {"skipped": True, "reason": "no_century_store"}
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    chunks_updated = 0
    new_chunks: list[dict[str, Any]] = []
    created_ic: list[Path] = []
    overwritten_ic: list[tuple[Path, Path]] = []
    committed_cen = False
    try:
        for cmeta in manifest["chunks"]:
            if "is_crypto" in cmeta["keys"]:
                new_chunks.append(cmeta)
                continue
            cdir = root / cmeta["dir"]
            ic_p = cdir / "is_crypto.npy"
            if ic_p.exists():
                ic_bak = cdir / f".is_crypto.npy.bak_{os.getpid()}"
                shutil.copy2(ic_p, ic_bak)
                overwritten_ic.append((ic_p, ic_bak))
            else:
                created_ic.append(ic_p)
            km_ic, sha_ic = _write_empty_bool_column(cdir, "is_crypto", int(cmeta["n_rows"]))
            c_new = dict(cmeta)
            c_new["keys"] = dict(cmeta["keys"])
            c_new["keys"]["is_crypto"] = km_ic
            c_new["sha256"] = dict(cmeta["sha256"])
            c_new["sha256"]["is_crypto.npy"] = sha_ic
            new_chunks.append(c_new)
            chunks_updated += 1
        if chunks_updated > 0:
            new_man = dict(manifest)
            new_man["chunks"] = new_chunks
            meta = dict(manifest.get("meta") or {})
            meta["is_crypto_tagged"] = True
            new_man["meta"] = meta
            _atomic_write_json(man_p, new_man)
        committed_cen = True
    except Exception:
        if not committed_cen:
            for orig_ic, bak_ic in reversed(overwritten_ic):
                if bak_ic.exists():
                    os.replace(bak_ic, orig_ic)
            for new_ic in created_ic:
                if new_ic.exists():
                    new_ic.unlink()
        raise
    if defer_backup_cleanup is not None:
        defer_backup_cleanup.extend(overwritten_ic)
    else:
        for _, bak_ic in overwritten_ic:
            if bak_ic.exists():
                try:
                    bak_ic.unlink()
                except OSError:
                    pass
    return {"store_dir": str(root), "chunks_updated": chunks_updated}


def _verify_block_ticker_order(
    block_dir: Path,
    man: Mapping[str, Any],
    eq_tickers: Sequence[str],
) -> list[str] | None:
    """Fail-closed verification of block ticker order & SHA-256 digest (8A-P0-4).

    Returns `sub_tks` when `tickers_subset_file` is declared, else `None` after certifying
    full-grid `n_assets` AND mandatory `tickers_sha256`.
    """
    if man.get("tickers_subset_file"):
        sub_name = str(man["tickers_subset_file"])
        sub_p = block_dir / sub_name
        if not sub_p.is_file():
            raise FileNotFoundError(f"block {block_dir.name}: missing {sub_p}")
        sub_tks = [str(t) for t in json.loads(sub_p.read_text(encoding="utf-8"))]
        want_sub_sha = man.get("tickers_subset_sha256")
        if not want_sub_sha or str(want_sub_sha) != _tickers_sha256(sub_tks):
            raise ValueError(
                f"block {block_dir.name}: tickers_subset_sha256={want_sub_sha!r} != "
                f"file tickers sha256 {_tickers_sha256(sub_tks)!r} (8A-P0-4)"
            )
        file_meta = (man.get("files") or {}).get(sub_name)
        if isinstance(file_meta, Mapping) and file_meta.get("sha256"):
            got_fsha = sha256_file(sub_p)
            if str(file_meta["sha256"]) != got_fsha:
                raise ValueError(
                    f"block {block_dir.name}: {sub_name} file sha256 mismatch "
                    f"({got_fsha} != {file_meta['sha256']}) (8A-P0-4)"
                )
        eq_set_chk = {str(t) for t in eq_tickers}
        missing = [t for t in sub_tks if t not in eq_set_chk]
        if missing:
            raise ValueError(
                f"block {block_dir.name}: subset tickers missing from eq_tickers: {missing[:5]}"
            )
        return sub_tks

    n_eq = len(eq_tickers)
    if int(man.get("n_assets", -1)) != n_eq:
        raise ValueError(
            f"block {block_dir.name}: n_assets={man.get('n_assets')} != len(eq_tickers)={n_eq}"
        )
    declared_sha = man.get("tickers_sha256")
    if not declared_sha or str(declared_sha) != _tickers_sha256(eq_tickers):
        raise ValueError(
            f"block {block_dir.name}: missing or mismatched tickers_sha256={declared_sha!r} vs "
            f"eq_tickers sha256 {_tickers_sha256(eq_tickers)!r} (8A-P0-4)"
        )
    return None


def _validate_block_equity_tickers_subset(
    block_dir: Path,
    eq_tickers: Sequence[str],
    *,
    overlay_subdir: str | None = None,
) -> None:
    """Pre-validate block `n_assets`, `tickers_sha256`, and overlay BEFORE mutation (8A-P0-4)."""
    man_p = block_dir / "manifest.json"
    if not man_p.is_file():
        return
    man = json.loads(man_p.read_text(encoding="utf-8"))
    _verify_block_ticker_order(block_dir, man, eq_tickers)
    if overlay_subdir is not None:
        ov_man = block_dir / overlay_subdir / "manifest.json"
        if not ov_man.is_file():
            raise FileNotFoundError(f"missing overlay manifest: {ov_man}")


def _pin_block_equity_tickers_subset(
    block_dir: Path,
    eq_tickers: Sequence[str],
    *,
    overlay_subdir: str | None = None,
    rollback_log: list[tuple[Path, bytes, Path | None, tuple[Path, bytes] | None]] | None = None,
) -> dict[str, Any]:
    """Pin existing equity CSR block to ``eq_tickers`` via ``tickers_subset.json`` (0 rewrite)."""
    man_p = block_dir / "manifest.json"
    if not man_p.is_file():
        return {"skipped": True}
    orig_man_bytes = man_p.read_bytes()
    man = json.loads(orig_man_bytes.decode("utf-8"))
    _verify_block_ticker_order(block_dir, man, eq_tickers)
    changed = False
    created_sub_p: Path | None = None
    orig_sub_backup: tuple[Path, bytes] | None = None
    rollback_registered = False
    if not man.get("tickers_subset_file"):
        sub_list = [str(t) for t in eq_tickers]
        sub_p = block_dir / "tickers_subset.json"
        if sub_p.is_file():
            # 2A-P1-3: Preserve pre-existing undeclared tickers_subset.json bytes & register
            # backup in rollback_log BEFORE overwriting sub_p on disk!
            orig_sub_backup = (sub_p, sub_p.read_bytes())
        else:
            created_sub_p = sub_p
        if rollback_log is not None:
            rollback_log.append((man_p, orig_man_bytes, created_sub_p, orig_sub_backup))
            rollback_registered = True
        _atomic_write_json(sub_p, sub_list)
        man["tickers_subset_file"] = "tickers_subset.json"
        man["tickers_subset_sha256"] = _tickers_sha256(sub_list)
        man.pop("tickers_sha256", None)
        man.setdefault("files", {})["tickers_subset.json"] = {
            "bytes": int(sub_p.stat().st_size),
            "sha256": sha256_file(sub_p),
        }
        changed = True
    if overlay_subdir is not None:
        ov_man = block_dir / overlay_subdir / "manifest.json"
        if not ov_man.is_file():
            raise FileNotFoundError(f"missing overlay manifest: {ov_man}")
        man["overlay_dir"] = overlay_subdir
        man["overlay_manifest_sha256"] = sha256_file(ov_man)
        changed = True
    if changed:
        if rollback_log is not None and not rollback_registered:
            rollback_log.append((man_p, orig_man_bytes, created_sub_p, orig_sub_backup))
        _atomic_write_json(man_p, man, indent=2)
    return {"block": block_dir.name, "overlay_dir": overlay_subdir, "updated": changed}


def _flat_stream_merge_csr_block(
    block_dir: Path,
    *,
    crypto_f: np.ndarray,
    crypto_m: np.ndarray,
    eq_tickers: Sequence[str],
    crypto_symbols: Sequence[str],
    crypto_session_epochs: np.ndarray | Sequence[int] | None = None,
    defer_swap: bool = False,
    stage_dir: Path | None = None,
    allow_already_merged_unified: bool = False,
) -> dict[str, Any]:
    """Optional Option-2 flat single-CSR streaming merge (1 block at a time, O(NNZ))."""
    man_p = block_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if str(man.get("storage_format", "")).lower() != "csr":
        raise ValueError(f"flat merge requires CSR block: {block_dir}")
    se = np.asarray(np.load(block_dir / "session_epochs.npy"), dtype=np.int64)
    n_t = int(se.size)
    # 7A-P0-2: Require exact date-by-date calendar equality BEFORE positional row join!
    if crypto_session_epochs is None:
        raise ValueError(
            f"flat CSR merge for {block_dir.name} requires explicit crypto_session_epochs "
            "to certify exact date-by-date calendar alignment (7A-P0-2)"
        )
    c_se = np.asarray(crypto_session_epochs, dtype=np.int64).reshape(-1)
    if not np.array_equal(se, c_se):
        raise ValueError(
            f"calendar mismatch in flat CSR merge for {block_dir.name}: "
            f"equity block epochs (len={se.size}) != crypto panel epochs (len={c_se.size}) "
            "(7A-P0-2)"
        )
    bitpack = bool(man.get("bitpack_mask", False))
    f_shape = tuple(int(d) for d in man["feat_shape"])
    m_shape = tuple(int(d) for d in man["mask_shape"])
    m_width = int(np.prod(m_shape)) if m_shape else 1

    # 8A-P1-10: During interrupted market-level flat-mode retry (when modern/manifest.json has
    # NOT yet published), allow re-streaming an already-merged flat block whose manifest matches
    # the exact unified `eq_tickers + crypto_symbols` digest by stripping its crypto suffix!
    unified_tickers = [str(t) for t in eq_tickers] + list(crypto_symbols)
    strip_existing_crypto = False
    if (
        allow_already_merged_unified
        and man.get("merged_crypto_flat") is True
        and int(man.get("n_assets", -1)) == len(unified_tickers)
        and man.get("tickers_sha256") == _tickers_sha256(unified_tickers)
    ):
        strip_existing_crypto = True
        eq_lut = None
    else:
        # Map existing equity CSR local asset_ids to unified ticker indices (8A-P0-4: verify sha256)
        sub_tks = _verify_block_ticker_order(block_dir, man, eq_tickers)
        if sub_tks is not None:
            eq_map = {t: i for i, t in enumerate(eq_tickers)}
            eq_lut = np.array([eq_map[t] for t in sub_tks], dtype=np.int32)
        else:
            eq_lut = None

    eq_indptr = np.load(block_dir / "indptr.npy", mmap_mode="r")
    eq_aids = np.load(block_dir / "asset_ids.npy", mmap_mode="r")
    eq_feat = np.load(block_dir / "features.npy", mmap_mode="r")
    eq_mask = np.load(block_dir / "mask.npy", mmap_mode="r")

    from mars_titan.data.quant34_and_10tf_v14 import dense_panel_to_csr

    c_indptr, c_aids_loc, c_feat, c_mask_raw = dense_panel_to_csr(crypto_f, crypto_m)
    n_eq_len = len(eq_tickers)
    c_aids = c_aids_loc.astype(np.int32) + np.int32(n_eq_len)
    c_mask = (
        pack_mask_bits(c_mask_raw.reshape(c_mask_raw.shape[0], m_width)) if bitpack else c_mask_raw
    )

    if stage_dir is None:
        stage_dir = block_dir.with_name(f".{block_dir.name}.flat_merge_{os.getpid()}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    eq_nnz = (
        int(np.count_nonzero(np.asarray(eq_aids, dtype=np.int32) < n_eq_len))
        if strip_existing_crypto
        else int(eq_indptr[-1])
    )
    tot_nnz = eq_nnz + int(c_indptr[-1])
    out_indptr = np.zeros(n_t + 1, dtype=np.int64)
    out_aids = np.lib.format.open_memmap(
        stage_dir / "asset_ids.npy", mode="w+", dtype=np.int32, shape=(tot_nnz,)
    )
    out_feat = np.lib.format.open_memmap(
        stage_dir / "features.npy", mode="w+", dtype=np.float32, shape=(tot_nnz, *f_shape)
    )
    out_mask = np.lib.format.open_memmap(
        stage_dir / "mask.npy", mode="w+", dtype=np.uint8, shape=(tot_nnz, *eq_mask.shape[1:])
    )

    pos = 0
    for t in range(n_t):
        e0, e1 = int(eq_indptr[t]), int(eq_indptr[t + 1])
        c0, c1 = int(c_indptr[t]), int(c_indptr[t + 1])
        ne = e1 - e0
        nc = c1 - c0
        if ne > 0:
            ea = np.asarray(eq_aids[e0:e1], dtype=np.int32)
            ef = eq_feat[e0:e1]
            em = eq_mask[e0:e1]
            if strip_existing_crypto:
                keep_e = ea < n_eq_len
                ea = ea[keep_e]
                ef = ef[keep_e]
                em = em[keep_e]
                ne = int(ea.size)
            elif eq_lut is not None:
                ea = eq_lut[ea]
                if ne > 1 and bool(np.any(ea[1:] <= ea[:-1])):
                    ord_e = np.argsort(ea, kind="stable")
                    ea = ea[ord_e]
                    ef = ef[ord_e]
                    em = em[ord_e]
            if ne > 0:
                out_aids[pos : pos + ne] = ea
                out_feat[pos : pos + ne] = ef
                out_mask[pos : pos + ne] = em
                pos += ne
        if nc > 0:
            out_aids[pos : pos + nc] = c_aids[c0:c1]
            out_feat[pos : pos + nc] = c_feat[c0:c1]
            out_mask[pos : pos + nc] = c_mask[c0:c1]
            pos += nc
        out_indptr[t + 1] = pos

    out_aids.flush()
    out_feat.flush()
    out_mask.flush()
    np.save(stage_dir / "indptr.npy", out_indptr)
    del out_aids, out_feat, out_mask

    from mars_titan.data.csr_block_v14 import finalize_csr_feature_block

    unified_tickers = [str(t) for t in eq_tickers] + list(crypto_symbols)
    new_man = finalize_csr_feature_block(
        stage_dir,
        feature_names=man["feature_names"],
        session_epochs=se,
        feat_shape=f_shape,
        mask_shape=m_shape,
        n_assets=len(unified_tickers),
        bitpack_mask=bitpack,
        tickers=unified_tickers,
        extra={"block": block_dir.name, "merged_crypto_flat": True},
        allow_dead_columns=False,
    )
    if defer_swap:
        return {"manifest": new_man, "stage_dir": stage_dir, "target_dir": block_dir}
    backup = block_dir.with_name(f".{block_dir.name}.old_{os.getpid()}")
    os.replace(block_dir, backup)
    try:
        os.replace(stage_dir, block_dir)
    except Exception:
        os.replace(backup, block_dir)
        raise
    shutil.rmtree(backup)
    return new_man


def merge_crypto_into_market_v14(
    *,
    market: Literal["US", "CN"],
    data_root: Path | str,
    panel: UnifiedCryptoPanel,
    csr_mode: Literal["overlay", "flat"] = "overlay",
    device: str = "cpu",
    min_adv_usd: float = 100_000.0,
    allow_dead_on_derivs: bool = False,
    crypto_id_offset: int | None = None,
    allow_auto_offset: bool = False,
    crypto_listing_dates_iso: Mapping[str, str] | Sequence[str] | None = None,
    prune_old_generations: bool = False,
    _lock_held: bool = False,
) -> dict[str, Any]:
    """End-to-end atomic crypto merge into an existing V14 market directory (2A-P1-3 + 7A-P0-1)."""
    t0 = time.monotonic()
    mkt = _validate_exact_fm8_market(market, "target market")
    panel_mkt = _validate_exact_fm8_market(panel.market, "panel.market")
    if panel_mkt != mkt:
        raise ValueError(
            f"FM-8 market mismatch: panel.market={panel.market!r} != target market={mkt!r} "
            "(7A-P0-2)"
        )
    if csr_mode not in ("overlay", "flat"):
        raise ValueError(f"unsupported csr_mode {csr_mode!r}")
    root = refuse_sealed_path(data_root)
    modern_dir = root / "store" / mkt / "modern"
    if not _lock_held:
        # 7A-P0-1: Share the EXACT same TMPDIR-independent lock key (`modern_dir.resolve()`,
        # "modern_store") as direct `merge_crypto_into_modern_store` calls!
        with _exclusive_merge_lock(modern_dir, "modern_store"):
            return merge_crypto_into_market_v14(
                market=market,
                data_root=data_root,
                panel=panel,
                csr_mode=csr_mode,
                device=device,
                min_adv_usd=min_adv_usd,
                allow_dead_on_derivs=allow_dead_on_derivs,
                crypto_id_offset=crypto_id_offset,
                allow_auto_offset=allow_auto_offset,
                crypto_listing_dates_iso=crypto_listing_dates_iso,
                prune_old_generations=prune_old_generations,
                _lock_held=True,
            )
    modern_manifest_path = modern_dir / "manifest.json"
    store_epochs: np.ndarray | None = None
    modern_manifest_pre: dict[str, Any] | None = None
    if modern_manifest_path.is_file():
        modern_manifest = json.loads(modern_manifest_path.read_text(encoding="utf-8"))
        modern_manifest_pre = modern_manifest
        modern_meta = dict(modern_manifest.get("meta") or {})
        raw_modern_mkt = modern_meta.get("market")
        if (
            not isinstance(raw_modern_mkt, str)
            or raw_modern_mkt != raw_modern_mkt.strip()
            or raw_modern_mkt.upper() != mkt
        ):
            raise ValueError(
                f"FM-8 market mismatch: store meta market={raw_modern_mkt!r} != "
                f"target market={mkt!r} (7A-P0-2)"
            )
        if modern_meta.get("crypto_unified_merged"):
            raise RuntimeError(
                f"store already crypto-merged (idempotency guard): {modern_manifest_path}"
            )
        raw_sess = np.asarray(modern_manifest.get("sessions") or [], dtype=np.int64).reshape(-1, 4)
        if raw_sess.shape[0] > 0:
            store_epochs = raw_sess[:, 3].copy()
    gdir = root / "grid" / mkt
    eq_tickers = [str(t) for t in json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))]
    # 8A-P1-10: Under the exclusive lock, reconcile an interrupted previous merge where unified
    # `tickers.json` (`eq_tickers + panel.symbols`) published before `modern/manifest.json`
    # swapped! Recover the exact pre-merge equity prefix when verified against store/block metadata.
    n_cry_sym = len(panel.symbols)
    if (
        modern_manifest_pre is not None
        and n_cry_sym > 0
        and len(eq_tickers) > n_cry_sym
        and eq_tickers[-n_cry_sym:] == list(panel.symbols)
    ):
        cand_eq = eq_tickers[:-n_cry_sym]
        b_root_pre = root / "blocks" / mkt
        verified_interrupted_grid = False
        pre_sm = (modern_manifest_pre.get("meta") or {}).get("splits_meta") or {}
        if "n_equity_tickers" in pre_sm and int(pre_sm["n_equity_tickers"]) == len(cand_eq):
            verified_interrupted_grid = True
        elif isinstance(pre_sm.get("tickers"), list) and len(pre_sm["tickers"]) == len(cand_eq):
            verified_interrupted_grid = True
        else:
            for b_chk in (
                "quantmind_v2",
                "quant34_v2",
                "ta_stat_factor_v14",
                "intraday_10tf_v2",
                "intraday_traj_v2",
            ):
                bm_p = b_root_pre / b_chk / "manifest.json"
                if bm_p.is_file():
                    bm = json.loads(bm_p.read_text(encoding="utf-8"))
                    if bm.get("tickers_subset_file"):
                        sub_c = json.loads(
                            (b_root_pre / b_chk / str(bm["tickers_subset_file"])).read_text(
                                encoding="utf-8"
                            )
                        )
                        if [str(t) for t in sub_c] == cand_eq:
                            verified_interrupted_grid = True
                            break
                    elif bm.get("tickers_sha256") == _tickers_sha256(cand_eq):
                        verified_interrupted_grid = True
                        break
        if not verified_interrupted_grid:
            # 8A-P1-10: Verify every equity asset_id in the pre-merge modern store lies in
            # [0, len(cand_eq)), supporting dense, zero-compressed (0-col == 0), & __bcast layouts!
            max_eq_aid = -1
            for cm_pre in modern_manifest_pre.get("chunks") or ():
                if int(cm_pre.get("n_rows", 0)) == 0:
                    continue
                cdir_pre = modern_dir / str(cm_pre["dir"])
                bc_p = cdir_pre / "asset_ids__bcast.npy"
                a_p = cdir_pre / "asset_ids.npy"
                if bc_p.is_file():
                    bc_arr = np.load(bc_p, mmap_mode="r").reshape(-1)
                    if bc_arr.size > 0:
                        max_eq_aid = max(max_eq_aid, int(bc_arr.max()))
                elif a_p.is_file():
                    a_raw = np.load(a_p, mmap_mode="r")
                    if a_raw.ndim == 2 and a_raw.shape[1] == 0:
                        # Zero-compressed 1-equity-ticker asset_ids.npy represents all 0s!
                        max_eq_aid = max(max_eq_aid, 0)
                    elif a_raw.size > 0:
                        max_eq_aid = max(max_eq_aid, int(a_raw.reshape(-1).max()))
            if 0 <= max_eq_aid < len(cand_eq):
                verified_interrupted_grid = True
        if verified_interrupted_grid:
            eq_tickers = cand_eq

    if allow_auto_offset or (
        crypto_id_offset is not None and int(crypto_id_offset) != len(eq_tickers)
    ):
        raise ValueError(
            "Non-dense shifted store asset_ids (crypto_id_offset != len(eq_tickers) or "
            "allow_auto_offset=True) are forbidden (P0-2): use dense slots + asset_uid."
        )
    eq_set = {t.upper() for t in eq_tickers}
    coll = sorted(set(panel.symbols) & eq_set)
    if coll:
        raise ValueError(f"crypto/equity ticker collision: {coll[:10]}")

    # 1. Pre-validate equity CSR blocks BEFORE computing/writing anything (2A-P1-3 fail-fast!)
    b_root = root / "blocks" / mkt
    cand_blocks = (
        "quant34_v2",
        "ta_stat_factor_v14",
        "intraday_10tf_v2",
        "intraday_traj_v2",
    )
    if (b_root / "quantmind_v2" / "manifest.json").is_file():
        _validate_block_equity_tickers_subset(b_root / "quantmind_v2", eq_tickers)
    if csr_mode == "overlay":
        for bname in cand_blocks:
            if (b_root / bname / "manifest.json").is_file():
                _validate_block_equity_tickers_subset(b_root / bname, eq_tickers)

    # 2. Compute base tensors & 5 per-asset crypto blocks in memory (8A-P0-3: pass store_epochs!)
    base = compute_crypto_base_tensors(
        panel,
        device=device,
        min_adv_usd=min_adv_usd,
        reference_session_epochs=store_epochs,
    )
    blk_tensors = compute_crypto_per_asset_blocks(panel, device=device)

    # 3. Stage ALL CSR blocks FIRST (2A-P1-3: zero live manifests or identity files published yet!)
    blk_rep: dict[str, Any] = {}
    staged_flat_swaps: list[tuple[Path, Path]] = []
    staged_temp_dirs: list[Path] = []
    staged_temp_files: list[Path] = []
    ov_mans: dict[str, Any] = {}
    derivs_stage_dir: Path | None = None
    derivs_target_dir = b_root / CRYPTO_ASSET_DERIVS_BLOCK_NAME
    overlay_created_dirs: list[Path] = []

    # Full transactional rollback state across ALL mutated chunks, blocks, century & grid files
    modern_rollback_state: dict[str, Any] | None = None
    pinned_block_rollbacks: list[tuple[Path, bytes, Path | None, tuple[Path, bytes] | None]] = []
    flat_swapped_backups: list[tuple[Path, Path]] = []
    derivs_moved_fresh = False
    century_dir = root / "store" / mkt / "century"
    century_man_p = century_dir / "manifest.json"
    century_orig_bytes: bytes | None = (
        century_man_p.read_bytes() if century_man_p.is_file() else None
    )
    century_preexisting_ic: set[Path] = set()
    if century_orig_bytes is not None:
        c_man_pre = json.loads(century_orig_bytes.decode("utf-8"))
        for cm in c_man_pre.get("chunks", []):
            ic_p = century_dir / cm["dir"] / "is_crypto.npy"
            if ic_p.exists():
                century_preexisting_ic.add(ic_p)
    century_attempted = False
    century_overwritten_backups: list[tuple[Path, Path]] = []
    tickers_target = gdir / "tickers.json"
    tickers_orig_bytes = tickers_target.read_bytes()
    tickers_published = False
    reg_target_pub: Path | None = None
    reg_orig_bytes: bytes | None = None
    reg_existed_before = False
    reg_published = False
    overlay_overwritten_backups: list[tuple[Path, Path]] = []
    obsolete_old_overlays: list[Path] = []
    staged_overlay_dirs: list[tuple[str, Path, Path, str]] = []
    stage_derivs_overlay_dir: Path | None = None
    committed = False

    try:
        if csr_mode == "overlay":
            stage_ov_sub = f".crypto_overlay.stage_{os.getpid()}"
            stage_dv_sub = f".{CRYPTO_ASSET_DERIVS_BLOCK_NAME}.stage_{os.getpid()}"
            # 2A-P1-3: Stage ALL overlays & derivs into hidden staging dirs FIRST — ZERO live
            # overlay files are touched until the atomic commit barrier! Pre-register every stage
            # dir BEFORE invoking writer so mid-writer failure cleans up 100% of staged files!
            overlay_block_tensors = {
                bname: tensors
                for bname, tensors in blk_tensors.items()
                if bname == CRYPTO_ASSET_DERIVS_BLOCK_NAME
                or (b_root / bname / "manifest.json").is_file()
            }
            for bname in sorted(overlay_block_tensors):
                if bname != CRYPTO_ASSET_DERIVS_BLOCK_NAME:
                    st_ov = b_root / bname / stage_ov_sub
                    if st_ov.exists():
                        shutil.rmtree(st_ov)
                    staged_temp_dirs.append(st_ov)
            stage_derivs_overlay_dir = b_root / stage_dv_sub
            if stage_derivs_overlay_dir.exists():
                shutil.rmtree(stage_derivs_overlay_dir)
            staged_temp_dirs.append(stage_derivs_overlay_dir)

            ov_mans = write_crypto_overlay_csr_blocks(
                b_root,
                panel=panel,
                block_tensors=overlay_block_tensors,
                overlay_subdir=stage_ov_sub,
                derivs_subdir=stage_dv_sub,
                allow_dead_on_crypto_overlay=True,
                allow_dead_on_derivs=allow_dead_on_derivs,
            )
            for bname in cand_blocks:
                if (b_root / bname / "manifest.json").is_file() and bname in ov_mans:
                    st_ov = b_root / bname / stage_ov_sub
                    live_default_ov = b_root / bname / "crypto_overlay"
                    b_man_cur = json.loads(
                        (b_root / bname / "manifest.json").read_text(encoding="utf-8")
                    )
                    live_ov_cur = str(b_man_cur.get("overlay_dir") or "")
                    if live_default_ov.exists() or live_ov_cur:
                        # Pre-existing live overlay stays 100% UNTOUCHED for concurrent readers;
                        # publish new overlay under collision-free content-derived generation name
                        # (8A-P1-10: supports repeated interrupted overlay retries cleanly!).
                        ov_sig = hashlib.sha256(
                            json.dumps(ov_mans[bname].get("files") or {}, sort_keys=True).encode(
                                "utf-8"
                            )
                        ).hexdigest()[:12]
                        ov_name = f"crypto_overlay__g{ov_sig}"
                        # 11A P1-3: Never reuse or rmtree ANY existing overlay dir (even non-live
                        # prior generations when prune_old_generations=False); allocate fresh _r{k}!
                        if ov_name == live_ov_cur or (b_root / bname / ov_name).exists():
                            r_idx = 1
                            while (
                                f"crypto_overlay__g{ov_sig}_r{r_idx}" == live_ov_cur
                                or (
                                    b_root / bname / f"crypto_overlay__g{ov_sig}_r{r_idx}"
                                ).exists()
                            ):
                                r_idx += 1
                            ov_name = f"crypto_overlay__g{ov_sig}_r{r_idx}"
                        if live_default_ov.exists():
                            obsolete_old_overlays.append(live_default_ov)
                        if live_ov_cur and live_ov_cur != "crypto_overlay":
                            prev_ov_p = b_root / bname / live_ov_cur
                            if prev_ov_p.exists() and prev_ov_p not in obsolete_old_overlays:
                                obsolete_old_overlays.append(prev_ov_p)
                    else:
                        ov_name = "crypto_overlay"
                    staged_overlay_dirs.append((bname, st_ov, b_root / bname / ov_name, ov_name))
            blk_rep[CRYPTO_ASSET_DERIVS_BLOCK_NAME] = {
                "nnz": ov_mans[CRYPTO_ASSET_DERIVS_BLOCK_NAME]["nnz"],
                "n_assets": ov_mans[CRYPTO_ASSET_DERIVS_BLOCK_NAME]["n_assets"],
            }
        else:
            for bname in cand_blocks:
                if (b_root / bname / "manifest.json").is_file() and bname in blk_tensors:
                    cf, cm = blk_tensors[bname]
                    # 2A-P1-3: Register flat stage_dir BEFORE calling helper!
                    f_stage = b_root / f".{bname}.flat_merge_{os.getpid()}"
                    if f_stage.exists():
                        shutil.rmtree(f_stage)
                    staged_temp_dirs.append(f_stage)
                    st_f = _flat_stream_merge_csr_block(
                        b_root / bname,
                        crypto_f=cf,
                        crypto_m=cm,
                        eq_tickers=eq_tickers,
                        crypto_symbols=panel.symbols,
                        crypto_session_epochs=panel.session_epochs,
                        defer_swap=True,
                        stage_dir=f_stage,
                        allow_already_merged_unified=True,
                    )
                    staged_flat_swaps.append((st_f["stage_dir"], st_f["target_dir"]))
                    blk_rep[bname] = {"nnz": st_f["manifest"]["nnz"], "mode": "flat"}
            df, dm = blk_tensors[CRYPTO_ASSET_DERIVS_BLOCK_NAME]
            from mars_titan.data.crypto_unified_v14 import write_crypto_asset_derivs_csr

            derivs_stage_dir = b_root / f".{CRYPTO_ASSET_DERIVS_BLOCK_NAME}.stage_{os.getpid()}"
            if derivs_stage_dir.exists():
                shutil.rmtree(derivs_stage_dir)
            staged_temp_dirs.append(derivs_stage_dir)
            d_man = write_crypto_asset_derivs_csr(
                derivs_stage_dir,
                features=df,
                mask=dm,
                session_epochs=panel.session_epochs,
                crypto_symbols=panel.symbols,
                extra={"market": mkt},
                allow_dead_columns=allow_dead_on_derivs,
            )
            blk_rep[CRYPTO_ASSET_DERIVS_BLOCK_NAME] = {
                "nnz": d_man["nnz"],
                "n_assets": d_man["n_assets"],
            }

        # 4. Merge store/{MKT}/modern (1 chunk at a time) with DEFERRED commit & retained backups!
        modern_rep = merge_crypto_into_modern_store(
            modern_dir,
            panel=panel,
            base_tensors=base,
            eq_tickers=eq_tickers,
            market=mkt,
            century_store_dir=century_dir,
            crypto_id_offset=crypto_id_offset,
            allow_auto_offset=allow_auto_offset,
            registry_output_path=gdir / "asset_descriptor_registry.json",
            crypto_listing_dates_iso=crypto_listing_dates_iso,
            crypto_store_dir=root / "store" / "CRYPTO" / "modern",
            crypto_tickers_path=root / "grid" / "CRYPTO" / "tickers.json",
            defer_commit=True,
            prune_old_generations=prune_old_generations,
            _lock_held=True,
        )
        staged_commits: dict[str, tuple[Path, Path]] = modern_rep.pop("_staged_commits")
        modern_rollback_state = modern_rep.pop("_rollback_state")
        for tmp_p, _ in staged_commits.values():
            staged_temp_files.append(tmp_p)

        # Stage tickers.json temp file
        unified_tickers = eq_tickers + list(panel.symbols)
        tickers_tmp = gdir / f"tickers.json.{os.getpid()}.tmp"
        tickers_tmp.write_text(json.dumps(unified_tickers, sort_keys=True), encoding="utf-8")
        staged_temp_files.append(tickers_tmp)

        # 5. PRE-BARRIER BACKWARDS-COMPATIBLE PREPARATION (2A-P1-3):
        #    Every step in 5a–5c is 100% invisible or backwards-compatible with pre-merge readers,
        #    so ZERO slow disk I/O (century chunk writes, hashing, overlay creation) occurs inside
        #    the atomic commit barrier 5d!
        # 5a. Publish unreferenced staged immutable overlay dirs (invisible until manifest points!)
        if csr_mode == "overlay":
            for bname, st_ov, dst_ov, ov_name in staged_overlay_dirs:
                if dst_ov.exists():
                    b_man_live = json.loads(
                        (b_root / bname / "manifest.json").read_text(encoding="utf-8")
                    )
                    if ov_name == str(b_man_live.get("overlay_dir") or ""):
                        raise RuntimeError(
                            f"refusing to overwrite pre-existing committed overlay dir {dst_ov} "
                            "(7A-P0-1)"
                        )
                    # 8A-P1-10: Unreferenced orphan overlay from interrupted merge; reclaim!
                    shutil.rmtree(dst_ov)
                os.replace(st_ov, dst_ov)
                overlay_created_dirs.append(dst_ov)

        # 5b. Pin equity tickers_subset.json FIRST (valid with BOTH old & new tickers.json!)
        if (b_root / "quantmind_v2" / "manifest.json").is_file():
            blk_rep["quantmind_v2"] = _pin_block_equity_tickers_subset(
                b_root / "quantmind_v2",
                eq_tickers,
                overlay_subdir=None,
                rollback_log=pinned_block_rollbacks,
            )
        if csr_mode == "overlay":
            for bname, _, _, _ in staged_overlay_dirs:
                _pin_block_equity_tickers_subset(
                    b_root / bname,
                    eq_tickers,
                    overlay_subdir=None,
                    rollback_log=pinned_block_rollbacks,
                )

        # 5c. Tag century store BEFORE ANY public grid/block/modern swap (100% compatible with
        #     both pre-merge & post-merge readers; removes slow chunk I/O from commit barrier!)
        century_attempted = True
        century_rep = tag_century_store_is_crypto(
            century_dir, defer_backup_cleanup=century_overwritten_backups
        )

        # Pre-stage overlay-pointer block manifest temp files BEFORE the commit barrier so
        # step 5d performs ONLY consecutive atomic os.replace syscalls (zero file writes/hashing)!
        staged_overlay_man_swaps: list[tuple[str, Path, Path, str]] = []
        if csr_mode == "overlay":
            for bname, _, _, ov_name in staged_overlay_dirs:
                bdir_o = b_root / bname
                man_p_o = bdir_o / "manifest.json"
                orig_man_b = man_p_o.read_bytes()
                man_o = json.loads(orig_man_b.decode("utf-8"))
                ov_man_p = bdir_o / ov_name / "manifest.json"
                if not ov_man_p.is_file():
                    raise FileNotFoundError(f"missing overlay manifest: {ov_man_p}")
                man_o["overlay_dir"] = ov_name
                man_o["overlay_manifest_sha256"] = sha256_file(ov_man_p)
                man_tmp_o = bdir_o / f"manifest.json.ov_{os.getpid()}.tmp"
                man_tmp_o.write_text(json.dumps(man_o, indent=2, sort_keys=True), encoding="utf-8")
                staged_temp_files.append(man_tmp_o)
                pinned_block_rollbacks.append((man_p_o, orig_man_b, None, None))
                staged_overlay_man_swaps.append((bname, man_tmp_o, man_p_o, ov_name))

        # 11A-P2-2: Hoist pre-swap backup-dir cleanups and registry rollback read BEFORE Step 5d
        # so the commit barrier executes strictly pure consecutive atomic `os.replace` syscalls!
        d_bak_pre: Path | None = None
        if csr_mode == "overlay":
            if (
                stage_derivs_overlay_dir is not None
                and stage_derivs_overlay_dir.exists()
                and derivs_target_dir.exists()
            ):
                d_bak_pre = b_root / f".{CRYPTO_ASSET_DERIVS_BLOCK_NAME}.old_{os.getpid()}"
                if d_bak_pre.exists():
                    shutil.rmtree(d_bak_pre)
        else:
            for _, target_d in staged_flat_swaps:
                backup_pre = target_d.with_name(f".{target_d.name}.old_{os.getpid()}")
                if backup_pre.exists():
                    shutil.rmtree(backup_pre)
            if derivs_stage_dir is not None and derivs_target_dir.exists():
                d_bak_pre = b_root / f".{CRYPTO_ASSET_DERIVS_BLOCK_NAME}.old_{os.getpid()}"
                if d_bak_pre.exists():
                    shutil.rmtree(d_bak_pre)
        if "registry" in staged_commits:
            _, reg_target_pub = staged_commits["registry"]
            reg_existed_before = reg_target_pub.is_file()
            if reg_existed_before:
                reg_orig_bytes = reg_target_pub.read_bytes()

        # 5d. TIGHT CONSECUTIVE ATOMIC `os.replace`-ONLY COMMIT BARRIER (2A-P1-3 / 11A-P2-2):
        #     ZERO reads, ZERO rmtrees, ZERO chunk writes, ZERO SHA-256 hashing — pure renames!
        os.replace(tickers_tmp, tickers_target)
        tickers_published = True

        if csr_mode == "overlay":
            if stage_derivs_overlay_dir is not None and stage_derivs_overlay_dir.exists():
                if d_bak_pre is not None:
                    os.replace(derivs_target_dir, d_bak_pre)
                    try:
                        os.replace(stage_derivs_overlay_dir, derivs_target_dir)
                    except Exception:
                        os.replace(d_bak_pre, derivs_target_dir)
                        raise
                    flat_swapped_backups.append((derivs_target_dir, d_bak_pre))
                else:
                    os.replace(stage_derivs_overlay_dir, derivs_target_dir)
                    overlay_created_dirs.append(derivs_target_dir)
            for bname, man_tmp_o, man_p_o, ov_name in staged_overlay_man_swaps:
                os.replace(man_tmp_o, man_p_o)
                blk_rep[bname] = {"block": bname, "overlay_dir": ov_name, "updated": True}
        else:
            for stage_d, target_d in staged_flat_swaps:
                backup = target_d.with_name(f".{target_d.name}.old_{os.getpid()}")
                os.replace(target_d, backup)
                try:
                    os.replace(stage_d, target_d)
                except Exception:
                    os.replace(backup, target_d)
                    raise
                flat_swapped_backups.append((target_d, backup))
            if derivs_stage_dir is not None:
                if d_bak_pre is not None:
                    os.replace(derivs_target_dir, d_bak_pre)
                    try:
                        os.replace(derivs_stage_dir, derivs_target_dir)
                    except Exception:
                        os.replace(d_bak_pre, derivs_target_dir)
                        raise
                    flat_swapped_backups.append((derivs_target_dir, d_bak_pre))
                else:
                    os.replace(derivs_stage_dir, derivs_target_dir)
                    derivs_moved_fresh = True

        # Publish identity registry and store modern manifest LAST!
        if "registry" in staged_commits:
            os.replace(*staged_commits["registry"])
            reg_published = True
        os.replace(*staged_commits["manifest"])
        committed = True
    except Exception:
        if not committed:
            # Full transactional rollback: restore EVERY chunk, block, overlay, century & grid!
            if reg_published and reg_target_pub is not None:
                if reg_existed_before and reg_orig_bytes is not None:
                    reg_target_pub.write_bytes(reg_orig_bytes)
                elif reg_target_pub.exists():
                    reg_target_pub.unlink()
            if century_attempted and century_orig_bytes is not None:
                for orig_ic, bak_ic in reversed(century_overwritten_backups):
                    if bak_ic.exists():
                        os.replace(bak_ic, orig_ic)
                c_man_pre = json.loads(century_orig_bytes.decode("utf-8"))
                for cm in c_man_pre.get("chunks", []):
                    ic_p = century_dir / cm["dir"] / "is_crypto.npy"
                    if ic_p not in century_preexisting_ic and ic_p.exists():
                        ic_p.unlink()
                century_man_p.write_bytes(century_orig_bytes)
            if tickers_published:
                tickers_target.write_bytes(tickers_orig_bytes)
            for man_p_b, orig_bytes_b, created_sub_b, orig_sub_bak in reversed(
                pinned_block_rollbacks
            ):
                man_p_b.write_bytes(orig_bytes_b)
                if orig_sub_bak is not None:
                    orig_sub_bak[0].write_bytes(orig_sub_bak[1])
                elif created_sub_b is not None and created_sub_b.exists():
                    created_sub_b.unlink()
            if derivs_moved_fresh and derivs_target_dir.exists():
                shutil.rmtree(derivs_target_dir)
            for live_d, bak_d in reversed(flat_swapped_backups):
                if bak_d.exists():
                    if live_d.exists():
                        shutil.rmtree(live_d)
                    os.replace(bak_d, live_d)
            if modern_rollback_state is not None:
                for new_cdir in reversed(modern_rollback_state["created_chunk_dirs"]):
                    if new_cdir.exists():
                        shutil.rmtree(new_cdir)
                for orig_f, bak_f in reversed(
                    modern_rollback_state.get("untouched_overwritten_backups", [])
                ):
                    if bak_f.exists():
                        os.replace(bak_f, orig_f)
                for added_f in modern_rollback_state["untouched_added_files"]:
                    if added_f.exists():
                        added_f.unlink()
            for live_ov, bak_ov in reversed(overlay_overwritten_backups):
                if bak_ov.exists():
                    if live_ov.exists():
                        shutil.rmtree(live_ov)
                    os.replace(bak_ov, live_ov)
            for tf in staged_temp_files:
                if tf.exists():
                    tf.unlink()
            for td in staged_temp_dirs:
                if td.exists():
                    shutil.rmtree(td)
            for od in overlay_created_dirs:
                if od.exists():
                    shutil.rmtree(od)
        raise

    # Post-commit cleanup strictly OUTSIDE rollback block (2A-P1-3):
    # - Always remove hidden `.old_*`/`.bak_*` temp backups (never opened by live readers).
    # - Retain live old generation dirs by default (`prune_old_generations=False`) so active
    #   lazy-opening SessionStore/FeatureBlock readers never hit FileNotFoundError!
    cleanup_warnings: list[str] = []
    for _, bak_ic in century_overwritten_backups:
        if bak_ic.exists():
            try:
                bak_ic.unlink()
            except OSError as exc:
                cleanup_warnings.append(f"{bak_ic.name}: {exc}")
    if modern_rollback_state is not None:
        for _, bak_f in modern_rollback_state.get("untouched_overwritten_backups", []):
            if bak_f.exists():
                try:
                    bak_f.unlink()
                except OSError as exc:
                    cleanup_warnings.append(f"{bak_f.name}: {exc}")
    cleanup_dirs: list[Path] = []
    cleanup_dirs.extend(bak for _, bak in flat_swapped_backups)
    cleanup_dirs.extend(bak for _, bak in overlay_overwritten_backups)
    if prune_old_generations:
        if modern_rollback_state is not None:
            cleanup_dirs.extend(modern_rollback_state["obsolete_old_chunk_dirs"])
        cleanup_dirs.extend(obsolete_old_overlays)
    for bak_dir in cleanup_dirs:
        if bak_dir.exists():
            try:
                shutil.rmtree(bak_dir)
            except OSError as exc:
                cleanup_warnings.append(f"{bak_dir.name}: {exc}")

    return {
        "market": mkt,
        "csr_mode": csr_mode,
        "n_equity_tickers": len(eq_tickers),
        "n_crypto_tickers": len(panel.symbols),
        "n_unified_tickers": len(unified_tickers),
        "modern": modern_rep,
        "century": century_rep,
        "blocks": blk_rep,
        "retained_old_chunk_dirs": (
            []
            if (prune_old_generations or modern_rollback_state is None)
            else [str(p) for p in modern_rollback_state["obsolete_old_chunk_dirs"]]
        ),
        "post_commit_cleanup_warnings": cleanup_warnings,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--binance-vision-dir", type=Path, default=DEFAULT_BINANCE_VISION)
    ap.add_argument("--binance-derivs-dir", type=Path, default=DEFAULT_BINANCE_DERIVS)
    ap.add_argument("--v11-daily-parquet", type=Path, default=DEFAULT_V11_DAILY)
    ap.add_argument("--v11-manifest", type=Path, default=DEFAULT_V11_MANIFEST)
    ap.add_argument("--v11-funding-parquet", type=Path, default=DEFAULT_V11_FUNDING)
    ap.add_argument("--csr-mode", choices=("overlay", "flat"), default="overlay")
    ap.add_argument("--include-usd-stables", action="store_true")
    ap.add_argument("--no-um-perp-only", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-adv-usd", type=float, default=100_000.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    root = refuse_sealed_path(args.data_root)
    mkt = args.market.upper()
    gdir = root / "grid" / mkt
    epochs = np.asarray(np.load(gdir / "session_epochs.npy"), dtype=np.int64)
    eq_tickers = [str(t) for t in json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))]

    panel = load_unified_crypto_panel(
        mkt,
        epochs,
        binance_vision_dir=args.binance_vision_dir,
        v11_crypto_daily_path=args.v11_daily_parquet if args.v11_daily_parquet.is_file() else None,
        v11_manifest_path=args.v11_manifest,
        v11_crypto_funding_path=(
            args.v11_funding_parquet if args.v11_funding_parquet.is_file() else None
        ),
        binance_derivs_dir=args.binance_derivs_dir if args.binance_derivs_dir.is_dir() else None,
        exclude_usd_stables=not args.include_usd_stables,
        include_um_perp_only=not args.no_um_perp_only,
        existing_equity_tickers=eq_tickers,
        threads=args.threads,
    )
    if args.dry_run:
        flags = compute_crypto_causal_flags(panel, min_adv_usd=args.min_adv_usd)
        targets = compute_crypto_causal_targets(panel)
        _, dm = compute_crypto_asset_derivs_v14(panel)
        ch_obs = {
            name: int(dm[:, :, j].sum()) for j, name in enumerate(CRYPTO_ASSET_DERIVS_FEATURE_NAMES)
        }
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "market": mkt,
                    "n_crypto_symbols": panel.n_assets,
                    "n_active_sessions": int(flags["traded_mask"].any(axis=1).sum()),
                    "n_crypto_rows": int(flags["traded_mask"].sum()),
                    "n_target_valid_rows": int(targets["target_valid_mask"].sum()),
                    "n_quarantined_rows": int(targets["quarantine_mask"].sum()),
                    "n_investable_rows": int(flags["is_investable_liq"].sum()),
                    "derivs_channel_obs": ch_obs,
                    "metadata": dict(panel.metadata),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    rep = merge_crypto_into_market_v14(
        market=mkt,
        data_root=root,
        panel=panel,
        csr_mode=args.csr_mode,
        device=args.device,
        min_adv_usd=args.min_adv_usd,
    )
    print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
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

_STATE = Path.home() / ".local" / "state" / "mars-titan"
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
DEFAULT_V11_FUNDING = (
    _STATE
    / "dataset_v11_crypto_24x7_pre2024"
    / "CRYPTO"
    / "derivados"
    / "funding_rate_pre2024.parquet"
)


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=indent, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _tickers_sha256(tickers: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps([str(t) for t in tickers]).encode("utf-8")).hexdigest()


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
) -> dict[str, torch.Tensor] | None:
    """Build crypto-only row tensors matching ``eq_sess`` keys & broadcast columns exactly."""
    traded = np.asarray(base["traded_mask"][pidx], dtype=bool)
    c_act = np.nonzero(traded)[0]
    n_c = int(c_act.size)
    if n_c == 0:
        return None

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

    # Targets & causal masks
    y_row = np.asarray(base["target_y"][pidx, c_act], dtype=np.float32)
    tv = np.asarray(base["target_valid_mask"][pidx, c_act], dtype=bool) & np.isfinite(y_row)
    y6 = np.zeros((n_c, int(eq_sess["target_returns"].shape[-1])), dtype=np.float32)
    y6[:, 0] = np.where(tv, y_row, np.float32(0.0)).astype(np.float32)
    h6 = np.zeros((n_c, int(eq_sess["horizon_mask"].shape[-1])), dtype=np.float32)
    h6[:, 0] = tv.astype(np.float32)

    mm_dtype = eq_sess["modality_mask"].dtype
    mm_t = torch.from_numpy(np.asarray(base["mod_mask"][pidx, c_act], dtype=bool)).to(
        dtype=mm_dtype
    )

    out: dict[str, torch.Tensor] = {
        "asset_ids": torch.from_numpy((int(n_eq_total) + c_act).astype(np.int64)),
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
    if "high_snr_context" in eq_sess:
        ctx_dim = int(eq_sess["high_snr_context"].shape[-1])
        eq_ctx = eq_sess["high_snr_context"].detach().cpu().numpy()
        ctx = np.zeros((n_c, ctx_dim), dtype=np.float32)
        # Preserve broadcast prefix [0:4] + crypto exposures [4:]
        ctx_bc = cmeta_keys.get("high_snr_context", {}).get("broadcast_cols") or [0, 1, 2, 3]
        for col in ctx_bc:
            ci = int(col)
            if 0 <= ci < ctx_dim:
                ctx[:, ci] = eq_ctx[0, ci]
        rem_start = min(4, ctx_dim)
        rem_k = min(ctx_dim - rem_start, exp_s.shape[-1])
        if rem_k > 0:
            ctx[:, rem_start : rem_start + rem_k] = exp_s[:, :rem_k]
        out["high_snr_context"] = torch.from_numpy(ctx)
    if "context" in eq_sess:
        out["context"] = out["high_snr_context"].clone()
    if "modality_present" in eq_sess:
        out["modality_present"] = mm_t.clone()
    return out


def merge_crypto_into_modern_store(
    modern_store_dir: Path | str,
    *,
    panel: UnifiedCryptoPanel,
    base_tensors: Mapping[str, np.ndarray],
    eq_tickers: Sequence[str],
) -> dict[str, Any]:
    """Atomically merge crypto rows into ``store/{MKT}/modern`` 1 chunk at a time (~450 MiB peak).

    * Pre-crypto chunks (0 crypto rows): writes only a 128-byte empty ``is_crypto.npy``.
    * Active chunks: stages 1 chunk, verifies bit-exact 0.0 equity mutation on EVERY original
      equity row before atomic swap, and immediately deletes the old chunk directory.
    """
    root = refuse_sealed_path(modern_store_dir)
    man_p = root / "manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    meta = dict(manifest.get("meta") or {})
    if meta.get("crypto_unified_merged"):
        raise RuntimeError(f"store already crypto-merged (idempotency guard): {root}")

    store = SessionStore(root, max_open_chunks=2)
    orig_sessions = np.asarray(manifest["sessions"], dtype=np.int64).reshape(-1, 4)
    assert_pre2024_days(orig_sessions[:, 3], f"merge store {root}")
    day_to_pidx = {int(d): i for i, d in enumerate(panel.session_epochs.tolist())}
    n_eq_total = len(eq_tickers)

    new_chunks: list[dict[str, Any]] = []
    new_sessions: list[list[int]] = []
    n_chunks_untouched = 0
    n_chunks_merged = 0
    total_crypto_rows = 0
    total_equity_rows = 0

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
            # Fast zero-temp path: add 128-byte empty is_crypto.npy only!
            km_ic, sha_ic = _write_empty_bool_column(cdir, "is_crypto", int(cmeta["n_rows"]))
            cmeta_new = dict(cmeta)
            cmeta_new["keys"] = dict(cmeta["keys"])
            cmeta_new["keys"]["is_crypto"] = km_ic
            cmeta_new["sha256"] = dict(cmeta["sha256"])
            cmeta_new["sha256"]["is_crypto.npy"] = sha_ic
            new_chunks.append(cmeta_new)
            for si in s_indices.tolist():
                row_s = orig_sessions[si]
                new_sessions.append([cid, int(row_s[1]), int(row_s[2]), int(row_s[3])])
                total_equity_rows += int(row_s[2] - row_s[1])
            n_chunks_untouched += 1
            continue

        # Stage merged chunk in isolated temporary writer (peak disk = 1 chunk ~450 MiB!)
        stage_root = root / f".stage_chunk_{cid:05d}_{os.getpid()}"
        if stage_root.exists():
            shutil.rmtree(stage_root)
        writer = SessionStoreWriter(stage_root, chunk_rows=10**9, dedup_broadcast=True)
        eq_snapshots: list[tuple[int, dict[str, Any]]] = []
        cmeta_keys = cmeta["keys"]
        for si in s_indices.tolist():
            eq_sess = store.get(si)
            n_eq_s = int(eq_sess["asset_ids"].shape[0])
            total_equity_rows += n_eq_s
            pidx = day_to_pidx.get(int(orig_sessions[si, 3]), -1)
            c_rows = (
                _build_crypto_session_rows(
                    eq_sess=eq_sess,
                    cmeta_keys=cmeta_keys,
                    pidx=pidx,
                    n_eq_total=n_eq_total,
                    base=base_tensors,
                )
                if pidx >= 0
                else None
            )
            merged_sess: dict[str, Any] = {}
            if c_rows is None:
                for k, v in eq_sess.items():
                    merged_sess[k] = v
                merged_sess["is_crypto"] = torch.zeros((n_eq_s,), dtype=torch.bool)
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
                if not np.array_equal(orig_v.numpy(), chk_s[k][:n_eq_s].numpy()):
                    raise RuntimeError(
                        f"equity mutation detected on key={k!r} in chunk {cid} session {local_i}"
                    )

        # Atomic chunk directory swap + immediate cleanup of old chunk
        stage_chunk_dir = stage_root / stage_man["chunks"][0]["dir"]
        backup_dir = root / f".old_chunk_{cid:05d}_{os.getpid()}"
        os.replace(cdir, backup_dir)
        try:
            os.replace(stage_chunk_dir, cdir)
        except Exception:
            os.replace(backup_dir, cdir)
            raise
        shutil.rmtree(backup_dir)
        shutil.rmtree(stage_root)

        ch_entry = dict(stage_man["chunks"][0])
        ch_entry["dir"] = cmeta["dir"]
        new_chunks.append(ch_entry)
        for s_row in stage_man["sessions"]:
            new_sessions.append([cid, int(s_row[1]), int(s_row[2]), int(s_row[3])])
        n_chunks_merged += 1

    # Update manifest metadata atomically
    unified_tickers = [str(t) for t in eq_tickers] + list(panel.symbols)
    splits_meta = dict(meta.get("splits_meta") or {})
    splits_meta["tickers"] = unified_tickers
    splits_meta["n_equity_tickers"] = n_eq_total
    splits_meta["n_crypto_tickers"] = len(panel.symbols)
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
    _atomic_write_json(man_p, new_manifest)

    return {
        "store_dir": str(root),
        "n_sessions": len(new_sessions),
        "n_chunks_untouched": n_chunks_untouched,
        "n_chunks_merged": n_chunks_merged,
        "equity_rows": total_equity_rows,
        "crypto_rows": total_crypto_rows,
        "total_rows": new_manifest["n_rows"],
    }


def tag_century_store_is_crypto(century_store_dir: Path | str) -> dict[str, Any]:
    """Add 0-column empty ``is_crypto.npy`` (128 B/chunk, all-False) to a century store."""
    root = refuse_sealed_path(century_store_dir)
    man_p = root / "manifest.json"
    if not man_p.is_file():
        return {"skipped": True, "reason": "no_century_store"}
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    chunks_updated = 0
    new_chunks: list[dict[str, Any]] = []
    for cmeta in manifest["chunks"]:
        if "is_crypto" in cmeta["keys"]:
            new_chunks.append(cmeta)
            continue
        cdir = root / cmeta["dir"]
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
    return {"store_dir": str(root), "chunks_updated": chunks_updated}


def _pin_block_equity_tickers_subset(
    block_dir: Path,
    eq_tickers: Sequence[str],
    *,
    overlay_subdir: str | None = None,
) -> dict[str, Any]:
    """Pin existing equity CSR block to ``eq_tickers`` via ``tickers_subset.json`` (0 rewrite)."""
    man_p = block_dir / "manifest.json"
    if not man_p.is_file():
        return {"skipped": True}
    man = json.loads(man_p.read_text(encoding="utf-8"))
    changed = False
    if not man.get("tickers_subset_file"):
        sub_list = [str(t) for t in eq_tickers]
        if int(man.get("n_assets", len(sub_list))) != len(sub_list):
            raise ValueError(
                f"block {block_dir.name}: n_assets={man.get('n_assets')} "
                f"!= len(eq_tickers)={len(sub_list)}"
            )
        sub_p = block_dir / "tickers_subset.json"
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
        _atomic_write_json(man_p, man, indent=2)
    return {"block": block_dir.name, "overlay_dir": overlay_subdir, "updated": changed}


def _flat_stream_merge_csr_block(
    block_dir: Path,
    *,
    crypto_f: np.ndarray,
    crypto_m: np.ndarray,
    eq_tickers: Sequence[str],
    crypto_symbols: Sequence[str],
) -> dict[str, Any]:
    """Optional Option-2 flat single-CSR streaming merge (1 block at a time, O(NNZ))."""
    man_p = block_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if str(man.get("storage_format", "")).lower() != "csr":
        raise ValueError(f"flat merge requires CSR block: {block_dir}")
    se = np.asarray(np.load(block_dir / "session_epochs.npy"), dtype=np.int64)
    n_t = int(se.size)
    bitpack = bool(man.get("bitpack_mask", False))
    f_shape = tuple(int(d) for d in man["feat_shape"])
    m_shape = tuple(int(d) for d in man["mask_shape"])
    m_width = int(np.prod(m_shape)) if m_shape else 1

    # Map existing equity CSR local asset_ids to unified ticker indices
    if man.get("tickers_subset_file"):
        sub_tks = [str(t) for t in json.loads((block_dir / man["tickers_subset_file"]).read_text())]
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
    c_aids = c_aids_loc.astype(np.int32) + np.int32(len(eq_tickers))
    c_mask = (
        pack_mask_bits(c_mask_raw.reshape(c_mask_raw.shape[0], m_width)) if bitpack else c_mask_raw
    )

    stage_dir = block_dir.with_name(f".{block_dir.name}.flat_merge_{os.getpid()}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    tot_nnz = int(eq_indptr[-1]) + int(c_indptr[-1])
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
            if eq_lut is not None:
                ea = eq_lut[ea]
                if ne > 1 and bool(np.any(ea[1:] <= ea[:-1])):
                    ord_e = np.argsort(ea, kind="stable")
                    ea = ea[ord_e]
                    ef = ef[ord_e]
                    em = em[ord_e]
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
) -> dict[str, Any]:
    """End-to-end atomic crypto merge into an existing V14 market directory."""
    t0 = time.monotonic()
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}; expected 'US' or 'CN'")
    root = refuse_sealed_path(data_root)
    modern_dir = root / "store" / mkt / "modern"
    modern_manifest_path = modern_dir / "manifest.json"
    if modern_manifest_path.is_file():
        modern_manifest = json.loads(modern_manifest_path.read_text(encoding="utf-8"))
        modern_meta = dict(modern_manifest.get("meta") or {})
        if modern_meta.get("crypto_unified_merged"):
            raise RuntimeError(
                f"store already crypto-merged (idempotency guard): {modern_manifest_path}"
            )
    gdir = root / "grid" / mkt
    eq_tickers = [str(t) for t in json.loads((gdir / "tickers.json").read_text(encoding="utf-8"))]
    eq_set = {t.upper() for t in eq_tickers}
    coll = sorted(set(panel.symbols) & eq_set)
    if coll:
        raise ValueError(f"crypto/equity ticker collision: {coll[:10]}")

    # 1. Compute base tensors & 5 per-asset crypto blocks
    base = compute_crypto_base_tensors(panel, device=device, min_adv_usd=min_adv_usd)
    blk_tensors = compute_crypto_per_asset_blocks(panel, device=device)

    # 2. Merge store/{MKT}/modern (atomic 1-chunk-at-a-time) & tag century
    modern_rep = merge_crypto_into_modern_store(
        root / "store" / mkt / "modern",
        panel=panel,
        base_tensors=base,
        eq_tickers=eq_tickers,
    )
    century_rep = tag_century_store_is_crypto(root / "store" / mkt / "century")

    # 3. Integrate per-asset CSR blocks + standalone crypto_asset_derivs_v14
    b_root = root / "blocks" / mkt
    blk_rep: dict[str, Any] = {}
    if (b_root / "quantmind_v2" / "manifest.json").is_file():
        blk_rep["quantmind_v2"] = _pin_block_equity_tickers_subset(
            b_root / "quantmind_v2", eq_tickers, overlay_subdir=None
        )

    if csr_mode == "overlay":
        ov_mans = write_crypto_overlay_csr_blocks(
            b_root,
            panel=panel,
            block_tensors=blk_tensors,
            overlay_subdir="crypto_overlay",
            allow_dead_on_crypto_overlay=True,
            allow_dead_on_derivs=allow_dead_on_derivs,
        )
        for bname in ("quant34_v2", "ta_stat_factor_v14", "intraday_10tf_v2", "intraday_traj_v2"):
            if (b_root / bname / "manifest.json").is_file() and bname in ov_mans:
                blk_rep[bname] = _pin_block_equity_tickers_subset(
                    b_root / bname, eq_tickers, overlay_subdir="crypto_overlay"
                )
        blk_rep[CRYPTO_ASSET_DERIVS_BLOCK_NAME] = {
            "nnz": ov_mans[CRYPTO_ASSET_DERIVS_BLOCK_NAME]["nnz"],
            "n_assets": ov_mans[CRYPTO_ASSET_DERIVS_BLOCK_NAME]["n_assets"],
        }
    elif csr_mode == "flat":
        for bname in ("quant34_v2", "ta_stat_factor_v14", "intraday_10tf_v2", "intraday_traj_v2"):
            if (b_root / bname / "manifest.json").is_file() and bname in blk_tensors:
                cf, cm = blk_tensors[bname]
                man_f = _flat_stream_merge_csr_block(
                    b_root / bname,
                    crypto_f=cf,
                    crypto_m=cm,
                    eq_tickers=eq_tickers,
                    crypto_symbols=panel.symbols,
                )
                blk_rep[bname] = {"nnz": man_f["nnz"], "mode": "flat"}
        df, dm = blk_tensors[CRYPTO_ASSET_DERIVS_BLOCK_NAME]
        from mars_titan.data.crypto_unified_v14 import write_crypto_asset_derivs_csr

        d_man = write_crypto_asset_derivs_csr(
            b_root / CRYPTO_ASSET_DERIVS_BLOCK_NAME,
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
    else:
        raise ValueError(f"unsupported csr_mode {csr_mode!r}")

    # 4. Atomically update grid/{MKT}/tickers.json last (after all blocks have pinned subsets!)
    unified_tickers = eq_tickers + list(panel.symbols)
    _atomic_write_json(gdir / "tickers.json", unified_tickers)

    return {
        "market": mkt,
        "csr_mode": csr_mode,
        "n_equity_tickers": len(eq_tickers),
        "n_crypto_tickers": len(panel.symbols),
        "n_unified_tickers": len(unified_tickers),
        "modern": modern_rep,
        "century": century_rep,
        "blocks": blk_rep,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--binance-vision-dir", type=Path, default=DEFAULT_BINANCE_VISION)
    ap.add_argument("--binance-derivs-dir", type=Path, default=DEFAULT_BINANCE_DERIVS)
    ap.add_argument("--v11-daily-parquet", type=Path, default=DEFAULT_V11_DAILY)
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

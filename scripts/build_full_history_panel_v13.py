#!/usr/bin/env python3
"""Full-history multi-year panel builder (v13): all pre-2024 sessions, bounded memory.

The reference builder (`build_multiyear_panel_from_disk_ro`, phase-2 lab) materialises the
whole `[T, N]` grid at once. For the complete US history (6,037 x 4,213) that needs far more
RAM than is available, so this script drives the *unmodified* reference builder over overlapping
time chunks and stitches the results:

* each chunk covers `[start - warmup, end + tail)`; only rows `[start, end)` are kept, so rolling
  windows are warm and next-session labels of the last kept row are present;
* D3 (`v2_full_33`) is not recomputed per chunk: it is read from the full-history D3 memmap that
  already exists on disk (bit-identical to what the reference builder produces for the full grid);
* the output is one `.npy` per panel key (memory-mappable) plus `meta.json`.

Nothing is written outside `--out-dir`; the reference lab module is imported read-only.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PRE_2024_EPOCH_DAY = 19723
D3_DIM = 33
PANEL_ARRAY_KEYS: tuple[str, ...] = (
    "active_mask",
    "base_prices",
    "fund_compact",
    "news_compact",
    "charts_compact",
    "mod_mask",
    "d2_asset_31",
    "d2_regime_18",
    "target_y",
    "realized_vol",
    "adv_usd",
    "exposures",
    "rmt_loadings",
)


def plan_chunks(n_sessions: int, *, chunk_new: int, warmup: int, tail: int) -> list[dict[str, int]]:
    """Return chunk windows covering `[0, n_sessions)` exactly once in their kept ranges.

    Each entry has `build_start <= keep_start < keep_end <= build_end` with
    `build_start = max(0, keep_start - warmup)` and `build_end = min(n, keep_end + tail)`.
    """
    if n_sessions <= 0:
        raise ValueError("n_sessions must be positive")
    if chunk_new <= 0 or warmup < 0 or tail < 0:
        raise ValueError("chunk_new must be > 0 and warmup/tail >= 0")
    out: list[dict[str, int]] = []
    keep_start = 0
    while keep_start < n_sessions:
        keep_end = min(n_sessions, keep_start + chunk_new)
        # Avoid a tiny trailing chunk: merge it into the previous one.
        if n_sessions - keep_end < max(1, chunk_new // 4):
            keep_end = n_sessions
        out.append(
            {
                "keep_start": keep_start,
                "keep_end": keep_end,
                "build_start": max(0, keep_start - warmup),
                "build_end": min(n_sessions, keep_end + tail),
            }
        )
        keep_start = keep_end
    return out


def _epoch_to_iso(day: int) -> str:
    return (datetime.date(1970, 1, 1) + datetime.timedelta(days=int(day))).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class _D3ZeroStub:
    """Stand-in for the streaming D3 materialiser: D3 is taken from the full-history memmap."""

    def __init__(self, **_: Any) -> None:
        pass

    def materialize_panel(self, *, output_dir: Any, session_dates: Any, tickers: Any, **_: Any):
        arr = np.zeros((len(session_dates), len(tickers), D3_DIM), dtype=np.float16)
        np.save(Path(output_dir) / "enriched_v2_full.npy", arr)
        return {}


def _marker_save(_obj: Any, target: Any, *_args: Any, **_kwargs: Any) -> None:
    """Stand-in for `torch.save` that writes a tiny marker instead of pickling the panel."""
    Path(target).write_bytes(b"panel arrays were copied from memory; no pickle was written\n")


def build_chunked_panel(
    market: str,
    *,
    out_dir: Path,
    lab_dir: Path,
    d3_dir: Path,
    chunk_new: int,
    warmup: int,
    tail: int = 5,
    max_workers: int = 6,
    keep_chunk_cache: bool = False,
    skip_chunk_pt: bool = False,
) -> dict[str, Any]:
    import torch

    if skip_chunk_pt and keep_chunk_cache:
        raise ValueError("skip_chunk_pt writes no reusable cache: do not combine with keep")

    mkt = str(market).upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_chunks"
    work_dir.mkdir(exist_ok=True)

    with np.load(str(d3_dir / f"universe_index_{mkt}.npz"), allow_pickle=False) as iz:
        g_epochs = np.asarray(iz["session_epochs"], dtype=np.int64)
        g_tickers = [str(t) for t in iz["tickers"].tolist()]
    if int(g_epochs.max()) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError("seal violation in universe index")
    n_t, n_a = int(len(g_epochs)), int(len(g_tickers))
    chunks = plan_chunks(n_t, chunk_new=chunk_new, warmup=warmup, tail=tail)

    sys.path.insert(0, str(lab_dir))
    import wave5_multiyear_scaling_hpo_lab as lab  # read-only reference builder

    orig_limit = lab.PRE_2024_DATE_LIMIT
    lab.StreamingFullHistoryMaterializer = _D3ZeroStub

    def _zero_d3(open_p: Any, *_: Any, **__: Any) -> Any:
        return torch.zeros((open_p.shape[0], open_p.shape[1], D3_DIM), dtype=torch.float32)

    lab.enrich_v2_full_torch = _zero_d3

    mm: dict[str, np.ndarray] = {}
    t0 = time.time()
    chunk_log: list[dict[str, Any]] = []
    try:
        for ci, ch in enumerate(chunks):
            b0, b1, k0, k1 = ch["build_start"], ch["build_end"], ch["keep_start"], ch["keep_end"]
            limit_iso = orig_limit if b1 >= n_t else _epoch_to_iso(int(g_epochs[b1]))
            lab.PRE_2024_DATE_LIMIT = limit_iso
            cache_dir = work_dir / f"chunk_{ci:02d}"
            cache_dir.mkdir(exist_ok=True)
            n_build = b1 - b0
            tc = time.time()
            # max_sessions=0 keeps every date before the limit (first chunk starts at index 0).
            # The reference builder pickles the whole panel into one .pt before returning it; for a
            # full-history pass that transient copy is tens of GB. The arrays are taken from the
            # returned dict anyway, so the pickle can be replaced by a marker file.
            real_save = torch.save
            if skip_chunk_pt:
                torch.save = _marker_save
            try:
                panel = lab.build_multiyear_panel_from_disk_ro(
                    mkt,
                    max_assets=0,
                    max_sessions=(0 if b0 == 0 else n_build),
                    max_workers=int(max_workers),
                    cache_dir=cache_dir,
                )
            finally:
                torch.save = real_save
            p_epochs = np.asarray(panel["session_epochs"], dtype=np.int64)
            if [str(t) for t in panel["tickers"]] != g_tickers:
                raise RuntimeError(f"ticker order mismatch in chunk {ci}")
            if not np.array_equal(p_epochs, g_epochs[b0:b1]):
                raise RuntimeError(
                    f"date grid mismatch in chunk {ci}: got {len(p_epochs)} sessions "
                    f"[{p_epochs[0]}..{p_epochs[-1]}], expected {n_build} "
                    f"[{g_epochs[b0]}..{g_epochs[b1 - 1]}]"
                )
            lo, hi = k0 - b0, k1 - b0
            for key in PANEL_ARRAY_KEYS:
                src = np.asarray(panel[key])
                if key not in mm:
                    mm[key] = np.lib.format.open_memmap(
                        str(out_dir / f"{key}.npy"),
                        mode="w+",
                        dtype=src.dtype,
                        shape=(n_t, *src.shape[1:]),
                    )
                mm[key][k0:k1] = src[lo:hi]
            chunk_log.append({**ch, "limit_iso": limit_iso, "seconds": round(time.time() - tc, 1)})
            print(
                f"[PANEL-V13][{mkt}] chunk {ci + 1}/{len(chunks)} build=[{b0},{b1}) "
                f"keep=[{k0},{k1}) limit={limit_iso} done in {time.time() - tc:.1f}s",
                flush=True,
            )
            del panel
            gc.collect()
            if not keep_chunk_cache:
                shutil.rmtree(cache_dir, ignore_errors=True)
    finally:
        lab.PRE_2024_DATE_LIMIT = orig_limit

    for arr in mm.values():
        arr.flush()

    # D3 from the full-history memmap (already on disk), stored like the reference panel (fp16).
    with np.load(str(d3_dir / f"universe_index_{mkt}.npz"), allow_pickle=False) as iz:
        d3_epochs = np.asarray(iz["session_epochs"], dtype=np.int64)
    d3_mm = np.load(str(d3_dir / "enriched_v2_full.npy"), mmap_mode="r")
    if d3_mm.shape != (n_t, n_a, D3_DIM) or not np.array_equal(d3_epochs, g_epochs):
        raise RuntimeError(f"unexpected D3 memmap layout {d3_mm.shape}")
    v2 = np.lib.format.open_memmap(
        str(out_dir / "v2_full_33.npy"), mode="w+", dtype=np.float16, shape=(n_t, n_a, D3_DIM)
    )
    step = 256
    for i0 in range(0, n_t, step):
        v2[i0 : i0 + step] = np.asarray(d3_mm[i0 : i0 + step]).astype(np.float16)
    v2.flush()

    np.save(out_dir / "session_epochs.npy", g_epochs.astype(np.int32))
    (out_dir / "tickers.json").write_text(json.dumps(g_tickers), encoding="utf-8")
    meta = {
        "schema": "multiyear_panel_v13_chunked",
        "market": mkt,
        "n_sessions": n_t,
        "n_assets": n_a,
        "first_day": int(g_epochs[0]),
        "last_day": int(g_epochs[-1]),
        "chunk_new": int(chunk_new),
        "warmup": int(warmup),
        "tail": int(tail),
        "chunks": chunk_log,
        "d3_source": "full_d3_noise_purity/enriched_v2_full.npy",
        "universe_rule": "legacy: traded & next-session label finite; traded = mod_mask[..., 0]",
        "seconds_total": round(time.time() - t0, 1),
        "sha256": {
            f"{k}.npy": _sha256_file(out_dir / f"{k}.npy")
            for k in (*PANEL_ARRAY_KEYS, "v2_full_33", "session_epochs")
        },
    }
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "meta.json")
    if not keep_chunk_cache:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[PANEL-V13][{mkt}] COMPLETE T={n_t} N={n_a} in {time.time() - t0:.1f}s", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chunked full-history panel builder (v13)")
    p.add_argument("--market", required=True, choices=("US", "CN"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--lab-dir", required=True)
    p.add_argument("--d3-dir", required=True)
    p.add_argument("--chunk-new", type=int, default=1244)
    p.add_argument("--warmup", type=int, default=756)
    p.add_argument("--tail", type=int, default=5)
    p.add_argument("--max-workers", type=int, default=6)
    p.add_argument("--keep-chunk-cache", action="store_true")
    p.add_argument(
        "--skip-chunk-pt",
        action="store_true",
        help="do not pickle each chunk panel (saves tens of GB of transient memory)",
    )
    ns = p.parse_args(argv)
    build_chunked_panel(
        ns.market,
        out_dir=Path(ns.out_dir),
        lab_dir=Path(ns.lab_dir),
        d3_dir=Path(ns.d3_dir),
        chunk_new=ns.chunk_new,
        warmup=ns.warmup,
        tail=ns.tail,
        max_workers=ns.max_workers,
        keep_chunk_cache=ns.keep_chunk_cache,
        skip_chunk_pt=ns.skip_chunk_pt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

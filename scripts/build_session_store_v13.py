#!/usr/bin/env python3
"""Build the v13 disk-backed session stores (modern + historical) for one market.

Modern sessions are produced by the *reference* code paths, window by window, so no feature
logic is re-implemented here:

    panel window -> build_full_history_splits_from_panel (D2 + D3 + noise purity)
                 -> attach_external_multimodal_to_splits (28 regime + 12 asset channels)
                 -> attach_master_v8_to_splits           (master v10 modalities)

Every step is a per-session lookup by (day, ticker), so processing in windows yields exactly
the sessions a single pass would. Historical sessions are streamed with
`iter_continuous_century_sessions` (bit-identical to the reference prepend, no asset cap).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.dataset_v13 import iter_continuous_century_sessions  # noqa: E402
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter  # noqa: E402

PRE_2024_EPOCH_DAY = 19723
PANEL_KEYS: tuple[str, ...] = (
    "active_mask",
    "base_prices",
    "fund_compact",
    "news_compact",
    "charts_compact",
    "mod_mask",
    "d2_asset_31",
    "d2_regime_18",
    "v2_full_33",
    "target_y",
    "realized_vol",
    "adv_usd",
    "exposures",
    "rmt_loadings",
)


def panel_pt_to_dir(panel_pt: Path, out_dir: Path) -> None:
    """Explode a monolithic reference panel `.pt` into one `.npy` per key (same values)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = torch.load(panel_pt, map_location="cpu", weights_only=False)
    for key in PANEL_KEYS:
        np.save(out_dir / f"{key}.npy", np.asarray(panel[key]))
    np.save(out_dir / "session_epochs.npy", np.asarray(panel["session_epochs"], dtype=np.int32))
    (out_dir / "tickers.json").write_text(
        json.dumps([str(t) for t in panel["tickers"]]), encoding="utf-8"
    )
    meta = {
        "schema": "multiyear_panel_v13_from_monolithic_pt",
        "market": str(panel["market"]),
        "n_sessions": int(len(panel["session_epochs"])),
        "n_assets": int(len(panel["tickers"])),
        "source_pt": panel_pt.name,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    del panel
    gc.collect()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _window_bounds(n: int, window: int, min_tail: int = 32) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    lo = 0
    while lo < n:
        hi = min(n, lo + window)
        if n - hi < min_tail:
            hi = n
        out.append((lo, hi))
        lo = hi
    return out


def iter_modern_sessions(
    *,
    market: str,
    panel_dir: Path,
    d3_dir: Path,
    ext_dir: Path,
    v10_dir: Path,
    window: int,
    meta_out: dict[str, Any],
    bounds: list[tuple[int, int]] | None = None,
    label: str = "window",
) -> Iterator[dict[str, torch.Tensor]]:
    import run_wave7_noise_and_variants_gpu_fp32 as w7
    import train_and_certify_5families_fp32 as s6

    mkt = market.upper()
    epochs = np.load(panel_dir / "session_epochs.npy")
    tickers = json.loads((panel_dir / "tickers.json").read_text(encoding="utf-8"))
    if int(epochs.max()) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError("seal violation in panel")
    mm = {k: np.load(panel_dir / f"{k}.npy", mmap_mode="r") for k in PANEL_KEYS}
    n_t = int(len(epochs))
    last_day = -1
    with tempfile.TemporaryDirectory(prefix=f"v13_win_{mkt}_") as td:
        for wi, (lo, hi) in enumerate(bounds or _window_bounds(n_t, window)):
            t0 = time.time()
            win = {k: np.ascontiguousarray(mm[k][lo:hi]) for k in PANEL_KEYS}
            win["market"] = mkt
            win["session_epochs"] = np.asarray(epochs[lo:hi], dtype=np.int32)
            win["tickers"] = list(tickers)
            win_pt = Path(td) / "window.pt"
            torch.save(win, win_pt)
            del win
            splits = w7.build_full_history_splits_from_panel(
                market=mkt,
                panel_pt=win_pt,
                full_d3_mkt_dir=d3_dir,
                include_noise_purity=True,
                n_train_sessions=999_999,
                n_val_sessions=1,
                n_cal_sessions=1,
                n_eval_sessions=1,
            )
            splits = s6.attach_external_multimodal_to_splits(splits, ext_dir, market=mkt)
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"
            splits = s6.attach_master_v8_to_splits(splits, v10_dir, market=mkt)
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+MASTER_V10"
            sessions = [*splits["train"], *splits["val"], *splits["cal"], *splits["eval"]]
            smeta = {
                k: _jsonable(v)
                for k, v in splits.items()
                if k not in ("train", "val", "cal", "eval")
            }
            if not meta_out:
                meta_out.update(smeta)
            else:
                for key in (
                    "dims",
                    "enrichment_mode",
                    "tickers",
                    "daily_v9_dims",
                    "dataset_sha256",
                ):
                    if smeta.get(key) != meta_out.get(key):
                        raise RuntimeError(f"split metadata {key!r} changed in window {wi}")
            days = [int(s["day_int"]) for s in sessions]
            if (
                len(set(days)) != len(days)
                or days != sorted(days)
                or (days and days[0] <= last_day)
            ):
                raise RuntimeError(f"window {wi}: sessions are not strictly chronological")
            if days:
                last_day = days[-1]
            print(
                f"[STORE-V13][{mkt}] {label} {wi} panel=[{lo},{hi}) sessions={len(sessions)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
            yield from sessions
            del splits, sessions
            gc.collect()


def _content_sha(store_root: Path) -> str:
    man = json.loads((store_root / "manifest.json").read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for ch in man["chunks"]:
        for fname in sorted(ch["sha256"]):
            h.update(f"{ch['dir']}/{fname}:{ch['sha256'][fname]}\n".encode())
    return h.hexdigest()


def build_market_stores(
    market: str,
    *,
    panel_dir: Path,
    d3_dir: Path,
    ext_dir: Path,
    v10_dir: Path,
    century_pt: Path | None,
    out_root: Path,
    window: int = 256,
    chunk_rows: int = 400_000,
    parts: tuple[str, ...] = ("modern", "century"),
    century_name: str = "century",
) -> dict[str, Any]:
    mkt = market.upper()
    root = out_root / "store" / mkt
    rep_p = root / "build_report.json"
    report: dict[str, Any] = (
        json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {"market": mkt}
    )
    if "modern" in parts:
        report["modern"], splits_meta, first_session = _build_modern_store(
            mkt,
            panel_dir=panel_dir,
            d3_dir=d3_dir,
            ext_dir=ext_dir,
            v10_dir=v10_dir,
            out_root=out_root,
            window=window,
            chunk_rows=chunk_rows,
        )
        print(f"[STORE-V13][{mkt}] modern done: {report['modern']}", flush=True)
    else:
        existing = SessionStore(root / "modern")
        splits_meta = dict(existing.meta.get("splits_meta") or {})
        first_session = existing.get(0)

    if "century" in parts and century_pt is not None:
        report[century_name] = _build_century_store(
            mkt,
            century_pt=century_pt,
            store_dir=root / century_name,
            splits_meta=splits_meta,
            first_session=first_session,
            chunk_rows=chunk_rows,
        )
        print(f"[STORE-V13][{mkt}] {century_name} done: {report[century_name]}", flush=True)

    rep_p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _build_modern_store(
    mkt: str,
    *,
    panel_dir: Path,
    d3_dir: Path,
    ext_dir: Path,
    v10_dir: Path,
    out_root: Path,
    window: int,
    chunk_rows: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
    root = out_root / "store" / mkt
    splits_meta: dict[str, Any] = {}
    first_session: dict[str, torch.Tensor] | None = None
    t0 = time.time()
    writer = SessionStoreWriter(root / "modern", chunk_rows=chunk_rows)
    n_mod = 0
    for sess in iter_modern_sessions(
        market=mkt,
        panel_dir=panel_dir,
        d3_dir=d3_dir,
        ext_dir=ext_dir,
        v10_dir=v10_dir,
        window=window,
        meta_out=splits_meta,
    ):
        if first_session is None:
            first_session = {
                k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in sess.items()
            }
        writer.append(sess)
        n_mod += 1
    gdir = out_root / "grid" / mkt
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / "session_epochs.npy", np.load(panel_dir / "session_epochs.npy"))
    (gdir / "tickers.json").write_text(
        (panel_dir / "tickers.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    panel_meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    writer._meta.update(  # noqa: SLF001 - metadata is only known after the first window
        {"market": mkt, "splits_meta": splits_meta, "panel_meta": panel_meta}
    )
    man = writer.close()
    if first_session is None:
        raise RuntimeError("the panel produced no valid session")
    info = {
        "sessions": n_mod,
        "rows": man["n_rows"],
        "first_day": man["first_day"],
        "last_day": man["last_day"],
        "chunks": len(man["chunks"]),
        "seconds": round(time.time() - t0, 1),
        "content_sha256": _content_sha(root / "modern"),
    }
    return info, splits_meta, first_session


def _build_century_store(
    mkt: str,
    *,
    century_pt: Path,
    store_dir: Path,
    splits_meta: dict[str, Any],
    first_session: dict[str, torch.Tensor],
    chunk_rows: int,
) -> dict[str, Any]:
    t1 = time.time()
    try:
        payload = torch.load(century_pt, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(century_pt, map_location="cpu", weights_only=False)
    cw = SessionStoreWriter(store_dir, chunk_rows=chunk_rows)
    n_c = 0
    for sess in iter_continuous_century_sessions(
        payload,
        market=mkt,
        dims=splits_meta["dims"],
        modern_tickers=splits_meta.get("tickers") or [],
        first_modern_session=first_session,
        daily_v9_dims=splits_meta.get("daily_v9_dims"),
        daily_v9_regime_names=splits_meta.get("daily_v9_regime_names"),
        max_assets_per_session=0,
    ):
        cw.append(sess)
        n_c += 1
    cw._meta.update(  # noqa: SLF001
        {
            "market": mkt,
            "century_pt": str(century_pt),
            "century_pt_sha256": _sha256_path(century_pt),
            "asset_cap": 0,
        }
    )
    cman = cw.close()
    del payload
    gc.collect()
    return {
        "sessions": n_c,
        "rows": cman["n_rows"],
        "first_day": cman["first_day"],
        "last_day": cman["last_day"],
        "chunks": len(cman["chunks"]),
        "seconds": round(time.time() - t1, 1),
        "content_sha256": _content_sha(store_dir),
        "source_pt": str(century_pt),
    }


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_store_by_ranges(
    market: str,
    *,
    store_root: Path,
    panel_dir: Path,
    d3_dir: Path,
    ext_dir: Path,
    v10_dir: Path,
    n_ranges: int,
    build_window: int,
) -> dict[str, Any]:
    """Compare EVERY stored modern session with the reference code run over long ranges.

    The reference is recomputed in `n_ranges` contiguous passes whose inner boundaries are shifted
    so that none coincides with a boundary of the windows used to build the store. Memory stays
    bounded by one range while every session is still checked byte for byte.
    """
    mkt = market.upper()
    store = SessionStore(store_root / "modern")
    n_t = int(len(np.load(panel_dir / "session_epochs.npy")))
    k = max(1, int(n_ranges))
    cuts = [0]
    for j in range(1, k):
        c = int(round(j * n_t / k))
        if build_window > 0 and c % build_window == 0:
            c += build_window // 2
        cuts.append(min(max(c, cuts[-1] + 1), n_t - 1))
    cuts.append(n_t)
    bounds = [(cuts[j], cuts[j + 1]) for j in range(k)]
    if build_window > 0:
        inner = [lo for lo, _ in bounds[1:]]
        if any(c % build_window == 0 for c in inner):
            raise RuntimeError("verification ranges must not share boundaries with build windows")
    idx = 0
    n_tensors = 0
    meta: dict[str, Any] = {}
    for want in iter_modern_sessions(
        market=mkt,
        panel_dir=panel_dir,
        d3_dir=d3_dir,
        ext_dir=ext_dir,
        v10_dir=v10_dir,
        window=0,
        meta_out=meta,
        bounds=bounds,
        label="verify-range",
    ):
        if idx >= len(store):
            raise RuntimeError("reference yields more sessions than the store holds")
        got = store.get(idx)
        if set(got) != set(want):
            raise RuntimeError(f"key set differs at session {idx}")
        for key, val in want.items():
            if got[key].dtype != val.dtype or got[key].shape != val.shape:
                raise RuntimeError(f"dtype/shape differs at session {idx} key {key}")
            if got[key].numpy().tobytes() != val.numpy().tobytes():
                raise RuntimeError(f"bytes differ at session {idx} key {key}")
            n_tensors += 1
        idx += 1
    if idx != len(store):
        raise RuntimeError(f"reference yields {idx} sessions, store holds {len(store)}")
    stored_meta = store.meta.get("splits_meta") or {}
    for key in ("dims", "enrichment_mode", "tickers", "daily_v9_dims", "dataset_sha256"):
        if meta.get(key) != stored_meta.get(key):
            raise RuntimeError(f"split metadata {key!r} differs from the stored one")
    return {
        "market": mkt,
        "ranges": bounds,
        "modern_sessions": idx,
        "modern_tensors_bit_equal": n_tensors,
        "files_hash_checked": store.verify_files(),
    }


def verify_store_against_reference(
    market: str,
    *,
    store_root: Path,
    panel_pt: Path,
    d3_dir: Path,
    ext_dir: Path,
    v10_dir: Path,
    century_pt: Path | None,
    max_sessions: int = 0,
) -> dict[str, Any]:
    """Rebuild sessions with the reference code in ONE pass; compare every byte with the store."""
    import run_wave7_noise_and_variants_gpu_fp32 as w7
    import train_and_certify_5families_fp32 as s6

    from mars_titan.data.dual_complete_datasets_v10 import prepend_continuous_century_to_splits

    mkt = market.upper()
    splits = w7.build_full_history_splits_from_panel(
        market=mkt,
        panel_pt=panel_pt,
        full_d3_mkt_dir=d3_dir,
        include_noise_purity=True,
        n_train_sessions=999_999,
        n_val_sessions=120,
        n_cal_sessions=120,
        n_eval_sessions=252,
    )
    splits = s6.attach_external_multimodal_to_splits(splits, ext_dir, market=mkt)
    splits = s6.attach_master_v8_to_splits(splits, v10_dir, market=mkt)
    modern_ref = [*splits["train"], *splits["val"], *splits["cal"], *splits["eval"]]
    store = SessionStore(store_root / "modern")
    out: dict[str, Any] = {"market": mkt, "modern_ref": len(modern_ref), "modern_store": len(store)}
    if len(modern_ref) != len(store):
        raise RuntimeError(
            f"session count differs: reference {len(modern_ref)} vs store {len(store)}"
        )
    idx = (
        range(len(store))
        if max_sessions <= 0
        else range(max(0, len(store) - max_sessions), len(store))
    )
    n_tensors = 0
    for i in idx:
        got, want = store.get(i), modern_ref[i]
        if set(got) != set(want):
            raise RuntimeError(f"key set differs at modern session {i}")
        for key, val in want.items():
            if got[key].dtype != val.dtype or got[key].shape != val.shape:
                raise RuntimeError(f"dtype/shape differs at modern session {i} key {key}")
            if got[key].numpy().tobytes() != val.numpy().tobytes():
                raise RuntimeError(f"bytes differ at modern session {i} key {key}")
            n_tensors += 1
    out["modern_tensors_bit_equal"] = n_tensors
    if century_pt is not None:
        ref = prepend_continuous_century_to_splits(
            {**splits, "train": list(splits["train"])},
            century_pt,
            market=mkt,
            max_pre_sessions=0,
            max_assets_per_session=0,
        )
        n_pre = int(ref.get("continuous_century_prepended", 0))
        cstore = SessionStore(store_root / "century")
        if n_pre != len(cstore):
            raise RuntimeError(f"historical session count differs: {n_pre} vs {len(cstore)}")
        n_ct = 0
        for i in range(n_pre):
            got, want = cstore.get(i), ref["train"][i]
            if set(got) != set(want):
                raise RuntimeError(f"key set differs at historical session {i}")
            for key, val in want.items():
                if (
                    got[key].numpy().tobytes() != val.numpy().tobytes()
                    or got[key].dtype != val.dtype
                ):
                    raise RuntimeError(f"bytes differ at historical session {i} key {key}")
                n_ct += 1
        out["century_sessions"] = n_pre
        out["century_tensors_bit_equal"] = n_ct
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build / verify v13 session stores")
    p.add_argument("--market", required=True, choices=("US", "CN"))
    p.add_argument("--panel-dir", required=True)
    p.add_argument("--d3-dir", required=True)
    p.add_argument("--ext-dir", required=True)
    p.add_argument("--v10-dir", required=True)
    p.add_argument("--century-pt", default="")
    p.add_argument("--out-root", required=True)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=400_000)
    p.add_argument("--from-panel-pt", default="", help="explode this monolithic panel .pt first")
    p.add_argument("--verify-with-panel-pt", default="", help="one-pass reference comparison")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--verify-ranges", type=int, default=0, help="bounded-memory full comparison")
    p.add_argument("--parts", default="modern,century", help="comma list: modern, century")
    p.add_argument("--century-name", default="century", help="store sub-directory to write")
    ns = p.parse_args(argv)
    panel_dir = Path(ns.panel_dir)
    cpt = Path(ns.century_pt) if ns.century_pt else None
    if ns.from_panel_pt and not (panel_dir / "meta.json").is_file():
        panel_pt_to_dir(Path(ns.from_panel_pt), panel_dir)
    if not ns.verify_only:
        rep = build_market_stores(
            ns.market,
            panel_dir=panel_dir,
            d3_dir=Path(ns.d3_dir),
            ext_dir=Path(ns.ext_dir),
            v10_dir=Path(ns.v10_dir),
            century_pt=cpt,
            out_root=Path(ns.out_root),
            window=ns.window,
            chunk_rows=ns.chunk_rows,
            parts=tuple(x.strip() for x in ns.parts.split(",") if x.strip()),
            century_name=ns.century_name,
        )
        print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    if ns.verify_ranges > 0:
        ver_r = verify_store_by_ranges(
            ns.market,
            store_root=Path(ns.out_root) / "store" / ns.market.upper(),
            panel_dir=panel_dir,
            d3_dir=Path(ns.d3_dir),
            ext_dir=Path(ns.ext_dir),
            v10_dir=Path(ns.v10_dir),
            n_ranges=ns.verify_ranges,
            build_window=ns.window,
        )
        print("[STORE-V13][VERIFY-RANGES] " + json.dumps(ver_r, sort_keys=True), flush=True)
    if ns.verify_with_panel_pt:
        ver = verify_store_against_reference(
            ns.market,
            store_root=Path(ns.out_root) / "store" / ns.market.upper(),
            panel_pt=Path(ns.verify_with_panel_pt),
            d3_dir=Path(ns.d3_dir),
            ext_dir=Path(ns.ext_dir),
            v10_dir=Path(ns.v10_dir),
            century_pt=cpt,
        )
        print("[STORE-V13][VERIFY] " + json.dumps(ver, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

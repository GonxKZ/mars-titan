#!/usr/bin/env python3
"""Build V14 Complete disk-backed SessionStores (modern + century) with broadcast dedup.

Key improvements over `build_session_store_v13.py`:
  1. Uses strictly causal `active_mask = traded_mask` (NEVER drops traded stocks whose next-day
     label is NaN, and NEVER drops valid trading sessions such as CN 2019-04-26 or 2023-12-29!).
  2. Persists `target_valid_mask`, `price_raw`, `vol_raw`, `dollar_vol_raw`,
     `is_investable_liq`, and `is_microcap_spike_flag` in every session, with unfloored `adv_usd`.
  3. Enables `SessionStoreWriter(..., dedup_broadcast=True)` to deduplicate session-constant
     columns bit-identically (~30-45% smaller store on disk with 0 bit drift).
  4. Streams historical `century` sessions with `keep_unlabeled_traded=True` so historical
     sessions share the exact causal mask semantics and key set.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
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

from mars_titan.data.century_tape_v13 import (  # noqa: E402
    apply_causal_beta_hedge_to_century_sessions,
)
from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    PRE_2024_EPOCH_DAY,
    refuse_sealed_path,
)
from mars_titan.data.dataset_v13 import iter_continuous_century_sessions  # noqa: E402
from mars_titan.data.session_store_v13 import SessionStore, SessionStoreWriter  # noqa: E402


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _content_sha(store_root: Path) -> str:
    man = json.loads((store_root / "manifest.json").read_text(encoding="utf-8"))
    h = hashlib.sha256()
    for ch in man["chunks"]:
        for fname in sorted(ch["sha256"]):
            h.update(f"{ch['dir']}/{fname}:{ch['sha256'][fname]}\n".encode())
    return h.hexdigest()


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


def iter_modern_sessions_v14(
    *,
    market: str,
    panel_dir: Path,
    ext_dir: Path | None = None,
    v10_dir: Path | None = None,
    window: int = 256,
    min_traded_assets: int = 16,
    meta_out: dict[str, Any] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream strictly causal V14 modern sessions window-by-window from a V14 panel directory."""
    mkt = str(market).strip().upper()
    pdir = refuse_sealed_path(panel_dir)
    epochs = np.asarray(np.load(pdir / "session_epochs.npy"), dtype=np.int64)
    tickers = [str(t) for t in json.loads((pdir / "tickers.json").read_text(encoding="utf-8"))]
    if epochs.size == 0 or int(epochs.max()) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"seal violation or empty panel in {pdir}")
    panel_meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))

    req_keys = (
        "traded_mask",
        "target_valid_mask",
        "base_prices",
        "fund_compact",
        "news_compact",
        "charts_compact",
        "mod_mask",
        "d2_asset_31",
        "d2_regime_18",
        "v2_full_33",
        "noise_purity_16",
        "target_y",
        "realized_vol",
        "adv_usd",
        "exposures",
        "rmt_loadings",
        "price_raw",
        "vol_raw",
        "dollar_vol_raw",
        "is_investable_liq",
        "is_microcap_spike_flag",
    )
    mm = {k: np.load(pdir / f"{k}.npy", mmap_mode="r") for k in req_keys}
    n_t = int(epochs.size)
    win_sz = max(1, int(window))

    attach_ext = ext_dir is not None and ext_dir.is_dir()
    attach_v10 = v10_dir is not None and v10_dir.is_dir()
    s6 = None
    if attach_ext or attach_v10:
        import train_and_certify_5families_fp32 as _s6

        s6 = _s6

    recorded_meta = False
    for lo in range(0, n_t, win_sz):
        hi = min(n_t, lo + win_sz)
        batch_sessions: list[dict[str, torch.Tensor]] = []
        for ti in range(lo, hi):
            day_val = int(epochs[ti])
            act = np.asarray(mm["traded_mask"][ti], dtype=bool)
            idx_a = np.nonzero(act)[0]
            if int(idx_a.size) < int(min_traded_assets):
                continue
            y_row = np.asarray(mm["target_y"][ti, idx_a], dtype=np.float32)
            tv = np.asarray(mm["target_valid_mask"][ti, idx_a], dtype=bool) & np.isfinite(y_row)

            px = np.nan_to_num(np.asarray(mm["base_prices"][ti, idx_a], dtype=np.float32), nan=0.0)
            fd = np.nan_to_num(np.asarray(mm["fund_compact"][ti, idx_a], dtype=np.float32), nan=0.0)
            nw = np.nan_to_num(np.asarray(mm["news_compact"][ti, idx_a], dtype=np.float32), nan=0.0)
            ch = np.nan_to_num(
                np.asarray(mm["charts_compact"][ti, idx_a], dtype=np.float32), nan=0.0
            )
            mc_1d = np.nan_to_num(np.asarray(mm["d2_regime_18"][ti], dtype=np.float32), nan=0.0)
            mc = np.repeat(mc_1d[None, :], idx_a.size, axis=0)
            d2_s = np.nan_to_num(
                np.asarray(mm["d2_asset_31"][ti, idx_a], dtype=np.float32), nan=0.0
            )
            v2_s = np.nan_to_num(np.asarray(mm["v2_full_33"][ti, idx_a], dtype=np.float32), nan=0.0)
            np_s = np.nan_to_num(
                np.asarray(mm["noise_purity_16"][ti, idx_a], dtype=np.float32), nan=0.0
            )
            phys = np.concatenate((d2_s, v2_s, np_s), axis=-1)

            mod_m = np.asarray(mm["mod_mask"][ti, idx_a], dtype=bool)
            age = np.ones((idx_a.size, 5), dtype=np.float32)
            vol_s = np.clip(
                np.nan_to_num(
                    np.asarray(mm["realized_vol"][ti, idx_a], dtype=np.float32), nan=0.02
                ),
                1e-4,
                0.5,
            )
            adv_s = np.clip(
                np.nan_to_num(np.asarray(mm["adv_usd"][ti, idx_a], dtype=np.float32), nan=0.0),
                1.0,
                1e12,
            )
            exp_s = np.nan_to_num(np.asarray(mm["exposures"][ti, idx_a], dtype=np.float32), nan=0.0)
            rmt_s = np.nan_to_num(
                np.asarray(mm["rmt_loadings"][ti, idx_a], dtype=np.float32), nan=0.0
            )
            ctx = np.concatenate(
                (mc_1d[:4][None, :].repeat(idx_a.size, axis=0), exp_s), axis=-1
            ).astype(np.float32)

            y6 = np.zeros((idx_a.size, 6), dtype=np.float32)
            y6[:, 0] = np.where(tv, y_row, 0.0).astype(np.float32)
            h_mask = np.zeros((idx_a.size, 6), dtype=np.float32)
            h_mask[:, 0] = tv.astype(np.float32)

            p_raw = np.nan_to_num(np.asarray(mm["price_raw"][ti, idx_a], dtype=np.float32), nan=0.0)
            v_raw = np.nan_to_num(np.asarray(mm["vol_raw"][ti, idx_a], dtype=np.float32), nan=0.0)
            dv_raw = np.nan_to_num(
                np.asarray(mm["dollar_vol_raw"][ti, idx_a], dtype=np.float32), nan=0.0
            )
            inv_liq = np.asarray(mm["is_investable_liq"][ti, idx_a], dtype=bool)
            mc_spk = np.asarray(mm["is_microcap_spike_flag"][ti, idx_a], dtype=bool)

            batch_sessions.append(
                {
                    "day_int": torch.tensor(day_val, dtype=torch.int64),
                    "asset_ids": torch.from_numpy(idx_a.astype(np.int64)),
                    "prices": torch.from_numpy(px),
                    "fundamentals": torch.from_numpy(fd),
                    "macro": torch.from_numpy(mc),
                    "news": torch.from_numpy(nw),
                    "charts": torch.from_numpy(ch),
                    "physics_v4": torch.from_numpy(phys),
                    "high_snr_context": torch.from_numpy(ctx),
                    "exposures": torch.from_numpy(exp_s),
                    "rmt_loadings": torch.from_numpy(rmt_s),
                    "modality_mask": torch.from_numpy(mod_m),
                    "modality_age": torch.from_numpy(age),
                    "realized_vol": torch.from_numpy(vol_s),
                    "adv_usd": torch.from_numpy(adv_s),
                    "target_returns": torch.from_numpy(y6),
                    "horizon_mask": torch.from_numpy(h_mask),
                    "target_valid_mask": torch.from_numpy(tv.astype(bool)),
                    "price_raw": torch.from_numpy(p_raw),
                    "vol_raw": torch.from_numpy(v_raw),
                    "dollar_vol_raw": torch.from_numpy(dv_raw),
                    "is_investable_liq": torch.from_numpy(inv_liq),
                    "is_microcap_spike_flag": torch.from_numpy(mc_spk),
                }
            )
        if not batch_sessions:
            continue

        s0 = batch_sessions[0]
        dims = {
            "prices_dim": int(s0["prices"].shape[-1]),
            "fundamentals_dim": int(s0["fundamentals"].shape[-1]),
            "macro_dim": int(s0["macro"].shape[-1]),
            "news_dim": int(s0["news"].shape[-1]),
            "charts_dim": int(s0["charts"].shape[-1]),
            "physics_dim": int(s0["physics_v4"].shape[-1]),
            "context_dim": int(s0["high_snr_context"].shape[-1]),
            "exposures_dim": int(s0["exposures"].shape[-1]),
            "rmt_dim": int(s0["rmt_loadings"].shape[-1]),
        }
        splits: dict[str, Any] = {
            "market": mkt,
            "enrichment_mode": "V14_D3_NP16",
            "dataset_sha256": hashlib.sha256(
                json.dumps(panel_meta.get("sha256", {}), sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "tickers": tickers,
            "dims": dims,
            "train": batch_sessions,
            "val": [],
            "cal": [],
            "eval": [],
        }
        if s6 is not None and attach_ext and ext_dir is not None:
            splits = s6.attach_external_multimodal_to_splits(splits, ext_dir, market=mkt)
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+EXT40"
        if s6 is not None and attach_v10 and v10_dir is not None:
            splits = s6.attach_master_v8_to_splits(splits, v10_dir, market=mkt)
            splits["enrichment_mode"] = f"{splits['enrichment_mode']}+MASTER_V10"

        if meta_out is not None and not recorded_meta:
            meta_out.update(
                {
                    k: _jsonable(v)
                    for k, v in splits.items()
                    if k not in ("train", "val", "cal", "eval")
                }
            )
            recorded_meta = True

        yield from splits["train"]
        del batch_sessions, splits
        gc.collect()


def build_market_stores_v14(
    market: str,
    *,
    panel_dir: Path,
    out_root: Path,
    ext_dir: Path | None = None,
    v10_dir: Path | None = None,
    century_pt: Path | None = None,
    window: int = 256,
    chunk_rows: int = 400_000,
    min_traded_assets: int = 16,
    parts: tuple[str, ...] = ("modern", "century"),
) -> dict[str, Any]:
    """Build V14 modern (+ optional century) SessionStores with broadcast dedup & causal masks."""
    mkt = str(market).strip().upper()
    out_p = refuse_sealed_path(out_root)
    root = out_p / "store" / mkt
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"market": mkt, "schema": "dataset_v14_complete"}

    if "modern" in parts:
        t0 = time.time()
        splits_meta: dict[str, Any] = {}
        first_session: dict[str, torch.Tensor] | None = None
        writer = SessionStoreWriter(root / "modern", chunk_rows=chunk_rows, dedup_broadcast=True)
        n_mod = 0
        for sess in iter_modern_sessions_v14(
            market=mkt,
            panel_dir=panel_dir,
            ext_dir=ext_dir,
            v10_dir=v10_dir,
            window=window,
            min_traded_assets=min_traded_assets,
            meta_out=splits_meta,
        ):
            if first_session is None:
                first_session = {
                    k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in sess.items()
                }
            writer.append(sess)
            n_mod += 1
        if first_session is None:
            raise RuntimeError("panel produced zero valid sessions")

        gdir = out_p / "grid" / mkt
        gdir.mkdir(parents=True, exist_ok=True)
        np.save(
            gdir / "session_epochs.npy",
            np.asarray(np.load(panel_dir / "session_epochs.npy"), dtype=np.int64),
        )
        (gdir / "tickers.json").write_text(
            (panel_dir / "tickers.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        panel_meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
        writer._meta.update(  # noqa: SLF001
            {
                "market": mkt,
                "schema": "dataset_v14_complete",
                "dedup_broadcast": True,
                "splits_meta": splits_meta,
                "panel_meta": panel_meta,
            }
        )
        man = writer.close()
        report["modern"] = {
            "sessions": n_mod,
            "rows": man["n_rows"],
            "first_day": man["first_day"],
            "last_day": man["last_day"],
            "chunks": len(man["chunks"]),
            "seconds": round(time.time() - t0, 1),
            "content_sha256": _content_sha(root / "modern"),
        }
    else:
        existing = SessionStore(root / "modern")
        splits_meta = dict(existing.meta.get("splits_meta") or {})
        first_session = existing.get(0)

    if "century" in parts and century_pt is not None and century_pt.is_file():
        import datetime as _dt

        t1 = time.time()
        try:
            payload = torch.load(century_pt, map_location="cpu", weights_only=True)
        except Exception:
            payload = torch.load(century_pt, map_location="cpu", weights_only=False)
        # V14 modern store keeps all traded sessions from 2000-01-03 (no 126d warm-up gap!), so
        # trim any legacy V13 bridge tail (>= first_modern_day) cleanly to prevent overlap.
        first_mod_day = int(first_session["day_int"].item())
        first_mod_iso = (_dt.date(1970, 1, 1) + _dt.timedelta(days=first_mod_day)).isoformat()
        raw_end = payload.get("tape_end_exclusive")
        if raw_end is not None and str(raw_end)[:10] > first_mod_iso:
            payload = dict(payload)
            payload["sessions"] = [
                s
                for s in (payload.get("sessions") or [])
                if str(s.get("date", ""))[:10] < first_mod_iso
            ]
            payload["tape_end_exclusive"] = first_mod_iso
        # P0-1 FIX: ensure century sessions use the exact same causal beta-hedged close-to-close
        # target `r_cc[t+1] - beta_t * f_cc[t+1]` (`r_cc[t+1] - f_cc[t+1]` during 63d warmup,
        # zero `-alpha_t`) so `v13_continuo_*` has zero target distribution jump at the splice!
        if not bool(payload.get("target_beta_hedged", False)) and payload.get("sessions"):
            payload = dict(payload)
            payload["sessions"] = apply_causal_beta_hedge_to_century_sessions(
                payload["sessions"], history=252, minimum=63
            )
            payload["target_beta_hedged"] = True
            payload["target_formula"] = "r_cc_next_minus_causal_beta_f_cc_no_alpha"
        cw = SessionStoreWriter(root / "century", chunk_rows=chunk_rows, dedup_broadcast=True)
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
            keep_unlabeled_traded=True,
        ):
            cw.append(sess)
            n_c += 1
        cw._meta.update(  # noqa: SLF001
            {
                "market": mkt,
                "schema": "dataset_v14_complete",
                "dedup_broadcast": True,
                "keep_unlabeled_traded": True,
                "target_beta_hedged": bool(payload.get("target_beta_hedged", False)),
                "target_formula": str(
                    payload.get("target_formula", "r_cc_next_minus_causal_beta_f_cc_no_alpha")
                ),
                "century_pt": str(century_pt),
                "century_pt_sha256": _sha256_path(century_pt),
                "asset_cap": 0,
            }
        )
        cman = cw.close()
        report["century"] = {
            "sessions": n_c,
            "rows": cman["n_rows"],
            "first_day": cman["first_day"],
            "last_day": cman["last_day"],
            "chunks": len(cman["chunks"]),
            "seconds": round(time.time() - t1, 1),
            "content_sha256": _content_sha(root / "century"),
        }

    rep_p = root / "build_report.json"
    rep_p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build V14 Complete disk-backed SessionStores")
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--panel-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--ext-dir", default="")
    ap.add_argument("--v10-dir", default="")
    ap.add_argument("--century-pt", default="")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--chunk-rows", type=int, default=400_000)
    ap.add_argument("--parts", default="modern,century")
    ns = ap.parse_args(argv)
    rep = build_market_stores_v14(
        ns.market,
        panel_dir=Path(ns.panel_dir),
        out_root=Path(ns.out_root),
        ext_dir=Path(ns.ext_dir) if ns.ext_dir else None,
        v10_dir=Path(ns.v10_dir) if ns.v10_dir else None,
        century_pt=Path(ns.century_pt) if ns.century_pt else None,
        window=ns.window,
        chunk_rows=ns.chunk_rows,
        parts=tuple(x.strip() for x in ns.parts.split(",") if x.strip()),
    )
    print(json.dumps(rep, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fail-Closed Full-History (`2000-2023` US & `2006-2023` CN) Streaming `D3` CLI.

Wraps `StreamingFullHistoryMaterializer` (`mars_titan.data.dataset_enrichment_v2_full`) and
`blackwell_fp32_profile` (`mars_titan.ops.blackwell_fp32_profile`) to materialize the 33
empirically pruned, orthogonal, zero-lookahead, zero-host-sync `D3` features across the full
pre-2024 historical universe (`US 2000-2023` ~6,037 sessions x 4,213 tickers; `CN 2006-2023`
~4,372 sessions x 810 tickers) under `< 4 GB` bounded RAM and strict IEEE `FP32` default
(`autocast=False, allow_tf32=False, float32_matmul_precision='highest', SDPBackend.MATH`).

Ready for direct invocation from `scripts/launch_colab_rtx_pro_6000_mps.sh` (`sm_120` 96 GB)
or local DGX GB10 (`sm_121` 128 GB unified) / deterministic CPU CI.

Hard Institutional Invariants:
  1. FM-8 strict market separation: `--market {US,CN}` single market per run; cross-market
     prefixes or pooling are rejected immediately.
  2. Strict `< 2024-01-01` temporal seal (`epoch_day < 19723`) on BOTH sessions and
     `target_available_at` (with optional `--strict-fail-on-2024` hard abort on any `>=2024` row).
  3. Read-only source directory guard: NEVER writes inside `materialization_root` or any source.
  4. Fail-closed verification: slab-wise `0`-NaN/Inf audit, bit-exact causality (`max_abs_diff ==
     0.0`), `50/90/100%` modality-drop stress (`0` NaNs), and multi-decade leakage screen
     (`max|RankIC| < 0.10`). On ANY gate failure, removes emitted `.npy`/`.npz`, writes the
     diagnostic `.json.gz` report, and exits with code `1`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import gzip
import hashlib
import json
import math
import mmap
import os
import resource
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mars_titan.data.dataset_enrichment_sota import (  # noqa: E402
    ENCODED_TO_MODEL_MODALITY_INDEX,
    _causal_embedding_drift,
)
from mars_titan.data.dataset_enrichment_v2_full import (  # noqa: E402
    DROPPED_CANDIDATE_AUDIT_REASONS,
    ENRICHED_V2_FULL_DIM,
    ENRICHED_V2_FULL_NAMES,
    ENRICHED_V2_GROUPS,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    VALID_MARKETS,
    StreamingFullHistoryMaterializer,
    _causal_stationarity_stats,
    _cross_sectional_rank_ic_series,
    audit_enrichment_v2_multidecade,
    enrich_v2_full_torch,
)
from mars_titan.data.noise_purity_features_sota import (  # noqa: E402
    NOISE_PURITY_DIM,
    NOISE_PURITY_GROUPS,
    NOISE_PURITY_NAMES,
    NOISE_PURITY_SCHEMA_VERSION,
    NoisePurityStreamingState,
    StreamingNoisePurityMaterializer,
    audit_noise_purity_orthogonality,
    compute_noise_purity_features_torch,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    VALID_HARDWARE_TARGETS,
    VALID_PRECISION_MODES,
    apply_blackwell_fp32_profile,
    blackwell_precision_context,
    build_blackwell_profile,
)

DEFAULT_MATERIALIZATION_ROOT = Path(
    "/home/gonzalo/.local/state/mars-titan/history-2000-20261007/materialization"
)
VALID_MODES: tuple[str, ...] = ("full_history", "synthetic")
EPOCH_ORIGIN = datetime.date(1970, 1, 1)


class SealedHoldoutViolationError(ValueError):
    """Raised whenever a >= 2024-01-01 (epoch_day >= 19723) timestamp violates the seal."""


def _iso_to_epoch_day(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - EPOCH_ORIGIN).days


def _epoch_day_to_iso(day: int) -> str:
    return (EPOCH_ORIGIN + datetime.timedelta(days=int(day))).isoformat()


def _timestamp_is_sealed_2024(ts_val: Any) -> bool:
    if ts_val is None:
        return False
    if isinstance(ts_val, datetime.datetime):
        return ts_val.date().isoformat() >= PRE_2024_DATE_LIMIT
    if isinstance(ts_val, datetime.date):
        return ts_val.isoformat() >= PRE_2024_DATE_LIMIT
    return str(ts_val)[:10] >= PRE_2024_DATE_LIMIT


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        return _json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _guard_output_not_inside_sources(
    output_dir: Path | None,
    source_dirs: Sequence[Path | None],
) -> None:
    if output_dir is None:
        return
    out_res = output_dir.resolve()
    for src in source_dirs:
        if src is None:
            continue
        src_res = src.resolve()
        if out_res == src_res or src_res in out_res.parents:
            raise ValueError(
                f"Read-only source directory protected: output_dir={out_res} "
                f"cannot equal or reside inside {src_res}"
            )


def _validate_market_fm8(market: str) -> Literal["US", "CN"]:
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(
            f"FM-8 violation: --market must be strictly one of {VALID_MARKETS}; got {market!r}"
        )
    return mkt  # type: ignore[return-value]


def _validate_tickers_fm8(tickers: Sequence[str], market: str) -> None:
    other = "CN" if market == "US" else "US"
    for tk in tickers:
        if "/" in tk:
            prefix = tk.split("/", 1)[0].strip().upper()
            if prefix != market:
                raise ValueError(
                    f"FM-8 cross-market ticker contamination: {tk!r} in --market {market}"
                )
        elif tk.upper().startswith(f"{other}_") or tk.upper().startswith(f"{other}:"):
            raise ValueError(f"FM-8 cross-market ticker contamination: {tk!r} in --market {market}")


def _extract_fixed_list_2d(col: Any, width: int) -> np.ndarray:
    combined = col.combine_chunks()
    n_rows = len(combined)
    if n_rows == 0:
        return np.empty((0, width), dtype=np.float32)
    flat = combined.values.to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=np.float32).reshape(n_rows, width)


def _extract_fixed_bool_2d(col: Any, width: int) -> np.ndarray:
    combined = col.combine_chunks()
    n_rows = len(combined)
    if n_rows == 0:
        return np.empty((0, width), dtype=bool)
    flat = combined.values.to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=bool).reshape(n_rows, width)


def _peak_rss_gb() -> float:
    """Actual OS process peak resident set size in GiB (`ru_maxrss` is KiB on Linux)."""
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(ru / (1024.0 * 1024.0), 4)


def _release_mmap_pages(arr: Any) -> None:
    """Flush & advise kernel to drop clean memmap PTEs so process RSS stays strictly bounded."""
    try:
        if isinstance(arr, np.memmap):
            arr.flush()
            mm_obj = getattr(arr, "_mmap", None)
            if mm_obj is not None and hasattr(mm_obj, "madvise"):
                mm_obj.madvise(mmap.MADV_DONTNEED)
    except (OSError, ValueError, AttributeError):
        pass


def _discover_full_history_universe(
    *,
    market: str,
    materialization_root: Path,
    max_assets: int = 0,
    max_sessions: int = 0,
    strict_fail_on_2024: bool = False,
) -> tuple[list[str], list[str], int]:
    """Discover pre-2024 tickers (deterministic alphabetical stride if capped) & session dates."""
    import pyarrow.parquet as pq

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    if not prep_base.is_dir():
        raise FileNotFoundError(f"Prepared market directory not found: {prep_base}")

    all_tickers = sorted(p.name for p in prep_base.iterdir() if p.is_dir())
    if not all_tickers:
        raise FileNotFoundError(f"No ticker directories found under {prep_base}")
    _validate_tickers_fm8(all_tickers, market)

    if max_assets > 0 and len(all_tickers) > int(max_assets):
        # Deterministic alphabetical stride (ZERO survivorship bias!)
        stride = max(1, len(all_tickers) // int(max_assets))
        tickers = all_tickers[::stride][: int(max_assets)]
    else:
        tickers = all_tickers

    def _scan_one(tkr: str) -> tuple[set[str], int, str | None]:
        p_file = prep_base / tkr / "prices.parquet"
        if not p_file.is_file():
            return set(), 0, None
        tbl = pq.read_table(p_file, columns=["session"])
        loc_dates: set[str] = set()
        loc_sealed = 0
        first_bad: str | None = None
        for s_val in tbl["session"].to_pylist():
            if s_val is None:
                continue
            s10 = str(s_val)[:10]
            if s10 >= PRE_2024_DATE_LIMIT:
                loc_sealed += 1
                if first_bad is None:
                    first_bad = f"{p_file}: session={s10!r}"
                continue
            loc_dates.add(s10)
        return loc_dates, loc_sealed, first_bad

    date_set: set[str] = set()
    n_sealed_seen = 0
    n_workers = min(12, max(1, os.cpu_count() or 4), max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for loc_dates, loc_sealed, first_bad in ex.map(_scan_one, tickers):
            if strict_fail_on_2024 and first_bad is not None:
                raise SealedHoldoutViolationError(f"Strict 2024+ seal violation in {first_bad}")
            n_sealed_seen += loc_sealed
            date_set.update(loc_dates)

    session_dates = sorted(date_set)
    if not session_dates:
        raise RuntimeError(f"No strictly pre-2024 sessions discovered under {prep_base}")
    if max_sessions > 0 and len(session_dates) > int(max_sessions):
        session_dates = session_dates[-int(max_sessions) :]

    max_ep = _iso_to_epoch_day(session_dates[-1])
    if max_ep >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"SEAL VIOLATION: discovered max_epoch_day={max_ep} >= {PRE_2024_EPOCH_DAY_LIMIT}"
        )
    return tickers, session_dates, n_sealed_seen


def _ingest_full_history_streaming(
    *,
    market: str,
    tickers: Sequence[str],
    session_dates: Sequence[str],
    materialization_root: Path,
    asset_chunk_size: int = 64,
    fund_slab_mb: float = 512.0,
    scratch_dir: Path,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Stream OHLCV, 5-modality PIT tensors & pre-2024 targets under bounded RAM (<4 GB).

    Uses parallel Parquet I/O and per-ticker streaming embedding drift (<20 MB transient per
    worker instead of 1.4 GB chunk allocations) plus POSIX sparse zero-init & MADV_DONTNEED
    flushing on the disk-backed fundamentals memmap so peak OS RSS stays strictly < 4 GB.
    """
    import pyarrow.parquet as pq

    t_len = len(session_dates)
    n_assets = len(tickers)
    date_to_idx = {d: i for i, d in enumerate(session_dates)}

    open_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    high_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    low_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    close_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    vol_p = np.zeros((t_len, n_assets), dtype=np.float32)
    target_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)

    news_sig_p = np.zeros((t_len, n_assets), dtype=np.float32)
    news_cnt_p = np.zeros((t_len, n_assets), dtype=np.float32)
    news_mask_p = np.zeros((t_len, n_assets), dtype=bool)
    chart_dr_p = np.zeros((t_len, n_assets), dtype=np.float32)
    chart_mask_p = np.zeros((t_len, n_assets), dtype=bool)
    fund_mask_p = np.zeros((t_len, n_assets), dtype=bool)

    fund_budget_bytes = max(1, int(float(fund_slab_mb) * 1024.0 * 1024.0))
    fund_bytes_f32 = t_len * n_assets * 78 * 4
    use_fund_memmap = fund_bytes_f32 > fund_budget_bytes
    fund_mm_path: Path | None = None
    if use_fund_memmap:
        fund_mm_path = scratch_dir / f"fund_f32_{market}.mmap"
        # Newly created w+ memmap is OS zero-filled lazily via ftruncate (0 RSS page faults!)
        fund_p: np.ndarray = np.memmap(
            fund_mm_path, dtype=np.float32, mode="w+", shape=(t_len, n_assets, 78)
        )
    else:
        fund_p = np.zeros((t_len, n_assets, 78), dtype=np.float32)

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    enc_base = materialization_root / "encoded-history-v3.1" / "samples" / market
    tgt_base = materialization_root / "targets-v3.1" / "labels" / market

    def _ingest_one(j: int) -> tuple[int, int, int, int, list[str]]:
        tkr = tickers[j]
        loc_sealed_rows = 0
        loc_sealed_tgts = 0
        loc_px_ok = 0
        loc_enc_ok = 0
        loc_avail: list[str] = []

        p_file = prep_base / tkr / "prices.parquet"
        if p_file.is_file():
            ptbl = pq.read_table(
                p_file, columns=["session", "open", "high", "low", "close", "volume"]
            )
            s_vals = ptbl["session"].to_pylist()
            rows_src: list[int] = []
            rows_dst: list[int] = []
            for r_i, s_str in enumerate(s_vals):
                if s_str is None:
                    continue
                s10 = str(s_str)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    loc_sealed_rows += 1
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {p_file}: session={s10!r}"
                        )
                    continue
                d_idx = date_to_idx.get(s10)
                if d_idx is not None:
                    rows_src.append(r_i)
                    rows_dst.append(d_idx)
            if rows_src:
                src_i = np.asarray(rows_src, dtype=np.int64)
                dst_i = np.asarray(rows_dst, dtype=np.int64)
                open_p[dst_i, j] = ptbl["open"].to_numpy(zero_copy_only=False)[src_i]
                high_p[dst_i, j] = ptbl["high"].to_numpy(zero_copy_only=False)[src_i]
                low_p[dst_i, j] = ptbl["low"].to_numpy(zero_copy_only=False)[src_i]
                close_p[dst_i, j] = ptbl["close"].to_numpy(zero_copy_only=False)[src_i]
                vol_p[dst_i, j] = np.nan_to_num(
                    ptbl["volume"].to_numpy(zero_copy_only=False)[src_i], nan=0.0
                )
                loc_px_ok = 1
            del ptbl

        e_file = enc_base / tkr / "samples.parquet"
        if e_file.is_file():
            e_schema = set(pq.read_schema(e_file).names)
            has_nc = "news_count" in e_schema
            meta_cols = ["session", "presence"] + (["news_count"] if has_nc else [])
            etbl = pq.read_table(e_file, columns=meta_cols)
            es_vals = etbl["session"].to_pylist()
            er_src: list[int] = []
            er_dst: list[int] = []
            for r_i, s_str in enumerate(es_vals):
                if s_str is None:
                    continue
                s10 = str(s_str)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    loc_sealed_rows += 1
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {e_file}: session={s10!r}"
                        )
                    continue
                d_idx = date_to_idx.get(s10)
                if d_idx is not None:
                    er_src.append(r_i)
                    er_dst.append(d_idx)
            if er_src:
                loc_enc_ok = 1
                src_i = np.asarray(er_src, dtype=np.int64)
                dst_i = np.asarray(er_dst, dtype=np.int64)
                pres_enc = _extract_fixed_bool_2d(etbl["presence"], 5)[src_i]
                pres_mod = pres_enc[:, list(ENCODED_TO_MODEL_MODALITY_INDEX)]
                f_ok = pres_mod[:, 1]
                n_ok = pres_mod[:, 3]
                c_ok = pres_mod[:, 4]
                fund_mask_p[dst_i, j] = f_ok
                if has_nc:
                    news_cnt_p[dst_i, j] = np.nan_to_num(
                        etbl["news_count"].to_numpy(zero_copy_only=False)[src_i], nan=0.0
                    ).astype(np.float32, copy=False)
                else:
                    news_cnt_p[dst_i, j] = n_ok.astype(np.float32)
                del etbl

                # Read heavy embedding columns ONLY when modality is actually observed (saves RAM!)
                if bool(f_ok.any()):
                    ftbl = pq.read_table(e_file, columns=["fundamentals"])
                    fund_p[dst_i, j] = _extract_fixed_list_2d(ftbl["fundamentals"], 78)[src_i]
                    del ftbl

                with torch.no_grad():
                    if bool(n_ok.any()):
                        ntbl = pq.read_table(e_file, columns=["news"])
                        n_arr = _extract_fixed_list_2d(ntbl["news"], 384)[src_i]
                        del ntbl
                        n_full = np.zeros((t_len, 1, 384), dtype=np.float32)
                        nm_full = np.zeros((t_len, 1), dtype=bool)
                        n_full[dst_i, 0] = n_arr
                        nm_full[dst_i, 0] = n_ok
                        del n_arr
                        nt = torch.from_numpy(n_full)
                        nmt = torch.from_numpy(nm_full)
                        fin_n = torch.isfinite(nt)
                        nv = nmt & fin_n.any(dim=-1)
                        nd = _causal_embedding_drift(nt, nv, halflife=5.0)
                        ndir = torch.where(fin_n, nt, 0.0).mean(dim=-1)
                        news_sig_p[:, j] = torch.where(nv, torch.sign(ndir) * nd, 0.0)[:, 0].numpy()
                        news_mask_p[:, j] = nv[:, 0].numpy()
                        del n_full, nm_full, nt, nmt, fin_n, nv, nd, ndir

                    if bool(c_ok.any()):
                        ctbl = pq.read_table(e_file, columns=["charts"])
                        c_arr = _extract_fixed_list_2d(ctbl["charts"], 512)[src_i]
                        del ctbl
                        c_full = np.zeros((t_len, 1, 512), dtype=np.float32)
                        cm_full = np.zeros((t_len, 1), dtype=bool)
                        c_full[dst_i, 0] = c_arr
                        cm_full[dst_i, 0] = c_ok
                        del c_arr
                        ct = torch.from_numpy(c_full)
                        cmt = torch.from_numpy(cm_full)
                        cv = cmt & torch.isfinite(ct).any(dim=-1)
                        cd = _causal_embedding_drift(ct, cv, halflife=10.0)
                        chart_dr_p[:, j] = torch.where(cv, cd, 0.0)[:, 0].numpy()
                        chart_mask_p[:, j] = cv[:, 0].numpy()
                        del c_full, cm_full, ct, cmt, cv, cd

                t_file = tgt_base / tkr / "labels.parquet"
                if t_file.is_file():
                    t_schema = set(pq.read_schema(t_file).names)
                    has_avail = "target_available_at" in t_schema
                    t_cols = ["sample_row", "target"] + (
                        ["target_available_at"] if has_avail else []
                    )
                    ttbl = pq.read_table(t_file, columns=t_cols)
                    s_rows = ttbl["sample_row"].to_numpy(zero_copy_only=False)
                    t_vals = ttbl["target"].to_numpy(zero_copy_only=False)
                    avail_list = (
                        ttbl["target_available_at"].to_pylist()
                        if has_avail
                        else [None] * len(s_rows)
                    )
                    row_map = {int(sr): int(di) for sr, di in zip(er_src, er_dst, strict=True)}
                    last_pre_dst = int(dst_i.max())
                    for sr_i, tv, av_ts in zip(s_rows, t_vals, avail_list, strict=True):
                        d_i = row_map.get(int(sr_i))
                        if d_i is None or not np.isfinite(tv):
                            continue
                        if _timestamp_is_sealed_2024(av_ts):
                            loc_sealed_tgts += 1
                            if strict_fail_on_2024:
                                raise SealedHoldoutViolationError(
                                    f"Strict 2024+ target seal violation in {t_file}: "
                                    f"target_available_at={av_ts!r}"
                                )
                            continue
                        if not has_avail and d_i >= last_pre_dst:
                            loc_sealed_tgts += 1
                            continue
                        target_p[d_i, j] = float(tv)
                        if av_ts is not None:
                            loc_avail.append(str(av_ts)[:10])
                    del ttbl
            else:
                del etbl

        return loc_sealed_rows, loc_sealed_tgts, loc_px_ok, loc_enc_ok, loc_avail

    import pyarrow as pa

    n_sealed_rows_dropped = 0
    n_sealed_targets_dropped = 0
    n_prices_loaded = 0
    n_encoded_loaded = 0
    target_avail_dates: set[str] = set()
    chunk_sz = max(1, int(asset_chunk_size))
    n_workers = min(4, max(1, os.cpu_count() or 4), chunk_sz)

    for c0 in range(0, n_assets, chunk_sz):
        c1 = min(c0 + chunk_sz, n_assets)
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for sr_d, st_d, px_ok, enc_ok, av_list in ex.map(_ingest_one, range(c0, c1)):
                n_sealed_rows_dropped += sr_d
                n_sealed_targets_dropped += st_d
                n_prices_loaded += px_ok
                n_encoded_loaded += enc_ok
                target_avail_dates.update(av_list)
        if use_fund_memmap:
            _release_mmap_pages(fund_p)
        pa.default_memory_pool().release_unused()

    return dict(
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        volume=vol_p,
        target=target_p,
        news=news_sig_p,
        news_count=news_cnt_p,
        news_mask=news_mask_p,
        fundamentals=fund_p,
        fundamentals_mask=fund_mask_p,
        fundamentals_mmap_path=fund_mm_path,
        charts=chart_dr_p,
        charts_mask=chart_mask_p,
        target_available_at=sorted(target_avail_dates),
        fund_uses_memmap=use_fund_memmap,
        n_prices_loaded=n_prices_loaded,
        n_encoded_loaded=n_encoded_loaded,
        n_sealed_2024_rows_dropped=n_sealed_rows_dropped,
        n_sealed_2024_targets_dropped=n_sealed_targets_dropped,
    )


def _build_synthetic_pre2024_panel(
    *,
    market: Literal["US", "CN"],
    n_sessions: int = 220,
    n_assets: int = 24,
    seed: int = 42,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Deterministic strictly pre-2024 synthetic panel for CI & Colab preflight validation."""
    rng = np.random.default_rng(seed if market == "US" else seed + 101)
    t_len = max(180, int(n_sessions))
    n_a = max(12, int(n_assets))

    end_day = PRE_2024_EPOCH_DAY_LIMIT - 2  # 2023-12-30 strictly < 2024-01-01
    start_day = end_day - t_len + 1
    session_dates = [_epoch_day_to_iso(d) for d in range(start_day, end_day + 1)]
    tickers = [f"{market}_{j:04d}" for j in range(n_a)]

    r_on = rng.normal(0.0, 0.005, size=(t_len, n_a))
    r_id = rng.normal(0.0, 0.010, size=(t_len, n_a))
    log_o = np.zeros((t_len, n_a), dtype=np.float64)
    log_c = np.zeros((t_len, n_a), dtype=np.float64)
    log_o[0] = np.log(50.0) + rng.normal(0.0, 0.25, size=(n_a,))
    log_c[0] = log_o[0] + r_id[0]
    for t in range(1, t_len):
        log_o[t] = log_c[t - 1] + r_on[t]
        log_c[t] = log_o[t] + r_id[t]

    open_p = np.exp(log_o).astype(np.float32)
    close_p = np.exp(log_c).astype(np.float32)
    high_p = (
        np.maximum(open_p, close_p) * (1.0 + np.abs(rng.normal(0.007, 0.003, size=(t_len, n_a))))
    ).astype(np.float32)
    low_p = (
        np.minimum(open_p, close_p)
        * np.maximum(0.5, 1.0 - np.abs(rng.normal(0.007, 0.003, size=(t_len, n_a))))
    ).astype(np.float32)
    vol_p = np.exp(rng.normal(13.0, 0.6, size=(t_len, n_a))).astype(np.float32)

    news_m = rng.random((t_len, n_a)) < 0.35
    news_s = np.where(news_m, rng.normal(0.0, 1.0, size=(t_len, n_a)), 0.0).astype(np.float32)
    news_c = np.where(news_m, rng.poisson(2.0, size=(t_len, n_a)) + 1.0, 0.0).astype(np.float32)
    fund_m = rng.random((t_len, n_a)) < 0.65
    fund_78 = np.zeros((t_len, n_a, 78), dtype=np.float32)
    fund_78[:, :, :26] = rng.normal(0.0, 1.0, size=(t_len, n_a, 26))
    fund_78[:, :, 26:52] = fund_m[:, :, None].astype(np.float32)
    fund_78[:, :, 52:78] = 1.5
    chart_m = rng.random((t_len, n_a)) < 0.85
    chart_d = np.where(chart_m, np.abs(rng.normal(0.5, 0.2, size=(t_len, n_a))), 0.0).astype(
        np.float32
    )
    target_p = rng.normal(0.0, 0.018, size=(t_len, n_a)).astype(np.float32)
    target_p[-1, :] = np.nan  # last pre-2024 session has no pre-2024 target

    panel = dict(
        open=open_p,
        high=high_p,
        low=low_p,
        close=close_p,
        volume=vol_p,
        target=target_p,
        news=news_s,
        news_count=news_c,
        news_mask=news_m,
        fundamentals=fund_78,
        fundamentals_mask=fund_m,
        charts=chart_d,
        charts_mask=chart_m,
        target_available_at=session_dates[1:],
        fund_uses_memmap=False,
        n_prices_loaded=n_a,
        n_encoded_loaded=n_a,
        n_sealed_2024_rows_dropped=0,
        n_sealed_2024_targets_dropped=0,
    )
    return tickers, session_dates, panel


def _verify_memmap_finite_slabwise(mm_path: Path, *, slab_t: int = 256) -> dict[str, Any]:
    mm = np.load(mm_path, mmap_mode="r")
    t_len = int(mm.shape[0])
    nan_cnt = 0
    inf_cnt = 0
    for idx, t0 in enumerate(range(0, t_len, max(1, int(slab_t)))):
        sl = np.asarray(mm[t0 : min(t0 + slab_t, t_len)])
        nan_cnt += int(np.isnan(sl).sum())
        inf_cnt += int(np.isinf(sl).sum())
        if (idx + 1) % 4 == 0:
            _release_mmap_pages(mm)
    shape_list = [int(x) for x in mm.shape]
    dt_str = str(mm.dtype)
    _release_mmap_pages(mm)
    del mm
    return dict(
        shape=shape_list,
        dtype=dt_str,
        nan_count=nan_cnt,
        inf_count=inf_cnt,
        all_finite=bool(nan_cnt == 0 and inf_cnt == 0),
    )


def _materialize_d3_panel_zero_rss(
    *,
    materializer: StreamingFullHistoryMaterializer,
    output_dir: Path,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    panel: dict[str, Any],
    output_dtype: np.dtype | type,
    export_npz: bool,
) -> dict[str, Any]:
    """Stream `[T, N, 33]` D3 slabs directly via `.npy` v2.0 sequential I/O (0 output RSS!)."""
    t_len, n_a = len(session_dates), len(tickers)
    f_arr = panel["fundamentals"]
    fund_dim = int(f_arr.shape[-1]) if (f_arr is not None and f_arr.ndim == 3) else 0
    eff_slab_t = materializer._auto_slab_sessions(n_a, fund_dim=fund_dim)
    if n_a > 2000:
        eff_slab_t = min(eff_slab_t, 128)
    est_ram_gb = materializer.estimate_slab_ram_gb(n_a, eff_slab_t, fund_dim=fund_dim)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_np_dt = np.dtype(output_dtype)
    mm_path = output_dir / "enriched_v2_full.npy"

    h_ctx = hashlib.sha256()
    h_ctx.update(json.dumps(list(ENRICHED_V2_FULL_NAMES)).encode("utf-8"))
    h_ctx.update(json.dumps(list(session_dates)).encode("utf-8"))
    n_slabs = 0

    header_dict = {
        "descr": np.lib.format.dtype_to_descr(out_np_dt),
        "fortran_order": False,
        "shape": (t_len, n_a, ENRICHED_V2_FULL_DIM),
    }
    dev = materializer.device
    with mm_path.open("wb") as fh, torch.no_grad():
        np.lib.format.write_array_header_2_0(fh, header_dict)
        for t0 in range(0, t_len, eff_slab_t):
            t1 = min(t0 + eff_slab_t, t_len)
            s0 = max(0, t0 - materializer.overlap_sessions)
            if s0 > 0:
                s0 = (s0 // materializer.rmt_stride) * materializer.rmt_stride
            sl = slice(s0, t1)

            slab_feats = enrich_v2_full_torch(
                torch.from_numpy(np.ascontiguousarray(panel["open"][sl], dtype=np.float32)).to(dev),
                torch.from_numpy(np.ascontiguousarray(panel["high"][sl], dtype=np.float32)).to(dev),
                torch.from_numpy(np.ascontiguousarray(panel["low"][sl], dtype=np.float32)).to(dev),
                torch.from_numpy(np.ascontiguousarray(panel["close"][sl], dtype=np.float32)).to(
                    dev
                ),
                torch.from_numpy(np.ascontiguousarray(panel["volume"][sl], dtype=np.float32)).to(
                    dev
                ),
                news=torch.from_numpy(np.ascontiguousarray(panel["news"][sl], dtype=np.float32)).to(
                    dev
                ),
                news_count=torch.from_numpy(
                    np.ascontiguousarray(panel["news_count"][sl], dtype=np.float32)
                ).to(dev),
                news_mask=torch.from_numpy(
                    np.ascontiguousarray(panel["news_mask"][sl], dtype=bool)
                ).to(dev),
                fundamentals=torch.from_numpy(np.ascontiguousarray(f_arr[sl], dtype=np.float32)).to(
                    dev
                ),
                fundamentals_mask=torch.from_numpy(
                    np.ascontiguousarray(panel["fundamentals_mask"][sl], dtype=bool)
                ).to(dev),
                fundamental_layout="encoded_v31_78",
                charts=torch.from_numpy(
                    np.ascontiguousarray(panel["charts"][sl], dtype=np.float32)
                ).to(dev),
                charts_mask=torch.from_numpy(
                    np.ascontiguousarray(panel["charts_mask"][sl], dtype=bool)
                ).to(dev),
                rmt_stride=materializer.rmt_stride,
                global_t_offset=int(s0),
            )
            keep_local = slice(t0 - s0, t1 - s0)
            slab_np = np.ascontiguousarray(
                slab_feats[keep_local].detach().cpu().numpy().astype(out_np_dt, copy=False)
            )
            raw_bytes = slab_np.tobytes()
            fh.write(raw_bytes)
            h_ctx.update(raw_bytes)
            n_slabs += 1
            if panel.get("fund_uses_memmap"):
                _release_mmap_pages(f_arr)

    sha256_contract = h_ctx.hexdigest()
    sess_epochs = np.asarray([_iso_to_epoch_day(d) for d in session_dates], dtype=np.int32)
    npz_path: Path | None = None
    if export_npz:
        dtype_tag = "fp16" if out_np_dt == np.float16 else "fp32"
        npz_path = output_dir / f"enriched_v2_full_{materializer.market}_{dtype_tag}.npz"
        mm_ro = np.load(mm_path, mmap_mode="r")
        np.savez(
            npz_path,
            enriched_v2_full=np.asarray(mm_ro),
            feature_names=np.asarray(ENRICHED_V2_FULL_NAMES, dtype="U64"),
            session_epochs=sess_epochs,
            session_dates=np.asarray(session_dates, dtype="U10"),
            tickers=np.asarray(tickers, dtype="U32"),
            market=np.asarray(materializer.market, dtype="U4"),
        )
        _release_mmap_pages(mm_ro)
        del mm_ro

    manifest = dict(
        schema_version="mars_titan_v2_full_memmap_1",
        market=materializer.market,
        strictly_pre_2024=True,
        sealed_date_limit=PRE_2024_DATE_LIMIT,
        n_sessions=t_len,
        n_assets=n_a,
        n_features=ENRICHED_V2_FULL_DIM,
        feature_names=list(ENRICHED_V2_FULL_NAMES),
        feature_groups={k: list(v) for k, v in ENRICHED_V2_GROUPS.items()},
        dropped_candidates=dict(DROPPED_CANDIDATE_AUDIT_REASONS),
        output_dtype=str(out_np_dt),
        slab_sessions=int(eff_slab_t),
        overlap_sessions=int(materializer.overlap_sessions),
        n_slabs=int(n_slabs),
        estimated_peak_ram_gb=round(est_ram_gb, 4),
        max_ram_gb=float(materializer.max_ram_gb),
        memmap_file=str(mm_path.name),
        npz_file=str(npz_path.name) if npz_path is not None else None,
        min_date=str(session_dates[0]) if t_len > 0 else "",
        max_date=str(session_dates[-1]) if t_len > 0 else "",
        sha256_contract=sha256_contract,
    )
    m_path = output_dir / "manifest.json"
    m_tmp = output_dir / "manifest.json.tmp"
    m_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    m_tmp.replace(m_path)
    return manifest


def _run_noise_purity_causality_and_online_gates(
    panel: dict[str, Any],
    *,
    market: Literal["US", "CN"],
    device: torch.device,
    mp_stride: int = 5,
) -> dict[str, Any]:
    """Verify bit-exact `0.0` future-mutation causality & `0.0` online==batch equivalence."""
    t_len, n_a = int(panel["open"].shape[0]), int(panel["open"].shape[1])
    t_win = min(t_len, 160)
    n_win = min(n_a, 64)
    sl_t = slice(t_len - t_win, t_len)
    sl_n = slice(0, n_win)

    o_w = np.ascontiguousarray(panel["open"][sl_t, sl_n], dtype=np.float32)
    h_w = np.ascontiguousarray(panel["high"][sl_t, sl_n], dtype=np.float32)
    l_w = np.ascontiguousarray(panel["low"][sl_t, sl_n], dtype=np.float32)
    c_w = np.ascontiguousarray(panel["close"][sl_t, sl_n], dtype=np.float32)
    v_w = np.ascontiguousarray(panel["volume"][sl_t, sl_n], dtype=np.float32)

    t_cut = max(2, t_win // 2)
    o_mut = o_w.copy()
    h_mut = h_w.copy()
    l_mut = l_w.copy()
    c_mut = c_w.copy()
    v_mut = v_w.copy()
    o_mut[t_cut + 1 :] *= 3.7
    h_mut[t_cut + 1 :] *= 4.1
    l_mut[t_cut + 1 :] *= 0.27
    c_mut[t_cut + 1 :] *= 3.9
    v_mut[t_cut + 1 :] *= 9.3

    with torch.no_grad():
        fa = compute_noise_purity_features_torch(
            torch.from_numpy(o_w).to(device),
            torch.from_numpy(h_w).to(device),
            torch.from_numpy(l_w).to(device),
            torch.from_numpy(c_w).to(device),
            torch.from_numpy(v_w).to(device),
            market=market,
            mp_stride=mp_stride,
        )
        fb = compute_noise_purity_features_torch(
            torch.from_numpy(o_mut).to(device),
            torch.from_numpy(h_mut).to(device),
            torch.from_numpy(l_mut).to(device),
            torch.from_numpy(c_mut).to(device),
            torch.from_numpy(v_mut).to(device),
            market=market,
            mp_stride=mp_stride,
        )
        causal_diff = float((fa[: t_cut + 1] - fb[: t_cut + 1]).abs().max().item())

        # Online day-0..step equivalence using O(1)-memory NoisePurityStreamingState
        st = NoisePurityStreamingState(
            market=market,
            n_assets=n_win,
            max_history=140,
            mp_stride=mp_stride,
            device=device,
        )
        n_online = min(t_win, 40)
        on_rows = [st.step(o_w[t], h_w[t], l_w[t], c_w[t], v_w[t]) for t in range(n_online)]
        on_mat = torch.stack(on_rows, dim=0)
        online_diff = float((fa[:n_online] - on_mat).abs().max().item())

    return dict(
        probe_window=[int(t_win), int(n_win)],
        t_cut=int(t_cut),
        max_abs_diff=causal_diff,
        bit_exact_causal=bool(causal_diff == 0.0),
        online_probe_sessions=int(n_online),
        online_vs_batch_max_diff=online_diff,
        online_bit_exact=bool(online_diff == 0.0),
    )


def _compute_shared_enriched_dataset_sha256(
    *,
    market: str,
    mode: str,
    precision: str,
    dtype: str,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    d3_sha256: str,
    enable_noise_purity: bool,
    noise_purity_schema_version: str | None,
    noise_purity_sha256: str | None,
) -> str:
    """Compute ONE immutable shared `dataset_sha256` binding D3 + Noise-Purity + universe."""
    h = hashlib.sha256()
    h.update(
        (
            f"MARS_TITAN_ENRICHED_DATASET_V2|{market}|{mode}|{precision}|{dtype}|"
            f"np={int(bool(enable_noise_purity))}|{noise_purity_schema_version or 'none'}|"
            f"T={len(session_dates)}|N={len(tickers)}|"
        ).encode()
    )
    h.update(str(d3_sha256).encode("utf-8"))
    if noise_purity_sha256:
        h.update(b"|")
        h.update(str(noise_purity_sha256).encode("utf-8"))
    h.update(b"|dates|")
    h.update(json.dumps(list(session_dates), separators=(",", ":")).encode("utf-8"))
    h.update(b"|tickers|")
    h.update(json.dumps(list(tickers), separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _run_causality_and_missingness_gates(
    panel: dict[str, Any],
    *,
    device: torch.device,
    rmt_stride: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run bit-exact causality probe (`max_abs_diff == 0.0`) & 50/90/100% modality drop stress."""
    t_len, n_a = int(panel["open"].shape[0]), int(panel["open"].shape[1])
    t_win = min(t_len, 128)
    n_win = min(n_a, 64)
    sl_t = slice(t_len - t_win, t_len)
    sl_n = slice(0, n_win)

    o_w = np.ascontiguousarray(panel["open"][sl_t, sl_n], dtype=np.float32)
    h_w = np.ascontiguousarray(panel["high"][sl_t, sl_n], dtype=np.float32)
    l_w = np.ascontiguousarray(panel["low"][sl_t, sl_n], dtype=np.float32)
    c_w = np.ascontiguousarray(panel["close"][sl_t, sl_n], dtype=np.float32)
    v_w = np.ascontiguousarray(panel["volume"][sl_t, sl_n], dtype=np.float32)
    f_w = np.ascontiguousarray(panel["fundamentals"][sl_t, sl_n], dtype=np.float32)
    fm_w = np.ascontiguousarray(panel["fundamentals_mask"][sl_t, sl_n], dtype=bool)
    ns_w = np.ascontiguousarray(panel["news"][sl_t, sl_n], dtype=np.float32)
    nc_w = np.ascontiguousarray(panel["news_count"][sl_t, sl_n], dtype=np.float32)
    nm_w = np.ascontiguousarray(panel["news_mask"][sl_t, sl_n], dtype=bool)
    cd_w = np.ascontiguousarray(panel["charts"][sl_t, sl_n], dtype=np.float32)
    cm_w = np.ascontiguousarray(panel["charts_mask"][sl_t, sl_n], dtype=bool)

    t_cut = max(2, t_win // 2)
    o_mut = o_w.copy()
    h_mut = h_w.copy()
    l_mut = l_w.copy()
    c_mut = c_w.copy()
    v_mut = v_w.copy()
    f_mut = f_w.copy()
    ns_mut = ns_w.copy()
    cd_mut = cd_w.copy()
    o_mut[t_cut + 1 :] *= 3.7
    h_mut[t_cut + 1 :] *= 4.1
    l_mut[t_cut + 1 :] *= 0.27
    c_mut[t_cut + 1 :] *= 3.9
    v_mut[t_cut + 1 :] *= 9.3
    f_mut[t_cut + 1 :] = -7.5
    ns_mut[t_cut + 1 :] = 11.0
    cd_mut[t_cut + 1 :] = 9.0

    with torch.no_grad():
        fa = enrich_v2_full_torch(
            torch.from_numpy(o_w).to(device),
            torch.from_numpy(h_w).to(device),
            torch.from_numpy(l_w).to(device),
            torch.from_numpy(c_w).to(device),
            torch.from_numpy(v_w).to(device),
            news=torch.from_numpy(ns_w).to(device),
            news_count=torch.from_numpy(nc_w).to(device),
            news_mask=torch.from_numpy(nm_w).to(device),
            fundamentals=torch.from_numpy(f_w).to(device),
            fundamentals_mask=torch.from_numpy(fm_w).to(device),
            fundamental_layout="encoded_v31_78",
            charts=torch.from_numpy(cd_w).to(device),
            charts_mask=torch.from_numpy(cm_w).to(device),
            rmt_stride=rmt_stride,
        )
        fb = enrich_v2_full_torch(
            torch.from_numpy(o_mut).to(device),
            torch.from_numpy(h_mut).to(device),
            torch.from_numpy(l_mut).to(device),
            torch.from_numpy(c_mut).to(device),
            torch.from_numpy(v_mut).to(device),
            news=torch.from_numpy(ns_mut).to(device),
            news_count=torch.from_numpy(nc_w).to(device),
            news_mask=torch.from_numpy(nm_w).to(device),
            fundamentals=torch.from_numpy(f_mut).to(device),
            fundamentals_mask=torch.from_numpy(fm_w).to(device),
            fundamental_layout="encoded_v31_78",
            charts=torch.from_numpy(cd_mut).to(device),
            charts_mask=torch.from_numpy(cm_w).to(device),
            rmt_stride=rmt_stride,
        )
        causal_diff = float((fa[: t_cut + 1] - fb[: t_cut + 1]).abs().max().item())

        rng = np.random.default_rng(12345)
        stress_detail: dict[str, dict[str, Any]] = {}
        all_stress_ok = True
        for drop_pct in (50, 90, 100):
            keep_prob = 1.0 - float(drop_pct) / 100.0
            k_n = (
                nm_w & (rng.random(nm_w.shape) < keep_prob)
                if drop_pct < 100
                else np.zeros_like(nm_w)
            )
            k_f = (
                fm_w & (rng.random(fm_w.shape) < keep_prob)
                if drop_pct < 100
                else np.zeros_like(fm_w)
            )
            k_c = (
                cm_w & (rng.random(cm_w.shape) < keep_prob)
                if drop_pct < 100
                else np.zeros_like(cm_w)
            )
            f_drop = enrich_v2_full_torch(
                torch.from_numpy(o_w).to(device),
                torch.from_numpy(h_w).to(device),
                torch.from_numpy(l_w).to(device),
                torch.from_numpy(c_w).to(device),
                torch.from_numpy(v_w).to(device),
                news=torch.from_numpy(np.where(k_n, ns_w, np.nan)).to(device),
                news_count=torch.from_numpy(np.where(k_n, nc_w, np.nan)).to(device),
                news_mask=torch.from_numpy(k_n).to(device),
                fundamentals=torch.from_numpy(np.where(k_f[:, :, None], f_w, np.nan)).to(device),
                fundamentals_mask=torch.from_numpy(k_f).to(device),
                fundamental_layout="encoded_v31_78",
                charts=torch.from_numpy(np.where(k_c, cd_w, np.nan)).to(device),
                charts_mask=torch.from_numpy(k_c).to(device),
                rmt_stride=rmt_stride,
            )
            bad = int((~torch.isfinite(f_drop)).sum().item())
            ok = bad == 0
            all_stress_ok = all_stress_ok and ok
            stress_detail[f"drop_{drop_pct}pct"] = dict(non_finite_count=bad, passed=ok)

    causality_rep = dict(
        probe_window=[int(t_win), int(n_win)],
        t_cut=int(t_cut),
        max_abs_diff=causal_diff,
        bit_exact_causal=bool(causal_diff == 0.0),
    )
    stress_rep = dict(all_passed=all_stress_ok, details=stress_detail)
    return causality_rep, stress_rep


def _chunked_rank_ic_series(
    f_t: torch.Tensor,
    y_t: torch.Tensor,
    *,
    chunk_t: int = 256,
) -> torch.Tensor:
    """Bit-exact time-chunked cross-sectional Rank-IC (`< 40 MB` peak instead of multi-GB sort)."""
    t_len = int(f_t.shape[0])
    if t_len <= chunk_t:
        return _cross_sectional_rank_ic_series(f_t, y_t)
    parts = [
        _cross_sectional_rank_ic_series(
            f_t[t0 : min(t0 + chunk_t, t_len)], y_t[t0 : min(t0 + chunk_t, t_len)]
        )
        for t0 in range(0, t_len, chunk_t)
    ]
    return torch.cat(parts, dim=0)


def run_prefit_feature_validation_gate(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    close: np.ndarray | None = None,
    feature_names: Sequence[str] = ENRICHED_V2_FULL_NAMES,
    market: str = "US",
    train_end_idx: int | None = None,
    train_end_frac: float = 0.70,
    warmup_sessions: int = 70,
    null_rate_threshold: float = 0.05,
    outlier_sigma: float = 5.0,
    outlier_rate_threshold: float = 0.01,
    redundancy_threshold: float = 0.70,
    leakage_ic_threshold: float = 0.10,
    leakage_min_tstat: float = 3.0,
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
    stationarity_min_frac: float = 0.85,
) -> dict[str, Any]:
    """Automated `train`-only pre-fit feature validation gate (`0` val/eval leakage).

    Evaluates strictly inside `sessions[:train_end]`:
      1. ADF + KPSS stationarity on cross-sectional feature means,
      2. Null / non-finite rate (`< 5%` hard gate),
      3. Pre-clip `> 5σ` outlier rate (`< 1%` advisory screen),
      4. Pairwise redundancy (`|corr| < 0.70` advisory screen),
      5. Leakage alarm (`max |RankIC| <= 0.10` hard gate),
      6. Strictly embargoed multi-horizon IC decay `[1d, 5d, 10d, 21d]` (`t + h < train_end`).
    """
    t_tot, n_a, n_f = int(features.shape[0]), int(features.shape[1]), int(features.shape[2])
    names = tuple(feature_names)
    if len(names) != n_f:
        raise ValueError(f"len(feature_names)={len(names)} != F={n_f}")

    if train_end_idx is not None:
        t_end = max(2, min(t_tot, int(train_end_idx)))
    else:
        t_end = max(2, min(t_tot, int(math.floor(float(train_end_frac) * t_tot))))
    w0 = min(int(warmup_sessions), max(0, t_end - 8))

    # Strict train-only slice: NEVER reads sessions >= t_end!
    f_tr = np.asarray(features[:t_end], dtype=np.float32)
    y_tr = np.asarray(targets[:t_end], dtype=np.float32)
    f_eval = f_tr[w0:]  # [T_tr_eff, N, F]
    t_eff = int(f_eval.shape[0])

    # 1. Cross-sectional mean computed feature-by-feature (O(T*N) transient, zero multi-GB copy)
    per_feature: list[dict[str, Any]] = []
    max_null_rate = 0.0
    max_outlier_rate = 0.0
    n_stationary = 0
    n_adf_pass = 0
    n_kpss_pass = 0
    n_null_pass = 0
    n_outlier_pass = 0

    xsec_mean = np.zeros((t_eff, n_f), dtype=np.float64)
    for i in range(n_f):
        col_i = f_eval[:, :, i]
        fin_i = np.isfinite(col_i)
        cnt_i = fin_i.sum(axis=1).astype(np.float64)
        sum_i = np.where(fin_i, col_i.astype(np.float64), 0.0).sum(axis=1)
        xsec_mean[:, i] = np.divide(sum_i, np.maximum(cnt_i, 1.0))

    # 2. Pairwise redundancy |corr| < 0.70 strictly on train (bounded CPU/RAM stride)
    sub = f_eval[:: max(1, t_eff // 256)].reshape(-1, n_f).astype(np.float64)
    sub_fin = np.isfinite(sub)
    sub_c = np.where(sub_fin, sub, 0.0)
    col_cnt = np.maximum(sub_fin.sum(axis=0, keepdims=True).astype(np.float64), 1.0)
    col_mu = sub_c.sum(axis=0, keepdims=True) / col_cnt
    d_sub = np.where(sub_fin, sub_c - col_mu, 0.0)
    col_ss = np.maximum((d_sub * d_sub).sum(axis=0), 0.0)
    denom = np.sqrt(np.maximum(col_ss[:, None] * col_ss[None, :], 0.0))
    corr_mat = np.where(denom > 1e-12, (d_sub.T @ d_sub) / np.maximum(denom, 1e-12), 0.0)
    corr_mat = np.clip(corr_mat, -1.0, 1.0)
    np.fill_diagonal(corr_mat, 0.0)
    abs_corr = np.abs(corr_mat)
    del sub, sub_fin, sub_c, d_sub

    redundant_pairs: list[dict[str, Any]] = []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            r_ij = float(abs_corr[i, j])
            if r_ij >= float(redundancy_threshold):
                redundant_pairs.append(
                    dict(
                        feature_a=names[i],
                        feature_b=names[j],
                        abs_corr=round(r_ij, 4),
                    )
                )
    redundant_pairs.sort(key=lambda item: float(item["abs_corr"]), reverse=True)
    max_abs_corr = float(abs_corr.max()) if abs_corr.size else 0.0

    # 3. Leakage alarm & strictly embargoed train-only multi-horizon IC decay [1, 5, 10, 21]
    f_t = torch.as_tensor(f_tr, dtype=torch.float32)
    y_t = torch.as_tensor(y_tr, dtype=torch.float32)
    has_targets = bool(np.isfinite(y_tr[w0:]).sum() >= 32)
    decay_ic_tensors: dict[int, torch.Tensor] = {}
    if has_targets:
        c_tr = (
            np.asarray(close[:t_end], dtype=np.float64)
            if (close is not None and close.shape[0] >= t_end)
            else None
        )
        for h in decay_horizons:
            h_int = max(1, int(h))
            max_t_h = t_end - h_int
            if max_t_h <= w0 + 4:
                decay_ic_tensors[h_int] = torch.zeros((0, n_f), dtype=torch.float32)
                continue
            if h_int == 1:
                # Hard boundary embargo: session t_end - 1 target matures at t_end -> excluded!
                y_h_t = y_t[:max_t_h]
            elif c_tr is not None:
                c0 = c_tr[:max_t_h]
                ch = c_tr[h_int : max_t_h + h_int]
                ok_c = np.isfinite(c0) & np.isfinite(ch) & (c0 > 0.0) & (ch > 0.0)
                yh_np = np.where(ok_c, (ch / np.maximum(c0, 1e-12)) - 1.0, np.nan).astype(
                    np.float32
                )
                y_h_t = torch.as_tensor(yh_np, dtype=torch.float32)
            else:
                y_h_t = y_t[h_int - 1 : max_t_h + h_int - 1]
            decay_ic_tensors[h_int] = _chunked_rank_ic_series(f_t[:max_t_h], y_h_t)

    max_abs_ic = 0.0
    leakage_flagged_features: list[str] = []
    mean_decay_by_h: dict[str, list[float]] = {f"h{int(h)}": [] for h in decay_horizons}

    for i, nm in enumerate(names):
        col_i = f_eval[:, :, i]
        col_fin = np.isfinite(col_i)
        tot_cells = max(int(col_fin.size), 1)
        n_ok = int(col_fin.sum())
        null_r = float(tot_cells - n_ok) / float(tot_cells)
        max_null_rate = max(max_null_rate, null_r)
        null_ok = null_r < float(null_rate_threshold)
        if null_ok:
            n_null_pass += 1

        if n_ok >= 2:
            vals = col_i[col_fin].astype(np.float64)
            mu_i = float(vals.mean())
            diff_i = vals - mu_i
            sd_i = math.sqrt(float((diff_i * diff_i).mean()))
            out_r = (
                float((np.abs(diff_i) > float(outlier_sigma) * sd_i).mean())
                if sd_i > 1e-12
                else 0.0
            )
        else:
            out_r = 0.0
        max_outlier_rate = max(max_outlier_rate, out_r)
        out_ok = out_r < float(outlier_rate_threshold)
        if out_ok:
            n_outlier_pass += 1

        stat_d = _causal_stationarity_stats(xsec_mean[:, i])
        if bool(stat_d["adf_stationary"]):
            n_adf_pass += 1
        if bool(stat_d["kpss_stationary"]):
            n_kpss_pass += 1
        if bool(stat_d["stationary_passed"]):
            n_stationary += 1

        decay_map: dict[str, float] = {}
        ic_h1 = 0.0
        tstat_h1 = 0.0
        n_act_h1 = 0
        for h in decay_horizons:
            h_int = max(1, int(h))
            dc = decay_ic_tensors.get(h_int)
            if dc is not None and dc.shape[0] > w0:
                seg = dc[w0:, i]
                ok_s = torch.isfinite(seg)
                n_s = int(ok_s.sum())
                if n_s > 0:
                    vals_s = seg[ok_s].double()
                    v_ic = float(vals_s.mean())
                    if h_int == 1:
                        n_act_h1 = n_s
                        if n_s >= 2:
                            diff_s = vals_s - v_ic
                            sd_s = math.sqrt(float((diff_s * diff_s).sum()) / float(n_s - 1))
                            tstat_h1 = (v_ic / (sd_s / math.sqrt(n_s))) if sd_s > 1e-12 else 0.0
                else:
                    v_ic = 0.0
            else:
                v_ic = 0.0
            decay_map[f"h{h_int}"] = round(v_ic, 5)
            mean_decay_by_h[f"h{h_int}"].append(abs(v_ic))
            if h_int == 1:
                ic_h1 = v_ic

        if abs(ic_h1) > max_abs_ic:
            max_abs_ic = abs(ic_h1)
        leak_flag = bool(
            abs(ic_h1) > float(leakage_ic_threshold)
            and (abs(tstat_h1) >= float(leakage_min_tstat) or abs(ic_h1) > 0.50)
        )
        if leak_flag:
            leakage_flagged_features.append(nm)

        j_max = int(np.argmax(abs_corr[i])) if n_f > 1 else 0
        mr_i = float(abs_corr[i, j_max]) if n_f > 1 else 0.0
        per_feature.append(
            dict(
                name=nm,
                null_rate=round(null_r, 6),
                null_passed=null_ok,
                outlier_5sigma_rate=round(out_r, 6),
                outlier_passed=out_ok,
                stationarity=stat_d,
                max_abs_corr=round(mr_i, 4),
                most_correlated=names[j_max],
                redundancy_passed=bool(mr_i < float(redundancy_threshold)),
                train_ic_h1=round(ic_h1, 5),
                train_ic_h1_tstat=round(tstat_h1, 3),
                n_active_h1=n_act_h1,
                leakage_alarm=leak_flag,
                ic_decay=decay_map,
            )
        )

    frac_stat = float(n_stationary) / float(max(n_f, 1))
    null_gate_ok = bool(max_null_rate < float(null_rate_threshold))
    outlier_gate_ok = bool(max_outlier_rate < float(outlier_rate_threshold))
    redundancy_gate_ok = bool(len(redundant_pairs) == 0)
    leakage_gate_ok = bool(len(leakage_flagged_features) == 0)
    stationarity_gate_ok = bool(frac_stat >= float(stationarity_min_frac))
    hard_gates_passed = bool(null_gate_ok and leakage_gate_ok)
    all_gates_passed = bool(
        hard_gates_passed and stationarity_gate_ok and outlier_gate_ok and redundancy_gate_ok
    )

    return dict(
        schema_version="prefit_feature_validation_gate_v1",
        market=market,
        train_only_strict=True,
        n_sessions_total=t_tot,
        train_end_idx=t_end,
        warmup_sessions=w0,
        n_train_eval_sessions=t_eff,
        n_assets=n_a,
        n_features=n_f,
        thresholds=dict(
            null_rate_max=float(null_rate_threshold),
            outlier_sigma=float(outlier_sigma),
            outlier_rate_max=float(outlier_rate_threshold),
            redundancy_abs_corr_max=float(redundancy_threshold),
            leakage_abs_ic_max=float(leakage_ic_threshold),
            leakage_min_tstat=float(leakage_min_tstat),
            stationarity_min_frac=float(stationarity_min_frac),
            decay_horizons=[int(h) for h in decay_horizons],
        ),
        summary=dict(
            max_null_rate=round(max_null_rate, 6),
            n_null_passed=n_null_pass,
            null_gate_passed=null_gate_ok,
            max_outlier_5sigma_rate=round(max_outlier_rate, 6),
            n_outlier_passed=n_outlier_pass,
            outlier_gate_passed=outlier_gate_ok,
            n_adf_stationary=n_adf_pass,
            n_kpss_stationary=n_kpss_pass,
            n_both_stationary=n_stationary,
            frac_stationary=round(frac_stat, 4),
            stationarity_gate_passed=stationarity_gate_ok,
            max_abs_pairwise_corr=round(max_abs_corr, 4),
            n_redundant_pairs=len(redundant_pairs),
            redundancy_gate_passed=redundancy_gate_ok,
            max_abs_train_ic=round(max_abs_ic, 5),
            leakage_flagged_features=leakage_flagged_features,
            leakage_gate_passed=leakage_gate_ok,
            mean_abs_ic_decay={
                k: round(float(np.mean(v)) if v else 0.0, 5) for k, v in mean_decay_by_h.items()
            },
            hard_gates_passed=hard_gates_passed,
            all_gates_passed=all_gates_passed,
        ),
        redundant_pairs_top25=redundant_pairs[:25],
        per_feature=per_feature,
    )


def run_d3_enrichment_pipeline(
    *,
    market: str,
    mode: Literal["full_history", "synthetic"] = "full_history",
    materialization_root: Path = DEFAULT_MATERIALIZATION_ROOT,
    output_dir: Path | None = None,
    precision: str = "fp32_strict",
    hardware_target: str = "auto",
    device: str = "auto",
    max_assets: int = 0,
    max_sessions: int = 0,
    asset_chunk_size: int = 64,
    fund_slab_mb: float = 512.0,
    slab_sessions: int = 256,
    overlap_sessions: int = 160,
    max_ram_gb: float = 4.0,
    rmt_stride: int = 5,
    dtype: Literal["fp32", "fp16"] = "fp32",
    enable_noise_purity: bool = True,
    export_npz: bool = False,
    dry_run: bool = False,
    audit_only: bool = False,
    strict_fail_on_2024: bool = False,
    allow_failed_audit: bool = False,
    train_end_frac: float = 0.70,
    strict_prefit_gate: bool = False,
    prefit_report_json: Path | None = None,
    synthetic_sessions: int = 220,
    synthetic_assets: int = 24,
    seed: int = 42,
    target_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute bounded-RAM (`<4 GB`) strict-`FP32` full-history `D3` + Noise-Purity pipeline."""
    t0 = time.perf_counter()
    mkt = _validate_market_fm8(market)
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")

    out_path = Path(output_dir) if output_dir is not None else None
    if mode == "full_history":
        _guard_output_not_inside_sources(out_path, [materialization_root])

    # Configure dual-Blackwell strict FP32 profile (`sm_120` / `sm_121` / `cpu`)
    hw_tgt = hardware_target if hardware_target in ("auto", *VALID_HARDWARE_TARGETS) else "auto"
    if device == "cpu":
        hw_tgt = "cpu"
    bw_profile = build_blackwell_profile(hw_tgt, precision=precision)  # type: ignore[arg-type]
    resolved_dev_str = (
        "cpu"
        if (device == "cpu" or bw_profile.target == "cpu" or not torch.cuda.is_available())
        else ("cuda:0" if device == "auto" else device)
    )
    dev = torch.device(resolved_dev_str)
    bw_applied = apply_blackwell_fp32_profile(bw_profile, apply_env=True, device=dev)

    with (
        tempfile.TemporaryDirectory(prefix=f"d3_enrich_{mkt}_") as td,
        blackwell_precision_context(bw_profile, device=dev),
    ):
        scratch_dir = Path(td)
        if mode == "synthetic":
            tickers, session_dates, panel = _build_synthetic_pre2024_panel(
                market=mkt, n_sessions=synthetic_sessions, n_assets=synthetic_assets, seed=seed
            )
            n_sealed_scan = 0
        else:
            tickers, session_dates, n_sealed_scan = _discover_full_history_universe(
                market=mkt,
                materialization_root=materialization_root,
                max_assets=max_assets,
                max_sessions=max_sessions,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            panel = _ingest_full_history_streaming(
                market=mkt,
                tickers=tickers,
                session_dates=session_dates,
                materialization_root=materialization_root,
                asset_chunk_size=asset_chunk_size,
                fund_slab_mb=fund_slab_mb,
                scratch_dir=scratch_dir,
                strict_fail_on_2024=strict_fail_on_2024,
            )

        if target_override is not None:
            panel["target"] = np.asarray(target_override, dtype=np.float32)

        sess_epochs = np.asarray([_iso_to_epoch_day(d) for d in session_dates], dtype=np.int32)
        max_epoch = int(sess_epochs.max()) if sess_epochs.size else 0
        if max_epoch >= PRE_2024_EPOCH_DAY_LIMIT:
            raise SealedHoldoutViolationError(
                f"SEAL VIOLATION: max_epoch_day={max_epoch} >= {PRE_2024_EPOCH_DAY_LIMIT}"
            )
        for av_d in panel["target_available_at"]:
            if _timestamp_is_sealed_2024(av_d):
                raise SealedHoldoutViolationError(
                    f"SEAL VIOLATION: target_available_at={av_d!r} >= {PRE_2024_DATE_LIMIT}"
                )

        mat_dir = (
            out_path
            if (out_path is not None and not dry_run and not audit_only)
            else (scratch_dir / "mat_tmp")
        )
        out_np_dtype = np.float16 if dtype == "fp16" else np.float32
        materializer = StreamingFullHistoryMaterializer(
            market=mkt,
            slab_sessions=slab_sessions,
            overlap_sessions=overlap_sessions,
            max_ram_gb=max_ram_gb,
            rmt_stride=rmt_stride,
            device=dev,
        )
        mat_manifest = _materialize_d3_panel_zero_rss(
            materializer=materializer,
            output_dir=mat_dir,
            session_dates=session_dates,
            tickers=tickers,
            panel=panel,
            output_dtype=out_np_dtype,
            export_npz=bool(export_npz and not dry_run and not audit_only),
        )

        mm_path = mat_dir / str(mat_manifest["memmap_file"])
        npz_file_name = mat_manifest.get("npz_file")
        npz_path_obj = (mat_dir / str(npz_file_name)) if npz_file_name else None
        est_peak_ram_gb = float(mat_manifest["estimated_peak_ram_gb"])
        finite_rep = _verify_memmap_finite_slabwise(mm_path, slab_t=slab_sessions)
        causality_rep, stress_rep = _run_causality_and_missingness_gates(
            panel, device=dev, rmt_stride=rmt_stride
        )

        # Release heavy non-OHLCV buffers early (Noise-Purity only needs OHLCV!)
        fund_mm_p = panel.pop("fundamentals_mmap_path", None)
        if panel.get("fund_uses_memmap"):
            _release_mmap_pages(panel.get("fundamentals"))
        for _k in (
            "fundamentals",
            "fundamentals_mask",
            "news",
            "news_count",
            "news_mask",
            "charts",
            "charts_mask",
        ):
            panel[_k] = None
        if isinstance(fund_mm_p, Path) and fund_mm_p.is_file():
            fund_mm_p.unlink(missing_ok=True)
        gc.collect()

        # Optional Wave-7B Noise-Purity streaming materialization (default: enabled!)
        np_manifest: dict[str, Any] | None = None
        np_mm_path: Path | None = None
        np_npz_path_obj: Path | None = None
        np_finite_rep: dict[str, Any] | None = None
        np_causality_rep: dict[str, Any] | None = None
        np_prefit_gate: dict[str, Any] | None = None
        np_orth_audit: dict[str, Any] | None = None
        if enable_noise_purity:
            np_materializer = StreamingNoisePurityMaterializer(
                market=mkt,
                slab_sessions=min(slab_sessions, 128) if len(tickers) > 2000 else slab_sessions,
                overlap_sessions=overlap_sessions,
                max_ram_gb=max_ram_gb,
                mp_stride=rmt_stride,
                device=dev,
            )
            np_manifest = np_materializer.materialize_panel(
                output_dir=mat_dir,
                session_dates=session_dates,
                tickers=tickers,
                open_=panel["open"],
                high=panel["high"],
                low=panel["low"],
                close=panel["close"],
                volume=panel["volume"],
                target_available_at=panel["target_available_at"] or None,
                output_dtype=out_np_dtype,
                export_npz=bool(export_npz and not dry_run and not audit_only),
                write_manifest=False,
            )
            np_mm_path = mat_dir / str(np_manifest["memmap_file"])
            np_npz_name = np_manifest.get("npz_file")
            np_npz_path_obj = (mat_dir / str(np_npz_name)) if np_npz_name else None
            est_peak_ram_gb = max(est_peak_ram_gb, float(np_manifest["estimated_peak_ram_gb"]))
            np_finite_rep = _verify_memmap_finite_slabwise(np_mm_path, slab_t=slab_sessions)
            np_causality_rep = _run_noise_purity_causality_and_online_gates(
                panel, market=mkt, device=dev, mp_stride=rmt_stride
            )

        # Release OHLCV buffers no longer needed for audits (keep only close & target slice)
        t_len, n_a = len(session_dates), len(tickers)
        eval_stride = max(1, math.ceil(n_a / 256)) if n_a > 256 else 1
        y_audit = np.array(panel["target"][:, ::eval_stride], dtype=np.float32, copy=True)
        c_audit = np.array(panel["close"][:, ::eval_stride], dtype=np.float32, copy=True)
        for _k in ("open", "high", "low", "close", "volume", "target"):
            panel[_k] = None
        gc.collect()

        # Multi-decade IC & leakage screen + automated train-only pre-fit feature validation gate
        mm_ro = np.load(mm_path, mmap_mode="r")
        f_audit = np.array(mm_ro[:, ::eval_stride, :], dtype=np.float32, copy=True)
        _release_mmap_pages(mm_ro)
        del mm_ro
        w_prefit = min(70, max(5, t_len // 4))
        prefit_gate = run_prefit_feature_validation_gate(
            f_audit,
            y_audit,
            close=c_audit,
            feature_names=ENRICHED_V2_FULL_NAMES,
            market=mkt,
            train_end_frac=train_end_frac,
            warmup_sessions=w_prefit,
        )
        if enable_noise_purity and np_mm_path is not None:
            np_mm_ro = np.load(np_mm_path, mmap_mode="r")
            np_audit = np.array(np_mm_ro[:, ::eval_stride, :], dtype=np.float32, copy=True)
            _release_mmap_pages(np_mm_ro)
            del np_mm_ro
            train_end_i = max(2, min(t_len, int(math.floor(float(train_end_frac) * t_len))))
            # Strict train-only orthogonality vs ALL 33 D3 features (0 val/eval leakage!)
            np_orth_audit = audit_noise_purity_orthogonality(
                np_audit[:train_end_i],
                f_audit[:train_end_i],
                noise_purity_names=NOISE_PURITY_NAMES,
                reference_names=ENRICHED_V2_FULL_NAMES,
                warmup_sessions=w_prefit,
                collinearity_threshold=0.85,
            )
            np_prefit_gate = run_prefit_feature_validation_gate(
                np_audit,
                y_audit,
                close=c_audit,
                feature_names=NOISE_PURITY_NAMES,
                market=mkt,
                train_end_frac=train_end_frac,
                warmup_sessions=w_prefit,
            )
            del np_audit

        has_targets = bool(np.isfinite(y_audit).sum() >= 64)
        if has_targets:
            session_years = np.asarray([int(d[:4]) for d in session_dates], dtype=np.int32)
            min_yr = int(session_years.min())
            max_yr = int(session_years.max())
            canon_slices = (
                (
                    ("2003-2007", 2003, 2007),
                    ("2008-2012", 2008, 2012),
                    ("2013-2017", 2013, 2017),
                    ("2018-2023", 2018, 2023),
                )
                if mkt == "US"
                else (("2008-2014", 2008, 2014), ("2015-2023", 2015, 2023))
            )
            active_slices = [
                sl for sl in canon_slices if (sl[2] >= min_yr and sl[1] <= max_yr)
            ] or [(f"{min_yr}-{max_yr}", min_yr, max_yr)]
            ic_audit = audit_enrichment_v2_multidecade(
                f_audit,
                y_audit,
                years=session_years,
                decade_slices=active_slices,
                market=mkt,
                warmup_sessions=min(70, max(5, t_len // 3)),
            )
            leakage_ok = bool(
                ic_audit["leakage_screen_passed"]
                and prefit_gate["summary"]["leakage_gate_passed"]
                and (np_prefit_gate is None or np_prefit_gate["summary"]["leakage_gate_passed"])
            )
            max_abs_ic = max(
                float(ic_audit["max_abs_rank_ic"]),
                float(prefit_gate["summary"]["max_abs_train_ic"]),
                float(np_prefit_gate["summary"]["max_abs_train_ic"]) if np_prefit_gate else 0.0,
            )
        else:
            ic_audit = dict(
                market=mkt,
                leakage_screen_passed=True,
                max_abs_rank_ic=0.0,
                note="no_finite_targets_in_slice",
            )
            leakage_ok = bool(
                prefit_gate["summary"]["leakage_gate_passed"]
                and (np_prefit_gate is None or np_prefit_gate["summary"]["leakage_gate_passed"])
            )
            max_abs_ic = max(
                float(prefit_gate["summary"]["max_abs_train_ic"]),
                float(np_prefit_gate["summary"]["max_abs_train_ic"]) if np_prefit_gate else 0.0,
            )
        del f_audit, y_audit, c_audit
        gc.collect()

        prefit_ok = bool(
            prefit_gate["summary"]["all_gates_passed"]
            if strict_prefit_gate
            else prefit_gate["summary"]["hard_gates_passed"]
        )
        np_prefit_ok = True
        if np_prefit_gate is not None:
            np_prefit_ok = bool(
                np_prefit_gate["summary"]["all_gates_passed"]
                if strict_prefit_gate
                else np_prefit_gate["summary"]["hard_gates_passed"]
            )
        np_gates_ok = True
        if enable_noise_purity:
            np_gates_ok = bool(
                np_finite_rep is not None
                and np_finite_rep["all_finite"]
                and np_causality_rep is not None
                and np_causality_rep["bit_exact_causal"]
                and np_causality_rep["online_bit_exact"]
                and np_orth_audit is not None
                and np_orth_audit["orthogonality_passed"]
                and np_prefit_ok
            )
        ram_ok = bool(est_peak_ram_gb <= float(max_ram_gb))
        gates_passed = bool(
            finite_rep["all_finite"]
            and causality_rep["bit_exact_causal"]
            and stress_rep["all_passed"]
            and leakage_ok
            and prefit_ok
            and np_gates_ok
            and ram_ok
            and max_epoch < PRE_2024_EPOCH_DAY_LIMIT
        )

        dataset_sha256 = _compute_shared_enriched_dataset_sha256(
            market=mkt,
            mode=mode,
            precision=bw_profile.precision,
            dtype=dtype,
            session_dates=session_dates,
            tickers=tickers,
            d3_sha256=str(mat_manifest["sha256_contract"]),
            enable_noise_purity=enable_noise_purity,
            noise_purity_schema_version=(
                NOISE_PURITY_SCHEMA_VERSION if enable_noise_purity else None
            ),
            noise_purity_sha256=(
                str(np_manifest["sha256_contract"]) if np_manifest is not None else None
            ),
        )
        measured_peak_rss_gb = _peak_rss_gb()

        # Fail-closed cleanup: NEVER leave `.npy`/`.npz`/manifest behind if a gate fails!
        emitted_memmap: str | None = None
        emitted_npz: str | None = None
        emitted_np_memmap: str | None = None
        emitted_np_npz: str | None = None
        emitted_universe_index: str | None = None
        emitted_manifest: str | None = None
        univ_idx_path = mat_dir / f"universe_index_{mkt}.npz"
        if out_path is not None and not dry_run and not audit_only:
            if gates_passed or allow_failed_audit:
                emitted_memmap = str(mm_path)
                emitted_npz = str(npz_path_obj) if npz_path_obj is not None else None
                emitted_np_memmap = str(np_mm_path) if np_mm_path is not None else None
                emitted_np_npz = str(np_npz_path_obj) if np_npz_path_obj is not None else None

                # Emit compact universe index (dates, epoch_days, tickers, shared dataset_sha256)
                np.savez(
                    univ_idx_path,
                    session_dates=np.asarray(session_dates, dtype="U10"),
                    session_epochs=sess_epochs,
                    tickers=np.asarray(tickers, dtype="U32"),
                    market=np.asarray(mkt, dtype="U4"),
                    dataset_sha256=np.asarray(dataset_sha256, dtype="U64"),
                )
                emitted_universe_index = str(univ_idx_path)

                # Atomically lock manifest.json with noise_purity_schema_version & dataset_sha256
                locked_manifest = dict(mat_manifest)
                locked_manifest.update(
                    dataset_sha256=dataset_sha256,
                    precision=bw_profile.precision,
                    max_epoch_day=max_epoch,
                    min_epoch_day=int(sess_epochs.min()) if sess_epochs.size else 0,
                    peak_rss_gb=measured_peak_rss_gb,
                    universe_index_file=univ_idx_path.name,
                    noise_purity_enabled=bool(enable_noise_purity),
                    noise_purity_schema_version=(
                        NOISE_PURITY_SCHEMA_VERSION if enable_noise_purity else None
                    ),
                    noise_purity_memmap_file=(
                        str(np_manifest["memmap_file"]) if np_manifest is not None else None
                    ),
                    noise_purity_npz_file=(
                        str(np_manifest["npz_file"])
                        if (np_manifest is not None and np_manifest.get("npz_file"))
                        else None
                    ),
                    noise_purity_n_features=(NOISE_PURITY_DIM if enable_noise_purity else 0),
                    noise_purity_feature_names=(
                        list(NOISE_PURITY_NAMES) if enable_noise_purity else []
                    ),
                    noise_purity_feature_groups=(
                        {k: list(v) for k, v in NOISE_PURITY_GROUPS.items()}
                        if enable_noise_purity
                        else {}
                    ),
                    noise_purity_sha256=(
                        str(np_manifest["sha256_contract"]) if np_manifest is not None else None
                    ),
                    total_enriched_features=ENRICHED_V2_FULL_DIM
                    + (NOISE_PURITY_DIM if enable_noise_purity else 0),
                    causality_max_abs_diff=float(causality_rep["max_abs_diff"]),
                    noise_purity_causality_max_abs_diff=(
                        float(np_causality_rep["max_abs_diff"])
                        if np_causality_rep is not None
                        else None
                    ),
                    noise_purity_online_vs_batch_max_diff=(
                        float(np_causality_rep["online_vs_batch_max_diff"])
                        if np_causality_rep is not None
                        else None
                    ),
                    noise_purity_d3_max_abs_corr=(
                        float(np_orth_audit["max_abs_cross_corr"])
                        if (
                            np_orth_audit is not None
                            and np_orth_audit["max_abs_cross_corr"] is not None
                        )
                        else None
                    ),
                    gates_passed=gates_passed,
                )
                m_path = mat_dir / "manifest.json"
                m_tmp = mat_dir / f"manifest.json.{os.getpid()}.tmp"
                m_tmp.write_text(
                    json.dumps(_json_safe(locked_manifest), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                m_tmp.replace(m_path)
                emitted_manifest = str(m_path)
            else:
                for p_rm in (
                    mm_path,
                    npz_path_obj,
                    np_mm_path,
                    np_npz_path_obj,
                    univ_idx_path,
                    mat_dir / "manifest.json",
                    mat_dir / "noise_purity_manifest.json",
                ):
                    if p_rm is not None and p_rm.is_file():
                        p_rm.unlink(missing_ok=True)

        sha_ctx = hashlib.sha256()
        sha_ctx.update(f"{mode}|{mkt}|{bw_profile.precision}|{dtype}|".encode())
        sha_ctx.update(str(mat_manifest["sha256_contract"]).encode("utf-8"))
        if np_manifest is not None:
            sha_ctx.update(b"|")
            sha_ctx.update(str(np_manifest["sha256_contract"]).encode("utf-8"))
        cli_sha256 = sha_ctx.hexdigest()

        report_path: Path | None = None
        summary: dict[str, Any] = dict(
            schema_version="enrich_full_dataset_d3_v1",
            mode=mode,
            market=mkt,
            dtype=dtype,
            precision=bw_profile.precision,
            hardware_target=bw_profile.target,
            device=str(dev),
            allow_tf32=bool(bw_applied["allow_tf32"]),
            autocast_enabled=bool(bw_applied["autocast_enabled"]),
            matmul_precision=str(bw_applied["matmul_precision"]),
            sdpa_backend=str(bw_applied["sdpa_backend"]),
            strictly_pre_2024=True,
            fm8_market_isolated=True,
            min_session_date=session_dates[0],
            max_session_date=session_dates[-1],
            min_epoch_day=int(sess_epochs.min()) if sess_epochs.size else 0,
            max_epoch_day=max_epoch,
            n_sessions=t_len,
            n_assets=n_a,
            n_features=ENRICHED_V2_FULL_DIM,
            feature_names=list(ENRICHED_V2_FULL_NAMES),
            noise_purity_enabled=bool(enable_noise_purity),
            noise_purity_schema_version=(
                NOISE_PURITY_SCHEMA_VERSION if enable_noise_purity else None
            ),
            noise_purity_n_features=(NOISE_PURITY_DIM if enable_noise_purity else 0),
            noise_purity_feature_names=(list(NOISE_PURITY_NAMES) if enable_noise_purity else []),
            total_features=ENRICHED_V2_FULL_DIM + (NOISE_PURITY_DIM if enable_noise_purity else 0),
            n_prices_loaded=int(panel["n_prices_loaded"]),
            n_encoded_loaded=int(panel["n_encoded_loaded"]),
            n_sealed_2024_rows_dropped=(
                int(panel["n_sealed_2024_rows_dropped"]) + int(n_sealed_scan)
            ),
            n_sealed_2024_targets_dropped=int(panel["n_sealed_2024_targets_dropped"]),
            fund_uses_memmap=bool(panel["fund_uses_memmap"]),
            eff_slab_sessions=int(mat_manifest["slab_sessions"]),
            n_slabs=int(mat_manifest["n_slabs"]),
            est_slab_ram_gb=est_peak_ram_gb,
            peak_rss_gb=measured_peak_rss_gb,
            max_ram_gb=float(max_ram_gb),
            ram_budget_passed=ram_ok,
            finite_audit=finite_rep,
            causality_audit=causality_rep,
            missingness_stress=stress_rep,
            multidecade_ic_audit=ic_audit,
            prefit_feature_validation_gate=prefit_gate,
            prefit_gate_report_path=None,
            noise_purity_finite_audit=np_finite_rep,
            noise_purity_causality_audit=np_causality_rep,
            noise_purity_d3_orthogonality=np_orth_audit,
            noise_purity_prefit_validation_gate=np_prefit_gate,
            noise_purity_prefit_gate_report_path=None,
            max_abs_rank_ic=round(max_abs_ic, 5),
            gates_passed=gates_passed,
            dataset_sha256=dataset_sha256,
            sha256_contract=cli_sha256,
            materializer_sha256=str(mat_manifest["sha256_contract"]),
            noise_purity_sha256=(
                str(np_manifest["sha256_contract"]) if np_manifest is not None else None
            ),
            memmap_path=emitted_memmap,
            npz_path=emitted_npz,
            noise_purity_memmap_path=emitted_np_memmap,
            noise_purity_npz_path=emitted_np_npz,
            universe_index_path=emitted_universe_index,
            manifest_path=emitted_manifest,
            report_path=None,
            elapsed_s=round(time.perf_counter() - t0, 3),
        )

        # Emit explicit standalone JSON pre-fit feature validation audit reports
        prefit_json_target: Path | None = None
        if prefit_report_json is not None and not dry_run:
            prefit_json_target = Path(prefit_report_json)
        elif out_path is not None and not dry_run:
            prefit_json_target = out_path / f"d3_prefit_validation_gate_{mkt}.json"
        if prefit_json_target is not None:
            prefit_json_target.parent.mkdir(parents=True, exist_ok=True)
            tmp_pf = prefit_json_target.with_name(f"{prefit_json_target.name}.{os.getpid()}.tmp")
            tmp_pf.write_text(
                json.dumps(_json_safe(prefit_gate), indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            tmp_pf.replace(prefit_json_target)
            summary["prefit_gate_report_path"] = str(prefit_json_target)

        if np_prefit_gate is not None and out_path is not None and not dry_run:
            np_pf_target = out_path / f"noise_purity_prefit_validation_gate_{mkt}.json"
            np_pf_target.parent.mkdir(parents=True, exist_ok=True)
            tmp_npf = np_pf_target.with_name(f"{np_pf_target.name}.{os.getpid()}.tmp")
            tmp_npf.write_text(
                json.dumps(_json_safe(np_prefit_gate), indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            tmp_npf.replace(np_pf_target)
            summary["noise_purity_prefit_gate_report_path"] = str(np_pf_target)

        if out_path is not None and not dry_run:
            out_path.mkdir(parents=True, exist_ok=True)
            report_path = out_path / f"d3_enrichment_report_{mkt}.json.gz"
            summary["report_path"] = str(report_path)
            raw_json = json.dumps(
                _json_safe(summary), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            tmp_gz = report_path.with_name(f"{report_path.name}.{os.getpid()}.tmp")
            tmp_gz.write_bytes(gzip.compress(raw_json, compresslevel=6))
            tmp_gz.replace(report_path)

    if not gates_passed and not allow_failed_audit:
        raise RuntimeError(
            f"D3 enrichment fail-closed gate FAILED for {mode}/{mkt}: "
            f"finite={finite_rep['all_finite']}, "
            f"causal={causality_rep['bit_exact_causal']} "
            f"(diff={causality_rep['max_abs_diff']:.2e}), "
            f"stress={stress_rep['all_passed']}, "
            f"leak_ok={leakage_ok} (max|IC|={max_abs_ic:.4f}), "
            f"prefit_ok={prefit_ok}, "
            f"np_gates_ok={np_gates_ok}, "
            f"ram_ok={ram_ok} ({est_peak_ram_gb} GB <= {max_ram_gb} GB)"
        )

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed full-history pre-2024 D3 + Noise-Purity streaming enrichment CLI "
            "(strict FP32 default, <4 GB RAM, FM-8 US/CN separate)."
        )
    )
    parser.add_argument("--market", choices=VALID_MARKETS, required=True)
    parser.add_argument("--mode", choices=VALID_MODES, default="full_history")
    parser.add_argument(
        "--smoke-synthetic",
        action="store_true",
        help="Alias for --mode synthetic (fast CI / Colab preflight self-check).",
    )
    parser.add_argument("--materialization-root", type=Path, default=DEFAULT_MATERIALIZATION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--precision",
        choices=VALID_PRECISION_MODES,
        default="fp32_strict",
        help="Compute precision profile via blackwell_fp32_profile (default: fp32_strict).",
    )
    parser.add_argument(
        "--hardware-target",
        choices=("auto", *VALID_HARDWARE_TARGETS),
        default="auto",
    )
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda:0'.")
    parser.add_argument(
        "--max-assets", type=int, default=0, help="0 = full universe (zero survivorship cap)."
    )
    parser.add_argument("--max-sessions", type=int, default=0, help="0 = all pre-2024 sessions.")
    parser.add_argument("--asset-chunk-size", type=int, default=64)
    parser.add_argument("--fund-slab-mb", type=float, default=512.0)
    parser.add_argument("--slab-sessions", type=int, default=256)
    parser.add_argument("--overlap-sessions", type=int, default=160)
    parser.add_argument("--max-ram-gb", type=float, default=4.0)
    parser.add_argument("--rmt-stride", type=int, default=5)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument(
        "--enable-noise-purity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable Wave-7B streaming Noise-Purity & Signal-Clarity features (default: True; "
            "use --no-enable-noise-purity to disable)."
        ),
    )
    parser.add_argument("--export-npz", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--strict-fail-on-2024", action="store_true")
    parser.add_argument("--allow-failed-audit", action="store_true")
    parser.add_argument(
        "--train-end-frac",
        type=float,
        default=0.70,
        help="Strict train-only prefix fraction for pre-fit feature validation gate.",
    )
    parser.add_argument(
        "--strict-prefit-gate",
        action="store_true",
        help="Fail closed if advisory pre-fit gates (stationarity/outlier/redundancy) fail.",
    )
    parser.add_argument(
        "--prefit-report-json",
        type=Path,
        default=None,
        help="Optional explicit path for standalone JSON pre-fit feature validation report.",
    )
    parser.add_argument("--synthetic-sessions", type=int, default=220)
    parser.add_argument("--synthetic-assets", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    eff_mode: Literal["full_history", "synthetic"] = (
        "synthetic" if args.smoke_synthetic else args.mode
    )
    try:
        summary = run_d3_enrichment_pipeline(
            market=args.market,
            mode=eff_mode,
            materialization_root=args.materialization_root,
            output_dir=args.output_dir,
            precision=args.precision,
            hardware_target=args.hardware_target,
            device=args.device,
            max_assets=args.max_assets,
            max_sessions=args.max_sessions,
            asset_chunk_size=args.asset_chunk_size,
            fund_slab_mb=args.fund_slab_mb,
            slab_sessions=args.slab_sessions,
            overlap_sessions=args.overlap_sessions,
            max_ram_gb=args.max_ram_gb,
            rmt_stride=args.rmt_stride,
            dtype=args.dtype,
            enable_noise_purity=args.enable_noise_purity,
            export_npz=args.export_npz,
            dry_run=args.dry_run,
            audit_only=args.audit_only,
            strict_fail_on_2024=args.strict_fail_on_2024,
            allow_failed_audit=args.allow_failed_audit,
            train_end_frac=args.train_end_frac,
            strict_prefit_gate=args.strict_prefit_gate,
            prefit_report_json=args.prefit_report_json,
            synthetic_sessions=args.synthetic_sessions,
            synthetic_assets=args.synthetic_assets,
            seed=args.seed,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(
            json.dumps({"gates_passed": False, "error": str(exc)}, indent=2, sort_keys=True),
            file=sys.stderr,
        )
        return 1

    compact = dict(
        mode=summary["mode"],
        market=summary["market"],
        precision=summary["precision"],
        hardware_target=summary["hardware_target"],
        allow_tf32=summary["allow_tf32"],
        autocast_enabled=summary["autocast_enabled"],
        date_range=f"{summary['min_session_date']}..{summary['max_session_date']}",
        max_epoch_day=summary["max_epoch_day"],
        strictly_pre_2024=summary["strictly_pre_2024"],
        n_sessions=summary["n_sessions"],
        n_assets=summary["n_assets"],
        n_features=summary["n_features"],
        noise_purity_enabled=summary["noise_purity_enabled"],
        noise_purity_schema_version=summary["noise_purity_schema_version"],
        noise_purity_n_features=summary["noise_purity_n_features"],
        total_features=summary["total_features"],
        dataset_sha256=summary["dataset_sha256"],
        est_slab_ram_gb=summary["est_slab_ram_gb"],
        peak_rss_gb=summary["peak_rss_gb"],
        all_finite=summary["finite_audit"]["all_finite"],
        noise_purity_all_finite=(
            summary["noise_purity_finite_audit"]["all_finite"]
            if summary["noise_purity_finite_audit"] is not None
            else None
        ),
        bit_exact_causal=summary["causality_audit"]["bit_exact_causal"],
        noise_purity_bit_exact_causal=(
            summary["noise_purity_causality_audit"]["bit_exact_causal"]
            if summary["noise_purity_causality_audit"] is not None
            else None
        ),
        noise_purity_d3_max_abs_corr=(
            summary["noise_purity_d3_orthogonality"]["max_abs_cross_corr"]
            if summary["noise_purity_d3_orthogonality"] is not None
            else None
        ),
        missingness_stress_passed=summary["missingness_stress"]["all_passed"],
        max_abs_rank_ic=summary["max_abs_rank_ic"],
        prefit_hard_gates_passed=summary["prefit_feature_validation_gate"]["summary"][
            "hard_gates_passed"
        ],
        prefit_all_gates_passed=summary["prefit_feature_validation_gate"]["summary"][
            "all_gates_passed"
        ],
        prefit_gate_report_path=summary["prefit_gate_report_path"],
        noise_purity_prefit_gate_report_path=summary["noise_purity_prefit_gate_report_path"],
        gates_passed=summary["gates_passed"],
        memmap_path=summary["memmap_path"],
        npz_path=summary["npz_path"],
        noise_purity_memmap_path=summary["noise_purity_memmap_path"],
        noise_purity_npz_path=summary["noise_purity_npz_path"],
        universe_index_path=summary["universe_index_path"],
        manifest_path=summary["manifest_path"],
        report_path=summary["report_path"],
        elapsed_s=summary["elapsed_s"],
    )
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

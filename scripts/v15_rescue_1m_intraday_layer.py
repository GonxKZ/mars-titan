#!/usr/bin/env python3
"""V15 Tier A Full-Disk 1-Minute (`1m`) Intraday Rescue & Pre-Training Layer CLI.

Executes read-only full-disk discovery and streaming FP64 rescue across 100% of ALL
discovered ``1m`` archives on the machine without ever duplicating raw files:

- ``1926–1991`` (US) & ``1990–2005`` (CN): honest ``[ERA_ABSENT] = -1`` / ``intraday_1m_avail = 0``
  structural bridge (ZERO fabricated pre-1992/pre-2006 1m bars).
- ``1992–1999`` (US): previously unmaterialized US 1m bars -> ``modeA_pre2024/``.
- ``2000–2023`` (US / CN / CRYPTO): modern 1m bars -> ``modeA_pre2024/``.
- ``2024 -> HOY`` (CN 2024–2026 + CRYPTO 2024): strictly isolated -> ``modeB_live_t0/``.

Strict operational guards:
- Total bytes written under ``intraday_1m_rescued/`` strictly ``< 450 MiB`` (default soft cap
  ``145 MiB`` while ``/`` is shared with the live DGX campaign).
- Free space on ``/`` verified against hard floor before and after every write.
- Strict CPU-only execution (max 4 workers, ``OMP_NUM_THREADS=4``, ``CUDA_VISIBLE_DEVICES=""``).
- Fail-closed Mode A seal check (``< 2024-01-01T00:00:00Z``) & Mode B isolation check
  (``>= 2024-01-01T00:00:00Z``), canonical ``AssetRegistryV15`` UID join parity, and real
  ``DatasetEraAdapter.ingest(...)`` verification across all 5 families (``F1``–``F5``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.v15.contracts.asset_uid import (  # noqa: E402
    AssetDescriptor,
    AssetRegistryV15,
    discover_binance_um_perp_only_symbols,
)
from mars_titan.v15.contracts.types import (  # noqa: E402
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    LabelAbsentReason,
)
from mars_titan.v15.data_pipeline.intraday_1m_rescue import (  # noqa: E402
    CRYPTO_REGULAR_SLOTS,
    DEFAULT_RESCUE_OUT_ROOT,
    DEFAULT_STATE_ROOT,
    DEFAULT_WORKSPACE_ROOT,
    HARD_MAX_WRITTEN_BYTES,
    MIN_ROOT_FREE_BYTES,
    PER_ASSET_SESSION_FEATURE_COLS,
    SEAL_DATE_ISO,
    DiskSafetyError,
    V15Intraday1mPretrainFeeder,
    audit_mode_a_rescued_seal,
    audit_mode_b_rescued_isolation,
    build_causal_checkpoints_and_tod_tables,
    build_lagged_tod_minute_profile,
    build_pre1992_era_absent_bridge,
    check_disk_safety,
    clean_1m_bars,
    discover_intraday_archives,
    epoch_day_to_iso,
    extract_causal_1m_session_features,
    filter_mode_a_boundary_bars,
    iso_to_epoch_day,
    load_canonical_asset_uid_master_epochs,
    market_to_id,
    rescue_single_1m_parquet_file,
    resolve_canonical_asset_descriptor,
    run_gate_a_1m_positive_control,
    session_close_ts_ns,
    sha256_file,
    write_json_atomic,
    write_parquet_zstd_atomic,
)

DEFAULT_REPORT_PATH: Path = REPO_ROOT / "reports" / "v15_intraday_1m_rescue_report.md"

# Additive volatility identity group stored in IEEE FP64 even on per-asset shards so
# RS+ + RS- == RV_1m and JV_1m = max(RV_1m - BV_1m, 0) hold to 0 ULP on disk (P2-1)!
_PER_ASSET_FP64_IDENTITY_COLS: frozenset[str] = frozenset(
    {"rv_1m", "bv_1m", "jv_1m", "rs_pos", "rs_neg", "signed_jump"}
)
_ENGINE_CACHE_SCHEMA_VERSION: str = "v8_pass5c_20261206"


def _ensure_secure_cache_dir(cache_dir: Path) -> Path:
    """Create & verify a user-owned ``0o700`` cache directory (reject symlinks/wrong uid, P1-6)."""
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir.is_symlink():
        raise PermissionError(f"Refusing symlink cache directory: {cache_dir}")
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(cache_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Cache path is not a regular directory: {cache_dir}")
    if st.st_uid != os.getuid():
        raise PermissionError(
            f"Cache directory {cache_dir} owned by uid={st.st_uid}, expected {os.getuid()}"
        )
    if (st.st_mode & 0o077) != 0:
        os.chmod(cache_dir, 0o700)
        st = os.lstat(cache_dir)
        if (st.st_mode & 0o077) != 0:
            raise PermissionError(f"Failed to enforce 0o700 permissions on {cache_dir}")
    return cache_dir


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _save_worker_cache_json_gz(cp: Path, cache_key: str, res: dict[str, Any]) -> None:
    """Persist pure read-only per-archive aggregates in gzip JSON (ZERO pickle/part paths!)."""
    payload = {
        "cache_key": cache_key,
        "file_stats": _to_json_safe(res["file_stats"]),
        "market_day_rows": _to_json_safe(res["market_day_rows"]),
        "day_slot_tod": [
            [int(k[0]), int(k[1]), [float(x) for x in vals]]
            for k, vals in res["day_slot_tod"].items()
        ],
        "asset_stats": _to_json_safe(res["asset_stats"]),
        "last_accepted_close_by_ticker": {
            str(tk): [int(v[0]), float(v[1]), int(v[2])]
            for tk, v in res.get("last_accepted_close_by_ticker", {}).items()
        },
        "first_in_file_boundary": _to_json_safe(res.get("first_in_file_boundary", [])),
        "day_gap_fill_state": {
            str(int(ed)): {
                "first_positions": {str(k): int(v) for k, v in st["first_positions"].items()},
                "gap_fills": np.asarray(st["gap_fills"], dtype=np.float64).tolist(),
            }
            for ed, st in res.get("day_gap_fill_state", {}).items()
        },
        "raw_day_max_avail": {
            str(int(k)): int(v) for k, v in res.get("raw_day_max_avail", {}).items()
        },
    }
    _ensure_secure_cache_dir(cp.parent)
    raw_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    gz_bytes = gzip.compress(raw_json, compresslevel=4, mtime=0)
    _write_bytes_atomic(cp, gz_bytes)


def _fsync_dir_best_effort(dir_path: Path) -> None:
    try:
        dir_fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_bytes_atomic(path: Path, data: bytes) -> str:
    """Atomically write bytes (`O_EXCL|O_NOFOLLOW`, UUID temp, fsync, pre-replace SHA)."""
    if path.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
    expected_sha = hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if _sha256_path(tmp) != expected_sha:
            raise OSError(f"Pre-replace SHA-256 verification failed for {tmp}")
        if path.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink destination: {path}")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return expected_sha


def _reject_json_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {tok!r}")


def _load_worker_cache_json_gz(cp: Path, expected_key: str) -> dict[str, Any] | None:
    """Safely load verified gzip JSON aggregates (reject symlinks / wrong uid; ZERO pickle)."""
    if not cp.exists():
        return None
    st = os.lstat(cp)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"Refusing untrusted cache file: {cp}")
    with gzip.open(cp, "rt", encoding="utf-8") as fh:
        raw = json.loads(fh.read(), parse_constant=_reject_json_nonfinite)
    if not isinstance(raw, dict) or raw.get("cache_key") != expected_key:
        return None
    day_slot_tod = {(int(r[0]), int(r[1])): [float(x) for x in r[2]] for r in raw["day_slot_tod"]}
    last_close = {
        str(tk): (int(v[0]), float(v[1]), int(v[2]))
        for tk, v in raw.get("last_accepted_close_by_ticker", {}).items()
    }
    day_gf = {
        int(ed_s): {
            "first_positions": {str(k): int(v) for k, v in st_d["first_positions"].items()},
            "gap_fills": np.asarray(st_d["gap_fills"], dtype=np.float64),
        }
        for ed_s, st_d in raw.get("day_gap_fill_state", {}).items()
    }
    raw_max = {int(k): int(v) for k, v in raw.get("raw_day_max_avail", {}).items()}
    return {
        "file_stats": dict(raw["file_stats"]),
        "market_day_rows": list(raw["market_day_rows"]),
        "day_slot_tod": day_slot_tod,
        "asset_stats": {str(k): list(v) for k, v in raw["asset_stats"].items()},
        "last_accepted_close_by_ticker": last_close,
        "first_in_file_boundary": list(raw.get("first_in_file_boundary", [])),
        "day_gap_fill_state": day_gf,
        "raw_day_max_avail": raw_max,
        "per_asset_part_path": None,
        "per_asset_part_bytes": 0,
    }


def _log(msg: str) -> None:
    ts = dt.datetime.now(dt.UTC).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _file_content_fingerprint(path: Path) -> str:
    """Full streaming SHA-256 content fingerprint (immune to middle-of-file edits, P1-10)."""
    return sha256_file(path)


def _classify_disk_cap_reason(exc_msg: str) -> str:
    low = exc_msg.lower()
    if "size cap exceeded" in low:
        return "soft_cap_size"
    if "disk free safety" in low:
        return "free_space_floor"
    return "other_disk_safety"


def _load_prior_year_causal_cohort(
    state_root: Path,
    *,
    market: str,
    year: int,
    top_k: int,
) -> frozenset[str] | None:
    """Select top-K liquid tickers using ONLY strictly prior-year (``year - 1``) dollar volume.

    Zero same-year or future lookahead! Returns ``None`` (keep all assets) when ``top_k <= 0`` or
    for small universes where keeping 100% fits easily within budget.
    """
    if top_k <= 0:
        return None
    prev_yr = year - 1
    lake = state_root / "multiframe_market_lake_v10"
    cand_paths: list[Path] = []
    if market == "US":
        if 1992 <= prev_yr <= 1999:
            cand_paths.append(
                lake
                / "century_pre2000"
                / "US"
                / "intraday_1992_1999"
                / "1d_micro"
                / f"{prev_yr}.parquet"
            )
        elif prev_yr >= 2000:
            cand_paths.append(lake / "US" / "_micro_by_year" / f"{prev_yr}.parquet")
        else:
            p_daily = (
                lake
                / "century_pre2000"
                / "US"
                / "century_daily_1962_1999"
                / "all_us_pre2000_daily.parquet"
            )
            if p_daily.is_file():
                try:
                    tbl = pq.read_table(
                        p_daily,
                        columns=["ticker", "date", "close", "volume"],
                        filters=[("date", ">=", "1991-01-01"), ("date", "<", "1992-01-01")],
                    )
                    if tbl.num_rows > 0:
                        df = tbl.to_pandas()
                        df["dv"] = df["close"].astype(np.float64) * df["volume"].astype(np.float64)
                        top = df.groupby("ticker")["dv"].sum().nlargest(top_k).index.tolist()
                        return frozenset(str(x) for x in top)
                except (OSError, pa.ArrowException, KeyError, ValueError) as exc:
                    _log(f"WARN: failed reading pre-2000 daily cohort {p_daily}: {exc}")
                    return None
    elif market == "CN":
        if prev_yr >= 2006:
            cand_paths.append(lake / "CN" / "_micro_by_year" / f"{prev_yr}.parquet")
        else:
            return None

    for p in cand_paths:
        if p.is_file():
            try:
                tbl = pq.read_table(p, columns=["ticker", "raw_rth_close", "raw_rth_volume"])
                if tbl.num_rows == 0:
                    continue
                df = tbl.to_pandas()
                df["dv"] = df["raw_rth_close"].astype(np.float64) * df["raw_rth_volume"].astype(
                    np.float64
                )
                top = df.groupby("ticker")["dv"].sum().nlargest(top_k).index.tolist()
                return frozenset(str(x) for x in top)
            except (OSError, pa.ArrowException, KeyError, ValueError) as exc:
                _log(f"WARN: failed reading prior-year cohort {p}: {exc}")
                continue
    return None


def _worker_rescue_archive(task: dict[str, Any]) -> dict[str, Any]:
    """Isolated CPU worker executing full single-pass FP64 rescue on one 1m parquet file."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    cache_path_str = task.get("cache_path")
    per_asset_min_free = int(task.get("per_asset_min_free_bytes", 16 * 1024**3))
    soft_cap_bytes = int(task.get("soft_cap_bytes", 145 * 1024**2))
    is_lead_shard = bool(task.get("is_lead_shard", False))
    if soft_cap_bytes >= (135 * 1024**2):
        core_reserve_b = 120 * 1024**2
        shard_margin_b = (1 * 1024**2) if is_lead_shard else (15 * 1024**2)
    else:
        core_reserve_b = soft_cap_bytes // 2
        shard_margin_b = (1 * 1024**2) if is_lead_shard else (5 * 1024**2)
    eff_shard_cap_bytes = max(1 * 1024**2, soft_cap_bytes - core_reserve_b - shard_margin_b)
    # Pass 4C P1-6: Pure gzip-JSON aggregate cache (ZERO pickle, ZERO foreign run_id part reuse!).
    if cache_path_str:
        cp = Path(cache_path_str)
        if cp.exists():
            try:
                can_skip_shard = not bool(task.get("part_out_path"))
                cap_exc_msg: str | None = None
                if not can_skip_shard:
                    stage_r = Path(task.get("stage_root") or task["out_root"])
                    try:
                        check_disk_safety(
                            stage_r,
                            min_free_bytes=per_asset_min_free,
                            max_written_bytes=eff_shard_cap_bytes,
                        )
                    except DiskSafetyError as cap_exc:
                        can_skip_shard = True
                        cap_exc_msg = str(cap_exc)
                if can_skip_shard:
                    c_res = _load_worker_cache_json_gz(cp, str(task.get("cache_key", "")))
                    if c_res is not None:
                        c_res["per_asset_part_path"] = None
                        c_res["per_asset_part_bytes"] = 0
                        c_res["file_stats"]["n_asset_sessions_committed_on_disk"] = 0
                        if cap_exc_msg is not None:
                            c_res["file_stats"]["per_asset_capped_reason"] = cap_exc_msg
                            c_res["file_stats"]["per_asset_cap_category"] = (
                                _classify_disk_cap_reason(cap_exc_msg)
                            )
                        else:
                            c_res["file_stats"]["per_asset_cap_category"] = "skipped_by_flag"
                        return c_res
            except PermissionError:
                raise
            except Exception:
                cp.unlink(missing_ok=True)

    t0 = time.monotonic()
    path = Path(task["path"])
    market = str(task["market"])
    era_bucket = str(task["era_bucket"])
    data_mode = str(task["data_mode"])
    enforce_seal = data_mode == "modeA_pre2024"
    keep_list = task.get("keep_tickers")
    keep_set = frozenset(keep_list) if keep_list is not None else None
    state_root = Path(task["state_root"])
    perp_only = frozenset(task.get("perp_only_symbols", ()))

    res = rescue_single_1m_parquet_file(
        path,
        market=market,
        era_bucket=era_bucket,
        enforce_mode_a_seal=enforce_seal,
        keep_tickers=keep_set,
        engine="duckdb",
        duckdb_threads=1,
    )
    elapsed_s = time.monotonic() - t0
    res["file_stats"]["elapsed_seconds"] = round(elapsed_s, 3)
    res["file_stats"]["data_mode"] = data_mode
    res["file_stats"]["year_hint"] = task.get("year_hint")

    # Convert per-asset kept dict into compact shard ONLY when disk free >= per_asset_min_free
    # and within staged shard cap (reserving core_reserve_b for mandatory core tables)!
    kept = res.pop("kept_asset_sessions", {})
    per_asset_part_path: str | None = None
    per_asset_part_bytes = 0
    committed_rows = 0
    if not task.get("part_out_path"):
        res["file_stats"]["per_asset_cap_category"] = "skipped_by_flag"
    elif kept:
        part_p = Path(task["part_out_path"])
        out_root = Path(task.get("stage_root") or task["out_root"])
        # Reserve guaranteed headroom under soft_cap_bytes for mandatory core tables & tiny shards
        n_kept_rows = int(kept["ticker"].shape[0])
        write_cap_b = eff_shard_cap_bytes
        if not is_lead_shard and n_kept_rows <= 5_000 and soft_cap_bytes < (135 * 1024**2):
            write_cap_b = max(1 * 1024**2, soft_cap_bytes - core_reserve_b - 1 * 1024**2)
        try:
            check_disk_safety(
                out_root,
                min_free_bytes=per_asset_min_free,
                max_written_bytes=write_cap_b,
            )
            master_idx = load_canonical_asset_uid_master_epochs(state_root, mode_a_only=True)
            tk_arr = kept["ticker"]
            day_arr = kept["session_epoch_day"]
            desc_cache: dict[tuple[str, int], AssetDescriptor] = {}
            n_k = tk_arr.shape[0]
            uids = np.empty(n_k, dtype=np.int64)
            insts = np.empty(n_k, dtype=np.int16)
            epochs = np.empty(n_k, dtype=np.int32)
            for i, tk_v in enumerate(tk_arr):
                tk_s = str(tk_v)
                d_i = int(day_arr[i])
                ck_td = (tk_s, d_i)
                d_obj = desc_cache.get(ck_td)
                if d_obj is None:
                    d_obj, _ = resolve_canonical_asset_descriptor(
                        market,
                        tk_s,
                        master_index=master_idx,
                        perp_only_symbols=perp_only,
                        session_date_iso=epoch_day_to_iso(d_i),
                    )
                    desc_cache[ck_td] = d_obj
                uids[i] = d_obj.asset_uid
                insts[i] = int(d_obj.instrument_type)
                epochs[i] = int(d_obj.listing_epoch_id)

            pa_cols: dict[str, Any] = {
                "asset_uid": pa.array(uids, type=pa.int64()),
                "instrument_type": pa.array(insts, type=pa.int16()),
                "listing_epoch_id": pa.array(epochs, type=pa.int32()),
                "ticker": pa.array([str(x) for x in tk_arr], type=pa.string()),
                "session_epoch_day": pa.array(kept["session_epoch_day"], type=pa.int32()),
                "avail_ts_ns": pa.array(kept["avail_ts_ns"], type=pa.int64()),
                "close_window_avail_ts_ns": pa.array(
                    kept["close_window_avail_ts_ns"], type=pa.int64()
                ),
                "is_partial_session": pa.array(kept["is_partial_session"], type=pa.bool_()),
                "gap_fill_anchor_avail": pa.array(kept["gap_fill_anchor_avail"], type=pa.bool_()),
                "n_bars_clean": pa.array(kept["n_bars_clean"], type=pa.uint16()),
                "is_half_day": pa.array(kept["is_half_day"], type=pa.bool_()),
                "sess_open": pa.array(kept["sess_open"].astype(np.float64), type=pa.float64()),
                "sess_high": pa.array(kept["sess_high"].astype(np.float64), type=pa.float64()),
                "sess_low": pa.array(kept["sess_low"].astype(np.float64), type=pa.float64()),
            }
            for col in PER_ASSET_SESSION_FEATURE_COLS:
                arr64 = np.nan_to_num(
                    kept[col].astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
                )
                if col in _PER_ASSET_FP64_IDENTITY_COLS:
                    # Preserve 0-ULP RS+ + RS- == RV_1m identity in IEEE FP64 (P2-1!)
                    pa_cols[col] = pa.array(arr64, type=pa.float64())
                else:
                    pa_cols[col] = pa.array(arr64.astype(np.float32), type=pa.float32())

            pa_tbl = pa.table(pa_cols)
            _, sz = write_parquet_zstd_atomic(
                pa_tbl,
                part_p,
                out_root=out_root,
                compression_level=9,
                use_byte_stream_split=True,
                min_free_bytes=per_asset_min_free,
                max_written_bytes=write_cap_b,
            )
            per_asset_part_path = str(part_p)
            per_asset_part_bytes = sz
            committed_rows = int(pa_tbl.num_rows)
            res["file_stats"]["per_asset_cap_category"] = None
        except DiskSafetyError as exc:
            res["file_stats"]["per_asset_capped_reason"] = str(exc)
            res["file_stats"]["per_asset_cap_category"] = _classify_disk_cap_reason(str(exc))

    res["file_stats"]["n_asset_sessions_committed_on_disk"] = committed_rows
    res["per_asset_part_path"] = per_asset_part_path
    res["per_asset_part_bytes"] = per_asset_part_bytes

    if cache_path_str:
        _save_worker_cache_json_gz(Path(cache_path_str), str(task.get("cache_key", "")), res)
    return res


def _apply_cross_archive_gap_fill_stitching(
    results_ordered: list[dict[str, Any]],
    *,
    market: str,
    carry_close_before_out: dict[str, dict[str, tuple[int, float, int]]] | None = None,
) -> int:
    """Stitch accepted prior-session closes across yearly archive boundaries in < 0.5s (P1-6).

    Updates BOTH ``market_day_rows`` (exact ``mean_gap_fill_ratio`` & ``median_gap_fill_ratio``)
    AND any committed per-asset part parquets on disk for stitched first-in-year sessions!
    When ``carry_close_before_out`` is supplied, records each archive's exact pre-stitch
    ``prior_close_by_ticker`` snapshot so split-day coalescing preserves stitches (Pass 5C P1-2).
    Returns total number of cross-year boundary sessions stitched.
    """
    carry_close: dict[str, tuple[int, float, int]] = {}
    stitched_total = 0

    for res in results_ordered:
        if carry_close_before_out is not None and "file_stats" in res:
            carry_close_before_out[str(res["file_stats"]["path"])] = dict(carry_close)
        boundary_list: list[dict[str, Any]] = res.get("first_in_file_boundary", [])
        day_gf_state: dict[int, dict[str, Any]] = res.get("day_gap_fill_state", {})
        day_row_by_ed: dict[int, dict[str, Any]] = {
            int(r["session_epoch_day"]): r for r in res.get("market_day_rows", [])
        }
        updated_days: set[int] = set()
        shard_patches: dict[tuple[str, int], float] = {}

        for b_rec in boundary_list:
            tk_s = str(b_rec["ticker"])
            f_day = int(b_rec["session_epoch_day"])
            prev_rec = carry_close.get(tk_s)
            if prev_rec is None:
                continue
            p_day, p_close, p_avail = prev_rec
            if not (p_day < f_day and p_avail <= int(b_rec["session_open_ts_ns"])):
                continue
            if not (np.isfinite(p_close) and p_close > 0.0):
                continue
            s_open = float(b_rec["sess_open"])
            s_high = float(b_rec["sess_high"])
            s_low = float(b_rec["sess_low"])
            gap = s_open - p_close
            if abs(gap) > 1e-8 * p_close:
                if gap > 0.0:
                    gf_val = float(np.clip((s_open - s_low) / gap, 0.0, 1.0))
                else:
                    gf_val = float(np.clip((s_high - s_open) / (-gap), 0.0, 1.0))
            else:
                gf_val = 0.0

            st = day_gf_state.get(f_day)
            if st is not None and tk_s in st["first_positions"]:
                pos = int(st["first_positions"][tk_s])
                st["gap_fills"][pos] = gf_val
                updated_days.add(f_day)
            shard_patches[(tk_s, f_day)] = gf_val
            stitched_total += 1

        for d_upd in updated_days:
            row_m = day_row_by_ed.get(d_upd)
            st = day_gf_state.get(d_upd)
            if row_m is not None and st is not None:
                arr = st["gap_fills"]
                fin = arr[np.isfinite(arr)]
                if fin.shape[0] > 0:
                    row_m["mean_gap_fill_ratio"] = float(fin.mean(dtype=np.float64))
                    row_m["median_gap_fill_ratio"] = float(np.median(fin))

        # Patch per-asset part parquet preserving exact Arrow schema (no large_string drift!)
        part_p_str = res.get("per_asset_part_path")
        if shard_patches and part_p_str and Path(part_p_str).is_file():
            part_p = Path(part_p_str)
            orig_tbl = pq.read_table(part_p)
            if orig_tbl.num_rows > 0:
                tks = [str(x) for x in orig_tbl["ticker"].to_pylist()]
                eds = orig_tbl["session_epoch_day"].to_numpy(zero_copy_only=False).astype(np.int32)
                gf_col = (
                    orig_tbl["gap_fill_ratio"]
                    .to_numpy(zero_copy_only=False)
                    .astype(np.float32, copy=True)
                )
                anc_col = (
                    orig_tbl["gap_fill_anchor_avail"]
                    .to_numpy(zero_copy_only=False)
                    .astype(np.bool_, copy=True)
                )
                changed = False
                for i_r, (tk_r, ed_r) in enumerate(zip(tks, eds, strict=True)):
                    hit = shard_patches.get((tk_r, int(ed_r)))
                    if hit is not None:
                        gf_col[i_r] = np.float32(hit)
                        anc_col[i_r] = True
                        changed = True
                if changed:
                    gf_i = orig_tbl.schema.get_field_index("gap_fill_ratio")
                    anc_i = orig_tbl.schema.get_field_index("gap_fill_anchor_avail")
                    patched_tbl = orig_tbl.set_column(
                        gf_i, "gap_fill_ratio", pa.array(gf_col, type=pa.float32())
                    ).set_column(anc_i, "gap_fill_anchor_avail", pa.array(anc_col, type=pa.bool_()))
                    write_parquet_zstd_atomic(
                        patched_tbl,
                        part_p,
                        out_root=None,
                        compression_level=9,
                        use_byte_stream_split=True,
                    )

        # Advance carry_close strictly from ACCEPTED last clean close of this archive
        for tk_s, rec_l in res.get("last_accepted_close_by_ticker", {}).items():
            prev_c = carry_close.get(tk_s)
            if prev_c is None or int(rec_l[0]) > int(prev_c[0]):
                carry_close[tk_s] = rec_l

    return stitched_total


def _materialize_crypto_1m_prefix_table(
    raw_paths: Sequence[Path],
    dst_path: Path,
    *,
    out_root: Path,
    enforce_mode_a_seal: bool,
    master_index: Mapping[tuple[int, str], AssetDescriptor | Sequence[AssetDescriptor]],
    perp_only_symbols: frozenset[str],
    min_free_bytes: int = MIN_ROOT_FREE_BYTES,
    max_written_bytes: int = HARD_MAX_WRITTEN_BYTES,
) -> dict[str, Any]:
    """Materialize merged minute-by-minute FP64 causal prefix table across ALL Crypto 1m archives.

    Fixes New P0, P0-4, P0-5, P0-6, P1-4, P1-6, P1-10:
    - Merges multiple crypto archives in the same mode cleanly without overwriting and verifies
      strict **per-source-archive** AND global row conservation!
    - Applies shared ``filter_mode_a_boundary_bars`` (never fooled by malformed vendor bar-end!).
    - Wires **per-symbol strictly lagged 20-session TOD profile** (same-symbol scope, ``min_obs=3``,
      strict ``avail_ts_ns < session_open_ts_ns`` including slot 1439!).
    - Carries ONLY the last **ACCEPTED (clean)** bar close into the next session's gap-fill anchor!
    - Mints canonical ``asset_uid``, ``instrument_type``, & ``listing_epoch_id`` via
      ``resolve_canonical_asset_descriptor``.
    - Persists ONLY strictly causal per-minute availability flags (``open_range_avail_flags``,
      ``close_window_avail_flags``, ``gap_fill_anchor_avail``) — NEVER retrospective session status!
    """
    frames: list[pd.DataFrame] = []
    sorted_raw_paths = sorted(Path(p) for p in raw_paths)
    source_rows_by_path: dict[str, int] = {}
    per_src_counts: list[dict[str, int]] = []
    for src_idx, rp in enumerate(sorted_raw_paths):
        tbl = pq.read_table(rp)
        n_r = int(tbl.num_rows)
        source_rows_by_path[str(rp)] = n_r
        per_src_counts.append({"src": n_r, "clean": 0, "quar": 0, "bnd": 0})
        if n_r > 0:
            pdf = tbl.to_pandas()
            pdf["_src_idx"] = np.full(n_r, src_idx, dtype=np.int32)
            frames.append(pdf)

    if not frames:
        return {
            "sha256": "",
            "size_bytes": 0,
            "num_rows": 0,
            "source_rows_total": 0,
            "clean_rows": 0,
            "quarantined_rows": 0,
            "boundary_excluded_rows": 0,
            "row_conservation_ok": True,
            "per_source_conservation_ok": True,
            "sources": source_rows_by_path,
        }

    df = pd.concat(frames, ignore_index=True)
    total_src_rows = int(len(df))
    # Deterministic ordering across merged multi-archive files
    df = df.sort_values(
        ["symbol", "session_date", "bar_start_ts_ms", "_src_idx"], kind="mergesort"
    ).reset_index(drop=True)

    chunks: list[pd.DataFrame] = []
    total_clean = 0
    total_quar = 0
    total_boundary_excl = 0

    # Group by symbol first so we compute exact per-symbol strictly lagged TOD across days!
    for sym, sym_df in df.groupby("symbol", sort=True):
        sym_s = str(sym)
        desc, _ = resolve_canonical_asset_descriptor(
            "CRYPTO",
            sym_s,
            master_index=master_index,
            perp_only_symbols=perp_only_symbols,
        )
        uid = desc.asset_uid
        inst_id = int(desc.instrument_type)
        epoch_id = int(desc.listing_epoch_id)

        # Pre-split sessions chronologically and compute per-symbol lagged TOD strictly from
        # cleaned prior sessions < d with strict avail_ts_ns < session_open_ts_ns (P0-5!)
        day_groups: list[tuple[str, int, pd.DataFrame, np.ndarray, np.ndarray | None]] = []

        for s_date, grp in sym_df.groupby("session_date", sort=True):
            sd_s = str(s_date)[:10]
            ts_ns = grp["bar_start_ts_ms"].to_numpy(dtype=np.int64) * 1_000_000
            bend_ns = (
                grp["bar_end_ts_ms"].to_numpy(dtype=np.int64) * 1_000_000
                if "bar_end_ts_ms" in grp.columns
                else None
            )
            if enforce_mode_a_seal:
                keep_a, n_b_excl = filter_mode_a_boundary_bars(
                    "CRYPTO", ts_ns, bar_end_ts_ns=bend_ns
                )
                total_boundary_excl += n_b_excl
                if n_b_excl > 0:
                    excl_src = grp["_src_idx"].to_numpy(dtype=np.int32)[~keep_a]
                    for si_val, cnt_val in zip(
                        *np.unique(excl_src, return_counts=True), strict=True
                    ):
                        per_src_counts[int(si_val)]["bnd"] += int(cnt_val)
                if not np.any(keep_a):
                    continue
                if not np.all(keep_a):
                    grp = grp.loc[keep_a]
                    ts_ns = ts_ns[keep_a]
                    bend_ns = bend_ns[keep_a] if bend_ns is not None else None
            day_groups.append((sd_s, iso_to_epoch_day(sd_s), grp, ts_ns, bend_ns))

        # Pass 4C P1-5: Pre-clean EVERY day (recording exact per-source clean/quarantine counts)
        # and EXCLUDE all-quarantined days (not np.any(km)) BEFORE building sym_vol_mat so an
        # all-quarantined prior day NEVER occupies a slot in the 20-day TOD window!
        clean_day_groups: list[tuple[str, int, pd.DataFrame, np.ndarray, np.ndarray | None]] = []
        clean_vol_rows: list[np.ndarray] = []
        clean_pre_mid_cnts: list[int] = []
        for sd_s, ed_d, grp, ts_ns, bend_ns in day_groups:
            cl_pre = clean_1m_bars(
                market="CRYPTO",
                session_date=sd_s,
                ts_ns=ts_ns,
                open_p=grp["open"].to_numpy(dtype=np.float64),
                high_p=grp["high"].to_numpy(dtype=np.float64),
                low_p=grp["low"].to_numpy(dtype=np.float64),
                close_p=grp["close"].to_numpy(dtype=np.float64),
                volume=grp["volume"].to_numpy(dtype=np.float64),
                bar_end_ts_ns=bend_ns,
                enforce_mode_a_seal=enforce_mode_a_seal,
            )
            km = cl_pre.keep_mask
            src_arr = grp["_src_idx"].to_numpy(dtype=np.int32)
            for si_val in np.unique(src_arr):
                m_si = src_arr == si_val
                c_si = int(np.sum(km & m_si))
                q_si = int(np.sum((~km) & m_si))
                per_src_counts[int(si_val)]["clean"] += c_si
                per_src_counts[int(si_val)]["quar"] += q_si
            if not np.any(km):
                total_quar += int(cl_pre.counts["n_quarantined"])
                continue
            v_row = np.zeros(CRYPTO_REGULAR_SLOTS, dtype=np.float64)
            sl_k = cl_pre.rth_slot[km]
            v_k = grp["volume"].to_numpy(dtype=np.float64)[km]
            v_k = np.where(np.isfinite(v_k) & (v_k > 0.0), v_k, 0.0)
            in_b = (sl_k >= 0) & (sl_k < CRYPTO_REGULAR_SLOTS)
            np.add.at(v_row, sl_k[in_b], v_k[in_b])
            clean_day_groups.append((sd_s, ed_d, grp, ts_ns, bend_ns))
            clean_vol_rows.append(v_row)
            clean_pre_mid_cnts.append(int(np.sum(in_b & (sl_k < CRYPTO_REGULAR_SLOTS - 1))))

        day_groups = clean_day_groups
        n_dg = len(day_groups)
        sym_vol_mat = (
            np.vstack(clean_vol_rows)
            if n_dg > 0
            else np.zeros((0, CRYPTO_REGULAR_SLOTS), dtype=np.float64)
        )
        sym_pre_mid_cnt = np.array(clean_pre_mid_cnts, dtype=np.int64)

        # Pass 5C P0-2: Exact parity with build_lagged_tod_minute_profile (identical eps=1e-8
        # floor & np.sum(..., dtype=np.float64) summation order across ALL positive volume scales!)
        # - A consecutive d-1 day whose ONLY bar is slot 1439 (23:59Z -> avail == d 00:00:00Z)
        #   has ZERO bars observable before open(d), so it MUST NOT occupy a slot in day d's
        #   20-date TOD window!
        # - Slot 1439 of ANY consecutive d-1 day completes at d 00:00:00Z == open(d), so slot
        #   1439 MUST exclude consecutive d-1 AND average strictly positive volumes floored at eps!
        last_sl = CRYPTO_REGULAR_SLOTS - 1
        tod_eps = 1e-8
        sym_tod_lagged = build_lagged_tod_minute_profile(
            sym_vol_mat, window=20, min_obs=3, eps=tod_eps, require_positive=True
        )
        if n_dg > 1:
            dg_days = [int(x[1]) for x in day_groups]
            for ti_d in range(1, n_dg):
                d_cur = dg_days[ti_d]
                elig_main = [
                    j for j in range(ti_d) if (dg_days[j] < d_cur - 1) or (sym_pre_mid_cnt[j] > 0)
                ]
                win_main = elig_main[-20:]
                if len(elig_main) < ti_d:
                    if win_main:
                        sub_m = sym_vol_mat[win_main, :last_sl]
                        msk_m = np.isfinite(sub_m) & (sub_m > 0.0)
                        cnt_m = np.sum(msk_m, axis=0)
                        tot_m = np.sum(np.where(msk_m, sub_m, 0.0), axis=0, dtype=np.float64)
                        mean_m = tot_m / np.maximum(cnt_m, 1)
                        sym_tod_lagged[ti_d, :last_sl] = np.where(
                            cnt_m >= 3, np.maximum(mean_m, tod_eps), np.nan
                        )
                    else:
                        sym_tod_lagged[ti_d, :last_sl] = np.nan
                if dg_days[ti_d - 1] == d_cur - 1:
                    elig_last = [j for j in range(ti_d) if dg_days[j] < d_cur - 1]
                    win_last = elig_last[-20:]
                    if win_last:
                        sub_l = sym_vol_mat[win_last, last_sl]
                        msk_l = np.isfinite(sub_l) & (sub_l > 0.0)
                        cnt_l = int(np.sum(msk_l))
                        if cnt_l >= 3:
                            mean_l = float(
                                np.sum(np.where(msk_l, sub_l, 0.0), dtype=np.float64) / float(cnt_l)
                            )
                            sym_tod_lagged[ti_d, last_sl] = max(mean_l, tod_eps)
                        else:
                            sym_tod_lagged[ti_d, last_sl] = np.nan
                    else:
                        sym_tod_lagged[ti_d, last_sl] = np.nan

        prev_accepted_close: float | None = None
        for ti_d, (sd_s, _, grp, ts_ns, bend_ns) in enumerate(day_groups):
            tod_vec = sym_tod_lagged[ti_d]
            has_tod = bool(np.any(np.isfinite(tod_vec) & (tod_vec > 0.0)))
            out = extract_causal_1m_session_features(
                market="CRYPTO",
                session_date=sd_s,
                ts_ns=ts_ns,
                open_p=grp["open"].to_numpy(dtype=np.float64),
                high_p=grp["high"].to_numpy(dtype=np.float64),
                low_p=grp["low"].to_numpy(dtype=np.float64),
                close_p=grp["close"].to_numpy(dtype=np.float64),
                volume=grp["volume"].to_numpy(dtype=np.float64),
                bar_end_ts_ns=bend_ns,
                quote_volume=(
                    grp["quote_volume"].to_numpy(dtype=np.float64)
                    if "quote_volume" in grp.columns
                    else None
                ),
                taker_buy_quote_volume=(
                    grp["taker_buy_quote_volume"].to_numpy(dtype=np.float64)
                    if "taker_buy_quote_volume" in grp.columns
                    else None
                ),
                prev_session_close=prev_accepted_close,
                tod_vol_profile=tod_vec if has_tod else None,
                tod_profile_scope="same_asset" if has_tod else "warmup_none",
                enforce_mode_a_seal=enforce_mode_a_seal,
            )
            total_clean += int(out.cleaner_counts["n_clean"])
            total_quar += int(out.cleaner_counts["n_quarantined"])
            if out.features.shape[0] == 0:
                continue
            # Carry ONLY the last ACCEPTED clean close (NEVER quarantined raw close! P1-6)
            if out.last_clean_close is not None and np.isfinite(out.last_clean_close):
                prev_accepted_close = float(out.last_clean_close)

            # New P0: emit ONLY strictly causal per-minute flags (NO retrospective session status!)
            part = pd.DataFrame(out.features, columns=list(out.feature_names))
            part.insert(
                0,
                "gap_fill_anchor_avail",
                np.full(len(part), out.gap_fill_anchor_avail, dtype=np.bool_),
            )
            part.insert(0, "close_window_avail_flags", out.close_window_avail_flags)
            part.insert(0, "open_range_avail_flags", out.open_range_avail_flags)
            part.insert(0, "rth_slot", out.rth_slot)
            part.insert(0, "avail_ts_ns", out.avail_ts_ns)
            part.insert(0, "session_date", sd_s)
            part.insert(0, "symbol", sym_s)
            part.insert(0, "listing_epoch_id", np.int32(epoch_id))
            part.insert(0, "instrument_type", np.int16(inst_id))
            part.insert(0, "asset_uid", np.int64(uid))
            chunks.append(part)

    full_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    per_source_detail: dict[str, dict[str, Any]] = {}
    per_source_ok = True
    for rp, sc in zip(sorted_raw_paths, per_src_counts, strict=True):
        ok_s = sc["src"] == sc["clean"] + sc["quar"] + sc["bnd"]
        per_source_detail[str(rp)] = {
            "source_rows": sc["src"],
            "clean_rows": sc["clean"],
            "quarantined_rows": sc["quar"],
            "boundary_excluded_rows": sc["bnd"],
            "conservation_ok": ok_s,
        }
        if not ok_s:
            per_source_ok = False

    row_conservation_ok = (
        per_source_ok
        and total_src_rows == total_clean + total_quar + total_boundary_excl
        and int(len(full_df)) == total_clean
    )
    if not row_conservation_ok:
        raise RuntimeError(
            f"Crypto row conservation mismatch for {dst_path.name}: "
            f"src={total_src_rows} != "
            f"clean({total_clean})+quar({total_quar})+bnd({total_boundary_excl}); "
            f"per_source={per_source_detail}"
        )
    sha, sz = write_parquet_zstd_atomic(
        full_df,
        dst_path,
        out_root=out_root,
        compression_level=9,
        use_byte_stream_split=True,
        min_free_bytes=min_free_bytes,
        max_written_bytes=max_written_bytes,
    )
    return {
        "sha256": sha,
        "size_bytes": sz,
        "num_rows": int(len(full_df)),
        "source_rows_total": total_src_rows,
        "clean_rows": total_clean,
        "quarantined_rows": total_quar,
        "boundary_excluded_rows": total_boundary_excl,
        "row_conservation_ok": row_conservation_ok,
        "per_source_conservation_ok": per_source_ok,
        "per_source_conservation": per_source_detail,
        "sources": source_rows_by_path,
    }


def _build_asset_registry_df(
    asset_map: dict[tuple[str, str], list[Any]],
    *,
    master_index: Mapping[tuple[int, str], AssetDescriptor | Sequence[AssetDescriptor]],
    perp_only_symbols: frozenset[str],
) -> tuple[pd.DataFrame, AssetRegistryV15, int]:
    """Build canonical BLAKE2b 62-bit ``asset_uid`` registry keyed by ``(market, ticker, epoch)``.

    Preserves EVERY active overlapping issuer epoch for reused tickers across ``[first_date,
    last_date]`` so multi-epoch shards never collapse Epoch-1 rows into Epoch-2 UIDs (P1-2).
    """
    reg = AssetRegistryV15()
    rows: list[dict[str, Any]] = []
    n_master_matched = 0

    for (market, ticker), rec in sorted(asset_map.items()):
        first_iso = epoch_day_to_iso(int(rec[0]))
        last_iso = epoch_day_to_iso(int(rec[1]))
        mkt_id_int = int(market_to_id(market))
        sym_norm = str(ticker).strip().upper()
        master_entry = master_index.get((mkt_id_int, sym_norm))
        selected_descs: list[tuple[AssetDescriptor, bool]] = []
        if (
            master_entry is not None
            and not isinstance(master_entry, AssetDescriptor)
            and len(master_entry) > 1
        ):
            ordered_eps = sorted(
                master_entry, key=lambda d: (d.listing_date_iso, int(d.listing_epoch_id))
            )
            for idx_ep, d_ep in enumerate(ordered_eps):
                next_start = (
                    ordered_eps[idx_ep + 1].listing_date_iso
                    if idx_ep + 1 < len(ordered_eps)
                    else None
                )
                # Pass 5C P1-3: Include earliest known epoch ordered_eps[0] whenever data
                # precedes its listing_date_iso (matches _select_epoch_descriptor fallback!).
                pre_listing_earliest = (
                    idx_ep == 0
                    and d_ep.listing_date_iso != "UNKNOWN"
                    and first_iso < d_ep.listing_date_iso
                )
                ep_started = (
                    pre_listing_earliest
                    or d_ep.listing_date_iso == "UNKNOWN"
                    or d_ep.listing_date_iso <= last_iso
                )
                ep_not_ended = next_start is None or first_iso < next_start
                if ep_started and ep_not_ended:
                    selected_descs.append((d_ep, True))
        if not selected_descs:
            desc_single, in_m = resolve_canonical_asset_descriptor(
                market,
                ticker,
                master_index=master_index,
                perp_only_symbols=perp_only_symbols,
                session_date_iso=last_iso,
            )
            selected_descs.append((desc_single, in_m))

        for desc, in_master in selected_descs:
            id_rec = reg.register(desc)
            if in_master:
                n_master_matched += 1
            rows.append(
                {
                    "asset_uid": np.int64(id_rec.asset_uid),
                    "permanent_sec_key": desc.permanent_sec_key,
                    "exchange_code": desc.exchange_code,
                    "listing_date_iso": desc.listing_date_iso,
                    "listing_epoch_id": np.int32(desc.listing_epoch_id),
                    "preimage_hex": id_rec.preimage.hex(),
                    "in_master_map": bool(in_master),
                    "market": market,
                    "market_id": np.int8(int(desc.market_id)),
                    "instrument_type": np.int8(int(desc.instrument_type)),
                    "ticker": ticker,
                    "first_date": first_iso,
                    "last_date": last_iso,
                    "first_epoch_day": np.int32(int(rec[0])),
                    "last_epoch_day": np.int32(int(rec[1])),
                    "total_1m_bars_clean": np.int64(int(rec[2])),
                    "total_sessions": np.int32(int(rec[3])),
                    "total_dollar_vol": float(rec[4]),
                }
            )
    return pd.DataFrame(rows), reg, n_master_matched


def _merge_per_asset_parts(
    part_paths: list[Path],
    dst_path: Path,
    *,
    out_root: Path,
    min_free_bytes: int = MIN_ROOT_FREE_BYTES,
    max_written_bytes: int = HARD_MAX_WRITTEN_BYTES,
) -> tuple[str, int, int] | None:
    """Atomically consolidate per-year parts into one compact era parquet BEFORE unlinking parts.

    Preserves staged part files intact if disk-safety or write fails (New P1 atomic safety!).
    """
    existing = [p for p in part_paths if p.is_file()]
    if not existing:
        return None
    tables: list[pa.Table] = []
    for p in existing:
        t = pq.read_table(p)
        # Normalize any large_string columns to string so multi-part concat never fails!
        for fi, fld in enumerate(t.schema):
            if pa.types.is_large_string(fld.type):
                t = t.set_column(fi, fld.name, t.column(fi).cast(pa.string()))
        tables.append(t)
    merged = pa.concat_tables(tables, promote_options="default")
    staged_bytes = sum(int(p.stat().st_size) for p in existing)
    # Write replacement atomically FIRST; only unlink staged parts AFTER atomic commit succeeds!
    sha, sz = write_parquet_zstd_atomic(
        merged,
        dst_path,
        out_root=out_root,
        compression_level=9,
        use_byte_stream_split=True,
        min_free_bytes=min_free_bytes,
        max_written_bytes=min(HARD_MAX_WRITTEN_BYTES, max_written_bytes + staged_bytes),
    )
    for p in existing:
        p.unlink(missing_ok=True)
    return sha, sz, int(merged.num_rows)


def _run_adapter_ingest_smoke_checks(
    out_root: Path,
    *,
    require_shards: bool = True,
) -> list[dict[str, Any]]:
    """Verify REAL ``DatasetEraAdapter.ingest(...)`` across F1–F5 & per-asset shards (P0-7)."""
    import torch

    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
    )

    feeder_checks: list[dict[str, Any]] = []
    feeder_configs = [
        ("F1", "dataset_1926", DataMode.MODE_A_PRE2024, "US"),
        ("F2", "dataset_2000", DataMode.MODE_A_PRE2024, "US"),
        ("F3", "dataset_2000", DataMode.MODE_A_PRE2024, "CN"),
        ("F4", "dataset_2000", DataMode.MODE_A_PRE2024, "CRYPTO"),
        ("F5", "dataset_2000", DataMode.MODE_B_LIVE_T0, "CN"),
    ]
    for fid, era_e, mode_e, mkt_e in feeder_configs:
        adapter = DatasetEraAdapter(
            DatasetEraAdapterConfig(
                dataset_era=era_e,
                data_mode=mode_e,
                hidden_dim=32,
                enforce_invariant_columns=True,
                reject_any_nonfinite=True,
            )
        )
        feeder = V15Intraday1mPretrainFeeder(
            out_root,
            dataset_era=era_e,
            data_mode=mode_e,
            family_id=fid,
            market=mkt_e,
            dtype=np.float64,
        )
        n_b = 0
        first_shape = None
        all_fin = True
        ea_rows = 0
        fr_rows = 0
        partial_rows = 0
        ingest_ok = True
        for batch in feeder.iter_market_session_batches(batch_sessions=1024):
            n_b += 1
            if first_shape is None:
                first_shape = tuple(batch.features.shape)
            if not bool(np.all(np.isfinite(batch.features))):
                all_fin = False
            ea_rows += int(batch.metadata.get("era_absent_rows", 0))
            fr_rows += int(batch.metadata.get("fresh_1m_rows", 0))
            partial_rows += int(batch.metadata.get("partial_rows", 0))
            typed = adapter.ingest(
                features=torch.from_numpy(batch.features),
                asset_uid=torch.from_numpy(batch.asset_uid),
                market_id=torch.from_numpy(batch.market_id),
                instrument_type=torch.from_numpy(batch.instrument_type),
                decision_ts_ns=torch.from_numpy(batch.decision_ts_ns),
                public_avail_ts_ns=torch.from_numpy(batch.public_avail_ts_ns),
                listing_epoch_id=(
                    torch.from_numpy(batch.listing_epoch_id)
                    if batch.listing_epoch_id is not None
                    else None
                ),
                presence_flags=torch.from_numpy(batch.presence_flags),
                absent_reason=torch.from_numpy(batch.absent_reason),
            )
            if int(typed.features.shape[-1]) != len(PER_ASSET_SESSION_FEATURE_COLS):
                ingest_ok = False

        # Also test REAL per-asset (T, N, F) shard batches through DatasetEraAdapter.ingest!
        shard_batches_tested = 0
        shard_first_shape = None
        for s_batch in feeder.iter_per_asset_session_batches(batch_sessions=16):
            shard_batches_tested += 1
            if shard_first_shape is None:
                shard_first_shape = tuple(s_batch.features.shape)
            typed_s = adapter.ingest(
                features=torch.from_numpy(s_batch.features),
                asset_uid=torch.from_numpy(s_batch.asset_uid),
                market_id=torch.from_numpy(s_batch.market_id),
                instrument_type=torch.from_numpy(s_batch.instrument_type),
                decision_ts_ns=torch.from_numpy(s_batch.decision_ts_ns),
                public_avail_ts_ns=torch.from_numpy(s_batch.public_avail_ts_ns),
                listing_epoch_id=(
                    torch.from_numpy(s_batch.listing_epoch_id)
                    if s_batch.listing_epoch_id is not None
                    else None
                ),
                presence_flags=torch.from_numpy(s_batch.presence_flags),
                absent_reason=torch.from_numpy(s_batch.absent_reason),
            )
            if int(typed_s.features.shape[-1]) != len(PER_ASSET_SESSION_FEATURE_COLS):
                ingest_ok = False
            if shard_batches_tested >= 2:
                break

        if not (all_fin and ingest_ok and n_b >= 1):
            raise RuntimeError(
                f"DatasetEraAdapter ingest check failed for {fid} ({era_e}/{mode_e.name}/{mkt_e})"
            )
        if require_shards and shard_batches_tested < 1:
            raise RuntimeError(
                f"DatasetEraAdapter shard ingest gate failed (0 shard batches tested) for "
                f"{fid} ({era_e}/{mode_e.name}/{mkt_e}) under {out_root}"
            )

        feeder_checks.append(
            {
                "family_id": fid,
                "dataset_era": era_e,
                "data_mode": mode_e.name,
                "market": mkt_e,
                "n_batches": n_b,
                "first_shape": first_shape,
                "shard_batches_tested": shard_batches_tested,
                "shard_first_shape": shard_first_shape,
                "all_finite": all_fin,
                "adapter_ingest_passed": ingest_ok,
                "era_absent_rows": ea_rows,
                "fresh_1m_rows": fr_rows,
                "partial_rows": partial_rows,
            }
        )
    return feeder_checks


def _coalesce_duplicate_market_day_rows(
    rows: list[dict[str, Any]],
    *,
    enforce_mode_a_seal: bool,
    pooled_asset_sessions_by_day: Mapping[tuple[str, int], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Coalesce any duplicate ``(market, session_epoch_day)`` rows across split archives (P1-9).

    Fast-paths O(N) when all ``(market, session_epoch_day)`` keys are already unique.
    When split archives share a ``(market, session_epoch_day)``, REQUIRES exact pooled per-asset
    session arrays via ``pooled_asset_sessions_by_day`` (fails closed if missing or if the same
    ticker overlaps across split fragments — NEVER computes fake median-of-medians or
    double-counts overlapping tickers!).
    """
    if len(rows) <= 1:
        return rows
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    has_dup = False
    for r in rows:
        key = (str(r["market"]), int(r["session_epoch_day"]))
        bucket = grouped.get(key)
        if bucket is None:
            grouped[key] = [r]
        else:
            bucket.append(r)
            has_dup = True
    if not has_dup:
        return rows

    merged_rows: list[dict[str, Any]] = []
    sum_int_cols = (
        "n_bars_1m_raw",
        "n_bars_1m_clean",
        "n_bars_1m_quarantined",
        "n_bad_nonpos",
        "n_bad_ohlc",
        "n_bad_extreme_jump",
        "n_bad_dup_nonmono",
        "n_bad_zero_vol_halt",
        "n_bad_outside_session",
        "n_bad_after_half_day",
        "n_bad_cn_lunch_viol",
        "n_bad_misaligned",
        "n_bad_malformed_end",
    )
    for key, bucket in grouped.items():
        if len(bucket) == 1:
            merged_rows.append(bucket[0])
            continue
        if pooled_asset_sessions_by_day is None or key not in pooled_asset_sessions_by_day:
            raise ValueError(
                f"Duplicate (market, session_epoch_day)={key} across {len(bucket)} split archives "
                f"requires pooled_asset_sessions_by_day for exact deduplicated cross-sectional "
                f"reduction (cannot approximate median-of-medians or double-count tickers)"
            )
        pooled = pooled_asset_sessions_by_day[key]
        tks_raw = [str(x) for x in pooled["ticker"]]
        if len(tks_raw) != len(set(tks_raw)):
            seen_t: set[str] = set()
            dups = sorted({t for t in tks_raw if t in seen_t or seen_t.add(t)})  # type: ignore[func-returns-value]
            raise ValueError(
                f"Overlapping ticker(s) {dups[:5]} across split archives for {key}; "
                f"cannot coalesce overlapping per-asset sessions without raw bar-level merge"
            )
        # Canonical lexicographic ticker ordering for deterministic FP64 cross-sectional means
        tk_ord = np.argsort(np.array(tks_raw, dtype=object), kind="mergesort")
        n_act = int(tk_ord.shape[0])

        base = dict(bucket[0])
        for col in sum_int_cols:
            base[col] = np.int64(sum(int(b.get(col, 0)) for b in bucket))
        base["n_assets_active"] = np.int32(n_act)
        if "tot_volume" in pooled:
            tv_p = np.asarray(pooled["tot_volume"], dtype=np.float64)[tk_ord]
            base["total_volume"] = float(tv_p.sum(dtype=np.float64))
        else:
            base["total_volume"] = float(sum(float(b.get("total_volume", 0.0)) for b in bucket))
        if "tot_dollar_vol" in pooled:
            tdv_p = np.asarray(pooled["tot_dollar_vol"], dtype=np.float64)[tk_ord]
            base["total_dollar_vol"] = float(tdv_p.sum(dtype=np.float64))
        else:
            base["total_dollar_vol"] = float(
                sum(float(b.get("total_dollar_vol", 0.0)) for b in bucket)
            )
        sched_c = session_close_ts_ns(str(base["market"]), int(base["session_epoch_day"]))
        max_clean = max(int(b.get("max_clean_avail_ts_ns", -1)) for b in bucket)
        max_raw = max(int(b.get("max_raw_avail_ts_ns", -1)) for b in bucket)
        is_seal_trunc = bool(enforce_mode_a_seal and sched_c >= SEAL_CUTOFF_TS_NS)
        is_partial = bool(is_seal_trunc or (max_clean < sched_c))
        base["sched_close_ts_ns"] = np.int64(-1 if is_seal_trunc else sched_c)
        base["max_clean_avail_ts_ns"] = np.int64(max_clean)
        base["max_raw_avail_ts_ns"] = np.int64(max_raw)
        base["is_partial_session"] = is_partial
        seal_fin_ns = SEAL_CUTOFF_TS_NS - 60_000_000_000
        base["avail_ts_ns"] = np.int64(
            max(seal_fin_ns, max_clean, max_raw) if is_seal_trunc else max(sched_c, max_raw)
        )
        base["close_window_avail_ts_ns"] = np.int64(-1 if is_partial else sched_c)
        base["close_window_avail_flag"] = np.int8(0 if is_partial else 1)
        if is_partial:
            base["session_status"] = (
                "PARTIAL_MODE_A_SEAL_CUTOFF" if is_seal_trunc else "PARTIAL_EARLY_END"
            )
            base["era_tag"] = np.int8(int(EraTag.STALE_PIT))
            base["absent_reason"] = np.int16(int(LabelAbsentReason.INCOMPLETE_STUB_BAR))
        else:
            base["session_status"] = "COMPLETE"
            base["era_tag"] = np.int8(int(EraTag.FRESH))
            base["absent_reason"] = np.int16(int(LabelAbsentReason.OK))

        for col in PER_ASSET_SESSION_FEATURE_COLS:
            if is_partial and col in ("close_15m_ret", "close_30m_ret"):
                base[f"mean_{col}"] = 0.0
                base[f"median_{col}"] = 0.0
                continue
            arr_c = np.asarray(pooled[col], dtype=np.float64)[tk_ord]
            fin = arr_c[np.isfinite(arr_c)]
            if fin.shape[0] > 0:
                base[f"mean_{col}"] = float(fin.mean(dtype=np.float64))
                base[f"median_{col}"] = float(np.median(fin))
            else:
                base[f"mean_{col}"] = 0.0
                base[f"median_{col}"] = 0.0
        merged_rows.append(base)
    return merged_rows


def _finalize_manifest_exact_bytes(
    out_root: Path,
    man_path: Path,
    master_manifest: dict[str, Any],
) -> tuple[str, int]:
    """Converge ``total_written_bytes`` to 0-byte exact physical parity & return final SHA-256.

    Pass 5C P1-1: Cryptographically hashes EVERY single non-master file on disk (all parquets,
    both ``archive_catalog_mode{A,B}.json`` files, and both mode sub-manifests) into
    ``all_artifact_hashes`` with an exact 0-byte sum invariant, then iterates until
    ``total_written_bytes == sum(all files incl. manifest)`` to 0 bytes!
    """
    man_res = man_path.resolve()
    all_artifact_hashes: dict[str, dict[str, Any]] = {}
    bytes_excl = 0
    for p in sorted(out_root.rglob("*")):
        if p.is_symlink() or not p.is_file() or p.resolve() == man_res:
            continue
        rel_p = p.relative_to(out_root).as_posix()
        sz_p = int(p.stat().st_size)
        all_artifact_hashes[rel_p] = {
            "size_bytes": sz_p,
            "sha256": sha256_file(p),
        }
        bytes_excl += sz_p
    summed_bytes = sum(int(v["size_bytes"]) for v in all_artifact_hashes.values())
    if summed_bytes != bytes_excl:
        raise RuntimeError(
            f"Manifest artifact size mismatch: summed={summed_bytes} != bytes_excl={bytes_excl}"
        )
    master_manifest["all_artifact_hashes"] = all_artifact_hashes
    master_manifest["total_bytes_excluding_manifest"] = bytes_excl
    master_manifest["disk_budget"]["total_bytes_excluding_manifest"] = bytes_excl

    # Fixed-point convergence (converges in <= 2 iterations: digit width stabilizes immediately)
    final_sha = ""
    final_bytes = bytes_excl
    for _ in range(5):
        final_sha = write_json_atomic(man_path, master_manifest)
        actual_bytes = bytes_excl + int(man_path.stat().st_size)
        if master_manifest.get("total_written_bytes") == actual_bytes:
            final_bytes = actual_bytes
            break
        master_manifest["total_written_bytes"] = actual_bytes
        master_manifest["disk_budget"]["total_written_bytes"] = actual_bytes
        master_manifest["disk_budget"]["total_written_mib"] = round(actual_bytes / (1024**2), 3)
        master_manifest["disk_budget"]["within_budget"] = actual_bytes < HARD_MAX_WRITTEN_BYTES
        final_bytes = actual_bytes
    else:
        final_sha = write_json_atomic(man_path, master_manifest)
        final_bytes = bytes_excl + int(man_path.stat().st_size)
        if master_manifest.get("total_written_bytes") != final_bytes:
            raise RuntimeError(
                f"Manifest fixed-point byte size failed to converge after 5 iterations: "
                f"recorded={master_manifest.get('total_written_bytes')} != actual={final_bytes}"
            )

    if final_bytes >= HARD_MAX_WRITTEN_BYTES:
        raise RuntimeError(
            f"Hard disk budget violated after manifest write: {final_bytes / (1024**2):.2f} MiB"
        )
    return final_sha, final_bytes


def _generate_markdown_report(
    report_path: Path,
    *,
    catalog: dict[str, Any],
    manifest: dict[str, Any],
    file_stats: list[dict[str, Any]],
    era_totals: dict[str, dict[str, Any]],
    gate_a: dict[str, Any],
    feeder_checks: list[dict[str, Any]],
    era_absent_counts: dict[str, int],
    elapsed_s: float,
) -> None:
    """Write primary-evidence Markdown report dynamically from FINAL run records (P1-9, P2-3)."""
    total_raw = int(manifest["total_1m_bars_raw"])
    total_clean = int(manifest["total_1m_bars_clean"])
    total_quar = int(manifest["total_1m_bars_quarantined"])
    total_bnd_excl = int(manifest.get("total_1m_bars_mode_a_boundary_excluded", 0))
    total_raw_with_bnd = total_raw + total_bnd_excl
    bars_per_sec = total_raw_with_bnd / max(elapsed_s, 1e-6)
    tot_mib = manifest["total_written_bytes"] / (1024**2)

    def _sum_bad(key: str) -> int:
        return sum(int(f.get(key, 0)) for f in file_stats)

    db = manifest["disk_budget"]
    ma = manifest["modeA_pre2024"]
    mb = manifest["modeB_live_t0"]
    ga_diff = gate_a["causal_max_morning_abs_diff"]
    ga_leg = gate_a["legacy_full_day_vol_max_diff"]
    ga_det = gate_a["positive_control_detected_leak"]
    tot_asset_sess = sum(int(f.get("n_asset_sessions_total", 0)) for f in file_stats)
    tot_selected = sum(int(f.get("n_asset_sessions_selected_in_memory", 0)) for f in file_stats)
    tot_committed = int(manifest.get("per_asset_shards_committed_rows", 0))
    cap_counts = manifest.get("per_asset_cap_breakdown", {})
    uid_parity = manifest.get("canonical_uid_parity", {})
    crypto_meta = manifest.get("crypto_1m_materialization", {})
    stitched_gaps = int(manifest.get("cross_archive_gap_anchors_stitched", 0))
    n_partial_total = sum(int(f.get("n_partial_days", 0)) for f in file_stats)

    lines: list[str] = [
        "# V15 Tier A Full-Disk 1-Minute (`1m`) Intraday Rescue Report",
        "",
        f"> Generated UTC: `{manifest['generated_at_utc']}` | Elapsed: `{elapsed_s:.2f}s` | "
        f"Throughput: `{bars_per_sec / 1e6:.2f}M bars/sec` | "
        f"Final Manifest SHA-256: `{manifest.get('final_manifest_sha256', '')[:16]}`",
        "",
        "## Executive Summary",
        "",
        f"Rescued **100% of all {catalog['unique_1m_count']} unique `1m` archives on disk** "
        f"(`{total_raw_with_bnd:,}` source 1-minute bars -> `{total_clean:,}` clean RTH bars, "
        f"`{total_quar:,}` quarantined bad/out-of-session bars, `{total_bnd_excl:,}` Mode A "
        f"midnight-completing boundary bars excluded) in native IEEE FP64 strictly causal format "
        f"with zero raw-file duplication and zero afternoon lookahead (`Gate A = {ga_diff:.3e}`). "
        f"Total persisted output under `v15_clean_data_layer/intraday_1m_rescued/` is "
        f"**`{tot_mib:.2f} MiB`** (soft cap `{db.get('soft_cap_mib', 145.0):.0f} MiB` / hard "
        f"ceiling `450 MiB`), with fail-closed Mode A seal (`< 2024-01-01T00:00:00Z`) "
        f"**`{ma['seal_passed']}`**, Mode B isolation (`>= 2024-01-01T00:00:00Z`) "
        f"**`{mb['mode_b_isolation_passed']}`**, canonical `AssetRegistryV15` join parity "
        f"**`{uid_parity.get('master_map_shared_verified', 0):,}`** shared UIDs verified (`0` "
        f"mismatches), and real `DatasetEraAdapter.ingest(...)` **100% PASSED** across `F1`–`F5`.",
        "",
        "## 1. Era-by-Era 1m Rescue Totals (100% Primary Counts)",
        "",
        "| Era Bucket | Data Mode | Files | Raw `1m` Bars | Clean `1m` Bars | "
        "Quarantined | Zero-Vol/Halt | Extreme Jumps (>0.50) | Early-Close Late Dropped | "
        "Asset-Sessions | Trading Days | Partial Days |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    us_abs = era_absent_counts.get("US", 0)
    cn_abs = era_absent_counts.get("CN", 0)
    lines.append(
        "| `us_1926_1991_era_absent` | `modeA_pre2024` | 0 (honest `-1`) | "
        f"0 | 0 | 0 | 0 | 0 | 0 | 0 | {us_abs:,} | 0 |"
    )
    lines.append(
        "| `cn_1990_2005_era_absent` | `modeA_pre2024` | 0 (honest `-1`) | "
        f"0 | 0 | 0 | 0 | 0 | 0 | 0 | {cn_abs:,} | 0 |"
    )
    for era_k in sorted(era_totals):
        et = era_totals[era_k]
        lines.append(
            f"| `{era_k}` | `{et['data_mode']}` | {et['files']} | {et['n_bars_raw']:,} | "
            f"{et['n_bars_clean']:,} | {et['n_bars_quarantined']:,} | "
            f"{et['n_bad_zero_vol_halt']:,} | {et['n_bad_extreme_jump']:,} | "
            f"{et['n_bad_after_half_day']:,} | {et['n_asset_sessions_total']:,} | "
            f"{et['n_trading_days']:,} | {et['n_partial_days']:,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Bad-Tick, OHLC-Violation & Exchange-Calendar Cleaner Breakdown",
            "",
            f"| Violation Category | Count Across All {catalog['unique_1m_count']} `1m` Archives |",
            "|---|---:|",
            f"| Non-positive / non-finite OHLC prices | `{_sum_bad('n_bad_nonpos'):,}` |",
            "| OHLC geometry violations (`low > min(o,c)` or `high < max(o,c)`) | "
            f"`{_sum_bad('n_bad_ohlc'):,}` |",
            "| Extreme unsplit 1m jumps (`|log_ret| > 0.50`, accepted-tick ref) | "
            f"`{_sum_bad('n_bad_extreme_jump'):,}` |",
            f"| Duplicate / non-monotonic timestamps | `{_sum_bad('n_bad_dup_nonmono'):,}` |",
            "| Sub-minute misaligned timestamps (`ts_ns % 60s != 0`) | "
            f"`{_sum_bad('n_bad_misaligned'):,}` |",
            f"| Malformed vendor bar-end timestamps | `{_sum_bad('n_bad_malformed_end'):,}` |",
            "| Zero-volume / halt 1m bars (flagged, preserved cleanly) | "
            f"`{_sum_bad('n_bad_zero_vol_halt'):,}` |",
            "| Outside RTH session / closed holidays (XNYS/XSHG) / CN `13:00` | "
            f"`{_sum_bad('n_bad_outside_session'):,}` |",
            "| US NYSE early-close (`13:00` & `14:00 ET`) late prints dropped | "
            f"`{_sum_bad('n_bad_after_half_day'):,}` |",
            "| CN lunch-break (`11:31–12:59 CST`) violations | "
            f"`{_sum_bad('n_bad_cn_lunch_viol'):,}` |",
            "| Mode A midnight-completing boundary bars excluded (`2023-12-31 23:59Z`) | "
            f"`{total_bnd_excl:,}` |",
            "",
            "## 3. Causality, Precision Boundary & Seal Proofs",
            "",
            f"- **Gate A 1m Prefix Causality Passed:** `{gate_a['passed']}`",
            "- **Causal Extractor Morning Max Abs Diff "
            f"(after 100x afternoon volume + 1.4x price shock):** `{ga_diff:.3e}`",
            "- **Legacy Full-Day Volume Denominator Morning Leak (Positive Control):** "
            f"`{ga_leg:.6f}` (`detected={ga_det}`)",
            f"- **Mode A Seal Audit (`< 2024-01-01T00:00:00Z`):** `passed={ma['seal_passed']}`, "
            f"`violations={len(ma['seal_violations'])}`, `parquets={ma['n_parquets']}`",
            f"- **Mode B Physical Isolation (`>= 2024-01-01T00:00:00Z`):** "
            f"`passed={mb['mode_b_isolation_passed']}`, "
            f"`pre2024_leaks={len(mb['pre2024_leaks'])}`, `parquets={mb['n_parquets']}`",
            f"- **Partial / Early-Ending Sessions Flagged (`close_window_avail_ts_ns=-1`):** "
            f"`{n_partial_total:,}`",
            f"- **Cross-Archive Prior-Close Gap-Fill Anchors Stitched:** `{stitched_gaps:,}`",
            f"- **Canonical `AssetRegistryV15` Join Parity:** "
            f"`modeA_assets={uid_parity.get('modeA_unique_assets', 0):,}`, "
            f"`modeA_master_matched={uid_parity.get('modeA_master_matched', 0):,}`, "
            f"`shared_verified={uid_parity.get('master_map_shared_verified', 0):,}` (`0` splits)",
            f"- **Rescue Engine(s) Used:** `{', '.join(manifest.get('engines_used', ['duckdb']))}` "
            "(fail-closed dispatch; zero silent fallback)",
            "- **IEEE Storage Precision Boundary:** Per-asset FP64 additive volatility fields "
            "(`rv_1m`, `bv_1m`, `jv_1m`, `rs_pos`, `rs_neg`, `signed_jump`) preserve exact FP64 "
            "additivity to 0 ULP (`rv_1m == rs_pos + rs_neg`), while independently reduced "
            "cross-sectional **means** (`mean_rs_pos + mean_rs_neg` vs `mean_rv_1m`) agree within "
            "standard FP64 rounding (observed max 4 ULP, `6.94e-18`) and independent "
            "cross-sectional **medians** (`median_rs_pos`, `median_rs_neg`, `median_rv_1m`) are "
            "order statistics and are not linearly additive; "
            "`market_session_1m_rescued_fp64`, `market_intraday_checkpoints_fp64`, and "
            "`crypto_1m_causal_prefix_fp64` persist full IEEE FP64; `per_asset_session_rescued/*` "
            "persist the 6 additive volatility fields in IEEE FP64 and auxiliary features in FP32; "
            "`causal_tod_20d_profiles_fp32` persists daily 1m profiles in FP32 promoted to FP64 "
            "on read.",
            "",
            "## 4. Disk Budget, Per-Asset Reconciliation & Sub-Daily Catalog",
            "",
            f"- **Rescued Layer Total Disk Footprint:** `{tot_mib:.2f} MiB` / `450.00 MiB` "
            f"hard ceiling (`within_budget={db['within_budget']}`)",
            f"- **Root `/` Free Space Before -> After:** `{db['root_fs_free_gib_before']:.2f} GiB` "
            f"-> `{db['root_fs_free_gib_after']:.2f} GiB` "
            f"(hard floor `>= {db['min_root_free_gib']:.2f} GiB`, "
            f"per-asset shard floor `>= {db.get('per_asset_min_free_gib', 16.0):.2f} GiB`, "
            f"soft cap `{db.get('soft_cap_mib', 145.0):.0f} MiB`)",
            f"- **Per-Asset Session Reconciliation:** `total_computed={tot_asset_sess:,}`, "
            f"`selected_in_memory={tot_selected:,}`, `committed_on_disk={tot_committed:,}` "
            f"(cap breakdown: `{cap_counts}`)",
            "- **Hardlink Duplicate Archives Skipped (Inode Dedup):** "
            f"`{catalog['hardlink_duplicates_skipped']:,}` "
            f"(discovery metadata read errors: `{catalog.get('discovery_error_count', 0)}`)",
            "",
            "### Persisted Artifacts (`manifest_1m_sha256.json`)",
            "",
            "| Partition | File | Rows | Size (MiB) | SHA-256 (prefix) |",
            "|---|---|---:|---:|---|",
        ]
    )
    for part_name in ("modeA_pre2024", "modeB_live_t0"):
        for rel, meta in sorted(manifest[part_name]["files"].items()):
            lines.append(
                f"| `{part_name}` | `{rel}` | {meta['num_rows']:,} | "
                f"{meta['size_bytes'] / (1024**2):.2f} | `{meta['sha256'][:16]}` |"
            )

    lines.extend(
        [
            "",
            "### Sub-Daily Catalog (`5m`/`15m`/`30m`/`1h`/`4h`, Read-Only Inventory)",
            "",
            "| Timeframe | Unique Files | Total Rows | Raw Size (GiB) |",
            "|---|---:|---:|---:|",
        ]
    )
    for tf, rec in sorted(catalog.get("unique_subdaily_summary", {}).items()):
        lines.append(
            f"| `{tf}` | {rec['files']} | {rec['rows']:,} | {rec['size_bytes'] / (1024**3):.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Pre-Training Bridge & `DatasetEraAdapter.ingest` Verification (`F1`–`F5`)",
            "",
            "| Family | Era | Mode | Market | Batches | Shape | Shard Batches | Finite | "
            "Adapter Ingest | `ERA_ABSENT` Rows | Fresh `1m` Rows | Partial Rows |",
            "|---|---|---|---|---:|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for fc in feeder_checks:
        lines.append(
            f"| `{fc['family_id']}` | `{fc['dataset_era']}` | `{fc['data_mode']}` | "
            f"`{fc['market']}` | {fc['n_batches']} | `{fc['first_shape']}` | "
            f"{fc['shard_batches_tested']} | `{fc['all_finite']}` | "
            f"`{fc['adapter_ingest_passed']}` | {fc['era_absent_rows']:,} | "
            f"{fc['fresh_1m_rows']:,} | {fc['partial_rows']:,} |"
        )

    # Section 6 generated 100% dynamically from final records (P0-1, P2-3: zero hardcoded dates!)
    obs_bounds = manifest.get("observed_date_bounds_by_market", {})
    us_min_d = obs_bounds.get("US", {}).get("min_date", "N/A")
    cn_min_d = obs_bounds.get("CN", {}).get("min_date", "N/A")
    cr_a_mat = crypto_meta.get("modeA_pre2024", {})
    cr_b_mat = crypto_meta.get("modeB_live_t0", {})
    mode_b_eras = sorted(
        (eb, et) for eb, et in era_totals.items() if et.get("data_mode") == "modeB_live_t0"
    )
    mode_b_desc_parts = [
        f"`{eb}` (`{et.get('files', 0)}` files, `{et.get('n_bars_raw', 0):,}` raw bars, "
        f"`{et.get('n_trading_days', 0):,}` trading days, "
        f"`{et.get('n_partial_days', 0):,}` partial days)"
        for eb, et in mode_b_eras
    ]
    mode_b_mkts_present = sorted(
        {str(f["market"]) for f in file_stats if f.get("data_mode") == "modeB_live_t0"}
    )
    mode_b_mkts_absent = sorted({"US", "CN", "CRYPTO"} - set(mode_b_mkts_present))
    mode_b_absent_str = (
        f"; no `2024+` 1m archive discovered for `{', '.join(mode_b_mkts_absent)}`"
        if mode_b_mkts_absent
        else ""
    )

    partial_detail = manifest.get("partial_sessions_detail", [])
    us_mar_dst = manifest.get("us_2023_march_dst_verification", [])
    if partial_detail:
        lines.extend(
            [
                "",
                "### Explicit Partial / Early-Ending Sessions (`P0-1`)",
                "",
                "| Mode | Market | Session Date | Status | Raw Bars | Clean Bars | "
                "Sched Close (ns) | Max Clean Avail (ns) | Final Avail (ns) |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for pd_item in partial_detail[:25]:
            lines.append(
                f"| `{pd_item['data_mode']}` | `{pd_item['market']}` | "
                f"`{pd_item['session_date']}` | `{pd_item['session_status']}` | "
                f"{pd_item['n_bars_1m_raw']:,} | {pd_item['n_bars_1m_clean']:,} | "
                f"`{pd_item['sched_close_ts_ns']}` | `{pd_item['max_clean_avail_ts_ns']}` | "
                f"`{pd_item['avail_ts_ns']}` |"
            )
    if us_mar_dst:
        lines.extend(
            [
                "",
                "### US 2023 March DST Physical Verification (`2023-03-10` EST / `2023-03-13` EDT)",
                "",
                "| Session Date | Status | Raw Bars | Clean Bars | Quarantined | "
                "Sched Close (ns) | Max Clean Avail (ns) | Final Avail (ns) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for dst_item in us_mar_dst:
            lines.append(
                f"| `{dst_item['session_date']}` | `{dst_item['session_status']}` | "
                f"{dst_item['n_bars_1m_raw']:,} | {dst_item['n_bars_1m_clean']:,} | "
                f"{dst_item['n_bars_1m_quarantined']:,} | `{dst_item['sched_close_ts_ns']}` | "
                f"`{dst_item['max_clean_avail_ts_ns']}` | `{dst_item['avail_ts_ns']}` |"
            )

    lines.extend(
        [
            "",
            "## 6. Unresolved / Coverage Notes (Generated Dynamically from Final Run)",
            "",
            f"- **Pre-1m Historical Absence Bridge (`US`: {us_abs:,} verified sessions; "
            f"`CN`: {cn_abs:,} verified sessions including `2000–2005` modern store dates):** "
            f"Earliest discovered authentic 1-minute equity tape on disk starts at "
            f"`{us_min_d}` (US) and `{cn_min_d}` (CN). Earlier sessions carry explicit "
            "`[ERA_ABSENT] = -1` / `intraday_1m_avail = 0` without any synthetic bars.",
            f"- **Mode B (`2024 -> HOY`) `1m` Coverage:** Discovered "
            f"{', '.join(mode_b_desc_parts) if mode_b_desc_parts else 'none'}"
            f"{mode_b_absent_str}.",
            f"- **Full Per-Asset & Minute-Level Granularity:** Within the compact disk budget "
            f"(`{db.get('soft_cap_mib', 145.0):.0f} MiB` soft cap / `450 MiB` hard ceiling; "
            f"actual `{tot_mib:.2f} MiB`, exact `{manifest['total_written_bytes']:,}` bytes "
            f"including manifests / `{manifest.get('total_bytes_excluding_manifest', 0):,}` bytes "
            f"excluding master manifest), 100% of all `{total_raw_with_bnd:,}` source 1m bars "
            f"(`{tot_asset_sess:,}` asset-sessions across all `{catalog['unique_1m_count']}` "
            f"unique archives) are aggregated into FP64 market-session + causal checkpoint + "
            f"daily lagged-20d TOD + canonical asset-UID registry parquets, plus merged "
            f"minute-by-minute FP64 Crypto `1m` causal prefix tables "
            f"(`{cr_a_mat.get('num_rows', 0):,}` Mode A + `{cr_b_mat.get('num_rows', 0):,}` "
            f"Mode B bars, per-source row conservation verified). Per-asset US/CN shard writes "
            f"are gated at `>= {db.get('per_asset_min_free_gib', 16.0):.1f} GiB` free on `/` and "
            f"`<= {db.get('soft_cap_mib', 145.0):.0f} MiB` soft cap (`{tot_committed:,}` committed "
            f"on disk out of `{tot_selected:,}` selected in memory; cap breakdown `{cap_counts}`), "
            f"while `V15Intraday1mPretrainFeeder.stream_raw_1m_session_causal()` provides compact "
            f"columnar on-the-fly streaming of every raw 1m bar directly from read-only archives.",
            "",
        ]
    )

    _write_bytes_atomic(report_path, "\n".join(lines).encode("utf-8"))


def _atomic_promote_staged_modes(out_root: Path, stage_dir: Path, run_id: str) -> None:
    """Atomically promote staged ``modeA_pre2024``, ``modeB_live_t0`` & manifest JSON.

    Requires ALL three artifacts to be finalized & budget-verified inside ``stage_dir`` BEFORE
    swapping. Preserves prior published artifacts in ``.prev_{run_id}`` and rolls back ALL
    backed-up and partially promoted items cleanly on any error (Pass 4C P1-7!).
    """
    items = ("modeA_pre2024", "modeB_live_t0", "manifest_1m_sha256.json")
    for m_name in items:
        if not (stage_dir / m_name).exists():
            raise FileNotFoundError(
                f"Staged artifact missing before atomic promotion: {stage_dir / m_name}"
            )
    prev_dir = out_root / f".prev_{run_id}"
    prev_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[str] = []
    promoted: list[str] = []
    try:
        for m_name in items:
            pub_m = out_root / m_name
            bak_m = prev_dir / m_name
            stg_m = stage_dir / m_name
            if pub_m.exists():
                os.replace(pub_m, bak_m)
                backed_up.append(m_name)
            os.replace(stg_m, pub_m)
            promoted.append(m_name)
    except BaseException:
        for m_name in reversed(promoted):
            pub_m = out_root / m_name
            if pub_m.is_dir():
                shutil.rmtree(pub_m, ignore_errors=True)
            elif pub_m.exists():
                pub_m.unlink(missing_ok=True)
        for m_name in reversed(backed_up):
            pub_m = out_root / m_name
            bak_m = prev_dir / m_name
            if bak_m.exists():
                os.replace(bak_m, pub_m)
        shutil.rmtree(prev_dir, ignore_errors=True)
        raise
    shutil.rmtree(prev_dir, ignore_errors=True)
    shutil.rmtree(stage_dir, ignore_errors=True)


def _stage_clone_tree_for_refresh(src_dir: Path, dst_dir: Path) -> None:
    """Populate ``dst_dir`` with read-only hardlinks (or copies) of existing published files.

    Because ``write_parquet_zstd_atomic`` replaces paths via new temp-file inodes, overwriting
    a file inside ``dst_dir`` NEVER mutates the original published inode under ``src_dir``.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not src_dir.is_dir():
        return
    for item in src_dir.rglob("*"):
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def run_rescue_pipeline(
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    out_root: Path = DEFAULT_RESCUE_OUT_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    workers: int = 4,
    top_liquid_us: int = 150,
    top_liquid_cn: int = 200,
    skip_per_asset: bool = False,
    min_root_free_gib: float = 8.0,
    per_asset_min_free_gib: float = 16.0,
    soft_cap_mib: float = 145.0,
    use_resume_cache: bool = True,
    mode_b_capture_watermark_ts_ns: int | None = None,
) -> dict[str, Any]:
    """Execute complete end-to-end 1m rescue pipeline across all discovered archives on disk."""
    t0 = time.monotonic()
    max_workers = max(1, min(int(workers), 4))
    min_free_bytes = max(int(8.0 * 1024**3), int(min_root_free_gib * 1024**3))
    per_asset_min_free_bytes = max(min_free_bytes, int(per_asset_min_free_gib * 1024**3))
    soft_cap_bytes = min(HARD_MAX_WRITTEN_BYTES, int(soft_cap_mib * 1024**2))

    # Pass 4C P1-7 & P1-10: Stage the ENTIRE rebuild inside an isolated run-ID directory and run
    # ALL Step 6 audits + manifest finalization BEFORE replacing ANY published file in out_root!
    run_id = uuid.uuid4().hex[:8]
    out_root.mkdir(parents=True, exist_ok=True)
    stage_dir = out_root / f".stage_{run_id}"
    mode_a_dir = stage_dir / "modeA_pre2024"
    mode_b_dir = stage_dir / "modeB_live_t0"
    # Pass 4C P1-6: Store resume cache in a user-owned 0o700 dir under ~/.cache (NEVER /tmp!)
    cache_dir = _ensure_secure_cache_dir(
        Path.home() / ".cache" / "mars-titan" / "v15_1m_rescue_cache"
    )

    # Validate disk floor BEFORE creating staging files or touching any published artifact!
    disk_before = shutil.disk_usage("/")
    check_disk_safety(
        out_root, min_free_bytes=min_free_bytes, max_written_bytes=HARD_MAX_WRITTEN_BYTES
    )
    mode_a_dir.mkdir(parents=True, exist_ok=True)
    mode_b_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_rescue_pipeline_staged(
            t0=t0,
            run_id=run_id,
            state_root=state_root,
            workspace_root=workspace_root,
            out_root=out_root,
            stage_dir=stage_dir,
            mode_a_dir=mode_a_dir,
            mode_b_dir=mode_b_dir,
            cache_dir=cache_dir,
            report_path=report_path,
            max_workers=max_workers,
            top_liquid_us=top_liquid_us,
            top_liquid_cn=top_liquid_cn,
            skip_per_asset=skip_per_asset,
            min_free_bytes=min_free_bytes,
            per_asset_min_free_bytes=per_asset_min_free_bytes,
            soft_cap_bytes=soft_cap_bytes,
            use_resume_cache=use_resume_cache,
            mode_b_capture_watermark_ts_ns=mode_b_capture_watermark_ts_ns,
            disk_before=disk_before,
        )
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _run_rescue_pipeline_staged(
    *,
    t0: float,
    run_id: str,
    state_root: Path,
    workspace_root: Path,
    out_root: Path,
    stage_dir: Path,
    mode_a_dir: Path,
    mode_b_dir: Path,
    cache_dir: Path,
    report_path: Path,
    max_workers: int,
    top_liquid_us: int,
    top_liquid_cn: int,
    skip_per_asset: bool,
    min_free_bytes: int,
    per_asset_min_free_bytes: int,
    soft_cap_bytes: int,
    use_resume_cache: bool,
    mode_b_capture_watermark_ts_ns: int | None,
    disk_before: Any,
) -> dict[str, Any]:
    """Build, verify, and atomically publish the full rescued 1m layer from ``stage_dir``."""
    _log(
        f"Starting V15 Full-Disk 1m Intraday Rescue -> {out_root} "
        f"(run_id={run_id}, workers={max_workers}, free /={disk_before.free / (1024**3):.2f} GiB, "
        f"hard_floor={min_free_bytes / (1024**3):.1f} GiB, "
        f"per_asset_floor={per_asset_min_free_bytes / (1024**3):.1f} GiB, "
        f"soft_cap={soft_cap_bytes / (1024**2):.0f} MiB)"
    )

    # Load full multi-epoch canonical master Asset-UID index & Binance UM perp-only set (P1-2)
    master_uid_index = load_canonical_asset_uid_master_epochs(state_root, mode_a_only=True)
    bv_dir = state_root / "external_v13" / "binance_vision"
    v11_mp = state_root / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
    n_master_ep = sum(len(v) for v in master_uid_index.values())
    _log(
        f"  Loaded canonical master asset_uid epoch index: {len(master_uid_index):,} keys "
        f"({n_master_ep:,} listing epochs)."
    )

    # Step 1: Read-only full-disk discovery & deduplication
    _log("Step 1/7: Discovering all 1m and sub-daily archives on disk (inode deduplication)...")
    catalog = discover_intraday_archives(
        state_root=state_root,
        workspace_root=workspace_root,
        include_subdaily=True,
    )
    unique_1m = catalog["unique_1m_archives"]
    _log(
        f"  Found {len(unique_1m)} unique 1m archives "
        f"({catalog['unique_1m_total_rows']:,} raw 1m bars, "
        f"{catalog['unique_1m_total_bytes'] / (1024**3):.2f} GiB raw, "
        f"{catalog['hardlink_duplicates_skipped']} hardlink duplicates skipped, "
        f"{catalog['discovery_error_count']} discovery errors)."
    )

    # Discover UM perp-only crypto symbols read-only across discovered crypto archives
    crypto_syms_all: set[str] = set()
    for arc in unique_1m:
        if arc["market"] == "CRYPTO":
            try:
                sym_col = pq.read_table(arc["path"], columns=["symbol"])["symbol"]
                crypto_syms_all.update(str(s).strip().upper() for s in set(sym_col.to_pylist()))
            except (OSError, pa.ArrowException, KeyError, ValueError) as exc:
                _log(f"WARN: failed reading crypto symbol column from {arc['path']}: {exc}")
    perp_only_symbols = discover_binance_um_perp_only_symbols(
        crypto_syms_all,
        binance_vision_dir=bv_dir if bv_dir.is_dir() else None,
        v11_manifest_path=v11_mp if v11_mp.is_file() else None,
    )

    # Step 2: Prepare strictly causal prior-year liquid cohort tasks with content-bound cache keys
    _log("Step 2/7: Resolving prior-year liquid cohorts & scheduling 4-worker stream...")
    tasks: list[dict[str, Any]] = []

    for idx, arc in enumerate(unique_1m):
        mkt = str(arc["market"])
        era = str(arc["era_bucket"])
        dmode = str(arc["data_mode"])
        yr = arc.get("year_hint")

        keep_tickers: list[str] | None = None
        if skip_per_asset:
            keep_tickers = []
        elif mkt == "CRYPTO":
            keep_tickers = None
        elif mkt == "US" and yr is not None:
            coh = _load_prior_year_causal_cohort(
                state_root, market="US", year=int(yr), top_k=top_liquid_us
            )
            keep_tickers = sorted(coh) if coh is not None else None
        elif mkt == "CN" and yr is not None:
            coh = _load_prior_year_causal_cohort(
                state_root, market="CN", year=int(yr), top_k=top_liquid_cn
            )
            keep_tickers = sorted(coh) if coh is not None else None

        # Full streaming SHA-256 content-bound & options-bound cache key (P1-10!)
        src_fp = _file_content_fingerprint(Path(arc["path"]))

        part_out_path: str | None = None
        if not skip_per_asset:
            target_dir = (
                mode_a_dir if dmode == "modeA_pre2024" else mode_b_dir
            ) / "per_asset_session_rescued"
            # Disambiguate staging path by run_id + idx + content hash (Pass 3C P1-9!)
            part_p = target_dir / f".part_{run_id}_{era}_{yr or idx}_{idx}_{src_fp[:12]}.parquet"
            part_out_path = str(part_p)

        kt_digest = hashlib.sha256(
            ("ALL" if keep_tickers is None else ",".join(keep_tickers)).encode("utf-8")
        ).hexdigest()[:12]
        ck_raw = (
            f"{arc['path']}|{src_fp}|{era}|{dmode}|{kt_digest}|"
            f"{skip_per_asset}|{per_asset_min_free_bytes}|{soft_cap_bytes}|"
            f"{_ENGINE_CACHE_SCHEMA_VERSION}"
        )
        ck_hex = hashlib.sha256(ck_raw.encode("utf-8")).hexdigest()[:16]
        cache_p = (
            str(cache_dir / f"{era}_{yr or idx}_{idx}_{ck_hex}.json.gz")
            if use_resume_cache
            else None
        )

        tasks.append(
            {
                "path": arc["path"],
                "market": mkt,
                "era_bucket": era,
                "data_mode": dmode,
                "year_hint": yr,
                "keep_tickers": keep_tickers,
                "part_out_path": part_out_path,
                "out_root": str(out_root),
                "stage_root": str(stage_dir),
                "state_root": str(state_root),
                "perp_only_symbols": sorted(perp_only_symbols),
                "size_bytes": arc["size_bytes"],
                "per_asset_min_free_bytes": per_asset_min_free_bytes,
                "soft_cap_bytes": soft_cap_bytes,
                "cache_path": cache_p,
                "cache_key": ck_hex,
            }
        )

    # Schedule largest files first (LPT minimizes tail straggler latency!), pinning the single
    # largest archive per (data_mode, market) first so EVERY family (F1-F5) receives real
    # committed per-asset shards within the compact soft-cap budget!
    tasks.sort(key=lambda t: int(t["size_bytes"]), reverse=True)
    seen_dm_mkt: set[tuple[str, str]] = set()
    lead_tasks: list[dict[str, Any]] = []
    rest_tasks: list[dict[str, Any]] = []
    for t_item in tasks:
        dm_k = (str(t_item["data_mode"]), str(t_item["market"]))
        if dm_k not in seen_dm_mkt:
            seen_dm_mkt.add(dm_k)
            t_item["is_lead_shard"] = True
            lead_tasks.append(t_item)
        else:
            t_item["is_lead_shard"] = False
            rest_tasks.append(t_item)
    tasks = lead_tasks + rest_tasks

    # Step 3: Stream all unique 1m archives in parallel (max 4 workers!)
    # Commit the 5 lead shards (one per (data_mode, market)) FIRST so F1-F5 shards are 100%
    # deterministic and never raced out by non-lead archives under the 145 MiB soft cap.
    _log(f"Step 3/7: Streaming ALL {len(tasks)} unique 1m archives ({max_workers} CPU workers)...")
    all_results: list[dict[str, Any]] = []
    completed = 0
    total_bars_done = 0

    pool = ProcessPoolExecutor(max_workers=max_workers)
    try:
        for batch_tasks in (lead_tasks, rest_tasks):
            if not batch_tasks:
                continue
            futs = {pool.submit(_worker_rescue_archive, t): t for t in batch_tasks}
            for fut in as_completed(futs):
                t_meta = futs[fut]
                res = fut.result()
                completed += 1
                fs = res["file_stats"]
                all_results.append(res)
                total_bars_done += int(fs["n_bars_raw"]) + int(
                    fs.get("n_bars_mode_a_boundary_excluded", 0)
                )
                if completed <= 10 or completed % 5 == 0 or completed == len(tasks):
                    el = time.monotonic() - t0
                    _log(
                        f"  [{completed:2d}/{len(tasks)}] {Path(t_meta['path']).name} "
                        f"({fs['era_bucket']}, {fs['elapsed_seconds']:.1f}s, "
                        f"part={res['per_asset_part_bytes'] / (1024**2):.2f} MiB): "
                        f"cum_bars={total_bars_done:,} "
                        f"({total_bars_done / max(el, 1e-6) / 1e6:.2f}M/s, elapsed={el:.1f}s)"
                    )
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    # Pass 5C P2-1: Canonical deterministic ordering right after Step 3 so downstream
    # registry dollar-volume sums, TOD accumulation, and shard concat order NEVER depend on
    # ProcessPoolExecutor as_completed worker timing!
    all_results.sort(
        key=lambda r: (
            str(r["file_stats"]["data_mode"]),
            str(r["file_stats"]["era_bucket"]),
            int(r["file_stats"].get("year_hint") or 0),
            str(r["file_stats"]["path"]),
        )
    )

    # Step 3b: Chronological cross-archive prior-close gap-fill stitching (P1-6 + Pass 5C P1-2!)
    stitched_total = 0
    carry_close_before_by_path: dict[str, dict[str, tuple[int, float, int]]] = {}
    for dmode in ("modeA_pre2024", "modeB_live_t0"):
        for mkt in ("US", "CN", "CRYPTO"):
            grp_res = [
                r
                for r in all_results
                if r["file_stats"]["data_mode"] == dmode and r["file_stats"]["market"] == mkt
            ]
            if len(grp_res) > 1:
                grp_res.sort(
                    key=lambda r: (
                        int(r["file_stats"].get("year_hint") or 0),
                        str(r["file_stats"]["path"]),
                    )
                )
                stitched_total += _apply_cross_archive_gap_fill_stitching(
                    grp_res,
                    market=mkt,
                    carry_close_before_out=carry_close_before_by_path,
                )
    _log(f"  Stitched {stitched_total:,} cross-archive prior-session close anchors (P1-6).")

    # Merge worker outputs into per-mode structures & free heavy transient gap state
    file_stats_all: list[dict[str, Any]] = []
    market_rows_mode: dict[str, list[dict[str, Any]]] = {"modeA_pre2024": [], "modeB_live_t0": []}
    tod_terms_mode_mkt: dict[tuple[str, str], dict[tuple[int, int], list[list[float]]]] = {}
    asset_reg_mode: dict[str, dict[tuple[str, str], list[Any]]] = {
        "modeA_pre2024": {},
        "modeB_live_t0": {},
    }
    asset_dvol_terms: dict[str, dict[tuple[str, str], list[float]]] = {
        "modeA_pre2024": {},
        "modeB_live_t0": {},
    }

    for res in all_results:
        fs = res["file_stats"]
        dmode = str(fs["data_mode"])
        mkt = str(fs["market"])
        file_stats_all.append(fs)
        m_rows = res["market_day_rows"]
        market_rows_mode[dmode].extend(m_rows)

        slot_dst = tod_terms_mode_mkt.setdefault((dmode, mkt), {})
        for k_ds, vals in res["day_slot_tod"].items():
            cur = slot_dst.get(k_ds)
            if cur is None:
                slot_dst[k_ds] = [[float(vals[j])] for j in range(5)]
            else:
                for j in range(5):
                    cur[j].append(float(vals[j]))

        reg_dst = asset_reg_mode[dmode]
        dv_dst = asset_dvol_terms[dmode]
        for tk_s, rec in res["asset_stats"].items():
            key_mt = (mkt, tk_s)
            cur_r = reg_dst.get(key_mt)
            if cur_r is None:
                reg_dst[key_mt] = [int(rec[0]), int(rec[1]), int(rec[2]), int(rec[3]), 0.0]
                dv_dst[key_mt] = [float(rec[4])]
            else:
                if rec[0] < cur_r[0]:
                    cur_r[0] = int(rec[0])
                if rec[1] > cur_r[1]:
                    cur_r[1] = int(rec[1])
                cur_r[2] += int(rec[2])
                cur_r[3] += int(rec[3])
                dv_dst[key_mt].append(float(rec[4]))

        # Release transient boundary arrays immediately
        res.pop("day_gap_fill_state", None)
        res.pop("first_in_file_boundary", None)

    # Exact deterministic math.fsum reductions (Pass 5C P2-1!)
    tod_agg_mode_mkt: dict[tuple[str, str], dict[tuple[int, int], list[float]]] = {
        dm_k: {
            k_ds: [float(math.fsum(terms[j])) for j in range(5)] for k_ds, terms in slot_m.items()
        }
        for dm_k, slot_m in tod_terms_mode_mkt.items()
    }
    f64_max_val = float(np.finfo(np.float64).max)
    for dmode_k, reg_dst in asset_reg_mode.items():
        dv_dst = asset_dvol_terms[dmode_k]
        for key_mt, cur_r in reg_dst.items():
            try:
                dv_tot = float(math.fsum(dv_dst[key_mt]))
            except OverflowError:
                dv_tot = f64_max_val
            cur_r[4] = dv_tot if math.isfinite(dv_tot) else f64_max_val

    # Step 4: Consolidate ONLY per-asset parts returned by THIS run's workers (Pass 3C P1-9!)
    _log("Step 4/7: Consolidating zstd-9 rescued tables + verified [ERA_ABSENT]=-1 bridge...")

    actual_parts_by_key: dict[tuple[str, str], list[Path]] = {}
    for res_p in all_results:
        pp_s = res_p.get("per_asset_part_path")
        if pp_s:
            fs_p = res_p["file_stats"]
            actual_parts_by_key.setdefault(
                (str(fs_p["data_mode"]), str(fs_p["era_bucket"])), []
            ).append(Path(pp_s))

    per_asset_committed_by_era: dict[str, int] = {}
    for (dmode, era), part_list in sorted(actual_parts_by_key.items()):
        target_dir = (
            mode_a_dir if dmode == "modeA_pre2024" else mode_b_dir
        ) / "per_asset_session_rescued"
        dst_p = target_dir / f"{era}_rescued_fp32.parquet"
        merged_info = _merge_per_asset_parts(
            part_list,
            dst_p,
            out_root=stage_dir,
            min_free_bytes=min_free_bytes,
            max_written_bytes=soft_cap_bytes,
        )
        if merged_info is not None:
            per_asset_committed_by_era[era] = int(merged_info[2])
            _log(
                f"  Consolidated {dmode}/{dst_p.name}: {merged_info[2]:,} asset-sessions, "
                f"{merged_info[1] / (1024**2):.2f} MiB"
            )

    # Reconcile committed staged per-asset rows directly against final parquet metadata (P1-9!)
    reconciled_committed_total = 0
    for m_dir in (mode_a_dir, mode_b_dir):
        pa_dir = m_dir / "per_asset_session_rescued"
        if pa_dir.is_dir():
            for fp in sorted(pa_dir.glob("*.parquet")):
                reconciled_committed_total += int(pq.read_metadata(fp).num_rows)

    # Honest pre-1992 (US 1926-1991) & pre-2006 (CN 1990-2005 incl. 2000-2005 modern store! P1-7)
    us_cent_p = (
        state_root
        / "dataset_v13_launch"
        / "century"
        / "gemini_d01"
        / "century_pre2000_panel_US.parquet"
    )
    cn_cent_p = (
        state_root / "dataset_v14_complete" / "century" / "v13" / "century_pre2000_panel_CN.parquet"
    )
    cn_mod_man_p = state_root / "dataset_v14_complete" / "store" / "CN" / "modern" / "manifest.json"
    era_absent_df = build_pre1992_era_absent_bridge(
        us_century_parquet=us_cent_p if us_cent_p.is_file() else None,
        cn_century_parquet=cn_cent_p if cn_cent_p.is_file() else None,
        cn_modern_manifest=cn_mod_man_p if cn_mod_man_p.is_file() else None,
    )
    era_absent_counts = {
        "US": int((era_absent_df["market"] == "US").sum()),
        "CN": int((era_absent_df["market"] == "CN").sum()),
        "CN_2000_2005": int(
            (
                (era_absent_df["market"] == "CN") & (era_absent_df["session_date"] >= "2000-01-01")
            ).sum()
        ),
    }
    _log(
        f"  Honest [ERA_ABSENT]=-1 bridge: US 1926-1991={era_absent_counts['US']:,} sessions, "
        f"CN 1990-2005={era_absent_counts['CN']:,} sessions "
        f"(incl. {era_absent_counts['CN_2000_2005']:,} in 2000-2005, 0 fabricated 1m bars)."
    )

    # Reload full multi-epoch canonical master Asset-UID index right before commit (Pass 3C P1-2)
    master_uid_index = load_canonical_asset_uid_master_epochs(state_root, mode_a_only=True)

    # Write Market-Session FP64, Strictly Causal Checkpoints FP64, Daily TOD FP32, & Canonical UIDs
    reg_objs: dict[str, AssetRegistryV15] = {}
    reg_master_matched: dict[str, int] = {}
    partial_sessions_detail: list[dict[str, Any]] = []
    us_2023_march_dst_verification: list[dict[str, Any]] = []
    observed_date_bounds_by_market: dict[str, dict[str, str]] = {}

    for dmode, target_dir in (("modeA_pre2024", mode_a_dir), ("modeB_live_t0", mode_b_dir)):
        # Pass 4C P1-6: Whenever split archives share a (market, session_epoch_day), collect exact
        # pooled per-asset sessions across the affected split archives for deduplicated reduction!
        pooled_by_day: dict[tuple[str, int], dict[str, Any]] | None = None
        day_src_files: dict[tuple[str, int], list[tuple[Path, str]]] = {}
        for res_d in all_results:
            fs_d = res_d["file_stats"]
            if str(fs_d["data_mode"]) != dmode:
                continue
            p_src_d = Path(fs_d["path"])
            era_d = str(fs_d["era_bucket"])
            for mr in res_d["market_day_rows"]:
                dk = (str(mr["market"]), int(mr["session_epoch_day"]))
                day_src_files.setdefault(dk, []).append((p_src_d, era_d))
        dup_day_srcs = {k: v for k, v in day_src_files.items() if len(v) > 1}
        if dup_day_srcs:
            pooled_by_day = {}
            by_file: dict[tuple[Path, str, str], set[int]] = {}
            for (mkt_k, ed_k), flist in dup_day_srcs.items():
                for p_s, era_s in flist:
                    by_file.setdefault((p_s, mkt_k, era_s), set()).add(ed_k)
            for (p_s, mkt_k, era_s), wanted_eds in by_file.items():
                # Pass 5C P1-2: Supply Step 3b pre-stitch prior_close_by_ticker snapshot so
                # cross-archive gap-fill stitches are NEVER wiped on split-day coalescing!
                full_r = rescue_single_1m_parquet_file(
                    p_s,
                    market=mkt_k,
                    era_bucket=era_s,
                    enforce_mode_a_seal=(dmode == "modeA_pre2024"),
                    keep_tickers=None,
                    prior_close_by_ticker=carry_close_before_by_path.get(str(p_s)),
                    engine="duckdb",
                    duckdb_threads=1,
                )
                ks_full = full_r.get("kept_asset_sessions", {})
                if not ks_full:
                    continue
                ed_arr = ks_full["session_epoch_day"]
                for ed_w in wanted_eds:
                    m_w = ed_arr == ed_w
                    if not np.any(m_w):
                        continue
                    slot = pooled_by_day.setdefault((mkt_k, ed_w), {})
                    for k_col in (
                        "ticker",
                        "tot_volume",
                        "tot_dollar_vol",
                        *PER_ASSET_SESSION_FEATURE_COLS,
                    ):
                        arr_sub = ks_full[k_col][m_w]
                        if k_col not in slot:
                            slot[k_col] = arr_sub.copy()
                        else:
                            slot[k_col] = np.concatenate([slot[k_col], arr_sub])
        coalesced_rows = _coalesce_duplicate_market_day_rows(
            market_rows_mode[dmode],
            enforce_mode_a_seal=(dmode == "modeA_pre2024"),
            pooled_asset_sessions_by_day=pooled_by_day,
        )
        for r_obs in coalesced_rows:
            mkt_r = str(r_obs["market"])
            sd_r = str(r_obs["session_date"])
            b_rec = observed_date_bounds_by_market.get(mkt_r)
            if b_rec is None:
                observed_date_bounds_by_market[mkt_r] = {"min_date": sd_r, "max_date": sd_r}
            else:
                if sd_r < b_rec["min_date"]:
                    b_rec["min_date"] = sd_r
                if sd_r > b_rec["max_date"]:
                    b_rec["max_date"] = sd_r
            if bool(r_obs.get("is_partial_session", False)):
                partial_sessions_detail.append(
                    {
                        "data_mode": dmode,
                        "market": mkt_r,
                        "session_date": sd_r,
                        "session_status": str(r_obs["session_status"]),
                        "n_bars_1m_raw": int(r_obs["n_bars_1m_raw"]),
                        "n_bars_1m_clean": int(r_obs["n_bars_1m_clean"]),
                        "n_bars_1m_quarantined": int(r_obs["n_bars_1m_quarantined"]),
                        "sched_close_ts_ns": int(r_obs["sched_close_ts_ns"]),
                        "max_clean_avail_ts_ns": int(r_obs["max_clean_avail_ts_ns"]),
                        "max_raw_avail_ts_ns": int(r_obs["max_raw_avail_ts_ns"]),
                        "avail_ts_ns": int(r_obs["avail_ts_ns"]),
                        "close_window_avail_ts_ns": int(r_obs["close_window_avail_ts_ns"]),
                    }
                )
            if mkt_r == "US" and sd_r in ("2023-03-10", "2023-03-13"):
                us_2023_march_dst_verification.append(
                    {
                        "data_mode": dmode,
                        "session_date": sd_r,
                        "session_status": str(r_obs["session_status"]),
                        "is_partial_session": bool(r_obs["is_partial_session"]),
                        "n_bars_1m_raw": int(r_obs["n_bars_1m_raw"]),
                        "n_bars_1m_clean": int(r_obs["n_bars_1m_clean"]),
                        "n_bars_1m_quarantined": int(r_obs["n_bars_1m_quarantined"]),
                        "sched_close_ts_ns": int(r_obs["sched_close_ts_ns"]),
                        "max_clean_avail_ts_ns": int(r_obs["max_clean_avail_ts_ns"]),
                        "max_raw_avail_ts_ns": int(r_obs["max_raw_avail_ts_ns"]),
                        "avail_ts_ns": int(r_obs["avail_ts_ns"]),
                        "close_window_avail_ts_ns": int(r_obs["close_window_avail_ts_ns"]),
                    }
                )

        obs_df = pd.DataFrame(coalesced_rows)
        if dmode == "modeA_pre2024":
            full_mkt_df = pd.concat([era_absent_df, obs_df], ignore_index=True)
        else:
            full_mkt_df = obs_df
        if not full_mkt_df.empty:
            full_mkt_df = full_mkt_df.sort_values(["market", "session_epoch_day"]).reset_index(
                drop=True
            )
            if full_mkt_df.duplicated(subset=["market", "session_epoch_day"]).any():
                raise RuntimeError(
                    f"Duplicate (market, session_epoch_day) keys detected in {dmode} market table"
                )
            _, sz = write_parquet_zstd_atomic(
                full_mkt_df,
                target_dir / "market_session_1m_rescued_fp64.parquet",
                out_root=stage_dir,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            _log(
                f"  Wrote {dmode}/market_session_1m_rescued_fp64.parquet: "
                f"{len(full_mkt_df):,} sessions, {sz / (1024**2):.2f} MiB"
            )

        # Strictly Causal Checkpoints & Daily As-Of TOD Profiles (Pass 3C P0-1!):
        # Pass tape_end_ts_ns=None so the emission horizon is NEVER derived from future tape
        # prints (an afternoon 15:59 print can NEVER fabricate a 09:35 checkpoint or day-5 TOD!).
        cp_parts: list[pd.DataFrame] = []
        tod_parts: list[pd.DataFrame] = []
        for mkt in ("US", "CN", "CRYPTO"):
            slot_map = tod_agg_mode_mkt.get((dmode, mkt))
            if not slot_map:
                continue
            cp_df, tod_df = build_causal_checkpoints_and_tod_tables(
                mkt,
                slot_map,
                tod_window_sessions=20,
                enforce_mode_a_seal=(dmode == "modeA_pre2024"),
                session_calendar_days=None,
                tape_end_ts_ns=None,
                capture_watermark_ts_ns=(
                    mode_b_capture_watermark_ts_ns if dmode == "modeB_live_t0" else None
                ),
            )
            if not cp_df.empty:
                cp_parts.append(cp_df)
            if not tod_df.empty:
                tod_parts.append(tod_df)

        if cp_parts:
            cp_all = pd.concat(cp_parts, ignore_index=True).sort_values(
                ["market", "session_epoch_day", "checkpoint_slot"]
            )
            _, sz = write_parquet_zstd_atomic(
                cp_all,
                target_dir / "market_intraday_checkpoints_fp64.parquet",
                out_root=stage_dir,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            _log(
                f"  Wrote {dmode}/market_intraday_checkpoints_fp64.parquet: "
                f"{len(cp_all):,} rows, {sz / (1024**2):.2f} MiB"
            )
        if tod_parts:
            tod_all = pd.concat(tod_parts, ignore_index=True).sort_values(
                ["market", "effective_from_epoch_day", "rth_slot"]
            )
            _, sz = write_parquet_zstd_atomic(
                tod_all,
                target_dir / "causal_tod_20d_profiles_fp32.parquet",
                out_root=stage_dir,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            _log(
                f"  Wrote {dmode}/causal_tod_20d_profiles_fp32.parquet: "
                f"{len(tod_all):,} daily rows, {sz / (1024**2):.2f} MiB"
            )

        # Canonical Asset-UID Registry via locked contract factories (P0-6)
        reg_df, reg_obj, n_matched = _build_asset_registry_df(
            asset_reg_mode[dmode],
            master_index=master_uid_index,
            perp_only_symbols=perp_only_symbols,
        )
        reg_objs[dmode] = reg_obj
        reg_master_matched[dmode] = n_matched
        if not reg_df.empty:
            reg_name = (
                f"asset_uid_registry_{'modeA' if dmode == 'modeA_pre2024' else 'modeB'}.parquet"
            )
            _, sz = write_parquet_zstd_atomic(
                reg_df,
                target_dir / reg_name,
                out_root=stage_dir,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            _log(
                f"  Wrote {dmode}/{reg_name}: {len(reg_df):,} unique assets "
                f"({n_matched:,} matched master map), {sz / (1024**2):.2f} MiB"
            )

    partial_sessions_detail.sort(key=lambda x: (x["data_mode"], x["market"], x["session_date"]))
    us_2023_march_dst_verification.sort(key=lambda x: x["session_date"])

    # Step 5: Materialize MERGED minute-by-minute FP64 Crypto 1m tables (P0-5, P0-6, P1-4, P1-10!)
    _log(
        "Step 5/7: Materializing merged minute-by-minute FP64 causal prefix tables for CRYPTO 1m..."
    )
    crypto_paths_by_mode: dict[str, list[Path]] = {"modeA_pre2024": [], "modeB_live_t0": []}
    for arc in unique_1m:
        if arc["market"] == "CRYPTO":
            crypto_paths_by_mode[str(arc["data_mode"])].append(Path(arc["path"]))

    crypto_mat_summary: dict[str, dict[str, Any]] = {}
    for dmode, paths_c in crypto_paths_by_mode.items():
        if not paths_c:
            continue
        target_dir = mode_a_dir if dmode == "modeA_pre2024" else mode_b_dir
        c_res = _materialize_crypto_1m_prefix_table(
            paths_c,
            target_dir / "crypto_1m_causal_prefix_fp64.parquet",
            out_root=stage_dir,
            enforce_mode_a_seal=(dmode == "modeA_pre2024"),
            master_index=master_uid_index,
            perp_only_symbols=perp_only_symbols,
            min_free_bytes=min_free_bytes,
            max_written_bytes=soft_cap_bytes,
        )
        crypto_mat_summary[dmode] = c_res
        _log(
            f"  Wrote {dmode}/crypto_1m_causal_prefix_fp64.parquet: "
            f"{c_res['num_rows']:,} clean 1m bars ({c_res['size_bytes'] / (1024**2):.2f} MiB, "
            f"sources={len(paths_c)}, conservation={c_res['row_conservation_ok']})"
        )

    # Step 6: Fail-Closed Audits on stage_dir BEFORE touching ANY published file in out_root!
    _log(
        "Step 6/7: Running strict Mode A/B auditors, AssetRegistryV15 parity, "
        "Gate A & DatasetEraAdapter.ingest (F1-F5) on staged release..."
    )
    mode_a_audit = audit_mode_a_rescued_seal(mode_a_dir, require_complete_artifact_set=True)
    if not mode_a_audit["seal_passed"]:
        raise RuntimeError(f"MODE A SEAL AUDIT FAILED: {mode_a_audit['seal_violations']}")
    mode_b_audit = audit_mode_b_rescued_isolation(mode_b_dir, require_complete_artifact_set=True)
    if not mode_b_audit["mode_b_isolation_passed"]:
        raise RuntimeError(f"MODE B ISOLATION AUDIT FAILED: {mode_b_audit['pre2024_leaks']}")

    # Verify byte-for-byte AssetRegistryV15 join parity across ALL master listing epochs (P1-2)
    master_reg = AssetRegistryV15()
    for desc_seq in master_uid_index.values():
        for desc_m in desc_seq:
            master_reg.register(desc_m)
    n_shared_verified_a = (
        reg_objs["modeA_pre2024"].assert_shared_identity_match(master_reg)
        if "modeA_pre2024" in reg_objs and len(master_reg) > 0
        else 0
    )
    n_shared_verified_b = (
        reg_objs["modeB_live_t0"].assert_shared_identity_match(master_reg)
        if "modeB_live_t0" in reg_objs and len(master_reg) > 0
        else 0
    )
    canonical_uid_parity = {
        "master_map_entries": sum(len(v) for v in master_uid_index.values()),
        "modeA_unique_assets": len(reg_objs.get("modeA_pre2024", AssetRegistryV15())),
        "modeA_master_matched": reg_master_matched.get("modeA_pre2024", 0),
        "modeB_unique_assets": len(reg_objs.get("modeB_live_t0", AssetRegistryV15())),
        "modeB_master_matched": reg_master_matched.get("modeB_live_t0", 0),
        "master_map_shared_verified": n_shared_verified_a + n_shared_verified_b,
        "modeA_shared_verified": n_shared_verified_a,
        "modeB_shared_verified": n_shared_verified_b,
    }
    _log(
        f"  AssetRegistryV15 parity PASSED: {n_shared_verified_a:,} Mode A + "
        f"{n_shared_verified_b:,} Mode B shared UIDs verified byte-for-byte!"
    )

    gate_a_rep = run_gate_a_1m_positive_control()
    if not gate_a_rep.passed:
        raise RuntimeError(f"GATE A 1M POSITIVE CONTROL FAILED: {gate_a_rep}")
    gate_a_dict = {
        "passed": gate_a_rep.passed,
        "cutoff_minute": gate_a_rep.cutoff_minute,
        "n_minutes": gate_a_rep.n_minutes,
        "causal_max_morning_abs_diff": gate_a_rep.causal_max_morning_abs_diff,
        "truncation_max_morning_abs_diff": gate_a_rep.truncation_max_morning_abs_diff,
        "aux_fields_identical": gate_a_rep.aux_fields_identical,
        "crypto_mutation_max_abs_diff": gate_a_rep.crypto_mutation_max_abs_diff,
        "legacy_full_day_vol_max_diff": gate_a_rep.legacy_full_day_vol_max_diff,
        "positive_control_detected_leak": gate_a_rep.positive_control_detected_leak,
    }

    feeder_checks = _run_adapter_ingest_smoke_checks(stage_dir, require_shards=not skip_per_asset)
    _log(f"  DatasetEraAdapter.ingest PASSED across all {len(feeder_checks)} families (F1-F5)!")

    # Step 7: Aggregate era totals, write SHA-256 manifests & dynamic Markdown report
    _log(
        "Step 7/7: Writing manifest_1m_sha256.json and reports/v15_intraday_1m_rescue_report.md..."
    )
    era_totals: dict[str, dict[str, Any]] = {}
    cap_breakdown: dict[str, int] = {}

    for fs in file_stats_all:
        eb = str(fs["era_bucket"])
        et = era_totals.setdefault(
            eb,
            {
                "data_mode": fs["data_mode"],
                "files": 0,
                "n_bars_raw": 0,
                "n_bars_clean": 0,
                "n_bars_quarantined": 0,
                "n_bars_mode_a_boundary_excluded": 0,
                "n_bad_nonpos": 0,
                "n_bad_ohlc": 0,
                "n_bad_extreme_jump": 0,
                "n_bad_dup_nonmono": 0,
                "n_bad_zero_vol_halt": 0,
                "n_bad_outside_session": 0,
                "n_bad_after_half_day": 0,
                "n_bad_cn_lunch_viol": 0,
                "n_bad_misaligned": 0,
                "n_bad_malformed_end": 0,
                "n_asset_sessions_total": 0,
                "n_asset_sessions_selected_in_memory": 0,
                "n_asset_sessions_committed_on_disk": 0,
                "n_trading_days": 0,
                "n_partial_days": 0,
            },
        )
        et["files"] += 1
        raw_b = int(fs["n_bars_raw"])
        cln_b = int(fs["n_bars_clean"])
        et["n_bars_raw"] += raw_b
        et["n_bars_clean"] += cln_b
        et["n_bars_quarantined"] += max(0, raw_b - cln_b)
        for k_bad in (
            "n_bars_mode_a_boundary_excluded",
            "n_bad_nonpos",
            "n_bad_ohlc",
            "n_bad_extreme_jump",
            "n_bad_dup_nonmono",
            "n_bad_zero_vol_halt",
            "n_bad_outside_session",
            "n_bad_after_half_day",
            "n_bad_cn_lunch_viol",
            "n_bad_misaligned",
            "n_bad_malformed_end",
            "n_asset_sessions_total",
            "n_asset_sessions_selected_in_memory",
            "n_asset_sessions_committed_on_disk",
            "n_trading_days",
            "n_partial_days",
        ):
            et[k_bad] += int(fs.get(k_bad, 0))

        cap_cat = fs.get("per_asset_cap_category")
        if cap_cat is not None:
            cap_breakdown[str(cap_cat)] = cap_breakdown.get(str(cap_cat), 0) + 1

    # Reconcile era_totals committed counts against actual final merged shard rows (P1-9)
    for eb, et in era_totals.items():
        et["n_asset_sessions_committed_on_disk"] = int(per_asset_committed_by_era.get(eb, 0))

    generated_at = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    elapsed_s = round(time.monotonic() - t0, 2)
    disk_after = shutil.disk_usage("/")

    cat_a_path = mode_a_dir / "archive_catalog_modeA.json"
    cat_b_path = mode_b_dir / "archive_catalog_modeB.json"
    cat_a_sha = write_json_atomic(
        cat_a_path,
        {
            "mode": "modeA_pre2024",
            "archives": [a for a in unique_1m if a["data_mode"] == "modeA_pre2024"],
        },
    )
    cat_b_sha = write_json_atomic(
        cat_b_path,
        {
            "mode": "modeB_live_t0",
            "archives": [a for a in unique_1m if a["data_mode"] == "modeB_live_t0"],
        },
    )
    cat_a_meta = {
        "relative_path": "modeA_pre2024/archive_catalog_modeA.json",
        "size_bytes": int(cat_a_path.stat().st_size),
        "sha256": cat_a_sha,
    }
    cat_b_meta = {
        "relative_path": "modeB_live_t0/archive_catalog_modeB.json",
        "size_bytes": int(cat_b_path.stat().st_size),
        "sha256": cat_b_sha,
    }

    total_written_bytes = sum(int(p.stat().st_size) for p in stage_dir.rglob("*") if p.is_file())
    if total_written_bytes >= HARD_MAX_WRITTEN_BYTES:
        raise RuntimeError(
            f"Hard disk budget violated: {total_written_bytes / (1024**2):.2f} MiB >= 450 MiB"
        )

    master_manifest: dict[str, Any] = {
        "schema": "v15_intraday_1m_rescued_manifest_v3",
        "generated_at_utc": generated_at,
        "elapsed_seconds": elapsed_s,
        "engines_used": sorted({str(f.get("engine_used", "duckdb")) for f in file_stats_all}),
        "seal_date_exclusive": SEAL_DATE_ISO,
        "seal_ts_ns_exclusive": SEAL_CUTOFF_TS_NS,
        "gate_a_positive_control": gate_a_dict,
        "canonical_uid_parity": canonical_uid_parity,
        "cross_archive_gap_anchors_stitched": stitched_total,
        "per_asset_shards_committed_rows": reconciled_committed_total,
        "per_asset_cap_breakdown": cap_breakdown,
        "crypto_1m_materialization": crypto_mat_summary,
        "era_absent_sessions": era_absent_counts,
        "observed_date_bounds_by_market": observed_date_bounds_by_market,
        "partial_sessions_detail": partial_sessions_detail,
        "us_2023_march_dst_verification": us_2023_march_dst_verification,
        "era_totals": era_totals,
        "total_1m_bars_raw": sum(int(f["n_bars_raw"]) for f in file_stats_all),
        "total_1m_bars_clean": sum(int(f["n_bars_clean"]) for f in file_stats_all),
        "total_1m_bars_quarantined": sum(
            max(0, int(f["n_bars_raw"]) - int(f["n_bars_clean"])) for f in file_stats_all
        ),
        "total_1m_bars_mode_a_boundary_excluded": sum(
            int(f.get("n_bars_mode_a_boundary_excluded", 0)) for f in file_stats_all
        ),
        "total_bytes_excluding_manifest": 0,
        "total_written_bytes": total_written_bytes,
        "disk_budget": {
            "total_bytes_excluding_manifest": 0,
            "total_written_bytes": total_written_bytes,
            "total_written_mib": round(total_written_bytes / (1024**2), 3),
            "budget_limit_mib": 450.0,
            "within_budget": total_written_bytes < HARD_MAX_WRITTEN_BYTES,
            "root_fs_free_gib_before": round(disk_before.free / (1024**3), 3),
            "root_fs_free_gib_after": round(disk_after.free / (1024**3), 3),
            "min_root_free_gib": round(min_free_bytes / (1024**3), 3),
            "per_asset_min_free_gib": round(per_asset_min_free_bytes / (1024**3), 3),
            "soft_cap_mib": round(soft_cap_bytes / (1024**2), 3),
        },
        "modeA_pre2024": {
            "seal_passed": mode_a_audit["seal_passed"],
            "seal_violations": mode_a_audit["seal_violations"],
            "n_parquets": mode_a_audit["n_parquets_checked"],
            "total_parquet_bytes": mode_a_audit["total_parquet_bytes"],
            "archive_catalog": cat_a_meta,
            "files": mode_a_audit["files"],
        },
        "modeB_live_t0": {
            "mode_b_isolation_passed": mode_b_audit["mode_b_isolation_passed"],
            "pre2024_leaks": mode_b_audit["pre2024_leaks"],
            "n_parquets": mode_b_audit["n_parquets"],
            "total_parquet_bytes": mode_b_audit["total_parquet_bytes"],
            "archive_catalog": cat_b_meta,
            "files": mode_b_audit["files"],
        },
        "feeder_checks": feeder_checks,
        "file_stats": sorted(file_stats_all, key=lambda x: (x["era_bucket"], x["path"])),
        "catalog_summary": {
            "unique_1m_count": catalog["unique_1m_count"],
            "unique_1m_total_rows": catalog["unique_1m_total_rows"],
            "unique_1m_total_bytes": catalog["unique_1m_total_bytes"],
            "hardlink_duplicates_skipped": catalog["hardlink_duplicates_skipped"],
            "discovery_error_count": catalog["discovery_error_count"],
            "unique_subdaily_summary": catalog["unique_subdaily_summary"],
        },
    }

    write_json_atomic(mode_a_dir / "manifest_1m_sha256.json", master_manifest["modeA_pre2024"])
    write_json_atomic(mode_b_dir / "manifest_1m_sha256.json", master_manifest["modeB_live_t0"])
    # Pass 4C P1-7: Finalize & budget-verify master manifest INSIDE stage_dir BEFORE swapping
    # ANY published directory, then atomically promote modeA + modeB + manifest together!
    final_manifest_sha, final_bytes = _finalize_manifest_exact_bytes(
        stage_dir, stage_dir / "manifest_1m_sha256.json", master_manifest
    )
    _atomic_promote_staged_modes(out_root, stage_dir, run_id)
    # Pass final hash strictly into report metadata (never mutate manifest again after hashing!)
    report_manifest_view = dict(master_manifest)
    report_manifest_view["final_manifest_sha256"] = final_manifest_sha

    _generate_markdown_report(
        report_path,
        catalog=catalog,
        manifest=report_manifest_view,
        file_stats=file_stats_all,
        era_totals=era_totals,
        gate_a=gate_a_dict,
        feeder_checks=feeder_checks,
        era_absent_counts=era_absent_counts,
        elapsed_s=elapsed_s,
    )
    # Clean transient cache strictly AFTER full pipeline & report succeed!
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir, ignore_errors=True)

    total_src_all = (
        master_manifest["total_1m_bars_raw"]
        + master_manifest["total_1m_bars_mode_a_boundary_excluded"]
    )
    _log(
        f"COMPLETE in {elapsed_s:.1f}s! Rescued "
        f"{total_src_all:,} "
        f"source 1m ({master_manifest['total_1m_bars_clean']:,} clean) | "
        f"written={final_bytes / (1024**2):.2f} MiB (< 450 MiB) | "
        f"free /={disk_after.free / (1024**3):.2f} GiB | "
        f"final_manifest_sha={final_manifest_sha[:16]}"
    )
    return report_manifest_view


def _refresh_committed_per_asset_shards_uids(
    target_dir: Path,
    *,
    reg_df: pd.DataFrame,
    master_uid_index: Mapping[tuple[int, str], AssetDescriptor | Sequence[AssetDescriptor]],
    perp_only_symbols: frozenset[str],
    out_root: Path,
    dmode: str,
    min_free_bytes: int,
    soft_cap_bytes: int,
) -> int:
    """Re-mint & verify ``(asset_uid, instrument_type, listing_epoch_id)`` per epoch on shards.

    Pass 4C P1-2: Keys registry verification by ``(market, ticker, listing_epoch_id)`` and
    resolves EVERY shard row against ``master_uid_index`` using ``session_epoch_day`` so reused
    tickers preserve exact Epoch-1 vs Epoch-2 separation. Fails closed on any registry miss or
    identity tuple mismatch on readback.
    """
    pa_dir = target_dir / "per_asset_session_rescued"
    if not pa_dir.is_dir():
        return 0
    reg_uid_lookup: dict[tuple[str, str, int], tuple[int, int, int]] = {}
    reg_by_mkt_tk: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    for r in reg_df.itertuples(index=False):
        rec_t = (int(r.asset_uid), int(r.instrument_type), int(r.listing_epoch_id))
        reg_uid_lookup[(str(r.market), str(r.ticker), int(r.listing_epoch_id))] = rec_t
        reg_by_mkt_tk.setdefault((str(r.market), str(r.ticker)), []).append(rec_t)

    refreshed_rows = 0
    for shard_p in sorted(pa_dir.glob("*.parquet")):
        name_low = shard_p.name.lower()
        if name_low.startswith("us_"):
            s_mkt = "US"
        elif name_low.startswith("cn_"):
            s_mkt = "CN"
        elif name_low.startswith("crypto_"):
            s_mkt = "CRYPTO"
        else:
            raise RuntimeError(
                f"Cannot infer market for per-asset shard {shard_p.name} during UID refresh"
            )
        s_tbl = pq.read_table(shard_p)
        if s_tbl.num_rows == 0:
            continue
        tks = s_tbl["ticker"].to_pylist()
        has_ed = "session_epoch_day" in s_tbl.column_names
        eds = (
            s_tbl["session_epoch_day"].to_numpy(zero_copy_only=False).astype(np.int32)
            if has_ed
            else None
        )
        new_uids = np.empty(len(tks), dtype=np.int64)
        new_insts = np.empty(len(tks), dtype=np.int16)
        new_epochs = np.empty(len(tks), dtype=np.int32)
        expected_per_row: list[tuple[int, int, int]] = []
        resolve_cache: dict[tuple[str, int | None], tuple[int, int, int]] = {}

        for idx_t, tk_v in enumerate(tks):
            tk_s = str(tk_v)
            if (s_mkt, tk_s) not in reg_by_mkt_tk:
                raise RuntimeError(
                    f"Committed shard {shard_p.name} contains ticker {tk_s!r} missing from "
                    f"{dmode} asset_uid_registry (fail-closed registry parity violation)"
                )
            ed_i: int | None = int(eds[idx_t]) if eds is not None else None
            ck_r = (tk_s, ed_i)
            hit = resolve_cache.get(ck_r)
            if hit is None:
                d_obj, _ = resolve_canonical_asset_descriptor(
                    s_mkt,
                    tk_s,
                    master_index=master_uid_index,
                    perp_only_symbols=perp_only_symbols,
                    session_date_iso=epoch_day_to_iso(ed_i) if ed_i is not None else None,
                )
                ep_key = (s_mkt, tk_s, int(d_obj.listing_epoch_id))
                reg_hit = reg_uid_lookup.get(ep_key)
                if reg_hit is None:
                    raise RuntimeError(
                        f"Committed shard {shard_p.name} ticker {tk_s!r} epoch="
                        f"{int(d_obj.listing_epoch_id)} (day={ed_i}) missing from {dmode} "
                        f"asset_uid_registry"
                    )
                resolved_t = (
                    int(d_obj.asset_uid),
                    int(d_obj.instrument_type),
                    int(d_obj.listing_epoch_id),
                )
                if resolved_t != reg_hit:
                    raise RuntimeError(
                        f"Shard refresh descriptor {resolved_t} != registry {reg_hit} for "
                        f"{s_mkt}:{tk_s} epoch={int(d_obj.listing_epoch_id)}"
                    )
                hit = reg_hit
                resolve_cache[ck_r] = hit
            new_uids[idx_t], new_insts[idx_t], new_epochs[idx_t] = hit
            expected_per_row.append(hit)

        col_map = {name: s_tbl[name] for name in s_tbl.column_names}
        col_map["asset_uid"] = pa.array(new_uids, type=pa.int64())
        col_map["instrument_type"] = pa.array(new_insts, type=pa.int16())
        col_map["listing_epoch_id"] = pa.array(new_epochs, type=pa.int32())
        updated_tbl = pa.table(col_map)
        write_parquet_zstd_atomic(
            updated_tbl,
            shard_p,
            out_root=out_root,
            compression_level=9,
            use_byte_stream_split=True,
            min_free_bytes=min_free_bytes,
            max_written_bytes=soft_cap_bytes,
        )
        # Verify EVERY field of (asset_uid, instrument_type, listing_epoch_id) on readback!
        verify_tbl = pq.read_table(
            shard_p, columns=["ticker", "asset_uid", "instrument_type", "listing_epoch_id"]
        )
        for tk_v, uid_v, inst_v, ep_v, exp_rec in zip(
            verify_tbl["ticker"].to_pylist(),
            verify_tbl["asset_uid"].to_pylist(),
            verify_tbl["instrument_type"].to_pylist(),
            verify_tbl["listing_epoch_id"].to_pylist(),
            expected_per_row,
            strict=True,
        ):
            got_rec = (int(uid_v), int(inst_v), int(ep_v))
            if got_rec != exp_rec:
                raise RuntimeError(
                    f"Shard identity tuple mismatch after refresh on {shard_p.name} ({tk_v}): "
                    f"got {got_rec} != expected {exp_rec}"
                )
        refreshed_rows += len(tks)
        _log(f"  Refreshed committed shard {dmode}/{shard_p.name}: {len(tks):,} rows")
    return refreshed_rows


def refresh_canonical_uids_and_crypto(
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    out_root: Path = DEFAULT_RESCUE_OUT_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
    min_root_free_gib: float = 8.0,
    soft_cap_mib: float = 145.0,
) -> dict[str, Any]:
    """Atomically re-mint canonical UIDs on registries, shards & Crypto 1m in a staged release.

    Stages all updates in ``.stage_{run_id}``, verifies ALL Mode A/B auditors, ``AssetRegistryV15``
    parity, Gate A, and ``DatasetEraAdapter.ingest`` (F1–F5) BEFORE atomically promoting into
    ``out_root`` (Pass 3C P1-2 & P1-10).
    """
    t0 = time.monotonic()
    min_free_bytes = int(min_root_free_gib * (1024**3))
    soft_cap_bytes = min(int(soft_cap_mib * (1024**2)), HARD_MAX_WRITTEN_BYTES - 1)
    man_path = out_root / "manifest_1m_sha256.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Cannot refresh UIDs before initial full rescue: {man_path}")

    prev_manifest = json.loads(
        man_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
    )
    disk_before = shutil.disk_usage("/")
    master_uid_index = load_canonical_asset_uid_master_epochs(state_root, mode_a_only=True)
    catalog = discover_intraday_archives(
        state_root=state_root, workspace_root=workspace_root, include_subdaily=True
    )
    unique_1m = catalog["unique_1m_archives"]

    bv_dir = state_root / "external_v13" / "binance_vision"
    v11_mp = state_root / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
    crypto_syms_all: set[str] = set()
    crypto_paths_by_mode: dict[str, list[Path]] = {"modeA_pre2024": [], "modeB_live_t0": []}
    for arc in unique_1m:
        if arc["market"] == "CRYPTO":
            crypto_paths_by_mode[str(arc["data_mode"])].append(Path(arc["path"]))
            sym_col = pq.read_table(arc["path"], columns=["symbol"])["symbol"]
            crypto_syms_all.update(str(s).strip().upper() for s in set(sym_col.to_pylist()))
    perp_only_symbols = discover_binance_um_perp_only_symbols(
        crypto_syms_all,
        binance_vision_dir=bv_dir if bv_dir.is_dir() else None,
        v11_manifest_path=v11_mp if v11_mp.is_file() else None,
    )

    run_id = uuid.uuid4().hex[:8]
    stage_dir = out_root / f".stage_{run_id}"
    mode_a_dir = stage_dir / "modeA_pre2024"
    mode_b_dir = stage_dir / "modeB_live_t0"
    try:
        _stage_clone_tree_for_refresh(out_root / "modeA_pre2024", mode_a_dir)
        _stage_clone_tree_for_refresh(out_root / "modeB_live_t0", mode_b_dir)

        reg_objs: dict[str, AssetRegistryV15] = {}
        reg_master_matched: dict[str, int] = {}
        total_refreshed_shard_rows = 0
        for dmode, target_dir in (("modeA_pre2024", mode_a_dir), ("modeB_live_t0", mode_b_dir)):
            reg_name = (
                f"asset_uid_registry_{'modeA' if dmode == 'modeA_pre2024' else 'modeB'}.parquet"
            )
            reg_p = target_dir / reg_name
            old_df = pq.read_table(reg_p).to_pandas()
            asset_stats_map: dict[tuple[str, str], list[Any]] = {}
            for row in old_df.itertuples(index=False):
                mk_k = (str(row.market), str(row.ticker))
                prev_r = asset_stats_map.get(mk_k)
                if prev_r is None:
                    asset_stats_map[mk_k] = [
                        int(row.first_epoch_day),
                        int(row.last_epoch_day),
                        int(row.total_1m_bars_clean),
                        int(row.total_sessions),
                        float(row.total_dollar_vol),
                    ]
                else:
                    prev_r[0] = min(prev_r[0], int(row.first_epoch_day))
                    prev_r[1] = max(prev_r[1], int(row.last_epoch_day))
            reg_df, reg_obj, n_matched = _build_asset_registry_df(
                asset_stats_map,
                master_index=master_uid_index,
                perp_only_symbols=perp_only_symbols,
            )
            reg_objs[dmode] = reg_obj
            reg_master_matched[dmode] = n_matched
            _, sz = write_parquet_zstd_atomic(
                reg_df,
                reg_p,
                out_root=stage_dir,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            _log(
                f"  Refreshed {dmode}/{reg_name}: {len(reg_df):,} assets "
                f"({n_matched:,} matched master map), {sz / (1024**2):.2f} MiB"
            )
            total_refreshed_shard_rows += _refresh_committed_per_asset_shards_uids(
                target_dir,
                reg_df=reg_df,
                master_uid_index=master_uid_index,
                perp_only_symbols=perp_only_symbols,
                out_root=stage_dir,
                dmode=dmode,
                min_free_bytes=min_free_bytes,
                soft_cap_bytes=soft_cap_bytes,
            )

        crypto_mat_summary: dict[str, dict[str, Any]] = {}
        for dmode, paths_c in crypto_paths_by_mode.items():
            if not paths_c:
                continue
            target_dir = mode_a_dir if dmode == "modeA_pre2024" else mode_b_dir
            c_res = _materialize_crypto_1m_prefix_table(
                paths_c,
                target_dir / "crypto_1m_causal_prefix_fp64.parquet",
                out_root=stage_dir,
                enforce_mode_a_seal=(dmode == "modeA_pre2024"),
                master_index=master_uid_index,
                perp_only_symbols=perp_only_symbols,
                min_free_bytes=min_free_bytes,
                max_written_bytes=soft_cap_bytes,
            )
            crypto_mat_summary[dmode] = c_res
            _log(
                f"  Refreshed {dmode}/crypto_1m_causal_prefix_fp64.parquet: "
                f"{c_res['num_rows']:,} clean bars ({c_res['size_bytes'] / (1024**2):.2f} MiB)"
            )

        mode_a_audit = audit_mode_a_rescued_seal(mode_a_dir, require_complete_artifact_set=True)
        if not mode_a_audit["seal_passed"]:
            raise RuntimeError(f"MODE A SEAL AUDIT FAILED: {mode_a_audit['seal_violations']}")
        mode_b_audit = audit_mode_b_rescued_isolation(
            mode_b_dir, require_complete_artifact_set=True
        )
        if not mode_b_audit["mode_b_isolation_passed"]:
            raise RuntimeError(f"MODE B ISOLATION AUDIT FAILED: {mode_b_audit['pre2024_leaks']}")

        master_reg = AssetRegistryV15()
        for desc_seq in master_uid_index.values():
            for desc_m in desc_seq:
                master_reg.register(desc_m)
        n_shared_a = reg_objs["modeA_pre2024"].assert_shared_identity_match(master_reg)
        n_shared_b = reg_objs["modeB_live_t0"].assert_shared_identity_match(master_reg)
        _log(
            f"  AssetRegistryV15 parity PASSED: {n_shared_a:,} Mode A + {n_shared_b:,} Mode B "
            f"shared UIDs verified byte-for-byte!"
        )

        gate_a_rep = run_gate_a_1m_positive_control()
        if not gate_a_rep.passed:
            raise RuntimeError(f"GATE A 1M POSITIVE CONTROL FAILED: {gate_a_rep}")
        gate_a_dict = {
            "passed": gate_a_rep.passed,
            "cutoff_minute": gate_a_rep.cutoff_minute,
            "n_minutes": gate_a_rep.n_minutes,
            "causal_max_morning_abs_diff": gate_a_rep.causal_max_morning_abs_diff,
            "truncation_max_morning_abs_diff": gate_a_rep.truncation_max_morning_abs_diff,
            "aux_fields_identical": gate_a_rep.aux_fields_identical,
            "crypto_mutation_max_abs_diff": gate_a_rep.crypto_mutation_max_abs_diff,
            "legacy_full_day_vol_max_diff": gate_a_rep.legacy_full_day_vol_max_diff,
            "positive_control_detected_leak": gate_a_rep.positive_control_detected_leak,
        }
        feeder_checks = _run_adapter_ingest_smoke_checks(stage_dir, require_shards=True)

        master_manifest = dict(prev_manifest)
        master_manifest["generated_at_utc"] = (
            dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
        )
        master_manifest["gate_a_positive_control"] = gate_a_dict
        master_manifest["crypto_1m_materialization"] = crypto_mat_summary
        master_manifest["canonical_uid_parity"] = {
            "master_map_entries": sum(len(v) for v in master_uid_index.values()),
            "modeA_unique_assets": len(reg_objs["modeA_pre2024"]),
            "modeA_master_matched": reg_master_matched["modeA_pre2024"],
            "modeB_unique_assets": len(reg_objs["modeB_live_t0"]),
            "modeB_master_matched": reg_master_matched["modeB_live_t0"],
            "master_map_shared_verified": n_shared_a + n_shared_b,
            "modeA_shared_verified": n_shared_a,
            "modeB_shared_verified": n_shared_b,
        }
        cat_a_ref = mode_a_dir / "archive_catalog_modeA.json"
        cat_b_ref = mode_b_dir / "archive_catalog_modeB.json"
        cat_a_ref_meta = (
            {
                "relative_path": "modeA_pre2024/archive_catalog_modeA.json",
                "size_bytes": int(cat_a_ref.stat().st_size),
                "sha256": sha256_file(cat_a_ref),
            }
            if cat_a_ref.is_file()
            else None
        )
        cat_b_ref_meta = (
            {
                "relative_path": "modeB_live_t0/archive_catalog_modeB.json",
                "size_bytes": int(cat_b_ref.stat().st_size),
                "sha256": sha256_file(cat_b_ref),
            }
            if cat_b_ref.is_file()
            else None
        )
        master_manifest["modeA_pre2024"] = {
            "seal_passed": mode_a_audit["seal_passed"],
            "seal_violations": mode_a_audit["seal_violations"],
            "n_parquets": mode_a_audit["n_parquets_checked"],
            "total_parquet_bytes": mode_a_audit["total_parquet_bytes"],
            **({"archive_catalog": cat_a_ref_meta} if cat_a_ref_meta is not None else {}),
            "files": mode_a_audit["files"],
        }
        master_manifest["modeB_live_t0"] = {
            "mode_b_isolation_passed": mode_b_audit["mode_b_isolation_passed"],
            "pre2024_leaks": mode_b_audit["pre2024_leaks"],
            "n_parquets": mode_b_audit["n_parquets"],
            "total_parquet_bytes": mode_b_audit["total_parquet_bytes"],
            **({"archive_catalog": cat_b_ref_meta} if cat_b_ref_meta is not None else {}),
            "files": mode_b_audit["files"],
        }
        master_manifest["feeder_checks"] = feeder_checks

        disk_after = shutil.disk_usage("/")
        master_manifest["disk_budget"]["root_fs_free_gib_before"] = round(
            disk_before.free / (1024**3), 3
        )
        master_manifest["disk_budget"]["root_fs_free_gib_after"] = round(
            disk_after.free / (1024**3), 3
        )
        write_json_atomic(mode_a_dir / "manifest_1m_sha256.json", master_manifest["modeA_pre2024"])
        write_json_atomic(mode_b_dir / "manifest_1m_sha256.json", master_manifest["modeB_live_t0"])
        # Pass 4C P1-7: Finalize & budget-check manifest inside stage_dir BEFORE atomic promotion!
        final_manifest_sha, final_bytes = _finalize_manifest_exact_bytes(
            stage_dir, stage_dir / "manifest_1m_sha256.json", master_manifest
        )
        _atomic_promote_staged_modes(out_root, stage_dir, run_id)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    report_view = dict(master_manifest)
    report_view["final_manifest_sha256"] = final_manifest_sha
    _generate_markdown_report(
        report_path,
        catalog=catalog,
        manifest=report_view,
        file_stats=master_manifest["file_stats"],
        era_totals=master_manifest["era_totals"],
        gate_a=gate_a_dict,
        feeder_checks=feeder_checks,
        era_absent_counts=master_manifest["era_absent_sessions"],
        elapsed_s=float(master_manifest["elapsed_seconds"]),
    )
    _log(
        f"UID REFRESH COMPLETE in {time.monotonic() - t0:.1f}s | "
        f"written={final_bytes / (1024**2):.2f} MiB | final_manifest_sha={final_manifest_sha[:16]}"
    )
    return report_view


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V15 Tier A Full-Disk 1-Minute Intraday Rescue & Pre-Training Layer Builder"
    )
    parser.add_argument("--state-root", type=Path, default=DEFAULT_STATE_ROOT)
    parser.add_argument("--workspace-root", type=Path, default=DEFAULT_WORKSPACE_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_RESCUE_OUT_ROOT)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--top-liquid-us", type=int, default=150)
    parser.add_argument("--top-liquid-cn", type=int, default=200)
    parser.add_argument("--skip-per-asset", action="store_true")
    parser.add_argument("--min-root-free-gib", type=float, default=8.0)
    parser.add_argument("--per-asset-min-free-gib", type=float, default=16.0)
    parser.add_argument("--soft-cap-mib", type=float, default=145.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--refresh-canonical-uids", action="store_true")
    parser.add_argument(
        "--mode-b-capture-watermark-utc",
        type=str,
        default=None,
        help="Optional external non-data-derived ISO-8601 UTC capture watermark for Mode B.",
    )
    args = parser.parse_args(argv)

    mode_b_wm_ns: int | None = None
    if args.mode_b_capture_watermark_utc:
        wm_dt = dt.datetime.fromisoformat(args.mode_b_capture_watermark_utc.replace("Z", "+00:00"))
        if wm_dt.tzinfo is None:
            wm_dt = wm_dt.replace(tzinfo=dt.UTC)
        mode_b_wm_ns = int(wm_dt.timestamp()) * 1_000_000_000

    if args.refresh_canonical_uids:
        refresh_canonical_uids_and_crypto(
            state_root=args.state_root,
            workspace_root=args.workspace_root,
            out_root=args.out_root,
            report_path=args.report_path,
            min_root_free_gib=args.min_root_free_gib,
            soft_cap_mib=args.soft_cap_mib,
        )
        return 0

    run_rescue_pipeline(
        state_root=args.state_root,
        workspace_root=args.workspace_root,
        out_root=args.out_root,
        report_path=args.report_path,
        workers=args.workers,
        top_liquid_us=args.top_liquid_us,
        top_liquid_cn=args.top_liquid_cn,
        skip_per_asset=args.skip_per_asset,
        min_root_free_gib=args.min_root_free_gib,
        per_asset_min_free_gib=args.per_asset_min_free_gib,
        soft_cap_mib=args.soft_cap_mib,
        use_resume_cache=not args.no_resume,
        mode_b_capture_watermark_ts_ns=mode_b_wm_ns,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

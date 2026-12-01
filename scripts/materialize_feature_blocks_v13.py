#!/usr/bin/env python3
"""Materialize the V13 launch feature blocks aligned to each market's master index.

Blocks (each one writes ``features.npy``, ``mask.npy`` and ``manifest.json``):
  * ``crypto_context``  [T, K]      causal crypto 24/7 market context (BTC/ETH + 80 majors).
  * ``quant40``         [T, N, 40]  the 40 causal indicators of
                                    ``obsessive_quant_financial_toolkit_v11`` on the full panel.
  * ``century_regime``  [Tc, K]     index / factor / rates regime on the continuous calendar:
                                    historical trading days plus the modern master grid.

Hard rules enforced in code: nothing named ``holdout_2024`` is touched, every input row and
every session is dated before 2024-01-01, outputs are float32 with explicit uint8 masks (masked
cells are exact zeros, nothing is filled), and the read-only data roots are never written.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    CRYPTO_CONTEXT_FEATURE_NAMES,
    MANIFEST_CORE_KEYS,
    SEALED_NAME_TOKEN,
    SealViolationError,
    assert_pre2024_days,
    compute_crypto_context,
    epoch_day_to_iso,
    finalize_feature_block,
    iso_dates_to_epoch_days,
    load_crypto_daily_panel,
    refuse_sealed_path,
    sha256_file,
    verify_bridge_parquet,
    write_feature_block,
)

PRE_2024_DATE: str = "2024-01-01"
LAST_LAKE_YEAR: int = 2023
QUANT40_PANEL_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "vwap")
QUANT40_XSEC_CHANNEL_NAME: str = "xsec_dispersion_entropy"
QUANT40_RELATIVE_VOLUME_CHANNEL_NAME: str = "kyle_lambda_proxy_21"
RELATIVE_VOLUME_WINDOW: int = 252
RELATIVE_VOLUME_MIN_BARS: int = 21
QUANT40_MACRO_KEYS: tuple[str, ...] = (
    "yield_curve_10y2y",
    "hy_credit_spread",
    "m2_yoy",
    "vix",
    "dxy_ret",
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"
_LAB = (
    Path.home()
    / ".gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab"
)


@dataclass(frozen=True)
class BlockPaths:
    """Input roots (read-only) and the single output root of the V13 blocks."""

    lab: Path = _LAB
    lake: Path = _STATE / "multiframe_market_lake_v10"
    dataset_a: Path = _STATE / "dataset_v10_moderno_2000_2023"
    dataset_b: Path = _STATE / "dataset_v10_continuo_1926_2023"
    out_root: Path = _STATE / "dataset_v13_launch"

    @property
    def read_only_roots(self) -> tuple[Path, ...]:
        return (self.lab, self.lake, self.dataset_a, self.dataset_b)

    def master_index(self, market: str) -> Path:
        return self.lab / "master_multimodal_dataset_v10" / market / f"universe_index_{market}.npz"

    def crypto_daily(self) -> Path:
        root = self.lab / "crypto_24x7_pre2024_v12_majors" / "CRYPTO"
        return root / "precios_multiresolucion" / "1d" / "all_days.parquet"

    def crypto_funding(self) -> Path:
        root = self.lab / "crypto_24x7_pre2024_v12_majors" / "CRYPTO"
        return root / "derivados" / "funding_rate_pre2024.parquet"

    def raw_macro_cache(self) -> Path:
        return self.lab / "external_multimodal_data" / "_raw_cache"

    def panel_dir(self, market: str) -> Path:
        """Canonical V13 panel grid of a market (``session_epochs.npy`` and ``tickers.json``)."""
        return self.out_root / "panels" / market

    def block_dir(self, market: str, block: str) -> Path:
        out = self.out_root / "blocks" / market / block
        resolved = out.resolve()
        refuse_sealed_path(resolved)
        for ro in self.read_only_roots:
            if resolved.is_relative_to(ro.resolve()):
                raise PermissionError(f"refusing to write inside a read-only data root: {out}")
        return out


def _log(message: str) -> None:
    print(f"[v13-blocks {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _validate_sessions(session_epochs: np.ndarray | Sequence[int]) -> np.ndarray:
    se = np.asarray(session_epochs)
    if se.ndim != 1:
        raise ValueError(f"session epochs must be 1-D; got shape {se.shape}")
    se = se.astype(np.int64)
    assert_pre2024_days(se, "session epochs")
    if se.size > 1 and bool(np.any(np.diff(se) <= 0)):
        raise ValueError("session epochs must be strictly increasing")
    return se


# ---------------------------------------------------------------------------
# Master index and daily lake panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MasterIndex:
    market: str
    session_epochs: np.ndarray  # int64 [T]
    tickers: tuple[str, ...]
    path: Path
    sha256: str


def load_master_index(path: Path | str, market: str) -> MasterIndex:
    """Load ``universe_index_{MKT}.npz`` and fail closed on market, calendar or seal errors."""
    p = refuse_sealed_path(path)
    mkt = str(market).strip().upper()
    with np.load(p, allow_pickle=False) as z:
        epochs = z["session_epochs"].astype(np.int64)
        tickers = tuple(str(t) for t in z["tickers"].tolist())
        file_market = str(z["market"]) if "market" in z.files else mkt
        dates = z["session_dates"] if "session_dates" in z.files else None
    assert_pre2024_days(epochs, f"master index {p.name}")
    if file_market.strip().upper() != mkt:
        raise ValueError(f"market mismatch in {p}: {file_market!r} != {mkt!r}")
    epochs = _validate_sessions(epochs)
    if dates is not None and not np.array_equal(iso_dates_to_epoch_days(dates), epochs):
        raise ValueError(f"session_dates and session_epochs disagree in {p}")
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"duplicate tickers in {p}")
    return MasterIndex(mkt, epochs, tickers, p, sha256_file(p))


def load_modern_grid_index(paths: BlockPaths, market: str) -> MasterIndex:
    """Prefer V14 ``out_root/grid/{MKT}`` (or ``panels/{MKT}``) over legacy V10 master index."""
    mkt = str(market).strip().upper()
    for grid_dir in (paths.out_root / "grid" / mkt, paths.panel_dir(mkt)):
        ep_p = grid_dir / "session_epochs.npy"
        tk_p = grid_dir / "tickers.json"
        if ep_p.is_file() and tk_p.is_file():
            refuse_sealed_path(ep_p)
            refuse_sealed_path(tk_p)
            epochs = _validate_sessions(np.load(ep_p, allow_pickle=False))
            tickers = tuple(str(t) for t in json.loads(tk_p.read_text(encoding="utf-8")))
            if len(set(tickers)) != len(tickers):
                raise ValueError(f"duplicate tickers in {tk_p}")
            return MasterIndex(mkt, epochs, tickers, ep_p, sha256_file(ep_p))
    return load_master_index(paths.master_index(mkt), mkt)


def lake_year_files_pre2024(lake_1d_dir: Path | str) -> list[Path]:
    """Year files ``YYYY.parquet`` with ``YYYY <= 2023``; later years are never opened."""
    root = refuse_sealed_path(lake_1d_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"missing daily lake directory: {root}")
    files: list[Path] = []
    for p in sorted(root.glob("*.parquet")):
        if SEALED_NAME_TOKEN in p.name:
            continue
        if len(p.stem) == 4 and p.stem.isdigit() and int(p.stem) <= LAST_LAKE_YEAR:
            files.append(p)
    return files


def _column_numpy(tbl: pa.Table, name: str) -> np.ndarray:
    return tbl.column(name).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)


def _index_in(column: pa.ChunkedArray, values: Sequence[str]) -> np.ndarray:
    idx = pc.index_in(column, value_set=pa.array(list(values), type=column.type))
    return pc.fill_null(idx, -1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def load_lake_daily_panel(
    lake_1d_dir: Path | str,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pivot the daily lake onto the master ``[T, N]`` grid (NaN where there is no bar).

    ``open/high/low/close/volume`` are the audited adjusted daily values. ``vwap`` is the real
    regular-hours VWAP rescaled to the adjusted basis (``raw_rth_vwap * close / raw_rth_close``)
    where the intraday tape exists, NaN elsewhere.
    """
    se = _validate_sessions(session_epochs)
    files = lake_year_files_pre2024(lake_1d_dir)
    if not files:
        raise FileNotFoundError(f"no pre-2024 year files in {lake_1d_dir}")
    tick = [str(t) for t in tickers]
    n_t, n_a = int(se.size), len(tick)
    session_dates = [epoch_day_to_iso(int(d)) for d in se]
    panel = {name: np.full((n_t, n_a), np.nan, dtype=np.float64) for name in QUANT40_PANEL_FIELDS}
    filled = np.zeros((n_t, n_a), dtype=bool)
    stats: dict[str, Any] = {
        "rows_total": 0,
        "rows_used": 0,
        "rows_outside_universe": 0,
        "rows_outside_calendar": 0,
        "rows_with_intraday_vwap": 0,
        "files": {},
    }
    first_used, last_used = n_t, -1
    for path in files:
        schema_names = set(pq.read_schema(path).names)
        wanted = ["session_date", "ticker", "open", "high", "low", "close", "volume"]
        optional = ["is_post_2023_extension", "raw_rth_close", "raw_rth_vwap", "has_intraday"]
        tbl = pq.read_table(path, columns=wanted + [c for c in optional if c in schema_names])
        n_rows = int(tbl.num_rows)
        stats["files"][path.name] = {
            "rows": n_rows,
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
        stats["rows_total"] += n_rows
        if n_rows == 0:
            continue
        dates = tbl.column("session_date")
        if str(pc.max(dates).as_py())[:10] >= PRE_2024_DATE:
            raise SealViolationError(f"2024 seal violation: {path.name} holds rows >= 2024-01-01")
        if "is_post_2023_extension" in schema_names and bool(
            pc.any(tbl.column("is_post_2023_extension")).as_py()
        ):
            raise SealViolationError(f"2024 seal violation: post-2023 extension rows in {path}")
        t_idx = _index_in(dates, session_dates)
        a_idx = _index_in(tbl.column("ticker"), tick)
        in_universe = a_idx >= 0
        use = in_universe & (t_idx >= 0)
        stats["rows_outside_universe"] += int((~in_universe).sum())
        stats["rows_outside_calendar"] += int((in_universe & (t_idx < 0)).sum())
        if not bool(use.any()):
            continue
        tt, aa = t_idx[use], a_idx[use]
        if np.unique(tt * n_a + aa).size != tt.size or bool(filled[tt, aa].any()):
            raise ValueError(f"duplicate (session, ticker) rows in the daily lake: {path}")
        filled[tt, aa] = True
        close = _column_numpy(tbl, "close")[use]
        for name in ("open", "high", "low", "volume"):
            panel[name][tt, aa] = _column_numpy(tbl, name)[use]
        panel["close"][tt, aa] = close
        if {"raw_rth_close", "raw_rth_vwap", "has_intraday"} <= schema_names:
            raw_close = _column_numpy(tbl, "raw_rth_close")[use]
            raw_vwap = _column_numpy(tbl, "raw_rth_vwap")[use]
            intraday = tbl.column("has_intraday").to_numpy(zero_copy_only=False)[use].astype(bool)
            ok = (
                intraday
                & np.isfinite(raw_close)
                & np.isfinite(raw_vwap)
                & np.isfinite(close)
                & (raw_close > 0.0)
                & (raw_vwap > 0.0)
            )
            scale = np.where(ok, close / np.where(ok, raw_close, 1.0), np.nan)
            panel["vwap"][tt, aa] = np.where(ok, raw_vwap * scale, np.nan)
            stats["rows_with_intraday_vwap"] += int(ok.sum())
        stats["rows_used"] += int(tt.size)
        first_used, last_used = min(first_used, int(tt.min())), max(last_used, int(tt.max()))
    has_rows = filled.any(axis=0)
    stats["tickers_without_rows"] = [tick[j] for j in np.nonzero(~has_rows)[0].tolist()]
    stats["tickers_with_rows"] = int(has_rows.sum())
    stats["sessions_without_rows"] = int((~filled.any(axis=1)).sum())
    stats["min_session_date"] = session_dates[first_used] if last_used >= 0 else None
    stats["max_session_date"] = session_dates[last_used] if last_used >= 0 else None
    return panel, stats


# ---------------------------------------------------------------------------
# Point-in-time alignment of external daily / monthly series
# ---------------------------------------------------------------------------


def _validate_observations(
    obs_epochs: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs_epochs, dtype=np.int64)
    val = np.asarray(values, dtype=np.float64)
    if obs.shape != val.shape or obs.ndim != 1:
        raise ValueError("observation epochs and values must be 1-D arrays of equal length")
    assert_pre2024_days(obs, "external series observations")
    if obs.size > 1 and bool(np.any(np.diff(obs) <= 0)):
        raise ValueError("observation epochs must be strictly increasing")
    return obs, val


def align_daily_strictly_before(
    obs_epochs: np.ndarray,
    values: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    *,
    max_stale_days: int = 7,
) -> np.ndarray:
    """Last observation dated strictly before each session (NaN if none or too old).

    A value stamped on calendar day ``x`` is only used by sessions dated ``> x``. This is safe
    for prints published after the regular close of their own day (VIX settles at 16:15 ET,
    H.15 yields are published in the evening) and for US data read by the CN session.
    """
    obs, val = _validate_observations(obs_epochs, values)
    se = _validate_sessions(session_epochs)
    out = np.full(se.shape, np.nan, dtype=np.float64)
    if obs.size == 0 or se.size == 0:
        return out
    pos = np.searchsorted(obs, se, side="left") - 1
    ok = pos >= 0
    safe = np.where(ok, pos, 0)
    age = se - obs[safe]
    ok &= (age <= int(max_stale_days)) & np.isfinite(val[safe])
    return np.where(ok, val[safe], np.nan)


def _month_end_epoch(month_start_epochs: np.ndarray) -> np.ndarray:
    months = month_start_epochs.astype("datetime64[D]").astype("datetime64[M]")
    return (months + np.timedelta64(1, "M")).astype("datetime64[D]").astype(np.int64) - 1


def align_monthly_after_release(
    obs_epochs: np.ndarray,
    values: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    *,
    release_lag_days: int = 35,
    max_stale_days: int = 75,
) -> np.ndarray:
    """Monthly observations become usable ``release_lag_days`` after their month has ended.

    ``obs_epochs`` are reference-month dates (FRED stamps a month on its first day). The value
    is dropped once ``max_stale_days`` have passed since it became available with no newer one.
    """
    obs, val = _validate_observations(obs_epochs, values)
    se = _validate_sessions(session_epochs)
    out = np.full(se.shape, np.nan, dtype=np.float64)
    if obs.size == 0 or se.size == 0:
        return out
    available = _month_end_epoch(obs) + int(release_lag_days)
    pos = np.searchsorted(available, se, side="right") - 1
    ok = pos >= 0
    safe = np.where(ok, pos, 0)
    age = se - available[safe]
    ok &= (age <= int(max_stale_days)) & np.isfinite(val[safe])
    return np.where(ok, val[safe], np.nan)


def _raw_cache_file(cache_dir: Path | str, source_id: str) -> tuple[Path, dict[str, Any]]:
    """Locate the cached raw download of one public source by its ``source_id``."""
    root = refuse_sealed_path(cache_dir)
    for meta_path in sorted(root.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("source_id")) == source_id:
            raw_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".raw"))
            return refuse_sealed_path(raw_path), meta
    raise FileNotFoundError(f"source {source_id!r} is not in the raw cache {root}")


def load_raw_cache_series(cache_dir: Path | str, source_id: str) -> dict[str, Any]:
    """Parse one cached public download (FRED CSV or Yahoo chart JSON), sealed before 2024."""
    from mars_titan.data.external_multimodal_harvester_sota import (
        parse_fred_csv,
        parse_yahoo_chart_json,
    )

    raw_path, meta = _raw_cache_file(cache_dir, source_id)
    parser = parse_yahoo_chart_json if source_id.startswith("yf_") else parse_fred_csv
    parsed = parser(raw_path.read_bytes(), series_map={"value": "value"}, source_id=source_id)
    epochs, values, n_dropped = parsed["value"]
    obs, val = _validate_observations(epochs.astype(np.int64), values)
    return {
        "source_id": source_id,
        "obs_epochs": obs,
        "values": val,
        "url": str(meta.get("url", "")),
        "raw_file": raw_path.name,
        "raw_sha256": sha256_file(raw_path),
        "n_obs": int(obs.size),
        "min_date": epoch_day_to_iso(int(obs[0])) if obs.size else None,
        "max_date": epoch_day_to_iso(int(obs[-1])) if obs.size else None,
        "n_rows_dropped_2024_or_later": int(n_dropped),
    }


def load_raw_cache_yahoo_ohlc(cache_dir: Path | str, source_id: str) -> dict[str, Any]:
    """Unadjusted daily close / high / low of a cached Yahoo chart download.

    Bars are dated in the exchange time zone. The download must end before 2024-01-01; a later
    bar is a seal violation, not something to trim silently.
    """
    from zoneinfo import ZoneInfo

    raw_path, meta = _raw_cache_file(cache_dir, source_id)
    result = json.loads(raw_path.read_text(encoding="utf-8"))["chart"]["result"][0]
    zone = ZoneInfo(str((result.get("meta") or {}).get("exchangeTimezoneName") or "UTC"))
    days = np.asarray(
        [
            (
                datetime.datetime.fromtimestamp(int(ts), tz=zone).date() - datetime.date(1970, 1, 1)
            ).days
            for ts in result.get("timestamp") or []
        ],
        dtype=np.int64,
    )
    assert_pre2024_days(days, f"Yahoo cache {source_id}")
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    series: dict[str, DatedSeries] = {}
    for name in ("close", "high", "low"):
        raw_values = quote.get(name) or []
        values = np.asarray(
            [np.nan if v is None else float(v) for v in raw_values], dtype=np.float64
        )
        if values.shape != days.shape:
            raise ValueError(f"Yahoo cache {source_id}: {name} and timestamp lengths differ")
        ok = np.isfinite(values) & (values > 0.0)
        series[name] = DatedSeries(days[ok], values[ok])
    close = series["close"]
    return {
        "series": series,
        "provenance": {
            "source_id": source_id,
            "url": str(meta.get("url", "")),
            "raw_file": raw_path.name,
            "raw_sha256": sha256_file(raw_path),
            "n_obs": int(close.epochs.size),
            "min_date": epoch_day_to_iso(int(close.epochs[0])) if close.epochs.size else None,
            "max_date": epoch_day_to_iso(int(close.epochs[-1])) if close.epochs.size else None,
        },
    }


def _series_provenance(series: Mapping[str, Any], rule: str) -> dict[str, Any]:
    keep = (
        "source_id",
        "url",
        "raw_file",
        "raw_sha256",
        "n_obs",
        "min_date",
        "max_date",
        "n_rows_dropped_2024_or_later",
    )
    return {**{k: series[k] for k in keep}, "alignment": rule}


def build_quant40_macro(
    session_epochs: np.ndarray | Sequence[int], cache_dir: Path | str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Macro inputs of quant-40 channels 32-33, point-in-time for both US and CN sessions."""
    se = _validate_sessions(session_epochs)
    daily_rule = "last print dated strictly before the session date, at most 7 days old"
    monthly_rule = "usable 35 days after the reference month ends, at most 75 days stale"
    macro: dict[str, np.ndarray] = {}
    provenance: dict[str, Any] = {}
    for key, source_id in (
        ("yield_curve_10y2y", "fred_t10y2y"),
        ("hy_credit_spread", "fred_baa10y"),
        ("vix", "fred_vixcls"),
    ):
        series = load_raw_cache_series(cache_dir, source_id)
        macro[key] = align_daily_strictly_before(series["obs_epochs"], series["values"], se)
        provenance[key] = _series_provenance(series, daily_rule)

    dxy = load_raw_cache_series(cache_dir, "yf_dx_y_nyb")
    d_obs, d_val = dxy["obs_epochs"], dxy["values"]
    gap_ok = (np.diff(d_obs) <= 5) & (d_val[1:] > 0.0) & (d_val[:-1] > 0.0)
    d_ret = np.where(gap_ok, np.log(d_val[1:] / np.where(gap_ok, d_val[:-1], 1.0)), np.nan)
    macro["dxy_ret"] = align_daily_strictly_before(d_obs[1:], d_ret, se)
    provenance["dxy_ret"] = _series_provenance(dxy, daily_rule + "; 1-print log return")

    m2 = load_raw_cache_series(cache_dir, "fred_m2sl")
    m_obs, m_val = m2["obs_epochs"], m2["values"]
    month_id = m_obs.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    yoy = np.full(m_val.shape, np.nan)
    if m_val.size > 12:
        same_month = (month_id[12:] - month_id[:-12]) == 12
        base = np.where(same_month & (m_val[:-12] > 0.0), m_val[:-12], np.nan)
        yoy[12:] = (m_val[12:] / base - 1.0) * 100.0
    macro["m2_yoy"] = align_monthly_after_release(m_obs, yoy, se)
    provenance["m2_yoy"] = _series_provenance(m2, monthly_rule + "; 12-month % change")
    provenance["note"] = (
        "hy_credit_spread is fed with Moody's Baa minus 10Y Treasury (FRED BAA10Y); no high-yield "
        "OAS series exists in the lake. FRED series are latest-vintage values (M2SL is revised)."
    )
    return {key: macro[key] for key in QUANT40_MACRO_KEYS}, provenance


# ---------------------------------------------------------------------------
# Quant-40 block
# ---------------------------------------------------------------------------


def equal_weight_benchmark(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight index of the panel and the number of valid 1-bar returns per session.

    Its log return is the cross-sectional mean of the valid clamped 1-bar log returns, i.e. the
    market proxy the toolkit builds internally when no benchmark is given. Feeding it explicitly
    makes every time-series channel independent of how the assets are chunked.
    """
    c = np.asarray(close, dtype=np.float64)
    valid = np.isfinite(c) & (c > 1e-12) & (c < 1e15)
    pair = np.zeros_like(valid)
    pair[1:] = valid[1:] & valid[:-1]
    safe = np.where(valid, c, 1.0)
    log_ret = np.zeros_like(c)
    log_ret[1:] = np.where(pair[1:], np.log(safe[1:] / safe[:-1]), 0.0)
    log_ret = np.clip(log_ret, -2.0, 2.0)
    n_valid = pair.sum(axis=1)
    mean_ret = (log_ret * pair).sum(axis=1) / np.maximum(n_valid, 1)
    return np.exp(np.cumsum(mean_ret)), n_valid.astype(np.int64)


def mask_cells_without_bar(features: np.ndarray, mask: np.ndarray, close: np.ndarray) -> None:
    """Zero features and mask, in place, wherever the asset has no daily bar that session.

    The engine keeps trailing statistics "observed" on bars that do not exist (after a
    delisting, inside a gap, or for asset-independent macro channels). Those cells belong to no
    cross-section, so they are masked rather than stored.
    """
    absent = ~np.isfinite(close)
    if bool(absent.any()):
        features[absent] = 0.0
        mask[absent] = 0


def rebase_panel_to_first_close(
    panel: Mapping[str, np.ndarray], base: float = 100.0
) -> dict[str, np.ndarray]:
    """Rebase every asset so that its first valid close is ``base``; traded value is preserved.

    Prices (and VWAP) are divided by the asset's first valid close and multiplied by ``base``;
    volume gets the inverse factor, so price x volume is unchanged. The anchor is the first bar
    of the asset, known on every later day, so the rebased series is causal: it is the total
    return index since that bar. This removes the arbitrary level of back-adjusted prices (which
    embeds later splits and dividends) from everything the engine computes, including its
    absolute regularizers, and makes the block invariant to any constant rescaling of an asset.
    """
    close = np.asarray(panel["close"], dtype=np.float64)
    valid = np.isfinite(close) & (close > 0.0)
    first = np.argmax(valid, axis=0)
    anchor = np.where(valid.any(axis=0), close[first, np.arange(close.shape[1])], 1.0)
    out: dict[str, np.ndarray] = {}
    for name, values in panel.items():
        arr = np.asarray(values, dtype=np.float64)
        out[name] = arr * anchor / base if name == "volume" else arr / anchor * base
    return out


def trailing_relative_volume(
    volume: np.ndarray,
    window: int = RELATIVE_VOLUME_WINDOW,
    min_bars: int = RELATIVE_VOLUME_MIN_BARS,
) -> np.ndarray:
    """Volume in units of the asset's own trailing mean volume (NaN until ``min_bars`` exist).

    Back-adjusted share volume is scaled by every split that happens *later*, so its level is
    not known on the day. Dividing by a trailing mean of the same series cancels that factor:
    what is left only involves splits that had already happened, i.e. the value a trader could
    compute that day. Zero-volume bars are real observations; missing bars are skipped.
    """
    vol = np.asarray(volume, dtype=np.float64)
    ok = np.isfinite(vol) & (vol >= 0.0)
    run_sum = np.cumsum(np.where(ok, vol, 0.0), axis=0)
    run_cnt = np.cumsum(ok, axis=0, dtype=np.int64)
    win_sum, win_cnt = run_sum.copy(), run_cnt.copy()
    if vol.shape[0] > window:
        win_sum[window:] -= run_sum[:-window]
        win_cnt[window:] -= run_cnt[:-window]
    mean = win_sum / np.maximum(win_cnt, 1)
    good = ok & (win_cnt >= int(min_bars)) & (mean > 0.0)
    return np.where(good, vol / np.where(good, mean, 1.0), np.nan)


@dataclass(frozen=True)
class Quant40Inputs:
    """Engine-ready inputs of the quant-40 block for one market panel."""

    market: str
    fields: Mapping[str, np.ndarray]  # rebased open/high/low/close/volume[/vwap], each [T, N]
    relative_volume: np.ndarray  # [T, N]
    benchmark: np.ndarray  # [T] equal-weight index of the panel
    macro: Mapping[str, np.ndarray]  # each [T]

    @property
    def shape(self) -> tuple[int, int]:
        n_t, n_a = self.fields["close"].shape
        return int(n_t), int(n_a)


def prepare_quant40_inputs(
    panel: Mapping[str, np.ndarray],
    *,
    market: str,
    macro: Mapping[str, np.ndarray] | None = None,
) -> Quant40Inputs:
    """Validate a raw ``[T, N]`` panel and derive everything the engine is fed with."""
    close = np.asarray(panel["close"], dtype=np.float64)
    if close.ndim != 2:
        raise ValueError(f"panel fields must be [T, N]; got {close.shape}")
    wanted = ("open", "high", "low", "close", "volume")
    raw = {k: np.asarray(panel[k], dtype=np.float64) for k in wanted}
    if panel.get("vwap") is not None:
        raw["vwap"] = np.asarray(panel["vwap"], dtype=np.float64)
    for arr in raw.values():
        if arr.shape != close.shape:
            raise ValueError("all panel fields must share the [T, N] shape of close")
    macro_in = {k: np.asarray(v, dtype=np.float64) for k, v in (macro or {}).items()}
    for key, series in macro_in.items():
        if series.shape != (close.shape[0],):
            raise ValueError(f"macro series {key!r} must be [T]; got {series.shape}")
    fields = rebase_panel_to_first_close(raw)
    benchmark, _ = equal_weight_benchmark(fields["close"])
    return Quant40Inputs(
        market=str(market),
        fields=fields,
        relative_volume=trailing_relative_volume(fields["volume"]),
        benchmark=benchmark,
        macro=macro_in,
    )


def quant40_asset_columns(
    inputs: Quant40Inputs, cols: slice | np.ndarray, n_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """All channels of some asset columns over the first ``n_rows`` sessions (default: all).

    The cross-sectional channel returned here only sees the given columns; ``compute_quant40``
    overwrites it with ``quant40_xsec_rows``.
    """
    from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
        OBSESSIVE_QUANT_FEATURE_NAMES,
        compute_obsessive_quant_features_causal,
    )

    kyle = OBSESSIVE_QUANT_FEATURE_NAMES.index(QUANT40_RELATIVE_VOLUME_CHANNEL_NAME)
    rows = slice(0, inputs.shape[0] if n_rows is None else int(n_rows))
    fields = inputs.fields
    ohlc = [fields[k][rows, cols] for k in ("open", "high", "low", "close")]
    res = compute_obsessive_quant_features_causal(
        *ohlc,
        fields["volume"][rows, cols],
        market=inputs.market,  # type: ignore[arg-type]
        vwap=fields["vwap"][rows, cols] if "vwap" in fields else None,
        benchmark_close=inputs.benchmark[rows],
        macro_features={k: v[rows] for k, v in inputs.macro.items()} or None,
    )
    features = np.array(res.features)
    mask = res.observed_mask.astype(np.uint8)
    res = compute_obsessive_quant_features_causal(
        *ohlc,
        inputs.relative_volume[rows, cols],
        market=inputs.market,  # type: ignore[arg-type]
    )
    features[:, :, kyle] = res.features[:, :, kyle]
    mask[:, :, kyle] = res.observed_mask[:, :, kyle]
    mask_cells_without_bar(features, mask, ohlc[3])
    return features, mask


def quant40_xsec_rows(inputs: Quant40Inputs, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    """Cross-sectional channel of sessions ``[t0, t1)`` on the full cross-section."""
    from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
        OBSESSIVE_QUANT_FEATURE_NAMES,
        compute_obsessive_quant_features_causal,
    )

    xsec = OBSESSIVE_QUANT_FEATURE_NAMES.index(QUANT40_XSEC_CHANNEL_NAME)
    lo = max(0, int(t0) - 1)  # the channel reads bars t - 1 and t only
    fields = inputs.fields
    res = compute_obsessive_quant_features_causal(
        *(fields[k][lo:t1] for k in ("open", "high", "low", "close", "volume")),
        market=inputs.market,  # type: ignore[arg-type]
    )
    features = np.array(res.features[t0 - lo :, :, xsec])
    mask = res.observed_mask[t0 - lo :, :, xsec].astype(np.uint8)
    mask_cells_without_bar(features, mask, fields["close"][t0:t1])
    return features, mask


def compute_quant40(
    panel: Mapping[str, np.ndarray],
    *,
    market: str,
    macro: Mapping[str, np.ndarray] | None = None,
    asset_chunk: int = 256,
    xsec_time_chunk: int = 128,
    out_features: np.ndarray | None = None,
    out_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the 40-indicator causal engine over a full ``[T, N]`` panel with bounded memory.

    The time axis is never split for the time-series channels: assets are processed in blocks
    of ``asset_chunk`` columns over the whole history, with the equal-weight market proxy
    precomputed on the full cross-section. The only cross-sectional channel
    (``xsec_dispersion_entropy``) depends on bars ``t - 1`` and ``t`` alone, so it is computed on
    the full cross-section in time blocks with one overlap row. Neither chunk size changes a bit.

    What the engine is fed with (``prepare_quant40_inputs``):
      * every asset rebased to 100 at its first close, traded value preserved, so no channel
        sees the level of back-adjusted prices;
      * ``kyle_lambda_proxy_21``, the only channel that depends on the level of share volume,
        comes from a second call fed with ``trailing_relative_volume``;
      * cells of sessions in which the asset has no daily bar are masked.
    """
    from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
        OBSESSIVE_QUANT_FEATURE_NAMES,
    )

    n_feat = len(OBSESSIVE_QUANT_FEATURE_NAMES)
    xsec = OBSESSIVE_QUANT_FEATURE_NAMES.index(QUANT40_XSEC_CHANNEL_NAME)
    inputs = prepare_quant40_inputs(panel, market=market, macro=macro)
    n_t, n_a = inputs.shape
    shape = (n_t, n_a, n_feat)
    if out_features is None:
        out_features = np.zeros(shape, dtype=np.float32)
    if out_mask is None:
        out_mask = np.zeros(shape, dtype=np.uint8)
    if out_features.dtype != np.float32 or out_mask.dtype != np.uint8:
        raise ValueError("output buffers must be float32 (features) and uint8 (mask)")
    if out_features.shape != shape or out_mask.shape != shape:
        raise ValueError(f"output buffers must have shape {shape}")
    if n_t == 0 or n_a == 0:
        return out_features, out_mask

    a_step = max(1, int(asset_chunk))
    for a0 in range(0, n_a, a_step):
        cols = slice(a0, min(n_a, a0 + a_step))
        out_features[:, cols, :], out_mask[:, cols, :] = quant40_asset_columns(inputs, cols)
    t_step = max(1, int(xsec_time_chunk))
    for t0 in range(0, n_t, t_step):
        t1 = min(n_t, t0 + t_step)
        out_features[t0:t1, :, xsec], out_mask[t0:t1, :, xsec] = quant40_xsec_rows(inputs, t0, t1)
    return out_features, out_mask


# ---------------------------------------------------------------------------
# Block materializers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds")


def _file_info(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def _dataset_alignment(paths: BlockPaths, index: MasterIndex) -> dict[str, Any]:
    """Both equity datasets (modern A, continuous B) must share the master calendar."""
    out: dict[str, Any] = {}
    for label, root in (("dataset_a", paths.dataset_a), ("dataset_b", paths.dataset_b)):
        p = root / index.market / "matriz_entrenamiento" / f"universe_index_{index.market}.npz"
        other = load_master_index(p, index.market)
        if other.tickers != index.tickers or not np.array_equal(
            other.session_epochs, index.session_epochs
        ):
            raise ValueError(f"{label} index differs from the master index: {p}")
        out[label] = {"root": str(root), "universe_index_sha256": other.sha256}
    return out


def panel_grid_info(paths: BlockPaths, index: MasterIndex) -> dict[str, Any]:
    """Compare the canonical V13 panel grid with the master index; fail closed if they differ.

    Returns ``{"present": False, ...}`` while the grid files do not exist yet.
    """
    grid_dir = paths.panel_dir(index.market)
    se_path, tk_path = grid_dir / "session_epochs.npy", grid_dir / "tickers.json"
    if not (se_path.is_file() and tk_path.is_file()):
        return {"present": False, "dir": str(grid_dir)}
    grid_epochs = np.load(se_path, allow_pickle=False).astype(np.int64)
    grid_tickers = tuple(str(t) for t in json.loads(tk_path.read_text(encoding="utf-8")))
    if (
        grid_epochs.shape != index.session_epochs.shape
        or not np.array_equal(grid_epochs, index.session_epochs)
        or grid_tickers != index.tickers
    ):
        raise ValueError(
            f"canonical panel grid in {grid_dir} differs from the master index "
            "(sessions or ticker order)"
        )
    return {
        "present": True,
        "dir": str(grid_dir),
        "matches_block_grid": True,
        "n_sessions": int(grid_epochs.size),
        "n_tickers": len(grid_tickers),
        "session_epochs_npy_sha256": sha256_file(se_path),
        "tickers_json_sha256": sha256_file(tk_path),
    }


def restamp_block_manifest(block_dir: Path | str, paths: BlockPaths) -> dict[str, Any]:
    """Rewrite the manifest of an existing master-grid block with its sessions and ticker hash.

    The arrays are not modified: their SHA-256 must still equal the stored manifest, and the
    block is re-validated against the master index and the canonical panel grid.
    """
    root = refuse_sealed_path(block_dir)
    old = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if old.get("block") == "century_regime":
        raise ValueError("century blocks carry their own historical calendar; nothing to restamp")
    index = load_master_index(paths.master_index(str(old["market"])), str(old["market"]))
    for name, info in old["files"].items():
        if sha256_file(root / name) != info["sha256"]:
            raise ValueError(f"{root / name} changed since its manifest was written")
    extra = {k: v for k, v in old.items() if k not in MANIFEST_CORE_KEYS}
    extra["panel_grid"] = panel_grid_info(paths, index)
    return finalize_feature_block(
        root,
        feature_names=old["feature_names"],
        session_epochs=index.session_epochs,
        extra=extra,
        tickers=index.tickers,
    )


def _first_observed_dates(
    mask: np.ndarray, session_epochs: np.ndarray, names: Sequence[str]
) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for j, name in enumerate(names):
        hit = np.nonzero(mask[:, j])[0]
        out[str(name)] = epoch_day_to_iso(int(session_epochs[hit[0]])) if hit.size else None
    return out


def materialize_crypto_context(market: str, paths: BlockPaths) -> dict[str, Any]:
    """Write ``blocks/{MKT}/crypto_context`` and verify the stored v11 bridges on the way."""
    index = load_master_index(paths.master_index(market), market)
    datasets = _dataset_alignment(paths, index)
    panel = load_crypto_daily_panel(paths.crypto_daily(), paths.crypto_funding())
    bridges: dict[str, Any] = {}
    for label, root in (("dataset_a", paths.dataset_a), ("dataset_b", paths.dataset_b)):
        bridge = (
            root / index.market / "macro_y_regimenes" / "crypto_24x7_macro_bridge_pre2024.parquet"
        )
        bridges[label] = verify_bridge_parquet(bridge, index.session_epochs, panel)
    min_pairs, min_funding_pairs = 10, 3
    features, mask = compute_crypto_context(
        index.session_epochs, panel, min_pairs=min_pairs, min_funding_pairs=min_funding_pairs
    )

    # Causality on the real inputs: drop every crypto day after a cut and recompute the past.
    causality: dict[str, int] = {}
    for cut_iso in ("2016-03-15", "2019-12-31", "2022-06-17"):
        cut_day = int(iso_dates_to_epoch_days([cut_iso])[0])
        keep = cut_day - panel.first_day + 1
        if not 0 < keep < panel.n_days:
            continue
        truncated = dataclasses.replace(
            panel,
            close=panel.close[:keep],
            quote_volume=panel.quote_volume[:keep],
            source_code=panel.source_code[:keep],
            funding=panel.funding[:keep],
        )
        f_cut, m_cut = compute_crypto_context(
            index.session_epochs,
            truncated,
            min_pairs=min_pairs,
            min_funding_pairs=min_funding_pairs,
        )
        past = index.session_epochs <= cut_day + 1  # session d reads days <= d - 1
        causality[cut_iso] = int(np.sum(f_cut[past] != features[past])) + int(
            np.sum(m_cut[past] != mask[past])
        )
        if int(m_cut[~past].sum()) != 0:
            raise RuntimeError(f"crypto context carried data past its last closed day ({cut_iso})")
    if any(causality.values()):
        raise RuntimeError(f"crypto context causality self-check failed: {causality}")
    extra = {
        "block": "crypto_context",
        "market": index.market,
        "generated_utc": _utc_now(),
        "alignment": (
            "session d reads crypto UTC daily bars dated <= d - 1 only (the bar of d closes at "
            "24:00 UTC, after the US ~21:00 UTC and CN ~07:00 UTC closes); no carry-forward"
        ),
        "max_crypto_epoch_day_readable": int(index.session_epochs[-1]) - 1,
        "parameters": {
            "min_pairs": min_pairs,
            "min_funding_pairs": min_funding_pairs,
            "universe_pairs": len(panel.symbols),
            "funding_scale": 1.0e3,
        },
        "master_index": {"path": str(index.path), "sha256": index.sha256},
        "datasets_sharing_this_block": datasets,
        "panel_grid": panel_grid_info(paths, index),
        "sources": {
            "crypto_daily": _file_info(paths.crypto_daily()),
            "crypto_funding": _file_info(paths.crypto_funding()),
        },
        "crypto_panel": {
            "first_day": epoch_day_to_iso(panel.first_day),
            "last_day": epoch_day_to_iso(panel.last_day),
            "symbols": list(panel.symbols),
            "volume_sources": list(panel.sources),
        },
        "v11_bridge_verification": bridges,
        "truncated_crypto_history_vs_stored_mismatched_cells": causality,
        "first_observed_session": _first_observed_dates(
            mask, index.session_epochs, CRYPTO_CONTEXT_FEATURE_NAMES
        ),
        "notes": [
            "The 80 majors were selected as pairs alive at the end of 2023 (survivorship in the "
            "universe choice); the block is market context, not a tradable universe.",
            "Quote-volume z-scores are masked while their 30-bar window mixes the pre-Binance "
            "aggregate volume with Binance-only volume.",
        ],
    }
    return write_feature_block(
        paths.block_dir(index.market, "crypto_context"),
        features=features,
        mask=mask,
        feature_names=CRYPTO_CONTEXT_FEATURE_NAMES,
        session_epochs=index.session_epochs,
        extra=extra,
        tickers=index.tickers,
    )


def _active_coverage_by_year(
    mask: np.ndarray, active: np.ndarray, session_epochs: np.ndarray, names: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Percent of observed cells per feature and year among cells with a daily bar."""
    years = session_epochs.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    out: dict[str, dict[str, float]] = {str(name): {} for name in names}
    for year in np.unique(years).tolist():
        sel = np.nonzero(years == year)[0]
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        act = active[lo:hi]
        n_active = float(act.sum())
        observed = np.asarray(mask[lo:hi])[act].sum(axis=0, dtype=np.int64)
        for j, name in enumerate(names):
            out[str(name)][str(int(year))] = round(
                100.0 * float(observed[j]) / max(n_active, 1.0), 2
            )
    return out


def _verify_quant40(
    inputs: Quant40Inputs,
    features: np.ndarray,
    mask: np.ndarray,
    *,
    n_assets: int,
    full_panel: bool,
) -> dict[str, Any]:
    """Recompute parts of the stored block with other chunkings / truncated history."""
    from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
        OBSESSIVE_QUANT_FEATURE_NAMES,
        compute_obsessive_quant_features_causal,
    )

    n_feat = len(OBSESSIVE_QUANT_FEATURE_NAMES)
    xsec = OBSESSIVE_QUANT_FEATURE_NAMES.index(QUANT40_XSEC_CHANNEL_NAME)
    kyle = OBSESSIVE_QUANT_FEATURE_NAMES.index(QUANT40_RELATIVE_VOLUME_CHANNEL_NAME)
    ts_channels = [j for j in range(n_feat) if j != xsec]
    fields = inputs.fields
    n_t, n_a = inputs.shape
    rng = np.random.default_rng(13)
    with_rows = np.nonzero(np.isfinite(fields["close"]).any(axis=0))[0]
    cols = np.sort(rng.choice(with_rows, size=min(int(n_assets), with_rows.size), replace=False))

    def _mismatches(col_idx: np.ndarray, n_rows: int) -> int:
        got_f, got_m = quant40_asset_columns(inputs, col_idx, n_rows)
        stored_f = np.asarray(features[:n_rows, col_idx])[..., ts_channels]
        stored_m = np.asarray(mask[:n_rows, col_idx])[..., ts_channels]
        return int(np.sum(stored_f != got_f[..., ts_channels])) + int(
            np.sum(stored_m != got_m[..., ts_channels])
        )

    report: dict[str, Any] = {"assets_checked": int(cols.size)}
    report["asset_chunk_7_vs_stored_mismatched_cells"] = sum(
        _mismatches(cols[i : i + 7], n_t) for i in range(0, int(cols.size), 7)
    )
    report["truncated_history_vs_stored_mismatched_cells"] = {
        str(cut): _mismatches(cols, cut) for cut in sorted({max(2, n_t // 3), max(2, n_t - 250)})
    }
    bad_x: dict[str, int] = {}
    for t0 in sorted({1, n_t // 2, max(1, n_t - 61)}):
        t1 = min(n_t, t0 + 61)
        got_f, got_m = quant40_xsec_rows(inputs, t0, t1)
        bad_x[str(t0)] = int(np.sum(np.asarray(features[t0:t1, :, xsec]) != got_f)) + int(
            np.sum(np.asarray(mask[t0:t1, :, xsec]) != got_m)
        )
    report["xsec_time_chunk_61_vs_stored_mismatched_cells"] = bad_x

    if full_panel:  # the engine in one call with its own default market proxy (needs much RAM)
        res = compute_obsessive_quant_features_causal(
            *(fields[k] for k in ("open", "high", "low", "close", "volume")),
            market=inputs.market,  # type: ignore[arg-type]
            vwap=fields.get("vwap"),
            macro_features=dict(inputs.macro) or None,
        )
        rest = [j for j in range(n_feat) if j != kyle]
        full_f = np.array(res.features[..., rest])
        full_m = res.observed_mask[..., rest].astype(np.uint8)
        mask_cells_without_bar(full_f, full_m, fields["close"])
        stored_f = np.asarray(features)[..., rest]
        diff = np.abs(stored_f - full_f)
        report["unchunked_default_engine_vs_stored_except_relative_volume_channel"] = {
            "mismatched_feature_cells": int(np.sum(stored_f != full_f)),
            "mismatched_mask_cells": int(np.sum(np.asarray(mask)[..., rest] != full_m)),
            "max_abs_diff": float(diff.max()),
            "cells": int(diff.size),
        }
    total_bad = (
        report["asset_chunk_7_vs_stored_mismatched_cells"]
        + sum(report["truncated_history_vs_stored_mismatched_cells"].values())
        + sum(bad_x.values())
    )
    if total_bad != 0:
        raise RuntimeError(f"quant40 self-verification failed: {json.dumps(report)}")
    return report


def materialize_quant40(
    market: str,
    paths: BlockPaths,
    *,
    asset_chunk: int = 256,
    xsec_time_chunk: int = 128,
    verify_assets: int = 28,
    full_panel_check: bool = False,
) -> dict[str, Any]:
    """Write ``blocks/{MKT}/quant40`` for the full master panel of one market."""
    from mars_titan.data import obsessive_quant_financial_toolkit_v11 as toolkit

    names = toolkit.OBSESSIVE_QUANT_FEATURE_NAMES
    index = load_master_index(paths.master_index(market), market)
    datasets = _dataset_alignment(paths, index)
    _log(f"{index.market} quant40: loading the daily lake onto the master grid")
    panel, lake_stats = load_lake_daily_panel(
        paths.lake / index.market / "1d", index.session_epochs, index.tickers
    )
    macro, macro_provenance = build_quant40_macro(index.session_epochs, paths.raw_macro_cache())
    _, n_valid = equal_weight_benchmark(panel["close"])
    if int((n_valid[1:] == 0).sum()) != 0:
        raise ValueError("a session has no valid return; the explicit market proxy is not exact")

    out_dir = paths.block_dir(index.market, "quant40")
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (int(index.session_epochs.size), len(index.tickers), len(names))
    tmp_f, tmp_m = out_dir / "features.npy.tmp", out_dir / "mask.npy.tmp"
    feats = np.lib.format.open_memmap(tmp_f, mode="w+", dtype=np.float32, shape=shape)
    mask = np.lib.format.open_memmap(tmp_m, mode="w+", dtype=np.uint8, shape=shape)
    _log(f"{index.market} quant40: engine over {shape} (asset_chunk={asset_chunk})")
    t_start = time.time()
    compute_quant40(
        panel,
        market=index.market,
        macro=macro,
        asset_chunk=asset_chunk,
        xsec_time_chunk=xsec_time_chunk,
        out_features=feats,
        out_mask=mask,
    )
    engine_seconds = round(time.time() - t_start, 1)
    _log(f"{index.market} quant40: engine done in {engine_seconds}s; self-verification")
    inputs = prepare_quant40_inputs(panel, market=index.market, macro=macro)
    rebased_peak = float(
        np.nanmax(np.where(np.isfinite(panel["close"]), inputs.fields["close"], 0.0))
    )
    if not rebased_peak < 1e12:  # the engine treats prices >= 1e15 as invalid
        raise ValueError(
            f"rebased close reaches {rebased_peak:.3e}: corrupt first close of an asset"
        )
    verification = _verify_quant40(
        inputs, feats, mask, n_assets=verify_assets, full_panel=full_panel_check
    )
    del inputs
    active = np.isfinite(panel["close"])
    active_coverage = _active_coverage_by_year(mask, active, index.session_epochs, names)
    feats.flush()
    mask.flush()
    del feats, mask
    os.replace(tmp_f, out_dir / "features.npy")
    os.replace(tmp_m, out_dir / "mask.npy")

    extra = {
        "block": "quant40",
        "market": index.market,
        "generated_utc": _utc_now(),
        "engine": {
            "function": "mars_titan.data.obsessive_quant_financial_toolkit_v11."
            "compute_obsessive_quant_features_causal",
            "module_sha256": sha256_file(Path(toolkit.__file__)),
            "block_slices": {
                k: [v.start, v.stop] for k, v in toolkit.OBSESSIVE_QUANT_BLOCK_SLICES.items()
            },
            "seconds": engine_seconds,
        },
        "inputs": {
            "ohlcv": "audited adjusted daily open/high/low/close and split-adjusted volume",
            "rebasing": "every asset is rebased to 100 at its first close of the panel (volume "
            "gets the inverse factor, traded value unchanged) before the engine sees it",
            "rebased_close_peak": rebased_peak,
            "cells_without_a_daily_bar": "masked and zeroed for every channel",
            "relative_volume_channel": {
                "channel": QUANT40_RELATIVE_VOLUME_CHANNEL_NAME,
                "volume_units": "volume / trailing mean volume of the same asset",
                "window_sessions": RELATIVE_VOLUME_WINDOW,
                "min_bars": RELATIVE_VOLUME_MIN_BARS,
                "reason": "the level of back-adjusted share volume embeds later splits; every "
                "other channel is invariant to that level",
            },
            "vwap": "raw regular-hours VWAP * close / raw close where intraday exists, else the "
            "toolkit falls back to (high + low + close) / 3",
            "market_cap": None,
            "taker_buy_volume": None,
            "benchmark_close": "equal-weight index of the master universe (mean valid clamped "
            "1-bar log return), i.e. the toolkit's own default market proxy made explicit",
            "macro_features": macro_provenance,
            "crypto_derivatives": None,
        },
        "structurally_masked_channels": list(names[toolkit.CRYPTO_NATIVE_CHANNEL_START :]),
        "chunking": {
            "time_axis_split_for_time_series_channels": False,
            "asset_chunk": int(asset_chunk),
            "xsec_time_chunk": int(xsec_time_chunk),
            "xsec_channel": QUANT40_XSEC_CHANNEL_NAME,
        },
        "self_verification": verification,
        "master_index": {"path": str(index.path), "sha256": index.sha256},
        "datasets_sharing_this_block": datasets,
        "panel_grid": panel_grid_info(paths, index),
        "lake": {"dir": str(paths.lake / index.market / "1d"), **lake_stats},
        "active_cells": int(active.sum()),
        "coverage_pct_by_year_of_active_cells": active_coverage,
        "notes": [
            "Adjusted close levels embed later dividends, so dollar-volume levels (channel "
            "amihud_illiquidity_21) are point-in-time only up to that dividend factor.",
            "Macro channels use US/global series for both markets, dated strictly before the "
            "session date.",
        ],
    }
    del panel
    _log(f"{index.market} quant40: hashing and writing the manifest")
    return finalize_feature_block(
        out_dir,
        feature_names=names,
        session_epochs=index.session_epochs,
        extra=extra,
        tickers=index.tickers,
    )


def rescale_invariance_report(
    market: str,
    paths: BlockPaths,
    *,
    n_assets: int = 300,
    factor: float = 7.0,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare the stored quant-40 block with a recomputation on rescaled inputs.

    Prices (open, high, low, close, VWAP) of a random subset of assets are multiplied by
    ``factor`` and their volumes divided by it, over the whole history; traded value is
    unchanged. No channel may move beyond float rounding.
    """
    from mars_titan.data.obsessive_quant_financial_toolkit_v11 import (
        OBSESSIVE_QUANT_FEATURE_NAMES,
    )

    names = OBSESSIVE_QUANT_FEATURE_NAMES
    xsec = names.index(QUANT40_XSEC_CHANNEL_NAME)
    index = load_master_index(paths.master_index(market), market)
    panel, _ = load_lake_daily_panel(
        paths.lake / index.market / "1d", index.session_epochs, index.tickers
    )
    macro, _ = build_quant40_macro(index.session_epochs, paths.raw_macro_cache())
    block_dir = paths.block_dir(index.market, "quant40")
    stored_f = np.load(block_dir / "features.npy", mmap_mode="r")
    stored_m = np.load(block_dir / "mask.npy", mmap_mode="r")
    n_t = int(panel["close"].shape[0])
    rng = np.random.default_rng(seed)
    with_rows = np.nonzero(np.isfinite(panel["close"]).any(axis=0))[0]
    cols = np.sort(rng.choice(with_rows, size=min(int(n_assets), with_rows.size), replace=False))
    for key in ("open", "high", "low", "close", "vwap"):
        panel[key][:, cols] *= factor
    panel["volume"][:, cols] /= factor
    inputs = prepare_quant40_inputs(panel, market=index.market, macro=macro)

    max_diff = np.zeros(len(names))
    over_1e6 = np.zeros(len(names), dtype=np.int64)
    mask_bad = np.zeros(len(names), dtype=np.int64)
    observed = np.zeros(len(names), dtype=np.int64)
    for i in range(0, int(cols.size), 100):
        sub = cols[i : i + 100]
        got_f, got_m = quant40_asset_columns(inputs, sub)
        ref_f = np.asarray(stored_f[:, sub])
        ref_m = np.asarray(stored_m[:, sub])
        diff = np.abs(got_f - ref_f)
        bad = got_m != ref_m
        diff[:, :, xsec] = 0.0  # cross-sectional channel: compared on the full cross-section
        bad[:, :, xsec] = False
        max_diff = np.maximum(max_diff, diff.max(axis=(0, 1)))
        over_1e6 += (diff > 1e-6).sum(axis=(0, 1))
        mask_bad += bad.sum(axis=(0, 1))
        counted = ref_m.sum(axis=(0, 1), dtype=np.int64)
        counted[xsec] = 0
        observed += counted
    for t0 in sorted({1, n_t // 2, max(1, n_t - 61)}):
        t1 = min(n_t, t0 + 61)
        got_f, got_m = quant40_xsec_rows(inputs, t0, t1)
        diff = np.abs(got_f - np.asarray(stored_f[t0:t1, :, xsec]))
        max_diff[xsec] = max(max_diff[xsec], float(diff.max()))
        over_1e6[xsec] += int((diff > 1e-6).sum())
        mask_bad[xsec] += int(np.sum(got_m != np.asarray(stored_m[t0:t1, :, xsec])))
        observed[xsec] += int(np.asarray(stored_m[t0:t1, :, xsec]).sum(dtype=np.int64))
    return {
        "market": index.market,
        "price_factor": float(factor),
        "volume_factor": 1.0 / float(factor),
        "assets_rescaled": int(cols.size),
        "sessions": n_t,
        "channels": {
            name: {
                "max_abs_diff": float(max_diff[j]),
                "cells_over_1e-6": int(over_1e6[j]),
                "mask_mismatches": int(mask_bad[j]),
                "observed_cells_compared": int(observed[j]),
            }
            for j, name in enumerate(names)
        },
    }


# ---------------------------------------------------------------------------
# Century regime block (historical sessions that precede the modern master index)
# ---------------------------------------------------------------------------

CENTURY_CUT_DATE: dict[str, str] = {"US": "2000-01-01", "CN": "2000-01-01"}
_LEVEL_SUFFIXES: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "ret_252d",
    "vol_21d",
    "vol_63d",
    "vol_ratio_21d_252d",
    "drawdown_252d",
    "drawdown_expanding",
    "ma200_gap",
)
_US_FACTOR_SUMS: tuple[tuple[str, str, int], ...] = (
    ("smb", "us_smb_ret_21d", 21),
    ("smb", "us_smb_ret_63d", 63),
    ("hml", "us_hml_ret_21d", 21),
    ("hml", "us_hml_ret_63d", 63),
    ("mom", "us_mom_ret_21d", 21),
    ("mom", "us_mom_ret_63d", 63),
    ("st_rev", "us_st_rev_ret_21d", 21),
    ("lt_rev", "us_lt_rev_ret_63d", 63),
    ("rmw", "us_rmw_ret_63d", 63),
    ("cma", "us_cma_ret_63d", 63),
)
_CN_US_CONTEXT: tuple[str, ...] = (
    "us_mkt_ret_1d_prev",
    "us_mkt_ret_21d_prev",
    "us_mkt_vol_21d_prev",
    "us_mkt_drawdown_252d_prev",
    "us_vix_log_level_prev",
    "us_short_rate_level",
    "us_long_rate_10y_level_prev",
    "us_term_spread_10y_short_prev",
)
CENTURY_REGIME_FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    "US": (
        *(f"us_mkt_{s}" for s in _LEVEL_SUFFIXES),
        *(name for _, name, _ in _US_FACTOR_SUMS),
        "us_sp500_range_vol_21d",
        "us_nasdaq_rel_sp500_63d",
        "us_russell2000_rel_sp500_63d",
        "us_vix_log_level",
        "us_vix_chg_5d",
        "us_vix_minus_realized_vol_21d",
        "us_short_rate_level",
        "us_short_rate_chg_3m",
        "us_long_rate_10y_level",
        "us_long_rate_10y_chg_63d",
        "us_term_spread_10y_short",
        "us_curve_30y_10y",
        "us_inflation_yoy",
        "us_real_short_rate",
    ),
    "CN": (
        *(f"cn_sse_{s}" for s in _LEVEL_SUFFIXES),
        "cn_sse_range_vol_21d",
        "cn_sse_turnover_surge_21d_252d",
        "cn_szse_rel_sse_63d",
        *_CN_US_CONTEXT,
    ),
}
CENTURY_REGIME_UNITS: dict[str, str] = {
    "ret": "sum of daily log returns over the window (factor legs: sum of daily returns)",
    "vol": "sample std of daily log returns * sqrt(252); range_vol is Parkinson high/low",
    "vol_ratio": "log(vol_21d / vol_252d)",
    "drawdown": "log level minus its trailing 252-bar / since-inception maximum (<= 0)",
    "ma200_gap": "log level minus the mean log level of the last 200 bars",
    "rel": "63-bar log return of the first index minus that of the second",
    "vix": "log(VIX / 20), 5-print log change, VIX / 100 minus realized vol",
    "rate": "annual rate as a decimal (0.05 = 5%); *_chg_* are differences of that rate",
    "inflation": "12-month CPI change as a decimal; real_short_rate = short rate - inflation",
    "turnover_surge": "log(mean traded amount of 21 bars / mean of 252 bars)",
    "timing": (
        "same-day for series fixed by the session's own closing prices (index and factor "
        "returns); '*_prev' and every VIX / yield feature use the last print dated strictly "
        "before the session (<= 7 days old); monthly rates and CPI wait for their release lag"
    ),
}


# Channels whose only source stops at the historical cut (index files that end in 1999 / 2005).
# They are left out of the block by default so that no channel disappears in the modern era.
CENTURY_HISTORICAL_ONLY: dict[str, tuple[str, ...]] = {
    "US": (
        "us_sp500_range_vol_21d",
        "us_nasdaq_rel_sp500_63d",
        "us_russell2000_rel_sp500_63d",
    ),
    "CN": ("cn_sse_turnover_surge_21d_252d",),
}
US_RATE_SPLICE_DATE: str = "1990-01-02"  # first FRED constant-maturity print kept in the lake


def century_regime_feature_names(
    market: str, include_historical_only: bool = False
) -> tuple[str, ...]:
    mkt = str(market).strip().upper()
    if mkt not in CENTURY_REGIME_FEATURE_NAMES:
        raise ValueError(f"unknown market for the century regime block: {market!r}")
    names = CENTURY_REGIME_FEATURE_NAMES[mkt]
    if include_historical_only:
        return names
    return tuple(n for n in names if n not in CENTURY_HISTORICAL_ONLY[mkt])


@dataclass(frozen=True)
class DatedSeries:
    """One external series on its own calendar: strictly increasing epoch days before 2024."""

    epochs: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        epochs = np.asarray(self.epochs, dtype=np.int64)
        values = np.asarray(self.values, dtype=np.float64)
        if epochs.ndim != 1 or epochs.shape != values.shape:
            raise ValueError("series epochs and values must be 1-D arrays of equal length")
        assert_pre2024_days(epochs, "dated series")
        if epochs.size > 1 and bool(np.any(np.diff(epochs) <= 0)):
            raise ValueError("series epochs must be strictly increasing")
        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "values", values)


def read_dated_parquet(
    path: Path | str,
    date_col: str,
    value_cols: Sequence[str],
    *,
    before_iso: str,
    monthly: bool = False,
) -> dict[str, DatedSeries]:
    """Read value columns keeping only rows dated strictly before ``before_iso`` (<= 2024-01-01).

    The date filter is pushed down to the parquet reader, so later rows are never materialized.
    Monthly files (``YYYY-MM`` or ``YYYY-MM-01``) are stamped on the first day of their month.
    """
    p = refuse_sealed_path(path)
    if str(before_iso) > PRE_2024_DATE:
        raise SealViolationError(f"cut date {before_iso} is beyond the 2024 seal")
    bound = str(before_iso)[:7] if monthly else str(before_iso)
    tbl = pq.read_table(p, columns=[date_col, *value_cols], filters=[(date_col, "<", bound)])
    raw_dates = np.asarray([str(d) for d in tbl.column(date_col).to_pylist()])
    if monthly and raw_dates.size:
        raw_dates = np.char.add(raw_dates.astype("U7"), "-01")
    epochs = iso_dates_to_epoch_days(raw_dates)
    assert_pre2024_days(epochs, f"external source {p.name}")
    order = np.argsort(epochs, kind="stable")
    out: dict[str, DatedSeries] = {}
    for col in value_cols:
        values = _column_numpy(tbl, col)[order]
        ok = np.isfinite(values)
        out[col] = DatedSeries(epochs[order][ok], values[ok])
    return out


def load_century_sessions(pt_path: Path | str, market: str) -> np.ndarray:
    """Epoch days of the historical sessions stored in ``century_pre2000_sessions_{MKT}.pt``."""
    import gc

    import torch

    p = refuse_sealed_path(pt_path)
    mkt = str(market).strip().upper()
    default_cut = CENTURY_CUT_DATE[mkt]
    payload = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    try:
        if str(payload.get("market", "")).strip().upper() != mkt:
            raise ValueError(f"market mismatch in {p}: {payload.get('market')!r} != {mkt!r}")
        raw_cut = payload.get("cut_date")
        cut = str(raw_cut)[:10] if raw_cut else default_cut
        dates = [str(s["date"])[:10] for s in payload["sessions"]]
        day_ints = [s.get("day_int") for s in payload["sessions"]]
    finally:
        del payload
        gc.collect()
    if cut >= PRE_2024_DATE:
        raise SealViolationError(f"cut_date={cut!r} is on or after {PRE_2024_DATE} in {p}")
    if any(d >= cut or d >= PRE_2024_DATE for d in dates):
        raise SealViolationError(f"historical session on or after the {cut} cut in {p}")
    epochs = _validate_sessions(iso_dates_to_epoch_days(np.asarray(dates)))
    stored = np.asarray([e if d is None else int(d) for d, e in zip(day_ints, epochs, strict=True)])
    if not np.array_equal(stored, epochs):
        raise ValueError(f"day_int and date disagree in {p}")
    return epochs


def _trailing(x: np.ndarray, window: int, how: str) -> np.ndarray:
    """Trailing statistic over full windows only (NaN until ``window`` finite values exist)."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.size < window:
        return out
    win = np.ascontiguousarray(sliding_window_view(x, window))
    full = np.isfinite(win).all(axis=1)
    safe = np.where(full[:, None], win, 0.0)
    if how == "sum":
        red = safe.sum(axis=1)
    elif how == "mean":
        red = safe.mean(axis=1)
    elif how == "std":
        red = safe.std(axis=1, ddof=1)
    elif how == "max":
        red = safe.max(axis=1)
    elif how == "rms":
        red = np.sqrt((safe * safe).mean(axis=1))
    else:
        raise ValueError(f"unknown trailing statistic: {how}")
    out[window - 1 :] = np.where(full, red, np.nan)
    return out


def _lag_diff(x: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.size > lag:
        out[lag:] = x[lag:] - x[:-lag]
    return out


def _level_features(
    prefix: str, epochs: np.ndarray, log_ret: np.ndarray, log_level: np.ndarray
) -> dict[str, DatedSeries]:
    vol21 = _trailing(log_ret, 21, "std") * np.sqrt(252.0)
    vol252 = _trailing(log_ret, 252, "std") * np.sqrt(252.0)
    ratio_ok = np.isfinite(vol21) & np.isfinite(vol252) & (vol21 > 0.0) & (vol252 > 0.0)
    feats = {
        "ret_1d": log_ret,
        "ret_5d": _trailing(log_ret, 5, "sum"),
        "ret_21d": _trailing(log_ret, 21, "sum"),
        "ret_63d": _trailing(log_ret, 63, "sum"),
        "ret_252d": _trailing(log_ret, 252, "sum"),
        "vol_21d": vol21,
        "vol_63d": _trailing(log_ret, 63, "std") * np.sqrt(252.0),
        "vol_ratio_21d_252d": np.where(
            ratio_ok,
            np.log(np.where(ratio_ok, vol21, 1.0) / np.where(ratio_ok, vol252, 1.0)),
            np.nan,
        ),
        "drawdown_252d": log_level - _trailing(log_level, 252, "max"),
        "drawdown_expanding": log_level - np.maximum.accumulate(log_level),
        "ma200_gap": log_level - _trailing(log_level, 200, "mean"),
    }
    return {f"{prefix}_{name}": DatedSeries(epochs, values) for name, values in feats.items()}


def _paired(
    a: DatedSeries | None, b: DatedSeries | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if a is None or b is None:
        return None
    common, ia, ib = np.intersect1d(a.epochs, b.epochs, assume_unique=True, return_indices=True)
    return common, a.values[ia], b.values[ib]


def _close_log_level(series: DatedSeries | None) -> DatedSeries | None:
    if series is None:
        return None
    ok = np.isfinite(series.values) & (series.values > 0.0)
    return DatedSeries(series.epochs[ok], np.log(series.values[ok]))


def _parkinson_21(high: DatedSeries | None, low: DatedSeries | None) -> DatedSeries | None:
    pair = _paired(high, low)
    if pair is None:
        return None
    epochs, hi, lo = pair
    ok = np.isfinite(hi) & np.isfinite(lo) & (lo > 0.0) & (hi > lo)
    log_range = np.where(ok, np.log(np.where(ok, hi, 1.0) / np.where(ok, lo, 1.0)), np.nan)
    scale = np.sqrt(252.0 / (4.0 * np.log(2.0)))
    return DatedSeries(epochs, _trailing(log_range, 21, "rms") * scale)


def _month_ids(epochs: np.ndarray) -> np.ndarray:
    return epochs.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)


def _same_month_value(
    monthly: DatedSeries, values: np.ndarray, session_epochs: np.ndarray
) -> np.ndarray:
    """Value of the month that contains each session (known from the first day of the month)."""
    ids = _month_ids(monthly.epochs)
    want = _month_ids(session_epochs)
    pos = np.clip(np.searchsorted(ids, want), 0, max(ids.size - 1, 0))
    if ids.size == 0:
        return np.full(session_epochs.shape, np.nan)
    return np.where(ids[pos] == want, values[pos], np.nan)


def _monthly_change(monthly: DatedSeries, months: int) -> np.ndarray:
    ids = _month_ids(monthly.epochs)
    out = np.full(monthly.values.shape, np.nan)
    if ids.size > months:
        ok = (ids[months:] - ids[:-months]) == months
        out[months:] = np.where(ok, monthly.values[months:] - monthly.values[:-months], np.nan)
    return out


def _align_exact(series: DatedSeries, session_epochs: np.ndarray) -> np.ndarray:
    if series.epochs.size == 0:
        return np.full(session_epochs.shape, np.nan)
    pos = np.clip(np.searchsorted(series.epochs, session_epochs), 0, series.epochs.size - 1)
    return np.where(series.epochs[pos] == session_epochs, series.values[pos], np.nan)


def compute_century_regime(
    market: str,
    session_epochs: np.ndarray | Sequence[int],
    sources: Mapping[str, DatedSeries],
    *,
    include_historical_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal regime features ``[T, K]`` (float32) and mask (uint8) for historical sessions.

    Every statistic is trailing on the source's own calendar and needs a full window. Index
    and factor returns of the session's own market are read on the session date (they are fixed
    by that day's closing prices); VIX and yields, and every US series read by a CN session,
    are read from the last print dated strictly before the session.
    """
    names = century_regime_feature_names(market, include_historical_only)
    mkt = str(market).strip().upper()
    se = _validate_sessions(session_epochs)
    cols: dict[str, np.ndarray] = {}

    def before(series: DatedSeries | None) -> np.ndarray:
        if series is None:
            return np.full(se.shape, np.nan)
        return align_daily_strictly_before(series.epochs, series.values, se, max_stale_days=7)

    def exact(series: DatedSeries | None) -> np.ndarray:
        return np.full(se.shape, np.nan) if series is None else _align_exact(series, se)

    us_daily = exact if mkt == "US" else before
    us_suffix = "" if mkt == "US" else "_prev"

    # US equity market: Fama-French market return (excess + bill), 1926 onwards.
    us_market: dict[str, DatedSeries] = {}
    pair = _paired(sources.get("mkt_excess"), sources.get("rf_daily"))
    if pair is not None:
        epochs, excess, bill = pair
        total = excess + bill
        ok = np.isfinite(total) & (total > -1.0)
        log_ret = np.log1p(total[ok])
        us_market = _level_features("us_mkt", epochs[ok], log_ret, np.cumsum(log_ret))
    for name, series in us_market.items():
        cols[f"{name}{us_suffix}"] = us_daily(series)

    # Short rate: monthly one-month bill return, known from the first day of its month.
    rf_monthly = sources.get("rf_monthly")
    short = np.full(se.shape, np.nan)
    if rf_monthly is not None:
        short = _same_month_value(rf_monthly, rf_monthly.values * 12.0, se)
        cols["us_short_rate_chg_3m"] = _same_month_value(
            rf_monthly, _monthly_change(rf_monthly, 3) * 12.0, se
        )
    cols["us_short_rate_level"] = short

    # VIX and yields are printed after the cash close: previous print for every market.
    vix = sources.get("vix")
    vix_level = np.full(se.shape, np.nan)
    if vix is not None:
        ok = np.isfinite(vix.values) & (vix.values > 0.0)
        vix_pos = DatedSeries(vix.epochs[ok], vix.values[ok])
        vix_level = before(vix_pos)
        cols[f"us_vix_log_level{us_suffix}"] = np.log(vix_level / 20.0)
        cols["us_vix_chg_5d"] = before(
            DatedSeries(vix_pos.epochs, _lag_diff(np.log(vix_pos.values), 5))
        )
    long_daily = sources.get("long_rate_10y")
    long_level = before(
        None if long_daily is None else DatedSeries(long_daily.epochs, long_daily.values / 100.0)
    )
    long_chg = before(
        None
        if long_daily is None
        else DatedSeries(long_daily.epochs, _lag_diff(long_daily.values, 63) / 100.0)
    )
    long_monthly = sources.get("long_rate_10y_monthly")
    if long_monthly is not None:  # monthly average of the 10-year yield before daily prints exist
        m_level = align_monthly_after_release(
            long_monthly.epochs,
            long_monthly.values / 100.0,
            se,
            release_lag_days=7,
            max_stale_days=45,
        )
        m_chg = align_monthly_after_release(
            long_monthly.epochs,
            _monthly_change(long_monthly, 3) / 100.0,
            se,
            release_lag_days=7,
            max_stale_days=45,
        )
        long_level = np.where(np.isfinite(long_level), long_level, m_level)
        long_chg = np.where(np.isfinite(long_chg), long_chg, m_chg)
    cols[f"us_long_rate_10y_level{us_suffix}"] = long_level
    cols["us_long_rate_10y_chg_63d"] = long_chg
    cols[f"us_term_spread_10y_short{us_suffix}"] = long_level - short

    if mkt == "US":
        for key, name, window in _US_FACTOR_SUMS:
            leg = sources.get(key)
            if leg is not None:
                cols[name] = exact(DatedSeries(leg.epochs, _trailing(leg.values, window, "sum")))
        cols["us_sp500_range_vol_21d"] = exact(
            _parkinson_21(sources.get("sp500_high"), sources.get("sp500_low"))
        )
        sp500 = _close_log_level(sources.get("sp500_close"))
        sp500_63 = exact(
            None if sp500 is None else DatedSeries(sp500.epochs, _lag_diff(sp500.values, 63))
        )
        for key, name in (
            ("nasdaq_close", "us_nasdaq_rel_sp500_63d"),
            ("russell2000_close", "us_russell2000_rel_sp500_63d"),
        ):
            other = _close_log_level(sources.get(key))
            if other is not None:
                cols[name] = (
                    exact(DatedSeries(other.epochs, _lag_diff(other.values, 63))) - sp500_63
                )
        cols["us_vix_minus_realized_vol_21d"] = vix_level / 100.0 - cols.get(
            "us_mkt_vol_21d", np.full(se.shape, np.nan)
        )
        pair30 = _paired(sources.get("long_rate_30y"), long_daily)
        if pair30 is not None:
            cols["us_curve_30y_10y"] = before(
                DatedSeries(pair30[0], (pair30[1] - pair30[2]) / 100.0)
            )
        cpi = sources.get("cpi_monthly")
        if cpi is not None:
            ids = _month_ids(cpi.epochs)
            yoy = np.full(cpi.values.shape, np.nan)
            if ids.size > 12:
                ok12 = ((ids[12:] - ids[:-12]) == 12) & (cpi.values[:-12] > 0.0)
                yoy[12:] = np.where(
                    ok12, cpi.values[12:] / np.where(ok12, cpi.values[:-12], 1.0) - 1.0, np.nan
                )
            inflation = align_monthly_after_release(
                cpi.epochs, yoy, se, release_lag_days=45, max_stale_days=75
            )
            cols["us_inflation_yoy"] = inflation
            cols["us_real_short_rate"] = short - inflation
    else:
        sse = _close_log_level(sources.get("sse_close"))
        if sse is not None:
            log_ret = np.full(sse.values.shape, np.nan)
            log_ret[1:] = np.diff(sse.values)
            for name, series in _level_features("cn_sse", sse.epochs, log_ret, sse.values).items():
                cols[name] = exact(series)
        cols["cn_sse_range_vol_21d"] = exact(
            _parkinson_21(sources.get("sse_high"), sources.get("sse_low"))
        )
        amount = sources.get("sse_amount")
        if amount is not None:
            pos = np.where(
                np.isfinite(amount.values) & (amount.values > 0.0), amount.values, np.nan
            )
            short_mean, long_mean = _trailing(pos, 21, "mean"), _trailing(pos, 252, "mean")
            ok = np.isfinite(short_mean) & np.isfinite(long_mean)
            surge = np.where(
                ok, np.log(np.where(ok, short_mean, 1.0) / np.where(ok, long_mean, 1.0)), np.nan
            )
            cols["cn_sse_turnover_surge_21d_252d"] = exact(DatedSeries(amount.epochs, surge))
        szse = _close_log_level(sources.get("szse_close"))
        if sse is not None and szse is not None:
            cols["cn_szse_rel_sse_63d"] = exact(
                DatedSeries(szse.epochs, _lag_diff(szse.values, 63))
            ) - exact(DatedSeries(sse.epochs, _lag_diff(sse.values, 63)))

    values = np.full((se.size, len(names)), np.nan, dtype=np.float64)
    for j, name in enumerate(names):
        if name in cols:
            values[:, j] = cols[name]
    mask = np.isfinite(values)
    return np.where(mask, values, 0.0).astype(np.float32), mask.astype(np.uint8)


def splice_series(
    early: DatedSeries, late: DatedSeries, switch_day: int
) -> tuple[DatedSeries, dict[str, Any]]:
    """Use ``early`` strictly before ``switch_day`` and ``late`` from that day on.

    The switch day is a fixed date, never derived from the data, so truncating either source
    cannot move it. The report compares both sources on the days they share.
    """
    keep_early = early.epochs < switch_day
    keep_late = late.epochs >= switch_day
    merged = DatedSeries(
        np.concatenate([early.epochs[keep_early], late.epochs[keep_late]]),
        np.concatenate([early.values[keep_early], late.values[keep_late]]),
    )
    _, ie, il = np.intersect1d(early.epochs, late.epochs, assume_unique=True, return_indices=True)
    a, b = early.values[ie], late.values[il]
    ok = np.isfinite(a) & np.isfinite(b)
    report: dict[str, Any] = {
        "switch_date": epoch_day_to_iso(int(switch_day)),
        "overlap_days": int(ok.sum()),
        "overlap_median_abs_diff": None,
        "overlap_max_abs_diff": None,
        "overlap_median_rel_diff": None,
    }
    if bool(ok.any()):
        diff = np.abs(a[ok] - b[ok])
        report["overlap_median_abs_diff"] = float(np.median(diff))
        report["overlap_max_abs_diff"] = float(diff.max())
        report["overlap_median_rel_diff"] = float(
            np.median(diff / np.maximum(np.abs(b[ok]), 1e-12))
        )
    return merged, report


def century_calendar(
    market: str,
    sources: Mapping[str, DatedSeries],
    modern_sessions: np.ndarray | Sequence[int] | None = None,
) -> np.ndarray:
    """Calendar of the continuous arm: historical trading days, then the modern master grid.

    Before the historical cut the days are those of the market's reference series (US: the
    Fama-French daily file, i.e. every NYSE session since 1926-07-01 with its Saturday sessions;
    CN: the Shanghai composite). From the cut on the calendar is exactly ``modern_sessions``.
    """
    mkt = str(market).strip().upper()
    key = {"US": "mkt_excess", "CN": "sse_close"}.get(mkt)
    if key is None:
        raise ValueError(f"unknown market for the century regime block: {market!r}")
    cut_day = int(iso_dates_to_epoch_days([CENTURY_CUT_DATE[mkt]])[0])
    reference = sources[key].epochs
    historical = reference[reference < cut_day]
    if modern_sessions is None:
        return _validate_sessions(historical)
    modern = _validate_sessions(modern_sessions)
    if modern.size and int(modern[0]) < cut_day:
        raise ValueError(f"modern sessions must start on or after the {CENTURY_CUT_DATE[mkt]} cut")
    return _validate_sessions(np.concatenate([historical, modern]))


def require_sessions_in_calendar(sessions: np.ndarray, calendar: np.ndarray, label: str) -> None:
    missing = np.setdiff1d(np.asarray(sessions, dtype=np.int64), calendar)
    if missing.size:
        raise ValueError(
            f"{missing.size} sessions of {label} are not in the century calendar "
            f"(first: {epoch_day_to_iso(int(missing[0]))})"
        )


def _provenance(series: DatedSeries, **fields: Any) -> dict[str, Any]:
    return {
        **fields,
        "n_obs": int(series.epochs.size),
        "min_date": epoch_day_to_iso(int(series.epochs[0])) if series.epochs.size else None,
        "max_date": epoch_day_to_iso(int(series.epochs[-1])) if series.epochs.size else None,
    }


def load_century_sources(
    paths: BlockPaths, market: str
) -> tuple[dict[str, DatedSeries], dict[str, Any]]:
    """Read the public index / factor / rate series for the whole continuous history (< 2024).

    Files that run past 2023 are filtered while reading. Where the historical file of a series
    stops and a later download of the same series exists, both are spliced on a fixed date and
    their overlap is reported; series with no later source simply end (masked afterwards).
    """
    mkt = str(market).strip().upper()
    if mkt not in CENTURY_CUT_DATE:
        raise ValueError(f"unknown market for the century regime block: {market!r}")
    us_root = paths.lake / "century_pre2000" / "US"
    kf = us_root / "crsp_portfolios_1926"
    idx = us_root / "century_indices_1927"
    fred = us_root / "century_macro_1871"
    plan: list[tuple[Path, str, dict[str, str], bool]] = [
        (kf / "ff3_daily_1926.parquet", "date", {"Mkt-RF": "mkt_excess", "RF": "rf_daily"}, False),
        (kf / "ff3_monthly_1926.parquet", "date", {"RF": "rf_monthly"}, True),
        (fred / "fred_DGS10.parquet", "date", {"value": "dgs10"}, False),
    ]
    if mkt == "US":
        plan[0][2].update({"SMB": "smb", "HML": "hml"})
        plan += [
            (kf / "mom_daily_1926.parquet", "date", {"Mom": "mom"}, False),
            (kf / "st_rev_daily_1926.parquet", "date", {"ST_Rev": "st_rev"}, False),
            (kf / "lt_rev_daily_1930.parquet", "date", {"LT_Rev": "lt_rev"}, False),
            (kf / "ff5_daily_1963.parquet", "date", {"RMW": "rmw", "CMA": "cma"}, False),
            (
                idx / "SP500.parquet",
                "session_date",
                {"close": "sp500_close", "high": "sp500_high", "low": "sp500_low"},
                False,
            ),
            (idx / "NASDAQ.parquet", "session_date", {"close": "nasdaq_close"}, False),
            (idx / "RUT_2000.parquet", "session_date", {"close": "russell2000_close"}, False),
            (idx / "TNX_10Y.parquet", "session_date", {"close": "tnx"}, False),
            (idx / "TYX_30Y.parquet", "session_date", {"close": "tyx"}, False),
            (fred / "fred_GS10.parquet", "date", {"value": "long_rate_10y_monthly"}, True),
            (fred / "fred_CPIAUCSL.parquet", "date", {"value": "cpi_monthly"}, True),
        ]
    else:
        cn_idx = paths.lake / "century_pre2000" / "CN" / "century_indices_1990"
        plan += [
            (
                cn_idx / "SSE_COMP.parquet",
                "session_date",
                {
                    "raw_close": "early:sse_close",
                    "raw_high": "early:sse_high",
                    "raw_low": "early:sse_low",
                    "amount": "sse_amount",
                },
                False,
            ),
            (
                cn_idx / "SZSE_COMP.parquet",
                "session_date",
                {"raw_close": "early:szse_close"},
                False,
            ),
        ]
    loaded: dict[str, DatedSeries] = {}
    provenance: dict[str, Any] = {}
    for path, date_col, mapping, monthly in plan:
        got = read_dated_parquet(
            path, date_col, list(mapping), before_iso=PRE_2024_DATE, monthly=monthly
        )
        digest = sha256_file(path)
        for col, key in mapping.items():
            loaded[key] = got[col]
            provenance[key] = _provenance(got[col], file=str(path), column=col, sha256=digest)

    cache = paths.raw_macro_cache()
    vix = load_raw_cache_series(cache, "fred_vixcls")
    loaded["vix"] = DatedSeries(vix["obs_epochs"], vix["values"])
    provenance["vix"] = _provenance(
        loaded["vix"], source_id="fred_vixcls", file=vix["raw_file"], sha256=vix["raw_sha256"]
    )

    sources = {k: v for k, v in loaded.items() if ":" not in k and k not in ("dgs10", "tnx", "tyx")}
    if mkt == "US":
        switch = int(iso_dates_to_epoch_days([US_RATE_SPLICE_DATE])[0])
        dgs30 = load_raw_cache_series(cache, "fred_dgs30")
        late30 = DatedSeries(dgs30["obs_epochs"], dgs30["values"])
        provenance["dgs30"] = _provenance(
            late30, source_id="fred_dgs30", file=dgs30["raw_file"], sha256=dgs30["raw_sha256"]
        )
        sources["long_rate_10y"], rep10 = splice_series(loaded["tnx"], loaded["dgs10"], switch)
        sources["long_rate_30y"], rep30 = splice_series(loaded["tyx"], late30, switch)
        provenance["long_rate_10y"] = {"early": "tnx", "late": "dgs10", "splice": rep10}
        provenance["long_rate_30y"] = {"early": "tyx", "late": "dgs30", "splice": rep30}
    else:
        switch = int(iso_dates_to_epoch_days([CENTURY_CUT_DATE[mkt]])[0])
        sources["long_rate_10y"] = loaded["dgs10"]
        for source_id, pairs in (
            ("yf_000001_ss", (("close", "sse_close"), ("high", "sse_high"), ("low", "sse_low"))),
            ("yf_399001_sz", (("close", "szse_close"),)),
        ):
            late = load_raw_cache_yahoo_ohlc(cache, source_id)
            provenance[source_id] = late["provenance"]
            for field_name, key in pairs:
                sources[key], report = splice_series(
                    loaded[f"early:{key}"], late["series"][field_name], switch
                )
                provenance[key] = {"early": f"early:{key}", "late": source_id, "splice": report}
    return sources, provenance


def materialize_century_regime(market: str, paths: BlockPaths) -> dict[str, Any]:
    """Write ``blocks/{MKT}/century_regime`` on the full calendar of the continuous arm.

    Rows are the historical trading days before the cut followed by every session of the modern
    master grid, so no channel of the block stops at the cut. The session lists of the century
    files found are read to prove that each of their sessions has a row.
    """
    mkt = str(market).strip().upper()
    names = century_regime_feature_names(mkt)
    index = load_modern_grid_index(paths, mkt)
    sources, provenance = load_century_sources(paths, mkt)
    sessions = century_calendar(mkt, sources, index.session_epochs)
    features, mask = compute_century_regime(mkt, sessions, sources)
    cut_day = int(iso_dates_to_epoch_days([CENTURY_CUT_DATE[mkt]])[0])
    n_historical = int((sessions < cut_day).sum())
    if not np.array_equal(sessions[n_historical:], index.session_epochs):
        raise RuntimeError("the modern part of the century calendar is not the master grid")

    # Causality on the real inputs: keep only what existed on a given day and recompute.
    checks: dict[str, int] = {}
    as_of_dates = {
        "US": ("1962-06-29", "1989-12-29", "1999-12-31", "2008-10-10", "2020-03-16"),
        "CN": ("1996-12-16", "1999-12-30", "2000-01-04", "2015-07-08", "2020-02-03"),
    }[mkt]
    for iso in as_of_dates:
        as_of = int(iso_dates_to_epoch_days([iso])[0])
        truncated = {
            key: DatedSeries(s.epochs[s.epochs <= as_of], s.values[s.epochs <= as_of])
            for key, s in sources.items()
        }
        past = sessions <= as_of
        f_cut, m_cut = compute_century_regime(mkt, sessions[past], truncated)
        checks[iso] = int(np.sum(f_cut != features[past])) + int(np.sum(m_cut != mask[past]))
    if any(checks.values()):
        raise RuntimeError(f"century regime causality self-check failed: {checks}")

    # Session lists this block must serve: the lab reference file and any rebuilt copy in V13.
    pt_name = f"century_pre2000_sessions_{mkt}.pt"
    reference = paths.lab / "master_multimodal_dataset_v10_century" / pt_name
    candidates = [reference, *sorted((paths.out_root / "century").glob(f"*/{pt_name}"))]
    covered: dict[str, Any] = {}
    for pt_path in candidates:
        _log(f"{mkt} century_regime: checking the sessions of {pt_path}")
        listed = load_century_sessions(pt_path, mkt)
        require_sessions_in_calendar(listed, sessions, str(pt_path))
        rows = np.searchsorted(sessions, listed)
        covered[str(pt_path)] = {
            "sha256": sha256_file(pt_path),
            "n_sessions": int(listed.size),
            "first_session": epoch_day_to_iso(int(listed[0])),
            "last_session": epoch_day_to_iso(int(listed[-1])),
            "all_in_block_calendar": True,
            "observed_fraction_on_these_sessions": round(float(mask[rows].mean()), 6),
        }

    modern_mask = mask[n_historical:]
    out_dir = paths.block_dir(mkt, "century_regime")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "session_epochs.npy", sessions, allow_pickle=False)
    extra = {
        "block": "century_regime",
        "market": mkt,
        "generated_utc": _utc_now(),
        "historical_cut_date": CENTURY_CUT_DATE[mkt],
        "grid": {
            "kind": "continuous_calendar",
            "rule": "historical trading days before the cut (US: Fama-French daily dates; CN: "
            "Shanghai composite dates) followed by the modern master grid; look rows up by "
            "epoch day",
            "n_historical_days": n_historical,
            "n_modern_sessions": int(index.session_epochs.size),
            "modern_part_is_master_grid": True,
            "modern_session_epochs_sha256": hashlib.sha256(
                index.session_epochs.astype("<i8").tobytes()
            ).hexdigest(),
        },
        "master_index": {"path": str(index.path), "sha256": index.sha256},
        "panel_grid": panel_grid_info(paths, index),
        "session_lists_covered": covered,
        "session_epochs_file": {
            "name": "session_epochs.npy",
            "dtype": "int64",
            "sha256": sha256_file(out_dir / "session_epochs.npy"),
        },
        "sources": provenance,
        "units_and_timing": CENTURY_REGIME_UNITS,
        "first_observed_session": _first_observed_dates(mask, sessions, names),
        "observed_fraction_modern_sessions": {
            str(name): round(float(modern_mask[:, j].mean()), 6) for j, name in enumerate(names)
        },
        "historical_only_channels_left_out": list(CENTURY_HISTORICAL_ONLY[mkt]),
        "as_of_recomputation_vs_stored_mismatched_cells": checks,
        "not_duplicated_from_v10_century_panel": [
            "century_shiller_cape_z",
            "century_credit_spread_baa_aaa_z",
            "v10 policy / EPU / GPR / EMV z-scores",
            "v10 Kenneth French 49-industry dispersion and spread",
        ],
        "notes": [
            "Kenneth French factors and FRED series are current-vintage files (later revisions "
            "of the same history are embedded).",
            "The 1990s VIX is the CBOE series back-calculated with the 2003 methodology.",
            "NBER recession flags and Shiller's interpolated earnings / dividends are left out "
            "because they are not point-in-time.",
            "Channels fed only by index files that stop at the cut are left out (see "
            "historical_only_channels_left_out); the remaining ones use the same definition "
            "on both sides of the cut.",
        ],
    }
    return write_feature_block(
        out_dir,
        features=features,
        mask=mask,
        feature_names=names,
        session_epochs=sessions,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _summary(manifest: Mapping[str, Any]) -> str:
    files = manifest["files"]
    parts = [
        f"{name}: {info['bytes']} bytes sha256={info['sha256']}" for name, info in files.items()
    ]
    return f"{manifest['block']} {manifest['market']} shape={manifest['shape']} | " + " | ".join(
        parts
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--block",
        choices=("crypto_context", "quant40", "century_regime", "all", "restamp", "rescale_check"),
        default="all",
        help="'restamp' rewrites the manifests of existing master-grid blocks (no recompute); "
        "'rescale_check' compares the stored quant40 block with a recomputation in which the "
        "prices of some assets are multiplied by 7 and their volumes divided by 7",
    )
    parser.add_argument("--markets", nargs="+", default=["US", "CN"], choices=("US", "CN"))
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--asset-chunk", type=int, default=256)
    parser.add_argument("--xsec-time-chunk", type=int, default=128)
    parser.add_argument("--verify-assets", type=int, default=28)
    parser.add_argument(
        "--full-panel-check",
        action="store_true",
        help="also run the unchunked engine on the whole panel and compare (needs much RAM)",
    )
    args = parser.parse_args(argv)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    paths = BlockPaths() if args.out_root is None else BlockPaths(out_root=args.out_root)
    blocks = (
        ("crypto_context", "quant40", "century_regime") if args.block == "all" else (args.block,)
    )
    for market in args.markets:
        if args.block == "rescale_check":
            import torch

            torch.set_num_threads(max(1, min(6, int(args.threads))))
            report = rescale_invariance_report(market, paths, n_assets=args.verify_assets * 10)
            head = {k: v for k, v in report.items() if k != "channels"}
            _log(f"rescale check {json.dumps(head)}")
            for name, row in report["channels"].items():
                print(f"  {name:34s} {json.dumps(row)}", flush=True)
            continue
        if args.block == "restamp":
            for name in ("crypto_context", "quant40"):
                block_dir = paths.block_dir(market, name)
                if (block_dir / "manifest.json").is_file():
                    _log(_summary(restamp_block_manifest(block_dir, paths)))
            continue
        for block in blocks:
            if block == "crypto_context":
                manifest = materialize_crypto_context(market, paths)
            elif block == "quant40":
                import torch

                torch.set_num_threads(max(1, min(6, int(args.threads))))
                manifest = materialize_quant40(
                    market,
                    paths,
                    asset_chunk=args.asset_chunk,
                    xsec_time_chunk=args.xsec_time_chunk,
                    verify_assets=args.verify_assets,
                    full_panel_check=args.full_panel_check,
                )
            else:
                manifest = materialize_century_regime(market, paths)
            _log(_summary(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

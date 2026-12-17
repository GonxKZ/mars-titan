"""Causal crypto 24/7 context block aligned to equity sessions (V13 launch blocks).

The block is market-wide context for the US and CN equity models; crypto assets never enter an
equity universe. For the equity session dated ``d`` only crypto daily bars of UTC day ``d - 1``
or earlier are used: the UTC daily bar of ``d`` closes at 24:00 UTC, after both the US regular
close (~21:00 UTC) and the CN close (~07:00 UTC) of ``d``. Whatever is missing is masked with an
explicit mask and stored as 0.0; nothing is filled or carried forward.

Feature groups:
  * BTC/ETH bridge columns with the exact formulas of
    ``crypto_24x7_master_lake_v11.export_crypto_macro_bridge_pre2024`` (see
    ``compute_bridge_reference``), but masked while their trailing window is partial or mixes
    two volume sources.
  * Returns accumulated since the bar used by the previous equity session (covers the Friday
    bar that the bridge's weekend impulse skips).
  * Cross-sectional aggregates over the liquid USDT majors: mean return, dispersion, breadth,
    median 14-day volatility, perpetual funding mean and dispersion, live pair counts.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "BLOCK_SCHEMA_VERSION",
    "CRYPTO_CONTEXT_FEATURE_NAMES",
    "MANIFEST_CORE_KEYS",
    "PRE_2024_EPOCH_DAY",
    "CryptoDailyPanel",
    "SealViolationError",
    "assert_pre2024_days",
    "build_crypto_daily_panel",
    "compute_bridge_reference",
    "compute_crypto_context",
    "coverage_by_year",
    "epoch_day_to_iso",
    "finalize_feature_block",
    "iso_dates_to_epoch_days",
    "load_crypto_daily_panel",
    "refuse_sealed_path",
    "sha256_file",
    "tickers_sha256",
    "verify_bridge_parquet",
    "write_feature_block",
]

PRE_2024_EPOCH_DAY: int = 19723  # 2024-01-01
SEALED_NAME_TOKEN: str = "holdout_2024"
SEALED_MODE_B_PATH_TOKENS: tuple[str, ...] = (
    "holdout_2024",
    "modeb",
    "mode_b",
    "2024plus",
    "2024_plus",
    "raw_harvest",
)
MS_PER_DAY: int = 86_400_000
BLOCK_SCHEMA_VERSION: str = "v13_feature_block_1"
MANIFEST_CORE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "feature_names",
        "shape",
        "dtype_features",
        "dtype_mask",
        "n_sessions",
        "min_session_epoch_day",
        "max_session_epoch_day",
        "min_session_date",
        "max_session_date",
        "pre2024_epoch_day_limit",
        "session_epochs_sha256",
        "session_epochs",
        "observed_fraction",
        "coverage_pct_by_year",
        "files",
        "n_tickers",
        "tickers_sha256",
        "tickers_sha256_rule",
    }
)

RET_CLIP: tuple[float, float] = (-0.8, 3.0)
GAP_RET_CLIP: tuple[float, float] = (-0.9, 5.0)
LOG_RET_CLIP: float = 2.0
VOL_WINDOW: int = 14
FUNDING_SCALE: float = 1.0e3

CRYPTO_CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "btc_preopen_ret_1d",
    "btc_weekend_impulse_ret",
    "btc_realized_vol_7d",
    "btc_quote_vol_zscore_30d",
    "eth_preopen_ret_1d",
    "eth_weekend_impulse_ret",
    "eth_realized_vol_7d",
    "eth_quote_vol_zscore_30d",
    "eth_btc_risk_on_spread",
    "btc_ret_since_prev_session",
    "eth_ret_since_prev_session",
    "mkt_ret_mean_1d",
    "mkt_ret_dispersion_1d",
    "mkt_breadth_1d",
    "mkt_median_vol_14d",
    "mkt_ret_mean_since_prev_session",
    "mkt_breadth_since_prev_session",
    "funding_mean_1d",
    "funding_dispersion_1d",
    "funding_mean_7d",
    "btc_funding_1d",
    "pairs_alive_frac",
    "pairs_funding_frac",
)

BRIDGE_PARQUET_COLUMNS: tuple[str, ...] = (
    "btc_preopen_ret_1d",
    "btc_weekend_impulse_ret",
    "btc_realized_vol_7d",
    "btc_quote_vol_zscore_30d",
    "btc_bridge_observed",
    "eth_preopen_ret_1d",
    "eth_weekend_impulse_ret",
    "eth_realized_vol_7d",
    "eth_quote_vol_zscore_30d",
    "eth_bridge_observed",
    "eth_btc_risk_on_spread",
)


class SealViolationError(ValueError):
    """Raised when data dated on or after 2024-01-01 (or a sealed path) would be touched."""


# ---------------------------------------------------------------------------
# Seal, dates and hashing helpers (shared by the V13 block materializer)
# ---------------------------------------------------------------------------


def refuse_sealed_path(path: Path | str) -> Path:
    """Return ``path`` unless its raw or symlink-resolved path matches any sealed Mode B token."""
    p = Path(path)
    candidates = (str(p),)
    try:
        resolved = str(p.resolve(strict=False))
        if resolved != candidates[0]:
            candidates = (candidates[0], resolved)
    except OSError:
        pass
    for cand in candidates:
        low = cand.lower().replace("\\", "/")
        for tok in SEALED_MODE_B_PATH_TOKENS:
            if tok in low:
                raise SealViolationError(
                    f"refusing to touch sealed path ({tok!r} in {cand!r}): {p}"
                )
    return p


def assert_pre2024_days(epoch_days: np.ndarray, what: str) -> None:
    """Fail closed if any epoch day is on or after 2024-01-01."""
    arr = np.asarray(epoch_days)
    if arr.size and int(arr.max()) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(
            f"2024 seal violation in {what}: max epoch day {int(arr.max())} >= {PRE_2024_EPOCH_DAY}"
        )


def iso_dates_to_epoch_days(dates: Sequence[str] | np.ndarray) -> np.ndarray:
    """Convert ``YYYY-MM-DD`` strings to int64 days since 1970-01-01."""
    arr = np.asarray(dates)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    return arr.astype("U10").astype("datetime64[D]").astype(np.int64)


def epoch_day_to_iso(epoch_day: int) -> str:
    return (datetime.date(1970, 1, 1) + datetime.timedelta(days=int(epoch_day))).isoformat()


def sha256_file(path: Path | str, chunk_bytes: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def tickers_sha256(tickers: Sequence[str]) -> str:
    """SHA-256 of the ordered ticker list, serialized like the canonical ``tickers.json``.

    The digest is taken over ``json.dumps([str(t) for t in tickers])`` encoded as UTF-8, which is
    byte-identical to the ``panels/{MKT}/tickers.json`` file of the V13 panel grid.
    """
    payload = json.dumps([str(t) for t in tickers]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_session_epochs(session_epochs: np.ndarray | Sequence[int]) -> np.ndarray:
    se = np.asarray(session_epochs)
    if se.ndim != 1:
        raise ValueError(f"session epochs must be 1-D; got shape {se.shape}")
    se = se.astype(np.int64)
    if se.size > 1 and bool(np.any(np.diff(se) <= 0)):
        raise ValueError("session epochs must be strictly increasing")
    assert_pre2024_days(se, "equity session epochs")
    return se


# ---------------------------------------------------------------------------
# Dense daily panel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CryptoDailyPanel:
    """Dense UTC-day grid of the crypto majors; NaN marks a missing bar or funding print."""

    symbols: tuple[str, ...]
    first_day: int
    close: np.ndarray  # [D, S] float64
    quote_volume: np.ndarray  # [D, S] float64
    source_code: np.ndarray  # [D, S] int16, -1 where there is no bar
    funding: np.ndarray  # [D, S] float64, sum of the funding prints of the UTC day
    sources: tuple[str, ...] = ()

    @property
    def n_days(self) -> int:
        return int(self.close.shape[0])

    @property
    def last_day(self) -> int:
        return self.first_day + self.n_days - 1


def build_crypto_daily_panel(
    *,
    symbol: Sequence[str] | np.ndarray,
    epoch_day: np.ndarray,
    close: np.ndarray,
    quote_volume: np.ndarray,
    source: Sequence[str] | np.ndarray | None = None,
    funding_symbol: Sequence[str] | np.ndarray | None = None,
    funding_epoch_day: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
) -> CryptoDailyPanel:
    """Pivot long daily bars (and optional funding prints) onto a dense UTC-day grid."""
    sym = np.asarray(symbol).astype(str)
    day = np.asarray(epoch_day, dtype=np.int64)
    cls = np.asarray(close, dtype=np.float64)
    qv = np.asarray(quote_volume, dtype=np.float64)
    if not (sym.shape == day.shape == cls.shape == qv.shape) or sym.ndim != 1:
        raise ValueError("daily bar columns must be 1-D arrays of equal length")
    if sym.size == 0:
        raise ValueError("no crypto daily bars")
    assert_pre2024_days(day, "crypto daily bars")
    if funding_epoch_day is not None:
        assert_pre2024_days(np.asarray(funding_epoch_day), "crypto funding prints")

    symbols = tuple(sorted(set(sym.tolist())))
    sym_index = np.array(symbols)
    col = np.searchsorted(sym_index, sym)
    first_day = int(day.min())
    n_days = int(day.max()) - first_day + 1
    n_sym = len(symbols)
    row = day - first_day
    flat = row * n_sym + col
    if np.unique(flat).size != flat.size:
        raise ValueError("duplicate (symbol, day) crypto bars")

    close_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    qv_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    src_g = np.full((n_days, n_sym), -1, dtype=np.int16)
    close_g[row, col] = cls
    qv_g[row, col] = qv
    sources: tuple[str, ...] = ()
    if source is not None:
        src = np.asarray(source).astype(str)
        if src.shape != sym.shape:
            raise ValueError("source column must match the daily bar columns")
        sources = tuple(sorted(set(src.tolist())))
        src_g[row, col] = np.searchsorted(np.array(sources), src).astype(np.int16)
    else:
        src_g[row, col] = 0

    funding_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    if funding_symbol is not None and funding_epoch_day is not None and funding_rate is not None:
        f_sym = np.asarray(funding_symbol).astype(str)
        f_day = np.asarray(funding_epoch_day, dtype=np.int64)
        f_rate = np.asarray(funding_rate, dtype=np.float64)
        if not (f_sym.shape == f_day.shape == f_rate.shape):
            raise ValueError("funding columns must be 1-D arrays of equal length")
        keep = (
            np.isin(f_sym, sym_index)
            & (f_day >= first_day)
            & (f_day <= first_day + n_days - 1)
            & np.isfinite(f_rate)
        )
        if bool(keep.any()):
            f_row = f_day[keep] - first_day
            f_col = np.searchsorted(sym_index, f_sym[keep])
            f_sum = np.zeros((n_days, n_sym), dtype=np.float64)
            f_cnt = np.zeros((n_days, n_sym), dtype=np.int64)
            np.add.at(f_sum, (f_row, f_col), f_rate[keep])
            np.add.at(f_cnt, (f_row, f_col), 1)
            funding_g = np.where(f_cnt > 0, f_sum, np.nan)

    return CryptoDailyPanel(
        symbols=symbols,
        first_day=first_day,
        close=close_g,
        quote_volume=qv_g,
        source_code=src_g,
        funding=funding_g,
        sources=sources,
    )


def load_crypto_daily_panel(
    daily_path: Path | str, funding_path: Path | str | None
) -> CryptoDailyPanel:
    """Load the pre-2024 crypto daily parquet (and funding parquet) into a dense panel.

    Fails closed when a bar does not start at 00:00 UTC of its own ``session_date``, does not
    end inside that UTC day, or is dated on or after 2024-01-01.
    """
    d_path = refuse_sealed_path(daily_path)
    f_path = refuse_sealed_path(funding_path) if funding_path is not None else None
    if not d_path.is_file():
        raise FileNotFoundError(f"missing crypto daily parquet: {d_path}")
    tbl = pq.read_table(
        d_path,
        columns=[
            "symbol",
            "session_date",
            "bar_start_ts_ms",
            "bar_end_ts_ms",
            "bar_end_date",
            "close",
            "quote_volume",
            "source",
        ],
    )
    session_date = np.asarray(tbl.column("session_date").to_pylist())
    bar_end_date = np.asarray(tbl.column("bar_end_date").to_pylist())
    day = iso_dates_to_epoch_days(session_date)
    assert_pre2024_days(day, f"crypto daily parquet {d_path.name}")
    start_ms = tbl.column("bar_start_ts_ms").to_numpy()
    end_ms = tbl.column("bar_end_ts_ms").to_numpy()
    if bool(np.any(session_date != bar_end_date)):
        raise ValueError("crypto daily bars must end on their own session_date")
    if bool(np.any(start_ms != day * MS_PER_DAY)):
        raise ValueError("crypto daily bars must start at 00:00 UTC of their session_date")
    if bool(np.any(end_ms < start_ms)) or bool(np.any(end_ms >= (day + 1) * MS_PER_DAY)):
        raise ValueError("crypto daily bars must close inside their own UTC day")

    funding_kwargs: dict[str, Any] = {}
    if f_path is not None:
        if not f_path.is_file():
            raise FileNotFoundError(f"missing crypto funding parquet: {f_path}")
        ftbl = pq.read_table(
            f_path,
            columns=["symbol", "funding_ts_ms", "session_date", "funding_rate", "funding_observed"],
        )
        f_ts = ftbl.column("funding_ts_ms").to_numpy()
        f_day = f_ts // MS_PER_DAY
        assert_pre2024_days(f_day, f"crypto funding parquet {f_path.name}")
        f_decl = iso_dates_to_epoch_days(np.asarray(ftbl.column("session_date").to_pylist()))
        if bool(np.any(f_decl != f_day)):
            raise ValueError("funding session_date must be the UTC day of funding_ts_ms")
        observed = ftbl.column("funding_observed").to_numpy(zero_copy_only=False).astype(bool)
        rate = ftbl.column("funding_rate").to_numpy(zero_copy_only=False).astype(np.float64)
        f_symbol = np.asarray(ftbl.column("symbol").to_pylist())
        funding_kwargs = {
            "funding_symbol": f_symbol[observed],
            "funding_epoch_day": f_day[observed],
            "funding_rate": rate[observed],
        }

    return build_crypto_daily_panel(
        symbol=np.asarray(tbl.column("symbol").to_pylist()),
        epoch_day=day,
        close=tbl.column("close").to_numpy(zero_copy_only=False),
        quote_volume=tbl.column("quote_volume").to_numpy(zero_copy_only=False),
        source=np.asarray(tbl.column("source").to_pylist()),
        **funding_kwargs,
    )


# ---------------------------------------------------------------------------
# Per-UTC-day statistics (row D only reads rows <= D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BridgeDaily:
    ret1: np.ndarray  # log(c[D] / c[D-1]); NaN when either bar is missing
    ret2: np.ndarray  # log(c[D] / c[D-2])
    vol7: np.ndarray  # sqrt(mean(lr^2)) over up to 7 trailing log returns
    liq_z: np.ndarray  # z-score of log1p(quote_volume) over up to 30 trailing bars
    n_ret7: np.ndarray  # log returns inside the vol7 window
    n_bar30: np.ndarray  # bars inside the liq_z window
    homogeneous30: np.ndarray  # True when the liq_z window has a single volume source


def _bridge_daily(close: np.ndarray, quote_volume: np.ndarray, source: np.ndarray) -> _BridgeDaily:
    """Trailing BTC/ETH statistics with the formulas of the v11 macro bridge."""
    n = int(close.shape[0])
    ret1 = np.full(n, np.nan)
    ret2 = np.full(n, np.nan)
    vol7 = np.full(n, np.nan)
    liq_z = np.full(n, np.nan)
    n_ret7 = np.zeros(n, dtype=np.int64)
    n_bar30 = np.zeros(n, dtype=np.int64)
    homog = np.zeros(n, dtype=bool)
    valid = np.isfinite(close) & (close > 0.0)
    if bool(valid.any()):
        first = int(np.argmax(valid))
        for i in range(first + 1, n):
            if not (valid[i] and valid[i - 1]):
                continue
            ret1[i] = math.log(float(close[i]) / max(float(close[i - 1]), 1e-8))
            if i - 2 >= first and valid[i - 2]:
                ret2[i] = math.log(float(close[i]) / max(float(close[i - 2]), 1e-8))
            lo = max(first + 1, i - 6)
            if bool(valid[lo - 1 : i + 1].all()):
                lrs = np.log(close[lo : i + 1] / np.maximum(close[lo - 1 : i], 1e-8))
                vol7[i] = math.sqrt(float(np.sum(lrs * lrs)) / max(int(lrs.size), 1))
                n_ret7[i] = int(lrs.size)
            lo30 = max(first, i - 29)
            qv_win = quote_volume[lo30 : i + 1]
            if bool(valid[lo30 : i + 1].all()) and bool(np.isfinite(qv_win).all()):
                qvs = np.log1p(np.maximum(qv_win, 0.0))
                mu = float(np.sum(qvs)) / max(int(qvs.size), 1)
                sd = math.sqrt(float(np.sum((qvs - mu) ** 2)) / max(int(qvs.size), 1))
                liq_z[i] = (float(qvs[-1]) - mu) / max(sd, 1e-4) if sd > 1e-6 else 0.0
                n_bar30[i] = int(qvs.size)
                src_win = source[lo30 : i + 1]
                homog[i] = bool(np.all(src_win == src_win[0]))
    return _BridgeDaily(ret1, ret2, vol7, liq_z, n_ret7, n_bar30, homog)


def _symbol_bridge(panel: CryptoDailyPanel, symbol: str) -> _BridgeDaily:
    if symbol in panel.symbols:
        j = panel.symbols.index(symbol)
        return _bridge_daily(panel.close[:, j], panel.quote_volume[:, j], panel.source_code[:, j])
    nan = np.full(panel.n_days, np.nan)
    zero = np.zeros(panel.n_days, dtype=np.int64)
    return _BridgeDaily(nan, nan, nan, nan, zero, zero, np.zeros(panel.n_days, dtype=bool))


def _aligned_rows(
    session_epochs: np.ndarray, panel: CryptoDailyPanel
) -> tuple[np.ndarray, np.ndarray]:
    """Row of the last fully closed UTC day (d - 1) for every session, and whether it exists."""
    c_idx = session_epochs - 1 - panel.first_day
    in_grid = (c_idx >= 0) & (c_idx < panel.n_days)
    return np.where(in_grid, c_idx, 0), in_grid


def _bridge_at_sessions(
    session_epochs: np.ndarray, panel: CryptoDailyPanel, symbol: str
) -> dict[str, np.ndarray]:
    daily = _symbol_bridge(panel, symbol)
    rows, in_grid = _aligned_rows(session_epochs, panel)
    ret1 = np.where(in_grid, daily.ret1[rows], np.nan)
    observed = np.isfinite(ret1)
    ret2 = np.where(in_grid, daily.ret2[rows], np.nan)
    is_monday = ((session_epochs + 3) % 7) == 0
    use_ret2 = observed & is_monday & np.isfinite(ret2)
    impulse = np.where(use_ret2, ret2, ret1)
    return {
        "observed": observed,
        "ret1": np.clip(ret1, -LOG_RET_CLIP, LOG_RET_CLIP),
        "impulse": np.clip(impulse, -LOG_RET_CLIP, LOG_RET_CLIP),
        "vol7": np.clip(np.where(in_grid, daily.vol7[rows], np.nan), 0.0, 2.0),
        "liq_z": np.clip(np.where(in_grid, daily.liq_z[rows], np.nan), -5.0, 5.0),
        "full_vol7": observed & (daily.n_ret7[rows] == 7),
        "full_liq": observed & (daily.n_bar30[rows] == 30) & daily.homogeneous30[rows],
    }


def compute_bridge_reference(
    session_epochs: np.ndarray | Sequence[int], panel: CryptoDailyPanel
) -> dict[str, np.ndarray]:
    """Recompute the v11 BTC/ETH macro bridge columns for the given sessions.

    Values are 0.0 and ``*_bridge_observed`` False where the bridge is unobserved, exactly like
    the parquet written by ``export_crypto_macro_bridge_pre2024``. Used to verify that the
    bridges stored in the equity datasets agree with the crypto lake and with this alignment.
    """
    se = _validate_session_epochs(session_epochs)
    btc = _bridge_at_sessions(se, panel, "BTCUSDT")
    eth = _bridge_at_sessions(se, panel, "ETHUSDT")

    def _zero(values: np.ndarray, on: np.ndarray) -> np.ndarray:
        return np.where(on & np.isfinite(values), values, 0.0)

    both = btc["observed"] & eth["observed"]
    return {
        "btc_preopen_ret_1d": _zero(btc["ret1"], btc["observed"]),
        "btc_weekend_impulse_ret": _zero(btc["impulse"], btc["observed"]),
        "btc_realized_vol_7d": _zero(btc["vol7"], btc["observed"]),
        "btc_quote_vol_zscore_30d": _zero(btc["liq_z"], btc["observed"]),
        "btc_bridge_observed": btc["observed"].copy(),
        "eth_preopen_ret_1d": _zero(eth["ret1"], eth["observed"]),
        "eth_weekend_impulse_ret": _zero(eth["impulse"], eth["observed"]),
        "eth_realized_vol_7d": _zero(eth["vol7"], eth["observed"]),
        "eth_quote_vol_zscore_30d": _zero(eth["liq_z"], eth["observed"]),
        "eth_bridge_observed": eth["observed"].copy(),
        "eth_btc_risk_on_spread": _zero(eth["impulse"] - btc["impulse"], both),
    }


def verify_bridge_parquet(
    bridge_path: Path | str,
    session_epochs: np.ndarray | Sequence[int],
    panel: CryptoDailyPanel,
    *,
    atol: float = 1e-9,
) -> dict[str, Any]:
    """Compare a stored v11 bridge parquet with ``compute_bridge_reference``; fail on mismatch."""
    path = refuse_sealed_path(bridge_path)
    se = _validate_session_epochs(session_epochs)
    stored = pq.read_table(path).to_pydict()
    stored_days = iso_dates_to_epoch_days(np.asarray(stored["equity_session_date"]))
    assert_pre2024_days(stored_days, f"bridge parquet {path.name}")
    if stored_days.shape != se.shape or bool(np.any(stored_days != se)):
        raise ValueError(f"bridge calendar differs from the master index: {path}")
    ref = compute_bridge_reference(se, panel)
    max_diff = 0.0
    mismatched_flags = 0
    for col in BRIDGE_PARQUET_COLUMNS:
        want = np.asarray(stored[col])
        got = ref[col]
        if want.dtype == bool:
            mismatched_flags += int(np.sum(want != got))
        else:
            max_diff = max(max_diff, float(np.max(np.abs(want.astype(np.float64) - got))))
    if mismatched_flags != 0 or not max_diff <= atol:
        raise ValueError(
            f"stored bridge {path} disagrees with the crypto lake: max_abs_diff={max_diff:.3e}, "
            f"observed_flag_mismatches={mismatched_flags}"
        )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": int(se.size),
        "max_abs_diff": max_diff,
        "observed_flag_mismatches": mismatched_flags,
        "btc_observed_rows": int(np.sum(ref["btc_bridge_observed"])),
        "eth_observed_rows": int(np.sum(ref["eth_bridge_observed"])),
    }


def _row_median(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Median of the finite entries of each row (NaN for empty rows)."""
    ordered = np.sort(values, axis=1)  # NaN sorts last
    n_cols = int(values.shape[1])
    lo = np.clip((counts - 1) // 2, 0, n_cols - 1)
    hi = np.clip(counts // 2, 0, n_cols - 1)
    med = 0.5 * (
        np.take_along_axis(ordered, lo[:, None], axis=1)[:, 0]
        + np.take_along_axis(ordered, hi[:, None], axis=1)[:, 0]
    )
    return np.where(counts > 0, med, np.nan)


def _masked_moments(
    values: np.ndarray, on: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise count, mean and population std of ``values`` where ``on`` is True."""
    count = on.sum(axis=1)
    denom = np.maximum(count, 1)
    clean = np.where(on, values, 0.0)
    mean = clean.sum(axis=1) / denom
    dev = np.where(on, values - mean[:, None], 0.0)
    std = np.sqrt((dev * dev).sum(axis=1) / denom)
    return count, mean, std


def _daily_market_stats(
    panel: CryptoDailyPanel, min_pairs: int, min_funding_pairs: int
) -> dict[str, np.ndarray]:
    close = panel.close
    n_days, n_sym = close.shape
    valid = np.isfinite(close) & (close > 0.0)
    prev_valid = np.zeros_like(valid)
    prev_valid[1:] = valid[:-1]
    prev_close = np.ones_like(close)
    prev_close[1:] = np.where(valid[:-1], close[:-1], 1.0)
    has_ret = valid & prev_valid
    safe_close = np.where(valid, close, 1.0)
    ret = np.where(has_ret, np.clip(safe_close / prev_close - 1.0, *RET_CLIP), np.nan)

    n_ret, ret_mean, ret_std = _masked_moments(ret, has_ret)
    breadth = (has_ret & (ret > 0.0)).sum(axis=1) / np.maximum(n_ret, 1) - 0.5
    enough = n_ret >= min_pairs

    vol = np.full((n_days, n_sym), np.nan)
    if n_days >= VOL_WINDOW:
        win = sliding_window_view(ret, VOL_WINDOW, axis=0)  # [D - W + 1, S, W]
        full = np.isfinite(win).all(axis=-1)
        vol[VOL_WINDOW - 1 :] = np.where(
            full, np.std(np.where(full[..., None], win, 0.0), -1), np.nan
        )
    n_vol = np.isfinite(vol).sum(axis=1)
    med_vol = np.where(n_vol >= min_pairs, _row_median(vol, n_vol), np.nan)

    funding = panel.funding * FUNDING_SCALE
    f_on = np.isfinite(funding)
    n_fund, f_mean, f_std = _masked_moments(funding, f_on)
    f_enough = n_fund >= max(1, min_funding_pairs)
    f_mean = np.where(f_enough, f_mean, np.nan)
    f_std = np.where(f_enough & (n_fund >= 2), f_std, np.nan)
    f_mean7 = np.full(n_days, np.nan)
    if n_days >= 7:
        win7 = sliding_window_view(f_mean, 7)
        full7 = np.isfinite(win7).all(axis=-1)
        f_mean7[6:] = np.where(full7, np.where(full7[:, None], win7, 0.0).mean(axis=-1), np.nan)
    btc_funding = (
        funding[:, panel.symbols.index("BTCUSDT")]
        if "BTCUSDT" in panel.symbols
        else np.full(n_days, np.nan)
    )
    return {
        "mkt_ret_mean_1d": np.where(enough, ret_mean, np.nan),
        "mkt_ret_dispersion_1d": np.where(enough, ret_std, np.nan),
        "mkt_breadth_1d": np.where(enough, breadth, np.nan),
        "mkt_median_vol_14d": med_vol,
        "funding_mean_1d": f_mean,
        "funding_dispersion_1d": f_std,
        "funding_mean_7d": f_mean7,
        "btc_funding_1d": btc_funding,
        "pairs_alive_frac": valid.sum(axis=1) / float(n_sym),
        "pairs_funding_frac": n_fund / float(n_sym),
    }


def _log_ret_between(
    close_col: np.ndarray, rows: np.ndarray, prev_rows: np.ndarray, on: np.ndarray
) -> np.ndarray:
    out = np.full(rows.shape[0], np.nan)
    for t in np.nonzero(on)[0].tolist():
        now, prev = float(close_col[rows[t]]), float(close_col[prev_rows[t]])
        if math.isfinite(now) and math.isfinite(prev) and now > 0.0 and prev > 0.0:
            out[t] = math.log(now / prev)
    return np.clip(out, -LOG_RET_CLIP, LOG_RET_CLIP)


# ---------------------------------------------------------------------------
# Public feature builder
# ---------------------------------------------------------------------------


def compute_crypto_context(
    session_epochs: np.ndarray | Sequence[int],
    panel: CryptoDailyPanel,
    *,
    min_pairs: int = 10,
    min_funding_pairs: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the ``[T, K]`` float32 crypto context and its ``[T, K]`` uint8 observed mask.

    Row ``t`` (equity session ``session_epochs[t] = d``) reads crypto UTC days ``<= d - 1`` only.
    Cross-sectional aggregates need at least ``min_pairs`` pairs with a valid value; funding
    aggregates need ``min_funding_pairs`` pairs with a funding print that day.
    """
    se = _validate_session_epochs(session_epochs)
    n_sessions = int(se.size)
    names = CRYPTO_CONTEXT_FEATURE_NAMES
    values = np.full((n_sessions, len(names)), np.nan, dtype=np.float64)
    col = {name: i for i, name in enumerate(names)}
    if n_sessions == 0:
        return (
            np.zeros((0, len(names)), dtype=np.float32),
            np.zeros((0, len(names)), dtype=np.uint8),
        )
    rows, in_grid = _aligned_rows(se, panel)

    # 1. BTC / ETH bridge columns, masked while their trailing window is partial.
    btc = _bridge_at_sessions(se, panel, "BTCUSDT")
    eth = _bridge_at_sessions(se, panel, "ETHUSDT")
    for prefix, part in (("btc", btc), ("eth", eth)):
        on = part["observed"]
        values[:, col[f"{prefix}_preopen_ret_1d"]] = np.where(on, part["ret1"], np.nan)
        values[:, col[f"{prefix}_weekend_impulse_ret"]] = np.where(on, part["impulse"], np.nan)
        values[:, col[f"{prefix}_realized_vol_7d"]] = np.where(
            part["full_vol7"], part["vol7"], np.nan
        )
        values[:, col[f"{prefix}_quote_vol_zscore_30d"]] = np.where(
            part["full_liq"], part["liq_z"], np.nan
        )
    values[:, col["eth_btc_risk_on_spread"]] = np.where(
        btc["observed"] & eth["observed"], eth["impulse"] - btc["impulse"], np.nan
    )

    # 2. Everything that closed since the bar used by the previous equity session.
    prev_rows = np.zeros(n_sessions, dtype=np.int64)
    prev_rows[1:] = rows[:-1]
    has_prev = in_grid.copy()
    has_prev[0] = False
    has_prev[1:] &= in_grid[:-1]
    for prefix, symbol in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
        if symbol in panel.symbols:
            close_col = panel.close[:, panel.symbols.index(symbol)]
            values[:, col[f"{prefix}_ret_since_prev_session"]] = _log_ret_between(
                close_col, rows, prev_rows, has_prev
            )
    valid = np.isfinite(panel.close) & (panel.close > 0.0)
    both = has_prev[:, None] & valid[rows] & valid[prev_rows]
    now_close = np.where(both, panel.close[rows], 1.0)
    prev_close = np.where(both, panel.close[prev_rows], 1.0)
    gap_ret = np.where(both, np.clip(now_close / prev_close - 1.0, *GAP_RET_CLIP), np.nan)
    n_gap, gap_mean, _ = _masked_moments(gap_ret, both)
    gap_breadth = (both & (gap_ret > 0.0)).sum(axis=1) / np.maximum(n_gap, 1) - 0.5
    gap_ok = n_gap >= min_pairs
    values[:, col["mkt_ret_mean_since_prev_session"]] = np.where(gap_ok, gap_mean, np.nan)
    values[:, col["mkt_breadth_since_prev_session"]] = np.where(gap_ok, gap_breadth, np.nan)

    # 3. Cross-sectional aggregates of the last fully closed UTC day.
    daily = _daily_market_stats(panel, int(min_pairs), int(min_funding_pairs))
    for name, series in daily.items():
        values[:, col[name]] = np.where(in_grid, series[rows], np.nan)

    mask = np.isfinite(values)
    features = np.where(mask, values, 0.0).astype(np.float32)
    return features, mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# Block writer (features.npy + mask.npy + manifest.json)
# ---------------------------------------------------------------------------


def coverage_by_year(
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    feature_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Percent of observed cells per feature and calendar year (mask last axis = features)."""
    se = np.asarray(session_epochs, dtype=np.int64)
    years = se.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    out: dict[str, dict[str, float]] = {str(name): {} for name in feature_names}
    reduce_axes = tuple(range(mask.ndim - 1))
    for year in np.unique(years).tolist():
        sel = np.nonzero(years == year)[0]
        block = np.asarray(mask[int(sel[0]) : int(sel[-1]) + 1])
        cells = float(block.size // block.shape[-1])
        observed = block.astype(bool).sum(axis=reduce_axes, dtype=np.int64)
        for j, name in enumerate(feature_names):
            out[str(name)][str(int(year))] = round(100.0 * float(observed[j]) / max(cells, 1.0), 2)
    return out


def finalize_feature_block(
    out_dir: Path | str,
    *,
    feature_names: Sequence[str],
    session_epochs: np.ndarray | Sequence[int],
    extra: Mapping[str, Any] | None = None,
    tickers: Sequence[str] | None = None,
    chunk_sessions: int = 256,
) -> dict[str, Any]:
    """Validate ``features.npy`` / ``mask.npy`` already in ``out_dir`` and write the manifest.

    Checks strict float32 features, a uint8 0/1 mask of the same shape, finite values, zeros
    wherever the mask is 0, and session epochs strictly before 2024-01-01.
    """
    root = refuse_sealed_path(out_dir)
    se = _validate_session_epochs(session_epochs)
    names = [str(name) for name in feature_names]
    if len(set(names)) != len(names):
        raise ValueError("feature names must be unique")
    features = np.load(root / "features.npy", mmap_mode="r")
    mask = np.load(root / "mask.npy", mmap_mode="r")
    if features.dtype != np.float32:
        raise ValueError(f"features must be float32; got {features.dtype}")
    if mask.dtype != np.uint8:
        raise ValueError(f"mask must be uint8; got {mask.dtype}")
    if features.shape != mask.shape:
        raise ValueError(f"features {features.shape} and mask {mask.shape} differ in shape")
    if features.shape[0] != se.size or features.shape[-1] != len(names):
        raise ValueError(
            f"block shape {features.shape} does not match "
            f"{se.size} sessions x {len(names)} features"
        )
    observed_cells = 0
    for lo in range(0, int(se.size), max(1, int(chunk_sessions))):
        f_chunk = np.asarray(features[lo : lo + chunk_sessions])
        m_chunk = np.asarray(mask[lo : lo + chunk_sessions])
        if not bool(np.isfinite(f_chunk).all()):
            raise ValueError("features must be finite everywhere")
        if int(m_chunk.max(initial=0)) > 1:
            raise ValueError("mask must contain only 0 and 1")
        if bool(np.any(f_chunk[m_chunk == 0] != 0.0)):
            raise ValueError("masked entries must be stored as 0.0")
        observed_cells += int(m_chunk.sum(dtype=np.int64))
    manifest: dict[str, Any] = {
        "schema_version": BLOCK_SCHEMA_VERSION,
        "feature_names": names,
        "shape": [int(x) for x in features.shape],
        "dtype_features": "float32",
        "dtype_mask": "uint8",
        "n_sessions": int(se.size),
        "min_session_epoch_day": int(se[0]) if se.size else None,
        "max_session_epoch_day": int(se[-1]) if se.size else None,
        "min_session_date": epoch_day_to_iso(int(se[0])) if se.size else None,
        "max_session_date": epoch_day_to_iso(int(se[-1])) if se.size else None,
        "pre2024_epoch_day_limit": PRE_2024_EPOCH_DAY,
        "session_epochs_sha256": hashlib.sha256(se.astype("<i8").tobytes()).hexdigest(),
        "session_epochs": [int(d) for d in se.tolist()],
        "observed_fraction": round(float(observed_cells) / max(int(mask.size), 1), 6),
        "coverage_pct_by_year": coverage_by_year(mask, se, names),
        "files": {
            fname: {
                "sha256": sha256_file(root / fname),
                "bytes": int((root / fname).stat().st_size),
            }
            for fname in ("features.npy", "mask.npy")
        },
    }
    if tickers is not None:
        ticker_list = [str(t) for t in tickers]
        if features.ndim == 3 and features.shape[1] != len(ticker_list):
            raise ValueError(
                f"block has {features.shape[1]} assets but {len(ticker_list)} tickers were given"
            )
        manifest["n_tickers"] = len(ticker_list)
        manifest["tickers_sha256"] = tickers_sha256(ticker_list)
        manifest["tickers_sha256_rule"] = "sha256(json.dumps(tickers).encode('utf-8'))"
    for key, value in (extra or {}).items():
        if key in manifest:
            raise ValueError(f"extra manifest key collides with a reserved key: {key}")
        manifest[str(key)] = value
    manifest = json.loads(json.dumps(manifest, sort_keys=True))
    tmp = root / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, root / "manifest.json")
    return manifest


def write_feature_block(
    out_dir: Path | str,
    *,
    features: np.ndarray,
    mask: np.ndarray,
    feature_names: Sequence[str],
    session_epochs: np.ndarray | Sequence[int],
    extra: Mapping[str, Any] | None = None,
    tickers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write ``features.npy``, ``mask.npy`` and ``manifest.json`` for an in-memory block."""
    root = refuse_sealed_path(out_dir)
    _validate_session_epochs(session_epochs)
    if features.dtype != np.float32:
        raise ValueError(f"features must be float32; got {features.dtype}")
    if mask.dtype != np.uint8:
        raise ValueError(f"mask must be uint8; got {mask.dtype}")
    if not bool(np.isfinite(features).all()):
        raise ValueError("features must be finite everywhere")
    root.mkdir(parents=True, exist_ok=True)
    for fname, arr in (("features.npy", features), ("mask.npy", mask)):
        tmp = root / f"{fname}.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, np.ascontiguousarray(arr), allow_pickle=False)
        os.replace(tmp, root / fname)
    return finalize_feature_block(
        root,
        feature_names=feature_names,
        session_epochs=session_epochs,
        extra=extra,
        tickers=tickers,
    )

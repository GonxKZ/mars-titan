"""Historical tape v13: US 1926-1999 and CN 1990-2005 daily sessions for pre-training.

Two build modes share one output format (century_pre2000_sessions_{MKT}.pt with market,
cut_date, feature_names, regime_feature_names, n_sessions and sessions of
{date, day_int, assets, x [n, 19] float32, y [n] float32, y_valid [n] bool}, plus the long
parquet panel and a JSON manifest):

* gemini_d01 - the reference builder build_century_pre2000_panel_v10 called unchanged;
* v13 - the same construction and the same 19 features with five corrections, each behind its
  own switch of CenturyTapeConfig and each counted in the manifest:

  1. keep_invalid_as_absent: a return that fails the tier's validity rule is marked absent
     instead of deleting the row, and the target of day t is the return of the next session of
     the market calendar when the asset trades in it, otherwise absent (NaN, y_valid False);
  2. detect_splits: on the raw (unadjusted) 1992-1999 tape, an overnight level shift that
     matches a split ratio without a volume spike marks that day's return absent;
  3. quality_flags: per-row price-level and liquidity flags in the parquet (nothing excluded);
  4. max_assets_per_session: 0 keeps every asset of a session (no cap);
  5. bridge: the tape is prolonged from the cut date to the eve of the first valid modern
     session with the adjusted daily prices of the modern universe.

With every switch off the output is bit-identical to the reference builder. Nothing dated
2024-01-01 or later is read into any calculation: every source is filtered when it is read and
the build fails closed if such a date shows up.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from mars_titan.data.master_multimodal_fusion_v10_sota import (
    V10_REGIME_NAMES,
    _align_asof_series_to_dates,
    _load_v10_regime_features,
    build_century_pre2000_panel_v10,
    causal_expanding_zscore_1d,
    smooth_bound_fp32,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import validate_market_fm8

SEAL_DATE = "2024-01-01"
SEAL_EPOCH_DAY = 19723
CUT_DATES: dict[str, str] = {"US": "2000-01-01", "CN": "2000-01-01"}

TIER_CRSP = "crsp_zero_survivorship_1926"
TIER_US62 = "us_individual_1962_1999"
TIER_TAPE = "us_tape_all_incl_delisted_1992_1999"
TIER_CN = "cn_individual_1990_2005"
TIER_BRIDGE: dict[str, str] = {
    "US": "us_modern_adjusted_bridge_2000",
    "CN": "cn_modern_adjusted_bridge_2006",
}
# Validity rule of each tier: a daily return is used only when it is finite and below the limit.
RETURN_LIMIT: dict[str, float] = {
    TIER_US62: 2.0,
    TIER_TAPE: 0.35,
    TIER_CN: 0.5,
    TIER_BRIDGE["US"]: 2.0,
    TIER_BRIDGE["CN"]: 0.5,
}

# Why a row's own return is absent (bit flags, column ret_absent_reason).
ABSENT_FIRST_ROW = 1  # no previous close in its source
ABSENT_NON_FINITE = 2  # previous or current price unusable
ABSENT_OVER_LIMIT = 4  # |return| at or above the tier limit
ABSENT_SPLIT = 8  # split-like level shift detected on the raw tape
# Why a row has no target (column target_absent_reason, 0 = it has one).
TARGET_OK = 0
TARGET_SERIES_END = 1  # the asset has no later row
TARGET_SKIPPED_SESSION = 2  # the asset does not trade in the next market session
TARGET_NEXT_RETURN_ABSENT = 3  # it trades, but that session's return is absent
TARGET_NOT_A_SESSION = 4  # the row's date is not a session of the market calendar

BASE_COLUMNS: list[str] = ["date", "asset", "ret_1d", "asset_tier"]
SERIES_SEPARATOR = "␟"

# Ratios open / previous close kept after calibration on 1992-1999 (see the build report):
# 2:1, 3:1, 4:1, 5:2 and 3:2, with the reverse splits 1:2, 1:3, 1:4, 2:5 and 2:3.
DEEP_SPLIT_RATIOS: tuple[tuple[str, float], ...] = (
    ("2:1", 1.0 / 2.0),
    ("3:1", 1.0 / 3.0),
    ("4:1", 1.0 / 4.0),
    ("5:2", 2.0 / 5.0),
    ("3:2", 2.0 / 3.0),
    ("1:2", 2.0),
    ("1:3", 3.0),
    ("1:4", 4.0),
    ("2:5", 5.0 / 2.0),
    ("2:3", 3.0 / 2.0),
)
# Ratios that cannot be told apart from ordinary overnight moves with price and volume alone
# (estimated precision below 50 % on the tape); off by default, available for experiments.
MILD_SPLIT_RATIOS: tuple[tuple[str, float], ...] = (
    ("4:3", 3.0 / 4.0),
    ("5:4", 4.0 / 5.0),
    ("6:5", 5.0 / 6.0),
    ("5:3", 3.0 / 5.0),
    ("3:4", 4.0 / 3.0),
    ("4:5", 5.0 / 4.0),
    ("5:6", 6.0 / 5.0),
)

FEATURE_COLUMNS: list[str] = [
    "ret_1d",
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "mom_252d",
    "vol_21d",
    "vol_63d",
    "century_shiller_cape_z",
    "century_credit_spread_baa_aaa_z",
    *list(V10_REGIME_NAMES),
]

# Sources of the regime features and the date columns that seal them.
_REGIME_SOURCES: dict[str, tuple[str, ...]] = {
    "hierarchical_news_sector/government_policy_emv/us_categorical_epu_1985.parquet": (
        "available_from_date",
    ),
    "hierarchical_news_sector/government_policy_emv/us_emv_45cat_1985.parquet": (
        "available_from_date",
    ),
    "hierarchical_news_sector/government_policy_emv/cn_mainland_epu_1949.parquet": (
        "available_from_date",
    ),
    "hierarchical_news_sector/government_policy_emv/global_epu_1997.parquet": (
        "available_from_date",
    ),
    "century_pre2000/US/century_news_1900/gpr_daily_1985.parquet": ("DAY", "date"),
    "century_pre2000/US/crsp_portfolios_1926/ind49_daily_1926.parquet": ("date",),
}


@dataclass(frozen=True)
class SplitRule:
    """Causal rule that flags a split-like level shift on the raw tape.

    Day t is flagged when the open sits at ratio times the previous close (within -tol_below /
    +tol_above, relative), the day's dollar volume is at most max_dollar_volume_multiple times
    the median of the previous volume_window rows of that stock, the move inside the day is
    ordinary, the previous close is at least min_prev_close and both days have at least
    min_bars_1m one-minute bars. Only data up to the close of day t is used.
    """

    ratios: tuple[tuple[str, float], ...] = DEEP_SPLIT_RATIOS
    tol_below: float = 0.02
    tol_above: float = 0.05
    max_dollar_volume_multiple: float = 3.0
    volume_window: int = 21
    volume_min_obs: int = 5
    max_abs_intraday_move: float = 0.08
    max_high_low_range: float = 0.15
    min_prev_close: float = 5.0
    min_bars_1m: int = 5


@dataclass(frozen=True)
class CenturyTapeConfig:
    """Switches of the v13 build; reference() turns every correction off."""

    keep_invalid_as_absent: bool = True
    detect_splits: bool = True
    quality_flags: bool = True
    max_assets_per_session: int = 0
    bridge: bool = True
    split_rule: SplitRule = field(default_factory=SplitRule)
    calendar_thin_fraction: float = 0.5
    calendar_window: int = 21
    calendar_min_obs: int = 5
    bridge_max_abs_splice_return: float = 0.35
    bridge_max_raw_anchor_gap_days: int = 10
    beta_hedge_targets: bool = False
    cut_date: str | None = None
    # V15 PIT fix (P0-7 & 5A-P1-3): Shiller's workbook (`ie_data.xls`) carries revised historical
    # series (interpolated quarterly earnings + revised CPI/prices). Default keeps exact legacy V14
    # builder compatibility (`shiller_cape_pit_lag_months=1`, `include_revised_shiller_proxy=True`,
    # explicitly tagged `shiller_cape_strict_pit_eligible=False`). Use
    # `CenturyTapeConfig.v15_strict_pit()` for strict V15 PIT (`lag_months=4 >= 120d` & excluded).
    shiller_cape_pit_lag_months: int = 1
    include_revised_shiller_proxy: bool = True

    @classmethod
    def v15_strict_pit(cls, *, cut_date: str | None = None) -> CenturyTapeConfig:
        """Strict V15 PIT config: zeroes revised Shiller CAPE proxy at century build time."""
        return cls(
            cut_date=cut_date,
            shiller_cape_pit_lag_months=4,
            include_revised_shiller_proxy=False,
        )

    @classmethod
    def reference(cls, *, cut_date: str | None = None) -> CenturyTapeConfig:
        """Every correction off: reproduces the reference builder bit for bit."""
        return cls(
            keep_invalid_as_absent=False,
            detect_splits=False,
            quality_flags=False,
            max_assets_per_session=0,
            bridge=False,
            beta_hedge_targets=False,
            cut_date=cut_date,
            shiller_cape_pit_lag_months=1,
            include_revised_shiller_proxy=True,
        )

    @property
    def tracked(self) -> bool:
        """True when rows carry bookkeeping columns beyond the four reference ones."""
        return (
            self.keep_invalid_as_absent or self.detect_splits or self.quality_flags or self.bridge
        )


@dataclass(frozen=True)
class BridgeInputs:
    """What the bridge needs from the modern universe (all of it strictly before 2024)."""

    tickers: tuple[str, ...]
    sessions: tuple[str, ...]
    first_modern_valid_date: str
    prepared_market_dir: Path


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file, streamed."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def peak_memory_bytes() -> dict[str, int]:
    """Peak resident memory of this process and, when available, of its cgroup scope."""
    out: dict[str, int] = {
        "ru_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    }
    try:
        rel = Path("/proc/self/cgroup").read_text(encoding="utf-8").strip().split("::", 1)[-1]
        peak = Path("/sys/fs/cgroup") / rel.strip().lstrip("/") / "memory.peak"
        if peak.exists():
            out["cgroup_memory_peak_bytes"] = int(peak.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pass
    return out


def assert_sealed(
    dates: pd.Series | Sequence[str], limit: str, what: str, *, inclusive: bool = False
) -> None:
    """Fail closed when a date reaches limit (or passes it, if inclusive) or the 2024 seal."""
    ser = dates if isinstance(dates, pd.Series) else pd.Series(list(dates), dtype="object")
    if len(ser) == 0:
        return
    top = str(ser.max())
    if top[:7] >= SEAL_DATE[:7]:
        raise RuntimeError(f"seal violation in {what}: date {top!r} >= {SEAL_DATE!r}")
    if (top > limit) if inclusive else (top >= limit):
        raise RuntimeError(f"seal violation in {what}: date {top!r} beyond {limit!r}")


def build_century_tape_gemini_d01(lake_v10_dir: Path, out_dir: Path, market: str) -> dict[str, Any]:
    """Mode gemini_d01: the reference builder, called unchanged, then checked against the cut."""
    summary = build_century_pre2000_panel_v10(
        lake_v10_dir=Path(lake_v10_dir), out_century_dir=Path(out_dir), market=market
    )
    if summary.get("rows"):
        mkt = validate_market_fm8(market)
        assert_sealed([str(summary["max_date"])], CUT_DATES[mkt], f"gemini_d01 panel {mkt}")
    return summary


# --------------------------------------------------------------------------------------------
# Source frames
# --------------------------------------------------------------------------------------------


def _read_sealed(
    path: Path,
    columns: list[str] | None,
    date_col: str,
    limit: str,
    *,
    inclusive: bool = False,
) -> pd.DataFrame:
    """Read a parquet keeping only rows dated before limit (or up to it); fail closed otherwise."""
    op = "<=" if inclusive else "<"
    df = pq.read_table(path, columns=columns, filters=[(date_col, op, limit)]).to_pandas()
    assert_sealed(df[date_col], limit, str(path), inclusive=inclusive)
    return df


def _crsp_frames(cent_root: Path, cut_date: str) -> list[pd.DataFrame]:
    """74 Kenneth French portfolios (49 industries + 25 size x value), daily returns 1926+."""
    frames: list[pd.DataFrame] = []
    for fname, prefix in (
        ("ind49_daily_1926.parquet", "CRSP_IND49_"),
        ("port25_5x5_daily_1926.parquet", "CRSP_SZBM_"),
    ):
        p = cent_root / "US" / "crsp_portfolios_1926" / fname
        if not p.exists():
            continue
        df = _read_sealed(p, None, "date", cut_date)
        vcols = [c for c in df.columns if c not in ("date", "era")]
        long = df.melt(id_vars=["date"], value_vars=vcols, var_name="asset", value_name="ret_1d")
        long["asset"] = prefix + long["asset"].astype(str)
        long["ret_1d"] = pd.to_numeric(long["ret_1d"], errors="coerce")
        # A missing value here means the portfolio does not exist that day: it is not a row.
        long = long.dropna(subset=["ret_1d"])
        long["asset_tier"] = TIER_CRSP
        frames.append(long[BASE_COLUMNS])
    return frames


def _track(
    frame: pd.DataFrame,
    *,
    valid: np.ndarray,
    reason: np.ndarray,
    prev_close_raw: np.ndarray | None = None,
    n_bars: np.ndarray | None = None,
    split_ratio: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach the bookkeeping columns a source provides to its four-column frame."""
    frame["_valid"] = np.asarray(valid, dtype=bool)
    frame["ret_absent_reason"] = np.asarray(reason, dtype=np.int8)
    if prev_close_raw is not None:
        frame["q_prev_close_raw"] = np.asarray(prev_close_raw, dtype=np.float32)
    if n_bars is not None:
        frame["q_n_bars_1m"] = np.asarray(n_bars, dtype=np.int32)
    if split_ratio is not None:
        frame["split_ratio"] = pd.array(split_ratio, dtype=frame["asset"].dtype)
    return frame


def _harmonize_tracked(comb: pd.DataFrame) -> pd.DataFrame:
    """Give every row the bookkeeping columns that only some sources carry."""
    if "_series" in comb.columns:
        comb["_series"] = comb["_series"].fillna(comb["asset"])
    else:
        comb["_series"] = comb["asset"]
    if "_target_only" in comb.columns:
        comb["_target_only"] = comb["_target_only"].fillna(False).astype(bool)
    else:
        comb["_target_only"] = False
    if "q_prev_close_raw" in comb.columns:
        comb["q_prev_close_raw"] = comb["q_prev_close_raw"].astype(np.float32)
    else:
        comb["q_prev_close_raw"] = np.float32(np.nan)
    if "q_n_bars_1m" in comb.columns:
        comb["q_n_bars_1m"] = comb["q_n_bars_1m"].fillna(-1).astype(np.int32)
    else:
        comb["q_n_bars_1m"] = np.int32(-1)
    for col in ("split_ratio", "bridge_splice"):
        if col in comb.columns:
            comb[col] = comb[col].fillna("")
        else:
            comb[col] = ""
    return comb


def _absent_reason(
    ret: np.ndarray, prev: np.ndarray, limit: float
) -> tuple[np.ndarray, np.ndarray]:
    """Validity mask of the tier rule and the reason code of the returns that fail it."""
    r = np.asarray(ret, dtype=np.float64)
    p = np.asarray(prev, dtype=np.float64)
    finite = np.isfinite(r)
    valid = finite & (np.abs(r) < float(limit))
    reason = np.zeros(len(r), dtype=np.int8)
    reason[np.isnan(p)] |= ABSENT_FIRST_ROW
    reason[~np.isnan(p) & ~finite] |= ABSENT_NON_FINITE
    reason[finite & ~valid] |= ABSENT_OVER_LIMIT
    return valid, reason


def _source_counts(
    df: pd.DataFrame, close_col: str, valid: np.ndarray, reason: np.ndarray, limit: float
) -> dict[str, Any]:
    close = df[close_col].to_numpy(dtype=np.float64)
    return {
        "rows_read": int(len(df)),
        "rows_valid_return": int(valid.sum()),
        "rows_first_of_series": int(((reason & ABSENT_FIRST_ROW) > 0).sum()),
        "rows_non_finite_return": int(((reason & ABSENT_NON_FINITE) > 0).sum()),
        "rows_return_over_limit": int(((reason & ABSENT_OVER_LIMIT) > 0).sum()),
        "return_limit": float(limit),
        "rows_without_close": int((~np.isfinite(close)).sum()),
        "rows_nonpositive_close": int((close <= 0).sum()),
        "duplicate_ticker_dates": int(df.duplicated(subset=["ticker", "session_date"]).sum()),
    }


def _anchor_frame(df: pd.DataFrame, close_col: str, scale: str) -> pd.DataFrame:
    """Last priced row of each ticker of a source: where a later series can be spliced."""
    priced = df.loc[np.isfinite(df[close_col].to_numpy(dtype=np.float64))]
    last = priced.groupby("ticker", sort=False).tail(1)
    return pd.DataFrame(
        {
            "asset": last["ticker"].astype(object).to_numpy(),
            "anchor_date": last["session_date"].astype(object).to_numpy(),
            "anchor_close": last[close_col].to_numpy(dtype=np.float64),
            "anchor_scale": scale,
        }
    )


def _adjusted_equity_frame(
    path: Path,
    cut_date: str,
    tier: str,
    cfg: CenturyTapeConfig,
    stats: dict[str, Any],
    anchors: list[pd.DataFrame],
) -> pd.DataFrame | None:
    """Individual equities with an adjusted close (US 1962-1999, CN 1990-2005)."""
    if not path.exists():
        return None
    limit = RETURN_LIMIT[tier]
    df = _read_sealed(path, ["ticker", "session_date", "adj_close"], "session_date", cut_date)
    df = df.loc[df["session_date"] < cut_date].sort_values(["ticker", "session_date"])
    prev = df.groupby("ticker", sort=False)["adj_close"].shift(1)
    df["ret_1d"] = (df["adj_close"] / prev) - 1.0
    valid, reason = _absent_reason(df["ret_1d"].to_numpy(), prev.to_numpy(), limit)
    stats.setdefault("sources", {})[tier] = _source_counts(df, "adj_close", valid, reason, limit)
    if cfg.bridge:
        anchors.append(_anchor_frame(df, "adj_close", "adjusted_v31"))
    has_close = np.isfinite(df["adj_close"].to_numpy(dtype=np.float64))
    keep = has_close if cfg.keep_invalid_as_absent else valid
    out = df.loc[keep].copy()
    out = out.rename(columns={"session_date": "date", "ticker": "asset"})
    out["asset_tier"] = tier
    out = out[BASE_COLUMNS]
    if not cfg.tracked:
        return out
    out["ret_1d"] = np.where(valid[keep], out["ret_1d"].to_numpy(dtype=np.float64), np.nan)
    return _track(out, valid=valid[keep], reason=reason[keep])


def _baostock_cn_frame(
    baostock_root: Path,
    cut_date: str,
    tier: str,
    cfg: CenturyTapeConfig,
    stats: dict[str, Any],
) -> pd.DataFrame | None:
    """Survivorship-free CN historical equities (`1990..<cut_date`) from BaoStock `daily_k`.

    Uses strictly causal SSE/SZSE `preclose` forward-cumulative `close_adj` via
    `load_baostock_cn_panel` (eliminating survivorship bias vs legacy `all_cn_pre2006_daily`).
    Does NOT emit `adjusted_v31` bridge anchors (BaoStock `close_adj` is forward-cumulative
    rather than backward v3.1 scale; true `adjusted_v31` anchors come from `all_cn_pre2006_daily`).
    """
    from mars_titan.data.us_delisted_parity_v14 import (
        load_baostock_cn_panel,
        load_baostock_trade_dates,
    )

    root = Path(baostock_root)
    if not root.is_dir():
        return None
    dates, _ = load_baostock_trade_dates(root, start_date="1990-01-01", end_date_exclusive=cut_date)
    if not dates:
        return None
    panel = load_baostock_cn_panel(root, session_dates=dates, min_obs_days=20, max_workers=12)
    c_adj = np.asarray(panel["close_adj"], dtype=np.float64)
    tickers = list(panel["tickers"])
    if c_adj.size == 0 or not tickers:
        return None
    t_idx, j_idx = np.nonzero(np.isfinite(c_adj) & (c_adj > 0.0))
    if t_idx.size == 0:
        return None
    order = np.lexsort((t_idx, j_idx))
    t_idx, j_idx = t_idx[order], j_idx[order]
    dates_arr = np.asarray(dates, dtype=object)
    tks_arr = np.asarray(tickers, dtype=object)
    df = pd.DataFrame(
        {
            "ticker": tks_arr[j_idx],
            "session_date": dates_arr[t_idx],
            "adj_close": c_adj[t_idx, j_idx],
        }
    )
    assert_sealed(df["session_date"], cut_date, "CN baostock century frame")
    limit = RETURN_LIMIT[tier]
    prev = df.groupby("ticker", sort=False)["adj_close"].shift(1)
    df["ret_1d"] = (df["adj_close"] / prev) - 1.0
    valid, reason = _absent_reason(df["ret_1d"].to_numpy(), prev.to_numpy(), limit)
    stats.setdefault("sources", {})[f"{tier}_baostock"] = _source_counts(
        df, "adj_close", valid, reason, limit
    )
    has_close = np.isfinite(df["adj_close"].to_numpy(dtype=np.float64))
    keep = has_close if cfg.keep_invalid_as_absent else valid
    out = df.loc[keep].copy()
    out = out.rename(columns={"session_date": "date", "ticker": "asset"})
    out["asset_tier"] = tier
    out = out[BASE_COLUMNS]
    if not cfg.tracked:
        return out
    out["ret_1d"] = np.where(valid[keep], out["ret_1d"].to_numpy(dtype=np.float64), np.nan)
    return _track(out, valid=valid[keep], reason=reason[keep])


def detect_split_like_shifts(
    tape: pd.DataFrame, rule: SplitRule
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Flag split-like overnight level shifts on raw tape rows sorted by (ticker, session_date).

    Returns the boolean flag, the matched ratio label ('' when none) and the diagnostics used
    (gap, dollar-volume multiple, intraday move, range). Strictly causal: day t is judged with
    its own bar and with rows of the same ticker before t only.
    """
    grp = tape.groupby("ticker", sort=False)
    close = tape["raw_rth_close"].to_numpy(dtype=np.float64)
    opn = tape["raw_rth_open"].to_numpy(dtype=np.float64)
    high = tape["raw_rth_high"].to_numpy(dtype=np.float64)
    low = tape["raw_rth_low"].to_numpy(dtype=np.float64)
    bars = tape["n_bars_1m_rth"].to_numpy(dtype=np.float64)
    prev_close = grp["raw_rth_close"].shift(1).to_numpy(dtype=np.float64)
    prev_bars = grp["n_bars_1m_rth"].shift(1).to_numpy(dtype=np.float64)
    dollar = tape["raw_rth_volume"] * tape["raw_rth_close"]
    prev_dollar = dollar.groupby(tape["ticker"], sort=False).shift(1)
    med = (
        prev_dollar.groupby(tape["ticker"], sort=False)
        .rolling(int(rule.volume_window), min_periods=int(rule.volume_min_obs))
        .median()
        .reset_index(level=0, drop=True)
        .reindex(tape.index)
        .to_numpy(dtype=np.float64)
    )
    dv = dollar.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = opn / prev_close
        intraday = np.abs(close / opn - 1.0)
        hl_range = high / low - 1.0
        dv_multiple = dv / med
        calm = (
            (prev_close >= float(rule.min_prev_close))
            & (bars >= float(rule.min_bars_1m))
            & (prev_bars >= float(rule.min_bars_1m))
            & (dv <= float(rule.max_dollar_volume_multiple) * med)
            & (intraday <= float(rule.max_abs_intraday_move))
            & (hl_range <= float(rule.max_high_low_range))
        )
        label = np.full(len(tape), "", dtype=object)
        best = np.full(len(tape), np.inf, dtype=np.float64)
        for name, ratio in rule.ratios:
            err = gap / float(ratio) - 1.0
            hit = calm & (err >= -float(rule.tol_below)) & (err <= float(rule.tol_above))
            hit &= np.abs(err) < best
            label[hit] = name
            best[hit] = np.abs(err[hit])
    flag = label != ""
    diag = {"gap": gap, "dv_multiple": dv_multiple, "intraday": intraday, "hl_range": hl_range}
    return flag, label, diag


def _split_event_counts(
    dates: np.ndarray, label: np.ndarray, flag: np.ndarray, valid_before: np.ndarray
) -> dict[str, Any]:
    """Events flagged by year and ratio, and how many the tier limit had already removed."""
    ev = pd.DataFrame(
        {
            "year": pd.Series(dates[flag], dtype="object").str.slice(0, 4).to_numpy(),
            "ratio": label[flag],
            "over_limit": ~valid_before[flag],
        }
    )
    by_year: dict[str, dict[str, int]] = {}
    for (yr, ratio), n in ev.groupby(["year", "ratio"]).size().items():
        by_year.setdefault(str(yr), {})[str(ratio)] = int(n)
    new = ev.loc[~ev["over_limit"]]
    return {
        "split_events_flagged": int(flag.sum()),
        "split_events_already_over_limit": int(ev["over_limit"].sum()),
        "split_events_newly_absent": int(len(new)),
        "split_events_by_ratio": {str(k): int(v) for k, v in ev["ratio"].value_counts().items()},
        "split_events_newly_absent_by_ratio": {
            str(k): int(v) for k, v in new["ratio"].value_counts().items()
        },
        "split_events_newly_absent_by_year": {
            str(k): int(v) for k, v in new["year"].value_counts().sort_index().items()
        },
        "split_events_by_year_ratio": {k: by_year[k] for k in sorted(by_year)},
    }


def _tape_frame(
    m92_dir: Path,
    cut_date: str,
    cfg: CenturyTapeConfig,
    stats: dict[str, Any],
    anchors: list[pd.DataFrame],
) -> pd.DataFrame | None:
    """Raw (unadjusted) 1992-1999 tape of every listed symbol, including the delisted ones."""
    if not m92_dir.is_dir():
        return None
    cols = ["ticker", "session_date", "raw_rth_close"]
    need_bars = cfg.detect_splits or cfg.quality_flags
    if cfg.detect_splits:
        cols += ["raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_volume"]
    if need_bars:
        cols += ["n_bars_1m_rth"]
    parts = [
        _read_sealed(pf, cols, "session_date", cut_date) for pf in sorted(m92_dir.glob("*.parquet"))
    ]
    if not parts:
        return None
    d92 = pd.concat(parts, ignore_index=True)
    del parts
    d92 = d92.loc[d92["session_date"] < cut_date].sort_values(["ticker", "session_date"])
    prev = d92.groupby("ticker", sort=False)["raw_rth_close"].shift(1)
    d92["ret_1d"] = (d92["raw_rth_close"] / prev) - 1.0
    limit = RETURN_LIMIT[TIER_TAPE]
    prev_np = prev.to_numpy(dtype=np.float64)
    valid, reason = _absent_reason(d92["ret_1d"].to_numpy(), prev_np, limit)
    src = _source_counts(d92, "raw_rth_close", valid, reason, limit)
    stats.setdefault("sources", {})[TIER_TAPE] = src
    split_label: np.ndarray | None = None
    if cfg.detect_splits:
        flag, split_label, _ = detect_split_like_shifts(d92, cfg.split_rule)
        dates_np = d92["session_date"].astype(object).to_numpy()
        src.update(_split_event_counts(dates_np, split_label, flag, valid))
        reason[flag] |= ABSENT_SPLIT
        valid = valid & ~flag
    if cfg.bridge:
        anchors.append(_anchor_frame(d92, "raw_rth_close", "raw_tape"))
    has_close = np.isfinite(d92["raw_rth_close"].to_numpy(dtype=np.float64))
    keep = has_close if cfg.keep_invalid_as_absent else valid
    bars_np = d92["n_bars_1m_rth"].to_numpy(dtype=np.int64)[keep] if need_bars else None
    out = d92.loc[keep].copy()
    del d92
    out = out.rename(columns={"session_date": "date", "ticker": "asset"})
    out["asset_tier"] = TIER_TAPE
    out = out[BASE_COLUMNS]
    if not cfg.tracked:
        return out
    out["ret_1d"] = np.where(valid[keep], out["ret_1d"].to_numpy(dtype=np.float64), np.nan)
    return _track(
        out,
        valid=valid[keep],
        reason=reason[keep],
        prev_close_raw=prev_np[keep],
        n_bars=bars_np,
        split_ratio=None if split_label is None else split_label[keep],
    )


# --------------------------------------------------------------------------------------------
# Bridge from the cut date to the eve of the first valid modern session
# --------------------------------------------------------------------------------------------


def load_bridge_inputs(
    panel_dir: Path,
    prepared_root: Path,
    market: str,
    *,
    min_active: int = 16,
    min_finite_targets: int = 8,
) -> BridgeInputs:
    """Bridge calendar and universe from the modern panel grid (read-only, strictly pre-2024).

    The first valid modern session is the first one with at least min_active active assets and
    at least min_finite_targets finite targets; the bridge covers the sessions before it.
    """
    mkt = validate_market_fm8(market)
    pdir = Path(panel_dir)
    epochs = np.load(pdir / "session_epochs.npy").astype(np.int64)
    if epochs.size == 0 or int(epochs.max()) >= SEAL_EPOCH_DAY:
        raise RuntimeError(f"seal violation or empty modern panel grid in {pdir}")
    n_sess = int(epochs.shape[0])
    head = min(n_sess, 400)
    active = np.asarray(np.load(pdir / "active_mask.npy", mmap_mode="r")[:head]).reshape(head, -1)
    ok = active.sum(axis=1) >= int(min_active)
    tgt_path = pdir / "target_y.npy"
    if tgt_path.exists():
        tgt = np.asarray(np.load(tgt_path, mmap_mode="r")[:head]).reshape(head, -1)
        fin = np.isfinite(tgt)
        if fin.shape == active.shape:
            fin = fin & active.astype(bool)
        ok = ok & (fin.sum(axis=1) >= int(min_finite_targets))
    if not ok.any():
        raise RuntimeError(f"no valid modern session among the first {head} of {pdir}")
    first = int(np.argmax(ok))
    tickers = json.loads((pdir / "tickers.json").read_text(encoding="utf-8"))
    if not isinstance(tickers, list):
        raise RuntimeError(f"tickers.json of {pdir} is not a list")
    ref = pd.Timestamp("1970-01-01")
    dates = [str((ref + pd.Timedelta(days=int(d))).date()) for d in epochs[: first + 1]]
    cut = CUT_DATES[mkt]
    if dates[0] < cut:
        raise RuntimeError(f"modern panel {pdir} starts at {dates[0]} before the cut {cut}")
    if dates != sorted(set(dates)):
        raise RuntimeError(f"modern panel sessions of {pdir} are not strictly increasing")
    return BridgeInputs(
        tickers=tuple(str(t) for t in tickers),
        sessions=tuple(dates[:first]),
        first_modern_valid_date=dates[first],
        prepared_market_dir=Path(prepared_root) / mkt,
    )


def _read_modern_prices(path: Path, lo: str, hi: str) -> pd.DataFrame | None:
    """Daily bars of one modern ticker for lo <= session <= hi and nothing else."""
    if not path.exists():
        return None
    tb = pq.read_table(path, columns=["session", "open", "high", "low", "close"])
    sess = pc.cast(tb["session"], pa.string())
    mask = pc.and_(pc.greater_equal(sess, lo), pc.less_equal(sess, hi))
    cols = {"date": sess}
    for name in ("open", "high", "low", "close"):
        cols[name] = pc.cast(tb[name], pa.float64())
    tb = pa.table(cols).filter(mask)
    if tb.num_rows == 0:
        return None
    return tb.to_pandas()


def _on_fraction_grid(values: np.ndarray, denominator: int = 256, tol: float = 1e-3) -> bool:
    """True when every price is a multiple of 1/denominator (the pre-decimal US quote grid)."""
    v = np.asarray(values, dtype=np.float64) * float(denominator)
    return bool(v.size) and bool(np.all(np.abs(v - np.round(v)) <= tol))


def _bridge_frame(
    bridge: BridgeInputs,
    mkt: str,
    cut_date: str,
    anchors: list[pd.DataFrame],
    cfg: CenturyTapeConfig,
    stats: dict[str, Any],
    like: pd.DataFrame,
) -> pd.DataFrame | None:
    """Rows of the modern universe from the cut date to the first valid modern session.

    The rows dated on the first valid modern session only carry the target of the last bridge
    session and are dropped before anything is written. A ticker continues its tape series when
    its first bridge return, computed with its last tape close, is plausible and both closes are
    on the same scale; otherwise it starts a fresh series and is marked as not spliced.
    """
    lo, hi = cut_date, bridge.first_modern_valid_date
    if not (lo <= hi < SEAL_DATE):
        raise RuntimeError(f"bridge window [{lo}, {hi}] is not inside [{lo}, {SEAL_DATE})")
    allowed = sorted(set(bridge.sessions) | {hi})
    assert_sealed(allowed, hi, "bridge calendar", inclusive=True)
    tier = TIER_BRIDGE[mkt]
    paths = [bridge.prepared_market_dir / t / "prices.parquet" for t in bridge.tickers]
    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(lambda p: _read_modern_prices(p, lo, hi), paths))
    frames = []
    for tick, tb in zip(bridge.tickers, tables, strict=True):
        if tb is not None:
            tb["asset"] = tick
            frames.append(tb)
    bstats = stats.setdefault("bridge", {})
    bstats["first_modern_valid_date"] = hi
    bstats["modern_tickers"] = len(bridge.tickers)
    bstats["modern_tickers_with_prices_in_window"] = len(frames)
    if not frames:
        return None
    px = pd.concat(frames, ignore_index=True)
    del frames, tables
    px["date"] = px["date"].astype(object)
    px["asset"] = px["asset"].astype(object)
    assert_sealed(px["date"], hi, "modern prices", inclusive=True)
    off_calendar = ~px["date"].isin(allowed).to_numpy()
    bstats["rows_dropped_not_in_modern_calendar"] = int(off_calendar.sum())
    px = px.loc[~off_calendar & np.isfinite(px["close"].to_numpy(dtype=np.float64))]
    px = px.sort_values(["asset", "date"], kind="mergesort").reset_index(drop=True)
    close = px["close"].to_numpy(dtype=np.float64)
    asset_np = px["asset"].to_numpy()
    prev = px.groupby("asset", sort=False)["close"].shift(1).to_numpy(dtype=np.float64).copy()
    first_idx = np.flatnonzero(np.isnan(prev))

    anchor = pd.concat(anchors, ignore_index=True) if anchors else pd.DataFrame()
    if len(anchor):
        # Last tape row of each asset; on equal dates the adjusted source wins (as in the panel).
        anchor["prio"] = (anchor["anchor_scale"] != "adjusted_v31").astype(np.int8)
        anchor = anchor.sort_values(["asset", "anchor_date", "prio"], ascending=[True, False, True])
        anchor = anchor.drop_duplicates(subset=["asset"], keep="first").set_index("asset")
    status: dict[str, str] = {}
    splice_ret: dict[str, float] = {}
    limit_s = float(cfg.bridge_max_abs_splice_return)
    max_gap = int(cfg.bridge_max_raw_anchor_gap_days)
    date_np = px["date"].to_numpy()
    ohlc = px[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    for i in first_idx.tolist():
        tick = str(asset_np[i])
        if not len(anchor) or tick not in anchor.index:
            status[tick] = "new_in_bridge"
            continue
        a_close = float(anchor.at[tick, "anchor_close"])
        r = close[i] / a_close - 1.0 if a_close > 0 else float("nan")
        plausible = bool(np.isfinite(r)) and abs(r) < limit_s
        if str(anchor.at[tick, "anchor_scale"]) == "adjusted_v31":
            ok = plausible
            why = "spliced" if ok else "not_spliced_implausible_return"
        else:
            # A raw tape close and an adjusted modern close share a scale only if the modern
            # series is unadjusted: its first bar then sits on the pre-decimal quote grid (an
            # adjusted price practically never does). Judged with that single day, and only
            # when the tape close is recent enough to be the same listing.
            gap = pd.Timestamp(str(date_np[i])) - pd.Timestamp(str(anchor.at[tick, "anchor_date"]))
            recent = int(gap.days) <= max_gap
            same_scale = _on_fraction_grid(ohlc[i])
            ok = plausible and same_scale and recent
            if ok:
                why = "spliced_raw_scale_verified"
            elif not recent:
                why = "not_spliced_stale_raw_anchor"
            elif not same_scale:
                why = "not_spliced_raw_tape_vs_adjusted_scale"
            else:
                why = "not_spliced_implausible_return"
        status[tick] = why
        if ok:
            prev[i] = a_close
            splice_ret[tick] = float(r)
    not_spliced = sorted(t for t, s in status.items() if s.startswith("not_spliced"))
    series_key = asset_np.copy()
    if not_spliced:
        sel = px["asset"].isin(not_spliced).to_numpy()
        series_key[sel] = series_key[sel] + (SERIES_SEPARATOR + "bridge")
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = close / prev - 1.0
    valid, reason = _absent_reason(ret, prev, RETURN_LIMIT[tier])
    counts = pd.Series(list(status.values()), dtype="object").value_counts()
    bstats["splice_status"] = {str(k): int(v) for k, v in counts.items()}
    sr = np.array(list(splice_ret.values()), dtype=np.float64)
    if sr.size:
        qs = np.quantile(sr, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        bstats["splice_return_quantiles_1_5_25_50_75_95_99"] = [round(float(q), 5) for q in qs]
        bstats["splice_return_abs_ge_10pct"] = int((np.abs(sr) >= 0.10).sum())
    bstats["not_spliced_tickers"] = {t: status[t] for t in not_spliced}
    bstats["rows_read_in_window"] = int(len(px))
    bstats["rows_valid_return"] = int(valid.sum())
    bstats["rows_return_over_limit"] = int(((reason & ABSENT_OVER_LIMIT) > 0).sum())
    bstats["return_limit"] = float(RETURN_LIMIT[tier])
    keep = np.ones(len(px), dtype=bool) if cfg.keep_invalid_as_absent else valid
    str_dtype = like["asset"].dtype
    out = pd.DataFrame(
        {
            "date": pd.array(px["date"].to_numpy()[keep], dtype=like["date"].dtype),
            "asset": pd.array(asset_np[keep], dtype=str_dtype),
            "ret_1d": np.where(valid, ret, np.nan)[keep],
        }
    )
    out["asset_tier"] = tier
    out = _track(out[BASE_COLUMNS], valid=valid[keep], reason=reason[keep])
    out["_series"] = pd.array(series_key[keep], dtype=str_dtype)
    out["_target_only"] = (px["date"] == hi).to_numpy()[keep]
    splice = np.array([status.get(str(t), "") for t in asset_np], dtype=object)[keep]
    out["bridge_splice"] = pd.array(splice, dtype=str_dtype)
    return out


# --------------------------------------------------------------------------------------------
# Calendar and regime features
# --------------------------------------------------------------------------------------------


def market_calendar(
    dates: pd.Series, *, thin_fraction: float, window: int, min_obs: int
) -> tuple[list[str], list[str]]:
    """Sessions of the market calendar and the dates left out as too thin to be a session.

    A date is a session when its number of rows is at least thin_fraction times the median of
    the previous window dates (trailing, so the verdict on a date never uses later data); stray
    rows on a market holiday do not create a session.
    """
    counts = dates.astype(object).value_counts().sort_index()
    med = counts.shift(1).rolling(int(window), min_periods=int(min_obs)).median()
    keep = (med.isna() | (counts >= float(thin_fraction) * med)).to_numpy()
    idx = np.asarray(counts.index, dtype=object)
    return [str(d) for d in idx[keep]], [str(d) for d in idx[~keep]]


def _rows_up_to(tb: pa.Table, date_cols: Sequence[str], limit: str) -> pa.ChunkedArray:
    """Mask of the rows whose listed date columns are all at or before limit (YYYY-MM-DD)."""
    mask: Any = None
    for name in date_cols:
        if name not in tb.column_names:
            continue
        col = tb[name]
        typ = col.type
        if pa.types.is_integer(typ):
            ok = pc.less_equal(col, int(limit.replace("-", "")))
        elif pa.types.is_timestamp(typ) or pa.types.is_date(typ):
            ok = pc.less_equal(pc.cast(col, pa.timestamp("us")), pa.scalar(pd.Timestamp(limit)))
        elif pa.types.is_string(typ) or pa.types.is_large_string(typ):
            ok = pc.less_equal(pc.utf8_slice_codeunits(col, 0, 10), limit)
        else:
            raise RuntimeError(f"cannot seal column {name!r} of type {typ}")
        ok = pc.fill_null(ok, False)
        mask = ok if mask is None else pc.and_(mask, ok)
    if mask is None:
        raise RuntimeError(f"no date column to seal among {list(date_cols)} in {tb.column_names}")
    return mask


SHILLER_CAPE_MIN_PIT_LAG_DAYS: int = 120


def shiller_cape_availability_dates(
    month_str_series: pd.Series,
    lag_months: int = 4,
) -> pd.Series:
    """Compute Shiller CAPE PIT availability timestamps (§16.4: ``month_end(M) + 120d``).

    Default ``lag_months=4`` enforces ``>= 120`` calendar days strictly AFTER ``month_end(M)``
    (e.g., ``2023-08`` -> ``2023-08-31 + 120d = 2023-12-29``; ``2023-09`` -> ``2024-01-28``),
    preventing lookahead from Shiller's linear interpolation of quarterly corporate earnings.
    Legacy ``lag_months=1`` is allowed solely for ``CenturyTapeConfig.reference()`` v10 parity.
    """
    month_start = pd.to_datetime(month_str_series.astype(str).str.slice(0, 7) + "-01")
    lag_m = int(lag_months)
    if lag_m <= 1:
        return month_start + pd.offsets.MonthBegin(1)
    month_end = month_start + pd.offsets.MonthEnd(0)
    min_days = max(SHILLER_CAPE_MIN_PIT_LAG_DAYS, 30 * lag_m)
    return month_end + pd.Timedelta(days=min_days)


def _regime_frame(
    dates_sorted: list[str],
    lake_v10_dir: Path,
    mkt: str,
    stats: dict[str, Any],
    stage_parent: Path,
    *,
    shiller_cape_pit_lag_months: int = 1,
    include_revised_shiller_proxy: bool = True,
) -> pd.DataFrame:
    """Regime and macro features by date with the reference functions, fed sealed copies.

    Every source is copied to a staging folder keeping only rows dated up to the last session
    (so nothing later, and nothing from 2024 on, enters the as-of alignment); the alignment and
    the causal expanding standardisation are the reference ones.
    """
    limit = max(dates_sorted)
    assert_sealed([limit], SEAL_DATE, "session dates")
    cent_root = lake_v10_dir / "century_pre2000"
    sealed: dict[str, dict[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="_sealed_regime_", dir=stage_parent) as tmp:
        stage = Path(tmp)
        for rel, date_cols in _REGIME_SOURCES.items():
            src = lake_v10_dir / rel
            if not src.exists():
                continue
            tb = pq.read_table(src)
            kept = tb.filter(_rows_up_to(tb, date_cols, limit))
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(kept, dst)
            sealed[rel] = {"rows": int(tb.num_rows), "rows_kept": int(kept.num_rows)}
        macro_reg, _ = _load_v10_regime_features(dates_sorted, stage, mkt)
    # Shiller CAPE (1871+): excluded (zeroed) by default under strict PIT (P0-7);
    # when opted in via include_revised_shiller_proxy=True, enforces +4M (>= 120d) lag
    # (reference() uses +1M). FRED AAA/BAA credit spread (1919+) uses +1M publication lag.
    sh_p = cent_root / "US" / "century_macro_1871" / "shiller_ie_data_1871.parquet"
    sh_cape = np.zeros(len(dates_sorted), dtype=np.float32)
    if include_revised_shiller_proxy and sh_p.exists():
        sh_df = _read_sealed(sh_p, ["date", "cape"], "date", limit[:7], inclusive=True)
        sh_df["avail"] = shiller_cape_availability_dates(
            sh_df["date"], lag_months=shiller_cape_pit_lag_months
        )
        sh_cape = causal_expanding_zscore_1d(
            _align_asof_series_to_dates(dates_sorted, sh_df, "avail", "cape")
        )
    stats["shiller_cape_pit_lag_months"] = int(shiller_cape_pit_lag_months)
    stats["shiller_cape_min_lag_days_from_month_end"] = (
        SHILLER_CAPE_MIN_PIT_LAG_DAYS if int(shiller_cape_pit_lag_months) >= 4 else 1
    )
    stats["shiller_cape_provenance"] = "REVISED_HISTORICAL_PROXY"
    stats["shiller_cape_strict_pit_eligible"] = False
    stats["shiller_cape_excluded_strict_pit"] = not bool(include_revised_shiller_proxy)
    cred_spread = np.zeros(len(dates_sorted), dtype=np.float32)
    aaa_p = cent_root / "US" / "century_macro_1871" / "fred_AAA.parquet"
    baa_p = cent_root / "US" / "century_macro_1871" / "fred_BAA.parquet"
    if aaa_p.exists() and baa_p.exists():
        a_df = _read_sealed(aaa_p, None, "date", limit, inclusive=True)
        b_df = _read_sealed(baa_p, None, "date", limit, inclusive=True)
        a_df["avail"] = pd.to_datetime(a_df["date"], errors="coerce") + pd.offsets.MonthBegin(1)
        b_df["avail"] = pd.to_datetime(b_df["date"], errors="coerce") + pd.offsets.MonthBegin(1)
        a_arr = _align_asof_series_to_dates(dates_sorted, a_df, "avail", "value")
        b_arr = _align_asof_series_to_dates(dates_sorted, b_df, "avail", "value")
        cred_spread = causal_expanding_zscore_1d(b_arr - a_arr)
    stats["sealed_regime_sources"] = sealed
    reg_df = pd.DataFrame(macro_reg, columns=list(V10_REGIME_NAMES))
    reg_df["date"] = dates_sorted
    reg_df["century_shiller_cape_z"] = sh_cape
    reg_df["century_credit_spread_baa_aaa_z"] = cred_spread
    return reg_df


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------


def _finalize_tracked_columns(
    comb: pd.DataFrame, cfg: CenturyTapeConfig, stats: dict[str, Any], cut_date: str
) -> pd.DataFrame:
    """Turn the bookkeeping of the tracked build into parquet columns and manifest counts."""
    reason = comb["ret_absent_reason"].to_numpy(dtype=np.int8)
    absent = ~np.isfinite(comb["ret_1d"].to_numpy(dtype=np.float64))
    pre = (comb["date"] < cut_date).to_numpy()
    split = (reason & ABSENT_SPLIT) > 0
    stats["rows"] = {
        "total": int(len(comb)),
        "before_cut": int(pre.sum()),
        "bridge": int((~pre).sum()),
        "return_absent": int(absent.sum()),
        "return_absent_first_row_of_series": int(
            (absent & ((reason & ABSENT_FIRST_ROW) > 0)).sum()
        ),
        "return_absent_non_finite": int((absent & ((reason & ABSENT_NON_FINITE) > 0)).sum()),
        "return_absent_over_limit": int((absent & ((reason & ABSENT_OVER_LIMIT) > 0)).sum()),
        "return_absent_split_detected": int((absent & split).sum()),
        "return_absent_split_only": int(
            (absent & split & ((reason & ABSENT_OVER_LIMIT) == 0)).sum()
        ),
    }
    if "target_absent_reason" in comb.columns:
        tr = comb["target_absent_reason"].to_numpy(dtype=np.int8)
        stats["targets"] = {
            "rows_with_target": int((tr == TARGET_OK).sum()),
            "absent_series_end": int((tr == TARGET_SERIES_END).sum()),
            "absent_asset_skips_next_session": int((tr == TARGET_SKIPPED_SESSION).sum()),
            "absent_next_return_absent": int((tr == TARGET_NEXT_RETURN_ABSENT).sum()),
            "absent_date_not_a_session": int((tr == TARGET_NOT_A_SESSION).sum()),
        }
    drop = ["_valid", "_series", "_target_only"]
    if cfg.quality_flags:
        prev_raw = comb["q_prev_close_raw"].to_numpy(dtype=np.float32)
        known = np.isfinite(prev_raw)
        bars = comb["q_n_bars_1m"].to_numpy(dtype=np.int32)
        comb["q_raw_price_known"] = known
        comb["q_prev_close_lt_1"] = known & (prev_raw < 1.0)
        comb["q_prev_close_lt_5"] = known & (prev_raw < 5.0)
        stats["quality_flags"] = {
            "rows_with_raw_price": int(known.sum()),
            "rows_prev_close_lt_1": int((known & (prev_raw < 1.0)).sum()),
            "rows_prev_close_lt_5": int((known & (prev_raw < 5.0)).sum()),
            "rows_with_bar_count": int((bars >= 0).sum()),
            "rows_with_fewer_than_5_bars": int(((bars >= 0) & (bars < 5)).sum()),
            "rows_excluded_by_flags": 0,
        }
    else:
        drop += ["q_prev_close_raw", "q_n_bars_1m"]
    if not cfg.detect_splits:
        drop += ["split_ratio"]
    if not cfg.bridge:
        drop += ["bridge_splice"]
    return comb.drop(columns=drop)


def apply_causal_beta_hedge_to_century_sessions(
    sessions: Sequence[dict[str, Any]],
    *,
    history: int = 252,
    minimum: int = 63,
    clip_factor_ret: float = 0.50,
    max_raw_abs_ret: float = 2.0,
) -> list[dict[str, Any]]:
    """Apply strictly causal beta-hedging `r_cc[t+1] - beta_t * f_cc[t+1]` (NO `-alpha_t`).

    Matches V14 modern tradable target semantics (`compute_causal_residual_targets_v14`) so
    `US/century` (1926-1999) and `CN/century` (1990-2005) have zero target distribution jump
    at the splice into `modern`:
      - At session `t`, `s_t["y"]` holds raw next-session close-to-close return `r_cc[t+1]`.
      - All realized returns strictly `<= t` (`s_0["y"] .. s_{t-1}["y"]`) populate a `history`-
        session circular buffer (`[t-history+1 .. t]`).
      - Unbiased centered OLS slope `beta_t = Cov(r, f) / Var(f)` is estimated strictly from `<= t`
        when `cnt >= minimum` and `var(f) > eps`; during the first `minimum` (63d) warmup sessions
        (or if `var(f) <= eps`), falls back to `beta_t = 1.0` -> exact `r_cc[t+1] - f_cc[t+1]`.
      - NEVER subtracts `-alpha_t` (zero phantom-alpha drift!). Quarantines corrupt prints
        `|r_cc| > max_raw_abs_ret` from both the OLS fit and emitted target.
    """
    n_sess = len(sessions)
    if n_sess == 0:
        return []
    hist = int(history)
    min_obs = int(minimum)
    if not 2 <= min_obs <= hist:
        raise ValueError("Require 2 <= minimum <= history")
    clip_f = float(clip_factor_ret)
    max_abs_r = float(max_raw_abs_ret)
    eps_var = float(np.finfo(np.float64).eps)

    # Map all asset identifiers present across sessions to dense integer IDs [0 .. n_u - 1]
    asset_to_id: dict[str, int] = {}
    sess_ids: list[np.ndarray] = []
    for s in sessions:
        raw_y = s["y"].numpy() if isinstance(s["y"], torch.Tensor) else np.asarray(s["y"])
        n_a = int(raw_y.shape[0])
        raw_assets = s.get("assets")
        if isinstance(raw_assets, list | tuple) and len(raw_assets) == n_a:
            ids = np.empty(n_a, dtype=np.int64)
            for idx_a, tk in enumerate(raw_assets):
                key = str(tk)
                uid = asset_to_id.get(key)
                if uid is None:
                    uid = len(asset_to_id)
                    asset_to_id[key] = uid
                ids[idx_a] = uid
        else:
            ids = np.empty(n_a, dtype=np.int64)
            for idx_a in range(n_a):
                key = f"__idx_{idx_a}"
                uid = asset_to_id.get(key)
                if uid is None:
                    uid = len(asset_to_id)
                    asset_to_id[key] = uid
                ids[idx_a] = uid
        sess_ids.append(ids)

    n_u = len(asset_to_id)
    v_buf = np.zeros((hist, n_u), dtype=bool)
    r_buf = np.zeros((hist, n_u), dtype=np.float64)
    f_buf = np.zeros(hist, dtype=np.float64)

    cnt = np.zeros(n_u, dtype=np.float64)
    sx = np.zeros(n_u, dtype=np.float64)
    sy = np.zeros(n_u, dtype=np.float64)
    sxx = np.zeros(n_u, dtype=np.float64)
    sxy = np.zeros(n_u, dtype=np.float64)

    def _recompute_sums() -> None:
        v_f = v_buf.astype(np.float64)
        f_col = f_buf[:, None]
        np.sum(v_f, axis=0, out=cnt)
        np.sum(v_f * f_col, axis=0, out=sx)
        np.sum(r_buf, axis=0, out=sy)
        np.sum(v_f * (f_col * f_col), axis=0, out=sxx)
        np.sum(r_buf * f_col, axis=0, out=sxy)

    out_sessions: list[dict[str, Any]] = []
    for t, (s, ids) in enumerate(zip(sessions, sess_ids, strict=True)):
        raw_y_np = (
            s["y"].detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(s["y"], torch.Tensor)
            else np.asarray(s["y"], dtype=np.float64)
        )
        ok_y = np.isfinite(raw_y_np)
        if max_abs_r > 0.0:
            ok_y &= np.abs(raw_y_np) <= max_abs_r

        # Causal equal-weighted next-session market return f_cc[t+1]
        if bool(ok_y.any()):
            f_nxt = float(np.mean(np.clip(raw_y_np[ok_y], -clip_f, clip_f)))
        else:
            f_nxt = float("nan")

        # Causal OLS beta_t estimated strictly from realized returns <= t (warmup -> beta = 1.0)
        c_i = cnt[ids]
        c_safe = np.maximum(c_i, 1.0)
        mx = sx[ids] / c_safe
        my = sy[ids] / c_safe
        var_x_sum = np.maximum(sxx[ids] - c_i * mx * mx, 0.0)
        var_x = var_x_sum / c_safe
        cov_xy_sum = sxy[ids] - c_i * mx * my
        fit_ok = (c_i >= float(min_obs)) & (var_x > eps_var)
        beta_eff = np.where(fit_ok, cov_xy_sum / np.where(fit_ok, var_x_sum, 1.0), 1.0)

        if np.isfinite(f_nxt):
            y_hedged = np.where(ok_y, raw_y_np - beta_eff * f_nxt, np.nan).astype(np.float32)
        else:
            y_hedged = np.full(raw_y_np.shape, np.nan, dtype=np.float32)

        y_valid_new = np.isfinite(y_hedged)
        s_out = dict(s)
        s_out["y"] = torch.from_numpy(y_hedged)
        s_out["y_valid"] = torch.from_numpy(y_valid_new)
        out_sessions.append(s_out)

        # Advance strictly causal window to t+1 AFTER emitting session t's target
        slot = t % hist
        ev = np.nonzero(v_buf[slot])[0]
        if ev.size > 0:
            f_old = f_buf[slot]
            r_old = r_buf[slot, ev]
            cnt[ev] -= 1.0
            sx[ev] -= f_old
            sy[ev] -= r_old
            sxx[ev] -= f_old * f_old
            sxy[ev] -= f_old * r_old
            v_buf[slot, ev] = False
            r_buf[slot, ev] = 0.0
        if np.isfinite(f_nxt) and bool(ok_y.any()):
            ins = ids[ok_y]
            r_ins = raw_y_np[ok_y]
            f_buf[slot] = f_nxt
            v_buf[slot, ins] = True
            r_buf[slot, ins] = r_ins
            cnt[ins] += 1.0
            sx[ins] += f_nxt
            sy[ins] += r_ins
            sxx[ins] += f_nxt * f_nxt
            sxy[ins] += f_nxt * r_ins
        else:
            f_buf[slot] = 0.0

        # Periodic exact recompute eliminates cumulative float64 cancellation drift over 19k+ days
        if (t + 1) % 2048 == 0:
            _recompute_sums()

    return out_sessions


def build_century_tape_v13(
    lake_v10_dir: Path,
    out_dir: Path,
    market: str,
    config: CenturyTapeConfig | None = None,
    *,
    bridge_inputs: BridgeInputs | None = None,
    baostock_root: Path | None = None,
) -> dict[str, Any]:
    """Build the historical tape of one market with the v13 corrections (see module docstring)."""
    cfg = config if config is not None else CenturyTapeConfig()
    mkt = validate_market_fm8(market)
    if mkt != "US":
        # CN prices are already adjusted and there is no raw tape: corrections 2 and 3 are moot.
        cfg = replace(cfg, detect_splits=False, quality_flags=False)
    lake_v10_dir = Path(lake_v10_dir)
    out_dir = Path(out_dir)
    cent_root = lake_v10_dir / "century_pre2000"
    out_dir.mkdir(parents=True, exist_ok=True)
    cut_date = str(cfg.cut_date) if cfg.cut_date else CUT_DATES[mkt]
    if cfg.bridge and bridge_inputs is None:
        raise ValueError("config.bridge is on but no bridge_inputs were given")
    stats: dict[str, Any] = {}
    anchors: list[pd.DataFrame] = []

    panel_frames: list[pd.DataFrame] = []
    if mkt == "US":
        # 1. Zero-survivorship CRSP 49 industries + 25 size/value daily (1926..1999)
        for fr in _crsp_frames(cent_root, cut_date):
            if cfg.tracked:
                n = len(fr)
                fr = _track(
                    fr.copy(), valid=np.ones(n, dtype=bool), reason=np.zeros(n, dtype=np.int8)
                )
            panel_frames.append(fr)
        # 2. US individual equities with adjusted close (1962-1999)
        p_us62 = cent_root / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
        f62 = _adjusted_equity_frame(p_us62, cut_date, TIER_US62, cfg, stats, anchors)
        if f62 is not None:
            panel_frames.append(f62)
        # 3. Delisted-inclusive raw tape 1992-1999
        m92_dir = cent_root / "US" / "intraday_1992_1999" / "1d_micro"
        f92 = _tape_frame(m92_dir, cut_date, cfg, stats, anchors)
        if f92 is not None:
            panel_frames.append(f92)
    else:  # CN 1990..<cut_date> (BaoStock survivorship-free primary + lake_v10 fallback)
        if baostock_root is not None:
            fbs = _baostock_cn_frame(Path(baostock_root), cut_date, TIER_CN, cfg, stats)
            if fbs is not None:
                panel_frames.append(fbs)
        p_cn90 = cent_root / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_daily.parquet"
        fcn = _adjusted_equity_frame(p_cn90, cut_date, TIER_CN, cfg, stats, anchors)
        if fcn is not None:
            panel_frames.append(fcn)

    if not panel_frames:
        return {"market": mkt, "rows": 0, "sessions": 0}
    for fr in panel_frames:
        assert_sealed(fr["date"], cut_date, f"{mkt} tape frame")

    tape_end_exclusive = cut_date
    bridge_dates: list[str] = []
    if cfg.bridge and bridge_inputs is not None:
        tape_end_exclusive = bridge_inputs.first_modern_valid_date
        bridge_dates = [*bridge_inputs.sessions, bridge_inputs.first_modern_valid_date]
        fbr = _bridge_frame(bridge_inputs, mkt, cut_date, anchors, cfg, stats, panel_frames[0])
        if fbr is not None:
            panel_frames.append(fbr)
    del anchors

    comb = pd.concat(panel_frames, ignore_index=True)
    del panel_frames
    if cfg.tracked:
        # Same priority as the reference (first source wins) among rows with a usable return;
        # a row whose return is absent never hides a usable one of a later source.
        stats["rows_before_dedup"] = int(len(comb))
        comb = _harmonize_tracked(comb)
        comb = comb.iloc[np.argsort(~comb["_valid"].to_numpy(), kind="stable")]
    # Deduplicate (date, asset) keeping adjusted/CRSP priority over raw tape
    comb = comb.drop_duplicates(subset=["date", "asset"], keep="first")
    comb = comb.sort_values(["asset", "date"], kind="mergesort").reset_index(drop=True)
    assert_sealed(comb["date"], tape_end_exclusive, f"{mkt} combined panel", inclusive=True)

    series = comb["_series"] if cfg.tracked else comb["asset"]
    # Strictly causal multi-scale technical features (1d, 5d, 21d, 63d, 252d mom + 21d/63d vol)
    g = comb.groupby(series, sort=False)["ret_1d"]
    comb["mom_5d"] = g.transform(lambda s: s.rolling(5, min_periods=2).sum())
    comb["mom_21d"] = g.transform(lambda s: s.rolling(21, min_periods=5).sum())
    comb["mom_63d"] = g.transform(lambda s: s.rolling(63, min_periods=15).sum())
    comb["mom_252d"] = g.transform(lambda s: s.rolling(252, min_periods=40).sum())
    comb["vol_21d"] = g.transform(lambda s: s.rolling(21, min_periods=5).std())
    comb["vol_63d"] = g.transform(lambda s: s.rolling(63, min_periods=15).std())
    cur_dt = pd.to_datetime(comb["date"], errors="coerce")
    nxt_dt = cur_dt.groupby(series, sort=False).shift(-1)
    gap_days = (nxt_dt - cur_dt).dt.days
    if cfg.keep_invalid_as_absent:
        # Target = return of the next session of the market calendar when the asset trades in
        # it; a later row of the asset is never used in its place.
        cal_dates, thin_dates = market_calendar(
            comb.loc[(comb["date"] < cut_date).to_numpy(), "date"],
            thin_fraction=cfg.calendar_thin_fraction,
            window=cfg.calendar_window,
            min_obs=cfg.calendar_min_obs,
        )
        cal_dates = sorted(set(cal_dates) | set(bridge_dates))
        cal_index = {d: i for i, d in enumerate(cal_dates)}
        sess_idx = comb["date"].astype(object).map(cal_index).fillna(-1).astype(np.int64)
        nxt_idx = sess_idx.groupby(series, sort=False).shift(-1).to_numpy(dtype=np.float64)
        nxt_ret = g.shift(-1).to_numpy(dtype=np.float64)
        on_cal = (sess_idx >= 0).to_numpy()
        is_next = on_cal & (nxt_idx == sess_idx.to_numpy(dtype=np.float64) + 1.0)
        comb["target_next_ret_1d"] = np.where(is_next, nxt_ret, np.nan)
        comb["target_absent_reason"] = np.select(
            [~on_cal, np.isnan(nxt_idx), ~is_next, np.isnan(nxt_ret)],
            [
                TARGET_NOT_A_SESSION,
                TARGET_SERIES_END,
                TARGET_SKIPPED_SESSION,
                TARGET_NEXT_RETURN_ABSENT,
            ],
            TARGET_OK,
        ).astype(np.int8)
        has_tgt = is_next & np.isfinite(nxt_ret)
        gap_np = gap_days.to_numpy(dtype=np.float64)
        stats["calendar"] = {
            "sessions": len(cal_dates),
            "thin_dates_not_sessions": len(thin_dates),
            "thin_dates_sample": thin_dates[:80],
            "targets_across_more_than_5_calendar_days": int((has_tgt & (gap_np > 5)).sum()),
        }
    else:
        # Reference rule: the asset's next row, when it is 1 to 5 calendar days later.
        comb["target_next_ret_1d"] = np.where(
            (gap_days >= 1) & (gap_days <= 5), g.shift(-1), np.nan
        )
    del g, series, cur_dt, nxt_dt, gap_days

    if cfg.tracked:
        # Rows of the first valid modern session only lend their return as a target.
        target_only = comb["_target_only"].to_numpy(dtype=bool)
        stats["rows_target_only_dropped"] = int(target_only.sum())
        if target_only.any():
            comb = comb.loc[~target_only].reset_index(drop=True)
    assert_sealed(comb["date"], tape_end_exclusive, f"{mkt} tape rows")

    # Attach strictly causal Century Macro / Policy / GPR features by date
    dates_sorted = sorted(comb["date"].unique().tolist())
    reg_df = _regime_frame(
        dates_sorted,
        lake_v10_dir,
        mkt,
        stats,
        out_dir,
        shiller_cape_pit_lag_months=cfg.shiller_cape_pit_lag_months,
        include_revised_shiller_proxy=cfg.include_revised_shiller_proxy,
    )
    comb = comb.merge(reg_df, on="date", how="left")
    era_name = "century_pre2000" if cut_date == "2000-01-01" else "century_pre2006"
    if cfg.bridge:
        comb["era"] = np.where((comb["date"] < cut_date).to_numpy(), era_name, "bridge_to_modern")
    else:
        comb["era"] = era_name
    if cfg.tracked:
        comb = _finalize_tracked_columns(comb, cfg, stats, cut_date)

    dst_p = out_dir / f"century_pre2000_panel_{mkt}.parquet"
    tmp_p = dst_p.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(comb, preserve_index=False), tmp_p, compression="zstd")
    os.replace(tmp_p, dst_p)

    # Compact PyTorch session list
    feat_cols = [
        "ret_1d",
        "mom_5d",
        "mom_21d",
        "mom_63d",
        "mom_252d",
        "vol_21d",
        "vol_63d",
        "century_shiller_cape_z",
        "century_credit_spread_baa_aaa_z",
        *list(V10_REGIME_NAMES),
    ]
    cap = int(cfg.max_assets_per_session)
    sessions_pt: list[dict[str, Any]] = []
    epoch_ref = pd.Timestamp("1970-01-01")
    few_rows = few_targets = rows_cut = sessions_cut = max_assets = over_4213 = 0
    for d_str, grp in comb.groupby("date", sort=True):
        if len(grp) < 12:
            few_rows += 1
            continue
        x = np.nan_to_num(grp[feat_cols].to_numpy(dtype=np.float32), nan=0.0)
        # Cross-sectional standardize first 7 asset-level technical columns cleanly
        for k in range(7):
            mu, sd = float(np.mean(x[:, k])), float(np.std(x[:, k]))
            x[:, k] = smooth_bound_fp32((x[:, k] - mu) / sd) if sd > 1e-8 else 0.0
        y_raw = grp["target_next_ret_1d"].to_numpy(dtype=np.float32)
        assets = grp["asset"].astype(str).tolist()
        if cap > 0 and len(assets) > cap:
            # Rows are in ticker order: the first cap tickers are kept (off by default).
            rows_cut += len(assets) - cap
            sessions_cut += 1
            x, y_raw, assets = x[:cap], y_raw[:cap], assets[:cap]
        y_valid = np.isfinite(y_raw)
        if int(y_valid.sum()) < 8:
            few_targets += 1
            continue
        day_int = int((pd.Timestamp(str(d_str)[:10]) - epoch_ref).days)
        if day_int >= SEAL_EPOCH_DAY:
            raise RuntimeError(f"seal violation: session {d_str!r} has day_int {day_int}")
        max_assets = max(max_assets, len(assets))
        over_4213 += int(len(assets) > 4213)
        sessions_pt.append(
            {
                "date": str(d_str),
                "day_int": day_int,
                "assets": assets,
                "x": torch.from_numpy(x.astype(np.float32)),
                "y": torch.from_numpy(y_raw.astype(np.float32)),
                "y_valid": torch.from_numpy(y_valid),
            }
        )
    if cfg.beta_hedge_targets and sessions_pt:
        sessions_pt = apply_causal_beta_hedge_to_century_sessions(
            sessions_pt, history=252, minimum=63
        )
    pt_dst = out_dir / f"century_pre2000_sessions_{mkt}.pt"
    payload: dict[str, Any] = {
        "market": mkt,
        "cut_date": cut_date,
        "feature_names": feat_cols,
        "regime_feature_names": list(V10_REGIME_NAMES),
        "n_sessions": len(sessions_pt),
        "sessions": sessions_pt,
    }
    if cfg.beta_hedge_targets:
        payload["target_beta_hedged"] = True
        payload["target_formula"] = "r_cc_next_minus_causal_beta_f_cc_no_alpha"
    bridge_pt: Path | None = None
    if cfg.bridge and bridge_inputs is not None:
        bridge_sessions = [s for s in sessions_pt if s["date"] >= cut_date]
        payload["tape_end_exclusive"] = tape_end_exclusive
        payload["bridge_first_date"] = bridge_sessions[0]["date"] if bridge_sessions else ""
        payload["bridge_last_date"] = bridge_sessions[-1]["date"] if bridge_sessions else ""
        payload["n_bridge_sessions"] = len(bridge_sessions)
        bridge_pt = out_dir / f"century_bridge_sessions_{mkt}.pt"
        torch.save(
            {
                "market": mkt,
                "cut_date": cut_date,
                "feature_names": feat_cols,
                "regime_feature_names": list(V10_REGIME_NAMES),
                "n_sessions": len(bridge_sessions),
                "sessions": bridge_sessions,
                "tape_end_exclusive": tape_end_exclusive,
            },
            bridge_pt,
        )
        bst = stats.setdefault("bridge", {})
        bst["calendar_sessions"] = len(bridge_inputs.sessions)
        bst["sessions_emitted"] = len(bridge_sessions)
        bst["session_rows_emitted"] = int(sum(len(s["assets"]) for s in bridge_sessions))
        bst["session_rows_with_target"] = int(sum(int(s["y_valid"].sum()) for s in bridge_sessions))
        bst["first_date"] = payload["bridge_first_date"]
        bst["last_date"] = payload["bridge_last_date"]
    torch.save(payload, pt_dst)

    summary = {
        "market": mkt,
        "cut_date": cut_date,
        "rows": int(len(comb)),
        "unique_assets": int(comb["asset"].nunique()),
        "sessions": int(len(sessions_pt)),
        "min_date": str(comb["date"].min()),
        "max_date": str(comb["date"].max()),
        "tiers": {str(k): int(v) for k, v in comb["asset_tier"].value_counts().to_dict().items()},
        "parquet_path": str(dst_p),
        "pt_path": str(pt_dst),
    }
    manifest = dict(summary)
    if cfg.tracked:
        stats["sessions"] = {
            "emitted": len(sessions_pt),
            "skipped_fewer_than_12_rows": int(few_rows),
            "skipped_fewer_than_8_targets": int(few_targets),
            "max_assets_in_a_session": int(max_assets),
            "sessions_with_more_than_4213_assets": int(over_4213),
            "sessions_cut_by_cap": int(sessions_cut),
            "rows_cut_by_cap": int(rows_cut),
            "rows_emitted": int(sum(len(s["assets"]) for s in sessions_pt)),
            "rows_emitted_with_target": int(sum(int(s["y_valid"].sum()) for s in sessions_pt)),
        }
        manifest["builder"] = "century_tape_v13"
        manifest["tape_end_exclusive"] = tape_end_exclusive
        manifest["config"] = asdict(cfg)
        manifest["rows_with_target"] = int(np.isfinite(comb["target_next_ret_1d"]).sum())
        manifest["stats"] = stats
        if bridge_pt is not None:
            manifest["bridge_pt_path"] = str(bridge_pt)
    (out_dir / f"century_panel_manifest_{mkt}.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"[CENTURY-TAPE-V13][{mkt}] DONE sessions={len(sessions_pt):,} "
        f"assets={comb['asset'].nunique():,} rows={len(comb):,} "
        f"{comb['date'].min()}..{comb['date'].max()}",
        flush=True,
    )
    return manifest


# --------------------------------------------------------------------------------------------
# Before / after report (reads the two parquet panels; nothing is modified)
# --------------------------------------------------------------------------------------------

ERAS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "US": (
        ("1926-1961", "1926-01-01", "1962-01-01"),
        ("1962-1991", "1962-01-01", "1992-01-01"),
        ("1992-1999", "1992-01-01", "2000-01-01"),
        ("bridge", "2000-01-01", SEAL_DATE),
    ),
    "CN": (
        ("1990-1999", "1990-01-01", "2000-01-01"),
        ("bridge", "2000-01-01", SEAL_DATE),
    ),
}


def _era_case(mkt: str, col: str) -> str:
    parts = [f"WHEN {col} >= '{lo}' AND {col} < '{hi}' THEN '{name}'" for name, lo, hi in ERAS[mkt]]
    return "CASE " + " ".join(parts) + " END"


def compare_century_tapes(
    ref_dir: Path,
    new_dir: Path,
    market: str,
    *,
    memory_limit_gb: int = 8,
    threads: int = 4,
    temp_dir: Path | None = None,
) -> dict[str, Any]:
    """Before/after figures of one market by era: rows, assets, sessions, targets, tails.

    ref_dir holds the reference (gemini_d01) panel and new_dir the v13 one. Sessions follow the
    builder's own rule (at least 12 rows and 8 targets). The join on (date, asset) tells which
    reference targets are kept, lost or changed and what the lost ones looked like.
    """
    import duckdb

    mkt = validate_market_fm8(market)
    ref_p = Path(ref_dir) / f"century_pre2000_panel_{mkt}.parquet"
    new_p = Path(new_dir) / f"century_pre2000_panel_{mkt}.parquet"
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET memory_limit='{int(memory_limit_gb)}GB'")
    if temp_dir is not None:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{temp_dir}'")
    out: dict[str, Any] = {"market": mkt, "eras": {}, "target_changes": {}}
    fin = "({0} IS NOT NULL AND isfinite({0}))"
    for mode, path in (("before", ref_p), ("after", new_p)):
        cols = [
            r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
        ]
        split = "split_ratio" if "split_ratio" in cols else "''"
        reason = "ret_absent_reason" if "ret_absent_reason" in cols else "0"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW v_{mode} AS SELECT date, asset, ret_1d, "
            f"target_next_ret_1d AS y, {split} AS split_ratio, {reason} AS reason, "
            f"{_era_case(mkt, 'date')} AS era FROM read_parquet('{path}') "
            f"WHERE date < '{SEAL_DATE}'"
        )
        top = con.execute(f"SELECT max(date) FROM read_parquet('{path}')").fetchone()[0]
        if str(top) >= SEAL_DATE:
            raise RuntimeError(f"seal violation in {path}: {top}")
        q = f"""
        WITH s AS (
          SELECT date, count(*) AS n, count(*) FILTER (WHERE {fin.format("y")}) AS ny
          FROM v_{mode} GROUP BY date
        ), e AS (
          SELECT v.*, (s.n >= 12 AND s.ny >= 8) AS emitted FROM v_{mode} v JOIN s USING (date)
        )
        SELECT era,
          count(*) AS rows,
          count(DISTINCT asset) AS assets,
          count(DISTINCT date) AS dates,
          count(DISTINCT date) FILTER (WHERE emitted) AS sessions,
          count(*) FILTER (WHERE emitted) AS session_rows,
          count(*) FILTER (WHERE emitted AND {fin.format("y")}) AS session_rows_with_target,
          count(*) FILTER (WHERE NOT {fin.format("ret_1d")}) AS rows_return_absent,
          count(*) FILTER (WHERE split_ratio <> '') AS split_rows_flagged,
          count(*) FILTER (WHERE split_ratio <> '' AND (reason & {ABSENT_OVER_LIMIT}) = 0)
            AS split_rows_newly_absent,
          stddev_samp(y) FILTER (WHERE emitted AND {fin.format("y")}) AS y_std,
          avg(y) FILTER (WHERE emitted AND {fin.format("y")}) AS y_mean,
          min(y) FILTER (WHERE emitted AND {fin.format("y")}) AS y_min,
          max(y) FILTER (WHERE emitted AND {fin.format("y")}) AS y_max,
          quantile_cont(y, [0.001, 0.01, 0.99, 0.999])
            FILTER (WHERE emitted AND {fin.format("y")}) AS y_q,
          avg(CASE WHEN abs(y) >= 0.10 THEN 1.0 ELSE 0.0 END)
            FILTER (WHERE emitted AND {fin.format("y")}) AS y_share_abs_ge_10pct,
          avg(CASE WHEN abs(y) >= 0.25 THEN 1.0 ELSE 0.0 END)
            FILTER (WHERE emitted AND {fin.format("y")}) AS y_share_abs_ge_25pct,
          count(*) FILTER (WHERE emitted AND {fin.format("y")} AND y BETWEEN -0.345 AND -0.32)
            AS y_near_minus_one_third
        FROM e WHERE era IS NOT NULL GROUP BY era ORDER BY era
        """
        names = [d[0] for d in con.execute(q).description]
        for row in con.execute(q).fetchall():
            rec = dict(zip(names, row, strict=True))
            era = str(rec.pop("era"))
            qs = rec.pop("y_q") or [None] * 4
            for label, val in zip(("y_q0.1", "y_q1", "y_q99", "y_q99.9"), qs, strict=True):
                rec[label] = val
            out["eras"].setdefault(era, {})[mode] = {
                k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in rec.items()
            }
    new_cols = [
        r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{new_p}')").fetchall()
    ]
    tr = "target_absent_reason" if "target_absent_reason" in new_cols else "0"
    q = f"""
    WITH a AS (SELECT date, asset, target_next_ret_1d AS y FROM read_parquet('{ref_p}')),
         b AS (SELECT date, asset, target_next_ret_1d AS y, {tr} AS tr
               FROM read_parquet('{new_p}') WHERE date < '{SEAL_DATE}'),
         j AS (SELECT {_era_case(mkt, "coalesce(a.date, b.date)")} AS era,
                      a.date AS ad, b.date AS bd,
                      a.y AS ay, b.y AS by_, b.tr AS tr FROM a FULL OUTER JOIN b
                      ON a.date = b.date AND a.asset = b.asset),
         k AS (SELECT era, ad, bd, ay, by_, tr,
                      (ay IS NOT NULL AND isfinite(ay)) AS fa,
                      (by_ IS NOT NULL AND isfinite(by_)) AS fb
               FROM j)
    SELECT era,
      count(*) FILTER (WHERE ad IS NOT NULL AND bd IS NOT NULL) AS rows_in_both,
      count(*) FILTER (WHERE ad IS NULL) AS rows_only_after,
      count(*) FILTER (WHERE bd IS NULL) AS rows_only_before,
      count(*) FILTER (WHERE fa) AS targets_before,
      count(*) FILTER (WHERE fb) AS targets_after,
      count(*) FILTER (WHERE fa AND fb AND abs(ay - by_) <= 1e-12) AS targets_identical,
      count(*) FILTER (WHERE fa AND fb AND abs(ay - by_) > 1e-12) AS targets_changed_value,
      count(*) FILTER (WHERE fa AND NOT fb) AS targets_lost,
      count(*) FILTER (WHERE fa AND NOT fb AND tr = {TARGET_SKIPPED_SESSION})
        AS lost_asset_skips_next_session,
      count(*) FILTER (WHERE fa AND NOT fb AND tr = {TARGET_NEXT_RETURN_ABSENT})
        AS lost_next_return_absent,
      count(*) FILTER (WHERE fa AND NOT fb AND tr = {TARGET_NOT_A_SESSION}) AS lost_not_a_session,
      count(*) FILTER (WHERE fa AND NOT fb AND tr = {TARGET_SERIES_END}) AS lost_series_end,
      count(*) FILTER (WHERE fb AND ad IS NOT NULL AND NOT fa) AS targets_gained_existing_rows,
      count(*) FILTER (WHERE fb AND ad IS NULL) AS targets_on_new_rows,
      stddev_samp(ay) FILTER (WHERE fa AND NOT fb) AS lost_std,
      avg(CASE WHEN abs(ay) >= 0.10 THEN 1.0 ELSE 0.0 END) FILTER (WHERE fa AND NOT fb)
        AS lost_share_abs_ge_10pct,
      stddev_samp(ay) FILTER (WHERE fa AND fb) AS kept_std,
      avg(CASE WHEN abs(ay) >= 0.10 THEN 1.0 ELSE 0.0 END) FILTER (WHERE fa AND fb)
        AS kept_share_abs_ge_10pct,
      stddev_samp(by_) FILTER (WHERE fb AND NOT fa) AS gained_std
    FROM k WHERE era IS NOT NULL GROUP BY era ORDER BY era
    """
    names = [d[0] for d in con.execute(q).description]
    for row in con.execute(q).fetchall():
        rec = dict(zip(names, row, strict=True))
        era = str(rec.pop("era"))
        out["target_changes"][era] = {
            k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in rec.items()
        }
    con.close()
    return out

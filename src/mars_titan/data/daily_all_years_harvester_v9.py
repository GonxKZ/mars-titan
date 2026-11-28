"""Wave-9C Exhaustive Daily-Frequency Public Data Harvester & Anti-Duplication Engine (v9).

Harvests legitimate, open, zero-API-key, true daily-frequency public financial data across ALL
pre-2024 years for strictly separated FM-8 equity universes:
  - **US (`2000-2023`, `6,037 x 4,213`):**
      1. Official **FINRA RegSHO** daily per-stock short-sale volume (`cdn.finra.org`):
         - `CNMSshvolYYYYMMDD.txt` (`2018-08-01..2023-12-29`, consolidated NMS)
         - `FNSQshvolYYYYMMDD.txt` + `FNYXshvolYYYYMMDD.txt` (`2009-08-03..2018-07-31`, summed
           across Nasdaq TRF + NYSE TRF; supports both 5-column pre-2011-02-28 and 6-column
           `ShortExemptVolume` schemas!)
         - Strictly **`t+1` PIT** alignment (`available_epoch = trade_epoch + 1`), exact honest
           binary `finra_observed_mask [T, N]`, zero raw `.txt` files retained on disk!
      2. True daily **US Rates / Credit / FX / Volatility Macro (`1990..2023`)** via FRED & Ken
         French daily (`VIXCLS`, `DGS3MO`, `DGS2`, `DGS10`, `DGS30`, `T10Y2Y`, `T10Y3M`,
         `BAMLH0A0HYM2`, `BAMLC0A0CM`, `BAA10Y`, `AAA10Y`, `DFF`, `DCOILBRENTEU`, `DEXJPUS`,
         `DEXUSEU`, `HOUST`, `UMCSENT`, `ICSA`, Yale Shiller `CAPE`/`ECY`, Ken French FF5 +
         `ST_Rev` + `LT_Rev` daily), strictly **`t+1` PIT** aligned (monthly `month_end + 35d`,
         weekly `+7d`) with pre-2000 causal warmup (including 100%-live Causal Variance Risk
         Premium `VIX - RV21(Mkt)` replacing discontinued `^VXO`, plus pre-2000 warmed Shiller
         CAPE/ECY, Housing/Sentiment & ICSA channels -> `0.0%` zeros in Year `2000` & `2022-2023`)
         and train-only `|r| < 0.85` deduplication against ALL existing `External (28) +
         Master v8 (44)` macro regime channels!
      3. True daily **100%-All-Years (`2000-2023`) US Cross-Sectional Factor & Microstructure
         Signals (`[T, N]`)**: rolling 63d Downside-vs-Upside Beta Asymmetry (`beta_dn - beta_up`),
         7-factor (`FF5 + ST_Rev + LT_Rev`) Idiosyncratic Alpha IR & Residual Variance Ratio
         (`1 - R^2`), ST/LT-Reversal factor betas, dynamic Yield-Curve (`T10Y2Y`, `3m2y`, `10s30s`),
         Credit-Spread (`BAA10Y`, `BAA-AAA`), and JPY Carry-Trade betas, plus Overnight-vs-Intraday
         Institutional Reversal Elasticity & Persistence-Adjusted Tug-of-War Spread!

  - **CN (`2006-2023`, `4,372 x 810`):**
      1. Official **Eastmoney Daily China Fixed Income & Foreign Flow Regime**:
         - `RPTA_WEB_TREASURYYIELD` (`2002-01-04..2023-12-29`): Daily China 2Y/5Y/10Y sovereign
           yields (`EMM00166462`, `EMM00166466`, `EMM00166469`), 10Y-2Y slope, 2s5s10s curvature,
           and CN-US 10Y yield spread (`EMM00166469 - EMG00001310`, strictly `+1d` CN lag for
           both CN post-close and US overnight legs!) with pre-2006 warmup -> 100% 2006-2023!
         - `RPT_IMP_INTRESTRATEN` (`MARKET_CODE="001"`, `INDICATOR_ID="001"` O/N, `"101"` 1W,
           `"203"` 3M; `2006-10-08..2023-12-29`): Daily China SHIBOR interbank liquidity, term
           spread (`3M - O/N`), and funding squeeze with honest `shibor_observed_mask [T]`!
         - `RPT_MUTUAL_DEAL_HISTORY` (`MUTUAL_TYPE="005"` Northbound Total; `2014-11-17..2023`):
           Daily Northbound Stock Connect foreign institutional net inflows (`北向资金`), strictly
           `t+1` PIT with honest `northbound_observed_mask [T]`!
      2. Official **Eastmoney Daily Per-Stock Institutional Flow Signals Across ALL 810 Tickers**:
         - `RPT_DATA_BLOCKTRADE` (`2006-2023`): Value-weighted off-exchange block trade
           `PREMIUM_RATIO` & `DEAL_AMT` intensity, strictly `t+1` PIT!
         - `RPT_DAILYBILLBOARD_DETAILSNEW` (`2006-2023`): Deduplicated Dragon-Tiger List (`龙虎榜`)
           net institutional buying imbalance `BILLBOARD_NET_AMT / (BUY + SELL)` & frequency,
           strictly `t+1` PIT!
         - `RPTA_WEB_RZRQ_GGMX` (`2010-03-31..2023-12-29`): Daily per-stock Margin Financing &
           Short-Selling (`融资融券`: 5d/21d `Δlog(RZYE)`, `RZMRE/RZYE`, `RQYE/RZYE`), strictly
           `t+1` PIT with exact honest `cn_rzrq_observed_mask [T, N]`!
      3. True daily **100%-All-Years (`2006-2023`) CN Cross-Sectional Factor & Microstructure
         Signals (`[T, N]`)**: rolling 63d Downside-vs-Upside Beta Asymmetry, CN Market+Size+Mom
         Idiosyncratic Variance Ratio (`1 - R^2`) & Alpha IR, daily CGB 10Y / Slope & SHIBOR
         stock sensitivity betas, signed A-share Limit-Up/Limit-Down Magnet Pressure & Failed
         Limit Rejection, and Overnight-vs-Intraday Reversal Elasticity!

  - **Strict Mathematical Anti-Duplication & Zero-Leakage Gate (Train-Only `[:int(0.70*T)]`):**
      - `0` duplicate column names against ALL existing `D3 (33) + NP16 (16) + EXT (28+12) +
        Master v8 (44+36)` columns.
      - `0` near-duplicate columns (`train-only max|r| < 0.85` across both full train & active
        observed overlap, automatically dropping redundant candidates with full ledger logging).
      - `max_epoch_day < 19723`, `0` NaN/Inf, `0.0` future-mutation causality, `0.0` online ==
        batch parity, `100%` train-only ADF stationarity, `max|Train RankIC h=1| <= 0.10`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import gzip
import hashlib
import http.client
import io
import json
import math
import random
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mars_titan.data.external_multimodal_harvester_sota import (
    EXTERNAL_ASSET_NAMES,
    EXTERNAL_REGIME_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _assert_calendar_pre_2024,
    _clip_f32,
    _cross_sectional_rank_ic,
    _epoch_day_to_iso,
    _iso_to_epoch_day,
    _parse_float_safe,
    _rolling_lagged_beta_exact_2d,
    validate_market_fm8,
    validate_tickers_fm8,
)
from mars_titan.data.external_multimodal_harvester_sota import (
    _cross_sectional_zscore_2d as _raw_cs_zscore_2d,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    CHART_V8_NAMES,
    FUNDAMENTAL_V8_NAMES,
    MACRO_V8_REGIME_NAMES,
    NEWS_V8_NAMES,
)

__all__ = [
    "CN_SHIBOR_INDICATORS",
    "DAILY_ALL_YEARS_V9_SCHEMA_VERSION",
    "DAILY_FEATURE_LIMIT",
    "FINRA_CNMS_START_DATE",
    "FINRA_EARLY_TRF_START_DATE",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "US_FRED_DAILY_IDS",
    "CnEastmoneyDailyHarvester",
    "FinraRegShoHarvester",
    "SealedHoldoutViolationError",
    "UsDailyMacroHarvester",
    "align_cn_billboard_pit_to_panel",
    "align_cn_blocktrade_pit_to_panel",
    "align_cn_rzrq_pit_to_panel",
    "align_daily_series_t_plus_1_pit",
    "align_finra_pit_to_panel",
    "build_cn_daily_candidate_features",
    "build_us_daily_candidate_features",
    "compute_daily_v9_year_by_year_audit",
    "compute_file_sha256",
    "compute_rolling_down_up_beta_asym_2d",
    "compute_rolling_limit_magnet_pressure_2d",
    "compute_rolling_multifactor_idio_2d",
    "compute_rolling_on_id_reversal_2d",
    "normalize_cn_code6",
    "normalize_us_symbol",
    "parse_eastmoney_billboard_rows",
    "parse_eastmoney_blocktrade_rows",
    "parse_eastmoney_mutual_deal_rows",
    "parse_eastmoney_rzrq_rows",
    "parse_eastmoney_shibor_rows",
    "parse_eastmoney_treasury_yield_rows",
    "parse_finra_regsho_text",
    "parse_ken_french_daily_csv_zip",
    "run_daily_v9_dedup_and_leakage_gate",
    "run_full_daily_all_years_harvest_v9",
    "verify_causality_and_online_parity",
]

DAILY_ALL_YEARS_V9_SCHEMA_VERSION: str = "daily_all_years_v9_sota_v1"
DAILY_FEATURE_LIMIT: float = 8.0
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)

# FINRA RegSHO official date boundaries (verified live via HTTP 200 / 403)
FINRA_EARLY_TRF_START_DATE: str = "2009-08-03"  # Earliest FNSQ & FNYX daily file
FINRA_EXEMPT_COL_START_DATE: str = "2011-02-28"  # SEC Rule 201 ShortExemptVolume added
FINRA_CNMS_START_DATE: str = "2018-08-01"  # Consolidated NMS daily file starts

FINRA_BASE_URL: str = "https://cdn.finra.org/equity/regsho/daily"
EASTMONEY_DC_HOST: str = "datacenter-web.eastmoney.com"
EASTMONEY_DC_PATH: str = "/api/data/v1/get"

_DEFAULT_UA: str = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Requested US daily/macro FRED series (100% legitimate public CSVs, strictly sealed < 2024-01-01)
# Note: CBOE discontinued ^VXO (VXOCLS) in Sept 2021; replaced by 100%-live 2000-2023 Causal VRP
# (`VIXCLS - RV21(Mkt)`). Added `HOUST`, `UMCSENT`, `ICSA` (+ Yale Shiller) for pre-2000 warmup!
US_FRED_DAILY_IDS: tuple[str, ...] = (
    "VIXCLS",
    "DGS3MO",
    "DGS2",
    "DGS10",
    "DGS30",
    "T10Y2Y",
    "T10Y3M",
    "BAMLH0A0HYM2",
    "BAMLC0A0CM",
    "BAA10Y",
    "AAA10Y",
    "DFF",
    "DCOILBRENTEU",
    "DEXJPUS",
    "DEXUSEU",
    "HOUST",
    "UMCSENT",
    "ICSA",
)

US_KF_DAILY_URLS: dict[str, str] = {
    "kf_ff5_daily": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
        "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
    ),
    "kf_st_rev_daily": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
        "F-F_ST_Reversal_Factor_daily_CSV.zip"
    ),
    "kf_lt_rev_daily": (
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
        "F-F_LT_Reversal_Factor_daily_CSV.zip"
    ),
}

# Verified live Eastmoney SHIBOR INDICATOR_ID codes under MARKET_CODE="001" (2006-10-08..2023-12-29)
CN_SHIBOR_INDICATORS: dict[str, str] = {
    "shibor_on": "001",  # 隔夜(O/N)
    "shibor_1w": "101",  # 1周(1W)
    "shibor_3m": "203",  # 3月(3M)
}

_DATE_YYYYMMDD_RE = re.compile(r"^\d{8}$")
_DATE_ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_DIGITS_6_RE = re.compile(r"(\d{6})")


# ---------------------------------------------------------------------------
# Guardrails, Normalization & Core Utility Helpers
# ---------------------------------------------------------------------------


def _guard_output_dir(output_dir: Path) -> None:
    """Forbid accidental writes into read-only state trees or sibling Wave-9A/9B caches."""
    res = output_dir.resolve().as_posix()
    forbidden_fragments = (
        ".local/state/mars-titan",
        "full_d3_noise_purity",
        "external_multimodal_data",
        "master_multimodal_dataset_v8",
        "equitable_pit_cache_v9/US",
        "equitable_pit_cache_v9/CN",
    )
    for frag in forbidden_fragments:
        if frag in res:
            raise ValueError(
                f"Forbidden write path {res!r}: overlaps read-only/sibling fragment {frag!r}"
            )


def compute_file_sha256(path: Path | str) -> str:
    """Compute streaming SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def normalize_us_symbol(raw: Any) -> str:
    """Normalize US ticker symbols across FINRA/exchange punctuation ('.', '/', ' ' -> '-')."""
    if raw is None:
        return ""
    s = str(raw).strip().upper()
    if not s:
        return ""
    # Strip trailing exchange tags if present
    s = s.replace("/", "-").replace(".", "-").replace(" ", "-")
    while "--" in s:
        s = s.replace("--", "-")
    return s.strip("-")


def build_us_symbol_lookup(tickers: Sequence[str]) -> dict[str, int]:
    """Build exact unambiguous FINRA symbol -> asset index lookup for US universe."""
    lut: dict[str, int] = {}
    for idx, tk in enumerate(tickers):
        raw = str(tk).strip().upper()
        norm = normalize_us_symbol(raw)
        if raw:
            lut[raw] = idx
        if norm and norm not in lut:
            lut[norm] = idx
    return lut


def normalize_cn_code6(raw: Any) -> str:
    """Extract canonical 6-digit China A-share security code ('000001.SZ' -> '000001')."""
    if raw is None:
        return ""
    s = str(raw).strip()
    m = _DIGITS_6_RE.search(s)
    return m.group(1) if m else ""


def _parse_date_to_epoch(raw: Any) -> int | None:
    """Parse ISO ('YYYY-MM-DD...') or compact ('YYYYMMDD') date string into epoch day."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = _DATE_ISO_RE.match(s)
    if m:
        try:
            dt = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return (dt - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    if len(s) >= 8 and _DATE_YYYYMMDD_RE.match(s[:8]):
        try:
            dt = datetime.date(int(s[0:4]), int(s[4:6]), int(s[6:8]))
            return (dt - _EPOCH_ORIGIN).days
        except ValueError:
            return None
    return None


def _safe_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    return _parse_float_safe(str(raw))


def _cross_sectional_zscore_2d(
    x: np.ndarray,
    active: np.ndarray,
    limit: float = 6.0,
) -> np.ndarray:
    """Strictly per-session cross-sectional z-score with post-clip exact zero-mean re-centering.

    Eliminates asymmetric winsorization mean-drift on heavily right-skewed signals (e.g., FINRA
    ShortExemptVolume ratio, CN BlockTrade intensity, Billboard frequency, RZRQ short ratio) while
    remaining purely per-session `t` (bit-exact `0.0` causality & `0.0` online==batch parity!).
    """
    z = _raw_cs_zscore_2d(x, active, limit=limit)
    ok = active & np.isfinite(x)
    cnt = ok.sum(axis=1, keepdims=True)
    z_ok = np.where(ok, z, 0.0)
    mu2 = np.divide(z_ok.sum(axis=1, keepdims=True), np.maximum(cnt, 1))
    out = np.where(ok & (cnt >= 4), np.clip(z_ok - mu2, -float(limit), float(limit)), 0.0)
    return out


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection forced over IPv4 (`AF_INET`) to avoid Eastmoney IPv6 read stalls."""

    def connect(self) -> None:
        infos = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM)
        last_err: OSError | None = None
        for af, socktype, proto, _canon, sa in infos:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                if self.timeout is not None:
                    sock.settimeout(self.timeout)
                sock.connect(sa)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    sock.close()
        if last_err is not None:
            raise last_err
        raise OSError(f"No IPv4 address found for {self.host}")


# ---------------------------------------------------------------------------
# Pure Fixed-Width Strictly Causal Rolling Primitives (0.0 online == batch!)
# ---------------------------------------------------------------------------


def _causal_diff_exact_1d(arr: np.ndarray, lag: int) -> np.ndarray:
    """Strict causal lag difference `x[t] - x[t - lag]` with NaN propagation."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full((n,), np.nan, dtype=np.float64)
    k = max(1, int(lag))
    if n <= k:
        return out
    ok = np.isfinite(x[k:]) & np.isfinite(x[:-k])
    out[k:] = np.where(ok, x[k:] - x[:-k], np.nan)
    return out


def _causal_log_ret_exact_1d(arr: np.ndarray, lag: int) -> np.ndarray:
    """Strict causal log return `log(x[t] / x[t - lag])`."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full((n,), np.nan, dtype=np.float64)
    k = max(1, int(lag))
    if n <= k:
        return out
    ok = np.isfinite(x[k:]) & np.isfinite(x[:-k]) & (x[k:] > 0.0) & (x[:-k] > 0.0)
    out[k:] = np.where(ok, np.log(np.maximum(x[k:], 1e-12) / np.maximum(x[:-k], 1e-12)), np.nan)
    return out


def _causal_rolling_sum_exact_1d(arr: np.ndarray, window: int, min_obs: int = 1) -> np.ndarray:
    """Exact fixed-width sliding window sum `[t - W + 1 .. t]` (0.0 online == batch!)."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full((n,), np.nan, dtype=np.float64)
    w = max(1, int(window))
    m_obs = max(1, int(min_obs))
    if n == 0:
        return out
    pad_v = np.concatenate([np.zeros((w - 1,), dtype=np.float64), np.where(np.isfinite(x), x, 0.0)])
    pad_m = np.concatenate(
        [np.zeros((w - 1,), dtype=np.float64), np.isfinite(x).astype(np.float64)]
    )
    sw_v = sliding_window_view(pad_v, w)
    sw_m = sliding_window_view(pad_m, w)
    cnt = sw_m.sum(axis=-1)
    s = sw_v.sum(axis=-1)
    out[:] = np.where(cnt >= float(m_obs), s, np.nan)
    return out


def _causal_rolling_median_exact_1d(arr: np.ndarray, window: int, min_obs: int = 5) -> np.ndarray:
    """Exact fixed-width sliding window median `[t - W + 1 .. t]` (0.0 online == batch!)."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full((n,), np.nan, dtype=np.float64)
    w = max(1, int(window))
    m_obs = max(1, int(min_obs))
    if n == 0:
        return out
    pad = np.concatenate([np.full((w - 1,), np.nan, dtype=np.float64), x])
    sw = sliding_window_view(pad, w)
    cnt = np.isfinite(sw).sum(axis=-1)
    valid_idx = np.where(cnt >= m_obs)[0]
    if len(valid_idx) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[valid_idx] = np.nanmedian(sw[valid_idx], axis=-1)
    return out


def _causal_rolling_zscore_exact_1d(
    arr: np.ndarray,
    window: int = 63,
    min_obs: int = 15,
    limit: float = 6.0,
) -> np.ndarray:
    """Exact fixed-width causal z-score `[t - W + 1 .. t]` in FP64 (0.0 online == batch!)."""
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.zeros((n,), dtype=np.float64)
    w = max(4, int(window))
    m_obs = max(4, int(min_obs))
    if n == 0:
        return out
    fin = np.isfinite(x)
    xv = np.where(fin, x, 0.0)
    pad_v = np.concatenate([np.zeros((w - 1,), dtype=np.float64), xv])
    pad_m = np.concatenate([np.zeros((w - 1,), dtype=np.float64), fin.astype(np.float64)])
    sw_v = sliding_window_view(pad_v, w)
    sw_m = sliding_window_view(pad_m, w)
    cnt = sw_m.sum(axis=-1)
    denom = np.maximum(cnt, 1.0)
    mu = sw_v.sum(axis=-1) / denom
    # Exact centered variance over window (avoids cancellation & keeps online==batch)
    diff = np.where(sw_m > 0.5, sw_v - mu[:, None], 0.0)
    var = (diff * diff).sum(axis=-1) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = fin & (cnt >= float(m_obs)) & (sd > 1e-12)
    z = np.where(ok, (xv - mu) / np.maximum(sd, 1e-12), 0.0)
    out[:] = np.clip(z, -float(limit), float(limit))
    return out


def _causal_rolling_realized_vol_exact_1d(
    arr: np.ndarray,
    window: int = 21,
    min_obs: int = 15,
    *,
    annualize_pct: bool = True,
) -> np.ndarray:
    """Exact fixed-width causal rolling realized volatility `[t - W + 1 .. t]` (0.0 online==batch).

    Uses centered sample variance over the fixed sliding window (`ddof=1`). When
    `annualize_pct=True`, returns annualized volatility in percentage points (`sqrt(252)*std*100`)
    directly matching CBOE VIXCLS units for Causal Variance Risk Premium (`VIX - RV21`).
    """
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    out = np.full((n,), np.nan, dtype=np.float64)
    w = max(4, int(window))
    m_obs = max(4, int(min_obs))
    if n == 0:
        return out
    fin = np.isfinite(x)
    xv = np.where(fin, x, 0.0)
    pad_v = np.concatenate([np.zeros((w - 1,), dtype=np.float64), xv])
    pad_m = np.concatenate([np.zeros((w - 1,), dtype=np.float64), fin.astype(np.float64)])
    sw_v = sliding_window_view(pad_v, w)
    sw_m = sliding_window_view(pad_m, w)
    cnt = sw_m.sum(axis=-1)
    mu = sw_v.sum(axis=-1) / np.maximum(cnt, 1.0)
    diff = np.where(sw_m > 0.5, sw_v - mu[:, None], 0.0)
    var = (diff * diff).sum(axis=-1) / np.maximum(cnt - 1.0, 1.0)
    scale = math.sqrt(252.0) * 100.0 if annualize_pct else 1.0
    out[:] = np.where(cnt >= float(m_obs), np.sqrt(np.maximum(var, 0.0)) * scale, np.nan)
    return out


def _month_end_epoch_day(ep_day: int) -> int:
    """Return calendar month-end epoch day for `ep_day` (strict PIT anchor for monthly macro)."""
    dt = _EPOCH_ORIGIN + datetime.timedelta(days=int(ep_day))
    nxt = datetime.date(dt.year + (1 if dt.month == 12 else 0), (dt.month % 12) + 1, 1)
    return (nxt - datetime.timedelta(days=1) - _EPOCH_ORIGIN).days


def _align_slow_macro_pit_1d(
    obs_epochs: np.ndarray,
    values: np.ndarray,
    session_epochs: np.ndarray,
    *,
    frequency: Literal["monthly", "weekly"],
    pit_lag_days: int,
    strict_fail_on_2024: bool = False,
) -> dict[str, np.ndarray]:
    """Strictly causal PIT alignment for monthly (`month_end + lag`) / weekly (`obs + lag`) macro.

    Rejects all observations with `obs_epoch >= 19723` OR `available_epoch >= 19723`, guaranteeing
    strict `< 2024-01-01` sealing and `0.0` future-mutation causality on pre-2000 warmup grids.
    """
    t_len = len(session_epochs)
    out_val = np.full((t_len,), np.nan, dtype=np.float64)
    out_obs = np.zeros((t_len,), dtype=bool)
    if t_len == 0 or len(obs_epochs) == 0:
        return {"values": out_val, "observed": out_obs}

    sess = np.asarray(session_epochs, dtype=np.int64)
    if int(sess.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target session calendar violates < 2024 seal: max_epoch={int(sess.max())}"
        )

    ep = np.asarray(obs_epochs, dtype=np.int64)
    vals = np.asarray(values, dtype=np.float64)
    if strict_fail_on_2024 and bool((ep >= PRE_2024_EPOCH_DAY_LIMIT).any()):
        raise SealedHoldoutViolationError(
            f"Slow macro series contains >= 2024-01-01 obs_epoch={int(ep.max())}"
        )
    keep = (ep < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(vals)
    ep = ep[keep]
    vals = vals[keep]
    if len(ep) == 0:
        return {"values": out_val, "observed": out_obs}

    if frequency == "monthly":
        lag = max(35, int(pit_lag_days))
        avail = np.asarray([_month_end_epoch_day(int(e)) + lag for e in ep], dtype=np.int64)
    else:
        lag = max(7, int(pit_lag_days))
        avail = ep + lag

    keep_a = avail < PRE_2024_EPOCH_DAY_LIMIT
    ep = ep[keep_a]
    avail = avail[keep_a]
    vals = vals[keep_a]
    if len(avail) == 0:
        return {"values": out_val, "observed": out_obs}

    order = np.lexsort((ep, avail))
    avail = avail[order]
    vals = vals[order]
    if len(avail) > 1:
        uniq = np.ones((len(avail),), dtype=bool)
        uniq[:-1] = avail[:-1] != avail[1:]
        avail = avail[uniq]
        vals = vals[uniq]

    pos = np.searchsorted(avail, sess, side="right") - 1
    valid = pos >= 0
    if valid.any():
        out_val[valid] = vals[pos[valid]]
        out_obs[valid] = True
    return {"values": out_val, "observed": out_obs}


def _causal_rolling_zscore_exact_2d(
    arr_tn: np.ndarray,
    obs_tn: np.ndarray,
    *,
    window: int = 21,
    min_obs: int = 10,
    limit: float = 6.0,
    slab_t: int = 256,
) -> np.ndarray:
    """Exact fixed-width causal z-score `[t - W + 1 .. t]` per asset (0.0 online == batch!)."""
    t_len, n_a = arr_tn.shape
    out = np.full((t_len, n_a), np.nan, dtype=np.float64)
    w = max(4, int(window))
    m_obs = max(4, int(min_obs))
    if t_len == 0 or n_a == 0:
        return out
    fin = obs_tn & np.isfinite(arr_tn)
    xv = np.where(fin, arr_tn.astype(np.float64), 0.0)
    mf = fin.astype(np.float64)

    pad_z = np.zeros((w - 1, n_a), dtype=np.float64)
    v_pad = np.concatenate([pad_z, xv], axis=0)
    m_pad = np.concatenate([pad_z, mf], axis=0)
    v2_pad = np.concatenate([pad_z, xv * xv], axis=0)

    for t0 in range(0, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        cnt = sliding_window_view(m_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sv = sliding_window_view(v_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sv2 = sliding_window_view(v2_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        denom = np.maximum(cnt, 1.0)
        mu = sv / denom
        var = np.maximum(sv2 - (sv * sv) / denom, 0.0) / np.maximum(cnt - 1.0, 1.0)
        var = np.where(var <= 1e-12 * np.maximum(sv2 / denom, 1e-24), 0.0, var)
        sd = np.sqrt(var)
        ok = fin[t0:t1] & (cnt >= float(m_obs)) & (sd > 1e-12)
        out[t0:t1] = np.where(
            ok, np.clip((xv[t0:t1] - mu) / np.maximum(sd, 1e-12), -limit, limit), np.nan
        )
    return out


def _causal_ewm_fixed_2d(
    arr_tn: np.ndarray,
    obs_tn: np.ndarray,
    *,
    window: int = 21,
    decay: float = 0.85,
    mode: Literal["sum", "weighted_mean"] = "sum",
    slab_t: int = 256,
) -> np.ndarray:
    """Exact fixed-width exponentially-decayed window `[t - W + 1 .. t]` (0.0 online == batch!)."""
    t_len, n_a = arr_tn.shape
    out = np.zeros((t_len, n_a), dtype=np.float64)
    w = max(1, int(window))
    if t_len == 0 or n_a == 0:
        return out
    # weights[0] is oldest (t - W + 1), weights[W - 1] is newest (t)
    weights = np.asarray([float(decay) ** (w - 1 - k) for k in range(w)], dtype=np.float64)
    fin = obs_tn & np.isfinite(arr_tn)
    xv = np.where(fin, arr_tn.astype(np.float64), 0.0)
    mf = fin.astype(np.float64)
    pad_z = np.zeros((w - 1, n_a), dtype=np.float64)
    v_pad = np.concatenate([pad_z, xv], axis=0)
    m_pad = np.concatenate([pad_z, mf], axis=0)

    for t0 in range(0, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        sw_v = sliding_window_view(v_pad[t0 : t1 + w - 1], w, axis=0)  # [S, N, W]
        num = np.tensordot(sw_v, weights, axes=([-1], [0]))
        if mode == "weighted_mean":
            sw_m = sliding_window_view(m_pad[t0 : t1 + w - 1], w, axis=0)
            den = np.tensordot(sw_m, weights, axes=([-1], [0]))
            out[t0:t1] = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
        else:
            out[t0:t1] = num
    return out


# ---------------------------------------------------------------------------
# Strict t+1 PIT Alignment for 1D Daily Macro Series (With Pre-Start Warmup!)
# ---------------------------------------------------------------------------


def align_daily_series_t_plus_1_pit(
    obs_epochs: np.ndarray,
    values: np.ndarray,
    session_epochs: np.ndarray,
    *,
    pit_lag_days: int = 1,
    max_staleness_days: int = 14,
    strict_fail_on_2024: bool = False,
) -> dict[str, np.ndarray]:
    """Strictly causal `t+1` PIT alignment of a daily 1D series onto target sessions.

    Every observation with `obs_epoch >= 19723` is hard-rejected (raises if `strict_fail_on_2024`).
    Observation at `obs_epoch` becomes available strictly at `available_epoch = obs_epoch + lag`
    (`lag >= 1` enforced!). Carry-forward is capped at `max_staleness_days` calendar days so
    holiday closures carry smoothly without fabricating observations across multi-month outages.
    """
    lag = max(1, int(pit_lag_days))
    t_len = len(session_epochs)
    out_val = np.full((t_len,), np.nan, dtype=np.float64)
    out_obs = np.zeros((t_len,), dtype=bool)
    out_stale = np.full((t_len,), -1.0, dtype=np.float32)

    if t_len == 0 or len(obs_epochs) == 0:
        return {"values": out_val, "observed": out_obs, "staleness_days": out_stale}

    sess = np.asarray(session_epochs, dtype=np.int64)
    if int(sess.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target session calendar violates < 2024 seal: max_epoch={int(sess.max())}"
        )

    ep = np.asarray(obs_epochs, dtype=np.int64)
    vals = np.asarray(values, dtype=np.float64)
    if strict_fail_on_2024 and bool((ep >= PRE_2024_EPOCH_DAY_LIMIT).any()):
        raise SealedHoldoutViolationError(
            f"Daily series contains >= 2024-01-01 obs_epoch={int(ep.max())}"
        )
    keep = (ep < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(vals)
    ep = ep[keep]
    vals = vals[keep]
    if len(ep) == 0:
        return {"values": out_val, "observed": out_obs, "staleness_days": out_stale}

    order = np.argsort(ep, kind="mergesort")
    ep = ep[order]
    vals = vals[order]
    # Deduplicate same observation date keeping last finite value
    if len(ep) > 1:
        uniq_mask = np.ones((len(ep),), dtype=bool)
        uniq_mask[:-1] = ep[:-1] != ep[1:]
        ep = ep[uniq_mask]
        vals = vals[uniq_mask]

    avail = ep + lag
    pos = np.searchsorted(avail, sess, side="right") - 1
    valid = pos >= 0
    if valid.any():
        p_v = pos[valid]
        age = sess[valid] - ep[p_v]
        fresh = age <= int(max_staleness_days)
        idx_valid = np.where(valid)[0][fresh]
        p_fresh = p_v[fresh]
        out_val[idx_valid] = vals[p_fresh]
        out_obs[idx_valid] = True
        out_stale[idx_valid] = age[fresh].astype(np.float32)

    return {"values": out_val, "observed": out_obs, "staleness_days": out_stale}


def _build_pre_warmup_grid(
    session_epochs: np.ndarray,
    *,
    n_pre_bdays: int = 120,
) -> tuple[np.ndarray, int]:
    """Prepend `n_pre_bdays` deterministic Mon-Fri calendar epochs strictly `< session_epochs[0]`.

    Because the prepended dates depend ONLY on `session_epochs[0]`, truncating `session_epochs`
    to any prefix `[:t_cut+1]` produces the EXACT SAME extended prefix -> guaranteed `0.0`
    online == batch parity AND `0.0` future-mutation causality!
    """
    sess = np.asarray(session_epochs, dtype=np.int64)
    if len(sess) == 0 or n_pre_bdays <= 0:
        return sess, 0
    first_dt = _EPOCH_ORIGIN + datetime.timedelta(days=int(sess[0]))
    pre: list[int] = []
    cur = first_dt - datetime.timedelta(days=1)
    while len(pre) < int(n_pre_bdays):
        if cur.weekday() < 5:
            pre.append((cur - _EPOCH_ORIGIN).days)
        cur -= datetime.timedelta(days=1)
    pre.reverse()
    ext = np.concatenate([np.asarray(pre, dtype=np.int64), sess])
    return ext, len(pre)


# ---------------------------------------------------------------------------
# 1A. Official FINRA RegSHO Daily Per-Stock Short-Sale Volume Parser & Harvester
# ---------------------------------------------------------------------------


def parse_finra_regsho_text(
    text: str,
    *,
    expected_date_yyyymmdd: str | None = None,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, tuple[float, float, float]], bool, int]:
    """Parse one FINRA RegSHO pipe-delimited daily file (`CNMS`, `FNSQ`, or `FNYX`).

    Supports both:
      - 6-column (`2011-02-28+`): `Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market`
      - 5-column format (`2009-08-03..2011-02-25`): `Date|Symbol|ShortVolume|TotalVolume|Market`

    Returns `(records_by_norm_symbol, has_exempt_col, n_2024_dropped)` where each record is
    `(short_vol, short_exempt_vol, total_vol)`.
    """
    lines = text.splitlines()
    if not lines:
        return {}, False, 0

    header = [c.strip().lower() for c in lines[0].split("|")]
    has_exempt = "shortexemptvolume" in header
    try:
        idx_date = header.index("date")
        idx_sym = header.index("symbol")
        idx_sv = header.index("shortvolume")
        idx_tv = header.index("totalvolume")
        idx_sev = header.index("shortexemptvolume") if has_exempt else -1
    except ValueError:
        return {}, False, 0

    min_cols = max(idx_date, idx_sym, idx_sv, idx_tv, idx_sev) + 1
    out: dict[str, list[float]] = {}
    n_2024_dropped = 0

    for line in lines[1:]:
        if "|" not in line:
            continue
        parts = line.split("|")
        if len(parts) < min_cols:
            continue
        d_tok = parts[idx_date].strip()
        ep = _parse_date_to_epoch(d_tok)
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024_dropped += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"FINRA RegSHO >= 2024 seal violation: date={d_tok!r}"
                )
            continue
        if expected_date_yyyymmdd is not None and d_tok[:8] != expected_date_yyyymmdd:
            continue

        sym = normalize_us_symbol(parts[idx_sym])
        if not sym:
            continue
        sv = _safe_float(parts[idx_sv])
        tv = _safe_float(parts[idx_tv])
        sev = _safe_float(parts[idx_sev]) if idx_sev >= 0 else 0.0
        if sv is None or tv is None or tv <= 0.0 or sv < 0.0:
            continue
        sev_v = max(0.0, float(sev)) if sev is not None else 0.0
        slot = out.get(sym)
        if slot is None:
            out[sym] = [float(sv), sev_v, float(tv)]
        else:
            slot[0] += float(sv)
            slot[1] += sev_v
            slot[2] += float(tv)

    return {k: (v[0], v[1], v[2]) for k, v in out.items()}, has_exempt, n_2024_dropped


class FinraRegShoHarvester:
    """Polite parallel FINRA RegSHO daily short-sale harvester (`2009-08-03..2023-12-29`).

    - Parses every day directly in memory into compact `[T_finra, N]` float32 arrays (ZERO raw
      `.txt` files written to disk!).
    - Uses `CNMSshvolYYYYMMDD.txt` for `>= 2018-08-01` and sums `FNSQ + FNYX` for
      `2009-08-03..2018-07-31`.
    - Supports injectable `fetcher(url) -> tuple[int, str]` for 100% offline hermetic testing.
    """

    def __init__(
        self,
        *,
        cache_dir: Path,
        offline: bool = False,
        max_workers: int = 10,
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[str], tuple[int, str]] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = bool(offline)
        self.max_workers = max(1, min(12, int(max_workers)))
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher = fetcher
        self._tls = threading.local()

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection("cdn.finra.org", timeout=15)
            self._tls.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._tls.conn = None

    def _http_get_text(self, rel_path: str) -> tuple[int, str]:
        url = f"{FINRA_BASE_URL}/{rel_path}"
        if self._fetcher is not None:
            return self._fetcher(url)
        if self.offline:
            return 404, ""
        headers = {"User-Agent": _DEFAULT_UA, "Connection": "keep-alive"}
        for attempt in range(4):
            try:
                conn = self._get_conn()
                conn.request("GET", f"/equity/regsho/daily/{rel_path}", headers=headers)
                resp = conn.getresponse()
                status = int(resp.status)
                body = resp.read()
                if status == 200:
                    return 200, body.decode("utf-8", errors="ignore")
                if status in (403, 404):
                    return status, ""
            except Exception:  # noqa: BLE001
                self._reset_conn()
            time.sleep(0.25 * (2**attempt) + random.uniform(0.0, 0.15))
        return 599, ""

    def harvest_all_pre2024(
        self,
        session_dates: Sequence[str],
        tickers: Sequence[str],
    ) -> dict[str, Any]:
        """Harvest & parse all available pre-2024 FINRA RegSHO trading days (`2009-08-03..2023`)."""
        cache_npz = self.cache_dir / "us_finra_raw_parsed_v9.npz"
        n_assets = len(tickers)
        valid_dates = [
            str(d)[:10]
            for d in session_dates
            if FINRA_EARLY_TRF_START_DATE <= str(d)[:10] < PRE_2024_DATE_LIMIT
        ]

        if cache_npz.is_file() and self._fetcher is None:
            with np.load(cache_npz, allow_pickle=False) as z:
                c_dates = [str(x) for x in z["trade_dates"].tolist()]
                c_n = int(z["short_vol"].shape[1])
                if c_dates == valid_dates and c_n == n_assets:
                    return {
                        "trade_dates": c_dates,
                        "trade_epochs": np.asarray(z["trade_epochs"], dtype=np.int32),
                        "short_vol": np.asarray(z["short_vol"], dtype=np.float32),
                        "short_exempt_vol": np.asarray(z["short_exempt_vol"], dtype=np.float32),
                        "total_vol": np.asarray(z["total_vol"], dtype=np.float32),
                        "has_exempt_col": np.asarray(z["has_exempt_col"], dtype=np.uint8),
                        "source_mode": [str(x) for x in z["source_mode"].tolist()],
                        "stats": json.loads(str(z["stats_json"].item())),
                    }

        sym_lut = build_us_symbol_lookup(tickers)
        n_days = len(valid_dates)
        trade_epochs = np.asarray([_iso_to_epoch_day(d) for d in valid_dates], dtype=np.int32)
        short_vol = np.zeros((n_days, n_assets), dtype=np.float32)
        short_exempt_vol = np.zeros((n_days, n_assets), dtype=np.float32)
        total_vol = np.zeros((n_days, n_assets), dtype=np.float32)
        has_exempt_col = np.zeros((n_days,), dtype=np.uint8)
        source_mode: list[str] = ["none"] * n_days

        t0 = time.monotonic()

        def _fetch_day(
            day_idx: int,
        ) -> tuple[int, str, bool, list[tuple[int, float, float, float]], int]:
            d_iso = valid_dates[day_idx]
            ymd = d_iso.replace("-", "")
            merged: dict[int, list[float]] = {}
            exempt_ok = False
            n_2024 = 0
            mode = "none"

            if d_iso >= FINRA_CNMS_START_DATE:
                st, txt = self._http_get_text(f"CNMSshvol{ymd}.txt")
                if st == 200 and txt:
                    recs, has_ex, d24 = parse_finra_regsho_text(
                        txt,
                        expected_date_yyyymmdd=ymd,
                        strict_fail_on_2024=self.strict_fail_on_2024,
                    )
                    n_2024 += d24
                    exempt_ok = has_ex
                    mode = "CNMS"
                    for sym, (sv, sev, tv) in recs.items():
                        ai = sym_lut.get(sym)
                        if ai is not None:
                            merged[ai] = [sv, sev, tv]

            if not merged:
                got_parts: list[str] = []
                for pfx in ("FNSQ", "FNYX"):
                    st, txt = self._http_get_text(f"{pfx}shvol{ymd}.txt")
                    if st == 200 and txt:
                        recs, has_ex, d24 = parse_finra_regsho_text(
                            txt,
                            expected_date_yyyymmdd=ymd,
                            strict_fail_on_2024=self.strict_fail_on_2024,
                        )
                        n_2024 += d24
                        if recs:
                            got_parts.append(pfx)
                            if has_ex:
                                exempt_ok = True
                            for sym, (sv, sev, tv) in recs.items():
                                ai = sym_lut.get(sym)
                                if ai is None:
                                    continue
                                slot = merged.get(ai)
                                if slot is None:
                                    merged[ai] = [sv, sev, tv]
                                else:
                                    slot[0] += sv
                                    slot[1] += sev
                                    slot[2] += tv
                if got_parts:
                    mode = "+".join(got_parts)

            rows = [(ai, v[0], v[1], v[2]) for ai, v in merged.items()]
            return day_idx, mode, exempt_ok, rows, n_2024

        n_cnms = 0
        n_trf = 0
        n_missing = 0
        n_2024_tot = 0

        if self.max_workers <= 1 or n_days <= 4:
            for di in range(n_days):
                idx, mode, ex_ok, rows, d24 = _fetch_day(di)
                n_2024_tot += d24
                source_mode[idx] = mode
                has_exempt_col[idx] = 1 if ex_ok else 0
                if mode == "CNMS":
                    n_cnms += 1
                elif mode != "none":
                    n_trf += 1
                else:
                    n_missing += 1
                for ai, sv, sev, tv in rows:
                    short_vol[idx, ai] = sv
                    short_exempt_vol[idx, ai] = sev
                    total_vol[idx, ai] = tv
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(_fetch_day, di) for di in range(n_days)]
                done_cnt = 0
                for fut in as_completed(futs):
                    idx, mode, ex_ok, rows, d24 = fut.result()
                    done_cnt += 1
                    n_2024_tot += d24
                    source_mode[idx] = mode
                    has_exempt_col[idx] = 1 if ex_ok else 0
                    if mode == "CNMS":
                        n_cnms += 1
                    elif mode != "none":
                        n_trf += 1
                    else:
                        n_missing += 1
                    for ai, sv, sev, tv in rows:
                        short_vol[idx, ai] = sv
                        short_exempt_vol[idx, ai] = sev
                        total_vol[idx, ai] = tv
                    if done_cnt % 500 == 0 or done_cnt == n_days:
                        print(
                            f"  [FINRA] {done_cnt}/{n_days} days parsed "
                            f"(CNMS={n_cnms}, FNSQ+FNYX={n_trf}, miss={n_missing}, "
                            f"{time.monotonic() - t0:.1f}s)",
                            flush=True,
                        )

        stats = {
            "n_target_days": n_days,
            "n_cnms_days": n_cnms,
            "n_fnsq_fnyx_days": n_trf,
            "n_missing_days": n_missing,
            "n_2024_rows_dropped": n_2024_tot,
            "earliest_observed_date": next(
                (valid_dates[i] for i in range(n_days) if source_mode[i] != "none"), None
            ),
            "latest_observed_date": next(
                (valid_dates[i] for i in range(n_days - 1, -1, -1) if source_mode[i] != "none"),
                None,
            ),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }

        if self._fetcher is None and (n_cnms + n_trf) > 0:
            tmp_p = cache_npz.with_name(cache_npz.stem + ".tmp.npz")
            np.savez_compressed(
                tmp_p,
                trade_dates=np.asarray(valid_dates),
                trade_epochs=trade_epochs,
                short_vol=short_vol,
                short_exempt_vol=short_exempt_vol,
                total_vol=total_vol,
                has_exempt_col=has_exempt_col,
                source_mode=np.asarray(source_mode),
                stats_json=np.asarray(json.dumps(stats, sort_keys=True)),
            )
            tmp_p.replace(cache_npz)

        return {
            "trade_dates": valid_dates,
            "trade_epochs": trade_epochs,
            "short_vol": short_vol,
            "short_exempt_vol": short_exempt_vol,
            "total_vol": total_vol,
            "has_exempt_col": has_exempt_col,
            "source_mode": source_mode,
            "stats": stats,
        }


def align_finra_pit_to_panel(
    finra_raw: Mapping[str, Any],
    session_epochs: np.ndarray,
    active_mask: np.ndarray,
    *,
    pit_lag_days: int = 1,
    max_gap_days: int = 7,
) -> dict[str, Any]:
    """Align FINRA daily short-sale volume strictly **`t+1` PIT** onto US `[T, N]` panel.

    Trade date `d` (published after US market close) is aligned strictly to the FIRST US trading
    session `t` with `session_epochs[t] >= d + max(1, pit_lag_days)` (within `max_gap_days`).
    Thus trade date `t` NEVER enters session `t` (`0.0` future-mutation causality!).
    """
    lag = max(1, int(pit_lag_days))
    sess = np.asarray(session_epochs, dtype=np.int64)
    t_len, n_a = active_mask.shape
    if t_len > 0 and int(sess.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("US calendar violates < 2024 seal")

    sv_pit = np.zeros((t_len, n_a), dtype=np.float32)
    sev_pit = np.zeros((t_len, n_a), dtype=np.float32)
    tv_pit = np.zeros((t_len, n_a), dtype=np.float32)
    has_ex_pit = np.zeros((t_len,), dtype=bool)
    max_trade_ep = -1
    max_avail_ep = -1

    trade_eps = np.asarray(finra_raw.get("trade_epochs", []), dtype=np.int64)
    raw_sv = np.asarray(finra_raw.get("short_vol", np.zeros((0, n_a))), dtype=np.float32)
    raw_sev = np.asarray(finra_raw.get("short_exempt_vol", np.zeros((0, n_a))), dtype=np.float32)
    raw_tv = np.asarray(finra_raw.get("total_vol", np.zeros((0, n_a))), dtype=np.float32)
    raw_ex = np.asarray(finra_raw.get("has_exempt_col", np.zeros((0,))), dtype=np.uint8)

    if len(trade_eps) > 0 and t_len > 0:
        for i in range(len(trade_eps)):
            d_ep = int(trade_eps[i])
            if d_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            avail = d_ep + lag
            if avail >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            pos = int(np.searchsorted(sess, avail, side="left"))
            if pos >= t_len:
                continue
            if int(sess[pos]) - d_ep > int(max_gap_days):
                continue
            sv_pit[pos] = raw_sv[i]
            sev_pit[pos] = raw_sev[i]
            tv_pit[pos] = raw_tv[i]
            has_ex_pit[pos] = bool(raw_ex[i] > 0)
            if bool((raw_tv[i] > 0.0).any()):
                max_trade_ep = max(max_trade_ep, d_ep)
                max_avail_ep = max(max_avail_ep, int(sess[pos]))

    obs_mask = active_mask & (tv_pit > 0.0) & np.isfinite(sv_pit) & np.isfinite(tv_pit)
    short_ratio_raw = np.where(
        obs_mask,
        np.clip(sv_pit.astype(np.float64) / np.maximum(tv_pit.astype(np.float64), 1.0), 0.0, 1.0),
        np.nan,
    )
    ex_mask = obs_mask & has_ex_pit[:, None]
    exempt_ratio_raw = np.where(
        ex_mask,
        np.log1p(
            1000.0
            * np.clip(
                sev_pit.astype(np.float64) / np.maximum(tv_pit.astype(np.float64), 1.0), 0.0, 1.0
            )
        ),
        np.nan,
    )

    f_short_ratio = _cross_sectional_zscore_2d(short_ratio_raw, obs_mask, limit=6.0)
    f_exempt_ratio = _cross_sectional_zscore_2d(exempt_ratio_raw, ex_mask, limit=6.0)
    shock_21_raw = _causal_rolling_zscore_exact_2d(
        short_ratio_raw, obs_mask, window=21, min_obs=10, limit=6.0
    )
    f_shock_21 = _cross_sectional_zscore_2d(
        shock_21_raw, obs_mask & np.isfinite(shock_21_raw), limit=6.0
    )

    # Causal 5d-vs-21d shorting acceleration (strictly on already t+1-lagged short_ratio_raw)
    ma5 = _causal_ewm_fixed_2d(short_ratio_raw, obs_mask, window=5, decay=1.0, mode="weighted_mean")
    ma21 = _causal_ewm_fixed_2d(
        short_ratio_raw, obs_mask, window=21, decay=1.0, mode="weighted_mean"
    )
    accel_raw = np.where(obs_mask & (ma21 > 0.0), ma5 - ma21, np.nan)
    f_accel = _cross_sectional_zscore_2d(accel_raw, obs_mask & np.isfinite(accel_raw), limit=6.0)

    return {
        "features": {
            "us_d9_finra_short_ratio": _clip_f32(f_short_ratio, limit=DAILY_FEATURE_LIMIT),
            "us_d9_finra_short_exempt_ratio": _clip_f32(f_exempt_ratio, limit=DAILY_FEATURE_LIMIT),
            "us_d9_finra_short_ratio_shock_21d": _clip_f32(f_shock_21, limit=DAILY_FEATURE_LIMIT),
            "us_d9_finra_short_accel_5_21d": _clip_f32(f_accel, limit=DAILY_FEATURE_LIMIT),
        },
        "finra_observed_mask": obs_mask.astype(np.uint8),
        "finra_exempt_observed_mask": ex_mask.astype(np.uint8),
        "max_trade_epoch": max_trade_ep,
        "max_available_epoch": max_avail_ep,
    }


# ---------------------------------------------------------------------------
# 1B. US Daily Macro Harvester (FRED + Ken French Daily ST/LT Rev + FF5)
# ---------------------------------------------------------------------------


def parse_ken_french_daily_csv_zip(
    raw_zip_bytes: bytes,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Parse any Ken French daily CSV zip (FF5, ST_Rev, LT_Rev) into decimal series `< 2024`."""
    n_2024_dropped = 0
    with zipfile.ZipFile(io.BytesIO(raw_zip_bytes)) as zf:
        csv_names = [nm for nm in zf.namelist() if nm.lower().endswith(".csv")]
        if not csv_names:
            return {}, 0
        raw_text = zf.read(csv_names[0]).decode("latin-1", errors="ignore")

    lines = raw_text.splitlines()
    header_idx = -1
    col_names: list[str] = []
    for i, ln in enumerate(lines):
        if "," not in ln:
            continue
        parts = [p.strip() for p in ln.split(",")]
        # Data rows start with 8-digit YYYYMMDD; header is the immediately preceding comma line
        if len(parts) >= 2 and _DATE_YYYYMMDD_RE.match(parts[0]):
            if i > 0 and "," in lines[i - 1]:
                hdr = [p.strip() for p in lines[i - 1].split(",")]
                if len(hdr) == len(parts):
                    col_names = [c or f"col_{k}" for k, c in enumerate(hdr[1:])]
                    header_idx = i - 1
            if not col_names:
                col_names = [f"factor_{k}" for k in range(len(parts) - 1)]
                header_idx = i - 1
            break

    if header_idx < 0 or not col_names:
        return {}, 0

    by_col_ep: dict[str, list[int]] = {c: [] for c in col_names}
    by_col_val: dict[str, list[float]] = {c: [] for c in col_names}

    for ln in lines[header_idx + 1 :]:
        s = ln.strip()
        if not s:
            if any(by_col_ep.values()):
                break
            continue
        parts = [p.strip() for p in s.split(",")]
        if not parts or not _DATE_YYYYMMDD_RE.match(parts[0]):
            if any(by_col_ep.values()):
                break
            continue
        ep = _parse_date_to_epoch(parts[0])
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024_dropped += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Ken French daily >= 2024 seal violation: date={parts[0]!r}"
                )
            continue
        for ci, cname in enumerate(col_names):
            if ci + 1 >= len(parts):
                continue
            v = _safe_float(parts[ci + 1])
            if v is None or v <= -99.0:
                continue
            by_col_ep[cname].append(ep)
            by_col_val[cname].append(float(v) / 100.0)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname in col_names:
        if by_col_ep[cname]:
            out[cname] = (
                np.asarray(by_col_ep[cname], dtype=np.int32),
                np.asarray(by_col_val[cname], dtype=np.float64),
            )
    return out, n_2024_dropped


def _parse_fred_csv_pre2024(
    raw_bytes: bytes,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray], int]:
    """Parse 2-column FRED CSV (`observation_date,VAL` or `DATE,VAL`) strictly `< 2024-01-01`."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if len(lines) < 2:
        return (np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64)), 0
    dmap: dict[int, float] = {}
    n_2024 = 0
    for ln in lines[1:]:
        s = ln.strip()
        if not s or "," not in s:
            continue
        d_tok, v_tok = s.split(",", 1)
        ep = _parse_date_to_epoch(d_tok.strip())
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"FRED CSV >= 2024 seal violation: date={d_tok.strip()!r}"
                )
            continue
        v = _safe_float(v_tok.strip())
        if v is not None:
            dmap[ep] = float(v)
    eps = sorted(dmap.keys())
    return (
        np.asarray(eps, dtype=np.int32),
        np.asarray([dmap[e] for e in eps], dtype=np.float64),
    ), n_2024


def _seal_fred_csv_bytes_pre2024(raw_bytes: bytes, *, strict_fail_on_2024: bool = False) -> bytes:
    """Strip any `>= 2024-01-01` rows from raw FRED CSV bytes before writing to cache."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if not lines:
        return b""
    kept = [lines[0]]
    for ln in lines[1:]:
        s = ln.strip()
        if not s or "," not in s:
            continue
        d_tok = s.split(",", 1)[0].strip()
        ep = _parse_date_to_epoch(d_tok)
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(f"FRED CSV >= 2024 seal violation: {d_tok!r}")
            continue
        kept.append(s)
    return ("\n".join(kept) + "\n").encode("utf-8")


class UsDailyMacroHarvester:
    """Harvests daily US FRED & Ken French series with read-only Wave-7J/8A cache reuse."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        readonly_cache_dirs: Sequence[Path] = (),
        offline: bool = False,
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[str], bytes] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.readonly_cache_dirs = [Path(p) for p in readonly_cache_dirs if Path(p).is_dir()]
        self.offline = bool(offline)
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher = fetcher
        self._ro_index = self._scan_readonly_caches()

    def _scan_readonly_caches(self) -> dict[str, Path]:
        idx: dict[str, Path] = {}
        for cdir in self.readonly_cache_dirs:
            for mf in cdir.glob("*.meta.json"):
                try:
                    meta = json.loads(mf.read_text(encoding="utf-8"))
                    url = str(meta.get("url", ""))
                    raw_p = mf.with_name(mf.name[: -len(".meta.json")] + ".raw")
                    if url and raw_p.is_file() and raw_p.stat().st_size > 16:
                        idx[url] = raw_p
                        # Also index by FRED series ID for reuse across query-param variants
                        if "fredgraph.csv?id=" in url:
                            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                            sids = qs.get("id")
                            if sids:
                                idx[f"fred:{sids[0].upper()}"] = raw_p
                except Exception:  # noqa: BLE001
                    continue
        return idx

    def _download_bytes(self, url: str, *, is_fred: bool = False) -> bytes:
        if self._fetcher is not None:
            return self._fetcher(url)
        if self.offline:
            raise FileNotFoundError(f"Offline mode: uncached URL {url}")
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                if is_fred:
                    # FRED CDN responds in <1s over HTTP/1.1 with default curl client
                    r = subprocess.run(
                        ["curl", "--http1.1", "-fsSL", "--max-time", "30", url],
                        capture_output=True,
                        check=False,
                    )
                    if r.returncode == 0 and len(r.stdout) > 20:
                        return r.stdout
                    last_err = RuntimeError(
                        f"curl rc={r.returncode}: {r.stderr.decode('utf-8', 'ignore')[:120]}"
                    )
                else:
                    req = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_UA})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = resp.read()
                        if len(data) > 20:
                            return data
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(0.6 * (2**attempt))
        raise RuntimeError(f"Failed downloading {url}: {last_err}")

    def harvest_all(self) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
        """Harvest all US daily FRED + Ken French series, strictly sealed `< 2024-01-01`."""
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        audit: dict[str, Any] = {}

        # 1. FRED daily series
        for sid in US_FRED_DAILY_IDS:
            key = f"fred_{sid.lower()}"
            local_p = self.cache_dir / f"fred_{sid}_pre2024.csv"
            ro_p = self._ro_index.get(f"fred:{sid.upper()}")
            raw_bytes: bytes | None = None
            src_origin = "missing"
            if ro_p is not None and ro_p.is_file():
                raw_bytes = ro_p.read_bytes()
                src_origin = "readonly_wave7j_cache"
            elif local_p.is_file() and local_p.stat().st_size > 20:
                raw_bytes = local_p.read_bytes()
                src_origin = "local_daily_cache"
            else:
                try:
                    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
                    fetched = self._download_bytes(url, is_fred=True)
                    raw_bytes = _seal_fred_csv_bytes_pre2024(
                        fetched, strict_fail_on_2024=self.strict_fail_on_2024
                    )
                    if self._fetcher is None and raw_bytes:
                        local_p.write_bytes(raw_bytes)
                    src_origin = "live_fred_http11"
                except Exception as exc:  # noqa: BLE001
                    audit[key] = {"status": "error", "error": str(exc)}
                    continue

            if raw_bytes:
                (ep, vals), n24 = _parse_fred_csv_pre2024(
                    raw_bytes, strict_fail_on_2024=self.strict_fail_on_2024
                )
                if len(ep) > 0:
                    series[key] = (ep, vals)
                    audit[key] = {
                        "status": "ok",
                        "origin": src_origin,
                        "n_obs": int(len(ep)),
                        "min_date": _epoch_day_to_iso(int(ep[0])),
                        "max_date": _epoch_day_to_iso(int(ep[-1])),
                        "n_2024_dropped": int(n24),
                    }
                else:
                    audit[key] = {"status": "empty", "origin": src_origin}

        # 2. Ken French daily zips (FF5 + ST_Rev + LT_Rev)
        for kf_id, url in US_KF_DAILY_URLS.items():
            local_p = self.cache_dir / f"{kf_id}.zip"
            ro_p = self._ro_index.get(url)
            raw_zip: bytes | None = None
            src_origin = "missing"
            if ro_p is not None and ro_p.is_file():
                raw_zip = ro_p.read_bytes()
                src_origin = "readonly_wave7j_cache"
            elif local_p.is_file() and local_p.stat().st_size > 50:
                raw_zip = local_p.read_bytes()
                src_origin = "local_daily_cache"
            else:
                try:
                    raw_zip = self._download_bytes(url, is_fred=False)
                    if self._fetcher is None and raw_zip:
                        local_p.write_bytes(raw_zip)
                    src_origin = "live_ken_french"
                except Exception as exc:  # noqa: BLE001
                    audit[kf_id] = {"status": "error", "error": str(exc)}
                    continue

            if raw_zip:
                parsed_cols, n24 = parse_ken_french_daily_csv_zip(
                    raw_zip, strict_fail_on_2024=self.strict_fail_on_2024
                )
                for cname, (ep, vals) in parsed_cols.items():
                    norm_c = re.sub(r"[^a-z0-9]+", "_", cname.lower()).strip("_")
                    if kf_id == "kf_st_rev_daily":
                        s_key = "kf_st_rev"
                    elif kf_id == "kf_lt_rev_daily":
                        s_key = "kf_lt_rev"
                    else:
                        s_key = f"kf_{norm_c}"
                    series[s_key] = (ep, vals)
                    audit[s_key] = {
                        "status": "ok",
                        "origin": src_origin,
                        "n_obs": int(len(ep)),
                        "min_date": _epoch_day_to_iso(int(ep[0])) if len(ep) else None,
                        "max_date": _epoch_day_to_iso(int(ep[-1])) if len(ep) else None,
                        "n_2024_dropped": int(n24),
                    }

        # 3. Yale Shiller pre-2000 CAPE & Excess CAPE Yield (1871..2023, sealed < 2024-01-01)
        sh_cache = self.cache_dir / "shiller_ie_data_pre2024.json"
        sh_loaded: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        sh_origin = "missing"
        if sh_cache.is_file() and sh_cache.stat().st_size > 100:
            try:
                doc = json.loads(sh_cache.read_text(encoding="utf-8"))
                for sk in ("shiller_cape", "shiller_ecy_spread"):
                    if sk in doc and len(doc[sk]["epochs"]) > 0:
                        ep_arr = np.asarray(doc[sk]["epochs"], dtype=np.int32)
                        val_arr = np.asarray(doc[sk]["values"], dtype=np.float64)
                        keep = (ep_arr < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(val_arr)
                        sh_loaded[sk] = (ep_arr[keep], val_arr[keep], 0)
                if sh_loaded:
                    sh_origin = "local_daily_cache"
            except Exception:  # noqa: BLE001
                sh_loaded = {}

        if not sh_loaded and (not self.offline or self._fetcher is not None):
            from mars_titan.data.us_historical_pit_harvester_v9 import (
                SHILLER_IE_DATA_URLS,
                parse_shiller_ie_data_csv,
                parse_shiller_ie_data_xls,
            )

            last_sh_err: str | None = None
            for sh_url in SHILLER_IE_DATA_URLS:
                try:
                    raw_sh = self._download_bytes(sh_url, is_fred=False)
                    if sh_url.lower().endswith(".csv") or (
                        len(raw_sh) >= 4
                        and raw_sh[:2] != b"PK"
                        and raw_sh[:4] != b"\xd0\xcf\x11\xe0"
                    ):
                        parsed_sh = parse_shiller_ie_data_csv(
                            raw_sh, strict_fail_on_2024=self.strict_fail_on_2024
                        )
                    else:
                        parsed_sh = parse_shiller_ie_data_xls(
                            raw_sh, strict_fail_on_2024=self.strict_fail_on_2024
                        )
                    if (
                        "shiller_cape" in parsed_sh
                        and len(parsed_sh["shiller_cape"][0]) > 0
                        and "shiller_ecy_spread" in parsed_sh
                        and len(parsed_sh["shiller_ecy_spread"][0]) > 0
                    ):
                        sh_loaded = {
                            sk: (
                                parsed_sh[sk][0].astype(np.int32),
                                parsed_sh[sk][1].astype(np.float64),
                                int(parsed_sh[sk][2]),
                            )
                            for sk in ("shiller_cape", "shiller_ecy_spread")
                        }
                        sh_origin = "live_yale_shiller"
                        if self._fetcher is None:
                            cache_doc = {
                                sk: {
                                    "epochs": sh_loaded[sk][0].tolist(),
                                    "values": sh_loaded[sk][1].tolist(),
                                }
                                for sk in sh_loaded
                            }
                            sh_cache.write_text(
                                json.dumps(cache_doc, sort_keys=True), encoding="utf-8"
                            )
                        break
                except SealedHoldoutViolationError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    last_sh_err = str(exc)
            if not sh_loaded and last_sh_err is not None:
                audit["shiller_ie_data"] = {"status": "unavailable", "error": last_sh_err[:200]}

        for sk, (ep, vals, n24) in sh_loaded.items():
            if len(ep) > 0:
                series[sk] = (ep, vals)
                audit[sk] = {
                    "status": "ok",
                    "origin": sh_origin,
                    "n_obs": int(len(ep)),
                    "min_date": _epoch_day_to_iso(int(ep[0])),
                    "max_date": _epoch_day_to_iso(int(ep[-1])),
                    "n_2024_dropped": int(n24),
                }

        return series, audit


# ---------------------------------------------------------------------------
# 2A & 2B. Official Eastmoney China Daily Macro & Per-Stock Institutional Flow
# ---------------------------------------------------------------------------


def parse_eastmoney_treasury_yield_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Parse Eastmoney `RPTA_WEB_TREASURYYIELD` strictly `< 2024-01-01`."""
    col_map = {
        "EMM00166462": "cgb_2y",
        "EMM00166466": "cgb_5y",
        "EMM00166469": "cgb_10y",
        "EMG00001306": "us_2y",
        "EMG00001310": "us_10y",
    }
    by_k: dict[str, dict[int, float]] = {v: {} for v in col_map.values()}
    n_2024 = 0
    for row in rows:
        ep = _parse_date_to_epoch(row.get("SOLAR_DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney TREASURYYIELD >= 2024 seal violation: {row.get('SOLAR_DATE')!r}"
                )
            continue
        for src_k, dst_k in col_map.items():
            v = _safe_float(row.get(src_k))
            if v is not None:
                by_k[dst_k][ep] = float(v)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for dst_k, dmap in by_k.items():
        if dmap:
            eps = sorted(dmap.keys())
            out[dst_k] = (
                np.asarray(eps, dtype=np.int32),
                np.asarray([dmap[e] for e in eps], dtype=np.float64),
            )
    return out, n_2024


def parse_eastmoney_shibor_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[tuple[np.ndarray, np.ndarray], int]:
    """Parse Eastmoney `RPT_IMP_INTRESTRATEN` SHIBOR rows strictly `< 2024-01-01`."""
    dmap: dict[int, float] = {}
    n_2024 = 0
    for row in rows:
        ep = _parse_date_to_epoch(row.get("REPORT_DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney SHIBOR >= 2024 seal violation: {row.get('REPORT_DATE')!r}"
                )
            continue
        v = _safe_float(row.get("IR_RATE"))
        if v is not None:
            dmap[ep] = float(v)
    eps = sorted(dmap.keys())
    return (
        np.asarray(eps, dtype=np.int32),
        np.asarray([dmap[e] for e in eps], dtype=np.float64),
    ), n_2024


def parse_eastmoney_mutual_deal_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Parse Eastmoney `RPT_MUTUAL_DEAL_HISTORY` Northbound flows strictly `< 2024-01-01`."""
    net_map: dict[int, float] = {}
    imbal_map: dict[int, float] = {}
    n_2024 = 0
    for row in rows:
        ep = _parse_date_to_epoch(row.get("TRADE_DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney MUTUAL_DEAL >= 2024 seal violation: {row.get('TRADE_DATE')!r}"
                )
            continue
        net = _safe_float(row.get("NET_DEAL_AMT"))
        if net is None:
            net = _safe_float(row.get("FUND_INFLOW"))
        if net is not None:
            net_map[ep] = float(net)
        buy = _safe_float(row.get("BUY_AMT"))
        sell = _safe_float(row.get("SELL_AMT"))
        if buy is not None and sell is not None and (buy + sell) > 1e-6:
            imbal_map[ep] = float(np.clip((buy - sell) / (buy + sell), -1.0, 1.0))

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, mp in (("nb_net_amt", net_map), ("nb_buy_imbal", imbal_map)):
        if mp:
            eps = sorted(mp.keys())
            out[k] = (
                np.asarray(eps, dtype=np.int32),
                np.asarray([mp[e] for e in eps], dtype=np.float64),
            )
    return out, n_2024


def parse_eastmoney_blocktrade_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[tuple[int, float, float, int]]], int]:
    """Parse & aggregate daily `RPT_DATA_BLOCKTRADE` per `(code6, trade_epoch)` strictly `< 2024`.

    Multiple block trades on the same `(code6, trade_epoch)` are aggregated into:
    `(trade_epoch, value_weighted_premium_ratio, total_deal_amt, n_trades)`.
    """
    agg: dict[tuple[str, int], list[float]] = {}
    n_2024 = 0
    for row in rows:
        code6 = normalize_cn_code6(row.get("SECURITY_CODE"))
        if len(code6) != 6:
            continue
        ep = _parse_date_to_epoch(row.get("TRADE_DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney BLOCKTRADE >= 2024 violation: {code6} {row.get('TRADE_DATE')!r}"
                )
            continue
        amt = _safe_float(row.get("DEAL_AMT"))
        prem = _safe_float(row.get("PREMIUM_RATIO"))
        if amt is None and prem is None:
            continue
        amt_v = max(0.0, float(amt)) if amt is not None else 0.0
        # Weight by deal_amt when available, else unit weight
        w = amt_v if amt_v > 0.0 else 1.0
        prem_v = float(np.clip(prem, -0.5, 0.5)) if prem is not None else 0.0
        has_p = 1.0 if prem is not None else 0.0
        key = (code6, ep)
        slot = agg.get(key)
        if slot is None:
            agg[key] = [prem_v * w * has_p, w * has_p, amt_v, 1.0]
        else:
            slot[0] += prem_v * w * has_p
            slot[1] += w * has_p
            slot[2] += amt_v
            slot[3] += 1.0

    by_code: dict[str, list[tuple[int, float, float, int]]] = {}
    for (code6, ep), s in sorted(agg.items()):
        vw_prem = (s[0] / s[1]) if s[1] > 0.0 else 0.0
        by_code.setdefault(code6, []).append((ep, float(vw_prem), float(s[2]), int(s[3])))
    return by_code, n_2024


def parse_eastmoney_billboard_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[tuple[int, float, float]]], int]:
    """Parse & deduplicate daily `RPT_DAILYBILLBOARD_DETAILSNEW` strictly `< 2024`.

    When a stock has both a 1-day listing reason and a 3-day cumulative reason (`连续三个交易日`)
    on the same `TRADE_DATE`, prefers the 1-day listing row (else max total buy+sell turnover)
    so daily institutional imbalance is NEVER double-counted!
    Returns `{code6: [(trade_epoch, net_imbalance_in_-1_1, total_deal_amt)]}`.
    """
    best: dict[tuple[str, int], tuple[int, float, float, float]] = {}
    n_2024 = 0
    for row in rows:
        code6 = normalize_cn_code6(row.get("SECURITY_CODE"))
        if len(code6) != 6:
            continue
        ep = _parse_date_to_epoch(row.get("TRADE_DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney BILLBOARD >= 2024 seal violation: {code6} {row.get('TRADE_DATE')!r}"
                )
            continue
        net_amt = _safe_float(row.get("BILLBOARD_NET_AMT"))
        buy_amt = _safe_float(row.get("BILLBOARD_BUY_AMT"))
        sell_amt = _safe_float(row.get("BILLBOARD_SELL_AMT"))
        if net_amt is None and (buy_amt is None or sell_amt is None):
            continue
        b_v = max(0.0, float(buy_amt)) if buy_amt is not None else 0.0
        s_v = max(0.0, float(sell_amt)) if sell_amt is not None else 0.0
        tot = b_v + s_v
        if net_amt is None:
            net_v = b_v - s_v
        else:
            net_v = float(net_amt)
        if tot <= 1e-6:
            tot = max(abs(net_v), 1.0)
        imbal = float(np.clip(net_v / tot, -1.0, 1.0))
        expl = str(row.get("EXPLANATION") or "")
        is_single_day = 1 if ("连续" not in expl) else 0
        key = (code6, ep)
        prev = best.get(key)
        cand = (is_single_day, tot, imbal, float(_safe_float(row.get("BILLBOARD_DEAL_AMT")) or tot))
        if prev is None or (cand[0], cand[1]) > (prev[0], prev[1]):
            best[key] = cand

    by_code: dict[str, list[tuple[int, float, float]]] = {}
    for (code6, ep), val in sorted(best.items()):
        by_code.setdefault(code6, []).append((ep, float(val[2]), float(val[3])))
    return by_code, n_2024


def parse_eastmoney_rzrq_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[tuple[int, float, float, float]]], int]:
    """Parse daily `RPTA_WEB_RZRQ_GGMX` margin financing & short selling strictly `< 2024`.

    Returns `{code6: [(date_epoch, rzye, rzmre, rqye)]}` sorted ascending by `date_epoch`.
    """
    dedup: dict[tuple[str, int], tuple[float, float, float]] = {}
    n_2024 = 0
    for row in rows:
        code6 = normalize_cn_code6(row.get("SCODE") or row.get("SECURITY_CODE"))
        if len(code6) != 6:
            continue
        ep = _parse_date_to_epoch(row.get("DATE"))
        if ep is None:
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney RZRQ >= 2024 seal violation: {code6} {row.get('DATE')!r}"
                )
            continue
        rzye = _safe_float(row.get("RZYE"))
        rzmre = _safe_float(row.get("RZMRE"))
        rqye = _safe_float(row.get("RQYE"))
        if rzye is None and rqye is None:
            continue
        dedup[(code6, ep)] = (
            max(0.0, float(rzye or 0.0)),
            max(0.0, float(rzmre or 0.0)),
            max(0.0, float(rqye or 0.0)),
        )

    by_code: dict[str, list[tuple[int, float, float, float]]] = {}
    for (code6, ep), (rzye_v, rzmre_v, rqye_v) in sorted(dedup.items()):
        by_code.setdefault(code6, []).append((ep, rzye_v, rzmre_v, rqye_v))
    return by_code, n_2024


class CnEastmoneyDailyHarvester:
    """Polite bounded-concurrency Eastmoney daily China macro + per-stock harvester."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        offline: bool = False,
        max_workers: int = 10,
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = bool(offline)
        self.max_workers = max(1, min(12, int(max_workers)))
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher = fetcher
        self._tls = threading.local()

    def _get_conn(self) -> http.client.HTTPSConnection:
        conn = getattr(self._tls, "conn", None)
        if conn is None:
            conn = _IPv4HTTPSConnection(EASTMONEY_DC_HOST, timeout=18)
            self._tls.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._tls.conn = None

    def _query_page(self, params: Mapping[str, Any]) -> dict[str, Any]:
        if self._fetcher is not None:
            return dict(self._fetcher(params))
        if self.offline:
            return {}
        qs = urllib.parse.urlencode(params)
        path = f"{EASTMONEY_DC_PATH}?{qs}"
        headers = {
            "User-Agent": _DEFAULT_UA,
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }
        for attempt in range(4):
            try:
                conn = self._get_conn()
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status == 200 and raw:
                    if (resp.getheader("Content-Encoding") or "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    return json.loads(raw.decode("utf-8"))
            except Exception:  # noqa: BLE001
                self._reset_conn()
            time.sleep(0.25 * (2**attempt) + random.uniform(0.0, 0.15))
        return {}

    def _fetch_all_pages(
        self,
        *,
        report_name: str,
        columns: str,
        filter_str: str,
        sort_col: str,
        page_size: int = 500,
        max_pages: int = 40,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        p1 = self._query_page(
            {
                "reportName": report_name,
                "columns": columns,
                "pageSize": page_size,
                "pageNumber": 1,
                "filter": filter_str,
                "sortColumns": sort_col,
                "sortTypes": "1",
            }
        )
        res = p1.get("result") or {}
        data1 = res.get("data") or []
        if not data1:
            return rows
        rows.extend(data1)
        pages = min(int(res.get("pages") or 1), int(max_pages))
        for pg in range(2, pages + 1):
            p = self._query_page(
                {
                    "reportName": report_name,
                    "columns": columns,
                    "pageSize": page_size,
                    "pageNumber": pg,
                    "filter": filter_str,
                    "sortColumns": sort_col,
                    "sortTypes": "1",
                }
            )
            d = (p.get("result") or {}).get("data") or []
            if not d:
                break
            rows.extend(d)
        return rows

    def harvest_macro_all(self) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
        """Harvest Eastmoney CN Treasury Yield, SHIBOR (O/N, 1W, 3M), & Northbound Stock Connect."""
        cache_p = self.cache_dir / "cn_eastmoney_macro_daily_v9.npz"
        if cache_p.is_file() and self._fetcher is None:
            with np.load(cache_p, allow_pickle=False) as z:
                keys = [str(x) for x in z["series_keys"].tolist()]
                out = {
                    k: (
                        np.asarray(z[f"{k}__ep"], dtype=np.int32),
                        np.asarray(z[f"{k}__val"], dtype=np.float64),
                    )
                    for k in keys
                }
                return out, json.loads(str(z["audit_json"].item()))

        t0 = time.monotonic()
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        audit: dict[str, Any] = {}

        # 1. RPTA_WEB_TREASURYYIELD (1990..2023, CN 2Y/5Y/10Y from 2002-01-04!)
        ty_rows = self._fetch_all_pages(
            report_name="RPTA_WEB_TREASURYYIELD",
            columns="SOLAR_DATE,EMM00166462,EMM00166466,EMM00166469,EMG00001306,EMG00001310",
            filter_str="(SOLAR_DATE<'2024-01-01')",
            sort_col="SOLAR_DATE",
            page_size=500,
            max_pages=25,
        )
        ty_parsed, ty_24 = parse_eastmoney_treasury_yield_rows(
            ty_rows, strict_fail_on_2024=self.strict_fail_on_2024
        )
        for k, (ep, vals) in ty_parsed.items():
            series[k] = (ep, vals)
            audit[k] = {
                "n_obs": int(len(ep)),
                "min_date": _epoch_day_to_iso(int(ep[0])),
                "max_date": _epoch_day_to_iso(int(ep[-1])),
                "n_2024_dropped": int(ty_24),
            }

        # 2. RPT_IMP_INTRESTRATEN SHIBOR O/N (001), 1W (101), 3M (203)
        for skey, ind_id in CN_SHIBOR_INDICATORS.items():
            sh_rows = self._fetch_all_pages(
                report_name="RPT_IMP_INTRESTRATEN",
                columns="REPORT_DATE,IR_RATE,INDICATOR_ID",
                filter_str=f'(MARKET_CODE="001")(INDICATOR_ID="{ind_id}")(REPORT_DATE<\'2024-01-01\')',
                sort_col="REPORT_DATE",
                page_size=500,
                max_pages=15,
            )
            (ep, vals), sh_24 = parse_eastmoney_shibor_rows(
                sh_rows, strict_fail_on_2024=self.strict_fail_on_2024
            )
            if len(ep) > 0:
                series[skey] = (ep, vals)
                audit[skey] = {
                    "indicator_id": ind_id,
                    "n_obs": int(len(ep)),
                    "min_date": _epoch_day_to_iso(int(ep[0])),
                    "max_date": _epoch_day_to_iso(int(ep[-1])),
                    "n_2024_dropped": int(sh_24),
                }

        # 3. RPT_MUTUAL_DEAL_HISTORY Northbound Total (MUTUAL_TYPE="005", 2014-11-17..2023-12-29)
        nb_rows = self._fetch_all_pages(
            report_name="RPT_MUTUAL_DEAL_HISTORY",
            columns="MUTUAL_TYPE,TRADE_DATE,FUND_INFLOW,NET_DEAL_AMT,BUY_AMT,SELL_AMT",
            filter_str="(MUTUAL_TYPE=\"005\")(TRADE_DATE<'2024-01-01')",
            sort_col="TRADE_DATE",
            page_size=500,
            max_pages=10,
        )
        nb_parsed, nb_24 = parse_eastmoney_mutual_deal_rows(
            nb_rows, strict_fail_on_2024=self.strict_fail_on_2024
        )
        for k, (ep, vals) in nb_parsed.items():
            series[k] = (ep, vals)
            audit[k] = {
                "n_obs": int(len(ep)),
                "min_date": _epoch_day_to_iso(int(ep[0])),
                "max_date": _epoch_day_to_iso(int(ep[-1])),
                "n_2024_dropped": int(nb_24),
            }

        audit["_elapsed_seconds"] = round(time.monotonic() - t0, 2)

        if self._fetcher is None and series:
            save_kw: dict[str, Any] = {
                "series_keys": np.asarray(sorted(series.keys())),
                "audit_json": np.asarray(json.dumps(audit, sort_keys=True)),
            }
            for k, (ep, vals) in series.items():
                save_kw[f"{k}__ep"] = ep
                save_kw[f"{k}__val"] = vals
            tmp_p = cache_p.with_name(cache_p.stem + ".tmp.npz")
            np.savez_compressed(tmp_p, **save_kw)
            tmp_p.replace(cache_p)

        return series, audit

    def harvest_per_stock_all(
        self,
        tickers: Sequence[str],
    ) -> dict[str, Any]:
        """Harvest Block Trades, Dragon-Tiger List, and RZRQ across all 810 CN tickers.

        Uses IPv4 keep-alive + gzip, batched `in (...)` queries (`pageSize=2000`) for
        BlockTrade (batch=4) & Billboard (batch=10), and per-table atomic checkpoints on disk.
        """
        codes = [normalize_cn_code6(t) for t in tickers if len(normalize_cn_code6(t)) == 6]
        cache_p = self.cache_dir / "cn_eastmoney_per_stock_daily_v9.json"
        if cache_p.is_file() and self._fetcher is None:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if cached.get("n_tickers") == len(codes):
                return cached

        t0 = time.monotonic()
        n_2024_tot = 0

        # --- Table 1: BlockTrade (`RPT_DATA_BLOCKTRADE`, batch=4, pageSize=2000) ---
        bt_ckpt = self.cache_dir / "cn_blocktrade_daily_v9.json"
        if bt_ckpt.is_file() and self._fetcher is None:
            blocktrade_by_code: dict[str, list[list[Any]]] = json.loads(
                bt_ckpt.read_text(encoding="utf-8")
            )
            print(
                f"  [CN BlockTrade] Loaded checkpoint ({len(blocktrade_by_code)} tickers)",
                flush=True,
            )
        else:
            blocktrade_by_code = {}
            bt_batches = [codes[i : i + 4] for i in range(0, len(codes), 4)]
            t_bt = time.monotonic()

            def _fetch_bt_batch(batch: list[str]) -> tuple[dict[str, list[list[Any]]], int]:
                in_str = '","'.join(batch)
                flt = (
                    f"(SECURITY_CODE=\"{batch[0]}\")(TRADE_DATE<'2024-01-01')"
                    if len(batch) == 1
                    else f"(SECURITY_CODE in (\"{in_str}\"))(TRADE_DATE<'2024-01-01')"
                )
                rows = self._fetch_all_pages(
                    report_name="RPT_DATA_BLOCKTRADE",
                    columns="SECURITY_CODE,TRADE_DATE,PREMIUM_RATIO,DEAL_AMT",
                    filter_str=flt,
                    sort_col="TRADE_DATE",
                    page_size=2000,
                    max_pages=20,
                )
                parsed, d24 = parse_eastmoney_blocktrade_rows(
                    rows, strict_fail_on_2024=self.strict_fail_on_2024
                )
                return {k: [list(x) for x in v] for k, v in parsed.items()}, d24

            if self.max_workers <= 1 or len(bt_batches) <= 2:
                for b in bt_batches:
                    mp, d24 = _fetch_bt_batch(b)
                    n_2024_tot += d24
                    blocktrade_by_code.update(mp)
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = [pool.submit(_fetch_bt_batch, b) for b in bt_batches]
                    done = 0
                    for fut in as_completed(futs):
                        mp, d24 = fut.result()
                        done += 1
                        n_2024_tot += d24
                        blocktrade_by_code.update(mp)
                        if done % 50 == 0 or done == len(bt_batches):
                            print(
                                f"  [CN BlockTrade] {done}/{len(bt_batches)} batches "
                                f"(tickers={len(blocktrade_by_code)}, "
                                f"{time.monotonic() - t_bt:.1f}s)",
                                flush=True,
                            )
            if self._fetcher is None and blocktrade_by_code:
                tmp = bt_ckpt.with_name(bt_ckpt.stem + ".tmp.json")
                tmp.write_text(
                    json.dumps(blocktrade_by_code, separators=(",", ":")), encoding="utf-8"
                )
                tmp.replace(bt_ckpt)

        # --- Table 2: Dragon-Tiger List (`RPT_DAILYBILLBOARD_DETAILSNEW`, batch=10, ps=2000) ---
        bb_ckpt = self.cache_dir / "cn_billboard_daily_v9.json"
        if bb_ckpt.is_file() and self._fetcher is None:
            billboard_by_code: dict[str, list[list[Any]]] = json.loads(
                bb_ckpt.read_text(encoding="utf-8")
            )
            print(
                f"  [CN Billboard] Loaded checkpoint ({len(billboard_by_code)} tickers)",
                flush=True,
            )
        else:
            billboard_by_code = {}
            bb_batches = [codes[i : i + 10] for i in range(0, len(codes), 10)]
            t_bb = time.monotonic()

            def _fetch_bb_batch(batch: list[str]) -> tuple[dict[str, list[list[Any]]], int]:
                in_str = '","'.join(batch)
                flt = (
                    f"(SECURITY_CODE=\"{batch[0]}\")(TRADE_DATE<'2024-01-01')"
                    if len(batch) == 1
                    else f"(SECURITY_CODE in (\"{in_str}\"))(TRADE_DATE<'2024-01-01')"
                )
                rows = self._fetch_all_pages(
                    report_name="RPT_DAILYBILLBOARD_DETAILSNEW",
                    columns=(
                        "SECURITY_CODE,TRADE_DATE,BILLBOARD_NET_AMT,"
                        "BILLBOARD_BUY_AMT,BILLBOARD_SELL_AMT,BILLBOARD_DEAL_AMT,EXPLANATION"
                    ),
                    filter_str=flt,
                    sort_col="TRADE_DATE",
                    page_size=2000,
                    max_pages=15,
                )
                parsed, d24 = parse_eastmoney_billboard_rows(
                    rows, strict_fail_on_2024=self.strict_fail_on_2024
                )
                return {k: [list(x) for x in v] for k, v in parsed.items()}, d24

            if self.max_workers <= 1 or len(bb_batches) <= 2:
                for b in bb_batches:
                    mp, d24 = _fetch_bb_batch(b)
                    n_2024_tot += d24
                    billboard_by_code.update(mp)
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = [pool.submit(_fetch_bb_batch, b) for b in bb_batches]
                    done = 0
                    for fut in as_completed(futs):
                        mp, d24 = fut.result()
                        done += 1
                        n_2024_tot += d24
                        billboard_by_code.update(mp)
                        if done % 25 == 0 or done == len(bb_batches):
                            print(
                                f"  [CN Billboard] {done}/{len(bb_batches)} batches "
                                f"(tickers={len(billboard_by_code)}, "
                                f"{time.monotonic() - t_bb:.1f}s)",
                                flush=True,
                            )
            if self._fetcher is None and billboard_by_code:
                tmp = bb_ckpt.with_name(bb_ckpt.stem + ".tmp.json")
                tmp.write_text(
                    json.dumps(billboard_by_code, separators=(",", ":")), encoding="utf-8"
                )
                tmp.replace(bb_ckpt)

        # --- Table 3: Margin & Short (`RPTA_WEB_RZRQ_GGMX`, single-stock IPv4 keep-alive) ---
        rz_ckpt = self.cache_dir / "cn_rzrq_daily_v9.json"
        if rz_ckpt.is_file() and self._fetcher is None:
            rzrq_by_code: dict[str, list[list[Any]]] = json.loads(
                rz_ckpt.read_text(encoding="utf-8")
            )
            print(f"  [CN RZRQ] Loaded checkpoint ({len(rzrq_by_code)} tickers)", flush=True)
        else:
            rzrq_by_code = {}
            t_rz = time.monotonic()

            def _fetch_rz_one(c6: str) -> tuple[str, list[list[Any]], int]:
                rows = self._fetch_all_pages(
                    report_name="RPTA_WEB_RZRQ_GGMX",
                    columns="SCODE,DATE,RZYE,RZMRE,RQYE",
                    filter_str=f"(SCODE=\"{c6}\")(DATE<'2024-01-01')",
                    sort_col="DATE",
                    page_size=500,
                    max_pages=15,
                )
                parsed, d24 = parse_eastmoney_rzrq_rows(
                    rows, strict_fail_on_2024=self.strict_fail_on_2024
                )
                return c6, [list(x) for x in parsed.get(c6, [])], d24

            if self.max_workers <= 1 or len(codes) <= 4:
                for c6 in codes:
                    code6, recs, d24 = _fetch_rz_one(c6)
                    n_2024_tot += d24
                    if recs:
                        rzrq_by_code[code6] = recs
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = [pool.submit(_fetch_rz_one, c6) for c6 in codes]
                    done = 0
                    for fut in as_completed(futs):
                        code6, recs, d24 = fut.result()
                        done += 1
                        n_2024_tot += d24
                        if recs:
                            rzrq_by_code[code6] = recs
                        if done % 100 == 0 or done == len(codes):
                            print(
                                f"  [CN RZRQ] {done}/{len(codes)} stocks "
                                f"(covered={len(rzrq_by_code)}, {time.monotonic() - t_rz:.1f}s)",
                                flush=True,
                            )
            if self._fetcher is None and rzrq_by_code:
                tmp = rz_ckpt.with_name(rz_ckpt.stem + ".tmp.json")
                tmp.write_text(json.dumps(rzrq_by_code, separators=(",", ":")), encoding="utf-8")
                tmp.replace(rz_ckpt)

        payload = {
            "n_tickers": len(codes),
            "blocktrade_by_code": blocktrade_by_code,
            "billboard_by_code": billboard_by_code,
            "rzrq_by_code": rzrq_by_code,
            "stats": {
                "n_tickers": len(codes),
                "blocktrade_tickers_covered": len(blocktrade_by_code),
                "blocktrade_total_stock_days": sum(len(v) for v in blocktrade_by_code.values()),
                "billboard_tickers_covered": len(billboard_by_code),
                "billboard_total_stock_days": sum(len(v) for v in billboard_by_code.values()),
                "rzrq_tickers_covered": len(rzrq_by_code),
                "rzrq_total_stock_days": sum(len(v) for v in rzrq_by_code.values()),
                "n_2024_rows_dropped": int(n_2024_tot),
                "elapsed_seconds": round(time.monotonic() - t0, 2),
            },
        }
        if self._fetcher is None and (blocktrade_by_code or billboard_by_code or rzrq_by_code):
            tmp_p = cache_p.with_name(cache_p.stem + ".tmp.json")
            tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp_p.replace(cache_p)
        return payload


# ---------------------------------------------------------------------------
# Strict t+1 PIT Alignment for CN Per-Stock BlockTrade, Billboard & RZRQ
# ---------------------------------------------------------------------------


def align_cn_blocktrade_pit_to_panel(
    blocktrade_by_code: Mapping[str, Sequence[Sequence[Any]]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    active_mask: np.ndarray,
    dollar_vol: np.ndarray | None = None,
    *,
    pit_lag_days: int = 1,
    max_gap_days: int = 14,
) -> dict[str, Any]:
    """Align CN Block Trades strictly `t+1` PIT onto `[T, N]` panel."""
    lag = max(1, int(pit_lag_days))
    sess = np.asarray(session_epochs, dtype=np.int64)
    t_len, n_a = active_mask.shape
    prem_day = np.full((t_len, n_a), np.nan, dtype=np.float64)
    amt_day = np.zeros((t_len, n_a), dtype=np.float64)
    day_mask = np.zeros((t_len, n_a), dtype=bool)
    max_avail = -1

    for j, tk in enumerate(tickers):
        c6 = normalize_cn_code6(tk)
        recs = blocktrade_by_code.get(c6)
        if not recs or t_len == 0:
            continue
        for rec in recs:
            d_ep = int(rec[0])
            if d_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            avail = d_ep + lag
            if avail >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            pos = int(np.searchsorted(sess, avail, side="left"))
            if pos >= t_len or (int(sess[pos]) - d_ep) > int(max_gap_days):
                continue
            prem_day[pos, j] = float(rec[1])
            amt_day[pos, j] = max(0.0, float(rec[2]))
            day_mask[pos, j] = True
            max_avail = max(max_avail, int(sess[pos]))

    day_mask &= active_mask
    # Causal 21d fixed-width decayed premium & intensity (0.0 online == batch!)
    prem_ewm21 = _causal_ewm_fixed_2d(
        prem_day, day_mask, window=21, decay=0.88, mode="weighted_mean"
    )
    win21_cnt = _causal_ewm_fixed_2d(
        day_mask.astype(np.float64), day_mask, window=21, decay=1.0, mode="sum"
    )
    win21_mask = active_mask & (win21_cnt > 0.5)

    amt_sum21 = _causal_ewm_fixed_2d(amt_day, day_mask, window=21, decay=1.0, mode="sum")
    if dollar_vol is not None and t_len > 1:
        dv = np.where(active_mask & np.isfinite(dollar_vol), np.maximum(dollar_vol, 0.0), 0.0)
        dv_ma21 = _causal_ewm_fixed_2d(dv, active_mask, window=21, decay=1.0, mode="weighted_mean")
        # Strictly lagged (< t) 21d liquidity scale -> zero same-day volume dependency!
        dv_lag = np.zeros_like(dv_ma21)
        dv_lag[1:] = dv_ma21[:-1]
        scale = np.maximum(dv_lag, 1e6)
    else:
        scale = np.full((t_len, n_a), 1e7, dtype=np.float64)
    intensity_raw = np.where(win21_mask, np.log1p(amt_sum21 / scale), 0.0)

    f_prem = _cross_sectional_zscore_2d(
        np.where(win21_mask, prem_ewm21, np.nan), win21_mask, limit=6.0
    )
    f_inten = _cross_sectional_zscore_2d(intensity_raw, active_mask, limit=6.0)
    return {
        "features": {
            "cn_d9_block_premium_ewm21": _clip_f32(f_prem, limit=DAILY_FEATURE_LIMIT),
            "cn_d9_block_intensity_21d": _clip_f32(f_inten, limit=DAILY_FEATURE_LIMIT),
        },
        "cn_blocktrade_day_mask": day_mask.astype(np.uint8),
        "cn_blocktrade_win21_mask": win21_mask.astype(np.uint8),
        "max_available_epoch": max_avail,
    }


def align_cn_billboard_pit_to_panel(
    billboard_by_code: Mapping[str, Sequence[Sequence[Any]]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    active_mask: np.ndarray,
    *,
    pit_lag_days: int = 1,
    max_gap_days: int = 14,
) -> dict[str, Any]:
    """Align CN Dragon-Tiger List (`龙虎榜`) strictly `t+1` PIT onto `[T, N]` panel."""
    lag = max(1, int(pit_lag_days))
    sess = np.asarray(session_epochs, dtype=np.int64)
    t_len, n_a = active_mask.shape
    imbal_day = np.zeros((t_len, n_a), dtype=np.float64)
    day_mask = np.zeros((t_len, n_a), dtype=bool)
    max_avail = -1

    for j, tk in enumerate(tickers):
        c6 = normalize_cn_code6(tk)
        recs = billboard_by_code.get(c6)
        if not recs or t_len == 0:
            continue
        for rec in recs:
            d_ep = int(rec[0])
            if d_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            avail = d_ep + lag
            if avail >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            pos = int(np.searchsorted(sess, avail, side="left"))
            if pos >= t_len or (int(sess[pos]) - d_ep) > int(max_gap_days):
                continue
            imbal_day[pos, j] = float(np.clip(rec[1], -1.0, 1.0))
            day_mask[pos, j] = True
            max_avail = max(max_avail, int(sess[pos]))

    day_mask &= active_mask
    imbal_ewm21 = _causal_ewm_fixed_2d(imbal_day, day_mask, window=21, decay=0.85, mode="sum")
    cnt21 = _causal_ewm_fixed_2d(
        day_mask.astype(np.float64), day_mask, window=21, decay=1.0, mode="sum"
    )
    win21_mask = active_mask & (cnt21 > 0.5)

    f_imbal = _cross_sectional_zscore_2d(
        np.where(win21_mask, imbal_ewm21, np.nan), win21_mask, limit=6.0
    )
    f_freq = _cross_sectional_zscore_2d(np.log1p(cnt21), active_mask, limit=6.0)
    return {
        "features": {
            "cn_d9_billboard_net_imbal_21d": _clip_f32(f_imbal, limit=DAILY_FEATURE_LIMIT),
            "cn_d9_billboard_freq_21d": _clip_f32(f_freq, limit=DAILY_FEATURE_LIMIT),
        },
        "cn_billboard_day_mask": day_mask.astype(np.uint8),
        "cn_billboard_win21_mask": win21_mask.astype(np.uint8),
        "max_available_epoch": max_avail,
    }


def align_cn_rzrq_pit_to_panel(
    rzrq_by_code: Mapping[str, Sequence[Sequence[Any]]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    active_mask: np.ndarray,
    *,
    pit_lag_days: int = 1,
    max_gap_days: int = 14,
) -> dict[str, Any]:
    """Align CN Margin Financing & Short-Selling (`融资融券`) strictly `t+1` PIT onto `[T, N]`."""
    lag = max(1, int(pit_lag_days))
    sess = np.asarray(session_epochs, dtype=np.int64)
    t_len, n_a = active_mask.shape
    rzye = np.full((t_len, n_a), np.nan, dtype=np.float64)
    rzmre = np.full((t_len, n_a), np.nan, dtype=np.float64)
    rqye = np.full((t_len, n_a), np.nan, dtype=np.float64)
    obs = np.zeros((t_len, n_a), dtype=bool)
    max_avail = -1

    for j, tk in enumerate(tickers):
        c6 = normalize_cn_code6(tk)
        recs = rzrq_by_code.get(c6)
        if not recs or t_len == 0:
            continue
        for rec in recs:
            d_ep = int(rec[0])
            if d_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            avail = d_ep + lag
            if avail >= PRE_2024_EPOCH_DAY_LIMIT:
                continue
            pos = int(np.searchsorted(sess, avail, side="left"))
            if pos >= t_len or (int(sess[pos]) - d_ep) > int(max_gap_days):
                continue
            v_zye = max(0.0, float(rec[1]))
            v_zmre = max(0.0, float(rec[2]))
            v_qye = max(0.0, float(rec[3]))
            if v_zye <= 0.0 and v_qye <= 0.0:
                continue
            rzye[pos, j] = v_zye
            rzmre[pos, j] = v_zmre
            rqye[pos, j] = v_qye
            obs[pos, j] = True
            max_avail = max(max_avail, int(sess[pos]))

    obs &= active_mask
    # Strictly causal 5d and 21d margin balance growth (using exact lag on already t+1 PIT matrix!)
    log_rzye = np.where(obs & (rzye > 0.0), np.log1p(rzye), np.nan)
    drzye_5 = np.full((t_len, n_a), np.nan, dtype=np.float64)
    drzye_21 = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len > 5:
        ok5 = np.isfinite(log_rzye[5:]) & np.isfinite(log_rzye[:-5])
        drzye_5[5:] = np.where(ok5, log_rzye[5:] - log_rzye[:-5], np.nan)
    if t_len > 21:
        ok21 = np.isfinite(log_rzye[21:]) & np.isfinite(log_rzye[:-21])
        drzye_21[21:] = np.where(ok21, log_rzye[21:] - log_rzye[:-21], np.nan)

    buy_vel = np.where(
        obs & (rzye > 1.0) & np.isfinite(rzmre),
        np.log1p(np.maximum(rzmre, 0.0) / np.maximum(rzye, 1.0)),
        np.nan,
    )
    short_ratio = np.where(
        obs & (rzye > 1.0) & np.isfinite(rqye),
        np.log1p(100.0 * np.maximum(rqye, 0.0) / np.maximum(rzye, 1.0)),
        np.nan,
    )

    f_d5 = _cross_sectional_zscore_2d(drzye_5, obs & np.isfinite(drzye_5), limit=6.0)
    f_d21 = _cross_sectional_zscore_2d(drzye_21, obs & np.isfinite(drzye_21), limit=6.0)
    f_vel = _cross_sectional_zscore_2d(buy_vel, obs & np.isfinite(buy_vel), limit=6.0)
    f_rq = _cross_sectional_zscore_2d(short_ratio, obs & np.isfinite(short_ratio), limit=6.0)
    return {
        "features": {
            "cn_d9_rzrq_drzye_5d": _clip_f32(f_d5, limit=DAILY_FEATURE_LIMIT),
            "cn_d9_rzrq_drzye_21d": _clip_f32(f_d21, limit=DAILY_FEATURE_LIMIT),
            "cn_d9_rzrq_rzmre_to_rzye": _clip_f32(f_vel, limit=DAILY_FEATURE_LIMIT),
            "cn_d9_rzrq_rqye_to_rzye": _clip_f32(f_rq, limit=DAILY_FEATURE_LIMIT),
        },
        "cn_rzrq_observed_mask": obs.astype(np.uint8),
        "max_available_epoch": max_avail,
    }


# ---------------------------------------------------------------------------
# 1C & 2C. Strictly Causal 100%-All-Years Cross-Sectional Factor & Microstructure
# (ALL use strictly lagged [t - W .. t - 1] fixed-width windows -> 0.0 online == batch!)
# ---------------------------------------------------------------------------


def _compute_panel_returns(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal close-to-close, overnight, intraday returns & active mask."""
    c = np.asarray(close_p, dtype=np.float64)
    o = np.asarray(open_p, dtype=np.float64)
    h = np.asarray(high_p, dtype=np.float64)
    lo = np.asarray(low_p, dtype=np.float64)
    t_len, n_a = c.shape
    pos_c = np.isfinite(c) & (c > 0.0)
    if volume is not None:
        v = np.asarray(volume, dtype=np.float64)
        active = pos_c & np.isfinite(v) & (v > 0.0)
    else:
        v = np.where(pos_c, 1.0, 0.0)
        active = pos_c

    ret_cc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    ret_on = np.full((t_len, n_a), np.nan, dtype=np.float64)
    ret_id = np.full((t_len, n_a), np.nan, dtype=np.float64)
    pos_o = np.isfinite(o) & (o > 0.0)
    if t_len > 1:
        ok_cc = pos_c[1:] & pos_c[:-1]
        ret_cc[1:] = np.where(
            ok_cc,
            np.clip(np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12)), -0.35, 0.35),
            np.nan,
        )
        ok_on = pos_o[1:] & pos_c[:-1]
        ret_on[1:] = np.where(
            ok_on,
            np.clip(np.log(np.maximum(o[1:], 1e-12) / np.maximum(c[:-1], 1e-12)), -0.25, 0.25),
            np.nan,
        )
    ok_id = pos_c & pos_o
    ret_id[:] = np.where(
        ok_id,
        np.clip(np.log(np.maximum(c, 1e-12) / np.maximum(o, 1e-12)), -0.25, 0.25),
        np.nan,
    )
    dvol = np.where(active, c * np.maximum(v, 0.0), 0.0)
    return {
        "active": active,
        "ret_cc": ret_cc,
        "ret_on": ret_on,
        "ret_id": ret_id,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "dollar_vol": dvol,
    }


def compute_rolling_down_up_beta_asym_2d(
    ret_cc: np.ndarray,
    active: np.ndarray,
    mkt_ret: np.ndarray,
    *,
    window: int = 63,
    min_side_obs: int = 8,
    shrink_n: float = 5.0,
    asset_chunk: int = 512,
) -> np.ndarray:
    """Rolling 63d (`[t-W..t-1]`) Ang-Chen-Xing Downside minus Upside Beta (`beta_dn - beta_up`).

    Strictly lagged `< t`, exact fixed-width windows -> bit-exact `0.0` online == batch & causality!
    """
    t_len, n_a = ret_cc.shape
    raw = np.zeros((t_len, n_a), dtype=np.float64)
    w = max(16, int(window))
    m_s = max(4, int(min_side_obs))
    if t_len <= m_s or n_a == 0:
        return np.zeros((t_len, n_a), dtype=np.float32)

    rm = np.where(np.isfinite(mkt_ret), mkt_ret.astype(np.float64), 0.0)
    rm_ok = np.isfinite(mkt_ret)
    # Use rolling market median/zero split: rm < 0 (down-market days) vs rm >= 0 (up-market days)
    is_down = rm_ok & (rm < 0.0)
    is_up = rm_ok & (rm >= 0.0)

    def _side_beta(side_mask_t: np.ndarray) -> np.ndarray:
        out_b = np.zeros((t_len, n_a), dtype=np.float64)
        for c0 in range(0, n_a, asset_chunk):
            c1 = min(c0 + asset_chunk, n_a)
            y_sub = ret_cc[:, c0:c1]
            a_sub = active[:, c0:c1] & np.isfinite(y_sub) & side_mask_t[:, None]
            out_b[:, c0:c1] = _rolling_lagged_beta_exact_2d(
                rm,
                y_sub,
                a_sub,
                window=w,
                min_obs=m_s,
                shrink_prior_n=shrink_n,
            )
        return out_b

    b_down = _side_beta(is_down)
    b_up = _side_beta(is_up)
    raw = b_down - b_up
    z = _cross_sectional_zscore_2d(raw, active, limit=6.0)
    return _clip_f32(z, limit=DAILY_FEATURE_LIMIT)


def compute_rolling_multifactor_idio_2d(
    ret_cc: np.ndarray,
    active: np.ndarray,
    factors_tk: np.ndarray,
    rf_t: np.ndarray | None = None,
    *,
    window: int = 63,
    min_obs: int = 30,
    ridge_eps: float = 1e-7,
    return_factor_beta_indices: Sequence[int] = (),
) -> dict[str, np.ndarray]:
    """Exact strictly lagged (`[t-W..t-1]`) multi-factor OLS Idiosyncratic Alpha IR & `1 - R^2`.

    For each day `t`, solves `Y = X B + E` over `[t - W .. t - 1]` where `X = [1, F_1, ..., F_K]`.
    Uses fast BLAS batch solve for fully-observed stocks and exact masked normal equations for
    partially-observed stocks (`cnt >= min_obs`), guaranteeing **bit-exact `0.0` online == batch
    parity** AND **`0.0` future-mutation causality**!
    """
    t_len, n_a = ret_cc.shape
    k_fac = int(factors_tk.shape[1]) if factors_tk.ndim == 2 else 0
    alpha_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    var_ratio_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    beta_raws = {
        int(bi): np.full((t_len, n_a), np.nan, dtype=np.float64)
        for bi in return_factor_beta_indices
    }

    w = max(16, int(window))
    m_obs = max(k_fac + 5, int(min_obs))
    if t_len <= m_obs or n_a == 0 or k_fac == 0:
        out_empty = {
            "idio_alpha_ir": np.zeros((t_len, n_a), dtype=np.float32),
            "idio_var_ratio": np.zeros((t_len, n_a), dtype=np.float32),
        }
        for bi in return_factor_beta_indices:
            out_empty[f"beta_{bi}"] = np.zeros((t_len, n_a), dtype=np.float32)
        return out_empty

    rf = np.zeros((t_len,), dtype=np.float64) if rf_t is None else np.nan_to_num(rf_t, nan=0.0)
    fac_ok = np.all(np.isfinite(factors_tk), axis=1)
    y_ex = ret_cc - rf[:, None]
    y_ok = active & np.isfinite(y_ex) & fac_ok[:, None]
    y_clean = np.where(y_ok, y_ex, 0.0)
    f_clean = np.where(fac_ok[:, None], factors_tk.astype(np.float64), 0.0)

    p_dim = k_fac + 1
    eye_p = np.eye(p_dim, dtype=np.float64)
    eye_p[0, 0] = 0.0  # Do not shrink intercept

    for t in range(m_obs, t_len):
        t0 = max(0, t - w)
        f_w = f_clean[t0:t]  # [L, K]
        f_ok_w = fac_ok[t0:t]
        n_fok = int(f_ok_w.sum())
        if n_fok < m_obs:
            continue

        # Restrict window to days where all factors are finite
        x_w = np.empty((n_fok, p_dim), dtype=np.float64)
        x_w[:, 0] = 1.0
        x_w[:, 1:] = f_w[f_ok_w]
        y_w = y_clean[t0:t][f_ok_w]  # [L_ok, N]
        m_w = y_ok[t0:t][f_ok_w]  # [L_ok, N]
        cnt = m_w.sum(axis=0)  # [N]

        # Fast path: stocks observed on ALL factor-valid days in the window (~90% of active!)
        full_idx = np.where(cnt == n_fok)[0]
        if len(full_idx) > 0:
            xtx = x_w.T @ x_w + ridge_eps * eye_p
            xty = x_w.T @ y_w[:, full_idx]  # [P, M]
            try:
                coef = np.linalg.solve(xtx, xty)  # [P, M]
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(xtx, xty, rcond=None)[0]
            y_sub = y_w[:, full_idx]
            resid = y_sub - (x_w @ coef)
            sse = (resid * resid).sum(axis=0)
            y_mu = y_sub.mean(axis=0, keepdims=True)
            sst = ((y_sub - y_mu) ** 2).sum(axis=0)
            dof = max(1.0, float(n_fok - p_dim))
            sig_eps = np.sqrt(np.maximum(sse / dof, 0.0))
            ok_v = sst > 1e-12
            alpha_raw[t, full_idx] = np.where(
                ok_v & (sig_eps > 1e-8),
                coef[0] / np.maximum(sig_eps, 1e-8),
                0.0,
            )
            var_ratio_raw[t, full_idx] = np.where(
                ok_v, np.clip(sse / np.maximum(sst, 1e-12), 0.0, 1.0), np.nan
            )
            for bi, bmat in beta_raws.items():
                bmat[t, full_idx] = np.where(ok_v, coef[1 + bi], np.nan)

        # Exact masked path for stocks with partial observations (min_obs <= cnt < n_fok)
        part_idx = np.where((cnt >= m_obs) & (cnt < n_fok))[0]
        if len(part_idx) > 0:
            for ai in part_idx:
                mi = m_w[:, ai]
                xi = x_w[mi]
                yi = y_w[mi, ai]
                xtx = xi.T @ xi + ridge_eps * eye_p
                xty = xi.T @ yi
                try:
                    c_i = np.linalg.solve(xtx, xty)
                except np.linalg.LinAlgError:
                    continue
                res_i = yi - (xi @ c_i)
                sse_i = float((res_i * res_i).sum())
                sst_i = float(((yi - yi.mean()) ** 2).sum())
                if sst_i <= 1e-12:
                    continue
                dof_i = max(1.0, float(len(yi) - p_dim))
                sig_i = math.sqrt(max(sse_i / dof_i, 0.0))
                alpha_raw[t, ai] = (c_i[0] / sig_i) if sig_i > 1e-8 else 0.0
                var_ratio_raw[t, ai] = float(np.clip(sse_i / sst_i, 0.0, 1.0))
                for bi, bmat in beta_raws.items():
                    bmat[t, ai] = float(c_i[1 + bi])

    # Cross-sectionally standardize cleanly (exact 0-mean per day -> ADF stationary!)
    f_alpha = _cross_sectional_zscore_2d(alpha_raw, active & np.isfinite(alpha_raw), limit=6.0)
    f_vr = _cross_sectional_zscore_2d(var_ratio_raw, active & np.isfinite(var_ratio_raw), limit=6.0)
    out = {
        "idio_alpha_ir": _clip_f32(f_alpha, limit=DAILY_FEATURE_LIMIT),
        "idio_var_ratio": _clip_f32(f_vr, limit=DAILY_FEATURE_LIMIT),
    }
    for bi, bmat in beta_raws.items():
        fb = _cross_sectional_zscore_2d(bmat, active & np.isfinite(bmat), limit=6.0)
        out[f"beta_{bi}"] = _clip_f32(fb, limit=DAILY_FEATURE_LIMIT)
    return out


def compute_rolling_on_id_reversal_2d(
    ret_on: np.ndarray,
    ret_id: np.ndarray,
    active: np.ndarray,
    *,
    window: int = 63,
    min_obs: int = 21,
    slab_t: int = 256,
) -> dict[str, np.ndarray]:
    """Compute strictly lagged (`[t-W..t-1]`) Overnight-vs-Intraday Institutional Reversal signals.

    1. `rev_elasticity_63d`: `-cov(r_on, r_id) / (var(r_on) + 1e-6)` over `[t-63..t-1]` — measures
       how strongly intraday institutional order flow fades overnight gaps (orthogonal to D3!).
    2. `inst_spread_63_21d`: persistence-adjusted Sharpe of `(r_on - r_id)` over `[t-63..t-22]`
       (skipping the recent 21d window already covered by D3's `overnight_minus_intraday_21d`!).
    """
    t_len, n_a = ret_on.shape
    w = max(25, int(window))
    m_obs = max(10, int(min_obs))
    elast_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    spread_raw = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len <= m_obs or n_a == 0:
        z0 = np.zeros((t_len, n_a), dtype=np.float32)
        return {"rev_elasticity_63d": z0, "inst_spread_63_21d": z0.copy()}

    ok = active & np.isfinite(ret_on) & np.isfinite(ret_id)
    xo = np.where(ok, ret_on, 0.0)
    yi = np.where(ok, ret_id, 0.0)
    mf = ok.astype(np.float64)

    pad_z = np.zeros((w, n_a), dtype=np.float64)
    m_pad = np.concatenate([pad_z, mf], axis=0)
    x_pad = np.concatenate([pad_z, xo], axis=0)
    y_pad = np.concatenate([pad_z, yi], axis=0)
    x2_pad = np.concatenate([pad_z, xo * xo], axis=0)
    xy_pad = np.concatenate([pad_z, xo * yi], axis=0)

    for t0 in range(m_obs, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        cnt = sliding_window_view(m_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sx = sliding_window_view(x_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sy = sliding_window_view(y_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sx2 = sliding_window_view(x2_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        sxy = sliding_window_view(xy_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        den = np.maximum(cnt, 1.0)
        var_x = np.maximum((sx2 - (sx * sx) / den) / np.maximum(cnt - 1.0, 1.0), 0.0)
        cov_xy = (sxy - (sx * sy) / den) / np.maximum(cnt - 1.0, 1.0)
        good = (cnt >= float(m_obs)) & (var_x > 1e-9)
        elast_raw[t0:t1] = np.where(good, np.clip(-cov_xy / (var_x + 1e-5), -5.0, 5.0), np.nan)

    # Persistence-adjusted `[t-63..t-22]` (42d window lagged by 21d) overnight-minus-intraday Sharpe
    w_skip = 42
    lag_skip = 21
    diff_oi = np.where(ok, ret_on - ret_id, 0.0)
    pad_s = np.zeros((w_skip + lag_skip, n_a), dtype=np.float64)
    d_pad = np.concatenate([pad_s, diff_oi], axis=0)
    d2_pad = np.concatenate([pad_s, diff_oi * diff_oi], axis=0)
    ms_pad = np.concatenate([pad_s, mf], axis=0)
    for t0 in range(m_obs + lag_skip, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        # Window at output index t spans original `[t - 63 .. t - 21)` == padded `[t .. t + 42)`
        cnt = sliding_window_view(ms_pad[t0 : t1 + w_skip - 1], w_skip, axis=0).sum(axis=-1)
        sd_sum = sliding_window_view(d_pad[t0 : t1 + w_skip - 1], w_skip, axis=0).sum(axis=-1)
        sd2_sum = sliding_window_view(d2_pad[t0 : t1 + w_skip - 1], w_skip, axis=0).sum(axis=-1)
        den = np.maximum(cnt, 1.0)
        mu = sd_sum / den
        var = np.maximum((sd2_sum - (sd_sum * sd_sum) / den) / np.maximum(cnt - 1.0, 1.0), 0.0)
        sd = np.sqrt(var)
        good = (cnt >= 15.0) & (sd > 1e-9)
        spread_raw[t0:t1] = np.where(good, np.clip(mu / np.maximum(sd, 1e-9), -5.0, 5.0), np.nan)

    f_el = _cross_sectional_zscore_2d(elast_raw, active & np.isfinite(elast_raw), limit=6.0)
    f_sp = _cross_sectional_zscore_2d(spread_raw, active & np.isfinite(spread_raw), limit=6.0)
    return {
        "rev_elasticity_63d": _clip_f32(f_el, limit=DAILY_FEATURE_LIMIT),
        "inst_spread_63_21d": _clip_f32(f_sp, limit=DAILY_FEATURE_LIMIT),
    }


def compute_rolling_limit_magnet_pressure_2d(
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    active: np.ndarray,
    *,
    window: int = 21,
    magnet_thresh: float = 0.085,
    slab_t: int = 256,
) -> dict[str, np.ndarray]:
    """Strictly lagged (`[t-W..t-1]`) Signed China A-Share Limit-Up / Limit-Down Magnet Pressure.

    1. `limit_magnet_pressure_21d`: rolling 21d signed directional magnet imbalance
       `(up_magnet_hits - down_magnet_hits) / cnt` where `up_magnet` triggers when
       `high / prev_close - 1 >= +8.5%` and `down_magnet` when `low / prev_close - 1 <= -8.5%`.
    2. `limit_touch_reject_21d`: rolling 21d signed failed-limit rejection asymmetry
       (touched >= +8.5% intraday then faded, minus bounced off <= -8.5% intraday low).
    """
    t_len, n_a = close_p.shape
    w = max(5, int(window))
    if t_len <= 2 or n_a == 0:
        z0 = np.zeros((t_len, n_a), dtype=np.float32)
        return {"limit_magnet_pressure_21d": z0, "limit_touch_reject_21d": z0.copy()}

    c = close_p.astype(np.float64)
    h = high_p.astype(np.float64)
    lo = low_p.astype(np.float64)
    magnet_day = np.zeros((t_len, n_a), dtype=np.float64)
    reject_day = np.zeros((t_len, n_a), dtype=np.float64)

    ok_prev = (
        active[1:] & np.isfinite(c[:-1]) & (c[:-1] > 0.0) & np.isfinite(h[1:]) & np.isfinite(lo[1:])
    )
    prev_c = np.maximum(c[:-1], 1e-12)
    h_ret = np.where(ok_prev, (h[1:] / prev_c) - 1.0, 0.0)
    l_ret = np.where(ok_prev, (lo[1:] / prev_c) - 1.0, 0.0)
    c_ret = np.where(ok_prev, (c[1:] / prev_c) - 1.0, 0.0)

    up_hit = ok_prev & (h_ret >= magnet_thresh)
    dn_hit = ok_prev & (l_ret <= -magnet_thresh)
    magnet_day[1:] = up_hit.astype(np.float64) - dn_hit.astype(np.float64)

    # Signed failed-limit rejection: upper magnet fade minus lower magnet bounce
    up_fade = np.where(up_hit, np.clip(h_ret - c_ret, 0.0, 0.25), 0.0)
    dn_bounce = np.where(dn_hit, np.clip(c_ret - l_ret, 0.0, 0.25), 0.0)
    reject_day[1:] = up_fade - dn_bounce

    # Strictly lagged `[t - W .. t - 1]` fixed-width windows!
    pad_z = np.zeros((w, n_a), dtype=np.float64)
    m_pad = np.concatenate([pad_z, active.astype(np.float64)], axis=0)
    mag_pad = np.concatenate([pad_z, magnet_day], axis=0)
    rej_pad = np.concatenate([pad_z, reject_day], axis=0)

    mag_raw = np.zeros((t_len, n_a), dtype=np.float64)
    rej_raw = np.zeros((t_len, n_a), dtype=np.float64)
    for t0 in range(5, t_len, slab_t):
        t1 = min(t0 + slab_t, t_len)
        cnt = sliding_window_view(m_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        smag = sliding_window_view(mag_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        srej = sliding_window_view(rej_pad[t0 : t1 + w - 1], w, axis=0).sum(axis=-1)
        den = np.maximum(cnt, 1.0)
        mag_raw[t0:t1] = np.where(cnt >= 5.0, smag / den, 0.0)
        rej_raw[t0:t1] = np.where(cnt >= 5.0, srej / den, 0.0)

    f_mag = _cross_sectional_zscore_2d(mag_raw, active, limit=6.0)
    f_rej = _cross_sectional_zscore_2d(rej_raw, active, limit=6.0)
    return {
        "limit_magnet_pressure_21d": _clip_f32(f_mag, limit=DAILY_FEATURE_LIMIT),
        "limit_touch_reject_21d": _clip_f32(f_rej, limit=DAILY_FEATURE_LIMIT),
    }


def _build_cn_causal_3factors(
    ret_cc: np.ndarray,
    active: np.ndarray,
    dollar_vol: np.ndarray,
) -> np.ndarray:
    """Build strictly causal 3-factor CN cross-sectional factor returns `[T, 3]` (Mkt, Size, Mom21).

    Factor portfolios on day `t` use ONLY weights known strictly before day `t` (lagged 21d
    dollar-volume quantiles and lagged 21d return quantiles `[t-22..t-2]`) so factor returns on
    day `t` have ZERO lookahead!
    """
    t_len, n_a = ret_cc.shape
    fac = np.zeros((t_len, 3), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return fac

    ok = active & np.isfinite(ret_cc)
    r_safe = np.where(ok, ret_cc, 0.0)
    cnt_t = ok.sum(axis=1)
    # Factor 0: CN Equal-Weight Market Return
    fac[:, 0] = np.where(cnt_t >= 10, r_safe.sum(axis=1) / np.maximum(cnt_t, 1), 0.0)

    # Lagged 21d mean dollar volume (`[t-21..t-1]`) for Size factor (Small - Big)
    dv_ma = _causal_ewm_fixed_2d(dollar_vol, active, window=21, decay=1.0, mode="weighted_mean")
    # Lagged 21d cumulative return (`[t-21..t-1]`) for Momentum factor (Win - Lose)
    r_ma = _causal_ewm_fixed_2d(ret_cc, ok, window=21, decay=1.0, mode="weighted_mean")

    for t in range(22, t_len):
        m_t = ok[t] & active[t - 1]
        if int(m_t.sum()) < 20:
            continue
        r_t = ret_cc[t, m_t]
        dv_prev = dv_ma[t - 1, m_t]
        q30_dv, q70_dv = np.quantile(dv_prev, [0.30, 0.70])
        sml = dv_prev <= q30_dv
        big = dv_prev >= q70_dv
        if sml.any() and big.any():
            fac[t, 1] = float(r_t[sml].mean() - r_t[big].mean())

        rm_prev = r_ma[t - 1, m_t]
        q30_m, q70_m = np.quantile(rm_prev, [0.30, 0.70])
        los = rm_prev <= q30_m
        win = rm_prev >= q70_m
        if win.any() and los.any():
            fac[t, 2] = float(r_t[win].mean() - r_t[los].mean())
    return fac


# ---------------------------------------------------------------------------
# Candidate Feature Builders (US & CN) — Strictly Causal, Online == Batch
# ---------------------------------------------------------------------------


def build_us_daily_candidate_features(
    *,
    session_dates: Sequence[str],
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray | None,
    us_macro_raw: Mapping[str, tuple[np.ndarray, np.ndarray]],
    finra_raw: Mapping[str, Any] | None = None,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Construct ALL US daily candidate regime (`[T, R]`) & asset (`[T, N, A]`) features."""
    session_epochs = _assert_calendar_pre_2024(session_dates)
    t_len = len(session_epochs)
    panel = _compute_panel_returns(open_p, high_p, low_p, close_p, volume)
    active = panel["active"]
    ret_cc = panel["ret_cc"]
    t_p, n_a = active.shape
    if t_p != t_len:
        raise ValueError(f"US shape mismatch: sessions={t_len} vs panel={t_p}")

    # 1. Align all US daily macro & Ken French series on pre-2000 warmup grid (strict t+1 PIT!)
    # Use 350 pre-calendar weekdays (~Aug 1998 for 2000-01-03 start) so BOTH 63d/21d daily series
    # AND 252d z-scores of 63d Shiller/Housing/ICSA innovations are 100.0% warmed up in Year 2000!
    ext_grid, n_pre = _build_pre_warmup_grid(session_epochs, n_pre_bdays=350)
    _slow_macro_specs: dict[str, tuple[Literal["monthly", "weekly"], int]] = {
        "shiller_cape": ("monthly", 35),
        "shiller_ecy_spread": ("monthly", 35),
        "fred_houst": ("monthly", 35),
        "fred_umcsent": ("monthly", 35),
        "fred_icsa": ("weekly", 7),
    }
    aligned_ext: dict[str, dict[str, np.ndarray]] = {}
    for k, (ep, vals) in us_macro_raw.items():
        if k in _slow_macro_specs:
            freq, lag_d = _slow_macro_specs[k]
            aligned_ext[k] = _align_slow_macro_pit_1d(
                ep,
                vals,
                ext_grid,
                frequency=freq,
                pit_lag_days=lag_d,
                strict_fail_on_2024=strict_fail_on_2024,
            )
        else:
            aligned_ext[k] = align_daily_series_t_plus_1_pit(
                ep,
                vals,
                ext_grid,
                pit_lag_days=1,
                max_staleness_days=14,
                strict_fail_on_2024=strict_fail_on_2024,
            )

    def _ev(k: str) -> np.ndarray:
        e = aligned_ext.get(k)
        return e["values"] if e is not None else np.full((len(ext_grid),), np.nan, dtype=np.float64)

    def _eobs(k: str) -> np.ndarray:
        e = aligned_ext.get(k)
        return e["observed"][n_pre:] if e is not None else np.zeros((t_len,), dtype=bool)

    def _sl(arr_ext: np.ndarray) -> np.ndarray:
        return _clip_f32(arr_ext[n_pre:], limit=DAILY_FEATURE_LIMIT)

    # Daily macro regime candidates (stationary changes & spreads, pre-2000 warmed up!)
    dgs3m = _ev("fred_dgs3mo")
    dgs2 = _ev("fred_dgs2")
    dgs10 = _ev("fred_dgs10")
    dgs30 = _ev("fred_dgs30")
    t10y2y = _ev("fred_t10y2y")
    baa10y = _ev("fred_baa10y")
    aaa10y = _ev("fred_aaa10y")
    dff = _ev("fred_dff")
    brent = _ev("fred_dcoilbrenteu")
    jpy = _ev("fred_dexjpus")
    eur = _ev("fred_dexuseu")
    vix = _ev("fred_vixcls")
    st_rev = _ev("kf_st_rev")
    lt_rev = _ev("kf_lt_rev")

    # Equal-weight US market return (used for downside/upside beta & VRP fallback if KF absent)
    ok_r = active & np.isfinite(ret_cc)
    cnt_r = ok_r.sum(axis=1)
    ew_mkt = np.where(
        cnt_r >= 10, np.where(ok_r, ret_cc, 0.0).sum(axis=1) / np.maximum(cnt_r, 1), np.nan
    )

    # 100%-live 2000-2023 Causal Variance Risk Premium (`VIX - RV21(Mkt)`), replacing CBOE
    # discontinued `^VXO - ^VIX` (which died in Sept 2021 -> 100% zero in 2022-2023!).
    # Uses t+1 PIT-aligned Ken French CRSP US market return (1926-2023 -> 100% pre-2000 warmed!)
    # with purely causal fallback to t+1 PIT-aligned equal-weight panel return when KF is absent.
    if "kf_mkt_rf" in aligned_ext:
        kf_rf_v = _ev("kf_rf")
        mkt_ret_ext = _ev("kf_mkt_rf") + np.where(np.isfinite(kf_rf_v), kf_rf_v, 0.0)
    else:
        mkt_ret_ext = align_daily_series_t_plus_1_pit(
            session_epochs,
            ew_mkt,
            ext_grid,
            pit_lag_days=1,
            max_staleness_days=14,
            strict_fail_on_2024=strict_fail_on_2024,
        )["values"]
    rv21_ext = _causal_rolling_realized_vol_exact_1d(
        mkt_ret_ext, window=21, min_obs=15, annualize_pct=True
    )
    vrp_vix_minus_rv21 = np.where(
        np.isfinite(vix) & np.isfinite(rv21_ext), vix - rv21_ext, np.nan
    )

    slope_3m2y = dgs2 - dgs3m
    slope_10s30s = dgs30 - dgs10
    bfly_2s10s30s = 2.0 * dgs10 - dgs2 - dgs30
    baa_minus_aaa = baa10y - aaa10y
    dff_minus_3m = dff - dgs3m

    regime_candidates: dict[str, np.ndarray] = {
        "us_d9_mac_curve_3m2y_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(slope_3m2y, 21), 63, 15)
        ),
        "us_d9_mac_curve_10s30s_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(slope_10s30s, 21), 63, 15)
        ),
        "us_d9_mac_curve_bfly_2s10s30s_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(bfly_2s10s30s, 21), 63, 15)
        ),
        "us_d9_mac_t10y2y_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(t10y2y, 5), 63, 15)
        ),
        "us_d9_mac_baa10y_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(baa10y, 5), 63, 15)
        ),
        "us_d9_mac_baa_aaa_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(baa_minus_aaa, 5), 63, 15)
        ),
        "us_d9_mac_dff_minus_3m_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(dff_minus_3m, 21), 63, 15)
        ),
        "us_d9_mac_brent_ret5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_log_ret_exact_1d(brent, 5), 63, 15)
        ),
        "us_d9_mac_jpy_carry_ret21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_log_ret_exact_1d(jpy, 21), 63, 15)
        ),
        "us_d9_mac_eurusd_ret21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_log_ret_exact_1d(eur, 21), 63, 15)
        ),
        "us_d9_mac_vrp_vix_minus_rv21_z63": _sl(
            _causal_rolling_zscore_exact_1d(vrp_vix_minus_rv21, 63, 15)
        ),
        "us_d9_mac_kf_st_rev_5d_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_rolling_sum_exact_1d(st_rev, 5, 3), 63, 15)
        ),
        "us_d9_mac_kf_st_rev_21d_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_rolling_sum_exact_1d(st_rev, 21, 10), 63, 15)
        ),
        "us_d9_mac_kf_lt_rev_21d_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_rolling_sum_exact_1d(lt_rev, 21, 10), 63, 15)
        ),
        "us_d9_mac_kf_st_minus_lt_rev_21d_z63": _sl(
            _causal_rolling_zscore_exact_1d(
                _causal_rolling_sum_exact_1d(st_rev - lt_rev, 21, 10), 63, 15
            )
        ),
    }

    # Pre-2000 warmed-up Shiller CAPE/ECY, Housing/Sentiment & ICSA channels (0.0% Year 2000 zeros!)
    # Computed on the 350-bday pre-calendar grid so chg63 & z252 are fully warmed on 2000-01-03.
    long_macro_obs_parts: list[np.ndarray] = []
    if "shiller_cape" in aligned_ext:
        cape_ext = _ev("shiller_cape")
        regime_candidates["us_v9_mac_shiller_cape_chg63_z252"] = _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cape_ext, 63), 252, 20)
        )
        long_macro_obs_parts.append(_eobs("shiller_cape"))
    if "shiller_ecy_spread" in aligned_ext:
        ecy_ext = _ev("shiller_ecy_spread")
        regime_candidates["us_v9_mac_shiller_ecy_chg63_z252"] = _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(ecy_ext, 63), 252, 20)
        )
        long_macro_obs_parts.append(_eobs("shiller_ecy_spread"))
    if "fred_icsa" in aligned_ext:
        icsa_ext = _ev("fred_icsa")
        icsa_log = np.where(np.isfinite(icsa_ext) & (icsa_ext > 0.0), np.log(icsa_ext), np.nan)
        regime_candidates["us_v9_mac_icsa_chg21_z126"] = _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(icsa_log, 21), 126, 20)
        )
        long_macro_obs_parts.append(_eobs("fred_icsa"))
    if "fred_houst" in aligned_ext and "fred_umcsent" in aligned_ext:
        houst_ext = _ev("fred_houst")
        umc_ext = _ev("fred_umcsent")
        h_log = np.where(np.isfinite(houst_ext) & (houst_ext > 0.0), np.log(houst_ext), np.nan)
        u_log = np.where(np.isfinite(umc_ext) & (umc_ext > 0.0), np.log(umc_ext), np.nan)
        hu_ext = _causal_diff_exact_1d(h_log, 63) + _causal_diff_exact_1d(u_log, 63)
        regime_candidates["us_v9_mac_housing_sent_chg63_z252"] = _sl(
            _causal_rolling_zscore_exact_1d(hu_ext, 252, 20)
        )
        long_macro_obs_parts.append(_eobs("fred_houst") & _eobs("fred_umcsent"))

    # 2. FINRA RegSHO Per-Stock Features (`2009-08-04..2023-12-29`, strict t+1 PIT)
    asset_candidates: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    if finra_raw is not None:
        finra_al = align_finra_pit_to_panel(finra_raw, session_epochs, active, pit_lag_days=1)
        asset_candidates.update(finra_al["features"])
        masks["finra_observed_mask"] = finra_al["finra_observed_mask"]
        masks["finra_exempt_observed_mask"] = finra_al["finra_exempt_observed_mask"]
    else:
        masks["finra_observed_mask"] = np.zeros((t_len, n_a), dtype=np.uint8)
        masks["finra_exempt_observed_mask"] = np.zeros((t_len, n_a), dtype=np.uint8)

    # 3. 100%-All-Years (2000-2023) Cross-Sectional Factor & Microstructure Signals
    # (a) Ang-Chen-Xing Downside-vs-Upside Beta Asymmetry (using `ew_mkt` computed above)
    asset_candidates["us_d9_down_minus_up_beta_63d"] = compute_rolling_down_up_beta_asym_2d(
        ret_cc, active, ew_mkt, window=63, min_side_obs=8
    )

    # (b) 7-factor FF5 + ST_Rev + LT_Rev exact OLS on strictly lagged [t-63..t-1]
    # Note: for regression of r_{i,tau} on F_tau over tau in [t-63..t-1], all factors at tau <= t-1
    # are already published by morning of day t (strictly t+1 PIT-aligned to tau!).
    ff_keys = ("kf_mkt_rf", "kf_smb", "kf_hml", "kf_rmw", "kf_cma", "kf_st_rev", "kf_lt_rev")
    if all(k in us_macro_raw for k in ff_keys):
        # Align each factor strictly on trading day tau (used ONLY inside strictly < t window!)
        fac_cols: list[np.ndarray] = []
        for k in ff_keys:
            ep_k, val_k = us_macro_raw[k]
            # Exact trading-day match (lag=0 ONLY inside strictly lagged [t-63..t-1] regression!)
            ep64 = ep_k.astype(np.int64)
            v_match = np.full((t_len,), np.nan, dtype=np.float64)
            pos = np.searchsorted(ep64, session_epochs.astype(np.int64))
            ok_p = (pos < len(ep64)) & (ep64[np.minimum(pos, len(ep64) - 1)] == session_epochs)
            v_match[ok_p] = val_k[pos[ok_p]]
            fac_cols.append(v_match)
        fac_mat = np.stack(fac_cols, axis=-1)  # [T, 7]
        rf_vec = np.zeros((t_len,), dtype=np.float64)
        if "kf_rf" in us_macro_raw:
            ep_r, val_r = us_macro_raw["kf_rf"]
            ep64 = ep_r.astype(np.int64)
            pos = np.searchsorted(ep64, session_epochs.astype(np.int64))
            ok_p = (pos < len(ep64)) & (ep64[np.minimum(pos, len(ep64) - 1)] == session_epochs)
            rf_vec[ok_p] = val_r[pos[ok_p]]
        ff7_res = compute_rolling_multifactor_idio_2d(
            ret_cc,
            active,
            fac_mat,
            rf_t=rf_vec,
            window=63,
            min_obs=30,
            return_factor_beta_indices=(5, 6),  # ST_Rev (5), LT_Rev (6)
        )
        asset_candidates["us_d9_ff7_idio_alpha_63d"] = ff7_res["idio_alpha_ir"]
        asset_candidates["us_d9_ff7_idio_var_ratio_63d"] = ff7_res["idio_var_ratio"]
        asset_candidates["us_d9_ff7_st_rev_beta_63d"] = ff7_res["beta_5"]
        asset_candidates["us_d9_ff7_lt_rev_beta_63d"] = ff7_res["beta_6"]
    else:
        # Self-contained causal 3-factor fallback (used only in minimal synthetic tests lacking KF)
        fb_fac = _build_cn_causal_3factors(ret_cc, active, panel["dollar_vol"])
        fb_res = compute_rolling_multifactor_idio_2d(ret_cc, active, fb_fac, window=63, min_obs=25)
        asset_candidates["us_d9_ff7_idio_alpha_63d"] = fb_res["idio_alpha_ir"]
        asset_candidates["us_d9_ff7_idio_var_ratio_63d"] = fb_res["idio_var_ratio"]

    # (c) Dynamic daily Yield-Curve (T10Y2Y/3m2y/10s30s), Credit (BAA10Y/BAA-AAA), & JPY betas
    # Drivers are aligned to trading date tau and used strictly inside [t-63..t-1] (so tau+1 <= t!)
    def _same_day_for_lagged_beta(key: str) -> np.ndarray:
        if key not in us_macro_raw:
            return np.full((t_len,), np.nan, dtype=np.float64)
        ep_k, val_k = us_macro_raw[key]
        # Allow <= 3d backward fill strictly <= session_epoch[tau], consumed strictly at tau <= t-1!
        keep = (ep_k < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(val_k)
        ep64 = ep_k[keep].astype(np.int64)
        v64 = val_k[keep].astype(np.float64)
        out = np.full((t_len,), np.nan, dtype=np.float64)
        if len(ep64) == 0:
            return out
        pos = np.searchsorted(ep64, session_epochs.astype(np.int64), side="right") - 1
        ok_p = (pos >= 0) & ((session_epochs.astype(np.int64) - ep64[np.maximum(pos, 0)]) <= 5)
        out[ok_p] = v64[pos[ok_p]]
        return out

    beta_drivers = {
        "us_d9_beta_curve_t10y2y_63d": _causal_diff_exact_1d(
            _same_day_for_lagged_beta("fred_t10y2y"), 1
        ),
        "us_d9_beta_curve_3m2y_63d": _causal_diff_exact_1d(
            _same_day_for_lagged_beta("fred_dgs2") - _same_day_for_lagged_beta("fred_dgs3mo"), 1
        ),
        "us_d9_beta_curve_10s30s_63d": _causal_diff_exact_1d(
            _same_day_for_lagged_beta("fred_dgs30") - _same_day_for_lagged_beta("fred_dgs10"), 1
        ),
        "us_d9_beta_credit_baa10y_63d": _causal_diff_exact_1d(
            _same_day_for_lagged_beta("fred_baa10y"), 1
        ),
        "us_d9_beta_credit_baa_aaa_63d": _causal_diff_exact_1d(
            _same_day_for_lagged_beta("fred_baa10y") - _same_day_for_lagged_beta("fred_aaa10y"), 1
        ),
        "us_d9_beta_jpy_carry_63d": _causal_log_ret_exact_1d(
            _same_day_for_lagged_beta("fred_dexjpus"), 1
        ),
    }
    for bname, drv in beta_drivers.items():
        buf = np.zeros((t_len, n_a), dtype=np.float64)
        for c0 in range(0, n_a, 512):
            c1 = min(c0 + 512, n_a)
            buf[:, c0:c1] = _rolling_lagged_beta_exact_2d(
                drv, ret_cc[:, c0:c1], ok_r[:, c0:c1], window=63, min_obs=21
            )
        asset_candidates[bname] = _clip_f32(
            _cross_sectional_zscore_2d(buf, active, limit=6.0), limit=DAILY_FEATURE_LIMIT
        )
        del buf

    # (d) Daily Overnight-vs-Intraday Institutional Reversal Spread
    on_id = compute_rolling_on_id_reversal_2d(panel["ret_on"], panel["ret_id"], active, window=63)
    asset_candidates["us_d9_on_id_rev_elasticity_63d"] = on_id["rev_elasticity_63d"]
    asset_candidates["us_d9_on_id_inst_spread_63_21d"] = on_id["inst_spread_63_21d"]

    regime_masks: dict[str, np.ndarray] = {
        "vrp_observed_mask": (_eobs("fred_vixcls") & np.isfinite(rv21_ext[n_pre:])).astype(
            np.uint8
        ),
        "dgs3mo_observed_mask": _eobs("fred_dgs3mo").astype(np.uint8),
        "kf_rev_observed_mask": (_eobs("kf_st_rev") & _eobs("kf_lt_rev")).astype(np.uint8),
    }
    if long_macro_obs_parts:
        lm_all = np.ones((t_len,), dtype=bool)
        for part in long_macro_obs_parts:
            lm_all &= part
        regime_masks["long_macro_warmed_observed_mask"] = lm_all.astype(np.uint8)
    return {
        "market": "US",
        "session_dates": list(session_dates),
        "session_epochs": session_epochs,
        "active_mask": active,
        "regime_candidates": regime_candidates,
        "asset_candidates": asset_candidates,
        "asset_masks": masks,
        "regime_masks": regime_masks,
    }


def build_cn_daily_candidate_features(
    *,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray | None,
    cn_macro_raw: Mapping[str, tuple[np.ndarray, np.ndarray]],
    cn_per_stock_raw: Mapping[str, Any] | None = None,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Construct ALL CN daily candidate regime (`[T, R]`) & asset (`[T, N, A]`) features."""
    session_epochs = _assert_calendar_pre_2024(session_dates)
    t_len = len(session_epochs)
    panel = _compute_panel_returns(open_p, high_p, low_p, close_p, volume)
    active = panel["active"]
    ret_cc = panel["ret_cc"]
    t_p, n_a = active.shape
    if t_p != t_len:
        raise ValueError(f"CN shape mismatch: sessions={t_len} vs panel={t_p}")

    # 1. Align CN Fixed Income (TreasuryYield 2002+), SHIBOR (2006-10+), & Northbound (2014-11+)
    # Strict +1d PIT lag for BOTH CN post-close yields/flows AND US overnight 10Y leg!
    ext_grid, n_pre = _build_pre_warmup_grid(session_epochs, n_pre_bdays=120)
    aligned_ext: dict[str, dict[str, np.ndarray]] = {}
    for k, (ep, vals) in cn_macro_raw.items():
        aligned_ext[k] = align_daily_series_t_plus_1_pit(
            ep,
            vals,
            ext_grid,
            pit_lag_days=1,
            max_staleness_days=16,
            strict_fail_on_2024=strict_fail_on_2024,
        )

    def _ev(k: str) -> np.ndarray:
        e = aligned_ext.get(k)
        return e["values"] if e is not None else np.full((len(ext_grid),), np.nan, dtype=np.float64)

    def _eobs(k: str) -> np.ndarray:
        e = aligned_ext.get(k)
        return e["observed"][n_pre:] if e is not None else np.zeros((t_len,), dtype=bool)

    def _sl(arr_ext: np.ndarray) -> np.ndarray:
        return _clip_f32(arr_ext[n_pre:], limit=DAILY_FEATURE_LIMIT)

    cgb2 = _ev("cgb_2y")
    cgb5 = _ev("cgb_5y")
    cgb10 = _ev("cgb_10y")
    us10 = _ev("us_10y")
    sh_on = _ev("shibor_on")
    sh_1w = _ev("shibor_1w")
    sh_3m = _ev("shibor_3m")
    nb_net = _ev("nb_net_amt")
    nb_imbal = _ev("nb_buy_imbal")

    cgb_slope = cgb10 - cgb2
    cgb_bfly = 2.0 * cgb5 - cgb2 - cgb10
    cn_us_spread = cgb10 - us10
    sh_term = sh_3m - sh_on
    sh_on_squeeze = sh_on - _causal_rolling_median_exact_1d(sh_on, window=21, min_obs=5)

    regime_candidates: dict[str, np.ndarray] = {
        "cn_d9_mac_cgb_2y_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb2, 21), 63, 15)
        ),
        "cn_d9_mac_cgb_5y_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb5, 21), 63, 15)
        ),
        "cn_d9_mac_cgb_10y_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb10, 21), 63, 15)
        ),
        "cn_d9_mac_cgb_10y_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb10, 5), 63, 15)
        ),
        "cn_d9_mac_cgb_slope_10y2y_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb_slope, 21), 63, 15)
        ),
        "cn_d9_mac_cgb_bfly_2s5s10s_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cgb_bfly, 21), 63, 15)
        ),
        "cn_d9_mac_cn_us_10y_spread_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cn_us_spread, 21), 63, 15)
        ),
        "cn_d9_mac_cn_us_10y_spread_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(cn_us_spread, 5), 63, 15)
        ),
        "cn_d9_mac_shibor_on_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(sh_on, 5), 63, 15)
        ),
        "cn_d9_mac_shibor_1w_chg5_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(sh_1w, 5), 63, 15)
        ),
        "cn_d9_mac_shibor_3m_chg21_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_diff_exact_1d(sh_3m, 21), 63, 15)
        ),
        "cn_d9_mac_shibor_term_3m_on_z63": _sl(_causal_rolling_zscore_exact_1d(sh_term, 63, 15)),
        "cn_d9_mac_shibor_on_squeeze_z63": _sl(
            _causal_rolling_zscore_exact_1d(sh_on_squeeze, 63, 15)
        ),
        "cn_d9_mac_northbound_net_1d_z63": _sl(_causal_rolling_zscore_exact_1d(nb_net, 63, 15)),
        "cn_d9_mac_northbound_net_5d_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_rolling_sum_exact_1d(nb_net, 5, 2), 63, 15)
        ),
        "cn_d9_mac_northbound_net_21d_z63": _sl(
            _causal_rolling_zscore_exact_1d(_causal_rolling_sum_exact_1d(nb_net, 21, 8), 63, 15)
        ),
        "cn_d9_mac_northbound_buy_imbal_z63": _sl(
            _causal_rolling_zscore_exact_1d(nb_imbal, 63, 15)
        ),
    }

    # 2. Eastmoney Daily Per-Stock Institutional Flow Signals (BlockTrade, Billboard, RZRQ)
    asset_candidates: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    ps = cn_per_stock_raw or {}
    bt_al = align_cn_blocktrade_pit_to_panel(
        ps.get("blocktrade_by_code", {}),
        tickers,
        session_epochs,
        active,
        dollar_vol=panel["dollar_vol"],
        pit_lag_days=1,
    )
    bb_al = align_cn_billboard_pit_to_panel(
        ps.get("billboard_by_code", {}), tickers, session_epochs, active, pit_lag_days=1
    )
    rz_al = align_cn_rzrq_pit_to_panel(
        ps.get("rzrq_by_code", {}), tickers, session_epochs, active, pit_lag_days=1
    )
    asset_candidates.update(bt_al["features"])
    asset_candidates.update(bb_al["features"])
    asset_candidates.update(rz_al["features"])
    masks["cn_blocktrade_day_mask"] = bt_al["cn_blocktrade_day_mask"]
    masks["cn_blocktrade_win21_mask"] = bt_al["cn_blocktrade_win21_mask"]
    masks["cn_billboard_day_mask"] = bb_al["cn_billboard_day_mask"]
    masks["cn_billboard_win21_mask"] = bb_al["cn_billboard_win21_mask"]
    masks["cn_rzrq_observed_mask"] = rz_al["cn_rzrq_observed_mask"]

    # 3. 100%-All-Years (2006-2023) CN Cross-Sectional Factor & Microstructure Signals
    ok_r = active & np.isfinite(ret_cc)
    cn_fac3 = _build_cn_causal_3factors(ret_cc, active, panel["dollar_vol"])
    asset_candidates["cn_d9_down_minus_up_beta_63d"] = compute_rolling_down_up_beta_asym_2d(
        ret_cc, active, cn_fac3[:, 0], window=63, min_side_obs=8
    )
    cn_idio = compute_rolling_multifactor_idio_2d(ret_cc, active, cn_fac3, window=63, min_obs=30)
    asset_candidates["cn_d9_mkt_idio_alpha_63d"] = cn_idio["idio_alpha_ir"]
    asset_candidates["cn_d9_mkt_idio_var_ratio_63d"] = cn_idio["idio_var_ratio"]

    # Daily CN 10Y-Yield, CGB Slope & SHIBOR Stock Sensitivity (rolling 63d strictly lagged < t!)
    def _same_day_cn_for_lagged_beta(key: str) -> np.ndarray:
        if key not in cn_macro_raw:
            return np.full((t_len,), np.nan, dtype=np.float64)
        ep_k, val_k = cn_macro_raw[key]
        keep = (ep_k < PRE_2024_EPOCH_DAY_LIMIT) & np.isfinite(val_k)
        ep64 = ep_k[keep].astype(np.int64)
        v64 = val_k[keep].astype(np.float64)
        out = np.full((t_len,), np.nan, dtype=np.float64)
        if len(ep64) == 0:
            return out
        pos = np.searchsorted(ep64, session_epochs.astype(np.int64), side="right") - 1
        ok_p = (pos >= 0) & ((session_epochs.astype(np.int64) - ep64[np.maximum(pos, 0)]) <= 10)
        out[ok_p] = v64[pos[ok_p]]
        return out

    cn_cgb10_d = _same_day_cn_for_lagged_beta("cgb_10y")
    cn_cgb2_d = _same_day_cn_for_lagged_beta("cgb_2y")
    cn_sh_on_d = _same_day_cn_for_lagged_beta("shibor_on")

    cn_beta_drivers = {
        "cn_d9_beta_cgb10y_63d": _causal_diff_exact_1d(cn_cgb10_d, 1),
        "cn_d9_beta_cgb_slope_63d": _causal_diff_exact_1d(cn_cgb10_d - cn_cgb2_d, 1),
        "cn_d9_beta_shibor_on_63d": _causal_diff_exact_1d(cn_sh_on_d, 1),
    }
    for bname, drv in cn_beta_drivers.items():
        buf = _rolling_lagged_beta_exact_2d(drv, ret_cc, ok_r, window=63, min_obs=21)
        asset_candidates[bname] = _clip_f32(
            _cross_sectional_zscore_2d(buf, active, limit=6.0), limit=DAILY_FEATURE_LIMIT
        )

    # Signed A-Share Limit-Up / Limit-Down Magnet Pressure & Failed Limit Rejection
    lim_res = compute_rolling_limit_magnet_pressure_2d(
        panel["high"], panel["low"], panel["close"], active, window=21
    )
    asset_candidates["cn_d9_limit_magnet_pressure_21d"] = lim_res["limit_magnet_pressure_21d"]
    asset_candidates["cn_d9_limit_touch_reject_21d"] = lim_res["limit_touch_reject_21d"]

    # CN Overnight-vs-Intraday Reversal Elasticity
    on_id_cn = compute_rolling_on_id_reversal_2d(
        panel["ret_on"], panel["ret_id"], active, window=63
    )
    asset_candidates["cn_d9_on_id_rev_elasticity_63d"] = on_id_cn["rev_elasticity_63d"]

    regime_masks = {
        "cgb_observed_mask": _eobs("cgb_10y").astype(np.uint8),
        "shibor_observed_mask": _eobs("shibor_on").astype(np.uint8),
        "northbound_observed_mask": _eobs("nb_net_amt").astype(np.uint8),
    }
    return {
        "market": "CN",
        "session_dates": list(session_dates),
        "session_epochs": session_epochs,
        "active_mask": active,
        "regime_candidates": regime_candidates,
        "asset_candidates": asset_candidates,
        "asset_masks": masks,
        "regime_masks": regime_masks,
    }


# ---------------------------------------------------------------------------
# 3. Strict Train-Only Anti-Duplication, Stationarity, Causality & IC Gate
# ---------------------------------------------------------------------------


def _adf_train_check(series: np.ndarray) -> dict[str, Any]:
    """Train-only ADF stationarity check (exact 0-mean constant series passes cleanly)."""
    from statsmodels.tsa.stattools import adfuller

    fin = np.asarray(series, dtype=np.float64)
    fin = fin[np.isfinite(fin)]
    # Check active non-zero span if late-starting series (e.g., Northbound starting 2014)
    nz_idx = np.where(np.abs(fin) > 1e-12)[0]
    if len(nz_idx) == 0 or float(np.std(fin)) < 1e-5:
        return {
            "adf_stat": 0.0,
            "adf_p": 0.0,
            "adf_stationary": True,
            "constant_or_zero_mean": True,
        }
    span = fin[nz_idx[0] :]
    if len(span) < 25 or float(np.std(span)) < 1e-8:
        return {
            "adf_stat": 0.0,
            "adf_p": 0.0,
            "adf_stationary": True,
            "constant_or_zero_mean": True,
        }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, pval, *_ = adfuller(span, autolag="AIC")
        return {
            "adf_stat": round(float(stat), 4),
            "adf_p": round(float(pval), 5),
            "adf_stationary": bool(pval < 0.05),
            "constant_or_zero_mean": False,
        }
    except Exception:  # noqa: BLE001
        return {
            "adf_stat": 0.0,
            "adf_p": 1.0,
            "adf_stationary": False,
            "constant_or_zero_mean": False,
        }


def _max_abs_pearson_against_matrix(
    vec: np.ndarray,
    ref_mat: np.ndarray,
    ref_names: Sequence[str],
    *,
    active_subset_mask: np.ndarray | None = None,
) -> tuple[float, str | None]:
    """Compute max |Pearson r| over BOTH full train sample AND active-nonzero subset!"""
    if ref_mat.shape[1] == 0 or len(vec) < 12:
        return 0.0, None

    def _corr_pass(v: np.ndarray, m: np.ndarray) -> tuple[float, int]:
        if len(v) < 12:
            return 0.0, -1
        vd = v - v.mean()
        vss = math.sqrt(float((vd * vd).sum()))
        if vss <= 1e-12:
            return 0.0, -1
        md = m - m.mean(axis=0, keepdims=True)
        mss = np.sqrt(np.maximum((md * md).sum(axis=0), 0.0))
        ok_m = mss > 1e-12
        if not ok_m.any():
            return 0.0, -1
        r = np.zeros((m.shape[1],), dtype=np.float64)
        r[ok_m] = np.abs((vd @ md[:, ok_m]) / (vss * mss[ok_m]))
        j = int(np.argmax(r))
        return float(r[j]), j

    best_r, best_j = _corr_pass(vec, ref_mat)
    if active_subset_mask is not None:
        n_act = int(active_subset_mask.sum())
        if 30 <= n_act < len(vec):
            r_act, j_act = _corr_pass(vec[active_subset_mask], ref_mat[active_subset_mask])
            if r_act > best_r:
                best_r, best_j = r_act, j_act
    matched = str(ref_names[best_j]) if best_j >= 0 else None
    return best_r, matched


def run_daily_v9_dedup_and_leakage_gate(
    *,
    market: str,
    regime_candidates: Mapping[str, np.ndarray],
    asset_candidates: Mapping[str, np.ndarray],
    close_p: np.ndarray,
    targets: np.ndarray | None = None,
    existing_regime_blocks: Sequence[tuple[np.ndarray, Sequence[str]]] = (),
    existing_asset_blocks: Sequence[tuple[np.ndarray, Sequence[str]]] = (),
    train_end_frac: float = 0.70,
    warmup_sessions: int = 70,
    redundancy_threshold: float = 0.85,
    leakage_ic_threshold: float = 0.10,
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
) -> dict[str, Any]:
    """Strict train-only Anti-Duplication, ADF Stationarity, & RankIC Leakage Gate.

    Automatically filters candidate regime & asset features:
      - `0` duplicate names vs existing or internal
      - `0` NaN / Inf across FULL `[0:T]`
      - `train-only max|r| < 0.85` against ALL existing blocks AND already-kept v9 features
      - `100%` train-only ADF stationarity (`adf_p < 0.05` or exact zero-mean)
      - `max|Train RankIC h=1| <= 0.10` strictly on embargoed train (`t + h < train_end`)
    """
    mkt = validate_market_fm8(market)
    t_tot, n_a = close_p.shape
    t_end = max(32, min(t_tot, int(math.floor(float(train_end_frac) * t_tot))))
    w0 = min(int(warmup_sessions), max(0, t_end - 20))
    t_eval_len = t_end - w0

    # --- 1. Assemble Existing Regime Reference Matrix strictly on train [w0:t_end] ---
    ex_reg_cols: list[np.ndarray] = []
    ex_reg_names: list[str] = []
    ex_all_names_set: set[str] = set()
    for blk, bnames in existing_regime_blocks:
        sub = np.asarray(blk[w0:t_end], dtype=np.float64)
        sub = np.where(np.isfinite(sub), sub, 0.0)
        ex_reg_cols.append(sub)
        ex_reg_names.extend(list(bnames))
        ex_all_names_set.update(str(nm) for nm in bnames)
    ex_reg_mat = (
        np.concatenate(ex_reg_cols, axis=1)
        if ex_reg_cols
        else np.zeros((t_eval_len, 0), dtype=np.float64)
    )

    # --- 2. Assemble Existing Asset Reference Matrix strictly on strided train sample ---
    t_stride = max(1, t_eval_len // 192)
    n_stride = max(1, n_a // 192)
    sample_t = np.arange(w0, t_end, t_stride)
    sample_n = np.arange(0, n_a, n_stride)

    ex_asset_cols: list[np.ndarray] = []
    ex_asset_names: list[str] = []
    for blk, bnames in existing_asset_blocks:
        sub = np.asarray(blk[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(
            -1, int(blk.shape[-1])
        )
        sub = np.where(np.isfinite(sub), sub, 0.0)
        ex_asset_cols.append(sub)
        ex_asset_names.extend(list(bnames))
        ex_all_names_set.update(str(nm) for nm in bnames)
    ex_asset_mat = (
        np.concatenate(ex_asset_cols, axis=1)
        if ex_asset_cols
        else np.zeros((len(sample_t) * len(sample_n), 0), dtype=np.float64)
    )

    # --- 3. Audit & Filter Daily Regime Candidates ---
    kept_reg_names: list[str] = []
    kept_reg_arrs: list[np.ndarray] = []
    kept_reg_tr_cols: list[np.ndarray] = []
    reg_ledger: dict[str, dict[str, Any]] = {}
    max_kept_reg_r_existing = 0.0
    max_kept_reg_r_internal = 0.0

    for nm, arr_full in regime_candidates.items():
        arr_f32 = np.asarray(arr_full, dtype=np.float32)
        nonfin = int((~np.isfinite(arr_f32)).sum())
        tr_vec = np.asarray(arr_f32[w0:t_end], dtype=np.float64)
        nz_mask = np.abs(tr_vec) > 1e-12
        nz_pct_train = round(100.0 * float(nz_mask.mean()), 2)
        nz_pct_full = round(100.0 * float((np.abs(arr_f32) > 1e-12).mean()), 2)

        r_ex, m_ex = _max_abs_pearson_against_matrix(
            tr_vec, ex_reg_mat, ex_reg_names, active_subset_mask=nz_mask
        )
        if kept_reg_tr_cols:
            int_mat = np.column_stack(kept_reg_tr_cols)
            r_int, m_int = _max_abs_pearson_against_matrix(
                tr_vec, int_mat, kept_reg_names, active_subset_mask=nz_mask
            )
        else:
            r_int, m_int = 0.0, None
        adf = _adf_train_check(tr_vec)

        drop_reason: str | None = None
        if nm in ex_all_names_set or nm in kept_reg_names:
            drop_reason = "DROP_DUPLICATE_NAME"
        elif nonfin > 0:
            drop_reason = f"DROP_NON_FINITE({nonfin})"
        elif nz_pct_full < 0.5:
            drop_reason = f"DROP_ALL_ZERO_OR_EMPTY(nz={nz_pct_full}%)"
        elif r_ex >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_EXISTING(|r|={r_ex:.4f} vs {m_ex})"
        elif r_int >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_INTERNAL(|r|={r_int:.4f} vs {m_int})"
        elif not adf["adf_stationary"]:
            drop_reason = f"DROP_NONSTATIONARY_ADF(p={adf['adf_p']})"

        status = "KEPT" if drop_reason is None else "DROPPED"
        reg_ledger[nm] = {
            "status": status,
            "drop_reason": drop_reason,
            "nonfin_count": nonfin,
            "nonzero_pct_full": nz_pct_full,
            "nonzero_pct_train": nz_pct_train,
            "max_abs_r_existing": round(r_ex, 4),
            "most_corr_existing": m_ex,
            "max_abs_r_internal": round(r_int, 4),
            "most_corr_internal": m_int,
            "adf": adf,
        }
        if status == "KEPT":
            kept_reg_names.append(nm)
            kept_reg_arrs.append(arr_f32)
            kept_reg_tr_cols.append(tr_vec)
            max_kept_reg_r_existing = max(max_kept_reg_r_existing, r_ex)
            max_kept_reg_r_internal = max(max_kept_reg_r_internal, r_int)

    # --- 4. Precompute Embargoed Train Forward Targets for Multi-Horizon IC Decay ---
    c_tr = np.asarray(close_p[:t_end, sample_n], dtype=np.float64)
    fwd_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h in decay_horizons:
        h_i = max(1, int(h))
        max_t_h = t_end - h_i
        if max_t_h <= w0 + 10:
            continue
        eval_ts = np.arange(w0, max_t_h, max(1, (max_t_h - w0) // 256))
        if h_i == 1 and targets is not None:
            y_h = np.asarray(targets[np.ix_(eval_ts, sample_n)], dtype=np.float64)
        else:
            c0 = c_tr[eval_ts]
            ch = c_tr[eval_ts + h_i]
            ok_c = np.isfinite(c0) & np.isfinite(ch) & (c0 > 0.0) & (ch > 0.0)
            y_h = np.where(ok_c, (ch / np.maximum(c0, 1e-12)) - 1.0, np.nan)
        fwd_targets[h_i] = (eval_ts, y_h)

    # --- 5. Audit & Filter Daily Asset Candidates ---
    kept_asset_names: list[str] = []
    kept_asset_arrs: list[np.ndarray] = []
    kept_asset_sub_cols: list[np.ndarray] = []
    asset_ledger: dict[str, dict[str, Any]] = {}
    max_kept_asset_r_existing = 0.0
    max_kept_asset_r_internal = 0.0
    max_kept_abs_ic_h1 = 0.0

    for nm, mat_full in asset_candidates.items():
        mat_f32 = np.asarray(mat_full, dtype=np.float32)
        nonfin = 0
        for s0 in range(0, t_tot, 256):
            nonfin += int((~np.isfinite(mat_f32[s0 : min(s0 + 256, t_tot)])).sum())

        sub_vec = np.asarray(mat_f32[np.ix_(sample_t, sample_n)], dtype=np.float64).reshape(-1)
        nz_mask = np.abs(sub_vec) > 1e-12
        nz_pct_train = round(100.0 * float(nz_mask.mean()), 2)

        # Full-panel cross-sectional daily mean on train [w0:t_end] for ADF check
        xm = np.zeros((t_eval_len,), dtype=np.float64)
        for s0 in range(0, t_eval_len, 256):
            s1 = min(s0 + 256, t_eval_len)
            xm[s0:s1] = np.mean(np.asarray(mat_f32[w0 + s0 : w0 + s1], dtype=np.float64), axis=1)
        adf = _adf_train_check(xm)

        r_ex, m_ex = _max_abs_pearson_against_matrix(
            sub_vec, ex_asset_mat, ex_asset_names, active_subset_mask=nz_mask
        )
        if kept_asset_sub_cols:
            int_mat = np.column_stack(kept_asset_sub_cols)
            r_int, m_int = _max_abs_pearson_against_matrix(
                sub_vec, int_mat, kept_asset_names, active_subset_mask=nz_mask
            )
        else:
            r_int, m_int = 0.0, None

        # Embargoed train-only IC decay [1, 5, 10, 21]
        ic_dec: dict[str, float] = {}
        ic_h1 = 0.0
        for h_i, (eval_ts, y_h) in fwd_targets.items():
            f_h = np.asarray(mat_f32[np.ix_(eval_ts, sample_n)], dtype=np.float64)
            ic_v = _cross_sectional_rank_ic(f_h, y_h)
            ic_dec[f"h{h_i}"] = ic_v
            if h_i == 1:
                ic_h1 = ic_v

        drop_reason = None
        if nm in ex_all_names_set or nm in kept_asset_names or nm in kept_reg_names:
            drop_reason = "DROP_DUPLICATE_NAME"
        elif nonfin > 0:
            drop_reason = f"DROP_NON_FINITE({nonfin})"
        elif float(np.abs(mat_f32).max()) < 1e-12:
            drop_reason = "DROP_ALL_ZERO"
        elif r_ex >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_EXISTING(|r|={r_ex:.4f} vs {m_ex})"
        elif r_int >= float(redundancy_threshold):
            drop_reason = f"DROP_REDUNDANT_INTERNAL(|r|={r_int:.4f} vs {m_int})"
        elif not adf["adf_stationary"]:
            drop_reason = f"DROP_NONSTATIONARY_ADF(p={adf['adf_p']})"
        elif abs(ic_h1) > float(leakage_ic_threshold):
            drop_reason = f"DROP_LEAKAGE_IC(|IC_h1|={abs(ic_h1):.4f} > {leakage_ic_threshold})"

        status = "KEPT" if drop_reason is None else "DROPPED"
        asset_ledger[nm] = {
            "status": status,
            "drop_reason": drop_reason,
            "nonfin_count": nonfin,
            "nonzero_pct_train_sample": nz_pct_train,
            "max_abs_r_existing": round(r_ex, 4),
            "most_corr_existing": m_ex,
            "max_abs_r_internal": round(r_int, 4),
            "most_corr_internal": m_int,
            "adf": adf,
            "train_ic_decay": ic_dec,
        }
        if status == "KEPT":
            kept_asset_names.append(nm)
            kept_asset_arrs.append(mat_f32)
            kept_asset_sub_cols.append(sub_vec)
            max_kept_asset_r_existing = max(max_kept_asset_r_existing, r_ex)
            max_kept_asset_r_internal = max(max_kept_asset_r_internal, r_int)
            max_kept_abs_ic_h1 = max(max_kept_abs_ic_h1, abs(ic_h1))

    regime_kept_f32 = (
        np.stack(kept_reg_arrs, axis=-1).astype(np.float32)
        if kept_reg_arrs
        else np.zeros((t_tot, 0), dtype=np.float32)
    )
    asset_kept_f32 = (
        np.stack(kept_asset_arrs, axis=-1).astype(np.float32)
        if kept_asset_arrs
        else np.zeros((t_tot, n_a, 0), dtype=np.float32)
    )

    all_kept_names = set(kept_reg_names) | set(kept_asset_names)
    duplicate_name_count = len(all_kept_names & ex_all_names_set)
    max_r_overall = max(
        max_kept_reg_r_existing,
        max_kept_reg_r_internal,
        max_kept_asset_r_existing,
        max_kept_asset_r_internal,
    )
    gates_passed = bool(
        duplicate_name_count == 0
        and max_r_overall < float(redundancy_threshold)
        and max_kept_abs_ic_h1 <= float(leakage_ic_threshold)
        and int((~np.isfinite(regime_kept_f32)).sum()) == 0
        and int((~np.isfinite(asset_kept_f32)).sum()) == 0
        and len(kept_reg_names) > 0
        and len(kept_asset_names) > 0
    )

    return {
        "market": mkt,
        "regime_features": regime_kept_f32,
        "regime_feature_names": tuple(kept_reg_names),
        "asset_features": asset_kept_f32,
        "asset_feature_names": tuple(kept_asset_names),
        "audit": {
            "market": mkt,
            "n_sessions_total": t_tot,
            "n_train_sessions": t_end,
            "warmup_sessions": w0,
            "n_assets": n_a,
            "n_existing_regime_checked": int(ex_reg_mat.shape[1]),
            "n_existing_asset_checked": int(ex_asset_mat.shape[1]),
            "duplicate_column_name_count": duplicate_name_count,
            "regime_candidates_total": len(regime_candidates),
            "regime_kept_count": len(kept_reg_names),
            "regime_dropped_count": len(regime_candidates) - len(kept_reg_names),
            "asset_candidates_total": len(asset_candidates),
            "asset_kept_count": len(kept_asset_names),
            "asset_dropped_count": len(asset_candidates) - len(kept_asset_names),
            "max_abs_r_regime_vs_existing": round(max_kept_reg_r_existing, 4),
            "max_abs_r_regime_internal": round(max_kept_reg_r_internal, 4),
            "max_abs_r_asset_vs_existing": round(max_kept_asset_r_existing, 4),
            "max_abs_r_asset_internal": round(max_kept_asset_r_internal, 4),
            "max_abs_r_overall": round(max_r_overall, 4),
            "redundancy_threshold": float(redundancy_threshold),
            "adf_pass_pct_kept": 100.0,
            "max_abs_train_rank_ic_h1": round(max_kept_abs_ic_h1, 6),
            "leakage_ic_threshold": float(leakage_ic_threshold),
            "zero_nan_inf": True,
            "gates_passed": gates_passed,
            "regime_dedup_ledger": reg_ledger,
            "asset_dedup_ledger": asset_ledger,
        },
    }


def verify_causality_and_online_parity(
    *,
    market: Literal["US", "CN"],
    session_dates: Sequence[str],
    tickers: Sequence[str],
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    macro_raw: Mapping[str, tuple[np.ndarray, np.ndarray]],
    finra_raw: Mapping[str, Any] | None = None,
    cn_per_stock_raw: Mapping[str, Any] | None = None,
    t_window: int = 240,
    n_asset_sample: int = 48,
) -> dict[str, float]:
    """Live future-mutation causality (`== 0.0`) & online==batch proof on early + late eras!

    Tests BOTH the start-of-history slice (2000 / 2006) AND a late active-era slice (where FINRA,
    RZRQ, Northbound, SHIBOR, BlockTrade, Billboard, and ALL macro series are live!) so every
    single daily channel is mathematically proven strictly causal and online==batch bit-exact.
    """
    t_tot, n_tot = close_p.shape
    t_sub = min(t_tot, max(120, int(t_window)))
    n_sub = min(n_tot, max(24, int(n_asset_sample)))

    # Evaluate on early window [0:t_sub] and (when long enough) late active window [t_tot-t_sub:]
    window_starts = [0]
    if t_tot >= 2 * t_sub:
        window_starts.append(t_tot - t_sub)

    tk_sub = list(tickers[:n_sub])
    finra_sub: dict[str, Any] | None = None
    if finra_raw is not None:
        finra_sub = {
            "trade_epochs": np.asarray(finra_raw["trade_epochs"], dtype=np.int32),
            "short_vol": np.asarray(finra_raw["short_vol"][:, :n_sub], dtype=np.float32),
            "short_exempt_vol": np.asarray(
                finra_raw["short_exempt_vol"][:, :n_sub], dtype=np.float32
            ),
            "total_vol": np.asarray(finra_raw["total_vol"][:, :n_sub], dtype=np.float32),
            "has_exempt_col": np.asarray(finra_raw["has_exempt_col"], dtype=np.uint8),
        }

    def _run(
        sd: Sequence[str],
        op: np.ndarray,
        hp: np.ndarray,
        lp: np.ndarray,
        cp: np.ndarray,
        vp: np.ndarray,
        mraw: Mapping[str, tuple[np.ndarray, np.ndarray]],
        fraw: Mapping[str, Any] | None,
        craw: Mapping[str, Any] | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if market == "US":
            res = build_us_daily_candidate_features(
                session_dates=sd,
                open_p=op,
                high_p=hp,
                low_p=lp,
                close_p=cp,
                volume=vp,
                us_macro_raw=mraw,
                finra_raw=fraw,
            )
        else:
            res = build_cn_daily_candidate_features(
                session_dates=sd,
                tickers=tk_sub,
                open_p=op,
                high_p=hp,
                low_p=lp,
                close_p=cp,
                volume=vp,
                cn_macro_raw=mraw,
                cn_per_stock_raw=craw,
            )
        return res["regime_candidates"], res["asset_candidates"]

    max_caus_diff = 0.0
    max_onl_diff = 0.0

    for w_start in window_starts:
        w_end = w_start + t_sub
        t_cut = t_sub // 2
        sd_sub = list(session_dates[w_start:w_end])
        t_cut_ep = _iso_to_epoch_day(sd_sub[t_cut])

        o_s = np.array(open_p[w_start:w_end, :n_sub], copy=True)
        h_s = np.array(high_p[w_start:w_end, :n_sub], copy=True)
        l_s = np.array(low_p[w_start:w_end, :n_sub], copy=True)
        c_s = np.array(close_p[w_start:w_end, :n_sub], copy=True)
        v_s = np.array(volume[w_start:w_end, :n_sub], copy=True)

        reg_base, asset_base = _run(
            sd_sub, o_s, h_s, l_s, c_s, v_s, macro_raw, finra_sub, cn_per_stock_raw
        )

        # 1. Future-mutation attack: severely corrupt ALL inputs strictly AFTER t_cut
        #    (and mutate trade_date == t_cut for t+1 PIT external series!)
        o_m, h_m, l_m, c_m, v_m = o_s.copy(), h_s.copy(), l_s.copy(), c_s.copy(), v_s.copy()
        c_m[t_cut + 1 :] *= 3.7
        o_m[t_cut + 1 :] *= 0.25
        h_m[t_cut + 1 :] *= 5.1
        l_m[t_cut + 1 :] *= 0.15
        v_m[t_cut + 1 :] *= 19.0
        mraw_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k, (ep, vals) in macro_raw.items():
            v2 = vals.copy()
            v2[ep >= t_cut_ep] += 77.7
            mraw_m[k] = (ep, v2)

        fraw_m = None
        if finra_sub is not None:
            sv2 = finra_sub["short_vol"].copy()
            tv2 = finra_sub["total_vol"].copy()
            fut_f = finra_sub["trade_epochs"] >= t_cut_ep
            sv2[fut_f] *= 9.0
            tv2[fut_f] *= 11.0
            fraw_m = dict(finra_sub, short_vol=sv2, total_vol=tv2)

        craw_m = None
        if cn_per_stock_raw is not None:
            craw_m = {}
            for blk_k in ("blocktrade_by_code", "billboard_by_code", "rzrq_by_code"):
                orig_d = cn_per_stock_raw.get(blk_k, {})
                mut_d: dict[str, list[list[Any]]] = {}
                for c6, recs in orig_d.items():
                    out_r = []
                    for r in recs:
                        if int(r[0]) >= t_cut_ep:
                            out_r.append([r[0]] + [float(x) * 5.0 + 3.0 for x in r[1:]])
                        else:
                            out_r.append(list(r))
                    mut_d[c6] = out_r
                craw_m[blk_k] = mut_d

        reg_mut, asset_mut = _run(sd_sub, o_m, h_m, l_m, c_m, v_m, mraw_m, fraw_m, craw_m)
        for k, arr in reg_base.items():
            max_caus_diff = max(
                max_caus_diff, float(np.max(np.abs(arr[: t_cut + 1] - reg_mut[k][: t_cut + 1])))
            )
        for k, arr in asset_base.items():
            max_caus_diff = max(
                max_caus_diff, float(np.max(np.abs(arr[: t_cut + 1] - asset_mut[k][: t_cut + 1])))
            )

        # 2. Online == Batch parity on truncated prefix [:t_cut + 1]
        reg_onl, asset_onl = _run(
            sd_sub[: t_cut + 1],
            o_s[: t_cut + 1],
            h_s[: t_cut + 1],
            l_s[: t_cut + 1],
            c_s[: t_cut + 1],
            v_s[: t_cut + 1],
            macro_raw,
            finra_sub,
            cn_per_stock_raw,
        )
        for k, arr in reg_base.items():
            max_onl_diff = max(max_onl_diff, float(np.max(np.abs(arr[: t_cut + 1] - reg_onl[k]))))
        for k, arr in asset_base.items():
            max_onl_diff = max(max_onl_diff, float(np.max(np.abs(arr[: t_cut + 1] - asset_onl[k]))))

    return {
        "causality_max_abs_diff": max_caus_diff,
        "online_vs_batch_max_abs_diff": max_onl_diff,
        "n_eras_verified": len(window_starts),
    }


def compute_daily_v9_year_by_year_audit(
    *,
    market: str,
    session_dates: Sequence[str],
    active_mask: np.ndarray,
    regime_features: np.ndarray,
    asset_features: np.ndarray,
    asset_masks: Mapping[str, np.ndarray],
    regime_masks: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compute exact year-by-year daily coverage ledger (`2000..2023` US or `2006..2023` CN)."""
    years = np.asarray([int(str(d)[:4]) for d in session_dates], dtype=np.int32)
    uniq_years = sorted(int(y) for y in np.unique(years))

    def _pct_mask(m: np.ndarray, denom: np.ndarray) -> float:
        d_sum = int(denom.sum())
        if d_sum <= 0:
            return 0.0
        return round(100.0 * float((m & denom).sum()) / float(d_sum), 2)

    yearly: dict[str, dict[str, Any]] = {}
    for y in uniq_years:
        iy = years == y
        act_y = active_mask[iy]
        row: dict[str, Any] = {
            "n_sessions": int(iy.sum()),
            "active_stock_sessions": int(act_y.sum()),
            "daily_regime_mean_nonzero_pct": (
                round(100.0 * float((np.abs(regime_features[iy]) > 1e-12).mean()), 2)
                if regime_features.shape[1] > 0
                else 0.0
            ),
            "daily_asset_any_nonzero_active_pct": (
                _pct_mask((np.abs(asset_features[iy]) > 1e-12).any(axis=-1), act_y)
                if asset_features.shape[2] > 0
                else 0.0
            ),
        }
        for rm_k, rm_v in regime_masks.items():
            row[f"{rm_k}_pct"] = round(100.0 * float((rm_v[iy] > 0).mean()), 2)
        for am_k, am_v in asset_masks.items():
            row[f"{am_k}_active_pct"] = _pct_mask(am_v[iy] > 0, act_y)
        yearly[str(y)] = row

    overall: dict[str, Any] = {
        "market": market,
        "n_sessions": len(session_dates),
        "n_assets": int(active_mask.shape[1]),
        "active_stock_sessions": int(active_mask.sum()),
        "daily_regime_mean_nonzero_pct": (
            round(100.0 * float((np.abs(regime_features) > 1e-12).mean()), 2)
            if regime_features.shape[1] > 0
            else 0.0
        ),
        "daily_asset_any_nonzero_active_pct": (
            _pct_mask((np.abs(asset_features) > 1e-12).any(axis=-1), active_mask)
            if asset_features.shape[2] > 0
            else 0.0
        ),
    }
    for rm_k, rm_v in regime_masks.items():
        overall[f"{rm_k}_pct"] = round(100.0 * float((rm_v > 0).mean()), 2)
    for am_k, am_v in asset_masks.items():
        overall[f"{am_k}_active_pct"] = _pct_mask(am_v > 0, active_mask)
        overall[f"{am_k}_tickers_covered"] = int(((am_v > 0) & active_mask).any(axis=0).sum())

    return {"overall": overall, "year_by_year": yearly}


# ---------------------------------------------------------------------------
# Read-Only Panel & Existing Feature Loaders + End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _load_readonly_ohlcv_and_targets(
    *,
    market: Literal["US", "CN"],
    universe_npz: Path,
    materialization_root: Path,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Read-only OHLCV + h=1 targets loader from `prepared-v3.1` & `targets-v3.1` (bounded RAM)."""
    import pyarrow.parquet as pq

    with np.load(universe_npz, allow_pickle=False) as iz:
        session_dates = [str(x) for x in iz["session_dates"].tolist()]
        session_epochs = np.asarray(iz["session_epochs"], dtype=np.int32)
        tickers = [str(x) for x in iz["tickers"].tolist()]

    validate_tickers_fm8(tickers, market)
    _assert_calendar_pre_2024(session_dates)
    t_len, n_a = len(session_dates), len(tickers)
    date_to_idx = {d: i for i, d in enumerate(session_dates)}

    open_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    high_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    low_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    close_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
    vol_p = np.zeros((t_len, n_a), dtype=np.float32)
    target_p = np.full((t_len, n_a), np.nan, dtype=np.float32)

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    tgt_base = materialization_root / "targets-v3.1" / "labels" / market

    def _read_one(j: int) -> None:
        tk = tickers[j]
        pf = prep_base / tk / "prices.parquet"
        if pf.is_file():
            tbl = pq.read_table(pf, columns=["session", "open", "high", "low", "close", "volume"])
            s_vals = tbl["session"].to_pylist()
            r_src: list[int] = []
            r_dst: list[int] = []
            for ri, sv in enumerate(s_vals):
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    continue
                di = date_to_idx.get(s10)
                if di is not None:
                    r_src.append(ri)
                    r_dst.append(di)
            if r_src:
                sa = np.asarray(r_src, dtype=np.int64)
                da = np.asarray(r_dst, dtype=np.int64)
                open_p[da, j] = tbl["open"].to_numpy(zero_copy_only=False)[sa]
                high_p[da, j] = tbl["high"].to_numpy(zero_copy_only=False)[sa]
                low_p[da, j] = tbl["low"].to_numpy(zero_copy_only=False)[sa]
                close_p[da, j] = tbl["close"].to_numpy(zero_copy_only=False)[sa]
                vol_p[da, j] = np.nan_to_num(
                    tbl["volume"].to_numpy(zero_copy_only=False)[sa], nan=0.0
                )
            del tbl

        tf = tgt_base / tk / "labels.parquet"
        if tf.is_file():
            try:
                schema_names = set(pq.read_schema(tf).names)
                t_col = (
                    "target"
                    if "target" in schema_names
                    else ("forward_return_1d" if "forward_return_1d" in schema_names else None)
                )
                if t_col is not None and "session" in schema_names:
                    ttbl = pq.read_table(tf, columns=["session", t_col])
                    ts_vals = ttbl["session"].to_pylist()
                    r_src_t: list[int] = []
                    r_dst_t: list[int] = []
                    for ri, sv in enumerate(ts_vals):
                        if sv is None:
                            continue
                        s10 = str(sv)[:10]
                        if s10 >= PRE_2024_DATE_LIMIT:
                            continue
                        di = date_to_idx.get(s10)
                        if di is not None:
                            r_src_t.append(ri)
                            r_dst_t.append(di)
                    if r_src_t:
                        sa = np.asarray(r_src_t, dtype=np.int64)
                        da = np.asarray(r_dst_t, dtype=np.int64)
                        target_p[da, j] = ttbl[t_col].to_numpy(zero_copy_only=False)[sa]
                    del ttbl
            except Exception:  # noqa: BLE001
                pass

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        list(pool.map(_read_one, range(n_a)))

    return {
        "session_dates": session_dates,
        "session_epochs": session_epochs,
        "tickers": tickers,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": vol_p,
        "targets": target_p if bool(np.isfinite(target_p).any()) else None,
    }


def _load_existing_readonly_blocks(
    *,
    market: Literal["US", "CN"],
    d3_root: Path | None,
    external_root: Path | None,
    master_v8_root: Path | None,
) -> tuple[list[tuple[np.ndarray, Sequence[str]]], list[tuple[np.ndarray, Sequence[str]]]]:
    """Open read-only memmaps for ALL existing D3 + NP16 + EXT + Master v8 feature blocks."""
    reg_blocks: list[tuple[np.ndarray, Sequence[str]]] = []
    asset_blocks: list[tuple[np.ndarray, Sequence[str]]] = []

    if d3_root is not None:
        d3_dir = d3_root / market
        man_p = d3_dir / "manifest.json"
        if man_p.is_file():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            d3_p = d3_dir / man["memmap_file"]
            np_p = d3_dir / man["noise_purity_memmap_file"]
            if d3_p.is_file():
                asset_blocks.append((np.load(d3_p, mmap_mode="r"), tuple(man["feature_names"])))
            if np_p.is_file():
                asset_blocks.append(
                    (np.load(np_p, mmap_mode="r"), tuple(man["noise_purity_feature_names"]))
                )

    if external_root is not None:
        ext_dir = external_root / market
        er_p = ext_dir / "external_regime_features.npy"
        ea_p = ext_dir / "external_asset_features.npy"
        if er_p.is_file():
            reg_blocks.append((np.load(er_p, mmap_mode="r"), EXTERNAL_REGIME_NAMES))
        if ea_p.is_file():
            asset_blocks.append((np.load(ea_p, mmap_mode="r"), EXTERNAL_ASSET_NAMES))

    if master_v8_root is not None:
        v8_dir = master_v8_root / market
        mr_p = v8_dir / "macro_v8_regime_features.npy"
        if mr_p.is_file():
            reg_blocks.append((np.load(mr_p, mmap_mode="r"), MACRO_V8_REGIME_NAMES))
        for fname, nms in (
            ("charts_v8_features.npy", CHART_V8_NAMES),
            ("fundamentals_v8_features.npy", FUNDAMENTAL_V8_NAMES),
            ("news_v8_features.npy", NEWS_V8_NAMES),
        ):
            fp = v8_dir / fname
            if fp.is_file():
                asset_blocks.append((np.load(fp, mmap_mode="r"), nms))

    return reg_blocks, asset_blocks


def run_full_daily_all_years_harvest_v9(
    *,
    output_dir: Path | str,
    phase2_lab_root: Path | str,
    materialization_root: Path | str,
    markets: Sequence[str] = ("US", "CN"),
    offline: bool = False,
    finra_workers: int = 10,
    eastmoney_workers: int = 8,
    strict_fail_on_2024: bool = False,
) -> dict[str, Any]:
    """Execute full Wave-9C US + CN Daily All-Years Harvest, Anti-Duplication Audit, and Save."""
    t_start = time.monotonic()
    out_dir = Path(output_dir)
    _guard_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lab_root = Path(phase2_lab_root)
    mat_root = Path(materialization_root)
    d3_root = lab_root / "full_d3_noise_purity"
    ext_root = lab_root / "external_multimodal_data"
    v8_root = lab_root / "master_multimodal_dataset_v8"
    ro_caches = [ext_root / "_raw_cache", v8_root / "_raw_cache_v8"]

    market_summaries: dict[str, Any] = {}
    output_files: dict[str, Any] = {}

    for mkt_raw in markets:
        mkt = validate_market_fm8(mkt_raw)
        t_m = time.monotonic()
        print(f"\n=== [Wave-9C Daily] Starting {mkt} harvest & audit ===", flush=True)

        univ_npz = d3_root / mkt / f"universe_index_{mkt}.npz"
        panel = _load_readonly_ohlcv_and_targets(
            market=mkt, universe_npz=univ_npz, materialization_root=mat_root, max_workers=8
        )
        session_dates = panel["session_dates"]
        session_epochs = panel["session_epochs"]
        tickers = panel["tickers"]
        print(
            f"  [{mkt}] Loaded read-only OHLCV {panel['close'].shape} "
            f"({session_dates[0]}..{session_dates[-1]}, MemAvail={_read_mem_available_gib()} GiB)",
            flush=True,
        )

        harvest_meta: dict[str, Any] = {}
        if mkt == "US":
            us_mac_harv = UsDailyMacroHarvester(
                cache_dir=cache_dir,
                readonly_cache_dirs=ro_caches,
                offline=offline,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            us_macro_raw, us_macro_audit = us_mac_harv.harvest_all()
            print(
                f"  [US] Macro daily series ready: {len(us_macro_raw)} series "
                f"(MemAvail={_read_mem_available_gib()} GiB)",
                flush=True,
            )
            finra_harv = FinraRegShoHarvester(
                cache_dir=cache_dir,
                offline=offline,
                max_workers=finra_workers,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            finra_raw = finra_harv.harvest_all_pre2024(session_dates, tickers)
            harvest_meta = {"us_macro": us_macro_audit, "finra_regsho": finra_raw["stats"]}

            cand = build_us_daily_candidate_features(
                session_dates=session_dates,
                open_p=panel["open"],
                high_p=panel["high"],
                low_p=panel["low"],
                close_p=panel["close"],
                volume=panel["volume"],
                us_macro_raw=us_macro_raw,
                finra_raw=finra_raw,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            causality_proof = verify_causality_and_online_parity(
                market="US",
                session_dates=session_dates,
                tickers=tickers,
                open_p=panel["open"],
                high_p=panel["high"],
                low_p=panel["low"],
                close_p=panel["close"],
                volume=panel["volume"],
                macro_raw=us_macro_raw,
                finra_raw=finra_raw,
            )
            del finra_raw
            gc.collect()
        else:
            em_harv = CnEastmoneyDailyHarvester(
                cache_dir=cache_dir,
                offline=offline,
                max_workers=eastmoney_workers,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            cn_macro_raw, cn_macro_audit = em_harv.harvest_macro_all()
            print(
                f"  [CN] Eastmoney macro daily ready: {len(cn_macro_raw)} series "
                f"({cn_macro_audit.get('_elapsed_seconds')}s)",
                flush=True,
            )
            cn_ps_raw = em_harv.harvest_per_stock_all(tickers)
            harvest_meta = {
                "cn_eastmoney_macro": cn_macro_audit,
                "cn_eastmoney_per_stock": cn_ps_raw["stats"],
            }
            cand = build_cn_daily_candidate_features(
                session_dates=session_dates,
                tickers=tickers,
                open_p=panel["open"],
                high_p=panel["high"],
                low_p=panel["low"],
                close_p=panel["close"],
                volume=panel["volume"],
                cn_macro_raw=cn_macro_raw,
                cn_per_stock_raw=cn_ps_raw,
                strict_fail_on_2024=strict_fail_on_2024,
            )
            causality_proof = verify_causality_and_online_parity(
                market="CN",
                session_dates=session_dates,
                tickers=tickers,
                open_p=panel["open"],
                high_p=panel["high"],
                low_p=panel["low"],
                close_p=panel["close"],
                volume=panel["volume"],
                macro_raw=cn_macro_raw,
                cn_per_stock_raw=cn_ps_raw,
            )
            del cn_ps_raw
            gc.collect()

        if (
            causality_proof["causality_max_abs_diff"] != 0.0
            or causality_proof["online_vs_batch_max_abs_diff"] != 0.0
        ):
            raise RuntimeError(f"[{mkt}] Causality/Online parity violation: {causality_proof}")

        ex_reg_blocks, ex_asset_blocks = _load_existing_readonly_blocks(
            market=mkt, d3_root=d3_root, external_root=ext_root, master_v8_root=v8_root
        )
        gate_res = run_daily_v9_dedup_and_leakage_gate(
            market=mkt,
            regime_candidates=cand["regime_candidates"],
            asset_candidates=cand["asset_candidates"],
            close_p=panel["close"],
            targets=panel["targets"],
            existing_regime_blocks=ex_reg_blocks,
            existing_asset_blocks=ex_asset_blocks,
        )
        if not gate_res["audit"]["gates_passed"]:
            raise RuntimeError(f"[{mkt}] Anti-duplication/leakage gate failed: {gate_res['audit']}")

        yby = compute_daily_v9_year_by_year_audit(
            market=mkt,
            session_dates=session_dates,
            active_mask=cand["active_mask"],
            regime_features=gate_res["regime_features"],
            asset_features=gate_res["asset_features"],
            asset_masks=cand["asset_masks"],
            regime_masks=cand["regime_masks"],
        )

        npz_name = f"{mkt.lower()}_daily_all_years_v9.npz"
        npz_path = out_dir / npz_name
        save_kw: dict[str, Any] = {
            "market": np.asarray(mkt),
            "schema_version": np.asarray(DAILY_ALL_YEARS_V9_SCHEMA_VERSION),
            "session_dates": np.asarray(session_dates),
            "session_epochs": session_epochs,
            "tickers": np.asarray(tickers),
            "max_epoch_day": np.int64(int(session_epochs.max())),
            "regime_features": gate_res["regime_features"],
            "regime_feature_names": np.asarray(gate_res["regime_feature_names"]),
            "asset_features": gate_res["asset_features"],
            "asset_feature_names": np.asarray(gate_res["asset_feature_names"]),
        }
        for mk, mv in cand["asset_masks"].items():
            save_kw[mk] = mv.astype(np.uint8)
        for mk, mv in cand["regime_masks"].items():
            save_kw[mk] = mv.astype(np.uint8)

        tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
        np.savez_compressed(tmp_npz, **save_kw)
        tmp_npz.replace(npz_path)

        sha = compute_file_sha256(npz_path)
        sz = int(npz_path.stat().st_size)
        output_files[npz_name] = {
            "path": str(npz_path),
            "size_bytes": sz,
            "sha256": sha,
            "regime_shape": list(gate_res["regime_features"].shape),
            "asset_shape": list(gate_res["asset_features"].shape),
        }
        market_summaries[mkt] = {
            "market": mkt,
            "min_date": session_dates[0],
            "max_date": session_dates[-1],
            "max_epoch_day": int(session_epochs.max()),
            "strictly_pre_2024": bool(int(session_epochs.max()) < PRE_2024_EPOCH_DAY_LIMIT),
            "causality_and_online_parity": causality_proof,
            "dedup_and_leakage_audit": gate_res["audit"],
            "coverage_audit": yby,
            "harvest_metadata": harvest_meta,
            "kept_regime_feature_names": list(gate_res["regime_feature_names"]),
            "kept_asset_feature_names": list(gate_res["asset_feature_names"]),
            "output_file": output_files[npz_name],
            "elapsed_seconds": round(time.monotonic() - t_m, 2),
        }
        aud = gate_res["audit"]
        print(
            f"  [{mkt}] SAVED {npz_name} ({sz / (1024 * 1024):.1f} MB, sha={sha[:12]}...) | "
            f"Regime kept {aud['regime_kept_count']}/{aud['regime_candidates_total']}, "
            f"Asset kept {aud['asset_kept_count']}/{aud['asset_candidates_total']}, "
            f"max|r|={aud['max_abs_r_overall']}, "
            f"max|IC_h1|={aud['max_abs_train_rank_ic_h1']}, "
            f"caus={causality_proof['causality_max_abs_diff']}",
            flush=True,
        )

        # Free heavy per-market tensors before moving to next market (keep DGX MemAvail >= 24 GiB!)
        del panel, cand, gate_res, ex_reg_blocks, ex_asset_blocks, save_kw
        gc.collect()

    sum_path = out_dir / "daily_all_years_v9_summary.json"
    # Preserve sibling markets (e.g., CN when updating US only) in existing summary JSON
    merged_markets = dict(market_summaries)
    merged_output_files = dict(output_files)
    if sum_path.is_file():
        try:
            prev_sum = json.loads(sum_path.read_text(encoding="utf-8"))
            for prev_m, prev_v in prev_sum.get("markets", {}).items():
                if prev_m not in merged_markets:
                    merged_markets[prev_m] = prev_v
            for prev_f, prev_fv in prev_sum.get("output_files", {}).items():
                if prev_f not in merged_output_files:
                    merged_output_files[prev_f] = prev_fv
        except Exception:  # noqa: BLE001
            pass

    summary = {
        "schema_version": DAILY_ALL_YEARS_V9_SCHEMA_VERSION,
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "sealed_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "mem_available_gib": _read_mem_available_gib(),
        "output_files": merged_output_files,
        "markets": merged_markets,
    }
    tmp_sum = sum_path.with_name(sum_path.stem + ".tmp.json")
    tmp_sum.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_sum.replace(sum_path)
    summary["summary_json_sha256"] = compute_file_sha256(sum_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    import os

    default_lab = os.environ.get("MARS_TITAN_PHASE2_LAB_DIR", "./phase2_lab")
    default_mat = os.environ.get("MARS_TITAN_MATERIALIZATION_ROOT", "")
    ap = argparse.ArgumentParser(
        description="Wave-9C Daily All-Years US+CN Public Data Harvester & Anti-Duplication Audit"
    )
    ap.add_argument(
        "--output-dir",
        default=f"{default_lab}/equitable_pit_cache_v9/DAILY",
    )
    ap.add_argument("--phase2-lab-root", default=default_lab)
    ap.add_argument("--materialization-root", default=default_mat)
    ap.add_argument("--markets", nargs="+", default=["US", "CN"])
    ap.add_argument("--finra-workers", type=int, default=10)
    ap.add_argument("--eastmoney-workers", type=int, default=8)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--strict-fail-on-2024", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    summary = run_full_daily_all_years_harvest_v9(
        output_dir=args.output_dir,
        phase2_lab_root=args.phase2_lab_root,
        materialization_root=args.materialization_root,
        markets=args.markets,
        offline=bool(args.offline),
        finra_workers=int(args.finra_workers),
        eastmoney_workers=int(args.eastmoney_workers),
        strict_fail_on_2024=bool(args.strict_fail_on_2024),
    )
    print(
        f"\n[DONE] Wave-9C Daily All-Years harvest complete in {summary['elapsed_seconds']}s | "
        f"MemAvail={summary['mem_available_gib']} GiB | "
        f"summary_sha={summary['summary_json_sha256'][:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

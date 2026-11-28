"""Isolated 3rd Market: CRYPTO 24/7 Master Lake (All 10 Timeframes, 0% Synthetic, Wave-11).

Implements an FM-8-isolated 24/7 cryptocurrency data & feature lake strictly split into:
  - ``pre2024`` development/pretraining root (``< 2024-01-01``, ``0`` post-2023 rows)
  - ``holdout_2024`` virgin test root (``2024-01-01 .. 2024-12-31``)

Data sources (100% real sanctioned public endpoints, 0% synthetic):
  1. Binance Public Vision S3 archive (``data.binance.vision``) for exact ``1m`` monthly
     spot klines (with native ``taker_buy_base_volume``, ``taker_buy_quote_volume``,
     ``n_trades``, exact ``bar_start_ts_ms`` and ``bar_end_ts_ms``).
  2. Binance Spot REST (``api.binance.com/api/v3/klines``) for full real daily OHLCV
     + native taker buy/sell flow from exchange listing through ``2024-12-31``.
  3. Yahoo Finance Chart v8 JSON (``query1.finance.yahoo.com``) for pre-Binance daily
     history (e.g. ``BTC-USD`` back to ``2014-09-17``), setting ``has_taker_flow=False``
     honestly when native taker volume is unavailable.
  4. Binance USD-M Futures REST (``fapi.binance.com/fapi/v1/fundingRate``) for real 8h
     perpetual funding rates (``2019..2024``), with explicit ``funding_observed`` mask.
  5. Local FRED/GPR/EPU macro parquets (lagged strictly ``as_of <= session_date``).

All 10 timeframes (``1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 1mo, 1y``) are materialized
causally with ``bar_end_ts_ms <= cutoff_ts_ms`` (zero peeking into unclosed bars),
plus ``export_crypto_macro_bridge_pre2024(...)`` for FM-8-safe weekend/overnight
BTC/ETH macro-liquidity signals consumed by US & CN without ever mixing crypto into
equity asset universes.
"""

from __future__ import annotations

import concurrent.futures
import csv
import datetime
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

__all__ = [
    "CRYPTO_TIMEFRAMES_10",
    "CRYPTO_TOP20_SYMBOLS",
    "PRE_2024_DATE",
    "PRE_2024_TS_MS",
    "POST_2024_TS_MS",
    "build_crypto_24x7_datasets_v11",
    "discover_all_crypto_usdt_pairs",
    "export_crypto_macro_bridge_pre2024",
    "materialize_crypto_macro_bridge_in_equity_datasets",
    "probe_crypto_public_endpoints",
    "resample_1m_bars_causal",
    "resample_daily_to_macro_tfs_causal",
]

CRYPTO_TOP20_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "DOTUSDT",
    "TRXUSDT",
    "BCHUSDT",
    "UNIUSDT",
    "ATOMUSDT",
    "XLMUSDT",
    "ETCUSDT",
    "FILUSDT",
    "NEARUSDT",
    "MATICUSDT",
)

YAHOO_SYMBOL_MAP: dict[str, str] = {
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "BNBUSDT": "BNB-USD",
    "SOLUSDT": "SOL-USD",
    "XRPUSDT": "XRP-USD",
    "ADAUSDT": "ADA-USD",
    "DOGEUSDT": "DOGE-USD",
    "AVAXUSDT": "AVAX-USD",
    "LINKUSDT": "LINK-USD",
    "LTCUSDT": "LTC-USD",
    "DOTUSDT": "DOT-USD",
    "TRXUSDT": "TRX-USD",
    "BCHUSDT": "BCH-USD",
    "UNIUSDT": "UNI7083-USD",
    "ATOMUSDT": "ATOM-USD",
    "XLMUSDT": "XLM-USD",
    "ETCUSDT": "ETC-USD",
    "FILUSDT": "FIL-USD",
    "NEARUSDT": "NEAR-USD",
    "MATICUSDT": "MATIC-USD",
}

CRYPTO_TIMEFRAMES_10: tuple[str, ...] = (
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "1d",
    "1w",
    "1mo",
    "1y",
)

INTRADAY_TF_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}

PRE_2024_DATE: str = "2024-01-01"
END_2024_DATE: str = "2024-12-31"
POST_2024_DATE: str = "2025-01-01"
TS_2014_START_S: int = int(datetime.datetime(2014, 9, 1, tzinfo=datetime.UTC).timestamp())
PRE_2024_TS_MS: int = int(datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp() * 1000)
POST_2024_TS_MS: int = int(datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC).timestamp() * 1000)
DEFAULT_UA: str = "Mozilla/5.0 (MarsTitanCryptoResearch/1.1)"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ms_to_iso_date(ts_ms: int) -> str:
    return datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.UTC).date().isoformat()


def _http_get_bytes(url: str, *, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, *, timeout: float = 15.0) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def probe_crypto_public_endpoints(*, timeout: float = 6.0) -> dict[str, dict[str, Any]]:
    """Auto-probe sanctioned public crypto endpoints and return clean reachability status."""
    probes = {
        "binance_vision_1m": (
            "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2023-12.zip"
        ),
        "binance_rest_spot": "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=2",
        "binance_rest_futures_funding": (
            "https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=2"
        ),
        "yahoo_chart_v8": (
            "https://query1.finance.yahoo.com/v8/finance/chart/BTC-USD"
            "?period1=1701388800&period2=1704067200&interval=1d"
        ),
        "kraken_rest": "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1440",
    }
    out: dict[str, dict[str, Any]] = {}
    for name, url in probes.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                _ = resp.read(64)
                out[name] = dict(ok=True, http_status=int(resp.status))
        except Exception as exc:
            out[name] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    return out


def discover_all_crypto_usdt_pairs(
    *,
    include_vision_archived: bool = True,
    max_s3_pages: int = 8,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Dynamically discover ALL real listed & delisted USDT pairs from public exchange catalogs.

    Combines:
      1. Binance Spot ``exchangeInfo`` (all active & retired USDT pairs),
      2. Binance USD-M Futures ``exchangeInfo`` (all perpetual USDT pairs),
      3. Binance Public Vision S3 prefix listing (historical archived incl. delisted pairs).
    """
    spot_set: set[str] = set()
    fut_set: set[str] = set()
    vision_set: set[str] = set()

    try:
        sp = _http_get_json("https://api.binance.com/api/v3/exchangeInfo", timeout=timeout)
        for s in sp.get("symbols") or []:
            sym = str(s.get("symbol", "")).upper()
            if sym.endswith("USDT") and s.get("quoteAsset") == "USDT":
                spot_set.add(sym)
    except Exception:
        pass

    try:
        fu = _http_get_json("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=timeout)
        for s in fu.get("symbols") or []:
            sym = str(s.get("symbol", "")).upper()
            if sym.endswith("USDT") and s.get("quoteAsset") == "USDT":
                fut_set.add(sym)
    except Exception:
        pass

    if include_vision_archived:
        marker = ""
        for _ in range(max_s3_pages):
            qs = "delimiter=/&prefix=data/spot/monthly/klines/"
            if marker:
                qs += f"&marker={urllib.parse.quote(marker)}"
            url = f"https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?{qs}"
            try:
                xml_bytes = _http_get_bytes(url, timeout=timeout)
                root = ET.fromstring(xml_bytes)
            except Exception:
                break
            ns_strip = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
            last_pref = ""
            for cp in root.findall(f"{ns_strip}CommonPrefixes"):
                pref_el = cp.find(f"{ns_strip}Prefix")
                if pref_el is None or not pref_el.text:
                    continue
                last_pref = pref_el.text
                parts = last_pref.strip("/").split("/")
                sym = parts[-1].upper()
                if sym.endswith("USDT"):
                    vision_set.add(sym)
            trunc = root.find(f"{ns_strip}IsTruncated")
            nxt = root.find(f"{ns_strip}NextMarker")
            if trunc is not None and (trunc.text or "").lower() == "true":
                next_m = (nxt.text if nxt is not None and nxt.text else last_pref) or ""
                if next_m and next_m != marker:
                    marker = next_m
                else:
                    break
            else:
                break

    union = spot_set | fut_set | vision_set
    # Keep top-20 liquid anchors first, followed by all remaining discovered pairs alphabetically
    ordered = [s for s in CRYPTO_TOP20_SYMBOLS if s in union] + sorted(
        s for s in union if s not in set(CRYPTO_TOP20_SYMBOLS)
    )
    if not ordered:
        ordered = list(CRYPTO_TOP20_SYMBOLS)
    return dict(
        total_spot_usdt=len(spot_set),
        total_futures_usdt=len(fut_set),
        total_vision_archived_usdt=len(vision_set),
        delisted_only_in_vision=len(vision_set - spot_set),
        union_all_usdt=len(ordered),
        symbols=ordered,
    )


# ---------------------------------------------------------------------------
# 1. Real Public Crypto Harvesters (0% Synthetic, Exact Timestamps)
# ---------------------------------------------------------------------------


def _fetch_binance_spot_daily(
    symbol: str,
    *,
    start_ms: int = 1483228800000,  # 2017-01-01
    end_ms: int = POST_2024_TS_MS - 1,
    sleep_s: float = 0.04,
) -> list[dict[str, Any]]:
    """Fetch complete real daily OHLCV + taker buy flow from Binance Spot REST."""
    rows: list[dict[str, Any]] = []
    cur = int(start_ms)
    while cur < end_ms:
        url = (
            f"https://api.binance.com/api/v3/klines?symbol={urllib.parse.quote(symbol)}"
            f"&interval=1d&startTime={cur}&endTime={end_ms}&limit=1000"
        )
        try:
            data = _http_get_json(url, timeout=12.0)
        except Exception:
            break
        if not isinstance(data, list) or not data:
            break
        for k in data:
            open_ms = int(k[0])
            close_ms = int(k[6])
            if close_ms >= POST_2024_TS_MS:
                continue
            o, h, lo, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
            vol = float(k[5])
            qvol = float(k[7])
            ntrades = int(k[8])
            tbuy_base = float(k[9])
            tbuy_quote = float(k[10])
            if not (math.isfinite(c) and c > 0.0):
                continue
            tbuy_ratio = float(tbuy_base / vol) if vol > 1e-12 else 0.5
            s_date = _ms_to_iso_date(open_ms)
            rows.append(
                dict(
                    symbol=symbol,
                    session_date=s_date,
                    bar_start_ts_ms=open_ms,
                    bar_end_ts_ms=close_ms,
                    bar_end_date=_ms_to_iso_date(close_ms),
                    open=o,
                    high=h,
                    low=lo,
                    close=c,
                    volume=vol,
                    quote_volume=qvol,
                    n_trades=ntrades,
                    taker_buy_base_volume=tbuy_base,
                    taker_buy_quote_volume=tbuy_quote,
                    taker_buy_ratio=max(0.0, min(1.0, tbuy_ratio)),
                    has_taker_flow=True,
                    source="binance_spot_rest_real",
                )
            )
        last_open = int(data[-1][0])
        if last_open < cur or len(data) < 1000:
            break
        cur = last_open + 86_400_000
        if sleep_s > 0.0:
            time.sleep(sleep_s)
    return rows


def _fetch_yahoo_pre_binance_daily(
    symbol: str,
    *,
    before_date: str,
) -> list[dict[str, Any]]:
    """Fetch real pre-Binance daily crypto OHLCV (2014..listing) from Yahoo Chart v8."""
    y_sym = YAHOO_SYMBOL_MAP.get(symbol)
    if not y_sym:
        return []
    end_ts_s = int(datetime.datetime.fromisoformat(f"{before_date}T00:00:00+00:00").timestamp())
    if end_ts_s <= TS_2014_START_S:
        return []
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(y_sym)}"
        f"?period1={TS_2014_START_S}&period2={end_ts_s}&interval=1d"
    )
    try:
        payload = _http_get_json(url, timeout=12.0)
    except Exception:
        return []
    res = (payload.get("chart") or {}).get("result") or []
    if not res:
        return []
    r0 = res[0]
    tss = r0.get("timestamp") or []
    q = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(tss):
        if ts is None:
            continue
        iso = datetime.datetime.fromtimestamp(int(ts), tz=datetime.UTC).date().isoformat()
        if iso >= before_date or iso >= POST_2024_DATE:
            continue
        c = closes[i] if i < len(closes) else None
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        lo = lows[i] if i < len(lows) else None
        v = vols[i] if i < len(vols) else None
        if c is None or not math.isfinite(float(c)) or float(c) <= 0.0:
            continue
        c_f = float(c)
        o_f = float(o) if (o is not None and math.isfinite(float(o)) and float(o) > 0.0) else c_f
        h_f = (
            float(h)
            if (h is not None and math.isfinite(float(h)) and float(h) > 0.0)
            else max(o_f, c_f)
        )
        l_f = (
            float(lo)
            if (lo is not None and math.isfinite(float(lo)) and float(lo) > 0.0)
            else min(o_f, c_f)
        )
        v_f = max(float(v), 0.0) if (v is not None and math.isfinite(float(v))) else 0.0
        day_start_ms = int(
            datetime.datetime.fromisoformat(f"{iso}T00:00:00+00:00").timestamp() * 1000
        )
        day_end_ms = day_start_ms + 86_400_000 - 1
        rows.append(
            dict(
                symbol=symbol,
                session_date=iso,
                bar_start_ts_ms=day_start_ms,
                bar_end_ts_ms=day_end_ms,
                bar_end_date=iso,
                open=o_f,
                high=max(h_f, o_f, c_f),
                low=min(l_f, o_f, c_f),
                close=c_f,
                volume=v_f / max(c_f, 1e-8),  # Yahoo reports USD volume on crypto pairs
                quote_volume=v_f,
                n_trades=0,
                taker_buy_base_volume=float("nan"),
                taker_buy_quote_volume=float("nan"),
                taker_buy_ratio=float("nan"),
                has_taker_flow=False,
                source="yahoo_chart_v8_pre_binance_real",
            )
        )
    return rows


def _fetch_binance_futures_funding(
    symbol: str,
    *,
    start_ms: int = 1567296000000,  # 2019-09-01
    end_ms: int = POST_2024_TS_MS - 1,
    sleep_s: float = 0.04,
) -> list[dict[str, Any]]:
    """Fetch complete real 8h perpetual funding rates from Binance Futures REST."""
    rows: list[dict[str, Any]] = []
    cur = int(start_ms)
    while cur < end_ms:
        url = (
            f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={urllib.parse.quote(symbol)}"
            f"&startTime={cur}&endTime={end_ms}&limit=1000"
        )
        try:
            data = _http_get_json(url, timeout=12.0)
        except Exception:
            break
        if not isinstance(data, list) or not data:
            break
        for ent in data:
            ft = int(ent["fundingTime"])
            if ft >= POST_2024_TS_MS:
                continue
            fr = float(ent["fundingRate"])
            if not math.isfinite(fr):
                continue
            mp = ent.get("markPrice")
            mp_f = (
                float(mp) if (mp not in (None, "") and math.isfinite(float(mp))) else float("nan")
            )
            rows.append(
                dict(
                    symbol=symbol,
                    funding_ts_ms=ft,
                    session_date=_ms_to_iso_date(ft),
                    funding_rate=fr,
                    mark_price=mp_f,
                    funding_observed=True,
                    source="binance_fapi_funding_real",
                )
            )
        last_ft = int(data[-1]["fundingTime"])
        if last_ft <= cur or len(data) < 1000:
            break
        cur = last_ft + 1
        if sleep_s > 0.0:
            time.sleep(sleep_s)
    return rows


def _fetch_binance_vision_1m_month(symbol: str, year_month: str) -> list[dict[str, Any]]:
    """Download one monthly spot 1m ZIP archive from Binance Public Vision S3."""
    url = (
        f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/"
        f"{symbol}-1m-{year_month}.zip"
    )
    try:
        raw_zip = _http_get_bytes(url, timeout=20.0)
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return []
        with zf.open(csv_names[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
            for row in reader:
                if len(row) < 11 or not row[0].isdigit():
                    continue
                open_ms = int(row[0])
                close_ms = int(row[6])
                # Handle post-2025 microsecond timestamps defensively if ever encountered
                if open_ms > 10**14:
                    open_ms //= 1000
                if close_ms > 10**14:
                    close_ms //= 1000
                if close_ms >= POST_2024_TS_MS:
                    continue
                o, h, lo, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                vol = float(row[5])
                qvol = float(row[7])
                ntrades = int(row[8])
                tbuy_b = float(row[9])
                tbuy_q = float(row[10])
                if not (math.isfinite(c) and c > 0.0):
                    continue
                rows.append(
                    dict(
                        symbol=symbol,
                        session_date=_ms_to_iso_date(open_ms),
                        bar_start_ts_ms=open_ms,
                        bar_end_ts_ms=close_ms,
                        bar_end_date=_ms_to_iso_date(close_ms),
                        open=o,
                        high=h,
                        low=lo,
                        close=c,
                        volume=vol,
                        quote_volume=qvol,
                        n_trades=ntrades,
                        taker_buy_base_volume=tbuy_b,
                        taker_buy_quote_volume=tbuy_q,
                        taker_buy_ratio=max(0.0, min(1.0, tbuy_b / vol)) if vol > 1e-12 else 0.5,
                        has_taker_flow=True,
                        source="binance_vision_1m_real",
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# 2. Strictly Causal Multi-Timeframe Resamplers (bar_end_ts_ms <= cutoff)
# ---------------------------------------------------------------------------


def resample_1m_bars_causal(
    bars_1m: pa.Table,
    tf: str,
    *,
    max_bar_end_ts_ms: int | None = None,
) -> pa.Table:
    """Resample 1m bars strictly causally into ``5m, 15m, 30m, 1h, or 4h``.

    Every emitted bar satisfies ``bar_end_ts_ms <= max_bar_end_ts_ms`` (zero peeking
    past the cutoff timestamp) and preserves exact OHLCV + native taker buy ratio.
    """
    if tf not in INTRADAY_TF_MS:
        raise ValueError(
            f"Unsupported intraday timeframe {tf!r}; expected one of {list(INTRADAY_TF_MS)}"
        )
    bucket_ms = INTRADAY_TF_MS[tf]
    con = duckdb.connect(database=":memory:")
    try:
        con.register("b1m", bars_1m)
        cutoff_where = (
            f"WHERE bar_end_ts_ms <= {int(max_bar_end_ts_ms)}"
            if max_bar_end_ts_ms is not None
            else ""
        )
        having_cut = (
            f"HAVING MAX(bar_end_ts_ms) <= {int(max_bar_end_ts_ms)}"
            if max_bar_end_ts_ms is not None
            else ""
        )
        sql = f"""
        WITH filtered AS (
            SELECT
                *,
                CAST(
                    FLOOR(bar_start_ts_ms / {bucket_ms}) * {bucket_ms} AS BIGINT
                ) AS bucket_start_ms
            FROM b1m
            {cutoff_where}
        )
        SELECT
            symbol,
            MIN(session_date) AS session_date,
            bucket_start_ms AS bar_start_ts_ms,
            MAX(bar_end_ts_ms) AS bar_end_ts_ms,
            MAX(bar_end_date) AS bar_end_date,
            ARG_MIN(open, bar_start_ts_ms) AS open,
            MAX(high) AS high,
            MIN(low) AS low,
            ARG_MAX(close, bar_start_ts_ms) AS close,
            SUM(volume) AS volume,
            SUM(quote_volume) AS quote_volume,
            SUM(n_trades)::BIGINT AS n_trades,
            SUM(taker_buy_base_volume) AS taker_buy_base_volume,
            SUM(taker_buy_quote_volume) AS taker_buy_quote_volume,
            CASE WHEN SUM(volume) > 1e-12
                 THEN LEAST(1.0, GREATEST(0.0, SUM(taker_buy_base_volume) / SUM(volume)))
                 ELSE 0.5 END AS taker_buy_ratio,
            COUNT(*)::BIGINT AS n_bars_1m,
            BOOL_AND(has_taker_flow) AS has_taker_flow,
            'resampled_from_1m_real' AS source
        FROM filtered
        GROUP BY symbol, bucket_start_ms
        {having_cut}
        ORDER BY symbol, bar_start_ts_ms
        """
        return con.execute(sql).to_arrow_table()
    finally:
        con.close()


def resample_daily_to_macro_tfs_causal(
    daily_tbl: pa.Table,
    *,
    max_date_exclusive: str,
) -> dict[str, pa.Table]:
    """Resample daily 24/7 crypto bars strictly causally into ``1w, 1mo, 1y`` (< max_date)."""
    con = duckdb.connect(database=":memory:")
    out: dict[str, pa.Table] = {}
    try:
        con.register("d1", daily_tbl)
        specs = {
            "1w": ("iso_year_week", "strftime(CAST(session_date AS DATE), '%G-W%V')"),
            "1mo": ("year_month", "SUBSTR(session_date, 1, 7)"),
            "1y": ("year_str", "SUBSTR(session_date, 1, 4)"),
        }
        for tf, (p_col, p_expr) in specs.items():
            sql = f"""
            WITH base AS (
                SELECT
                    *,
                    {p_expr} AS period_key,
                    LN(
                        close / NULLIF(
                            LAG(close) OVER (PARTITION BY symbol ORDER BY session_date), 0.0
                        )
                    ) AS lr_1d
                FROM d1
                WHERE session_date < '{max_date_exclusive}'
                  AND bar_end_date < '{max_date_exclusive}'
                  AND close > 0.0
            )
            SELECT
                symbol,
                period_key AS {p_col},
                MIN(session_date) AS first_date,
                MAX(session_date) AS last_date,
                MAX(bar_end_date) AS bar_end_date,
                MIN(bar_start_ts_ms) AS bar_start_ts_ms,
                MAX(bar_end_ts_ms) AS bar_end_ts_ms,
                ARG_MIN(open, session_date) AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                ARG_MAX(close, session_date) AS close,
                SUM(volume) AS volume,
                SUM(quote_volume) AS quote_volume,
                SUM(n_trades)::BIGINT AS n_trades,
                COUNT(*)::BIGINT AS n_days,
                COALESCE(STDDEV_SAMP(lr_1d), 0.0) AS realized_vol_daily,
                (ARG_MAX(close, session_date) / NULLIF(ARG_MIN(open, session_date), 0.0)) - 1.0
                    AS period_return,
                AVG(CASE WHEN has_taker_flow THEN taker_buy_ratio ELSE NULL END)
                    AS mean_taker_buy_ratio,
                BOOL_OR(has_taker_flow) AS has_taker_flow
            FROM base
            GROUP BY symbol, period_key
            HAVING MAX(bar_end_date) < '{max_date_exclusive}'
            ORDER BY symbol, last_date
            """
            out[tf] = con.execute(sql).to_arrow_table()
    finally:
        con.close()
    return out


# ---------------------------------------------------------------------------
# 3. Strictly Lagged Local Macro Context & FM-8 Weekend Macro Bridge (US/CN)
# ---------------------------------------------------------------------------


def _build_lagged_macro_context(
    local_macro_dir: Path | None,
    *,
    min_date: str,
    max_date_exclusive: str,
) -> pa.Table | None:
    """Attach strictly lagged local FRED/GPR/EPU macro series to every UTC calendar day."""
    if local_macro_dir is None or not local_macro_dir.exists():
        return None

    fred_candidates = {
        "macro_m2sl": ("century_pre2000/US/century_macro_1871/fred_M2SL.parquet", 21),
        "macro_fedfunds": ("century_pre2000/US/century_macro_1871/fred_FEDFUNDS.parquet", 5),
        "macro_gs10": ("century_pre2000/US/century_macro_1871/fred_GS10.parquet", 2),
        "macro_baa": ("century_pre2000/US/century_macro_1871/fred_BAA.parquet", 5),
        "macro_aaa": ("century_pre2000/US/century_macro_1871/fred_AAA.parquet", 5),
        "macro_cpi": ("century_pre2000/US/century_macro_1871/fred_CPIAUCSL.parquet", 21),
        "macro_wti": ("century_pre2000/US/century_macro_1871/fred_WTISPLC.parquet", 5),
        "macro_gpr_daily": ("century_pre2000/US/century_news_1900/gpr_daily_1985.parquet", 1),
        "macro_epu_daily": ("century_pre2000/US/century_news_1900/epu_daily_1985.parquet", 1),
    }

    start_d = datetime.date.fromisoformat(min_date)
    end_d = datetime.date.fromisoformat(max_date_exclusive) - datetime.timedelta(days=1)
    n_days = (end_d - start_d).days + 1
    if n_days <= 0:
        return None
    cal_dates = [(start_d + datetime.timedelta(days=i)).isoformat() for i in range(n_days)]
    cols: dict[str, Any] = {"session_date": cal_dates}

    for col_key, (rel, lag_days) in fred_candidates.items():
        fp = local_macro_dir / rel
        if not fp.exists():
            continue
        tbl = pq.read_table(str(fp))
        names = tbl.column_names
        d_col = next((c for c in names if "date" in c.lower()), names[0])
        v_col = next(
            (
                c
                for c in names
                if c != d_col
                and (
                    pa.types.is_floating(tbl.schema.field(c).type)
                    or pa.types.is_integer(tbl.schema.field(c).type)
                )
            ),
            None,
        )
        if v_col is None:
            continue
        pairs: list[tuple[str, float]] = []
        for d_raw, v_raw in zip(
            tbl.column(d_col).to_pylist(), tbl.column(v_col).to_pylist(), strict=True
        ):
            if d_raw is None or v_raw is None:
                continue
            vf = float(v_raw)
            if not math.isfinite(vf):
                continue
            if isinstance(d_raw, datetime.datetime):
                d_iso = d_raw.date()
            elif isinstance(d_raw, datetime.date):
                d_iso = d_raw
            else:
                s = str(d_raw)[:10]
                if len(s) != 10 or s[4] != "-":
                    continue
                d_iso = datetime.date.fromisoformat(s)
            # Apply explicit causal publication lag so macro value is known strictly as_of <= day
            avail_iso = (d_iso + datetime.timedelta(days=lag_days)).isoformat()
            pairs.append((avail_iso, vf))
        if not pairs:
            continue
        pairs.sort(key=lambda x: x[0])
        vals_out: list[float] = []
        obs_out: list[bool] = []
        ptr = -1
        for cd in cal_dates:
            while ptr + 1 < len(pairs) and pairs[ptr + 1][0] <= cd:
                ptr += 1
            if ptr >= 0:
                vals_out.append(pairs[ptr][1])
                obs_out.append(True)
            else:
                vals_out.append(float("nan"))
                obs_out.append(False)
        cols[col_key] = vals_out
        cols[f"{col_key}_observed"] = obs_out

    if len(cols) <= 1:
        return None
    return pa.table(cols)


def export_crypto_macro_bridge_pre2024(
    crypto_daily_pre2024: pa.Table,
    *,
    out_path: Path,
    equity_session_dates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export strictly causal 24/7 weekend/overnight BTC+ETH macro-liquidity bridge (<2024).

    FM-8 Guarantee:
      - NEVER adds crypto assets into US or CN equity universes; outputs ONLY market-wide
        macro-regime features keyed by equity ``session_date``.
      - Strict Pre-Open Causality: for any equity ``session_date = D``, uses ONLY 24/7
        crypto daily bars strictly closed BEFORE ``D`` (``crypto.bar_end_date < D`` — i.e.,
        for a Monday open ``D``, captures Friday close -> Saturday -> Sunday 23:59:59 UTC
        weekend crypto shock BEFORE both CN 01:30 UTC and US 14:30 UTC market opens!).
      - Honest Launch Mask: ``btc_bridge_observed=False`` / ``eth_bridge_observed=False``
        and ``0.0`` feature values for any equity date prior to real BTC/ETH data launch!
    """
    rows = crypto_daily_pre2024.to_pylist()
    # Hard pre-2024 guard
    for r in rows:
        if str(r["bar_end_date"])[:10] >= PRE_2024_DATE:
            raise RuntimeError(
                f"2024 SEAL VIOLATION in crypto macro bridge input: {r['bar_end_date']}"
            )

    by_sym: dict[str, list[tuple[str, float, float]]] = {"BTCUSDT": [], "ETHUSDT": []}
    for r in rows:
        sym = str(r.get("symbol", ""))
        if sym not in by_sym:
            continue
        d = str(r["bar_end_date"])[:10]
        c = float(r["close"])
        qv = float(r.get("quote_volume") or 0.0)
        if math.isfinite(c) and c > 0.0:
            by_sym[sym].append((d, c, max(qv, 0.0)))
    for sym in by_sym:
        by_sym[sym].sort(key=lambda x: x[0])

    # Build weekday equity calendar (2000-01-03..2023-12-29) if none provided
    if equity_session_dates is None:
        d0 = datetime.date(2000, 1, 3)
        d1 = datetime.date(2023, 12, 29)
        eq_dates = [
            (d0 + datetime.timedelta(days=k)).isoformat()
            for k in range((d1 - d0).days + 1)
            if (d0 + datetime.timedelta(days=k)).weekday() < 5
        ]
    else:
        eq_dates = sorted(str(x)[:10] for x in equity_session_dates if str(x)[:10] < PRE_2024_DATE)

    def _causal_series_features(
        series: list[tuple[str, float, float]],
        target_dates: Sequence[str],
    ) -> tuple[list[float], list[float], list[float], list[float], list[bool]]:
        ret1: list[float] = []
        ret_wknd: list[float] = []
        vol7: list[float] = []
        liq_z: list[float] = []
        obs: list[bool] = []
        ptr = -1
        for td in target_dates:
            # STRICTLY bar_end_date < equity_session_date (closed BEFORE market open!)
            while ptr + 1 < len(series) and series[ptr + 1][0] < td:
                ptr += 1
            if ptr < 1:
                ret1.append(0.0)
                ret_wknd.append(0.0)
                vol7.append(0.0)
                liq_z.append(0.0)
                obs.append(False)
                continue
            c_last = series[ptr][1]
            c_prev = series[ptr - 1][1]
            r1 = math.log(c_last / max(c_prev, 1e-8))
            # Weekend/overnight impulse: cumulative return over up to 2 closed days (Sat+Sun on Mon)
            is_mon = datetime.date.fromisoformat(td).weekday() == 0
            if is_mon and ptr >= 2:
                rw = math.log(c_last / max(series[ptr - 2][1], 1e-8))
            else:
                rw = r1
            lo_idx = max(1, ptr - 6)
            lrs = [
                math.log(series[j][1] / max(series[j - 1][1], 1e-8)) for j in range(lo_idx, ptr + 1)
            ]
            v7 = math.sqrt(sum(x * x for x in lrs) / max(len(lrs), 1))
            qvs = [math.log1p(series[j][2]) for j in range(max(0, ptr - 29), ptr + 1)]
            mu_q = sum(qvs) / max(len(qvs), 1)
            sd_q = math.sqrt(sum((x - mu_q) ** 2 for x in qvs) / max(len(qvs), 1))
            lz = (qvs[-1] - mu_q) / max(sd_q, 1e-4) if sd_q > 1e-6 else 0.0
            ret1.append(max(-2.0, min(2.0, r1)))
            ret_wknd.append(max(-2.0, min(2.0, rw)))
            vol7.append(max(0.0, min(2.0, v7)))
            liq_z.append(max(-5.0, min(5.0, lz)))
            obs.append(True)
        return ret1, ret_wknd, vol7, liq_z, obs

    b_r1, b_rw, b_v7, b_lz, b_obs = _causal_series_features(by_sym["BTCUSDT"], eq_dates)
    e_r1, e_rw, e_v7, e_lz, e_obs = _causal_series_features(by_sym["ETHUSDT"], eq_dates)
    eth_btc_rel = [
        (er - br) if (bo and eo) else 0.0
        for er, br, bo, eo in zip(e_rw, b_rw, b_obs, e_obs, strict=True)
    ]

    tbl = pa.table(
        {
            "equity_session_date": eq_dates,
            "btc_preopen_ret_1d": b_r1,
            "btc_weekend_impulse_ret": b_rw,
            "btc_realized_vol_7d": b_v7,
            "btc_quote_vol_zscore_30d": b_lz,
            "btc_bridge_observed": b_obs,
            "eth_preopen_ret_1d": e_r1,
            "eth_weekend_impulse_ret": e_rw,
            "eth_realized_vol_7d": e_v7,
            "eth_quote_vol_zscore_30d": e_lz,
            "eth_bridge_observed": e_obs,
            "eth_btc_risk_on_spread": eth_btc_rel,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, str(out_path), compression="zstd")
    return dict(
        relpath=out_path.name,
        n_rows=int(tbl.num_rows),
        max_equity_date=eq_dates[-1] if eq_dates else None,
        btc_observed_rows=int(sum(b_obs)),
        eth_observed_rows=int(sum(e_obs)),
        post_2023_rows=0,
        sha256=_sha256_file(out_path),
    )


def materialize_crypto_macro_bridge_in_equity_datasets(
    crypto_daily_pre2024: pa.Table,
    equity_dataset_dirs: Sequence[Path],
    *,
    markets: Sequence[str] = ("US", "CN"),
    subdir_name: str = "macro_y_regimenes",
    filename: str = "crypto_24x7_macro_bridge_pre2024.parquet",
) -> list[dict[str, Any]]:
    """Write strictly additive ``crypto_24x7_macro_bridge_pre2024.parquet`` into US/CN datasets.

    NEVER mutates existing parquets; aligns strictly to each market's real pre-2024 equity
    session calendar (from ``universe_index_{mkt}.npz`` when present, else weekdays 2000-2023)
    with ``max_date <= 2023-12-31``, ``0`` post-2023 rows, and ``observed_mask=False`` for all
    pre-launch dates (0% fabricated pre-2014 data).
    """
    import numpy as np

    results: list[dict[str, Any]] = []
    for ds in equity_dataset_dirs:
        ds_root = Path(ds).expanduser().resolve()
        for mkt_raw in markets:
            mkt = mkt_raw.strip().upper()
            mkt_dir = ds_root / mkt
            if not mkt_dir.exists():
                continue
            uni_npz = mkt_dir / "matriz_entrenamiento" / f"universe_index_{mkt}.npz"
            eq_dates: list[str] | None = None
            if uni_npz.exists():
                with np.load(str(uni_npz), allow_pickle=False) as z:
                    if "session_dates" in z.files:
                        eq_dates = [str(x)[:10] for x in z["session_dates"].tolist()]
            out_path = mkt_dir / subdir_name / filename
            meta = export_crypto_macro_bridge_pre2024(
                crypto_daily_pre2024, out_path=out_path, equity_session_dates=eq_dates
            )
            results.append(
                {
                    **meta,
                    "dataset_name": ds_root.name,
                    "market": mkt,
                    "relpath": str(out_path.relative_to(ds_root)),
                }
            )
    return results


# ---------------------------------------------------------------------------
# 4. End-to-End Fail-Closed Builder (pre2024 + separate sealed 2024 holdout)
# ---------------------------------------------------------------------------


def _write_verified_split_parquet(
    tbl: pa.Table,
    path: Path,
    *,
    split: str,
    date_col: str = "bar_end_date",
) -> dict[str, Any]:
    """Write parquet and fail-closed verify 0 out-of-window rows."""
    if tbl.num_rows > 0:
        d_arr = tbl.column(date_col)
        if split == "pre2024":
            bad = int(pc.sum(pc.greater_equal(d_arr, PRE_2024_DATE)).as_py() or 0)
            if bad != 0:
                raise RuntimeError(f"2024 SEAL VIOLATION in {path.name}: {bad} post-2023 rows!")
        elif split == "holdout_2024":
            bad_lo = int(pc.sum(pc.less(d_arr, PRE_2024_DATE)).as_py() or 0)
            bad_hi = int(pc.sum(pc.greater_equal(d_arr, POST_2024_DATE)).as_py() or 0)
            if bad_lo != 0 or bad_hi != 0:
                raise RuntimeError(
                    f"2024 HOLDOUT WINDOW VIOLATION in {path.name}: lo={bad_lo}, hi={bad_hi}"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, str(path), compression="zstd")
    min_d = str(pc.min(tbl.column(date_col)).as_py()) if tbl.num_rows > 0 else None
    max_d = str(pc.max(tbl.column(date_col)).as_py()) if tbl.num_rows > 0 else None
    return dict(
        rows=int(tbl.num_rows),
        min_date=min_d,
        max_date=max_d,
        size_bytes=int(path.stat().st_size),
        sha256=_sha256_file(path),
    )


def build_crypto_24x7_datasets_v11(
    *,
    out_pre2024_dir: Path,
    out_holdout_2024_dir: Path,
    local_macro_dir: Path | None = None,
    symbols: Sequence[str] | None = None,
    universe_mode: str = "top20",
    max_symbols: int = -1,
    intraday_symbols: Sequence[str] | None = (
        "BTCUSDT",
        "ETHUSDT",
        "BNBUSDT",
        "SOLUSDT",
        "XRPUSDT",
    ),
    intraday_months_pre2024: Sequence[str] = ("2023-12",),
    intraday_months_2024: Sequence[str] = ("2024-01",),
    bridge_equity_dataset_dirs: Sequence[Path] = (),
    fetch_funding: bool = True,
    max_workers: int = 6,
    sleep_s: float = 0.02,
) -> dict[str, Any]:
    """Build isolated CRYPTO 24/7 pre2024 + sealed 2024 holdout datasets with all 10 TFs."""
    pre_root = Path(out_pre2024_dir).expanduser().resolve()
    h24_root = Path(out_holdout_2024_dir).expanduser().resolve()
    if pre_root == h24_root or pre_root in h24_root.parents or h24_root in pre_root.parents:
        raise RuntimeError("pre2024 and holdout_2024 directories must be strictly disjoint!")
    pre_root.mkdir(parents=True, exist_ok=True)
    h24_root.mkdir(parents=True, exist_ok=True)

    probes = probe_crypto_public_endpoints()
    catalog_summary: dict[str, Any] | None = None
    if symbols is not None:
        sym_list = [s.strip().upper() for s in symbols if s.strip()]
    elif universe_mode.strip().lower() == "all":
        cat = discover_all_crypto_usdt_pairs()
        catalog_summary = {k: v for k, v in cat.items() if k != "symbols"}
        sym_list = list(cat["symbols"])
    else:
        sym_list = list(CRYPTO_TOP20_SYMBOLS)

    if int(max_symbols) > 0:
        sym_list = sym_list[: int(max_symbols)]

    intra_syms = (
        [s.strip().upper() for s in intraday_symbols if s.strip()]
        if intraday_symbols is not None
        else list(sym_list)
    )

    # 1. Resumable concurrent daily OHLCV harvest (Yahoo pre-Binance 2014+ + Binance Spot)
    ckpt_daily = pre_root / "CRYPTO" / "_daily_harvest_progress.jsonl"
    ckpt_daily.parent.mkdir(parents=True, exist_ok=True)
    cached_daily: dict[str, list[dict[str, Any]]] = {}
    if ckpt_daily.exists():
        for line in ckpt_daily.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cached_daily[rec["symbol"]] = rec["rows"]

    missing_daily_syms = [s for s in sym_list if s not in cached_daily]

    def _harvest_one_daily(sym: str) -> tuple[str, list[dict[str, Any]]]:
        bin_rows = _fetch_binance_spot_daily(sym, sleep_s=sleep_s)
        earliest_bin = min((r["session_date"] for r in bin_rows), default=POST_2024_DATE)
        y_rows = _fetch_yahoo_pre_binance_daily(sym, before_date=earliest_bin)
        merged = sorted(y_rows + bin_rows, key=lambda r: r["session_date"])
        dedup: dict[str, dict[str, Any]] = {}
        for r in merged:
            dedup[r["session_date"]] = r
        return sym, [dedup[k] for k in sorted(dedup)]

    if missing_daily_syms:
        workers = max(1, min(int(max_workers), len(missing_daily_syms)))
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex,
            ckpt_daily.open("a", encoding="utf-8") as log_fh,
        ):
            for sym, ordered in ex.map(_harvest_one_daily, missing_daily_syms):
                cached_daily[sym] = ordered
                log_fh.write(json.dumps({"symbol": sym, "rows": ordered}) + "\n")
                log_fh.flush()

    daily_pre_rows: list[dict[str, Any]] = []
    daily_24_rows: list[dict[str, Any]] = []
    symbol_coverage: dict[str, dict[str, Any]] = {}
    for sym in sym_list:
        ordered = cached_daily.get(sym, [])
        pre_s = [r for r in ordered if r["bar_end_date"] < PRE_2024_DATE]
        h24_s = [r for r in ordered if PRE_2024_DATE <= r["bar_end_date"] < POST_2024_DATE]
        daily_pre_rows.extend(pre_s)
        daily_24_rows.extend(h24_s)
        symbol_coverage[sym] = dict(
            pre2024_days=len(pre_s),
            holdout_2024_days=len(h24_s),
            min_date=ordered[0]["session_date"] if ordered else None,
            max_date_pre2024=pre_s[-1]["session_date"] if pre_s else None,
            max_date_2024=h24_s[-1]["session_date"] if h24_s else None,
        )

    tbl_1d_pre = pa.Table.from_pylist(daily_pre_rows)
    tbl_1d_24 = pa.Table.from_pylist(daily_24_rows)

    pre_artifacts: dict[str, Any] = {}
    h24_artifacts: dict[str, Any] = {}
    pre_artifacts["1d"] = _write_verified_split_parquet(
        tbl_1d_pre,
        pre_root / "CRYPTO" / "precios_multiresolucion" / "1d" / "all_days.parquet",
        split="pre2024",
    )
    h24_artifacts["1d"] = _write_verified_split_parquet(
        tbl_1d_24,
        h24_root / "CRYPTO" / "precios_multiresolucion" / "1d" / "2024.parquet",
        split="holdout_2024",
    )

    # 2. Causal macro timeframes: 1w, 1mo, 1y (strictly within each split's seal)
    macro_pre = resample_daily_to_macro_tfs_causal(tbl_1d_pre, max_date_exclusive=PRE_2024_DATE)
    for tf, t_tbl in macro_pre.items():
        fname = {"1w": "all_weeks.parquet", "1mo": "all_months.parquet", "1y": "all_years.parquet"}[
            tf
        ]
        pre_artifacts[tf] = _write_verified_split_parquet(
            t_tbl, pre_root / "CRYPTO" / "precios_multiresolucion" / tf / fname, split="pre2024"
        )

    macro_24 = resample_daily_to_macro_tfs_causal(tbl_1d_24, max_date_exclusive=POST_2024_DATE)
    for tf, t_tbl in macro_24.items():
        h24_artifacts[tf] = _write_verified_split_parquet(
            t_tbl,
            h24_root / "CRYPTO" / "precios_multiresolucion" / tf / "2024.parquet",
            split="holdout_2024",
        )

    # 3. Real 1m Vision archives -> causally resampled into 1m, 5m, 15m, 30m, 1h, 4h
    for split_name, root_dir, months, cutoff_ms, art_map in (
        ("pre2024", pre_root, intraday_months_pre2024, PRE_2024_TS_MS - 1, pre_artifacts),
        ("holdout_2024", h24_root, intraday_months_2024, POST_2024_TS_MS - 1, h24_artifacts),
    ):
        pairs_1m = [(sym, ym) for sym in intra_syms for ym in months]
        rows_1m: list[dict[str, Any]] = []
        if pairs_1m:
            w1m = max(1, min(int(max_workers), len(pairs_1m)))

            def _fetch_1m_pair(
                pair: tuple[str, str], _sp: str = split_name
            ) -> list[dict[str, Any]]:
                chunk = _fetch_binance_vision_1m_month(pair[0], pair[1])
                if _sp == "pre2024":
                    return [r for r in chunk if r["bar_end_ts_ms"] < PRE_2024_TS_MS]
                return [r for r in chunk if PRE_2024_TS_MS <= r["bar_end_ts_ms"] < POST_2024_TS_MS]

            with concurrent.futures.ThreadPoolExecutor(max_workers=w1m) as ex:
                for chunk in ex.map(_fetch_1m_pair, pairs_1m):
                    rows_1m.extend(chunk)
        if rows_1m:
            tbl_1m = pa.Table.from_pylist(rows_1m)
            art_map["1m"] = _write_verified_split_parquet(
                tbl_1m,
                root_dir / "CRYPTO" / "precios_multiresolucion" / "1m" / "sample_real_1m.parquet",
                split=split_name,
            )
            for tf in ("5m", "15m", "30m", "1h", "4h"):
                t_res = resample_1m_bars_causal(tbl_1m, tf, max_bar_end_ts_ms=cutoff_ms)
                art_map[tf] = _write_verified_split_parquet(
                    t_res,
                    root_dir
                    / "CRYPTO"
                    / "precios_multiresolucion"
                    / tf
                    / f"sample_real_{tf}.parquet",
                    split=split_name,
                )

    # 4. Real Binance Futures 8h Funding Rates (2019..2023 pre2024 + 2024 holdout)
    if fetch_funding and sym_list:
        f_pre_rows: list[dict[str, Any]] = []
        f_24_rows: list[dict[str, Any]] = []
        wf = max(1, min(int(max_workers), len(sym_list)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=wf) as ex:
            for f_rows in ex.map(
                lambda s: _fetch_binance_futures_funding(s, sleep_s=sleep_s), sym_list
            ):
                f_pre_rows.extend(r for r in f_rows if r["session_date"] < PRE_2024_DATE)
                f_24_rows.extend(
                    r for r in f_rows if PRE_2024_DATE <= r["session_date"] < POST_2024_DATE
                )
        if f_pre_rows:
            pre_artifacts["funding_rate"] = _write_verified_split_parquet(
                pa.Table.from_pylist(f_pre_rows),
                pre_root / "CRYPTO" / "derivados" / "funding_rate_pre2024.parquet",
                split="pre2024",
                date_col="session_date",
            )
        if f_24_rows:
            h24_artifacts["funding_rate"] = _write_verified_split_parquet(
                pa.Table.from_pylist(f_24_rows),
                h24_root / "CRYPTO" / "derivados" / "funding_rate_2024.parquet",
                split="holdout_2024",
                date_col="session_date",
            )

    # 5. Strictly lagged local macro context (FRED/GPR/EPU)
    if local_macro_dir is not None:
        m_pre = _build_lagged_macro_context(
            local_macro_dir, min_date="2014-09-17", max_date_exclusive=PRE_2024_DATE
        )
        if m_pre is not None:
            pre_artifacts["macro_context"] = _write_verified_split_parquet(
                m_pre,
                pre_root / "CRYPTO" / "macro_contexto" / "macro_lagged_pre2024.parquet",
                split="pre2024",
                date_col="session_date",
            )
        m_24 = _build_lagged_macro_context(
            local_macro_dir, min_date=PRE_2024_DATE, max_date_exclusive=POST_2024_DATE
        )
        if m_24 is not None:
            h24_artifacts["macro_context"] = _write_verified_split_parquet(
                m_24,
                h24_root / "CRYPTO" / "macro_contexto" / "macro_lagged_2024.parquet",
                split="holdout_2024",
                date_col="session_date",
            )

    # 6. Export strictly causal 24/7 weekend crypto macro bridge for US & CN (<2024, FM-8!)
    bridge_meta = export_crypto_macro_bridge_pre2024(
        tbl_1d_pre,
        out_path=pre_root
        / "CRYPTO"
        / "macro_contexto"
        / "crypto_24x7_macro_bridge_pre2024.parquet",
    )
    equity_bridges = materialize_crypto_macro_bridge_in_equity_datasets(
        tbl_1d_pre, bridge_equity_dataset_dirs
    )

    pre_manifest = dict(
        schema_version="crypto_24x7_master_v11_2",
        market="CRYPTO",
        fm8_isolated=True,
        periods_per_year=365.0,
        split="pre2024_dev_and_pretrain",
        strict_max_date_exclusive=PRE_2024_DATE,
        post_2023_rows=0,
        synthetic_data_pct=0.0,
        universe_mode=universe_mode,
        discovered_exchange_catalog=catalog_summary,
        timeframes_10=list(CRYPTO_TIMEFRAMES_10),
        endpoints_probed=probes,
        symbols=sym_list,
        intraday_symbols=intra_syms,
        intraday_months_packaged=list(intraday_months_pre2024),
        symbol_coverage=symbol_coverage,
        artifacts=pre_artifacts,
        crypto_macro_bridge_us_cn=bridge_meta,
        equity_dataset_bridges_materialized=equity_bridges,
        built_utc=datetime.datetime.now(tz=datetime.UTC).isoformat(),
    )
    h24_manifest = dict(
        schema_version="crypto_24x7_holdout_2024_v11_2",
        market="CRYPTO",
        fm8_isolated=True,
        periods_per_year=365.0,
        split="sealed_holdout_2024",
        strict_window=[PRE_2024_DATE, END_2024_DATE],
        sealed_holdout_only=True,
        synthetic_data_pct=0.0,
        universe_mode=universe_mode,
        discovered_exchange_catalog=catalog_summary,
        timeframes_10=list(CRYPTO_TIMEFRAMES_10),
        endpoints_probed=probes,
        symbols=sym_list,
        intraday_symbols=intra_syms,
        intraday_months_packaged=list(intraday_months_2024),
        artifacts=h24_artifacts,
        built_utc=datetime.datetime.now(tz=datetime.UTC).isoformat(),
    )

    (pre_root / "CRYPTO_MANIFEST.json").write_text(
        json.dumps(pre_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (h24_root / "CRYPTO_MANIFEST.json").write_text(
        json.dumps(h24_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return dict(pre2024=pre_manifest, holdout_2024=h24_manifest)

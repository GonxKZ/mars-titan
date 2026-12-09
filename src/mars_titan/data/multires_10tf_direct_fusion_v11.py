"""All-10-Timeframe Ultra-Granular Causal Direct Multi-Resolution Fusion (Wave-11).

Preserves maximum intraday & multi-scale market-microstructure detail ("sin resumir
apenas") across ALL 10 timeframes (``1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 1mo, 1y``)
for both Dataset A (2000-2023) and Dataset B (1926-2023):
  1. ``build_weekly_1w_parquets_pre2024(...)``: Real ISO-week ``1w`` Parquet builder
     from real ``1d`` / continuous daily Parquets (strictly ``< 2024-01-01``, ``0``
     post-2023 rows, ``0%`` synthetic).
  2. ``Causal10TimeframeTensorBuilder``: Strictly causal extractor enforcing
     ``bar_end_date <= session_date`` on every bar (never peeking into an unfinished
     weekly/monthly/yearly bar), producing:
       - ``tf_features [N, 10, 16]`` + ``observed_mask [N, 10]`` with institutional
         microstructure estimators: log-return, realized vol, Parkinson vol,
         Garman-Klass vol, Rogers-Satchell/Yang-Zhang vol, Amihud illiquidity,
         Corwin-Schultz/Roll effective spread, signed Barndorff-Nielsen-Shephard
         jump-vs-continuous ratio, realized bipower continuous vol, VPIN signed
         volume-imbalance orderflow toxicity, VWAP-close imbalance, Lo-MacKinlay
         variance ratio / Hurst exponent, downside semi-variance, causal trailing
         drawdown pressure, bar completeness / noise entropy, and cross-scale
         coherence (``0%`` synthetic fill when pre-1992 intraday is absent).
       - ``traj_features [N, S_traj, 6]`` + ``traj_mask [N, S_traj]`` preserving
         sequential intra-session trajectory sub-bars (``13`` slices for ``US``,
         ``8`` slices for ``CN`` from real ``30m/15m/5m/1m`` bars).
  3. ``MultiScale10TFFusionAdapter(nn.Module)``: Strict IEEE ``FP32`` (``FP64``-gradcheck
     safe), ``0`` host/``cuSOLVER`` syncs, ``0`` Dynamo graph breaks, ``O(N)`` in
     universe size ``N``, noise-precision-gated cross-scale attention fusing:
       - ``[N, 10, 16]`` 10-timeframe microstructure tensor,
       - ``[N, S_traj, 6]`` sequential intra-session sub-bar trajectory, and
       - optional ``[N, 14]`` causal ``QuantMind`` news/factor enrichment tensor
     directly into latent ``D`` for all 5 families (``F1..F5`` + ``3MEM``).

All dataset paths are provided strictly via CLI / function arguments (zero hardcoded paths).
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "FEATURES_PER_TF_10",
    "INTRADAY_TIMEFRAMES",
    "MACRO_AGG_TIMEFRAMES",
    "PRE_2024_DATE",
    "QUANTMIND_DIM_DEFAULT",
    "TIMEFRAMES_10",
    "TRAJ_FEATURES_6",
    "Causal10TimeframeTensorBuilder",
    "MultiScale10TFConfig",
    "MultiScale10TFFusionAdapter",
    "build_weekly_1w_parquets_pre2024",
]

TIMEFRAMES_10: tuple[str, ...] = (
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
INTRADAY_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h", "4h")
MACRO_AGG_TIMEFRAMES: tuple[str, ...] = ("1w", "1mo", "1y")
TF_TO_IDX: dict[str, int] = {tf: idx for idx, tf in enumerate(TIMEFRAMES_10)}

FEATURES_PER_TF_10: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "parkinson_vol",
    "garman_klass_vol",
    "rogers_satchell_yz_vol",
    "amihud_illiquidity",
    "corwin_schultz_roll_spread",
    "signed_jump_bipower_ratio",
    "bipower_continuous_vol",
    "vpin_orderflow_toxicity",
    "vwap_close_imbalance",
    "lo_mackinlay_vr_hurst",
    "downside_semivar_pressure",
    "trailing_drawdown_pressure",
    "bar_completeness_entropy",
    "cross_scale_coherence",
)
JUMP_NOISE_CHANNEL_IDX: int = 7
ENTROPY_CHANNEL_IDX: int = 14

TRAJ_FEATURES_6: tuple[str, ...] = (
    "slice_log_ret",
    "slice_hl_range",
    "slice_vwap_spread",
    "slice_log_vol_share",
    "slice_vpin_imbalance",
    "slice_jump_ratio",
)
QUANTMIND_DIM_DEFAULT: int = 14

EXPECTED_BARS_PER_TF: dict[str, float] = {
    "1m": 390.0,
    "5m": 78.0,
    "15m": 26.0,
    "30m": 13.0,
    "1h": 7.0,
    "4h": 2.0,
    "1d": 1.0,
    "1w": 5.0,
    "1mo": 21.0,
    "1y": 252.0,
}

PRE_2024_DATE: str = "2024-01-01"
_GK_COEF: float = 2.0 * math.log(2.0) - 1.0
_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_CS_DENOM: float = 3.0 - 2.0 * math.sqrt(2.0)
_CS_SQRT2: float = math.sqrt(2.0)
_HALF_PI: float = 0.5 * math.pi


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Real Weekly (1w) Parquet Builder (Strictly < 2024-01-01, 0% Synthetic)
# ---------------------------------------------------------------------------


def _resolve_daily_source_sql(px_dir: Path) -> tuple[str, bool, str]:
    """Return ``(duckdb_from_expr, has_intraday_cols, source_label)`` for real 1d bars."""
    cont_files = sorted(px_dir.glob("diario_continuo_*.parquet"))
    if cont_files:
        src = cont_files[0]
        return f"read_parquet('{src.as_posix()}')", False, src.name
    d1_dir = px_dir / "1d"
    d1_files = sorted(
        p for p in d1_dir.glob("*.parquet") if p.stem.isdigit() and int(p.stem) < 2024
    )
    if not d1_files:
        raise FileNotFoundError(f"No pre-2024 daily parquet files found under {px_dir}")
    file_list_sql = "[" + ", ".join(f"'{p.as_posix()}'" for p in d1_files) + "]"
    return f"read_parquet({file_list_sql})", True, f"1d/{len(d1_files)}_annual_parquets"


def build_weekly_1w_parquets_pre2024(
    dataset_dir: Path,
    *,
    markets: Sequence[str] = ("US", "CN"),
    out_filename: str = "all_weeks.parquet",
) -> dict[str, Any]:
    """Build real ISO-week ``1w`` Parquets from real pre-2024 daily bars via DuckDB.

    Enforces strictly ``session_date < '2024-01-01'``, exact observed ``last_date`` /
    ``bar_end_date`` (never synthetic future weekends), and post-write PyArrow seal
    verification proving ``0`` post-2023 rows.
    """
    ds_root = Path(dataset_dir).expanduser().resolve()
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4")
    results: dict[str, Any] = {}

    try:
        for mkt_raw in markets:
            mkt = mkt_raw.strip().upper()
            px_dir = ds_root / mkt / "precios_multiresolucion"
            if not px_dir.exists():
                raise FileNotFoundError(f"Missing precios_multiresolucion directory: {px_dir}")

            from_expr, has_intra, src_label = _resolve_daily_source_sql(px_dir)
            out_dir = px_dir / "1w"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / out_filename

            intra_days_expr = (
                "SUM(CASE WHEN COALESCE(has_intraday, FALSE) THEN 1 ELSE 0 END)"
                if has_intra
                else "CAST(0 AS BIGINT)"
            )
            rv5m_expr = "AVG(rv_5m)" if has_intra else "CAST(NULL AS DOUBLE)"
            intra_select = (
                "COALESCE(has_intraday, FALSE) AS has_intraday, CAST(rv_5m AS DOUBLE) AS rv_5m,"
                if has_intra
                else ""
            )

            sql = f"""
            WITH raw_daily AS (
                SELECT
                    CAST(ticker AS VARCHAR) AS ticker,
                    SUBSTR(CAST(session_date AS VARCHAR), 1, 10) AS session_date,
                    CAST(COALESCE(open, close) AS DOUBLE) AS o,
                    CAST(COALESCE(high, close) AS DOUBLE) AS h,
                    CAST(COALESCE(low, close) AS DOUBLE) AS l,
                    CAST(close AS DOUBLE) AS c,
                    CAST(COALESCE(volume, 0.0) AS DOUBLE) AS vol,
                    {intra_select}
                    strftime(
                        CAST(SUBSTR(CAST(session_date AS VARCHAR), 1, 10) AS DATE),
                        '%G-W%V'
                    ) AS iso_year_week
                FROM {from_expr}
                WHERE SUBSTR(CAST(session_date AS VARCHAR), 1, 10) < '{PRE_2024_DATE}'
                  AND close IS NOT NULL
                  AND isfinite(close)
                  AND close > 0.0
                  AND ticker IS NOT NULL
            ),
            daily_rets AS (
                SELECT
                    *,
                    LN(
                        c / NULLIF(
                            LAG(c) OVER (PARTITION BY ticker ORDER BY session_date), 0.0
                        )
                    ) AS lr_1d
                FROM raw_daily
            ),
            daily_bv AS (
                SELECT
                    *,
                    ABS(lr_1d) * ABS(
                        LAG(lr_1d) OVER (
                            PARTITION BY ticker, iso_year_week ORDER BY session_date
                        )
                    ) AS bp_term
                FROM daily_rets
            )
            SELECT
                ticker,
                iso_year_week,
                MIN(session_date) AS first_date,
                MAX(session_date) AS last_date,
                MAX(session_date) AS bar_end_date,
                ARG_MIN(o, session_date) AS open,
                MAX(h) AS high,
                MIN(l) AS low,
                ARG_MAX(c, session_date) AS close,
                SUM(vol) AS volume,
                COUNT(*)::BIGINT AS n_trading_days,
                COALESCE(STDDEV_SAMP(lr_1d), 0.0) AS realized_vol_daily,
                COALESCE(SUM(lr_1d * lr_1d), 0.0) AS realized_var_daily,
                COALESCE({_HALF_PI} * SUM(bp_term), 0.0) AS bipower_var_daily,
                {intra_days_expr}::BIGINT AS intraday_days,
                {rv5m_expr} AS mean_rv_5m,
                (ARG_MAX(c, session_date) / NULLIF(ARG_MIN(o, session_date), 0.0)) - 1.0
                    AS period_return,
                100.0 * ({intra_days_expr}::DOUBLE / GREATEST(COUNT(*)::DOUBLE, 1.0))
                    AS intraday_coverage_pct,
                FALSE AS is_post_2023_extension
            FROM daily_bv
            GROUP BY ticker, iso_year_week
            HAVING MAX(session_date) < '{PRE_2024_DATE}'
            ORDER BY ticker, last_date
            """
            tmp_path = out_dir / f".{out_filename}.tmp"
            con.execute(
                f"COPY ({sql}) TO '{tmp_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            tmp_path.replace(out_path)

            # Fail-closed post-write Arrow audit: prove 0 post-2023 rows
            pf = pq.ParquetFile(str(out_path))
            tbl_dates = pf.read(columns=["first_date", "last_date", "bar_end_date", "ticker"])
            last_arr = tbl_dates.column("last_date")
            bend_arr = tbl_dates.column("bar_end_date")
            post23_last = int(pc.sum(pc.greater_equal(last_arr, PRE_2024_DATE)).as_py() or 0)
            post23_bend = int(pc.sum(pc.greater_equal(bend_arr, PRE_2024_DATE)).as_py() or 0)
            if post23_last != 0 or post23_bend != 0:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"2024 SEAL VIOLATION in {out_path.name}: post23_last={post23_last}, "
                    f"post23_bend={post23_bend}"
                )
            min_d = str(pc.min(tbl_dates.column("first_date")).as_py())
            max_d = str(pc.max(last_arr).as_py())
            n_tickers = int(pc.count_distinct(tbl_dates.column("ticker")).as_py())

            results[mkt] = dict(
                source=src_label,
                relpath=str(out_path.relative_to(ds_root)),
                n_rows=int(pf.metadata.num_rows),
                n_tickers=n_tickers,
                min_date=min_d,
                max_date=max_d,
                post_2023_rows=0,
                size_bytes=int(out_path.stat().st_size),
                sha256=_sha256_file(out_path),
            )
    finally:
        con.close()

    return dict(dataset_name=ds_root.name, markets=results)


# ---------------------------------------------------------------------------
# 2. Ultra-Granular Institutional Microstructure & 10-TF Trajectory Builder
# ---------------------------------------------------------------------------


def _safe_clip(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < lo:
        return lo
    if x > hi:
        return hi
    return float(x)


def _corwin_schultz_spread_from_series(highs: np.ndarray, lows: np.ndarray) -> float:
    """Two-bar Corwin-Schultz (2012) high-low effective bid-ask spread estimator."""
    n = len(highs)
    if n < 2:
        return 0.0
    eps = 1e-8
    h = np.maximum(highs, eps)
    lo = np.maximum(np.minimum(lows, h), eps)
    ln_hl_sq = np.log(h / lo) ** 2
    beta = ln_hl_sq[:-1] + ln_hl_sq[1:]
    h2 = np.maximum(h[:-1], h[1:])
    l2 = np.minimum(lo[:-1], lo[1:])
    gamma = np.log(h2 / np.maximum(l2, eps)) ** 2
    alpha = (np.sqrt(np.maximum(2.0 * beta, 0.0)) - np.sqrt(np.maximum(beta, 0.0))) / _CS_DENOM
    alpha = alpha - np.sqrt(np.maximum(gamma / _CS_DENOM, 0.0))
    alpha = np.clip(alpha, 0.0, 2.0)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return _safe_clip(float(np.mean(spread)), 0.0, 1.0)


def _roll_spread_from_returns(log_rets: np.ndarray) -> float:
    """Roll (1984) effective spread estimator: 2 * sqrt(max(-Cov(r_t, r_{t-1}), 0))."""
    if len(log_rets) < 3:
        return 0.0
    r0 = log_rets[:-1] - float(np.mean(log_rets[:-1]))
    r1 = log_rets[1:] - float(np.mean(log_rets[1:]))
    cov1 = float(np.mean(r0 * r1))
    return _safe_clip(2.0 * math.sqrt(max(-cov1, 0.0)), 0.0, 1.0)


def _lo_mackinlay_vr_centered(log_rets: np.ndarray) -> float:
    """Centered Lo-MacKinlay variance ratio VR(q) - 1 (positive=trend, negative=mean-rev)."""
    m = len(log_rets)
    if m < 4:
        return 0.0
    q = min(4, max(2, m // 2))
    v1 = float(np.var(log_rets))
    if v1 <= 1e-12:
        return 0.0
    # Non-overlapping / sliding q-period sum variance
    cs = np.concatenate(([0.0], np.cumsum(log_rets)))
    rq = cs[q:] - cs[:-q]
    if len(rq) < 2:
        return 0.0
    vq = float(np.var(rq))
    vr = vq / (float(q) * v1 + 1e-12)
    return _safe_clip(vr - 1.0, -1.0, 2.0)


def _shannon_return_entropy(log_rets: np.ndarray) -> float:
    """Normalized 5-bin return entropy in [0, 1] measuring sub-bar noise dispersion."""
    if len(log_rets) < 3:
        return 0.5
    sd = float(np.std(log_rets))
    if sd <= 1e-12:
        return 0.0
    z = log_rets / sd
    edges = np.array([-1e9, -1.5, -0.4, 0.4, 1.5, 1e9], dtype=np.float64)
    counts, _ = np.histogram(z, bins=edges)
    probs = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
    nz = probs[probs > 0.0]
    ent = -float(np.sum(nz * np.log(nz)))
    return _safe_clip(ent / math.log(5.0), 0.0, 1.0)


def _compute_microstructure_16(
    *,
    tf: str,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    volume: float,
    rv: float,
    bipower_var: float | None,
    realized_var: float | None,
    vwap: float | None,
    n_bars: float,
    cs_roll_spread: float | None = None,
    vpin_val: float | None = None,
    vr_hurst: float | None = None,
    downside_sv: float | None = None,
    trailing_dd: float | None = None,
    sub_entropy: float | None = None,
    yz_vol_override: float | None = None,
) -> np.ndarray:
    """Compute 15 scale-local institutional microstructure features (slot 15 filled cross-scale)."""
    eps = 1e-8
    o = max(open_p if math.isfinite(open_p) and open_p > 0.0 else close_p, eps)
    c = max(close_p if math.isfinite(close_p) and close_p > 0.0 else o, eps)
    h = max(high_p if math.isfinite(high_p) and high_p > 0.0 else max(o, c), o, c)
    lo = max(min(low_p if math.isfinite(low_p) and low_p > 0.0 else min(o, c), o, c), eps)
    v = max(volume if math.isfinite(volume) and volume > 0.0 else 0.0, 0.0)

    log_ret = _safe_clip(math.log(c / o), -5.0, 5.0)
    hl_log = math.log(h / lo)
    co_log = math.log(c / o)

    # 1-4: Multi-estimator volatilities (Realized, Parkinson, Garman-Klass, Rogers-Satchell / YZ)
    park_vol = _safe_clip(math.sqrt(max((hl_log * hl_log) / _PARKINSON_DENOM, 0.0)), 0.0, 5.0)
    gk_var = max(0.5 * hl_log * hl_log - _GK_COEF * co_log * co_log, 0.0)
    gk_vol = _safe_clip(math.sqrt(gk_var), 0.0, 5.0)
    rs_var = max(math.log(h / c) * math.log(h / o) + math.log(lo / c) * math.log(lo / o), 0.0)
    rs_yz_vol = _safe_clip(
        yz_vol_override
        if (yz_vol_override is not None and math.isfinite(yz_vol_override))
        else math.sqrt(rs_var),
        0.0,
        5.0,
    )
    rv_clean = _safe_clip(rv if (math.isfinite(rv) and rv >= 0.0) else gk_vol, 0.0, 5.0)

    # 5: Amihud illiquidity log1p(|r| / dollar_vol * 1e6)
    dollar_vol = max(c * v, 1.0)
    amihud = _safe_clip(math.log1p(abs(log_ret) * 1.0e6 / dollar_vol), 0.0, 12.0)

    # 6: Corwin-Schultz / Roll effective bid-ask spread
    spread_est = (
        _safe_clip(cs_roll_spread, 0.0, 1.0)
        if (cs_roll_spread is not None and math.isfinite(cs_roll_spread))
        else _safe_clip(hl_log * 0.25, 0.0, 1.0)
    )

    # 7-8: Signed BNS jump-vs-continuous ratio & continuous bipower vol
    ret_sign = 1.0 if log_ret >= 0.0 else -1.0
    if (
        realized_var is not None
        and bipower_var is not None
        and math.isfinite(realized_var)
        and math.isfinite(bipower_var)
        and realized_var > 1e-12
    ):
        j_mag = _safe_clip((realized_var - bipower_var) / (realized_var + 1e-12), 0.0, 1.0)
        bv_vol = _safe_clip(math.sqrt(max(bipower_var, 0.0)), 0.0, 5.0)
    else:
        j_mag = _safe_clip(1.0 - abs(co_log) / max(hl_log, 1e-6), 0.0, 1.0)
        bv_vol = _safe_clip(rv_clean * math.sqrt(max(1.0 - j_mag, 0.0)), 0.0, 5.0)
    signed_jump = ret_sign * j_mag

    # 9-10: VPIN orderflow toxicity & VWAP-close imbalance
    span = max(h - lo, eps * c)
    clv = ((c - lo) - (h - c)) / span
    vpin_clean = (
        _safe_clip(vpin_val, 0.0, 1.0)
        if (vpin_val is not None and math.isfinite(vpin_val))
        else _safe_clip(abs(clv), 0.0, 1.0)
    )
    if vwap is not None and math.isfinite(vwap) and vwap > 0.0:
        vwap_imb = _safe_clip((c - vwap) / span, -2.0, 2.0)
    else:
        vwap_imb = _safe_clip(clv * math.tanh(math.log1p(v) * 0.1), -2.0, 2.0)

    # 11: Lo-MacKinlay VR / Hurst indicator
    vr_clean = (
        _safe_clip(vr_hurst, -1.0, 2.0)
        if (vr_hurst is not None and math.isfinite(vr_hurst))
        else 0.0
    )

    # 12-13: Downside semi-variance & causal trailing drawdown pressure
    dsv_clean = (
        _safe_clip(downside_sv, 0.0, 5.0)
        if (downside_sv is not None and math.isfinite(downside_sv))
        else _safe_clip(max(-log_ret, 0.0), 0.0, 5.0)
    )
    dd_clean = (
        _safe_clip(trailing_dd, 0.0, 1.0)
        if (trailing_dd is not None and math.isfinite(trailing_dd))
        else _safe_clip((h - c) / max(h, eps), 0.0, 1.0)
    )

    # 14: Bar completeness & noise entropy blend
    exp_bars = EXPECTED_BARS_PER_TF.get(tf, 1.0)
    nb = max(n_bars if math.isfinite(n_bars) and n_bars > 0.0 else 1.0, 1.0)
    comp = _safe_clip(math.log1p(nb) / max(math.log1p(exp_bars), 1e-6), 0.0, 1.0)
    comp_ent = (
        _safe_clip(0.5 * comp + 0.5 * sub_entropy, 0.0, 1.0)
        if (sub_entropy is not None and math.isfinite(sub_entropy))
        else comp
    )

    return np.array(
        [
            log_ret,
            rv_clean,
            park_vol,
            gk_vol,
            rs_yz_vol,
            amihud,
            spread_est,
            signed_jump,
            bv_vol,
            vpin_clean,
            vwap_imb,
            vr_clean,
            dsv_clean,
            dd_clean,
            comp_ent,
            0.0,  # slot 15: cross_scale_coherence filled after all 10 scales are assembled
        ],
        dtype=np.float32,
    )


def _aggregate_intraday_session_bars(tf: str, bars: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Aggregate sorted intraday bars within one session into 16 institutional features."""
    valid = [b for b in bars if b.get("close") is not None and float(b["close"]) > 0.0]
    if not valid:
        return np.zeros(len(FEATURES_PER_TF_10), dtype=np.float32)

    opens = np.array([float(b.get("open") or b["close"]) for b in valid], dtype=np.float64)
    highs = np.array([float(b.get("high") or b["close"]) for b in valid], dtype=np.float64)
    lows = np.array([float(b.get("low") or b["close"]) for b in valid], dtype=np.float64)
    closes = np.array([float(b["close"]) for b in valid], dtype=np.float64)
    vols = np.array([max(float(b.get("volume") or 0.0), 0.0) for b in valid], dtype=np.float64)

    tot_vol = float(np.sum(vols))
    vwap_px = np.array(
        [
            float(b["vwap"])
            if (
                b.get("vwap") is not None
                and math.isfinite(float(b["vwap"]))
                and float(b["vwap"]) > 0
            )
            else float(b["close"])
            for b in valid
        ],
        dtype=np.float64,
    )
    w_v = np.maximum(vols, 1.0)
    sess_vwap = float(np.sum(vwap_px * w_v) / max(float(np.sum(w_v)), 1e-8))

    # Sub-bar log returns & Yang-Zhang / Rogers-Satchell volatility
    bar_co = np.log(np.maximum(closes, 1e-8) / np.maximum(opens, 1e-8))
    if len(closes) >= 2:
        log_rets = np.log(np.maximum(closes[1:], 1e-8) / np.maximum(closes[:-1], 1e-8))
        rv_var = float(np.sum(log_rets * log_rets))
        bv_var = (
            float(_HALF_PI * np.sum(np.abs(log_rets[1:]) * np.abs(log_rets[:-1])))
            if len(log_rets) >= 2
            else rv_var
        )
        rv = math.sqrt(max(rv_var, 0.0))
        dsv = math.sqrt(float(np.mean(np.minimum(log_rets, 0.0) ** 2)))
        cs_sp = _corwin_schultz_spread_from_series(highs, lows)
        roll_sp = _roll_spread_from_returns(log_rets)
        spread = 0.5 * (cs_sp + roll_sp) if roll_sp > 0.0 else cs_sp
        vr = _lo_mackinlay_vr_centered(log_rets)
        ent = _shannon_return_entropy(log_rets)
        # Yang-Zhang multi-bar estimator combining gap + open-to-close + Rogers-Satchell
        gaps = np.log(np.maximum(opens[1:], 1e-8) / np.maximum(closes[:-1], 1e-8))
        h_s = np.maximum(highs, np.maximum(opens, closes))
        l_s = np.maximum(np.minimum(lows, np.minimum(opens, closes)), 1e-8)
        rs_bars = np.maximum(
            np.log(h_s / np.maximum(closes, 1e-8)) * np.log(h_s / np.maximum(opens, 1e-8))
            + np.log(l_s / np.maximum(closes, 1e-8)) * np.log(l_s / np.maximum(opens, 1e-8)),
            0.0,
        )
        k_yz = 0.34 / (1.34 + float(len(closes) + 1) / max(float(len(closes) - 1), 1.0))
        yz_var = (
            float(np.var(gaps))
            + k_yz * float(np.var(bar_co))
            + (1.0 - k_yz) * float(np.mean(rs_bars))
        )
        yz_vol = math.sqrt(max(yz_var * float(len(closes)), 0.0))
    else:
        rv_var = None
        bv_var = None
        rv = float("nan")
        dsv = max(-float(bar_co[0]), 0.0)
        spread = None
        vr = 0.0
        ent = 0.5
        yz_vol = None

    # VPIN-style signed volume-imbalance orderflow toxicity across sub-bars
    bar_span = np.maximum(highs - lows, 1e-8 * closes)
    bar_clv = np.clip(((closes - lows) - (highs - closes)) / bar_span, -1.0, 1.0)
    signed_vol_imbalance = float(np.sum(np.abs(bar_clv) * vols)) / max(tot_vol, 1e-8)

    # Causal peak-to-close trailing drawdown within the session
    run_peak = float(np.max(highs))
    trailing_dd = max((run_peak - float(closes[-1])) / max(run_peak, 1e-8), 0.0)

    return _compute_microstructure_16(
        tf=tf,
        open_p=float(opens[0]),
        high_p=float(np.max(highs)),
        low_p=float(np.min(lows)),
        close_p=float(closes[-1]),
        volume=tot_vol,
        rv=rv,
        bipower_var=bv_var,
        realized_var=rv_var,
        vwap=sess_vwap,
        n_bars=float(len(valid)),
        cs_roll_spread=spread,
        vpin_val=signed_vol_imbalance,
        vr_hurst=vr,
        downside_sv=dsv,
        trailing_dd=trailing_dd,
        sub_entropy=ent,
        yz_vol_override=yz_vol,
    )


def _build_session_trajectory_slices(
    bars: Sequence[Mapping[str, Any]],
    n_slices: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition sorted intra-session sub-bars into ``n_slices`` sequential trajectory tokens.

    Preserves intra-session shape without coarse averaging:
      - ``13`` sequential 30m slices for ``US``; ``8`` sequential 30m slices for ``CN``.
      - Empty slices keep ``traj_mask[s] = 0.0`` and ``traj[s, :] = 0.0`` (0% synthetic fill).
    """
    traj = np.zeros((n_slices, len(TRAJ_FEATURES_6)), dtype=np.float32)
    tmask = np.zeros(n_slices, dtype=np.float32)
    valid = [b for b in bars if b.get("close") is not None and float(b["close"]) > 0.0]
    if not valid or n_slices <= 0:
        return traj, tmask

    tot_vol = max(sum(max(float(b.get("volume") or 0.0), 0.0) for b in valid), 1e-8)
    m = len(valid)
    # Assign bars chronologically into n_slices buckets (exact 1:1 when m == n_slices!)
    buckets: list[list[Mapping[str, Any]]] = [[] for _ in range(n_slices)]
    for pos, bar in enumerate(valid):
        b_idx = min(n_slices - 1, int(pos * n_slices // m))
        buckets[b_idx].append(bar)

    for s_i, sl in enumerate(buckets):
        if not sl:
            continue
        opens = [float(b.get("open") or b["close"]) for b in sl]
        highs = [float(b.get("high") or b["close"]) for b in sl]
        lows = [float(b.get("low") or b["close"]) for b in sl]
        closes = [float(b["close"]) for b in sl]
        vols = [max(float(b.get("volume") or 0.0), 0.0) for b in sl]
        o, c = max(opens[0], 1e-8), max(closes[-1], 1e-8)
        h, lo = max(max(highs), o, c), max(min(min(lows), o, c), 1e-8)
        span = max(h - lo, 1e-8 * c)
        s_vol = sum(vols)

        v_num = sum(
            (
                float(b["vwap"])
                if (
                    b.get("vwap") is not None
                    and math.isfinite(float(b["vwap"]))
                    and float(b["vwap"]) > 0
                )
                else float(b["close"])
            )
            * max(v_i, 1.0)
            for b, v_i in zip(sl, vols, strict=True)
        )
        v_den = max(sum(max(v_i, 1.0) for v_i in vols), 1e-8)
        s_vwap = v_num / v_den

        sl_ret = _safe_clip(math.log(c / o), -3.0, 3.0)
        sl_hl = _safe_clip(math.log(h / lo), 0.0, 3.0)
        sl_vwap = _safe_clip((c - s_vwap) / span, -2.0, 2.0)
        sl_vshare = _safe_clip(math.log1p(s_vol / tot_vol * float(n_slices)), 0.0, 4.0)
        sl_clv = ((c - lo) - (h - c)) / span
        sl_vpin = _safe_clip(sl_clv * (s_vol / tot_vol), -1.0, 1.0)
        sl_jump = _safe_clip(1.0 - abs(sl_ret) / max(sl_hl, 1e-6), 0.0, 1.0)

        traj[s_i, :] = [sl_ret, sl_hl, sl_vwap, sl_vshare, sl_vpin, sl_jump]
        tmask[s_i] = 1.0

    return traj, tmask


class Causal10TimeframeTensorBuilder:
    """Strictly causal 10-timeframe + intra-session trajectory tensor extractor.

    Guarantees:
      - Exact 10 timeframes ``TIMEFRAMES_10 = (1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 1mo, 1y)``.
      - 16 institutional market-microstructure features per timeframe (`[N, 10, 16]`).
      - Sequential intra-session trajectory slices (`13` for US, `8` for CN: `[N, S_traj, 6]`).
      - Strict ``bar_end_date <= session_date`` on every bar (zero lookahead into
        unfinished ``1w``, ``1mo``, ``1y`` bars).
      - ``0%`` synthetic fill: unobserved pre-1992 intraday sets mask=0 and features=0.
    """

    def __init__(
        self,
        *,
        strict_pre_2024: bool = True,
        market: str = "US",
        n_traj_slices: int | None = None,
    ) -> None:
        self.strict_pre_2024 = bool(strict_pre_2024)
        self.market = "CN" if market.strip().upper() == "CN" else "US"
        self.n_traj_slices = (
            int(n_traj_slices) if n_traj_slices is not None else (8 if self.market == "CN" else 13)
        )

    @staticmethod
    def _bar_end_iso(rec: Mapping[str, Any]) -> str:
        raw = rec.get("bar_end_date") or rec.get("last_date") or rec.get("session_date") or ""
        return str(raw)[:10]

    def build_session_tensor_from_records(
        self,
        *,
        tickers: Sequence[str],
        session_date: str,
        bars_by_tf: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Build ``(features [N, 10, 16], obs_mask [N, 10], meta_with_traj)`` for a session."""
        s_date = str(session_date)[:10]
        if self.strict_pre_2024 and s_date >= PRE_2024_DATE:
            raise ValueError(f"2024 SEAL VIOLATION: session_date={s_date!r} >= {PRE_2024_DATE!r}")
        n_assets = len(tickers)
        tkr_to_idx = {str(t): i for i, t in enumerate(tickers)}
        feats = np.zeros((n_assets, len(TIMEFRAMES_10), len(FEATURES_PER_TF_10)), dtype=np.float32)
        obs = np.zeros((n_assets, len(TIMEFRAMES_10)), dtype=np.float32)
        traj_feats = np.zeros(
            (n_assets, self.n_traj_slices, len(TRAJ_FEATURES_6)), dtype=np.float32
        )
        traj_mask = np.zeros((n_assets, self.n_traj_slices), dtype=np.float32)
        grouped_intraday_by_tf: dict[str, dict[int, list[Mapping[str, Any]]]] = {}

        for tf_idx, tf in enumerate(TIMEFRAMES_10):
            tf_recs = bars_by_tf.get(tf)
            if not tf_recs:
                continue

            if tf in INTRADAY_TIMEFRAMES:
                grouped: dict[int, list[Mapping[str, Any]]] = {}
                for rec in tf_recs:
                    t_i = tkr_to_idx.get(str(rec.get("ticker", "")))
                    if t_i is None:
                        continue
                    b_end = self._bar_end_iso(rec)
                    b_sess = str(rec.get("session_date") or b_end)[:10]
                    if not b_end or b_end > s_date or b_sess != s_date:
                        continue
                    grouped.setdefault(t_i, []).append(rec)
                for t_i, g_bars in grouped.items():
                    g_bars.sort(key=lambda r: int(r.get("bar_idx", 0)))
                    feats[t_i, tf_idx, :] = _aggregate_intraday_session_bars(tf, g_bars)
                    obs[t_i, tf_idx] = 1.0
                grouped_intraday_by_tf[tf] = grouped

            elif tf == "1d":
                for rec in tf_recs:
                    t_i = tkr_to_idx.get(str(rec.get("ticker", "")))
                    if t_i is None:
                        continue
                    b_end = self._bar_end_iso(rec)
                    if b_end != s_date:
                        continue
                    c = rec.get("close")
                    if c is None or not math.isfinite(float(c)) or float(c) <= 0.0:
                        continue
                    feats[t_i, tf_idx, :] = _compute_microstructure_16(
                        tf="1d",
                        open_p=float(rec.get("open") or c),
                        high_p=float(rec.get("high") or c),
                        low_p=float(rec.get("low") or c),
                        close_p=float(c),
                        volume=float(rec.get("volume") or 0.0),
                        rv=float(rec.get("rv_5m"))
                        if rec.get("rv_5m") is not None
                        else float("nan"),
                        bipower_var=None,
                        realized_var=None,
                        vwap=float(rec.get("raw_rth_vwap"))
                        if rec.get("raw_rth_vwap") is not None
                        else None,
                        n_bars=1.0,
                    )
                    obs[t_i, tf_idx] = 1.0

            else:
                # Macro aggregated scales (1w, 1mo, 1y): strictly bar_end_date <= session_date
                by_tkr: dict[int, list[tuple[str, Mapping[str, Any]]]] = {}
                for rec in tf_recs:
                    t_i = tkr_to_idx.get(str(rec.get("ticker", "")))
                    if t_i is None:
                        continue
                    b_end = self._bar_end_iso(rec)
                    if not b_end or b_end > s_date:
                        continue
                    by_tkr.setdefault(t_i, []).append((b_end, rec))
                for t_i, items in by_tkr.items():
                    items.sort(key=lambda x: x[0])
                    dates = [x[0] for x in items]
                    pos = bisect.bisect_right(dates, s_date) - 1
                    if pos < 0:
                        continue
                    best = items[pos][1]
                    c = best.get("close")
                    if c is None or not math.isfinite(float(c)) or float(c) <= 0.0:
                        continue
                    # Use up to last 4 closed macro bars for causal Corwin-Schultz / VR / DD
                    hist = [it[1] for it in items[max(0, pos - 3) : pos + 1]]
                    h_arr = np.array(
                        [float(x.get("high") or x["close"]) for x in hist], dtype=np.float64
                    )
                    l_arr = np.array(
                        [float(x.get("low") or x["close"]) for x in hist], dtype=np.float64
                    )
                    c_arr = np.array([float(x["close"]) for x in hist], dtype=np.float64)
                    cs_sp = (
                        _corwin_schultz_spread_from_series(h_arr, l_arr) if len(hist) >= 2 else None
                    )
                    run_pk = float(np.max(h_arr))
                    tr_dd = max((run_pk - float(c_arr[-1])) / max(run_pk, 1e-8), 0.0)
                    feats[t_i, tf_idx, :] = _compute_microstructure_16(
                        tf=tf,
                        open_p=float(best.get("open") or c),
                        high_p=float(best.get("high") or c),
                        low_p=float(best.get("low") or c),
                        close_p=float(c),
                        volume=float(best.get("volume") or 0.0),
                        rv=float(best.get("realized_vol_daily"))
                        if best.get("realized_vol_daily") is not None
                        else float("nan"),
                        bipower_var=float(best.get("bipower_var_daily"))
                        if best.get("bipower_var_daily") is not None
                        else None,
                        realized_var=float(best.get("realized_var_daily"))
                        if best.get("realized_var_daily") is not None
                        else None,
                        vwap=None,
                        n_bars=float(best.get("n_trading_days") or 1.0),
                        cs_roll_spread=cs_sp,
                        trailing_dd=tr_dd,
                    )
                    obs[t_i, tf_idx] = 1.0

        # Build sequential intra-session trajectory slices (prefer 30m -> 15m -> 5m -> 1m)
        for t_i in range(n_assets):
            chosen_bars: list[Mapping[str, Any]] | None = None
            for cand_tf in ("30m", "15m", "5m", "1m"):
                cand_map = grouped_intraday_by_tf.get(cand_tf)
                if cand_map and t_i in cand_map:
                    chosen_bars = cand_map[t_i]
                    break
            if chosen_bars:
                tr_i, tm_i = _build_session_trajectory_slices(chosen_bars, self.n_traj_slices)
                traj_feats[t_i] = tr_i
                traj_mask[t_i] = tm_i

        # Fill slot 15 (cross_scale_coherence) & multi-scale Hurst across observed scales
        idx_1d = TF_TO_IDX["1d"]
        for i in range(n_assets):
            if obs[i, idx_1d] < 0.5:
                continue
            r_1d = float(feats[i, idx_1d, 0])
            v_1d = max(float(feats[i, idx_1d, 1]), 1e-4)
            sign_1d = 1.0 if r_1d > 0.0 else (-1.0 if r_1d < 0.0 else 0.0)
            for tf_idx, tf in enumerate(TIMEFRAMES_10):
                if obs[i, tf_idx] < 0.5:
                    continue
                r_tf = float(feats[i, tf_idx, 0])
                v_tf = max(float(feats[i, tf_idx, 1]), 1e-4)
                sign_tf = 1.0 if r_tf > 0.0 else (-1.0 if r_tf < 0.0 else 0.0)
                dir_align = sign_tf * sign_1d
                vol_ratio = _safe_clip(math.log(v_tf / v_1d), -3.0, 3.0)
                feats[i, tf_idx, 15] = float(dir_align * math.exp(-0.25 * abs(vol_ratio)))
                # Macro scales (1d..1y): fill multi-scale Hurst proxy from vol scaling vs 1d
                if tf in ("1w", "1mo", "1y") and abs(float(feats[i, tf_idx, 11])) < 1e-9:
                    scale_days = EXPECTED_BARS_PER_TF[tf]
                    hurst_est = _safe_clip(
                        math.log(max(abs(r_tf) + v_tf, 1e-4) / v_1d) / math.log(scale_days) - 0.5,
                        -0.5,
                        0.5,
                    )
                    feats[i, tf_idx, 11] = hurst_est

        # Enforce 0% synthetic fill strictly
        feats *= obs[:, :, None]
        traj_feats *= traj_mask[:, :, None]
        meta = dict(
            session_date=s_date,
            market=self.market,
            n_assets=n_assets,
            timeframes=list(TIMEFRAMES_10),
            feature_names=list(FEATURES_PER_TF_10),
            traj_feature_names=list(TRAJ_FEATURES_6),
            n_traj_slices=self.n_traj_slices,
            traj_features=traj_feats,
            traj_mask=traj_mask,
            traj_observed_rate=round(float(np.mean(traj_mask)) if n_assets > 0 else 0.0, 4),
            observed_rate_by_tf={
                tf: round(float(np.mean(obs[:, idx])) if n_assets > 0 else 0.0, 4)
                for idx, tf in enumerate(TIMEFRAMES_10)
            },
        )
        return feats, obs, meta

    def build_session_tensor_from_dataset(
        self,
        *,
        market_precios_dir: Path,
        tickers: Sequence[str],
        session_date: str,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Query all 10 real timeframes from ``precios_multiresolucion/`` via DuckDB."""
        s_date = str(session_date)[:10]
        if self.strict_pre_2024 and s_date >= PRE_2024_DATE:
            raise ValueError(f"2024 SEAL VIOLATION: session_date={s_date!r} >= {PRE_2024_DATE!r}")
        year_str = s_date[:4]
        px_dir = Path(market_precios_dir).expanduser().resolve()
        tkr_set = set(str(t) for t in tickers)
        if not tkr_set:
            return self.build_session_tensor_from_records(
                tickers=tickers, session_date=s_date, bars_by_tf={}
            )

        con = duckdb.connect(database=":memory:")
        con.execute("PRAGMA threads=4")
        bars_by_tf: dict[str, list[dict[str, Any]]] = {}
        try:
            for tf in INTRADAY_TIMEFRAMES:
                p = px_dir / tf / f"{year_str}.parquet"
                if not p.exists():
                    continue
                q = (
                    f"SELECT * FROM read_parquet('{p.as_posix()}') "
                    f"WHERE SUBSTR(CAST(session_date AS VARCHAR), 1, 10) = '{s_date}'"
                )
                tbl = con.execute(q).fetch_arrow_table()
                recs = [r for r in tbl.to_pylist() if str(r.get("ticker", "")) in tkr_set]
                if recs:
                    bars_by_tf[tf] = recs

            cont_files = sorted(px_dir.glob("diario_continuo_*.parquet"))
            p_1d = px_dir / "1d" / f"{year_str}.parquet"
            if p_1d.exists():
                q = (
                    f"SELECT * FROM read_parquet('{p_1d.as_posix()}') "
                    f"WHERE SUBSTR(CAST(session_date AS VARCHAR), 1, 10) = '{s_date}'"
                )
                tbl = con.execute(q).fetch_arrow_table()
                bars_by_tf["1d"] = [
                    r for r in tbl.to_pylist() if str(r.get("ticker", "")) in tkr_set
                ]
            elif cont_files:
                q = (
                    f"SELECT * FROM read_parquet('{cont_files[0].as_posix()}') "
                    f"WHERE SUBSTR(CAST(session_date AS VARCHAR), 1, 10) = '{s_date}'"
                )
                tbl = con.execute(q).fetch_arrow_table()
                bars_by_tf["1d"] = [
                    r for r in tbl.to_pylist() if str(r.get("ticker", "")) in tkr_set
                ]

            # Pull last 4 strictly closed bars per ticker (last_date <= session_date)
            for tf, fname in (
                ("1w", "all_weeks.parquet"),
                ("1mo", "all_months.parquet"),
                ("1y", "all_years.parquet"),
            ):
                p = px_dir / tf / fname
                if not p.exists():
                    continue
                q = f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY ticker ORDER BY last_date DESC
                           ) AS rn
                    FROM read_parquet('{p.as_posix()}')
                    WHERE SUBSTR(CAST(last_date AS VARCHAR), 1, 10) <= '{s_date}'
                ) WHERE rn <= 4
                """
                tbl = con.execute(q).fetch_arrow_table()
                recs = [r for r in tbl.to_pylist() if str(r.get("ticker", "")) in tkr_set]
                if recs:
                    bars_by_tf[tf] = recs
        finally:
            con.close()

        return self.build_session_tensor_from_records(
            tickers=tickers,
            session_date=s_date,
            bars_by_tf=bars_by_tf,
        )


# ---------------------------------------------------------------------------
# 3. Noise-Precision-Gated 10-TF + Trajectory + QuantMind Fusion Adapter
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


@dataclass(frozen=True)
class MultiScale10TFConfig:
    """Configuration for ``MultiScale10TFFusionAdapter`` (strict FP32, 0 syncs, 0 Dynamo breaks)."""

    n_timeframes: int = 10
    in_channels: int = 16
    traj_channels: int = 6
    max_traj_slices: int = 16
    quantmind_dim: int = 14
    hidden_dim: int = 128
    n_heads: int = 4
    gamma_init: float = 0.15
    noise_gate_strength: float = 1.5
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_timeframes != 10:
            raise ValueError(f"n_timeframes must be 10 (1m..1y); got {self.n_timeframes}")
        if self.in_channels < 8:
            raise ValueError(f"in_channels must be >= 8; got {self.in_channels}")
        if self.hidden_dim < 4 or self.hidden_dim % self.n_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be >= 4 and divisible by "
                f"n_heads ({self.n_heads})"
            )


class MultiScale10TFFusionAdapter(nn.Module):
    """Noise-precision-gated 10-TF + Intra-Session Trajectory + QuantMind Fusion Adapter.

    Fuses:
      - ``tf_features [N, 10, C]`` (`C=16` institutional microstructure channels)
      - optional ``traj_features [N, S_traj, 6]`` (`13` US / `8` CN sequential sub-bars)
      - optional ``quantmind_features [N, 14]`` (causal QuantMind news/factor features)
    into latent ``[N, D]`` for ALL 5 families (``F1..F5`` + ``3MEM``).

    Hard invariants:
      - Strict IEEE ``FP32`` (``FP64``-gradcheck safe, ``autocast=False``).
      - ``0`` host/``cuSOLVER`` syncs (ZERO ``.item()``, ``.cpu()``, ``.numpy()``, ``.tolist()``).
      - ``0`` runtime ``torch.tensor(...)`` calls; ``0`` ``torch._dynamo`` graph breaks.
      - ``O(N)`` linear in universe size ``N`` (scales effortlessly to ``N=6,000``).
    """

    def __init__(self, config: MultiScale10TFConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.config = config if config is not None else MultiScale10TFConfig(**kwargs)
        self.n_tf = int(self.config.n_timeframes)
        self.in_channels = int(self.config.in_channels)
        self.traj_channels = int(self.config.traj_channels)
        self.max_traj_slices = int(self.config.max_traj_slices)
        self.quantmind_dim = int(self.config.quantmind_dim)
        self.hidden_dim = int(self.config.hidden_dim)
        self.n_heads = int(self.config.n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.eps = float(self.config.eps)

        # 1. Per-scale encoder + learnable timeframe identity embeddings
        self.scale_proj = nn.Linear(self.in_channels, self.hidden_dim)
        self.tf_embed = nn.Parameter(torch.randn(self.n_tf, self.hidden_dim) * 0.02)
        self.rms_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))

        # 2. Extreme-noise precision gate (dampens high jump-vs-bipower noise scales)
        self.prec_proj_w1 = nn.Linear(self.in_channels, self.n_tf)
        self.prec_proj_w2 = nn.Linear(self.n_tf, 1)
        self.raw_noise_penalty = nn.Parameter(
            torch.full((self.n_tf,), float(self.config.noise_gate_strength), dtype=torch.float32)
        )

        # 3. Sequential intra-session trajectory encoder (supports S_traj=8 CN & S_traj=13 US)
        self.traj_proj = nn.Linear(self.traj_channels, self.hidden_dim)
        self.traj_pos_embed = nn.Parameter(
            torch.randn(self.max_traj_slices, self.hidden_dim) * 0.02
        )
        # Causal 1D kernel-3 depthwise mixing along intra-session trajectory (0 syncs)
        self.traj_conv_w = nn.Parameter(
            torch.full((self.hidden_dim, 1, 3), 1.0 / 3.0, dtype=torch.float32)
        )
        self.traj_slice_gate = nn.Linear(self.traj_channels, 1)
        self.traj_rms_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))

        # 4. Causal QuantMind 14-dim news/factor enrichment encoder
        self.qm_proj = nn.Linear(self.quantmind_dim, self.hidden_dim)
        self.qm_prec_gate = nn.Linear(self.quantmind_dim, 1)
        self.qm_rms_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))

        # 5. Cross-scale multi-head attention over [10 scales + trajectory + QuantMind = 12 tokens]
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Precision-weighted pooling across all 12 tokens + residual blend gate
        self.pool_logits = nn.Parameter(torch.zeros(self.n_tf + 2, dtype=torch.float32))
        self.fusion_gamma = nn.Parameter(
            torch.full((self.hidden_dim,), float(self.config.gamma_init), dtype=torch.float32)
        )

    def _rms_norm(self, x: Tensor, weight: Tensor) -> Tensor:
        inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * weight

    def forward(
        self,
        tf_features: Tensor,
        observed_mask: Tensor | None = None,
        *,
        traj_features: Tensor | None = None,
        traj_mask: Tensor | None = None,
        quantmind_features: Tensor | None = None,
        quantmind_mask: Tensor | None = None,
        base_latent: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Fuse 10-TF + intra-session trajectory + QuantMind features into ``[N, D]``."""
        orig_dt = tf_features.dtype
        dev = tf_features.device
        cd = _calc_dtype(orig_dt)
        n_assets = int(tf_features.shape[0])

        if n_assets == 0:
            z0 = tf_features.sum() * 0.0
            for p in self.parameters():
                z0 = z0 + p.to(device=dev, dtype=orig_dt).sum() * 0.0
            out_empty = (
                base_latent * 0.0
                if base_latent is not None
                else torch.zeros((0, self.hidden_dim), device=dev, dtype=orig_dt)
            ) + z0
            return out_empty, dict(
                scale_precision_mean=z0,
                observed_scale_frac=z0,
                effective_scale_entropy=z0,
                scale_weights=torch.zeros((0, self.n_tf), device=dev, dtype=orig_dt),
            )

        with _no_autocast(dev):
            xc = tf_features.to(dtype=cd)
            fin_tf = torch.isfinite(xc).all(dim=-1)  # [N, 10]
            x_clean = torch.where(torch.isfinite(xc), xc, torch.zeros_like(xc)).clamp(-1.0e6, 1.0e6)

            if observed_mask is not None:
                om_raw = observed_mask.to(device=dev, dtype=cd)
                om = torch.where(
                    torch.isfinite(om_raw) & (om_raw > 0.5) & fin_tf,
                    torch.ones_like(om_raw),
                    torch.zeros_like(om_raw),
                )
            else:
                om = fin_tf.to(dtype=cd)  # [N, 10]

            x_masked = x_clean * om.unsqueeze(-1)  # [N, 10, C]
            x_norm = torch.asinh(x_masked)

            # 1. Noise-precision gate using |signed_jump_bipower_ratio| (channel 7)
            j_idx = JUMP_NOISE_CHANNEL_IDX if self.in_channels > JUMP_NOISE_CHANNEL_IDX else 4
            jump_noise = x_masked[:, :, j_idx].abs().clamp(0.0, 1.0)  # [N, 10]
            p_hidden = F.silu(
                F.linear(
                    x_norm,
                    self.prec_proj_w1.weight.to(device=dev, dtype=cd),
                    self.prec_proj_w1.bias.to(device=dev, dtype=cd),
                )
            )
            prec_raw = F.linear(
                p_hidden,
                self.prec_proj_w2.weight.to(device=dev, dtype=cd),
                self.prec_proj_w2.bias.to(device=dev, dtype=cd),
            ).squeeze(-1)  # [N, 10]
            noise_pen = F.softplus(self.raw_noise_penalty.to(device=dev, dtype=cd)).unsqueeze(0)
            precision_10 = torch.sigmoid(prec_raw - noise_pen * jump_noise) * om  # [N, 10]

            h_tf = F.linear(
                x_norm,
                self.scale_proj.weight.to(device=dev, dtype=cd),
                self.scale_proj.bias.to(device=dev, dtype=cd),
            ) + self.tf_embed.to(device=dev, dtype=cd).unsqueeze(0)
            h_tf = self._rms_norm(h_tf, self.rms_weight.to(device=dev, dtype=cd)) * om.unsqueeze(-1)

            # 2. Intra-session sequential trajectory token [N, 1, D] (strictly 0 when absent)
            if traj_features is not None and int(traj_features.shape[1]) > 0:
                s_len = min(int(traj_features.shape[1]), self.max_traj_slices)
                tc = traj_features[:, :s_len, :].to(device=dev, dtype=cd)
                fin_tr = torch.isfinite(tc).all(dim=-1)
                t_clean = torch.where(torch.isfinite(tc), tc, torch.zeros_like(tc)).clamp(
                    -1.0e6, 1.0e6
                )
                if traj_mask is not None:
                    tm_raw = traj_mask[:, :s_len].to(device=dev, dtype=cd)
                    tm = torch.where(
                        torch.isfinite(tm_raw) & (tm_raw > 0.5) & fin_tr,
                        torch.ones_like(tm_raw),
                        torch.zeros_like(tm_raw),
                    )
                else:
                    tm = fin_tr.to(dtype=cd)
                t_norm = torch.asinh(t_clean * tm.unsqueeze(-1))
                ht = F.linear(
                    t_norm,
                    self.traj_proj.weight.to(device=dev, dtype=cd),
                    self.traj_proj.bias.to(device=dev, dtype=cd),
                ) + self.traj_pos_embed[:s_len].to(device=dev, dtype=cd).unsqueeze(0)
                ht = ht * tm.unsqueeze(-1)
                # Causal left-padded depthwise Conv1d along intra-session time slices
                ht_t = F.pad(ht.transpose(1, 2), (2, 0))  # [N, D, S+2]
                ht_conv = F.conv1d(
                    ht_t,
                    self.traj_conv_w.to(device=dev, dtype=cd),
                    groups=self.hidden_dim,
                ).transpose(1, 2)
                ht = self._rms_norm(
                    ht + ht_conv, self.traj_rms_weight.to(device=dev, dtype=cd)
                ) * tm.unsqueeze(-1)
                sl_logits = F.linear(
                    t_norm,
                    self.traj_slice_gate.weight.to(device=dev, dtype=cd),
                    self.traj_slice_gate.bias.to(device=dev, dtype=cd),
                ).squeeze(-1)  # [N, S]
                sl_shift = (sl_logits - sl_logits.amax(dim=-1, keepdim=True)).clamp_min(-20.0)
                sl_exp = torch.exp(sl_shift) * tm
                sl_w = sl_exp / sl_exp.sum(dim=-1, keepdim=True).clamp_min(self.eps)
                traj_tok = (ht * sl_w.unsqueeze(-1)).sum(dim=1, keepdim=True)  # [N, 1, D]
                traj_obs = (tm.sum(dim=-1, keepdim=True) > 0.5).to(dtype=cd)  # [N, 1]
                traj_prec = torch.sigmoid((sl_logits * sl_w).sum(dim=-1, keepdim=True)) * traj_obs
            else:
                traj_tok = torch.zeros((n_assets, 1, self.hidden_dim), device=dev, dtype=cd)
                traj_obs = torch.zeros((n_assets, 1), device=dev, dtype=cd)
                traj_prec = torch.zeros((n_assets, 1), device=dev, dtype=cd)

            # 3. Causal QuantMind 14-dim news/factor enrichment token [N, 1, D]
            if quantmind_features is not None:
                qc = quantmind_features.to(device=dev, dtype=cd)
                fin_q = torch.isfinite(qc).all(dim=-1, keepdim=True)
                q_clean = torch.where(torch.isfinite(qc), qc, torch.zeros_like(qc)).clamp(
                    -1.0e6, 1.0e6
                )
                if quantmind_mask is not None:
                    qm_raw = quantmind_mask.to(device=dev, dtype=cd).reshape(n_assets, 1)
                    qm_obs = torch.where(
                        torch.isfinite(qm_raw) & (qm_raw > 0.5) & fin_q,
                        torch.ones_like(qm_raw),
                        torch.zeros_like(qm_raw),
                    )
                else:
                    qm_obs = fin_q.to(dtype=cd)
                q_norm = torch.asinh(q_clean * qm_obs)
                hq = F.linear(
                    q_norm,
                    self.qm_proj.weight.to(device=dev, dtype=cd),
                    self.qm_proj.bias.to(device=dev, dtype=cd),
                )
                qm_tok = (
                    self._rms_norm(hq, self.qm_rms_weight.to(device=dev, dtype=cd)) * qm_obs
                ).unsqueeze(1)  # [N, 1, D]
                qm_prec = (
                    torch.sigmoid(
                        F.linear(
                            q_norm,
                            self.qm_prec_gate.weight.to(device=dev, dtype=cd),
                            self.qm_prec_gate.bias.to(device=dev, dtype=cd),
                        )
                    )
                    * qm_obs
                )
            else:
                qm_tok = torch.zeros((n_assets, 1, self.hidden_dim), device=dev, dtype=cd)
                qm_obs = torch.zeros((n_assets, 1), device=dev, dtype=cd)
                qm_prec = torch.zeros((n_assets, 1), device=dev, dtype=cd)

            # 4. Joint noise-precision-gated cross-scale attention over all 12 tokens (O(N))
            h_all = torch.cat((h_tf, traj_tok, qm_tok), dim=1)  # [N, 12, D]
            om_all = torch.cat((om, traj_obs, qm_obs), dim=1)  # [N, 12]
            prec_all = torch.cat((precision_10, traj_prec, qm_prec), dim=1)  # [N, 12]
            has_any = (om_all.sum(dim=-1, keepdim=True) > 0.5).to(dtype=cd)  # [N, 1]
            n_tok = self.n_tf + 2

            q = (
                F.linear(h_all, self.q_proj.weight.to(device=dev, dtype=cd))
                .reshape(n_assets, n_tok, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                F.linear(h_all, self.k_proj.weight.to(device=dev, dtype=cd))
                .reshape(n_assets, n_tok, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                F.linear(h_all, self.v_proj.weight.to(device=dev, dtype=cd))
                .reshape(n_assets, n_tok, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )

            inv_scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q, k.transpose(-2, -1)) * inv_scale
            log_prec = torch.log(prec_all.clamp_min(1e-4)).unsqueeze(1).unsqueeze(2)
            scores = scores + 0.5 * log_prec
            scores_shift = (scores - scores.amax(dim=-1, keepdim=True)).clamp_min(-20.0)
            exp_s = torch.exp(scores_shift) * om_all.unsqueeze(1).unsqueeze(2)
            attn = exp_s / exp_s.sum(dim=-1, keepdim=True).clamp_min(self.eps)

            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(n_assets, n_tok, self.hidden_dim)
            h_att = F.linear(
                ctx,
                self.o_proj.weight.to(device=dev, dtype=cd),
                self.o_proj.bias.to(device=dev, dtype=cd),
            )
            h_tokens = (h_all + h_att) * om_all.unsqueeze(-1)

            # 5. Precision-weighted masked pooling across all observed tokens -> [N, D]
            pl = self.pool_logits.to(device=dev, dtype=cd).unsqueeze(0) + torch.log(
                prec_all.clamp_min(1e-4)
            )
            pl_shift = (pl - pl.amax(dim=-1, keepdim=True)).clamp_min(-20.0)
            w_raw = torch.exp(pl_shift) * om_all
            w_pool = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # [N, 12]
            fused = (h_tokens * w_pool.unsqueeze(-1)).sum(dim=1) * has_any  # [N, D]

            g_fuse = torch.tanh(self.fusion_gamma.to(device=dev, dtype=cd)).unsqueeze(0)
            if base_latent is not None:
                bl = base_latent.to(device=dev, dtype=cd)
                bl_clean = torch.where(torch.isfinite(bl), bl, torch.zeros_like(bl)).clamp(
                    -1.0e6, 1.0e6
                )
                out = bl_clean + g_fuse * fused
            else:
                out = g_fuse * fused

            ent = -(w_pool * torch.log(w_pool.clamp_min(self.eps))).sum(dim=-1).mean()
            diag = dict(
                scale_precision_mean=(precision_10.sum() / om.sum().clamp_min(1.0)).to(
                    dtype=orig_dt
                ),
                observed_scale_frac=om.mean().to(dtype=orig_dt),
                effective_scale_entropy=ent.to(dtype=orig_dt),
                scale_weights=w_pool[:, : self.n_tf].to(dtype=orig_dt),
                traj_weight=w_pool[:, self.n_tf].mean().to(dtype=orig_dt),
                quantmind_weight=w_pool[:, self.n_tf + 1].mean().to(dtype=orig_dt),
            )
            return out.to(dtype=orig_dt), diag


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Materialize real pre-2024 1w Parquets for Dataset A & Dataset B."
    )
    ap.add_argument(
        "--dataset-dirs",
        nargs="+",
        required=True,
        help="One or more packaged dataset directories containing {US,CN}/precios_multiresolucion.",
    )
    ap.add_argument("--markets", default="US,CN")
    ns = ap.parse_args(argv)
    mkts = tuple(m.strip().upper() for m in ns.markets.split(",") if m.strip())

    report = [build_weekly_1w_parquets_pre2024(Path(d), markets=mkts) for d in ns.dataset_dirs]
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

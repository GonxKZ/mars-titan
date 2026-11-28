#!/usr/bin/env python3
"""Forensic Counterfactual Audit for S22.8 NPZs and 2024 Holdout Virginity Verification.

CPU-only reproducible audit utility covering three pillars:
  1. Exact ``evaluate_granular_six_dimensions`` counterfactual recomputation
     (``RAW_EXACT``, ``CLIP_2.5s``, ``RANK_NORM``, ``LIQ_CLIP``, ``LIQ_RANK``)
     directly from saved ``.npz`` prediction archives (``ev_pred``, ``ev_y``,
     ``ev_bounds``, ``ev_vol``, ``ev_adv``, ``ev_aid``), together with raw
     prediction tail/concentration forensics explaining RankIC-vs-SR1 divergences.
  2. Exhaustive 2024 Holdout Virginity audit across packaged dev/selection
     datasets (Dataset A modern 2000-2023 & Dataset B continuous 1926-2023),
     verifying 0 post-2023 rows across manifests, ``.npz``, ``.pt``, and every
     ``.parquet`` temporal column (``epoch_day < 19723``, ``date <= 2023-12-31``).
  3. 2024 Raw Data Availability inventory across raw market lakes / auxiliary
     caches to determine exact per-modality readiness (on-disk vs public API
     harvest needed) for building sealed 2024 final-test extensions without
     contaminating ``< 2024`` development/selection splits.

All dataset, lake, and NPZ paths are supplied strictly via CLI arguments
(zero hardcoded user paths).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import math
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from mars_titan.evaluation.granular_evaluator import (  # noqa: E402
    _normalize_adv_usd,
    evaluate_granular_six_dimensions,
)

PRE_2024_EPOCH_DAY: int = 19723  # 2024-01-01
PRE_2024_DATE_STR: str = "2024-01-01"
POST_2024_DATE_STR: str = "2025-01-01"
EPOCH_ORIGIN = datetime.date(1970, 1, 1)

COUNTERFACTUAL_MODES: tuple[str, ...] = (
    "RAW_EXACT",
    "CLIP_2.5s",
    "RANK_NORM",
    "LIQ_CLIP",
    "LIQ_RANK",
)

DATE_COL_KEYWORDS: tuple[str, ...] = (
    "effective_session_date",
    "session_date",
    "trade_date",
    "trading_date",
    "filing_date",
    "report_date",
    "announce_date",
    "published_at",
    "publish_date",
    "pub_date",
    "timestamp",
    "datetime",
    "epoch_day",
    "date",
    "year",
    "ym",
    "month",
    "ts",
)

YEAR_FILE_RE = re.compile(r"^(19\d{2}|20\d{2})$")
SUFFIX_POST2023_RE = re.compile(r"(?:^|[_-])(202[4-9]|20[3-9]\d)(?:$|[_-])")


def _safe_float(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _epoch_day_to_iso(day_int: int) -> str:
    return (EPOCH_ORIGIN + datetime.timedelta(days=int(day_int))).isoformat()


def _parse_iso_prefix(raw: str) -> str | None:
    s = raw.strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-" and s[:4].isdigit():
        return s[:10]
    if len(s) == 8 and s.isdigit() and s[:2] in ("19", "20"):
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) == 7 and s[4] == "-" and s[:4].isdigit() and s[5:7].isdigit():
        return f"{s[:4]}-{s[5:7]}-01"
    if len(s) == 6 and s.isdigit() and s[:2] in ("19", "20"):
        return f"{s[:4]}-{s[4:6]}-01"
    if len(s) == 4 and s.isdigit() and s[:2] in ("19", "20"):
        return f"{s}-01-01"
    return None


# ---------------------------------------------------------------------------
# Part 1: S22.8 Exact Granular Six-Dimensions Counterfactual Forensics
# ---------------------------------------------------------------------------


def _build_counterfactual_weights(
    mode: str,
    pred: np.ndarray,
    adv_usd: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    clip_sigma: float = 2.5,
    liq_clip_lo: float = 0.10,
    liq_clip_hi: float = 4.00,
) -> np.ndarray | None:
    """Build strictly dollar-neutral, unit-gross cross-sectional weights per session.

    Returns ``None`` for ``RAW_EXACT`` so ``evaluate_granular_six_dimensions``
    executes its exact native default weighting path (``z = p - mean(p); w = z / sum(|z|)``).
    """
    if mode == "RAW_EXACT":
        return None

    n = len(pred)
    w_all = np.zeros(n, dtype=np.float64)
    p64 = np.asarray(pred, dtype=np.float64)
    adv64 = np.maximum(np.asarray(adv_usd, dtype=np.float64), 1e4)

    for lo, hi in bounds:
        m = hi - lo
        if m <= 1:
            continue
        p_t = p64[lo:hi]
        adv_t = adv64[lo:hi]

        if mode in ("CLIP_2.5s", "LIQ_CLIP"):
            mu = float(np.mean(p_t))
            sd = float(np.std(p_t))
            if sd > 1e-12:
                sig = np.clip(p_t, mu - clip_sigma * sd, mu + clip_sigma * sd)
            else:
                sig = p_t.copy()
            sig = sig - float(np.mean(sig))
        elif mode in ("RANK_NORM", "LIQ_RANK"):
            ranks = stats.rankdata(p_t, method="average")
            sig = (ranks - 0.5 * (m + 1.0)) / (0.5 * max(m - 1.0, 1.0))
            sig = sig - float(np.mean(sig))
        else:
            raise ValueError(f"Unsupported counterfactual mode: {mode!r}")

        if mode in ("LIQ_CLIP", "LIQ_RANK"):
            med_adv = max(float(np.median(adv_t)), 1e4)
            # Square-root ADV scaling aligns marginal position size with Almgren-Chriss
            # impact sqrt(trade_usd / ADV_usd) while capping single-name mega-cap dominance.
            liq_factor = np.clip(np.sqrt(adv_t / med_adv), liq_clip_lo, liq_clip_hi)
            sig = sig * liq_factor
            sig = sig - float(np.mean(sig))

        l1 = float(np.sum(np.abs(sig)))
        if l1 > 1e-12:
            w_all[lo:hi] = sig / l1
    return w_all


def _session_ic_summary(
    signal: np.ndarray,
    y: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> tuple[float, float]:
    """Return session-mean (Spearman RankIC, Pearson IC) of an arbitrary weight/signal vector."""
    r_ics: list[float] = []
    p_ics: list[float] = []
    for lo, hi in bounds:
        if hi - lo < 3:
            continue
        st = signal[lo:hi]
        yt = y[lo:hi]
        if float(np.std(st)) <= 1e-12 or float(np.std(yt)) <= 1e-12:
            continue
        r_val = float(stats.spearmanr(st, yt).statistic)
        p_val = float(np.corrcoef(st, yt)[0, 1])
        if math.isfinite(r_val):
            r_ics.append(r_val)
        if math.isfinite(p_val):
            p_ics.append(p_val)
    return (
        float(np.mean(r_ics)) if r_ics else 0.0,
        float(np.mean(p_ics)) if p_ics else 0.0,
    )


def _weight_concentration_stats(
    w_all: np.ndarray,
    adv_usd: np.ndarray,
    vol: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Compute gross exposure, top-K concentration, and illiquid-tail weight share."""
    gross_list: list[float] = []
    top1_list: list[float] = []
    top10_list: list[float] = []
    bot20_adv_share: list[float] = []
    corr_log_adv: list[float] = []
    corr_vol: list[float] = []
    max_single = 0.0

    for lo, hi in bounds:
        wt = np.abs(w_all[lo:hi])
        g = float(np.sum(wt))
        gross_list.append(g)
        if g <= 1e-12:
            continue
        sw = np.sort(wt)[::-1]
        top1_list.append(float(sw[0]))
        top10_list.append(float(np.sum(sw[: min(10, len(sw))])))
        max_single = max(max_single, float(sw[0]))

        adv_t = adv_usd[lo:hi]
        q20 = float(np.percentile(adv_t, 20.0))
        bot20_adv_share.append(float(np.sum(wt[adv_t <= q20]) / g))

        la = np.log1p(np.maximum(adv_t, 0.0))
        vt = vol[lo:hi]
        if float(np.std(wt)) > 1e-12 and float(np.std(la)) > 1e-12:
            c1 = float(np.corrcoef(wt, la)[0, 1])
            if math.isfinite(c1):
                corr_log_adv.append(c1)
        if float(np.std(wt)) > 1e-12 and float(np.std(vt)) > 1e-12:
            c2 = float(np.corrcoef(wt, vt)[0, 1])
            if math.isfinite(c2):
                corr_vol.append(c2)

    return dict(
        mean_gross=float(np.mean(gross_list)) if gross_list else 0.0,
        min_gross=float(np.min(gross_list)) if gross_list else 0.0,
        mean_top1_abs_w=float(np.mean(top1_list)) if top1_list else 0.0,
        mean_top10_abs_w=float(np.mean(top10_list)) if top10_list else 0.0,
        max_single_abs_w=float(max_single),
        illiquid_bottom20_adv_w_share=float(np.mean(bot20_adv_share)) if bot20_adv_share else 0.0,
        corr_abs_w_log_adv=float(np.mean(corr_log_adv)) if corr_log_adv else 0.0,
        corr_abs_w_vol=float(np.mean(corr_vol)) if corr_vol else 0.0,
    )


def audit_npz_counterfactuals(
    npz_path: Path,
    *,
    label: str,
    market: str = "US",
    n_trials_dsr: int = 1,
) -> dict[str, Any]:
    """Run exact ``evaluate_granular_six_dimensions`` across all 5 counterfactuals."""
    mkt_u = "CN" if market.upper() == "CN" else "US"
    with np.load(str(npz_path), allow_pickle=False) as z:
        cal_day = np.asarray(z["cal_day"], dtype=np.int64) if "cal_day" in z.files else None
        ev_day = np.asarray(z["ev_day"], dtype=np.int64) if "ev_day" in z.files else None
        max_day = -1
        if cal_day is not None and cal_day.size:
            max_day = max(max_day, int(np.max(cal_day)))
        if ev_day is not None and ev_day.size:
            max_day = max(max_day, int(np.max(ev_day)))
        if max_day >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(
                f"2024 SEAL VIOLATION in {label}: max_day={max_day} >= {PRE_2024_EPOCH_DAY}"
            )

        ev_pred = np.asarray(z["ev_pred"], dtype=np.float32)
        ev_y = np.asarray(z["ev_y"], dtype=np.float32)
        ev_q = np.asarray(z["ev_q"], dtype=np.float32) if "ev_q" in z.files else None
        ev_vol = np.asarray(z["ev_vol"], dtype=np.float32) if "ev_vol" in z.files else None
        ev_adv = np.asarray(z["ev_adv"], dtype=np.float32) if "ev_adv" in z.files else None
        ev_exp = np.asarray(z["ev_exp"], dtype=np.float32) if "ev_exp" in z.files else None
        ev_aid = np.asarray(z["ev_aid"], dtype=np.int64) if "ev_aid" in z.files else None
        ev_bounds = [
            (int(row[0]), int(row[1])) for row in np.asarray(z["ev_bounds"], dtype=np.int64)
        ]
        record_id = str(z["record_id"]) if "record_id" in z.files else npz_path.stem
        champion_id = str(z["champion_id"]) if "champion_id" in z.files else "unknown"

    nan_count = int(np.sum(~np.isfinite(ev_pred)))
    if nan_count != 0:
        raise RuntimeError(f"Non-finite predictions detected in {label}: nan_count={nan_count}")

    p64 = ev_pred.astype(np.float64)
    abs_p = np.abs(p64)
    p50_abs = max(float(np.percentile(abs_p, 50.0)), 1e-12)
    adv_usd = _normalize_adv_usd(ev_adv, len(ev_pred))
    vol_arr = (
        np.clip(np.asarray(ev_vol, dtype=np.float64), 0.003, 0.25)
        if ev_vol is not None
        else np.full(len(ev_pred), 0.02, dtype=np.float64)
    )

    pred_diagnostics = dict(
        n_obs=int(len(ev_pred)),
        n_sessions=int(len(ev_bounds)),
        max_epoch_day=int(max_day),
        max_iso_date=_epoch_day_to_iso(max_day) if max_day >= 0 else None,
        nan_count=nan_count,
        min=_safe_float(np.min(p64), 6),
        max=_safe_float(np.max(p64), 6),
        mean=_safe_float(np.mean(p64), 6),
        std=_safe_float(np.std(p64), 6),
        p01=_safe_float(np.percentile(p64, 1.0), 6),
        p50=_safe_float(np.percentile(p64, 50.0), 6),
        p99=_safe_float(np.percentile(p64, 99.0), 6),
        p999=_safe_float(np.percentile(p64, 99.9), 6),
        skewness=_safe_float(stats.skew(p64), 4),
        excess_kurtosis=_safe_float(stats.kurtosis(p64), 4),
        abs_p99_over_p50=_safe_float(float(np.percentile(abs_p, 99.0)) / p50_abs, 3),
        abs_max_over_p50=_safe_float(float(np.max(abs_p)) / p50_abs, 3),
    )

    # Compute exact default RAW_EXACT weights explicitly for concentration diagnostics
    w_raw = np.zeros(len(ev_pred), dtype=np.float64)
    for lo, hi in ev_bounds:
        zt = p64[lo:hi] - float(np.mean(p64[lo:hi]))
        s = float(np.sum(np.abs(zt)))
        if s > 1e-12:
            w_raw[lo:hi] = zt / s

    rows: list[dict[str, Any]] = []
    for mode in COUNTERFACTUAL_MODES:
        w_cf = _build_counterfactual_weights(mode, ev_pred, adv_usd, ev_bounds)
        rep = evaluate_granular_six_dimensions(
            y=ev_y,
            pred=ev_pred,
            bounds=ev_bounds,
            quantiles=ev_q,
            exposures=ev_exp,
            volatility=ev_vol,
            liquidity=ev_adv,
            asset_ids=ev_aid,
            market=mkt_u,
            portfolio_weights=w_cf,
            n_trials=max(1, int(n_trials_dsr)),
        )
        d1 = rep["dim1_value"]
        d2 = rep["dim2_ranking"]
        d6 = rep["dim6_economics"]
        w_eff = w_raw if w_cf is None else w_cf
        w_rank_ic, w_pearson_ic = _session_ic_summary(w_eff, ev_y.astype(np.float64), ev_bounds)
        conc = _weight_concentration_stats(w_eff, adv_usd, vol_arr, ev_bounds)

        rows.append(
            dict(
                label=label,
                mode=mode,
                rank_ic=_safe_float(d2.get("rank_ic_mean"), 5),
                pearson_ic=_safe_float(d2.get("pearson_ic_mean"), 5),
                weight_rank_ic=_safe_float(w_rank_ic, 5),
                weight_pearson_ic=_safe_float(w_pearson_ic, 5),
                sr0=_safe_float(d6.get("gross_sharpe"), 3),
                sr1=_safe_float(d6.get("net_sharpe_1x"), 3),
                sr2=_safe_float(d6.get("net_sharpe_2x"), 3),
                dd1=_safe_float(d6.get("max_drawdown_1x"), 5),
                dd2=_safe_float(d6.get("max_drawdown_2x"), 5),
                turnover=_safe_float(d6.get("turnover_mean"), 4),
                linear_cost_bps=_safe_float(d6.get("linear_cost_bps"), 3),
                impact_cost_bps=_safe_float(d6.get("impact_cost_bps"), 3),
                capacity_musd=_safe_float(d6.get("capacity_musd"), 2),
                capacity_alpha_musd=_safe_float(d6.get("capacity_alpha_musd"), 2),
                capacity_adv_cap_musd=_safe_float(d6.get("capacity_adv_cap_musd"), 2),
                safety_margin=_safe_float(d6.get("safety_margin"), 3),
                mae=_safe_float(d1.get("mae"), 6),
                mean_gross=_safe_float(conc["mean_gross"], 5),
                min_gross=_safe_float(conc["min_gross"], 5),
                mean_top1_abs_w=_safe_float(conc["mean_top1_abs_w"], 5),
                mean_top10_abs_w=_safe_float(conc["mean_top10_abs_w"], 5),
                max_single_abs_w=_safe_float(conc["max_single_abs_w"], 5),
                illiquid_bottom20_adv_w_share=_safe_float(conc["illiquid_bottom20_adv_w_share"], 4),
                corr_abs_w_log_adv=_safe_float(conc["corr_abs_w_log_adv"], 4),
                corr_abs_w_vol=_safe_float(conc["corr_abs_w_vol"], 4),
            )
        )

    return dict(
        label=label,
        npz_filename=npz_path.name,
        record_id=record_id,
        champion_id=champion_id,
        market=mkt_u,
        pred_diagnostics=pred_diagnostics,
        counterfactuals=rows,
    )


# ---------------------------------------------------------------------------
# Part 2 & 3: Parquet / Manifest / Tensor Temporal Inspection
# ---------------------------------------------------------------------------


def _select_date_columns(schema: pa.Schema) -> list[str]:
    cols: list[str] = []
    for field in schema:
        low = field.name.lower()
        t = field.type
        if pa.types.is_date(t) or pa.types.is_timestamp(t):
            cols.append(field.name)
            continue
        if any(k == low or low.endswith(f"_{k}") or k in low for k in DATE_COL_KEYWORDS):
            if low in (
                "monthly_return",
                "year_return",
                "daily_return",
                "date_diff",
                "staleness_days",
            ):
                continue
            cols.append(field.name)
    return cols


def _normalize_temporal_array(
    arr: pa.Array | pa.ChunkedArray, col_name: str
) -> tuple[str | None, str | None, int, int, int]:
    """Return (min_iso, max_iso, n_post_2023, n_in_2024, n_post_2024) via vectorized Arrow C++."""
    low = col_name.lower()
    t = arr.type

    # Arrow date32/date64/timestamp: fully vectorized via pyarrow.compute
    if pa.types.is_date(t) or pa.types.is_timestamp(t):
        non_null = pc.drop_null(arr)
        if len(non_null) == 0:
            return None, None, 0, 0, 0
        if pa.types.is_timestamp(t):
            tz = t.tz
            b24_dt = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC if tz else None)
            b25_dt = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC if tz else None)
            s24 = pa.scalar(b24_dt, type=t)
            s25 = pa.scalar(b25_dt, type=t)
        else:
            s24 = pa.scalar(datetime.date(2024, 1, 1), type=t)
            s25 = pa.scalar(datetime.date(2025, 1, 1), type=t)
        mm = pc.min_max(non_null).as_py()
        lo_v, hi_v = mm["min"], mm["max"]
        min_d = lo_v.date().isoformat() if isinstance(lo_v, datetime.datetime) else lo_v.isoformat()
        max_d = hi_v.date().isoformat() if isinstance(hi_v, datetime.datetime) else hi_v.isoformat()
        ge24 = pc.greater_equal(non_null, s24)
        lt25 = pc.less(non_null, s25)
        n_post23 = int(pc.sum(ge24).as_py() or 0)
        n_2024 = int(pc.sum(pc.and_(ge24, lt25)).as_py() or 0)
        n_post24 = int(pc.sum(pc.greater_equal(non_null, s25)).as_py() or 0)
        return min_d, max_d, n_post23, n_2024, n_post24

    # Numeric columns: epoch_day, YYYYMMDD, YYYYMM, YYYY, or unix timestamp
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        np_v = arr.to_numpy(zero_copy_only=False)
        np_v = np_v[np.isfinite(np_v)] if np.issubdtype(np_v.dtype, np.floating) else np_v
        if np_v.size == 0:
            return None, None, 0, 0, 0
        vmax = float(np.max(np_v))
        vmin = float(np.min(np_v))

        # Epoch days (e.g. -16000..21000)
        if "epoch_day" in low or ("day" in low and 10000 <= vmax <= 30000):
            iv = np_v.astype(np.int64)
            n_post23 = int(np.sum(iv >= PRE_2024_EPOCH_DAY))
            n_2024 = int(np.sum((iv >= 19723) & (iv < 20089)))
            n_post24 = int(np.sum(iv >= 20089))
            return (
                _epoch_day_to_iso(int(np.min(iv))),
                _epoch_day_to_iso(int(np.max(iv))),
                n_post23,
                n_2024,
                n_post24,
            )

        # Unix seconds / ms / us / ns
        if vmax > 1e14:
            scale = 1e9 if vmax > 1e17 else 1e6
            sec = np_v.astype(np.float64) / scale
            d_min = (
                datetime.datetime.fromtimestamp(float(np.min(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            d_max = (
                datetime.datetime.fromtimestamp(float(np.max(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            t2024 = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp()
            t2025 = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC).timestamp()
            return (
                d_min,
                d_max,
                int(np.sum(sec >= t2024)),
                int(np.sum((sec >= t2024) & (sec < t2025))),
                int(np.sum(sec >= t2025)),
            )
        if vmax > 1e11:
            sec = np_v.astype(np.float64) / 1e3
            d_min = (
                datetime.datetime.fromtimestamp(float(np.min(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            d_max = (
                datetime.datetime.fromtimestamp(float(np.max(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            t2024 = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp()
            t2025 = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC).timestamp()
            return (
                d_min,
                d_max,
                int(np.sum(sec >= t2024)),
                int(np.sum((sec >= t2024) & (sec < t2025))),
                int(np.sum(sec >= t2025)),
            )
        if vmax > 1e8 and ("ts" in low or "time" in low):
            sec = np_v.astype(np.float64)
            d_min = (
                datetime.datetime.fromtimestamp(float(np.min(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            d_max = (
                datetime.datetime.fromtimestamp(float(np.max(sec)), tz=datetime.UTC)
                .date()
                .isoformat()
            )
            t2024 = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp()
            t2025 = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC).timestamp()
            return (
                d_min,
                d_max,
                int(np.sum(sec >= t2024)),
                int(np.sum((sec >= t2024) & (sec < t2025))),
                int(np.sum(sec >= t2025)),
            )

        # YYYYMMDD integer
        if vmin >= 18000101 and vmax <= 21001231:
            iv = np_v.astype(np.int64)
            s_min = str(int(np.min(iv)))
            s_max = str(int(np.max(iv)))
            return (
                f"{s_min[:4]}-{s_min[4:6]}-{s_min[6:8]}",
                f"{s_max[:4]}-{s_max[4:6]}-{s_max[6:8]}",
                int(np.sum(iv >= 20240101)),
                int(np.sum((iv >= 20240101) & (iv < 20250101))),
                int(np.sum(iv >= 20250101)),
            )

        # YYYYMM integer
        if vmin >= 180001 and vmax <= 210012:
            iv = np_v.astype(np.int64)
            s_min = str(int(np.min(iv)))
            s_max = str(int(np.max(iv)))
            return (
                f"{s_min[:4]}-{s_min[4:6]}-01",
                f"{s_max[:4]}-{s_max[4:6]}-01",
                int(np.sum(iv >= 202401)),
                int(np.sum((iv >= 202401) & (iv < 202501))),
                int(np.sum(iv >= 202501)),
            )

        # YYYY year integer
        if low == "year" and 1800 <= vmin and vmax <= 2100:
            iv = np_v.astype(np.int64)
            return (
                f"{int(np.min(iv))}-01-01",
                f"{int(np.max(iv))}-12-31",
                int(np.sum(iv >= 2024)),
                int(np.sum(iv == 2024)),
                int(np.sum(iv >= 2025)),
            )
        return None, None, 0, 0, 0

    # String columns: aggregate unique 10-char prefixes in Arrow C++ (avoids Python row loops)
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_dictionary(t):
        str_arr = pc.cast(arr, pa.string()) if pa.types.is_dictionary(t) else arr
        str_arr = pc.drop_null(str_arr)
        if len(str_arr) == 0:
            return None, None, 0, 0, 0
        pref = pc.utf8_slice_codeunits(str_arr, 0, 10)
        vc = pc.value_counts(pref).to_pylist()
        min_d: str | None = None
        max_d: str | None = None
        n_post23 = 0
        n_2024 = 0
        n_post24 = 0
        for item in vc:
            val = item["values"]
            cnt = int(item["counts"])
            if not isinstance(val, str):
                continue
            parsed = _parse_iso_prefix(val)
            if parsed is None:
                continue
            if min_d is None or parsed < min_d:
                min_d = parsed
            if max_d is None or parsed > max_d:
                max_d = parsed
            if parsed >= PRE_2024_DATE_STR:
                n_post23 += cnt
                if parsed < POST_2024_DATE_STR:
                    n_2024 += cnt
                else:
                    n_post24 += cnt
        return min_d, max_d, n_post23, n_2024, n_post24

    return None, None, 0, 0, 0


def _parquet_fast_rowgroup_bounds(
    pf: pq.ParquetFile,
    col_name: str,
) -> tuple[str | None, str | None, bool]:
    """Use Parquet row-group statistics for fast pre-2024 proof on huge intraday files.

    Returns ``(min_iso, max_iso, all_rg_have_stats)``.
    """
    meta = pf.metadata
    if meta is None or meta.num_row_groups == 0:
        return None, None, False
    col_idx = pf.schema_arrow.get_field_index(col_name)
    if col_idx < 0:
        return None, None, False
    field = pf.schema_arrow.field(col_idx)
    low = col_name.lower()

    mins: list[str] = []
    maxs: list[str] = []
    for rg_i in range(meta.num_row_groups):
        rg = meta.row_group(rg_i)
        col_meta = rg.column(col_idx)
        st = col_meta.statistics
        if st is None or not st.has_min_max:
            return None, None, False
        lo_v, hi_v = st.min, st.max
        if pa.types.is_date(field.type) or pa.types.is_timestamp(field.type):
            if isinstance(lo_v, datetime.datetime):
                mins.append(lo_v.date().isoformat())
            elif isinstance(lo_v, datetime.date):
                mins.append(lo_v.isoformat())
            else:
                return None, None, False
            if isinstance(hi_v, datetime.datetime):
                maxs.append(hi_v.date().isoformat())
            elif isinstance(hi_v, datetime.date):
                maxs.append(hi_v.isoformat())
            else:
                return None, None, False
        elif isinstance(lo_v, str) and isinstance(hi_v, str):
            p_lo = _parse_iso_prefix(lo_v)
            p_hi = _parse_iso_prefix(hi_v)
            if p_lo is None or p_hi is None:
                return None, None, False
            mins.append(p_lo)
            maxs.append(p_hi)
        elif isinstance(lo_v, int | float) and isinstance(hi_v, int | float):
            if "epoch_day" in low and 0 <= hi_v <= 30000:
                mins.append(_epoch_day_to_iso(int(lo_v)))
                maxs.append(_epoch_day_to_iso(int(hi_v)))
            elif low == "year" and 1800 <= lo_v and hi_v <= 2100:
                mins.append(f"{int(lo_v)}-01-01")
                maxs.append(f"{int(hi_v)}-12-31")
            elif 18000101 <= lo_v and hi_v <= 21001231:
                s0, s1 = str(int(lo_v)), str(int(hi_v))
                mins.append(f"{s0[:4]}-{s0[4:6]}-{s0[6:8]}")
                maxs.append(f"{s1[:4]}-{s1[4:6]}-{s1[6:8]}")
            elif hi_v > 1e14:
                scale = 1e9 if hi_v > 1e17 else 1e6
                mins.append(
                    datetime.datetime.fromtimestamp(float(lo_v) / scale, tz=datetime.UTC)
                    .date()
                    .isoformat()
                )
                maxs.append(
                    datetime.datetime.fromtimestamp(float(hi_v) / scale, tz=datetime.UTC)
                    .date()
                    .isoformat()
                )
            else:
                return None, None, False
        else:
            return None, None, False
    if not mins:
        return None, None, False
    return min(mins), max(maxs), True


_PARQUET_INODE_CACHE: dict[tuple[int, int, bool], dict[str, Any]] = {}


def inspect_parquet_temporal(
    path: Path,
    *,
    need_2024_exact_counts: bool = False,
) -> dict[str, Any]:
    """Inspect a parquet file for max date, post-2023 rows, and optionally exact 2024 counts."""
    st = path.stat()
    cache_key = (int(st.st_dev), int(st.st_ino), bool(need_2024_exact_counts))
    cached = _PARQUET_INODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    pf = pq.ParquetFile(str(path))
    num_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
    date_cols = _select_date_columns(pf.schema_arrow)
    col_results: dict[str, dict[str, Any]] = {}
    file_max_date: str | None = None
    file_min_date: str | None = None
    file_post_2023_rows = 0
    file_in_2024_rows = 0
    file_post_2024_rows = 0

    for col in date_cols:
        rg_min, rg_max, ok_stats = _parquet_fast_rowgroup_bounds(pf, col)
        # Fast path when row-group stats prove 100% pre-2024 and we don't need 2024 rows
        if ok_stats and rg_max is not None and rg_max < PRE_2024_DATE_STR:
            col_results[col] = dict(
                min_date=rg_min,
                max_date=rg_max,
                post_2023_rows=0,
                in_2024_rows=0,
                post_2024_rows=0,
                method="row_group_stats",
            )
            if rg_min is not None and (file_min_date is None or rg_min < file_min_date):
                file_min_date = rg_min
            if file_max_date is None or rg_max > file_max_date:
                file_max_date = rg_max
            continue

        # Fast path when file is huge and row-group stats prove 100% inside 2024
        if (
            need_2024_exact_counts
            and ok_stats
            and rg_min is not None
            and rg_max is not None
            and PRE_2024_DATE_STR <= rg_min
            and rg_max < POST_2024_DATE_STR
        ):
            col_results[col] = dict(
                min_date=rg_min,
                max_date=rg_max,
                post_2023_rows=num_rows,
                in_2024_rows=num_rows,
                post_2024_rows=0,
                method="row_group_stats_full_2024",
            )
            if file_min_date is None or rg_min < file_min_date:
                file_min_date = rg_min
            if file_max_date is None or rg_max > file_max_date:
                file_max_date = rg_max
            file_post_2023_rows = max(file_post_2023_rows, num_rows)
            file_in_2024_rows = max(file_in_2024_rows, num_rows)
            continue

        # Full column read when stats are missing or span the 2024 boundary
        tbl = pf.read(columns=[col])
        c_min, c_max, n_post23, n_2024, n_post24 = _normalize_temporal_array(tbl.column(0), col)
        col_results[col] = dict(
            min_date=c_min,
            max_date=c_max,
            post_2023_rows=n_post23,
            in_2024_rows=n_2024,
            post_2024_rows=n_post24,
            method="column_scan",
        )
        if c_min is not None and (file_min_date is None or c_min < file_min_date):
            file_min_date = c_min
        if c_max is not None and (file_max_date is None or c_max > file_max_date):
            file_max_date = c_max
        file_post_2023_rows = max(file_post_2023_rows, n_post23)
        file_in_2024_rows = max(file_in_2024_rows, n_2024)
        file_post_2024_rows = max(file_post_2024_rows, n_post24)

    result = dict(
        num_rows=num_rows,
        date_columns=date_cols,
        min_date=file_min_date,
        max_date=file_max_date,
        post_2023_rows=file_post_2023_rows,
        in_2024_rows=file_in_2024_rows,
        post_2024_rows=file_post_2024_rows,
        columns=col_results,
    )
    _PARQUET_INODE_CACHE[cache_key] = result
    if file_post_2023_rows == 0:
        _PARQUET_INODE_CACHE[(int(st.st_dev), int(st.st_ino), True)] = result
    return result


def audit_dataset_virginity(dataset_dir: Path, *, label: str) -> dict[str, Any]:
    """Exhaustively audit a packaged dev/selection dataset for 0 post-2023 rows."""
    files_scanned = 0
    parquet_scanned = 0
    npz_scanned = 0
    pt_scanned = 0
    json_scanned = 0
    post_2023_rows_total = 0
    max_date_observed: str | None = None
    max_epoch_day_observed: int | None = None
    violations: list[dict[str, Any]] = []
    manifest_summaries: dict[str, Any] = {}

    for root, _, files in os.walk(dataset_dir):
        for fname in sorted(files):
            fp = Path(root) / fname
            if not fp.exists():
                continue
            rel = str(fp.relative_to(dataset_dir))
            files_scanned += 1
            stem = fp.stem

            # Flag any post-2023 year-named files inside a sealed <2024 package
            if (YEAR_FILE_RE.match(stem) and int(stem) >= 2024) or SUFFIX_POST2023_RE.search(stem):
                violations.append(dict(file=rel, kind="filename_post_2023"))

            suf = fp.suffix.lower()
            if suf == ".json":
                json_scanned += 1
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception as exc:
                    violations.append(dict(file=rel, kind="json_parse_error", detail=str(exc)))
                    continue
                if isinstance(data, dict):
                    med = data.get("max_epoch_day")
                    if isinstance(med, int | float):
                        med_i = int(med)
                        if max_epoch_day_observed is None or med_i > max_epoch_day_observed:
                            max_epoch_day_observed = med_i
                        if med_i >= PRE_2024_EPOCH_DAY:
                            violations.append(
                                dict(file=rel, kind="manifest_max_epoch_day", value=med_i)
                            )
                    if fname in ("DATASET_MANIFEST.json",) or fname.startswith(
                        "master_v8_manifest_"
                    ):
                        manifest_summaries[rel] = dict(
                            schema_version=data.get("schema_version"),
                            max_epoch_day=data.get("max_epoch_day"),
                            n_sessions=data.get("n_sessions"),
                            n_assets=data.get("n_assets"),
                            dataset_name=data.get("dataset_name"),
                        )
                    # Check nested continuous_daily_merged.max_date
                    for mkt_k in ("US", "CN"):
                        sub = data.get(mkt_k)
                        if isinstance(sub, dict):
                            cdm = sub.get("continuous_daily_merged")
                            if isinstance(cdm, dict) and isinstance(cdm.get("max_date"), str):
                                md = cdm["max_date"][:10]
                                if max_date_observed is None or md > max_date_observed:
                                    max_date_observed = md
                                if md >= PRE_2024_DATE_STR:
                                    violations.append(
                                        dict(
                                            file=rel,
                                            kind="manifest_max_date",
                                            market=mkt_k,
                                            value=md,
                                        )
                                    )

            elif suf == ".npz":
                npz_scanned += 1
                with np.load(str(fp), allow_pickle=False) as z:
                    for k in z.files:
                        kl = k.lower()
                        arr = z[k]
                        if (
                            np.issubdtype(arr.dtype, np.number)
                            and arr.size > 0
                            and (
                                "epoch_day" in kl
                                or kl.endswith("_day")
                                or kl in ("day", "days", "session_days")
                            )
                        ):
                            mx = int(np.max(arr))
                            if max_epoch_day_observed is None or mx > max_epoch_day_observed:
                                max_epoch_day_observed = mx
                            if mx >= PRE_2024_EPOCH_DAY:
                                n_bad = int(np.sum(arr >= PRE_2024_EPOCH_DAY))
                                post_2023_rows_total += n_bad
                                violations.append(
                                    dict(
                                        file=rel,
                                        kind="npz_epoch_day",
                                        key=k,
                                        max_day=mx,
                                        bad_count=n_bad,
                                    )
                                )
                        elif arr.dtype.kind in ("U", "S") and arr.size > 0 and "date" in kl:
                            vals = [_parse_iso_prefix(str(x)) for x in arr.ravel().tolist()]
                            vals = [v for v in vals if v is not None]
                            if vals:
                                md = max(vals)
                                if max_date_observed is None or md > max_date_observed:
                                    max_date_observed = md
                                n_bad = sum(1 for v in vals if v >= PRE_2024_DATE_STR)
                                if n_bad > 0:
                                    post_2023_rows_total += n_bad
                                    violations.append(
                                        dict(
                                            file=rel,
                                            kind="npz_date",
                                            key=k,
                                            max_date=md,
                                            bad_count=n_bad,
                                        )
                                    )

            elif suf == ".pt":
                pt_scanned += 1
                if importlib.util.find_spec("torch") is not None:
                    import torch

                    obj = torch.load(str(fp), map_location="cpu", weights_only=False)
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            kl = str(k).lower()
                            if (
                                isinstance(v, torch.Tensor)
                                and v.numel() > 0
                                and (
                                    "epoch_day" in kl
                                    or kl.endswith("_day")
                                    or kl in ("day", "days")
                                )
                            ):
                                mx = int(v.max().item())
                                if max_epoch_day_observed is None or mx > max_epoch_day_observed:
                                    max_epoch_day_observed = mx
                                if mx >= PRE_2024_EPOCH_DAY:
                                    n_bad = int((v >= PRE_2024_EPOCH_DAY).sum().item())
                                    post_2023_rows_total += n_bad
                                    violations.append(
                                        dict(
                                            file=rel,
                                            kind="pt_epoch_day",
                                            key=k,
                                            max_day=mx,
                                            bad_count=n_bad,
                                        )
                                    )
                            elif (
                                isinstance(v, list) and v and isinstance(v[0], str) and "date" in kl
                            ):
                                vals = [_parse_iso_prefix(x) for x in v]
                                vals = [x for x in vals if x is not None]
                                if vals:
                                    md = max(vals)
                                    if max_date_observed is None or md > max_date_observed:
                                        max_date_observed = md
                                    n_bad = sum(1 for x in vals if x >= PRE_2024_DATE_STR)
                                    if n_bad > 0:
                                        post_2023_rows_total += n_bad
                                        violations.append(
                                            dict(
                                                file=rel,
                                                kind="pt_date",
                                                key=k,
                                                max_date=md,
                                                bad_count=n_bad,
                                            )
                                        )

            elif suf == ".parquet":
                parquet_scanned += 1
                info = inspect_parquet_temporal(fp, need_2024_exact_counts=False)
                md = info.get("max_date")
                if isinstance(md, str) and (max_date_observed is None or md > max_date_observed):
                    max_date_observed = md
                bad = int(info.get("post_2023_rows", 0))
                if bad > 0:
                    post_2023_rows_total += bad
                    violations.append(
                        dict(
                            file=rel,
                            kind="parquet_post_2023_rows",
                            post_2023_rows=bad,
                            in_2024_rows=int(info.get("in_2024_rows", 0)),
                            post_2024_rows=int(info.get("post_2024_rows", 0)),
                            max_date=md,
                        )
                    )

    if max_epoch_day_observed is not None:
        iso_from_ep = _epoch_day_to_iso(max_epoch_day_observed)
        if max_date_observed is None or iso_from_ep > max_date_observed:
            max_date_observed = iso_from_ep

    return dict(
        label=label,
        files_scanned=files_scanned,
        parquet_files_scanned=parquet_scanned,
        npz_files_scanned=npz_scanned,
        pt_files_scanned=pt_scanned,
        json_files_scanned=json_scanned,
        post_2023_row_count=post_2023_rows_total,
        max_epoch_day_observed=max_epoch_day_observed,
        max_date_observed=max_date_observed,
        violation_count=len(violations),
        virginity_passed=(post_2023_rows_total == 0 and len(violations) == 0),
        manifests=manifest_summaries,
        violations=violations,
    )


def _classify_lake_relpath(rel: str) -> tuple[str, str]:
    """Map a relative lake parquet path to (market, modality)."""
    parts = Path(rel).parts
    if not parts:
        return "GLOBAL", "other"
    p0 = parts[0]
    if p0 in ("US", "CN"):
        if len(parts) >= 2 and parts[1] == "1d":
            return p0, "prices_1d"
        if len(parts) >= 2 and parts[1] in ("1m", "5m", "15m", "30m", "1h", "4h"):
            return p0, f"prices_{parts[1]}"
        if len(parts) >= 2 and parts[1] in ("1mo", "1y"):
            return p0, f"prices_{parts[1]}"
        if len(parts) >= 2 and parts[1] == "macro_factors":
            return p0, "macro_factors"
        if len(parts) >= 2 and parts[1].startswith("_"):
            return p0, f"internal_{parts[1]}"
        return p0, "other"
    if p0 == "financial_news" and len(parts) >= 2 and parts[1] in ("US", "CN"):
        sub = parts[2] if len(parts) >= 3 else "news"
        return parts[1], f"news_{sub}"
    if p0 == "hierarchical_news_sector":
        sub = parts[1] if len(parts) >= 2 else "policy"
        return "US_CN_SHARED", f"policy_{sub}"
    if p0 == "century_pre2000" and len(parts) >= 2 and parts[1] in ("US", "CN"):
        sub = parts[2] if len(parts) >= 3 else "century"
        return parts[1], f"century_{sub}"
    return "GLOBAL", p0


def inventory_raw_2024_availability(
    raw_lake_dir: Path,
    *,
    extra_raw_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Inventory real 2024 raw data available on disk vs gaps needing public API harvest."""
    items_with_2024: list[dict[str, Any]] = []
    us_1d_years: list[int] = []
    cn_1d_years: list[int] = []

    def _scan_root(root_dir: Path, root_tag: str) -> None:
        if not root_dir.exists():
            return
        for root, dirs, files in os.walk(root_dir):
            # Skip huge per-stock cache directories (already aggregated into annual parquets)
            dirs[:] = [d for d in sorted(dirs) if d != "_per_stock_cache"]
            for fname in sorted(files):
                if not fname.endswith(".parquet"):
                    continue
                fp = Path(root) / fname
                if not fp.exists():
                    continue
                rel = str(fp.relative_to(root_dir))
                mkt, mod = _classify_lake_relpath(rel)
                stem = fp.stem
                if root_tag == "raw_lake" and mod == "prices_1d" and YEAR_FILE_RE.match(stem):
                    if mkt == "US":
                        us_1d_years.append(int(stem))
                    elif mkt == "CN":
                        cn_1d_years.append(int(stem))
                # Skip strictly pre-2024 pure-year files (e.g. 2000..2022) quickly
                if YEAR_FILE_RE.match(stem) and int(stem) < 2023:
                    continue
                info = inspect_parquet_temporal(fp, need_2024_exact_counts=True)
                n24 = int(info.get("in_2024_rows", 0))
                if n24 > 0:
                    items_with_2024.append(
                        dict(
                            source=root_tag,
                            relpath=rel,
                            market=mkt,
                            modality=mod,
                            size_bytes=int(fp.stat().st_size),
                            total_rows=int(info.get("num_rows", 0)),
                            in_2024_rows=n24,
                            post_2024_rows=int(info.get("post_2024_rows", 0)),
                            min_date=info.get("min_date"),
                            max_date=info.get("max_date"),
                        )
                    )

    _scan_root(raw_lake_dir, "raw_lake")
    for idx, ed in enumerate(extra_raw_dirs):
        _scan_root(ed, f"extra_{idx + 1}")

    def _sum_mod(mkt_set: set[str], prefix: str) -> tuple[int, list[str]]:
        matched = [
            it
            for it in items_with_2024
            if it["market"] in mkt_set and it["modality"].startswith(prefix)
        ]
        return sum(int(x["in_2024_rows"]) for x in matched), [x["relpath"] for x in matched]

    us_1d_24, us_1d_files = _sum_mod({"US"}, "prices_1d")
    cn_1d_24, cn_1d_files = _sum_mod({"CN"}, "prices_1d")
    us_intra_24, _ = _sum_mod({"US"}, "prices_1m")
    cn_intra_24, cn_intra_files = _sum_mod({"CN"}, "prices_1m")
    us_news_24, us_news_files = _sum_mod({"US"}, "news_")
    cn_news_24, cn_news_files = _sum_mod({"CN"}, "news_")
    us_macro_24, us_macro_files = _sum_mod({"US", "US_CN_SHARED"}, "macro_")
    policy_24, policy_files = _sum_mod({"US_CN_SHARED", "US", "CN"}, "policy_")
    century_us_24, century_us_files = _sum_mod({"US"}, "century_")
    century_cn_24, century_cn_files = _sum_mod({"CN"}, "century_")

    python_clients = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in (
            "pyarrow",
            "scipy",
            "urllib.request",
            "requests",
            "yfinance",
            "akshare",
            "fredapi",
        )
    }

    modality_matrix = [
        dict(
            market="US",
            modality="prices_1d",
            in_2024_rows=us_1d_24,
            max_year_on_disk=max(us_1d_years) if us_1d_years else None,
            status="READY_ON_DISK" if us_1d_24 > 500_000 else "MISSING_NEEDS_API",
            files=us_1d_files,
            api_plan=(
                "Fetch full 2024 OHLCV for active/delisted US universe via "
                "Yahoo Finance/yfinance or Polygon/Tiingo + survivorship audit; "
                "compute charts_v8 from 2024 OHLCV."
            ),
        ),
        dict(
            market="US",
            modality="prices_intraday_1m_to_4h",
            in_2024_rows=us_intra_24,
            status="READY_ON_DISK" if us_intra_24 > 0 else "MISSING_NEEDS_API",
            api_plan=(
                "Optional intraday microstructure extension (or fallback daily "
                "OHLCV proxy matching Dataset B continuous schema)."
            ),
        ),
        dict(
            market="US",
            modality="fundamentals_pit",
            in_2024_rows=0,
            status="MISSING_NEEDS_API",
            api_plan=(
                "SEC EDGAR CompanyFacts / Submissions JSON API (stdlib "
                "urllib.request with SEC User-Agent, strict filing_date <= "
                "session_date PIT alignment)."
            ),
        ),
        dict(
            market="US",
            modality="financial_news_and_transcripts",
            in_2024_rows=us_news_24,
            status="PARTIAL_ON_DISK" if us_news_24 > 0 else "MISSING_NEEDS_API",
            files=us_news_files,
            api_plan=(
                "On disk: institutional_wires (2024-04..2024-10), "
                "sp500_earnings_transcripts (covers 2024), fnspid (early Jan "
                "2024). Backfill Q1/Q4 wires via SEC 8-K / Finnhub / GDELT."
            ),
        ),
        dict(
            market="US",
            modality="macro_factors_and_policy_epu_emv",
            in_2024_rows=us_macro_24 + policy_24 + century_us_24,
            status="READY_ON_DISK"
            if (us_macro_24 + policy_24 + century_us_24) > 0
            else "MISSING_NEEDS_API",
            files=sorted(set(us_macro_files + policy_files + century_us_files)),
            api_plan=(
                "Verify FRED CSV / Ken French / Baker-Bloom-Davis EPU/EMV / "
                "Shiller / GPR coverage through 2024-12-31 (stdlib urllib CSV "
                "endpoints for any trailing months)."
            ),
        ),
        dict(
            market="CN",
            modality="prices_1d",
            in_2024_rows=cn_1d_24,
            max_year_on_disk=max(cn_1d_years) if cn_1d_years else None,
            status="READY_ON_DISK" if cn_1d_24 > 100_000 else "MISSING_NEEDS_API",
            files=cn_1d_files,
            api_plan=(
                "Already on disk (CN/1d/2024.parquet); derive charts_v8 "
                "features causally from 2024 OHLCV."
            ),
        ),
        dict(
            market="CN",
            modality="prices_intraday_1m_to_4h",
            in_2024_rows=cn_intra_24,
            status="READY_ON_DISK" if cn_intra_24 > 0 else "MISSING_NEEDS_API",
            files=cn_intra_files,
            api_plan="Already on disk across 1m/5m/15m/30m/1h/4h/1d for 2024.",
        ),
        dict(
            market="CN",
            modality="fundamentals_pit",
            in_2024_rows=0,
            status="MISSING_NEEDS_API",
            api_plan=(
                "Eastmoney Datacenter public JSON API (stdlib urllib.request) "
                "with strict NOTICE_DATE <= session_date PIT enforcement for "
                "810 CN A-share tickers."
            ),
        ),
        dict(
            market="CN",
            modality="financial_news_and_broker_research",
            in_2024_rows=cn_news_24,
            status="PARTIAL_ON_DISK" if cn_news_24 > 0 else "MISSING_NEEDS_API",
            files=cn_news_files,
            api_plan=(
                "On disk: eastmoney_broker_reports_810 covers 2024; "
                "jevm_cls_jinshi starts 2025-01-31 (no 2024 wire news). "
                "Supplement 2024 CN notices/wires via Eastmoney/CNINFO."
            ),
        ),
        dict(
            market="CN",
            modality="macro_and_policy_epu",
            in_2024_rows=policy_24 + century_cn_24,
            status="READY_ON_DISK" if (policy_24 + century_cn_24) > 0 else "MISSING_NEEDS_API",
            files=sorted(set(policy_files + century_cn_files)),
            api_plan=(
                "CN Mainland EPU + Global EPU + GPR + FRED US/Global macro "
                "already cover 2024 on disk."
            ),
        ),
    ]

    return dict(
        us_1d_years_on_disk=(min(us_1d_years), max(us_1d_years)) if us_1d_years else None,
        cn_1d_years_on_disk=(min(cn_1d_years), max(cn_1d_years)) if cn_1d_years else None,
        n_parquets_with_2024_rows=len(items_with_2024),
        python_clients=python_clients,
        modality_readiness=modality_matrix,
        files_with_2024_rows=items_with_2024,
    )


# ---------------------------------------------------------------------------
# Markdown Formatting & CLI
# ---------------------------------------------------------------------------


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render concise GitHub-flavored markdown tables for S22.8 and 2024 audits."""
    lines: list[str] = []
    if report.get("s228_counterfactuals"):
        lines.append("## S22.8 Exact Granular Six-Dimensions Counterfactual Audit")
        lines.append("")
        lines.append(
            "| Dataset | Mode | RankIC | PearsonIC | WtRankIC | SR0 | SR1 | SR2 | "
            "DD1 | Turnover | LinCost(bps) | ImpCost(bps) | Cap($M) | MAE | Top10|w| |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for entry in report["s228_counterfactuals"]:
            for r in entry["counterfactuals"]:
                dd1_pct = f"{r['dd1'] * 100.0:.2f}%" if r["dd1"] is not None else "n/a"
                lines.append(
                    f"| `{r['label']}` | `{r['mode']}` | {r['rank_ic']:+.5f} | "
                    f"{r['pearson_ic']:+.5f} | {r['weight_rank_ic']:+.5f} | "
                    f"{r['sr0']:+.3f} | {r['sr1']:+.3f} | {r['sr2']:+.3f} | "
                    f"{dd1_pct} | {r['turnover']:.4f} | {r['linear_cost_bps']:.2f} | "
                    f"{r['impact_cost_bps']:.2f} | {r['capacity_musd']:.2f} | "
                    f"{r['mae']:.6f} | {r['mean_top10_abs_w'] * 100.0:.2f}% |"
                )
        lines.append("")
        lines.append("### Prediction Amplitude & Concentration Forensics (`RAW_EXACT`)")
        lines.append("")
        lines.append(
            "| Dataset | N_obs | Sessions | min | max | std | p99 | p99.9 | Skew | "
            "Kurtosis | Max/p50(|p|) | Bot20%ADV W-Share | Corr(|w|,logADV) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for entry in report["s228_counterfactuals"]:
            pdg = entry["pred_diagnostics"]
            raw_r = next(x for x in entry["counterfactuals"] if x["mode"] == "RAW_EXACT")
            lines.append(
                f"| `{entry['label']}` | {pdg['n_obs']:,} | {pdg['n_sessions']} | "
                f"{pdg['min']:+.4f} | {pdg['max']:+.4f} | {pdg['std']:.5f} | "
                f"{pdg['p99']:+.4f} | {pdg['p999']:+.4f} | {pdg['skewness']:+.2f} | "
                f"{pdg['excess_kurtosis']:.1f} | {pdg['abs_max_over_p50']:.1f}x | "
                f"{raw_r['illiquid_bottom20_adv_w_share'] * 100.0:.2f}% | "
                f"{raw_r['corr_abs_w_log_adv']:+.4f} |"
            )
        lines.append("")

    if report.get("virginity_audits"):
        lines.append("## 2024 Holdout Virginity Verification (Packaged Dev/Selection Datasets)")
        lines.append("")
        lines.append(
            "| Dataset | Files Scanned | Parquets | NPZ | PT | Max Epoch Day | "
            "Max Date | Post-2023 Rows | Violations | Verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
        for v in report["virginity_audits"]:
            verdict = "PASS (SEALED <2024)" if v["virginity_passed"] else "FAIL (CONTAMINATED)"
            lines.append(
                f"| `{v['label']}` | {v['files_scanned']} | {v['parquet_files_scanned']} | "
                f"{v['npz_files_scanned']} | {v['pt_files_scanned']} | "
                f"{v['max_epoch_day_observed']} | {v['max_date_observed']} | "
                f"{v['post_2023_row_count']} | {v['violation_count']} | **{verdict}** |"
            )
        lines.append("")

    if report.get("raw_2024_inventory"):
        inv = report["raw_2024_inventory"]
        lines.append("## 2024 Raw Data Availability Matrix")
        lines.append("")
        lines.append("| Market | Modality | 2024 Rows On Disk | Status | Next Action / API Path |")
        lines.append("|---|---|---:|---|---|")
        for m in inv["modality_readiness"]:
            lines.append(
                f"| `{m['market']}` | `{m['modality']}` | {m['in_2024_rows']:,} | "
                f"**{m['status']}** | {m['api_plan']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Forensic S22.8 counterfactual audit and 2024 holdout virginity verifier."
    )
    ap.add_argument("--npz-modern", type=str, default=None, help="Path to v10 modern .npz file.")
    ap.add_argument(
        "--npz-continuo", type=str, default=None, help="Path to v10_continuo 1926 .npz file."
    )
    ap.add_argument("--market", type=str, default="US", choices=("US", "CN"))
    ap.add_argument("--n-trials-dsr", type=int, default=1)
    ap.add_argument(
        "--dataset-a-dir",
        type=str,
        default=None,
        help="Path to Dataset A (modern 2000-2023) packaged directory.",
    )
    ap.add_argument(
        "--dataset-b-dir",
        type=str,
        default=None,
        help="Path to Dataset B (continuous 1926-2023) packaged directory.",
    )
    ap.add_argument(
        "--raw-lake-dir",
        type=str,
        default=None,
        help="Path to raw multiframe market lake directory for 2024 inventory.",
    )
    ap.add_argument(
        "--extra-raw-dirs",
        type=str,
        default=None,
        help="Optional comma-separated extra raw cache directories to scan for 2024 data.",
    )
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON output path.")
    ap.add_argument("--markdown-out", type=str, default=None, help="Optional Markdown output path.")
    ns = ap.parse_args(argv)

    report: dict[str, Any] = dict(
        s228_counterfactuals=[],
        virginity_audits=[],
        raw_2024_inventory=None,
    )

    if ns.npz_modern:
        report["s228_counterfactuals"].append(
            audit_npz_counterfactuals(
                Path(ns.npz_modern).expanduser().resolve(),
                label="v10_modern_2000_2023",
                market=ns.market,
                n_trials_dsr=ns.n_trials_dsr,
            )
        )
    if ns.npz_continuo:
        report["s228_counterfactuals"].append(
            audit_npz_counterfactuals(
                Path(ns.npz_continuo).expanduser().resolve(),
                label="v10_continuo_1926_2023",
                market=ns.market,
                n_trials_dsr=ns.n_trials_dsr,
            )
        )

    if ns.dataset_a_dir:
        report["virginity_audits"].append(
            audit_dataset_virginity(
                Path(ns.dataset_a_dir).expanduser().resolve(),
                label="Dataset_A_modern_2000_2023",
            )
        )
    if ns.dataset_b_dir:
        report["virginity_audits"].append(
            audit_dataset_virginity(
                Path(ns.dataset_b_dir).expanduser().resolve(),
                label="Dataset_B_continuo_1926_2023",
            )
        )

    if ns.raw_lake_dir:
        extras = (
            [
                Path(p.strip()).expanduser().resolve()
                for p in ns.extra_raw_dirs.split(",")
                if p.strip()
            ]
            if ns.extra_raw_dirs
            else []
        )
        report["raw_2024_inventory"] = inventory_raw_2024_availability(
            Path(ns.raw_lake_dir).expanduser().resolve(),
            extra_raw_dirs=extras,
        )

    md_text = format_markdown_report(report)
    print(md_text, flush=True)

    if ns.json_out:
        out_p = Path(ns.json_out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if ns.markdown_out:
        md_p = Path(ns.markdown_out).expanduser().resolve()
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md_text, encoding="utf-8")

    # Non-zero exit if any packaged dev/selection dataset failed 2024 virginity seal
    if any(not v["virginity_passed"] for v in report["virginity_audits"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

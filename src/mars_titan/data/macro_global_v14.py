"""Dataset V14 Track 2 — Global Macro, Cross-Asset & Causal Systemic Risk block.

Produces the session-level ``macro_global_v14`` block (``[T, K]`` IEEE FP32 features +
``[T, K]`` ``uint8`` 0/1 observed mask, stored via :func:`write_feature_block`):

1. **8 Causal Systemic Risk Channels** (computed directly from the strictly causal equity
   panel returns ``[T, N]`` up to session ``t``):
   * ``sys_mahalanobis_turbulence_63d`` & ``sys_mahalanobis_turbulence_252d`` — Kritzman-Li
     (2010) Mahalanobis turbulence using Ledoit-Wolf (2004) analytically shrunk covariance over
     a strictly causal disjoint portfolio basis (or sector portfolios).
   * ``sys_pca_absorption_k1_252d``, ``sys_pca_absorption_k5_252d``,
     ``sys_pca_absorption_delta_21d`` — Kritzman-Li-Page-Rigobon (2011) rolling 252d PCA
     Absorption Ratio (market share, top-5 share, and 21d delta).
   * ``sys_cs_return_skew_1d``, ``sys_cs_return_kurt_1d``, ``sys_cs_left_tail_crash_frac``
     (``frac(r_i < -3 * sigma_i_63d(t-1))``).
2. **Declarative PIT External Macro & Factor Registry** discovering and ingesting all available
   CSV/Parquet series under ``external_v14/`` (``macros_fred``, ``macros_cboe``,
   ``macros_eastmoney``, ``macros_alfred_pit``, ``macros_philfed_rtdsm``, ``macros_cn``,
   ``factors_jkp``, ``factors_oap``, ``factors_aqr``, ``factors_kf``) plus optional
   ``external_v13`` macro directories:
   * Strict ``< 2024-01-01`` (``day_int < 19723``) fail-closed seal BEFORE any transform.
   * Strict PIT release-lag enforcement: daily = ``0d`` lag (``+1d`` for US-afternoon daily
     series aligned to CN sessions); monthly CN = ``+20d`` after month-end; monthly US = ``+15d``
     after month-end; quarterly = ``+35d``; ALFRED / PhilFed PIT tables enforce exact
     ``vintage_date / realtime_start <= session_date`` so future revisions NEVER leak!
   * Stationary causal transforms (252d z-score + 21d change / log-return / cum-return) with
     explicit ``uint8`` masks and automatic pruning of dead/constant/too-sparse channels logged
     to ``manifest.json``.
"""

from __future__ import annotations

import calendar
import csv
import datetime
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    SEALED_NAME_TOKEN,
    assert_pre2024_days,
    epoch_day_to_iso,
    refuse_sealed_path,
    write_feature_block,
)

__all__ = [
    "EXTERNAL_SUBDIR_SPECS",
    "PRE_2024_EPOCH_DAY",
    "SYSTEMIC_RISK_FEATURE_NAMES",
    "ExternalSeriesRecord",
    "MacroBuildResult",
    "align_pit_vintages_to_sessions",
    "align_series_with_lag",
    "compute_macro_global_v14",
    "compute_systemic_risk_channels",
    "discover_external_macro_series",
    "ledoit_wolf_shrink_cov",
    "materialize_macro_global_v14",
]

SYSTEMIC_RISK_FEATURE_NAMES: tuple[str, ...] = (
    "sys_mahalanobis_turbulence_63d",
    "sys_mahalanobis_turbulence_252d",
    "sys_pca_absorption_k1_252d",
    "sys_pca_absorption_k5_252d",
    "sys_pca_absorption_delta_21d",
    "sys_cs_return_skew_1d",
    "sys_cs_return_kurt_1d",
    "sys_cs_left_tail_crash_frac",
)

EXTERNAL_SUBDIR_SPECS: tuple[str, ...] = (
    "macros_cboe",
    "macros_fred",
    "macros_eastmoney",
    "macros_alfred_pit",
    "macros_philfed_rtdsm",
    "macros_cn",
    "factors_jkp",
    "factors_oap",
    "factors_aqr",
    "factors_kf",
)

SeriesKind = Literal["level", "price", "return"]
SeriesFreq = Literal["daily", "weekly", "monthly", "quarterly", "pit_vintage"]

# Known FRED price-like (non-negative trending) IDs that should use log-returns + log z-score
_FRED_PRICE_PREFIXES: tuple[str, ...] = (
    "DEX",
    "DTWEX",
    "DCOIL",
    "DHHNGSP",
    "GASREGW",
    "NASDAQCOM",
    "PALUM",
    "PBARL",
    "PCOAL",
    "PCOPP",
    "PIORE",
    "PMAIZ",
    "PNICK",
    "PRUBB",
    "PSOYB",
    "PSUGA",
    "PWHEA",
    "PZINC",
    "WPU",
    "CCUSMA",
)

_FRED_CN_TOKENS: tuple[str, ...] = ("CNM",)
# P0-5: Non-vintage final-revised FRED monthly/weekly series dropped in favor of true PIT
# PhilFed RTDSM + ALFRED vintages (prevents lookahead revisions & premature +15d release lag!).
_NON_VINTAGE_REVISED_FRED_IDS: frozenset[str] = frozenset(
    {
        "M2SL",
        "INDPRO",
        "UNRATE",
        "CPILFESL",
        "UMCSENT",
        "GEPUCURRENT",
        "ICSA",
    }
)
# P0-5: Exact 1.0 FRED alias of INTDSRCNM193N (same OECD/FRED China rate series)
_EXACT_DUPLICATE_FRED_IDS: frozenset[str] = frozenset({"IRSTCI01CNM156N"})
_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})")


def _is_non_vintage_revised_fred(sid: str) -> bool:
    """Return True iff `sid` is one of the 8 dropped final-revised FRED monthly/weekly series."""
    up = sid.strip().upper().removeprefix("FRED_")
    return up in _NON_VINTAGE_REVISED_FRED_IDS or up.startswith("CHNCPI")


@dataclass(frozen=True)
class ExternalSeriesRecord:
    """One sealed, pre-2024 external macro or factor series ready for PIT alignment."""

    name: str
    source_path: str
    group: str
    kind: SeriesKind
    freq: SeriesFreq
    region: Literal["US", "CN", "GLOBAL"]
    obs_epochs: np.ndarray  # int64 [M]
    values: np.ndarray  # float64 [M]
    vintage_epochs: np.ndarray | None = None  # int64 [M] when PIT vintage or explicit pub_date
    explicit_lag_days: int | None = None
    max_stale_days: int | None = None


@dataclass(frozen=True)
class MacroBuildResult:
    """Output bundle of :func:`compute_macro_global_v14`."""

    features: np.ndarray  # float32 [T, K]
    mask: np.ndarray  # uint8 [T, K]
    feature_names: tuple[str, ...]
    provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# Ledoit-Wolf shrinkage covariance & 8 strictly causal systemic risk channels
# ---------------------------------------------------------------------------


def ledoit_wolf_shrink_cov(x: np.ndarray, *, min_shrink: float = 1e-3) -> np.ndarray:
    """Analytical Ledoit-Wolf (2004) shrinkage of sample covariance toward scaled identity.

    ``x`` is a ``[n, P]`` matrix of finite observations (returns). Guaranteed symmetric
    positive-definite whenever ``trace(S) > 0`` (adds tiny diagonal stabilizer otherwise).
    """
    arr = np.asarray(x, dtype=np.float64)
    n, p = int(arr.shape[0]), int(arr.shape[1])
    if p == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n < 2:
        return np.eye(p, dtype=np.float64) * 1e-4
    xc = arr - arr.mean(axis=0, keepdims=True)
    s_mat = (xc.T @ xc) / float(n)
    mu_tr = float(np.trace(s_mat)) / float(p)
    if not np.isfinite(mu_tr) or mu_tr <= 1e-18:
        return np.eye(p, dtype=np.float64) * 1e-6
    f_mat = np.eye(p, dtype=np.float64) * mu_tr
    diff = s_mat - f_mat
    d2 = float(np.sum(diff * diff)) / float(p)
    # b2_bar = (1 / (n^2 * P)) * sum_u ||x_u x_u^T - S||_F^2
    row_sq = np.sum(xc * xc, axis=1)
    s_frob2 = float(np.sum(s_mat * s_mat))
    b2_bar = (float(np.sum(row_sq * row_sq)) - float(n) * s_frob2) / float(n * n * p)
    b2 = max(0.0, min(b2_bar, d2))
    delta = float(np.clip(b2 / max(d2, 1e-18), float(min_shrink), 1.0)) if d2 > 1e-18 else 1.0
    sigma = (1.0 - delta) * s_mat + delta * f_mat
    return 0.5 * (sigma + sigma.T)


def _build_causal_portfolio_basis(
    ret: np.ndarray,
    ret_ok: np.ndarray,
    sector_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a full-rank, strictly causal ``[T, P]`` portfolio return matrix & valid mask.

    * If ``sector_ids`` provides ``>= 6`` non-empty sectors, computes equal-weighted sector
      portfolio returns at each session ``t`` (strictly causal).
    * Else if ``N <= 20``, uses the ``N`` individual asset series directly (filling isolated
      missing cells inside a session with that session's cross-sectional mean).
    * Else (``N > 20``), builds ``P = 16`` mutually disjoint strictly causal ``4 x 4``
      characteristic-sorted portfolios using ONLY ``<= t - 1`` trailing volatility quartiles ×
      trailing 21d cumulative return quartiles applied to session ``t`` returns.
    """
    t_len, n_a = ret.shape
    if sector_ids is not None:
        sec = np.asarray(sector_ids, dtype=np.int64)
        uniq_sec = [int(s) for s in np.unique(sec).tolist() if int(s) >= 0]
        if len(uniq_sec) >= 6:
            p = len(uniq_sec)
            rp = np.full((t_len, p), np.nan, dtype=np.float64)
            for j, sid in enumerate(uniq_sec):
                cols = sec == sid
                ok_s = ret_ok[:, cols]
                cnt = ok_s.sum(axis=1)
                has = cnt >= 1
                if bool(has.any()):
                    rp[has, j] = (ret[has][:, cols] * ok_s[has]).sum(axis=1) / cnt[has]
            # Require at least half the sectors observed on a session
            row_ok = np.isfinite(rp).sum(axis=1) >= max(4, p // 2)
            # Fill sparse missing sector cells strictly within session t using session mean
            for t in np.nonzero(row_ok)[0].tolist():
                fin = np.isfinite(rp[t])
                if not bool(fin.all()):
                    rp[t, ~fin] = float(rp[t, fin].mean())
            return rp, row_ok

    if n_a <= 20:
        rp = np.where(ret_ok, ret, np.nan)
        row_ok = ret_ok.sum(axis=1) >= max(2, min(4, n_a))
        for t in np.nonzero(row_ok)[0].tolist():
            fin = np.isfinite(rp[t])
            if not bool(fin.all()):
                rp[t, ~fin] = float(rp[t, fin].mean())
        return rp, row_ok

    # N > 20: 16 disjoint strictly causal 4x4 (trailing vol quartile x trailing ret21 quartile)
    p = 16
    rp = np.full((t_len, p), np.nan, dtype=np.float64)
    row_ok = np.zeros((t_len,), dtype=bool)
    clean_r = np.where(ret_ok, ret, 0.0)
    cs_r = np.cumsum(clean_r, axis=0)
    cs_r2 = np.cumsum(clean_r * clean_r, axis=0)
    cs_c = np.cumsum(ret_ok.astype(np.int64), axis=0)

    def _rsum(cs: np.ndarray, w: int) -> np.ndarray:
        out = cs.copy()
        if t_len > w:
            out[w:] -= cs[:-w]
        return out

    s21 = _rsum(cs_r, 21)
    c21 = _rsum(cs_c, 21)
    s63 = _rsum(cs_r, 63)
    s63_2 = _rsum(cs_r2, 63)
    c63 = _rsum(cs_c, 63)
    m63 = s63 / np.maximum(c63, 1)
    v63 = np.maximum(s63_2 / np.maximum(c63, 1) - m63 * m63, 0.0)

    for t in range(15, t_len):
        # Strictly t - 1 characteristics applied to session t returns -> exact 0.0 future leakage
        eligible = ret_ok[t] & (c21[t - 1] >= 10) & (c63[t - 1] >= 14)
        idx = np.nonzero(eligible)[0]
        if idx.size < 16:
            continue
        vol_prev = v63[t - 1, idx]
        mom_prev = s21[t - 1, idx]
        rt = ret[t, idx]
        # Deterministic rank-based 4x4 disjoint partition (handles ties cleanly)
        r_vol = np.argsort(np.argsort(vol_prev, kind="mergesort"), kind="mergesort")
        q_vol = np.minimum((4 * r_vol) // idx.size, 3)
        cell_ret = np.full((p,), np.nan, dtype=np.float64)
        for qv in range(4):
            sel_v = q_vol == qv
            sub_idx = np.nonzero(sel_v)[0]
            if sub_idx.size < 4:
                continue
            r_mom = np.argsort(np.argsort(mom_prev[sub_idx], kind="mergesort"), kind="mergesort")
            q_mom = np.minimum((4 * r_mom) // sub_idx.size, 3)
            for qm in range(4):
                sel_m = sub_idx[q_mom == qm]
                if sel_m.size > 0:
                    cell_ret[qv * 4 + qm] = float(rt[sel_m].mean())
        fin = np.isfinite(cell_ret)
        if int(fin.sum()) >= 12:
            if not bool(fin.all()):
                cell_ret[~fin] = float(cell_ret[fin].mean())
            rp[t] = cell_ret
            row_ok[t] = True
    return rp, row_ok


def compute_systemic_risk_channels(
    returns: np.ndarray,
    *,
    session_epochs: np.ndarray | Sequence[int] | None = None,
    sector_ids: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 8 strictly causal session-level systemic risk channels ``([T, 8], [T, 8])``.

    ``returns`` is ``[T, N]`` daily equity log/simple returns (``NaN`` where asset has no bar).
    """
    if session_epochs is not None:
        assert_pre2024_days(np.asarray(session_epochs, dtype=np.int64), "systemic_risk sessions")
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"returns must be 2-D [T, N]; got {r.shape}")
    t_len, n_a = int(r.shape[0]), int(r.shape[1])
    out = np.full((t_len, 8), np.nan, dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return np.zeros((t_len, 8), dtype=np.float32), np.zeros((t_len, 8), dtype=np.uint8)

    ret_ok = np.isfinite(r)
    r_cl = np.where(ret_ok, np.clip(r, -2.0, 2.0), 0.0)

    # 1. Causal portfolio basis [T, P] for Mahalanobis Turbulence & PCA Absorption Ratio
    rp, rp_ok = _build_causal_portfolio_basis(r_cl, ret_ok, sector_ids=sector_ids)
    p = int(rp.shape[1])

    # Pre-index valid portfolio rows for O(1) window slicing
    for t in range(t_len):
        if not rp_ok[t]:
            continue
        x_t = rp[t]
        # 1a. 63d Mahalanobis Turbulence: prior window [max(0, t-63) .. t-1] -> evaluate x_t
        lo63 = max(0, t - 63)
        ok63 = rp_ok[lo63:t]
        if int(ok63.sum()) >= 32:
            win63 = rp[lo63:t][ok63]
            mu63 = win63.mean(axis=0)
            cov63 = ledoit_wolf_shrink_cov(win63)
            d63 = x_t - mu63
            try:
                sol63 = np.linalg.solve(cov63, d63)
                md2_63 = max(0.0, float(np.dot(d63, sol63)) / float(max(p, 1)))
                out[t, 0] = min(float(np.log1p(md2_63)), 12.0)
            except np.linalg.LinAlgError:
                pass

        # 1b. 252d Mahalanobis Turbulence: prior window [max(0, t-252) .. t-1]
        lo252 = max(0, t - 252)
        ok252_prev = rp_ok[lo252:t]
        if int(ok252_prev.sum()) >= 126:
            win252_p = rp[lo252:t][ok252_prev]
            mu252 = win252_p.mean(axis=0)
            cov252 = ledoit_wolf_shrink_cov(win252_p)
            d252 = x_t - mu252
            try:
                sol252 = np.linalg.solve(cov252, d252)
                md2_252 = max(0.0, float(np.dot(d252, sol252)) / float(max(p, 1)))
                out[t, 1] = min(float(np.log1p(md2_252)), 12.0)
            except np.linalg.LinAlgError:
                pass

        # 1c. Rolling 252d PCA Absorption Ratio over [max(0, t-251) .. t]
        lo_ar = max(0, t - 251)
        ok_ar = rp_ok[lo_ar : t + 1]
        if int(ok_ar.sum()) >= 126:
            win_ar = rp[lo_ar : t + 1][ok_ar]
            cov_ar = ledoit_wolf_shrink_cov(win_ar)
            evals = np.linalg.eigvalsh(cov_ar)
            evals = np.maximum(evals[::-1], 0.0)
            tot = float(evals.sum())
            if tot > 1e-18:
                out[t, 2] = float(np.clip(evals[0] / tot, 0.0, 1.0))
                k5 = min(5, evals.size)
                out[t, 3] = float(np.clip(evals[:k5].sum() / tot, 0.0, 1.0))

    # 1d. 21-session Absorption Ratio delta: AR5(t) - AR5(t - 21)
    if t_len > 21:
        both = np.isfinite(out[21:, 3]) & np.isfinite(out[:-21, 3])
        out[21:, 4] = np.where(both, np.clip(out[21:, 3] - out[:-21, 3], -1.0, 1.0), np.nan)

    # 2. Cross-sectional skew, excess kurtosis & left-tail crash fraction (r < -3*sigma_63(t-1))
    # Causal rolling 63d per-asset std strictly up to t - 1 (no self-masking on crash day!)
    cs_r = np.cumsum(r_cl, axis=0)
    cs_r2 = np.cumsum(r_cl * r_cl, axis=0)
    cs_c = np.cumsum(ret_ok.astype(np.int64), axis=0)
    w_r, w_r2, w_c = cs_r.copy(), cs_r2.copy(), cs_c.copy()
    if t_len > 63:
        w_r[63:] -= cs_r[:-63]
        w_r2[63:] -= cs_r2[:-63]
        w_c[63:] -= cs_c[:-63]
    mu_a = w_r / np.maximum(w_c, 1)
    var_a = np.maximum(w_r2 / np.maximum(w_c, 1) - mu_a * mu_a, 0.0)
    sd_a = np.sqrt(var_a)

    for t in range(t_len):
        ok_t = ret_ok[t]
        n_ok = int(ok_t.sum())
        if n_ok >= 6:
            rt = r_cl[t, ok_t]
            mu = float(rt.mean())
            dev = rt - mu
            m2 = float(np.mean(dev * dev))
            if m2 > 1e-16:
                m3 = float(np.mean(dev * dev * dev))
                m4 = float(np.mean((dev * dev) * (dev * dev)))
                out[t, 5] = float(np.clip(m3 / (m2 * np.sqrt(m2)), -6.0, 6.0))
                out[t, 6] = float(np.clip(m4 / (m2 * m2) - 3.0, -3.0, 25.0))
            else:
                out[t, 5] = 0.0
                out[t, 6] = 0.0
        if t >= 1:
            elig = ok_t & (w_c[t - 1] >= 21) & (sd_a[t - 1] > 1e-8)
            n_el = int(elig.sum())
            if n_el >= 6:
                crashed = r_cl[t, elig] < (-3.0 * sd_a[t - 1, elig])
                out[t, 7] = float(crashed.sum()) / float(n_el)

    mask = np.isfinite(out)
    feats = np.where(mask, out, 0.0).astype(np.float32)
    return feats, mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# Strict PIT alignment & release-lag enforcement
# ---------------------------------------------------------------------------


def _month_end_epochs(epochs: np.ndarray) -> np.ndarray:
    """Map each epoch day to the last calendar day of its month (int64 epoch days)."""
    months = np.asarray(epochs, dtype=np.int64).astype("datetime64[D]").astype("datetime64[M]")
    return (months + np.timedelta64(1, "M")).astype("datetime64[D]").astype(np.int64) - 1


def _parse_date_strings_to_epochs(
    raw: Sequence[Any] | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized parser of ISO/date-like values to int64 epoch days ``(epochs, valid)``."""
    ser = (
        raw
        if isinstance(raw, pd.Series)
        else pd.Series(list(raw) if not isinstance(raw, np.ndarray) else raw)
    )
    n = int(len(ser))
    out = np.zeros(n, dtype=np.int64)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return out, ok

    # Fast vectorized path for ISO YYYY-MM-DD strings and native datetime/Timestamp columns
    if pd.api.types.is_datetime64_any_dtype(ser):
        dt_ns = ser.dt.tz_localize(None) if getattr(ser.dt, "tz", None) is not None else ser
        vals = dt_ns.to_numpy(dtype="datetime64[D]")
        ok = ~np.isnat(vals)
        out[ok] = vals[ok].astype(np.int64)
        return out, ok

    s_str = ser.astype("string").str.strip()
    iso_slice = s_str.str.slice(0, 10)
    parsed = pd.to_datetime(iso_slice, format="%Y-%m-%d", errors="coerce")
    vals = parsed.to_numpy(dtype="datetime64[D]")
    ok = ~np.isnat(vals)
    out[ok] = vals[ok].astype(np.int64)
    if bool(ok.all()):
        return out, ok

    # Fallback ONLY for non-ISO rows (YYYYMMDD, YYYYMM, Python date objects, etc.)
    epoch_ref = datetime.date(1970, 1, 1)
    for i in np.nonzero(~ok)[0].tolist():
        val = ser.iloc[i]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        if isinstance(val, (datetime.datetime, pd.Timestamp)):
            if pd.isna(val):
                continue
            out[i] = (val.date() - epoch_ref).days
            ok[i] = True
            continue
        if isinstance(val, datetime.date):
            out[i] = (val - epoch_ref).days
            ok[i] = True
            continue
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "nat", "null", "<na>"):
            continue
        m = _DATE_RE.match(s)
        if m:
            try:
                d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                out[i] = (d - epoch_ref).days
                ok[i] = True
                continue
            except ValueError:
                pass
        if len(s) == 8 and s.isdigit():
            try:
                d = datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
                out[i] = (d - epoch_ref).days
                ok[i] = True
                continue
            except ValueError:
                pass
        if len(s) == 6 and s.isdigit():
            y, mo = int(s[:4]), int(s[4:6])
            if 1900 <= y <= 2100 and 1 <= mo <= 12:
                d = datetime.date(y, mo, calendar.monthrange(y, mo)[1])
                out[i] = (d - epoch_ref).days
                ok[i] = True
    return out, ok


def align_pit_vintages_to_sessions(
    obs_epochs: np.ndarray,
    vintage_epochs: np.ndarray,
    values: np.ndarray,
    session_epochs: np.ndarray,
    *,
    max_stale_days: int = 180,
) -> np.ndarray:
    """Exact PIT vintage alignment (ALFRED / PhilFed RTDSM / explicit ``pub_date``).

    On session ``d``, ONLY rows with ``vintage_epoch <= d`` are visible. Among visible rows,
    returns the latest revision (largest ``vintage_epoch <= d``) of the latest reference period
    (largest ``obs_epoch`` available as of ``d``). Guaranteed ``0.0`` leakage from any future
    vintage or revision dated ``> d``.
    """
    oe = np.asarray(obs_epochs, dtype=np.int64)
    ve = np.asarray(vintage_epochs, dtype=np.int64)
    vv = np.asarray(values, dtype=np.float64)
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(oe, "PIT vintage obs_epochs")
    assert_pre2024_days(ve, "PIT vintage vintage_epochs")
    assert_pre2024_days(se, "PIT session_epochs")

    out = np.full(se.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(vv)
    if not bool(ok.any()) or se.size == 0:
        return out
    oe, ve, vv = oe[ok], ve[ok], vv[ok]

    # Sweep strictly chronologically by vintage_date (ties broken by obs_date ascending)
    order = np.lexsort((oe, ve))
    oe, ve, vv = oe[order], ve[order], vv[order]

    uniq_v, split_starts = np.unique(ve, return_index=True)
    as_of_val = np.empty(uniq_v.size, dtype=np.float64)
    state: dict[int, float] = {}
    max_obs_seen = -(10**9)
    for idx_v in range(uniq_v.size):
        lo = int(split_starts[idx_v])
        hi = int(split_starts[idx_v + 1]) if idx_v + 1 < uniq_v.size else int(ve.size)
        for k in range(lo, hi):
            o_k = int(oe[k])
            state[o_k] = float(vv[k])
            if o_k > max_obs_seen:
                max_obs_seen = o_k
        as_of_val[idx_v] = state[max_obs_seen]

    pos = np.searchsorted(uniq_v, se, side="right") - 1
    valid = pos >= 0
    safe = np.where(valid, pos, 0)
    age = se - uniq_v[safe]
    valid &= (age <= int(max_stale_days)) & np.isfinite(as_of_val[safe])
    out[valid] = as_of_val[safe[valid]]
    return out


def align_series_with_lag(
    rec: ExternalSeriesRecord,
    session_epochs: np.ndarray,
    *,
    market: Literal["US", "CN"] = "US",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align one :class:`ExternalSeriesRecord` to ``session_epochs`` with strict PIT lag."""
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"align {rec.name} session_epochs")
    assert_pre2024_days(rec.obs_epochs, f"align {rec.name} obs_epochs")
    if rec.vintage_epochs is not None:
        assert_pre2024_days(rec.vintage_epochs, f"align {rec.name} vintage_epochs")

    mkt = str(market).strip().upper()
    if rec.vintage_epochs is not None:
        max_stale = int(
            rec.max_stale_days or (180 if rec.freq in ("quarterly", "pit_vintage") else 120)
        )
        aligned = align_pit_vintages_to_sessions(
            rec.obs_epochs,
            rec.vintage_epochs,
            rec.values,
            se,
            max_stale_days=max_stale,
        )
        return aligned, {"rule": "exact_pit_vintage_le_session", "max_stale_days": max_stale}

    # Non-vintage series: determine deterministic release lag
    ok = np.isfinite(rec.values)
    if not bool(ok.any()) or se.size == 0:
        return np.full(se.shape, np.nan, dtype=np.float64), {"rule": "empty"}
    oe = rec.obs_epochs[ok]
    vv = rec.values[ok]
    order = np.argsort(oe, kind="mergesort")
    oe, vv = oe[order], vv[order]
    if oe.size > 1:
        keep = np.ones(oe.size, dtype=bool)
        keep[:-1] = oe[:-1] != oe[1:]
        oe, vv = oe[keep], vv[keep]

    if rec.freq == "daily":
        # P0-3: any non-CN daily series (US, Europe, CME/COMEX futures, FX H.10, BDI) closes
        # 5-15h AFTER CN 07:00 UTC close -> require strictly causal +1 calendar day lag on CN!
        default_lag = 1 if (mkt == "CN" and rec.region != "CN") else 0
        lag_days = default_lag if rec.explicit_lag_days is None else int(rec.explicit_lag_days)
        avail = oe + lag_days
        max_stale = int(rec.max_stale_days or 10)
    elif rec.freq == "weekly":
        lag_days = 5 if rec.explicit_lag_days is None else int(rec.explicit_lag_days)
        avail = oe + lag_days
        max_stale = int(rec.max_stale_days or 21)
    elif rec.freq == "monthly":
        # CN monthly macro: +20 calendar days after month-end; US/Global monthly: +15 calendar days
        default_lag = 20 if rec.region == "CN" else 15
        lag_days = default_lag if rec.explicit_lag_days is None else int(rec.explicit_lag_days)
        avail = _month_end_epochs(oe) + lag_days
        max_stale = int(rec.max_stale_days or 95)
    else:  # quarterly
        default_lag = 30 if rec.region == "CN" else 35
        lag_days = default_lag if rec.explicit_lag_days is None else int(rec.explicit_lag_days)
        avail = _month_end_epochs(oe) + lag_days
        max_stale = int(rec.max_stale_days or 160)

    # Session d observes only prints with available_date <= d
    pos = np.searchsorted(avail, se, side="right") - 1
    valid = pos >= 0
    safe = np.where(valid, pos, 0)
    age = se - avail[safe]
    valid &= (age <= max_stale) & np.isfinite(vv[safe])
    out = np.full(se.shape, np.nan, dtype=np.float64)
    out[valid] = vv[safe[valid]]
    return out, {
        "rule": f"{rec.freq}_lag_{lag_days}d",
        "lag_days": lag_days,
        "max_stale_days": max_stale,
    }


def _transform_aligned_series(
    name: str,
    values: np.ndarray,
    kind: SeriesKind,
    *,
    z_window: int = 252,
    z_min_obs: int = 20,
    chg_lag: int = 21,
) -> list[tuple[str, np.ndarray]]:
    """Transform one PIT-aligned ``[T]`` series into strictly causal stationary channels."""
    v = np.asarray(values, dtype=np.float64)
    t_len = int(v.size)
    ok = np.isfinite(v)

    def _causal_zscore(arr: np.ndarray, arr_ok: np.ndarray) -> np.ndarray:
        out = np.full(t_len, np.nan, dtype=np.float64)
        if t_len == 0:
            return out
        w = max(2, int(z_window))
        padded = np.concatenate(
            (np.full(w - 1, np.nan, dtype=np.float64), np.where(arr_ok, arr, np.nan))
        )
        win = sliding_window_view(padded, w)  # [T, W], strictly <= t
        win_ok = np.isfinite(win)
        cnt = win_ok.sum(axis=1)
        clean = np.where(win_ok, win, 0.0)
        mean = clean.sum(axis=1) / np.maximum(cnt, 1)
        diff = np.where(win_ok, win - mean[:, None], 0.0)
        var = (diff * diff).sum(axis=1) / np.maximum(cnt - 1, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
        ready = arr_ok & (cnt >= int(z_min_obs))
        pos_sd = ready & (sd > 1e-12)
        out[ready] = 0.0
        out[pos_sd] = np.clip((arr[pos_sd] - mean[pos_sd]) / sd[pos_sd], -6.0, 6.0)
        return out

    if kind == "return":
        ret1 = np.where(ok, np.clip(v, -0.5, 0.5), np.nan)
        cum21 = np.full(t_len, np.nan, dtype=np.float64)
        if t_len > 0:
            w_c = max(1, int(chg_lag))
            padded = np.concatenate(
                (np.full(w_c - 1, np.nan, dtype=np.float64), np.where(ok, v, np.nan))
            )
            win = sliding_window_view(padded, w_c)
            win_ok = np.isfinite(win)
            cnt = win_ok.sum(axis=1)
            s = np.where(win_ok, win, 0.0).sum(axis=1)
            ready = ok & (cnt >= min(10, w_c))
            # P1-4: strictly causal smooth asinh compression eliminates ±8 tail saturation
            cum21[ready] = np.arcsinh(np.clip(s[ready], -2.0, 2.0) / 0.05)
        return [(f"{name}__ret1", ret1), (f"{name}__cum21", cum21)]

    if kind == "price":
        pos_ok = ok & (v > 0.0)
        log_v = np.where(pos_ok, np.log(np.where(pos_ok, v, 1.0)), np.nan)
        z252 = _causal_zscore(log_v, pos_ok)
        ret21 = np.full(t_len, np.nan, dtype=np.float64)
        if t_len > chg_lag:
            both = pos_ok[chg_lag:] & pos_ok[:-chg_lag]
            ret21[chg_lag:] = np.where(
                both, np.clip(log_v[chg_lag:] - log_v[:-chg_lag], -2.0, 2.0), np.nan
            )
        return [(f"{name}__z252", z252), (f"{name}__ret21", ret21)]

    # kind == "level"
    z252 = _causal_zscore(v, ok)
    chg21 = np.full(t_len, np.nan, dtype=np.float64)
    if t_len > chg_lag:
        both = ok[chg_lag:] & ok[:-chg_lag]
        # P1-4: strictly causal monotone asinh compression prevents ZIRP/step-series ±8 clipping
        chg21[chg_lag:] = np.where(
            both,
            np.arcsinh(np.clip(v[chg_lag:] - v[:-chg_lag], -50.0, 50.0) / 0.02),
            np.nan,
        )
    return [(f"{name}__z252", z252), (f"{name}__chg21", chg21)]


# ---------------------------------------------------------------------------
# Declarative External Directory Discovery (CSV / Parquet / V13 raw cache)
# ---------------------------------------------------------------------------


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def _infer_freq(obs_epochs: np.ndarray, *, name_hint: str = "") -> SeriesFreq:
    up = name_hint.upper()
    if (
        up.endswith(("USDM", "CNM657N", "CNM665S", "CNM618N", "CNM193N", "CNM156N"))
        or "MONTHLY" in up
    ):
        return "monthly"
    if up.endswith("W") and up in ("GASREGW",):
        return "weekly"
    if obs_epochs.size >= 3:
        uniq = np.unique(obs_epochs)
        if uniq.size >= 3:
            med_gap = float(np.median(np.diff(uniq)))
            if med_gap <= 5.0:
                return "daily"
            if med_gap <= 10.0:
                return "weekly"
            if med_gap <= 45.0:
                return "monthly"
            return "quarterly"
    return "daily"


def _read_table_df(path: Path) -> pd.DataFrame:
    refuse_sealed_path(path)
    if path.suffix.lower() == ".parquet":
        return pq.read_table(path).to_pandas()
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported table format: {path}")


_SKIP_META_COL_TOKENS: tuple[str, ...] = (
    "date",
    "period",
    "label",
    "secid",
    "fqt",
    "name",
    "code",
    "id",
    "freq",
    "location",
    "weight",
    "latest_record",
    "is_new",
    "nlong",
    "nshort",
    "signallag",
    "port",
    "city",
    "time",
    "next_sh_rate",
    "next_sz_rate",
)


def _extract_single_series_from_df(
    df: pd.DataFrame,
    *,
    name: str,
    source_path: str,
    group: str,
    kind: SeriesKind,
    region: Literal["US", "CN", "GLOBAL"],
    freq_override: SeriesFreq | None = None,
    preferred_val_cols: Sequence[str] = ("close", "value"),
    max_cols: int = 4,
) -> list[ExternalSeriesRecord]:
    """Parse standard single-series, PIT-vintage, or multi-column macro DataFrame."""
    cols = list(df.columns)
    low_map = {c.lower(): c for c in cols}

    # Check for PIT vintage schema: (obs_date, vintage_date / realtime_start, value)
    v_col = next(
        (
            low_map[k]
            for k in (
                "vintage_date",
                "realtime_start",
                "pub_date",
                "release_date",
                "publish_date",
                "notice_date",
            )
            if k in low_map
        ),
        None,
    )
    o_col = next(
        (
            low_map[k]
            for k in (
                "obs_date",
                "date",
                "report_date",
                "trade_date",
                "solar_date",
                "observation_date",
            )
            if k in low_map
        ),
        None,
    )
    if o_col is None:
        return []
    obs_ep, obs_ok = _parse_date_strings_to_epochs(df[o_col])
    if bool(obs_ok.any()):
        assert_pre2024_days(obs_ep[obs_ok], f"{source_path}:{o_col}")
    vint_ep: np.ndarray | None = None
    if v_col is not None:
        ve, vok = _parse_date_strings_to_epochs(df[v_col])
        if bool(vok.any()):
            assert_pre2024_days(ve[vok], f"{source_path}:{v_col}")
        obs_ok &= vok
        vint_ep = ve

    # Choose value column(s)
    chosen_col = next((low_map[k] for k in preferred_val_cols if k in low_map), None)
    if chosen_col is None:
        skip = {o_col, v_col} | {
            c for c in cols if any(tok in c.lower() for tok in _SKIP_META_COL_TOKENS)
        }
        num_cols = [c for c in cols if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            for c in cols:
                if c not in skip:
                    ser = pd.to_numeric(df[c], errors="coerce")
                    if int(ser.notna().sum()) >= 2:
                        num_cols.append(c)
        if not num_cols:
            return []
        if len(num_cols) == 1:
            chosen_col = num_cols[0]
        else:
            out: list[ExternalSeriesRecord] = []
            for c in num_cols[: int(max_cols)]:
                vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                use = obs_ok & np.isfinite(vals)
                if int(use.sum()) < 2:
                    continue
                freq = freq_override or (
                    "pit_vintage"
                    if vint_ep is not None
                    else _infer_freq(obs_ep[use], name_hint=name)
                )
                out.append(
                    ExternalSeriesRecord(
                        name=f"{name}_{_slug(c)}",
                        source_path=source_path,
                        group=group,
                        kind=kind,
                        freq=freq,
                        region=region,
                        obs_epochs=obs_ep[use],
                        values=vals[use],
                        vintage_epochs=vint_ep[use] if vint_ep is not None else None,
                    )
                )
            return out

    vals = pd.to_numeric(df[chosen_col], errors="coerce").to_numpy(dtype=np.float64)
    use = obs_ok & np.isfinite(vals)
    if int(use.sum()) < 2:
        return []
    freq = freq_override or (
        "pit_vintage" if vint_ep is not None else _infer_freq(obs_ep[use], name_hint=name)
    )
    return [
        ExternalSeriesRecord(
            name=name,
            source_path=source_path,
            group=group,
            kind=kind,
            freq=freq,
            region=region,
            obs_epochs=obs_ep[use],
            values=vals[use],
            vintage_epochs=vint_ep[use] if vint_ep is not None else None,
        )
    ]


def _discover_jkp_themes(
    jkp_dir: Path,
    *,
    market: Literal["US", "CN"],
) -> list[ExternalSeriesRecord]:
    out: list[ExternalSeriesRecord] = []
    # Ingest domestic daily themes + cross-market daily themes (13 themes each)
    targets = (
        ("usa_all_themes_daily_vw_cap.parquet", "jkp_us", "US"),
        ("chn_all_themes_daily_vw_cap.parquet", "jkp_cn", "CN"),
    )
    for fname, prefix, reg in targets:
        p = jkp_dir / fname
        if not p.is_file():
            continue
        df = _read_table_df(p)
        if not {"name", "date", "ret"} <= set(df.columns):
            continue
        ep, ok = _parse_date_strings_to_epochs(df["date"])
        if bool(ok.any()):
            assert_pre2024_days(ep[ok], f"{p}:date")
        df = df.loc[ok].copy()
        df["_ep"] = ep[ok]
        for tname in sorted(df["name"].dropna().astype(str).unique().tolist()):
            sub = df.loc[df["name"] == tname]
            vals = pd.to_numeric(sub["ret"], errors="coerce").to_numpy(dtype=np.float64)
            ae = sub["_ep"].to_numpy(dtype=np.int64)
            fin = np.isfinite(vals)
            if int(fin.sum()) < 20:
                continue
            out.append(
                ExternalSeriesRecord(
                    name=f"{prefix}_{_slug(tname)}",
                    source_path=str(p),
                    group="factors_jkp",
                    kind="return",
                    freq="daily",
                    region=reg,  # type: ignore[arg-type]
                    obs_epochs=ae[fin],
                    values=vals[fin],
                )
            )
    return out


def _discover_wide_factor_dir(
    fdir: Path,
    *,
    group: str,
    max_cols_per_file: int = 6,
) -> list[ExternalSeriesRecord]:
    out: list[ExternalSeriesRecord] = []
    aqr_keep_cols = frozenset({"usa", "global", "global_ex_usa", "risk_free_rate"})
    oap_priority = (
        "mom12m",
        "bm",
        "size",
        "assetgrowth",
        "gp",
        "idiovol3f",
        "beta",
        "streversal",
        "accruals",
        "divyieldst",
    )
    kf_core_cols = frozenset(
        {"mkt-rf", "smb", "hml", "rmw", "cma", "wml", "mom", "st_rev", "lt_rev"}
    )

    for p in sorted(list(fdir.glob("*.parquet")) + list(fdir.glob("*.csv"))):
        if p.name.startswith(".") or SEALED_NAME_TOKEN in p.name or "SignalDoc" in p.name:
            continue
        stem_low = p.stem.lower()
        # Skip monthly duplicates of AQR daily workbooks, auxiliary HML/MKT/RF/SMB/UMD tabs bundled
        # inside `aqr_bab_daily__*` (exact 1.0 duplicates of standalone `aqr_hml_devil_daily`/KF),
        # and redundant 10-decile KF portfolio files.
        if group == "factors_aqr" and (
            any(
                stem_low.startswith(pref)
                for pref in (
                    "aqr_bab_monthly__",
                    "aqr_qmj_monthly__",
                    "aqr_hml_devil_monthly__",
                    "aqr_bab_daily__hml_devil",
                    "aqr_bab_daily__mkt",
                    "aqr_bab_daily__rf",
                    "aqr_bab_daily__smb",
                    "aqr_bab_daily__umd",
                )
            )
        ):
            continue
        if group == "factors_kf" and stem_low.startswith("portfolios_formed_on_"):
            continue
        # Peek parquet schema first to skip multi-million-row long portfolio tables cleanly
        if p.suffix.lower() == ".parquet":
            sch_low = {c.lower() for c in pq.read_schema(p).names}
            if {"signalname", "port"} <= sch_low:
                continue

        df = _read_table_df(p)
        low_map = {c.lower(): c for c in df.columns}
        if {"signalname", "port"} <= set(low_map):
            continue
        dcol = next((low_map[k] for k in ("date", "obs_date", "yyyymm") if k in low_map), None)
        if dcol is None:
            continue
        ep, ok = _parse_date_strings_to_epochs(df[dcol])
        if bool(ok.any()):
            assert_pre2024_days(ep[ok], f"{p}:{dcol}")
        if int(ok.sum()) < 2:
            continue
        num_cols = [
            c
            for c in df.columns
            if c != dcol
            and pd.api.types.is_numeric_dtype(df[c])
            and not any(tok in c.lower() for tok in _SKIP_META_COL_TOKENS)
        ]
        if not num_cols:
            continue

        if group == "factors_aqr":
            sel = [c for c in num_cols if _slug(c) in aqr_keep_cols]
            ranked = sel if sel else num_cols[:4]
        elif group == "factors_oap":
            by_low = {c.lower(): c for c in num_cols}
            sel = [by_low[k] for k in oap_priority if k in by_low]
            ranked = sel if sel else num_cols[:max_cols_per_file]
        elif group == "factors_kf":
            sel = [c for c in num_cols if c.lower() in kf_core_cols]
            ranked = sel if sel else num_cols[:max_cols_per_file]
        else:
            ranked = num_cols[:max_cols_per_file]

        stem = _slug(p.stem)
        # Both Ken French (`factors_kf`) and Open Asset Pricing (`factors_oap`) store % returns
        is_pct = group in ("factors_kf", "factors_oap")
        for col in ranked:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if is_pct:
                vals = vals / 100.0
            use = ok & np.isfinite(vals)
            if int(use.sum()) < 2:
                continue
            freq = _infer_freq(ep[use], name_hint=p.stem)
            out.append(
                ExternalSeriesRecord(
                    name=f"{group.removeprefix('factors_')}_{stem}_{_slug(col)}",
                    source_path=str(p),
                    group=group,
                    kind="return",
                    freq=freq,
                    region="US",
                    obs_epochs=ep[use],
                    values=vals[use],
                )
            )
    return out


def discover_external_macro_series(
    external_v14_dir: Path | str | None,
    *,
    market: Literal["US", "CN"] = "US",
    extra_macro_dirs: Sequence[Path | str] = (),
) -> list[ExternalSeriesRecord]:
    """Discover and parse all available sealed pre-2024 series across ``external_v14`` + extras.

    Gracefully skips missing optional directories or empty files; raises
    :class:`SealViolationError` on any ``holdout_2024`` path or observation dated ``>= 2024-01-01``.
    """
    records: list[ExternalSeriesRecord] = []
    seen_names: set[str] = set()

    def _add(recs: Sequence[ExternalSeriesRecord]) -> None:
        for r in recs:
            if r.name not in seen_names:
                seen_names.add(r.name)
                records.append(r)

    if external_v14_dir is not None:
        root = refuse_sealed_path(external_v14_dir)
        if root.is_dir():
            # 1 & 2. macros_alfred_pit & macros_philfed_rtdsm FIRST (highest priority: true PIT!)
            for sub_name, prefix in (
                ("macros_alfred_pit", "alfred"),
                ("macros_philfed_rtdsm", "philfed"),
            ):
                pdir = root / sub_name
                if not pdir.is_dir():
                    continue
                for p in sorted(list(pdir.glob("*.parquet")) + list(pdir.glob("*.csv"))):
                    if p.name.startswith("."):
                        continue
                    df = _read_table_df(p)
                    _add(
                        _extract_single_series_from_df(
                            df,
                            name=f"{prefix}_{_slug(p.stem)}",
                            source_path=str(p),
                            group=sub_name,
                            kind="level",
                            region="US",
                            preferred_val_cols=("value", "gscpi", "close"),
                        )
                    )

            # 3. macros_cboe
            cboe_dir = root / "macros_cboe"
            if cboe_dir.is_dir():
                for p in sorted(list(cboe_dir.glob("*.parquet")) + list(cboe_dir.glob("*.csv"))):
                    if p.name.startswith("."):
                        continue
                    df = _read_table_df(p)
                    _add(
                        _extract_single_series_from_df(
                            df,
                            name=f"cboe_{_slug(p.stem)}",
                            source_path=str(p),
                            group="macros_cboe",
                            kind="level",
                            region="US",
                            freq_override="daily",
                            preferred_val_cols=("close", _slug(p.stem), "value"),
                        )
                    )

            # 4. macros_fred (skip exact 1.0 FRED alias & non-vintage revised monthly/weekly series)
            fred_dir = root / "macros_fred"
            if fred_dir.is_dir():
                for p in sorted(list(fred_dir.glob("*.parquet")) + list(fred_dir.glob("*.csv"))):
                    if p.name.startswith("."):
                        continue
                    sid = p.stem.upper()
                    if sid in _EXACT_DUPLICATE_FRED_IDS or _is_non_vintage_revised_fred(sid):
                        continue
                    df = _read_table_df(p)
                    kind: SeriesKind = (
                        "price"
                        if any(sid.startswith(px) for px in _FRED_PRICE_PREFIXES)
                        else "level"
                    )
                    reg: Literal["US", "CN", "GLOBAL"] = (
                        "CN" if any(tok in sid for tok in _FRED_CN_TOKENS) else "US"
                    )
                    _add(
                        _extract_single_series_from_df(
                            df,
                            name=f"fred_{_slug(p.stem)}",
                            source_path=str(p),
                            group="macros_fred",
                            kind=kind,
                            region=reg,
                            preferred_val_cols=("value", "close"),
                        )
                    )

            # 5. macros_eastmoney
            em_dir = root / "macros_eastmoney"
            if em_dir.is_dir():
                for p in sorted(list(em_dir.glob("*.parquet")) + list(em_dir.glob("*.csv"))):
                    if p.name.startswith("."):
                        continue
                    df = _read_table_df(p)
                    up = p.stem.upper()
                    reg_em: Literal["US", "CN", "GLOBAL"] = (
                        "CN"
                        if up.startswith("CN_")
                        else (
                            "US" if up.startswith(("US_", "GLOBAL_SPX", "GLOBAL_NDX")) else "GLOBAL"
                        )
                    )
                    _add(
                        _extract_single_series_from_df(
                            df,
                            name=f"em_{_slug(p.stem)}",
                            source_path=str(p),
                            group="macros_eastmoney",
                            kind="price",
                            region=reg_em,
                            freq_override="daily",
                            preferred_val_cols=("close", "value"),
                        )
                    )

            # 6. macros_cn (ChinaBond CGB curve, SHIBOR, LPR, TSF, 13 NBS tables — deduplicated!)
            cn_dir = root / "macros_cn"
            if cn_dir.is_dir():
                has_chinabond = any(
                    (cn_dir / f"chinabond_cgb_curve{ext}").is_file() for ext in (".parquet", ".csv")
                )
                for p in sorted(list(cn_dir.glob("*.parquet")) + list(cn_dir.glob("*.csv"))):
                    if p.name.startswith("."):
                        continue
                    # Exact 1.0 alias of ChinaBond CGB curve (`y_5y` / `y_10y`)
                    if p.stem == "em_treasury_yield" and has_chinabond:
                        continue
                    df = _read_table_df(p)
                    if p.stem == "chinabond_cgb_curve" and "curve_name" in df.columns:
                        top_curve = df["curve_name"].value_counts().index[0]
                        df = df.loc[df["curve_name"] == top_curve].copy()
                        keep_c = [
                            c for c in ("date", "y_1y", "y_5y", "y_10y", "y_30y") if c in df.columns
                        ]
                        df = df[keep_c]
                    elif p.stem == "em_nbs_cpi":
                        drop_c = [c for c in df.columns if c.upper() == "NATIONAL_BASE"]
                        if drop_c:
                            df = df.drop(columns=drop_c)
                    elif p.stem == "em_nbs_ppi":
                        drop_c = [c for c in df.columns if c.upper() == "BASE_SAME"]
                        if drop_c:
                            df = df.drop(columns=drop_c)
                    elif p.stem == "em_nbs_gdp":
                        drop_c = [
                            c
                            for c in df.columns
                            if c.upper() in ("FIRST_PRODUCT_BASE", "SECOND_PRODUCT_BASE")
                        ]
                        if drop_c:
                            df = df.drop(columns=drop_c)
                    elif (
                        p.stem == "em_nbs_house_price"
                        and "CITY" in df.columns
                        and "date" in df.columns
                    ):
                        num_c = [
                            c
                            for c in ("FIRST_COMHOUSE_SAME", "SECOND_HOUSE_SAME")
                            if c in df.columns
                        ]
                        if num_c:
                            df = df.groupby("date", as_index=False)[num_c].mean(numeric_only=True)
                    elif p.stem == "em_shibor_chibor" and {"INDICATOR_ID", "date"} <= set(
                        df.columns
                    ):
                        val_c = next(
                            (c for c in ("VALUE", "INTEREST_RATE", "value") if c in df.columns),
                            None,
                        )
                        if val_c is not None:
                            top_ids = df["INDICATOR_ID"].value_counts().index[:4].tolist()
                            sub = df.loc[
                                df["INDICATOR_ID"].isin(top_ids), ["date", "INDICATOR_ID", val_c]
                            ]
                            df = sub.pivot_table(
                                index="date", columns="INDICATOR_ID", values=val_c, aggfunc="last"
                            ).reset_index()
                    _add(
                        _extract_single_series_from_df(
                            df,
                            name=f"cn_{_slug(p.stem)}",
                            source_path=str(p),
                            group="macros_cn",
                            kind="level",
                            region="CN",
                            preferred_val_cols=("value", "close"),
                            max_cols=3,
                        )
                    )

            # 7. factors_jkp
            jkp_dir = root / "factors_jkp"
            if jkp_dir.is_dir():
                _add(_discover_jkp_themes(jkp_dir, market=market))

            # 8, 9, 10. factors_oap, factors_aqr, factors_kf
            for fsub in ("factors_oap", "factors_aqr", "factors_kf"):
                fdir = root / fsub
                if fdir.is_dir():
                    _add(_discover_wide_factor_dir(fdir, group=fsub))

    # Optional extra macro directories (e.g., external_v13 FRED/macro CSV/Parquet or _raw_cache)
    for extra in extra_macro_dirs:
        edir = refuse_sealed_path(extra)
        if not edir.is_dir():
            continue
        for p in sorted(list(edir.glob("*.parquet")) + list(edir.glob("*.csv"))):
            if p.name.startswith(".") or SEALED_NAME_TOKEN in p.name:
                continue
            sid = p.stem.upper()
            if sid in _EXACT_DUPLICATE_FRED_IDS or _is_non_vintage_revised_fred(sid):
                continue
            df = _read_table_df(p)
            kind_e: SeriesKind = (
                "price" if any(sid.startswith(px) for px in _FRED_PRICE_PREFIXES) else "level"
            )
            reg_e: Literal["US", "CN", "GLOBAL"] = (
                "CN" if any(tok in sid for tok in _FRED_CN_TOKENS) else "US"
            )
            _add(
                _extract_single_series_from_df(
                    df,
                    name=f"ext_{_slug(p.stem)}",
                    source_path=str(p),
                    group="extra_macro",
                    kind=kind_e,
                    region=reg_e,
                    preferred_val_cols=("value", "close"),
                )
            )
        # Support v13 _raw_cache daily FRED CSVs (*.meta.json + *.raw), sealed strictly < 2024-01-01
        # P0-5: drop the 8 non-vintage final-revised monthly/weekly FRED series in favor of PIT!
        for meta_p in sorted(edir.glob("*.meta.json")):
            if SEALED_NAME_TOKEN in meta_p.name:
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            source_id = str(meta.get("source_id", "")).strip()
            if not source_id.startswith("fred_"):
                continue
            sid_up = source_id.removeprefix("fred_").upper()
            if sid_up in _EXACT_DUPLICATE_FRED_IDS or _is_non_vintage_revised_fred(sid_up):
                continue
            slug_sid = _slug(source_id)
            if slug_sid in seen_names:
                continue
            raw_p = meta_p.with_name(meta_p.name.replace(".meta.json", ".raw"))
            if not raw_p.is_file():
                continue
            raw_text = raw_p.read_text(encoding="utf-8", errors="replace")
            reader = csv.reader(io.StringIO(raw_text))
            header = next(reader, None)
            if not header or len(header) < 2:
                continue
            d_strs: list[str] = []
            v_floats: list[float] = []
            for row in reader:
                if len(row) < 2:
                    continue
                d_s = row[0].strip()[:10]
                if not d_s or d_s >= "2024-01-01":
                    continue
                try:
                    vf = float(row[1].strip())
                except ValueError:
                    continue
                if np.isfinite(vf):
                    d_strs.append(d_s)
                    v_floats.append(vf)
            if len(d_strs) < 2:
                continue
            ep, ok = _parse_date_strings_to_epochs(d_strs)
            vals = np.asarray(v_floats, dtype=np.float64)
            use = ok & np.isfinite(vals)
            if int(use.sum()) < 2:
                continue
            assert_pre2024_days(ep[use], f"v13_raw_cache:{source_id}")
            kind_r: SeriesKind = (
                "price" if any(sid_up.startswith(px) for px in _FRED_PRICE_PREFIXES) else "level"
            )
            reg_r: Literal["US", "CN", "GLOBAL"] = (
                "CN" if any(tok in sid_up for tok in _FRED_CN_TOKENS) else "US"
            )
            _add(
                [
                    ExternalSeriesRecord(
                        name=slug_sid,
                        source_path=str(raw_p),
                        group="v13_raw_cache",
                        kind=kind_r,
                        freq=_infer_freq(ep[use], name_hint=sid_up),
                        region=reg_r,
                        obs_epochs=ep[use],
                        values=vals[use],
                    )
                ]
            )

    return records


# ---------------------------------------------------------------------------
# Public assembly & materialization API
# ---------------------------------------------------------------------------


def _dedup_correlated_external_channels(
    feat_cols: list[np.ndarray],
    mask_cols: list[np.ndarray],
    names: list[str],
    *,
    n_systemic: int,
    train_mask: np.ndarray,
    corr_threshold: float,
    min_shared: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str], list[dict[str, Any]]]:
    """Prune redundant external channels with train-window ``|corr| >= corr_threshold``."""
    n_tot = len(names)
    if n_tot <= n_systemic + 1:
        return feat_cols, mask_cols, names, []

    kept_idx: list[int] = list(range(n_systemic))
    kept_vals: list[np.ndarray] = []
    kept_obs: list[np.ndarray] = []
    pruned_dups: list[dict[str, Any]] = []

    for j in range(n_systemic, n_tot):
        v_j = feat_cols[j][train_mask].astype(np.float64, copy=False)
        m_j = (mask_cols[j][train_mask] > 0) & np.isfinite(v_j)
        dup_of: str | None = None
        dup_corr = 0.0
        for pos_k, idx_i in enumerate(kept_idx[n_systemic:]):
            both = m_j & kept_obs[pos_k]
            n_sh = int(both.sum())
            if n_sh < min_shared:
                continue
            xi = kept_vals[pos_k][both]
            xj = v_j[both]
            di = xi - xi.mean()
            dj = xj - xj.mean()
            denom = float(np.sqrt((di @ di) * (dj @ dj)))
            if denom <= 1e-12:
                continue
            abs_c = abs(float((di @ dj) / denom))
            if abs_c >= corr_threshold:
                dup_of = names[idx_i]
                dup_corr = abs_c
                break
        if dup_of is not None:
            pruned_dups.append(
                {
                    "channel": names[j],
                    "reason": "duplicate_channel",
                    "duplicate_of": dup_of,
                    "train_abs_corr": round(dup_corr, 6),
                }
            )
            continue
        kept_idx.append(j)
        kept_vals.append(v_j)
        kept_obs.append(m_j)

    return (
        [feat_cols[i] for i in kept_idx],
        [mask_cols[i] for i in kept_idx],
        [names[i] for i in kept_idx],
        pruned_dups,
    )


def compute_macro_global_v14(
    session_epochs: np.ndarray | Sequence[int],
    panel_returns: np.ndarray,
    *,
    market: Literal["US", "CN"] = "US",
    sector_ids: np.ndarray | Sequence[int] | None = None,
    external_v14_dir: Path | str | None = None,
    extra_macro_dirs: Sequence[Path | str] = (),
    external_records: Sequence[ExternalSeriesRecord] | None = None,
    min_observed_sessions: int = 20,
    require_train_before_day: int | None = None,
    dedup_corr_threshold: float | None = 0.995,
    z_window: int = 252,
    chg_lag: int = 21,
) -> MacroBuildResult:
    """Build the complete session-level ``macro_global_v14`` block ``[T, K]`` (FP32 + uint8 mask).

    Combines the 8 strictly causal systemic risk channels with all valid, non-dead, non-constant
    external macro & factor channels discovered from ``external_v14_dir`` / ``external_records``.
    """
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be strictly increasing 1-D")
    assert_pre2024_days(se, "macro_global_v14 session_epochs")
    t_len = int(se.size)
    if panel_returns.shape[0] != t_len:
        raise ValueError(f"panel_returns rows {panel_returns.shape[0]} != sessions {t_len}")

    sys_f, sys_m = compute_systemic_risk_channels(
        panel_returns, session_epochs=se, sector_ids=sector_ids
    )

    records: list[ExternalSeriesRecord] = []
    if external_records is not None:
        records.extend(external_records)
    if external_v14_dir is not None or extra_macro_dirs:
        records.extend(
            discover_external_macro_series(
                external_v14_dir, market=market, extra_macro_dirs=extra_macro_dirs
            )
        )

    feat_cols: list[np.ndarray] = [sys_f[:, j] for j in range(sys_f.shape[1])]
    mask_cols: list[np.ndarray] = [sys_m[:, j] for j in range(sys_m.shape[1])]
    names: list[str] = list(SYSTEMIC_RISK_FEATURE_NAMES)
    used_names: set[str] = set(names)
    pruned: list[dict[str, Any]] = []
    ingested_meta: list[dict[str, Any]] = []

    for rec in records:
        aligned, align_info = align_series_with_lag(rec, se, market=market)
        obs_raw = int(np.isfinite(aligned).sum())
        if obs_raw < int(min_observed_sessions):
            pruned.append(
                {
                    "series": rec.name,
                    "group": rec.group,
                    "reason": "too_few_aligned_observations",
                    "observed": obs_raw,
                }
            )
            continue
        transformed = _transform_aligned_series(
            rec.name,
            aligned,
            rec.kind,
            z_window=z_window,
            z_min_obs=min(int(min_observed_sessions), int(z_window)),
            chg_lag=chg_lag,
        )
        kept_here: list[str] = []
        for ch_name, ch_vals in transformed:
            if ch_name in used_names:
                continue
            m_bool = np.isfinite(ch_vals)
            n_obs = int(m_bool.sum())
            if n_obs < int(min_observed_sessions):
                pruned.append(
                    {
                        "channel": ch_name,
                        "group": rec.group,
                        "reason": "too_few_observed_sessions",
                        "observed": n_obs,
                    }
                )
                continue
            obs_v = ch_vals[m_bool]
            if float(obs_v.max() - obs_v.min()) <= 1e-12:
                pruned.append(
                    {
                        "channel": ch_name,
                        "group": rec.group,
                        "reason": "constant_channel",
                        "observed": n_obs,
                    }
                )
                continue
            if require_train_before_day is not None:
                m_tr = m_bool & (se < int(require_train_before_day))
                n_tr = int(m_tr.sum())
                if n_tr < int(min_observed_sessions) or float(np.ptp(ch_vals[m_tr])) <= 1e-12:
                    pruned.append(
                        {
                            "channel": ch_name,
                            "group": rec.group,
                            "reason": "unobserved_or_constant_in_train",
                            "observed": n_obs,
                            "observed_train": n_tr,
                            "require_train_before_day": int(require_train_before_day),
                        }
                    )
                    continue
            f32 = np.where(m_bool, ch_vals, 0.0).astype(np.float32)
            if not bool(np.isfinite(f32).all()):
                pruned.append(
                    {
                        "channel": ch_name,
                        "group": rec.group,
                        "reason": "non_finite",
                        "observed": n_obs,
                    }
                )
                continue
            used_names.add(ch_name)
            names.append(ch_name)
            feat_cols.append(f32)
            mask_cols.append(m_bool.astype(np.uint8))
            kept_here.append(ch_name)
        if kept_here:
            ingested_meta.append(
                {
                    "series": rec.name,
                    "group": rec.group,
                    "source_path": rec.source_path,
                    "kind": rec.kind,
                    "freq": rec.freq,
                    "region": rec.region,
                    "channels": kept_here,
                    "aligned_observations": obs_raw,
                    **align_info,
                }
            )

    if (
        dedup_corr_threshold is not None
        and float(dedup_corr_threshold) > 0.0
        and require_train_before_day is not None
    ):
        tr_m = se < int(require_train_before_day)
        feat_cols, mask_cols, names, dup_pruned = _dedup_correlated_external_channels(
            feat_cols,
            mask_cols,
            names,
            n_systemic=len(SYSTEMIC_RISK_FEATURE_NAMES),
            train_mask=tr_m,
            corr_threshold=float(dedup_corr_threshold),
            min_shared=max(20, int(min_observed_sessions)),
        )
        if dup_pruned:
            pruned.extend(dup_pruned)
            kept_set = set(names)
            for item in ingested_meta:
                item["channels"] = [c for c in item["channels"] if c in kept_set]

    features = np.stack(feat_cols, axis=1).astype(np.float32, copy=False)
    mask = np.stack(mask_cols, axis=1).astype(np.uint8, copy=False)
    features = np.where(mask > 0, features, np.float32(0.0)).astype(np.float32, copy=False)

    provenance: dict[str, Any] = {
        "market": str(market).strip().upper(),
        "n_systemic_channels": len(SYSTEMIC_RISK_FEATURE_NAMES),
        "n_external_channels": len(names) - len(SYSTEMIC_RISK_FEATURE_NAMES),
        "n_total_channels": len(names),
        "n_ingested_series": len(ingested_meta),
        "n_pruned": len(pruned),
        "dedup_corr_threshold": (
            float(dedup_corr_threshold) if dedup_corr_threshold is not None else None
        ),
        "ingested_series": ingested_meta,
        "pruned_channels": pruned,
        "min_session_date": epoch_day_to_iso(int(se[0])) if se.size else None,
        "max_session_date": epoch_day_to_iso(int(se[-1])) if se.size else None,
    }
    return MacroBuildResult(
        features=features,
        mask=mask,
        feature_names=tuple(names),
        provenance=provenance,
    )


def materialize_macro_global_v14(
    out_dir: Path | str,
    *,
    session_epochs: np.ndarray | Sequence[int],
    panel_returns: np.ndarray,
    market: Literal["US", "CN"] = "US",
    sector_ids: np.ndarray | Sequence[int] | None = None,
    external_v14_dir: Path | str | None = None,
    extra_macro_dirs: Sequence[Path | str] = (),
    external_records: Sequence[ExternalSeriesRecord] | None = None,
    min_observed_sessions: int = 20,
    require_train_before_day: int | None = None,
    dedup_corr_threshold: float | None = 0.995,
    allow_dead_systemic: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute and atomically write ``macro_global_v14`` via :func:`write_feature_block`."""
    dest = refuse_sealed_path(out_dir)
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"macro_global_v14 {dest.name}")

    res = compute_macro_global_v14(
        se,
        panel_returns,
        market=market,
        sector_ids=sector_ids,
        external_v14_dir=external_v14_dir,
        extra_macro_dirs=extra_macro_dirs,
        external_records=external_records,
        min_observed_sessions=min_observed_sessions,
        require_train_before_day=require_train_before_day,
        dedup_corr_threshold=dedup_corr_threshold,
    )

    # Zero-dead / zero-constant gate across ALL output channels
    dead: list[str] = []
    const: list[str] = []
    for j, cname in enumerate(res.feature_names):
        m_j = res.mask[:, j] > 0
        if not bool(m_j.any()):
            dead.append(cname)
        else:
            vals = res.features[m_j, j]
            if float(vals.max() - vals.min()) <= 1e-12:
                const.append(cname)
    if not allow_dead_systemic and (dead or const):
        raise ValueError(
            f"macro_global_v14 failed zero-dead-column gate: dead={dead}, constant={const}"
        )

    extra_payload: dict[str, Any] = {
        "provenance": res.provenance,
        "dead_columns": dead,
        "constant_columns": const,
    }
    if extra:
        for k, v in extra.items():
            extra_payload.setdefault(str(k), v)
    return write_feature_block(
        dest,
        features=res.features,
        mask=res.mask,
        feature_names=res.feature_names,
        session_epochs=se,
        extra=extra_payload,
    )

#!/usr/bin/env python3
"""Materialize the 74-channel ``ta_stat_factor_v14`` CSR feature block (`v14_csr_block_1`).

Loads split-adjusted OHLCV + raw unadjusted ``dollar_vol`` (from a V14 panel directory or the
pre-2024 daily lake), ingests strictly PIT external daily factor tables (JKP / Ken French) and
PIT equity carry/valuation tables (EDGAR XBRL / CN Eastmoney carry / panel fundamentals),
computes all 74 causal channels on GPU or CPU in bounded memory, and streams active cells to
``blocks/{MKT}/ta_stat_factor_v14`` via ``v14_csr_block_1``.

Hard invariants (fail-closed):
* Strict ``< 2024-01-01`` (``day_int < 19723``) seal; ``holdout_2024`` paths are refused.
* IEEE FP32 features, bit-packed ``uint8`` masks, zero NaN/Inf, zero dead/constant columns.
* Exact provenance per carry/factor channel recorded in ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    SEALED_NAME_TOKEN,
    SealViolationError,
    assert_pre2024_days,
    epoch_day_to_iso,
    iso_dates_to_epoch_days,
    refuse_sealed_path,
)
from mars_titan.data.dataset_v13 import load_grid  # noqa: E402
from mars_titan.data.ta_stat_factor_v14 import (  # noqa: E402
    CARRY_VALUATION_KEYS,
    TA_STAT_FACTOR_DIM,
    TA_STAT_FACTOR_NAMES,
    build_causal_panel_factors_6,
    materialize_ta_stat_factor_csr_v14,
)

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_EXTERNAL_V14 = _STATE / "external_v14"
DEFAULT_LAKE = _STATE / "multiframe_market_lake_v10"
PRE_2024_ISO = "2024-01-01"


def _log(msg: str) -> None:
    print(f"[ta_stat_factor_v14 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _align_date_series_le(
    obs_epochs: np.ndarray,
    obs_values: np.ndarray,
    session_epochs: np.ndarray,
    *,
    max_stale_days: int = 7,
) -> np.ndarray:
    """Align a strictly pre-2024 daily series to ``session_epochs`` using ``obs <= session``."""
    out = np.full(session_epochs.shape, np.nan, dtype=np.float64)
    if obs_epochs.size == 0 or session_epochs.size == 0:
        return out
    assert_pre2024_days(obs_epochs, "factor series")
    order = np.argsort(obs_epochs, kind="mergesort")
    oe = obs_epochs[order]
    ov = obs_values[order]
    # Keep last value per duplicate date
    if oe.size > 1:
        keep = np.ones(oe.size, dtype=bool)
        keep[:-1] = oe[:-1] != oe[1:]
        oe = oe[keep]
        ov = ov[keep]
    pos = np.searchsorted(oe, session_epochs, side="right") - 1
    ok = pos >= 0
    safe = np.where(ok, pos, 0)
    age = session_epochs - oe[safe]
    ok &= (age <= int(max_stale_days)) & np.isfinite(ov[safe])
    out[ok] = ov[safe[ok]]
    return out


def load_daily_factors_v14(
    market: str,
    session_epochs: np.ndarray,
    close: np.ndarray,
    dollar_vol: np.ndarray,
    external_v14_dir: Path | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load real daily 6-factor returns ``[Mkt, SMB, HML, RMW, CMA, UMD]`` with causal fallback.

    Sources (strictly ``< 2024-01-01``):
    1. ``external_v14/factors_jkp/{usa,chn}_all_themes_daily_vw_cap.parquet``
    2. ``external_v14/factors_kf/*.parquet`` (US daily 5F + Mom if present)
    3. Strictly causal panel mimicking portfolios for any missing factor column or market leg.
    """
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"daily factors {mkt}")
    t_len = int(se.size)
    panel_fb = build_causal_panel_factors_6(close, dollar_vol)
    factors = np.full((t_len, 6), np.nan, dtype=np.float64)
    # Market return comes from equal-weight panel return unless KF Mkt-RF is present
    factors[:, 0] = panel_fb[:, 0]
    prov: dict[str, str] = {
        "mkt": "causal_panel_equal_weight",
        "smb": "missing",
        "hml": "missing",
        "rmw": "missing",
        "cma": "missing",
        "umd": "missing",
    }

    if external_v14_dir is not None and external_v14_dir.is_dir():
        refuse_sealed_path(external_v14_dir)
        # 1. JKP daily themes (available for BOTH US 1926-2023 and CN 1993-2023!)
        jkp_prefix = "usa" if mkt == "US" else "chn"
        jkp_path = (
            external_v14_dir / "factors_jkp" / f"{jkp_prefix}_all_themes_daily_vw_cap.parquet"
        )
        if jkp_path.is_file():
            refuse_sealed_path(jkp_path)
            tbl = pq.read_table(jkp_path, columns=["name", "date", "ret"])
            dates = tbl.column("date").to_pylist()
            if dates and max(str(d)[:10] for d in dates) >= PRE_2024_ISO:
                raise SealViolationError(f"2024 seal violation in {jkp_path}")
            df = tbl.to_pandas()
            df["epoch"] = iso_dates_to_epoch_days(
                df["date"].astype(str).str.slice(0, 10).to_numpy()
            )
            theme_map = {
                1: ("smb", "size"),
                2: ("hml", "value"),
                3: ("rmw", "profitability"),
                4: ("cma", "investment"),
                5: ("umd", "momentum"),
            }
            for col_idx, (fname, tname) in theme_map.items():
                sub = df.loc[df["name"] == tname, ["epoch", "ret"]].dropna()
                if len(sub) >= 60:
                    aligned = _align_date_series_le(
                        sub["epoch"].to_numpy(dtype=np.int64),
                        sub["ret"].to_numpy(dtype=np.float64),
                        se,
                        max_stale_days=7,
                    )
                    if int(np.isfinite(aligned).sum()) >= min(126, max(20, t_len // 4)):
                        factors[:, col_idx] = aligned
                        prov[fname] = f"factors_jkp/{jkp_path.name}:{tname}"

        # 2. Ken French daily US factors (if present and filling any missing US factor)
        kf_dir = external_v14_dir / "factors_kf"
        if mkt == "US" and kf_dir.is_dir():
            for p in sorted(kf_dir.glob("*.parquet")):
                refuse_sealed_path(p)
                sch = set(pq.read_schema(p).names)
                if "date" not in sch:
                    continue
                if {"Mkt-RF", "SMB", "HML", "RMW", "CMA"} <= sch:
                    df = pq.read_table(p).to_pandas()
                    d_str = df["date"].astype(str).str.slice(0, 10)
                    if len(d_str) and str(d_str.max()) >= PRE_2024_ISO:
                        raise SealViolationError(f"2024 seal violation in {p}")
                    ep = iso_dates_to_epoch_days(d_str.to_numpy())
                    for idx_c, (fn, col) in (
                        (0, ("mkt", "Mkt-RF")),
                        (1, ("smb", "SMB")),
                        (2, ("hml", "HML")),
                        (3, ("rmw", "RMW")),
                        (4, ("cma", "CMA")),
                    ):
                        if prov[fn] == "missing" or idx_c == 0:
                            vals = (
                                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
                                / 100.0
                            )
                            aligned = _align_date_series_le(ep, vals, se, max_stale_days=7)
                            if int(np.isfinite(aligned).sum()) >= min(126, max(20, t_len // 4)):
                                factors[:, idx_c] = aligned
                                prov[fn] = f"factors_kf/{p.name}:{col}"

    # Fill any gaps or missing columns with causal panel fallback so 252d OLS never stalls
    names_6 = ("mkt", "smb", "hml", "rmw", "cma", "umd")
    for k, fn in enumerate(names_6):
        if prov[fn] == "missing":
            factors[:, k] = panel_fb[:, k]
            prov[fn] = "causal_panel_mimicking_fallback"
        else:
            miss = ~np.isfinite(factors[:, k]) & np.isfinite(panel_fb[:, k])
            if bool(miss.any()):
                factors[miss, k] = panel_fb[miss, k]
                prov[fn] = f"{prov[fn]}+causal_panel_gap_fill"

    return factors, {"factor_sources": prov}


def _pivot_pit_events_to_grid(
    event_epochs: np.ndarray,
    asset_indices: np.ndarray,
    event_values: np.ndarray,
    session_epochs: np.ndarray,
    n_assets: int,
    *,
    max_stale_days: int = 400,
    trailing_sum_days: int | None = None,
) -> np.ndarray:
    """Strictly PIT forward-fill (or trailing 12m sum) of dated per-asset events onto ``[T, N]``.

    Session ``d`` ONLY observes events with ``event_epoch <= d`` and age ``<= max_stale_days``.
    """
    t_len = int(session_epochs.size)
    grid = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    if event_epochs.size == 0 or t_len == 0:
        return grid
    assert_pre2024_days(event_epochs, "PIT carry/fundamental events")
    ok = (asset_indices >= 0) & (asset_indices < n_assets) & np.isfinite(event_values)
    if not bool(ok.any()):
        return grid
    ee = event_epochs[ok]
    aa = asset_indices[ok]
    vv = event_values[ok]
    order = np.lexsort((ee, aa))
    ee, aa, vv = ee[order], aa[order], vv[order]
    splits = np.searchsorted(aa, np.arange(n_assets + 1))

    for a in range(n_assets):
        lo, hi = int(splits[a]), int(splits[a + 1])
        if hi <= lo:
            continue
        ae = ee[lo:hi]
        av = vv[lo:hi]
        if trailing_sum_days is not None:
            # Trailing calendar-day sum of events in (d - W, d]
            right = np.searchsorted(ae, session_epochs, side="right")
            left = np.searchsorted(ae, session_epochs - int(trailing_sum_days), side="right")
            has_ev = right > left
            if bool(has_ev.any()):
                cs = np.concatenate(([0.0], np.cumsum(av)))
                grid[has_ev, a] = cs[right[has_ev]] - cs[left[has_ev]]
        else:
            # Deduplicate identical filing days (keep last)
            if ae.size > 1:
                keep = np.ones(ae.size, dtype=bool)
                keep[:-1] = ae[:-1] != ae[1:]
                ae, av = ae[keep], av[keep]
            pos = np.searchsorted(ae, session_epochs, side="right") - 1
            valid = pos >= 0
            safe = np.where(valid, pos, 0)
            age = session_epochs - ae[safe]
            valid &= age <= int(max_stale_days)
            grid[valid, a] = av[safe[valid]]
    return grid


_EDGAR_FLOW_GROUPS: frozenset[str] = frozenset(
    {
        "net_income",
        "net_income_cont",
        "revenue",
        "ocf",
        "capex",
        "dda",
        "gross_profit",
        "dividends_paid",
        "dividends_declared",
        "dividends_per_share",
        "share_repurchases",
        "share_issuance",
        "eps_basic",
        "eps_diluted",
    }
)


def _safe_iso_to_epoch_series(series: pd.Series) -> np.ndarray:
    """Parse an ISO date column (`YYYY-MM-DD...` or null/NaN) into float64 epoch days."""
    vals = series.tolist()
    out = np.full(len(vals), np.nan, dtype=np.float64)
    good_idx: list[int] = []
    good_str: list[str] = []
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        s = str(v).strip()[:10]
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            good_idx.append(i)
            good_str.append(s)
    if good_idx:
        eps = iso_dates_to_epoch_days(np.asarray(good_str))
        out[np.asarray(good_idx, dtype=np.int64)] = eps.astype(np.float64)
    return out


def select_edgar_pit_facts(fdf: pd.DataFrame, group_name: str) -> pd.DataFrame:
    """P0-6: select annual flow facts / latest balance-sheet facts per `(cik, filed)`.

    Eliminates multi-period mixing when one 10-K/10-Q filing emits comparative prior-year and
    quarterly rows on the identical `filed` date:
      - Requires `end <= filed` whenever `end` is present.
      - For flow metrics (`net_income`, `dividends_*`, `share_repurchases`, `revenue`, `ocf`, ...),
        keeps strictly annual ~12-month periods (`330 <= end - start <= 400`), falling back to
        `fp == 'FY'` only when `start` is absent.
      - Sorts deterministically by `(cik, filed_ep, end_ep)` and keeps the latest period `end`
        per `(cik, filed_ep)`.
    """
    sub = fdf.loc[fdf["concept_group"] == group_name].copy()
    if len(sub) == 0:
        return sub
    if "filed_ep" not in sub.columns:
        sub["filed_ep"] = _safe_iso_to_epoch_series(sub["filed"])
    if "end_ep" not in sub.columns:
        sub["end_ep"] = (
            _safe_iso_to_epoch_series(sub["end"]) if "end" in sub.columns else sub["filed_ep"]
        )
    filed_ep = sub["filed_ep"].to_numpy(dtype=np.float64)
    end_ep = sub["end_ep"].to_numpy(dtype=np.float64)
    ok = np.isfinite(filed_ep) & ((~np.isfinite(end_ep)) | (end_ep <= filed_ep))
    sub = sub.loc[ok]
    if len(sub) == 0:
        return sub

    if group_name in _EDGAR_FLOW_GROUPS and ("start" in sub.columns or "fp" in sub.columns):
        start_ep = (
            _safe_iso_to_epoch_series(sub["start"])
            if "start" in sub.columns
            else np.full(len(sub), np.nan, dtype=np.float64)
        )
        end_ep_f = sub["end_ep"].to_numpy(dtype=np.float64)
        has_dur = np.isfinite(start_ep) & np.isfinite(end_ep_f)
        dur = np.where(has_dur, end_ep_f - start_ep, np.nan)
        is_annual_dur = has_dur & (dur >= 330.0) & (dur <= 400.0)
        if "fp" in sub.columns:
            fp_fy = sub["fp"].astype(str).str.upper().to_numpy() == "FY"
        else:
            fp_fy = np.zeros(len(sub), dtype=bool)
        keep_flow = is_annual_dur | ((~has_dur) & fp_fy)
        sub = sub.loc[keep_flow]
        if len(sub) == 0:
            return sub

    sub = sub.assign(
        _end_sort=np.where(
            np.isfinite(sub["end_ep"].to_numpy(dtype=np.float64)),
            sub["end_ep"].to_numpy(dtype=np.float64),
            sub["filed_ep"].to_numpy(dtype=np.float64),
        )
    )
    sub = sub.sort_values(["cik", "filed_ep", "_end_sort"], kind="mergesort")
    sub = sub.drop_duplicates(subset=["cik", "filed_ep"], keep="last")
    return sub.drop(columns=["_end_sort"])


def _load_edgar_facts_df(facts_p: Path) -> pd.DataFrame:
    sch = set(pq.read_schema(facts_p).names)
    want_cols = [
        c
        for c in ("cik", "concept_group", "start", "end", "filed", "val", "fp", "form")
        if c in sch
    ]
    return pq.read_table(facts_p, columns=want_cols).to_pandas()


def load_pit_carry_v14(
    market: str,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    close: np.ndarray,
    raw_close: np.ndarray | None,
    external_v14_dir: Path | None,
    panel_dir: Path | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Ingest strictly PIT equity carry/valuation/quality tables when available on disk."""
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"PIT carry {mkt}")
    n_a = len(tickers)
    tick_to_id = {str(t).upper(): i for i, t in enumerate(tickers)}
    carry: dict[str, np.ndarray] = {}
    quality: dict[str, np.ndarray] = {}
    prov: dict[str, str] = {}

    px_ref = raw_close if raw_close is not None else close
    valid_px = np.isfinite(px_ref) & (px_ref > 0.0)

    # 1. US EDGAR XBRL PIT carry & valuation facts (filed <= session_date)
    if mkt == "US" and external_v14_dir is not None:
        edgar_dir = external_v14_dir / "edgar_xbrl_carry"
        facts_p = edgar_dir / "us_pit_carry_facts.parquet"
        map_p = edgar_dir / "cik_ticker_map.parquet"
        if facts_p.is_file() and map_p.is_file():
            refuse_sealed_path(facts_p)
            refuse_sealed_path(map_p)
            cmap = pq.read_table(map_p, columns=["cik", "tickers"]).to_pandas()
            cik_to_aid: dict[int, int] = {}
            for row in cmap.itertuples(index=False):
                raw_tks = str(row.tickers or "")
                for tok in (
                    raw_tks.replace("[", "")
                    .replace("]", "")
                    .replace('"', "")
                    .replace("'", "")
                    .split(",")
                ):
                    tk = tok.strip().upper()
                    aid = tick_to_id.get(tk)
                    if aid is not None:
                        cik_to_aid[int(row.cik)] = aid
                        break
            if cik_to_aid:
                fdf = _load_edgar_facts_df(facts_p)
                if len(fdf) and str(fdf["filed"].max())[:10] >= PRE_2024_ISO:
                    raise SealViolationError(f"2024 seal violation in {facts_p}")
                fdf["aid"] = fdf["cik"].map(cik_to_aid)
                fdf = fdf.dropna(subset=["aid", "val"])
                if len(fdf):
                    fdf["aid"] = fdf["aid"].astype(np.int64)
                    fdf["filed_ep"] = _safe_iso_to_epoch_series(fdf["filed"])
                    fdf["end_ep"] = (
                        _safe_iso_to_epoch_series(fdf["end"])
                        if "end" in fdf.columns
                        else fdf["filed_ep"]
                    )

                    def _pit_concept(group_name: str) -> np.ndarray | None:
                        sub = select_edgar_pit_facts(fdf, group_name)
                        if len(sub) == 0:
                            return None
                        return _pivot_pit_events_to_grid(
                            sub["filed_ep"].to_numpy(dtype=np.int64),
                            sub["aid"].to_numpy(dtype=np.int64),
                            sub["val"].to_numpy(dtype=np.float64),
                            se,
                            n_a,
                            max_stale_days=420,
                        )

                    # Resolve PIT share count: primary `shares_out` (balance-sheet shares
                    # outstanding), fallback `shares_basic` (weighted avg), plus legacy alias
                    # `shares_outstanding` for backward-compatible test fixtures.
                    shares: np.ndarray | None = None
                    for sh_grp in ("shares_out", "shares_basic", "shares_outstanding"):
                        cand_sh = _pit_concept(sh_grp)
                        if cand_sh is None:
                            continue
                        if shares is None:
                            shares = cand_sh.copy()
                        else:
                            fill_sh = (
                                (~np.isfinite(shares)) & np.isfinite(cand_sh) & (cand_sh > 0.0)
                            )
                            shares[fill_sh] = cand_sh[fill_sh]
                    mktcap = (
                        np.where(
                            valid_px & np.isfinite(shares) & (shares > 0.0), px_ref * shares, np.nan
                        )
                        if shares is not None
                        else None
                    )
                    dps = _pit_concept("dividends_per_share")
                    if dps is not None:
                        ok_d = valid_px & np.isfinite(dps) & (dps >= 0.0)
                        carry["div_yield_12m"] = np.where(
                            ok_d, dps / np.where(ok_d, px_ref, 1.0), np.nan
                        )
                        prov["div_yield_12m"] = "edgar_xbrl_carry:dividends_per_share"

                    if mktcap is not None:
                        mc_ok = np.isfinite(mktcap) & (mktcap > 1e4)
                        safe_mc = np.where(mc_ok, mktcap, 1.0)
                        for ckey, grp in (
                            ("earnings_yield_ep", "net_income"),
                            ("book_to_market_bp", "book_equity"),
                            ("sales_to_price_sp", "revenue"),
                            ("cashflow_yield_cfp", "ocf"),
                        ):
                            arr_g = _pit_concept(grp)
                            if arr_g is not None:
                                ok_g = mc_ok & np.isfinite(arr_g)
                                carry[ckey] = np.where(ok_g, arr_g / safe_mc, np.nan)
                                prov[ckey] = f"edgar_xbrl_carry:{grp}/mktcap"

                        rep = _pit_concept("share_repurchases")
                        iss = _pit_concept("share_issuance")
                        divp = _pit_concept("dividends_paid")
                        if rep is not None or divp is not None:
                            net_payout = np.zeros_like(mktcap)
                            has_any = np.zeros(mktcap.shape, dtype=bool)
                            if divp is not None:
                                d_ok = np.isfinite(divp)
                                net_payout = np.where(d_ok, net_payout + np.abs(divp), net_payout)
                                has_any |= d_ok
                            if rep is not None:
                                r_ok = np.isfinite(rep)
                                net_payout = np.where(r_ok, net_payout + np.abs(rep), net_payout)
                                has_any |= r_ok
                            if iss is not None:
                                i_ok = np.isfinite(iss)
                                net_payout = np.where(i_ok, net_payout - np.abs(iss), net_payout)
                            ok_sy = mc_ok & has_any
                            carry["shareholder_yield_12m"] = np.where(
                                ok_sy, net_payout / safe_mc, np.nan
                            )
                            prov["shareholder_yield_12m"] = "edgar_xbrl_carry:net_payout/mktcap"

                        ni = _pit_concept("net_income")
                        be = _pit_concept("book_equity")
                        assets = _pit_concept("assets")
                        if ni is not None and be is not None:
                            ok_roe = np.isfinite(ni) & np.isfinite(be) & (be > 1e3)
                            quality["roe"] = np.where(
                                ok_roe, ni / np.where(ok_roe, be, 1.0), np.nan
                            )
                        if assets is not None and se.size > 252:
                            ag = np.full_like(assets, np.nan)
                            ok_a = (
                                np.isfinite(assets[252:])
                                & np.isfinite(assets[:-252])
                                & (assets[:-252] > 1e3)
                            )
                            ag[252:] = np.where(
                                ok_a,
                                assets[252:] / np.where(ok_a, assets[:-252], 1.0) - 1.0,
                                np.nan,
                            )
                            quality["asset_growth"] = ag

    # 2. CN PIT carry tables (em_cn_dividends / em_cn_buybacks / em_cn_share_capital)
    if mkt == "CN" and external_v14_dir is not None:
        cn_dir = external_v14_dir / "cn_pit_carry"
        # Normalize CN tickers: 600519.SH / 600519.SS / sh.600519 / 600519
        norm_lut: dict[str, int] = {}
        for i, tk in enumerate(tickers):
            s = str(tk).upper()
            norm_lut[s] = i
            if s.endswith(".SS"):
                norm_lut[s[:-3] + ".SH"] = i
            elif s.endswith(".SH"):
                norm_lut[s[:-3] + ".SS"] = i
            digits = "".join(ch for ch in s if ch.isdigit())
            if len(digits) == 6:
                norm_lut.setdefault(digits, i)

        def _map_cn_secucode(series: pd.Series) -> np.ndarray:
            return (
                series.astype(str)
                .map(
                    lambda s: norm_lut.get(
                        s.upper(), norm_lut.get("".join(c for c in s if c.isdigit()), -1)
                    )
                )
                .to_numpy(dtype=np.int64)
            )

        def _assert_cn_date_col_pre2024(df_chk: pd.DataFrame, col: str, src_p: Path) -> None:
            if col not in df_chk.columns or len(df_chk) == 0:
                return
            vals_s = df_chk[col].dropna().astype(str).str.slice(0, 10)
            vals_s = vals_s[vals_s.str.len() == 10]
            if len(vals_s) and str(vals_s.max()) >= PRE_2024_ISO:
                raise SealViolationError(f"2024 seal violation in {src_p} col {col}")

        div_p = cn_dir / "em_cn_dividends.parquet"
        div_yld_cn: np.ndarray | None = None
        if div_p.is_file():
            refuse_sealed_path(div_p)
            df = pq.read_table(div_p).to_pandas()
            if "PLAN_NOTICE_DATE" in df.columns and "SECUCODE" in df.columns:
                for dcol in (
                    "PLAN_NOTICE_DATE",
                    "NOTICE_DATE",
                    "EX_DIVIDEND_DATE",
                    "REPORT_DATE",
                    "PUBLISH_DATE",
                ):
                    _assert_cn_date_col_pre2024(df, dcol, div_p)
                val_col = next(
                    (
                        c
                        for c in ("PRETAX_BONUS_RMB", "BONUS_IT_RATIO", "DIVIDEND_PER_SHARE")
                        if c in df.columns
                    ),
                    None,
                )
                if val_col is not None:
                    aids = _map_cn_secucode(df["SECUCODE"])
                    ep = iso_dates_to_epoch_days(
                        df["PLAN_NOTICE_DATE"].astype(str).str.slice(0, 10).to_numpy()
                    )
                    vals = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=np.float64)
                    # PRETAX_BONUS_RMB is per 10 shares in Eastmoney
                    if val_col == "PRETAX_BONUS_RMB":
                        vals = vals / 10.0
                    dps_12m = _pivot_pit_events_to_grid(
                        ep, aids, vals, se, n_a, trailing_sum_days=365
                    )
                    ok_d = valid_px & np.isfinite(dps_12m) & (dps_12m >= 0.0)
                    div_yld_cn = np.where(ok_d, dps_12m / np.where(ok_d, px_ref, 1.0), np.nan)
                    carry["div_yield_12m"] = div_yld_cn
                    prov["div_yield_12m"] = f"cn_pit_carry/em_cn_dividends:{val_col}"

        # PIT share capital ledger -> split-free net issuance / buyback cancellations + PIT mktcap
        sc_p = cn_dir / "em_cn_share_capital.parquet"
        mktcap_cn: np.ndarray | None = None
        sc_iss_12m: np.ndarray | None = None
        sc_bb_12m: np.ndarray | None = None
        sc_obs_mask: np.ndarray | None = None
        if sc_p.is_file():
            refuse_sealed_path(sc_p)
            sc_sch = set(pq.read_schema(sc_p).names)
            sc_cols = [
                c
                for c in (
                    "SECUCODE",
                    "NOTICE_DATE",
                    "END_DATE",
                    "LISTING_DATE",
                    "TOTAL_SHARES",
                    "TOTAL_SHARES_CHANGE",
                    "CHANGE_REASON",
                )
                if c in sc_sch
            ]
            if {"SECUCODE", "NOTICE_DATE", "END_DATE", "TOTAL_SHARES"} <= set(sc_cols):
                sc_df = pq.read_table(sc_p, columns=sc_cols).to_pandas()
                for dcol in ("NOTICE_DATE", "END_DATE", "LISTING_DATE"):
                    _assert_cn_date_col_pre2024(sc_df, dcol, sc_p)
                sc_aids = _map_cn_secucode(sc_df["SECUCODE"])
                n_ep = _safe_iso_to_epoch_series(sc_df["NOTICE_DATE"])
                e_ep = _safe_iso_to_epoch_series(sc_df["END_DATE"])
                # Strictly PIT: share change is only observable once BOTH announced AND effective
                pit_ep_f = np.fmax(n_ep, e_ep)
                tot_sh = pd.to_numeric(sc_df["TOTAL_SHARES"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                ok_sh = (
                    (sc_aids >= 0) & np.isfinite(pit_ep_f) & np.isfinite(tot_sh) & (tot_sh > 0.0)
                )
                if bool(ok_sh.any()):
                    sub_aids = sc_aids[ok_sh]
                    sub_pit = pit_ep_f[ok_sh].astype(np.int64)
                    sub_end = np.where(np.isfinite(e_ep[ok_sh]), e_ep[ok_sh], pit_ep_f[ok_sh])
                    sub_tot = tot_sh[ok_sh]
                    # Stable sort by end_date so same-day pit events keep the latest effective count
                    ord_e = np.argsort(sub_end, kind="mergesort")
                    shares_cn = _pivot_pit_events_to_grid(
                        sub_pit[ord_e],
                        sub_aids[ord_e],
                        sub_tot[ord_e],
                        se,
                        n_a,
                        max_stale_days=1095,
                    )
                    sc_obs_mask = np.isfinite(shares_cn) & (shares_cn > 0.0)
                    mktcap_cn = np.where(valid_px & sc_obs_mask, px_ref * shares_cn, np.nan)

                    if "TOTAL_SHARES_CHANGE" in sc_df.columns:
                        chg_all = pd.to_numeric(
                            sc_df["TOTAL_SHARES_CHANGE"], errors="coerce"
                        ).to_numpy(dtype=np.float64)
                        chg_sub = chg_all[ok_sh]
                        # Exclude pure stock splits / bonus issues / IPO initial share counts
                        split_tokens = (
                            "转增",
                            "送股",
                            "拆股",
                            "缩股",
                            "首发",
                            "上市前",
                            "公司成立",
                            "设立",
                        )
                        if "CHANGE_REASON" in sc_df.columns:
                            reasons_sub = (
                                sc_df["CHANGE_REASON"].iloc[np.flatnonzero(ok_sh)].astype(str)
                            )
                            is_split = np.fromiter(
                                (any(tok in r for tok in split_tokens) for r in reasons_sub),
                                dtype=bool,
                                count=int(ok_sh.sum()),
                            )
                        else:
                            is_split = np.zeros(int(ok_sh.sum()), dtype=bool)
                        prev_sh = sub_tot - chg_sub
                        ok_chg = (
                            (~is_split) & np.isfinite(chg_sub) & (chg_sub != 0.0) & (prev_sh > 0.0)
                        )
                        if bool(ok_chg.any()):
                            # Positive = share reduction (buyback); negative = equity issuance
                            delta_frac = np.clip(-chg_sub[ok_chg] / prev_sh[ok_chg], -0.50, 0.50)
                            iss_mask = delta_frac < 0.0
                            if bool(iss_mask.any()):
                                sc_iss_12m = _pivot_pit_events_to_grid(
                                    sub_pit[ok_chg][iss_mask],
                                    sub_aids[ok_chg][iss_mask],
                                    delta_frac[iss_mask],
                                    se,
                                    n_a,
                                    trailing_sum_days=365,
                                )
                            bb_mask = delta_frac > 0.0
                            if bool(bb_mask.any()):
                                sc_bb_12m = _pivot_pit_events_to_grid(
                                    sub_pit[ok_chg][bb_mask],
                                    sub_aids[ok_chg][bb_mask],
                                    delta_frac[bb_mask],
                                    se,
                                    n_a,
                                    trailing_sum_days=365,
                                )

        # Realized CN buyback announcements -> PIT trailing 12m buyback yield (zero lookahead!)
        bb_p = cn_dir / "em_cn_buybacks.parquet"
        em_bb_yld_12m: np.ndarray | None = None
        if bb_p.is_file():
            refuse_sealed_path(bb_p)
            bb_sch = set(pq.read_schema(bb_p).names)
            bb_date_cols = [
                c
                for c in (
                    "NOTICEDATE",
                    "UPDATEDATE",
                    "FINISHDATE",
                    "DIM_DATE",
                    "UPD",
                    "EDATE",
                    "REPORTDATE",
                    "REPURENDDATE",
                )
                if c in bb_sch
            ]
            bb_cols = [
                c
                for c in ("SECUCODE", "REPURAMOUNT", "ZSZ", "ZJSZBL", *bb_date_cols)
                if c in bb_sch
            ]
            if "SECUCODE" in bb_cols and bb_date_cols:
                bb_df = pq.read_table(bb_p, columns=bb_cols).to_pandas()
                for dcol in bb_date_cols:
                    _assert_cn_date_col_pre2024(bb_df, dcol, bb_p)
                bb_aids = _map_cn_secucode(bb_df["SECUCODE"])
                # Realized REPURAMOUNT must be stamped at max(disclosure/update/finish/plan dates)
                pit_bb_f = np.full(len(bb_df), np.nan, dtype=np.float64)
                for dcol in ("NOTICEDATE", "UPDATEDATE", "FINISHDATE", "DIM_DATE"):
                    if dcol in bb_df.columns:
                        pit_bb_f = np.fmax(pit_bb_f, _safe_iso_to_epoch_series(bb_df[dcol]))
                rep_amt = (
                    pd.to_numeric(bb_df["REPURAMOUNT"], errors="coerce").to_numpy(dtype=np.float64)
                    if "REPURAMOUNT" in bb_df.columns
                    else np.full(len(bb_df), np.nan, dtype=np.float64)
                )
                zsz = (
                    pd.to_numeric(bb_df["ZSZ"], errors="coerce").to_numpy(dtype=np.float64)
                    if "ZSZ" in bb_df.columns
                    else np.full(len(bb_df), np.nan, dtype=np.float64)
                )
                zjszbl = (
                    pd.to_numeric(bb_df["ZJSZBL"], errors="coerce").to_numpy(dtype=np.float64)
                    if "ZJSZBL" in bb_df.columns
                    else np.full(len(bb_df), np.nan, dtype=np.float64)
                )
                ok_bb_amt = (
                    (bb_aids >= 0) & np.isfinite(pit_bb_f) & np.isfinite(rep_amt) & (rep_amt > 0.0)
                )
                bb_yld_from_mc: np.ndarray | None = None
                if bool(ok_bb_amt.any()) and mktcap_cn is not None:
                    rep_12m = _pivot_pit_events_to_grid(
                        pit_bb_f[ok_bb_amt].astype(np.int64),
                        bb_aids[ok_bb_amt],
                        rep_amt[ok_bb_amt],
                        se,
                        n_a,
                        trailing_sum_days=365,
                    )
                    ok_mc = np.isfinite(mktcap_cn) & (mktcap_cn > 1e4) & np.isfinite(rep_12m)
                    bb_yld_from_mc = np.where(
                        ok_mc,
                        np.clip(rep_12m / np.where(ok_mc, mktcap_cn, 1.0), 0.0, 0.30),
                        np.nan,
                    )
                ev_yld = np.where(
                    np.isfinite(rep_amt) & (rep_amt > 0.0) & np.isfinite(zsz) & (zsz > 1e4),
                    rep_amt / np.where(np.isfinite(zsz) & (zsz > 1e4), zsz, 1.0),
                    np.where(np.isfinite(zjszbl) & (zjszbl > 0.0), zjszbl / 100.0, np.nan),
                )
                ok_ev_y = (
                    (bb_aids >= 0) & np.isfinite(pit_bb_f) & np.isfinite(ev_yld) & (ev_yld > 0.0)
                )
                bb_yld_from_ev: np.ndarray | None = None
                if bool(ok_ev_y.any()):
                    bb_yld_from_ev = np.clip(
                        _pivot_pit_events_to_grid(
                            pit_bb_f[ok_ev_y].astype(np.int64),
                            bb_aids[ok_ev_y],
                            np.clip(ev_yld[ok_ev_y], 0.0, 0.30),
                            se,
                            n_a,
                            trailing_sum_days=365,
                        ),
                        0.0,
                        0.30,
                    )
                if bb_yld_from_mc is not None and bb_yld_from_ev is not None:
                    em_bb_yld_12m = np.where(
                        np.isfinite(bb_yld_from_mc), bb_yld_from_mc, bb_yld_from_ev
                    )
                elif bb_yld_from_mc is not None:
                    em_bb_yld_12m = bb_yld_from_mc
                else:
                    em_bb_yld_12m = bb_yld_from_ev

        # Combine real CN PIT dividend yield + buyback yield + net share issuance yield
        sy_sources: list[str] = []
        has_sy = np.zeros(close.shape, dtype=bool)
        sy_acc = np.zeros(close.shape, dtype=np.float64)
        if div_yld_cn is not None:
            d_ok = np.isfinite(div_yld_cn)
            sy_acc = np.where(d_ok, sy_acc + div_yld_cn, sy_acc)
            has_sy |= d_ok
            sy_sources.append("em_cn_dividends")
        bb_combined: np.ndarray | None = None
        if sc_bb_12m is not None and em_bb_yld_12m is not None:
            bb_combined = np.fmax(sc_bb_12m, em_bb_yld_12m)
        elif em_bb_yld_12m is not None:
            bb_combined = em_bb_yld_12m
        elif sc_bb_12m is not None:
            bb_combined = sc_bb_12m
        if bb_combined is not None:
            b_ok = np.isfinite(bb_combined)
            sy_acc = np.where(b_ok, sy_acc + bb_combined, sy_acc)
            has_sy |= b_ok
        if sc_iss_12m is not None:
            i_ok = np.isfinite(sc_iss_12m)
            sy_acc = np.where(i_ok, sy_acc + sc_iss_12m, sy_acc)
            has_sy |= i_ok
        if sc_obs_mask is not None:
            # Share-capital ledger observed on day t -> 0.0 net issuance is a real observation
            has_sy |= sc_obs_mask
            sy_sources.append("em_cn_share_capital")
        if em_bb_yld_12m is not None:
            sy_sources.append("em_cn_buybacks")
        ok_sy_cn = valid_px & has_sy
        if bool(ok_sy_cn.any()):
            carry["shareholder_yield_12m"] = np.where(
                ok_sy_cn, np.clip(sy_acc, -0.50, 0.50), np.nan
            )
            prov["shareholder_yield_12m"] = f"cn_pit_carry:{'+'.join(sy_sources)}"

    # 3. Optional panel-level PIT carry/valuation arrays if materialized by modern panel builder
    if panel_dir is not None and panel_dir.is_dir():
        refuse_sealed_path(panel_dir)
        for key in CARRY_VALUATION_KEYS:
            if key in carry:
                continue
            cand = panel_dir / f"pit_{key}.npy"
            if cand.is_file():
                arr = np.asarray(np.load(cand, mmap_mode="r"), dtype=np.float64)
                if arr.shape == close.shape and bool(np.isfinite(arr).any()):
                    carry[key] = arr
                    prov[key] = f"panel/{cand.name}"
        for qkey in ("roe", "asset_growth", "gross_profitability", "leverage"):
            if qkey in quality:
                continue
            cand = panel_dir / f"pit_{qkey}.npy"
            if cand.is_file():
                arr = np.asarray(np.load(cand, mmap_mode="r"), dtype=np.float64)
                if arr.shape == close.shape and bool(np.isfinite(arr).any()):
                    quality[qkey] = arr
                    prov[f"quality_{qkey}"] = f"panel/{cand.name}"

    return carry, quality, {"pit_carry_sources": prov}


def load_ohlcv_panel(
    market: str,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    *,
    panel_dir: Path | None = None,
    lake_dir: Path | None = None,
) -> dict[str, Any]:
    """Load ``[T, N]`` OHLCV (+ optional ``dollar_vol``, ``raw_close``, ``traded_mask``)."""
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"ohlcv grid {mkt}")
    t_len, n_a = int(se.size), len(tickers)

    # Path A: Direct V14 panel directory with per-field .npy arrays
    if panel_dir is not None:
        pdir = refuse_sealed_path(panel_dir)
        adj_map = {
            "open": "open_adj.npy",
            "high": "high_adj.npy",
            "low": "low_adj.npy",
            "close": "close_adj.npy",
            "volume": "vol_adj.npy",
        }
        plain_map = {k: f"{k}.npy" for k in ("open", "high", "low", "close", "volume")}
        chosen = (
            adj_map
            if all((pdir / fn).is_file() for fn in adj_map.values())
            else (plain_map if all((pdir / fn).is_file() for fn in plain_map.values()) else None)
        )
        if chosen is not None:
            out: dict[str, Any] = {
                k: np.asarray(np.load(pdir / fn, mmap_mode="r"), dtype=np.float64)
                for k, fn in chosen.items()
            }
            for opt_k, fname in (
                ("dollar_vol", "dollar_vol_raw.npy"),
                ("raw_close", "price_raw.npy"),
                ("raw_close", "raw_close.npy"),
                ("traded_mask", "traded_mask.npy"),
                ("traded_mask", "active_mask.npy"),
                ("sector_ids", "sector_ids.npy"),
            ):
                if opt_k not in out and (pdir / fname).is_file():
                    out[opt_k] = np.asarray(np.load(pdir / fname, mmap_mode="r"))
            out["source"] = f"panel_dir:{pdir}"
            return out

    # Path B: Pre-2024 daily lake year parquets (`YYYY.parquet`, YYYY <= 2023)
    if lake_dir is None:
        raise FileNotFoundError(
            "OHLCV arrays not found in --panel-dir and no --lake-dir was provided"
        )
    lroot = refuse_sealed_path(lake_dir)
    if (lroot / mkt / "precios_multiresolucion" / "1d").is_dir():
        lroot = lroot / mkt / "precios_multiresolucion" / "1d"
    year_files = sorted(
        p
        for p in lroot.glob("*.parquet")
        if SEALED_NAME_TOKEN not in p.name
        and len(p.stem) == 4
        and p.stem.isdigit()
        and int(p.stem) <= 2023
    )
    if not year_files:
        raise FileNotFoundError(f"no pre-2024 year parquets found in {lroot}")

    session_dates = [epoch_day_to_iso(int(d)) for d in se]
    date_to_t = {d: i for i, d in enumerate(session_dates)}
    tick_to_a = {str(t): i for i, t in enumerate(tickers)}
    o = np.full((t_len, n_a), np.nan, dtype=np.float64)
    h = np.full((t_len, n_a), np.nan, dtype=np.float64)
    l_p = np.full((t_len, n_a), np.nan, dtype=np.float64)
    c = np.full((t_len, n_a), np.nan, dtype=np.float64)
    v = np.full((t_len, n_a), np.nan, dtype=np.float64)
    dv = np.full((t_len, n_a), np.nan, dtype=np.float64)
    rc = np.full((t_len, n_a), np.nan, dtype=np.float64)
    has_raw = False

    for yf in year_files:
        sch = set(pq.read_schema(yf).names)
        cols = ["session_date", "ticker", "open", "high", "low", "close", "volume"]
        for opt in ("raw_rth_close", "raw_rth_volume", "amount", "is_post_2023_extension"):
            if opt in sch:
                cols.append(opt)
        tbl = pq.read_table(yf, columns=cols)
        if tbl.num_rows == 0:
            continue
        if str(pc.max(tbl.column("session_date")).as_py())[:10] >= PRE_2024_ISO:
            raise SealViolationError(f"2024 seal violation in {yf}")
        if "is_post_2023_extension" in sch and bool(
            pc.any(tbl.column("is_post_2023_extension")).as_py()
        ):
            raise SealViolationError(f"2024 seal violation: post-2023 extension in {yf}")
        d_list = tbl.column("session_date").to_pylist()
        tk_list = tbl.column("ticker").to_pylist()
        t_idx = np.fromiter((date_to_t.get(str(d)[:10], -1) for d in d_list), dtype=np.int64)
        a_idx = np.fromiter((tick_to_a.get(str(t), -1) for t in tk_list), dtype=np.int64)
        use = (t_idx >= 0) & (a_idx >= 0)
        if not bool(use.any()):
            continue
        tt, aa = t_idx[use], a_idx[use]
        o_v = tbl.column("open").to_numpy(zero_copy_only=False).astype(np.float64)[use]
        h_v = tbl.column("high").to_numpy(zero_copy_only=False).astype(np.float64)[use]
        l_v = tbl.column("low").to_numpy(zero_copy_only=False).astype(np.float64)[use]
        c_v = tbl.column("close").to_numpy(zero_copy_only=False).astype(np.float64)[use]
        v_v = tbl.column("volume").to_numpy(zero_copy_only=False).astype(np.float64)[use]
        o[tt, aa], h[tt, aa], l_p[tt, aa], c[tt, aa], v[tt, aa] = o_v, h_v, l_v, c_v, v_v
        if "amount" in sch:
            amt = tbl.column("amount").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            dv[tt, aa] = np.where(np.isfinite(amt) & (amt > 0.0), amt, c_v * v_v)
        elif {"raw_rth_close", "raw_rth_volume"} <= sch:
            rc_v = (
                tbl.column("raw_rth_close").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            )
            rv_v = (
                tbl.column("raw_rth_volume").to_numpy(zero_copy_only=False).astype(np.float64)[use]
            )
            ok_r = np.isfinite(rc_v) & (rc_v > 0.0) & np.isfinite(rv_v) & (rv_v >= 0.0)
            dv[tt, aa] = np.where(ok_r, rc_v * rv_v, c_v * v_v)
            rc[tt, aa] = np.where(np.isfinite(rc_v) & (rc_v > 0.0), rc_v, np.nan)
            has_raw = has_raw or bool(ok_r.any())
        else:
            dv[tt, aa] = c_v * v_v

    return {
        "open": o,
        "high": h,
        "low": l_p,
        "close": c,
        "volume": v,
        "dollar_vol": dv,
        "raw_close": rc if has_raw else None,
        "source": f"lake_1d:{lroot}",
    }


def materialize_ta_stat_factor_block(
    *,
    market: str,
    data_root: Path,
    panel_dir: Path | None = None,
    lake_dir: Path | None = None,
    external_v14_dir: Path | None = None,
    out_dir: Path | None = None,
    device: str = "auto",
    asset_chunk_size: int = 128,
    allow_causal_proxy_fallback: bool = True,
    strict_zero_dead: bool = True,
) -> dict[str, Any]:
    """End-to-end driver building ``blocks/{MKT}/ta_stat_factor_v14`` in CSR format."""
    t0 = time.monotonic()
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    root = refuse_sealed_path(data_root)
    epochs, tickers = load_grid(root, mkt)
    assert_pre2024_days(epochs, f"grid {mkt}")

    if panel_dir is None and (root / "panels" / mkt).is_dir():
        panel_dir = root / "panels" / mkt

    ohlcv = load_ohlcv_panel(
        mkt,
        epochs,
        tickers,
        panel_dir=panel_dir,
        lake_dir=lake_dir,
    )
    factors, fac_prov = load_daily_factors_v14(
        mkt,
        epochs,
        ohlcv["close"],
        ohlcv["dollar_vol"],
        external_v14_dir,
    )
    carry, quality, carry_prov = load_pit_carry_v14(
        mkt,
        epochs,
        tickers,
        ohlcv["close"],
        ohlcv.get("raw_close"),
        external_v14_dir,
        panel_dir,
    )

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dest = refuse_sealed_path(out_dir or (root / "blocks" / mkt / "ta_stat_factor_v14"))
    _log(
        f"[{mkt}] computing {TA_STAT_FACTOR_DIM} channels on device={dev} "
        f"grid=({len(epochs)} x {len(tickers)}) chunk={asset_chunk_size}"
    )

    provenance: dict[str, Any] = {
        "market": mkt,
        "ohlcv_source": ohlcv["source"],
        "device": dev,
        "allow_causal_proxy_fallback": bool(allow_causal_proxy_fallback),
        "strict_zero_dead": bool(strict_zero_dead),
        **fac_prov,
        **carry_prov,
        "carry_fallback_channels": [
            f"fac_{k}"
            for k in ("div_yield_12m", "shareholder_yield_12m")
            if k not in carry and allow_causal_proxy_fallback
        ],
    }

    manifest = materialize_ta_stat_factor_csr_v14(
        dest,
        open_p=ohlcv["open"],
        high_p=ohlcv["high"],
        low_p=ohlcv["low"],
        close_p=ohlcv["close"],
        volume=ohlcv["volume"],
        session_epochs=epochs,
        traded_mask=ohlcv.get("traded_mask"),
        dollar_vol=ohlcv["dollar_vol"],
        raw_close=ohlcv.get("raw_close"),
        factor_returns=factors,
        carry_fundamentals=carry,
        quality_fundamentals=quality,
        sector_ids=ohlcv.get("sector_ids"),
        tickers=tickers,
        device=dev,
        asset_chunk_size=asset_chunk_size,
        allow_causal_proxy_fallback=allow_causal_proxy_fallback,
        allow_dead_columns=not strict_zero_dead,
        bitpack_mask=True,
        extra={"provenance": provenance, "elapsed_seconds": round(time.monotonic() - t0, 2)},
    )
    _log(
        f"[{mkt}] DONE {dest} nnz={manifest['nnz']:,} channels={len(TA_STAT_FACTOR_NAMES)} "
        f"obs_frac={manifest['observed_fraction']:.4f} dead={len(manifest['dead_columns'])} "
        f"const={len(manifest['constant_columns'])} ({time.monotonic() - t0:.1f}s)"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Materialize the 74-channel ta_stat_factor_v14 CSR feature block"
    )
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--panel-dir", type=Path, default=None)
    ap.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE)
    ap.add_argument("--external-v14-dir", type=Path, default=DEFAULT_EXTERNAL_V14)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--asset-chunk-size", type=int, default=128)
    ap.add_argument(
        "--strict-zero-dead",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument(
        "--allow-causal-proxy-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ns = ap.parse_args(argv)
    man = materialize_ta_stat_factor_block(
        market=ns.market,
        data_root=ns.data_root,
        panel_dir=ns.panel_dir,
        lake_dir=ns.lake_dir if ns.lake_dir and ns.lake_dir.exists() else None,
        external_v14_dir=ns.external_v14_dir if ns.external_v14_dir.exists() else None,
        out_dir=ns.out_dir,
        device=ns.device,
        asset_chunk_size=ns.asset_chunk_size,
        allow_causal_proxy_fallback=ns.allow_causal_proxy_fallback,
        strict_zero_dead=ns.strict_zero_dead,
    )
    print(
        json.dumps(
            {
                "out_dir": str(
                    ns.out_dir or (ns.data_root / "blocks" / ns.market / "ta_stat_factor_v14")
                ),
                "nnz": man["nnz"],
                "channels": len(man["feature_names"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

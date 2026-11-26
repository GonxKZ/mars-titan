#!/usr/bin/env python3
"""Fail-Closed CLI for Wave-7J External Multimodal Data Harvest & Strictly Causal PIT Fusion.

Downloads (or loads from offline cache) legitimate, public, zero-API-key multimodal datasets
(FRED, CBOE, Kenneth French Data Library, Yahoo Finance v8 cross-asset benchmarks, Caldara &
Iacoviello Geopolitical Risk, Baker-Bloom-Davis / Davis-Liu-Sheng Economic Policy Uncertainty),
enforces the hard `< 2024-01-01` temporal seal (`epoch_day < 19723`), applies conservative
Point-in-Time publication lags & cross-timezone causal shifts, constructs:
  - `external_regime_features.npy` `[T, 28]` strict FP32
  - `external_asset_features.npy`  `[T, N, 12]` strict FP32
  - `universe_index_{MARKET}.npz`  `(session_dates, session_epochs, tickers, dataset_sha256)`
  - `external_multimodal_manifest_{MARKET}.json` (URLs, timestamps, SHA-256 provenance, coverage)
  - `external_multimodal_prefit_gate_{MARKET}.json` (train-only gate metrics, 0 val/eval leakage)

Works identically on local DGX GB10 (`sm_121`), Google Colab RTX PRO 6000 (`sm_120`), and
hermetic offline CI (`--offline` / `--synthetic`) with ZERO hardcoded user paths and ZERO
mutation of read-only source directories.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mars_titan.data.external_multimodal_harvester_sota import (  # noqa: E402
    EXTERNAL_ASSET_DIM,
    EXTERNAL_ASSET_GROUPS,
    EXTERNAL_ASSET_NAMES,
    EXTERNAL_MULTIMODAL_SCHEMA_VERSION,
    EXTERNAL_REGIME_DIM,
    EXTERNAL_REGIME_GROUPS,
    EXTERNAL_REGIME_NAMES,
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    HarvestedSeries,
    PublicDataHarvester,
    SealedHoldoutViolationError,
    build_default_source_catalog,
    build_external_asset_features,
    build_external_regime_features,
    compute_external_multimodal_dataset_sha256,
    run_external_multimodal_prefit_gate,
    validate_market_fm8,
    validate_tickers_fm8,
)

_EPOCH_ORIGIN = datetime.date(1970, 1, 1)


def _iso_to_epoch_day(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _guard_output_not_inside_sources(
    output_dir: Path,
    source_dirs: Sequence[Path | None],
) -> None:
    """Protect read-only materialization / D3 source trees from accidental writes."""
    out_res = output_dir.resolve()
    for src in source_dirs:
        if src is None:
            continue
        src_res = src.resolve()
        if out_res == src_res or src_res in out_res.parents:
            raise ValueError(
                f"Read-only source directory protected: output_dir={out_res} "
                f"cannot equal or reside inside {src_res}"
            )


def _load_universe_and_prices_readonly(
    *,
    market: Literal["US", "CN"],
    d3_market_dir: Path | None,
    materialization_root: Path | None,
    strict_fail_on_2024: bool = False,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray | None]:
    """Read-only ingestion of `(session_dates, tickers, close, volume, targets)` strictly < 2024."""
    import pyarrow.parquet as pq

    if d3_market_dir is not None and (d3_market_dir / f"universe_index_{market}.npz").is_file():
        with np.load(d3_market_dir / f"universe_index_{market}.npz", allow_pickle=False) as iz:
            session_dates = [str(x) for x in iz["session_dates"].tolist()]
            tickers = [str(x) for x in iz["tickers"].tolist()]
    elif materialization_root is not None:
        prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
        if not prep_base.is_dir():
            raise FileNotFoundError(f"Prepared market directory not found: {prep_base}")
        tickers = sorted(p.name for p in prep_base.iterdir() if p.is_dir())
        date_set: set[str] = set()
        for tkr in tickers:
            pf = prep_base / tkr / "prices.parquet"
            if not pf.is_file():
                continue
            tbl = pq.read_table(pf, columns=["session"])
            for sv in tbl["session"].to_pylist():
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {pf}: session={s10!r}"
                        )
                    continue
                date_set.add(s10)
        session_dates = sorted(date_set)
    else:
        raise ValueError(
            "Provide --d3-dir and/or --materialization-root (or use --synthetic for CI mode)."
        )

    validate_tickers_fm8(tickers, market)
    if not session_dates or session_dates[-1] >= PRE_2024_DATE_LIMIT:
        max_d = session_dates[-1] if session_dates else None
        raise SealedHoldoutViolationError(
            f"Invalid or >= 2024 session calendar for {market}: max={max_d}"
        )

    t_len, n_assets = len(session_dates), len(tickers)
    close_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)
    vol_p = np.zeros((t_len, n_assets), dtype=np.float32)
    target_p: np.ndarray | None = None

    if materialization_root is None:
        return session_dates, tickers, close_p, vol_p, target_p

    prep_base = materialization_root / "prepared-v3.1" / "prepared" / market
    enc_base = materialization_root / "encoded-history-v3.1" / "samples" / market
    tgt_base = materialization_root / "targets-v3.1" / "labels" / market
    date_to_idx = {d: i for i, d in enumerate(session_dates)}
    target_p = np.full((t_len, n_assets), np.nan, dtype=np.float32)

    def _read_one(j: int) -> None:
        tkr = tickers[j]
        pf = prep_base / tkr / "prices.parquet"
        if pf.is_file():
            ptbl = pq.read_table(pf, columns=["session", "close", "volume"])
            s_vals = ptbl["session"].to_pylist()
            rows_src: list[int] = []
            rows_dst: list[int] = []
            for r_i, sv in enumerate(s_vals):
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"Strict 2024+ seal violation in {pf}: session={s10!r}"
                        )
                    continue
                di = date_to_idx.get(s10)
                if di is not None:
                    rows_src.append(r_i)
                    rows_dst.append(di)
            if rows_src:
                src_a = np.asarray(rows_src, dtype=np.int64)
                dst_a = np.asarray(rows_dst, dtype=np.int64)
                close_p[dst_a, j] = ptbl["close"].to_numpy(zero_copy_only=False)[src_a]
                vol_p[dst_a, j] = np.nan_to_num(
                    ptbl["volume"].to_numpy(zero_copy_only=False)[src_a], nan=0.0
                )

        ef = enc_base / tkr / "samples.parquet"
        tf = tgt_base / tkr / "labels.parquet"
        if ef.is_file() and tf.is_file():
            etbl = pq.read_table(ef, columns=["session"])
            es_vals = etbl["session"].to_pylist()
            row_map: dict[int, int] = {}
            for r_i, sv in enumerate(es_vals):
                if sv is None:
                    continue
                s10 = str(sv)[:10]
                if s10 >= PRE_2024_DATE_LIMIT:
                    continue
                di = date_to_idx.get(s10)
                if di is not None:
                    row_map[r_i] = di
            if row_map:
                ttbl = pq.read_table(tf, columns=["sample_row", "target", "target_available_at"])
                sr_arr = ttbl["sample_row"].to_numpy(zero_copy_only=False)
                tv_arr = ttbl["target"].to_numpy(zero_copy_only=False)
                av_list = ttbl["target_available_at"].to_pylist()
                for sr_i, tv, av_ts in zip(sr_arr, tv_arr, av_list, strict=True):
                    di = row_map.get(int(sr_i))
                    if di is None or not np.isfinite(tv):
                        continue
                    if av_ts is not None and str(av_ts)[:10] >= PRE_2024_DATE_LIMIT:
                        continue
                    target_p[di, j] = float(tv)

    n_workers = min(12, max(1, os.cpu_count() or 4), max(1, n_assets))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_read_one, range(n_assets)))
    return session_dates, tickers, close_p, vol_p, target_p


def _run_causality_and_online_parity_probes(
    *,
    harvested: dict[str, HarvestedSeries],
    session_dates: Sequence[str],
    close: np.ndarray,
    volume: np.ndarray,
    market: Literal["US", "CN"],
) -> dict[str, Any]:
    """Verify bit-exact `0.0` future-mutation causality AND `0.0` online==batch parity."""
    t_tot, n_a = close.shape
    t_win = min(t_tot, 160)
    n_win = min(n_a, 48)
    sl_t = slice(t_tot - t_win, t_tot)
    dates_w = list(session_dates[sl_t])
    close_w = np.ascontiguousarray(close[sl_t, :n_win], dtype=np.float32)
    vol_w = np.ascontiguousarray(volume[sl_t, :n_win], dtype=np.float32)
    t_cut = max(30, t_win // 2)
    cut_epoch = _iso_to_epoch_day(dates_w[t_cut])

    # Baseline full window
    reg_base, shocks_base, _ = build_external_regime_features(harvested, dates_w, market=market)
    asset_base = build_external_asset_features(close_w, vol_w, shocks_base, asset_chunk_size=32)

    # 1. Future mutation probe: wildly corrupt prices AND external observations strictly after t_cut
    close_mut = close_w.copy()
    vol_mut = vol_w.copy()
    close_mut[t_cut + 1 :] = np.where(
        np.isfinite(close_mut[t_cut + 1 :]), close_mut[t_cut + 1 :] * 4.7, 999.0
    )
    vol_mut[t_cut + 1 :] *= 11.3
    mut_harvested: dict[str, HarvestedSeries] = {}
    for k, hs in harvested.items():
        vals_m = hs.values.copy()
        # Mutate only observations whose raw date is strictly after cut_epoch
        after = hs.obs_epochs > cut_epoch
        if after.any():
            vals_m[after] = vals_m[after] * 3.1 + 17.0
        mut_harvested[k] = HarvestedSeries(
            key=hs.key,
            source_id=hs.source_id,
            source_url=hs.source_url,
            provider=hs.provider,
            frequency=hs.frequency,
            timezone_region=hs.timezone_region,
            pit_lag_days=hs.pit_lag_days,
            obs_epochs=hs.obs_epochs.copy(),
            values=vals_m,
            raw_sha256=hs.raw_sha256,
            pre2024_sealed_sha256=hs.pre2024_sealed_sha256,
            downloaded_utc=hs.downloaded_utc,
            n_sealed_2024_dropped=hs.n_sealed_2024_dropped,
            from_cache=hs.from_cache,
        )
    reg_mut, shocks_mut, _ = build_external_regime_features(mut_harvested, dates_w, market=market)
    asset_mut = build_external_asset_features(close_mut, vol_mut, shocks_mut, asset_chunk_size=32)

    causal_reg_diff = float(np.max(np.abs(reg_base[: t_cut + 1] - reg_mut[: t_cut + 1])))
    causal_asset_diff = float(np.max(np.abs(asset_base[: t_cut + 1] - asset_mut[: t_cut + 1])))
    causal_max_diff = max(causal_reg_diff, causal_asset_diff)

    # 2. Online prefix == full batch equivalence probe (`[:t_cut+1]`)
    reg_pre, shocks_pre, _ = build_external_regime_features(
        harvested, dates_w[: t_cut + 1], market=market
    )
    asset_pre = build_external_asset_features(
        close_w[: t_cut + 1], vol_w[: t_cut + 1], shocks_pre, asset_chunk_size=32
    )
    online_reg_diff = float(np.max(np.abs(reg_base[: t_cut + 1] - reg_pre)))
    online_asset_diff = float(np.max(np.abs(asset_base[: t_cut + 1] - asset_pre)))
    online_max_diff = max(online_reg_diff, online_asset_diff)

    return {
        "probe_window": [int(t_win), int(n_win)],
        "t_cut": int(t_cut),
        "causality_regime_max_abs_diff": causal_reg_diff,
        "causality_asset_max_abs_diff": causal_asset_diff,
        "causality_max_abs_diff": causal_max_diff,
        "online_vs_batch_regime_max_abs_diff": online_reg_diff,
        "online_vs_batch_asset_max_abs_diff": online_asset_diff,
        "online_vs_batch_max_abs_diff": online_max_diff,
        "bit_exact_causal": bool(causal_max_diff == 0.0),
        "bit_exact_online_parity": bool(online_max_diff == 0.0),
    }


def _build_synthetic_inputs(
    market: Literal["US", "CN"],
    n_sessions: int = 760,
    n_assets: int = 32,
    seed: int = 42,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, HarvestedSeries]]:
    """Deterministic strictly pre-2024 synthetic panel + synthetic external series for CI."""
    rng = np.random.default_rng(seed if market == "US" else seed + 77)
    end_d = datetime.date(2023, 12, 29)
    dates_d: list[datetime.date] = []
    cur = end_d
    while len(dates_d) < n_sessions:
        if cur.weekday() < 5:
            dates_d.append(cur)
        cur -= datetime.timedelta(days=1)
    dates_d.reverse()
    session_dates = [d.isoformat() for d in dates_d]
    epochs = np.asarray([(d - _EPOCH_ORIGIN).days for d in dates_d], dtype=np.int32)
    tickers = [f"{market}_{j:04d}" for j in range(n_assets)]

    rets = rng.normal(0.0003, 0.014, size=(n_sessions, n_assets))
    close = (50.0 * np.exp(np.cumsum(rets, axis=0))).astype(np.float32)
    volume = np.exp(rng.normal(13.0, 0.5, size=(n_sessions, n_assets))).astype(np.float32)
    targets = np.roll(rets, -1, axis=0).astype(np.float32)
    targets[-1, :] = np.nan

    def _hs(
        key: str,
        vals: np.ndarray,
        *,
        freq: Literal["daily", "weekly", "monthly"] = "daily",
        tz: Literal["US", "ASIA", "EUROPE", "GLOBAL_DAILY_NEWS", "GLOBAL_MONTHLY"] = "US",
        lag: int = 0,
        step: int = 1,
    ) -> HarvestedSeries:
        ep_s = epochs[::step]
        v_s = np.asarray(vals[::step], dtype=np.float64)
        return HarvestedSeries(
            key=key,
            source_id=f"synthetic_{key}",
            source_url=f"https://example.invalid/{key}",
            provider="synthetic",
            frequency=freq,
            timezone_region=tz,
            pit_lag_days=lag,
            obs_epochs=ep_s,
            values=v_s,
            raw_sha256="0" * 64,
            pre2024_sealed_sha256="1" * 64,
            downloaded_utc="2023-12-31T00:00:00+00:00",
            n_sealed_2024_dropped=0,
            from_cache=True,
        )

    vix = 18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.04, size=n_sessions)))
    harvested = {
        "cboe_vix": _hs("cboe_vix", vix),
        "cboe_vix3m": _hs("cboe_vix3m", vix * (1.05 + 0.04 * rng.standard_normal(n_sessions))),
        "cboe_skew": _hs("cboe_skew", 125.0 + 6.0 * rng.standard_normal(n_sessions)),
        "cboe_vvix": _hs("cboe_vvix", 90.0 + 12.0 * rng.standard_normal(n_sessions)),
        "cboe_rvx": _hs("cboe_rvx", vix * 1.15),
        "cboe_vxfxi": _hs("cboe_vxfxi", vix * 1.25),
        "fred_baa10y": _hs("fred_baa10y", 2.2 + np.cumsum(rng.normal(0.0, 0.03, size=n_sessions))),
        "fred_aaa10y": _hs("fred_aaa10y", 1.1 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_t10y2y": _hs("fred_t10y2y", 0.5 + np.cumsum(rng.normal(0.0, 0.02, size=n_sessions))),
        "fred_dgs10": _hs("fred_dgs10", 3.0 + np.cumsum(rng.normal(0.0, 0.03, size=n_sessions))),
        "fred_nfci": _hs(
            "fred_nfci", rng.normal(0.0, 0.3, size=n_sessions), freq="weekly", lag=7, step=5
        ),
        "fred_usepu_daily": _hs(
            "fred_usepu_daily",
            np.exp(4.5 + 0.3 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "fred_wlemu_daily": _hs(
            "fred_wlemu_daily",
            np.exp(4.0 + 0.35 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily": _hs(
            "gpr_daily",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_act": _hs(
            "gpr_daily_act",
            np.exp(4.5 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "gpr_daily_threat": _hs(
            "gpr_daily_threat",
            np.exp(4.6 + 0.25 * rng.standard_normal(n_sessions)),
            tz="GLOBAL_DAILY_NEWS",
            lag=1,
        ),
        "kf_us_mkt_rf": _hs("kf_us_mkt_rf", rng.normal(0.0004, 0.01, size=n_sessions)),
        "kf_us_smb": _hs("kf_us_smb", rng.normal(0.0, 0.006, size=n_sessions)),
        "kf_us_hml": _hs("kf_us_hml", rng.normal(0.0, 0.006, size=n_sessions)),
        "kf_us_rmw": _hs("kf_us_rmw", rng.normal(0.0, 0.005, size=n_sessions)),
        "kf_us_cma": _hs("kf_us_cma", rng.normal(0.0, 0.005, size=n_sessions)),
        "kf_us_mom": _hs("kf_us_mom", rng.normal(0.0, 0.008, size=n_sessions)),
        "kf_ap_mkt_rf": _hs("kf_ap_mkt_rf", rng.normal(0.0003, 0.01, size=n_sessions), tz="ASIA"),
        "kf_ap_smb": _hs("kf_ap_smb", rng.normal(0.0, 0.006, size=n_sessions), tz="ASIA"),
        "kf_ap_hml": _hs("kf_ap_hml", rng.normal(0.0, 0.006, size=n_sessions), tz="ASIA"),
        "kf_ap_rmw": _hs("kf_ap_rmw", rng.normal(0.0, 0.005, size=n_sessions), tz="ASIA"),
        "kf_ap_cma": _hs("kf_ap_cma", rng.normal(0.0, 0.005, size=n_sessions), tz="ASIA"),
        "kf_ap_mom": _hs("kf_ap_mom", rng.normal(0.0, 0.008, size=n_sessions), tz="ASIA"),
        "yf_gold": _hs(
            "yf_gold", 1800.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_sessions)))
        ),
        "yf_copper": _hs(
            "yf_copper", 3.5 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=n_sessions)))
        ),
        "fred_wti": _hs(
            "fred_wti", 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, size=n_sessions)))
        ),
        "fred_dexchus": _hs(
            "fred_dexchus", 6.8 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n_sessions)))
        ),
        "yf_spy": _hs(
            "yf_spy", 400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, size=n_sessions)))
        ),
        "yf_hyg": _hs(
            "yf_hyg", 80.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.006, size=n_sessions)))
        ),
        "yf_lqd": _hs(
            "yf_lqd", 110.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, size=n_sessions)))
        ),
        "yf_tlt": _hs(
            "yf_tlt", 120.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, size=n_sessions)))
        ),
        "yf_qqq": _hs(
            "yf_qqq", 350.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n_sessions)))
        ),
        "yf_iwm": _hs(
            "yf_iwm", 190.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.013, size=n_sessions)))
        ),
        "yf_sse": _hs(
            "yf_sse",
            3100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_szse": _hs(
            "yf_szse",
            10500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.013, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_hsi": _hs(
            "yf_hsi",
            20000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, size=n_sessions))),
            tz="ASIA",
        ),
        "yf_hsce": _hs(
            "yf_hsce",
            7000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.014, size=n_sessions))),
            tz="ASIA",
        ),
        "fred_core_cpi": _hs(
            "fred_core_cpi",
            250.0 + np.linspace(0, 20, n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "fred_cn_cpi": _hs(
            "fred_cn_cpi",
            100.0 + np.linspace(0, 10, n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "epu_cn_mainland": _hs(
            "epu_cn_mainland",
            150.0 + 30.0 * rng.standard_normal(n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
        "tpu_cn_mainland": _hs(
            "tpu_cn_mainland",
            120.0 + 25.0 * rng.standard_normal(n_sessions),
            freq="monthly",
            tz="GLOBAL_MONTHLY",
            lag=35,
            step=21,
        ),
    }
    return session_dates, tickers, close, volume, targets, harvested


def process_market(
    *,
    market: Literal["US", "CN"],
    harvested: dict[str, HarvestedSeries],
    provenance_log: list[dict[str, Any]],
    output_root: Path,
    d3_root: Path | None,
    materialization_root: Path | None,
    strict_fail_on_2024: bool,
    skip_d3_redundancy: bool,
    synthetic: bool,
) -> dict[str, Any]:
    """Align, fuse, gate-verify, and materialize external multimodal tensors for one market."""
    t0 = time.perf_counter()
    mkt = validate_market_fm8(market)
    d3_mkt_dir = (d3_root / mkt) if (d3_root is not None and (d3_root / mkt).is_dir()) else d3_root
    out_dir = output_root / mkt
    _guard_output_not_inside_sources(out_dir, [materialization_root, d3_root, d3_mkt_dir])
    out_dir.mkdir(parents=True, exist_ok=True)

    if synthetic:
        session_dates, tickers, close_p, vol_p, target_p, harvested = _build_synthetic_inputs(mkt)
    else:
        session_dates, tickers, close_p, vol_p, target_p = _load_universe_and_prices_readonly(
            market=mkt,
            d3_market_dir=d3_mkt_dir,
            materialization_root=materialization_root,
            strict_fail_on_2024=strict_fail_on_2024,
        )

    t_len, n_assets = len(session_dates), len(tickers)
    session_epochs = np.asarray([_iso_to_epoch_day(d) for d in session_dates], dtype=np.int32)
    if int(session_epochs.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"SEAL VIOLATION for {mkt}: max_epoch_day={int(session_epochs.max())}"
        )

    print(
        f"[{mkt}] Building causal PIT external multimodal features for "
        f"{t_len} sessions x {n_assets} assets ({session_dates[0]}..{session_dates[-1]})...",
        flush=True,
    )
    regime_f32, daily_shocks, cov_report = build_external_regime_features(
        harvested, session_dates, market=mkt
    )

    asset_npy_path = out_dir / "external_asset_features.npy"
    regime_npy_path = out_dir / "external_regime_features.npy"
    idx_npz_path = out_dir / f"universe_index_{mkt}.npz"
    manifest_path = out_dir / f"external_multimodal_manifest_{mkt}.json"
    gate_path = out_dir / f"external_multimodal_prefit_gate_{mkt}.json"

    asset_mm = np.lib.format.open_memmap(
        asset_npy_path,
        mode="w+",
        dtype=np.float32,
        shape=(t_len, n_assets, EXTERNAL_ASSET_DIM),
    )
    build_external_asset_features(
        close_p,
        vol_p,
        daily_shocks,
        beta_window=63,
        min_obs=21,
        asset_chunk_size=512,
        out_memmap=asset_mm,
    )
    asset_mm.flush()
    np.save(regime_npy_path, np.ascontiguousarray(regime_f32, dtype=np.float32))

    # Causality (0.0) & Online==Batch parity (0.0) probes
    probe = _run_causality_and_online_parity_probes(
        harvested=harvested,
        session_dates=session_dates,
        close=close_p,
        volume=vol_p,
        market=mkt,
    )

    # Optional train-only redundancy check vs existing D3 + NoisePurity memmaps (read-only!)
    d3_mm = None
    np_mm = None
    d3_names: list[str] | None = None
    np_names: list[str] | None = None
    if (
        not synthetic
        and not skip_d3_redundancy
        and d3_mkt_dir is not None
        and (d3_mkt_dir / "manifest.json").is_file()
    ):
        d3_man = json.loads((d3_mkt_dir / "manifest.json").read_text(encoding="utf-8"))
        if (
            int(d3_man.get("n_sessions", -1)) == t_len
            and int(d3_man.get("n_assets", -1)) == n_assets
        ):
            d3_p = d3_mkt_dir / d3_man["memmap_file"]
            if d3_p.is_file():
                d3_mm = np.load(d3_p, mmap_mode="r")
                d3_names = list(d3_man["feature_names"])
            np_f = d3_man.get("noise_purity_memmap_file")
            if np_f and (d3_mkt_dir / np_f).is_file():
                np_mm = np.load(d3_mkt_dir / np_f, mmap_mode="r")
                np_names = list(d3_man["noise_purity_feature_names"])

    prefit_gate = run_external_multimodal_prefit_gate(
        market=mkt,
        regime_features=regime_f32,
        asset_features=asset_mm,
        close=close_p,
        targets=target_p,
        existing_d3_features=d3_mm,
        existing_d3_names=d3_names,
        existing_np_features=np_mm,
        existing_np_names=np_names,
        causality_max_abs_diff=probe["causality_max_abs_diff"],
        online_vs_batch_max_abs_diff=probe["online_vs_batch_max_abs_diff"],
    )

    # Asset nonzero coverage over active rows
    active_m = np.isfinite(close_p) & (close_p > 0.0) & (vol_p > 0.0)
    active_cnt = max(1, int(active_m.sum()))
    asset_nonzero_active: dict[str, float] = {}
    for fi, nm in enumerate(EXTERNAL_ASSET_NAMES):
        nz = 0
        for s0 in range(0, t_len, 256):
            s1 = min(s0 + 256, t_len)
            nz += int(((asset_mm[s0:s1, :, fi] != 0.0) & active_m[s0:s1]).sum())
        asset_nonzero_active[nm] = round(100.0 * float(nz) / float(active_cnt), 2)

    dataset_sha256 = compute_external_multimodal_dataset_sha256(
        market=mkt,
        regime_features=regime_f32,
        asset_features=asset_mm,
        session_dates=session_dates,
        tickers=tickers,
    )
    del asset_mm

    gate_path.write_text(json.dumps(prefit_gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gates_ok = bool(prefit_gate["gates_passed"])
    if not gates_ok:
        # Fail-closed: remove unverified tensors before raising!
        for p in (asset_npy_path, regime_npy_path, idx_npz_path):
            if p.exists():
                p.unlink()
        raise RuntimeError(
            f"[{mkt}] FAIL-CLOSED: external multimodal prefit gate failed! "
            f"See diagnostic report: {gate_path}"
        )

    np.savez(
        idx_npz_path,
        session_dates=np.asarray(session_dates, dtype="U10"),
        session_epochs=session_epochs,
        tickers=np.asarray(tickers, dtype="U32"),
        market=np.asarray(mkt, dtype="U4"),
        dataset_sha256=np.asarray(dataset_sha256, dtype="U64"),
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    manifest = {
        "schema_version": EXTERNAL_MULTIMODAL_SCHEMA_VERSION,
        "market": mkt,
        "fm8_market_isolated": True,
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "min_date": session_dates[0],
        "max_date": session_dates[-1],
        "min_epoch_day": int(session_epochs[0]),
        "max_epoch_day": int(session_epochs[-1]),
        "n_sessions": t_len,
        "n_assets": n_assets,
        "regime_n_features": EXTERNAL_REGIME_DIM,
        "regime_feature_names": list(EXTERNAL_REGIME_NAMES),
        "regime_feature_groups": {k: list(v) for k, v in EXTERNAL_REGIME_GROUPS.items()},
        "asset_n_features": EXTERNAL_ASSET_DIM,
        "asset_feature_names": list(EXTERNAL_ASSET_NAMES),
        "asset_feature_groups": {k: list(v) for k, v in EXTERNAL_ASSET_GROUPS.items()},
        "total_external_features": EXTERNAL_REGIME_DIM + EXTERNAL_ASSET_DIM,
        "output_dtype": "float32",
        "precision": "fp32_strict",
        "regime_memmap_file": regime_npy_path.name,
        "asset_memmap_file": asset_npy_path.name,
        "universe_index_file": idx_npz_path.name,
        "prefit_gate_file": gate_path.name,
        "dataset_sha256": dataset_sha256,
        "gates_passed": True,
        "causality_and_online_probe": probe,
        "prefit_gate_summary": {
            "null_rate": prefit_gate["null_rate"],
            "regime_adf_pass_count": prefit_gate["regime_adf_pass_count"],
            "regime_adf_kpss_pass_count": prefit_gate["regime_adf_kpss_pass_count"],
            "asset_adf_pass_count": prefit_gate["asset_adf_pass_count"],
            "asset_adf_kpss_pass_count": prefit_gate["asset_adf_kpss_pass_count"],
            "max_internal_regime_corr": prefit_gate["max_internal_regime_corr"],
            "max_internal_asset_corr": prefit_gate["max_internal_asset_corr"],
            "max_abs_corr_vs_existing_d3_np": prefit_gate["max_abs_corr_vs_existing_d3_np"],
            "most_correlated_existing_pair": prefit_gate["most_correlated_existing_pair"],
            "max_abs_train_ic_h1": prefit_gate["max_abs_train_ic_h1"],
        },
        "coverage_summary": {
            "regime_mean_nonzero_pct": cov_report["regime_mean_nonzero_pct"],
            "regime_nonzero_pct": cov_report["regime_nonzero_pct"],
            "asset_nonzero_active_pct": asset_nonzero_active,
            "asset_mean_nonzero_active_pct": round(
                float(np.mean(list(asset_nonzero_active.values()))), 2
            ),
            "n_harvested_series": cov_report["n_harvested_series"],
            "per_series_coverage": cov_report["per_series_coverage"],
        },
        "sources_provenance": provenance_log,
        "elapsed_s": elapsed_s,
    }
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[{mkt}] DONE in {elapsed_s:.1f}s | sha256={dataset_sha256[:12]} | "
        f"regime_nz={cov_report['regime_mean_nonzero_pct']}% | "
        f"asset_active_nz={manifest['coverage_summary']['asset_mean_nonzero_active_pct']}% | "
        f"max|r|_vs_D3NP={prefit_gate['max_abs_corr_vs_existing_d3_np']} | "
        f"causal={probe['causality_max_abs_diff']} | "
        f"online={probe['online_vs_batch_max_abs_diff']} | "
        f"gates_passed={gates_ok}",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Harvest & causally align public external multimodal datasets (< 2024-01-01)."
    )
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["US", "CN"],
        choices=["US", "CN"],
        help="Strictly separate FM-8 markets to materialize (default: US CN).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Writable output directory (outside read-only source trees and outside git repo).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional local raw download cache dir (defaults to <output-dir>/_raw_cache).",
    )
    parser.add_argument(
        "--d3-dir",
        type=Path,
        default=None,
        help="Optional read-only D3+NoisePurity directory containing {US,CN}/universe_index_*.npz.",
    )
    parser.add_argument(
        "--materialization-root",
        type=Path,
        default=None,
        help=(
            "Read-only prepared-v3.1/encoded-history-v3.1/targets-v3.1 root "
            "(or set MARS_TITAN_MATERIALIZATION_ROOT)."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run strictly from --cache-dir with zero live network requests.",
    )
    parser.add_argument(
        "--strict-fail-on-2024",
        action="store_true",
        help="Hard abort if any raw input record contains a >= 2024-01-01 date.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Parallel download worker count (default: 8).",
    )
    parser.add_argument(
        "--skip-d3-redundancy",
        action="store_true",
        help="Skip cross-correlation audit against existing D3+NoisePurity memmaps.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast hermetic synthetic verification mode (zero network, zero disk sources).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mat_root = args.materialization_root
    if mat_root is None and os.environ.get("MARS_TITAN_MATERIALIZATION_ROOT"):
        mat_root = Path(os.environ["MARS_TITAN_MATERIALIZATION_ROOT"])
    cache_dir = args.cache_dir if args.cache_dir is not None else (args.output_dir / "_raw_cache")

    if args.synthetic:
        harvested: dict[str, HarvestedSeries] = {}
        prov_log: list[dict[str, Any]] = []
    else:
        print(
            f"Harvesting public catalog (offline={args.offline}, cache={cache_dir})...", flush=True
        )
        harvester = PublicDataHarvester(
            cache_dir=cache_dir,
            offline=bool(args.offline),
            strict_fail_on_2024=bool(args.strict_fail_on_2024),
        )
        catalog = build_default_source_catalog()
        harvested, prov_log = harvester.harvest_catalog(catalog, max_workers=int(args.max_workers))
        n_ok = sum(1 for p in prov_log if p.get("status") == "ok")
        n_fail = sum(1 for p in prov_log if p.get("status") != "ok")
        print(
            f"Catalog harvest complete: {n_ok}/{len(prov_log)} sources OK, "
            f"{len(harvested)} sealed pre-2024 series ready ({n_fail} optional failed/empty).",
            flush=True,
        )

    for mkt_raw in args.markets:
        mkt = validate_market_fm8(mkt_raw)
        process_market(
            market=mkt,
            harvested=harvested,
            provenance_log=prov_log,
            output_root=args.output_dir,
            d3_root=args.d3_dir,
            materialization_root=mat_root,
            strict_fail_on_2024=bool(args.strict_fail_on_2024),
            skip_d3_redundancy=bool(args.skip_d3_redundancy),
            synthetic=bool(args.synthetic),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

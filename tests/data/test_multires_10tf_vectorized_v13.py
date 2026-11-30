"""Tests for the vectorized, strictly causal 10-timeframe intraday block (v13).

Synthetic lakes are produced with the real v10 harvester roll-up code, so the fixtures follow
the exact conventions of the production lake (session typing, bar indices, daily micro columns,
monthly/yearly roll-ups) and the weekly bars come from the reference weekly builder.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.data import multires_10tf_direct_fusion_v11 as ref
from mars_titan.data import multires_10tf_vectorized_v13 as v13
from mars_titan.data.multiframe_market_harvester_v10 import (
    aggregate_intraday_timeframes,
    build_daily_monthly_yearly,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    sanitize_and_dedupe_1m,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE = Path.home() / ".local" / "state" / "mars-titan"
REAL_V13 = STATE / "dataset_v13_launch" / "blocks"
REAL_LAKE = STATE / "multiframe_market_lake_v10"
REAL_WEEKLY = STATE / "dataset_v10_moderno_2000_2023"
REAL_INDEX = (
    Path.home()
    / ".gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab"
    / "master_multimodal_dataset_v10"
)

TZ = {"US": ZoneInfo("America/New_York"), "CN": ZoneInfo("Asia/Shanghai")}
HOLIDAYS = {
    "US": {"2022-11-24", "2022-12-26", "2023-01-02", "2023-01-16"},
    "CN": {"2023-01-02"},
}
COLS_1M = [
    "ticker",
    "timestamp_utc",
    "session_date",
    "session_type",
    "open",
    "high",
    "low",
    "close",
    "volume",
]
ADJ_FACTORS = (1.0, 0.5, 0.25, 1.0, 2.0, 0.8)


# ---------------------------------------------------------------------------
# Synthetic lake helpers
# ---------------------------------------------------------------------------


def _epoch_day(iso: str) -> int:
    return (date.fromisoformat(iso) - date(1970, 1, 1)).days


def _sessions(market: str, start: str, end: str) -> list[str]:
    out: list[str] = []
    cur, last = date.fromisoformat(start), date.fromisoformat(end)
    while cur <= last:
        iso = cur.isoformat()
        if cur.weekday() < 5 and iso not in HOLIDAYS[market]:
            out.append(iso)
        cur += timedelta(days=1)
    return out


def _utc_offset_minutes(market: str, iso: str) -> int:
    d = date.fromisoformat(iso)
    off = datetime(d.year, d.month, d.day, 12, tzinfo=TZ[market]).utcoffset()
    assert off is not None
    return int(off.total_seconds() // 60)


def _close_minute(market: str, iso: str) -> int:
    """First local minute that is no longer part of the regular session."""
    if market == "CN":
        return 901
    return 780 if iso in v13.US_EARLY_CLOSE_DATES else 960


def _minute_grid(market: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (lake-RTH-typed minutes, extended-hours minutes) in exchange-local time."""
    if market == "US":
        return np.arange(570, 960), np.concatenate([np.arange(545, 570), np.arange(960, 985)])
    rth = np.concatenate([np.arange(570, 691), np.arange(780, 901)])
    return rth, np.array([555, 565, 720, 905, 910])


def _synth_market(market: str, start: str, end: str, seed: int, n_tickers: int = 6):
    """Random real-looking minute bars plus split/dividend-adjusted daily bars."""
    rng = np.random.default_rng(seed)
    sessions = _sessions(market, start, end)
    if market == "US":
        tickers = sorted(f"T{chr(65 + k)}{k}" for k in range(n_tickers))
    else:
        tickers = sorted(f"{600000 + 7 * k:06d}.SS" for k in range(n_tickers))
    rth, ext = _minute_grid(market)
    minute_rows: list[pd.DataFrame] = []
    daily_rows: list[dict[str, object]] = []
    for k, tk in enumerate(tickers):
        px = 20.0 + 13.0 * k
        af = ADJ_FACTORS[k % len(ADJ_FACTORS)]
        for j, iso in enumerate(sessions):
            profile = (k + j) % 6
            if profile == 0:
                mins = rth
            elif profile == 1:
                mins = np.sort(rng.choice(rth, size=max(3, len(rth) * 2 // 5), replace=False))
            elif profile == 2:
                mins = rth[:1]
            elif profile == 3:
                mins = rth[[0, len(rth) // 3, len(rth) // 2][: 2 + (j % 2)]]
            elif profile == 4:
                mins = rth[:0]
            else:
                mins = np.sort(rng.choice(rth, size=int(rng.integers(4, 13)), replace=False))
            if len(mins):
                extra = ext[rng.random(len(ext)) < 0.4]
                mins = np.sort(np.concatenate([mins, extra]))
            n = len(mins)
            day_open = px
            if n:
                steps = rng.normal(0.0, 0.0015, size=n)
                steps[rng.random(n) < 0.25] = 0.0
                closes = np.round(px * np.exp(np.cumsum(steps)), 2)
                closes = np.maximum(closes, 0.05)
                opens = np.concatenate([[px], closes[:-1]])
                gap = rng.random(n) < 0.3
                opens = np.where(gap, np.round(opens * (1.0 + rng.normal(0, 4e-4, n)), 2), opens)
                opens = np.maximum(opens, 0.05)
                highs = np.round(
                    np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, 5e-4, n))), 2
                )
                lows = np.round(np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, 5e-4, n))), 2)
                highs = np.maximum(highs, np.maximum(opens, closes))
                lows = np.maximum(np.minimum(lows, np.minimum(opens, closes)), 0.01)
                vols = rng.integers(0, 9000, size=n).astype(np.float64)
                vols[rng.random(n) < 0.15] = 0.0
                off = _utc_offset_minutes(market, iso)
                epoch_min = _epoch_day(iso) * 1440 + mins - off
                minute_rows.append(
                    pd.DataFrame(
                        dict(
                            ticker=tk,
                            timestamp_utc=pd.to_datetime(epoch_min * 60, unit="s", utc=True),
                            open=opens,
                            high=highs,
                            low=lows,
                            close=closes,
                            volume=vols,
                        )
                    )
                )
                reg = (mins >= 570) & (mins < _close_minute(market, iso))
                if market == "CN":
                    reg &= (mins <= 690) | (mins >= 780)
                px = float(closes[-1])
            else:
                reg = np.zeros(0, dtype=bool)
            if reg.any():
                d_o, d_c = float(opens[reg][0]), float(closes[reg][-1])
                d_h, d_l = float(highs[reg].max()), float(lows[reg].min())
                d_v = float(vols[reg].sum()) * 1.1 + 100.0
            else:
                d_c = round(day_open * float(np.exp(rng.normal(0, 0.01))), 2)
                d_o = day_open
                d_h, d_l = max(d_o, d_c) * 1.004, min(d_o, d_c) * 0.997
                d_v = float(rng.integers(1000, 90000))
                px = d_c
            if not (k == 1 and j % 11 == 5):  # one ticker misses some audited daily bars
                daily_rows.append(
                    dict(
                        ticker=tk,
                        session=iso,
                        open=d_o * af,
                        high=d_h * af,
                        low=d_l * af,
                        close=d_c * af,
                        volume=d_v / af,
                    )
                )
    minute_df = pd.concat(minute_rows, ignore_index=True)
    return minute_df, pd.DataFrame(daily_rows), tickers, sessions


def _write_parquet(df: pd.DataFrame, path: Path, row_group_size: int = 1500) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False),
        path,
        compression="zstd",
        row_group_size=row_group_size,
    )


def _write_lake(
    root: Path,
    market: str,
    minute_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    tickers: list[str],
    sessions: list[str],
    **cfg_kwargs: object,
) -> v13.MaterializeConfig:
    """Build a lake with the production harvester roll-ups and return a materializer config."""
    lake = root / "lake" / market
    df = classify_sessions_and_buckets(sanitize_and_dedupe_1m(minute_df), market)
    micro_parts = []
    for yr, grp in df.groupby(df["session_date"].str.slice(0, 4), sort=True):
        if market == "US":  # month-clustered row groups, as in the production US files
            order = grp.assign(_m=grp["session_date"].str.slice(0, 7)).sort_values(
                ["_m", "ticker", "timestamp_utc"], kind="mergesort"
            )
            parts = [g.drop(columns="_m") for _, g in order.groupby("_m", sort=True)]
        else:  # ticker-sorted row groups, as in the production CN files
            parts = [grp.sort_values(["ticker", "timestamp_utc"], kind="mergesort")]
        tf_parts: dict[str, list[pd.DataFrame]] = {}
        for part in parts:
            tfs = aggregate_intraday_timeframes(part, market)
            for tf, tdf in tfs.items():
                tf_parts.setdefault(tf, []).append(tdf)
            micro_parts.append(compute_daily_intraday_microstructure(part, tfs["5m"]))
        _write_parquet(pd.concat(parts, ignore_index=True)[COLS_1M], lake / "1m" / f"{yr}.parquet")
        for tf, frames in tf_parts.items():
            _write_parquet(pd.concat(frames, ignore_index=True), lake / tf / f"{yr}.parquet")
    micro = pd.concat(micro_parts, ignore_index=True)
    prepared = root / "prepared"
    for tk, grp in daily_df.groupby("ticker"):
        _write_parquet(grp.drop(columns="ticker"), prepared / market / str(tk) / "prices.parquet")
    for tk in tickers:
        (prepared / market / tk).mkdir(parents=True, exist_ok=True)
    build_daily_monthly_yearly(prepared, market, tickers, micro, lake)
    px_dir = root / "dataset_a" / market / "precios_multiresolucion"
    (px_dir / "1d").mkdir(parents=True, exist_ok=True)
    for p in sorted((lake / "1d").glob("*.parquet")):
        if int(p.stem) < 2024:
            shutil.copy2(p, px_dir / "1d" / p.name)
    ref.build_weekly_1w_parquets_pre2024(root / "dataset_a", markets=(market,))
    index_path = root / "index" / market / f"universe_index_{market}.npz"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        index_path,
        session_dates=np.array(sessions, dtype="<U10"),
        session_epochs=np.array([_epoch_day(s) for s in sessions], dtype=np.int32),
        tickers=np.array(tickers, dtype="<U32"),
        market=np.array(market),
        dataset_sha256=np.array("0" * 64),
    )
    kwargs: dict[str, object] = dict(threads=2, workers=1, memory_limit_gb=2.0)
    kwargs.update(cfg_kwargs)
    return v13.MaterializeConfig(
        market=market,
        lake_root=root / "lake",
        weekly_path=px_dir / "1w" / "all_weeks.parquet",
        index_path=index_path,
        out_dir=root / "blocks" / market / "intraday_10tf",
        **kwargs,
    )


def _after_cutoff_mask(market: str, minute_df: pd.DataFrame, cutoff: str) -> np.ndarray:
    """Minute bars that are not yet closed at the regular close of session `cutoff`."""
    ts = pd.to_datetime(minute_df["timestamp_utc"], utc=True)
    epoch_min = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(minutes=1)).to_numpy()
    close_local = _close_minute(market, cutoff)
    if market == "CN":  # CN stamps carry the bar end: 15:00 is the last regular bar
        close_local -= 1
        limit = _epoch_day(cutoff) * 1440 + close_local - _utc_offset_minutes(market, cutoff)
        return epoch_min > limit
    limit = _epoch_day(cutoff) * 1440 + close_local - _utc_offset_minutes(market, cutoff)
    return epoch_min >= limit


def _materialize(cfg: v13.MaterializeConfig, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
    v13.materialize_block(cfg, **kwargs)
    block = v13.open_block(cfg.out_dir)
    return np.array(block.features), np.array(block.mask)


def _traj_cfg(cfg: v13.MaterializeConfig) -> v13.MaterializeConfig:
    return replace(cfg, out_dir=cfg.out_dir.parent / v13.TRAJ_BLOCK_NAME)


def _materialize_traj(cfg: v13.MaterializeConfig) -> tuple[np.ndarray, np.ndarray]:
    """Materialize the trajectory block that sits next to ``cfg.out_dir``."""
    v13.materialize_trajectory_block(_traj_cfg(cfg))
    block = v13.open_block(_traj_cfg(cfg).out_dir)
    return np.array(block.features), np.array(block.mask)


SPAN = ("2022-11-14", "2023-01-20")


@pytest.fixture(scope="module")
def lakes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for market, seed in (("US", 11), ("CN", 23)):
        root = tmp_path_factory.mktemp(f"lake_{market}")
        minute_df, daily_df, tickers, sessions = _synth_market(market, *SPAN, seed=seed)
        cfg = _write_lake(root, market, minute_df, daily_df, tickers, sessions)
        feats, mask = _materialize(cfg)
        traj, traj_mask = _materialize_traj(cfg)
        out[market] = dict(
            cfg=cfg,
            minute=minute_df,
            daily=daily_df,
            tickers=tickers,
            sessions=sessions,
            features=feats,
            mask=mask,
            traj=traj,
            traj_mask=traj_mask,
        )
    return out


# ---------------------------------------------------------------------------
# 1. Contract and numerical kernels
# ---------------------------------------------------------------------------


def test_contract_matches_reference_adapter() -> None:
    assert v13.TIMEFRAMES_10 == ref.TIMEFRAMES_10
    assert v13.FEATURES_PER_TF_10 == ref.FEATURES_PER_TF_10
    assert v13.EXPECTED_BARS_PER_TF == ref.EXPECTED_BARS_PER_TF
    assert v13.INTRADAY_TIMEFRAMES == ref.INTRADAY_TIMEFRAMES
    assert v13.MACRO_TIMEFRAMES == ref.MACRO_AGG_TIMEFRAMES
    assert v13.IDX_1D == ref.TF_TO_IDX["1d"]
    assert v13.SEAL_DATE == ref.PRE_2024_DATE
    assert v13.SEAL_EPOCH_DAY == _epoch_day("2024-01-01") == 19723
    cfg = ref.MultiScale10TFConfig()
    assert (cfg.n_timeframes, cfg.in_channels) == (len(v13.TIMEFRAMES_10), 16)
    assert v13.BATCH_KEY_FEATURES == "multires_10tf_features"
    assert v13.BATCH_KEY_MASK == "multires_10tf_observed_mask"
    train_src = (REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py").read_text()
    assert f'batch.get("{v13.BATCH_KEY_FEATURES}")' in train_src
    assert f'batch.get("{v13.BATCH_KEY_MASK}")' in train_src


def test_rowwise_numpy_reductions_are_bit_identical_to_1d() -> None:
    """The per-length batching relies on axis=-1 reductions matching 1-D reductions bitwise."""
    rng = np.random.default_rng(5)
    for n in (1, 2, 3, 7, 8, 9, 26, 78, 129, 241, 390):
        x = rng.standard_normal((33, n)) * np.exp(3.0 * rng.standard_normal((33, n)))
        for g in range(33):
            row = x[g]
            assert x.sum(axis=1)[g] == np.sum(row)
            assert x.mean(axis=1)[g] == np.mean(row)
            assert x.var(axis=1)[g] == np.var(row)
            assert x.std(axis=1)[g] == np.std(row)
            if n > 1:
                assert x[:, 1:].mean(axis=1)[g] == np.mean(row[1:])
                assert x[:, :-1].var(axis=1)[g] == np.var(row[:-1])


def _random_group(rng: np.random.Generator, n: int, mode: int) -> dict[str, np.ndarray]:
    px = float(rng.uniform(0.5, 300.0))
    steps = rng.normal(0.0, 0.002, size=n)
    if mode == 1:
        steps[:] = 0.0
    elif mode == 2:
        steps[rng.random(n) < 0.6] = 0.0
    c = np.maximum(np.round(px * np.exp(np.cumsum(steps)), 2), 0.01)
    o = np.concatenate([[px], c[:-1]])
    if mode != 1:
        o = np.maximum(np.round(o * (1.0 + rng.normal(0, 3e-4, n)), 2), 0.01)
    h = np.maximum(o, c) + np.round(np.abs(rng.normal(0, 0.02, n)), 2) * (mode != 1)
    lo = np.maximum(
        np.minimum(o, c) - np.round(np.abs(rng.normal(0, 0.02, n)), 2) * (mode != 1), 0.01
    )
    v = rng.integers(0, 20000, size=n).astype(np.float64)
    if mode == 3:
        v[:] = 0.0
    vw = (h + lo + c) / 3.0
    if mode == 4:
        vw[rng.random(n) < 0.5] = np.nan
    return dict(open=o, high=h, low=lo, close=c, volume=v, vwap=vw)


@pytest.mark.parametrize("tf", ["1m", "5m", "30m", "4h"])
def test_intraday_aggregation_bit_identical_to_reference(tf: str) -> None:
    rng = np.random.default_rng(101)
    lengths = list(range(1, 14)) + [26, 78, 130, 241, 390] + list(rng.integers(1, 391, size=60))
    groups = [_random_group(rng, int(n), int(i % 5)) for i, n in enumerate(lengths)]
    order = rng.permutation(len(groups))
    groups = [groups[i] for i in order]
    counts = np.array([len(g["close"]) for g in groups], dtype=np.int64)
    cat = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    got = v13.aggregate_intraday_groups(
        tf,
        counts,
        cat["open"],
        cat["high"],
        cat["low"],
        cat["close"],
        cat["volume"],
        None if tf == "1m" else cat["vwap"],
    )
    assert got.dtype == np.float32 and got.shape == (len(groups), 16)
    for g, grp in enumerate(groups):
        bars = []
        for i in range(len(grp["close"])):
            bar = {k: float(grp[k][i]) for k in ("open", "high", "low", "close", "volume")}
            if tf != "1m":
                bar["vwap"] = None if np.isnan(grp["vwap"][i]) else float(grp["vwap"][i])
            bars.append(bar)
        want = ref._aggregate_intraday_session_bars(tf, bars)
        np.testing.assert_array_equal(got[g], want, err_msg=f"group {g} n={len(bars)}")


def test_daily_and_macro_features_bit_identical_to_reference() -> None:
    rng = np.random.default_rng(77)
    n = 400
    c = rng.uniform(0.5, 400.0, n)
    o = c * np.exp(rng.normal(0, 0.02, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.integers(0, 10**7, n).astype(np.float64)
    v[:20] = 0.0
    o[20:30] = c[20:30]
    rv = np.abs(rng.normal(0.01, 0.01, n))
    rv[::7] = np.nan
    vwap = c * np.exp(rng.normal(0, 0.005, n))
    vwap[::5] = np.nan
    got = v13.daily_features(o, h, lo, c, v, rv, vwap)
    for i in range(n):
        want = ref._compute_microstructure_16(
            tf="1d",
            open_p=float(o[i]),
            high_p=float(h[i]),
            low_p=float(lo[i]),
            close_p=float(c[i]),
            volume=float(v[i]),
            rv=float(rv[i]),
            bipower_var=None,
            realized_var=None,
            vwap=None if np.isnan(vwap[i]) else float(vwap[i]),
            n_bars=1.0,
        )
        np.testing.assert_array_equal(got[i], want, err_msg=f"daily row {i}")

    # Macro bars: 40 tickers with 1..9 consecutive bars each; history is the last <= 4 bars.
    sizes = rng.integers(1, 10, size=40)
    tix = np.repeat(np.arange(40), sizes)
    m = int(sizes.sum())
    mc = rng.uniform(1.0, 200.0, m)
    mo = mc * np.exp(rng.normal(0, 0.05, m))
    mh = np.maximum(mo, mc) * (1 + np.abs(rng.normal(0, 0.03, m)))
    ml = np.minimum(mo, mc) * (1 - np.abs(rng.normal(0, 0.03, m)))
    mv = rng.integers(0, 10**8, m).astype(np.float64)
    mrv = np.abs(rng.normal(0.02, 0.01, m))
    mrv[::9] = np.nan
    rvar = np.abs(rng.normal(0.001, 0.001, m))
    rvar[::4] = 0.0
    bvar = rvar * rng.uniform(0.2, 1.3, m)
    ntd = rng.integers(1, 6, m).astype(np.float64)
    for tf, with_var in (("1w", True), ("1mo", False), ("1y", False)):
        got_m = v13.macro_bar_features(
            tf,
            tix,
            mo,
            mh,
            ml,
            mc,
            mv,
            mrv,
            rvar if with_var else None,
            bvar if with_var else None,
            ntd,
        )
        for j in range(m):
            first = j - min(3, int(np.sum(tix[:j] == tix[j])))
            hh, ll = mh[first : j + 1], ml[first : j + 1]
            cs = ref._corwin_schultz_spread_from_series(hh, ll) if len(hh) >= 2 else None
            peak = float(np.max(hh))
            dd = max((peak - float(mc[j])) / max(peak, 1e-8), 0.0)
            want = ref._compute_microstructure_16(
                tf=tf,
                open_p=float(mo[j]),
                high_p=float(mh[j]),
                low_p=float(ml[j]),
                close_p=float(mc[j]),
                volume=float(mv[j]),
                rv=float(mrv[j]),
                bipower_var=float(bvar[j]) if with_var else None,
                realized_var=float(rvar[j]) if with_var else None,
                vwap=None,
                n_bars=float(ntd[j]),
                cs_roll_spread=cs,
                trailing_dd=dd,
            )
            np.testing.assert_array_equal(got_m[j], want, err_msg=f"{tf} bar {j}")


# ---------------------------------------------------------------------------
# 2. Session clock, calendars and seal
# ---------------------------------------------------------------------------


def _utc_minute(iso: str, hhmm: str) -> int:
    hh, mm = (int(x) for x in hhmm.split(":"))
    return _epoch_day(iso) * 1440 + hh * 60 + mm


def test_regular_bar_mask_maps_session_date_to_utc_clock() -> None:
    d = "2023-06-14"
    cn = [
        (d, "01:30", True),  # 09:30 Shanghai, opening auction print
        (d, "03:30", True),  # 11:30, last morning bar (stamps carry the bar end)
        (d, "03:31", False),  # lunch break
        (d, "04:59", False),
        (d, "05:00", True),  # 13:00
        (d, "07:00", True),  # 15:00, last regular bar
        (d, "07:01", False),  # after the close
        (d, "01:29", False),  # pre-open
        ("2023-06-13", "16:30", False),  # 00:30 local on the session date
        ("2023-06-15", "01:30", False),  # next local day stamped with this session
    ]
    em = np.array([_utc_minute(day, hm) for day, hm, _ in cn], dtype=np.int64)
    ok = v13.regular_bar_mask("CN", em, np.full(len(cn), _epoch_day(d), dtype=np.int64))
    assert ok.tolist() == [w for _, _, w in cn]

    winter, summer, half = "2023-01-10", "2023-06-14", "2022-11-25"
    us = [
        (winter, winter, "14:30", True),  # 09:30 EST
        (winter, winter, "20:59", True),  # 15:59 EST, closes at 16:00
        (winter, winter, "21:00", False),
        (winter, winter, "14:29", False),
        (summer, summer, "13:30", True),  # 09:30 EDT
        (summer, summer, "19:59", True),
        (summer, summer, "20:00", False),
        (summer, summer, "13:29", False),
        (half, half, "17:59", True),  # 12:59 EST on the 13:00 early close
        (half, half, "18:00", False),  # lake-typed RTH, but after the official close
        (half, half, "20:30", False),
        (winter, "2023-01-11", "14:30", False),  # session label does not match the local date
    ]
    em = np.array([_utc_minute(day, hm) for _, day, hm, _ in us], dtype=np.int64)
    sess = np.array([_epoch_day(s) for s, _, _, _ in us], dtype=np.int64)
    assert v13.regular_bar_mask("US", em, sess).tolist() == [w for *_, w in us]
    assert half in v13.US_EARLY_CLOSE_DATES


def test_us_early_close_calendar_matches_exchange_calendars() -> None:
    xcals = pytest.importorskip("exchange_calendars")
    cal = xcals.get_calendar("XNYS", start="2000-01-01", end="2023-12-31")
    want = {ts.strftime("%Y-%m-%d") for ts in cal.early_closes}
    got = {d for d in v13.US_EARLY_CLOSE_DATES if "2000-01-01" <= d <= "2023-12-31"}
    assert got == want
    closes = cal.schedule.loc[sorted(want), "close"].dt.tz_convert("America/New_York")
    assert set(closes.dt.strftime("%H:%M")) == {"13:00"}


def test_period_available_epoch_is_a_pure_calendar_rule() -> None:
    """A weekly/monthly/yearly bar is usable from the last weekday of its period onwards."""

    def avail(tf: str, iso: str) -> str:
        out = v13.period_available_epoch(tf, np.array([_epoch_day(iso)], dtype=np.int64))
        return (date(1970, 1, 1) + timedelta(days=int(out[0]))).isoformat()

    assert avail("1w", "2023-06-14") == "2023-06-16"  # Wednesday -> that week's Friday
    assert avail("1w", "2023-06-16") == "2023-06-16"
    assert avail("1w", "2023-04-06") == "2023-04-07"  # Good Friday week closes on the Friday
    assert avail("1mo", "2023-06-14") == "2023-06-30"
    assert avail("1mo", "2023-09-29") == "2023-09-29"  # Sep 30, 2023 is a Saturday
    assert avail("1mo", "2023-12-01") == "2023-12-29"  # Dec 31, 2023 is a Sunday
    assert avail("1y", "2022-03-01") == "2022-12-30"  # Dec 31, 2022 is a Saturday
    assert avail("1y", "2021-12-31") == "2021-12-31"
    with pytest.raises(ValueError, match="weekend"):
        v13.period_available_epoch("1w", np.array([_epoch_day("2023-06-17")], dtype=np.int64))


def test_master_index_seal_rejects_2024_sessions(tmp_path: Path) -> None:
    path = tmp_path / "universe_index_US.npz"
    days = ["2023-12-28", "2023-12-29", "2024-01-02"]
    np.savez(
        path,
        session_dates=np.array(days),
        session_epochs=np.array([_epoch_day(d) for d in days], dtype=np.int32),
        tickers=np.array(["AAA", "BBB"]),
    )
    with pytest.raises(ValueError, match="2024 SEAL"):
        v13.load_master_index(path)


# ---------------------------------------------------------------------------
# 3. End-to-end on synthetic lakes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_block_layout_dtype_and_zero_synthetic_fill(lakes, market: str) -> None:
    info = lakes[market]
    feats, mask = info["features"], info["mask"]
    n_t, n_n = len(info["sessions"]), len(info["tickers"])
    assert feats.shape == (n_t, n_n, 10, 16) and feats.dtype == np.float32
    assert mask.shape == (n_t, n_n, 10) and mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}
    assert np.isfinite(feats).all()
    assert float(np.abs(feats[mask == 0]).max(initial=0.0)) == 0.0
    for tf_idx in range(10):
        assert mask[..., tf_idx].sum() > 0, v13.TIMEFRAMES_10[tf_idx]
    block = v13.open_block(info["cfg"].out_dir)
    assert block.tickers.tolist() == info["tickers"]
    assert block.session_epochs.tolist() == [_epoch_day(s) for s in info["sessions"]]


@pytest.mark.parametrize("market", ["US", "CN"])
def test_synthetic_block_matches_reference_builder_on_all_pairs(lakes, market: str) -> None:
    info = lakes[market]
    rep = v13.verify_block_against_reference(info["cfg"], pairs="all")
    assert rep["n_pairs"] == len(info["sessions"]) * len(info["tickers"])
    assert rep["mask_mismatches"] == 0, rep
    assert rep["max_abs_err"] == 0.0, rep
    assert rep["n_observed_tf_cells"] > 500


@pytest.mark.parametrize(
    ("market", "cutoff"),
    [
        ("US", "2022-11-25"),  # 13:00 early close on a Friday
        ("US", "2022-12-14"),  # mid-week, mid-month
        ("US", "2022-12-30"),  # last session of the week, the month and the year
        ("CN", "2022-12-14"),
        ("CN", "2022-12-30"),
    ],
)
def test_future_mutation_and_truncation_do_not_change_the_past(
    lakes, tmp_path: Path, market: str, cutoff: str
) -> None:
    info = lakes[market]
    minute_df, daily_df = info["minute"], info["daily"]
    t_cut = info["sessions"].index(cutoff)
    late = _after_cutoff_mask(market, minute_df, cutoff)
    assert late.any() and (~late).any()
    late_daily = (daily_df["session"] > cutoff).to_numpy()

    mutated = minute_df.copy()
    for col in ("open", "high", "low", "close"):
        mutated.loc[late, col] = np.round(mutated.loc[late, col] * 1.37, 2)
    mutated.loc[late, "volume"] = mutated.loc[late, "volume"] * 3.0 + 100.0
    mutated_daily = daily_df.copy()
    for col in ("open", "high", "low", "close"):
        mutated_daily.loc[late_daily, col] = mutated_daily.loc[late_daily, col] * 1.21
    mutated_daily.loc[late_daily, "volume"] = mutated_daily.loc[late_daily, "volume"] * 2.0

    variants = {
        "mutated": (mutated, mutated_daily),
        "truncated": (minute_df.loc[~late], daily_df.loc[~late_daily]),
    }
    base_f, base_m = info["features"], info["mask"]
    for name, (m_df, d_df) in variants.items():
        cfg = _write_lake(tmp_path / name, market, m_df, d_df, info["tickers"], info["sessions"])
        feats, mask = _materialize(cfg)
        np.testing.assert_array_equal(mask[: t_cut + 1], base_m[: t_cut + 1], err_msg=name)
        diff = np.abs(feats[: t_cut + 1] - base_f[: t_cut + 1])
        assert float(diff.max()) == 0.0, (name, np.argwhere(diff > 0)[:5].tolist())
        traj, traj_mask = _materialize_traj(cfg)
        np.testing.assert_array_equal(traj_mask[: t_cut + 1], info["traj_mask"][: t_cut + 1])
        traj_diff = np.abs(traj[: t_cut + 1] - info["traj"][: t_cut + 1])
        assert float(traj_diff.max()) == 0.0, (name, np.argwhere(traj_diff > 0)[:5].tolist())
        if name == "mutated":
            assert float(np.abs(traj[t_cut + 1 :] - info["traj"][t_cut + 1 :]).max()) > 0.0
        else:
            assert traj_mask[t_cut + 1 :].sum() == 0
        if name == "mutated":
            assert float(np.abs(feats[t_cut + 1 :] - base_f[t_cut + 1 :]).max()) > 0.0
        else:
            later = mask[t_cut + 1 :]
            assert later[..., :7].sum() == 0  # no bars exist after the cutoff


def test_reference_weekly_selection_would_leak_but_block_does_not(lakes) -> None:
    """On a Wednesday the block still serves the previous completed week, month and year."""
    info = lakes["US"]
    t = info["sessions"].index("2022-12-14")
    block = v13.open_block(info["cfg"].out_dir)
    rep = v13.verify_block_against_reference(
        info["cfg"], pairs=[(t, k) for k in range(len(info["tickers"]))], return_records=True
    )
    for rec in rep["records"]:
        assert max(r["last_date"] for r in rec["bars_by_tf"]["1w"]) <= "2022-12-09"
        assert max(r["last_date"] for r in rec["bars_by_tf"]["1mo"]) <= "2022-11-30"
        assert "1y" not in rec["bars_by_tf"]  # 2022 is still an open year
    assert block.mask[t, :, v13.TIMEFRAMES_10.index("1y")].sum() == 0
    t_end = info["sessions"].index("2022-12-30")
    assert block.mask[t_end, :, v13.TIMEFRAMES_10.index("1y")].sum() > 0


def test_pre2024_seal_ignores_poison_rows_and_never_opens_2024_files(tmp_path: Path) -> None:
    market = "CN"
    minute_df, daily_df, tickers, sessions = _synth_market(
        market, "2023-11-27", "2024-01-12", seed=5, n_tickers=4
    )
    pre = [s for s in sessions if s < "2024-01-01"]
    clean_cfg = _write_lake(
        tmp_path / "clean",
        market,
        minute_df.loc[~_after_cutoff_mask(market, minute_df, pre[-1])],
        daily_df.loc[daily_df["session"] <= pre[-1]],
        tickers,
        pre,
    )
    want_f, want_m = _materialize(clean_cfg)

    cfg = _write_lake(tmp_path / "poison", market, minute_df, daily_df, tickers, pre)
    lake = cfg.lake_root / market
    months = pq.read_table(lake / "1mo" / "all_months.parquet").to_pandas()
    assert (months["last_date"] >= "2024-01-01").any()  # realistic post-2023 roll-up rows
    for tf in ("1m", "5m", "15m", "30m", "1h", "4h", "1d"):
        y24, y23 = lake / tf / "2024.parquet", lake / tf / "2023.parquet"
        assert y24.exists()
        poison = pq.read_table(y24).to_pandas()
        for col in ("open", "high", "low", "close"):
            poison[col] = poison[col] * 7.0
        merged = pd.concat([pq.read_table(y23).to_pandas(), poison], ignore_index=True)
        _write_parquet(merged, y23)  # 2024 rows smuggled into the 2023 file
        y24.write_bytes(b"not a parquet file")  # opening it would raise
    feats, mask = _materialize(cfg)
    np.testing.assert_array_equal(mask, want_m)
    np.testing.assert_array_equal(feats, want_f)
    manifest = v13.finalize_manifest(cfg)
    assert manifest["seal"]["max_session_epoch_day"] < v13.SEAL_EPOCH_DAY
    assert manifest["seal"]["max_session_date"] == pre[-1]
    want_traj, want_traj_mask = _materialize_traj(clean_cfg)
    traj, traj_mask = _materialize_traj(cfg)
    assert want_traj_mask.sum() > 0
    np.testing.assert_array_equal(traj_mask, want_traj_mask)
    np.testing.assert_array_equal(traj, want_traj)


def test_cn_bars_with_mismatched_session_label_are_rejected(tmp_path: Path) -> None:
    """A UTC/local mix-up would attach bars to the wrong session date; they must be dropped."""
    market = "CN"
    minute_df, daily_df, tickers, sessions = _synth_market(
        market, "2022-12-05", "2022-12-23", seed=9, n_tickers=4
    )
    clean_cfg = _write_lake(tmp_path / "clean", market, minute_df, daily_df, tickers, sessions)
    want_f, want_m = _materialize(clean_cfg)
    cfg = _write_lake(tmp_path / "bad", market, minute_df, daily_df, tickers, sessions)
    path = cfg.lake_root / market / "1m" / "2022.parquet"
    df = pq.read_table(path).to_pandas()
    victim = df.loc[(df["session_date"] == sessions[3]) & (df["session_type"] == 0)].copy()
    victim["session_date"] = sessions[2]  # same UTC stamps, previous session label
    victim["timestamp_utc"] = victim["timestamp_utc"] + pd.Timedelta(seconds=1)
    victim[["open", "high", "low", "close"]] *= 3.0
    _write_parquet(pd.concat([df, victim], ignore_index=True), path)
    feats, mask = _materialize(cfg)
    progress = v13.open_block(cfg.out_dir).progress
    dropped = sum(
        u["stats"].get("bars_dropped_session_mismatch", 0) for u in progress["units"].values()
    )
    assert dropped == len(victim)
    np.testing.assert_array_equal(mask, want_m)
    np.testing.assert_array_equal(feats, want_f)


def test_resume_chunking_and_worker_count_do_not_change_the_block(lakes, tmp_path: Path) -> None:
    info = lakes["US"]
    cfg = _write_lake(
        tmp_path / "resume",
        "US",
        info["minute"],
        info["daily"],
        info["tickers"],
        info["sessions"],
        workers=2,
        target_chunk_rows=4000,
    )
    first = v13.materialize_block(cfg, timeframes=("1d", "1w", "4h"))
    done_first = {k for k, u in first["units"].items() if u["status"] == "done"}
    assert done_first and all(k.split("/")[0] in {"1d", "1w", "4h"} for k in done_first)
    partial = v13.open_block(cfg.out_dir)
    assert partial.mask[..., v13.TIMEFRAMES_10.index("1m")].sum() == 0
    stamp = {k: first["units"][k]["finished_at"] for k in done_first}
    second = v13.materialize_block(cfg)
    assert {k: second["units"][k]["finished_at"] for k in done_first} == stamp  # not redone
    assert all(u["status"] == "done" for u in second["units"].values())
    assert max(u["stats"].get("chunks", 1) for u in second["units"].values()) > 1
    block = v13.open_block(cfg.out_dir)
    np.testing.assert_array_equal(np.array(block.mask), info["mask"])
    np.testing.assert_array_equal(np.array(block.features), info["features"])


def test_rollup_reproduces_lake_bars_on_regular_sessions(lakes) -> None:
    """The early-close re-aggregation uses the harvester formulas (checked on regular days)."""
    for market in ("US", "CN"):
        info = lakes[market]
        rep = v13.check_rollup_against_lake(info["cfg"], year=2022)
        assert rep["bars_compared"] > 200, rep
        assert rep["ohlcv_mismatches"] == 0, rep
        assert rep["max_vwap_rel_err"] <= 1e-12, rep


def test_cli_materializes_and_writes_manifest(lakes, tmp_path: Path) -> None:
    import materialize_intraday_10tf_v13 as cli

    info = lakes["CN"]
    cfg = info["cfg"]
    out_root = tmp_path / "v13"
    rc = cli.main(
        [
            "--markets",
            "CN",
            "--lake-root",
            str(cfg.lake_root),
            "--weekly-root",
            str(cfg.weekly_path.parents[3]),
            "--index-root",
            str(cfg.index_path.parents[1]),
            "--out-root",
            str(out_root),
            "--threads",
            "2",
            "--workers",
            "1",
            "--memory-limit-gb",
            "2",
            "--verify-pairs",
            "40",
        ]
    )
    assert rc == 0
    out_dir = out_root / "blocks" / "CN" / "intraday_10tf"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["schema"] == v13.SCHEMA_VERSION
    assert manifest["shape"] == [len(info["sessions"]), len(info["tickers"]), 10, 16]
    assert manifest["dtype"] == "float32"
    assert manifest["timeframes"] == list(v13.TIMEFRAMES_10)
    assert manifest["feature_names"] == list(v13.FEATURES_PER_TF_10)
    assert manifest["complete"] is True
    assert manifest["files"]["features.npy"]["sha256"] == v13.sha256_file(out_dir / "features.npy")
    assert manifest["files"]["mask.npy"]["sha256"] == v13.sha256_file(out_dir / "mask.npy")
    assert set(manifest["coverage_by_timeframe_year"]) == set(v13.TIMEFRAMES_10)
    assert manifest["integrity"]["non_finite_values"] == 0
    assert manifest["integrity"]["nonzero_values_in_masked_cells"] == 0
    assert manifest["integrity"]["observed_cells_match_progress"] is True
    assert manifest["integrity"]["observed_cells_by_timeframe"]["1m"] == int(
        info["mask"][..., 0].sum()
    )
    assert manifest["verification"]["max_abs_err"] == 0.0
    assert manifest["verification"]["n_pairs"] >= 40
    np.testing.assert_array_equal(
        np.load(out_dir / "features.npy", mmap_mode="r"), info["features"]
    )


def test_canonical_grid_alignment_is_recorded_and_enforced(lakes, tmp_path: Path) -> None:
    """The manifest carries the sessions and the ticker-list hash of the canonical panel grid."""
    info = lakes["CN"]
    cfg = info["cfg"]
    index = v13.load_master_index(cfg.index_path)
    grid = tmp_path / "panels" / "CN"
    grid.mkdir(parents=True)
    np.save(grid / "session_epochs.npy", index.session_epochs.astype(np.int32))
    (grid / "tickers.json").write_text(json.dumps(index.tickers.tolist()), encoding="utf-8")
    from_grid = v13.load_master_index(grid)
    assert from_grid.session_epochs.tolist() == index.session_epochs.tolist()
    assert from_grid.tickers.tolist() == index.tickers.tolist()

    manifest = v13.finalize_manifest(replace(cfg, grid_dir=grid))
    assert manifest["canonical_grid"]["checked"] and manifest["canonical_grid"]["matches"]
    assert manifest["session_epochs"] == index.session_epochs.tolist()
    assert manifest["n_sessions"] == len(info["sessions"])
    assert manifest["n_tickers"] == len(info["tickers"])
    assert manifest["tickers"] == info["tickers"]
    want_tickers = hashlib.sha256((grid / "tickers.json").read_bytes()).hexdigest()
    assert manifest["tickers_sha256"] == want_tickers
    assert manifest["canonical_grid"]["tickers_file_sha256"] == want_tickers
    want_sessions = hashlib.sha256(index.session_epochs.astype("<i8").tobytes()).hexdigest()
    assert manifest["session_epochs_sha256"] == want_sessions
    assert manifest["max_session_epoch_day"] < manifest["pre2024_epoch_day_limit"] == 19723

    # A grid that is not there yet is reported as unchecked, never as a match.
    pending = v13.finalize_manifest(replace(cfg, grid_dir=tmp_path / "panels" / "missing"))
    assert pending["canonical_grid"] == dict(
        dir=str(tmp_path / "panels" / "missing"), checked=False, matches=None
    )

    # Same tickers in another order, or one session less: fail closed.
    swapped = tmp_path / "swapped" / "CN"
    swapped.mkdir(parents=True)
    np.save(swapped / "session_epochs.npy", index.session_epochs.astype(np.int32))
    order = index.tickers.tolist()
    order[0], order[1] = order[1], order[0]
    (swapped / "tickers.json").write_text(json.dumps(order), encoding="utf-8")
    shorter = tmp_path / "shorter" / "CN"
    shorter.mkdir(parents=True)
    np.save(shorter / "session_epochs.npy", index.session_epochs[:-1].astype(np.int32))
    (shorter / "tickers.json").write_text(json.dumps(index.tickers.tolist()), encoding="utf-8")
    for bad in (swapped, shorter):
        with pytest.raises(ValueError, match="canonical grid mismatch"):
            v13.finalize_manifest(replace(cfg, grid_dir=bad))
        with pytest.raises(ValueError, match="canonical grid mismatch"):
            v13.materialize_block(replace(cfg, grid_dir=bad))


# ---------------------------------------------------------------------------
# 3b. Intra-session trajectory block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
def test_trajectory_kernel_bit_identical_to_reference_slices(market: str) -> None:
    n_slices = v13.TRAJ_SLICES[market]
    assert n_slices == ref.Causal10TimeframeTensorBuilder(market=market).n_traj_slices
    assert v13.TRAJ_FEATURES_6 == ref.TRAJ_FEATURES_6
    assert len(v13.TRAJ_SUB_BAR_NAMES[market]) == n_slices
    rng = np.random.default_rng(31)
    lengths = [n_slices] * 12 + list(rng.integers(1, n_slices + 1, size=60))
    groups = [_random_group(rng, int(n), int(i % 5)) for i, n in enumerate(lengths)]
    counts = np.array([len(g["close"]) for g in groups], dtype=np.int64)
    cat = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    got = v13.trajectory_slices(
        n_slices, counts, cat["open"], cat["high"], cat["low"], cat["close"], cat["volume"],
        cat["vwap"],
    )  # fmt: skip
    assert got.dtype == np.float32 and got.shape == (int(counts.sum()), 6)
    start = 0
    for grp in groups:
        m = len(grp["close"])
        bars = [
            dict(
                {k: float(grp[k][i]) for k in ("open", "high", "low", "close", "volume")},
                vwap=None if np.isnan(grp["vwap"][i]) else float(grp["vwap"][i]),
            )
            for i in range(m)
        ]
        want, want_mask = ref._build_session_trajectory_slices(bars, n_slices)
        # The reference spreads m < S bars by rank; values per bar must match in order.
        np.testing.assert_array_equal(got[start : start + m], want[want_mask > 0.5])
        if m == n_slices:
            np.testing.assert_array_equal(got[start : start + m], want)
        start += m


@pytest.mark.parametrize("market", ["US", "CN"])
def test_trajectory_block_layout_and_reference_equivalence(lakes, market: str) -> None:
    info = lakes[market]
    traj, traj_mask = info["traj"], info["traj_mask"]
    n_t, n_n, n_s = len(info["sessions"]), len(info["tickers"]), v13.TRAJ_SLICES[market]
    assert traj.shape == (n_t, n_n, n_s, 6) and traj.dtype == np.float32
    assert traj_mask.shape == (n_t, n_n, n_s) and traj_mask.dtype == np.uint8
    assert set(np.unique(traj_mask)) <= {0, 1}
    assert np.isfinite(traj).all()
    assert float(np.abs(traj[traj_mask == 0]).max(initial=0.0)) == 0.0
    # A session has trajectory slices iff it has 30m bars in the 10-timeframe block.
    has_30m = info["mask"][..., v13.TIMEFRAMES_10.index("30m")] > 0
    np.testing.assert_array_equal(traj_mask.any(axis=-1), has_30m)
    rep = v13.verify_trajectory_against_reference(_traj_cfg(info["cfg"]), pairs="all")
    assert rep["n_pairs"] == n_t * n_n and rep["passed"], rep
    assert rep["slot_mismatches"] == 0 and rep["max_abs_err"] == 0.0, rep
    assert rep["full_session_layout_mismatches"] == 0 and rep["n_full_sessions"] > 20, rep
    assert rep["n_pairs_with_bars"] > rep["n_full_sessions"]  # sparse sessions are covered too
    assert rep["n_exact"] == rep["n_values"] > 1000


def test_trajectory_slots_follow_the_exchange_clock_and_stop_at_the_close(lakes) -> None:
    """Sub-bar s is the 30m bar s of the session; nothing after the regular close enters."""
    info = lakes["US"]
    traj_mask = info["traj_mask"]
    t_half = info["sessions"].index("2022-11-25")  # 13:00 ET early close
    assert traj_mask[t_half, :, :7].sum() > 0
    assert traj_mask[t_half, :, 7:].sum() == 0  # 13:00-16:00 prints are typed RTH in the lake
    t_full = info["sessions"].index("2022-12-14")
    assert traj_mask[t_full, :, 12].sum() > 0  # 15:30-16:00, the last sub-bar of a full session
    assert v13.TRAJ_SUB_BAR_NAMES["US"][0] == "09:30-10:00"
    assert v13.TRAJ_SUB_BAR_NAMES["US"][6] == "12:30-13:00"
    assert v13.TRAJ_SUB_BAR_NAMES["US"][12] == "15:30-16:00"
    assert v13.TRAJ_SUB_BAR_NAMES["CN"][3] == "11:00-11:30"
    assert v13.TRAJ_SUB_BAR_NAMES["CN"][7] == "14:30-15:00"

    # Slot index == lake 30m bar_idx for every observed bar of a regular session.
    lake_30m = pq.read_table(info["cfg"].lake_root / "US" / "30m" / "2022.parquet").to_pandas()
    day = lake_30m.loc[lake_30m["session_date"] == "2022-12-14"]
    for k, ticker in enumerate(info["tickers"]):
        want = sorted(day.loc[day["ticker"] == ticker, "bar_idx"].astype(int).tolist())
        assert np.flatnonzero(traj_mask[t_full, k]).tolist() == want


def test_trajectory_cli_writes_standard_manifest(lakes, tmp_path: Path) -> None:
    import materialize_intraday_10tf_v13 as cli

    info = lakes["US"]
    cfg = info["cfg"]
    index = v13.load_master_index(cfg.index_path)
    grid = tmp_path / "panels"
    (grid / "US").mkdir(parents=True)
    np.save(grid / "US" / "session_epochs.npy", index.session_epochs.astype(np.int32))
    (grid / "US" / "tickers.json").write_text(json.dumps(index.tickers.tolist()), encoding="utf-8")
    out_root = tmp_path / "v13"
    rc = cli.main(
        [
            "--block", "intraday_traj",
            "--markets", "US",
            "--lake-root", str(cfg.lake_root),
            "--weekly-root", str(cfg.weekly_path.parents[3]),
            "--index-root", str(cfg.index_path.parents[1]),
            "--grid-root", str(grid),
            "--out-root", str(out_root),
            "--threads", "2",
            "--workers", "2",
            "--memory-limit-gb", "2",
            "--target-chunk-rows", "900",
            "--verify-pairs", "60",
        ]
    )  # fmt: skip
    assert rc == 0
    out_dir = out_root / "blocks" / "US" / "intraday_traj"
    assert not (out_root / "blocks" / "US" / "intraday_10tf").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["block"] == "intraday_traj" and manifest["schema"] == v13.TRAJ_SCHEMA_VERSION
    assert manifest["shape"] == [len(info["sessions"]), len(info["tickers"]), 13, 6]
    assert manifest["mask_shape"] == [len(info["sessions"]), len(info["tickers"]), 13]
    assert manifest["dtype"] == "float32" and manifest["mask_dtype"] == "uint8"
    assert (
        manifest["feature_names"] == list(v13.TRAJ_FEATURES_6)
        and len(manifest["feature_names"]) == 6
    )
    assert manifest["sub_bar_names"] == list(v13.TRAJ_SUB_BAR_NAMES["US"])
    assert len(manifest["sub_bar_names"]) == 13
    assert manifest["session_epochs"] == index.session_epochs.tolist()
    want_sessions = hashlib.sha256(index.session_epochs.astype("<i8").tobytes()).hexdigest()
    assert manifest["session_epochs_sha256"] == want_sessions
    want_tickers = hashlib.sha256((grid / "US" / "tickers.json").read_bytes()).hexdigest()
    assert manifest["tickers_sha256"] == want_tickers
    assert manifest["canonical_grid"]["checked"] and manifest["canonical_grid"]["matches"]
    assert manifest["complete"] is True
    for name in ("features.npy", "mask.npy"):
        assert manifest["files"][name]["sha256"] == v13.sha256_file(out_dir / name)
    assert manifest["integrity"]["non_finite_values"] == 0
    assert manifest["integrity"]["nonzero_values_in_masked_cells"] == 0
    assert manifest["integrity"]["observed_slices_match_progress"] is True
    assert manifest["verification"]["passed"] and manifest["verification"]["max_abs_err"] == 0.0
    assert manifest["max_session_epoch_day"] < manifest["pre2024_epoch_day_limit"] == 19723
    block = v13.open_block(out_dir)
    np.testing.assert_array_equal(np.array(block.features), info["traj"])  # chunks, 2 workers
    np.testing.assert_array_equal(np.array(block.mask), info["traj_mask"])


# ---------------------------------------------------------------------------
# 4. Real materialized block (skipped until the block exists on this machine)
# ---------------------------------------------------------------------------


def _real_cfg(market: str) -> v13.MaterializeConfig:
    out_dir = REAL_V13 / market / "intraday_10tf"
    if not (out_dir / "features.npy").exists() or not (out_dir / "progress.json").exists():
        pytest.skip(f"real block not materialized: {out_dir}")
    return v13.MaterializeConfig(
        market=market,
        lake_root=REAL_LAKE,
        weekly_path=REAL_WEEKLY / market / "precios_multiresolucion" / "1w" / "all_weeks.parquet",
        index_path=REAL_INDEX / market / f"universe_index_{market}.npz",
        out_dir=out_dir,
        threads=4,
        workers=1,
        memory_limit_gb=6.0,
    )


@pytest.mark.parametrize(("market", "n_pairs"), [("US", 144), ("CN", 72)])
def test_real_block_matches_reference_on_random_pairs(market: str, n_pairs: int) -> None:
    """>= 200 random (ticker, session) pairs over both markets, stratified by year."""
    cfg = _real_cfg(market)
    rep = v13.verify_block_against_reference(cfg, n_pairs=n_pairs, seed=20261129)
    assert rep["n_pairs"] >= n_pairs
    assert len(rep["years"]) >= (24 if market == "US" else 18)
    assert rep["mask_mismatches"] == 0, rep["worst"]
    assert rep["max_rel_err"] <= 1e-5 and rep["max_abs_err"] <= 1e-6, rep["worst"]


@pytest.mark.parametrize("market", ["US", "CN"])
def test_real_block_seal_layout_and_session_clock(market: str) -> None:
    cfg = _real_cfg(market)
    block = v13.open_block(cfg.out_dir)
    index = v13.load_master_index(cfg.index_path)
    assert int(block.session_epochs.max()) < v13.SEAL_EPOCH_DAY
    assert block.features.shape == (len(index.session_epochs), len(index.tickers), 10, 16)
    assert block.features.dtype == np.float32 and block.mask.dtype == np.uint8
    assert block.tickers.tolist() == index.tickers.tolist()
    stats = [u["stats"] for u in block.progress["units"].values() if u["status"] == "done"]
    assert stats
    if market == "CN":  # every lake-RTH bar maps to its session date on the Shanghai clock
        assert sum(s.get("bars_dropped_session_mismatch", 0) for s in stats) == 0
        assert sum(s.get("bars_dropped_outside_regular_hours", 0) for s in stats) == 0


@pytest.mark.parametrize(("market", "n_pairs"), [("US", 144), ("CN", 72)])
def test_real_trajectory_block_matches_reference_on_random_pairs(market: str, n_pairs: int) -> None:
    cfg = _traj_cfg(_real_cfg(market))
    if not (cfg.out_dir / "features.npy").exists() or not (cfg.out_dir / "progress.json").exists():
        pytest.skip(f"real trajectory block not materialized: {cfg.out_dir}")
    block = v13.open_block(cfg.out_dir)
    index = v13.load_master_index(cfg.index_path)
    n_s = v13.TRAJ_SLICES[market]
    assert block.features.shape == (len(index.session_epochs), len(index.tickers), n_s, 6)
    assert block.mask.shape == block.features.shape[:3]
    assert block.features.dtype == np.float32 and block.mask.dtype == np.uint8
    assert int(block.session_epochs.max()) < v13.SEAL_EPOCH_DAY
    rep = v13.verify_trajectory_against_reference(cfg, n_pairs=n_pairs, seed=20261129)
    assert rep["n_pairs"] >= n_pairs and len(rep["years"]) >= (24 if market == "US" else 18)
    assert rep["passed"] and rep["slot_mismatches"] == 0 and rep["max_abs_err"] <= 1e-6, rep[
        "worst"
    ]
    if market == "US":  # early closes: nothing from 13:00 ET on
        for iso in ("2010-11-26", "2019-07-03", "2023-11-24"):
            t = index.session_dates.index(iso)
            assert block.mask[t, :, :7].sum() > 0 and block.mask[t, :, 7:].sum() == 0, iso

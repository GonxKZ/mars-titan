"""Targeted zero-mock CPU-only coverage lift for the 6 lowest-ratio canonical V15 modules.

Targets (W2 `#2717`):
  1. ``scripts/v15_complete_2datasets_encyclopedia.py``
  2. ``src/mars_titan/ops/blackwell_fp32_profile.py``
  3. ``src/mars_titan/v15/tier_b/high_density_public_sources.py``
  4. ``src/mars_titan/v15/tier_b/v15_observability_traces.py``
  5. ``src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py``
  6. ``src/mars_titan/v15/tier_b/candle_image_denoised_signals.py``

Strict discipline:
  - ZERO mocks (no ``unittest.mock``, no ``monkeypatch``).
  - ZERO network calls (all I/O uses real local files in ``tmp_path``).
  - Every ``pytest.raises`` uses a tight ``match=``.
  - Every Hypothesis ``@given`` carries inline ``@settings(derandomize=True, database=None)``.
  - Strict ``#1934`` pure IEEE ``FP32`` / ``FP64`` restored unconditionally on exit.
"""

from __future__ import annotations

import csv
import datetime as dt
import enum
import gzip
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import v15_complete_2datasets_encyclopedia as enc  # noqa: E402

from mars_titan.ops import blackwell_async_concurrency as bac  # noqa: E402
from mars_titan.ops import blackwell_fp32_profile as bfp  # noqa: E402
from mars_titan.v15.contracts import DataMode, InstrumentType, MarketId  # noqa: E402
from mars_titan.v15.tier_b import candle_image_denoised_signals as cid  # noqa: E402
from mars_titan.v15.tier_b import frontier_rl_selfplay_prm as prm  # noqa: E402
from mars_titan.v15.tier_b import high_density_public_sources as hdps  # noqa: E402
from mars_titan.v15.tier_b import v15_observability_traces as vot  # noqa: E402

_DAY_NS = 86_400_000_000_000


def _restore_ieee_fp32() -> None:
    torch.set_default_dtype(torch.float32)
    bac.enforce_strict_ieee_fp32_knobs()


def _restore_exact_env(saved_env: dict[str, str]) -> None:
    for key in list(os.environ):
        if key not in saved_env:
            os.environ.pop(key, None)
    for key, val in saved_env.items():
        if os.environ.get(key) != val:
            os.environ[key] = val


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# 1. scripts/v15_complete_2datasets_encyclopedia.py
# ===========================================================================


def test_enc_stream_audit_large_ohlcv_parquet_defects_and_clean(tmp_path: Path) -> None:
    """Exercise every defect counter and bar_start_utc branch in streamed OHLCV audit."""
    bad_pq = tmp_path / "bad_ohlcv.parquet"
    t_bad = pa.table(
        {
            "ticker": pa.array(
                ["AAA", "AAA", "AAA", "BBB", "AAA", "", None, "CCC"],
                type=pa.string(),
            ),
            "session_date": pa.array(
                [
                    "2023-12-29",
                    "2024-01-02",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                    "2024-01-06",
                    "2024-01-07",
                ],
                type=pa.string(),
            ),
            "timestamp_utc": pa.array(
                [100, 100, 90, 200, 300, 400, 500, 600],
                type=pa.int64(),
            ),
            "open": pa.array(
                [10.0, -1.0, 10.0, 10.0, math.nan, math.inf, 10.0, 10.0],
                type=pa.float64(),
            ),
            "high": pa.array(
                [11.0, 11.0, 8.0, 9.5, 11.0, 11.0, 12.0, 12.0],
                type=pa.float64(),
            ),
            "low": pa.array(
                [9.0, 9.0, 12.0, 10.5, 9.0, 9.0, 9.0, 9.0],
                type=pa.float64(),
            ),
            "close": pa.array(
                [10.5, 10.0, 10.0, 10.0, 10.0, 10.0, 11.0, 11.0],
                type=pa.float64(),
            ),
            "volume": pa.array(
                [100.0, -5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0],
                type=pa.float64(),
            ),
        }
    )
    pq.write_table(t_bad, bad_pq)
    rep = enc._stream_audit_large_ohlcv_parquet(bad_pq)
    assert rep["nan_float_cells"] >= 1
    assert rep["inf_float_cells"] >= 1
    assert rep["partial_nan_ohlc"] >= 1
    assert rep["nonpos_price"] >= 1
    assert rep["h_lt_l"] >= 1
    assert rep["l_gt_min_oc"] >= 1
    assert rep["h_lt_max_oc"] >= 1
    assert rep["neg_vol"] == 1
    assert rep["null_sym"] == 1
    assert rep["empty_sym"] == 1
    assert rep["dup_sym_ts"] >= 1
    assert rep["non_mono_sym_ts"] >= 1
    assert rep["pre_2024_effective_rows"] == 1
    assert rep["ticker_revisits"] >= 1
    assert rep["min_date"] == "2023-12-29"
    assert rep["max_date"] == "2024-01-07"

    clean_pq = tmp_path / "clean_bar_start.parquet"
    t_clean = pa.table(
        {
            "ticker": ["X", "X", "Y"],
            "session_date": ["2024-01-02", "2024-01-03", "2024-01-02"],
            "bar_start_utc": [10, 20, 10],
            "open": [10.0, 11.0, 20.0],
            "high": [12.0, 13.0, 22.0],
            "low": [9.5, 10.5, 19.5],
            "close": [11.0, 12.5, 21.0],
            "volume": [100.0, 200.0, 50.0],
        }
    )
    pq.write_table(t_clean, clean_pq)
    rep_c = enc._stream_audit_large_ohlcv_parquet(clean_pq)
    assert rep_c["h_lt_l"] == 0
    assert rep_c["dup_sym_ts"] == 0
    assert rep_c["pre_2024_effective_rows"] == 0


def test_enc_load_cn_y2k_warmup_arrays_and_errors(tmp_path: Path) -> None:
    """Exercise pre-2000 Baostock CN gzip warmup loader including split factor and date guard."""
    empty_dir = tmp_path / "empty_bs"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=r"Missing read-only CN Baostock warmup dir"):
        enc._load_cn_y2k_warmup_arrays(empty_dir, {"600000.SS": 0}, 1)

    leak_dir = tmp_path / "leak_bs"
    (leak_dir / "1999").mkdir(parents=True)
    with gzip.open(leak_dir / "1999/2000-01-04.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "open", "high", "low", "close", "preclose", "volume", "amount"])
        w.writerow(["sh.600000", "10", "11", "9", "10.5", "10", "1000", "10000"])
    with pytest.raises(RuntimeError, match=r"violates < 2000-01-01"):
        enc._load_cn_y2k_warmup_arrays(leak_dir, {"600000.SS": 0}, 1)

    ok_dir = tmp_path / "ok_bs"
    (ok_dir / "1999").mkdir(parents=True)
    days = [
        ("1999-12-27", "20.0", "21.0", "19.5", "20.0", "19.8", "5000", "100000", "1"),
        ("1999-12-28", "10.0", "10.6", "9.8", "10.4", "10.0", "8000", "", "1"),
        ("1999-12-29", "10.4", "11.0", "10.2", "10.8", "10.4", "9000", "95000", "1"),
    ]
    for d_iso, o, h, lo, c, pc, v, am, ts in days:
        with gzip.open(ok_dir / f"1999/{d_iso}.csv.gz", "wt", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "code",
                    "open",
                    "high",
                    "low",
                    "close",
                    "preclose",
                    "volume",
                    "amount",
                    "tradestatus",
                ]
            )
            w.writerow(["badcode", o, h, lo, c, pc, v, am, ts])
            w.writerow(["sh.999999", o, h, lo, c, pc, v, am, ts])
            w.writerow(["sh.600000", o, h, lo, "", pc, v, am, ts])
            w.writerow(["sz.000001", "10", "5", "12", "8", "9", "100", "800", "1"])
            w.writerow(["sh.600000", o, h, lo, c, pc, v, am, ts])
            w.writerow(["sz.000001", "5.0", "5.2", "4.9", "5.1", "5.0", "2000", "10200", "1"])

    tk_map = {"600000.SS": 0, "000001.SZ": 1, "600001.SS": 2}
    dates_w, ep_w, ow, hw, lw, cw, vw, dvw, trw, meta = enc._load_cn_y2k_warmup_arrays(
        ok_dir, tk_map, 3, max_sessions=10
    )
    assert dates_w == ["1999-12-27", "1999-12-28", "1999-12-29"]
    assert ep_w.shape == (3,) and cw.shape == (3, 3)
    assert np.isfinite(cw[0, 0]) and math.isclose(float(cw[0, 0]), 10.0, rel_tol=1e-6)
    assert np.isfinite(dvw[1, 0]) and dvw[1, 0] > 0.0
    assert bool(trw[0, 0]) is True and bool(trw[0, 2]) is False
    assert ow.shape == hw.shape == lw.shape == vw.shape == (3, 3)
    assert meta["matched_rows"] == 6
    assert meta["pre_2000_split_dividend_adjustments"] >= 1


def test_enc_build_chained_equity_arrays(tmp_path: Path) -> None:
    """Exercise Mode A panel + Mode B holdout forward chaining with & without quality flags."""
    panel = tmp_path / "panel_us"
    panel.mkdir()
    tickers = ["AAPL", "MSFT", "DEAD"]
    _write_json(panel / "tickers.json", tickers)
    ep_a = np.asarray(
        [enc.iso_date_to_epoch_day(f"2023-12-{d:02d}") for d in (26, 27, 28, 29)],
        dtype=np.int32,
    )
    np.save(panel / "session_epochs.npy", ep_a)
    base = np.array(
        [
            [100.0, 200.0, np.nan],
            [101.0, 201.0, np.nan],
            [102.0, 202.0, np.nan],
            [104.0, 204.0, np.nan],
        ],
        dtype=np.float32,
    )
    np.save(panel / "open_adj.npy", base - 0.5)
    np.save(panel / "high_adj.npy", base + 1.0)
    np.save(panel / "low_adj.npy", base - 1.0)
    np.save(panel / "close_adj.npy", base)
    np.save(panel / "price_raw.npy", base * 2.0)
    np.save(panel / "vol_raw.npy", np.full_like(base, 1000.0))
    np.save(panel / "dollar_vol_raw.npy", base * 2000.0)
    np.save(panel / "traded_mask.npy", np.isfinite(base))
    qf = np.zeros_like(base, dtype=np.uint16)
    unphys = np.uint16(int(enc.OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED))
    bad_tick = np.uint16(int(enc.OHLCVRepairFlag.FLAG_BAD_TICK_LOW_VOL))
    open_cl = np.uint16(int(enc.OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP))
    qf[1, 0] = unphys | bad_tick
    qf[2, 0] = unphys | bad_tick | open_cl
    np.save(panel / "quality_flags_u16.npy", qf)

    hold_pq = tmp_path / "holdout_us_1d.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": ["AAPL", "AAPL", "DEAD", "UNLISTED"],
                "session_date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-02"],
                "raw_rth_open": [208.0, 210.0, 5.0, 50.0],
                "raw_rth_high": [212.0, 214.0, 6.0, 52.0],
                "raw_rth_low": [206.0, 209.0, 4.5, 49.0],
                "raw_rth_close": [210.0, 213.0, 5.5, 51.0],
                "raw_rth_volume": [1500.0, 1600.0, 300.0, 100.0],
                "adj_factor": [1.0, 1.0, 1.0, 1.0],
            }
        ),
        hold_pq,
    )
    out_q = enc._build_chained_equity_arrays(panel, hold_pq, use_quality_quarantine=True)
    dates, se_all, o_w, h_w, l_w, c_w, v_w, dv_w, tr_w, q_wrap, meta = out_q
    assert len(dates) == 6 and se_all.shape == (6,)
    assert o_w.shape == h_w.shape == l_w.shape == c_w.shape == (6, 3)
    assert math.isclose(float(c_w[4][0]), 105.0, rel_tol=1e-5)
    assert math.isclose(float(c_w[4][2]), 5.5, rel_tol=1e-5)
    assert float(v_w[0][0]) == 1000.0 and float(dv_w[4][0]) > 0.0
    assert bool(tr_w[4][0]) is True
    assert q_wrap is not None
    assert bool(q_wrap[1][0]) is True
    assert bool(q_wrap[2][0]) is False
    assert bool(q_wrap[4][0]) is False
    assert meta["mode_b_matched_tickers"] == 2

    out_nq = enc._build_chained_equity_arrays(panel, hold_pq, use_quality_quarantine=False)
    assert out_nq[9] is None


def test_enc_build_cn_and_us_century_rows(tmp_path: Path) -> None:
    """Exercise CN & US pre-2000 century feature builders over 80 synthetic daily sessions."""
    rng = np.random.default_rng(17)
    n_days, n_assets = 80, 12
    start = dt.date(1999, 6, 1)
    bdays = [start + dt.timedelta(days=i) for i in range(130)]
    bdays = [d for d in bdays if d.weekday() < 5][:n_days]
    date_strs = [d.isoformat() for d in bdays]

    cn_pq = tmp_path / "dataset_v14_complete/century/v13/century_pre2000_panel_CN.parquet"
    cn_pq.parent.mkdir(parents=True, exist_ok=True)
    rows_date: list[str] = []
    rows_asset: list[str] = []
    for ds in date_strs:
        for ai in range(n_assets):
            rows_date.append(ds)
            rows_asset.append(f"6000{ai:02d}.SS")
    m = n_days * n_assets
    r1 = rng.normal(0.0005, 0.03, size=m)
    r1[0::37] = -0.07
    r1[3::41] = 0.08
    pq.write_table(
        pa.table(
            {
                "date": rows_date,
                "asset": rows_asset,
                "ret_1d": r1,
                "mom_5d": rng.normal(0.0, 0.06, size=m),
                "mom_21d": rng.normal(0.0, 0.12, size=m),
                "mom_252d": rng.normal(0.0, 0.25, size=m),
                "vol_21d": np.abs(rng.normal(0.02, 0.005, size=m)) + 0.005,
                "vol_63d": np.abs(rng.normal(0.02, 0.005, size=m)) + 0.005,
            }
        ),
        cn_pq,
    )
    template_cols = [
        "ad_diff",
        "ad_ratio",
        "ad_line",
        "cs_ret_mean",
        "cs_ret_std",
        "cs_ret_kurt_excess",
        "absorption_ratio_k1_63d",
        "absorption_ratio_delta_21_63",
        "bv_jump_share_21d",
        "unmapped_modern_only_col",
    ]
    cn_out = enc._build_cn_century_rows(tmp_path, template_cols)
    assert len(cn_out["session_date"]) == n_days
    assert np.all(np.isfinite(cn_out["ad_diff"]))
    assert np.isfinite(cn_out["absorption_ratio_k1_63d"][-1])
    assert np.all(np.isnan(cn_out["unmapped_modern_only_col"]))

    us_pq = (
        tmp_path
        / "v15_clean_data_layer/modeA_pre2024/derived_indices"
        / "us_century_1926_1999_derived_indices.parquet"
    )
    us_pq.parent.mkdir(parents=True, exist_ok=True)
    ep_u = np.asarray([enc.iso_date_to_epoch_day(ds) for ds in date_strs], dtype=np.int32)
    pq.write_table(
        pa.table(
            {
                "date": date_strs,
                "session_epoch": ep_u,
                "n_active": np.full(n_days, n_assets, dtype=np.int32),
                "n_adv": np.full(n_days, 7, dtype=np.int32),
                "n_dec": np.full(n_days, 5, dtype=np.int32),
                "mkt_ret_ew": rng.normal(0.0004, 0.015, size=n_days),
                "cs_dispersion": np.abs(rng.normal(0.02, 0.005, size=n_days)) + 0.002,
                "cs_iqr": np.abs(rng.normal(0.015, 0.003, size=n_days)) + 0.002,
                "cs_skew": rng.normal(0.0, 0.3, size=n_days),
                "rho_bar_21d": np.clip(rng.normal(0.25, 0.05, size=n_days), 0.01, 0.9),
                "rho_bar_63d": np.clip(rng.normal(0.22, 0.04, size=n_days), 0.01, 0.9),
            }
        ),
        us_pq,
    )
    c_us = tmp_path / "century_us_store"
    ch0 = c_us / "chunk_000"
    ch0.mkdir(parents=True, exist_ok=True)
    prices = rng.normal(0.0, 1.0, size=(n_days * n_assets, 2)).astype(np.float32)
    np.save(ch0 / "prices.npy", prices)
    sessions = [[0, i * n_assets, (i + 1) * n_assets, int(ep_u[i])] for i in range(n_days)]
    _write_json(
        c_us / "manifest.json",
        {"chunks": [{"dir": "chunk_000"}], "sessions": sessions},
    )
    us_out = enc._build_us_century_rows(tmp_path, c_us, template_cols)
    assert len(us_out["session_date"]) == n_days
    assert np.isfinite(us_out["cs_ret_kurt_excess"][-1])
    assert np.all(np.isnan(us_out["unmapped_modern_only_col"]))


def test_enc_build_fm8_breadth_physics_crypto_and_finra(tmp_path: Path) -> None:
    """Exercise crypto breadth/physics encyclopedia and FINRA shortflow builder + PIT guards."""
    rng = np.random.default_rng(29)
    sc_dir = tmp_path / "dataset_v14_complete/store/CRYPTO/modern"
    ch_dir = sc_dir / "chunk_000"
    ch_dir.mkdir(parents=True, exist_ok=True)
    syms_a = [f"COIN{i}USDT" for i in range(8)]
    t_a, t_b = 80, 15
    d_a = [dt.date(2023, 10, 13) + dt.timedelta(days=i) for i in range(t_a)]
    d_b = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(t_b)]
    n_s = len(syms_a)
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, size=(t_a, n_s)), axis=0))
    vol = np.abs(rng.normal(1e4, 2e3, size=(t_a, n_s))) + 100.0
    np.save(ch_dir / "asset_ids.npy", np.tile(np.arange(n_s, dtype=np.int32), t_a))
    np.save(ch_dir / "price_raw.npy", px.ravel().astype(np.float32))
    np.save(ch_dir / "vol_raw.npy", vol.ravel().astype(np.float32))
    np.save(ch_dir / "dollar_vol_raw.npy", (px * vol).ravel().astype(np.float32))
    sess = [
        [0, i * n_s, (i + 1) * n_s, enc.iso_date_to_epoch_day(d.isoformat())]
        for i, d in enumerate(d_a)
    ]
    _write_json(
        sc_dir / "manifest.json",
        {
            "meta": {"splits_meta": {"tickers": syms_a}},
            "chunks": [{"dir": "chunk_000"}],
            "sessions": sess,
        },
    )
    h_rows: dict[str, list[object]] = {
        k: []
        for k in (
            "symbol",
            "session_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
        )
    }
    for j, d in enumerate(d_b):
        for si, sym in enumerate([*syms_a, "NEWUSDT"]):
            base_p = float(px[-1, si]) if si < n_s else 10.0
            c_v = base_p * math.exp(0.01 * math.sin(j + si))
            h_rows["symbol"].append(sym)
            h_rows["session_date"].append(d.isoformat())
            h_rows["open"].append(c_v * 0.99)
            h_rows["high"].append(c_v * 1.02)
            h_rows["low"].append(c_v * 0.98)
            h_rows["close"].append(c_v)
            h_rows["volume"].append(1200.0)
            h_rows["quote_volume"].append(1200.0 * c_v)
    hold_cr = tmp_path / "holdout_crypto_1d.parquet"
    pq.write_table(pa.table(h_rows), hold_cr)
    ta_c, tb_c, rep_c = enc.build_fm8_breadth_physics_crypto(tmp_path, hold_cr)
    assert ta_c.num_rows == t_a and tb_c.num_rows == t_b
    assert rep_c["kept_features"] >= 1

    us_panel = tmp_path / "dataset_v14_complete/panels/US"
    us_panel.mkdir(parents=True, exist_ok=True)
    _write_json(us_panel / "tickers.json", ["AAPL", "MSFT", "GOOG"])
    fin_a_dates = [dt.date(2023, 11, 1) + dt.timedelta(days=i) for i in range(60)]
    fin_a_dates = [d for d in fin_a_dates if d.weekday() < 5][:35]
    fin_b_dates = [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(30)]
    fin_b_dates = [d for d in fin_b_dates if d.weekday() < 5][:15]
    np.save(
        us_panel / "session_epochs.npy",
        np.asarray([enc.iso_date_to_epoch_day(d.isoformat()) for d in fin_a_dates], dtype=np.int32),
    )
    np.save(
        us_panel / "price_raw.npy",
        np.full((len(fin_a_dates), 3), 150.0, dtype=np.float32),
    )

    def _mk_finra_tbl(dates: list[dt.date], *, force_av_ns: int | None = None) -> pa.Table:
        syms, od, avd, ots, ats, sv, sev, tv = [], [], [], [], [], [], [], []
        for i, d in enumerate(dates):
            nx = hdps.next_us_trading_session(d)
            o_ns = hdps.et_clock_to_utc_ns(d, 16, 0, 0)
            a_ns = hdps.us_session_open_ns(nx) if force_av_ns is None else force_av_ns
            for k, sym in enumerate(("AAPL", "MSFT", "GOOG", "OTHR")):
                tot = 10_000 + 500 * i + 250 * k
                sh = int(tot * (0.42 + 0.03 * math.sin(i + k)))
                syms.append(sym)
                od.append(d.isoformat())
                avd.append(nx.isoformat())
                ots.append(o_ns)
                ats.append(a_ns)
                sv.append(sh)
                sev.append(50 + k)
                tv.append(tot)
        return pa.table(
            {
                "symbol": pa.array(syms, type=pa.string()),
                "obs_date": od,
                "avail_date": avd,
                "obs_ts_ns": pa.array(ots, type=pa.int64()),
                "avail_ts_ns": pa.array(ats, type=pa.int64()),
                "short_vol": pa.array(sv, type=pa.int64()),
                "short_exempt_vol": pa.array(sev, type=pa.int64()),
                "total_vol": pa.array(tv, type=pa.int64()),
            }
        )

    p_a = (
        tmp_path
        / "v15_high_density_sources/modeA_pre2024"
        / "pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
    )
    p_b = (
        tmp_path
        / "v15_high_density_sources/modeB_2024plus"
        / "pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
    )
    p_a.parent.mkdir(parents=True, exist_ok=True)
    p_b.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_mk_finra_tbl(fin_a_dates), p_a)
    pq.write_table(_mk_finra_tbl(fin_b_dates), p_b)

    ta_f, tb_f, rep_f = enc.build_finra_shortflow_market_encyclopedia(tmp_path)
    assert ta_f.num_rows == len(fin_a_dates) and tb_f.num_rows == len(fin_b_dates)
    assert rep_f["kept_features"] >= 1

    pq.write_table(_mk_finra_tbl(fin_a_dates[:2], force_av_ns=enc.SEAL_CUTOFF_TS_NS), p_a)
    with pytest.raises(RuntimeError, match=r"FINRA Mode A leak"):
        enc.build_finra_shortflow_market_encyclopedia(tmp_path)

    pq.write_table(_mk_finra_tbl(fin_a_dates[:2]), p_a)
    pq.write_table(_mk_finra_tbl(fin_b_dates[:2], force_av_ns=enc.SEAL_CUTOFF_TS_NS - 1), p_b)
    with pytest.raises(RuntimeError, match=r"FINRA Mode B leak"):
        enc.build_finra_shortflow_market_encyclopedia(tmp_path)


def test_enc_build_and_seal_unified_manifests_and_tamper_guard(tmp_path: Path) -> None:
    """Exercise full DS1 & DS2 manifest creation, SHA verification, and tamper rejection."""
    root = tmp_path / "sealed"
    forb = [tmp_path / "forbidden_raw"]
    forb[0].mkdir(parents=True)

    def _put(rel: str, payload: bytes) -> dict[str, object]:
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(payload)
        return {
            "rel_path": rel,
            "sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
            "kind": "verified",
            "tags": ["BASE"],
        }

    e_a1 = _put("dataset_v14_complete/panels/US/tickers.json", b'["AAPL"]')
    e_a2 = _put("dataset_v14_complete/century/v13/cn_dummy.bin", b"century-only")
    e_b1 = _put("v15_high_density_sources/modeB_2024plus/dummy.bin", b"mode-b")
    _write_json(root / "manifests/manifest_modeA_pre2024_sha256.json", {"entries": [e_a1, e_a2]})
    _write_json(root / "manifests/manifest_modeB_2024plus_sha256.json", {"entries": [e_b1]})

    _put("century_purified/US/us_cent.bin", b"u")
    _put("century_purified/CN/cn_cent.bin", b"c")
    _put("century_purified/century_forensic_audit.json", b"{}")
    _put("holdout_2024_purified/continuo/h1.bin", b"h1")
    _put("holdout_2024_purified/moderno/h2.bin", b"h2")
    _put("holdout_2024_purified/crypto/h3.bin", b"h3")
    _put("holdout_2024_purified/holdout_2024_forensic_audit.json", b"{}")
    for rel, _dm in enc.EXTRA_1M_REL_PATHS:
        _put_pq = root / f"intraday_1m_extra/{rel}"
        _put_pq.parent.mkdir(parents=True, exist_ok=True)
        ts_val = 1_703_800_000_000_000_000 if _dm == "MODE_A_PRE2024" else 1_704_200_000_000_000_000
        pq.write_table(
            pa.table(
                {
                    "session_date": ["2023-12-28" if _dm == "MODE_A_PRE2024" else "2024-01-02"],
                    "avail_ts_ns": pa.array([ts_val], type=pa.int64()),
                    "v": [1.0],
                }
            ),
            _put_pq,
        )
    for rel, sdate, ts_val in (
        (
            "encyclopedia_overlays/modeA_pre2024/ov_a.parquet",
            "2023-12-28",
            1_703_800_000_000_000_000,
        ),
        (
            "encyclopedia_overlays/modeB_2024plus/ov_b.parquet",
            "2024-01-02",
            1_704_200_000_000_000_000,
        ),
        ("ledger/encyclopedia_repair_ledger.parquet", "2023-12-28", 1_703_800_000_000_000_000),
    ):
        fp_pq = root / rel
        fp_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "session_date": [sdate],
                    "avail_ts_ns": pa.array([ts_val], type=pa.int64()),
                    "val": [1.0],
                }
            ),
            fp_pq,
        )
    _put("encyclopedia_overlays/encyclopedia_audit.json", b"{}")

    man_kw = dict(
        century_audit={
            "US": {"min_date": "1926-07-01", "max_date": "1999-12-31"},
            "CN": {"min_date": "1992-01-02", "max_date": "1999-12-29"},
        },
        holdout_audit={
            "per_directory": {
                "continuo": {"min_date": "2024-01-02", "max_date": "2024-12-31"},
                "moderno": {"min_date": "2024-01-02", "max_date": "2024-12-31"},
                "crypto": {"min_date": "2024-01-01", "max_date": "2024-12-31"},
            }
        },
        extra_1m_audit={"total_rows": 100},
        fred_audit={"series_harvested_ok": 2, "moodys_baa_aaa_modeB": {"rows": 10}},
        gate_summary={
            "date_spans": {
                "macro_modeA": ["1871-01-01", "2023-12-29"],
                "macro_modeB": ["2024-01-02", "2024-12-31"],
                "breadth_US": ["1926-07-01", "2024-12-31"],
                "breadth_CN": ["1990-12-19", "2024-12-31"],
                "breadth_CRYPTO": ["2014-09-17", "2024-12-31"],
                "finra_shortflow": ["2018-08-01", "2024-12-31"],
            },
            "kept_counts": {"macro": 10, "breadth_US": 12},
            "modern_2000plus_rows": {"macro": 10, "breadth_US": 12},
        },
        disk_stats={"total_bytes": 1024},
    )
    p1, p2, v1, v2 = enc.build_and_seal_unified_manifests(root, forb, **man_kw)
    assert p1.is_file() and p2.is_file()
    assert v1["ok"] is True and v2["ok"] is True
    m1 = json.loads(p1.read_text(encoding="utf-8"))
    m2 = json.loads(p2.read_text(encoding="utf-8"))
    assert len(m1["entries"]) > len(m2["entries"])

    (root / "dataset_v14_complete/panels/US/tickers.json").write_bytes(b'["TAMPERED"]')
    with pytest.raises(RuntimeError, match=r"Pre-existing Mode A file changed unexpectedly"):
        enc.build_and_seal_unified_manifests(root, forb, **man_kw)


def test_enc_anti_noise_gate_and_vr_edge_branches() -> None:
    """Cover anti-noise gate strict nonfinite, preserve_mode_b_only, constant cols, and VR edges."""
    rng = np.random.default_rng(5)
    n = 60
    sig = rng.standard_normal(n)
    ta = pa.table(
        {
            "const_col": np.ones(n),
            "all_nan": np.full(n, np.nan),
            "sig": sig,
            "sig_pres": np.ones(n, dtype=np.int8),
            "bad_active": np.concatenate([[np.nan], sig[1:]]),
            "bad_pres": np.ones(n, dtype=np.int8),
        }
    )
    tb = pa.table(
        {
            "const_col": np.ones(5),
            "all_nan": np.arange(5, dtype=np.float64),
            "sig": np.arange(5, dtype=np.float64),
            "sig_pres": np.ones(5, dtype=np.int8),
            "bad_active": np.arange(5, dtype=np.float64),
            "bad_pres": np.ones(5, dtype=np.int8),
        }
    )
    with pytest.raises(RuntimeError, match=r"ACTIVE_NONFINITE|non-finite"):
        enc.run_mode_a_anti_noise_gate(
            ta,
            tb,
            feature_cols=["bad_active"],
            presence_map={"bad_active": "bad_pres"},
            table_name="strict_nf",
            require_zero_active_nonfinite=True,
        )

    kept_a, kept_b, rep = enc.run_mode_a_anti_noise_gate(
        ta,
        tb,
        feature_cols=["const_col", "all_nan", "sig"],
        presence_map={"sig": "sig_pres"},
        table_name="edge_gate",
        preserve_mode_b_only=frozenset({"all_nan"}),
    )
    assert "sig" in kept_a.column_names and "all_nan" in kept_b.column_names
    assert "const_col" not in kept_a.column_names
    assert rep["kept_features"] >= 1

    assert math.isnan(enc.compute_variance_ratio(np.ones(20), k=5))
    assert math.isnan(enc.compute_variance_ratio(np.array([1.0, 2.0, 3.0]), k=5))
    assert math.isclose(enc.compute_variance_ratio(sig, k=1), 1.0, rel_tol=1e-12)


@given(
    shift_exp=st.integers(min_value=-40, max_value=40),
    offset=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_enc_vr_scale_invariance_property(shift_exp: int, offset: float) -> None:
    """Property: compute_variance_ratio is invariant to exact dyadic scaling and constant shifts."""
    rng = np.random.default_rng(101)
    x = np.cumsum(rng.standard_normal(120))
    scale = math.ldexp(1.0, shift_exp)
    vr0 = enc.compute_variance_ratio(x, k=4)
    vr_s = enc.compute_variance_ratio(x * scale, k=4)
    assert math.isfinite(vr0) and math.isclose(vr0, vr_s, rel_tol=1e-12, abs_tol=1e-12)
    vr_o = enc.compute_variance_ratio(x + offset, k=4)
    assert math.isfinite(vr_o) and math.isclose(vr0, vr_o, rel_tol=1e-6, abs_tol=1e-6)


# ===========================================================================
# 2. src/mars_titan/ops/blackwell_fp32_profile.py
# ===========================================================================


def test_bfp_allocator_conf_and_vram_fraction_branches() -> None:
    """Cover every target branch and validation error in allocator conf & VRAM fraction helpers."""
    assert bfp.resolve_allocator_conf("cpu") == ""
    assert bfp.resolve_allocator_conf("sm_120", use_sm120_split_cap=True) == (
        bfp.SM120_CUDA_ALLOCATOR_CONF
    )
    assert bfp.resolve_allocator_conf("sm_120", use_sm120_split_cap=False) == (
        bfp.DEFAULT_CUDA_ALLOCATOR_CONF
    )
    assert bfp.resolve_allocator_conf("sm_121") == bfp.DEFAULT_CUDA_ALLOCATOR_CONF
    with pytest.raises(TypeError, match=r"target must be str"):
        bfp.resolve_allocator_conf(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"use_sm120_split_cap must be bool"):
        bfp.resolve_allocator_conf("sm_120", use_sm120_split_cap=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"Invalid hardware target"):
        bfp.resolve_allocator_conf("sm_999_unknown")

    assert bfp.resolve_sm120_safe_vram_fraction(max_parallel=1, env={}) == (
        bfp.SM120_SAFE_VRAM_FRACTION_SINGLE
    )
    assert bfp.resolve_sm120_safe_vram_fraction(
        max_parallel=1, env={"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"}
    ) == (bfp.SM120_SAFE_VRAM_FRACTION_MPS2)
    assert bfp.resolve_sm120_safe_vram_fraction(max_parallel=1, mps_enabled=True, env={}) == (
        bfp.SM120_SAFE_VRAM_FRACTION_MPS2
    )
    assert bfp.resolve_sm120_safe_vram_fraction(max_parallel=2, mps_enabled=False, env={}) == (
        bfp.SM120_SAFE_VRAM_FRACTION_MPS2
    )
    with pytest.raises(TypeError, match=r"max_parallel must be exact int"):
        bfp.resolve_sm120_safe_vram_fraction(max_parallel=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"1 <= max_parallel <="):
        bfp.resolve_sm120_safe_vram_fraction(max_parallel=0)
    with pytest.raises(ValueError, match=r"1 <= max_parallel <="):
        bfp.resolve_sm120_safe_vram_fraction(max_parallel=3)
    with pytest.raises(TypeError, match=r"mps_enabled must be bool or None"):
        bfp.resolve_sm120_safe_vram_fraction(mps_enabled="yes")  # type: ignore[arg-type]


@given(
    mp=st.sampled_from([1, 2]),
    mps_flag=st.sampled_from([None, False, True]),
    mps_env=st.sampled_from(["", "45"]),
)
@settings(derandomize=True, database=None, max_examples=12)
def test_bfp_vram_fraction_property(mp: int, mps_flag: bool | None, mps_env: str) -> None:
    """Property: sm_120 safe fraction always bounds total reservation <= 0.875 of 96 GB."""
    frac = bfp.resolve_sm120_safe_vram_fraction(
        max_parallel=mp,
        mps_enabled=mps_flag,
        env={"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": mps_env} if mps_env else {},
    )
    assert 0.0 < frac * mp <= bfp.SM120_SAFE_VRAM_FRACTION_SINGLE + 1e-12


def test_bfp_resolve_git_sha_fast_real_dirs(tmp_path: Path) -> None:
    """Cover loose ref, packed-refs, detached HEAD, worktree gitdir file, and missing .git."""
    saved_env = dict(os.environ)
    try:
        os.environ.pop("MARS_TITAN_GIT_SHA", None)
        os.environ.pop("GIT_COMMIT_SHA", None)
        os.environ["MARS_TITAN_GIT_SHA"] = "abcdef1234567890"
        assert bfp.resolve_git_sha_fast(tmp_path) == "abcdef123456"
        os.environ.pop("MARS_TITAN_GIT_SHA", None)

        r1 = tmp_path / "repo_loose"
        (r1 / ".git/refs/heads").mkdir(parents=True)
        (r1 / ".git/HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (r1 / ".git/refs/heads/main").write_text(
            "0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8"
        )
        assert bfp.resolve_git_sha_fast(r1) == "0123456789ab"

        r2 = tmp_path / "repo_packed"
        (r2 / ".git").mkdir(parents=True)
        (r2 / ".git/HEAD").write_text("ref: refs/heads/feat\n", encoding="utf-8")
        (r2 / ".git/packed-refs").write_text(
            "# pack-refs\n^deadbeef\nfedcba98765432100000 refs/heads/feat\n",
            encoding="utf-8",
        )
        assert bfp.resolve_git_sha_fast(r2) == "fedcba987654"

        r3 = tmp_path / "repo_detached"
        (r3 / ".git").mkdir(parents=True)
        (r3 / ".git/HEAD").write_text("99887766554433221100\n", encoding="utf-8")
        assert bfp.resolve_git_sha_fast(r3) == "998877665544"

        r4 = tmp_path / "repo_wt"
        gd4 = tmp_path / "real_gitdir"
        r4.mkdir()
        gd4.mkdir()
        (gd4 / "HEAD").write_text("11223344556677889900\n", encoding="utf-8")
        (r4 / ".git").write_text(f"gitdir: {gd4}\n", encoding="utf-8")
        assert bfp.resolve_git_sha_fast(r4) == "112233445566"

        r5 = tmp_path / "repo_empty_head"
        (r5 / ".git").mkdir(parents=True)
        (r5 / ".git/HEAD").write_text("\n", encoding="utf-8")
        assert bfp.resolve_git_sha_fast(r5, fallback="nofound") == "nofound"
        r6 = tmp_path / "no_git_here"
        r6.mkdir()
        assert bfp.resolve_git_sha_fast(r6, fallback="nogitx") == "nogitx"
    finally:
        _restore_exact_env(saved_env)


def test_bfp_profile_validation_guard_and_runtime_plan(tmp_path: Path) -> None:
    """Exercise BlackwellProfile validation, WideModel controller, strict guard, and plan."""
    saved_env = dict(os.environ)
    snap = bfp._snapshot_torch_precision_flags()
    try:
        ctrl_cpu = bfp.WideModelActivationAndVRAMController(
            target="cpu", cache_root=tmp_path / "ind_cpu", git_sha="abc123def456"
        )
        plan_cpu = ctrl_cpu.plan_runtime(hidden_dim=256)
        assert plan_cpu.within_headroom_guard is True and plan_cpu.recommended_mps_workers == 1

        fn = lambda x: x + 1.0  # noqa: E731
        out_fn, meta_cpu = ctrl_cpu.guard_torch_compile(
            fn, hidden_dim=256, cache_root=tmp_path / "ind_cpu", enable_compile=True
        )
        assert out_fn is fn and meta_cpu["compiled"] is False

        ctrl_120 = bfp.WideModelActivationAndVRAMController(
            target="sm_120", cache_root=tmp_path / "ind_120", git_sha="abc123def456"
        )
        out_fn2, meta_120 = ctrl_120.guard_torch_compile(
            fn, hidden_dim=256, cache_root=tmp_path / "ind_120", enable_compile=True
        )
        assert out_fn2 is fn and meta_120["compiled"] is False

        plan_over = ctrl_120.plan_runtime(hidden_dim=8192, n_params=25_000_000_000)
        assert plan_over.within_headroom_guard is False and plan_over.max_safe_mps_workers == 0

        prof_120 = bfp.build_blackwell_profile(target="sm_120")
        base_kw = {k: getattr(prof_120, k) for k in prof_120.__dataclass_fields__}
        with pytest.raises(ValueError, match=r"Invalid hardware target"):
            bfp.BlackwellProfile(**{**base_kw, "target": "sm_000"})
        with pytest.raises(ValueError, match=r"Invalid precision"):
            bfp.BlackwellProfile(**{**base_kw, "precision": "fp8_bad"})
        with pytest.raises(ValueError, match=r"allocator_conf must be a str"):
            bfp.BlackwellProfile(**{**base_kw, "allocator_conf": 42})
        with pytest.raises(ValueError, match=r"allocator_conf must be a non-empty"):
            bfp.BlackwellProfile(**{**base_kw, "allocator_conf": "   "})
        with pytest.raises(ValueError, match=r"Invalid allocator_conf"):
            bfp.BlackwellProfile(**{**base_kw, "allocator_conf": "badtoken"})
        with pytest.raises(TypeError, match=r"must be strict bool"):
            bfp.BlackwellProfile(**{**base_kw, "is_native_blackwell": 0})

        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match=r"CPU autocast is active"):
                ctrl_cpu.assert_strict_fp32_active()
        torch.set_default_dtype(torch.float16)
        with pytest.raises(RuntimeError, match=r"default_dtype="):
            ctrl_cpu.assert_strict_fp32_active()
        torch.set_default_dtype(torch.float32)
        bfp._safe_set_legacy_precision_flags(matmul_precision="highest", allow_tf32=False)
        bfp._restore_torch_precision_flags(snap)
        res = ctrl_cpu.assert_strict_fp32_active()
        assert res["matmul_highest"] is True
    finally:
        bfp._restore_torch_precision_flags(snap)
        _restore_ieee_fp32()
        _restore_exact_env(saved_env)


# ===========================================================================
# 3. src/mars_titan/v15/tier_b/high_density_public_sources.py
# ===========================================================================


def test_hdps_merge_kf_zscore_binance_and_mode_a_seal(tmp_path: Path) -> None:
    """Exercise Ken French outer merge, Binance aggregate, rolling z-score, and Mode A seal."""
    assert hdps.merge_ken_french_daily_tables({}).empty
    ff3 = pd.DataFrame(
        {
            "obs_date": ["2023-12-27", "2023-12-28"],
            "mkt_rf": [0.002, -0.001],
            "smb": [0.001, 0.0],
            "hml": [-0.001, 0.002],
            "rf": [0.0002, 0.0002],
        }
    )
    ff5 = pd.DataFrame(
        {"obs_date": ["2023-12-28", "2023-12-29"], "rmw": [0.003, 0.001], "cma": [-0.002, 0.0]}
    )
    mom = pd.DataFrame({"obs_date": ["2023-12-27"], "mom": [0.005]})
    merged = hdps.merge_ken_french_daily_tables(
        {"ff3_daily": ff3, "ff5_daily": ff5, "mom_daily": mom, "st_rev_daily": pd.DataFrame()}
    )
    assert list(merged["obs_date"]) == ["2023-12-27", "2023-12-28", "2023-12-29"]
    assert (merged["avail_ts_ns"] > merged["obs_ts_ns"]).all()
    assert math.isnan(float(merged.loc[2, "mkt_rf"]))
    assert math.isnan(float(merged.loc[0, "rmw"]))
    assert merged["st_rev"].isna().all()
    assert merged["lt_rev"].isna().all()

    assert hdps.build_binance_funding_market_aggregate(pd.DataFrame()).empty
    ts0 = int(dt.datetime(2023, 12, 20, 0, 0, tzinfo=dt.UTC).timestamp()) * 1_000_000_000
    ts_off = int(dt.datetime(2023, 12, 20, 4, 0, tzinfo=dt.UTC).timestamp()) * 1_000_000_000
    bf = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SOLUSDT", "BTCUSDT"],
            "obs_date": ["2023-12-20", "2023-12-20", "2023-12-20", "2023-12-20", "2023-12-21"],
            "avail_date": ["2023-12-20", "2023-12-20", "2023-12-20", "2023-12-20", "2023-12-21"],
            "obs_ts_ns": [ts0, ts0, ts0, ts_off, ts0 + _DAY_NS],
            "avail_ts_ns": [ts0 + 1, ts0 + 1, ts0 + 1, ts_off + 1, ts0 + _DAY_NS + 1],
            "funding_rate": [0.0001, -0.0002, 0.0008, 0.0020, 0.0003],
            "funding_interval_hours": [8, 8, 8, 4, 8],
        }
    )
    agg = hdps.build_binance_funding_market_aggregate(bf)
    assert len(agg) == 2 and (agg["n_active_perps"] >= 1).all()

    # Off-boundary only returns empty DataFrame
    off_only = bf.iloc[[3]].copy()
    assert hdps.build_binance_funding_market_aggregate(off_only).empty

    hdps.assert_high_density_mode_a_sealed(pd.DataFrame())
    hdps.assert_high_density_mode_a_sealed(bf)
    leaky = bf.copy()
    leaky.loc[0, "avail_ts_ns"] = 1_704_067_200_000_000_000
    with pytest.raises(ValueError, match=r"MODE_A_SEAL_VIOLATION|avail_ts_ns|2024"):
        hdps.assert_high_density_mode_a_sealed(leaky)
    leaky_d = bf.copy()
    leaky_d.loc[0, "avail_date"] = "2024-01-02"
    with pytest.raises(ValueError, match=r"MODE_A_SEAL_VIOLATION|avail_date|2024"):
        hdps.assert_high_density_mode_a_sealed(leaky_d)

    vals = np.array([1.0] * 15 + [100.0, 2.0, 3.0, np.nan, 4.0], dtype=np.float64)
    mask = np.isfinite(vals)
    z = hdps.causal_rolling_zscore_fp64(
        vals, valid_mask=mask, window=10, min_periods=5, clip_limit=4.0
    )
    assert z.shape == vals.shape
    assert np.nanmax(np.abs(z)) <= 4.0 + 1e-12
    assert math.isnan(z[18]) or z[18] == 0.0

    good_p = tmp_path / "good.parquet"
    digest, sz = hdps.write_parquet_zstd_atomic(bf, good_p, dictionary_cols=("symbol",))
    assert len(digest) == 64 and sz == good_p.stat().st_size
    sym_p = tmp_path / "sym.parquet"
    sym_p.symlink_to(good_p)
    digest_s, _ = hdps.write_parquet_zstd_atomic(bf.iloc[:2], sym_p)
    assert len(digest_s) == 64 and not sym_p.is_symlink() and sym_p.is_file()
    assert _sha256_bytes(good_p.read_bytes()) == digest


def test_hdps_parsers_url_guards_and_local_archive_harvesters(tmp_path: Path) -> None:
    """Exercise URL/curl guards, parsers, and pack1/3/4/5 using real local disk archives."""
    for bad_url, pat in (
        ("", r"non-empty string"),
        ("http://fred.stlouisfed.org/x", r"Only HTTPS"),
        ("https://user:pass@fred.stlouisfed.org/x", r"credentials/userinfo"),
        ("https://fred.stlouisfed.org:8443/x", r"default HTTPS port 443"),
        ("https://fred.stlouisfed.org:badport/x", r"invalid port"),
        ("https://fred.stlouisfed.org/a[0-9]b", r"glob characters"),
        ("https://fred.stlouisfed.org/a{1,2}b", r"glob characters"),
        ("https://evil.example.com/x", r"not in allowlisted"),
        ("https://fred.stlouisfed.org/a\u00a0b", r"whitespace/control"),
    ):
        with pytest.raises(ValueError, match=pat):
            hdps.validate_public_source_url(bad_url)

    valid_u = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
    with pytest.raises(TypeError, match=r"timeout must be"):
        hdps.curl_fetch_https_ipv4(valid_u, timeout=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"timeout"):
        hdps.curl_fetch_https_ipv4(valid_u, timeout=0)
    with pytest.raises(ValueError, match=r"timeout"):
        hdps.curl_fetch_https_ipv4(valid_u, timeout=10**5000)
    with pytest.raises(ValueError, match=r"retries"):
        hdps.curl_fetch_https_ipv4(valid_u, retries=-1)
    with pytest.raises(ValueError, match=r"max_redirects"):
        hdps.curl_fetch_https_ipv4(valid_u, max_redirects=99)
    with pytest.raises(TypeError, match=r"use_research_ua"):
        hdps.curl_fetch_https_ipv4(valid_u, use_research_ua=1)  # type: ignore[arg-type]

    arch = tmp_path / "local_archives"
    arch.mkdir()
    fred_csv = (
        b"observation_date,DFF\n2023-12-27,5.33\n2023-12-28,.\n2023-12-29,5.33\n2024-01-02,5.32\n"
    )
    (arch / "DFF.csv").write_bytes(fred_csv)

    def _read_fred(url: str) -> tuple[int, bytes, str]:
        if "id=DFF" in url:
            return 200, (arch / "DFF.csv").read_bytes(), ""
        return 404, b"", "not_found"

    ma = tmp_path / "ma"
    mb = tmp_path / "mb"
    recs1 = hdps.harvest_fred_pack1(
        ma, mb, series_ids=("DFF", "SOFR"), fetch_fn=_read_fred, max_workers=1
    )
    assert len(recs1) >= 1

    # Pack 3 Ken French real ZIP on disk
    kf_buf = io.BytesIO()
    with zipfile.ZipFile(kf_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "F-F_Research_Data_Factors_daily.CSV",
            "Header\n,Mkt-RF,SMB,HML,RF\n"
            "20231227,0.14,0.20,-0.10,0.02\n"
            "20231228,0.04,-0.15,0.05,0.02\n"
            "20240102,-0.57,0.10,0.30,0.02\n"
            "Copyright\n",
        )
    (arch / "ff3.zip").write_bytes(kf_buf.getvalue())

    def _read_kf(url: str) -> tuple[int, bytes, str]:
        if "F-F_Research_Data_Factors_daily" in url:
            return 200, (arch / "ff3.zip").read_bytes(), ""
        return 404, b"", "missing"

    recs3 = hdps.harvest_ken_french_pack3(ma, mb, fetch_fn=_read_kf)
    assert len(recs3) >= 1

    # Pack 4 Binance UM funding real ZIP + .CHECKSUM on disk
    t_ms_a = int(dt.datetime(2023, 12, 15, 0, 0, tzinfo=dt.UTC).timestamp()) * 1000
    t_ms_b = int(dt.datetime(2024, 1, 2, 0, 0, tzinfo=dt.UTC).timestamp()) * 1000
    for ym, t_ms in (("2023-12", t_ms_a), ("2024-01", t_ms_b)):
        bz = io.BytesIO()
        with zipfile.ZipFile(bz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                f"BTCUSDT-fundingRate-{ym}.csv",
                f"calc_time,funding_interval_hours,last_funding_rate\n{t_ms},8,0.0001\n",
            )
        zbytes = bz.getvalue()
        zname = f"BTCUSDT-fundingRate-{ym}.zip"
        (arch / zname).write_bytes(zbytes)
        (arch / f"{zname}.CHECKSUM").write_bytes(f"{_sha256_bytes(zbytes)}  {zname}\n".encode())

    def _read_bin(url: str) -> tuple[int, bytes, str]:
        fp = arch / url.rsplit("/", 1)[-1]
        if fp.is_file():
            return 200, fp.read_bytes(), ""
        return 404, b"", "missing"

    recs4 = hdps.harvest_binance_um_funding_pack4(
        ma,
        mb,
        symbols=("BTCUSDT",),
        start_ym="2023-12",
        mode_a_end_ym="2023-12",
        mode_b_end_ym="2024-01",
        fetch_fn=_read_bin,
        max_workers=1,
    )
    assert len(recs4) >= 1

    # Pack 5 FINRA RegSHO real TXT on disk
    (arch / "CNMSshvol20231227.txt").write_bytes(
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20231227|AAPL|4500|100|10000|B,Q,N\n"
        b"20231227|MSFT|3200|50|8000|Q,N\n"
        b"2\n"
    )
    (arch / "CNMSshvol20240102.txt").write_bytes(
        b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        b"20240102|AAPL|4800|80|11000|B,Q,N\n"
        b"1\n"
    )

    def _read_finra(url: str) -> tuple[int, bytes, str]:
        fp = arch / url.rsplit("/", 1)[-1]
        if fp.is_file():
            return 200, fp.read_bytes(), ""
        return 404, b"", "missing"

    recs5 = hdps.harvest_finra_regsho_pack5(
        ma,
        mb,
        start_date=dt.date(2023, 12, 27),
        mode_a_last_obs_date=dt.date(2023, 12, 29),
        mode_b_end_date=dt.date(2024, 1, 3),
        fetch_fn=_read_finra,
        max_workers=1,
    )
    assert len(recs5) >= 1

    state_root = tmp_path / "state"
    dst_ma = state_root / "modeA_pre2024"
    dst_ma.parent.mkdir(parents=True, exist_ok=True)
    os.rename(ma, dst_ma)
    bundle = hdps.HighDensitySourceBundle.load_from_root(
        state_root,
        data_mode=DataMode.MODE_A_PRE2024,
        verify_hashes=False,
        load_finra_symbols=True,
        finra_symbols_filter=("AAPL",),
    )
    ts_dec = np.array(
        [
            hdps.us_session_open_ns(dt.date(2023, 12, 28)),
            hdps.us_session_open_ns(dt.date(2023, 12, 29)),
            hdps.us_session_open_ns(dt.date(2023, 12, 29)),
        ],
        dtype=np.int64,
    )
    with pytest.raises(ValueError, match=r"min_periods must be >= 2"):
        hdps.align_high_density_sources_to_unified_tape(
            bundle,
            dataset_id="dataset_2000_unified",
            data_mode=DataMode.MODE_A_PRE2024,
            decision_ts_ns=ts_dec,
            market_id=np.array(
                [int(MarketId.US_EQ), int(MarketId.CN_A), int(MarketId.CRYPTO_24X7)],
                dtype=np.int64,
            ),
            instrument_type=np.array(
                [
                    int(InstrumentType.SINGLE_STOCK_US),
                    int(InstrumentType.SINGLE_STOCK_CN),
                    int(InstrumentType.CRYPTO_SPOT),
                ],
                dtype=np.int64,
            ),
            asset_uid=np.array([1, 2, 3], dtype=np.int64),
            asset_uid_to_symbol={1: "AAPL", 2: "600000.SS", 3: "BTCUSDT"},
            min_periods=1,
        )
    aligned = hdps.align_high_density_sources_to_unified_tape(
        bundle,
        dataset_id="dataset_2000_unified",
        data_mode=DataMode.MODE_A_PRE2024,
        decision_ts_ns=ts_dec,
        market_id=np.array(
            [int(MarketId.US_EQ), int(MarketId.CN_A), int(MarketId.CRYPTO_24X7)], dtype=np.int64
        ),
        instrument_type=np.array(
            [
                int(InstrumentType.SINGLE_STOCK_US),
                int(InstrumentType.SINGLE_STOCK_CN),
                int(InstrumentType.CRYPTO_SPOT),
            ],
            dtype=np.int64,
        ),
        asset_uid=np.array([1, 2, 3], dtype=np.int64),
        asset_uid_to_symbol={1: "AAPL", 2: "600000.SS", 3: "BTCUSDT"},
        min_periods=2,
    )
    assert aligned.scaled_features_fp32.shape[0] == 3
    assert aligned.presence_i8.shape == aligned.scaled_features_fp32.shape


@given(
    xs=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=10,
        max_size=24,
    ),
    shock=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_hdps_causal_rolling_zscore_prefix_property(xs: list[float], shock: float) -> None:
    """Property: mutating tail entries never alters prefix causal_rolling_zscore_fp64 outputs."""
    a = np.asarray(xs, dtype=np.float64)
    b = a.copy()
    cut = len(xs) // 2
    b[cut:] = shock
    za = hdps.causal_rolling_zscore_fp64(a, window=8, min_periods=3, clip_limit=6.0)
    zb = hdps.causal_rolling_zscore_fp64(b, window=8, min_periods=3, clip_limit=6.0)
    np.testing.assert_array_equal(za[:cut], zb[:cut])


# ===========================================================================
# 4. src/mars_titan/v15/tier_b/v15_observability_traces.py
# ===========================================================================


class _ColorEnum(enum.Enum):
    RED = "red"


class _TagStrEnum(enum.StrEnum):
    ALPHA = "alpha"


def test_vot_shewchuk_welford_json_float_and_precision_snapshot() -> None:
    """Exercise Shewchuk compression, mean DD, Welford merge, JSON sanitizer, and #1934."""
    assert vot._shewchuk_compress([1.0, 2.0]) == [1.0, 2.0]
    exp_many = [math.ldexp(1.0, k) for k in range(-200, 200, 19)]
    comp = vot._shewchuk_compress(exp_many)
    assert comp is not None and math.isclose(math.fsum(comp), math.fsum(exp_many), rel_tol=0.0)
    assert vot._shewchuk_compress([1.0, -1.0, 0.0, 2.0]) == [2.0]
    assert vot._shewchuk_compress([1e308, 1e308, 1e308]) is None

    assert vot._expansion_mean_dd([], 0) == (0.0, 0.0)
    assert vot._expansion_mean_dd([], 5) == (0.0, 0.0)
    assert vot._expansion_mean_dd([1e308, 1e308], 2) is None
    m_hi, m_lo = vot._expansion_mean_dd([1e16, 3.0, -1e16], 3) or (0.0, 0.0)
    assert math.isclose(m_hi + m_lo, 1.0, rel_tol=1e-15)
    big_res = vot._expansion_mean_dd([1e220, 1e205], 2)
    assert big_res is not None and math.isfinite(big_res[0])

    w1 = vot.OnlineWelfordFP64(strict_finite=True, track_quantiles=True)
    w2 = vot.OnlineWelfordFP64(strict_finite=True, track_quantiles=True)
    w_empty = vot.OnlineWelfordFP64(strict_finite=True, track_quantiles=True)
    w1.merge(w_empty)
    assert w1.count == 0
    for v in (1.0, np.int64(2), np.float32(3.0), 4.0, 100):
        w2.update(v)
    w1.merge(w2)
    assert w1.count == 5
    w3 = vot.OnlineWelfordFP64(strict_finite=True, track_quantiles=True)
    for v in (10.0, 20.0, 30.0):
        w3.update(v)
    w1.merge(w3)
    assert w1.count == 8

    w_nf = vot.OnlineWelfordFP64(strict_finite=False)
    w_nf.update(float("inf"))
    assert w_nf.nonfinite_count == 1

    with pytest.raises(vot.PrecisionBreach1934Error, match=r"float16"):
        w1.update(np.float16(1.0))  # type: ignore[arg-type]
    with pytest.raises(vot.PrecisionBreach1934Error, match=r"complex"):
        w1.update(1 + 2j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"overflows IEEE FP64"):
        w1.update(10**400)
    with pytest.raises(TypeError, match=r"Expected real numeric scalar"):
        w1.update(np.timedelta64(1, "s"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"non-finite"):
        w1.update(float("nan"))

    assert vot._require_strict_float(-0.0, "z") == 0.0
    assert math.isinf(vot._require_strict_float(float("inf"), "big", allow_nonfinite=True))
    assert vot._require_strict_float(np.int64(7), "i") == 7.0
    assert vot._require_strict_float(np.float32(1.5), "f") == 1.5
    with pytest.raises(vot.PrecisionBreach1934Error, match=r"float16"):
        vot._require_strict_float(np.float16(1.0), "x")
    with pytest.raises(vot.PrecisionBreach1934Error, match=r"complex"):
        vot._require_strict_float(1j, "x")
    with pytest.raises(ValueError, match=r"overflows IEEE FP64"):
        vot._require_strict_float(10**400, "x")
    with pytest.raises(TypeError, match=r"must be real scalar"):
        vot._require_strict_float("nope", "x")
    with pytest.raises(ValueError, match=r"must be >= 0"):
        vot._require_strict_float(-1.0, "x", min_value=0.0)
    with pytest.raises(ValueError, match=r"must be <= 5"):
        vot._require_strict_float(6.0, "x", max_value=5.0)

    sp = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]]), torch.tensor([2.5]), (2, 2), check_invariants=True
    )
    san = vot._sanitize_for_canonical_json(
        {
            "b": np.bool_(True),
            "e": _ColorEnum.RED,
            "se": _TagStrEnum.ALPHA,
            "d_fin": Decimal("1.25"),
            "d_nan": Decimal("NaN"),
            "d_pinf": Decimal("Infinity"),
            "d_ninf": Decimal("-Infinity"),
            "esc": vot._IEEE_TAG_PREFIX + "spoof",
            "p": Path("/tmp/demo"),
            "arr": np.array([1.0, 2.0], dtype=np.float32),
            "sp": sp,
            "tup": (1, None, False),
        },
        nonfinite_mode="tag",
    )
    assert san["b"] is True and san["e"] == "red" and san["se"] == "alpha"
    assert san["esc"].startswith(vot._IEEE_ESCAPE_PREFIX)
    assert san["sp"] == [[0.0, 2.5], [0.0, 0.0]]

    deep: list[object] = []
    cur = deep
    for _ in range(vot._MAX_JSON_DEPTH + 3):
        nxt: list[object] = []
        cur.append(nxt)
        cur = nxt
    with pytest.raises(vot.SecurityViolationError, match=r"nesting depth"):
        vot._sanitize_for_canonical_json(deep, nonfinite_mode="tag")
    with pytest.raises(vot.PrecisionBreach1934Error, match=r"float16"):
        vot._sanitize_for_canonical_json(np.float16(1.0), nonfinite_mode="tag")
    with pytest.raises(vot.PrecisionBreach1934Error, match=r"complex"):
        vot._sanitize_for_canonical_json(1 + 1j, nonfinite_mode="tag")
    with pytest.raises(TypeError, match=r"exact str mapping keys"):
        vot._sanitize_for_canonical_json({1: "a"}, nonfinite_mode="tag")
    with pytest.raises(TypeError, match=r"Unsupported type"):
        vot._sanitize_for_canonical_json(object(), nonfinite_mode="tag")

    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            s_ac = vot.snapshot_precision_policy_1934(check_cudnn_tf32=False)
            assert "autocast_cpu=True" in s_ac["violations"]
        torch.set_default_dtype(torch.float64)
        s_64_ok = vot.snapshot_precision_policy_1934(allow_fp64_default=True)
        assert s_64_ok["violations"] == []
        s_64_bad = vot.snapshot_precision_policy_1934(allow_fp64_default=False)
        assert len(s_64_bad["violations"]) >= 1
    finally:
        _restore_ieee_fp32()


def test_vot_trace_ledger_rotation_and_observers(tmp_path: Path) -> None:
    """Exercise TraceLedger rotation, security guards, and observer edge branches."""
    log_p = tmp_path / "trace.jsonl"
    cfg = vot.TraceLedgerConfig(
        run_id="cov_rot",
        path=log_p,
        allowed_root=tmp_path,
        max_entries_per_file=2,
        max_rotated_files=2,
    )
    ledger = vot.HashChainedTraceLedger(cfg)
    try:
        for i in range(7):
            ledger.append(event_type="step", payload={"i": i, "v": float(i)})
        # Exercise observers wired to a real ledger
        attn_obs = vot.AttentionStabilityObserver()
        logits = torch.tensor([[[1.0, -0.5, 0.2], [0.0, 2.0, -1.0]]], dtype=torch.float32)
        mask = torch.tensor([[[True, True, False], [True, True, True]]])
        a_rec = attn_obs.observe(
            step=1,
            pre_softmax_logits=logits,
            attn_mask=mask,
            rmsnorm_scales={"q_norm": torch.ones(4, dtype=torch.float32)},
        )
        assert a_rec["step"] == 1

        moe_obs = vot.MoERouterObserver(num_experts=3)
        m_rec = moe_obs.observe(
            step=2,
            logits=torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]], dtype=torch.float32),
            valid_mask=torch.tensor([True, True]),
            fm8_partition_ids=np.array([17, 17], dtype=np.int64),
            regime_ids=["calm", "stress"],
        )
        assert m_rec["step"] == 2

        dsq_obs = vot.DataSourceQualityObserver()
        ts_now = np.array([1_600_000_000_000_000_000, 1_600_000_086_400_000_000], dtype=np.int64)
        d_rec = dsq_obs.observe(
            step=3,
            source="b9_hd",
            fm8_bucket=(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            presence=np.array([1, 0], dtype=np.int8),
            timestamps_ns=ts_now,
            values=np.array([1.25, 0.0], dtype=np.float32),
            avail_ts_ns=ts_now - 10,
            explicit_clip_count=1,
        )
        assert d_rec["step"] == 3

        lin = torch.nn.Linear(4, 2)
        loss = (lin(torch.ones(2, 4)) ** 2).sum()
        loss.backward()
        gw_obs = vot.GradientWeightObserver()
        g_rec = gw_obs.observe(
            lin,
            step=4,
            activations={"lin_out": torch.ones(2, 2)},
            max_grad_norm=10.0,
            pre_clip_grad_norm=1.2,
        )
        assert g_rec["step"] == 4

        stc = vot.StepTelemetryCollector(
            vot.StepTelemetryConfig(flush_every=2, reduction_mode="fp64_exact"),
            ledger=ledger,
        )
        stc.record_step(
            step=5,
            module=lin,
            tensor_scalars={"loss": torch.tensor(0.5)},
            host_scalars={"lr": 1e-3},
            batch_samples=4,
            world_steps=1,
            step_wall_ms=1.5,
            force_flush=True,
        )
    finally:
        ledger.close()
    rots = sorted(tmp_path.glob("trace.rot*.jsonl"))
    assert len(rots) <= 2 and log_p.is_file()

    log_s = tmp_path / "sym_trace.jsonl"
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("x", encoding="utf-8")
    (tmp_path / "sym_trace.rot000001.jsonl").symlink_to(decoy)
    led_s = vot.HashChainedTraceLedger(
        vot.TraceLedgerConfig(
            run_id="cov_sym",
            path=log_s,
            allowed_root=tmp_path,
            max_entries_per_file=1,
            max_rotated_files=2,
        )
    )
    try:
        led_s.append(event_type="step", payload={"i": 0})
        with pytest.raises(vot.PathSecurityError, match=r"[Ss]ymlink"):
            led_s.append(event_type="step", payload={"i": 1})
    finally:
        led_s.close()

    log_h = tmp_path / "hl_trace.jsonl"
    hl_src = tmp_path / "hl_src.txt"
    hl_src.write_text("y", encoding="utf-8")
    os.link(hl_src, tmp_path / "hl_trace.rot000001.jsonl")
    led_h = vot.HashChainedTraceLedger(
        vot.TraceLedgerConfig(
            run_id="cov_hl",
            path=log_h,
            allowed_root=tmp_path,
            max_entries_per_file=1,
            max_rotated_files=2,
        )
    )
    try:
        led_h.append(event_type="step", payload={"i": 0})
        with pytest.raises(vot.PathSecurityError, match=r"[Hh]ardlink"):
            led_h.append(event_type="step", payload={"i": 1})
    finally:
        led_h.close()


@given(
    xs=st.lists(
        st.floats(min_value=-1e8, max_value=1e8, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=24,
    )
)
@settings(derandomize=True, database=None, max_examples=20)
def test_vot_shewchuk_compress_exact_sum_property(xs: list[float]) -> None:
    """Property: _shewchuk_compress preserves exact math.fsum value."""
    comp = vot._shewchuk_compress(xs)
    assert comp is not None
    assert math.fsum(comp) == math.fsum(xs)


# ===========================================================================
# 5. src/mars_titan/v15/tier_b/frontier_rl_selfplay_prm.py
# ===========================================================================


def test_prm_smooth_cvar_leaves_runtime_and_tape_validation() -> None:
    """Exercise smooth CVaR branches, sequence leaf validator, #1934 guard, and tape validation."""
    with pytest.raises(ValueError, match=r"non-empty"):
        prm._solve_smooth_cvar_1d_fp64(np.array([], dtype=np.float64), 0.2, 0.1)

    v1, w1 = prm._solve_smooth_cvar_1d_fp64(np.array([3.5]), 0.25, 0.1)
    assert math.isfinite(v1) and np.allclose(w1, [1.0])
    with pytest.raises(ValueError, match=r"smooth_cvar overflow"):
        prm._solve_smooth_cvar_1d_fp64(np.array([1.7976931348623157e308]), 0.1, 1e308)

    vp_hi, wp_hi = prm._solve_smooth_cvar_1d_fp64(np.array([0.0, 0.0, 5000.0, 5000.0]), 0.5, 1.0)
    assert math.isfinite(vp_hi) and math.isclose(float(wp_hi.sum()), 1.0, rel_tol=1e-12)
    vp_lo, wp_lo = prm._solve_smooth_cvar_1d_fp64(np.array([0.0, 0.0, 2.0, 2.0]), 0.5, 1.0)
    assert math.isfinite(vp_lo) and math.isclose(float(wp_lo.sum()), 1.0, rel_tol=1e-12)

    for p_t in (0.1, 0.5, 0.9):
        vc, wc = prm._solve_smooth_cvar_1d_fp64(np.array([2.0, 2.0, 2.0, 2.0, 2.0]), p_t, 0.5)
        assert math.isfinite(vc) and math.isclose(float(wc.sum()), 1.0, rel_tol=1e-12)
    vd, wd = prm._solve_smooth_cvar_1d_fp64(np.array([-3.0, 0.0, 1.0, 4.0, 9.0]), 0.35, 0.05)
    assert math.isfinite(vd) and math.isclose(float(wd.sum()), 1.0, rel_tol=1e-12)

    prm._validate_float_sequence_leaves([[1.0, np.float32(2.0)], (np.float64(3.0),)], "ok")
    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ValueError, match=r"CYCLIC_SEQUENCE"):
        prm._validate_float_sequence_leaves(cyc, "cyc")
    with pytest.raises(ValueError, match=r"Non-finite float"):
        prm._validate_float_sequence_leaves([1.0, float("inf")], "inf")
    with pytest.raises(TypeError, match=r"forbidden dtype float16"):
        prm._validate_float_sequence_leaves([np.float16(1.0)], "f16")
    with pytest.raises(ValueError, match=r"Non-finite float"):
        prm._validate_float_sequence_leaves([np.float64("nan")], "nan64")
    with pytest.raises(TypeError, match=r"cannot be str"):
        prm._validate_float_sequence_leaves(["bad"], "str")
    with pytest.raises(TypeError, match=r"strict IEEE float32/float64"):
        prm._validate_float_sequence_leaves([object()], "obj")

    t0 = 1_600_000_000_000_000_000
    dec = np.array([t0, t0 + _DAY_NS], dtype=np.int64)
    opn = dec + 100
    cls = dec + 200
    mat = dec + 300
    px = np.array([[10_000_000], [10_500_000]], dtype=np.int64)
    base_tape_kw = dict(
        initial_assets=[prm.AssetStateV3Py(asset_uid=1, market_id=int(MarketId.US_EQ))],
        initial_cash_femto=10**18,
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        label_matured_ts_ns=mat,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        fm8_partition_ids=np.array([17], dtype=np.int64),
        w_dfl=np.zeros((2, 1), dtype=np.float32),
        context_features=np.zeros((2, 1, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match=r"at least 1 asset"):
        prm.FrontierRolloutTape(**{**base_tape_kw, "initial_assets": []}).validate()
    with pytest.raises(ValueError, match=r"must match decision_ts_ns"):
        prm.FrontierRolloutTape(**{**base_tape_kw, "open_ts_ns": opn[:1]}).validate()
    with pytest.raises(ValueError, match=r"decision_ts_ns <= open_ts_ns"):
        prm.FrontierRolloutTape(**{**base_tape_kw, "open_ts_ns": dec - 1}).validate()
    with pytest.raises(ValueError, match=r"non-overlapping"):
        prm.FrontierRolloutTape(
            **{
                **base_tape_kw,
                "close_ts_ns": np.array([t0 + _DAY_NS + 1, t0 + _DAY_NS + 200], dtype=np.int64),
                "label_matured_ts_ns": np.array(
                    [t0 + _DAY_NS + 2, t0 + _DAY_NS + 300], dtype=np.int64
                ),
            }
        ).validate()
    with pytest.raises(ValueError, match=r"IMMATURE_LABEL_VIOLATION"):
        prm.FrontierRolloutTape(**base_tape_kw).validate(cutoff_ts_ns=int(mat[-1]))
    with pytest.raises(ValueError, match=r"shape .* != \(2, 1\)"):
        prm.FrontierRolloutTape(**{**base_tape_kw, "open_px_i64": px[:1]}).validate()
    with pytest.raises(ValueError, match=r"strictly positive"):
        prm.FrontierRolloutTape(
            **{**base_tape_kw, "close_px_i64": np.array([[0], [10]], dtype=np.int64)}
        ).validate()

    with pytest.raises((TypeError, RuntimeError), match=r"1934|float16|dtype"):
        prm.assert_strict_ieee_fp32_runtime(torch.zeros(2, dtype=torch.float16))
    with pytest.raises((ValueError, RuntimeError), match=r"finite|NaN|Inf"):
        prm.assert_strict_ieee_fp32_runtime(torch.tensor([1.0, float("nan")]))
    prm.assert_strict_ieee_fp32_runtime(torch.tensor([1.0, float("nan")]), require_finite=False)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match=r"autocast|1934"):
                prm.assert_strict_ieee_fp32_runtime()
    finally:
        _restore_ieee_fp32()


@given(
    vals=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_prm_smooth_cvar_translation_equivariance_property(vals: list[float], shift: float) -> None:
    """Property: smooth CVaR is translation-equivariant with normalized simplex weights."""
    arr = np.asarray(vals, dtype=np.float64)
    v0, w0 = prm._solve_smooth_cvar_1d_fp64(arr, 0.25, 0.5)
    v1, w1 = prm._solve_smooth_cvar_1d_fp64(arr + shift, 0.25, 0.5)
    assert math.isclose(v1, v0 + shift, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(float(w0.sum()), 1.0, rel_tol=1e-12)
    assert np.all(w0 >= 0.0) and np.allclose(w0, w1, atol=1e-9, rtol=1e-9)


# ===========================================================================
# 6. src/mars_titan/v15/tier_b/candle_image_denoised_signals.py
# ===========================================================================


def test_cid_helpers_rmsnorm_nonfinite_backward_and_savgol_guards() -> None:
    """Exercise data_mode coercion, float/ts validators, empty & nonfinite RMSNorm bwd, SavGol."""
    assert cid._coerce_data_mode(DataMode.MODE_A_PRE2024) is DataMode.MODE_A_PRE2024
    assert cid._coerce_data_mode(0) is DataMode.MODE_A_PRE2024
    assert cid._coerce_data_mode("MODE_A_PRE2024") is DataMode.MODE_A_PRE2024
    assert cid._coerce_data_mode("mode_b_live_t0") is DataMode.MODE_B_LIVE_T0
    with pytest.raises((TypeError, ValueError), match=r"[Bb]ool|data_mode|DataMode"):
        cid._coerce_data_mode(True)
    with pytest.raises((TypeError, ValueError), match=r"data_mode|DataMode|Unknown|Invalid"):
        cid._coerce_data_mode("mode_z_bogus")
    with pytest.raises((TypeError, ValueError), match=r"data_mode|DataMode|Unknown|Invalid"):
        cid._coerce_data_mode(999)
    with pytest.raises(TypeError, match=r"data_mode|DataMode|Expected|got"):
        cid._coerce_data_mode(3.14)  # type: ignore[arg-type]

    assert cid._require_finite_float(-0.0, "v") == 0.0
    assert cid._require_finite_float(np.int64(3), "v") == 3.0
    with pytest.raises(TypeError, match=r"bool|finite|float|real"):
        cid._require_finite_float(False, "v")
    with pytest.raises(TypeError, match=r"float16|1934|dtype|forbidden"):
        cid._require_finite_float(np.float16(1.0), "v")
    with pytest.raises(ValueError, match=r"strictly positive|> 0"):
        cid._require_finite_float(0.0, "v", strictly_positive=True)
    with pytest.raises(ValueError, match=r">= 2"):
        cid._require_finite_float(1.0, "v", min_value=2.0)
    with pytest.raises(ValueError, match=r"<= 5"):
        cid._require_finite_float(6.0, "v", max_value=5.0)
    with pytest.raises(ValueError, match=r"overflow|finite"):
        cid._require_finite_float(10**400, "v")

    cid._validate_timestamps_ns(None, time_len=3, prefix_shape=())
    ts_ok = np.array([-1000, 0, 1000], dtype=np.int64)
    cid._validate_timestamps_ns(
        ts_ok, time_len=3, prefix_shape=(), data_mode=DataMode.MODE_A_PRE2024
    )
    with pytest.raises((TypeError, ValueError), match=r"int64|dtype|signed|integer"):
        cid._validate_timestamps_ns(np.array([1.0, 2.0, 3.0]), time_len=3, prefix_shape=())
    with pytest.raises(ValueError, match=r"shape|expected"):
        cid._validate_timestamps_ns(np.array([1, 2], dtype=np.int64), time_len=3, prefix_shape=())
    with pytest.raises(ValueError, match=r"MODE_A|seal|2024|cutoff|strictly"):
        cid._validate_timestamps_ns(
            np.array([1, 2, 1_704_067_200_000_000_000], dtype=np.int64),
            time_len=3,
            prefix_shape=(),
            data_mode=DataMode.MODE_A_PRE2024,
        )

    xe = torch.empty((0, 4), dtype=torch.float32, requires_grad=True)
    we = torch.ones(4, dtype=torch.float32, requires_grad=True)
    ye = cid._fp64_safe_rmsnorm(xe, we, eps=1e-6)
    assert ye.shape == (0, 4) and ye.dtype == torch.float64
    ye.backward(torch.empty_like(ye))
    assert xe.grad is not None and we.grad is not None

    xn = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 0.0],
            [float("inf"), 1.0, -2.0, 0.0],
            [float("nan"), 1.0, 2.0, 3.0],
            [1e-300, -2e-300, 3e-300, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    wn = torch.ones(4, dtype=torch.float64, requires_grad=True)
    yn = cid._fp64_safe_rmsnorm(xn, wn, eps=1e-6)
    yn.backward(torch.ones_like(yn))
    assert xn.grad is not None and wn.grad is not None
    assert torch.isfinite(xn.grad[0]).all()
    assert torch.isfinite(xn.grad[1]).all()
    assert torch.isfinite(xn.grad[4]).all()
    assert torch.isnan(xn.grad[3]).all()

    with pytest.raises((TypeError, ValueError), match=r"Tensor|tensor|float16|1934"):
        cid._validate_rmsnorm_args(torch.ones(2, 4, dtype=torch.float16), wn, 1e-6)
    with pytest.raises(ValueError, match=r"shape|1D|match|last dim"):
        cid._validate_rmsnorm_args(torch.ones(2, 4), torch.ones(5), 1e-6)

    with pytest.raises(ValueError, match=r"poly_order must be in"):
        cid.compute_causal_savitzky_golay_kernels_fp64(7, poly_order=3)
    with pytest.raises(ValueError, match=r"must be < window"):
        cid.compute_causal_savitzky_golay_kernels_fp64(2, poly_order=2)

    cid.assert_strict_ieee_fp32_runtime(check_cudnn_tf32=False)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with pytest.raises(RuntimeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
                cid.assert_strict_ieee_fp32_runtime()
        torch.set_default_dtype(torch.bfloat16)
        with pytest.raises(RuntimeError, match=r"default dtype must be"):
            cid.assert_strict_ieee_fp32_runtime()
    finally:
        _restore_ieee_fp32()


@given(
    poly_order=st.sampled_from([0, 1, 2]),
    extra_win=st.integers(min_value=1, max_value=12),
    exp_decay=st.floats(min_value=0.75, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_cid_savgol_exact_polynomial_reproduction_property(
    poly_order: int, extra_win: int, exp_decay: float
) -> None:
    """Property: H @ V == I_{p+1} for all causal Savitzky-Golay FIR banks."""
    win = poly_order + extra_win
    h_mat = cid.compute_causal_savitzky_golay_kernels_fp64(
        win, poly_order=poly_order, exp_decay=exp_decay
    )
    tau = np.arange(-(win - 1), 1, dtype=np.float64)
    cols = [np.ones(win, dtype=np.float64)]
    if poly_order >= 1:
        cols.append(tau)
    if poly_order >= 2:
        cols.append(0.5 * (tau * tau))
    v_mat = np.column_stack(cols)
    err = float(np.max(np.abs(h_mat @ v_mat - np.eye(poly_order + 1, dtype=np.float64))))
    assert err < 1e-10


# ===========================================================================
# 7. Cross-Module #1934 TF32 Guards, PRM Optional Arrays, CFTC Pack 2 & VOT Resume
# ===========================================================================


def test_cross_module_tf32_bf16_knob_violation_guards_and_detect_hw() -> None:
    """Verify real TF32/BF16 knob mutations fail closed across bfp/cid/prm/vot and restore."""
    assert bfp.detect_hardware_target(device_name="NVIDIA GB10")[0] == "sm_121"
    assert bfp.detect_hardware_target(device_name="NVIDIA RTX PRO 6000 Blackwell")[0] == "sm_120"
    assert bfp.detect_hardware_target(compute_capability=(12, 1))[0] == "sm_121"
    assert bfp.detect_hardware_target(compute_capability=(12, 0))[0] == "sm_120"
    assert bfp.detect_hardware_target(compute_capability=(8, 9))[0] == "sm_120"
    assert bfp.detect_hardware_target()[0] == "cpu"

    saved_env = dict(os.environ)
    saved_snap = bfp._snapshot_torch_precision_flags()

    prof_cpu = bfp.build_blackwell_profile(target="cpu")
    try:
        applied = bfp.apply_blackwell_fp32_profile(prof_cpu)
        assert isinstance(applied, dict) and applied["profile"]["target"] == "cpu"
        ctrl_cpu = bfp.WideModelActivationAndVRAMController(target="cpu")
        prm.enforce_strict_ieee_fp32()

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with pytest.raises(RuntimeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            ctrl_cpu.assert_strict_fp32_active()
        with pytest.raises(RuntimeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            cid.assert_strict_ieee_fp32_runtime()
        with pytest.raises(RuntimeError, match=r"1934|tf32|ieee"):
            prm.assert_strict_ieee_fp32_runtime()
        snap_tf32 = vot.snapshot_precision_policy_1934()
        assert len(snap_tf32["violations"]) >= 1

        _restore_ieee_fp32()
        torch.backends.mkldnn.fp32_precision = "bf16"
        with pytest.raises(RuntimeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            ctrl_cpu.assert_strict_fp32_active()
        with pytest.raises(RuntimeError, match=r"STRICT_FP32_POLICY_VIOLATION"):
            cid.assert_strict_ieee_fp32_runtime()
        snap_bf16 = vot.snapshot_precision_policy_1934()
        assert len(snap_bf16["violations"]) >= 1
    finally:
        bfp._restore_torch_precision_flags(saved_snap)
        _restore_ieee_fp32()
        _restore_exact_env(saved_env)

    assert ctrl_cpu.assert_strict_fp32_active()["matmul_highest"] is True
    assert vot.snapshot_precision_policy_1934()["violations"] == []


def test_prm_validate_optional_arrays_and_module_1934_guards() -> None:
    """Exercise all optional array guards in FrontierRolloutTape.validate & module #1934 checks."""
    t0 = 1_600_000_000_000_000_000
    dec = np.array([t0, t0 + _DAY_NS], dtype=np.int64)
    opn = dec + 100
    cls = dec + 200
    mat = dec + 300
    px = np.array([[10_000_000], [10_500_000]], dtype=np.int64)
    a1 = prm.AssetStateV3Py(asset_uid=1, market_id=int(MarketId.US_EQ))
    base = dict(
        initial_assets=[a1],
        initial_cash_femto=10**18,
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        label_matured_ts_ns=mat,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        fm8_partition_ids=np.array([17], dtype=np.int64),
        w_dfl=np.zeros((2, 1), dtype=np.float32),
        context_features=np.zeros((2, 1, 4), dtype=np.float32),
    )

    # Valid with all optional arrays populated
    ok_tape = prm.FrontierRolloutTape(
        **base,
        adv_micro=np.full((2, 1), 100_000, dtype=np.int64),
        sigma_q32=np.full((2, 1), 10_000, dtype=np.int64),
        commission_ppb=np.zeros((2, 1), dtype=np.int64),
        buy_tax_ppb=np.zeros((2, 1), dtype=np.int64),
        sell_tax_ppb=np.zeros((2, 1), dtype=np.int64),
        borrow_rate_ppb=np.zeros((2, 1), dtype=np.int64),
        funding_rate_ppb=np.array([[10], [-10]], dtype=np.int64),
        max_part_qty_micro=np.full((2, 1), 50_000, dtype=np.int64),
        bar_tradability_bits=np.zeros((2, 1), dtype=np.uint16),
        new_session_day=np.array([[1], [1]], dtype=np.uint8),
    )
    ok_tape.validate()

    # Optional array rejections
    with pytest.raises(ValueError, match=r"adv_micro shape"):
        prm.FrontierRolloutTape(**base, adv_micro=np.ones((1, 1), dtype=np.int64)).validate()
    with pytest.raises(ValueError, match=r"adv_micro must be strictly positive"):
        prm.FrontierRolloutTape(**base, adv_micro=np.zeros((2, 1), dtype=np.int64)).validate()
    with pytest.raises(ValueError, match=r"sigma_q32 must be >= 0"):
        prm.FrontierRolloutTape(**base, sigma_q32=np.full((2, 1), -1, dtype=np.int64)).validate()
    with pytest.raises(ValueError, match=r"borrow_rate_ppb shape"):
        prm.FrontierRolloutTape(**base, borrow_rate_ppb=np.zeros((1, 1), dtype=np.int64)).validate()
    with pytest.raises(ValueError, match=r"borrow_rate_ppb must be >= 0"):
        prm.FrontierRolloutTape(
            **base, borrow_rate_ppb=np.full((2, 1), -5, dtype=np.int64)
        ).validate()
    with pytest.raises(ValueError, match=r"funding_rate_ppb shape"):
        prm.FrontierRolloutTape(
            **base, funding_rate_ppb=np.zeros((1, 1), dtype=np.int64)
        ).validate()
    with pytest.raises(TypeError, match=r"bar_tradability_bits must be uint16/int"):
        prm.FrontierRolloutTape(
            **base, bar_tradability_bits=np.zeros((2, 1), dtype=np.float32)
        ).validate()
    with pytest.raises(ValueError, match=r"bar_tradability_bits shape"):
        prm.FrontierRolloutTape(
            **base, bar_tradability_bits=np.zeros((1, 1), dtype=np.uint16)
        ).validate()
    with pytest.raises(ValueError, match=r"must lie in \[0, 0xFFFF\]"):
        prm.FrontierRolloutTape(
            **base, bar_tradability_bits=np.full((2, 1), -1, dtype=np.int64)
        ).validate()
    with pytest.raises(ValueError, match=r"reserved bits 12\.\.15"):
        prm.FrontierRolloutTape(
            **base, bar_tradability_bits=np.full((2, 1), 0x1000, dtype=np.uint16)
        ).validate()
    with pytest.raises(TypeError, match=r"new_session_day must be uint8/signed-int"):
        prm.FrontierRolloutTape(
            **base, new_session_day=np.zeros((2, 1), dtype=np.float32)
        ).validate()
    with pytest.raises(ValueError, match=r"new_session_day shape"):
        prm.FrontierRolloutTape(**base, new_session_day=np.zeros((1, 1), dtype=np.uint8)).validate()
    with pytest.raises(ValueError, match=r"new_session_day entries must be in \{0, 1\}"):
        prm.FrontierRolloutTape(
            **base, new_session_day=np.full((2, 1), 2, dtype=np.uint8)
        ).validate()
    with pytest.raises(TypeError, match=r"stepper_config must be WorldStepperConfig"):
        prm.FrontierRolloutTape(**base, stepper_config="bad").validate()  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"initial_assets\[0\] must be AssetStateV3Py"):
        prm.FrontierRolloutTape(**{**base, "initial_assets": ["not_asset"]}).validate()  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"Duplicate asset_uid=1"):
        prm.FrontierRolloutTape(
            **{
                **base,
                "initial_assets": [a1, prm.AssetStateV3Py(asset_uid=1)],
                "prev_close_px_i64": np.full((2, 2), 10_000_000, dtype=np.int64),
                "open_px_i64": np.full((2, 2), 10_000_000, dtype=np.int64),
                "close_px_i64": np.full((2, 2), 10_000_000, dtype=np.int64),
                "fm8_partition_ids": np.array([17, 17], dtype=np.int64),
                "w_dfl": np.zeros((2, 2), dtype=np.float32),
            }
        ).validate()

    # Module & container #1934 checks
    bad_mod = torch.nn.Linear(2, 2).half()
    with pytest.raises((TypeError, RuntimeError), match=r"1934|float16|dtype"):
        prm.assert_strict_ieee_fp32_runtime(module=bad_mod)
    good_mod = torch.nn.Linear(2, 2)
    prm.assert_strict_ieee_fp32_runtime(
        {"a": [torch.ones(2, dtype=torch.float32)], "b": (np.ones(2, dtype=np.float64),)},
        module=good_mod,
    )
    with pytest.raises((TypeError, RuntimeError), match=r"1934|float|int"):
        prm.assert_strict_ieee_fp32_runtime(torch.ones(2, dtype=torch.int64), require_float=True)


def test_hdps_harvest_cftc_cot_pack2_local_zips(tmp_path: Path) -> None:
    """Exercise Pack 2 CFTC COT (Legacy, TFF, Disagg) via real local ZIP archives on disk."""
    arch = tmp_path / "cftc_zips"
    arch.mkdir()
    sample_code = next(iter(hdps._CFTC_CODE_TO_CONTRACT))

    def _mk_zip(csv_name: str, header: str, rows: list[str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(csv_name, "\n".join([header, *rows]) + "\n")
        return buf.getvalue()

    leg_hdr = (
        "Market and Exchange Names,As of Date in Form YYYY-MM-DD,CFTC Contract Market Code,"
        "Open Interest (All),Noncommercial Positions-Long (All),"
        "Noncommercial Positions-Short (All),Noncommercial Positions-Spreading (All),"
        "Commercial Positions-Long (All),Commercial Positions-Short (All)"
    )
    (arch / "deacot2023.zip").write_bytes(
        _mk_zip(
            "annual.txt",
            leg_hdr,
            [
                f"TEST MKT,2023-12-19,{sample_code},10000,4000,2500,500,4500,6000",
                f"TEST MKT,2023-12-26,{sample_code},10200,4200,2400,500,4400,6100",
            ],
        )
    )
    (arch / "deacot2024.zip").write_bytes(
        _mk_zip(
            "annual.txt",
            leg_hdr,
            [f"TEST MKT,2024-01-02,{sample_code},10500,4300,2300,500,4300,6200"],
        )
    )

    tff_hdr = (
        "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,"
        "Open_Interest_All,Dealer_Positions_Long_All,Dealer_Positions_Short_All,"
        "Asset_Mgr_Positions_Long_All,Asset_Mgr_Positions_Short_All,"
        "Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All"
    )
    (arch / "fut_fin_txt_2023.zip").write_bytes(
        _mk_zip(
            "FinFutYY.txt",
            tff_hdr,
            [
                f"TEST MKT,2023-12-19,{sample_code},10000,1000,1200,3000,2000,2500,2200",
                f"TEST MKT,2023-12-26,{sample_code},10100,1100,1150,3100,2050,2600,2100",
            ],
        )
    )
    (arch / "fut_fin_txt_2024.zip").write_bytes(
        _mk_zip(
            "FinFutYY.txt",
            tff_hdr,
            [f"TEST MKT,2024-01-02,{sample_code},10300,1150,1100,3200,2000,2700,2050"],
        )
    )

    dis_hdr = (
        "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,"
        "Open_Interest_All,Prod_Merc_Positions_Long_All,Prod_Merc_Positions_Short_All,"
        "Swap_Positions_Long_All,Swap__Positions_Short_All,"
        "M_Money_Positions_Long_All,M_Money_Positions_Short_All"
    )
    (arch / "fut_disagg_txt_2023.zip").write_bytes(
        _mk_zip(
            "f_year.txt",
            dis_hdr,
            [
                f"TEST MKT,2023-12-19,{sample_code},10000,2000,2500,1500,1400,3000,2200",
                f"TEST MKT,2023-12-26,{sample_code},10150,2050,2450,1550,1350,3100,2150",
            ],
        )
    )
    (arch / "fut_disagg_txt_2024.zip").write_bytes(
        _mk_zip(
            "f_year.txt",
            dis_hdr,
            [f"TEST MKT,2024-01-02,{sample_code},10400,2100,2400,1600,1300,3200,2100"],
        )
    )

    def _read_cftc(url: str) -> tuple[int, bytes, str]:
        fp = arch / url.rsplit("/", 1)[-1]
        if fp.is_file():
            return 200, fp.read_bytes(), ""
        return 404, b"", "missing"

    ma = tmp_path / "cftc_ma"
    mb = tmp_path / "cftc_mb"
    recs = hdps.harvest_cftc_cot_pack2(
        ma, mb, include_mode_b_years=(2024,), fetch_fn=_read_cftc, max_workers=1
    )
    assert len(recs) == 3
    assert all(r.rows_mode_a >= 1 and r.rows_mode_b >= 1 for r in recs)


def test_vot_ledger_resume_and_uncertainty_rl_observers(tmp_path: Path) -> None:
    """Exercise HashChainedTraceLedger resume + atomic/fsync + Uncertainty & PostTrainRL obs."""
    log_p = tmp_path / "resume_trace.jsonl"
    led1 = vot.HashChainedTraceLedger(
        vot.TraceLedgerConfig(
            run_id="cov_res",
            path=log_p,
            allowed_root=tmp_path,
            fsync_on_write=True,
            atomic_write=True,
        )
    )
    try:
        e0 = led1.append(event_type="step", payload={"v": 1.0})
        e1 = led1.append(event_type="step", payload={"v": 2.0})
        assert e0["seq"] == 0 and e1["seq"] == 1
    finally:
        led1.close()

    # Mismatched single resume param raises immediately
    with pytest.raises(
        ValueError, match=r"resume_expected_prev_hash and resume_expected_start_seq"
    ):
        vot.TraceLedgerConfig(
            run_id="cov_res",
            path=log_p,
            allowed_root=tmp_path,
            resume=True,
            resume_expected_start_seq=0,
        )

    # Valid resume from existing trace file
    led2 = vot.HashChainedTraceLedger(
        vot.TraceLedgerConfig(
            run_id="cov_res",
            path=log_p,
            allowed_root=tmp_path,
            resume=True,
        )
    )
    try:
        e2 = led2.append(event_type="step", payload={"v": 3.0})
        assert e2["seq"] == 2
    finally:
        led2.close()

    # Mismatched expected prev hash + start seq fails closed
    with pytest.raises(ValueError, match=r"Cannot resume corrupted trace ledger"):
        vot.HashChainedTraceLedger(
            vot.TraceLedgerConfig(
                run_id="cov_res",
                path=log_p,
                allowed_root=tmp_path,
                resume=True,
                resume_expected_prev_hash="f" * 64,
                resume_expected_start_seq=0,
            )
        )
    with pytest.raises(ValueError, match=r"SEQ_DISCONTINUITY"):
        vot.HashChainedTraceLedger(
            vot.TraceLedgerConfig(
                run_id="cov_res",
                path=log_p,
                allowed_root=tmp_path,
                resume=True,
                resume_expected_prev_hash=vot.GENESIS_HASH,
                resume_expected_start_seq=9,
            )
        )

    # UncertaintyCalibrationObserver + PostTrainRLObserver
    uc_obs = vot.UncertaintyCalibrationObserver(alpha=0.1)
    q19 = torch.linspace(-1.0, 1.0, 19, dtype=torch.float32).unsqueeze(0).repeat(3, 1)
    u_rec = uc_obs.observe(
        step=1,
        killswitch_triggered=False,
        p_abstain=torch.tensor([0.1, 0.7, 0.2], dtype=torch.float32),
        confidence_gate_eff=torch.tensor([0.8, 0.0, 0.6], dtype=torch.float32),
        conformal_covered=torch.tensor([True, True, False]),
        conformal_label_avail_ts_ns=np.array([100, 100, 100], dtype=np.int64),
        decision_ts_ns=200,
        quantiles_19=q19,
        horizon_code="H_1D",
        fm8_bucket=17,
    )
    assert u_rec["step"] == 1
    with pytest.raises(ValueError, match=r"uses zero \('0'\) instead of letter 'O'"):
        vot.validate_horizon_code("H_O20")

    rl_obs = vot.PostTrainRLObserver()
    rl_rec = rl_obs.observe(
        vot.RLStepMetrics(
            step=2,
            reward_terms={"pnl": 0.4, "cvar": -0.05},
            adv_std=0.9,
            kl_vs_ref=0.02,
            ratio_clip_fraction=0.05,
            q_cal=torch.tensor([0.2, 0.3], dtype=torch.float32),
            v_dfl=torch.tensor([0.1, 0.25], dtype=torch.float32),
            cagrad_dual_gap=1e-4,
            prm_scores=torch.tensor([0.6, 0.8], dtype=torch.float32),
            turnover=0.15,
            gross_leverage=0.85,
            action_std=0.25,
            policy_entropy=1.1,
            abstain_bonus=0.02,
            exploit_b_hit=False,
            fm8_bucket=17,
        )
    )
    assert rl_rec["step"] == 2


@given(
    sign=st.sampled_from([-1, 1]),
    extra_bits=st.integers(min_value=0, max_value=2048),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_w2_observability_traces_huge_int_nonfinite_signed_inf_property(
    sign: int, extra_bits: int
) -> None:
    """Property regression: huge ints (>= 2**1024 - 1) return exact signed +-inf."""
    big_int = sign * ((1 << (1024 + extra_bits)) - 1)
    expected = float("inf") if sign > 0 else float("-inf")

    got = vot._require_strict_float(big_int, "huge_metric", allow_nonfinite=True)
    assert got == expected

    with pytest.raises(ValueError, match=r"huge_metric overflows IEEE FP64"):
        vot._require_strict_float(big_int, "huge_metric", allow_nonfinite=False)

    w_nf = vot.OnlineWelfordFP64(strict_finite=False)
    assert w_nf._validate_scalar(big_int) == expected
    w_nf.update(big_int)
    assert w_nf.count == 0 and w_nf.nonfinite_count == 1

    w_strict = vot.OnlineWelfordFP64(strict_finite=True)
    with pytest.raises(ValueError, match=r"OnlineWelfordFP64 integer overflows IEEE FP64"):
        w_strict.update(big_int)

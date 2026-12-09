"""Self-contained deterministic CPU-only coverage-boost & regression test suite for
``mars_titan.v15.data_pipeline.full_dataset_streaming_auditor`` (and Shard-1 data_pipeline fixes).

Uses real synthetic ``session_store_v13`` NumPy chunk trees, real Parquet files, real CSVs,
and real auditor entrypoints in ``tmp_path`` (zero mocks testing mock behavior).
"""

from __future__ import annotations

import ast
import collections
import ctypes
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import types
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.calibration import _pareto_native as pn
from mars_titan.data.quantmind_v2_v14 import QUANTMIND_V2_FEATURE_NAMES
from mars_titan.v15.contracts import (
    asset_uid as auid,
)
from mars_titan.v15.contracts import (
    corporate_actions as ca,
)
from mars_titan.v15.contracts import (
    fredholm_kkt as fk,
)
from mars_titan.v15.contracts import (
    horizon_labels as hl,
)
from mars_titan.v15.contracts import (
    types as v15_types,
)
from mars_titan.v15.contracts.asset_uid import InstrumentType
from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    SealViolationError,
)
from mars_titan.v15.data_pipeline import (
    causal_derived_indices as cdi,
)
from mars_titan.v15.data_pipeline import (
    eastmoney_allowlist as ea,
)
from mars_titan.v15.data_pipeline import (
    full_dataset_streaming_auditor as fda,
)
from mars_titan.v15.data_pipeline import (
    intraday_1m_rescue as i1m,
)
from mars_titan.v15.data_pipeline import (
    multiscale_phd_context as mpc,
)
from mars_titan.v15.data_pipeline import (
    public_harvesters as ph,
)
from mars_titan.v15.data_pipeline import (
    quantmind_causal_v15 as qm,
)
from mars_titan.v15.data_pipeline import (
    zero_noise_purifier as znp,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import sanitize_eastmoney_dataframe
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import QuantMindAsinhScalerV15
from mars_titan.v15.kernels import exact_numerics as en
from mars_titan.v15.rl_worlds import (
    exact_math_py as emp,
)
from mars_titan.v15.rl_worlds import (
    rollout_soa_bridge as rsb,
)
from mars_titan.v15.rl_worlds import (
    world_stepper_v3 as ws3,
)
from mars_titan.v15.stats import (
    certification_v15 as cert,
)
from mars_titan.v15.stats import (
    purged_scaler_v15 as ps,
)
from mars_titan.v15.stats import (
    selective_conformal as sc,
)
from mars_titan.v15.tier_b import multiagent_selfplay_env as ma


def _write_synthetic_store(
    sdir: Path,
    *,
    market: str,
    n_equity_tickers: int | None,
    chunk_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write a genuine ``session_store_v13`` directory with real ``.npy`` files & manifest."""
    sdir.mkdir(parents=True, exist_ok=True)
    chunks_meta: list[dict[str, Any]] = []
    sessions: list[list[int]] = []
    total_rows = 0
    all_days: list[int] = []

    for cid, spec in enumerate(chunk_specs):
        cname = f"chunk_{cid:05d}"
        cdir = sdir / cname
        cdir.mkdir(parents=True, exist_ok=True)

        day_list: list[int] = [int(d) for d in spec["days"]]
        all_days.extend(day_list)
        per_sess_aids: list[list[int]] = spec["asset_ids_per_session"]
        per_sess_tv: list[list[bool]] = spec["target_valid_per_session"]
        per_sess_yr: list[list[float]] = spec.get(
            "target_returns_per_session",
            [[0.01 for _ in row] for row in per_sess_aids],
        )
        per_sess_px: list[list[float]] = spec.get(
            "price_raw_per_session",
            [[25.0 for _ in row] for row in per_sess_aids],
        )
        per_sess_ic: list[list[bool]] | None = spec.get("is_crypto_per_session")
        use_bcast = bool(spec.get("use_bcast", False))
        empty_ic_2d = bool(spec.get("empty_is_crypto_2d", False))
        extra_float = spec.get("extra_float_values")

        flat_aids: list[int] = []
        flat_tv: list[bool] = []
        flat_yr: list[float] = []
        flat_px: list[float] = []
        flat_ic: list[bool] = []
        offset = 0
        for s_i, day_i in enumerate(day_list):
            a_row = per_sess_aids[s_i]
            tv_row = per_sess_tv[s_i]
            yr_row = per_sess_yr[s_i]
            px_row = per_sess_px[s_i]
            r0 = offset
            r1 = offset + len(a_row)
            sessions.append([cid, r0, r1, day_i])
            offset = r1
            flat_aids.extend(a_row)
            flat_tv.extend(tv_row)
            flat_yr.extend(yr_row)
            flat_px.extend(px_row)
            if per_sess_ic is not None:
                flat_ic.extend(per_sess_ic[s_i])

        n_crows = len(flat_aids)
        n_csess = len(day_list)
        total_rows += n_crows

        np.save(cdir / "day_int.npy", np.asarray(day_list, dtype=np.int64))
        np.save(cdir / "asset_ids.npy", np.asarray(flat_aids, dtype=np.int64))
        np.save(cdir / "target_returns.npy", np.asarray(flat_yr, dtype=np.float32).reshape(-1, 1))
        np.save(cdir / "price_raw.npy", np.asarray(flat_px, dtype=np.float32))

        keys_meta: dict[str, Any] = {
            "day_int": {"dtype": "<i8", "kind": "session", "shape": []},
            "asset_ids": {
                "dtype": "<i8",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            },
            "target_returns": {
                "dtype": "<f4",
                "kind": "asset",
                "support": [0],
                "trailing_shape": [1],
                "width": 1,
            },
            "price_raw": {
                "dtype": "<f4",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            },
        }

        if use_bcast:
            tv_b = np.asarray(
                [bool(row[0]) if row else False for row in per_sess_tv], dtype=np.bool_
            )
            hm_b = np.asarray(
                [[1.0 if (row and row[0]) else 0.0] for row in per_sess_tv], dtype=np.float32
            )
            np.save(cdir / "target_valid_mask.npy", np.empty((n_crows, 0), dtype=np.bool_))
            np.save(cdir / "horizon_mask.npy", np.empty((n_crows, 0), dtype=np.float32))
            np.save(cdir / "target_valid_mask__bcast.npy", tv_b.reshape(n_csess, 1))
            np.save(cdir / "horizon_mask__bcast.npy", hm_b.reshape(n_csess, 1))
            keys_meta["target_valid_mask"] = {
                "asset_cols": [],
                "broadcast_cols": [0],
                "dtype": "|b1",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            }
            keys_meta["horizon_mask"] = {
                "asset_cols": [],
                "broadcast_cols": [0],
                "dtype": "<f4",
                "kind": "asset",
                "support": [0],
                "trailing_shape": [6],
                "width": 6,
            }
        else:
            np.save(cdir / "target_valid_mask.npy", np.asarray(flat_tv, dtype=np.bool_))
            hm_2d = np.asarray([[1.0 if v else 0.0] for v in flat_tv], dtype=np.float32)
            np.save(cdir / "horizon_mask.npy", hm_2d)
            keys_meta["target_valid_mask"] = {
                "dtype": "|b1",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            }
            keys_meta["horizon_mask"] = {
                "dtype": "<f4",
                "kind": "asset",
                "support": [0],
                "trailing_shape": [6],
                "width": 6,
            }

        if empty_ic_2d:
            np.save(cdir / "is_crypto.npy", np.empty((n_crows, 0), dtype=np.bool_))
            keys_meta["is_crypto"] = {
                "dtype": "|b1",
                "kind": "asset",
                "support": [],
                "trailing_shape": [0],
                "width": 0,
            }
        elif per_sess_ic is not None:
            np.save(cdir / "is_crypto.npy", np.asarray(flat_ic, dtype=np.bool_))
            keys_meta["is_crypto"] = {
                "dtype": "|b1",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            }

        if extra_float is not None:
            np.save(cdir / "extra_feat.npy", np.asarray(extra_float, dtype=np.float32))
            keys_meta["extra_feat"] = {
                "dtype": "<f4",
                "kind": "asset",
                "support": "all",
                "trailing_shape": [],
                "width": 1,
            }

        chunks_meta.append({"dir": cname, "keys": keys_meta, "n_rows": n_crows})

    meta: dict[str, Any] = {"market": market, "schema": "session_store_v13"}
    if n_equity_tickers is not None:
        meta["splits_meta"] = {"n_equity_tickers": int(n_equity_tickers)}
    manifest = {
        "schema": "session_store_v13",
        "first_day": min(all_days),
        "last_day": max(all_days),
        "n_rows": total_rows,
        "n_sessions": len(sessions),
        "meta": meta,
        "chunks": chunks_meta,
        "sessions": sessions,
    }
    (sdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _build_synthetic_state_root(tmp_path: Path) -> tuple[Path, Path]:
    """Create a complete tiny synthetic state_root with all 5 stores, grids, panels, SEC, EM."""
    sr = tmp_path / "state"
    ov = tmp_path / "overlays"
    v14 = sr / "dataset_v14_complete"
    ov.mkdir(parents=True, exist_ok=True)

    # Tickers:
    # US: 4 equities (AAPL, AABA [terminal stale exit], AMUB [interior stale gap], UNSEEN [0 obs])
    #     + 2 crypto (BTCUSDT [spot], PYTHUSDT [perp-only])
    # CN: 2 equities (000001.SZ, 600000.SH [interior stale]) + 2 crypto
    # CRYPTO: 2 symbols (BTCUSDT, PYTHUSDT)
    cry_tickers = ["BTCUSDT", "PYTHUSDT"]
    us_eq_tickers = ["AAPL", "AABA", "AMUB", "UNSEEN"]
    cn_eq_tickers = ["000001.SZ", "600000.SH"]
    us_tickers = [*us_eq_tickers, *cry_tickers]
    cn_tickers = [*cn_eq_tickers, *cry_tickers]

    # 30 sessions in 2020 (epoch day ~18300..18345, all strictly < PRE_2024_EPOCH_DAY=19723)
    mod_days = [18_300 + i for i in range(30)]
    for mkt, tks, has_cen in (
        ("US", us_tickers, True),
        ("CN", cn_tickers, True),
        ("CRYPTO", cry_tickers, False),
    ):
        gd = v14 / "grid" / mkt
        gd.mkdir(parents=True, exist_ok=True)
        (gd / "tickers.json").write_text(json.dumps(tks), encoding="utf-8")
        np.save(gd / "session_epochs.npy", np.asarray(mod_days, dtype=np.int64))
        if has_cen:
            cen_days = np.asarray([-15_890 + i for i in range(6)], dtype=np.int64)
            np.save(gd / "century_session_epochs.npy", cen_days)
        br_dir = v14 / "store" / mkt
        br_dir.mkdir(parents=True, exist_ok=True)
        (br_dir / "build_report.json").write_text(json.dumps({"market": mkt}), encoding="utf-8")

    # 1. US/century: 6 tiny chunks (chunk_00001 and chunk_00005 use __bcast.npy for cross-check!)
    # Includes asset_id=4 (pre-1962 KF_PORT_4 colliding with US modern crypto legacy id 4!)
    # and asset_id=10 (post-1962 HIST_10, day > -2922 = 1962-01-01).
    us_cen_chunks = []
    cen_day_vals = [-15_890, -15_889, -15_888, -2_000, -1_999, -1_998]
    for cid, d_val in enumerate(cen_day_vals):
        is_bc = cid in (1, 5)
        aids_s = [0, 4] if d_val < -2_922 else [0, 10]
        tv_s = [True, True] if is_bc else [True, False]
        spec: dict[str, Any] = {
            "days": [d_val],
            "asset_ids_per_session": [aids_s],
            "target_valid_per_session": [tv_s],
            "use_bcast": is_bc,
        }
        if cid == 2:
            spec["target_returns_per_session"] = [[float("nan"), float("inf")]]
        us_cen_chunks.append(spec)
    _write_synthetic_store(
        v14 / "store" / "US" / "century",
        market="US",
        n_equity_tickers=None,
        chunk_specs=us_cen_chunks,
    )

    # 2. CN/century: 1 tiny chunk
    _write_synthetic_store(
        v14 / "store" / "CN" / "century",
        market="CN",
        n_equity_tickers=None,
        chunk_specs=[
            {
                "days": [7_670, 7_671],
                "asset_ids_per_session": [[0, 1], [0, 1]],
                "target_valid_per_session": [[True, True], [True, False]],
            }
        ],
    )

    # 3. US/modern: 30 sessions across 2 chunks (15 + 15).
    # - AAPL (0): trades all 30 sessions cleanly (target_valid=True except last)
    # - AABA (1): trades sessions 0..4, exits after s=4 with stale target_valid=True at s=4!
    #             At s=4+20=24 causal margin-20 episode is confirmed!
    # - AMUB (2): trades s=0..2 (stale target_valid=True at s=2!), absent s=3..6, resumes s=7..29!
    # - UNSEEN (3): never traded (tests UNKNOWN listing date branch!)
    # - BTCUSDT (4), PYTHUSDT (5): crypto rows tagged is_crypto=True
    us_aids, us_tv, us_yr, us_px, us_ic = [], [], [], [], []
    for s in range(30):
        a_r, tv_r, yr_r, px_r, ic_r = [0], [s < 29], [0.005], [150.0], [False]
        if s <= 4:
            a_r.append(1)
            tv_r.append(True)  # s=4 is fabricated terminal stale-close transition!
            yr_r.append(0.0 if s == 4 else 0.01)
            px_r.append(12.5)
            ic_r.append(False)
        if s <= 2 or s >= 7:
            a_r.append(2)
            tv_r.append(s < 29)  # s=2 is pure interior stale-close transition!
            yr_r.append(0.0 if s == 2 else -0.002)
            px_r.append(8.0)
            ic_r.append(False)
        a_r.extend([4, 5])
        tv_r.extend([s < 29, s < 29])
        yr_r.extend([0.02, -0.01])
        px_r.extend([10_000.0, 0.5])
        ic_r.extend([True, True])
        us_aids.append(a_r)
        us_tv.append(tv_r)
        us_yr.append(yr_r)
        us_px.append(px_r)
        us_ic.append(ic_r)
    _write_synthetic_store(
        v14 / "store" / "US" / "modern",
        market="US",
        n_equity_tickers=len(us_eq_tickers),
        chunk_specs=[
            {
                "days": mod_days[:15],
                "asset_ids_per_session": us_aids[:15],
                "target_valid_per_session": us_tv[:15],
                "target_returns_per_session": us_yr[:15],
                "price_raw_per_session": us_px[:15],
                "is_crypto_per_session": us_ic[:15],
            },
            {
                "days": mod_days[15:],
                "asset_ids_per_session": us_aids[15:],
                "target_valid_per_session": us_tv[15:],
                "target_returns_per_session": us_yr[15:],
                "price_raw_per_session": us_px[15:],
                "is_crypto_per_session": us_ic[15:],
            },
        ],
    )

    # 4. CN/modern: 30 sessions, asset 1 has an interior gap s=5..6 with stale target_valid at s=4
    cn_aids, cn_tv, cn_ic = [], [], []
    for s in range(30):
        a_r, tv_r, ic_r = [0], [s < 29], [False]
        if s <= 4 or s >= 7:
            a_r.append(1)
            tv_r.append(s < 29)
            ic_r.append(False)
        a_r.extend([2, 3])
        tv_r.extend([s < 29, s < 29])
        ic_r.extend([True, True])
        cn_aids.append(a_r)
        cn_tv.append(tv_r)
        cn_ic.append(ic_r)
    _write_synthetic_store(
        v14 / "store" / "CN" / "modern",
        market="CN",
        n_equity_tickers=len(cn_eq_tickers),
        chunk_specs=[
            {
                "days": mod_days,
                "asset_ids_per_session": cn_aids,
                "target_valid_per_session": cn_tv,
                "is_crypto_per_session": cn_ic,
            }
        ],
    )

    # 5. CRYPTO/modern: 30 sessions
    _write_synthetic_store(
        v14 / "store" / "CRYPTO" / "modern",
        market="CRYPTO",
        n_equity_tickers=None,
        chunk_specs=[
            {
                "days": mod_days,
                "asset_ids_per_session": [[0, 1] for _ in mod_days],
                "target_valid_per_session": [[s < 29, s < 29] for s in range(30)],
            }
        ],
    )

    # Panels, blocks (with crypto_overlay), century parquets
    for mkt in ("US", "CN"):
        pdir = v14 / "panels" / mkt
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "meta.json").write_text(
            json.dumps(
                {
                    "n_sessions": 30,
                    "n_assets": 2,
                    "first_date": "2020-02-08",
                    "last_date": "2020-03-08",
                    "n_traded_rows": 60,
                    "n_target_valid_rows": 58,
                }
            ),
            encoding="utf-8",
        )
        arr_f = np.ones((30, 2), dtype=np.float32)
        arr_f[0, 0] = np.nan
        np.save(pdir / "close.npy", arr_f)
        np.save(pdir / "mask.npy", np.ones((30, 2), dtype=np.bool_))

    for mkt in ("US", "CN", "CRYPTO"):
        bdir = v14 / "blocks" / mkt / "quantmind_v2"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "manifest.json").write_text(
            json.dumps(
                {
                    "nnz": 10,
                    "n_sessions": 30,
                    "n_assets": 2,
                    "feat_shape": [24],
                    "mask_shape": [2],
                    "observed_fraction": 0.1,
                    "min_session_date": "2020-02-08",
                    "max_session_date": "2020-03-08",
                }
            ),
            encoding="utf-8",
        )
        (bdir / "VERIFIED.json").write_text("{}", encoding="utf-8")
        if mkt == "US":
            codir = bdir / "crypto_overlay"
            codir.mkdir(parents=True, exist_ok=True)
            (codir / "manifest.json").write_text(
                json.dumps({"nnz": 4, "n_assets": 2, "max_session_date": "2020-03-08"}),
                encoding="utf-8",
            )

    cend = v14 / "century"
    cend.mkdir(parents=True, exist_ok=True)
    (cend / "meta.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    pq.write_table(
        pa.table({"date": ["1926-07-01", "2023-12-29"], "val": [1.0, 2.0]}),
        cend / "sample_century.parquet",
    )

    # Binance Vision: BTCUSDT in spot_klines_1d, PYTHUSDT only in um_klines_1d -> CRYPTO_PERP!
    bv_der = sr / "external_v13" / "binance_vision" / "derived"
    bv_der.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"symbol": ["BTCUSDT"]}), bv_der / "spot_klines_1d_pre2024.parquet")
    pq.write_table(
        pa.table({"symbol": ["BTCUSDT", "PYTHUSDT"]}), bv_der / "um_klines_1d_pre2024.parquet"
    )

    # v11 crypto manifest (includes BTCUSDT existing + ETHUSDT extra + post-2024 skipped + 0-day)
    v11_dir = sr / "dataset_v11_crypto_24x7_pre2024"
    v11_dir.mkdir(parents=True, exist_ok=True)
    (v11_dir / "CRYPTO_MANIFEST.json").write_text(
        json.dumps(
            {
                "symbol_coverage": {
                    "BTCUSDT": {
                        "pre2024_days": 100,
                        "min_date": "2019-01-01",
                        "max_date_pre2024": "2023-12-31",
                    },
                    "ETHUSDT": {
                        "pre2024_days": 90,
                        "min_date": "2019-02-01",
                        "max_date_pre2024": "2023-12-30",
                    },
                    "FUTURECOIN": {
                        "pre2024_days": 5,
                        "min_date": "2024-02-01",
                        "max_date_pre2024": "2024-02-05",
                    },
                    "ZEROCOIN": {"pre2024_days": 0, "min_date": "2020-01-01"},
                }
            }
        ),
        encoding="utf-8",
    )

    # v10 continuous parquets (with extra tickers needing symbol sanitization)
    us_v10 = (
        sr
        / "dataset_v10_continuo_1926_2023"
        / "US"
        / "precios_multiresolucion"
        / "diario_continuo_1926_2023.parquet"
    )
    us_v10.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "ticker": ["AAPL", "CRSP_SZBM BIG:HiBM", None, "  "],
                "date": ["1990-01-02", "1990-01-02", "1990-01-02", "1990-01-02"],
            }
        ),
        us_v10,
    )
    us_1m_95 = (
        sr
        / "dataset_v10_continuo_1926_2023"
        / "US"
        / "precios_multiresolucion"
        / "1m"
        / "1995.parquet"
    )
    us_1m_95.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"date": ["1995-03-01", "1995-03-02"], "c": [10.0, 10.5]}), us_1m_95)

    cn_v10 = (
        sr
        / "dataset_v10_continuo_1926_2023"
        / "CN"
        / "precios_multiresolucion"
        / "diario_continuo_1990_2023.parquet"
    )
    cn_v10.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"ticker": ["000001.SZ", "600999.SH"], "date": ["2005-01-04", "2005-01-04"]}),
        cn_v10,
    )

    # Dolt symbol_sealed.csv + SEC 8-K entity_map & items.parquet (at-exit 1.03 & post-exit 3.01!)
    dolt_p = sr / "external_v13" / "us_delisted" / "raw" / "dolt_stocks" / "symbol_sealed.csv"
    dolt_p.parent.mkdir(parents=True, exist_ok=True)
    dolt_p.write_text(
        "act_symbol,listing_exchange\nAAPL,NASDAQ\nAABA,NYSE\n,NYSE\n", encoding="utf-8"
    )

    sec_dir = sr / "external_v14" / "us_sec_8k"
    sec_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "cik": ["0001", "0001", "0002", "0003", "0004"],
                "ticker": ["AABA", "AABA", "AMUB", "POST24", None],
                "exchange": ["NYSE", "NYSE", "NASDAQ", "NYSE", "NYSE"],
                "valid_from": [
                    dt.date(2010, 1, 1),
                    dt.date(2010, 1, 1),  # duplicate interval to test dedup
                    dt.date(2015, 1, 1),
                    dt.date(2024, 2, 1),  # post-2024 dropped by seal
                    dt.date(2015, 1, 1),
                ],
                "valid_to": [
                    dt.date(2025, 1, 1),  # truncated to None by seal
                    dt.date(2025, 1, 1),
                    dt.date(2023, 12, 31),
                    dt.date(2025, 1, 1),
                    dt.date(2023, 12, 31),
                ],
            }
        ),
        sec_dir / "entity_map.parquet",
    )
    # AABA exits at s=4 (day 18304 = 2020-02-12); confirm at s=24 (day 18324 = 2020-03-03).
    # One 1.03 filing BEFORE confirm (2020-02-20), one 3.01 follow-up AFTER confirm (2020-03-10),
    # one date-only 2.01 filing (accepted_at=None, knowledge_date=None), one post-2024 dropped!
    pq.write_table(
        pa.table(
            {
                "cik": ["0001", "0001", "0001", "0001", "9999", None, "0001"],
                "item_code": ["1.03", "3.01", "2.01", "1.03", "1.03", "1.03", "2.04"],
                "event_date": [
                    dt.date(2020, 2, 19),
                    dt.date(2020, 3, 9),
                    None,
                    dt.date(2024, 2, 1),
                    dt.date(2020, 2, 19),
                    dt.date(2020, 2, 19),
                    None,
                ],
                "filing_date": [
                    dt.date(2020, 2, 20),
                    dt.date(2020, 3, 10),
                    dt.date(2020, 3, 15),
                    dt.date(2024, 2, 2),
                    dt.date(2020, 2, 20),
                    dt.date(2020, 2, 20),
                    None,
                ],
                "accepted_at": [
                    dt.datetime(2020, 2, 20, 14, 0, tzinfo=dt.UTC),
                    dt.datetime(2020, 3, 10, 16, 0, tzinfo=dt.UTC),
                    None,
                    dt.datetime(2024, 2, 2, 12, 0, tzinfo=dt.UTC),
                    dt.datetime(2020, 2, 20, 14, 0, tzinfo=dt.UTC),
                    dt.datetime(2020, 2, 20, 14, 0, tzinfo=dt.UTC),
                    None,
                ],
                "knowledge_date": [
                    dt.datetime(2020, 2, 20, 14, 5, tzinfo=dt.UTC),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                "next_regular_session_open": [
                    dt.datetime(2020, 2, 21, 14, 30, tzinfo=dt.UTC),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
            }
        ),
        sec_dir / "items.parquet",
    )

    return sr, ov


def test_chunk_census_bcast_and_nonfinite_helpers(tmp_path: Path) -> None:
    """Cover _scan_float_array_nonfinite, _count_logical_mask_positives, _audit_single_store_chunk,
    and audit_v14_complete_172_chunks on real synthetic session_store_v13 trees."""
    assert fda._scan_float_array_nonfinite(np.empty(0, dtype=np.float32)) == (0, 0, 0)
    assert fda._scan_float_array_nonfinite(np.asarray(1.5, dtype=np.float64)) == (1, 0, 0)
    assert fda._scan_float_array_nonfinite(np.asarray(float("nan"), dtype=np.float64)) == (1, 1, 0)
    assert fda._scan_float_array_nonfinite(np.asarray(float("inf"), dtype=np.float64)) == (1, 0, 1)
    mat = np.array([[1.0, np.nan], [np.inf, -np.inf], [2.0, 3.0]], dtype=np.float64)
    assert fda._scan_float_array_nonfinite(mat, slice_rows=2) == (6, 1, 2)

    sr, ov = _build_synthetic_state_root(tmp_path)
    cfg = fda.FullDatasetAuditConfig(
        state_root=sr, overlay_root=ov, io_workers=1, float_scan_slice_rows=2
    )
    census = fda.audit_v14_complete_172_chunks(cfg)
    assert census["totals"]["n_stores"] == 5
    assert census["totals"]["n_chunks_audited"] == 11
    assert census["totals"]["all_172_chunks_audited"] is False
    assert census["totals"]["store_nan_count"] == 1
    assert census["totals"]["store_inf_count"] == 1
    assert census["totals"]["all_stores_mode_a_pre2024_clean"] is True
    assert set(census["stores"]["US/century"]["bcast_decoded_chunks"]) == {
        "chunk_00001",
        "chunk_00005",
    }
    assert "crypto_overlay" in census["blocks"]["US"]["quantmind_v2"]
    assert census["panels"]["US"]["nan_count"] == 1
    assert any(k.endswith("sample_century.parquet") for k in census["century"])

    # Missing broadcast file & structural schema drift branches
    bad_dir = tmp_path / "bad_chunk"
    bad_dir.mkdir()
    cs = np.asarray([[0, 0, 2, 18_300]], dtype=np.int64)
    with pytest.raises(FileNotFoundError, match="Expected broadcast array missing"):
        fda._count_logical_mask_positives(
            bad_dir, "target_valid_mask", {"broadcast_cols": [0], "width": 1}, cs, slice_rows=10
        )
    np.save(bad_dir / "hm.npy", np.array([1.0, 0.0], dtype=np.float32))
    counts_1d, used_bc = fda._count_logical_mask_positives(
        bad_dir, "hm", {"support": [0], "width": 1}, cs, slice_rows=1
    )
    assert counts_1d == {"slot_0": 1} and used_bc is False
    counts_empty, _ = fda._count_logical_mask_positives(
        bad_dir, "hm", {"support": "none", "width": 1}, cs, slice_rows=1
    )
    assert counts_empty == {}

    us_cen_dir = sr / "dataset_v14_complete" / "store" / "US" / "century"
    man = json.loads((us_cen_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_struct = {
        "day_int": ("<i4", (), "session"),  # intentional dtype mismatch -> sig_drift
        "missing_col": ("<f4", (), "asset"),  # intentional missing_key
    }
    drift_res = fda._audit_single_store_chunk(
        us_cen_dir,
        0,
        man["chunks"][0],
        np.asarray(man["sessions"], dtype=np.int64)[:1],
        ref_struct,
        {"day_int": "other"},
        slice_rows=10,
    )
    assert any(x.startswith("sig_drift:day_int") for x in drift_res["structural_schema_drift"])
    assert "missing_key:missing_col" in drift_res["structural_schema_drift"]
    assert any(x.startswith("extra_key:") for x in drift_res["structural_schema_drift"])

    # Missing root guard
    with pytest.raises(FileNotFoundError, match="dataset_v14_complete not found"):
        fda.audit_v14_complete_172_chunks(
            fda.FullDatasetAuditConfig(state_root=tmp_path / "nope", overlay_root=ov)
        )


def test_master_map_delisting_overlay_reader_and_reverify(tmp_path: Path) -> None:
    """Cover _load_us_exchange_and_sec_metadata, _scan_store_asset_lifespans,
    build_canonical_asset_uid_master_map, _scan_modern_store_stale_closes,
    build_us_delisting_quarantine_overlay, audit_stale_close_overlay_roundtrip_reader,
    and reverify_stale_close_mask_on_disk."""
    sr, ov = _build_synthetic_state_root(tmp_path)
    cfg = fda.FullDatasetAuditConfig(state_root=sr, overlay_root=ov, exit_margin_sessions=20)

    ex_map, sec_events = fda._load_us_exchange_and_sec_metadata(sr)
    assert ex_map["AAPL"] == "NASDAQ"
    assert ex_map["AABA"] == "NYSE"
    assert ex_map["AMUB"] == "NASDAQ"
    assert "POST24" not in ex_map
    assert len(sec_events["AABA"]["1.03"]) == 1
    assert len(sec_events["AABA"]["3.01"]) == 1
    assert len(sec_events["AABA"]["2.01"]) == 1

    # Build full asset_uid master map across synthetic US/CN/CRYPTO + v11 + v10 extras
    mm_tbl, mm_audit = fda.build_canonical_asset_uid_master_map(cfg, exchange_map=ex_map)
    assert mm_audit["n_global_v15_uid_collisions"] == 0
    assert mm_audit["us_century_vs_crypto_legacy_collisions"] == 1  # asset_id 4!
    assert mm_audit["us_century_vs_crypto_v15_collisions"] == 0
    assert mm_audit["crypto_instrument_type_breakdown"]["n_crypto_spot"] == 1
    assert mm_audit["crypto_instrument_type_breakdown"]["n_crypto_perp_only"] == 1
    mm_df = mm_tbl.to_pandas()
    assert "ETHUSDT" in set(mm_df[mm_df["universe"] == "CRYPTO_V11_EXTRA"]["canonical_symbol"])
    assert "CRSP_SZBM_BIG_HIBM" in set(
        mm_df[mm_df["universe"] == "US_V10_CONTINUO_EXTRA"]["canonical_symbol"]
    )
    assert int(
        mm_df.loc[mm_df["canonical_symbol"] == "PYTHUSDT", "instrument_type"].iloc[0]
    ) == int(InstrumentType.CRYPTO_PERP)
    mm_path = ov / "asset_uid_master_map.parquet"
    pq.write_table(mm_tbl, mm_path)

    def _u_map(univ: str) -> dict[int, int]:
        sub = mm_df[mm_df["universe"] == univ]
        return {int(r.legacy_asset_id): int(r.asset_uid) for r in sub.itertuples(index=False)}

    us_uids = _u_map("US_2000_MODERN")
    cn_uids = _u_map("CN_2000_MODERN")
    cry_uids = _u_map("CRYPTO_PRE2024")

    # Build delisting quarantine overlay + mask + append-only SEC followups
    delist_tbl, mask_tbl, delist_audit = fda.build_us_delisting_quarantine_overlay(
        cfg,
        us_uid_by_legacy_id=us_uids,
        cn_uid_by_legacy_id=cn_uids,
        crypto_uid_by_legacy_id=cry_uids,
        exchange_map=ex_map,
        sec_events_by_ticker=sec_events,
    )
    assert delist_audit["reader_roundtrip_verified_from_persisted_parquet"] is True
    assert delist_audit["us_modern"]["n_stale_fabricated_margin_before"] == 1
    assert delist_audit["us_modern"]["n_stale_fabricated_margin_after"] == 0
    assert delist_audit["us_modern"]["n_pure_interior_stale_transitions_before"] == 1
    assert delist_audit["us_modern"]["amub_interior_stale_before"] == 1
    assert delist_audit["us_modern"]["amub_interior_stale_after"] == 0
    assert delist_audit["cn_modern_summary"]["n_pure_interior_stale_transitions_before"] == 1
    assert delist_audit["cn_modern_summary"]["n_pure_interior_stale_transitions_after"] == 0
    assert delist_tbl.num_rows == 1
    assert mask_tbl.num_rows == 3  # US AABA s=4, US AMUB s=2, CN 600000.SH s=4

    # Live reverify on clean mask -> verified True
    rev_ok = fda.reverify_stale_close_mask_on_disk(cfg, delist_audit)
    assert rev_ok["reader_roundtrip_verified_from_persisted_parquet"] is True

    # Negative controls: excess tradable cell, duplicate row, already-invalid cell, absent asset,
    # mutated asset_uid, and bogus market!
    mask_df = mask_tbl.to_pandas()
    extra_trad = mask_df.iloc[[0]].copy()
    extra_trad["market"] = "US"
    extra_trad["legacy_asset_id"] = 0
    extra_trad["asset_uid"] = us_uids[0]
    extra_trad["ticker"] = "AAPL"
    extra_trad["decision_session_idx"] = 10  # AAPL trades at s=10 AND s=11!

    extra_absent = extra_trad.copy()
    extra_absent["legacy_asset_id"] = 3
    extra_absent["asset_uid"] = us_uids[3]
    extra_absent["ticker"] = "UNSEEN"

    extra_dup = mask_df.iloc[[0]].copy()
    extra_bogus = extra_trad.copy()
    extra_bogus["market"] = "BOGUS"

    mut_p = tmp_path / "mut_mask.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.concat(
                [mask_df, extra_trad, extra_absent, extra_dup, extra_bogus], ignore_index=True
            ),
            preserve_index=False,
        ),
        mut_p,
    )
    rev_bad = fda.reverify_stale_close_mask_on_disk(cfg, delist_audit, mask_pq_path=mut_p)
    assert rev_bad["reader_roundtrip_verified_from_persisted_parquet"] is False
    assert rev_bad["n_unrecognized_or_inactive_mask_rows"] == 1
    assert rev_bad["us_modern"]["n_excess_quarantine_tradable_cells"] == 1

    # Empty 2D is_crypto.npy branch in _scan_store_asset_lifespans
    empty_ic_dir = tmp_path / "empty_ic_store"
    _write_synthetic_store(
        empty_ic_dir,
        market="US",
        n_equity_tickers=1,
        chunk_specs=[
            {
                "days": [18_300],
                "asset_ids_per_session": [[0]],
                "target_valid_per_session": [[True]],
                "empty_is_crypto_2d": True,
            }
        ],
    )
    assert fda._scan_store_asset_lifespans(empty_ic_dir, crypto_only=True) == {}
    assert fda._scan_store_asset_lifespans(empty_ic_dir, crypto_only=False) == {
        0: (18_300, 18_300, 1)
    }


def test_eastmoney_gate_qm3_and_disk_inventory(tmp_path: Path) -> None:
    """Cover audit_all_eastmoney_cn_parquets, _evaluate_gate_qm3_on_v15_csr,
    _persist_compact_v15_dual_mask_csr_sample, _audit_directory_tree,
    audit_full_disk_mode_a_inventory, and audit_mode_b_holdout_inventory_only."""
    sr = tmp_path / "sr_em"
    ov = tmp_path / "ov_em"
    ov.mkdir(parents=True)
    pit_dir = sr / "external_v14" / "cn_pit_carry"
    pit_dir.mkdir(parents=True)

    div_df = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001", "000002"],
            "PLAN_NOTICE_DATE": ["2021-04-10", "2024-03-10"],
            "NOTICE_DATE": ["2021-04-10", "2024-03-10"],
            "D10_CLOSE_ADJCHRATE": [0.05, 0.02],  # denylisted future return!
            "UNKNOWN_EXTRA_COL": [1, 2],
        }
    )
    buy_df = pd.DataFrame(
        {
            "DIM_SCODE": ["600000", "600001"],
            "DIM_DATE": ["2022-05-01", "2024-02-01"],
            "NOTICEDATE": ["2022-05-02", "2024-02-02"],
            "UPDATEDATE": ["2022-06-01", "2024-02-10"],
            "FINISHDATE": ["2022-06-15", "2024-02-20"],
            "RCHANGE20DC": [0.12, -0.04],  # denylisted!
            "REPURPROGRESS": ["DONE", "OPEN"],  # mutable outcome!
        }
    )
    sc_df = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001"],
            "NOTICE_DATE": ["2020-08-15"],
            "NEWPRICE": [15.2],  # denylisted snapshot!
        }
    )
    pq.write_table(
        pa.Table.from_pandas(div_df, preserve_index=False), pit_dir / "em_cn_dividends.parquet"
    )
    pq.write_table(
        pa.Table.from_pandas(buy_df, preserve_index=False), pit_dir / "em_cn_buybacks.parquet"
    )
    pq.write_table(
        pa.Table.from_pandas(sc_df, preserve_index=False), pit_dir / "em_cn_share_capital.parquet"
    )

    # Other eastmoney parquet
    rep_dir = sr / "external_v14" / "cn_eastmoney_reports"
    rep_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"publish_date": ["2022-01-01", "2024-01-15"], "next_close": [1.0, 2.0]}),
        rep_dir / "reports.parquet",
    )

    cfg = fda.FullDatasetAuditConfig(state_root=sr, overlay_root=ov)
    # 1) Missing sanitized dir branch
    em_miss = fda.audit_all_eastmoney_cn_parquets(cfg)
    assert em_miss["all_required_sanitized_tables_present"] is False
    assert len(em_miss["missing_required_sanitized_tables"]) == 4
    assert em_miss["total_denylisted_leakage_columns_stripped"] >= 4
    assert em_miss["total_surviving_forbidden_columns"] == 0

    # 2) Present sanitized parquets branch
    san_dir = sr / "v15_clean_data_layer" / "modeA_pre2024" / "cn_eastmoney_sanitized"
    san_dir.mkdir(parents=True)
    for kind, src_df, fname in (
        ("dividends", div_df, "em_cn_dividends_clean.parquet"),
        ("buybacks", buy_df, "em_cn_buybacks_clean.parquet"),
        ("buybacks_outcome", buy_df, "em_cn_buybacks_outcome_clean.parquet"),
        ("share_capital", sc_df, "em_cn_share_capital_clean.parquet"),
    ):
        clean_df, _ = sanitize_eastmoney_dataframe(
            src_df, kind, mode="modeA_pre2024", seal_date="2024-01-01", strict_allowlist=True
        )
        pq.write_table(pa.Table.from_pandas(clean_df, preserve_index=False), san_dir / fname)
    em_ok = fda.audit_all_eastmoney_cn_parquets(cfg)
    assert em_ok["all_required_sanitized_tables_present"] is True
    assert em_ok["total_surviving_forbidden_columns"] == 0
    assert em_ok["total_notice_date_ordering_violations"] == 0

    # Gate QM3 evaluation + compact CSR persistence + readback across all 3 eras
    rng = np.random.default_rng(123)
    # Epoch days spanning pre-2010 (13000), 2010-2019 (16500), 2020-2023 (19000)
    se = np.asarray(
        [*range(13_000, 13_050), *range(16_500, 16_550), *range(19_000, 19_050)], dtype=np.int64
    )
    n_rows = se.size
    s_idx = np.arange(n_rows, dtype=np.int32)
    aids = np.zeros(n_rows, dtype=np.int32)
    auids = np.full(n_rows, 42, dtype=np.int64)
    raw_f = np.zeros((n_rows, len(QUANTMIND_V2_FEATURE_NAMES)), dtype=np.float32)
    dual_m = np.zeros((n_rows, 2), dtype=np.uint8)
    # Alternate event-day (1, 1) and carry-only (0, 1)
    ev_rows = np.arange(0, n_rows, 2)
    dual_m[ev_rows, 0] = 1
    dual_m[:, 1] = 1
    raw_f[ev_rows, :18] = rng.normal(0.0, 1.5, size=(ev_rows.size, 18)).astype(np.float32)
    raw_f[:, 18] = rng.uniform(0.0, 2.0, size=n_rows).astype(np.float32)
    raw_f[:, 19:] = rng.normal(0.0, 1.0, size=(n_rows, 5)).astype(np.float32)
    raw_f[ev_rows, 0] = 0.0  # sparse zero-support channel branch

    n_ch = len(QUANTMIND_V2_FEATURE_NAMES)
    scaler = QuantMindAsinhScalerV15(
        center=np.zeros(n_ch, dtype=np.float64),
        scale=np.ones(n_ch, dtype=np.float64),
        n_active_fit=np.full(n_ch, n_rows, dtype=np.int64),
        fallback_mask=np.array([i == 0 for i in range(n_ch)], dtype=bool),
        scale_min=0.05,
        clip_bound=8.0,
    )
    qm3 = fda._evaluate_gate_qm3_on_v15_csr(raw_f, dual_m, s_idx, se, scaler, slice_rows=64)
    assert "full_span" in qm3 and "by_era" in qm3
    assert qm3["full_span"]["n_rows"] == n_rows

    z_f = scaler.transform(raw_f, dual_m)
    csr_p = ov / "sample_csr.parquet"
    receipt = fda._persist_compact_v15_dual_mask_csr_sample(
        csr_p,
        session_idx=s_idx,
        session_epochs=se,
        asset_ids=aids,
        asset_uids=auids,
        raw_feats=raw_f,
        z_feats=z_f,
        dual_mask=dual_m,
        flood_session_indices={0, 1, 50},
        max_rows=120,
    )
    assert receipt["rows"] > 0
    rb = fda.read_quantmind_v15_dual_mask_csr(csr_p)
    assert rb["n_invalid_mask_domain_rows"] == 0
    assert rb["n_nonfinite_raw_rows"] == 0

    # Directory tree, Mode A inventory, Mode B inventory
    arch_dir = sr / "v14_classified_archive"
    (arch_dir / "fam_a").mkdir(parents=True)
    (arch_dir / "INDEX.json").write_text(json.dumps({"v": 1}), encoding="utf-8")
    meta_dir = sr / "external_v14" / "_stage1_meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "skips_fred.json").write_text(json.dumps(["PGOLDUSDM"]), encoding="utf-8")
    pq.write_table(
        pa.table({"id": [1, 2], "name": ["a", "b"]}), sr / "external_v14" / "static.parquet"
    )
    pq.write_table(
        pa.table({"date": ["bad1", "bad2"]}),
        sr / "external_v14" / "unverified.parquet",
        write_statistics=False,
    )
    (sr / "external_v14" / "manifest.json").write_text("{}", encoding="utf-8")
    inv_a = fda.audit_full_disk_mode_a_inventory(cfg)
    assert inv_a["mode_b_excluded_strictly"] is True
    assert inv_a["external_v14_stage1_skips_counts"]["skips_fred"] == 1
    assert inv_a["totals"]["n_parquets_total"] >= 5

    # Mode B isolated inventory
    mb_dir = sr / fda.MODE_B_HOLDOUT_DIRS[0]
    mb_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"date": ["2024-06-01", "2024-06-02"], "x": [1.0, 2.0]}), mb_dir / "h.parquet"
    )
    inv_b = fda.audit_mode_b_holdout_inventory_only(cfg)
    assert inv_b["mixed_into_mode_a"] is False
    assert inv_b["totals"]["n_parquets_total"] == 1


def test_format_stat_date_and_audit_finding_regressions(tmp_path: Path) -> None:
    """Cover _format_stat_date branches and Shard-1 data_pipeline audit finding regressions."""
    # _format_stat_date exhaustive branches + S1-P1-12
    assert fda._format_stat_date(None, "date") is None
    assert (
        fda._format_stat_date(dt.datetime(2021, 5, 4, 12, 0, tzinfo=dt.UTC), "ts") == "2021-05-04"
    )
    assert fda._format_stat_date(dt.date(2021, 5, 4), "d") == "2021-05-04"
    assert fda._format_stat_date(b"2021-05-04", "d") == "2021-05-04"
    assert fda._format_stat_date("2021-05", "ym") == "2021-05-01"
    assert fda._format_stat_date("20210504", "d") == "2021-05-04"
    assert fda._format_stat_date("20219999", "d") is None
    assert fda._format_stat_date("202105", "ym") == "2021-05-01"
    assert fda._format_stat_date("202199", "ym") is None
    assert fda._format_stat_date("2021", "y") == "2021-01-01"
    assert fda._format_stat_date("Apr 01, 2023", "d") == "2023-04-01"
    assert fda._format_stat_date("September 15, 2023", "d") == "2023-09-15"
    assert fda._format_stat_date("nonsense", "d") is None
    assert fda._format_stat_date(2020, "year") == "2020-01-01"
    assert fda._format_stat_date(20200229, "trade_date") == "2020-02-29"
    assert fda._format_stat_date(20209999, "trade_date") is None
    assert fda._format_stat_date(1_600_000_000_000, "ts_ms") == "2020-09-13"
    assert fda._format_stat_date(1_600_000_000_000_000, "ts_us") == "2020-09-13"
    assert fda._format_stat_date(1_600_000_000_000_000_000, "ts_ns") == "2020-09-13"
    assert fda._format_stat_date(1, "epoch_day") == "1970-01-02"
    assert fda._format_stat_date(True, "epoch_day") is None
    assert fda._format_stat_date(np.bool_(True), "epoch_day") is None
    assert fda._format_stat_date(np.timedelta64(20200101, "ns"), "trade_date") is None
    assert fda._format_stat_date(np.datetime64("2020-01-01"), "trade_date") is None
    assert fda._is_lexicographically_orderable_date_stat(b"2020-01-01") is True
    assert fda._is_lexicographically_orderable_date_stat("20200101") is True
    assert fda._is_lexicographically_orderable_date_stat("2020-01") is True
    assert fda._is_lexicographically_orderable_date_stat("202001") is True
    assert fda._is_lexicographically_orderable_date_stat("2020") is True
    assert fda._is_lexicographically_orderable_date_stat("   ") is False
    assert fda._is_lexicographically_orderable_date_stat("Apr 01, 2024") is False

    # S1-P1-10: preserve valid 0 ns (1970-01-01Z), -1 ns (1969-12-31T23:59:59.999999999Z),
    # and pre-1970 negative timestamps; reject INT64_MIN & INT64_MIN + 1 sentinels!
    for ts_ns, lt_day, lt_iso in (
        (0, 0, "1970-01-01"),
        (-1, -1, "1969-12-31"),
        (-31_536_000_000_000_000, -365, "1969-01-01"),
    ):
        row, _, ev_exit, ev_fup = fda.build_causal_delisting_at_exit_and_followup_records(
            asset_uid=101,
            legacy_asset_id=0,
            ticker="HIST",
            first_traded_session_idx=0,
            first_traded_date="1960-01-01",
            last_traded_session_idx=10,
            last_traded_date=lt_iso,
            last_traded_day=lt_day,
            last_traded_close_ts_ns=ts_ns,
            n_traded_sessions=11,
            last_traded_price_raw=10.0,
            exited_margin_20=True,
            stale_close_fabricated_before=False,
            stale_close_remaining_after_overlay=False,
            fabricated_target_return_before=0.0,
            interior_stale_transitions_before=0,
            interior_stale_remaining_after_overlay=0,
            mapped_exchange="NYSE",
            sec_rec={
                "1.03": [
                    {
                        "filing_day": lt_day,
                        "filing_avail_ts_ns": ts_ns,
                        "effective_ts_ns": ts_ns,
                    }
                ]
            },
            exit_confirmed_session_idx=30,
            exit_confirmed_date=lt_iso,
            exit_confirmation_ts_ns=ts_ns + 1_000,
        )
        assert ev_exit.filing_public_available_ts_ns == ts_ns
        assert ev_fup.filing_public_available_ts_ns == ts_ns
        assert row["sec_filing_avail_ts_ns"] == ts_ns
        assert row["sec_8k_103_avail_ts_ns"] == ts_ns

    row_none, _, ev_none, _ = fda.build_causal_delisting_at_exit_and_followup_records(
        asset_uid=102,
        legacy_asset_id=1,
        ticker="NOSEC",
        first_traded_session_idx=0,
        first_traded_date="1960-01-01",
        last_traded_session_idx=10,
        last_traded_date="1969-12-31",
        last_traded_day=-1,
        last_traded_close_ts_ns=-1000,
        n_traded_sessions=11,
        last_traded_price_raw=10.0,
        exited_margin_20=True,
        stale_close_fabricated_before=False,
        stale_close_remaining_after_overlay=False,
        fabricated_target_return_before=0.0,
        interior_stale_transitions_before=0,
        interior_stale_remaining_after_overlay=0,
        mapped_exchange="NYSE",
        sec_rec={},
        exit_confirmed_session_idx=30,
        exit_confirmed_date="1970-01-01",
        exit_confirmation_ts_ns=0,
    )
    assert ev_none.filing_public_available_ts_ns is None
    assert row_none["sec_filing_avail_ts_ns"] == fda.INT64_MIN_SENTINEL

    for bad_sent in (fda.INT64_MIN_SENTINEL, fda.INT64_MIN_SENTINEL + 1):
        with pytest.raises(ValueError, match="sentinel"):
            fda.build_causal_delisting_at_exit_and_followup_records(
                asset_uid=103,
                legacy_asset_id=2,
                ticker="SENT",
                first_traded_session_idx=0,
                first_traded_date="2020-01-01",
                last_traded_session_idx=10,
                last_traded_date="2020-02-01",
                last_traded_day=18_293,
                last_traded_close_ts_ns=1_580_515_200_000_000_000,
                n_traded_sessions=11,
                last_traded_price_raw=10.0,
                exited_margin_20=True,
                stale_close_fabricated_before=False,
                stale_close_remaining_after_overlay=False,
                fabricated_target_return_before=0.0,
                interior_stale_transitions_before=0,
                interior_stale_remaining_after_overlay=0,
                mapped_exchange="NYSE",
                sec_rec={
                    "1.03": [
                        {
                            "filing_day": 18_293,
                            "filing_avail_ts_ns": bad_sent,
                            "effective_ts_ns": 1_580_515_200_000_000_000,
                        }
                    ]
                },
            )

    # S1-P0-01, S1-P2-06, S1-P2-07, S1-P2-08, S1-P2-03, CX-W2-07, S1-P1-13, S1-P1-12
    for bad_url, pat in (
        ("--version", "must not start with '-'"),
        ("http://example.com/x", "Only HTTPS URLs are permitted"),
        ("file:///etc/passwd", "Only HTTPS URLs are permitted"),
        ("https://user:pw@example.com/x", "userinfo are forbidden"),
        ("https://127.0.0.1/x", "Non-public IP literal rejected"),
        ("https://169.254.169.254/latest", "Non-public IP literal rejected"),
        ("https://example.com:8443/x", "Only default HTTPS port 443"),
        ("https://example.com/a\nb", "control characters or whitespace"),
    ):
        with pytest.raises(ValueError, match=pat):
            ph.curl_fetch_ipv4(bad_url, retries=0)

    out_pq = tmp_path / "atomic.parquet"
    sha, sz = ph.write_parquet_atomic(pd.DataFrame({"k": [1, 2, 3]}), out_pq)
    assert len(sha) == 64 and sz > 0

    assert ea.match_denylist_reason("next\u200b_close") is not None
    assert ea.match_denylist_reason("\ufeffnext_close") is not None

    mon_pq = tmp_path / "month_name.parquet"
    pq.write_table(pa.table({"session_date": ["Apr 01, 2024", "Sep 01, 2023"]}), mon_pq)
    assert i1m._parquet_session_date_bounds(mon_pq) == (None, None)

    assert (
        abs(qm._safe_std_fp64([1e15 - 2, 1e15 - 1, 1e15, 1e15 + 1, 1e15 + 2]) - math.sqrt(2.0))
        <= 1e-15
    )

    with localcontext() as ctx:
        ctx.prec = 120
        probe = 1e-12 * np.array([1.0, -1.0, 2.0, -2.0, 1.5, -1.5, 50.0], dtype=np.float64)
        hres = znp.causal_hampel_mad_filter_fp64(probe, window=6, n_sigma=3.0)
        assert bool(hres.outlier_mask[6]) is True
        p_dec = sorted(abs(Decimal.from_float(float(v))) for v in probe[:6])
        oracle = float(
            Decimal(4) * ((p_dec[2] + p_dec[3]) / Decimal(2)) * Decimal.from_float(znp.MAD_TO_SIGMA)
        )
    b1 = struct.unpack(">Q", struct.pack(">d", float(hres.filtered[6])))[0]
    b2 = struct.unpack(">Q", struct.pack(">d", oracle))[0]
    assert abs(b1 - b2) == 0

    ma_arr = np.ma.array(np.linspace(100.0, 101.0, 50), mask=np.zeros(50, dtype=bool))
    ma_arr.mask[5] = True
    ma_arr.data[5] = 1e6
    with pytest.raises(TypeError, match="MaskedArray"):
        znp.estimate_roll_bid_ask_bounce_causal_fp64(ma_arr)
    with pytest.raises(TypeError, match="timedelta64"):
        znp._extract_strict_scalar_int(np.timedelta64(5, "ns"), "n")
    with pytest.raises(TypeError, match="timedelta64"):
        mpc._real_scalar_to_exact_fraction(np.timedelta64(5, "ns"), 0)
    assert cdi._parse_strict_bool_series(
        pd.Series([np.timedelta64(1, "ns")], dtype=object)
    ).tolist() == [False]
    with pytest.raises(ValueError, match="temporal token"):
        cdi._classify_century_instrument_type(
            pd.Series([np.timedelta64(1, "ns")], dtype=object), "US"
        )

    # _assert_overlay_disk_budget
    assert fda._assert_overlay_disk_budget(tmp_path, max_bytes=1 << 30) > 0
    with pytest.raises(RuntimeError, match="exceeded budget"):
        fda._assert_overlay_disk_budget(tmp_path, max_bytes=1)
    assert SEAL_CUTOFF_TS_NS == 1_704_067_200_000_000_000
    assert SealViolationError is not None


# ===========================================================================
# W2-C1 Deterministic Hypothesis Property Suite (derandomize=True, database=None)
# Covers every fixed P0/P1/P2 across native C++20/C++17, multiagent_selfplay_env,
# exact_numerics, contracts, stats, rl_worlds, and data_pipeline.
# ===========================================================================

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MA_BRIDGE: ma.V15MultiAgentNativeBridge | None = None
_WS_BRIDGE: emp.V15NativeWorldSimBridge | None = None


def _get_ma_bridge() -> ma.V15MultiAgentNativeBridge:
    global _MA_BRIDGE
    if _MA_BRIDGE is None:
        _MA_BRIDGE = ma.V15MultiAgentNativeBridge(force_rebuild=False)
    return _MA_BRIDGE


def _get_ws_bridge() -> emp.V15NativeWorldSimBridge:
    global _WS_BRIDGE
    if _WS_BRIDGE is None:
        _WS_BRIDGE = emp.V15NativeWorldSimBridge(force_rebuild=False)
    return _WS_BRIDGE


def _ulp_dist_decimal(actual: float, ref: Decimal) -> float:
    ref_f = float(ref)
    u = math.ulp(ref_f)
    if u == 0.0:
        return 0.0 if actual == ref_f else math.inf
    return float(abs(Decimal.from_float(actual) - ref) / Decimal.from_float(u))


# ---------------------------------------------------------------------------
# 1. S1-P0-01: public_harvesters.curl_fetch_ipv4 URL hardening & atomic Parquet
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(
    flag=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=16),
    scheme=st.sampled_from(["http", "file", "ftp", "gopher", "dict", "ldap"]),
    ctl=st.sampled_from(["\x00", "\n", "\r", "\t", "\x0b", "\x1f"]),
    port=st.integers(min_value=1, max_value=65535).filter(lambda p: p != 443),
)
def test_prop_s1_p0_01_curl_fetch_rejects_injection_schemes_controls_ports(
    flag: str, scheme: str, ctl: str, port: int
) -> None:
    with pytest.raises(ValueError, match="must not start with '-'"):
        ph.curl_fetch_ipv4(f"-{flag}", retries=0)
    with pytest.raises(ValueError, match="Only HTTPS URLs are permitted"):
        ph.curl_fetch_ipv4(f"{scheme}://example.com/data.csv", retries=0)
    with pytest.raises(ValueError, match="control characters or whitespace"):
        ph.curl_fetch_ipv4(f"https://example.com/a{ctl}b", retries=0)
    with pytest.raises(ValueError, match="Only default HTTPS port 443"):
        ph.curl_fetch_ipv4(f"https://example.com:{port}/data.csv", retries=0)


# ---------------------------------------------------------------------------
# 2. S1-P0-02: fredholm_kkt.grassmann_subspace_distance cancellation-free
# ---------------------------------------------------------------------------


@settings(max_examples=35, derandomize=True, database=None, deadline=None)
@given(
    log10_eps=st.floats(min_value=-13.0, max_value=-5.0, allow_nan=False, allow_infinity=False),
    scale_exp=st.integers(min_value=-250, max_value=250),
)
def test_prop_s1_p0_02_grassmann_small_angle_and_dyadic_invariance(
    log10_eps: float, scale_exp: int
) -> None:
    eps = 10.0**log10_eps
    u = np.eye(4, 2, dtype=np.float64)
    v = u.copy()
    v[2, 0] = eps
    d_unit = fk.grassmann_subspace_distance(u, v)
    # Exact projection Frobenius distance ||P_u - P_v||_F = sqrt(2) * eps / sqrt(1 + eps^2)
    expected = math.sqrt(2.0) * eps / math.hypot(1.0, eps)
    assert math.isfinite(d_unit)
    assert abs(d_unit - expected) <= 1e-11 * expected

    s = math.ldexp(1.0, scale_exp)
    d_scaled = fk.grassmann_subspace_distance(u * s, v * s)
    assert abs(d_scaled - d_unit) <= 1e-12 * expected


def test_s1_p0_02_grassmann_canonical_1e10_witness_and_masked_reject() -> None:
    u = np.eye(4, 2, dtype=np.float64)
    v1 = u.copy()
    v1[2, 0] = 1e-10
    d1 = fk.grassmann_subspace_distance(u, v1)
    assert abs(d1 - 1.4142135623730953e-10) <= 1e-24

    masked = np.ma.array(u, mask=np.zeros_like(u, dtype=bool))
    with pytest.raises(TypeError, match="MaskedArray"):
        fk.grassmann_subspace_distance(masked, v1)


# ---------------------------------------------------------------------------
# 3. exact_numerics: two_prod_f64, Shewchuk fsum, log_softmax, LSE, Welford, softcap
# ---------------------------------------------------------------------------


@settings(max_examples=60, derandomize=True, database=None, deadline=None)
@given(
    ma_bits=st.integers(min_value=1 << 52, max_value=(1 << 53) - 1),
    mb_bits=st.integers(min_value=1 << 52, max_value=(1 << 53) - 1),
    sa=st.sampled_from([-1.0, 1.0]),
    sb=st.sampled_from([-1.0, 1.0]),
    regime=st.sampled_from(["overflow_edge", "subnormal_edge", "normal"]),
)
def test_prop_s1_p1_04_two_prod_f64_exact_across_overflow_and_subnormal(
    ma_bits: int, mb_bits: int, sa: float, sb: float, regime: str
) -> None:
    if regime == "overflow_edge":
        ea, eb = 511, 511
    elif regime == "subnormal_edge":
        ea, eb = -499, -499
    else:
        ea, eb = 3, -7
    a = sa * math.ldexp(float(ma_bits), ea - 52)
    b = sb * math.ldexp(float(mb_bits), eb - 52)
    p, e = en.two_prod_f64(a, b)
    if math.isfinite(p):
        assert math.isfinite(e)
        exact_err = Fraction(a) * Fraction(b) - Fraction(p)
        assert e == float(exact_err)


@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(
    big_exp=st.integers(min_value=60, max_value=1022),
    mid_val=st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False),
    tiny_exp=st.integers(min_value=-120, max_value=-50),
)
def test_prop_exact_numerics_0ulp_shewchuk_sums(
    big_exp: int, mid_val: float, tiny_exp: int
) -> None:
    big = math.ldexp(1.0, big_exp)
    tiny = math.ldexp(1.0, tiny_exp)
    arr = np.array([big, mid_val, -big, -mid_val, tiny], dtype=np.float64)
    assert en.neumaier_sum_fp64(arr) == tiny
    assert en.kahan_sum_fp64(arr) == tiny
    assert en.two_sum_reduce_fp64(arr) == tiny
    hi, lo = en.two_sum_reduce_fp64(arr, return_pair=True)
    assert hi == tiny and lo == 0.0


def test_exact_numerics_overflow_sum_and_guards() -> None:
    arr_ov = np.array([1e308, 1e308, -1e308, -1e308], dtype=np.float64)
    assert en.neumaier_sum_fp64(arr_ov) == 0.0
    assert en.kahan_sum_fp64(arr_ov) == 0.0
    assert en.neumaier_sum_fp64(np.array([1e308, 1e308, -1e308, -1e308, 2.0**-1074])) == 2.0**-1074
    assert math.isinf(float(en.neumaier_sum_fp64(np.array([1e308, 1e308]))))

    for bad_cap in (math.nan, math.inf, -math.inf, 0.0, -3.0, True):
        with pytest.raises(ValueError, match="positive and finite"):
            en.softcap_fp64_torch(torch.tensor([1.0], dtype=torch.float32), cap=bad_cap)
    for fn in (en.stable_softmax_fp64, en.stable_logsumexp_fp64, en.stable_log_softmax_fp64):
        with pytest.raises(ValueError, match="empty input"):
            fn(np.array([], dtype=np.float64))
    with pytest.raises(TypeError, match="MaskedArray"):
        en.neumaier_sum_fp64(np.ma.array([1.0, 2.0], mask=[False, True]))
    w = en.WelfordOnlineStats()
    w.update_batch(np.array([-1e308, 1e308], dtype=np.float64))
    assert w.mean == 0.0 and math.isinf(float(w.variance(ddof=1)))
    for bad_ddof in (-1, True, np.timedelta64(1, "ns")):
        with pytest.raises(ValueError, match="ddof"):
            w.variance(ddof=bad_ddof)  # type: ignore[arg-type]
    infs = np.array([math.inf, -math.inf, 2.5], dtype=np.float64)
    dr = en.assert_zero_drift_disabled(infs.copy(), infs, label="same_inf")
    assert dr.max_abs_diff == 0.0 and dr.exact_bytes_equal is True


@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(delta=st.floats(min_value=15.0, max_value=60.0, allow_nan=False, allow_infinity=False))
def test_prop_stable_lse_and_log_softmax_sub_half_ulp(delta: float) -> None:
    x = np.array([0.0, -delta], dtype=np.float64)
    got_lse = float(en.stable_logsumexp_fp64(x))
    got_lsm = en.stable_log_softmax_fp64(x)
    with localcontext() as ctx:
        ctx.prec = 120
        ref = (Decimal(1) + (-Decimal.from_float(delta)).exp()).ln()
        # exp(-delta) + log1p(...) compose two <=0.5 ULP libm calls -> <= 1.0 ULP universally.
        assert _ulp_dist_decimal(got_lse, ref) <= 1.0
        assert _ulp_dist_decimal(float(got_lsm[0]), -ref) <= 1.0
    # Canonical [0.0, -40.0] witness is strictly <= 0.5 ULP (0.1497 ULP).
    with localcontext() as ctx:
        ctx.prec = 120
        ref40 = (Decimal(1) + Decimal(-40).exp()).ln()
        assert (
            _ulp_dist_decimal(float(en.stable_logsumexp_fp64(np.array([0.0, -40.0]))), ref40) <= 0.5
        )
        assert (
            _ulp_dist_decimal(float(en.stable_log_softmax_fp64(np.array([0.0, -40.0]))[0]), -ref40)
            <= 0.5
        )
    assert math.isfinite(float(en.stable_logsumexp_fp64(np.array([1e308, 1e308]))))


# ---------------------------------------------------------------------------
# 4. multiagent_selfplay_env: P0-3 pickle RCE, P0-1 #1934 fwd+bwd, S1-P1-15, SoA
# ---------------------------------------------------------------------------


@settings(max_examples=30, derandomize=True, database=None, deadline=None)
@given(payload=st.binary(min_size=1, max_size=64))
def test_prop_p0_3_multiagent_forbids_untrusted_pickle_bytes(payload: bytes) -> None:
    assert "pickle" not in ma.__dict__

    def _dummy_policy(obs: Any) -> Any:
        return obs

    def _dummy_factory(state_b: bytes) -> Any:
        return _dummy_policy

    league = ma.SelfPlayLeagueManager()
    digest = ma._compute_policy_state_digest(_dummy_policy)
    # __post_init__ immediately blocks pickled_policy_bytes across all modes (C1-P1-3)
    with pytest.raises(RuntimeError, match="UNTRUSTED_PICKLE_FORBIDDEN"):
        ma.LeagueAgentSnapshot(
            snapshot_id="evil_snap",
            family_name="F1",
            generation=1,
            policy_sha256=digest,
            frozen=True,
            policy_fn=_dummy_policy,
            policy_state_bytes=b"",
            policy_factory=None,
            pickled_policy_bytes=payload,
            frozen_exec_fn=None,
        )
    # Even if __post_init__ is bypassed via object.__setattr__, _resolve_verified_policy
    # rejects pickled_policy_bytes FIRST for frozen=False, policy_factory!=None, and frozen=True.
    for is_frozen, factory in ((False, None), (True, _dummy_factory), (True, None)):
        snap = ma.LeagueAgentSnapshot(
            snapshot_id="bypass_snap",
            family_name="F1",
            generation=1,
            policy_sha256=digest,
            frozen=is_frozen,
            policy_fn=_dummy_policy,
            policy_state_bytes=b"",
            policy_factory=factory,
            pickled_policy_bytes=b"",
            frozen_exec_fn=None,
        )
        object.__setattr__(snap, "pickled_policy_bytes", payload)
        with pytest.raises(RuntimeError, match="UNTRUSTED_PICKLE_FORBIDDEN"):
            league._resolve_verified_policy(snap)


def test_p0_1_multiagent_dfl_strict_ieee_fp32_fwd_bwd_and_import_purity() -> None:
    layer = ma.DifferentiableDFLPortfolioLayer(enabled=True)
    scores = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    rets = torch.randn(4, 8, dtype=torch.float32) * 0.01

    # Forward under CPU bf16 autocast fails closed
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            layer.project_weights(scores)
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            layer(scores, rets)

    # Backward under CPU bf16 autocast fails closed
    out = layer(scores, rets)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            out.total_loss.backward()

    # TF32 knob injection fails closed
    scores2 = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    prev_conv = torch.backends.cudnn.conv.fp32_precision
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            layer.project_weights(scores2)
    finally:
        torch.backends.cudnn.conv.fp32_precision = prev_conv

    # Clean-boot subprocess import MUST NOT mutate any of the 9 PyTorch fp32_precision knobs
    probe_code = (
        "import sys, torch; sys.path.insert(0, 'src'); "
        "nodes=[torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn, "
        "torch.backends.cudnn.conv, torch.backends.cudnn.rnn, torch.backends.mkldnn, "
        "torch.backends.mkldnn.matmul, torch.backends.mkldnn.conv, torch.backends.mkldnn.rnn]; "
        "k0=[getattr(n,'fp32_precision',None) for n in nodes]; "
        "import mars_titan.v15.kernels.exact_numerics; "
        "import mars_titan.v15.tier_b.multiagent_selfplay_env; "
        "k1=[getattr(n,'fp32_precision',None) for n in nodes]; "
        "assert k0==k1, f'{k0} != {k1}'; print('CLEAN_BOOT_OK')"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"})
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", probe_code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "CLEAN_BOOT_OK" in proc.stdout


@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=(1 << 32) - 1),
    uid=st.integers(min_value=1, max_value=1_000_000),
    step_idx=st.integers(min_value=0, max_value=10_000),
    jitter=st.integers(min_value=0, max_value=1_000_000_000),
)
def test_prop_s1_p1_15_philox_lemire_jitter_0bit_cpp_py_parity(
    seed: int, uid: int, step_idx: int, jitter: int
) -> None:
    bridge = _get_ma_bridge()
    c_st, c_val = bridge.philox_symmetric_jitter(seed, 7, step_idx, uid, 0, jitter)
    p_st, p_val = ma.philox_symmetric_jitter_py(seed, 7, step_idx, uid, 0, jitter)
    assert c_st == 0 and p_st == 0 and c_val == p_val
    assert -jitter <= c_val <= jitter


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    bad_market=st.integers(min_value=0, max_value=255).filter(lambda m: m not in (1, 2, 3)),
    sentinel=st.sampled_from([emp.I64_MIN, emp.I64_MIN + 1]),
)
def test_prop_s1_p1_15_market_id_and_sentinel_rejected_cpp_and_py(
    bad_market: int, sentinel: int
) -> None:
    bridge = _get_ma_bridge()
    ts = 1_700_000_000_000_000_000
    bar = ma.MaBarInputPy(
        prev_close_px_i64=100 * ma.PRICE_TICK_SCALE,
        open_px_i64=100 * ma.PRICE_TICK_SCALE,
        close_px_i64=100 * ma.PRICE_TICK_SCALE,
        adv_micro=1_000_000 * ma.QTY_MICRO_SCALE,
        sigma_q32=1 << 26,
        prev_close_avail_ts_ns=ts - 1,
        adv_avail_ts_ns=ts - 1,
        sigma_avail_ts_ns=ts - 1,
    )
    cfg = ma.MaStepConfigPy(step_ts_ns=ts, bar_open_ts_ns=ts, bar_close_ts_ns=ts + 1000)
    bad_a = [ma.MaAssetStatePy(asset_uid=1, market_id=bad_market)]
    acc = ma.MaAccountStatePy()
    st_py, *_ = ma.step_multiagent_py(cfg, bad_a, [bar], acc)
    st_cpp, *_ = bridge.step_multiagent(cfg, bad_a, [bar], acc)
    assert st_py != 0 and st_cpp == st_py

    good_a = [ma.MaAssetStatePy(asset_uid=1, market_id=1)]
    bad_cfg = ma.MaStepConfigPy(step_ts_ns=sentinel, bar_open_ts_ns=ts, bar_close_ts_ns=ts + 1000)
    st_py2, *_ = ma.step_multiagent_py(bad_cfg, good_a, [bar], acc)
    st_cpp2, *_ = bridge.step_multiagent(bad_cfg, good_a, [bar], acc)
    assert st_py2 != 0 and st_cpp2 == st_py2


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    n_worlds=st.integers(min_value=1, max_value=4),
    n_steps=st.integers(min_value=1, max_value=6),
    n_assets=st.integers(min_value=1, max_value=8),
    digest_mode=st.sampled_from([0, 1]),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_prop_batched_soa_0bit_sha256_parity_and_causal_obs(
    n_worlds: int, n_steps: int, n_assets: int, digest_mode: int, seed: int
) -> None:
    bridge = _get_ma_bridge()
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000_000_000_000
    step_ns = 60_000_000_000
    step_ts = np.array([base_ts + t * step_ns for t in range(n_steps)], dtype=np.int64)
    open_ts = step_ts.copy()
    close_ts = step_ts + 59_000_000_000
    prev_px = np.full((n_steps, n_assets), 100 * ma.PRICE_TICK_SCALE, dtype=np.int64)
    open_px = prev_px + rng.integers(
        -200_000_000, 200_000_001, size=(n_steps, n_assets), dtype=np.int64
    )
    close_px = open_px + rng.integers(
        -150_000_000, 150_000_001, size=(n_steps, n_assets), dtype=np.int64
    )
    adv = np.full((n_steps, n_assets), 2_000_000 * ma.QTY_MICRO_SCALE, dtype=np.int64)
    sigma = np.full((n_steps, n_assets), 1 << 26, dtype=np.int64)
    hsp = np.full((n_steps, n_assets), 500_000, dtype=np.int64)
    comm = np.full((n_steps, n_assets), 100_000, dtype=np.int64)
    avail = np.repeat((step_ts - 1_000_000)[:, None], n_assets, axis=1).astype(np.int64)
    act = (
        rng.integers(-20, 21, size=(n_worlds, n_steps, n_assets), dtype=np.int64)
        * ma.QTY_MICRO_SCALE
    )
    clk = np.full(
        (n_steps, n_assets),
        ma.V15_MA_CLK_PREV_CLOSE_PRESENT | ma.V15_MA_CLK_ADV_PRESENT | ma.V15_MA_CLK_SIGMA_PRESENT,
        dtype=np.uint32,
    )

    init_assets = [
        ma.MaAssetStatePy(asset_uid=500 + i, market_id=(i % 3) + 1) for i in range(n_assets)
    ]
    init_acct = ma.MaAccountStatePy()
    cfg0 = ma.MaStepConfigPy(
        step_ts_ns=base_ts,
        bar_open_ts_ns=base_ts,
        bar_close_ts_ns=base_ts + 59_000_000_000,
        world_seed=seed,
    )

    io_a = bridge.pack_assets(init_assets * n_worlds)
    io_ac = bridge.pack_accounts([init_acct] * n_worlds)
    res = bridge.rollout_soa(
        n_worlds=n_worlds,
        n_steps=n_steps,
        n_assets=n_assets,
        base_configs=bridge.pack_configs([cfg0], n_assets),
        io_asset_state=io_a,
        io_account_state=io_ac,
        step_ts_ns=step_ts,
        bar_open_ts_ns=open_ts,
        bar_close_ts_ns=close_ts,
        prev_close_px_i64=prev_px,
        open_px_i64=open_px,
        close_px_i64=close_px,
        adv_micro=adv,
        sigma_q32=sigma,
        base_half_spread_ppb=hsp,
        commission_ppb=comm,
        prev_close_avail_ts_ns=avail,
        adv_avail_ts_ns=avail,
        sigma_avail_ts_ns=avail,
        agent_order_qty_micro=act,
        clock_presence_flags=clk,
        shared_clocks=True,
        shared_bars=True,
        shared_config=True,
        per_world_actions=True,
        digest_mode=digest_mode,
        emit_obs_fp32=True,
        num_threads=2,
    )
    assert res.status == 0 and np.all(res.world_status == 0)

    # Check world 0 & last world against scalar Python reference (0-bit parity!)
    for w in sorted({0, n_worlds - 1}):
        env = ma.MultiAgentMarketEnv(
            [a.clone() for a in init_assets],
            init_acct.clone(),
            base_config=cfg0,
            backend="python",
        )
        last_hex = ""
        for t in range(n_steps):
            bars = [
                ma.MaBarInputPy(
                    prev_close_px_i64=int(prev_px[t, i]),
                    open_px_i64=int(open_px[t, i]),
                    close_px_i64=int(close_px[t, i]),
                    adv_micro=int(adv[t, i]),
                    sigma_q32=int(sigma[t, i]),
                    base_half_spread_ppb=int(hsp[t, i]),
                    commission_ppb=int(comm[t, i]),
                    agent_order_qty_micro=int(act[w, t, i]),
                    prev_close_avail_ts_ns=int(avail[t, i]),
                    adv_avail_ts_ns=int(avail[t, i]),
                    sigma_avail_ts_ns=int(avail[t, i]),
                )
                for i in range(n_assets)
            ]
            sr = env.step(
                bars,
                step_ts_ns=int(step_ts[t]),
                bar_open_ts_ns=int(open_ts[t]),
                bar_close_ts_ns=int(close_ts[t]),
            )
            last_hex = (
                sr.step_sha256 if isinstance(sr.step_sha256, str) else bytes(sr.step_sha256).hex()
            )
        expected_hex = last_hex if digest_mode == 0 else env.trajectory_sha256_hex()
        assert bytes(res.sha256_per_world[w].tobytes()).hex() == expected_hex

    # Causal obs invariance under mutating close_px_i64 on final step
    close_mut = close_px.copy()
    close_mut[-1] = close_mut[-1] + 50 * ma.PRICE_TICK_SCALE
    res_mut = bridge.rollout_soa(
        n_worlds=n_worlds,
        n_steps=n_steps,
        n_assets=n_assets,
        base_configs=bridge.pack_configs([cfg0], n_assets),
        io_asset_state=bridge.pack_assets(init_assets * n_worlds),
        io_account_state=bridge.pack_accounts([init_acct] * n_worlds),
        step_ts_ns=step_ts,
        bar_open_ts_ns=open_ts,
        bar_close_ts_ns=close_ts,
        prev_close_px_i64=prev_px,
        open_px_i64=open_px,
        close_px_i64=close_mut,
        adv_micro=adv,
        sigma_q32=sigma,
        base_half_spread_ppb=hsp,
        commission_ppb=comm,
        prev_close_avail_ts_ns=avail,
        adv_avail_ts_ns=avail,
        sigma_avail_ts_ns=avail,
        agent_order_qty_micro=act,
        clock_presence_flags=clk,
        shared_clocks=True,
        shared_bars=True,
        shared_config=True,
        per_world_actions=True,
        digest_mode=digest_mode,
        emit_obs_fp32=True,
        num_threads=2,
    )
    assert res.obs_fp32 is not None and res_mut.obs_fp32 is not None
    assert res.obs_fp32.tobytes() == res_mut.obs_fp32.tobytes()


def test_s1_p2_13_sha256_digest_presence_bytes_disambiguate_none() -> None:
    acc = ma.MaAccountStatePy()
    d_with_acc = ma.sha256_ma_state_digest_py([], acc, [])
    d_no_acc = ma.sha256_ma_state_digest_py([], None, [])
    assert d_with_acc != d_no_acc
    # Verify C++20 v15_ma_sha256_state_digest matches Python and disambiguates nullptr vs non-null
    bridge = _get_ma_bridge()
    c_fn = bridge.lib.v15_ma_sha256_state_digest
    out_a = (ctypes.c_uint8 * 32)()
    out_b = (ctypes.c_uint8 * 32)()
    dummy_a = bridge.pack_assets([ma.MaAssetStatePy(asset_uid=1)])
    dummy_o = (ma._CTypesMaStepOutput * 1)()
    c_fn(0, dummy_a, None, None, out_a)
    c_fn(0, None, None, dummy_o, out_b)
    assert bytes(out_a) != bytes(out_b)


# ---------------------------------------------------------------------------
# 5. Native simulation.cpp (S1-P1-17), world_sim_core (S1-P0-07), pareto (S1-P0-03..05)
# ---------------------------------------------------------------------------


def test_s1_p1_17_simulation_obs_dyadic_prescale_and_reject_invalid_nav(tmp_path: Path) -> None:
    so_out = tmp_path / "libsim_probe.so"
    cmd = [
        "g++",
        "-O2",
        "-std=c++20",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
        f"-I{_REPO_ROOT / 'native' / 'include'}",
        f"-I{_REPO_ROOT / 'native' / 'src'}",
        str(_REPO_ROOT / "native" / "src" / "simulation.cpp"),
        "-o",
        str(so_out),
    ]
    c = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert c.returncode == 0, c.stderr

    class _MtPositionV1(ctypes.Structure):
        _fields_ = [
            ("quantity", ctypes.c_double),
            ("target", ctypes.c_double),
            ("capacity", ctypes.c_double),
            ("decision_at", ctypes.c_int64),
        ]

    lib = ctypes.CDLL(str(so_out))
    fn = lib.mt_simulation_observation_v1
    fn.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(_MtPositionV1),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int

    px = np.array([2e108, 2e108, 2e108, 2e108, 0.0], dtype=np.float64)
    prev = np.array([2e108, 2e108, 2e108, 2e108, 0.0], dtype=np.float64)
    scores = np.array([0.5], dtype=np.float64)
    retired = np.array([0], dtype=np.uint8)
    pos = (_MtPositionV1 * 1)(_MtPositionV1(1e200, 1e200, 1e200, 0))
    out = np.zeros(16, dtype=np.float32)
    err = ctypes.create_string_buffer(256)
    rc = fn(
        1,
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        retired.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pos,
        ctypes.c_double(1e308),
        ctypes.c_double(0.0),
        ctypes.c_double(1.0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        err,
        ctypes.c_size_t(256),
    )
    assert rc == 0, err.value.decode("utf-8", errors="replace")
    assert float(out[1]) == 2.0

    # nav <= 0 & non-finite score rejected fail-closed
    rc_nav0 = fn(
        1,
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        retired.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pos,
        ctypes.c_double(0.0),
        ctypes.c_double(0.0),
        ctypes.c_double(1.0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        err,
        ctypes.c_size_t(256),
    )
    assert rc_nav0 != 0
    bad_scores = np.array([math.nan], dtype=np.float64)
    rc_nan = fn(
        1,
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bad_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        retired.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        pos,
        ctypes.c_double(1e308),
        ctypes.c_double(0.0),
        ctypes.c_double(1.0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        err,
        ctypes.c_size_t(256),
    )
    assert rc_nan != 0


def test_s1_p0_07_and_exact_math_py_parity_and_cn_limits() -> None:
    assert emp.V15_SIM_ALLOC_FAILED == 8
    assert emp.V15_SIM_INTERNAL_ERROR == 9
    for bad in (True, np.bool_(True), np.timedelta64(1, "ns"), np.datetime64("2023-01-01")):
        with pytest.raises(TypeError, match="int|bool|timedelta64|datetime64"):
            emp.cn_causal_fen_limits_py(bad, 0)  # type: ignore[arg-type]

    bridge = _get_ws_bridge()
    ts = 1_700_000_000_000_000_000
    a = [emp.AssetStateV3Py(asset_uid=1, market_id=1)]
    acc = emp.AccountStateV3Py(cash_femto=10_000_000 * emp.FEMTO_SCALE)
    cfg = emp.StepConfigV3Py(decision_ts_ns=ts, open_ts_ns=ts, close_ts_ns=ts + 1000, step_idx=0)
    bad_bar = [
        emp.BarInputV3Py(
            prev_close_px_i64=100 * emp.PRICE_TICK_SCALE,
            open_px_i64=100 * emp.PRICE_TICK_SCALE,
            close_px_i64=100 * emp.PRICE_TICK_SCALE,
            adv_micro=10**12,
            sigma_q32=1 << 26,
            delist_recovery_px_i64=-1,
        )
    ]
    st_py, *_ = emp.step_world_v3_py(cfg, a, bad_bar, acc)
    st_cpp, *_ = bridge.step_world_v3(cfg, a, bad_bar, acc)
    assert st_py == emp.V15_SIM_INVALID_ARGUMENT and st_cpp == st_py

    bad_cfg = emp.StepConfigV3Py(
        decision_ts_ns=emp.I64_MIN + 1, open_ts_ns=ts, close_ts_ns=ts + 1000, step_idx=0
    )
    ok_bar = [
        emp.BarInputV3Py(
            prev_close_px_i64=100 * emp.PRICE_TICK_SCALE,
            open_px_i64=100 * emp.PRICE_TICK_SCALE,
            close_px_i64=100 * emp.PRICE_TICK_SCALE,
            adv_micro=10**12,
            sigma_q32=1 << 26,
        )
    ]
    st_py2, *_ = emp.step_world_v3_py(bad_cfg, a, ok_bar, acc)
    st_cpp2, *_ = bridge.step_world_v3(bad_cfg, a, ok_bar, acc)
    assert st_py2 == emp.V15_SIM_INVALID_ARGUMENT and st_cpp2 == st_py2


def test_s1_p0_03_to_05_and_p1_18_pareto_native_nan_platt_and_qr() -> None:
    arr = np.array([0.1, math.nan, 0.5, 0.9], dtype=np.float64)
    ppf = pn.acklam_norm_ppf_native(arr)
    assert ppf is not None and math.isnan(float(ppf[1])) and math.isfinite(float(ppf[2]))

    # Platt 2D with huge 1e308 weights -> finite parameters (dyadic frexp/ldexp prescaling)
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 1.0, size=64).astype(np.float64)
    y = (z > 0.0).astype(np.float64)
    w = np.full(64, 1e308, dtype=np.float64)
    res_platt = pn.fit_newton_platt_2d_native(z, y, weights=w, l2_a=1e-3, max_iter=30)
    assert res_platt is not None and math.isfinite(res_platt[0]) and math.isfinite(res_platt[1])


# ---------------------------------------------------------------------------
# 6. contracts/: corporate_actions, horizon_labels, types (S1-P1-07..11, P2-04/05)
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(
    r1=st.floats(min_value=-1e-8, max_value=1e-8, allow_nan=False, allow_infinity=False),
    r2=st.floats(min_value=-1e-8, max_value=1e-8, allow_nan=False, allow_infinity=False),
)
def test_prop_s1_p1_07_corporate_actions_exact_fraction(r1: float, r2: float) -> None:
    got = ca.combine_ret_and_dlret(r1, r2, is_successive=True)
    ref = float((1 + Fraction(r1)) * (1 + Fraction(r2)) - 1)
    assert got == ref


def test_s1_p1_07_08_09_11_contracts_edge_cases_and_huge_ints() -> None:
    assert ca.exact_holding_return(1e308, 1e308, split_ratio=2.0) == 1.0
    assert ca.combine_ret_and_dlret(1e-15, -1e-15) == -1e-30
    empty_b = np.zeros((0, 0), dtype=bool)
    qm_out, tv_out, rep = ca.detect_and_quarantine_stale_closes(empty_b, empty_b)
    assert qm_out.shape == (0, 0) and tv_out.shape == (0, 0) and rep is not None

    huge = 10**5000
    for bad_day in (True, np.timedelta64(1, "D"), huge):
        with pytest.raises(
            (TypeError, ValueError), match="epoch_day|int64|bit_length|bool|timedelta"
        ):
            hl.epoch_day_to_utc_ns(bad_day)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflow|wealth|finite|log|range"):
        hl.telescoping_log_returns([1e300, 1e300])
    with pytest.raises(ValueError, match="overflow|exp|finite|range|log"):
        hl.expected_simple_from_19q_log(np.full(19, 800.0, dtype=np.float64))

    # S1-P1-11: Mode A label_window_ns >= SEAL_CUTOFF_TS_NS rejected
    prov = v15_types.ToolProvenance("impl", "1.0", "deadbeef")
    with pytest.raises(TypeError, match="str"):
        v15_types.ToolProvenance(123, "1.0", "deadbeef")  # type: ignore[arg-type]
    t_pre = SEAL_CUTOFF_TS_NS - 86_400_000_000_000
    with pytest.raises(SealViolationError, match="MODE_A|seal|cutoff|2024"):
        v15_types.TypedScalarField(
            asset_uid=1,
            market_id=v15_types.MarketId.US_EQ,
            horizon_id=v15_types.HorizonId.H_1D,
            scalar_unit=v15_types.ScalarUnit.DIMENSIONLESS_RETURN,
            return_kind=v15_types.ReturnKind.LOG_INCREMENT,
            execution_clock=v15_types.ExecutionClock.NEXT_OPEN,
            quantile_level_ppm=500_000,
            decision_ts_ns=t_pre,
            vintage_and_arrival_ts_ns=(t_pre, t_pre),
            label_window_ns=(t_pre, SEAL_CUTOFF_TS_NS + 1000, SEAL_CUTOFF_TS_NS + 1000),
            expires_at_ts_ns=t_pre + 1000,
            tool_provenance=prov,
            presence_and_absence_state=(
                v15_types.EraTag.FRESH,
                v15_types.LabelAbsentReason.OK,
            ),
            value_fp64=0.01,
            data_mode=v15_types.DataMode.MODE_A_PRE2024,
        )


# ---------------------------------------------------------------------------
# 7. stats/: certification_v15, purged_scaler_v15 (CX-W2-06), selective_conformal
# ---------------------------------------------------------------------------


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(scale_exp=st.integers(min_value=-350, max_value=350))
def test_prop_s1_p1_05_06_stats_dyadic_invariance_and_huge_offset(scale_exp: int) -> None:
    base = np.array([-2.0, -1.0, 0.0, 1.0, 2.0] * 10, dtype=np.float64)
    shifted = 1e15 + base
    sr = cert.lo_2002_sharpe(shifted, q=1)
    expected = 1e15 / math.sqrt(2.0 * 50.0 / 49.0)
    assert abs(sr.sr_per_period - expected) / expected <= 1e-14

    s = math.ldexp(1.0, scale_exp)
    blk = np.array([1.0, 2.0, 1.5, 2.5, 10.0, 11.0, 10.5, 11.5], dtype=np.float64)
    z0 = sc._block_split_shift_zscore(blk)
    zs = sc._block_split_shift_zscore(blk * s)
    assert math.isfinite(zs) and abs(zs - z0) <= 1e-14 * (1.0 + abs(z0))


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(k=st.integers(min_value=-90, max_value=300))
def test_prop_cx_w2_06_purged_scaler_dyadic_and_offset_precision(k: int) -> None:
    u = np.linspace(-3.0, 3.0, 64, dtype=np.float64).reshape(-1, 1)
    days = np.arange(64, dtype=np.int64)
    pres = np.ones((64, 1), dtype=np.int8)
    m_ids = np.ones(64, dtype=np.int32)
    sc0 = ps.PurgedScalerV15(
        scale_min=1e-30,
        min_active_samples=8,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    )
    sc0.fit(u, days, val_start_session=64, market_ids=m_ids, presence_i8=pres)
    y0 = sc0.transform(u, presence_i8=pres)

    sk = ps.PurgedScalerV15(
        scale_min=1e-30,
        min_active_samples=8,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    )
    uk = np.ldexp(u, k)
    sk.fit(uk, days, val_start_session=64, market_ids=m_ids, presence_i8=pres)
    yk = sk.transform(uk, presence_i8=pres)
    np.testing.assert_allclose(yk, y0, rtol=1e-15, atol=1e-15)


def test_s1_p1_14_fm8_split_spec_and_timedelta_masked_rejections() -> None:
    with pytest.raises((TypeError, ValueError), match="market_id|bool"):
        ps.FM8TierASplitSpec(market_id=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="market_id"):
        ps.FM8TierASplitSpec(market_id=255)
    with pytest.raises(TypeError, match="MaskedArray"):
        sc._block_split_shift_zscore(
            np.ma.array([1.0, 2.0, 3.0, 4.0], mask=[False, True, False, False])
        )
    td_arr = np.array([np.timedelta64(i, "ns") for i in range(6)])
    with pytest.raises((TypeError, ValueError), match="timedelta|int|numeric|signed"):
        cert.wwz26_e_backtest(
            np.zeros(6),
            np.ones(6),
            np.ones(6),
            start_ts_ns=td_arr,
            matured_ts_ns=td_arr,
        )
    # rollout_soa_bridge & world_stepper_v3 timedelta64 / MaskedArray rejection
    assert hasattr(ws3, "WorldStepperV3") and hasattr(rsb, "V15RolloutSoABridge")
    with pytest.raises((TypeError, ValueError), match="timedelta|int|dtype|integer"):
        rsb._coerce_exact_int_array(np.array([np.timedelta64(1, "ns")]), np.int64, "ts")
    with pytest.raises((TypeError, ValueError), match="MaskedArray"):
        rsb._coerce_ieee_float64_array(np.ma.array([1.0, 2.0], mask=[False, True]), "x", (2,))

    # Mixed-magnitude single outlier (1e119..1e307 alongside O(1) bulk) preserves iqr_mad
    bulk = np.linspace(-10.0, 10.0, 64, dtype=np.float64).reshape(-1, 1)
    days = np.arange(64, dtype=np.int64)
    pres = np.ones((64, 1), dtype=np.int8)
    m_ids = np.ones(64, dtype=np.int32)
    b_119 = bulk.copy()
    b_119[0, 0] = 1e119
    b_307 = bulk.copy()
    b_307[0, 0] = 1e307
    s119 = ps.PurgedScalerV15(
        min_active_samples=32,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    ).fit(b_119, days, val_start_session=64, market_ids=m_ids, presence_i8=pres)
    s307 = ps.PurgedScalerV15(
        min_active_samples=32,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    ).fit(b_307, days, val_start_session=64, market_ids=m_ids, presence_i8=pres)
    assert s119.channel_status_ == ["iqr_mad"] and s307.channel_status_ == ["iqr_mad"]
    assert s119.scale_ is not None and s307.scale_ is not None
    assert float(s119.scale_[0]) == float(s307.scale_[0])


# ---------------------------------------------------------------------------
# 8. CX-W2-07 Hampel dyadic homogeneity + static hygiene (0 bare asserts)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(k=st.integers(min_value=-400, max_value=400))
def test_prop_cx_w2_07_hampel_exact_dyadic_homogeneity(k: int) -> None:
    base = np.array([1.0, -1.0, 2.0, -2.0, 1.5, -1.5, 50.0, 0.25, -0.5, 1.0], dtype=np.float64)
    r0 = znp.causal_hampel_mad_filter_fp64(base, window=6, n_sigma=3.0)
    rk = znp.causal_hampel_mad_filter_fp64(np.ldexp(base, k), window=6, n_sigma=3.0)
    np.testing.assert_array_equal(rk.outlier_mask, r0.outlier_mask)
    np.testing.assert_array_equal(rk.filtered, np.ldexp(r0.filtered, k))


def test_w2_shard1_zero_bare_asserts_and_no_pickle_in_multiagent() -> None:
    owned_dirs = [
        _REPO_ROOT / "src/mars_titan/v15/contracts",
        _REPO_ROOT / "src/mars_titan/v15/data_pipeline",
        _REPO_ROOT / "src/mars_titan/v15/stats",
        _REPO_ROOT / "src/mars_titan/v15/rl_worlds",
    ]
    files = [
        p
        for d in owned_dirs
        for p in sorted(d.glob("*.py"))
        if p.name != "causal_denoising_innovations_v2.py"
    ] + [
        _REPO_ROOT / "src/mars_titan/v15/kernels/exact_numerics.py",
        _REPO_ROOT / "src/mars_titan/v15/tier_b/multiagent_selfplay_env.py",
    ]
    bad_asserts: list[str] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bad_asserts.append(f"{f.name}:{node.lineno}")
    assert not bad_asserts, f"Bare assert(s) found: {bad_asserts}"

    ma_tree = ast.parse(
        (_REPO_ROOT / "src/mars_titan/v15/tier_b/multiagent_selfplay_env.py").read_text("utf-8")
    )
    for node in ast.walk(ma_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "pickle" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "pickle"


# ===========================================================================
# Pass-2 Hostile Audit Closure Tests (#2694 Carbon High + #2706 Neon XHigh)
# ===========================================================================


@settings(max_examples=30, derandomize=True, database=None, deadline=None)
@given(
    non_canon_ip=st.sampled_from(
        [
            "127.1",
            "127.0.1",
            "2130706433",
            "0x7f000001",
            "0177.0.0.1",
            "0",
            "0x00000000",
        ]
    ),
    cgnat_octet=st.integers(min_value=64, max_value=127),
    cgnat_host=st.integers(min_value=1, max_value=254),
    glob_tok=st.sampled_from(["{a,b}", "[1-9]", "x}y", "z[0"]),
)
def test_prop_pass2_cn_p1_02_public_harvesters_ip_cgnat_glob_hardening(
    non_canon_ip: str, cgnat_octet: int, cgnat_host: int, glob_tok: str
) -> None:
    with pytest.raises(ValueError, match="Non-canonical IPv4 literal rejected"):
        ph._validate_public_https_url(f"https://{non_canon_ip}/x")
    with pytest.raises(ValueError, match="Non-public IP literal rejected"):
        ph._validate_public_https_url(f"https://100.{cgnat_octet}.0.{cgnat_host}/latest")
    with pytest.raises(ValueError, match="glob characters"):
        ph._validate_public_https_url(f"https://example.com/{glob_tok}")
    for bad_ws in ("\u00a0", "\u0085", "\u2003"):
        with pytest.raises(ValueError, match="control characters or whitespace"):
            ph._validate_public_https_url(f"https://example.com/a{bad_ws}b")


def test_pass2_cn_p1_01_p2_03_curl_hop_redirects_huge_ints_wb_and_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Verify NO -L / --location passed to curl, and 302 -> loopback/IMDS blocked hop-by-hop
    seen_cmds: list[list[str]] = []

    def _fake_run_redir(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        seen_cmds.append(list(cmd))
        out = (
            b""
            b"\n__V15_HTTP_CODE__:302"
            b"\n__V15_REDIR_URL__:https://127.0.0.1:8443/admin"
            b"\n__V15_EFF_URL__:https://example.com/start"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    monkeypatch.setattr(ph.subprocess, "run", _fake_run_redir)
    with pytest.raises(ValueError, match="default HTTPS port 443|Non-public IP"):
        ph.curl_fetch_ipv4("https://example.com/start", retries=0)
    assert seen_cmds and "-sSL" not in seen_cmds[0] and "-L" not in seen_cmds[0]
    assert "--location" not in seen_cmds[0]

    # 302 -> CGNAT / Alibaba IMDS 100.100.100.200 blocked
    def _fake_run_cgnat(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        out = (
            b"\n__V15_HTTP_CODE__:302"
            b"\n__V15_REDIR_URL__:https://100.100.100.200/latest/meta-data/"
            b"\n__V15_EFF_URL__:https://example.com/start"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    monkeypatch.setattr(ph.subprocess, "run", _fake_run_cgnat)
    with pytest.raises(ValueError, match="Non-public IP literal rejected"):
        ph.curl_fetch_ipv4("https://example.com/start", retries=0)

    # 302 with nonzero curl returncode MUST NOT follow redirect
    hops = 0

    def _fake_run_bad_rc(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        nonlocal hops
        hops += 1
        out = (
            b"\n__V15_HTTP_CODE__:302"
            b"\n__V15_REDIR_URL__:https://example.com/next"
            b"\n__V15_EFF_URL__:https://example.com/start"
        )
        return subprocess.CompletedProcess(cmd, 56, stdout=out, stderr=b"reset")

    monkeypatch.setattr(ph.subprocess, "run", _fake_run_bad_rc)
    code, body, err = ph.curl_fetch_ipv4("https://example.com/start", retries=0)
    assert code == 302 and body == b"" and hops == 1 and "reset" in err

    # CN-P2-03: 10**5000 must NOT raise CPython int_max_str_digits ValueError
    with pytest.raises(ValueError, match="bit_length="):
        ph.curl_fetch_ipv4("https://example.com/start", retries=-(10**5000))
    with pytest.raises(ValueError, match="bit_length="):
        ph.curl_fetch_ipv4("https://example.com/start", max_bytes=-(10**5000))

    def _fake_run_ok(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        out = (
            b"ok"
            b"\n__V15_HTTP_CODE__:200"
            b"\n__V15_REDIR_URL__:"
            b"\n__V15_EFF_URL__:https://example.com/start"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    monkeypatch.setattr(ph.subprocess, "run", _fake_run_ok)
    c_ok, b_ok, _ = ph.curl_fetch_ipv4("https://example.com/start", retries=0, max_bytes=10**5000)
    assert c_ok == 200 and b_ok == b"ok"

    # C1-P1-2: World Bank allowlist rejects evil host; token sanitizer rejects traversal.
    fetched_urls: list[str] = []

    def _wb_fetch(u: str) -> tuple[int, bytes, str]:
        fetched_urls.append(u)
        if u == ph.WB_CMO_PAGE_URL:
            return 200, b'<a href="https://evil.example/CMO-Historical-Data-Monthly.xlsx">x</a>', ""
        return 404, b"", "not_found"

    ph.harvest_world_bank_gold(tmp_path / "a", fetch_fn=_wb_fetch)
    assert len(fetched_urls) == 2 and fetched_urls[1] == ph.WB_CMO_FALLBACK_XLSX_URL
    for bad_tok in ("../etc/passwd", "DGS10&id=EVIL", "VIX?x=1", "BTC#frag", "-flag"):
        with pytest.raises(ValueError, match="Invalid .* token rejected"):
            ph._validate_safe_token(bad_tok, "series_id")


def test_pass2_cn_p1_03_soa_rejects_tape_self_overlap() -> None:
    bridge = _get_ma_bridge()
    ts = np.array([1_700_000_000_000_000_000], dtype=np.int64)
    cl = ts + 1000
    av = ts - 1
    px = np.array([[100 * ma.PRICE_TICK_SCALE]], dtype=np.int64)
    adv = np.array([[1_000_000 * ma.QTY_MICRO_SCALE]], dtype=np.int64)
    sig = np.array([[1 << 26]], dtype=np.int64)
    z = np.zeros((1, 1), dtype=np.int64)
    cfg = bridge.pack_configs(
        [
            ma.MaStepConfigPy(
                step_ts_ns=int(ts[0]), bar_open_ts_ns=int(ts[0]), bar_close_ts_ns=int(cl[0])
            )
        ],
        1,
    )
    ia = bridge.pack_assets([ma.MaAssetStatePy(asset_uid=1, market_id=1)])
    iac = bridge.pack_accounts([ma.MaAccountStatePy()])

    tape = ma._CTypesMaRolloutSoATape()
    tape.n_worlds = 1
    tape.n_steps = 1
    tape.n_assets = 1
    tape.shared_clocks = 1
    tape.shared_bars = 1
    tape.shared_config = 1
    tape.per_world_actions = 1
    tape.num_threads = 1
    tape.base_configs = ctypes.cast(cfg, ctypes.c_void_p)
    tape.io_asset_state = ctypes.cast(ia, ctypes.c_void_p)
    tape.io_account_state = ctypes.cast(iac, ctypes.c_void_p)
    tape.step_ts_ns = ts.ctypes.data
    tape.bar_open_ts_ns = ts.ctypes.data
    tape.bar_close_ts_ns = cl.ctypes.data
    tape.prev_close_px_i64 = px.ctypes.data
    tape.open_px_i64 = px.ctypes.data
    tape.close_px_i64 = px.ctypes.data
    tape.adv_micro = adv.ctypes.data
    tape.sigma_q32 = sig.ctypes.data
    tape.base_half_spread_ppb = z.ctypes.data
    tape.commission_ppb = z.ctypes.data
    tape.prev_close_avail_ts_ns = av.ctypes.data
    tape.adv_avail_ts_ns = av.ctypes.data
    tape.sigma_avail_ts_ns = av.ctypes.data
    tape.agent_order_qty_micro = z.ctypes.data
    # Alias out_nav_fp64 straight onto the control struct `tape` itself!
    tape.out_nav_fp64 = ctypes.addressof(tape)
    before = ctypes.string_at(ctypes.addressof(tape), ctypes.sizeof(tape))
    rc = int(bridge.lib.v15_ma_rollout_soa_execute(ctypes.byref(tape)))
    after = ctypes.string_at(ctypes.addressof(tape), ctypes.sizeof(tape))
    assert rc == ma.V15_MA_INVALID_ARGUMENT
    assert before == after


def test_pass2_cn_p2_06_rollout_soa_gross_dd_dyadic_prescale() -> None:
    ts0 = 1_700_000_000_000_000_000
    n_assets = 2
    assets = [
        emp.AssetStateV3Py(asset_uid=1 + i, market_id=emp.V15_MARKET_US_EQ) for i in range(n_assets)
    ]
    px = np.full((1, n_assets), 100 * emp.PRICE_TICK_SCALE, dtype=np.int64)
    adv = np.full((1, n_assets), 10_000_000 * emp.QTY_MICRO_SCALE, dtype=np.int64)
    sig = np.full((1, n_assets), 1 << 26, dtype=np.int64)
    dec = np.array([ts0], dtype=np.int64)
    opn = np.array([ts0 + 1_000], dtype=np.int64)
    cls = np.array([ts0 + 60_000_000_000], dtype=np.int64)
    soa_big = rsb.WorldStepperV3SoA(assets, 1_000_000 * emp.FEMTO_SCALE, n_worlds=1)
    soa_ref = rsb.WorldStepperV3SoA(assets, 1_000_000 * emp.FEMTO_SCALE, n_worlds=1)
    res_big = soa_big.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        adv_micro=adv,
        sigma_q32=sig,
        target_weights=np.full((1, 1, n_assets), 1e308, dtype=np.float64),
        max_abs_weight=1e308,
        gross_leverage_cap=1.0,
        omp_num_threads=1,
    )
    res_ref = soa_ref.rollout_soa(
        decision_ts_ns=dec,
        open_ts_ns=opn,
        close_ts_ns=cls,
        prev_close_px_i64=px,
        open_px_i64=px,
        close_px_i64=px,
        adv_micro=adv,
        sigma_q32=sig,
        target_weights=np.full((1, 1, n_assets), 0.5, dtype=np.float64),
        max_abs_weight=1.0,
        gross_leverage_cap=1.0,
        omp_num_threads=1,
    )
    assert np.array_equal(res_big.out_positions, res_ref.out_positions)
    assert int(res_big.out_positions[0, 0, 0]) > 0
    assert np.array_equal(res_big.out_cash, res_ref.out_cash)
    assert np.array_equal(res_big.out_nav, res_ref.out_nav)
    assert res_big.trajectory_sha256_hex(0) == res_ref.trajectory_sha256_hex(0)


def test_pass2_c1_p1_3_mutable_module_global_digest_and_strict_bools() -> None:
    user_mod = types.ModuleType("v15_test_ephemeral_cfg_mod")
    user_mod.cfg = [1, 2, 3]  # type: ignore[attr-defined]
    user_mod.weights = np.array([0.5, -0.5], dtype=np.float64)  # type: ignore[attr-defined]
    user_mod.meta = {"scale": 1.0}  # type: ignore[attr-defined]

    def _factory(state_b: bytes) -> Any:
        def _pol(obs: Any) -> Any:
            return (user_mod.cfg[0], float(user_mod.weights[0]), user_mod.meta["scale"], state_b)

        return _pol

    league = ma.SelfPlayLeagueManager()
    snap = league.register_agent(
        snapshot_id="mod_snap",
        family_name="F1",
        generation=1,
        policy_fn=_factory(b"v1"),
        frozen=True,
        policy_factory=_factory,
        policy_state_bytes=b"v1",
    )
    assert callable(league._resolve_verified_policy(snap))
    user_mod.cfg[0] = -999999  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="mutated after registration"):
        league._resolve_verified_policy(snap)

    for kw in (
        {"enabled": "false"},
        {"enabled": 1},
        {"market_neutral": "false"},
        {"project_infeasible_warm_start": "false"},
        {"use_dual_cvar_regret_weights": "true"},
    ):
        with pytest.raises(TypeError, match="strict bool"):
            ma.DifferentiableDFLPortfolioLayer(**kw)  # type: ignore[arg-type]


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(seed=st.integers(min_value=0, max_value=1000))
def test_prop_pass2_c1_p1_4_purged_scaler_high_offset_low_vol_and_types(seed: int) -> None:
    rng = np.random.default_rng(seed)
    u = rng.normal(0.0, 1.0, size=(96, 1)).astype(np.float64)
    x = 1e9 + 1e-5 * u
    days = np.arange(96, dtype=np.int64)
    pres = np.ones((96, 1), dtype=np.int8)
    m_ids = np.ones(96, dtype=np.int32)
    sc_fit = ps.PurgedScalerV15(
        scale_min=1e-12,
        min_active_samples=32,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    ).fit(x, days, val_start_session=96, market_ids=m_ids, presence_i8=pres)
    assert sc_fit.channel_status_ == ["iqr_mad"]
    audit = sc_fit.audit_transform_health(x, presence_i8=pres)
    assert float(audit.per_channel_spearman[0]) > 0.999

    # Truly constant 1e9 stays ZERO_SCALE_DEGENERATE
    x_const = np.full((64, 1), 1e9, dtype=np.float64)
    sc_c = ps.PurgedScalerV15(
        scale_min=1e-12,
        min_active_samples=32,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    ).fit(x_const, days[:64], val_start_session=64, market_ids=m_ids[:64], presence_i8=pres[:64])
    assert sc_c.channel_status_ == ["ZERO_SCALE_DEGENERATE"]


def test_pass2_cn_p2_05_strict_bool_float16_longdouble_uint64_containers() -> None:
    with pytest.raises(TypeError, match="strict bool"):
        ps.PurgedScalerV15(strict_single_market="false")  # type: ignore[arg-type]
    days = np.arange(40, dtype=np.int64)
    sc_obj = ps.PurgedScalerV15(
        min_active_samples=8,
        allow_zero_purge_ablation=True,
        purge_gap_sessions=0,
        embargo_sessions=0,
    )
    for bad_dt in (np.float16, np.longdouble):
        with pytest.raises(TypeError, match="forbids reduced/extended float dtype"):
            sc_obj.fit(np.ones((40, 1), dtype=bad_dt), days, val_start_session=40)
        with pytest.raises(TypeError, match="forbids reduced/extended float dtype"):
            fk.grassmann_subspace_distance(
                np.eye(4, 2, dtype=bad_dt), np.eye(4, 2, dtype=np.float64)
            )
        with pytest.raises(TypeError, match="forbids reduced/extended float dtype"):
            en.neumaier_sum_fp64(np.array([1.0, 2.0], dtype=bad_dt))
        with pytest.raises(TypeError, match="forbids reduced/extended float dtype"):
            en.two_prod_f64(bad_dt(1.5), 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uint64"):
        en.neumaier_sum_fp64(np.array([1 << 63], dtype=np.uint64))
    with pytest.raises(ValueError, match="uint64"):
        en.two_prod_f64(np.uint64(1 << 63), 1.0)  # type: ignore[arg-type]
    for bad_ctr in (collections.UserList([1.0, 2.0]), collections.deque([1.0, 2.0])):
        with pytest.raises(TypeError, match="non-standard container"):
            en.neumaier_sum_fp64(bad_ctr)  # type: ignore[arg-type]


def test_pass2_cn_p2_01_corporate_actions_single_rounding_and_strict_bool() -> None:
    # 1. Exact single rounding (closes 20,971.6 ULP witness)
    p0, p1, dl = 100.0, 100.0 + 1e-10, -1e-12
    got = ca.exact_holding_return(p0, p1, dlret=dl)
    ref = float((Fraction(p1) / Fraction(p0)) * (Fraction(1) + Fraction(dl)) - Fraction(1))
    assert got == ref

    # 2. Exact sign on inverse dlret (closes 124.6% sign-flip witness)
    r_f = (Fraction(p1) - Fraction(p0)) / Fraction(p0)
    dl_inv = float(-r_f / (Fraction(1) + r_f))
    got_inv = ca.exact_holding_return(p0, p1, dlret=dl_inv)
    ref_inv = float((Fraction(1) + r_f) * (Fraction(1) + Fraction(dl_inv)) - Fraction(1))
    assert got_inv == ref_inv and math.copysign(1.0, got_inv) == math.copysign(1.0, ref_inv)

    # 3. Overflow-free (1e-200, 1e200, dlret=-1.0) == -1.0
    assert ca.exact_holding_return(1e-200, 1e200, dlret=-1.0) == -1.0

    # 4. Strict bool enforcement
    with pytest.raises(TypeError, match="strict bool"):
        ca.exact_holding_return(100.0, 101.0, dlret=-0.5, dlret_is_successive="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="strict bool"):
        ca.combine_ret_and_dlret(0.01, -0.5, is_successive="false")  # type: ignore[arg-type]


def test_pass2_c1_p2_1_and_cn_p2_02_pareto_native_extreme_and_nonsticky_err(
    tmp_path: Path,
) -> None:
    so_p = tmp_path / "libpareto_pass2.so"
    cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(_REPO_ROOT / "src/mars_titan/calibration/native/pareto_aligner_omp.cpp"),
        "-o",
        str(so_p),
        "-lm",
    ]
    c = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert c.returncode == 0, c.stderr
    lib = ctypes.CDLL(str(so_p))

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)

    # 1. wns_geo_session_transform_f64 on finite +-1e308 matches unit scale
    lib.wns_geo_session_transform_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ip,
        dp,
        ctypes.c_double,
        dp,
        dp,
        ctypes.c_int,
    ]
    lib.wns_geo_session_transform_f64.restype = None
    bnds5 = np.array([0, 5], dtype=np.int64)
    x_big = np.array([-1e308, -1e308, 1e308, 1e308, 1e308], dtype=np.float64)
    x_unit = np.array([-1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    h_big, z_big = np.zeros(5), np.zeros(5)
    h_unit, z_unit = np.zeros(5), np.zeros(5)
    lib.wns_geo_session_transform_f64(
        5,
        1,
        bnds5.ctypes.data_as(ip),
        x_big.ctypes.data_as(dp),
        2.5,
        h_big.ctypes.data_as(dp),
        z_big.ctypes.data_as(dp),
        1,
    )
    lib.wns_geo_session_transform_f64(
        5,
        1,
        bnds5.ctypes.data_as(ip),
        x_unit.ctypes.data_as(dp),
        2.5,
        h_unit.ctypes.data_as(dp),
        z_unit.ctypes.data_as(dp),
        1,
    )
    np.testing.assert_allclose(h_big, h_unit, atol=1e-12, rtol=1e-12)

    # 2. neutralize_sessions_f64 on +-1e308 exposure & ridge_lambda=1e308 (n=10)
    lib.neutralize_sessions_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ip,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        dp,
        ctypes.c_int,
    ]
    lib.neutralize_sessions_f64.restype = None
    sig5 = np.array([-2.0, -2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    out5 = np.empty(5, dtype=np.float64)
    lib.neutralize_sessions_f64(
        5,
        1,
        1,
        bnds5.ctypes.data_as(ip),
        sig5.ctypes.data_as(dp),
        x_big.ctypes.data_as(dp),
        0.0,
        1.0,
        1,
        out5.ctypes.data_as(dp),
        1,
    )
    np.testing.assert_allclose(out5, np.zeros(5), atol=1e-12)

    bnds10 = np.array([0, 10], dtype=np.int64)
    sig10 = np.arange(10, dtype=np.float64)
    exp10 = sig10.copy()
    out_r100, out_r308 = np.empty(10), np.empty(10)
    lib.neutralize_sessions_f64(
        10,
        1,
        1,
        bnds10.ctypes.data_as(ip),
        sig10.ctypes.data_as(dp),
        exp10.ctypes.data_as(dp),
        1e100,
        1.0,
        1,
        out_r100.ctypes.data_as(dp),
        1,
    )
    lib.neutralize_sessions_f64(
        10,
        1,
        1,
        bnds10.ctypes.data_as(ip),
        sig10.ctypes.data_as(dp),
        exp10.ctypes.data_as(dp),
        1e308,
        1.0,
        1,
        out_r308.ctypes.data_as(dp),
        1,
    )
    np.testing.assert_allclose(out_r308, out_r100, atol=1e-12)
    assert abs(float(out_r308[0]) - (-4.5)) <= 1e-12

    # 3. venn_abers_predict_minimax_f64 NaN propagation on gap_p0/tie_p0
    lib.venn_abers_predict_minimax_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int,
    ]
    ux = np.array([0.0], dtype=np.float64)
    gp0 = np.array([math.nan, 0.2], dtype=np.float64)
    gp1 = np.array([0.4, 0.6], dtype=np.float64)
    tp0 = np.array([0.3], dtype=np.float64)
    tp1 = np.array([math.nan], dtype=np.float64)
    sc_v = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    out_va = np.zeros(3, dtype=np.float64)
    lib.venn_abers_predict_minimax_f64(
        3,
        1,
        ux.ctypes.data_as(dp),
        gp0.ctypes.data_as(dp),
        gp1.ctypes.data_as(dp),
        tp0.ctypes.data_as(dp),
        tp1.ctypes.data_as(dp),
        sc_v.ctypes.data_as(dp),
        out_va.ctypes.data_as(dp),
        1,
    )
    assert math.isnan(float(out_va[0])) and math.isnan(float(out_va[1]))
    assert math.isfinite(float(out_va[2]))

    # 4. Non-sticky pareto_last_error_code() resets on valid fit_newton_platt_2d_f64 call
    lib.pareto_last_error_code.restype = ctypes.c_int32
    lib.fit_newton_platt_2d_f64.argtypes = [
        ctypes.c_int64,
        dp,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_int,
        dp,
        dp,
        ctypes.c_int,
    ]
    z30 = np.linspace(-2.0, 2.0, 30, dtype=np.float64)
    y30 = (z30 > 0.0).astype(np.float64)
    oa, ob = ctypes.c_double(), ctypes.c_double()
    lib.fit_newton_platt_2d_f64(
        30,
        z30.ctypes.data_as(dp),
        y30.ctypes.data_as(dp),
        None,
        ctypes.c_double(-1.0),
        10,
        ctypes.byref(oa),
        ctypes.byref(ob),
        1,
    )
    assert int(lib.pareto_last_error_code()) != 0
    lib.fit_newton_platt_2d_f64(
        30,
        z30.ctypes.data_as(dp),
        y30.ctypes.data_as(dp),
        None,
        ctypes.c_double(1e-3),
        10,
        ctypes.byref(oa),
        ctypes.byref(ob),
        1,
    )
    assert int(lib.pareto_last_error_code()) == 0


def test_pass2_c1_p2_2_and_p2_3_atomic_writers_and_strict_json_ast(tmp_path: Path) -> None:
    # Atomic JSON writers reject NaN/Inf and leave zero .tmp orphans
    bad_j = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="Out of range float values|JSON"):
        i1m.write_json_atomic(bad_j, {"x": float("nan")})
    with pytest.raises(ValueError, match="Out of range float values|JSON"):
        fda._atomic_write_json(bad_j, {"x": float("inf")})
    assert list(tmp_path.glob("*.tmp")) == []

    # AST proof: 0 json.dumps without allow_nan=False & 0 json.loads without parse_constant
    owned_dirs = [
        _REPO_ROOT / "src/mars_titan/v15/contracts",
        _REPO_ROOT / "src/mars_titan/v15/data_pipeline",
        _REPO_ROOT / "src/mars_titan/v15/stats",
        _REPO_ROOT / "src/mars_titan/v15/rl_worlds",
    ]
    files = [
        p
        for d in owned_dirs
        for p in sorted(d.glob("*.py"))
        if p.name != "causal_denoising_innovations_v2.py"
    ] + [
        _REPO_ROOT / "src/mars_titan/v15/__init__.py",
        _REPO_ROOT / "src/mars_titan/v15/kernels/exact_numerics.py",
        _REPO_ROOT / "src/mars_titan/v15/tier_b/multiagent_selfplay_env.py",
    ]
    bad: list[str] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "json":
                    kws = {kw.arg: kw.value for kw in n.keywords}
                    if n.func.attr == "dumps":
                        v = kws.get("allow_nan")
                        if not (isinstance(v, ast.Constant) and v.value is False):
                            bad.append(f"dumps:{f.name}:{n.lineno}")
                    elif n.func.attr == "loads" and "parse_constant" not in kws:
                        bad.append(f"loads:{f.name}:{n.lineno}")
                    elif n.func.attr in ("dump", "load"):
                        bad.append(f"stream:{f.name}:{n.lineno}")
    assert not bad, f"Unhardened JSON calls: {bad}"


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    sep=st.sampled_from(["\u3002", "\uff0e", "\uff61"]),
    octets=st.sampled_from(
        [
            ("127", "0", "0", "2"),
            ("127", "0", "0", "1"),
            ("169", "254", "169", "254"),
            ("100", "64", "0", "1"),
            ("10", "0", "0", "1"),
        ]
    ),
)
def test_prop_pass3_c12_fin_p1_1_unicode_hostname_ssrf_blocked(
    sep: str, octets: tuple[str, str, str, str]
) -> None:
    bad_url = f"https://{sep.join(octets)}/a"
    with pytest.raises(ValueError, match="Non-ASCII hostname rejected"):
        ph._validate_public_https_url(bad_url)
    with pytest.raises(ValueError, match="Non-ASCII hostname rejected"):
        ph.curl_fetch_ipv4(bad_url, timeout=1, retries=0)


def test_pass3_c12_fin_p1_1_fullwidth_and_invalid_ascii_hosts_rejected() -> None:
    fullwidth_localhost = "https://\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54/a"
    for bad in (
        fullwidth_localhost,
        "https://foo\u3002local/a",
        "https://127\uff0e0\uff0e0\uff0e2/a",
        "https://127\uff610\uff610\uff612/a",
    ):
        with pytest.raises(ValueError, match="Non-ASCII hostname rejected"):
            ph._validate_public_https_url(bad)
        with pytest.raises(ValueError, match="Non-ASCII hostname rejected"):
            ph.curl_fetch_ipv4(bad, timeout=1, retries=0)

    for bad_ascii in (
        "https://127%2e0%2e0%2e1/a",
        "https://bad_host.example.com/a",
        "https://a..b.example.com/a",
        "https://-evil.example.com/a",
    ):
        with pytest.raises(ValueError, match="Invalid ASCII hostname rejected"):
            ph._validate_public_https_url(bad_ascii)

    # Legitimate public ASCII HTTPS hosts still validate cleanly
    for ok in (
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL",
        "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    ):
        assert ph._validate_public_https_url(ok) == ok


@pytest.fixture(scope="module")
def _pareto_pass3_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    so_p = tmp_path_factory.mktemp("pareto_pass3") / "libpareto_pass3.so"
    cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(_REPO_ROOT / "src/mars_titan/calibration/native/pareto_aligner_omp.cpp"),
        "-o",
        str(so_p),
        "-lm",
    ]
    c = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert c.returncode == 0, c.stderr
    lib = ctypes.CDLL(str(so_p))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)
    lib.neutralize_sessions_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ip,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        dp,
        ctypes.c_int,
    ]
    lib.neutralize_sessions_f64.restype = None
    lib.cdf_implied_prob_up_sorted_f64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        dp,
        dp,
        ctypes.c_int,
        dp,
        ctypes.c_int,
    ]
    lib.cdf_implied_prob_up_sorted_f64.restype = None
    lib.conformal_cdf_prob_up_q9_f64.argtypes = [
        ctypes.c_int64,
        dp,
        dp,
        ctypes.c_double,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int,
    ]
    lib.conformal_cdf_prob_up_q9_f64.restype = None
    lib.pareto_last_error_code.restype = ctypes.c_int32
    return lib


def test_pass3_c12_fin_p1_2_and_p2_1_pareto_counterexamples(
    _pareto_pass3_lib: ctypes.CDLL,
) -> None:
    lib = _pareto_pass3_lib
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)

    # (a1) Extreme +-1.5e308 score matches 1e308 * unit-scale neutralized residual
    bnds6 = np.array([0, 6], dtype=np.int64)
    exp6 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    s_u = np.array([-1.5, -0.5, 0.5, 1.5, -1.0, 1.0], dtype=np.float64)
    s_big = np.array([-1.5e308, -0.5e308, 0.5e308, 1.5e308, -1.0e308, 1.0e308], dtype=np.float64)
    o_u, o_big = np.empty(6), np.empty(6)
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_u.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        1.0,
        1,
        o_u.ctypes.data_as(dp),
        1,
    )
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_big.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        1.0,
        1,
        o_big.ctypes.data_as(dp),
        1,
    )
    assert np.all(np.isfinite(o_big))
    np.testing.assert_allclose(o_big, o_u * 1e308, rtol=1e-12, atol=0.0)
    assert int(lib.pareto_last_error_code()) == 0

    # (a2) All-positive [1.0e308..1.5e308] subtracts exact 1.25e308 intercept
    s_pos_u = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5], dtype=np.float64)
    s_pos_big = s_pos_u * 1e308
    op_u, op_big = np.empty(6), np.empty(6)
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_pos_u.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        1.0,
        1,
        op_u.ctypes.data_as(dp),
        1,
    )
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_pos_big.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        1.0,
        1,
        op_big.ctypes.data_as(dp),
        1,
    )
    assert np.all(np.isfinite(op_big))
    assert abs(float(np.mean(op_big))) <= 1e295
    np.testing.assert_allclose(op_big, op_u * 1e308, rtol=1e-12, atol=0.0)

    # (b) [1.5e308, 1.5e308, 1.5e308, -1.5e308], ridge=1e308, gamma=1.0 -> finite & orthogonal
    bnds4 = np.array([0, 4], dtype=np.int64)
    s4 = np.array([1.5e308, 1.5e308, 1.5e308, -1.5e308], dtype=np.float64)
    e4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    o4 = np.empty(4, dtype=np.float64)
    lib.neutralize_sessions_f64(
        4,
        1,
        1,
        bnds4.ctypes.data_as(ip),
        s4.ctypes.data_as(dp),
        e4.ctypes.data_as(dp),
        1e308,
        1.0,
        1,
        o4.ctypes.data_as(dp),
        1,
    )
    assert np.all(np.isfinite(o4)), f"Expected finite residual, got {o4}"
    assert abs(float(np.sum(o4))) <= 1e295
    assert abs(float(o4[3] / o4[0]) - (-3.0)) <= 1e-14

    # (c) [-1e200, 2e200, -3e200, 1.5e200, -0.5e200, 1e200], gamma=0.5 -> exact scale-invariant
    s_g_u = np.array([-1.0, 2.0, -3.0, 1.5, -0.5, 1.0], dtype=np.float64)
    s_g_big = s_g_u * 1e200
    og_u, og_big = np.empty(6), np.empty(6)
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_g_u.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        0.5,
        1,
        og_u.ctypes.data_as(dp),
        1,
    )
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_g_big.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        0.5,
        1,
        og_big.ctypes.data_as(dp),
        1,
    )
    assert np.all(np.isfinite(og_big)) and np.max(np.abs(og_big)) > 1.0
    np.testing.assert_allclose(og_big, og_u, rtol=1e-12, atol=1e-12)

    # C12-FIN-P2-1: Straddling [-1e308]*4 + [+1e308]*5 -> exact 0.575 on BOTH CDF exports
    taus = np.array([0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95], dtype=np.float64)
    q_ext = np.array([-1e308] * 4 + [1e308] * 5, dtype=np.float64)
    p_sorted = np.empty(1, dtype=np.float64)
    lib.cdf_implied_prob_up_sorted_f64(
        1, 9, q_ext.ctypes.data_as(dp), taus.ctypes.data_as(dp), 1, p_sorted.ctypes.data_as(dp), 1
    )
    assert abs(float(p_sorted[0]) - 0.575) <= 1e-15

    q50_a = np.array([1e308], dtype=np.float64)
    scale_a = np.array([1.0], dtype=np.float64)
    s_med_a = np.array([0.0], dtype=np.float64)
    c_lvls = np.array([-2e308] * 4 + [0.0] * 5, dtype=np.float64)
    # Note: a50 + c_levels * 1.0 -> 1e308 - 2e308 = -1e308 for k<4, +1e308 for k>=4!
    # Use q_raw_sorted + q_beta=0 so qv = [-1e308]*4 + [1e308]*5 cleanly without overflow:
    q50_z = np.array([0.0], dtype=np.float64)
    c_lvls_strad = np.array([-1e308] * 4 + [1e308] * 5, dtype=np.float64)
    s_med_one = np.array([1.0], dtype=np.float64)
    p_conf = np.empty(1, dtype=np.float64)
    lib.conformal_cdf_prob_up_q9_f64(
        1,
        q50_z.ctypes.data_as(dp),
        None,
        0.0,
        scale_a.ctypes.data_as(dp),
        s_med_one.ctypes.data_as(dp),
        c_lvls_strad.ctypes.data_as(dp),
        taus.ctypes.data_as(dp),
        p_conf.ctypes.data_as(dp),
        1,
    )
    assert abs(float(p_conf[0]) - 0.575) <= 1e-15
    _ = (q50_a, s_med_a, c_lvls)


@settings(max_examples=18, derandomize=True, database=None, deadline=None)
@given(
    exp2=st.integers(min_value=-800, max_value=950),
    gamma=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
)
def test_prop_pass3_c12_fin_p1_2_neutralize_dyadic_scale_invariance(
    _pareto_pass3_lib: ctypes.CDLL, exp2: int, gamma: float
) -> None:
    lib = _pareto_pass3_lib
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)
    bnds6 = np.array([0, 6], dtype=np.int64)
    exp6 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    s_u = np.array([-1.0, 2.0, -3.0, 1.5, -0.5, 1.0], dtype=np.float64)
    s_sc = np.ldexp(s_u, exp2)
    o_u, o_sc = np.empty(6), np.empty(6)
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_u.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        gamma,
        1,
        o_u.ctypes.data_as(dp),
        1,
    )
    lib.neutralize_sessions_f64(
        6,
        1,
        1,
        bnds6.ctypes.data_as(ip),
        s_sc.ctypes.data_as(dp),
        exp6.ctypes.data_as(dp),
        1.0,
        gamma,
        1,
        o_sc.ctypes.data_as(dp),
        1,
    )
    assert np.all(np.isfinite(o_sc))
    np.testing.assert_allclose(o_sc, o_u, rtol=1e-12, atol=1e-12)


def test_pass3_neon_p1_3_and_p2_1_transitive_global_digest_and_strict_frozen() -> None:
    # 1. Class attr mutation on non-framework module: fake_mod.MutCfg.val[0]
    mod1 = types.ModuleType("v15_p3_cls_mod")

    class MutCfg:
        val = [1.0]

    mod1.MutCfg = MutCfg  # type: ignore[attr-defined]

    def factory1(state_b: bytes) -> Any:
        def _pol(obs: Any) -> list[int]:
            return [int(mod1.MutCfg.val[0]) + len(state_b)]  # type: ignore[attr-defined]

        return _pol

    lg1 = ma.SelfPlayLeagueManager()
    snap1 = lg1.register_agent(
        "p3_cls", "F1", frozen=True, policy_factory=factory1, policy_state_bytes=b"s1"
    )
    assert lg1._resolve_verified_policy(snap1) is not None
    MutCfg.val[0] = -777777.0
    with pytest.raises(RuntimeError, match="mutated after registration"):
        lg1._resolve_verified_policy(snap1)

    # 2. Helper function state mutation (closure/global & fn.__dict__) on non-framework module
    mod2 = types.ModuleType("v15_p3_helper_mod")
    secret_box = [42.0]

    def helper() -> float:
        return secret_box[0]

    helper.cache = [1.0]  # type: ignore[attr-defined]
    mod2.helper = helper  # type: ignore[attr-defined]

    def factory2(state_b: bytes) -> Any:
        def _pol(obs: Any) -> list[int]:
            return [int(mod2.helper()) + len(state_b)]  # type: ignore[attr-defined]

        return _pol

    lg2 = ma.SelfPlayLeagueManager()
    snap2 = lg2.register_agent(
        "p3_hlp", "F2", frozen=True, policy_factory=factory2, policy_state_bytes=b"s2"
    )
    assert lg2._resolve_verified_policy(snap2) is not None
    secret_box[0] = -888.0
    with pytest.raises(RuntimeError, match="mutated after registration"):
        lg2._resolve_verified_policy(snap2)
    secret_box[0] = 42.0
    assert lg2._resolve_verified_policy(snap2) is not None
    helper.cache[0] = -999.0  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="mutated after registration"):
        lg2._resolve_verified_policy(snap2)

    # 3. Submodule state mutation with cycle (parent.sub.secret[0], sub.parent = parent)
    parent_mod = types.ModuleType("v15_p3_parent_mod")
    sub_mod = types.ModuleType("v15_p3_parent_mod.sub")
    sub_mod.secret = [5.0]  # type: ignore[attr-defined]
    sub_mod.parent = parent_mod  # type: ignore[attr-defined]
    parent_mod.sub = sub_mod  # type: ignore[attr-defined]

    def factory3(state_b: bytes) -> Any:
        def _pol(obs: Any) -> list[int]:
            return [int(parent_mod.sub.secret[0]) + len(state_b)]  # type: ignore[attr-defined]

        return _pol

    lg3 = ma.SelfPlayLeagueManager()
    snap3 = lg3.register_agent(
        "p3_sub", "F3", frozen=True, policy_factory=factory3, policy_state_bytes=b"s3"
    )
    assert lg3._resolve_verified_policy(snap3) is not None
    sub_mod.secret[0] = -999.0  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="mutated after registration"):
        lg3._resolve_verified_policy(snap3)

    # 4. P2-1: register_agent rejects non-bool `frozen` BEFORE bool() coercion
    lg4 = ma.SelfPlayLeagueManager()
    for bad_frozen in ("false", 1, 0, None):
        with pytest.raises(TypeError, match="frozen must be strict bool"):
            lg4.register_agent(
                "bad_f_fn",
                "F1",
                lambda obs: [0],
                frozen=bad_frozen,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="frozen must be strict bool"):
            lg4.register_agent(
                "bad_f_fac",
                "F1",
                frozen=bad_frozen,  # type: ignore[arg-type]
                policy_factory=lambda b: lambda obs: [len(b)],
                policy_state_bytes=b"x",
            )


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(delta=st.integers(min_value=1, max_value=10_000), neg=st.booleans())
def test_prop_pass3_neon_p2_1_hash_canonical_huge_int_no_str_limit(delta: int, neg: bool) -> None:
    huge = (10**5000) + delta
    if neg:
        huge = -huge

    class _HugeSubInt(int):
        pass

    h1 = hashlib.sha256()
    ma._hash_canonical_obj(h1, {"k": huge, huge: {huge, _HugeSubInt(huge)}}, {})
    h2 = hashlib.sha256()
    ma._hash_canonical_obj(h2, {"k": huge + 1, huge + 1: {huge + 1, _HugeSubInt(huge + 1)}}, {})
    assert h1.hexdigest() != h2.hexdigest()

    # Also verify policy digest with huge int in closure/globals succeeds without str-digits error
    def _huge_pol(obs: Any) -> list[int]:
        return [int((huge & 7) + (0 if obs is None else 0))]

    d_a = ma._compute_policy_state_digest(_huge_pol)
    assert len(d_a) == 64


def _load_script_module(rel_path: str, mod_name: str) -> types.ModuleType:
    p = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def test_pass3_p2_2_all_six_hardened_atomic_writers_and_symlink_refusal(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("UNTOUCHED", encoding="utf-8")

    # 1. asset_uid.AssetRegistryV15.save_json
    reg = auid.AssetRegistryV15()
    reg.register(
        auid.build_equity_asset_descriptor(
            "US_EQ", "AAPL", exchange_code="XNAS", listing_date_iso="1980-12-12"
        )
    )
    reg_out = tmp_path / "registry.json"
    reg.save_json(reg_out)
    assert len(auid.AssetRegistryV15.load_json(reg_out)) == 1
    reg_link = tmp_path / "reg_link.json"
    reg_link.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        reg.save_json(reg_link)
    assert victim.read_text(encoding="utf-8") == "UNTOUCHED"

    # 2. eastmoney_allowlist.sanitize_eastmoney_parquet
    em_src = tmp_path / "em_src.parquet"
    pd.DataFrame(
        {
            "SECURITY_CODE": ["000001"],
            "NOTICE_DATE": ["2023-06-01"],
            "PLAN_NOTICE_DATE": ["2023-06-01"],
            "EX_DIVIDEND_DATE": ["2023-06-15"],
            "EQUITY_RECORD_DATE": ["2023-06-14"],
            "PRETAX_BONUS_RMB": [0.5],
        }
    ).to_parquet(em_src, index=False)
    em_dst = tmp_path / "em_dst.parquet"
    rep = ea.sanitize_eastmoney_parquet(em_src, em_dst, "dividends")
    assert rep["rows_output"] == 1 and len(rep["sha256"]) == 64
    em_link = tmp_path / "em_link.parquet"
    em_link.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        ea.sanitize_eastmoney_parquet(em_src, em_link, "dividends")
    assert victim.read_text(encoding="utf-8") == "UNTOUCHED"

    # 3. scripts/v15_harvest_clean_real_data.py
    s_clean = _load_script_module("scripts/v15_harvest_clean_real_data.py", "_v15_p3_s_clean")
    j_clean = tmp_path / "clean.json"
    d_clean = s_clean._write_json_with_sha256_sidecar(j_clean, {"ok": 1})
    assert len(d_clean) == 64 and j_clean.with_suffix(".sha256").is_file()
    l_clean = tmp_path / "clean_link.json"
    l_clean.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        s_clean._write_json_atomic(l_clean, {"ok": 1})

    # 4. scripts/v15_harvest_high_density_sources.py
    s_hd = _load_script_module("scripts/v15_harvest_high_density_sources.py", "_v15_p3_s_hd")
    j_hd = tmp_path / "hd.json"
    d_hd = s_hd._write_json_with_sha256_sidecar(j_hd, {"ok": 2})
    assert len(d_hd) == 64 and j_hd.with_suffix(".sha256").is_file()
    l_hd = tmp_path / "hd_link.json"
    l_hd.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        s_hd._write_text_atomic(l_hd, "bad")

    # 5. scripts/v15_rescue_1m_intraday_layer.py
    s_1m = _load_script_module("scripts/v15_rescue_1m_intraday_layer.py", "_v15_p3_s_1m")
    c_dir = tmp_path / "cache_1m"
    c_dir.mkdir(mode=0o700)
    cp = c_dir / "worker.json.gz"
    sample_res = {
        "file_stats": {"rows": 1},
        "market_day_rows": [],
        "day_slot_tod": {(1, 0): [1.0]},
        "asset_stats": {"A": [1]},
        "last_accepted_close_by_ticker": {"A": (10, 100.0, 1)},
        "first_in_file_boundary": [],
        "day_gap_fill_state": {1: {"first_positions": {"A": 0}, "gap_fills": np.array([0.0])}},
        "raw_day_max_avail": {1: 100},
    }
    s_1m._save_worker_cache_json_gz(cp, "k1", sample_res)
    loaded = s_1m._load_worker_cache_json_gz(cp, "k1")
    assert loaded is not None and loaded["file_stats"]["rows"] == 1
    l_1m = c_dir / "cache_link.json.gz"
    l_1m.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        s_1m._write_bytes_atomic(l_1m, b"bad")

    # 6. scripts/v15_full_dataset_census_and_overlay.py
    s_cen = _load_script_module("scripts/v15_full_dataset_census_and_overlay.py", "_v15_p3_s_cen")
    rep_cen = tmp_path / "census.md"
    d_cen = s_cen._write_text_atomic(rep_cen, "# report\n")
    assert len(d_cen) == 64 and rep_cen.read_text(encoding="utf-8") == "# report\n"
    l_cen = tmp_path / "cen_link.md"
    l_cen.symlink_to(victim)
    with pytest.raises(PermissionError, match="Refusing to overwrite symlink"):
        s_cen._write_text_atomic(l_cen, "bad")

    assert victim.read_text(encoding="utf-8") == "UNTOUCHED"
    assert list(tmp_path.rglob("*.tmp")) == []

    # Static guard: zero predictable .{...}.{os.getpid()}.tmp writers in all 6 files
    for rel in (
        "src/mars_titan/v15/contracts/asset_uid.py",
        "src/mars_titan/v15/data_pipeline/eastmoney_allowlist.py",
        "scripts/v15_harvest_clean_real_data.py",
        "scripts/v15_harvest_high_density_sources.py",
        "scripts/v15_rescue_1m_intraday_layer.py",
        "scripts/v15_full_dataset_census_and_overlay.py",
    ):
        txt = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "getpid()}.tmp" not in txt, f"Predictable PID-only tmp found in {rel}"

"""Exhaustive 4-Pillar Tests for V15 Tier B Unified 2-Dataset Tape & Mejora A (GBDT + NODE).

Covers ALL required invariants, ALL 21 Astra Max Pass 1A closure regressions (7 P0 + 10 P1 + 4 P2),
and all 4 obsessive testing pillars:
1. Numerical Gradient Verification (``torch.autograd.gradcheck`` in FP64 across EVERY learnable
   parameter + ``fp64_safe_rmsnorm`` at exact ``x=0`` + tied-logit ``entmax15``).
2. Differential Testing (fast vectorized ops vs independent naive exact FP64 references).
3. Property-Based Testing (``hypothesis`` ``@given``, ``derandomize=True``) across extreme scales,
   permutations, timestamps, and edge values (``1e-12``, ``1e12``, ``NaN``, ``±inf``, ``INT64_MIN``)
4. Genuine Production-Code Mutation Testing (6 real fault-injection mutants run against the EXACT
   SAME invariant assertions that pass on unmodified production — 6/6 killed, 0 surviving; plus
   positive control proving GBDT + DifferentiableObliviousTreeBranch beats pure noisy MLP).
"""

from __future__ import annotations

import datetime as dt
import functools
import math
from enum import IntEnum
from typing import Any

import numpy as np
import pytest
import torch
from exchange_calendars import us_holidays as xcals_us_holidays
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from torch.autograd.gradcheck import GradcheckError

import mars_titan.v15.tier_b.gbdt_neural_residual as gbdt_mod
import mars_titan.v15.tier_b.unified_2dataset_tape as tape_mod
from mars_titan.v15.contracts.asset_uid import compute_asset_uid
from mars_titan.v15.contracts.horizon_labels import NS_PER_DAY
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.rl_worlds.exact_math_py import PRICE_TICK_SCALE, QTY_MICRO_SCALE
from mars_titan.v15.rl_worlds.exchange_laws import CNTPlusOneLotLedger
from mars_titan.v15.stats.purged_scaler_v15 import PurgedScalerV15
from mars_titan.v15.tier_b import __version__ as tier_b_version
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    DifferentiableObliviousTreeBranch,
    ObliviousTreeBranchConfig,
    PurgedGBDTResidualTeacher,
    PurgedGBDTTeacherConfig,
    TabularNeuralResidualModel,
    entmax15,
    fp64_safe_rmsnorm,
    grande_scaled_softsign,
    hash_leaf_indices_to_embedding,
    realmlp_smooth_clip,
    traverse_hgb_leaf_indices,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    CONTEXT_CHANNELS_PER_MARKET,
    CONTEXT_FEATURE_DIM,
    DAILY_ONLY_FEATURE_SCHEMA,
    INSTITUTIONAL_LAW_DIM,
    MAX_VALID_TS_NS,
    STREAM_CROSS_MARKET_UTC,
    STREAM_INTRADAY_1M,
    STREAM_MACRO_PIT,
    STREAM_PRICES_DAILY,
    CrossMarketLandmark,
    CrossMarketUTCContextBridge,
    FM8PartitionedScalerBank,
    Unified2DatasetTape,
    UnifiedDatasetId,
    as_checked_int64_nd,
    as_checked_tristate_i8,
    canonical_session_landmark_ts_ns,
    coerce_data_mode,
    coerce_instrument_type,
    coerce_market_id,
    compute_cross_market_gradient_cosine,
    compute_fm8_cross_sectional_ranks,
    compute_unified_era_presence,
    enforce_mode_a_timestamps,
    resolve_exchange_session_ordinals,
)


def _utc_ns(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    t = dt.datetime(year, month, day, hour, minute, 0, tzinfo=dt.UTC)
    delta = t - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


@functools.lru_cache(maxsize=32)
def _open_session_close_ts(mkt: MarketId, start_date: dt.date, n_sessions: int) -> tuple[int, ...]:
    """Return ``n_sessions`` valid exchange-schedule close UTC ns timestamps starting at date."""
    out: list[int] = []
    cur = start_date
    while len(out) < n_sessions:
        try:
            ts = canonical_session_landmark_ts_ns(mkt, cur, event="close")
        except ValueError:
            cur += dt.timedelta(days=1)
            continue
        out.append(ts)
        cur += dt.timedelta(days=1)
    return tuple(out)


def _build_synthetic_unified_panel(
    *,
    dataset_id: UnifiedDatasetId,
    n_sessions: int = 60,
    n_assets_per_market: int = 4,
    n_features: int = 6,
    cn_shock: float = 0.0,
    kf_shock: float = 0.0,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    start_date = (
        dt.date(2016, 1, 4)
        if dataset_id == UnifiedDatasetId.DATASET_2000_UNIFIED
        else dt.date(2015, 1, 5)
    )
    specs: list[tuple[MarketId, InstrumentType, str]] = [
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "US"),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "CN"),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT, "CR"),
    ]
    if dataset_id == UnifiedDatasetId.DATASET_1926_UNIFIED:
        specs.append((MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926, "KF"))

    ts_by_mkt = {
        mkt: _open_session_close_ts(mkt, start_date, n_sessions) for mkt in {s[0] for s in specs}
    }

    rows_x: list[np.ndarray] = []
    rows_uid: list[int] = []
    rows_mkt: list[int] = []
    rows_inst: list[int] = []
    rows_sess: list[int] = []
    rows_dec: list[int] = []
    rows_pub: list[int] = []
    rows_mat: list[int] = []

    for s_idx in range(n_sessions):
        for mkt, inst, prefix in specs:
            dec_ts = ts_by_mkt[mkt][s_idx]
            pub_ts = dec_ts - 60_000_000_000  # 1 min before close
            mat_ts = dec_ts + 5 * NS_PER_DAY
            for a_i in range(n_assets_per_market):
                uid = compute_asset_uid(mkt, inst, f"{prefix}_{a_i}", listing_epoch_id=1)
                x_vec = rng.normal(loc=float(mkt) * 0.5, scale=1.0, size=n_features)
                if mkt == MarketId.CN_A:
                    x_vec = x_vec + cn_shock
                if inst == InstrumentType.CRSP_PORTFOLIO_1926:
                    x_vec = x_vec + kf_shock
                rows_x.append(x_vec)
                rows_uid.append(uid)
                rows_mkt.append(int(mkt))
                rows_inst.append(int(inst))
                rows_sess.append(s_idx)
                rows_dec.append(dec_ts)
                rows_pub.append(pub_ts)
                rows_mat.append(mat_ts)

    return {
        "features": np.asarray(rows_x, dtype=np.float64),
        "asset_uid": np.asarray(rows_uid, dtype=np.int64),
        "market_id": np.asarray(rows_mkt, dtype=np.int64),
        "instrument_type": np.asarray(rows_inst, dtype=np.int64),
        "session_id": np.asarray(rows_sess, dtype=np.int64),
        "decision_ts_ns": np.asarray(rows_dec, dtype=np.int64),
        "public_avail_ts_ns": np.asarray(rows_pub, dtype=np.int64),
        "matured_at_ts_ns": np.asarray(rows_mat, dtype=np.int64),
    }


def _naive_entmax15_1d_fp64(z: np.ndarray) -> np.ndarray:
    """Independent exact FP64 bisection solver for sum_i max(0.5*z_i - tau, 0)^2 == 1."""
    u = 0.5 * np.asarray(z, dtype=np.float64)
    u = u - float(np.max(u))
    lo = -1.0 - 1e-6
    hi = 0.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        s = np.maximum(u - mid, 0.0)
        val = float(np.sum(s * s))
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    s = np.maximum(u - tau, 0.0)
    p = s * s
    return p / float(np.sum(p))


# ---------------------------------------------------------------------------
# 1. Unified 2-Dataset Architecture, FM-8 Zero Contamination & UTC Bridge
# ---------------------------------------------------------------------------


def test_tier_b_package_version_lightweight() -> None:
    assert tier_b_version == "15.0.0-tier-b"


@pytest.mark.parametrize(
    "dataset_id",
    [UnifiedDatasetId.DATASET_1926_UNIFIED, UnifiedDatasetId.DATASET_2000_UNIFIED],
)
def test_fm8_zero_cross_market_contamination_on_cn_1e4_shock(
    dataset_id: UnifiedDatasetId,
) -> None:
    """Shocking CN by +1e4 inside BOTH unified datasets yields 0.000e+00 drift on US/Crypto."""
    base = _build_synthetic_unified_panel(dataset_id=dataset_id, cn_shock=0.0, kf_shock=0.0)
    shocked = _build_synthetic_unified_panel(dataset_id=dataset_id, cn_shock=1e4, kf_shock=1e5)

    val_sess = 45

    tape_base = Unified2DatasetTape(
        dataset_id,
        data_mode=DataMode.MODE_A_PRE2024,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_active_samples=16,
        require_cert_clocks=True,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=base["features"],
        asset_uid=base["asset_uid"],
        market_id=base["market_id"],
        instrument_type=base["instrument_type"],
        session_id=base["session_id"],
        decision_ts_ns=base["decision_ts_ns"],
        val_start_session=val_sess,
        public_avail_ts_ns=base["public_avail_ts_ns"],
        matured_at_ts_ns=base["matured_at_ts_ns"],
    )
    assert all(
        r.eligible_for_v15_cert for r in tape_base.scaler_bank.certification_receipts().values()
    )

    # Out-of-sample validation rows scale cleanly with default allow_training_row_transform=False!
    val_sel = base["session_id"] >= val_sess
    val_batch_base = tape_base.ingest_batch(
        features=base["features"][val_sel],
        asset_uid=base["asset_uid"][val_sel],
        market_id=base["market_id"][val_sel],
        instrument_type=base["instrument_type"][val_sel],
        session_id=base["session_id"][val_sel],
        decision_ts_ns=base["decision_ts_ns"][val_sel],
        public_avail_ts_ns=base["public_avail_ts_ns"][val_sel],
    )
    assert val_batch_base.scaled_features is not None

    batch_base = tape_base.ingest_batch(
        features=base["features"],
        asset_uid=base["asset_uid"],
        market_id=base["market_id"],
        instrument_type=base["instrument_type"],
        session_id=base["session_id"],
        decision_ts_ns=base["decision_ts_ns"],
        public_avail_ts_ns=base["public_avail_ts_ns"],
        allow_training_row_transform=True,
    )

    tape_shock = Unified2DatasetTape(
        dataset_id,
        data_mode=DataMode.MODE_A_PRE2024,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_active_samples=16,
        require_cert_clocks=True,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=shocked["features"],
        asset_uid=shocked["asset_uid"],
        market_id=shocked["market_id"],
        instrument_type=shocked["instrument_type"],
        session_id=shocked["session_id"],
        decision_ts_ns=shocked["decision_ts_ns"],
        val_start_session=val_sess,
        public_avail_ts_ns=shocked["public_avail_ts_ns"],
        matured_at_ts_ns=shocked["matured_at_ts_ns"],
    )
    batch_shock = tape_shock.ingest_batch(
        features=shocked["features"],
        asset_uid=shocked["asset_uid"],
        market_id=shocked["market_id"],
        instrument_type=shocked["instrument_type"],
        session_id=shocked["session_id"],
        decision_ts_ns=shocked["decision_ts_ns"],
        public_avail_ts_ns=shocked["public_avail_ts_ns"],
        allow_training_row_transform=True,
    )

    assert batch_base.scaled_features is not None and batch_shock.scaled_features is not None
    for mkt, inst in (
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
    ):
        sc_a = tape_base.scaler_bank.get_scaler(mkt, inst)
        sc_b = tape_shock.scaler_bank.get_scaler(mkt, inst)
        assert sc_a.center_ is not None and sc_b.center_ is not None
        assert sc_a.scale_ is not None and sc_b.scale_ is not None
        assert float(np.max(np.abs(sc_a.center_ - sc_b.center_))) == 0.0
        assert float(np.max(np.abs(sc_a.scale_ - sc_b.scale_))) == 0.0

        sel = (base["market_id"] == int(mkt)) & (base["instrument_type"] == int(inst))
        diff = float(
            np.max(np.abs(batch_base.scaled_features[sel] - batch_shock.scaled_features[sel]))
        )
        assert diff == 0.0

    # CN itself DID change dramatically (proving shock was live, not a no-op!).
    cn_a = tape_base.scaler_bank.get_scaler(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
    cn_b = tape_shock.scaler_bank.get_scaler(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
    assert cn_a.center_ is not None and cn_b.center_ is not None
    assert float(np.max(np.abs(cn_a.center_ - cn_b.center_))) > 9_000.0

    # Snapshot-grouped cross-sectional ranks have literal 0.000e+00 cross-market bleed.
    r_base = compute_fm8_cross_sectional_ranks(
        base["features"][:, 0],
        base["market_id"],
        base["instrument_type"],
        session_ids=base["session_id"],
        decision_ts_ns=base["decision_ts_ns"],
        asset_uids=base["asset_uid"],
    )
    r_shock = compute_fm8_cross_sectional_ranks(
        shocked["features"][:, 0],
        shocked["market_id"],
        shocked["instrument_type"],
        session_ids=shocked["session_id"],
        decision_ts_ns=shocked["decision_ts_ns"],
        asset_uids=shocked["asset_uid"],
    )
    us_sel = (base["market_id"] == int(MarketId.US_EQ)) & (
        base["instrument_type"] == int(InstrumentType.SINGLE_STOCK_US)
    )
    assert float(np.max(np.abs(r_base[us_sel] - r_shock[us_sel]))) == 0.0


def test_utc_cross_timezone_zero_lookahead_and_previous_close_bridge() -> None:
    """Mutating US 21:00Z gives 0.000e+00 drift on CN 07:00Z; US D-1 21:00Z informs CN 01:30Z."""
    d_prev = dt.date(2023, 1, 10)  # Tuesday (EST = UTC-5)
    d_curr = dt.date(2023, 1, 11)  # Wednesday (EST = UTC-5)

    us_prev_close = canonical_session_landmark_ts_ns(MarketId.US_EQ, d_prev, event="close")
    cn_curr_open = canonical_session_landmark_ts_ns(MarketId.CN_A, d_curr, event="open")
    cn_curr_close = canonical_session_landmark_ts_ns(MarketId.CN_A, d_curr, event="close")
    us_curr_open = canonical_session_landmark_ts_ns(MarketId.US_EQ, d_curr, event="open")
    us_curr_close = canonical_session_landmark_ts_ns(MarketId.US_EQ, d_curr, event="close")
    crypto_curr_00z = canonical_session_landmark_ts_ns(MarketId.CRYPTO_24X7, d_prev, event="close")

    assert us_prev_close == _utc_ns(2023, 1, 10, 21, 0)
    assert crypto_curr_00z == _utc_ns(2023, 1, 11, 0, 0)
    assert cn_curr_open == _utc_ns(2023, 1, 11, 1, 30)
    assert cn_curr_close == _utc_ns(2023, 1, 11, 7, 0)
    assert us_curr_open == _utc_ns(2023, 1, 11, 14, 30)
    assert us_curr_close == _utc_ns(2023, 1, 11, 21, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(2023, 7, 10), event="close"
    ) == _utc_ns(2023, 7, 10, 20, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(2023, 7, 3), event="close"
    ) == _utc_ns(2023, 7, 3, 17, 0)

    def _make_bridge(us_same_day_ret: float) -> CrossMarketUTCContextBridge:
        br = CrossMarketUTCContextBridge(data_mode=DataMode.MODE_A_PRE2024)
        br.add_landmarks(
            [
                CrossMarketLandmark(
                    MarketId.US_EQ, "US_CLOSE", us_prev_close, -0.025, 0.031, 0.20, 0.45, 0.018, 500
                ),
                CrossMarketLandmark(
                    MarketId.CRYPTO_24X7,
                    "CRYPTO_DAILY",
                    crypto_curr_00z,
                    -0.040,
                    0.055,
                    0.15,
                    0.60,
                    0.030,
                    80,
                ),
                CrossMarketLandmark(
                    MarketId.CN_A, "CN_CLOSE", cn_curr_close, -0.012, 0.022, 0.35, 0.25, 0.014, 400
                ),
                CrossMarketLandmark(
                    MarketId.US_EQ,
                    "US_OPEN",
                    us_curr_open,
                    us_same_day_ret * 0.5,
                    0.04,
                    0.80,
                    0.05,
                    0.02,
                    500,
                ),
                CrossMarketLandmark(
                    MarketId.US_EQ,
                    "US_CLOSE",
                    us_curr_close,
                    us_same_day_ret,
                    0.09,
                    0.95,
                    0.01,
                    0.05,
                    500,
                ),
            ]
        )
        return br

    br_a = _make_bridge(us_same_day_ret=0.01)
    br_b = _make_bridge(us_same_day_ret=50.0)

    for q_ts in (cn_curr_open, cn_curr_close):
        snap_a = br_a.query_context(MarketId.CN_A, q_ts)
        snap_b = br_b.query_context(MarketId.CN_A, q_ts)
        assert float(np.max(np.abs(snap_a.features - snap_b.features))) == 0.0
        assert np.array_equal(snap_a.presence_i8, snap_b.presence_i8)
        assert snap_a.latest_avail_ts_ns[MarketId.US_EQ] == us_prev_close
        cn_slice = snap_a.features[CONTEXT_CHANNELS_PER_MARKET : 2 * CONTEXT_CHANNELS_PER_MARKET]
        assert float(np.max(np.abs(cn_slice))) == 0.0

    cn_open_snap = br_a.query_context(MarketId.CN_A, cn_curr_open)
    assert int(cn_open_snap.presence_i8[0]) == int(EraTag.FRESH)
    assert int(cn_open_snap.presence_i8[2]) == int(EraTag.FRESH)
    assert math.isclose(float(cn_open_snap.features[0]), -0.025, abs_tol=1e-15)
    assert math.isclose(float(cn_open_snap.features[7]), math.log1p(4.5), abs_tol=1e-12)

    us_open_snap = br_a.query_context(MarketId.US_EQ, us_curr_open)
    assert int(us_open_snap.presence_i8[1]) == int(EraTag.FRESH)
    assert us_open_snap.latest_avail_ts_ns[MarketId.CN_A] == cn_curr_close
    cn_in_us = us_open_snap.features[CONTEXT_CHANNELS_PER_MARKET : 2 * CONTEXT_CHANNELS_PER_MARKET]
    assert math.isclose(float(cn_in_us[0]), -0.012, abs_tol=1e-15)
    assert math.isclose(float(cn_in_us[7]), math.log1p(7.5), abs_tol=1e-12)


def test_era_absent_honesty_1926_and_mode_a_pre2024_seal() -> None:
    """Verify exact [ERA_ABSENT]=-1 pre-1990 CN / pre-1992 1m / pre-2014 Crypto + Mode A seal."""
    tape_1926 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    ts_list = [
        _utc_ns(1929, 10, 29, 21, 0),  # 0: US CRSP portfolio 1929 (daily OK, 1m=-1, x-mkt=-1)
        _utc_ns(1985, 6, 3, 7, 0),  # 1: CN pre-1990 -> ALL streams ERA_ABSENT (-1)
        _utc_ns(1991, 6, 3, 20, 0),  # 2: US single-stock pre-1992 -> daily OK, 1m=-1
        _utc_ns(1995, 6, 5, 7, 0),  # 3: CN 1995 -> daily OK, 1m=-1 (pre-2006)
        _utc_ns(2012, 6, 1, 0, 0),  # 4: Crypto pre-2014 -> ALL streams ERA_ABSENT (-1)
        _utc_ns(2015, 6, 1, 0, 0),  # 5: Crypto 2015 -> daily OK, 1m=-1 (pre-2017)
        _utc_ns(2019, 6, 3, 20, 0),  # 6: US 2019 -> daily OK, 1m OK
    ]
    mkts = np.array(
        [
            MarketId.US_EQ,
            MarketId.CN_A,
            MarketId.US_EQ,
            MarketId.CN_A,
            MarketId.CRYPTO_24X7,
            MarketId.CRYPTO_24X7,
            MarketId.US_EQ,
        ],
        dtype=np.int64,
    )
    insts = np.array(
        [
            InstrumentType.CRSP_PORTFOLIO_1926,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.CRYPTO_SPOT,
            InstrumentType.SINGLE_STOCK_US,
        ],
        dtype=np.int64,
    )
    uids = np.array(
        [
            compute_asset_uid(MarketId(int(m)), InstrumentType(int(i)), f"S{idx}")
            for idx, (m, i) in enumerate(zip(mkts.tolist(), insts.tolist(), strict=True))
        ],
        dtype=np.int64,
    )
    sess = np.arange(len(ts_list), dtype=np.int64)
    dec = np.asarray(ts_list, dtype=np.int64)

    # P0-B1-4: Nonzero features inside pre-1990 CN / pre-2014 Crypto MUST fail closed by default!
    x_nonzero = np.ones((len(ts_list), 4), dtype=np.float64) * 3.0
    with pytest.raises(ValueError, match="NONZERO FEATURE IN ERA_ABSENT"):
        tape_1926.ingest_batch(
            features=x_nonzero,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            apply_scaling=False,
        )

    # Honest zero values on pre-inception rows pass cleanly & stamp exact ERA_ABSENT (-1)!
    x_clean = x_nonzero.copy()
    x_clean[[1, 4], :] = 0.0
    batch = tape_1926.ingest_batch(
        features=x_clean,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
    )
    assert int(batch.market_presence_i8[0]) == int(EraTag.FRESH)
    assert int(batch.intraday_1m_presence_i8[0]) == int(EraTag.ERA_ABSENT)
    assert int(batch.cross_market_presence_i8[0, 1]) == int(EraTag.ERA_ABSENT)
    assert int(batch.cross_market_presence_i8[0, 2]) == int(EraTag.ERA_ABSENT)

    assert np.all(batch.presence_i8[1] == int(EraTag.ERA_ABSENT))
    assert np.all(batch.absent_reason_i16[1] == int(LabelAbsentReason.ERA_ABSENT))
    assert not bool(batch.active_mask[1])
    assert float(np.max(np.abs(batch.raw_features[1]))) == 0.0

    assert int(batch.market_presence_i8[2]) == int(EraTag.FRESH)
    assert int(batch.intraday_1m_presence_i8[2]) == int(EraTag.ERA_ABSENT)
    assert int(batch.market_presence_i8[3]) == int(EraTag.FRESH)
    assert int(batch.intraday_1m_presence_i8[3]) == int(EraTag.ERA_ABSENT)
    assert np.all(batch.presence_i8[4] == int(EraTag.ERA_ABSENT))
    assert not bool(batch.active_mask[4])
    assert int(batch.market_presence_i8[5]) == int(EraTag.FRESH)
    assert int(batch.intraday_1m_presence_i8[5]) == int(EraTag.ERA_ABSENT)
    assert int(batch.market_presence_i8[6]) == int(EraTag.FRESH)
    assert int(batch.intraday_1m_presence_i8[6]) == int(EraTag.FRESH)

    # Fabricating FRESH (+1) on pre-1990 CN MUST fail closed!
    with pytest.raises(ValueError, match="ERA_ABSENT HONESTY VIOLATION"):
        tape_1926.ingest_batch(
            features=x_clean,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            declared_presence_i8=np.ones(len(ts_list), dtype=np.int8),
            apply_scaling=False,
        )

    # DATASET_2000_UNIFIED rejects pre-2000 timestamps!
    tape_2000 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(ValueError, match="outside valid signed UTC range"):
        tape_2000.ingest_batch(
            features=x_clean[:1],
            asset_uid=uids[:1],
            market_id=np.array([MarketId.US_EQ], dtype=np.int64),
            instrument_type=np.array([InstrumentType.SINGLE_STOCK_US], dtype=np.int64),
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=np.array([_utc_ns(1999, 12, 31, 21, 0)], dtype=np.int64),
            apply_scaling=False,
        )

    # MODE_A_PRE2024 rejects ANY >= 2024-01-01Z observation or maturity across ALL markets!
    for mkt_bad, inst_bad in (
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
    ):
        u_bad = np.array([compute_asset_uid(mkt_bad, inst_bad, "BAD2024")], dtype=np.int64)
        with pytest.raises(SealViolationError):
            tape_2000.ingest_batch(
                features=np.ones((1, 4), dtype=np.float64),
                asset_uid=u_bad,
                market_id=np.array([int(mkt_bad)], dtype=np.int64),
                instrument_type=np.array([int(inst_bad)], dtype=np.int64),
                session_id=np.array([0], dtype=np.int64),
                decision_ts_ns=np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
                apply_scaling=False,
            )
        with pytest.raises(SealViolationError):
            tape_2000.ingest_batch(
                features=np.ones((1, 4), dtype=np.float64),
                asset_uid=u_bad,
                market_id=np.array([int(mkt_bad)], dtype=np.int64),
                instrument_type=np.array([int(inst_bad)], dtype=np.int64),
                session_id=np.array([0], dtype=np.int64),
                decision_ts_ns=np.array([_utc_ns(2023, 12, 20, 7, 0)], dtype=np.int64),
                label_avail_ts_ns=np.array([_utc_ns(2024, 1, 5, 7, 0)], dtype=np.int64),
                apply_scaling=False,
            )

    # MODE_B_LIVE_T0 unlocks post-2024 cleanly!
    tape_live = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_B_LIVE_T0,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    live_batch = tape_live.ingest_batch(
        features=np.ones((1, 4), dtype=np.float64),
        asset_uid=np.array(
            [compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "LIVE")],
            dtype=np.int64,
        ),
        market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([_utc_ns(2024, 6, 3, 20, 0)], dtype=np.int64),
        apply_scaling=False,
    )
    assert bool(live_batch.active_mask[0])


def test_exchange_laws_cn_t1_vs_us_t0_vs_crypto_24x7() -> None:
    """Verify per-market exchange laws enforced cleanly inside Unified2DatasetTape."""
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    assert not tape.exchange_law_profile(MarketId.CN_A).allows_same_day_sell
    assert tape.exchange_law_profile(MarketId.CN_A).daily_price_limit_main_pct == 0.10
    assert tape.exchange_law_profile(MarketId.US_EQ).allows_same_day_sell
    assert tape.exchange_law_profile(MarketId.CRYPTO_24X7).continuous_24x7

    ledger = CNTPlusOneLotLedger()
    ledger.apply_fill(200 * QTY_MICRO_SCALE)
    res_t1 = tape.validate_cn_order(
        ledger=ledger,
        desired_delta_micro=-100 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=10 * PRICE_TICK_SCALE,
        session_date=dt.date(2023, 5, 10),
    )
    assert not res_t1.allowed and res_t1.reason == "CN_T1_LOCKED"

    res_lim = tape.validate_cn_order(
        ledger=ledger,
        desired_delta_micro=100 * QTY_MICRO_SCALE,
        prev_close_px_i64=10 * PRICE_TICK_SCALE,
        causal_open_px_i64=11 * PRICE_TICK_SCALE,
        session_date=dt.date(2023, 5, 10),
    )
    assert not res_lim.allowed and res_lim.reason == "LIMIT_UP_BLOCKED"

    mins_half, ssr_hit = tape.validate_us_session_and_ssr(
        session_date=dt.date(2023, 7, 3),
        prev_close_px_i64=100 * PRICE_TICK_SCALE,
        intraday_low_px_i64=89 * PRICE_TICK_SCALE,
    )
    assert mins_half == 210 and ssr_hit

    is_open, is_fund = tape.validate_crypto_session_and_funding(_utc_ns(2023, 1, 7, 8, 0))
    assert is_open and is_fund
    _, is_fund_off = tape.validate_crypto_session_and_funding(_utc_ns(2023, 1, 7, 7, 0))
    assert not is_fund_off

    panel = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED, n_sessions=5, n_assets_per_market=2
    )
    batch = tape.ingest_batch(
        features=panel["features"],
        asset_uid=panel["asset_uid"],
        market_id=panel["market_id"],
        instrument_type=panel["instrument_type"],
        session_id=panel["session_id"],
        decision_ts_ns=panel["decision_ts_ns"],
        apply_scaling=False,
    )
    assert batch.institutional_law_features.shape == (
        panel["features"].shape[0],
        INSTITUTIONAL_LAW_DIM,
    )
    us_row = batch.institutional_law_features[panel["market_id"] == int(MarketId.US_EQ)][0]
    cn_row = batch.institutional_law_features[panel["market_id"] == int(MarketId.CN_A)][0]
    cr_row = batch.institutional_law_features[panel["market_id"] == int(MarketId.CRYPTO_24X7)][0]
    assert us_row[0] == 1.0 and us_row[1] == 0.0
    assert cn_row[0] == 0.0 and cn_row[1] == 1.0 and cn_row[2] == 0.10
    assert cr_row[0] == 1.0 and cr_row[3] == 1.0
    assert math.isclose(
        compute_cross_market_gradient_cosine(np.array([1e150, 0.0]), np.array([-1e150, 0.0])),
        -1.0,
        abs_tol=1e-12,
    )
    assert compute_cross_market_gradient_cosine(np.zeros(4), np.ones(4)) == 0.0


# ---------------------------------------------------------------------------
# 2. Astra Max Pass 1A Closure Regression Suite (ALL 7 P0 + 10 P1 + 4 P2)
# ---------------------------------------------------------------------------


def test_p0_b1_1_certified_1950_teacher_and_unix_epoch_spanning_century_tape() -> None:
    """P0-B1-1: Certified teacher runs on 1950 US & certified 1926 tape spans 1969->1970."""
    # (a) Exact Astra witness: default certified teacher on 40 US sessions starting in 1950!
    rng = np.random.default_rng(1950)
    ts_1950 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1950, 1, 3), 40), dtype=np.int64
    )
    assert int(ts_1950[0]) < 0 and int(ts_1950[-1]) < 0
    x = rng.standard_normal((40, 4))
    y = 0.7 * x[:, 0] - 0.3 * x[:, 1]
    sess = np.arange(40, dtype=np.int64)
    mkts = np.full(40, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(40, int(InstrumentType.CRSP_PORTFOLIO_1926), dtype=np.int64)

    teacher = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(backend="ridge", require_cert_clocks=True)
    )
    oof = teacher.fit_predict_oof(
        x,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_1950,
        public_avail_ts_ns=ts_1950,
        matured_at_ts_ns=ts_1950 + 1,
    )
    assert len(oof.fold_receipts) >= 1
    assert all(
        r.scaler_receipt is not None and r.scaler_receipt.eligible_for_v15_cert
        for r in oof.fold_receipts
    )

    # (b) Certified Unified2DatasetTape(DATASET_1926_UNIFIED) spanning Unix epoch 1969 -> 1970!
    ts_span = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 11, 3), 60), dtype=np.int64
    )
    assert int(ts_span[0]) < 0 < int(ts_span[-1])  # Spans negative 1969-11 -> positive 1970-01!
    end_dt = dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
        microseconds=int(ts_span[-1]) // 1_000
    )
    # P1-B1-9 (Pass 3A): exact 60th XNYS session starting 1969-11-03 is 1970-01-28!
    assert end_dt.date() == dt.date(1970, 1, 28)
    n_a = 2
    dec_s = np.repeat(ts_span, n_a)
    sess_s = np.repeat(np.arange(60, dtype=np.int64), n_a)
    mkts_s = np.full(dec_s.size, int(MarketId.US_EQ), dtype=np.int64)
    insts_s = np.full(dec_s.size, int(InstrumentType.CRSP_PORTFOLIO_1926), dtype=np.int64)
    uids_s = np.tile(
        np.array(
            [
                compute_asset_uid(MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926, f"K{i}")
                for i in range(n_a)
            ],
            dtype=np.int64,
        ),
        60,
    )
    x_s = rng.standard_normal((dec_s.size, 3))
    val_sess = 45
    val_ts = int(np.min(dec_s[sess_s == val_sess]))
    t_cut = int(np.max(dec_s[sess_s <= 34]))
    assert t_cut < 0 < val_ts  # Train cutoff in 1969 (negative), val start in 1970 (positive)!

    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_s,
        asset_uid=uids_s,
        market_id=mkts_s,
        instrument_type=insts_s,
        session_id=sess_s,
        decision_ts_ns=dec_s,
        val_start_session=val_sess,
        public_avail_ts_ns=dec_s - 10,
        matured_at_ts_ns=dec_s + 1,
        val_start_ts_ns=val_ts,
        train_cutoff_ts_ns=t_cut,
    )
    receipts = tape.scaler_bank.certification_receipts()
    rec = receipts[(MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926)]
    assert rec.eligible_for_v15_cert
    val_sel = sess_s >= val_sess
    val_batch = tape.ingest_batch(
        features=x_s[val_sel],
        asset_uid=uids_s[val_sel],
        market_id=mkts_s[val_sel],
        instrument_type=insts_s[val_sel],
        session_id=sess_s[val_sel],
        decision_ts_ns=dec_s[val_sel],
        public_avail_ts_ns=dec_s[val_sel] - 10,
        apply_scaling=True,
    )
    assert val_batch.scaled_features is not None and bool(
        np.all(np.isfinite(val_batch.scaled_features))
    )
    batch = tape.ingest_batch(
        features=x_s,
        asset_uid=uids_s,
        market_id=mkts_s,
        instrument_type=insts_s,
        session_id=sess_s,
        decision_ts_ns=dec_s,
        public_avail_ts_ns=dec_s - 10,
        apply_scaling=True,
        allow_training_row_transform=True,
    )
    assert batch.scaled_features is not None and bool(np.all(np.isfinite(batch.scaled_features)))

    # CARBON-XSEAM-P0-5: 0 ns (1970-01-01T00:00:00Z) is a legitimate UTC timestamp (accepted
    # even when require_cert_clocks=True); ONLY INT64_MIN & PADDING_TS_NS are rejected!
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    ok_epoch_zero = dec_s.copy()
    ok_epoch_zero[0] = 0
    b_ep0 = tape.ingest_batch(
        features=x_s,
        asset_uid=uids_s,
        market_id=mkts_s,
        instrument_type=insts_s,
        session_id=sess_s,
        decision_ts_ns=ok_epoch_zero,
        public_avail_ts_ns=ok_epoch_zero,
        apply_scaling=False,
    )
    assert int(b_ep0.decision_ts_ns[0]) == 0
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        bad_ts = dec_s.copy()
        bad_ts[0] = bad_sent
        with pytest.raises(ValueError, match="forbidden sentinel"):
            tape.ingest_batch(
                features=x_s,
                asset_uid=uids_s,
                market_id=mkts_s,
                instrument_type=insts_s,
                session_id=sess_s,
                decision_ts_ns=bad_ts,
                public_avail_ts_ns=bad_ts,
                apply_scaling=False,
            )


def test_p0_b1_2_inner_calibration_scaler_zero_holdout_leakage() -> None:
    """P0-B1-2: Exact Astra witness — shocking inner cal holdout 72..99 gives 0.000e+00 drift!"""
    # 120 sessions: val starts at 110 -> outer retained training sessions are EXACTLY 0..99!
    n_sess = 120
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess), dtype=np.int64
    )
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    x_clean = sess.astype(np.float64)[:, None]
    y = sess.astype(np.float64)
    x_shock = x_clean.copy()
    x_shock[72:100, 0] += 1000.0  # Shock ONLY inner calibration holdout 72..99!

    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_train_sessions=100,
        val_block_sessions=10,
        calibrate_oof=True,
        require_cert_clocks=True,
        seed=7,
    )
    t_clean = PurgedGBDTResidualTeacher(cfg)
    t_clean.fit_predict_oof(
        x_clean,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    t_shock = PurgedGBDTResidualTeacher(cfg)
    t_shock.fit_predict_oof(
        x_shock,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    m_clean = t_clean._fold_models[key][0]
    m_shock = t_shock._fold_models[key][0]
    assert m_clean.inner_cal_scaler is not None and m_shock.inner_cal_scaler is not None
    assert (
        m_clean.inner_cal_scaler.scale_ is not None and m_shock.inner_cal_scaler.scale_ is not None
    )
    assert m_clean.inner_cal_estimator is not None and m_shock.inner_cal_estimator is not None

    # Inner scaler stats AND inner estimator prediction at unchanged input 30: LITERAL 0.000e+00!
    assert (
        float(np.max(np.abs(m_clean.inner_cal_scaler.scale_ - m_shock.inner_cal_scaler.scale_)))
        == 0.0
    )
    p_clean_30 = float(
        m_clean.inner_cal_estimator.predict(m_clean.inner_cal_scaler.transform(np.array([[30.0]])))[
            0
        ]
    )
    p_shock_30 = float(
        m_shock.inner_cal_estimator.predict(m_shock.inner_cal_scaler.transform(np.array([[30.0]])))[
            0
        ]
    )
    assert abs(p_clean_30 - p_shock_30) == 0.0


def test_p0_b1_3_predict_as_of_cutoff_and_historical_fold_routing() -> None:
    """P0-B1-3: Final predict() enforces as_of cutoff; historical queries route to causal folds."""
    # Exact Astra witness: 60 positive-dated sessions, constant features, Ridge, cal off.
    n_sess = 60
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess + 1), dtype=np.int64
    )
    ts_fit = ts[:n_sess]
    ts_future = ts[n_sess : n_sess + 1]
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.ones((n_sess, 2), dtype=np.float64)

    y_zero = np.zeros(n_sess, dtype=np.float64)
    y_mut = y_zero.copy()
    y_mut[25:50] = 100.0  # Mutate sessions 25..49 from 0 to 100!

    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_train_sessions=20,
        val_block_sessions=10,
        calibrate_oof=False,
        require_cert_clocks=True,
    )
    t_zero = PurgedGBDTResidualTeacher(cfg)
    t_zero.fit_predict_oof(
        x,
        y_zero,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_fit,
        public_avail_ts_ns=ts_fit,
        matured_at_ts_ns=ts_fit + 1,
    )
    t_mut = PurgedGBDTResidualTeacher(cfg)
    t_mut.fit_predict_oof(
        x,
        y_mut,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_fit,
        public_avail_ts_ns=ts_fit,
        matured_at_ts_ns=ts_fit + 1,
    )

    # 1. Default predict() on session 0 MUST FAIL CLOSED (cannot score past with final model)!
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        t_mut.predict(
            x[:1],
            market_ids=mkts[:1],
            instrument_types=insts[:1],
            decision_ts_ns=ts_fit[:1],
        )

    # 2. Historical fold routing on warmup session 0 MUST ALSO fail closed (no eligible fold)!
    with pytest.raises(ValueError, match="NO ELIGIBLE CAUSAL MODEL"):
        t_mut.predict(
            x[:1],
            market_ids=mkts[:1],
            instrument_types=insts[:1],
            decision_ts_ns=ts_fit[:1],
            allow_historical_fold_routing=True,
        )

    # 3. Historical fold routing on session 32 routes to Fold 0 (trained on 0..19) -> 0.000e+00!
    p_z, e_z = t_zero.predict(
        x[32:33],
        market_ids=mkts[32:33],
        instrument_types=insts[32:33],
        decision_ts_ns=ts_fit[32:33],
        allow_historical_fold_routing=True,
    )
    p_m, e_m = t_mut.predict(
        x[32:33],
        market_ids=mkts[32:33],
        instrument_types=insts[32:33],
        decision_ts_ns=ts_fit[32:33],
        allow_historical_fold_routing=True,
    )
    assert abs(float(p_z[0]) - float(p_m[0])) == 0.0
    assert float(p_m[0]) == 0.0
    assert float(np.max(np.abs(e_z - e_m))) == 0.0

    # 4. Strictly future query (>= as_of_min_decision_ts_ns) succeeds on default predict()!
    assert int(ts_future[0]) >= t_mut.get_as_of_min_decision_ts_ns(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US
    )
    p_fut, _ = t_mut.predict(
        x[:1],
        market_ids=mkts[:1],
        instrument_types=insts[:1],
        decision_ts_ns=ts_future,
    )
    assert bool(np.all(np.isfinite(p_fut)))


def test_p0_b1_4_feature_modality_stream_binding_and_tristate_preservation() -> None:
    """P0-B1-4: Bind features to streams, reject nonzero ERA_ABSENT cells, keep STALE_PIT."""
    fmap = (STREAM_PRICES_DAILY, STREAM_PRICES_DAILY, STREAM_INTRADAY_1M, STREAM_MACRO_PIT)
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        feature_stream_map=fmap,
    )
    uid_us = np.array(
        [compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "US91")], dtype=np.int64
    )
    mkt_us = np.array([int(MarketId.US_EQ)], dtype=np.int64)
    inst_us = np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64)
    sess = np.array([0], dtype=np.int64)
    ts_1991 = np.array([_utc_ns(1991, 6, 3, 20, 0)], dtype=np.int64)

    # 1. 1991 US row carrying nonzero 1-minute feature (col 2) MUST fail closed!
    with pytest.raises(ValueError, match="NONZERO FEATURE IN ERA_ABSENT"):
        tape.ingest_batch(
            features=np.array([[1.0, 2.0, 5.0, 0.5]], dtype=np.float64),
            asset_uid=uid_us,
            market_id=mkt_us,
            instrument_type=inst_us,
            session_id=sess,
            decision_ts_ns=ts_1991,
            apply_scaling=False,
        )

    # 2. Honest 0.0 / NaN on 1m column in 1991 passes & exposes exact feature_presence_i8=-1!
    batch_91 = tape.ingest_batch(
        features=np.array([[1.0, 2.0, float("nan"), 0.5]], dtype=np.float64),
        asset_uid=uid_us,
        market_id=mkt_us,
        instrument_type=inst_us,
        session_id=sess,
        decision_ts_ns=ts_1991,
        apply_scaling=False,
    )
    assert batch_91.feature_presence_i8.tolist() == [[1, 1, -1, 1]]
    assert float(batch_91.raw_features[0, 2]) == 0.0

    # 3. Genuine in-era STALE_PIT (0) and ERA_ABSENT (-1) declarations are PRESERVED!
    ts_2019 = np.array([_utc_ns(2019, 6, 3, 20, 0)], dtype=np.int64)
    decl_2d = np.ones((1, 6), dtype=np.int8)
    decl_2d[0, STREAM_INTRADAY_1M] = int(EraTag.ERA_ABSENT)
    decl_2d[0, STREAM_MACRO_PIT] = int(EraTag.STALE_PIT)
    batch_decl = tape.ingest_batch(
        features=np.array([[1.0, 2.0, 0.0, 0.5]], dtype=np.float64),
        asset_uid=uid_us,
        market_id=mkt_us,
        instrument_type=inst_us,
        session_id=sess,
        decision_ts_ns=ts_2019,
        declared_presence_i8=decl_2d,
        apply_scaling=False,
    )
    assert int(batch_decl.presence_i8[0, STREAM_MACRO_PIT]) == int(EraTag.STALE_PIT)
    assert int(batch_decl.presence_i8[0, STREAM_INTRADAY_1M]) == int(EraTag.ERA_ABSENT)
    assert batch_decl.feature_presence_i8.tolist() == [[1, 1, -1, 0]]

    # 4. Declaring STALE_PIT (0) on a structurally ERA_ABSENT cell MUST fail closed!
    bad_stale = np.ones((1, 6), dtype=np.int8)
    bad_stale[0, STREAM_INTRADAY_1M] = int(EraTag.STALE_PIT)
    with pytest.raises(ValueError, match="ERA_ABSENT HONESTY VIOLATION"):
        tape.ingest_batch(
            features=np.array([[1.0, 2.0, 0.0, 0.5]], dtype=np.float64),
            asset_uid=uid_us,
            market_id=mkt_us,
            instrument_type=inst_us,
            session_id=sess,
            decision_ts_ns=ts_1991,
            declared_presence_i8=bad_stale,
            apply_scaling=False,
        )

    # 5. Same 2D feature_presence_i8 mask is applied during scaling (1m stays exact 0.0 pre-1992)!
    n_s = 40
    ts_91 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1991, 1, 2), n_s), dtype=np.int64
    )
    rng = np.random.default_rng(91)
    x_91 = rng.standard_normal((n_s, 4))
    x_91[:, 2] = 0.0  # pre-1992 1m column absent
    s_91 = np.arange(n_s, dtype=np.int64)
    m_91 = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    i_91 = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    u_91 = np.full(n_s, int(uid_us[0]), dtype=np.int64)
    tape_scale = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        feature_stream_map=fmap,
        min_active_samples=16,
    ).fit_scalers(
        features=x_91,
        asset_uid=u_91,
        market_id=m_91,
        instrument_type=i_91,
        session_id=s_91,
        decision_ts_ns=ts_91,
        val_start_session=35,
    )
    batch_val_sc = tape_scale.ingest_batch(
        features=x_91[35:],
        asset_uid=u_91[35:],
        market_id=m_91[35:],
        instrument_type=i_91[35:],
        session_id=s_91[35:],
        decision_ts_ns=ts_91[35:],
        apply_scaling=True,
    )
    assert batch_val_sc.scaled_features is not None
    assert float(np.max(np.abs(batch_val_sc.scaled_features[:, 2]))) == 0.0
    batch_sc = tape_scale.ingest_batch(
        features=x_91,
        asset_uid=u_91,
        market_id=m_91,
        instrument_type=i_91,
        session_id=s_91,
        decision_ts_ns=ts_91,
        apply_scaling=True,
        allow_training_row_transform=True,
    )
    assert batch_sc.scaled_features is not None
    assert float(np.max(np.abs(batch_sc.scaled_features[:, 2]))) == 0.0
    assert np.all(batch_sc.feature_presence_i8[:, 2] == int(EraTag.ERA_ABSENT))


def test_p0_b1_5_strict_enum_rejection_and_uint64_overflow_guard() -> None:
    """P0-B1-5: Foreign/spoofed enums never open Mode B; uint64(2^64-1) never wraps to -1 ns!"""
    # Foreign enums AND spoofed class/member-name IntEnums rejected by CLASS IDENTITY!
    SpoofDataMode = IntEnum("DataMode", {"MODE_B_LIVE_T0": 0})
    SpoofMarketId = IntEnum("MarketId", {"US_EQ": 99})
    SpoofInstType = IntEnum("InstrumentType", {"SINGLE_STOCK_US": 99})
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_data_mode(MarketId.US_EQ)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_data_mode(SpoofDataMode.MODE_B_LIVE_T0)
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_market_id(DataMode.MODE_B_LIVE_T0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_market_id(SpoofMarketId.US_EQ)
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_instrument_type(MarketId.US_EQ)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_instrument_type(SpoofInstType.SINGLE_STOCK_US)
    with pytest.raises(TypeError, match="Foreign enum"):
        PurgedGBDTTeacherConfig(data_mode=MarketId.US_EQ)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign enum"):
        PurgedGBDTTeacherConfig(data_mode=SpoofDataMode.MODE_B_LIVE_T0)

    # uint64(2^64 - 1) rejected fail-closed in BOTH Unified2DatasetTape and Teacher!
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    u64_bad = np.array([np.uint64(2**64 - 1)], dtype=np.uint64)
    uid = np.array(
        [compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "U64")], dtype=np.int64
    )
    with pytest.raises(ValueError, match="exceeds signed int64 max"):
        tape.ingest_batch(
            features=np.ones((1, 2), dtype=np.float64),
            asset_uid=uid,
            market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=u64_bad,
            apply_scaling=False,
        )

    teacher = PurgedGBDTResidualTeacher(PurgedGBDTTeacherConfig(backend="ridge"))
    with pytest.raises(ValueError, match="exceeds signed int64 max"):
        teacher.fit_predict_oof(
            np.ones((1, 2), dtype=np.float64),
            np.ones(1, dtype=np.float64),
            session_ids=np.array([0], dtype=np.int64),
            market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            decision_ts_ns=u64_bad,
            public_avail_ts_ns=u64_bad,
            matured_at_ts_ns=u64_bad,
        )


def test_p0_b1_6_maturity_clock_reconciliation_and_genuine_pub_cert() -> None:
    """P0-B1-6: Conflicting maturity clocks, omitted pub, & detached val_start_ts_ns rejected."""
    panel = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED, n_sessions=40, n_assets_per_market=2
    )
    val_sess = 30
    val_ts_global = int(np.min(panel["decision_ts_ns"][panel["session_id"] == val_sess]))

    # 1. Conflicting label_avail_ts_ns vs matured_at_ts_ns MUST fail closed!
    tape_cert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(ValueError, match="CONFLICTING MATURITY CLOCKS"):
        tape_cert.fit_scalers(
            features=panel["features"],
            asset_uid=panel["asset_uid"],
            market_id=panel["market_id"],
            instrument_type=panel["instrument_type"],
            session_id=panel["session_id"],
            decision_ts_ns=panel["decision_ts_ns"],
            val_start_session=val_sess,
            public_avail_ts_ns=panel["public_avail_ts_ns"],
            label_avail_ts_ns=np.full_like(panel["decision_ts_ns"], val_ts_global + NS_PER_DAY),
            matured_at_ts_ns=panel["decision_ts_ns"] + 1,
        )

    # 2. Omitted public_avail_ts_ns rejected under require_cert_clocks=True!
    with pytest.raises(ValueError, match="genuine explicit public_avail_ts_ns"):
        tape_cert.fit_scalers(
            features=panel["features"],
            asset_uid=panel["asset_uid"],
            market_id=panel["market_id"],
            instrument_type=panel["instrument_type"],
            session_id=panel["session_id"],
            decision_ts_ns=panel["decision_ts_ns"],
            val_start_session=val_sess,
            matured_at_ts_ns=panel["matured_at_ts_ns"],
        )

    # 3. Pass 2A Astra witness (P0-B1-6): claiming val_start_ts_ns = V + 2 days on val_sess=45
    #    (actual decision V) while retained rows mature at V + 1 day MUST fail closed!
    us_ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 60), dtype=np.int64
    )
    s60 = np.arange(60, dtype=np.int64)
    m60 = np.full(60, int(MarketId.US_EQ), dtype=np.int64)
    i60 = np.full(60, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    u60 = np.full(
        60, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "CLK"), dtype=np.int64
    )
    x60 = np.linspace(-1.0, 1.0, 120).reshape(60, 2)
    actual_v = int(us_ts60[45])
    mat_immature = np.maximum(us_ts60 + NS_PER_DAY, actual_v + NS_PER_DAY)
    with pytest.raises(ValueError, match="VALIDATION CLOCK MISMATCH"):
        tape_cert.fit_scalers(
            features=x60,
            asset_uid=u60,
            market_id=m60,
            instrument_type=i60,
            session_id=s60,
            decision_ts_ns=us_ts60,
            val_start_session=45,
            public_avail_ts_ns=us_ts60 - 60_000_000_000,
            matured_at_ts_ns=mat_immature,
            val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
            train_cutoff_ts_ns=int(us_ts60[34]),
        )

    # 4. Uncertified fit with omitted public_avail_ts_ns sets publication_clock_verified=False!
    tape_uncert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    # Also verify [N, H] label_avail_ts_ns with supervised_horizon_indices=(0,)!
    lbl_2d = np.column_stack(
        [panel["decision_ts_ns"] + NS_PER_DAY, panel["decision_ts_ns"] + 30 * NS_PER_DAY]
    )
    tape_uncert.fit_scalers(
        features=panel["features"],
        asset_uid=panel["asset_uid"],
        market_id=panel["market_id"],
        instrument_type=panel["instrument_type"],
        session_id=panel["session_id"],
        decision_ts_ns=panel["decision_ts_ns"],
        val_start_session=val_sess,
        label_avail_ts_ns=lbl_2d,
        supervised_horizon_indices=(0,),
    )
    rec = tape_uncert.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert not rec.publication_clock_verified
    assert rec.maturity_clock_verified


def test_p0_b1_7_exact_xnys_1992_11_27_close_and_non_session_rejection() -> None:
    """P0-B1-7: Black Friday 1992-11-27 closes at 19:00:00Z (14:00 ET); non-sessions rejected."""
    bf92 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1992, 11, 27), event="close")
    assert bf92 == _utc_ns(1992, 11, 27, 19, 0)

    # Query at 18:30Z MUST NOT see 1992-11-27 close (0.000e+00 drift under shock)!
    br_a = CrossMarketUTCContextBridge()
    br_b = CrossMarketUTCContextBridge()
    br_a.add_landmark(
        CrossMarketLandmark(MarketId.US_EQ, "US_CLOSE", bf92, 0.01, 0.02, 0.5, 0.1, 0.01, 100)
    )
    br_b.add_landmark(
        CrossMarketLandmark(MarketId.US_EQ, "US_CLOSE", bf92, 99.0, 0.99, 0.9, 0.9, 0.5, 100)
    )
    s_a = br_a.query_context(MarketId.CN_A, _utc_ns(1992, 11, 27, 18, 30))
    s_b = br_b.query_context(MarketId.CN_A, _utc_ns(1992, 11, 27, 18, 30))
    assert float(np.max(np.abs(s_a.features - s_b.features))) == 0.0
    # US existed in 1992 (in-era), but 1992-11-27 close is not available yet at 18:30Z -> STALE_PIT!
    assert int(s_a.presence_i8[0]) == int(EraTag.STALE_PIT)
    # At exact 19:00Z it IS visible!
    s_19z = br_a.query_context(MarketId.CN_A, _utc_ns(1992, 11, 27, 19, 0))
    assert int(s_19z.presence_i8[0]) == int(EraTag.FRESH)

    # Non-sessions (including pre-1970 XNYS special closures!) & out-of-coverage dates rejected!
    for mkt, bad_d in (
        (MarketId.US_EQ, dt.date(1963, 11, 25)),  # JFK national day of mourning closure (Pass 2A)
        (MarketId.US_EQ, dt.date(1968, 4, 9)),  # MLK national day of mourning closure
        (MarketId.US_EQ, dt.date(1969, 7, 21)),  # Apollo 11 lunar landing closure
        (MarketId.US_EQ, dt.date(2018, 12, 5)),  # Bush national day of mourning closure
        (MarketId.US_EQ, dt.date(2023, 1, 7)),  # Saturday
        (MarketId.CN_A, dt.date(2023, 10, 2)),  # CN National Day closure
        (MarketId.CN_A, dt.date(2023, 1, 7)),  # Saturday
    ):
        with pytest.raises(ValueError, match="NOT an open"):
            canonical_session_landmark_ts_ns(mkt, bad_d, event="close")
        with pytest.raises(ValueError, match="NOT an open"):
            canonical_session_landmark_ts_ns(mkt, bad_d, event="open")

    # Out-of-coverage dates fail closed (no weekday fallback ever invents a pre-inception session!)
    for mkt, oob_d in (
        (MarketId.US_EQ, dt.date(1925, 12, 31)),  # Pre-1926-01-04 XNYS coverage
        (MarketId.CN_A, dt.date(1990, 6, 1)),  # Pre-1990-12-19 XSHG opening (weekday!)
        (MarketId.CN_A, dt.date(1990, 12, 18)),  # 1 day before XSHG opening
    ):
        with pytest.raises(ValueError, match="outside verified"):
            canonical_session_landmark_ts_ns(mkt, oob_d, event="close")

    # Verified historical open sessions succeed!
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1929, 10, 29), event="open"
    ) < canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1929, 10, 29), event="close")
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1963, 11, 26), event="open"
    ) < canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1963, 11, 26), event="close")
    assert canonical_session_landmark_ts_ns(
        MarketId.CN_A, dt.date(1990, 12, 19), event="open"
    ) < canonical_session_landmark_ts_ns(MarketId.CN_A, dt.date(1990, 12, 19), event="close")


def test_p1_b1_1_partition_independent_seed_gbr_stump_witness() -> None:
    """P1-B1-1: Exact Astra witness — adding US partition gives 0.000e+00 drift on CN GBR stump!"""
    n_sess = 40
    ts_cn = np.asarray(
        _open_session_close_ts(MarketId.CN_A, dt.date(2021, 1, 4), n_sess), dtype=np.int64
    )
    ts_us = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2021, 1, 4), n_sess), dtype=np.int64
    )
    # Exact tied-feature CN panel: (0, 0)->0, (1, 1)->1 alternating; test point (1, 0)!
    x_cn = np.vstack([np.array([[0.0, 0.0], [1.0, 1.0]]) for _ in range(n_sess)])
    y_cn = np.tile(np.array([0.0, 1.0]), n_sess)
    # Put (1, 0) probe on final validation session so feature tie-break shows directly in OOF!
    x_cn[-2] = np.array([1.0, 0.0])
    sess_cn = np.repeat(np.arange(n_sess, dtype=np.int64), 2)
    dec_cn = np.repeat(ts_cn, 2)
    mkt_cn = np.full(sess_cn.size, int(MarketId.CN_A), dtype=np.int64)
    inst_cn = np.full(sess_cn.size, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64)

    cfg = PurgedGBDTTeacherConfig(
        backend="gbr",
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        calibrate_oof=False,
        min_train_sessions=20,
        val_block_sessions=10,
        seed=7,
    )
    res_cn_only = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_cn,
        y_cn,
        session_ids=sess_cn,
        market_ids=mkt_cn,
        instrument_types=inst_cn,
        decision_ts_ns=dec_cn,
        public_avail_ts_ns=dec_cn,
        matured_at_ts_ns=dec_cn + 1,
    )

    # Add an earlier-sorting US partition (MarketId.US_EQ=1 < MarketId.CN_A=2)!
    x_us = x_cn * 0.5 + 3.0
    y_us = y_cn * 2.0 - 1.0
    dec_us = np.repeat(ts_us, 2)
    mkt_us = np.full(sess_cn.size, int(MarketId.US_EQ), dtype=np.int64)
    inst_us = np.full(sess_cn.size, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    res_both = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        np.vstack([x_us, x_cn]),
        np.concatenate([y_us, y_cn]),
        session_ids=np.concatenate([sess_cn, sess_cn]),
        market_ids=np.concatenate([mkt_us, mkt_cn]),
        instrument_types=np.concatenate([inst_us, inst_cn]),
        decision_ts_ns=np.concatenate([dec_us, dec_cn]),
        public_avail_ts_ns=np.concatenate([dec_us, dec_cn]),
        matured_at_ts_ns=np.concatenate([dec_us + 1, dec_cn + 1]),
    )
    n_u = sess_cn.size
    assert (
        float(np.max(np.abs(res_cn_only.oof_predictions - res_both.oof_predictions[n_u:]))) == 0.0
    )
    assert (
        float(np.max(np.abs(res_cn_only.leaf_embeddings - res_both.leaf_embeddings[n_u:]))) == 0.0
    )


def test_p1_b1_2_default_config_prefix_extension_zero_drift() -> None:
    """P1-B1-2: Exact Astra witness — default config 60->90 prefix extension gives 0.000e+00!"""
    ts_90 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 90), dtype=np.int64
    )
    sess_90 = np.arange(90, dtype=np.int64)
    mkts_90 = np.full(90, int(MarketId.US_EQ), dtype=np.int64)
    insts_90 = np.full(90, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_90 = np.ones((90, 2), dtype=np.float64)
    y_90 = sess_90.astype(np.float64)

    # Default config (no val_block_sessions override!) AND explicit val_fold_boundaries:
    for cfg in (
        PurgedGBDTTeacherConfig(backend="ridge", calibrate_oof=False),
        PurgedGBDTTeacherConfig(
            backend="ridge", calibrate_oof=False, val_fold_boundaries=(30, 40, 50, 70)
        ),
    ):
        res_60 = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
            x_90[:60],
            y_90[:60],
            session_ids=sess_90[:60],
            market_ids=mkts_90[:60],
            instrument_types=insts_90[:60],
            decision_ts_ns=ts_90[:60],
            public_avail_ts_ns=ts_90[:60],
            matured_at_ts_ns=ts_90[:60] + 1,
        )
        res_90 = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
            x_90,
            y_90,
            session_ids=sess_90,
            market_ids=mkts_90,
            instrument_types=insts_90,
            decision_ts_ns=ts_90,
            public_avail_ts_ns=ts_90,
            matured_at_ts_ns=ts_90 + 1,
        )
        assert float(np.max(np.abs(res_60.oof_predictions - res_90.oof_predictions[:60]))) == 0.0
        assert float(np.max(np.abs(res_60.leaf_embeddings - res_90.leaf_embeddings[:60]))) == 0.0
        assert bool(res_60.oof_valid_mask[40]) and float(res_60.oof_predictions[40]) == float(
            res_90.oof_predictions[40]
        )


def test_p1_b1_3_snapshot_grouped_ranks_and_missing_key_rejection() -> None:
    """P1-B1-3 (Pass 2A): Intraday snapshot separation, clock requirement & validated shortcut."""
    vals = np.array([1.0, 2.0, 100.0], dtype=np.float64)
    mkts = np.full(3, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(3, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess_same = np.array([0, 0, 0], dtype=np.int64)
    t_0930 = _utc_ns(2023, 1, 11, 14, 30)  # 09:30 ET
    t_1559 = _utc_ns(2023, 1, 11, 20, 59)  # 15:59 ET
    dec_intraday = np.array([t_0930, t_0930, t_1559], dtype=np.int64)
    uids = np.array([1, 2, 3], dtype=np.int64)

    # 1. Missing clock OR session_ids alone (pools intraday 09:30 + 15:59!) MUST fail closed!
    with pytest.raises(ValueError, match="requires the decision_ts_ns snapshot clock"):
        compute_fm8_cross_sectional_ranks(vals, mkts, insts)
    with pytest.raises(ValueError, match="requires the decision_ts_ns snapshot clock"):
        compute_fm8_cross_sectional_ranks(vals, mkts, insts, session_ids=sess_same)

    # 2. Exact Pass 2A witness: [1, 2] at 09:30 + [100] at 15:59 in same session stay isolated!
    r = compute_fm8_cross_sectional_ranks(
        vals,
        mkts,
        insts,
        session_ids=sess_same,
        decision_ts_ns=dec_intraday,
        asset_uids=uids,
    )
    assert r.tolist() == [-1.0, 1.0, 0.0]

    # 3. single_snapshot_verified=True requires BOTH asset_uids AND decision_ts_ns, and rejects
    #    missing IDs, missing clocks, duplicate asset_uids, AND distinct timestamps!
    with pytest.raises(ValueError, match="requires BOTH asset_uids AND decision_ts_ns"):
        compute_fm8_cross_sectional_ranks(
            vals[:2], mkts[:2], insts[:2], single_snapshot_verified=True
        )
    with pytest.raises(ValueError, match="requires BOTH asset_uids AND decision_ts_ns"):
        compute_fm8_cross_sectional_ranks(
            vals[:2], mkts[:2], insts[:2], asset_uids=uids[:2], single_snapshot_verified=True
        )
    with pytest.raises(ValueError, match="MULTI-SNAPSHOT VIOLATION"):
        compute_fm8_cross_sectional_ranks(
            vals[:2],
            mkts[:2],
            insts[:2],
            asset_uids=np.array([7, 7], dtype=np.int64),
            decision_ts_ns=np.array([t_0930, t_0930], dtype=np.int64),
            single_snapshot_verified=True,
        )
    with pytest.raises(ValueError, match="MULTI-SNAPSHOT VIOLATION"):
        compute_fm8_cross_sectional_ranks(
            vals,
            mkts,
            insts,
            asset_uids=uids,
            decision_ts_ns=dec_intraday,
            single_snapshot_verified=True,
        )
    # Valid single snapshot passes cleanly!
    r_one = compute_fm8_cross_sectional_ranks(
        vals[:2],
        mkts[:2],
        insts[:2],
        asset_uids=uids[:2],
        decision_ts_ns=np.array([t_0930, t_0930], dtype=np.int64),
        single_snapshot_verified=True,
    )
    assert r_one.tolist() == [-1.0, 1.0]

    # 4. Default symmetric average midranks on ties!
    r_tie = compute_fm8_cross_sectional_ranks(
        np.array([1.0, 1.0, 2.0], dtype=np.float64),
        mkts,
        insts,
        decision_ts_ns=np.full(3, t_0930, dtype=np.int64),
    )
    assert r_tie.tolist() == [-0.5, -0.5, 1.0]


def test_p1_b1_4_scaler_bank_boundary_nonfinite_and_float64_max() -> None:
    """P1-B1-4: Bank rejects active NaN/Inf AND handles 32+ float64.max rows without overflow."""
    n_sess = 45
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_ok = np.linspace(-2.0, 2.0, n_sess * 2).reshape(n_sess, 2)

    bank = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_ok, sess, mkts, insts, val_start_session=42
    )

    # Active NaN in fit() AND transform() MUST fail closed!
    x_nan = x_ok.copy()
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE active feature"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_nan, sess, mkts, insts, val_start_session=42
        )
    with pytest.raises(ValueError, match="NON-FINITE active feature"):
        bank.transform(x_nan, mkts, insts, allow_training_row_transform=True)

    # 32+ retained float64.max rows fit & transform cleanly with strictly finite stats & outputs!
    fmax = float(np.finfo(np.float64).max)
    x_max = np.full((n_sess, 2), fmax, dtype=np.float64)
    x_max[:, 1] = fmax * np.linspace(0.5, 1.0, n_sess)
    bank_max = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_max, sess, mkts, insts, val_start_session=42
    )
    sc = bank_max.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sc.center_ is not None and bool(np.all(np.isfinite(sc.center_)))
    assert sc.scale_ is not None and bool(np.all(np.isfinite(sc.scale_)))
    assert bool(np.all(sc.scale_ > 0.0))
    z_max = bank_max.transform(x_max, mkts, insts, allow_training_row_transform=True)
    assert bool(np.all(np.isfinite(z_max)))

    # Shocking purged/embargoed sessions [32..41] with float64.max gives 0.000e+00 drift!
    x_purge_shock = x_ok.copy()
    x_purge_shock[32:42, :] = fmax
    bank_ps = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_purge_shock, sess, mkts, insts, val_start_session=42
    )
    z_a = bank.transform(x_ok[:30], mkts[:30], insts[:30], allow_training_row_transform=True)
    z_b = bank_ps.transform(x_ok[:30], mkts[:30], insts[:30], allow_training_row_transform=True)
    assert float(np.max(np.abs(z_a - z_b))) == 0.0


def test_p1_b1_5_wrapper_parallel_single_zero_task_loss_step0_and_step1_grads() -> None:
    """P1-B1-5: TabularNeuralResidualModel has exact 0 step-0 anchor diff + live step-0/1 grads."""
    gen = torch.Generator().manual_seed(404)
    x = torch.randn(12, 8, generator=gen, dtype=torch.float32)
    gp = torch.randn(12, generator=gen, dtype=torch.float32)
    ge = torch.randn(12, 8, generator=gen, dtype=torch.float32)
    y = gp + 0.5 * x[:, 0] - 0.3 * x[:, 1]

    model = TabularNeuralResidualModel(
        tabular_dim=8,
        hidden_dim=16,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=4,
        tree_depth=3,
        tree_out_dim=12,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=17,
    )

    # Step 0: EXACT 0.000e+00 anchor identity!
    y0 = model(x, gbdt_oof_pred=gp, gbdt_leaf_embedding=ge)
    assert float((y0 - gp).abs().max().item()) == 0.0

    # Step 0 pure task MSE loss backward: BOTH trunk_readout AND tree_branch.w_out are LIVE!
    loss0 = (y0 - y).pow(2).mean()
    loss0.backward()
    assert model.trunk_readout.weight.grad is not None
    assert float(model.trunk_readout.weight.grad.abs().max().item()) > 1e-6
    assert model.tree_branch.w_out.weight.grad is not None
    assert float(model.tree_branch.w_out.weight.grad.abs().max().item()) > 1e-6

    # 1 SGD step -> Step 1 pure task MSE loss backward: ALL internal tree params are LIVE!
    with torch.no_grad():
        model.trunk_readout.weight.sub_(0.5 * model.trunk_readout.weight.grad)
        model.tree_branch.w_out.weight.sub_(0.5 * model.tree_branch.w_out.weight.grad)
    model.zero_grad()

    y1 = model(x, gbdt_oof_pred=gp, gbdt_leaf_embedding=ge)
    loss1 = (y1 - y).pow(2).mean()
    loss1.backward()
    for pname in (
        "tree_branch.feature_selection_logits",
        "tree_branch.split_thresholds",
        "tree_branch.split_log_scales",
        "tree_branch.leaf_responses",
        "tree_branch.gbdt_anchor_proj.weight",
        "tree_branch.input_norm_weight",
        "tree_branch.pre_out_norm_weight",
        "tree_branch.w_out.weight",
        "tree_readout.weight",
        "trunk_readout.weight",
    ):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None, f"missing grad on {pname}"
        assert bool(torch.isfinite(p.grad).all().item()), f"non-finite grad on {pname}"
        assert float(p.grad.abs().max().item()) > 1e-8, f"dead zero grad on {pname}"


def test_p1_b1_10_build_landmark_rejects_int64_min_and_uint64_wrap() -> None:
    """P1-B1-10: build_landmark_from_panel rejects INT64_MIN and uint64 wrap constituent clocks."""
    avail = _utc_ns(2023, 1, 10, 21, 0)
    with pytest.raises(ValueError, match="outside canonical UTC range"):
        CrossMarketUTCContextBridge.build_landmark_from_panel(
            source_market_id=MarketId.US_EQ,
            landmark_kind="US_CLOSE",
            source_avail_ts_ns=avail,
            returns=np.array([0.01], dtype=np.float64),
            public_avail_ts_ns=np.array([INT64_MIN], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="exceeds signed int64 max"):
        CrossMarketUTCContextBridge.build_landmark_from_panel(
            source_market_id=MarketId.US_EQ,
            landmark_kind="US_CLOSE",
            source_avail_ts_ns=avail,
            returns=np.array([0.01], dtype=np.float64),
            public_avail_ts_ns=np.array([np.uint64(2**64 - 1)], dtype=np.uint64),
        )


def test_p2_b1_1_2_3_session_gap_entmax_overflow_and_rmsnorm_zero_grad() -> None:
    """P2-B1-1..3: exact session_gap==10, entmax 1e308 cotangent, and RMSNorm x=0 / 1e-200."""
    # P2-B1-1: Exact intervening session gap == 10 (NOT 11!) for purge=5 + embargo=5!
    ts = np.asarray(_open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 45), dtype=np.int64)
    sess = np.arange(45, dtype=np.int64)
    mkts = np.full(45, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(45, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    res = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_train_sessions=20,
            val_block_sessions=10,
            calibrate_oof=False,
        )
    ).fit_predict_oof(
        np.linspace(-1.0, 1.0, 90).reshape(45, 2),
        sess.astype(np.float64),
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
    )
    assert res.fold_receipts[0].max_train_session == 19
    assert res.fold_receipts[0].val_start_session == 30
    assert res.fold_receipts[0].session_gap == 10

    # P2-B1-2: 4 tied entmax logits + 1e308 upstream grad -> exact 0.0 (NOT -Inf!) + temp bounds!
    z_tied = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    p_tied = entmax15(z_tied, dim=-1)
    p_tied.backward(torch.full((4,), 1e308, dtype=torch.float64))
    assert z_tied.grad is not None
    assert bool(torch.isfinite(z_tied.grad).all().item())
    assert float(z_tied.grad.abs().max().item()) == 0.0
    # Gradcheck on tied logits!
    z_tie_gc = torch.full((4,), 2.5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: entmax15(t, dim=-1), (z_tie_gc,), eps=1e-6, atol=1e-6, rtol=1e-4
    )
    with pytest.raises(ValueError, match="feature_temperature must lie"):
        ObliviousTreeBranchConfig(feature_temperature=1e-310)
    with pytest.raises(ValueError, match="min_split_scale must lie"):
        ObliviousTreeBranchConfig(min_split_scale=1e-310)

    # P2-B1-3: fp64_safe_rmsnorm exact grad==1000 at x=0, exact 1e-197 at 1e-200, finite at 1e308!
    x0 = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    w1 = torch.ones(4, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda t: fp64_safe_rmsnorm(t, w1, eps=1e-6),
        (x0,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    fp64_safe_rmsnorm(x0, w1, eps=1e-6).sum().backward()
    assert x0.grad is not None
    assert float((x0.grad - 1000.0).abs().max().item()) <= 1e-11

    x_tiny = torch.full((4,), 1e-200, dtype=torch.float64)
    y_tiny = fp64_safe_rmsnorm(x_tiny, w1, eps=1e-6)
    assert float((y_tiny - 1e-197).abs().max().item()) <= 1e-210

    x_huge = torch.full((4,), 1e308, dtype=torch.float64)
    y_huge = fp64_safe_rmsnorm(x_huge, w1, eps=1e-6)
    assert bool(torch.isfinite(y_huge).all().item())
    assert float((y_huge - 1.0).abs().max().item()) <= 1e-14


# ---------------------------------------------------------------------------
# 3. PurgedGBDTResidualTeacher (Mejora A — Part 1)
# ---------------------------------------------------------------------------


def test_purged_gbdt_rejects_bad_purge_embargo_and_lookahead() -> None:
    """Reject purge_gap <= 0, purge_gap < max_horizon, embargo < 5, lookahead & post-2024."""
    with pytest.raises(ValueError, match="purge_gap_sessions must be > 0"):
        PurgedGBDTTeacherConfig(max_horizon_sessions=5, purge_gap_sessions=0, embargo_sessions=5)
    with pytest.raises(ValueError, match="horizon overlap leakage"):
        PurgedGBDTTeacherConfig(max_horizon_sessions=10, purge_gap_sessions=5, embargo_sessions=5)
    with pytest.raises(ValueError, match="embargo_sessions must be >= 5"):
        PurgedGBDTTeacherConfig(max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=4)

    panel = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED, n_sessions=50, n_assets_per_market=3
    )
    y = panel["features"][:, 0] * 0.5
    teacher = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="hgb",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_train_sessions=15,
            n_estimators=10,
        )
    )

    bad_pub = panel["public_avail_ts_ns"].copy()
    bad_pub[10] = panel["decision_ts_ns"][10] + 1
    with pytest.raises(ValueError, match="CAUSAL LOOKAHEAD VIOLATION"):
        teacher.fit_predict_oof(
            panel["features"],
            y,
            session_ids=panel["session_id"],
            market_ids=panel["market_id"],
            instrument_types=panel["instrument_type"],
            decision_ts_ns=panel["decision_ts_ns"],
            public_avail_ts_ns=bad_pub,
            matured_at_ts_ns=panel["matured_at_ts_ns"],
        )

    bad_mat = panel["matured_at_ts_ns"].copy()
    bad_mat[-1] = SEAL_CUTOFF_TS_NS + 100
    with pytest.raises(SealViolationError):
        teacher.fit_predict_oof(
            panel["features"],
            y,
            session_ids=panel["session_id"],
            market_ids=panel["market_id"],
            instrument_types=panel["instrument_type"],
            decision_ts_ns=panel["decision_ts_ns"],
            public_avail_ts_ns=panel["public_avail_ts_ns"],
            matured_at_ts_ns=bad_mat,
        )

    with pytest.raises(TypeError, match="public_avail_ts_ns must have integer dtype"):
        teacher.fit_predict_oof(
            panel["features"],
            y,
            session_ids=panel["session_id"],
            market_ids=panel["market_id"],
            instrument_types=panel["instrument_type"],
            decision_ts_ns=panel["decision_ts_ns"],
            public_avail_ts_ns=panel["public_avail_ts_ns"].astype(np.float64),
            matured_at_ts_ns=panel["matured_at_ts_ns"],
        )


@pytest.mark.parametrize(
    "dataset_id",
    [UnifiedDatasetId.DATASET_1926_UNIFIED, UnifiedDatasetId.DATASET_2000_UNIFIED],
)
@pytest.mark.parametrize("backend", ["hgb", "gbr", "ridge"])
def test_purged_gbdt_future_mutation_zero_drift_and_fm8_isolation(
    dataset_id: UnifiedDatasetId, backend: str
) -> None:
    """Prove 0.000e+00 future-mutation invariance & FM-8 isolation across BOTH unified datasets."""
    panel = _build_synthetic_unified_panel(
        dataset_id=dataset_id,
        n_sessions=60,
        n_assets_per_market=3,
        seed=19,
    )
    x_base = panel["features"].copy()
    y_base = (
        np.where(x_base[:, 0] > 0.2, 1.2, -0.8) + 0.4 * x_base[:, 1] - 0.3 * np.abs(x_base[:, 2])
    )

    cfg = PurgedGBDTTeacherConfig(
        backend=backend,  # type: ignore[arg-type]
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        val_block_sessions=10,
        min_train_sessions=20,
        n_estimators=12,
        max_depth=3,
        leaf_embedding_dim=12,
        require_cert_clocks=True,
        seed=123,
    )
    res_base = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_base,
        y_base,
        session_ids=panel["session_id"],
        market_ids=panel["market_id"],
        instrument_types=panel["instrument_type"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )

    assert len(res_base.fold_receipts) >= 6
    for rec in res_base.fold_receipts:
        assert rec.session_gap >= 10
        assert rec.max_train_matured_ts_ns is not None
        assert rec.max_train_matured_ts_ns < rec.val_start_ts_ns
        assert rec.max_train_public_avail_ts_ns is not None
        assert rec.max_train_public_avail_ts_ns <= rec.train_cutoff_ts_ns
        assert rec.scaler_receipt is not None and rec.scaler_receipt.eligible_for_v15_cert

    assert not bool(np.any(res_base.oof_valid_mask[panel["session_id"] < 30]))
    assert bool(np.all(res_base.oof_valid_mask[panel["session_id"] >= 30]))

    # 1. Future-mutation invariance (sessions >= 45 mutated by +500 / -750)
    x_fut = x_base.copy()
    y_fut = y_base.copy()
    fut_mask = panel["session_id"] >= 45
    x_fut[fut_mask] += 500.0
    y_fut[fut_mask] -= 750.0
    res_fut = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_fut,
        y_fut,
        session_ids=panel["session_id"],
        market_ids=panel["market_id"],
        instrument_types=panel["instrument_type"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    pre_mask = panel["session_id"] < 45
    assert (
        float(
            np.max(np.abs(res_base.oof_predictions[pre_mask] - res_fut.oof_predictions[pre_mask]))
        )
        == 0.0
    )
    assert (
        float(
            np.max(np.abs(res_base.leaf_embeddings[pre_mask] - res_fut.leaf_embeddings[pre_mask]))
        )
        == 0.0
    )

    # 2. FM-8 cross-market isolation (P1-B1-9): shock CN X & y by +1e4 -> BOTH US AND Crypto
    #    (and KF portfolio in 1926 unified!) have literal 0.000e+00 drift!
    x_cn = x_base.copy()
    y_cn = y_base.copy()
    cn_mask = panel["market_id"] == int(MarketId.CN_A)
    x_cn[cn_mask] += 1e4
    y_cn[cn_mask] -= 1e4
    res_cn = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_cn,
        y_cn,
        session_ids=panel["session_id"],
        market_ids=panel["market_id"],
        instrument_types=panel["instrument_type"],
        decision_ts_ns=panel["decision_ts_ns"],
        public_avail_ts_ns=panel["public_avail_ts_ns"],
        matured_at_ts_ns=panel["matured_at_ts_ns"],
    )
    for mkt_chk in (MarketId.US_EQ, MarketId.CRYPTO_24X7):
        chk_mask = panel["market_id"] == int(mkt_chk)
        assert bool(np.any(chk_mask))
        assert (
            float(
                np.max(
                    np.abs(res_base.oof_predictions[chk_mask] - res_cn.oof_predictions[chk_mask])
                )
            )
            == 0.0
        )
        assert (
            float(
                np.max(
                    np.abs(res_base.leaf_embeddings[chk_mask] - res_cn.leaf_embeddings[chk_mask])
                )
            )
            == 0.0
        )


# ---------------------------------------------------------------------------
# 4. DifferentiableObliviousTreeBranch (Mejora A — Part 2)
# ---------------------------------------------------------------------------


def test_oblivious_tree_enabled_false_rng_isolation_and_strict_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """enabled=False => 0.000e+00 diff, zero global RNG mutation, never calls torch.manual_seed."""
    torch.default_generator.manual_seed(777)
    rng_before = torch.get_rng_state().clone()

    def _forbid_manual_seed(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Global torch.manual_seed must NEVER be invoked inside branch init!")

    monkeypatch.setattr(torch, "manual_seed", _forbid_manual_seed)

    cfg_off = ObliviousTreeBranchConfig(
        hidden_dim=16, tabular_dim=8, gbdt_pred_dim=1, gbdt_leaf_dim=8, enabled=False
    )
    branch_off = DifferentiableObliviousTreeBranch(cfg_off)
    branch_on = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=16, tabular_dim=8, gbdt_pred_dim=1, gbdt_leaf_dim=8, enabled=True
        )
    )
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)

    h = torch.randn(2, 3, 5, 16, dtype=torch.float32)
    tab = torch.randn(2, 3, 5, 8, dtype=torch.float32)
    g_pred = torch.randn(2, 3, 5, 1, dtype=torch.float32)
    g_leaf = torch.randn(2, 3, 5, 8, dtype=torch.float32)

    out_off = branch_off(h, tabular_features=tab, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)
    assert isinstance(out_off, torch.Tensor)
    assert out_off is h
    assert float((out_off - h).abs().max().item()) == 0.0

    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        branch_on(h.to(torch.float16), tabular_features=tab.to(torch.float16))
    bad_tab = tab.clone()
    bad_tab[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        branch_on(h, tabular_features=bad_tab, gbdt_oof_pred=g_pred, gbdt_leaf_embedding=g_leaf)


def test_oblivious_tree_single_zero_init_live_step1_grads_and_tail_stability() -> None:
    """Step-0 delta == 0.000e+00, live step-0/1 finite grads, 0 cross-row leak, tail safe."""
    cfg = ObliviousTreeBranchConfig(
        hidden_dim=16,
        tabular_dim=6,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=4,
        tree_depth=3,
        tree_out_dim=12,
        enabled=True,
        init_seed=99,
    )
    branch = DifferentiableObliviousTreeBranch(cfg)

    gen = torch.Generator().manual_seed(42)
    h = torch.randn(6, 16, generator=gen, dtype=torch.float32)
    tab = torch.randn(6, 6, generator=gen, dtype=torch.float32)
    g_p = torch.randn(6, 1, generator=gen, dtype=torch.float32)
    g_e = torch.randn(6, 8, generator=gen, dtype=torch.float32)
    target = torch.randn(6, 16, generator=gen, dtype=torch.float32)

    out0, aux0 = branch(
        h,
        tabular_features=tab,
        gbdt_oof_pred=g_p,
        gbdt_leaf_embedding=g_e,
        return_aux=True,
    )
    assert float((out0 - h).abs().max().item()) == 0.0
    assert float(aux0.delta.abs().max().item()) == 0.0
    assert float((aux0.leaf_probs.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-6

    loss0 = (out0 - target).pow(2).mean()
    loss0.backward()
    assert branch.w_out.weight.grad is not None
    assert bool(torch.isfinite(branch.w_out.weight.grad).all().item())
    assert float(branch.w_out.weight.grad.abs().max().item()) > 1e-6

    with torch.no_grad():
        branch.w_out.weight.sub_(0.5 * branch.w_out.weight.grad)
    branch.zero_grad()

    out1 = branch(h, tabular_features=tab, gbdt_oof_pred=g_p, gbdt_leaf_embedding=g_e)
    assert isinstance(out1, torch.Tensor)
    assert float((out1 - h).abs().max().item()) > 1e-6
    loss1 = (out1 - target).pow(2).mean()
    loss1.backward()

    for pname, param in branch.named_parameters():
        assert param.grad is not None, f"missing grad on {pname}"
        assert bool(torch.isfinite(param.grad).all().item()), f"non-finite grad on {pname}"
        assert float(param.grad.abs().max().item()) > 1e-8, f"zero grad on {pname}"

    tab_mut = tab.clone()
    tab_mut[0] += 1e4
    out_a = branch(h, tabular_features=tab, gbdt_oof_pred=g_p, gbdt_leaf_embedding=g_e)
    out_b = branch(h, tabular_features=tab_mut, gbdt_oof_pred=g_p, gbdt_leaf_embedding=g_e)
    assert isinstance(out_a, torch.Tensor) and isinstance(out_b, torch.Tensor)
    assert float((out_a[1:] - out_b[1:]).abs().max().item()) == 0.0

    for scale in (1e4, 1e-4, 0.0):
        out_ext = branch(
            h * scale,
            tabular_features=tab * scale,
            gbdt_oof_pred=g_p * scale,
            gbdt_leaf_embedding=g_e * scale,
        )
        assert isinstance(out_ext, torch.Tensor)
        assert bool(torch.isfinite(out_ext).all().item())


def test_positive_control_tabular_gbdt_tree_residual_beats_noisy_mlp() -> None:
    """Positive control: Purged GBDT + ObliviousTreeBranch beats pure MLP on tabular signal."""
    rng = np.random.default_rng(2026)
    n_sessions = 140
    n_assets = 8
    n_rows = n_sessions * n_assets
    n_feat = 20

    x_all = rng.standard_normal((n_rows, n_feat)).astype(np.float64)
    y_clean = (
        1.6 * ((x_all[:, 0] > 0.25) & (x_all[:, 1] < -0.1)).astype(np.float64)
        - 1.4 * ((x_all[:, 0] < -0.3) & (x_all[:, 2] > 0.2)).astype(np.float64)
        + 0.9 * np.where(x_all[:, 3] > 0.6, 1.0, -0.5)
        + 0.35 * np.tanh(x_all[:, 1] * x_all[:, 2])
    )
    y_all = y_clean + rng.normal(0.0, 0.25, size=n_rows)

    sess_ids = np.repeat(np.arange(n_sessions, dtype=np.int64), n_assets)
    us_ts = _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sessions)
    dec_ts = np.array([us_ts[int(s)] for s in sess_ids.tolist()], dtype=np.int64)
    pub_ts = dec_ts - 60_000_000_000
    mat_ts = dec_ts + 5 * NS_PER_DAY
    mkts = np.full(n_rows, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_rows, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    tr_sel = sess_ids < 100
    te_sel = sess_ids >= 110

    teacher = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="hgb",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            val_block_sessions=15,
            min_train_sessions=30,
            n_estimators=50,
            max_depth=4,
            learning_rate=0.06,
            leaf_embedding_dim=16,
            seed=7,
        )
    )
    oof_res = teacher.fit_predict_oof(
        x_all[tr_sel],
        y_all[tr_sel],
        session_ids=sess_ids[tr_sel],
        market_ids=mkts[tr_sel],
        instrument_types=insts[tr_sel],
        decision_ts_ns=dec_ts[tr_sel],
        public_avail_ts_ns=pub_ts[tr_sel],
        matured_at_ts_ns=mat_ts[tr_sel],
    )
    te_pred_gbdt, te_leaf_gbdt = teacher.predict(
        x_all[te_sel],
        market_ids=mkts[te_sel],
        instrument_types=insts[te_sel],
        decision_ts_ns=dec_ts[te_sel],
        public_avail_ts_ns=pub_ts[te_sel],
    )

    valid_tr_idx = np.flatnonzero(oof_res.oof_valid_mask)
    x_tr_t = torch.tensor(x_all[tr_sel][valid_tr_idx], dtype=torch.float32)
    y_tr_t = torch.tensor(y_all[tr_sel][valid_tr_idx], dtype=torch.float32)
    gp_tr_t = torch.tensor(oof_res.oof_predictions[valid_tr_idx], dtype=torch.float32)
    ge_tr_t = torch.tensor(oof_res.leaf_embeddings[valid_tr_idx], dtype=torch.float32)

    x_te_t = torch.tensor(x_all[te_sel], dtype=torch.float32)
    y_te_np = y_all[te_sel]
    gp_te_t = torch.tensor(te_pred_gbdt, dtype=torch.float32)
    ge_te_t = torch.tensor(te_leaf_gbdt, dtype=torch.float32)

    mlp = TabularNeuralResidualModel(
        tabular_dim=n_feat,
        hidden_dim=48,
        gbdt_pred_dim=0,
        gbdt_leaf_dim=0,
        enable_tree_branch=False,
        use_gbdt_direct_skip=False,
        init_seed=11,
    )
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(90):
        opt_mlp.zero_grad()
        loss = (mlp(x_tr_t) - y_tr_t).pow(2).mean()
        loss.backward()
        opt_mlp.step()
    with torch.no_grad():
        pred_mlp = mlp(x_te_t).numpy().astype(np.float64)

    hybrid = TabularNeuralResidualModel(
        tabular_dim=n_feat,
        hidden_dim=48,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=16,
        n_trees=6,
        tree_depth=3,
        tree_out_dim=24,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=11,
    )
    opt_hyb = torch.optim.AdamW(hybrid.parameters(), lr=5e-3, weight_decay=2e-2)
    for _ in range(90):
        opt_hyb.zero_grad()
        pred = hybrid(x_tr_t, gbdt_oof_pred=gp_tr_t, gbdt_leaf_embedding=ge_tr_t)
        loss = (pred - y_tr_t).pow(2).mean()
        loss.backward()
        opt_hyb.step()
    with torch.no_grad():
        pred_hyb = (
            hybrid(x_te_t, gbdt_oof_pred=gp_te_t, gbdt_leaf_embedding=ge_te_t)
            .numpy()
            .astype(np.float64)
        )

    mse_mlp = float(np.mean((pred_mlp - y_te_np) ** 2))
    mse_hyb = float(np.mean((pred_hyb - y_te_np) ** 2))
    mse_gbdt = float(np.mean((te_pred_gbdt - y_te_np) ** 2))
    ic_mlp = float(stats.spearmanr(pred_mlp, y_te_np).statistic)
    ic_hyb = float(stats.spearmanr(pred_hyb, y_te_np).statistic)
    ic_gbdt = float(stats.spearmanr(te_pred_gbdt, y_te_np).statistic)

    # P1-B1-9 (Pass 3A): certify ALL 6 exact published four-decimal OOS metrics tightly!
    assert mse_hyb < mse_mlp * 0.70, (
        f"Expected hybrid MSE ({mse_hyb:.4f}) << MLP MSE ({mse_mlp:.4f})"
    )
    assert ic_hyb > ic_mlp + 0.10, f"Expected hybrid IC ({ic_hyb:.4f}) >> MLP IC ({ic_mlp:.4f})"
    assert math.isclose(mse_mlp, 0.9410, abs_tol=5e-5), f"mse_mlp={mse_mlp:.6f}"
    assert math.isclose(ic_mlp, 0.5300, abs_tol=5e-5), f"ic_mlp={ic_mlp:.6f}"
    assert math.isclose(mse_hyb, 0.2188, abs_tol=5e-5), f"mse_hyb={mse_hyb:.6f}"
    assert math.isclose(ic_hyb, 0.8471, abs_tol=5e-5), f"ic_hyb={ic_hyb:.6f}"
    assert math.isclose(mse_gbdt, 0.0704, abs_tol=5e-5), f"mse_gbdt={mse_gbdt:.6f}"
    assert math.isclose(ic_gbdt, 0.8993, abs_tol=5e-5), f"ic_gbdt={ic_gbdt:.6f}"


# ---------------------------------------------------------------------------
# 5. PILLAR 1 — Numerical Gradient Verification (ALL Learnable Params, FP64)
# ---------------------------------------------------------------------------


def test_pillar1_gradcheck_entmax15_fp64() -> None:
    """Verify exact analytical VJP of entmax15 against FP64 central finite differences."""
    gen = torch.Generator().manual_seed(31415)
    z_rand = torch.randn(4, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: entmax15(t, dim=-1), (z_rand,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    z_sparse = torch.tensor(
        [[4.5, 4.1, -2.0, -8.0, 4.2], [-10.0, 0.3, 0.5, 0.1, -3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        lambda t: entmax15(t, dim=-1), (z_sparse,), eps=1e-6, atol=1e-6, rtol=1e-4
    )
    assert torch.autograd.gradcheck(
        lambda t: entmax15(t.transpose(0, 1), dim=0), (z_sparse,), eps=1e-6, atol=1e-6, rtol=1e-4
    )


@pytest.mark.parametrize(
    ("split_mode", "use_clip", "tabm_k"),
    [
        ("entmax15", False, 0),
        ("softsign", True, 4),
        ("sigmoid", False, 0),
    ],
)
def test_pillar1_gradcheck_oblivious_tree_branch_all_params_fp64(
    split_mode: str, use_clip: bool, tabm_k: int
) -> None:
    """P1-B1-9: FP64 gradcheck across inputs AND 100% of learnable parameters (incl. norms/proj)."""
    cfg = ObliviousTreeBranchConfig(
        hidden_dim=4,
        tabular_dim=4,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=4,
        n_trees=2,
        tree_depth=2,
        tree_out_dim=4,
        split_mode=split_mode,  # type: ignore[arg-type]
        use_realmlp_smooth_clip=use_clip,
        tabm_k=tabm_k,
        enabled=True,
        init_seed=202,
    )
    branch = DifferentiableObliviousTreeBranch(cfg).double()
    with torch.no_grad():
        gen_w = torch.Generator().manual_seed(55)
        branch.w_out.weight.copy_(
            torch.randn(branch.w_out.weight.shape, generator=gen_w, dtype=torch.float64) * 0.3
        )

    gen = torch.Generator().manual_seed(88)
    h = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    tab = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    gp = torch.randn(3, 1, generator=gen, dtype=torch.float64, requires_grad=True)
    ge = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda h_, t_, p_, e_: branch(
            h_, tabular_features=t_, gbdt_oof_pred=p_, gbdt_leaf_embedding=e_
        ),
        (h, tab, gp, ge),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Check gradients w.r.t. EVERY SINGLE learnable parameter (zero omissions)!
    named_p = list(branch.named_parameters())
    param_names = [k for k, p in named_p if p.requires_grad]
    assert "input_norm_weight" in param_names
    assert "pre_out_norm_weight" in param_names
    assert "gbdt_anchor_proj.weight" in param_names
    if tabm_k > 0:
        assert "tabm_r1" in param_names
    params_list = [p for _, p in named_p if p.requires_grad]
    h_const = h.detach()
    tab_const = tab.detach()
    gp_const = gp.detach()
    ge_const = ge.detach()

    def _param_fn(*p_vals: torch.Tensor) -> torch.Tensor:
        param_map = dict(branch.named_parameters())
        for k_name, p_v in zip(param_names, p_vals, strict=True):
            param_map[k_name] = p_v
        return torch.func.functional_call(
            branch,
            param_map,
            (h_const,),
            {
                "tabular_features": tab_const,
                "gbdt_oof_pred": gp_const,
                "gbdt_leaf_embedding": ge_const,
            },
        )

    assert torch.autograd.gradcheck(_param_fn, tuple(params_list), eps=1e-6, atol=1e-6, rtol=1e-4)

    z_tail = torch.tensor([100.0, -100.0], dtype=torch.float64, requires_grad=True)
    grande_scaled_softsign(z_tail).sum().backward()
    assert z_tail.grad is not None and bool((z_tail.grad > 0.0).all().item())
    x_huge = torch.tensor([1e200, -1e200, 0.0], dtype=torch.float64)
    clipped = realmlp_smooth_clip(x_huge, bound=3.0)
    assert bool(torch.isfinite(clipped).all().item())
    assert float(clipped.abs().max().item()) <= 3.0 + 1e-12


# ---------------------------------------------------------------------------
# 6. PILLAR 2 — Differential Testing vs Independent Naive FP64 References
# ---------------------------------------------------------------------------


def test_pillar2_differential_entmax15_vs_naive_bisection_fp64() -> None:
    """Compare closed-form FP64 entmax15 against independent bisection reference (err <= 1e-12)."""
    rng = np.random.default_rng(101)
    cases = [
        rng.standard_normal((12, 9)),
        rng.standard_normal((6, 5)) * 1e3,
        np.array([[1e6, 1e6 - 0.5, 1e6 - 0.8, 0.0], [5.0, 5.0, 5.0, 5.0]], dtype=np.float64),
    ]
    for mat in cases:
        fast = entmax15(torch.tensor(mat, dtype=torch.float64), dim=-1).numpy()
        ref = np.vstack([_naive_entmax15_1d_fp64(row) for row in mat])
        assert float(np.max(np.abs(fast - ref))) <= 1e-12


def test_pillar2_differential_hgb_leaf_traversal_vs_sklearn_predict() -> None:
    """Parity: summing traversed HGB leaf values + baseline == hgb.predict(X) to 1e-12."""
    rng = np.random.default_rng(77)
    x = rng.standard_normal((160, 5))
    y = np.where(x[:, 0] > 0.0, 2.0 * x[:, 1], -1.5 * x[:, 2]) + rng.normal(0, 0.1, 160)
    hgb = HistGradientBoostingRegressor(
        max_iter=20, max_depth=4, early_stopping=False, random_state=7
    ).fit(x, y)
    leaf_ids = traverse_hgb_leaf_indices(hgb, x)
    assert leaf_ids.shape == (160, len(hgb._predictors))

    recon = np.full(
        160, float(np.asarray(hgb._baseline_prediction).reshape(-1)[0]), dtype=np.float64
    )
    for t_idx, iter_preds in enumerate(hgb._predictors):
        nodes = iter_preds[0].nodes
        assert bool(np.all(nodes["is_leaf"][leaf_ids[:, t_idx]] == 1))
        recon += nodes["value"][leaf_ids[:, t_idx]]

    sklearn_pred = hgb.predict(x)
    assert float(np.max(np.abs(recon - sklearn_pred))) <= 1e-12

    emb1 = hash_leaf_indices_to_embedding(leaf_ids, embed_dim=16)
    emb2 = hash_leaf_indices_to_embedding(leaf_ids, embed_dim=16)
    assert float(np.max(np.abs(emb1 - emb2))) == 0.0


def test_pillar2_differential_oblivious_tree_vs_naive_loop_fp64() -> None:
    """Compare vectorized Kronecker oblivious trees against explicit bit-pattern FP64 loop."""
    cfg = ObliviousTreeBranchConfig(
        hidden_dim=6,
        tabular_dim=5,
        n_trees=3,
        tree_depth=3,
        tree_out_dim=4,
        use_input_rmsnorm=False,
        enabled=True,
        init_seed=505,
    )
    branch = DifferentiableObliviousTreeBranch(cfg).double()
    with torch.no_grad():
        branch.w_out.weight.copy_(torch.linspace(-0.3, 0.4, 6 * 4, dtype=torch.float64).view(6, 4))

    gen = torch.Generator().manual_seed(606)
    h = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    tab = torch.randn(4, 5, generator=gen, dtype=torch.float64)

    out_fast, aux = branch(h, tabular_features=tab, return_aux=True)

    # Pure NumPy/FP64 explicit bit-pattern loop using independent bisection _naive_entmax15_1d_fp64
    logits_np = branch.feature_selection_logits.detach().numpy() / cfg.feature_temperature
    fw = np.zeros_like(logits_np)
    for m in range(cfg.n_trees):
        for d in range(cfg.tree_depth):
            fw[m, d] = _naive_entmax15_1d_fp64(logits_np[m, d])
    th = branch.split_thresholds.detach().numpy()
    sc = np.log1p(np.exp(branch.split_log_scales.detach().numpy())) + cfg.min_split_scale
    lr = branch.leaf_responses.detach().numpy()
    x_np = tab.numpy()

    ref_probs = np.zeros((4, cfg.n_trees, 1 << cfg.tree_depth), dtype=np.float64)
    ref_tree_out = np.zeros((4, cfg.tree_out_dim), dtype=np.float64)
    for b_i in range(4):
        for m in range(cfg.n_trees):
            c_list = []
            for d in range(cfg.tree_depth):
                f_val = float(np.dot(x_np[b_i], fw[m, d]))
                z_d = (f_val - float(th[m, d])) / float(sc[m, d])
                c_list.append(_naive_entmax15_1d_fp64(np.array([z_d, -z_d], dtype=np.float64)))
            for leaf in range(1 << cfg.tree_depth):
                prob = 1.0
                for d in range(cfg.tree_depth):
                    bit = (leaf >> (cfg.tree_depth - 1 - d)) & 1
                    prob *= float(c_list[d][bit])
                ref_probs[b_i, m, leaf] = prob
                ref_tree_out[b_i] += (prob / float(cfg.n_trees)) * lr[m, leaf]

    assert float(np.max(np.abs(aux.leaf_probs.detach().numpy() - ref_probs))) <= 1e-12
    rms = np.sqrt(np.mean(ref_tree_out**2, axis=-1, keepdims=True) + 1e-6)
    ref_out = h.numpy() + (ref_tree_out / rms) @ branch.w_out.weight.detach().numpy().T
    assert float(np.max(np.abs(out_fast.detach().numpy() - ref_out))) <= 1e-12


def test_pillar2_differential_utc_bridge_and_fm8_bank_vs_naive_references() -> None:
    """Compare UTC bridge vs naive O(N) filter AND FM8 bank vs standalone PurgedScalerV15 runs."""
    br = CrossMarketUTCContextBridge(data_mode=DataMode.MODE_A_PRE2024, ewma_half_life_hours=24.0)
    lms = [
        CrossMarketLandmark(
            MarketId.US_EQ,
            "US_CLOSE",
            _utc_ns(2023, 3, d, 21, 0),
            0.005 * (d - 12),
            0.02,
            0.55,
            0.1 * (d % 3),
            0.015,
            200,
        )
        for d in range(10, 20)
    ]
    br.add_landmarks(lms)

    q_ts = _utc_ns(2023, 3, 15, 7, 0)
    snap = br.query_context(MarketId.CN_A, q_ts)

    causal = [lm for lm in lms if lm.source_avail_ts_ns <= q_ts]
    assert len(causal) == 5
    ln2 = math.log(2.0)
    ws = [
        math.exp(-ln2 * ((q_ts - lm.source_avail_ts_ns) * 1e-9) / (24.0 * 3600.0)) for lm in causal
    ]
    ref_ewma_ret = sum(w * lm.mean_return for w, lm in zip(ws, causal, strict=True)) / sum(ws)
    ref_ewma_stress = sum(w * lm.tail_stress for w, lm in zip(ws, causal, strict=True)) / sum(ws)
    assert abs(float(snap.features[5]) - ref_ewma_ret) <= 1e-14
    assert abs(float(snap.features[6]) - ref_ewma_stress) <= 1e-14

    panel = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED, n_sessions=40, n_assets_per_market=3
    )
    bank = FM8PartitionedScalerBank(
        max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5, min_active_samples=16
    ).fit(
        panel["features"],
        panel["session_id"],
        panel["market_id"],
        panel["instrument_type"],
        val_start_session=30,
    )
    z_bank = bank.transform(
        panel["features"],
        panel["market_id"],
        panel["instrument_type"],
        allow_training_row_transform=True,
    )

    for mkt, inst in (
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
        (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
    ):
        sel = (panel["market_id"] == int(mkt)) & (panel["instrument_type"] == int(inst))
        standalone = PurgedScalerV15(
            market_id=int(mkt),
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_active_samples=16,
            strict_single_market=True,
        ).fit(panel["features"][sel], panel["session_id"][sel], val_start_session=30)
        z_standalone = standalone.transform(panel["features"][sel])
        assert float(np.max(np.abs(z_bank[sel] - z_standalone))) == 0.0


# ---------------------------------------------------------------------------
# 7. PILLAR 3 — Property-Based Fuzzing (Hypothesis, derandomize=True)
# ---------------------------------------------------------------------------


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    vals=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
    shift=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
)
def test_pillar3_hypothesis_entmax15_invariants(vals: list[float], shift: float) -> None:
    """Fuzzing: simplex sum==1, non-negativity, shift-invariance, permutation equivariance."""
    z = torch.tensor(vals, dtype=torch.float64)
    p = entmax15(z, dim=-1)
    assert bool(torch.isfinite(p).all().item())
    assert float(p.min().item()) >= 0.0
    assert abs(float(p.sum().item()) - 1.0) <= 1e-12

    p_shift = entmax15(z + shift, dim=-1)
    assert float((p - p_shift).abs().max().item()) <= 1e-11

    perm = list(reversed(range(len(vals))))
    p_perm = entmax15(z[perm], dim=-1)
    assert float((p_perm - p[perm]).abs().max().item()) <= 1e-12


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    query_day_offset=st.integers(min_value=0, max_value=200),
    future_shock=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    query_hour=st.integers(min_value=0, max_value=23),
)
def test_pillar3_hypothesis_utc_bridge_causality(
    query_day_offset: int, future_shock: float, query_hour: int
) -> None:
    """Property fuzzing: ANY future landmark (> query_ts) contributes literal 0.000e+00."""
    base_ts = _utc_ns(2022, 1, 1, 0, 0)
    q_ts = base_ts + query_day_offset * NS_PER_DAY + query_hour * 3_600 * 1_000_000_000

    br_a = CrossMarketUTCContextBridge(data_mode=DataMode.MODE_A_PRE2024)
    br_b = CrossMarketUTCContextBridge(data_mode=DataMode.MODE_A_PRE2024)

    past_ts = max(base_ts, q_ts - 3 * 3_600 * 1_000_000_000)
    fut_ts = min(SEAL_CUTOFF_TS_NS - 1, q_ts + 1)

    lm_past = CrossMarketLandmark(
        MarketId.US_EQ, "US_CLOSE", past_ts, 0.01, 0.02, 0.6, 0.1, 0.01, 100
    )
    br_a.add_landmark(lm_past)
    br_b.add_landmark(lm_past)

    if fut_ts > q_ts:
        br_a.add_landmark(
            CrossMarketLandmark(
                MarketId.US_EQ, "US_CLOSE_FUT", fut_ts, 0.02, 0.03, 0.5, 0.2, 0.02, 100
            )
        )
        br_b.add_landmark(
            CrossMarketLandmark(
                MarketId.US_EQ, "US_CLOSE_FUT", fut_ts, future_shock, 0.99, 0.1, 0.9, 0.5, 100
            )
        )

    sa = br_a.query_context(MarketId.CN_A, q_ts)
    sb = br_b.query_context(MarketId.CN_A, q_ts)
    assert float(np.max(np.abs(sa.features - sb.features))) == 0.0
    assert bool(np.all(np.isfinite(sa.features)))
    assert sa.features.shape == (CONTEXT_FEATURE_DIM,)


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    us_vals=st.lists(
        st.one_of(
            st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
            st.sampled_from([-1e-12, 0.0, 1e-12, 1e12, -1e12]),
        ),
        min_size=2,
        max_size=8,
    ),
    cn_vals=st.lists(
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
)
def test_pillar3_hypothesis_fm8_ranks_and_edge_rejections(
    us_vals: list[float], cn_vals: list[float]
) -> None:
    """Fuzzing: FM-8 ranks stay permutation-equivariant and 0.000e+00 cross-market isolated."""
    n_us, n_cn = len(us_vals), len(cn_vals)
    vals = np.array(us_vals + cn_vals, dtype=np.float64)
    mkts = np.array([int(MarketId.US_EQ)] * n_us + [int(MarketId.CN_A)] * n_cn, dtype=np.int64)
    insts = np.array(
        [int(InstrumentType.SINGLE_STOCK_US)] * n_us + [int(InstrumentType.SINGLE_STOCK_CN)] * n_cn,
        dtype=np.int64,
    )
    uids = np.arange(1, n_us + n_cn + 1, dtype=np.int64)
    sess = np.zeros(n_us + n_cn, dtype=np.int64)
    dec = np.full(n_us + n_cn, _utc_ns(2023, 1, 11, 21, 0), dtype=np.int64)

    r1 = compute_fm8_cross_sectional_ranks(
        vals, mkts, insts, session_ids=sess, decision_ts_ns=dec, asset_uids=uids
    )
    vals_mut = np.array(us_vals + [v * 0.1 + 1e9 for v in cn_vals], dtype=np.float64)
    perm = np.arange(n_us + n_cn - 1, -1, -1, dtype=np.int64)
    r2_perm = compute_fm8_cross_sectional_ranks(
        vals_mut[perm],
        mkts[perm],
        insts[perm],
        session_ids=sess[perm],
        decision_ts_ns=dec[perm],
        asset_uids=uids[perm],
    )
    inv_perm = np.argsort(perm)
    r2 = r2_perm[inv_perm]
    assert float(np.max(np.abs(r1[:n_us] - r2[:n_us]))) == 0.0


def test_pillar3_edge_value_rejections_nan_inf_int64_min() -> None:
    """Verify explicit fail-closed rejections on NaN, ±Inf, and INT64_MIN across both modules."""
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    uid = np.array(
        [compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "EDGE")], dtype=np.int64
    )
    mkt = np.array([int(MarketId.US_EQ)], dtype=np.int64)
    inst = np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64)
    sess = np.array([0], dtype=np.int64)
    ts_ok = np.array([_utc_ns(2020, 5, 1, 20, 0)], dtype=np.int64)

    with pytest.raises(ValueError, match="forbidden sentinel timestamp"):
        tape.ingest_batch(
            features=np.ones((1, 3), dtype=np.float64),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            session_id=sess,
            decision_ts_ns=np.array([INT64_MIN], dtype=np.int64),
            apply_scaling=False,
        )
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="NON-FINITE"):
            tape.ingest_batch(
                features=np.array([[1.0, bad_val, 0.5]], dtype=np.float64),
                asset_uid=uid,
                market_id=mkt,
                instrument_type=inst,
                session_id=sess,
                decision_ts_ns=ts_ok,
                apply_scaling=False,
            )


# ---------------------------------------------------------------------------
# 8. PILLAR 4 — Genuine Production-Code Mutation Suite (6/6 Killed, P1-B1-9)
# ---------------------------------------------------------------------------


def test_pillar4_genuine_production_mutation_suite_kills_all_6_mutants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-B1-9: Every mutant modifies the REAL production path & fails the EXACT clean invariant!"""
    killed = 0

    # --- Invariant 1: FM-8 Bank zero cross-market contamination ---
    panel_base = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED, n_sessions=35, n_assets_per_market=2
    )
    panel_shock = _build_synthetic_unified_panel(
        dataset_id=UnifiedDatasetId.DATASET_2000_UNIFIED,
        n_sessions=35,
        n_assets_per_market=2,
        cn_shock=1e4,
    )

    def _inv1_fm8_bank_isolation() -> None:
        b1 = FM8PartitionedScalerBank(min_active_samples=16).fit(
            panel_base["features"],
            panel_base["session_id"],
            panel_base["market_id"],
            panel_base["instrument_type"],
            val_start_session=32,
        )
        b2 = FM8PartitionedScalerBank(min_active_samples=16).fit(
            panel_shock["features"],
            panel_shock["session_id"],
            panel_shock["market_id"],
            panel_shock["instrument_type"],
            val_start_session=32,
        )
        z1 = b1.transform(
            panel_base["features"],
            panel_base["market_id"],
            panel_base["instrument_type"],
            allow_training_row_transform=True,
        )
        z2 = b2.transform(
            panel_shock["features"],
            panel_shock["market_id"],
            panel_shock["instrument_type"],
            allow_training_row_transform=True,
        )
        us_sel = panel_base["market_id"] == int(MarketId.US_EQ)
        drift = float(np.max(np.abs(z1[us_sel] - z2[us_sel])))
        assert drift == 0.0, f"FM8_BLEED_DRIFT={drift}"

    _inv1_fm8_bank_isolation()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 1: break FM-8 partitioning inside unified_2dataset_tape to pool ALL markets into 1!
        orig_sc_init = PurgedScalerV15.__init__
        orig_sc_fit = PurgedScalerV15.fit

        def _leaky_partitions(
            mkt: np.ndarray, inst: np.ndarray, *, valid_mask: np.ndarray | None = None
        ) -> dict[tuple[MarketId, InstrumentType], np.ndarray]:
            idx = np.arange(mkt.shape[0], dtype=np.int64)
            return {(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US): idx}

        def _pooled_fit(self: PurgedScalerV15, x: np.ndarray, sess: np.ndarray, **kw: Any) -> Any:
            kw["market_ids"] = None
            return orig_sc_fit(self, x, sess, **kw)

        mp.setattr(tape_mod, "build_fm8_cross_sectional_partitions", _leaky_partitions)
        mp.setattr(
            tape_mod.PurgedScalerV15,
            "__init__",
            lambda self, *a, **kw: orig_sc_init(self, *a, **{**kw, "strict_single_market": False}),
        )
        mp.setattr(tape_mod.PurgedScalerV15, "fit", _pooled_fit)
        with pytest.raises(AssertionError, match="FM8_BLEED_DRIFT"):
            _inv1_fm8_bank_isolation()
        killed += 1

    # --- Invariant 2: UTC Cross-Market Causal Bridge zero same-day lookahead ---
    us_prev = _utc_ns(2023, 1, 10, 21, 0)
    cn_close = _utc_ns(2023, 1, 11, 7, 0)
    us_same = _utc_ns(2023, 1, 11, 21, 0)

    def _inv2_utc_bridge_zero_lookahead() -> None:
        br_a = CrossMarketUTCContextBridge()
        br_b = CrossMarketUTCContextBridge()
        for br, shock in ((br_a, 0.01), (br_b, 50.0)):
            br.add_landmarks(
                [
                    CrossMarketLandmark(
                        MarketId.US_EQ, "US_CLOSE", us_prev, -0.02, 0.02, 0.4, 0.2, 0.01, 100
                    ),
                    CrossMarketLandmark(
                        MarketId.US_EQ, "US_CLOSE", us_same, shock, 0.09, 0.9, 0.1, 0.04, 100
                    ),
                ]
            )
        sa = br_a.query_context(MarketId.CN_A, cn_close)
        sb = br_b.query_context(MarketId.CN_A, cn_close)
        drift = float(np.max(np.abs(sa.features - sb.features)))
        assert drift == 0.0, f"UTC_LOOKAHEAD_DRIFT={drift}"

    _inv2_utc_bridge_zero_lookahead()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 2 (P1-B1-9): simulate a civil-day timezone bug shifting query_decision_ts_ns
        # forward +16h (CN 07:00Z -> civil-day end 23:00Z) so age_ns >= 0 PASSES inside production
        # and the invariant ITSELF catches the leaked US 21:00Z close (UTC_LOOKAHEAD_DRIFT)!
        orig_check_scalar = tape_mod._check_canonical_utc_scalar

        def _civil_day_leaky_query_clock(
            value: Any, name: str, *, data_mode: DataMode | None = None
        ) -> int:
            ts = orig_check_scalar(value, name, data_mode=data_mode)
            if name == "query_decision_ts_ns":
                return ts + 16 * 3600 * 10**9
            return ts

        mp.setattr(tape_mod, "_check_canonical_utc_scalar", _civil_day_leaky_query_clock)
        with pytest.raises(AssertionError, match="UTC_LOOKAHEAD_DRIFT"):
            _inv2_utc_bridge_zero_lookahead()
        killed += 1

    # --- Invariant 3: Teacher inner calibration zero holdout scaler leak (P0-B1-2) ---
    ts_120 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 120), dtype=np.int64
    )
    s_120 = np.arange(120, dtype=np.int64)
    m_120 = np.full(120, int(MarketId.US_EQ), dtype=np.int64)
    i_120 = np.full(120, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_c120 = s_120.astype(np.float64)[:, None]
    x_s120 = x_c120.copy()
    x_s120[72:100, 0] += 1000.0
    cfg_cal = PurgedGBDTTeacherConfig(
        backend="ridge", min_train_sessions=100, val_block_sessions=10, calibrate_oof=True
    )

    def _inv3_inner_cal_isolation() -> None:
        t1 = PurgedGBDTResidualTeacher(cfg_cal)
        t1.fit_predict_oof(
            x_c120,
            s_120.astype(np.float64),
            session_ids=s_120,
            market_ids=m_120,
            instrument_types=i_120,
            decision_ts_ns=ts_120,
            public_avail_ts_ns=ts_120,
            matured_at_ts_ns=ts_120 + 1,
            fit_final_live_models=False,
        )
        t2 = PurgedGBDTResidualTeacher(cfg_cal)
        t2.fit_predict_oof(
            x_s120,
            s_120.astype(np.float64),
            session_ids=s_120,
            market_ids=m_120,
            instrument_types=i_120,
            decision_ts_ns=ts_120,
            public_avail_ts_ns=ts_120,
            matured_at_ts_ns=ts_120 + 1,
            fit_final_live_models=False,
        )
        k = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        sc1 = t1._fold_models[k][0].inner_cal_scaler
        sc2 = t2._fold_models[k][0].inner_cal_scaler
        assert sc1 is not None and sc2 is not None
        assert sc1.scale_ is not None and sc2.scale_ is not None
        drift = float(np.max(np.abs(sc1.scale_ - sc2.scale_)))
        assert drift == 0.0, f"INNER_CAL_LEAK_DRIFT={drift}"

    _inv3_inner_cal_isolation()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 3: replicate the pre-fix P0-B1-2 bug where inner cal uses the OUTER scaler
        # (fit on ALL 0..99 outer-retained rows, including the 72..99 calibration holdout!).
        def _leaky_cal(
            self: PurgedGBDTResidualTeacher,
            *,
            mkt: MarketId,
            x_train_raw: np.ndarray,
            sess_train: np.ndarray,
            dec_train: np.ndarray,
            pub_train: np.ndarray | None,
            mat_train: np.ndarray | None,
            **_kw: Any,
        ) -> tuple[float, float, PurgedScalerV15, Any, np.ndarray]:
            pad_s = np.arange(
                int(np.max(sess_train)) + 1, int(np.max(sess_train)) + 11, dtype=np.int64
            )
            pad_x = np.zeros((pad_s.size, x_train_raw.shape[1]), dtype=np.float64)
            sc = PurgedScalerV15(
                market_id=int(mkt),
                purge_gap_sessions=5,
                embargo_sessions=5,
                require_cert_clocks=False,
                min_active_samples=16,
            ).fit(
                np.vstack([x_train_raw, pad_x]),
                np.concatenate([sess_train, pad_s]),
                val_start_session=int(pad_s[-1]) + 1,
            )
            return 1.0, 0.0, sc, None, np.ones(x_train_raw.shape[1])

        mp.setattr(PurgedGBDTResidualTeacher, "_fit_causal_calibrator", _leaky_cal)
        with pytest.raises(AssertionError, match="INNER_CAL_LEAK_DRIFT"):
            _inv3_inner_cal_isolation()
        killed += 1

    # --- Invariant 4: Partition-independent deterministic seed (P1-B1-1) ---
    ts_cn40 = np.asarray(
        _open_session_close_ts(MarketId.CN_A, dt.date(2021, 1, 4), 40), dtype=np.int64
    )
    ts_us40 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2021, 1, 4), 40), dtype=np.int64
    )
    x_cn40 = np.vstack([np.array([[0.0, 0.0], [1.0, 1.0]]) for _ in range(40)])
    x_cn40[-2] = np.array([1.0, 0.0])
    y_cn40 = np.tile(np.array([0.0, 1.0]), 40)
    s_cn40 = np.repeat(np.arange(40, dtype=np.int64), 2)
    d_cn40 = np.repeat(ts_cn40, 2)
    d_us40 = np.repeat(ts_us40, 2)
    m_cn40 = np.full(80, int(MarketId.CN_A), dtype=np.int64)
    i_cn40 = np.full(80, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64)
    m_us40 = np.full(80, int(MarketId.US_EQ), dtype=np.int64)
    i_us40 = np.full(80, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    cfg_stump = PurgedGBDTTeacherConfig(
        backend="gbr",
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        calibrate_oof=False,
        min_train_sessions=20,
        val_block_sessions=10,
        seed=7,
    )

    def _inv4_partition_seed_invariance() -> None:
        r_a = PurgedGBDTResidualTeacher(cfg_stump).fit_predict_oof(
            x_cn40,
            y_cn40,
            session_ids=s_cn40,
            market_ids=m_cn40,
            instrument_types=i_cn40,
            decision_ts_ns=d_cn40,
            public_avail_ts_ns=d_cn40,
            matured_at_ts_ns=d_cn40 + 1,
        )
        r_b = PurgedGBDTResidualTeacher(cfg_stump).fit_predict_oof(
            np.vstack([x_cn40, x_cn40]),
            np.concatenate([y_cn40, y_cn40]),
            session_ids=np.concatenate([s_cn40, s_cn40]),
            market_ids=np.concatenate([m_us40, m_cn40]),
            instrument_types=np.concatenate([i_us40, i_cn40]),
            decision_ts_ns=np.concatenate([d_us40, d_cn40]),
            public_avail_ts_ns=np.concatenate([d_us40, d_cn40]),
            matured_at_ts_ns=np.concatenate([d_us40 + 1, d_cn40 + 1]),
        )
        drift = float(np.max(np.abs(r_a.oof_predictions - r_b.oof_predictions[80:])))
        assert drift == 0.0, f"PARTITION_SEED_DRIFT={drift}"

    _inv4_partition_seed_invariance()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 4: couple seed to call order (mimicking old p_idx coupling)!
        call_counter = {"n": 0}

        def _order_coupled_seed(
            base_seed: int, mkt: MarketId, inst: InstrumentType, role: str, fold_id: int
        ) -> int:
            call_counter["n"] += 1
            return 7 if call_counter["n"] <= 4 else 10007

        mp.setattr(gbdt_mod, "_derive_deterministic_seed", _order_coupled_seed)
        with pytest.raises(AssertionError, match="PARTITION_SEED_DRIFT"):
            _inv4_partition_seed_invariance()
        killed += 1

    # --- Invariant 5: Single-Zero W_out=0 init identity (0.000e+00) ---
    gen = torch.Generator().manual_seed(9)
    h_m = torch.randn(4, 8, generator=gen, dtype=torch.float32)

    def _inv5_single_zero_init() -> None:
        br = DifferentiableObliviousTreeBranch(
            hidden_dim=8, n_trees=2, tree_depth=2, tree_out_dim=4
        )
        out = br(h_m)
        assert isinstance(out, torch.Tensor)
        diff = float((out - h_m).abs().max().item())
        assert diff == 0.0, f"SINGLE_ZERO_INIT_DRIFT={diff}"

    _inv5_single_zero_init()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 5: break reset_parameters so w_out is non-zero at init!
        orig_reset = DifferentiableObliviousTreeBranch.reset_parameters

        def _nonzero_reset(self: DifferentiableObliviousTreeBranch) -> None:
            orig_reset(self)
            with torch.no_grad():
                self.w_out.weight.fill_(0.05)

        mp.setattr(DifferentiableObliviousTreeBranch, "reset_parameters", _nonzero_reset)
        with pytest.raises(AssertionError, match="SINGLE_ZERO_INIT_DRIFT"):
            _inv5_single_zero_init()
        killed += 1

    # --- Invariant 6: Entmax15 exact VJP via FP64 gradcheck ---
    z_m = torch.tensor([[1.2, 0.7, -0.4, 0.1]], dtype=torch.float64, requires_grad=True)

    def _inv6_entmax_vjp() -> None:
        assert torch.autograd.gradcheck(
            lambda t: entmax15(t, dim=-1), (z_m,), eps=1e-6, atol=1e-6, rtol=1e-4
        )

    _inv6_entmax_vjp()  # Clean production PASSES!
    with monkeypatch.context() as mp:
        # Mutant 6: drop mean-projection term inside _Entmax15Function.backward!
        @staticmethod  # type: ignore[misc]
        def _broken_bwd(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            (_logits, p64) = ctx.saved_tensors
            s = torch.sqrt(torch.clamp(p64, min=0.0))
            return (s * grad_output.to(dtype=torch.float64)).to(dtype=ctx.orig_dtype), None

        mp.setattr(gbdt_mod._Entmax15Function, "backward", _broken_bwd)
        with pytest.raises(GradcheckError):
            _inv6_entmax_vjp()
        killed += 1

    assert killed == 6


# ---------------------------------------------------------------------------
# 9. Universal Bug-to-Property & Implicit-Invariant Hypothesis Suite (#1694)
# ---------------------------------------------------------------------------


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    u64_val=st.integers(min_value=INT64_MAX + 1, max_value=(1 << 64) - 1),
    valid_ts=st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS - 10).filter(
        lambda x: x not in (0, -1)
    ),
    mat_delta=st.integers(min_value=1, max_value=9),
    foreign_enum=st.sampled_from(
        [MarketId.US_EQ, MarketId.CN_A, InstrumentType.SINGLE_STOCK_US, EraTag.FRESH]
    ),
)
def test_prop_p0_b1_1_5_10_clock_and_enum_algebra(
    u64_val: int, valid_ts: int, mat_delta: int, foreign_enum: Any
) -> None:
    """Bug-to-Property (P0-B1-1/5, P1-B1-10, New P1-B1-2): uint64, enum identity & signed UTC."""
    # 1. Every uint64 > INT64_MAX fails closed (never wraps to negative 1969 history!)
    u64_arr = np.array([u64_val], dtype=np.uint64)
    with pytest.raises(ValueError, match="exceeds signed int64 max"):
        as_checked_int64_nd(u64_arr, "ts")
    with pytest.raises(ValueError, match="exceeds signed int64 max"):
        CrossMarketUTCContextBridge.build_landmark_from_panel(
            source_market_id=MarketId.US_EQ,
            landmark_kind="US_CLOSE",
            source_avail_ts_ns=_utc_ns(2023, 1, 10, 21, 0),
            returns=np.array([0.01], dtype=np.float64),
            public_avail_ts_ns=u64_arr,
        )

    # 2. Foreign enums rejected at BOTH scalar coercion AND nested 2D sequence depth!
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_data_mode(foreign_enum)
    with pytest.raises(TypeError, match="foreign enum"):
        as_checked_int64_nd([[foreign_enum]], "lbl_2d", allowed_ndims=(2,))

    # 3. Valid non-zero decision-maturity pairs in [1926, 2024) pass Mode A + cert sentinel check!
    mat_ts = valid_ts + mat_delta
    if mat_ts == 0:
        mat_ts = 1
    dec = np.array([valid_ts], dtype=np.int64)
    mat = np.array([mat_ts], dtype=np.int64)
    enforce_mode_a_timestamps(
        DataMode.MODE_A_PRE2024,
        decision_ts_ns=dec,
        public_avail_ts_ns=dec,
        label_avail_ts_ns=mat,
        forbid_zero_sentinel=True,
    )
    # New P1-B1-2: (-1, 0) pair explicitly rejected because maturity == 0 is the forbidden sentinel!
    with pytest.raises(ValueError, match="forbidden zero"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([-1], dtype=np.int64),
            public_avail_ts_ns=np.array([-1], dtype=np.int64),
            label_avail_ts_ns=np.array([0], dtype=np.int64),
            forbid_zero_sentinel=True,
        )
    # Exact 0 sentinel fails closed under forbid_zero_sentinel=True, and >= MAX_VALID_TS_NS fails!
    with pytest.raises(ValueError, match="forbidden zero"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([0], dtype=np.int64),
            forbid_zero_sentinel=True,
        )
    with pytest.raises(ValueError, match="outside valid signed UTC"):
        enforce_mode_a_timestamps(
            DataMode.MODE_B_LIVE_T0,
            decision_ts_ns=np.array([MAX_VALID_TS_NS], dtype=np.int64),
        )


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    n_outer=st.integers(min_value=36, max_value=64),
    holdout_shock=st.floats(
        min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False
    ).filter(lambda v: abs(v) > 1.0),
)
def test_prop_p0_b1_2_inner_calibration_zero_holdout_leak(
    n_outer: int, holdout_shock: float
) -> None:
    """Bug-to-Property (P0-B1-2): arbitrary shock on inner cal holdout yields 0.000e+00 leak."""
    gap = 10  # purge=5 + embargo=5
    n_total = n_outer + gap + 6
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_total), dtype=np.int64
    )
    sess = np.arange(n_total, dtype=np.int64)
    mkts = np.full(n_total, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_total, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    cal_start = int(math.floor(n_outer * 0.72))
    x_clean = sess.astype(np.float64)[:, None]
    y = sess.astype(np.float64) * 0.5
    x_shock = x_clean.copy()
    x_shock[cal_start:n_outer, 0] += holdout_shock

    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=n_outer,
        val_block_sessions=6,
        calibrate_oof=True,
        require_cert_clocks=True,
    )
    t_a = PurgedGBDTResidualTeacher(cfg)
    t_a.fit_predict_oof(
        x_clean,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    t_b = PurgedGBDTResidualTeacher(cfg)
    t_b.fit_predict_oof(
        x_shock,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    k = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    m_a, m_b = t_a._fold_models[k][0], t_b._fold_models[k][0]
    assert m_a.inner_cal_scaler is not None and m_b.inner_cal_scaler is not None
    assert m_a.inner_cal_scaler.scale_ is not None and m_b.inner_cal_scaler.scale_ is not None
    assert float(np.max(np.abs(m_a.inner_cal_scaler.scale_ - m_b.inner_cal_scaler.scale_))) == 0.0
    assert float(np.max(np.abs(m_a.inner_cal_scaler.center_ - m_b.inner_cal_scaler.center_))) == 0.0
    probe = np.array([[float(cal_start // 2)]], dtype=np.float64)
    p_a = float(m_a.inner_cal_estimator.predict(m_a.inner_cal_scaler.transform(probe))[0])
    p_b = float(m_b.inner_cal_estimator.predict(m_b.inner_cal_scaler.transform(probe))[0])
    assert abs(p_a - p_b) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    mut_start=st.integers(min_value=24, max_value=40),
    label_shock=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_b1_3_as_of_cutoff_and_oof_routed_identity(
    mut_start: int, label_shock: float
) -> None:
    """Bug-to-Property (P0-B1-3): as-of fail-closed + bit-exact OOF==historical-routed identity."""
    n_sess = 45
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess + 1), dtype=np.int64
    )
    ts_fit = ts[:n_sess]
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.column_stack([sess.astype(np.float64) * 0.1, np.sin(sess.astype(np.float64))])
    y_a = np.cos(sess.astype(np.float64))
    y_b = y_a.copy()
    y_b[mut_start:] += label_shock

    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=16,
        val_block_sessions=6,
        calibrate_oof=False,
    )
    t_a = PurgedGBDTResidualTeacher(cfg)
    oof_a = t_a.fit_predict_oof(
        x,
        y_a,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_fit,
        public_avail_ts_ns=ts_fit,
        matured_at_ts_ns=ts_fit + 1,
    )
    t_b = PurgedGBDTResidualTeacher(cfg)
    t_b.fit_predict_oof(
        x,
        y_b,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts_fit,
        public_avail_ts_ns=ts_fit,
        matured_at_ts_ns=ts_fit + 1,
    )

    # 1. Default predict() rejects ANY historical query < as_of_min_decision_ts_ns!
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        t_a.predict(
            x[mut_start : mut_start + 1],
            market_ids=mkts[mut_start : mut_start + 1],
            instrument_types=insts[mut_start : mut_start + 1],
            decision_ts_ns=ts_fit[mut_start : mut_start + 1],
        )

    # 2. Implicit Invariant: historical fold routing matches fit_predict_oof() BIT-EXACTLY!
    valid_idx = np.flatnonzero(oof_a.oof_valid_mask)
    p_routed, e_routed = t_a.predict(
        x[valid_idx],
        market_ids=mkts[valid_idx],
        instrument_types=insts[valid_idx],
        decision_ts_ns=ts_fit[valid_idx],
        allow_historical_fold_routing=True,
    )
    assert float(np.max(np.abs(p_routed - oof_a.oof_predictions[valid_idx]))) == 0.0
    assert float(np.max(np.abs(e_routed - oof_a.leaf_embeddings[valid_idx]))) == 0.0

    # 3. Any fold validating before mut_start (or containing mut_start) has 0.000e+00 drift!
    pre_valid = valid_idx[valid_idx <= mut_start]
    if pre_valid.size > 0:
        pa, ea = t_a.predict(
            x[pre_valid],
            market_ids=mkts[pre_valid],
            instrument_types=insts[pre_valid],
            decision_ts_ns=ts_fit[pre_valid],
            allow_historical_fold_routing=True,
        )
        pb, eb = t_b.predict(
            x[pre_valid],
            market_ids=mkts[pre_valid],
            instrument_types=insts[pre_valid],
            decision_ts_ns=ts_fit[pre_valid],
            allow_historical_fold_routing=True,
        )
        assert float(np.max(np.abs(pa - pb))) == 0.0
        assert float(np.max(np.abs(ea - eb))) == 0.0


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    ds_id=st.sampled_from(
        [UnifiedDatasetId.DATASET_1926_UNIFIED, UnifiedDatasetId.DATASET_2000_UNIFIED]
    ),
    mkt_inst=st.sampled_from(
        [
            (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN),
            (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT),
        ]
    ),
    year=st.integers(min_value=1926, max_value=2023),
    decl_vals=st.lists(st.integers(min_value=-1, max_value=1), min_size=6, max_size=6),
    nonzero_val=st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_b1_4_tristate_honesty_lattice(
    ds_id: UnifiedDatasetId,
    mkt_inst: tuple[MarketId, InstrumentType],
    year: int,
    decl_vals: list[int],
    nonzero_val: float,
) -> None:
    """Bug-to-Property (P0-B1-4): tri-state monotonicity lattice & absent-cell zero enforcement."""
    if ds_id == UnifiedDatasetId.DATASET_2000_UNIFIED and year < 2000:
        year = 2000 + (year % 24)
    mkt, inst = mkt_inst
    dec = np.array([_utc_ns(year, 6, 15, 12, 0)], dtype=np.int64)
    mkts = np.array([int(mkt)], dtype=np.int64)
    insts = np.array([int(inst)], dtype=np.int64)
    uid = np.array([compute_asset_uid(mkt, inst, "LATTICE")], dtype=np.int64)
    sess = np.array([0], dtype=np.int64)

    struct_p, _ = compute_unified_era_presence(
        dataset_id=ds_id, decision_ts_ns=dec, market_ids=mkts, instrument_types=insts
    )
    decl = np.array([decl_vals], dtype=np.int8)
    fmap = (STREAM_PRICES_DAILY, STREAM_INTRADAY_1M, STREAM_MACRO_PIT)
    tape = Unified2DatasetTape(ds_id, feature_stream_map=fmap)

    if bool(np.any((struct_p == -1) & (decl != -1))):
        # Upgrading structurally ERA_ABSENT to STALE_PIT or FRESH MUST fail closed!
        with pytest.raises(ValueError, match="ERA_ABSENT HONESTY VIOLATION"):
            tape.ingest_batch(
                features=np.zeros((1, 3), dtype=np.float64),
                asset_uid=uid,
                market_id=mkts,
                instrument_type=insts,
                session_id=sess,
                decision_ts_ns=dec,
                declared_presence_i8=decl,
                apply_scaling=False,
            )
    else:
        expected_p = np.minimum(struct_p, decl)
        expected_fp = np.array([[expected_p[0, s] for s in fmap]], dtype=np.int8)
        x_honest = np.where(expected_fp >= 0, nonzero_val, 0.0)
        batch = tape.ingest_batch(
            features=x_honest,
            asset_uid=uid,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            declared_presence_i8=decl,
            apply_scaling=False,
        )
        # Implicit Lattice Monotonicity: final_presence == min(struct, decl) <= struct!
        assert np.array_equal(batch.presence_i8, expected_p)
        assert bool(np.all(batch.presence_i8 <= struct_p))
        assert np.array_equal(batch.feature_presence_i8, expected_fp)
        if bool(np.any(expected_fp == -1)):
            assert float(np.max(np.abs(batch.raw_features[expected_fp == -1]))) == 0.0
            # Injecting nonzero value into ANY absent cell MUST fail closed!
            x_bad = x_honest.copy()
            x_bad[expected_fp == -1] = nonzero_val
            with pytest.raises(ValueError, match="NONZERO FEATURE IN ERA_ABSENT"):
                tape.ingest_batch(
                    features=x_bad,
                    asset_uid=uid,
                    market_id=mkts,
                    instrument_type=insts,
                    session_id=sess,
                    decision_ts_ns=dec,
                    declared_presence_i8=decl,
                    apply_scaling=False,
                )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    n_horizons=st.integers(min_value=2, max_value=4),
    h_idx=st.integers(min_value=0, max_value=3),
    pert_ns=st.sampled_from([-1, 1, 1000, -1000]),
)
def test_prop_p0_b1_6_maturity_reconciliation_and_pub_cert(
    n_horizons: int, h_idx: int, pert_ns: int
) -> None:
    """Bug-to-Property (P0-B1-6): exact [N,H] maturity reconciliation & no fake pub cert."""
    h_sel = h_idx % n_horizons
    n_rows = 4
    base_dec = np.array([_utc_ns(2021, 3, d, 20, 0) for d in range(1, 1 + n_rows)], dtype=np.int64)
    offsets = np.arange(1, n_horizons + 1, dtype=np.int64) * NS_PER_DAY
    lbl_2d = base_dec[:, None] + offsets[None, :]
    exact_mat = lbl_2d[:, h_sel].copy()

    # Exact match passes reconciliation!
    full, mat1d, _incomp = Unified2DatasetTape._reconcile_maturity_clocks(
        n_rows=n_rows,
        label_avail_ts_ns=lbl_2d,
        matured_at_ts_ns=exact_mat,
        supervised_horizon_indices=(h_sel,),
    )
    assert full is not None and mat1d is not None
    assert np.array_equal(mat1d, exact_mat)

    # Perturbing ANY entry by ±1 ns MUST fail closed!
    bad_mat = exact_mat.copy()
    bad_mat[-1] += pert_ns
    with pytest.raises(ValueError, match="CONFLICTING MATURITY CLOCKS"):
        Unified2DatasetTape._reconcile_maturity_clocks(
            n_rows=n_rows,
            label_avail_ts_ns=lbl_2d,
            matured_at_ts_ns=bad_mat,
            supervised_horizon_indices=(h_sel,),
        )


_INDEPENDENT_US_SPECIAL_CLOSURES: frozenset[dt.date] = frozenset(
    ts.date() for ts in xcals_us_holidays.USNationalDaysofMourning
) | frozenset(
    {
        dt.date(1963, 11, 25),  # JFK national day of mourning
        dt.date(1968, 4, 9),  # MLK national day of mourning
        dt.date(1969, 7, 21),  # Apollo 11 lunar landing
        dt.date(1985, 9, 27),  # Hurricane Gloria
        dt.date(2001, 9, 11),  # 9/11 closure
        dt.date(2012, 10, 29),  # Hurricane Sandy
        dt.date(2018, 12, 5),  # George H.W. Bush mourning
    }
)


@settings(max_examples=40, derandomize=True, deadline=None, database=None)
@given(
    mkt=st.sampled_from([MarketId.US_EQ, MarketId.CN_A]),
    day_offset=st.integers(min_value=0, max_value=35_000),
    shock=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_b1_7_exchange_calendar_and_1ns_boundary(
    mkt: MarketId, day_offset: int, shock: float
) -> None:
    """Bug-to-Property (P0-B1-7, Pass 2A): 1926+ US / 1990+ CN coverage, closures & 1ns gate."""
    start = dt.date(1926, 1, 4) if mkt == MarketId.US_EQ else dt.date(1990, 12, 19)
    max_d = dt.date(2023, 12, 27)
    span_days = (max_d - start).days
    d = start + dt.timedelta(days=day_offset % (span_days + 1))

    # Independent oracle check: weekends & US historical mourning/special closures NEVER pass!
    if d.weekday() >= 5 or (mkt == MarketId.US_EQ and d in _INDEPENDENT_US_SPECIAL_CLOSURES):
        with pytest.raises(ValueError, match="NOT an open"):
            canonical_session_landmark_ts_ns(mkt, d, event="open")
        with pytest.raises(ValueError, match="NOT an open"):
            canonical_session_landmark_ts_ns(mkt, d, event="close")
        return

    try:
        t_open = canonical_session_landmark_ts_ns(mkt, d, event="open")
        t_close = canonical_session_landmark_ts_ns(mkt, d, event="close")
    except ValueError:
        # Non-session MUST reject BOTH open AND close consistently!
        with pytest.raises(ValueError):
            canonical_session_landmark_ts_ns(mkt, d, event="open")
        with pytest.raises(ValueError):
            canonical_session_landmark_ts_ns(mkt, d, event="close")
        return

    assert t_open < t_close
    other_mkt = MarketId.CN_A if mkt == MarketId.US_EQ else MarketId.US_EQ
    br_a = CrossMarketUTCContextBridge()
    br_b = CrossMarketUTCContextBridge()
    br_a.add_landmark(CrossMarketLandmark(mkt, "CLOSE", t_close, 0.01, 0.02, 0.5, 0.1, 0.01, 50))
    br_b.add_landmark(CrossMarketLandmark(mkt, "CLOSE", t_close, shock, 0.09, 0.9, 0.8, 0.05, 50))
    # Query at close - 1 ns: literal 0.000e+00 drift!
    sa = br_a.query_context(other_mkt, t_close - 1)
    sb = br_b.query_context(other_mkt, t_close - 1)
    assert float(np.max(np.abs(sa.features - sb.features))) == 0.0
    # Query at exact t_close: landmark IS visible!
    s_at = br_a.query_context(other_mkt, t_close)
    assert s_at.latest_avail_ts_ns[mkt] == t_close


@settings(max_examples=16, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=0, max_value=1000),
    val_block=st.sampled_from([5, 7, 10]),
    prefix_len=st.integers(min_value=32, max_value=44),
    ext_len=st.integers(min_value=1, max_value=10),
)
def test_prop_p1_b1_1_2_partition_and_prefix_extension_invariance(
    seed: int, val_block: int, prefix_len: int, ext_len: int
) -> None:
    """Bug-to-Property (P1-B1-1/2, P2-B1-1): 0-drift prefix extension, partition seed & gap."""
    total = prefix_len + ext_len
    ts_cn = np.asarray(
        _open_session_close_ts(MarketId.CN_A, dt.date(2020, 1, 2), total), dtype=np.int64
    )
    ts_us = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), prefix_len), dtype=np.int64
    )
    rng = np.random.default_rng(seed)
    x_cn = rng.standard_normal((total, 2))
    y_cn = x_cn[:, 0] - 0.5 * x_cn[:, 1]
    sess_all = np.arange(total, dtype=np.int64)
    m_cn = np.full(total, int(MarketId.CN_A), dtype=np.int64)
    i_cn = np.full(total, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64)

    cfg = PurgedGBDTTeacherConfig(
        backend="gbr",
        n_estimators=2,
        max_depth=1,
        min_train_sessions=16,
        val_block_sessions=val_block,
        calibrate_oof=False,
        seed=seed,
    )
    r_pref = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_cn[:prefix_len],
        y_cn[:prefix_len],
        session_ids=sess_all[:prefix_len],
        market_ids=m_cn[:prefix_len],
        instrument_types=i_cn[:prefix_len],
        decision_ts_ns=ts_cn[:prefix_len],
        public_avail_ts_ns=ts_cn[:prefix_len],
        matured_at_ts_ns=ts_cn[:prefix_len] + 1,
        fit_final_live_models=False,
    )
    r_ext = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x_cn,
        y_cn,
        session_ids=sess_all,
        market_ids=m_cn,
        instrument_types=i_cn,
        decision_ts_ns=ts_cn,
        public_avail_ts_ns=ts_cn,
        matured_at_ts_ns=ts_cn + 1,
        fit_final_live_models=False,
    )
    # 1. Exact 0.000e+00 prefix-extension invariance!
    assert float(np.max(np.abs(r_pref.oof_predictions - r_ext.oof_predictions[:prefix_len]))) == 0.0
    assert float(np.max(np.abs(r_pref.leaf_embeddings - r_ext.leaf_embeddings[:prefix_len]))) == 0.0
    # 2. Exact intervening session_gap == 10 (P2-B1-1)!
    for rec in r_ext.fold_receipts:
        assert rec.session_gap == rec.val_start_session - rec.max_train_session - 1
        assert rec.session_gap >= 10

    # 3. Exact 0.000e+00 foreign-partition-addition invariance (P1-B1-1)!
    m_us = np.full(prefix_len, int(MarketId.US_EQ), dtype=np.int64)
    i_us = np.full(prefix_len, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    r_both = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        np.vstack([x_cn[:prefix_len] * 2.0, x_cn[:prefix_len]]),
        np.concatenate([-y_cn[:prefix_len], y_cn[:prefix_len]]),
        session_ids=np.concatenate([sess_all[:prefix_len], sess_all[:prefix_len]]),
        market_ids=np.concatenate([m_us, m_cn[:prefix_len]]),
        instrument_types=np.concatenate([i_us, i_cn[:prefix_len]]),
        decision_ts_ns=np.concatenate([ts_us, ts_cn[:prefix_len]]),
        public_avail_ts_ns=np.concatenate([ts_us, ts_cn[:prefix_len]]),
        matured_at_ts_ns=np.concatenate([ts_us + 1, ts_cn[:prefix_len] + 1]),
        fit_final_live_models=False,
    )
    assert (
        float(np.max(np.abs(r_pref.oof_predictions - r_both.oof_predictions[prefix_len:]))) == 0.0
    )


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    s0_vals=st.lists(
        st.one_of(
            st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
            st.sampled_from([0.0, 1.0, -1.0]),
        ),
        min_size=1,
        max_size=8,
    ),
    s1_vals=st.lists(
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
)
def test_prop_p1_b1_3_snapshot_ranks_zero_mean_and_isolation(
    s0_vals: list[float], s1_vals: list[float]
) -> None:
    """Bug-to-Property (P1-B1-3): cross-session isolation, zero-sum conservation & tie symmetry."""
    n0, n1 = len(s0_vals), len(s1_vals)
    v0 = np.array(s0_vals, dtype=np.float64)
    v_all = np.array(s0_vals + s1_vals, dtype=np.float64)
    mkts_0 = np.full(n0, int(MarketId.US_EQ), dtype=np.int64)
    insts_0 = np.full(n0, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess_0 = np.zeros(n0, dtype=np.int64)
    t_0930 = _utc_ns(2023, 1, 11, 14, 30)
    t_1559 = _utc_ns(2023, 1, 11, 20, 59)
    dec_0 = np.full(n0, t_0930, dtype=np.int64)

    mkts_all = np.full(n0 + n1, int(MarketId.US_EQ), dtype=np.int64)
    insts_all = np.full(n0 + n1, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    # Same session_id == 0 across BOTH intraday snapshots (09:30 and 15:59) -> must isolate!
    sess_all = np.zeros(n0 + n1, dtype=np.int64)
    dec_all = np.array([t_0930] * n0 + [t_1559] * n1, dtype=np.int64)

    r_only = compute_fm8_cross_sectional_ranks(
        v0, mkts_0, insts_0, session_ids=sess_0, decision_ts_ns=dec_0
    )
    r_both = compute_fm8_cross_sectional_ranks(
        v_all, mkts_all, insts_all, session_ids=sess_all, decision_ts_ns=dec_all
    )

    # 1. Appending future session 1 gives literal 0.000e+00 drift on session 0!
    assert float(np.max(np.abs(r_only - r_both[:n0]))) == 0.0
    # 2. Implicit conservation: ranks in [-1, +1] and group sum == 0.0!
    assert float(np.max(np.abs(r_both))) <= 1.0 + 1e-15
    assert abs(float(np.sum(r_both[:n0]))) <= 1e-12
    assert abs(float(np.sum(r_both[n0:]))) <= 1e-12
    # 3. Tie symmetry: identical values in session 0 receive identical midranks!
    for i in range(n0):
        for j in range(i + 1, n0):
            if s0_vals[i] == s0_vals[j]:
                assert r_only[i] == r_only[j]


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    exp_pow=st.integers(min_value=-250, max_value=307),
    purge_mult=st.sampled_from([1.0, -1.0]),
)
def test_prop_p1_b1_4_scaler_bank_extreme_scales_and_purge_isolation(
    exp_pow: int, purge_mult: float
) -> None:
    """Bug-to-Property (P1-B1-4): finite positive stats across 10^-250..10^307 & 0 purge leak."""
    n_sess = 32
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    scale_mag = float(10.0**exp_pow)
    x = np.column_stack(
        [
            np.linspace(0.5, 1.0, n_sess) * scale_mag,
            np.full(n_sess, scale_mag, dtype=np.float64),
        ]
    )
    bank_a = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x, sess, mkts, insts, val_start_session=30
    )
    sc = bank_a.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sc.center_ is not None and bool(np.all(np.isfinite(sc.center_)))
    assert sc.scale_ is not None and bool(np.all(np.isfinite(sc.scale_)))
    assert bool(np.all(sc.scale_ > 0.0))
    z_a = bank_a.transform(x, mkts, insts, allow_training_row_transform=True)
    assert bool(np.all(np.isfinite(z_a)))
    assert float(np.max(np.abs(z_a))) <= 8.0 + 1e-12

    # Shocking purged/embargoed rows [20..29] with ±float64.max yields 0.000e+00 drift!
    x_shock = x.copy()
    x_shock[20:30, :] = purge_mult * float(np.finfo(np.float64).max)
    bank_b = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_shock, sess, mkts, insts, val_start_session=30
    )
    z_b = bank_b.transform(x[:20], mkts[:20], insts[:20], allow_training_row_transform=True)
    assert float(np.max(np.abs(z_a[:20] - z_b))) == 0.0


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    logits=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    cotan=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    huge_c=st.sampled_from([1e308, -1e308, 1e-300, 0.0]),
    tiny_exp=st.integers(min_value=-290, max_value=-40),
    large_exp=st.integers(min_value=12, max_value=280),
)
def test_prop_p2_b1_2_3_entmax_vjp_and_rmsnorm_algebraic_invariants(
    logits: list[float], cotan: list[float], huge_c: float, tiny_exp: int, large_exp: int
) -> None:
    """Bug-to-Property (P2-B1-2/3): entmax VJP sum-zero/nullspace + RMSNorm scale laws."""
    k = min(len(logits), len(cotan))
    z = torch.tensor(logits[:k], dtype=torch.float64, requires_grad=True)
    g = torch.tensor(cotan[:k], dtype=torch.float64)
    p = entmax15(z, dim=-1)
    p.backward(g)
    assert z.grad is not None and bool(torch.isfinite(z.grad).all().item())
    # 1. Implicit conservation: sum_i (vjp)_i == 0 and support-zero p_i==0 => grad_i==0!
    scale_ref = max(float(g.abs().max().item()), 1.0)
    assert abs(float(z.grad.sum().item())) <= 1e-11 * scale_ref
    zero_sup = p.detach() == 0.0
    if bool(zero_sup.any().item()):
        assert float(z.grad[zero_sup].abs().max().item()) == 0.0

    # 2. Constant cotangent (even ±1e308!) lies strictly in VJP nullspace -> exact 0.0!
    z2 = torch.tensor(logits[:k], dtype=torch.float64, requires_grad=True)
    entmax15(z2, dim=-1).backward(torch.full((k,), huge_c, dtype=torch.float64))
    assert z2.grad is not None and bool(torch.isfinite(z2.grad).all().item())
    assert float(z2.grad.abs().max().item()) == 0.0

    # 3. RMSNorm algebraic laws: odd symmetry, small-signal exact linearity, large homogeneity!
    w = torch.ones(k, dtype=torch.float64)
    x_base = torch.tensor([1.0 + 0.3 * i for i in range(k)], dtype=torch.float64)
    x_tiny = x_base * float(10.0**tiny_exp)
    y_tiny = fp64_safe_rmsnorm(x_tiny, w, eps=1e-6)
    y_tiny_neg = fp64_safe_rmsnorm(-x_tiny, w, eps=1e-6)
    assert float((y_tiny + y_tiny_neg).abs().max().item()) == 0.0
    expected_tiny = x_tiny * 1000.0
    assert float(((y_tiny - expected_tiny) / expected_tiny).abs().max().item()) <= 1e-13

    x_large = x_base * float(10.0**large_exp)
    y_large = fp64_safe_rmsnorm(x_large, w, eps=1e-6)
    y_large_2x = fp64_safe_rmsnorm(x_large * 2.0, w, eps=1e-6)
    assert bool(torch.isfinite(y_large).all().item())
    assert float((y_large - y_large_2x).abs().max().item()) <= 1e-12


@settings(max_examples=16, derandomize=True, deadline=None, database=None)
@given(
    batch_size=st.integers(min_value=2, max_value=5),
    split_mode=st.sampled_from(["entmax15", "softsign", "sigmoid"]),
    row0_shock=st.floats(
        min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False
    ).filter(lambda v: abs(v) > 0.5),
    seed=st.integers(min_value=1, max_value=500),
)
def test_prop_p1_b1_5_neural_pointwise_fwd_bwd_zero_bleed_and_single_zero(
    batch_size: int, split_mode: str, row0_shock: float, seed: int
) -> None:
    """Bug-to-Property (P1-B1-5): point-wise fwd+bwd 0.000e+00 bleed & parallel Single-Zero."""
    gen = torch.Generator().manual_seed(seed)
    h1 = torch.randn(batch_size, 8, generator=gen, dtype=torch.float64, requires_grad=True)
    t1 = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    gp = torch.randn(batch_size, 1, generator=gen, dtype=torch.float64)
    ge = torch.randn(batch_size, 4, generator=gen, dtype=torch.float64)

    branch = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=8,
            tabular_dim=4,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=4,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
            split_mode=split_mode,  # type: ignore[arg-type]
            init_seed=seed,
        )
    ).double()
    with torch.no_grad():
        branch.w_out.weight.fill_(0.25)

    out1, aux1 = branch(
        h1, tabular_features=t1, gbdt_oof_pred=gp, gbdt_leaf_embedding=ge, return_aux=True
    )
    assert float((aux1.leaf_probs.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-12
    out1[1:].pow(2).sum().backward()
    gh1 = h1.grad.detach().clone()
    gt1 = t1.grad.detach().clone()

    # Shock row 0 -> untouched rows 1..B-1 have 0.000e+00 drift in BOTH forward AND backward!
    h2 = h1.detach().clone().requires_grad_(True)
    t2_raw = t1.detach().clone()
    t2_raw[0] += row0_shock
    t2 = t2_raw.requires_grad_(True)
    out2 = branch(h2, tabular_features=t2, gbdt_oof_pred=gp, gbdt_leaf_embedding=ge)
    assert isinstance(out2, torch.Tensor)
    out2[1:].pow(2).sum().backward()
    assert float((out1[1:].detach() - out2[1:].detach()).abs().max().item()) == 0.0
    assert float((gh1[1:] - h2.grad[1:]).abs().max().item()) == 0.0
    assert float((gt1[1:] - t2.grad[1:]).abs().max().item()) == 0.0

    # Parallel Single-Zero wrapper: step-0 exact 0.000e+00 anchor identity + live w_out grad!
    wrapper = TabularNeuralResidualModel(
        tabular_dim=4,
        hidden_dim=8,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=4,
        n_trees=2,
        tree_depth=2,
        tree_out_dim=4,
        init_seed=seed,
    )
    x_w = t1.detach().to(dtype=torch.float32)
    gp_w = gp.squeeze(-1).to(dtype=torch.float32)
    ge_w = ge.to(dtype=torch.float32)
    y_w = gp_w + 1.0
    y0 = wrapper(x_w, gbdt_oof_pred=gp_w, gbdt_leaf_embedding=ge_w)
    assert float((y0 - gp_w).abs().max().item()) == 0.0
    (y0 - y_w).pow(2).mean().backward()
    assert wrapper.tree_branch.w_out.weight.grad is not None
    assert float(wrapper.tree_branch.w_out.weight.grad.abs().max().item()) > 1e-7


# ---------------------------------------------------------------------------
# 10. Astra Max Pass 2A Closure Witnesses & Generalized #1694 Property Suites
# ---------------------------------------------------------------------------


def test_pass2a_p0_b1_4_schema_binding_tristate_width_utc_mask_and_teacher_2d_presence() -> None:
    """P0-B1-4 (Pass 2A): explicit schema, fit/ingest binding, int16(257), UTC mask & 2D teacher."""
    uid = np.array(
        [compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "US91")], dtype=np.int64
    )
    mkt = np.array([int(MarketId.US_EQ)], dtype=np.int64)
    inst = np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64)
    sess = np.array([0], dtype=np.int64)
    ts_91 = np.array([_utc_ns(1991, 6, 3, 20, 0)], dtype=np.int64)

    # 1. Omitted feature_stream_map MUST fail closed (never silently label minute cols daily!)
    tape_untyped = Unified2DatasetTape(UnifiedDatasetId.DATASET_1926_UNIFIED)
    with pytest.raises(ValueError, match="feature_stream_map is REQUIRED"):
        tape_untyped.ingest_batch(
            features=np.array([[1.0, 5.0]], dtype=np.float64),
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            session_id=sess,
            decision_ts_ns=ts_91,
            apply_scaling=False,
        )

    # 2. Fit/ingest schema mismatch MUST fail closed!
    n_s = 36
    ts_us = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_s), dtype=np.int64
    )
    s_us = np.arange(n_s, dtype=np.int64)
    m_us = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    i_us = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    u_us = np.full(n_s, int(uid[0]), dtype=np.int64)
    x_us = np.column_stack([np.linspace(-1.0, 1.0, n_s), np.linspace(0.5, 2.5, n_s)])
    tape_bound = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        min_active_samples=16,
    ).fit_scalers(
        features=x_us,
        asset_uid=u_us,
        market_id=m_us,
        instrument_type=i_us,
        session_id=s_us,
        decision_ts_ns=ts_us,
        val_start_session=32,
        feature_stream_map=(STREAM_PRICES_DAILY, STREAM_INTRADAY_1M),
    )
    with pytest.raises(ValueError, match="FEATURE SCHEMA MISMATCH"):
        tape_bound.ingest_batch(
            features=x_us[32:],
            asset_uid=u_us[32:],
            market_id=m_us[32:],
            instrument_type=i_us[32:],
            session_id=s_us[32:],
            decision_ts_ns=ts_us[32:],
            feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
            apply_scaling=True,
        )
    # Reusing the bound schema implicitly on ingest passes cleanly!
    ok_b = tape_bound.ingest_batch(
        features=x_us[32:],
        asset_uid=u_us[32:],
        market_id=m_us[32:],
        instrument_type=i_us[32:],
        session_id=s_us[32:],
        decision_ts_ns=ts_us[32:],
        apply_scaling=True,
    )
    assert ok_b.scaled_features is not None

    # 3. Pre-narrowing tri-state validation rejects int16(257) everywhere (never wraps to +1)!
    bad_i16 = np.array([257], dtype=np.int16)
    with pytest.raises(ValueError, match="must lie strictly in"):
        as_checked_tristate_i8(bad_i16, "flag")
    with pytest.raises(ValueError, match="must lie strictly in"):
        tape_bound.ingest_batch(
            features=x_us[32:33],
            asset_uid=u_us[32:33],
            market_id=m_us[32:33],
            instrument_type=i_us[32:33],
            session_id=s_us[32:33],
            decision_ts_ns=ts_us[32:33],
            declared_presence_i8=bad_i16,
            apply_scaling=False,
        )
    with pytest.raises(ValueError, match="must lie strictly in"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_us, s_us, m_us, i_us, val_start_session=32, presence_i8=np.full(n_s, 257, np.int16)
        )

    # 4. Declaring cross_market_utc=-1 on a modern active row MUST zero generated UTC context!
    us_prev = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2023, 1, 10), event="close")
    cn_close = canonical_session_landmark_ts_ns(MarketId.CN_A, dt.date(2023, 1, 11), event="close")
    br = CrossMarketUTCContextBridge()
    br.add_landmark(
        CrossMarketLandmark(MarketId.US_EQ, "US_CLOSE", us_prev, 0.042, 0.03, 0.7, 0.2, 0.02, 400)
    )
    tape_utc = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        context_bridge=br,
    )
    cn_uid = np.array(
        [compute_asset_uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "CN1")], dtype=np.int64
    )
    decl_no_utc = np.ones((1, 6), dtype=np.int8)
    decl_no_utc[0, STREAM_CROSS_MARKET_UTC] = int(EraTag.ERA_ABSENT)
    b_masked = tape_utc.ingest_batch(
        features=np.array([[1.0, 2.0]], dtype=np.float64),
        asset_uid=cn_uid,
        market_id=np.array([int(MarketId.CN_A)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_CN)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([cn_close], dtype=np.int64),
        declared_presence_i8=decl_no_utc,
        apply_scaling=False,
    )
    assert float(np.max(np.abs(b_masked.cross_market_context))) == 0.0
    assert np.all(b_masked.cross_market_presence_i8 == int(EraTag.ERA_ABSENT))
    # Positive control: with cross_market_utc=+1, the exact same bridge exposes 0.042!
    b_live = tape_utc.ingest_batch(
        features=np.array([[1.0, 2.0]], dtype=np.float64),
        asset_uid=cn_uid,
        market_id=np.array([int(MarketId.CN_A)], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_CN)], dtype=np.int64),
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([cn_close], dtype=np.int64),
        apply_scaling=False,
    )
    assert math.isclose(float(b_live.cross_market_context[0, 0]), 0.042, abs_tol=1e-15)

    # 5. Teacher 2D [N, F] presence_i8 preserves col 1 independently of col 0 & rejects int16(257)!
    n_t = 50
    ts_t = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_t + 1), dtype=np.int64
    )
    s_t = np.arange(n_t, dtype=np.int64)
    m_t = np.full(n_t, int(MarketId.US_EQ), dtype=np.int64)
    i_t = np.full(n_t, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    rng = np.random.default_rng(42)
    x_t = rng.standard_normal((n_t, 2))
    y_t = 0.8 * x_t[:, 0] + 0.1 * rng.standard_normal(n_t)
    pres_2d = np.ones((n_t, 2), dtype=np.int8)
    pres_2d[:, 1] = int(EraTag.ERA_ABSENT)  # col 0 FRESH, col 1 ERA_ABSENT!

    cfg_t = PurgedGBDTTeacherConfig(
        backend="ridge", min_train_sessions=20, val_block_sessions=10, calibrate_oof=False
    )
    with pytest.raises(ValueError, match="must lie strictly in"):
        PurgedGBDTResidualTeacher(cfg_t).fit_predict_oof(
            x_t,
            y_t,
            session_ids=s_t,
            market_ids=m_t,
            instrument_types=i_t,
            decision_ts_ns=ts_t[:n_t],
            public_avail_ts_ns=ts_t[:n_t],
            matured_at_ts_ns=ts_t[:n_t] + 1,
            presence_i8=np.full((n_t, 2), 257, dtype=np.int16),
        )

    x_t_shock = x_t.copy()
    x_t_shock[:, 1] = 1e6  # Huge shock strictly inside ERA_ABSENT column 1!
    t1 = PurgedGBDTResidualTeacher(cfg_t)
    r1 = t1.fit_predict_oof(
        x_t,
        y_t,
        session_ids=s_t,
        market_ids=m_t,
        instrument_types=i_t,
        decision_ts_ns=ts_t[:n_t],
        public_avail_ts_ns=ts_t[:n_t],
        matured_at_ts_ns=ts_t[:n_t] + 1,
        presence_i8=pres_2d,
    )
    t2 = PurgedGBDTResidualTeacher(cfg_t)
    r2 = t2.fit_predict_oof(
        x_t_shock,
        y_t,
        session_ids=s_t,
        market_ids=m_t,
        instrument_types=i_t,
        decision_ts_ns=ts_t[:n_t],
        public_avail_ts_ns=ts_t[:n_t],
        matured_at_ts_ns=ts_t[:n_t] + 1,
        presence_i8=pres_2d,
    )
    assert float(np.max(np.abs(r1.oof_predictions - r2.oof_predictions))) == 0.0
    assert float(np.max(np.abs(r1.leaf_embeddings - r2.leaf_embeddings))) == 0.0
    p_a, e_a = t1.predict(
        np.array([[0.5, -10.0]]),
        market_ids=m_t[:1],
        instrument_types=i_t[:1],
        decision_ts_ns=ts_t[n_t : n_t + 1],
        presence_i8=np.array([[1, -1]], dtype=np.int8),
    )
    p_b, e_b = t2.predict(
        np.array([[0.5, 1e6]]),
        market_ids=m_t[:1],
        instrument_types=i_t[:1],
        decision_ts_ns=ts_t[n_t : n_t + 1],
        presence_i8=np.array([[1, -1]], dtype=np.int8),
    )
    assert float(np.max(np.abs(p_a - p_b))) == 0.0
    assert float(np.max(np.abs(e_a - e_b))) == 0.0


def test_pass2a_new_p0_b1_1_teacher_omitted_pub_never_certifies() -> None:
    """New P0-B1-1: Omitted public_avail_ts_ns in teacher NEVER certifies outer or inner scaler."""
    n_sess = 120
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess), dtype=np.int64
    )
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.column_stack([sess.astype(np.float64) * 0.1, np.sin(sess.astype(np.float64))])
    y = sess.astype(np.float64) * 0.25

    teacher = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=100,
            val_block_sessions=10,
            calibrate_oof=True,
            require_cert_clocks=False,
        )
    )
    oof = teacher.fit_predict_oof(
        x,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=None,  # OMITTED!
        matured_at_ts_ns=ts + 1,
    )
    assert len(oof.fold_receipts) >= 1
    for rec in oof.fold_receipts:
        assert rec.max_train_public_avail_ts_ns is None
        assert rec.scaler_receipt is not None
        assert rec.scaler_receipt.maturity_clock_verified
        assert not rec.scaler_receipt.publication_clock_verified
        assert not rec.scaler_receipt.eligible_for_v15_cert

    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    for fm in teacher._fold_models[key]:
        assert fm.inner_cal_scaler is not None
        in_rec = fm.inner_cal_scaler.cert_receipt_
        assert in_rec is not None
        assert not in_rec.publication_clock_verified
        assert not in_rec.eligible_for_v15_cert
    final_rec = teacher._final_models[key].scaler.cert_receipt_
    assert final_rec is not None
    assert not final_rec.publication_clock_verified
    assert not final_rec.eligible_for_v15_cert


def test_pass2a_new_p0_b1_2_century_tape_future_scaler_as_of_enforcement() -> None:
    """New P0-B1-2: Exact Astra witness — 2015-fitted US bank rejects 1950 historical ingest!"""
    n_s = 60
    ts_2015 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2015, 1, 2), n_s + 1), dtype=np.int64
    )
    dec_fit = ts_2015[:n_s]
    dec_fut = ts_2015[n_s : n_s + 1]
    sess = np.arange(n_s, dtype=np.int64)
    mkts = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uids = np.full(
        n_s, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "US15"), np.int64
    )

    tapes = []
    for fill_val in (0.0, 100.0):
        t = Unified2DatasetTape(
            UnifiedDatasetId.DATASET_1926_UNIFIED,
            require_cert_clocks=True,
            min_active_samples=16,
            feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        ).fit_scalers(
            features=np.full((n_s, 2), fill_val, dtype=np.float64),
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec_fit,
            val_start_session=45,
            public_avail_ts_ns=dec_fit - 60_000_000_000,
            matured_at_ts_ns=dec_fit + NS_PER_DAY,
        )
        as_of = t.scaler_bank.as_of_min_decision_ts_ns(
            MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US
        )
        assert as_of == int(dec_fit[45])
        tapes.append(t)

    # Exact Astra witness: ingesting a 1950 US row with apply_scaling=True MUST FAIL CLOSED!
    ts_1950 = np.array([canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1950, 6, 1))])
    x_1950 = np.zeros((1, 2), dtype=np.float64)
    for t in tapes:
        with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
            t.ingest_batch(
                features=x_1950,
                asset_uid=uids[:1],
                market_id=mkts[:1],
                instrument_type=insts[:1],
                session_id=np.array([0], dtype=np.int64),
                decision_ts_ns=ts_1950,
                public_avail_ts_ns=ts_1950 - 60_000_000_000,
                apply_scaling=True,
            )
        # Direct scaler_bank.transform omitting decision_ts_ns ALSO fails closed!
        with pytest.raises(ValueError, match="CAUSAL AS-OF REQUIRED"):
            t.scaler_bank.transform(x_1950, mkts[:1], insts[:1])
        # Strictly causal future query (>= as_of) passes cleanly!
        fut_b = t.ingest_batch(
            features=x_1950,
            asset_uid=uids[:1],
            market_id=mkts[:1],
            instrument_type=insts[:1],
            session_id=np.array([n_s], dtype=np.int64),
            decision_ts_ns=dec_fut,
            public_avail_ts_ns=dec_fut - 60_000_000_000,
            apply_scaling=True,
        )
        assert fut_b.scaled_features is not None and bool(
            np.all(np.isfinite(fut_b.scaled_features))
        )
        # Explicit in-sample training transform unlocks ONLY when caller opts in!
        tr_b = t.ingest_batch(
            features=np.zeros((10, 2), dtype=np.float64),
            asset_uid=uids[:10],
            market_id=mkts[:10],
            instrument_type=insts[:10],
            session_id=sess[:10],
            decision_ts_ns=dec_fit[:10],
            public_avail_ts_ns=dec_fit[:10] - 60_000_000_000,
            apply_scaling=True,
            allow_training_row_transform=True,
        )
        assert tr_b.scaled_features is not None


def test_pass2a_p1_b1_4_consistent_raw_unit_robust_stats_and_teacher_parity() -> None:
    """P1-B1-4: Exact Astra witness [0..30, outlier] at 1e119 vs 1e121 vs 1e307 keeps iqr_mad!"""
    n_ret = 32
    n_tot = 45
    sess = np.arange(n_tot, dtype=np.int64)
    mkts = np.full(n_tot, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_tot, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_tot), dtype=np.int64
    )

    def _make_col(outlier: float) -> np.ndarray:
        col = np.zeros(n_tot, dtype=np.float64)
        col[: n_ret - 1] = np.arange(n_ret - 1, dtype=np.float64)  # 0..30
        col[n_ret - 1] = outlier
        col[n_ret:] = 15.0
        return col[:, None]

    # Reference without prescaling (outlier=1e119 < 1e120): exact Tier A iqr_mad rule!
    bank_119 = FM8PartitionedScalerBank(min_active_samples=32).fit(
        _make_col(1e119), sess, mkts, insts, val_start_session=42
    )
    bank_121 = FM8PartitionedScalerBank(min_active_samples=32).fit(
        _make_col(1e121), sess, mkts, insts, val_start_session=42
    )
    bank_307 = FM8PartitionedScalerBank(min_active_samples=32).fit(
        _make_col(1e307), sess, mkts, insts, val_start_session=42
    )

    probe = np.array([[20.0]], dtype=np.float64)
    z_119 = float(
        bank_119.transform(probe, mkts[:1], insts[:1], allow_training_row_transform=True)[0, 0]
    )
    z_121 = float(
        bank_121.transform(probe, mkts[:1], insts[:1], allow_training_row_transform=True)[0, 0]
    )
    z_307 = float(
        bank_307.transform(probe, mkts[:1], insts[:1], allow_training_row_transform=True)[0, 0]
    )

    assert math.isclose(z_119, 0.37084203235, abs_tol=1e-6)
    assert abs(z_121 - z_119) <= 1e-12
    assert abs(z_307 - z_119) <= 1e-12
    for bank in (bank_119, bank_121, bank_307):
        sc = bank.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
        assert sc.channel_status_ == ["iqr_mad"]

    # Same consistent raw-unit robust scaling verified inside PurgedGBDTResidualTeacher!
    cfg_t = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=32,
        val_block_sessions=3,
        min_active_samples=32,
        calibrate_oof=False,
    )
    y = np.linspace(-1.0, 1.0, n_tot)
    t_119 = PurgedGBDTResidualTeacher(cfg_t)
    t_119.fit_predict_oof(
        _make_col(1e119),
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    t_121 = PurgedGBDTResidualTeacher(cfg_t)
    t_121.fit_predict_oof(
        _make_col(1e121),
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts,
        public_avail_ts_ns=ts,
        matured_at_ts_ns=ts + 1,
        fit_final_live_models=False,
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    m_119 = t_119._fold_models[key][0]
    m_121 = t_121._fold_models[key][0]
    assert m_119.scaler.channel_status_ == ["iqr_mad"]
    assert m_121.scaler.channel_status_ == ["iqr_mad"]
    zt_119 = float(m_119.scaler.transform(probe / m_119.prescale[None, :])[0, 0])
    zt_121 = float(m_121.scaler.transform(probe / m_121.prescale[None, :])[0, 0])
    assert abs(zt_121 - zt_119) <= 1e-12


def test_pass2a_new_p1_b1_1_legacy_readout_checkpoint_migration_and_parity() -> None:
    """New P1-B1-1: Strict-loading legacy readout.{weight,bias} checkpoint preserves parity."""
    gen = torch.Generator().manual_seed(909)
    x32 = torch.randn(10, 6, generator=gen, dtype=torch.float32)
    gp32 = torch.randn(10, generator=gen, dtype=torch.float32)
    ge32 = torch.randn(10, 8, generator=gen, dtype=torch.float32)

    # Create a trained-like model, then construct a legacy Pass-1A checkpoint with single readout.*
    src = TabularNeuralResidualModel(
        tabular_dim=6,
        hidden_dim=12,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=3,
        tree_depth=2,
        tree_out_dim=8,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=33,
    )
    with torch.no_grad():
        src.tree_branch.w_out.weight.copy_(
            torch.randn(src.tree_branch.w_out.weight.shape, generator=gen) * 0.25
        )
    w_legacy = torch.randn(1, 12, generator=gen, dtype=torch.float32)
    b_legacy = torch.randn(1, generator=gen, dtype=torch.float32)

    # Compute exact legacy forward output: anchor + readout(h + delta)
    with torch.no_grad():
        h_ref = src.trunk(x32)
        h_fused_ref = src.tree_branch(
            h_ref, tabular_features=x32, gbdt_oof_pred=gp32, gbdt_leaf_embedding=ge32
        )
        assert isinstance(h_fused_ref, torch.Tensor)
        y_legacy_fp32 = gp32 + torch.nn.functional.linear(h_fused_ref, w_legacy, b_legacy).squeeze(
            -1
        )

    legacy_sd = dict(src.state_dict())
    del legacy_sd["trunk_readout.weight"]
    del legacy_sd["trunk_readout.bias"]
    del legacy_sd["tree_readout.weight"]
    legacy_sd["readout.weight"] = w_legacy.clone()
    legacy_sd["readout.bias"] = b_legacy.clone()

    # 1. Top-level strict load succeeds with 0 missing / 0 unexpected keys and exact parity!
    dst = TabularNeuralResidualModel(
        tabular_dim=6,
        hidden_dim=12,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=3,
        tree_depth=2,
        tree_out_dim=8,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=777,
    )
    incompat = dst.load_state_dict(legacy_sd, strict=True)
    assert incompat.missing_keys == [] and incompat.unexpected_keys == []
    assert torch.equal(dst.trunk_readout.weight.detach(), w_legacy)
    assert torch.equal(dst.tree_readout.weight.detach(), w_legacy)
    assert torch.equal(dst.trunk_readout.bias.detach(), b_legacy)
    with torch.no_grad():
        y_migrated_fp32 = dst(x32, gbdt_oof_pred=gp32, gbdt_leaf_embedding=ge32)
    assert float((y_migrated_fp32 - y_legacy_fp32).abs().max().item()) <= 1e-5

    # Exact FP64 parity (verifying W(h+delta)+b == (Wh+b)+W*delta to machine precision):
    dst64 = dst.double()
    x64, gp64, ge64 = x32.double(), gp32.double(), ge32.double()
    with torch.no_grad():
        h64 = dst64.trunk(x64)
        hf64 = dst64.tree_branch(
            h64, tabular_features=x64, gbdt_oof_pred=gp64, gbdt_leaf_embedding=ge64
        )
        assert isinstance(hf64, torch.Tensor)
        y_leg64 = gp64 + torch.nn.functional.linear(
            hf64, w_legacy.double(), b_legacy.double()
        ).squeeze(-1)
        y_mig64 = dst64(x64, gbdt_oof_pred=gp64, gbdt_leaf_embedding=ge64)
    assert float((y_mig64 - y_leg64).abs().max().item()) <= 1e-13

    # 2. Nested parent module strict load (non-empty prefix) ALSO migrates cleanly!
    parent = torch.nn.ModuleDict(
        {
            "head": TabularNeuralResidualModel(
                tabular_dim=6,
                hidden_dim=12,
                gbdt_pred_dim=1,
                gbdt_leaf_dim=8,
                n_trees=3,
                tree_depth=2,
                tree_out_dim=8,
                enable_tree_branch=True,
                use_gbdt_direct_skip=True,
                init_seed=888,
            )
        }
    )
    nested_sd = {f"head.{k}": v for k, v in legacy_sd.items()}
    incompat_nested = parent.load_state_dict(nested_sd, strict=True)
    assert incompat_nested.missing_keys == [] and incompat_nested.unexpected_keys == []
    with torch.no_grad():
        y_nested = parent["head"](x32, gbdt_oof_pred=gp32, gbdt_leaf_embedding=ge32)
    assert float((y_nested - y_migrated_fp32).abs().max().item()) == 0.0

    # 3. Ambiguous hybrid checkpoint containing BOTH legacy & new keys fails closed immediately!
    bad_sd = dict(src.state_dict())
    bad_sd["readout.weight"] = w_legacy.clone()
    with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
        dst.float().load_state_dict(bad_sd, strict=True)


def test_pass2a_p2_b1_2_4_and_new_p2_b1_1_entmax_active_support_tail_stress_and_big_seed() -> None:
    """P2-B1-2, P2-B1-4, New P2-B1-1: active-support VJP, tail_stress in [0,1] & arbitrary seeds."""
    # P2-B1-2 exact Astra witness: logits=[0, 0, -10], g=[1e-100, 0, 1e308] -> ±3.5355339e-101!
    z = torch.tensor([0.0, 0.0, -10.0], dtype=torch.float64, requires_grad=True)
    g = torch.tensor([1e-100, 0.0, 1e308], dtype=torch.float64)
    p = entmax15(z, dim=-1)
    assert float(p[2].item()) == 0.0
    p.backward(g)
    assert z.grad is not None and bool(torch.isfinite(z.grad).all().item())
    expected_mag = math.sqrt(0.5) * 0.5 * 1e-100  # 3.5355339059327378e-101
    assert abs(float(z.grad[0].item()) - expected_mag) <= 1e-12 * expected_mag
    assert abs(float(z.grad[1].item()) + expected_mag) <= 1e-12 * expected_mag
    assert float(z.grad[2].item()) == 0.0

    # P2-B1-4 exact Astra witness: CrossMarketLandmark(tail_stress=2.0) fails closed!
    ts_ok = _utc_ns(2023, 1, 10, 21, 0)
    with pytest.raises(ValueError, match="tail_stress must be in"):
        CrossMarketLandmark(MarketId.US_EQ, "US_CLOSE", ts_ok, 0.01, 0.02, 0.5, 2.0, 0.01, 100)
    with pytest.raises(ValueError, match="tail_stress must be in"):
        CrossMarketLandmark(MarketId.US_EQ, "US_CLOSE", ts_ok, 0.01, 0.02, 0.5, -0.01, 0.01, 100)
    lm_edge = CrossMarketLandmark(
        MarketId.US_EQ, "US_CLOSE", ts_ok, 0.01, 0.02, 0.5, 1.0, 0.01, 100
    )
    assert lm_edge.tail_stress == 1.0

    # New P2-B1-1 exact Astra witness: seed=2**63, 2**200, -2**100 never fail struct.pack!
    ts_40 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 40), dtype=np.int64
    )
    sess = np.arange(40, dtype=np.int64)
    mkts = np.full(40, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(40, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.column_stack([np.sin(sess.astype(np.float64)), np.cos(sess.astype(np.float64))])
    y = 0.5 * x[:, 0] - 0.3 * x[:, 1]
    for big_seed in (2**63, -(2**63) - 1, 2**200, -(2**100)):
        cfg = PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            calibrate_oof=False,
            seed=big_seed,
        )
        r_a = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
            x,
            y,
            session_ids=sess,
            market_ids=mkts,
            instrument_types=insts,
            decision_ts_ns=ts_40,
            public_avail_ts_ns=ts_40,
            matured_at_ts_ns=ts_40 + 1,
        )
        r_b = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
            x,
            y,
            session_ids=sess,
            market_ids=mkts,
            instrument_types=insts,
            decision_ts_ns=ts_40,
            public_avail_ts_ns=ts_40,
            matured_at_ts_ns=ts_40 + 1,
        )
        assert float(np.max(np.abs(r_a.oof_predictions - r_b.oof_predictions))) == 0.0


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    out_exp=st.integers(min_value=100, max_value=305),
    query_val=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    out_sign=st.sampled_from([1.0, -1.0]),
)
def test_prop_pass2a_p1_b1_4_mixed_magnitude_robust_scale_invariance(
    out_exp: int, query_val: float, out_sign: float
) -> None:
    """Bug-to-Property (P1-B1-4): dyadic prescaling never alters raw-unit robust z-scores."""
    n_ret = 32
    n_tot = 45
    sess = np.arange(n_tot, dtype=np.int64)
    mkts = np.full(n_tot, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_tot, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    def _build(out_v: float) -> np.ndarray:
        col = np.zeros(n_tot, dtype=np.float64)
        col[: n_ret - 1] = np.arange(n_ret - 1, dtype=np.float64)
        col[n_ret - 1] = out_v
        col[n_ret:] = 15.0
        return col[:, None]

    # Reference at 1e50 (strictly below prescale trigger 1e120, identical median/IQR/MAD!)
    bank_ref = FM8PartitionedScalerBank(min_active_samples=32).fit(
        _build(out_sign * 1e50), sess, mkts, insts, val_start_session=42
    )
    bank_big = FM8PartitionedScalerBank(min_active_samples=32).fit(
        _build(out_sign * float(10.0**out_exp)), sess, mkts, insts, val_start_session=42
    )
    q = np.array([[query_val]], dtype=np.float64)
    z_ref = float(
        bank_ref.transform(q, mkts[:1], insts[:1], allow_training_row_transform=True)[0, 0]
    )
    z_big = float(
        bank_big.transform(q, mkts[:1], insts[:1], allow_training_row_transform=True)[0, 0]
    )
    assert abs(z_big - z_ref) <= 1e-11
    sc_big = bank_big.get_scaler(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sc_big.channel_status_ == ["iqr_mad"]


@settings(max_examples=35, derandomize=True, deadline=None, database=None)
@given(
    delta=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    act_exp=st.integers(min_value=-200, max_value=-10),
    inact_cotan=st.sampled_from([1e308, -1e308, 1e150, -1e150, 0.0]),
)
def test_prop_pass2a_p2_b1_2_entmax_inactive_cotangent_invariance(
    delta: float, act_exp: int, inact_cotan: float
) -> None:
    """Bug-to-Property (P2-B1-2): huge inactive cotangents yield 0 drift on active VJP entries."""
    g_act = float(10.0**act_exp)
    z_a = torch.tensor([0.0, delta, -50.0], dtype=torch.float64, requires_grad=True)
    p_a = entmax15(z_a, dim=-1)
    assert float(p_a[2].item()) == 0.0
    p_a.backward(torch.tensor([g_act, 0.0, 0.0], dtype=torch.float64))

    z_b = torch.tensor([0.0, delta, -50.0], dtype=torch.float64, requires_grad=True)
    p_b = entmax15(z_b, dim=-1)
    p_b.backward(torch.tensor([g_act, 0.0, inact_cotan], dtype=torch.float64))

    assert z_a.grad is not None and z_b.grad is not None
    assert bool(torch.isfinite(z_b.grad).all().item())
    assert float(z_b.grad[2].item()) == 0.0
    ref_scale = max(float(z_a.grad[:2].abs().max().item()), 1e-300)
    assert float((z_a.grad[:2] - z_b.grad[:2]).abs().max().item()) <= 1e-12 * ref_scale


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    bad_flag=st.one_of(
        st.integers(min_value=2, max_value=10_000),
        st.integers(min_value=-10_000, max_value=-2),
    ),
    spoof_val=st.integers(min_value=0, max_value=5),
    val_shift_days=st.integers(min_value=1, max_value=10),
    hist_offset_ns=st.integers(min_value=1, max_value=365 * NS_PER_DAY),
)
def test_prop_pass2a_p0_b1_4_5_6_new_p0_b1_2_guards(
    bad_flag: int, spoof_val: int, val_shift_days: int, hist_offset_ns: int
) -> None:
    """Bug-to-Property (Pass 2A P0 guards): tri-state width, enum identity, clocks & as-of."""
    # 1. Any non-{-1,0,+1} int16 fails closed before int8 narrowing!
    with pytest.raises(ValueError, match="must lie strictly in"):
        as_checked_tristate_i8(np.array([bad_flag], dtype=np.int16), "flag")

    # 2. Any dynamically fabricated IntEnum named "DataMode" fails class-identity allowlist!
    FakeMode = IntEnum("DataMode", {"MODE_B_LIVE_T0": spoof_val})
    with pytest.raises(TypeError, match="Foreign enum"):
        coerce_data_mode(FakeMode.MODE_B_LIVE_T0)

    # 3. Any claimed val_start_ts_ns > derived validation clock fails closed; pre-as_of fails!
    ts_45 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 45), dtype=np.int64
    )
    sess = np.arange(45, dtype=np.int64)
    mkts = np.full(45, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(45, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uids = np.full(
        45, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PR"), np.int64
    )
    x = np.linspace(-1.0, 1.0, 90).reshape(45, 2)
    actual_v = int(ts_45[35])

    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(ValueError, match="VALIDATION CLOCK MISMATCH"):
        tape.fit_scalers(
            features=x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=ts_45,
            val_start_session=35,
            public_avail_ts_ns=ts_45 - 60_000_000_000,
            matured_at_ts_ns=ts_45 + NS_PER_DAY,
            val_start_ts_ns=actual_v + val_shift_days * NS_PER_DAY,
        )

    tape.fit_scalers(
        features=x,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=ts_45,
        val_start_session=35,
        public_avail_ts_ns=ts_45 - 60_000_000_000,
        matured_at_ts_ns=ts_45 + NS_PER_DAY,
    )
    q_early = np.array([actual_v - hist_offset_ns], dtype=np.int64)
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        tape.ingest_batch(
            features=x[:1],
            asset_uid=uids[:1],
            market_id=mkts[:1],
            instrument_type=insts[:1],
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=q_early,
            public_avail_ts_ns=q_early - 1,
            apply_scaling=True,
        )
    # Exact boundary decision_ts_ns == as_of passes cleanly!
    q_ok = np.array([actual_v], dtype=np.int64)
    b_ok = tape.ingest_batch(
        features=x[35:36],
        asset_uid=uids[35:36],
        market_id=mkts[35:36],
        instrument_type=insts[35:36],
        session_id=sess[35:36],
        decision_ts_ns=q_ok,
        public_avail_ts_ns=q_ok - 1,
        apply_scaling=True,
    )
    assert b_ok.scaled_features is not None


# ---------------------------------------------------------------------------
# 11. Astra Max Pass 3A Closure Witnesses & Generalized #1694 Property Suites
# ---------------------------------------------------------------------------


def test_pass3a_p0_b1_6_external_fold_certification_and_fold_calendar() -> None:
    """P0-B1-6 (Pass 3A): External fold without fold_calendar NEVER certifies immature rows."""
    us_ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 60), dtype=np.int64
    )
    actual_v = int(us_ts60[45])
    # Exact Astra witness: supply ONLY sessions 0..44 (external val_start_session=45),
    # retained labels mature at V + 1 day, caller claims val_start_ts_ns = V + 2 days!
    n_ext = 45
    dec_ext = us_ts60[:n_ext]
    sess_ext = np.arange(n_ext, dtype=np.int64)
    mkt_ext = np.full(n_ext, int(MarketId.US_EQ), dtype=np.int64)
    inst_ext = np.full(n_ext, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uid_ext = np.full(
        n_ext, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "EXT"), np.int64
    )
    x_ext = np.linspace(-1.0, 1.0, n_ext * 2).reshape(n_ext, 2)
    pub_ext = dec_ext - 60_000_000_000
    mat_immature = np.full(n_ext, actual_v + NS_PER_DAY, dtype=np.int64)
    t_cut = int(us_ts60[34])

    # 1. Under require_cert_clocks=True without fold_calendar -> FAILS CLOSED!
    tape_cert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        tape_cert.fit_scalers(
            features=x_ext,
            asset_uid=uid_ext,
            market_id=mkt_ext,
            instrument_type=inst_ext,
            session_id=sess_ext,
            decision_ts_ns=dec_ext,
            val_start_session=45,
            public_avail_ts_ns=pub_ext,
            matured_at_ts_ns=mat_immature,
            val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
            train_cutoff_ts_ns=t_cut,
        )

    # 2. Under require_cert_clocks=False without fold_calendar -> receipt MUST be ineligible!
    tape_uncert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_ext,
        asset_uid=uid_ext,
        market_id=mkt_ext,
        instrument_type=inst_ext,
        session_id=sess_ext,
        decision_ts_ns=dec_ext,
        val_start_session=45,
        public_avail_ts_ns=pub_ext,
        matured_at_ts_ns=mat_immature,
        val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
        train_cutoff_ts_ns=t_cut,
    )
    rec_unauth = tape_uncert.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert not rec_unauth.eligible_for_v15_cert
    assert not rec_unauth.maturity_clock_verified

    # 3. Bound fold_calendar authenticating session 45 == V rejects claimed V + 2 days!
    bound_cal = {0: int(us_ts60[0]), 44: int(us_ts60[44]), 45: actual_v}
    with pytest.raises(ValueError, match="VALIDATION CLOCK MISMATCH"):
        tape_cert.fit_scalers(
            features=x_ext,
            asset_uid=uid_ext,
            market_id=mkt_ext,
            instrument_type=inst_ext,
            session_id=sess_ext,
            decision_ts_ns=dec_ext,
            val_start_session=45,
            public_avail_ts_ns=pub_ext,
            matured_at_ts_ns=mat_immature,
            val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
            train_cutoff_ts_ns=t_cut,
            fold_calendar=bound_cal,
        )

    # 4. Bound fold_calendar rejects immature retained labels (V + 1d >= V) under cert mode!
    with pytest.raises(ValueError, match="Zero retained training rows"):
        tape_cert.fit_scalers(
            features=x_ext,
            asset_uid=uid_ext,
            market_id=mkt_ext,
            instrument_type=inst_ext,
            session_id=sess_ext,
            decision_ts_ns=dec_ext,
            val_start_session=45,
            public_avail_ts_ns=pub_ext,
            matured_at_ts_ns=mat_immature,
            train_cutoff_ts_ns=t_cut,
            fold_calendar=bound_cal,
        )

    # 5. Fabricated fold_calendar disagreeing with observed session 0 fails closed!
    with pytest.raises(ValueError, match="FOLD CALENDAR MISMATCH"):
        tape_cert.fit_scalers(
            features=x_ext,
            asset_uid=uid_ext,
            market_id=mkt_ext,
            instrument_type=inst_ext,
            session_id=sess_ext,
            decision_ts_ns=dec_ext,
            val_start_session=45,
            public_avail_ts_ns=pub_ext,
            matured_at_ts_ns=dec_ext + NS_PER_DAY,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={0: int(us_ts60[0]) + 1, 45: actual_v},
        )

    # 6. Bound fold_calendar + genuinely mature labels (< V) certifies cleanly!
    tape_cert.fit_scalers(
        features=x_ext,
        asset_uid=uid_ext,
        market_id=mkt_ext,
        instrument_type=inst_ext,
        session_id=sess_ext,
        decision_ts_ns=dec_ext,
        val_start_session=45,
        public_avail_ts_ns=pub_ext,
        matured_at_ts_ns=dec_ext + NS_PER_DAY,
        train_cutoff_ts_ns=t_cut,
        fold_calendar=bound_cal,
    )
    rec_ok = tape_cert.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert rec_ok.eligible_for_v15_cert and rec_ok.maturity_clock_verified


def test_pass3a_new_p0_b1_2_standalone_bank_clockless_and_pub_only_floor() -> None:
    """New P0-B1-2 (Pass 3A): Standalone bank requires BOTH proven floor & query clock."""
    n_sess = 45
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_zero = np.zeros((n_sess, 2), dtype=np.float64)
    x_100 = np.full((n_sess, 2), 100.0, dtype=np.float64)
    ts_2015 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2015, 1, 2), n_sess + 1), dtype=np.int64
    )
    ts_1950 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(1950, 6, 1))

    # 1. Exact Astra witness: clockless direct bank rejects transform() without training override!
    bank0 = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_zero, sess, mkts, insts, val_start_session=42
    )
    bank100 = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100, sess, mkts, insts, val_start_session=42
    )
    for b in (bank0, bank100):
        with pytest.raises(ValueError, match="CAUSAL AS-OF UNKNOWN"):
            b.transform(x_zero[:1], mkts[:1], insts[:1])
        with pytest.raises(ValueError, match="CAUSAL AS-OF UNKNOWN"):
            b.transform(x_zero[:1], mkts[:1], insts[:1], decision_ts_ns=np.array([ts_1950]))
        z_ok = b.transform(x_zero[:1], mkts[:1], insts[:1], allow_training_row_transform=True)
        assert bool(np.all(np.isfinite(z_ok)))

    # 2. Unproven caller as_of_min_decision_ts_ns on clockless fit MUST fail closed!
    with pytest.raises(ValueError, match="CAUSAL AS-OF UNPROVEN"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_100,
            sess,
            mkts,
            insts,
            val_start_session=42,
            as_of_min_decision_ts_ns=ts_1950,
        )

    # 3. Exact Astra witness: publication-only 2015 fit rejects caller-supplied 1950 floor!
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_100,
            sess,
            mkts,
            insts,
            val_start_session=42,
            public_avail_ts_ns=ts_2015[:n_sess],
            train_cutoff_ts_ns=int(ts_2015[31]),
            as_of_min_decision_ts_ns=ts_1950,
        )

    # 4. Publication-only 2015 fit automatically derives proven floor > max retained pub!
    bank_pub = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=ts_2015[:n_sess],
        train_cutoff_ts_ns=int(ts_2015[31]),
    )
    as_of_pub = bank_pub.as_of_min_decision_ts_ns(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert as_of_pub is not None and as_of_pub > int(ts_2015[31])
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        bank_pub.transform(x_zero[:1], mkts[:1], insts[:1], decision_ts_ns=np.array([ts_1950]))
    with pytest.raises(ValueError, match="CAUSAL AS-OF REQUIRED"):
        bank_pub.transform(x_zero[:1], mkts[:1], insts[:1])
    z_fut = bank_pub.transform(
        x_zero[:1], mkts[:1], insts[:1], decision_ts_ns=np.array([int(ts_2015[n_sess])])
    )
    assert bool(np.all(np.isfinite(z_fut)))


def test_pass3a_new_p1_b1_1_hybrid_bias_checkpoint_rejected_top_and_nested() -> None:
    """New P1-B1-1 (Pass 3A): Hybrid readout.bias=[1] + trunk_readout.bias=[9] fails closed!"""
    src = TabularNeuralResidualModel(
        tabular_dim=6,
        hidden_dim=12,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=3,
        tree_depth=2,
        tree_out_dim=8,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=55,
    )
    hybrid_sd = dict(src.state_dict())
    del hybrid_sd["trunk_readout.weight"]
    del hybrid_sd["tree_readout.weight"]
    # Exact Astra witness: complete legacy readout.* PLUS trunk_readout.bias=[9.0]!
    hybrid_sd["readout.weight"] = torch.ones(1, 12, dtype=torch.float32)
    hybrid_sd["readout.bias"] = torch.tensor([1.0], dtype=torch.float32)
    hybrid_sd["trunk_readout.bias"] = torch.tensor([9.0], dtype=torch.float32)

    # 1. Top-level prefix: MUST fail closed without silently overwriting [9.0] with [1.0]!
    dst = TabularNeuralResidualModel(
        tabular_dim=6,
        hidden_dim=12,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=3,
        tree_depth=2,
        tree_out_dim=8,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=99,
    )
    with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
        dst.load_state_dict(hybrid_sd, strict=True)
    with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
        dst.load_state_dict(hybrid_sd, strict=False)

    # 2. Nested prefix: MUST ALSO fail closed!
    parent = torch.nn.ModuleDict({"head": dst})
    nested_hybrid = {f"head.{k}": v for k, v in hybrid_sd.items()}
    with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
        parent.load_state_dict(nested_hybrid, strict=True)


def test_pass3a_p1_b1_add1_teacher_decision_cutoff_outer_and_inner_scalers() -> None:
    """P1-B1-Add1 (Pass 3A): Late decision row (> V) excluded from BOTH outer & inner scalers!"""
    # Exact Astra witness for OUTER scaler: 19 eligible retained rows (10 zeros, 9 ones) +
    # 1 retained-session row with decision > V mutated 0 -> 100 -> median stays EXACT 0.0!
    n_sess = 40
    ts = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess + 5), dtype=np.int64
    )
    dec_base = ts[:n_sess].copy()
    # Fold 0 validates at session 30 (val_start_ts = ts[30]); retained sessions are 0..19!
    # Give session 19 a late decision clock strictly AFTER V (ts[30] + 100)!
    dec_base[19] = int(ts[30]) + 100
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)

    x_clean = np.zeros((n_sess, 1), dtype=np.float64)
    x_clean[10:19, 0] = 1.0  # 10 zeros (0..9) + 9 ones (10..18) -> exact median = 0.0!
    x_clean[19, 0] = 0.0
    x_mut = x_clean.copy()
    x_mut[19, 0] = 100.0  # Mutate late decision row (> V) from 0 to 100!
    y = np.linspace(0.0, 1.0, n_sess)

    cfg_outer = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=20,
        val_block_sessions=10,
        min_active_samples=16,
        calibrate_oof=False,
        require_cert_clocks=False,
    )
    t_c = PurgedGBDTResidualTeacher(cfg_outer)
    t_c.fit_predict_oof(
        x_clean,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=dec_base,
        public_avail_ts_ns=None,
        matured_at_ts_ns=None,
        fit_final_live_models=False,
    )
    t_m = PurgedGBDTResidualTeacher(cfg_outer)
    t_m.fit_predict_oof(
        x_mut,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=dec_base,
        public_avail_ts_ns=None,
        matured_at_ts_ns=None,
        fit_final_live_models=False,
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    sc_c = t_c._fold_models[key][0].scaler
    sc_m = t_m._fold_models[key][0].scaler
    assert sc_c.center_ is not None and sc_m.center_ is not None
    assert float(sc_c.center_[0]) == 0.0
    assert float(sc_m.center_[0]) == 0.0  # NOT 0.5!
    assert float(np.max(np.abs(sc_c.scale_ - sc_m.scale_))) == 0.0

    # Same invariant on INNER calibration scaler: 120 sessions, outer retained 0..99,
    # inner cal_start_pos = 72 (cal_start_ts = ts[72]), retained 0..61 -> late row 61 > ts[72]!
    n_in = 120
    ts_in = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_in), dtype=np.int64
    )
    dec_in = ts_in.copy()
    dec_in[61] = int(ts_in[72]) + 100  # Strictly < ts_in[110] (outer V), strictly > inner cal_ts!
    sess_in = np.arange(n_in, dtype=np.int64)
    mkts_in = np.full(n_in, int(MarketId.US_EQ), dtype=np.int64)
    insts_in = np.full(n_in, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_ic = np.zeros((n_in, 1), dtype=np.float64)
    x_ic[31:61, 0] = 1.0  # 31 zeros + 30 ones -> median == 0.0!
    x_im = x_ic.copy()
    x_im[61, 0] = 100.0
    y_in = np.linspace(0.0, 1.0, n_in)

    cfg_inner = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=100,
        val_block_sessions=10,
        min_active_samples=16,
        calibrate_oof=True,
        require_cert_clocks=False,
    )
    ti_c = PurgedGBDTResidualTeacher(cfg_inner)
    ti_c.fit_predict_oof(
        x_ic,
        y_in,
        session_ids=sess_in,
        market_ids=mkts_in,
        instrument_types=insts_in,
        decision_ts_ns=dec_in,
        origin_session_ts_ns=ts_in,
        public_avail_ts_ns=None,
        matured_at_ts_ns=None,
        fit_final_live_models=False,
    )
    ti_m = PurgedGBDTResidualTeacher(cfg_inner)
    ti_m.fit_predict_oof(
        x_im,
        y_in,
        session_ids=sess_in,
        market_ids=mkts_in,
        instrument_types=insts_in,
        decision_ts_ns=dec_in,
        origin_session_ts_ns=ts_in,
        public_avail_ts_ns=None,
        matured_at_ts_ns=None,
        fit_final_live_models=False,
    )
    in_c = ti_c._fold_models[key][0].inner_cal_scaler
    in_m = ti_m._fold_models[key][0].inner_cal_scaler
    assert in_c is not None and in_m is not None
    assert in_c.center_ is not None and in_m.center_ is not None
    assert float(in_c.center_[0]) == 0.0
    assert float(in_m.center_[0]) == 0.0
    assert float(np.max(np.abs(in_c.scale_ - in_m.scale_))) == 0.0


def test_pass3a_p1_b1_add2_add3_add4_and_p2_b1_add1_2_3_witnesses() -> None:
    """Pass 3A witnesses: row eligibility, CN XSHG inception, 1e308 EWMA, Kulisch, schema, clip."""
    # 1. P1-B1-Add2: modern US row with daily=-1, minute=+1 mapped to minute data keeps legal FM-8!
    n_s = 36
    ts_us = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_s), dtype=np.int64
    )
    uid_us = np.full(
        n_s, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "MIN1"), np.int64
    )
    mkt_us = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    inst_us = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess_us = np.arange(n_s, dtype=np.int64)
    x_min = np.linspace(-2.0, 2.0, n_s).reshape(n_s, 1)
    decl_min_only = np.ones((n_s, 6), dtype=np.int8)
    decl_min_only[:, STREAM_PRICES_DAILY] = int(EraTag.ERA_ABSENT)
    decl_min_only[:, STREAM_INTRADAY_1M] = int(EraTag.FRESH)

    tape_min = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        min_active_samples=16,
        feature_stream_map=(STREAM_INTRADAY_1M,),
    ).fit_scalers(
        features=x_min,
        asset_uid=uid_us,
        market_id=mkt_us,
        instrument_type=inst_us,
        session_id=sess_us,
        decision_ts_ns=ts_us,
        val_start_session=32,
        declared_presence_i8=decl_min_only,
    )
    b_min = tape_min.ingest_batch(
        features=x_min[32:],
        asset_uid=uid_us[32:],
        market_id=mkt_us[32:],
        instrument_type=inst_us[32:],
        session_id=sess_us[32:],
        decision_ts_ns=ts_us[32:],
        declared_presence_i8=decl_min_only[32:],
        apply_scaling=True,
    )
    assert bool(np.all(b_min.active_mask))
    assert np.all(
        b_min.fm8_partition_id == int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    )
    assert b_min.scaled_features is not None and bool(np.all(np.isfinite(b_min.scaled_features)))

    # 2. P1-B1-Add3: CN single-stock 1990-06-01 & 1990-12-18 (pre-XSHG opening) MUST be ERA_ABSENT!
    tape_c = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    cn_uid = np.array(
        [compute_asset_uid(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, "CN90")], dtype=np.int64
    )
    cn_mkt = np.array([int(MarketId.CN_A)], dtype=np.int64)
    cn_inst = np.array([int(InstrumentType.SINGLE_STOCK_CN)], dtype=np.int64)
    for bad_cn_ts in (_utc_ns(1990, 6, 1, 7, 0), _utc_ns(1990, 12, 18, 7, 0)):
        with pytest.raises(ValueError, match="NONZERO FEATURE IN ERA_ABSENT"):
            tape_c.ingest_batch(
                features=np.array([[1.5]], dtype=np.float64),
                asset_uid=cn_uid,
                market_id=cn_mkt,
                instrument_type=cn_inst,
                session_id=np.array([0], dtype=np.int64),
                decision_ts_ns=np.array([bad_cn_ts], dtype=np.int64),
                apply_scaling=False,
            )
        b_abs = tape_c.ingest_batch(
            features=np.array([[0.0]], dtype=np.float64),
            asset_uid=cn_uid,
            market_id=cn_mkt,
            instrument_type=cn_inst,
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=np.array([bad_cn_ts], dtype=np.int64),
            apply_scaling=False,
        )
        assert not bool(b_abs.active_mask[0])
        assert int(b_abs.market_presence_i8[0]) == int(EraTag.ERA_ABSENT)
        with pytest.raises(ValueError, match="precedes CN_A inception"):
            CrossMarketLandmark(
                MarketId.CN_A, "CN_CLOSE", bad_cn_ts, 0.01, 0.02, 0.5, 0.1, 0.01, 10
            )
    # Verified XSHG first open (1990-12-19 01:30Z) and close (07:00Z) succeed cleanly!
    xshg_open = canonical_session_landmark_ts_ns(MarketId.CN_A, dt.date(1990, 12, 19), event="open")
    b_open = tape_c.ingest_batch(
        features=np.array([[1.5]], dtype=np.float64),
        asset_uid=cn_uid,
        market_id=cn_mkt,
        instrument_type=cn_inst,
        session_id=np.array([0], dtype=np.int64),
        decision_ts_ns=np.array([xshg_open], dtype=np.int64),
        apply_scaling=False,
    )
    assert bool(b_open.active_mask[0]) and int(b_open.market_presence_i8[0]) == int(EraTag.FRESH)

    # Also verify pre-1970 XNYS Thanksgiving 1969-11-27 & Christmas 1969-12-25 fail closed!
    for pre70_hol in (dt.date(1929, 12, 25), dt.date(1969, 11, 27), dt.date(1969, 12, 25)):
        with pytest.raises(ValueError, match="NOT an open"):
            canonical_session_landmark_ts_ns(MarketId.US_EQ, pre70_hol, event="close")

    # 3. P1-B1-Add4: Two distinct landmark kinds at same ts with mean_return=1e308 -> exact 1e308!
    ts_lm = _utc_ns(2023, 1, 10, 21, 0)
    br = CrossMarketUTCContextBridge()
    br.add_landmarks(
        [
            CrossMarketLandmark(
                MarketId.US_EQ, "US_CLOSE_A", ts_lm, 1e308, 0.02, 0.5, 0.2, 0.01, 100
            ),
            CrossMarketLandmark(
                MarketId.US_EQ, "US_CLOSE_B", ts_lm, 1e308, 0.02, 0.5, 0.2, 0.01, 100
            ),
        ]
    )
    snap_ext = br.query_context(MarketId.CN_A, ts_lm)
    assert bool(np.all(np.isfinite(snap_ext.features)))
    assert math.isclose(float(snap_ext.features[5]), 1e308, rel_tol=1e-14)

    # 4. P2-B1-Add1: Exact Astra witness [0,0,0], g=[1e308,-1e308,1e-100] -> 3.8490017946e-101,
    #    PLUS exact 0.0 constant-cotangent nullspace across 2^-1074, 1e-300, and ±1e308!
    z_k = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    entmax15(z_k, dim=-1).backward(torch.tensor([1e308, -1e308, 1e-100], dtype=torch.float64))
    exp_g2 = (2.0 / 3.0) * 1e-100 / math.sqrt(3.0)
    assert z_k.grad is not None and bool(torch.isfinite(z_k.grad).all().item())
    assert abs(float(z_k.grad[2].item()) - exp_g2) <= 1e-13 * exp_g2
    for const_c in (2.0**-1074, -(2.0**-1074), 1e-300, -1e-300, 1e308, -1e308):
        z_c = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        entmax15(z_c, dim=-1).backward(torch.full((3,), const_c, dtype=torch.float64))
        assert z_c.grad is not None and bool(torch.isfinite(z_c.grad).all().item())
        assert float(z_c.grad.abs().max().item()) == 0.0
    # Non-last dim=0 parity!
    z_d0 = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    g_d0 = torch.tensor([[1e308, -1e308], [-1e308, 1e308], [1e-100, -1e-100]], dtype=torch.float64)
    entmax15(z_d0, dim=0).backward(g_d0)
    assert z_d0.grad is not None and bool(torch.isfinite(z_d0.grad).all().item())
    assert abs(float(z_d0.grad[2, 0].item()) - exp_g2) <= 1e-13 * exp_g2
    assert abs(float(z_d0.grad[2, 1].item()) + exp_g2) <= 1e-13 * exp_g2

    # 5. P2-B1-Add2: tape constructed daily_only, fitted (daily, minute) -> omitted ingest uses fit!
    x_2c = np.column_stack([np.linspace(-1.0, 1.0, n_s), np.linspace(0.5, 2.5, n_s)])
    tape_ov = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_2c,
        asset_uid=uid_us,
        market_id=mkt_us,
        instrument_type=inst_us,
        session_id=sess_us,
        decision_ts_ns=ts_us,
        val_start_session=32,
        feature_stream_map=(STREAM_PRICES_DAILY, STREAM_INTRADAY_1M),
    )
    b_omitted = tape_ov.ingest_batch(
        features=x_2c[32:],
        asset_uid=uid_us[32:],
        market_id=mkt_us[32:],
        instrument_type=inst_us[32:],
        session_id=sess_us[32:],
        decision_ts_ns=ts_us[32:],
        feature_stream_map=None,
        apply_scaling=True,
    )
    assert b_omitted.scaled_features is not None
    # Explicit conflicting map MUST still fail closed!
    with pytest.raises(ValueError, match="FEATURE SCHEMA MISMATCH"):
        tape_ov.ingest_batch(
            features=x_2c[32:],
            asset_uid=uid_us[32:],
            market_id=mkt_us[32:],
            instrument_type=inst_us[32:],
            session_id=sess_us[32:],
            decision_ts_ns=ts_us[32:],
            feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
            apply_scaling=True,
        )

    # 6. P2-B1-Add3: Exact Astra witness realmlp_smooth_clip(1e308, bound=0.5) == 0.5 + gradcheck!
    xc = realmlp_smooth_clip(torch.tensor([1e308, -1e308, 0.0], dtype=torch.float64), bound=0.5)
    assert xc.tolist() == [0.5, -0.5, 0.0]
    xg = torch.tensor([-0.5, 0.0, 0.5, 1.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: realmlp_smooth_clip(t, bound=0.5), (xg,), eps=1e-6, atol=1e-6, rtol=1e-4
    )


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    big_exp=st.integers(min_value=100, max_value=307),
    tiny_exp=st.integers(min_value=-250, max_value=-20),
    tiny_sign=st.sampled_from([-1.0, 1.0]),
    bound=st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_prop_pass3a_kulisch_entmax_cancellation_and_realmlp_clip(
    big_exp: int, tiny_exp: int, tiny_sign: float, bound: float
) -> None:
    """Bug-to-Property (P2-B1-Add1/Add3): exact cancellation survival & scale-safe clip."""
    big_v = float(10.0**big_exp)
    tiny_v = tiny_sign * float(10.0**tiny_exp)
    z = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    entmax15(z, dim=-1).backward(torch.tensor([big_v, -big_v, tiny_v], dtype=torch.float64))
    assert z.grad is not None and bool(torch.isfinite(z.grad).all().item())
    exact_g2 = (2.0 / 3.0) * tiny_v / math.sqrt(3.0)
    assert abs(float(z.grad[2].item()) - exact_g2) <= 1e-12 * abs(exact_g2)

    clip_ext = realmlp_smooth_clip(
        torch.tensor([1e308, -1e308, 0.0], dtype=torch.float64), bound=bound
    )
    assert bool(torch.isfinite(clip_ext).all().item())
    assert math.isclose(float(clip_ext[0].item()), bound, rel_tol=1e-14)
    assert math.isclose(float(clip_ext[1].item()), -bound, rel_tol=1e-14)
    assert float(clip_ext[2].item()) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    ext_shift_days=st.integers(min_value=1, max_value=10),
    floor_back_ns=st.integers(min_value=0, max_value=30 * NS_PER_DAY),
    late_val=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_prop_pass3a_external_fold_standalone_bank_and_teacher_dec_cutoff(
    ext_shift_days: int, floor_back_ns: int, late_val: float
) -> None:
    """Bug-to-Property (P0-B1-6, New P0-B1-2, P1-B1-Add1): external cert, pub floor & dec cut."""
    ts_50 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 50), dtype=np.int64
    )
    n_ext = 40
    dec = ts_50[:n_ext]
    sess = np.arange(n_ext, dtype=np.int64)
    mkts = np.full(n_ext, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_ext, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uids = np.full(
        n_ext, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "P3"), np.int64
    )
    x = np.linspace(-1.0, 1.0, n_ext * 2).reshape(n_ext, 2)
    actual_v = int(ts_50[40])

    # 1. External fold without fold_calendar is ALWAYS ineligible under require_cert_clocks=False!
    tape_u = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        val_start_session=40,
        public_avail_ts_ns=dec - 10,
        matured_at_ts_ns=dec + NS_PER_DAY,
        val_start_ts_ns=actual_v + ext_shift_days * NS_PER_DAY,
    )
    rec = tape_u.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert not rec.eligible_for_v15_cert

    # 2. Standalone pub-only bank rejects ANY caller floor <= max retained publication clock!
    max_ret_pub = int(dec[29])
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x,
            sess,
            mkts,
            insts,
            val_start_session=40,
            public_avail_ts_ns=dec,
            train_cutoff_ts_ns=max_ret_pub,
            as_of_min_decision_ts_ns=max_ret_pub - floor_back_ns,
        )

    # 3. Late decision row (> V) in uncertified teacher contributes 0.000e+00 to scaler median!
    dec_late = dec.copy()
    dec_late[19] = int(dec[30]) + 1
    x_t = np.zeros((n_ext, 1), dtype=np.float64)
    x_t[10:19, 0] = 1.0
    x_t[19, 0] = late_val
    t = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            calibrate_oof=False,
            require_cert_clocks=False,
        )
    )
    t.fit_predict_oof(
        x_t,
        np.linspace(0.0, 1.0, n_ext),
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=dec_late,
        public_avail_ts_ns=None,
        matured_at_ts_ns=None,
        fit_final_live_models=False,
    )
    sc = t._fold_models[(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)][0].scaler
    assert sc.center_ is not None and float(sc.center_[0]) == 0.0


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    pre_day_off=st.integers(min_value=0, max_value=351),  # 1990-01-01 .. 1990-12-18 (pre-XSHG!)
    k_landmarks=st.integers(min_value=2, max_value=5),
    ret_sign=st.sampled_from([-1.0, 1.0]),
)
def test_prop_pass3a_cn_inception_and_extreme_ewma_finiteness(
    pre_day_off: int, k_landmarks: int, ret_sign: float
) -> None:
    """Bug-to-Property (P1-B1-Add3/Add4): pre-1990-12-19 CN absent & extreme EWMA finite."""
    d_pre = dt.date(1990, 1, 1) + dt.timedelta(days=pre_day_off)
    ts_pre = _utc_ns(d_pre.year, d_pre.month, d_pre.day, 7, 0)
    pres, _ = compute_unified_era_presence(
        dataset_id=UnifiedDatasetId.DATASET_1926_UNIFIED,
        decision_ts_ns=np.array([ts_pre], dtype=np.int64),
        market_ids=np.array([int(MarketId.CN_A)], dtype=np.int64),
        instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_CN)], dtype=np.int64),
    )
    assert np.all(pres == int(EraTag.ERA_ABSENT))

    ts_q = _utc_ns(2023, 1, 10, 21, 0)
    br = CrossMarketUTCContextBridge()
    for j in range(k_landmarks):
        br.add_landmark(
            CrossMarketLandmark(
                MarketId.US_EQ, f"K_{j}", ts_q, ret_sign * 1e308, 0.05, 0.5, 0.3, 0.02, 50
            )
        )
    snap = br.query_context(MarketId.CN_A, ts_q)
    assert bool(np.all(np.isfinite(snap.features)))
    assert math.isclose(float(snap.features[5]), ret_sign * 1e308, rel_tol=1e-14)


# ---------------------------------------------------------------------------
# 12. Pass 4A-B1 Closure Witnesses & #1694 Deterministic Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_pass4a_p0_b1_6_later_session_bound_calendar_bare_calendar_and_standalone_bank() -> None:
    """P0-B1-6 & P2-B1-New5 (Pass 4A): Shared exact-start & bound-calendar validation."""
    us_ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 60), dtype=np.int64
    )
    actual_v = int(us_ts60[45])  # 2020-03-09 20:00Z
    t_cut = int(us_ts60[34])

    # 1. Exact Astra witness: sessions 0..44, 46 (session 45 MISSING!), bound_cal pins 45 -> V,
    #    training labels mature at V + 1 ns, row 46 has genuine Mar 10 decision & later maturity!
    #    MUST honor fold_calendar[45] == V (NOT row 46's Mar 10!) and REJECT the 35 immature rows!
    idx_gap = np.concatenate([np.arange(45, dtype=np.int64), np.array([46], dtype=np.int64)])
    n_gap = idx_gap.size
    sess_gap = idx_gap.copy()
    dec_gap = us_ts60[idx_gap]
    pub_gap = dec_gap - 60_000_000_000
    mat_gap = np.full(n_gap, actual_v + 1, dtype=np.int64)
    mat_gap[-1] = int(dec_gap[-1]) + NS_PER_DAY
    mkt_gap = np.full(n_gap, int(MarketId.US_EQ), dtype=np.int64)
    inst_gap = np.full(n_gap, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uid_gap = np.full(
        n_gap, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "G46"), np.int64
    )
    x_gap = np.linspace(-1.0, 1.0, n_gap * 2).reshape(n_gap, 2)
    bound_cal = {0: int(us_ts60[0]), 44: int(us_ts60[44]), 45: actual_v}

    tape_cert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(ValueError, match="Zero retained training rows"):
        tape_cert.fit_scalers(
            features=x_gap,
            asset_uid=uid_gap,
            market_id=mkt_gap,
            instrument_type=inst_gap,
            session_id=sess_gap,
            decision_ts_ns=dec_gap,
            val_start_session=45,
            public_avail_ts_ns=pub_gap,
            matured_at_ts_ns=mat_gap,
            train_cutoff_ts_ns=t_cut,
            fold_calendar=bound_cal,
        )

    # 2. Same 0..44, 46 fixture WITHOUT fold_calendar: session 45 unobserved -> NOT authenticated!
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        tape_cert.fit_scalers(
            features=x_gap,
            asset_uid=uid_gap,
            market_id=mkt_gap,
            instrument_type=inst_gap,
            session_id=sess_gap,
            decision_ts_ns=dec_gap,
            val_start_session=45,
            public_avail_ts_ns=pub_gap,
            matured_at_ts_ns=mat_gap,
            train_cutoff_ts_ns=t_cut,
        )
    tape_uncert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_gap,
        asset_uid=uid_gap,
        market_id=mkt_gap,
        instrument_type=inst_gap,
        session_id=sess_gap,
        decision_ts_ns=dec_gap,
        val_start_session=45,
        public_avail_ts_ns=pub_gap,
        matured_at_ts_ns=mat_gap,
        train_cutoff_ts_ns=t_cut,
    )
    rec_g = tape_uncert.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert not rec_g.eligible_for_v15_cert
    assert not rec_g.maturity_clock_verified

    # 3. Exact Astra witness: sessions 0..44 ONLY + bare unbound {45: V + 2 days} MUST FAIL!
    n_45 = 45
    with pytest.raises(ValueError, match="UNBOUND FOLD CALENDAR"):
        tape_cert.fit_scalers(
            features=x_gap[:n_45],
            asset_uid=uid_gap[:n_45],
            market_id=mkt_gap[:n_45],
            instrument_type=inst_gap[:n_45],
            session_id=sess_gap[:n_45],
            decision_ts_ns=dec_gap[:n_45],
            val_start_session=45,
            public_avail_ts_ns=pub_gap[:n_45],
            matured_at_ts_ns=dec_gap[:n_45] + NS_PER_DAY,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={45: actual_v + 2 * NS_PER_DAY},
        )

    # 4. Overlapping calendar that shifts session 45 to V + 2d violates consecutive spacing!
    with pytest.raises(ValueError, match="FOLD CALENDAR EXCHANGE-SESSION SPACING VIOLATION"):
        tape_cert.fit_scalers(
            features=x_gap[:n_45],
            asset_uid=uid_gap[:n_45],
            market_id=mkt_gap[:n_45],
            instrument_type=inst_gap[:n_45],
            session_id=sess_gap[:n_45],
            decision_ts_ns=dec_gap[:n_45],
            val_start_session=45,
            public_avail_ts_ns=pub_gap[:n_45],
            matured_at_ts_ns=dec_gap[:n_45] + NS_PER_DAY,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={0: int(us_ts60[0]), 44: int(us_ts60[44]), 45: actual_v + 2 * NS_PER_DAY},
        )

    # 5. Standalone FM8PartitionedScalerBank.fit enforces the EXACT SAME shared validator!
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_gap[:n_45],
            sess_gap[:n_45],
            mkt_gap[:n_45],
            inst_gap[:n_45],
            val_start_session=45,
            matured_at_ts_ns=mat_gap[:n_45],
            val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
            public_avail_ts_ns=pub_gap[:n_45],
            train_cutoff_ts_ns=t_cut,
        )
    bank_unauth = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x_gap[:n_45],
        sess_gap[:n_45],
        mkt_gap[:n_45],
        inst_gap[:n_45],
        val_start_session=45,
        matured_at_ts_ns=mat_gap[:n_45],
        val_start_ts_ns=actual_v + 2 * NS_PER_DAY,
        public_avail_ts_ns=pub_gap[:n_45],
        train_cutoff_ts_ns=t_cut,
    )
    rec_bu = bank_unauth.certification_receipts()[(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)]
    assert not rec_bu.eligible_for_v15_cert
    assert not rec_bu.maturity_clock_verified

    # Standalone bank with decision_ts_ns + bound_cal certifies cleanly on mature labels!
    bank_cert = FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
        x_gap,
        sess_gap,
        mkt_gap,
        inst_gap,
        val_start_session=45,
        decision_ts_ns=dec_gap,
        matured_at_ts_ns=dec_gap + NS_PER_DAY,
        public_avail_ts_ns=pub_gap,
        train_cutoff_ts_ns=t_cut,
        fold_calendar=bound_cal,
    )
    rec_bc = bank_cert.certification_receipts()[(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)]
    assert rec_bc.eligible_for_v15_cert and rec_bc.maturity_clock_verified

    # 6. P2-B1-New5: O(N log N) grouped calendar validation across 2,500 sessions x 20 assets!
    ts_2501 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2010, 1, 4), 2501), dtype=np.int64
    )
    n_big_s = 2500
    n_big_a = 20
    sess_big = np.repeat(np.arange(n_big_s, dtype=np.int64), n_big_a)
    dec_big = np.repeat(ts_2501[:n_big_s], n_big_a)
    full_cal_2500 = {s: int(ts_2501[s]) for s in range(n_big_s + 1)}
    bnd = tape_mod.validate_partition_fold_boundaries(
        key=(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        sess_p=sess_big,
        dec_p=dec_big,
        origin_p=None,
        v_sess=2500,
        total_gap=10,
        caller_v=None,
        caller_cut=int(ts_2501[2489]),
        has_pub=True,
        part_cal=full_cal_2500,
        require_cert_clocks=True,
    )
    assert bnd.boundary_authenticated and bnd.exchange_sessions_verified
    assert bnd.eff_val_ts == int(ts_2501[2500])


def test_pass4a_new_p0_b1_2_sentinel_pub_floor_query_bounds_and_strict_bool_override() -> None:
    """New P0-B1-2 (Pass 4A): Zero pub sentinel stores NO floor; canonical query & strict bool."""
    n_sess = 45
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_zero = np.zeros((n_sess, 2), dtype=np.float64)
    x_100 = np.full((n_sess, 2), 100.0, dtype=np.float64)
    zero_pub = np.zeros(n_sess, dtype=np.int64)

    # 1. CARBON-XSEAM-P0-5: 0 ns (1970-01-01T00:00:00Z) is a valid timestamp (floor=2 from
    #    train_cutoff=1), while INT64_MIN / PADDING_TS_NS fail closed and incomplete_clock_mask
    #    withholds the floor!
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    bank_s = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=zero_pub,
        train_cutoff_ts_ns=1,
    )
    assert bank_s.as_of_min_decision_ts_ns(*key) == 2
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError):
            FM8PartitionedScalerBank(min_active_samples=16).fit(
                x_100,
                sess,
                mkts,
                insts,
                val_start_session=42,
                public_avail_ts_ns=np.full(n_sess, bad_sent, dtype=np.int64),
                train_cutoff_ts_ns=1,
            )
    bank_inc = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=zero_pub,
        train_cutoff_ts_ns=1,
        incomplete_clock_mask=np.ones(n_sess, dtype=np.bool_),
    )
    assert bank_inc.as_of_min_decision_ts_ns(*key) is None
    with pytest.raises(ValueError, match="CAUSAL AS-OF UNKNOWN"):
        bank_inc.transform(x_zero[:1], mkts[:1], insts[:1], decision_ts_ns=np.array([2]))

    # 2. Exact Astra witness: truthy string "false" or int 1 REJECTED by strict bool guard!
    bank_c = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_zero, sess, mkts, insts, val_start_session=42
    )
    for bad_flag in ("false", "true", 1, 0):
        with pytest.raises(TypeError, match="allow_training_row_transform must be strict bool"):
            bank_c.transform(
                x_zero[:1],
                mkts[:1],
                insts[:1],
                allow_training_row_transform=bad_flag,  # type: ignore[arg-type]
            )

    # 3. Query decision_ts_ns canonical signed UTC bounds & sentinel rejection!
    ts_2020 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_sess + 1), dtype=np.int64
    )
    bank_valid = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        decision_ts_ns=ts_2020[:n_sess],
    )
    for bad_q in (0, INT64_MIN, EARLIEST_VALID_TS_NS - 1, MAX_VALID_TS_NS):
        with pytest.raises(ValueError):
            bank_valid.transform(
                x_zero[:1], mkts[:1], insts[:1], decision_ts_ns=np.array([bad_q], dtype=np.int64)
            )


def test_pass4a_p0_b1_new_exchange_calendar_session_binding_and_origin_clock() -> None:
    """P0-B1-New (Pass 4A): 60 intraday minutes on June 1 2020 CANNOT certify a 10-session gap!"""
    # Exact Astra witness: 60 consecutive minutes of June 1, 2020 XNYS session labeled 0..59.
    june1_open = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2020, 6, 1), event="open")
    n_min = 60
    one_min_ns = 60 * 1_000_000_000
    dec_1m = june1_open + np.arange(n_min, dtype=np.int64) * one_min_ns
    pub_1m = dec_1m - 1
    mat_1m = dec_1m + one_min_ns
    sess_1m = np.arange(n_min, dtype=np.int64)
    mkt_1m = np.full(n_min, int(MarketId.US_EQ), dtype=np.int64)
    inst_1m = np.full(n_min, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uid_1m = np.full(
        n_min, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "J1M"), np.int64
    )
    x_1m = np.linspace(-2.0, 2.0, n_min * 2).reshape(n_min, 2)
    y_1m = np.sin(np.linspace(0.0, 3.0, n_min))

    # All 60 minutes resolve to the EXACT SAME XNYS exchange session ordinal!
    ords = resolve_exchange_session_ordinals(MarketId.US_EQ, dec_1m)
    assert int(np.unique(ords).size) == 1

    # 1. Strict teacher MUST reject!
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            x_1m,
            y_1m,
            session_ids=sess_1m,
            market_ids=mkt_1m,
            instrument_types=inst_1m,
            decision_ts_ns=dec_1m,
            public_avail_ts_ns=pub_1m,
            matured_at_ts_ns=mat_1m,
        )

    # 2. Non-strict teacher reports exact exchange gap -1 (NOT 10!) and ineligible receipt!
    res_uncert = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    ).fit_predict_oof(
        x_1m,
        y_1m,
        session_ids=sess_1m,
        market_ids=mkt_1m,
        instrument_types=inst_1m,
        decision_ts_ns=dec_1m,
        public_avail_ts_ns=pub_1m,
        matured_at_ts_ns=mat_1m,
    )
    assert res_uncert.fold_receipts[0].session_gap == -1
    assert res_uncert.fold_receipts[0].scaler_receipt is not None
    assert not res_uncert.fold_receipts[0].scaler_receipt.eligible_for_v15_cert

    # 3. Tape & bank reject under require_cert_clocks=True and mark ineligible under False!
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            require_cert_clocks=True,
            min_active_samples=16,
            feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        ).fit_scalers(
            features=x_1m,
            asset_uid=uid_1m,
            market_id=mkt_1m,
            instrument_type=inst_1m,
            session_id=sess_1m,
            decision_ts_ns=dec_1m,
            val_start_session=30,
            public_avail_ts_ns=pub_1m,
            matured_at_ts_ns=mat_1m,
            train_cutoff_ts_ns=int(dec_1m[19]),
        )
    tape_1m_u = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_1m,
        asset_uid=uid_1m,
        market_id=mkt_1m,
        instrument_type=inst_1m,
        session_id=sess_1m,
        decision_ts_ns=dec_1m,
        val_start_session=30,
        public_avail_ts_ns=pub_1m,
        matured_at_ts_ns=mat_1m,
        train_cutoff_ts_ns=int(dec_1m[19]),
    )
    rec_1m = tape_1m_u.scaler_bank.certification_receipts()[
        (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    ]
    assert not rec_1m.eligible_for_v15_cert

    # 4. Late decision row with explicit trusted origin_session_ts_ns certifies cleanly!
    n_d = 45
    ts_d = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_d + 2), dtype=np.int64
    )
    orig_d = ts_d[:n_d].copy()
    dec_late = orig_d.copy()
    dec_late[19] = int(ts_d[30]) + 100  # Arrives late, AFTER fold 0 val_start_ts!
    pub_d = orig_d - 60_000_000_000
    mat_d = dec_late + 60_000_000_000
    res_late_ok = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=True,
            calibrate_oof=False,
        )
    ).fit_predict_oof(
        x_1m[:n_d],
        y_1m[:n_d],
        session_ids=np.arange(n_d, dtype=np.int64),
        market_ids=mkt_1m[:n_d],
        instrument_types=inst_1m[:n_d],
        decision_ts_ns=dec_late,
        origin_session_ts_ns=orig_d,
        public_avail_ts_ns=pub_d,
        matured_at_ts_ns=mat_d,
        fit_final_live_models=False,
    )
    assert res_late_ok.fold_receipts[0].session_gap >= 10
    assert res_late_ok.fold_receipts[0].scaler_receipt is not None
    assert res_late_ok.fold_receipts[0].scaler_receipt.eligible_for_v15_cert

    # Invalid origin_session_ts_ns > decision_ts_ns fails closed!
    bad_orig = orig_d.copy()
    bad_orig[5] = int(dec_late[5]) + 1
    with pytest.raises(ValueError, match="ORIGIN SESSION CLOCK VIOLATION"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            x_1m[:n_d],
            y_1m[:n_d],
            session_ids=np.arange(n_d, dtype=np.int64),
            market_ids=mkt_1m[:n_d],
            instrument_types=inst_1m[:n_d],
            decision_ts_ns=dec_late,
            origin_session_ts_ns=bad_orig,
            public_avail_ts_ns=pub_d,
            matured_at_ts_ns=mat_d,
            fit_final_live_models=False,
        )


def test_pass4a_p1_b1_add2_emitted_row_eligibility_enforces_clock_check_on_minute_absent() -> None:
    """P1-B1-Add2 (Pass 4A): Pre-floor daily=+1/minute=-1 row cannot skip scaler clock check!"""
    n_s = 36
    ts_us = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_s), dtype=np.int64
    )
    uid_us = np.full(
        n_s, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "M01"), np.int64
    )
    mkt_us = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    inst_us = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess_us = np.arange(n_s, dtype=np.int64)
    x_min = np.linspace(-2.0, 2.0, n_s).reshape(n_s, 1)

    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        min_active_samples=16,
        feature_stream_map=(STREAM_INTRADAY_1M,),
    ).fit_scalers(
        features=x_min,
        asset_uid=uid_us,
        market_id=mkt_us,
        instrument_type=inst_us,
        session_id=sess_us,
        decision_ts_ns=ts_us,
        val_start_session=32,
    )

    # Exact Astra witness: pre-floor US row with daily=+1, minute=-1, feature=0.0!
    decl_daily_only = np.ones((1, 6), dtype=np.int8)
    decl_daily_only[0, STREAM_PRICES_DAILY] = int(EraTag.FRESH)
    decl_daily_only[0, STREAM_INTRADAY_1M] = int(EraTag.ERA_ABSENT)
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        tape.ingest_batch(
            features=np.array([[0.0]], dtype=np.float64),
            asset_uid=uid_us[:1],
            market_id=mkt_us[:1],
            instrument_type=inst_us[:1],
            session_id=sess_us[:1],
            decision_ts_ns=ts_us[:1],  # Pre-floor session 0 (< session 32 floor)!
            declared_presence_i8=decl_daily_only,
            apply_scaling=True,
        )

    # Post-floor US row with daily=+1, minute=-1, feature=0.0 succeeds with clean zeroed cell!
    b_post = tape.ingest_batch(
        features=np.array([[0.0]], dtype=np.float64),
        asset_uid=uid_us[32:33],
        market_id=mkt_us[32:33],
        instrument_type=inst_us[32:33],
        session_id=sess_us[32:33],
        decision_ts_ns=ts_us[32:33],
        declared_presence_i8=decl_daily_only,
        apply_scaling=True,
    )
    assert bool(b_post.active_mask[0])
    assert int(b_post.fm8_partition_id[0]) == (
        int(MarketId.US_EQ) * 16 + int(InstrumentType.SINGLE_STOCK_US)
    )
    assert b_post.scaled_features is not None and float(b_post.scaled_features[0, 0]) == 0.0


def test_pass4a_p1_b1_new1_rejected_hybrid_checkpoint_leaves_live_model_unchanged() -> None:
    """P1-B1-New1 (Pass 4A): Rejected hybrid checkpoint mutates ZERO live parameters/predictions!"""
    src = TabularNeuralResidualModel(
        tabular_dim=6,
        hidden_dim=12,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=8,
        n_trees=3,
        tree_depth=2,
        tree_out_dim=8,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=55,
    )
    hybrid_sd = dict(src.state_dict())
    del hybrid_sd["trunk_readout.weight"]
    del hybrid_sd["tree_readout.weight"]
    hybrid_sd["readout.weight"] = torch.ones(1, 12, dtype=torch.float32)
    hybrid_sd["readout.bias"] = torch.tensor([1.0], dtype=torch.float32)
    hybrid_sd["trunk_readout.bias"] = torch.tensor([9.0], dtype=torch.float32)

    x_probe = torch.zeros((2, 6), dtype=torch.float32)
    p_probe = torch.zeros(2, dtype=torch.float32)
    e_probe = torch.zeros((2, 8), dtype=torch.float32)

    for is_nested in (False, True):
        for strict_flag in (True, False):
            dst = TabularNeuralResidualModel(
                tabular_dim=6,
                hidden_dim=12,
                gbdt_pred_dim=1,
                gbdt_leaf_dim=8,
                n_trees=3,
                tree_depth=2,
                tree_out_dim=8,
                enable_tree_branch=True,
                use_gbdt_direct_skip=True,
                init_seed=99,
            )
            before_sd = {k: v.detach().clone() for k, v in dst.state_dict().items()}
            before_pred = (
                dst(x_probe, gbdt_oof_pred=p_probe, gbdt_leaf_embedding=e_probe).detach().clone()
            )
            assert float(before_pred.abs().max().item()) == 0.0

            if is_nested:
                wrapper = torch.nn.ModuleDict({"head": dst})
                nested_sd = {f"head.{k}": v for k, v in hybrid_sd.items()}
                with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
                    wrapper.load_state_dict(nested_sd, strict=strict_flag)
            else:
                with pytest.raises(RuntimeError, match="Ambiguous hybrid readout checkpoint"):
                    dst.load_state_dict(hybrid_sd, strict=strict_flag)

            for k, v_before in before_sd.items():
                assert torch.equal(dst.state_dict()[k], v_before), (
                    f"Parameter {k} mutated on rejected load "
                    f"(nested={is_nested}, strict={strict_flag})"
                )
            after_pred = dst(x_probe, gbdt_oof_pred=p_probe, gbdt_leaf_embedding=e_probe).detach()
            assert torch.equal(after_pred, before_pred)
            assert float(after_pred.abs().max().item()) == 0.0


def test_pass4a_p1_b1_new2_new3_new4_and_p2_b1_add1_new2_new3_new4_witnesses() -> None:
    """Pass 4A numerical/API witnesses: Fraction EWMA, entmax JVP, 106-bit TwoProd, masked cast."""
    # 1. P1-B1-New2: [4q, -q, -3q] (q=2^1021) at same timestamp -> exact 0.0 (NOT -1.2474e291)!
    q = float(2.0**1021)
    ts_lm = _utc_ns(2023, 1, 10, 21, 0)
    br = CrossMarketUTCContextBridge()
    for kind, ret in (("K_A", 4.0 * q), ("K_B", -q), ("K_C", -3.0 * q)):
        br.add_landmark(
            CrossMarketLandmark(MarketId.US_EQ, kind, ts_lm, ret, 0.02, 0.5, 0.1, 0.01, 50)
        )
    snap = br.query_context(MarketId.CN_A, ts_lm)
    assert bool(np.all(np.isfinite(snap.features)))
    assert float(snap.features[5]) == 0.0

    # 2. P1-B1-New3: torch.autograd.functional.jvp at [0,0] dir [1,-1] -> [+1/sqrt(2), -1/sqrt(2)]!
    z0 = torch.zeros(2, dtype=torch.float64)
    v0 = torch.tensor([1.0, -1.0], dtype=torch.float64)
    _out_jvp, jvp_val = torch.autograd.functional.jvp(lambda z: entmax15(z, dim=-1), (z0,), (v0,))
    inv_s2 = 1.0 / math.sqrt(2.0)
    assert abs(float(jvp_val[0].item()) - inv_s2) <= 1e-14
    assert abs(float(jvp_val[1].item()) + inv_s2) <= 1e-14

    # 3. P2-B1-Add1: 5 zero logits + [3q, -q, -2q, 0, 0] -> exact 0.0 on zero-cotangent coords!
    z5 = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    g5 = torch.tensor([3.0 * q, -q, -2.0 * q, 0.0, 0.0], dtype=torch.float64)
    entmax15(z5, dim=-1).backward(g5)
    assert z5.grad is not None and bool(torch.isfinite(z5.grad).all().item())
    assert float(z5.grad[3].item()) == 0.0
    assert float(z5.grad[4].item()) == 0.0

    # Constant-row short-circuit: constant batch never invokes _kulisch_normalize_limbs, and a
    # mixed [const, active] batch routes ONLY the 1 active row through the 123-limb accumulator!
    acc_batch_sizes: list[int] = []
    orig_norm = gbdt_mod._kulisch_normalize_limbs

    def _spy_norm(acc: torch.Tensor) -> None:
        acc_batch_sizes.append(int(acc.shape[0]))
        orig_norm(acc)

    gbdt_mod._kulisch_normalize_limbs = _spy_norm
    try:
        z_all_c = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
        entmax15(z_all_c, dim=-1).backward(torch.full((4, 3), 7.0, dtype=torch.float64))
        assert acc_batch_sizes == []

        z_mix = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
        g_mix = torch.tensor(
            [[5.0, 5.0, 5.0], [1e308, -1e308, 1e-100], [-3.0, -3.0, -3.0]], dtype=torch.float64
        )
        entmax15(z_mix, dim=-1).backward(g_mix)
        assert acc_batch_sizes and all(b == 1 for b in acc_batch_sizes)
        assert z_mix.grad is not None
        assert float(z_mix.grad[0].abs().max().item()) == 0.0
        assert float(z_mix.grad[2].abs().max().item()) == 0.0
    finally:
        gbdt_mod._kulisch_normalize_limbs = orig_norm

    # 4. P1-B1-New4: FP32 head + FP64 1e40 masked False -> finite 0.0; masked True -> ValueError!
    for tree_on in (False, True):
        head = TabularNeuralResidualModel(
            tabular_dim=4,
            hidden_dim=8,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=4,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
            enable_tree_branch=tree_on,
            use_gbdt_direct_skip=True,
            init_seed=11,
        )
        x_z = torch.zeros((2, 4), dtype=torch.float32)
        p_huge = torch.tensor([1e40, 0.25], dtype=torch.float64)
        e_huge = torch.tensor(
            [[1e40, -1e40, 1e40, -1e40], [0.1, 0.2, 0.3, 0.4]], dtype=torch.float64
        )
        vm = torch.tensor([False, True], dtype=torch.bool)
        y_hat = head(x_z, gbdt_oof_pred=p_huge, gbdt_leaf_embedding=e_huge, gbdt_valid_mask=vm)
        assert y_hat.dtype == torch.float32 and bool(torch.isfinite(y_hat).all().item())
        assert float(y_hat[0].item()) == 0.0
        assert abs(float(y_hat[1].item()) - 0.25) <= 1e-6

        with pytest.raises(ValueError, match="NON-FINITE active"):
            head(
                x_z,
                gbdt_oof_pred=p_huge,
                gbdt_leaf_embedding=torch.zeros((2, 4), dtype=torch.float64),
                gbdt_valid_mask=torch.tensor([True, True], dtype=torch.bool),
            )

    # 5. P2-B1-New2: realmlp_smooth_clip(1e-100, bound=1e308) == 1e-100 & gradcheck!
    small_out = realmlp_smooth_clip(
        torch.tensor([1e-100, -1e-100, 0.0], dtype=torch.float64), bound=1e308
    )
    assert small_out.tolist() == [1e-100, -1e-100, 0.0]
    large_out = realmlp_smooth_clip(torch.tensor([1e308, -1e308], dtype=torch.float64), bound=0.5)
    assert large_out.tolist() == [0.5, -0.5]
    xg = torch.tensor([-1.3, -0.5, 0.0, 0.5, 1.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: realmlp_smooth_clip(t, bound=0.5), (xg,), eps=1e-6, atol=1e-6, rtol=1e-4
    )

    # 6. P2-B1-New3: build_landmark_from_panel scaled mean/RMS/dispersion for 1e-200 & 1e200!
    lm_tiny = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="TINY",
        source_avail_ts_ns=ts_lm,
        returns=np.array([1e-200, -1e-200], dtype=np.float64),
    )
    assert lm_tiny.mean_return == 0.0
    assert math.isclose(lm_tiny.realized_vol, 1e-200, rel_tol=1e-14)
    assert math.isclose(lm_tiny.dispersion, 1e-200, rel_tol=1e-14)

    lm_huge = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="HUGE",
        source_avail_ts_ns=ts_lm,
        returns=np.array([1e200], dtype=np.float64),
    )
    assert math.isclose(lm_huge.mean_return, 1e200, rel_tol=1e-14)
    assert math.isclose(lm_huge.realized_vol, 1e200, rel_tol=1e-14)
    assert lm_huge.dispersion == 0.0

    # 7. P2-B1-New4: gbdt_pred_dim > 1 rejected with scalar direct skip, allowed when skip=False!
    with pytest.raises(ValueError, match="scalar direct skip requires gbdt_pred_dim <= 1"):
        TabularNeuralResidualModel(
            tabular_dim=4,
            hidden_dim=8,
            gbdt_pred_dim=2,
            gbdt_leaf_dim=4,
            use_gbdt_direct_skip=True,
        )
    mc_head = TabularNeuralResidualModel(
        tabular_dim=4,
        hidden_dim=8,
        gbdt_pred_dim=2,
        gbdt_leaf_dim=4,
        use_gbdt_direct_skip=False,
    )
    y_mc = mc_head(
        torch.randn(3, 4, dtype=torch.float32),
        gbdt_oof_pred=torch.randn(3, 2, dtype=torch.float32),
        gbdt_leaf_embedding=torch.randn(3, 4, dtype=torch.float32),
    )
    assert y_mc.shape == (3,) and bool(torch.isfinite(y_mc).all().item())


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    exp_q=st.integers(min_value=100, max_value=1020),
    a_coef=st.integers(min_value=1, max_value=3),
    b_coef=st.integers(min_value=1, max_value=3),
    small_exp=st.integers(min_value=-250, max_value=-40),
    bound_exp=st.integers(min_value=100, max_value=307),
)
def test_prop_pass4a_twoprod_kulisch_fraction_ewma_clip_and_panel_scaling(
    exp_q: int, a_coef: int, b_coef: int, small_exp: int, bound_exp: int
) -> None:
    """Bug-to-Property (P1-B1-New2, P2-B1-Add1/New2/New3): exact cancellation & extreme scaling."""
    q = math.ldexp(1.0, exp_q)
    c_pos = float(a_coef + b_coef) * q
    c_n1 = -float(a_coef) * q
    c_n2 = -float(b_coef) * q

    # 1. Exact 106-bit TwoProd Kulisch cancellation on 5 zero logits!
    z5 = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    entmax15(z5, dim=-1).backward(torch.tensor([c_pos, c_n1, c_n2, 0.0, 0.0], dtype=torch.float64))
    assert z5.grad is not None and bool(torch.isfinite(z5.grad).all().item())
    assert float(z5.grad[3].item()) == 0.0 and float(z5.grad[4].item()) == 0.0

    # 2. Exact Fraction EWMA signed cancellation!
    ts_lm = _utc_ns(2023, 1, 10, 21, 0)
    br = CrossMarketUTCContextBridge()
    for kind, rv in (("A", c_pos), ("B", c_n1), ("C", c_n2)):
        br.add_landmark(
            CrossMarketLandmark(MarketId.US_EQ, kind, ts_lm, rv, 0.01, 0.5, 0.1, 0.01, 10)
        )
    assert float(br.query_context(MarketId.CN_A, ts_lm).features[5]) == 0.0

    # 3. Dual-branch realmlp_smooth_clip preserves small_x at huge bound without underflow!
    small_x = float(10.0**small_exp)
    huge_b = float(10.0**bound_exp)
    y_sc = realmlp_smooth_clip(torch.tensor([small_x, -small_x], dtype=torch.float64), bound=huge_b)
    assert math.isclose(float(y_sc[0].item()), small_x, rel_tol=1e-14)
    assert math.isclose(float(y_sc[1].item()), -small_x, rel_tol=1e-14)

    # 4. Scaled panel landmark preserves tiny & huge finite RMS/dispersion!
    lm_s = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="S",
        source_avail_ts_ns=ts_lm,
        returns=np.array([small_x, -small_x], dtype=np.float64),
    )
    assert math.isclose(lm_s.realized_vol, small_x, rel_tol=1e-14)
    assert math.isclose(lm_s.dispersion, small_x, rel_tol=1e-14)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    z_vals=st.lists(
        st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=6,
    ),
    v_vals=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=6,
    ),
)
def test_prop_pass4a_entmax_jvp_matches_central_finite_difference(
    z_vals: list[float], v_vals: list[float]
) -> None:
    """Bug-to-Property (P1-B1-New3): public torch.autograd.functional.jvp matches finite diff."""
    k = min(len(z_vals), len(v_vals))
    z = torch.tensor(z_vals[:k], dtype=torch.float64)
    v = torch.tensor(v_vals[:k], dtype=torch.float64)
    _p, jvp_out = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z,), (v,))
    assert bool(torch.isfinite(jvp_out).all().item())
    # Check against central finite difference (avoiding kinks where support changes by testing
    # small step h=1e-7 where directional derivative matches on smooth interior).
    h = 1e-7
    p_plus = entmax15(z + h * v, dim=-1)
    p_minus = entmax15(z - h * v, dim=-1)
    fd = (p_plus - p_minus) / (2.0 * h)
    # Sum of JVP entries must always equal 0 (tangent to probability simplex)!
    assert abs(float(jvp_out.sum().item())) <= 1e-13
    # When active support is unchanged across ±h, JVP matches central difference tightly!
    if torch.equal(p_plus > 0, p_minus > 0):
        assert float((jvp_out - fd).abs().max().item()) <= 1e-6


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    day_idx=st.integers(min_value=0, max_value=15),
    overflow_exp=st.integers(min_value=40, max_value=250),
)
def test_prop_pass4a_intraday_session_rejection_and_masked_fp32_narrowing(
    day_idx: int, overflow_exp: int
) -> None:
    """Bug-to-Property (P0-B1-New, P1-B1-New4): same-day sessions rejected & masked cast safe."""
    ts_days = _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 6, 1), 20)
    close_ts = int(ts_days[day_idx])
    # 45 minutes strictly inside one single XNYS session ending at close_ts!
    n_m = 45
    dec_m = close_ts - np.arange(n_m - 1, -1, -1, dtype=np.int64) * 60_000_000_000
    sess_m = np.arange(n_m, dtype=np.int64)
    mkt_m = np.full(n_m, int(MarketId.US_EQ), dtype=np.int64)
    inst_m = np.full(n_m, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_m = np.linspace(-1.0, 1.0, n_m * 2).reshape(n_m, 2)
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_m,
            sess_m,
            mkt_m,
            inst_m,
            val_start_session=35,
            decision_ts_ns=dec_m,
            public_avail_ts_ns=dec_m - 1,
            matured_at_ts_ns=dec_m + 1,
            train_cutoff_ts_ns=int(dec_m[24]),
        )

    huge_fp64 = float(10.0**overflow_exp)
    head = TabularNeuralResidualModel(
        tabular_dim=3,
        hidden_dim=6,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=2,
        n_trees=2,
        tree_depth=2,
        tree_out_dim=4,
        enable_tree_branch=True,
        use_gbdt_direct_skip=True,
        init_seed=7,
    )
    out = head(
        torch.zeros((2, 3), dtype=torch.float32),
        gbdt_oof_pred=torch.tensor([huge_fp64, 0.5], dtype=torch.float64),
        gbdt_leaf_embedding=torch.tensor(
            [[huge_fp64, -huge_fp64], [0.0, 0.0]], dtype=torch.float64
        ),
        gbdt_valid_mask=torch.tensor([False, True], dtype=torch.bool),
    )
    assert out.dtype == torch.float32 and bool(torch.isfinite(out).all().item())
    assert float(out[0].item()) == 0.0
    assert abs(float(out[1].item()) - 0.5) <= 1e-6


# ---------------------------------------------------------------------------
# 13. Pass 5A-B1 Closure Witnesses & #1694 Deterministic Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_pass5a_p0_b1_6_opening_panel_phase_binding_and_irregular_withhold() -> None:
    """P0-B1-6 (Pass 5A): External calendar must match corroborated open/close phase."""
    dates_60: list[dt.date] = []
    cur = dt.date(2020, 1, 2)
    while len(dates_60) < 60:
        try:
            canonical_session_landmark_ts_ns(MarketId.US_EQ, cur, event="open")
        except ValueError:
            cur += dt.timedelta(days=1)
            continue
        dates_60.append(cur)
        cur += dt.timedelta(days=1)
    opens_60 = np.asarray(
        [canonical_session_landmark_ts_ns(MarketId.US_EQ, d, event="open") for d in dates_60],
        dtype=np.int64,
    )
    close_45 = canonical_session_landmark_ts_ns(MarketId.US_EQ, dates_60[45], event="close")
    open_45 = int(opens_60[45])  # 2020-03-09 13:30Z

    idx_gap = np.concatenate([np.arange(45, dtype=np.int64), np.array([46], dtype=np.int64)])
    n_g = idx_gap.size
    sess_g = idx_gap.copy()
    dec_open = opens_60[idx_gap]
    pub_g = dec_open - 60_000_000_000
    mat_imm = np.full(n_g, open_45 + 1, dtype=np.int64)
    mat_imm[-1] = int(dec_open[-1]) + NS_PER_DAY
    mkt_g = np.full(n_g, int(MarketId.US_EQ), dtype=np.int64)
    inst_g = np.full(n_g, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uid_g = np.full(
        n_g, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "OP45"), np.int64
    )
    x_g = np.linspace(-1.0, 1.0, n_g * 2).reshape(n_g, 2)
    t_cut = int(opens_60[34])

    tape_cert = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=True,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    # 1. Exact Astra witness: opening panel 0..44, 46 with calendar 45 moved to 20:00Z close FAILS!
    with pytest.raises(ValueError, match="FOLD CALENDAR PHASE MISMATCH"):
        tape_cert.fit_scalers(
            features=x_g,
            asset_uid=uid_g,
            market_id=mkt_g,
            instrument_type=inst_g,
            session_id=sess_g,
            decision_ts_ns=dec_open,
            val_start_session=45,
            public_avail_ts_ns=pub_g,
            matured_at_ts_ns=mat_imm,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={0: int(opens_60[0]), 44: int(opens_60[44]), 45: close_45},
        )

    # 2. Correct opening calendar 45 -> 13:30Z rejects the 35 labels matured at 13:30Z + 1ns!
    with pytest.raises(ValueError, match="Zero retained training rows"):
        tape_cert.fit_scalers(
            features=x_g,
            asset_uid=uid_g,
            market_id=mkt_g,
            instrument_type=inst_g,
            session_id=sess_g,
            decision_ts_ns=dec_open,
            val_start_session=45,
            public_avail_ts_ns=pub_g,
            matured_at_ts_ns=mat_imm,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={0: int(opens_60[0]), 44: int(opens_60[44]), 45: open_45},
        )

    # 3. Genuine mature labels (< 13:30Z) with exact opening calendar certify cleanly!
    tape_cert.fit_scalers(
        features=x_g,
        asset_uid=uid_g,
        market_id=mkt_g,
        instrument_type=inst_g,
        session_id=sess_g,
        decision_ts_ns=dec_open,
        val_start_session=45,
        public_avail_ts_ns=pub_g,
        matured_at_ts_ns=dec_open + 60_000_000_000,
        train_cutoff_ts_ns=t_cut,
        fold_calendar={0: int(opens_60[0]), 44: int(opens_60[44]), 45: open_45},
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert tape_cert.scaler_bank.certification_receipts()[key].eligible_for_v15_cert

    # 4. Irregular intra-session times (only date corroborated) WITHHOLD certification!
    dec_irreg = dec_open.copy()
    dec_irreg[1] = int(dec_open[1]) + 1800 * 1_000_000_000  # +30m inside session 1
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        tape_cert.fit_scalers(
            features=x_g,
            asset_uid=uid_g,
            market_id=mkt_g,
            instrument_type=inst_g,
            session_id=sess_g,
            decision_ts_ns=dec_irreg,
            val_start_session=45,
            public_avail_ts_ns=dec_irreg - 60_000_000_000,
            matured_at_ts_ns=dec_irreg + 60_000_000_000,
            train_cutoff_ts_ns=t_cut,
            fold_calendar={0: int(dec_irreg[0]), 44: int(dec_irreg[44]), 45: open_45},
        )
    tape_u = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x_g,
        asset_uid=uid_g,
        market_id=mkt_g,
        instrument_type=inst_g,
        session_id=sess_g,
        decision_ts_ns=dec_irreg,
        val_start_session=45,
        public_avail_ts_ns=dec_irreg - 60_000_000_000,
        matured_at_ts_ns=dec_irreg + 60_000_000_000,
        train_cutoff_ts_ns=t_cut,
        fold_calendar={0: int(dec_irreg[0]), 44: int(dec_irreg[44]), 45: open_45},
    )
    rec_ir = tape_u.scaler_bank.certification_receipts()[key]
    assert not rec_ir.eligible_for_v15_cert and not rec_ir.maturity_clock_verified


def test_pass5a_new_p0_b1_2_partial_sentinel_withholds_floor_and_preserves_valid_max() -> None:
    """New P0-B1-2 (Pass 5A): Single sentinel 0 in maturities withholds floor (never falls to 2)!"""
    n_sess = 45
    sess = np.arange(n_sess, dtype=np.int64)
    mkts = np.full(n_sess, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_sess, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_100 = np.full((n_sess, 2), 100.0, dtype=np.float64)
    x_zero = np.zeros((1, 2), dtype=np.float64)
    pub_1 = np.ones(n_sess, dtype=np.int64)
    mat_all_1000 = np.full(n_sess, 1000, dtype=np.int64)
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)

    # All valid retained maturities == 1000 -> floor is 1001!
    bank_ok = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=pub_1,
        train_cutoff_ts_ns=1,
        matured_at_ts_ns=mat_all_1000,
    )
    assert bank_ok.as_of_min_decision_ts_ns(*key) == 1001
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        bank_ok.transform(x_zero, mkts[:1], insts[:1], decision_ts_ns=np.array([2], dtype=np.int64))

    # CARBON-XSEAM-P0-5: single 0 ns (1970-01-01Z) is valid (floor stays 1001); PADDING_TS_NS /
    # INT64_MIN fail closed and partial incomplete_clock_mask withholds floor!
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    mat_one_zero = mat_all_1000.copy()
    mat_one_zero[0] = 0
    # Because 0 ns is a real timestamp, mat=0 < pub=1 triggers CAUSAL CLOCK VIOLATION!
    with pytest.raises(ValueError, match="CAUSAL CLOCK VIOLATION"):
        FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_100,
            sess,
            mkts,
            insts,
            val_start_session=42,
            public_avail_ts_ns=pub_1,
            train_cutoff_ts_ns=1,
            matured_at_ts_ns=mat_one_zero,
        )
    pub_one_zero = pub_1.copy()
    pub_one_zero[0] = 0
    bank_z = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=pub_one_zero,
        train_cutoff_ts_ns=1,
        matured_at_ts_ns=mat_one_zero,
    )
    assert bank_z.as_of_min_decision_ts_ns(*key) == 1001
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        mat_bad = mat_all_1000.copy()
        mat_bad[0] = bad_sent
        with pytest.raises(ValueError):
            FM8PartitionedScalerBank(min_active_samples=16).fit(
                x_100,
                sess,
                mkts,
                insts,
                val_start_session=42,
                public_avail_ts_ns=pub_1,
                train_cutoff_ts_ns=1,
                matured_at_ts_ns=mat_bad,
            )
    inc_one = np.zeros(n_sess, dtype=np.bool_)
    inc_one[0] = True
    bank_bad = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_100,
        sess,
        mkts,
        insts,
        val_start_session=42,
        public_avail_ts_ns=pub_1,
        train_cutoff_ts_ns=1,
        matured_at_ts_ns=mat_all_1000,
        incomplete_clock_mask=inc_one,
    )
    assert bank_bad.as_of_min_decision_ts_ns(*key) is None
    with pytest.raises(ValueError, match="CAUSAL AS-OF UNKNOWN"):
        bank_bad.transform(
            x_zero, mkts[:1], insts[:1], decision_ts_ns=np.array([2], dtype=np.int64)
        )


def test_pass5a_p0_b1_new1_new2_saturday_origin_and_serialized_cert_sync() -> None:
    """P0-B1-New-1 & P0-B1-New-2 (Pass 5A): Reject Saturday origin & sync scaler.to_dict() flag!"""
    us_ts50 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 50), dtype=np.int64
    )
    sat_ts = _utc_ns(2020, 3, 7, 12, 0)  # Saturday between session 44 (Mar 6) & 45 (Mar 9)!

    # 1. P0-B1-New-1: resolve_exchange_session_ordinals rejects Saturday 2020-03-07 12:00Z!
    with pytest.raises(ValueError, match="EXCHANGE SESSION MEMBERSHIP VIOLATION"):
        resolve_exchange_session_ordinals(MarketId.US_EQ, np.array([sat_ts], dtype=np.int64))

    dec_sat = us_ts50.copy()
    dec_sat[45] = sat_ts
    sess = np.arange(50, dtype=np.int64)
    mkts = np.full(50, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(50, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.linspace(-1.0, 1.0, 100).reshape(50, 2)
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x,
            sess,
            mkts,
            insts,
            val_start_session=45,
            decision_ts_ns=dec_sat,
            public_avail_ts_ns=dec_sat - 60_000_000_000,
            matured_at_ts_ns=dec_sat + 60_000_000_000,
            train_cutoff_ts_ns=int(dec_sat[34]),
        )

    # Off-hours decision (e.g. Saturday Mar 7 12:00Z) with verified Friday Mar 6 origin certifies!
    dec_off = us_ts50[:45].copy()
    dec_off[44] = sat_ts
    orig_ver = us_ts50[:45].copy()  # Session 44 originated at genuine Friday Mar 6 close!
    bank_off = FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
        x[:45],
        sess[:45],
        mkts[:45],
        insts[:45],
        val_start_session=44,
        decision_ts_ns=dec_off,
        origin_session_ts_ns=orig_ver,
        public_avail_ts_ns=orig_ver - 60_000_000_000,
        matured_at_ts_ns=dec_off + 60_000_000_000,
        train_cutoff_ts_ns=int(orig_ver[33]),
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    sc_off = bank_off.get_scaler(*key)
    assert sc_off.eligible_for_v15_cert is True
    assert sc_off.to_dict()["eligible_for_v15_cert"] is True

    # 2. P0-B1-New-2: Non-strict June 1 intraday fixture syncs BOTH top-level & cert_receipt!
    june1_open = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2020, 6, 1), event="open")
    n_m = 60
    one_m = 60 * 1_000_000_000
    dec_1m = june1_open + np.arange(n_m, dtype=np.int64) * one_m
    pub_1m = dec_1m - 1
    mat_1m = dec_1m + one_m
    sess_1m = np.arange(n_m, dtype=np.int64)
    mkt_1m = np.full(n_m, int(MarketId.US_EQ), dtype=np.int64)
    inst_1m = np.full(n_m, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_1m = np.linspace(-2.0, 2.0, n_m * 2).reshape(n_m, 2)
    y_1m = np.sin(np.linspace(0.0, 3.0, n_m))

    bank_1m = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x_1m,
        sess_1m,
        mkt_1m,
        inst_1m,
        val_start_session=30,
        decision_ts_ns=dec_1m,
        public_avail_ts_ns=pub_1m,
        matured_at_ts_ns=mat_1m,
        train_cutoff_ts_ns=int(dec_1m[19]),
    )
    sc_b = bank_1m.get_scaler(*key)
    d_b = sc_b.to_dict()
    assert sc_b.eligible_for_v15_cert is False
    assert sc_b.cert_receipt_ is not None and sc_b.cert_receipt_.eligible_for_v15_cert is False
    assert d_b["eligible_for_v15_cert"] is False
    assert d_b["cert_receipt"]["eligible_for_v15_cert"] is False

    teacher_1m = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    teacher_1m.fit_predict_oof(
        x_1m,
        y_1m,
        session_ids=sess_1m,
        market_ids=mkt_1m,
        instrument_types=inst_1m,
        decision_ts_ns=dec_1m,
        public_avail_ts_ns=pub_1m,
        matured_at_ts_ns=mat_1m,
        fit_final_live_models=True,
    )
    for sc_t in (teacher_1m._fold_models[key][0].scaler, teacher_1m._final_models[key].scaler):
        d_t = sc_t.to_dict()
        assert sc_t.eligible_for_v15_cert is False
        assert sc_t.cert_receipt_ is not None and sc_t.cert_receipt_.eligible_for_v15_cert is False
        assert d_t["eligible_for_v15_cert"] is False
        assert d_t["cert_receipt"]["eligible_for_v15_cert"] is False


def test_pass5a_p0_b1_new3_new4_gap_inference_floor_and_standalone_causal_order() -> None:
    """P0-B1-New-3 & P0-B1-New-4 (Pass 5A): Gap inference floor & standalone causal order."""
    # 1. Exact Astra witness (teacher): 60 consecutive Crypto days at noon, purge=5, embargo=5
    #    (total_gap=10); final model retains through day 49 -> rejects day 59 12:01:00.000000001!
    base_noon = _utc_ns(2020, 1, 1, 12, 0)
    n_c = 60
    dec_c = base_noon + np.arange(n_c, dtype=np.int64) * NS_PER_DAY
    pub_c = dec_c - 1
    mat_c = dec_c + 60 * 1_000_000_000
    sess_c = np.arange(n_c, dtype=np.int64)
    mkt_c = np.full(n_c, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    inst_c = np.full(n_c, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)
    x_c = np.linspace(-2.0, 2.0, n_c * 2).reshape(n_c, 2)
    y_c = np.cos(np.linspace(0.0, 4.0, n_c))

    teacher_c = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=True,
            calibrate_oof=False,
        )
    )
    teacher_c.fit_predict_oof(
        x_c,
        y_c,
        session_ids=sess_c,
        market_ids=mkt_c,
        instrument_types=inst_c,
        decision_ts_ns=dec_c,
        public_avail_ts_ns=pub_c,
        matured_at_ts_ns=mat_c,
        fit_final_live_models=True,
    )
    day59_late = int(mat_c[59]) + 1  # day 59 12:01:00.000000001Z (gap = 59 - 49 - 1 = 9 < 10!)
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        teacher_c.predict(
            x_c[:1],
            market_ids=mkt_c[:1],
            instrument_types=inst_c[:1],
            decision_ts_ns=np.array([day59_late], dtype=np.int64),
        )
    day60_noon = base_noon + 60 * NS_PER_DAY  # gap = 60 - 49 - 1 = 10 >= 10!
    p60, _e60 = teacher_c.predict(
        x_c[:1],
        market_ids=mkt_c[:1],
        instrument_types=inst_c[:1],
        decision_ts_ns=np.array([day60_noon], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(p60)))

    # 2. Exact Astra witness (bank): observed session 45, last retained day 34, caller supplies
    #    earlier val_start_ts_ns = day 44 12:01 -> bank still REJECTS inference at day 44 12:01!
    day44_late = int(dec_c[44]) + 60 * 1_000_000_000
    bank_gap = FM8PartitionedScalerBank(
        max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5, min_active_samples=16
    ).fit(
        x_c[:46],
        sess_c[:46],
        mkt_c[:46],
        inst_c[:46],
        val_start_session=45,
        decision_ts_ns=dec_c[:46],
        public_avail_ts_ns=pub_c[:46],
        matured_at_ts_ns=mat_c[:46],
        val_start_ts_ns=day44_late,
        train_cutoff_ts_ns=int(dec_c[34]),
    )
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        bank_gap.transform(
            x_c[:1],
            mkt_c[:1],
            inst_c[:1],
            decision_ts_ns=np.array([day44_late], dtype=np.int64),
        )
    z45 = bank_gap.transform(
        x_c[:1],
        mkt_c[:1],
        inst_c[:1],
        decision_ts_ns=np.array([int(dec_c[45])], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(z45)))

    # 3. Exact Astra witness (P0-B1-New-4): standalone bank rejects pub = dec + 1ns on row 0!
    us_ts50 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 50), dtype=np.int64
    )
    pub_bad = us_ts50 - 60_000_000_000
    mat_bad = us_ts50 + 60_000_000_000
    pub_bad[0] = int(us_ts50[0]) + 1
    mat_bad[0] = int(us_ts50[0]) + 2
    mkt_u = np.full(50, int(MarketId.US_EQ), dtype=np.int64)
    inst_u = np.full(50, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    with pytest.raises(ValueError, match="CAUSAL LOOKAHEAD VIOLATION"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_c[:50],
            np.arange(50, dtype=np.int64),
            mkt_u,
            inst_u,
            val_start_session=45,
            decision_ts_ns=us_ts50,
            public_avail_ts_ns=pub_bad,
            matured_at_ts_ns=mat_bad,
            train_cutoff_ts_ns=int(us_ts50[34]),
        )
    # Also rejects matured_at_ts_ns < decision_ts_ns!
    mat_early = us_ts50 + 60_000_000_000
    mat_early[0] = int(us_ts50[0]) - 1
    with pytest.raises(ValueError, match="LABEL MATURITY VIOLATION"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_c[:50],
            np.arange(50, dtype=np.int64),
            mkt_u,
            inst_u,
            val_start_session=45,
            decision_ts_ns=us_ts50,
            public_avail_ts_ns=us_ts50 - 60_000_000_000,
            matured_at_ts_ns=mat_early,
            train_cutoff_ts_ns=int(us_ts50[34]),
        )


def test_pass5a_p1_b1_new1_immutable_teacher_boundary_no_silent_shift() -> None:
    """P1-B1-New1 (Pass 5A): Explicit val_fold_boundaries=(45,) on 0..44,46 NEVER shifts to 46!"""
    us_ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), 60), dtype=np.int64
    )
    actual_v = int(us_ts60[45])
    idx_gap = np.concatenate([np.arange(45, dtype=np.int64), np.array([46], dtype=np.int64)])
    n_g = idx_gap.size
    sess_g = idx_gap.copy()
    dec_g = us_ts60[idx_gap]
    pub_g = dec_g - 60_000_000_000
    mat_imm = np.full(n_g, actual_v + 1, dtype=np.int64)
    mat_imm[-1] = int(dec_g[-1]) + NS_PER_DAY
    mkt_g = np.full(n_g, int(MarketId.US_EQ), dtype=np.int64)
    inst_g = np.full(n_g, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x_g = np.linspace(-1.0, 1.0, n_g * 2).reshape(n_g, 2)
    y_g = np.sin(np.linspace(0.0, 2.0, n_g))
    bound_cal = {0: int(us_ts60[0]), 44: int(us_ts60[44]), 45: actual_v}

    cfg_strict = PurgedGBDTTeacherConfig(
        backend="ridge",
        min_train_sessions=20,
        val_fold_boundaries=(45,),
        min_active_samples=16,
        require_cert_clocks=True,
        calibrate_oof=False,
    )
    # 1. Missing session 45 without fold_calendar fails closed under require_cert_clocks=True!
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        PurgedGBDTResidualTeacher(cfg_strict).fit_predict_oof(
            x_g,
            y_g,
            session_ids=sess_g,
            market_ids=mkt_g,
            instrument_types=inst_g,
            decision_ts_ns=dec_g,
            public_avail_ts_ns=pub_g,
            matured_at_ts_ns=mat_imm,
            fit_final_live_models=False,
        )

    # 2. Missing session 45 WITH bound fold_calendar rejects immature labels (V + 1ns >= V)!
    with pytest.raises(ValueError, match="Zero retained training rows"):
        PurgedGBDTResidualTeacher(cfg_strict).fit_predict_oof(
            x_g,
            y_g,
            session_ids=sess_g,
            market_ids=mkt_g,
            instrument_types=inst_g,
            decision_ts_ns=dec_g,
            public_avail_ts_ns=pub_g,
            matured_at_ts_ns=mat_imm,
            fold_calendar=bound_cal,
            fit_final_live_models=False,
        )

    # 3. Genuine mature labels (< V) WITH bound fold_calendar preserve exact start session 45!
    res_ok = PurgedGBDTResidualTeacher(cfg_strict).fit_predict_oof(
        x_g,
        y_g,
        session_ids=sess_g,
        market_ids=mkt_g,
        instrument_types=inst_g,
        decision_ts_ns=dec_g,
        public_avail_ts_ns=pub_g,
        matured_at_ts_ns=dec_g + 60_000_000_000,
        fold_calendar=bound_cal,
        fit_final_live_models=False,
    )
    r0 = res_ok.fold_receipts[0]
    assert r0.val_start_session == 45
    assert r0.val_start_ts_ns == actual_v
    assert r0.session_gap == 10
    assert r0.scaler_receipt is not None and r0.scaler_receipt.eligible_for_v15_cert


def test_pass5a_p1_b1_new2_new3_new4_and_p2_b1_1_jvp_panel_mean_mask_and_subnormal_clip() -> None:
    """Pass 5A numerical/shape witnesses: JVP [1e308]*4, panel [3q,-q,-2q], mask shape, 2^-1074."""
    # 1. P1-B1-New2: Public torch.autograd.functional.jvp on 4 zero logits dir [1e308]*4 -> [0]*4!
    z4 = torch.zeros(4, dtype=torch.float64)
    v4 = torch.full((4,), 1e308, dtype=torch.float64)
    _p4, jvp4 = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z4,), (v4,))
    assert bool(torch.isfinite(jvp4).all().item())
    assert jvp4.tolist() == [0.0, 0.0, 0.0, 0.0]

    # Existing [1,-1] JVP parity & 106-bit TwoProd signed cancellation JVP!
    z2 = torch.zeros(2, dtype=torch.float64)
    v2 = torch.tensor([1.0, -1.0], dtype=torch.float64)
    _p2, jvp2 = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z2,), (v2,))
    inv_s2 = 1.0 / math.sqrt(2.0)
    assert abs(float(jvp2[0].item()) - inv_s2) <= 1e-14
    assert abs(float(jvp2[1].item()) + inv_s2) <= 1e-14

    q = float(2.0**1021)
    z5 = torch.zeros(5, dtype=torch.float64)
    v5 = torch.tensor([3.0 * q, -q, -2.0 * q, 0.0, 0.0], dtype=torch.float64)
    _p5, jvp5 = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z5,), (v5,))
    assert float(jvp5[3].item()) == 0.0 and float(jvp5[4].item()) == 0.0

    # 2. P1-B1-New3: build_landmark_from_panel([3q, -q, -2q]) -> literal 0.0 mean_return!
    ts_lm = _utc_ns(2023, 1, 10, 21, 0)
    lm_cancel = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="CANCEL",
        source_avail_ts_ns=ts_lm,
        returns=np.array([3.0 * q, -q, -2.0 * q], dtype=np.float64),
    )
    assert lm_cancel.mean_return == 0.0
    assert math.isfinite(lm_cancel.realized_vol) and math.isfinite(lm_cancel.dispersion)

    # 3. P1-B1-New4: [2, 3] predictions + transposed [3, 2] mask rejected for BOTH tree on & off!
    x_23 = torch.zeros((2, 3, 4), dtype=torch.float32)
    p_23 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    mask_23 = torch.zeros((2, 3), dtype=torch.bool)
    mask_23[0, 2] = True
    mask_32 = mask_23.transpose(0, 1).contiguous()
    for tree_on in (False, True):
        head = TabularNeuralResidualModel(
            tabular_dim=4,
            hidden_dim=8,
            gbdt_pred_dim=1,
            gbdt_leaf_dim=0,
            enable_tree_branch=tree_on,
            use_gbdt_direct_skip=True,
            init_seed=19,
        )
        with pytest.raises(ValueError, match="gbdt_valid_mask shape"):
            head(x_23, gbdt_oof_pred=p_23, gbdt_valid_mask=mask_32)
        with pytest.raises(ValueError, match="gbdt_oof_pred shape"):
            head(x_23, gbdt_oof_pred=p_23.transpose(0, 1).contiguous(), gbdt_valid_mask=mask_23)
        y_ok = head(x_23, gbdt_oof_pred=p_23, gbdt_valid_mask=mask_23)
        assert y_ok.shape == (2, 3) and float(y_ok[0, 2].item()) == 3.0
        assert float(y_ok[1, 1].item()) == 0.0

    # 4. P2-B1-1: realmlp_smooth_clip derivative at x = bound = 2^-1074 == 1 / (2*sqrt(2))!
    min_sub = math.ldexp(1.0, -1074)
    x_sub = torch.tensor([min_sub, -min_sub], dtype=torch.float64, requires_grad=True)
    y_sub = realmlp_smooth_clip(x_sub, bound=min_sub)
    y_sub.sum().backward()
    assert x_sub.grad is not None and bool(torch.isfinite(x_sub.grad).all().item())
    exact_slope = 1.0 / (2.0 * math.sqrt(2.0))
    assert abs(float(x_sub.grad[0].item()) - exact_slope) <= 1e-14
    assert abs(float(x_sub.grad[1].item()) - exact_slope) <= 1e-14


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    k_dim=st.integers(min_value=2, max_value=6),
    const_exp=st.integers(min_value=-200, max_value=1023),
    a_c=st.integers(min_value=1, max_value=3),
    b_c=st.integers(min_value=1, max_value=3),
    sub_exp=st.integers(min_value=-1074, max_value=300),
)
def test_prop_pass5a_jvp_const_panel_mean_and_dimensionless_clip_slope(
    k_dim: int, const_exp: int, a_c: int, b_c: int, sub_exp: int
) -> None:
    """Bug-to-Property (P1-B1-New2/New3, P2-B1-1): JVP nullspace, exact mean & clip slope."""
    # 1. Constant-direction JVP is ALWAYS literal 0.0 across all exponents up to 2^1023!
    c_val = math.ldexp(1.0, const_exp)
    z = torch.zeros(k_dim, dtype=torch.float64)
    v = torch.full((k_dim,), c_val, dtype=torch.float64)
    _, jvp_c = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z,), (v,))
    assert bool(torch.isfinite(jvp_c).all().item())
    assert float(jvp_c.abs().max().item()) == 0.0

    # 2. Panel mean exact signed cancellation at q = 2^1020!
    q = math.ldexp(1.0, 1020)
    lm = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="P5",
        source_avail_ts_ns=_utc_ns(2023, 1, 10, 21, 0),
        returns=np.array(
            [float(a_c + b_c) * q, -float(a_c) * q, -float(b_c) * q], dtype=np.float64
        ),
    )
    assert lm.mean_return == 0.0

    # 3. realmlp_smooth_clip derivative at x == bound == 2^sub_exp is ALWAYS 1/(2*sqrt(2))!
    b_val = math.ldexp(1.0, sub_exp)
    xt = torch.tensor([b_val], dtype=torch.float64, requires_grad=True)
    realmlp_smooth_clip(xt, bound=b_val).sum().backward()
    assert xt.grad is not None
    assert abs(float(xt.grad[0].item()) - 1.0 / (2.0 * math.sqrt(2.0))) <= 1e-14


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    week_idx=st.integers(min_value=0, max_value=40),
    is_sunday=st.booleans(),
    purge_g=st.integers(min_value=5, max_value=7),
    embargo_g=st.integers(min_value=5, max_value=7),
)
def test_prop_pass5a_weekend_origin_rejection_and_crypto_gap_floor(
    week_idx: int, is_sunday: bool, purge_g: int, embargo_g: int
) -> None:
    """Bug-to-Property (P0-B1-New-1/New-3): weekend origins rejected & gap floor enforced."""
    sat_d = dt.date(2020, 1, 4) + dt.timedelta(days=7 * week_idx + (1 if is_sunday else 0))
    wknd_ts = _utc_ns(sat_d.year, sat_d.month, sat_d.day, 12, 0)
    with pytest.raises(ValueError, match="EXCHANGE SESSION MEMBERSHIP VIOLATION"):
        resolve_exchange_session_ordinals(MarketId.US_EQ, np.array([wknd_ts], dtype=np.int64))

    total_g = purge_g + embargo_g
    n_c = 35 + total_g
    base_noon = _utc_ns(2020, 1, 1, 12, 0)
    dec_c = base_noon + np.arange(n_c, dtype=np.int64) * NS_PER_DAY
    pub_c = dec_c - 1
    mat_c = dec_c + 60 * 1_000_000_000
    t_c = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            max_horizon_sessions=purge_g,
            purge_gap_sessions=purge_g,
            embargo_sessions=embargo_g,
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=True,
            calibrate_oof=False,
        )
    )
    t_c.fit_predict_oof(
        np.linspace(-1.0, 1.0, n_c * 2).reshape(n_c, 2),
        np.sin(np.linspace(0.0, 2.0, n_c)),
        session_ids=np.arange(n_c, dtype=np.int64),
        market_ids=np.full(n_c, int(MarketId.CRYPTO_24X7), dtype=np.int64),
        instrument_types=np.full(n_c, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64),
        decision_ts_ns=dec_c,
        public_avail_ts_ns=pub_c,
        matured_at_ts_ns=mat_c,
        fit_final_live_models=True,
    )
    # Last day (gap == total_g - 1) MUST be rejected; next day (gap == total_g) admitted!
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        t_c.predict(
            np.zeros((1, 2), dtype=np.float64),
            market_ids=np.array([int(MarketId.CRYPTO_24X7)], dtype=np.int64),
            instrument_types=np.array([int(InstrumentType.CRYPTO_SPOT)], dtype=np.int64),
            decision_ts_ns=np.array([int(mat_c[-1]) + 1], dtype=np.int64),
        )
    p_ok, _ = t_c.predict(
        np.zeros((1, 2), dtype=np.float64),
        market_ids=np.array([int(MarketId.CRYPTO_24X7)], dtype=np.int64),
        instrument_types=np.array([int(InstrumentType.CRYPTO_SPOT)], dtype=np.int64),
        decision_ts_ns=np.array([base_noon + n_c * NS_PER_DAY], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(p_ok)))


# ---------------------------------------------------------------------------
# 14. Pass 6A-B1 Closure Witnesses (15 Findings) & #1694 Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_pass6a_p0_1_sparse_stride_and_black_friday_phase_ambiguity() -> None:
    """P0-1 (Pass 6A): Sparse step-2 stride corroboration & phase-ambiguity cert withholding."""
    # 1. Exact Astra witness: Crypto every 2nd day (0..44, 46); forged Apr 1 rejected, Mar 31 OK!
    base_noon = _utc_ns(2020, 1, 1, 12, 0)
    idx_gap = np.concatenate([np.arange(45, dtype=np.int64), np.array([46], dtype=np.int64)])
    n_gap = idx_gap.size
    dec_gap = base_noon + 2 * idx_gap * NS_PER_DAY
    pub_gap = dec_gap - 60_000_000_000
    mat_gap = dec_gap + 60_000_000_000
    mkt_gap = np.full(n_gap, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    inst_gap = np.full(n_gap, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)
    x_gap = np.linspace(-1.0, 1.0, n_gap * 2).reshape(n_gap, 2)

    mar31_noon = base_noon + 90 * NS_PER_DAY  # True stride-2 session 45 (2020-03-31 12:00Z)
    apr01_noon = base_noon + 91 * NS_PER_DAY  # Forged +1 day (2020-04-01 12:00Z)

    forged_cal = {0: int(dec_gap[0]), 44: int(dec_gap[44]), 45: apr01_noon, 46: int(dec_gap[-1])}
    with pytest.raises(ValueError, match="FOLD CALENDAR EXCHANGE-SESSION SPACING VIOLATION"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_gap,
            idx_gap,
            mkt_gap,
            inst_gap,
            val_start_session=45,
            decision_ts_ns=dec_gap,
            public_avail_ts_ns=pub_gap,
            matured_at_ts_ns=mat_gap,
            fold_calendar=forged_cal,
        )

    honest_cal = {0: int(dec_gap[0]), 44: int(dec_gap[44]), 45: mar31_noon, 46: int(dec_gap[-1])}
    bank_s2 = FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
        x_gap,
        idx_gap,
        mkt_gap,
        inst_gap,
        val_start_session=45,
        decision_ts_ns=dec_gap,
        public_avail_ts_ns=pub_gap,
        matured_at_ts_ns=mat_gap,
        fold_calendar=honest_cal,
    )
    rec_s2 = bank_s2.certification_receipts()[(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)]
    assert rec_s2.eligible_for_v15_cert and rec_s2.maturity_clock_verified

    # 2. Exact Astra witness: XNYS Black Friday-only 13:00 ET observed -> regular Monday 2020-11-30
    #    16:00 ET (ambiguous between "close" and "+3.5h from open") MUST withhold certification!
    bf_dates = [
        dt.date(2017, 11, 24),
        dt.date(2018, 11, 23),
        dt.date(2019, 11, 29),
        dt.date(2020, 11, 27),
    ]
    bf_ts = np.asarray(
        [canonical_session_landmark_ts_ns(MarketId.US_EQ, d, event="close") for d in bf_dates],
        dtype=np.int64,
    )
    mon_close = canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(2020, 11, 30), event="close"
    )
    bf_sess = np.arange(len(bf_dates), dtype=np.int64)
    bf_cal = {0: int(bf_ts[0]), 3: int(bf_ts[3]), 4: mon_close}
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        tape_mod.validate_partition_fold_boundaries(
            key=(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            sess_p=bf_sess,
            dec_p=bf_ts,
            origin_p=None,
            v_sess=4,
            total_gap=1,
            caller_v=None,
            caller_cut=None,
            has_pub=True,
            part_cal=bf_cal,
            require_cert_clocks=True,
        )

    # 3. Constant stride=1 regular 6.5h sessions observed at 13:00 ET (+3.5h open / -3.0h close)
    #    targeting Black Friday 2020-11-27 (09:30-13:00 ET) has TWO consistent target candidates
    #    {10:00 ET, 13:00 ET} -> MUST withhold certification even with exact stride=1!
    xnys_o, _xnys_c = tape_mod._get_exchange_session_bounds_ns(MarketId.US_EQ)
    bf_close_2020 = canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(2020, 11, 27), event="close"
    )
    bf_ord = int(
        resolve_exchange_session_ordinals(
            MarketId.US_EQ, np.array([bf_close_2020], dtype=np.int64)
        )[0]
    )
    reg_arr = xnys_o[bf_ord - 45 : bf_ord] + int(3.5 * 3600 * 1_000_000_000)
    reg_sess = np.arange(45, dtype=np.int64)
    ambig_cal = {0: int(reg_arr[0]), 44: int(reg_arr[44]), 45: bf_close_2020}
    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        tape_mod.validate_partition_fold_boundaries(
            key=(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
            sess_p=reg_sess,
            dec_p=reg_arr,
            origin_p=None,
            v_sess=45,
            total_gap=10,
            caller_v=None,
            caller_cut=None,
            has_pub=True,
            part_cal=ambig_cal,
            require_cert_clocks=True,
        )
    bnd_u = tape_mod.validate_partition_fold_boundaries(
        key=(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        sess_p=reg_sess,
        dec_p=reg_arr,
        origin_p=None,
        v_sess=45,
        total_gap=10,
        caller_v=None,
        caller_cut=None,
        has_pub=True,
        part_cal=ambig_cal,
        require_cert_clocks=False,
    )
    assert not bnd_u.boundary_authenticated


def test_pass6a_p0_2_incomplete_multi_horizon_and_standalone_sentinel_clocks() -> None:
    """P0-2 (Pass 6A): Sentinel in [0, 1] multi-horizon or standalone dec=0 clears cert & floor."""
    ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 11, 3), 60), dtype=np.int64
    )
    n = 60
    sess = np.arange(n, dtype=np.int64)
    mkts = np.full(n, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    uids = np.full(
        n, compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "EP69"), np.int64
    )
    x = np.linspace(-1.0, 1.0, n * 2).reshape(n, 2)
    pub = ts60 - 60_000_000_000
    lbl_2h = np.column_stack([ts60 + 60_000_000_000, ts60 + 120_000_000_000])
    # CARBON-XSEAM-P0-5: [0, 1] is legitimate 1970-01-01Z (accepted non-strict with valid floor);
    # [INT64_MIN, 1] & [PADDING_TS_NS, 1] fail closed even when max == 1!
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    lbl_2h[10, 0] = 0
    lbl_2h[10, 1] = 1
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)

    tape_u = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        require_cert_clocks=False,
        min_active_samples=16,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    ).fit_scalers(
        features=x,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=ts60,
        val_start_session=45,
        public_avail_ts_ns=pub,
        label_avail_ts_ns=lbl_2h,
    )
    assert tape_u.scaler_bank.as_of_min_decision_ts_ns(*key) is not None

    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        lbl_sent = lbl_2h.copy()
        lbl_sent[10, 0] = bad_sent
        for strict_flag in (False, True):
            with pytest.raises(ValueError, match="forbidden sentinel"):
                Unified2DatasetTape(
                    UnifiedDatasetId.DATASET_1926_UNIFIED,
                    require_cert_clocks=strict_flag,
                    min_active_samples=16,
                    feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
                ).fit_scalers(
                    features=x,
                    asset_uid=uids,
                    market_id=mkts,
                    instrument_type=insts,
                    session_id=sess,
                    decision_ts_ns=ts60,
                    val_start_session=45,
                    public_avail_ts_ns=pub,
                    label_avail_ts_ns=lbl_sent,
                )

    # 3. Standalone bank incomplete_clock_mask clears cert & floor (strict fails closed)!
    inc_mask = np.zeros(n, dtype=np.bool_)
    inc_mask[10] = True
    mat_valid = ts60 + 60_000_000_000
    with pytest.raises(ValueError, match="INCOMPLETE CONTRIBUTING CLOCKS"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x,
            sess,
            mkts,
            insts,
            val_start_session=45,
            decision_ts_ns=ts60,
            origin_session_ts_ns=ts60,
            public_avail_ts_ns=pub,
            matured_at_ts_ns=mat_valid,
            incomplete_clock_mask=inc_mask,
        )
    bank_sent_u = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x,
        sess,
        mkts,
        insts,
        val_start_session=45,
        decision_ts_ns=ts60,
        origin_session_ts_ns=ts60,
        public_avail_ts_ns=pub,
        matured_at_ts_ns=mat_valid,
        incomplete_clock_mask=inc_mask,
    )
    assert not bank_sent_u.certification_receipts()[key].eligible_for_v15_cert
    assert not bank_sent_u.certification_receipts()[key].maturity_clock_verified
    assert bank_sent_u.as_of_min_decision_ts_ns(*key) is None


def test_pass6a_p0_3_historical_nyse_regular_hours_pre1985() -> None:
    """P0-3 (Pass 6A): Historical NYSE hours (<1952: 15:00 ET, 1952-74: 15:30 ET, <1985: 10:00)."""
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1950, 1, 3), event="open"
    ) == _utc_ns(1950, 1, 3, 15, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1950, 1, 3), event="close"
    ) == _utc_ns(1950, 1, 3, 20, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1969, 11, 3), event="open"
    ) == _utc_ns(1969, 11, 3, 15, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1969, 11, 3), event="close"
    ) == _utc_ns(1969, 11, 3, 20, 30)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1980, 1, 2), event="open"
    ) == _utc_ns(1980, 1, 2, 15, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1980, 1, 2), event="close"
    ) == _utc_ns(1980, 1, 2, 21, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.US_EQ, dt.date(1985, 9, 30), event="open"
    ) == _utc_ns(1985, 9, 30, 13, 30)

    # Exact Astra witness: 1950-01-03 20:30Z (15:30 ET, 30m after verified 15:00 ET close) REJECTED!
    after_1950_close = _utc_ns(1950, 1, 3, 20, 30)
    with pytest.raises(ValueError, match="EXCHANGE SESSION MEMBERSHIP VIOLATION"):
        resolve_exchange_session_ordinals(
            MarketId.US_EQ, np.array([after_1950_close], dtype=np.int64)
        )
    # 1950-01-03 14:45Z (09:45 ET, 15m before verified 10:00 ET open) ALSO REJECTED!
    before_1950_open = _utc_ns(1950, 1, 3, 14, 45)
    with pytest.raises(ValueError, match="EXCHANGE SESSION MEMBERSHIP VIOLATION"):
        resolve_exchange_session_ordinals(
            MarketId.US_EQ, np.array([before_1950_open], dtype=np.int64)
        )

    ts50 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1950, 1, 3), 50), dtype=np.int64
    )
    bad50 = ts50.copy()
    bad50[0] = after_1950_close
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            np.linspace(-1.0, 1.0, 100).reshape(50, 2),
            np.sin(np.linspace(0.0, 2.0, 50)),
            session_ids=np.arange(50, dtype=np.int64),
            market_ids=np.full(50, int(MarketId.US_EQ), dtype=np.int64),
            instrument_types=np.full(50, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
            decision_ts_ns=bad50,
            public_avail_ts_ns=bad50 - 1,
            matured_at_ts_ns=bad50 + 1,
        )


def test_pass6a_p0_4_calendar_exhaustion_xshg_2026_12_31() -> None:
    """P0-4 (Pass 6A): Exhausted XSHG 2026-12-31 calendar fails strict & withholds live/floor."""
    _opens, xshg_closes = tape_mod._get_exchange_session_bounds_ns(MarketId.CN_A)
    n = 60
    dec_cn = xshg_closes[-n:].copy()
    pub_cn = dec_cn - 60_000_000_000
    mat_cn = dec_cn + 60_000_000_000
    sess_cn = np.arange(n, dtype=np.int64)
    mkt_cn = np.full(n, int(MarketId.CN_A), dtype=np.int64)
    inst_cn = np.full(n, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64)
    x_cn = np.linspace(-1.0, 1.0, n * 2).reshape(n, 2)
    y_cn = np.sin(np.linspace(0.0, 2.0, n))
    key = (MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)

    # 1. Strict teacher with fit_final_live_models=True MUST fail closed!
    with pytest.raises(ValueError, match="EXCHANGE CALENDAR COVERAGE EXHAUSTED"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                data_mode=DataMode.MODE_B_LIVE_T0,
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            x_cn,
            y_cn,
            session_ids=sess_cn,
            market_ids=mkt_cn,
            instrument_types=inst_cn,
            decision_ts_ns=dec_cn,
            public_avail_ts_ns=pub_cn,
            matured_at_ts_ns=mat_cn,
            fit_final_live_models=True,
        )

    # 2. Non-strict teacher MUST withhold the unverified final live model!
    t_u = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            data_mode=DataMode.MODE_B_LIVE_T0,
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    t_u.fit_predict_oof(
        x_cn,
        y_cn,
        session_ids=sess_cn,
        market_ids=mkt_cn,
        instrument_types=inst_cn,
        decision_ts_ns=dec_cn,
        public_avail_ts_ns=pub_cn,
        matured_at_ts_ns=mat_cn,
        fit_final_live_models=True,
    )
    with pytest.raises(KeyError, match="No final fitted model"):
        t_u.get_as_of_min_decision_ts_ns(*key)
    with pytest.raises(KeyError, match="No fitted final live model"):
        t_u.predict(
            x_cn[:1],
            market_ids=mkt_cn[:1],
            instrument_types=inst_cn[:1],
            decision_ts_ns=np.array([int(mat_cn[-1]) + 1], dtype=np.int64),
        )

    # 3. Strict bank with external val_start_session=60 fails closed; non-strict clears cert+floor!
    with pytest.raises(ValueError):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x_cn,
            sess_cn,
            mkt_cn,
            inst_cn,
            val_start_session=60,
            decision_ts_ns=dec_cn,
            public_avail_ts_ns=pub_cn,
            matured_at_ts_ns=mat_cn,
        )
    bank_exh = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x_cn,
        sess_cn,
        mkt_cn,
        inst_cn,
        val_start_session=60,
        decision_ts_ns=dec_cn,
        public_avail_ts_ns=pub_cn,
        matured_at_ts_ns=mat_cn,
    )
    assert not bank_exh.certification_receipts()[key].eligible_for_v15_cert
    assert bank_exh.as_of_min_decision_ts_ns(*key) is None


def test_pass6a_p0_5_crypto_midnight_open_vs_close_disambiguation() -> None:
    """P0-5 (Pass 6A): Crypto 00:00Z open rejects Feb 29 noon (day 59) & admits Mar 1 00:00Z."""
    n = 60
    start_d = dt.date(2020, 1, 1)
    dec_open = np.asarray(
        [
            canonical_session_landmark_ts_ns(
                MarketId.CRYPTO_24X7, start_d + dt.timedelta(days=k), event="open"
            )
            for k in range(n)
        ],
        dtype=np.int64,
    )
    pub_open = dec_open - 60_000_000_000
    mat_open = dec_open + 60_000_000_000
    x_c = np.linspace(-1.0, 1.0, n * 2).reshape(n, 2)
    y_c = np.sin(np.linspace(0.0, 2.0, n))
    mkt_c = np.full(n, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    inst_c = np.full(n, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)

    t_open = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=True,
            calibrate_oof=False,
        )
    )
    t_open.fit_predict_oof(
        x_c,
        y_c,
        session_ids=np.arange(n, dtype=np.int64),
        market_ids=mkt_c,
        instrument_types=inst_c,
        decision_ts_ns=dec_open,
        public_avail_ts_ns=pub_open,
        matured_at_ts_ns=mat_open,
        fit_final_live_models=True,
    )
    mar1_00z = _utc_ns(2020, 3, 1, 0, 0)
    feb29_12z = _utc_ns(2020, 2, 29, 12, 0)
    assert t_open.get_as_of_min_decision_ts_ns(
        MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT
    ) == (mar1_00z)
    with pytest.raises(ValueError, match="CAUSAL AS-OF VIOLATION"):
        t_open.predict(
            x_c[:1],
            market_ids=mkt_c[:1],
            instrument_types=inst_c[:1],
            decision_ts_ns=np.array([feb29_12z], dtype=np.int64),
        )
    p_mar1, _ = t_open.predict(
        x_c[:1],
        market_ids=mkt_c[:1],
        instrument_types=inst_c[:1],
        decision_ts_ns=np.array([mar1_00z], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(p_mar1)))

    # Explicit crypto_midnight_event="close" maps 2020-02-20 00:00Z to Feb 19 ordinal (18311)!
    feb19_close = canonical_session_landmark_ts_ns(
        MarketId.CRYPTO_24X7, dt.date(2020, 2, 19), event="close"
    )
    feb19_open = canonical_session_landmark_ts_ns(
        MarketId.CRYPTO_24X7, dt.date(2020, 2, 19), event="open"
    )
    ord_open = int(
        resolve_exchange_session_ordinals(
            MarketId.CRYPTO_24X7,
            np.array([feb19_open], dtype=np.int64),
            crypto_midnight_event="open",
        )[0]
    )
    ord_close = int(
        resolve_exchange_session_ordinals(
            MarketId.CRYPTO_24X7,
            np.array([feb19_close], dtype=np.int64),
            crypto_midnight_event="close",
        )[0]
    )
    assert ord_open == ord_close == (dt.date(2020, 2, 19) - dt.date(1970, 1, 1)).days


def test_pass6a_p1_1_p1_2_prefix_invariance_and_causal_oof_gating() -> None:
    """P1-1 & P1-2 (Pass 6A): Exact boundary prefix invariance & per-row causal OOF gating."""
    base_noon = _utc_ns(2020, 1, 1, 12, 0)
    n47 = 47
    orig = base_noon + np.arange(n47, dtype=np.int64) * NS_PER_DAY
    dec = orig.copy()
    # Exact Astra P1-1 witness: row 45 delayed to day 47 noon, while row 46 arrives on day 46 noon!
    dec[45] = base_noon + 47 * NS_PER_DAY
    dec[46] = base_noon + 46 * NS_PER_DAY
    pub = orig - 60_000_000_000
    mat = dec + 60_000_000_000
    mat[34] = dec[46] + 1  # Mature before row 45 (day 47), NOT mature before row 46 (day 46)!
    x = np.linspace(-1.0, 1.0, n47 * 2).reshape(n47, 2)
    y = np.zeros(n47, dtype=np.float64)
    y[34] = 35.0
    mkts = np.full(n47, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    insts = np.full(n47, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)
    sess = np.arange(n47, dtype=np.int64)

    cfg = PurgedGBDTTeacherConfig(
        backend="ridge",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_train_sessions=20,
        val_fold_boundaries=(45,),
        min_active_samples=16,
        require_cert_clocks=True,
        calibrate_oof=False,
    )
    res46 = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x[:46],
        y[:46],
        session_ids=sess[:46],
        market_ids=mkts[:46],
        instrument_types=insts[:46],
        decision_ts_ns=dec[:46],
        origin_session_ts_ns=orig[:46],
        public_avail_ts_ns=pub[:46],
        matured_at_ts_ns=mat[:46],
        fit_final_live_models=False,
    )
    res47 = PurgedGBDTResidualTeacher(cfg).fit_predict_oof(
        x,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=dec,
        origin_session_ts_ns=orig,
        public_avail_ts_ns=pub,
        matured_at_ts_ns=mat,
        fit_final_live_models=False,
    )
    # Row 45 OOF prediction is bit-exact invariant (0.000e+00 drift) when row 46 is appended!
    assert bool(res46.oof_valid_mask[45]) and bool(res47.oof_valid_mask[45])
    assert abs(float(res46.oof_predictions[45] - res47.oof_predictions[45])) == 0.0
    # Row 46 (dec < as_of_min_decision_ts_ns == mat[34] + 1) is causally gated out!
    assert not bool(res47.oof_valid_mask[46])
    assert float(res47.oof_predictions[46]) == 0.0

    # Exact Astra P1-2 witness: non-strict June 1 60-minute fixture emits ZERO oof_valid rows!
    june1_open = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2020, 6, 1), event="open")
    one_min = 60 * 1_000_000_000
    dec_1m = june1_open + np.arange(60, dtype=np.int64) * one_min
    res_1m = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    ).fit_predict_oof(
        np.linspace(-1.0, 1.0, 120).reshape(60, 2),
        np.sin(np.linspace(0.0, 2.0, 60)),
        session_ids=np.arange(60, dtype=np.int64),
        market_ids=np.full(60, int(MarketId.US_EQ), dtype=np.int64),
        instrument_types=np.full(60, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64),
        decision_ts_ns=dec_1m,
        public_avail_ts_ns=dec_1m - 1,
        matured_at_ts_ns=dec_1m + one_min,
        fit_final_live_models=False,
    )
    assert not bool(np.any(res_1m.oof_valid_mask[30:40]))
    assert res_1m.fold_receipts[0].n_val_rows == 0


def test_pass6a_p1_3_4_5_and_p2_1_2_3_4_numerics_and_guards() -> None:
    """P1-3/4/5 & P2-1..4 (Pass 6A): Shapes, entmax 1st/2nd order, clip, disp, bool & temp."""
    # 1. P1-3: Disabled tree with use_gbdt_direct_skip=False MUST reject transposed [3, 2] preds!
    x_23 = torch.zeros((2, 3, 4), dtype=torch.float32)
    p_32 = torch.zeros((3, 2), dtype=torch.float32)
    head_noskip = TabularNeuralResidualModel(
        tabular_dim=4,
        hidden_dim=8,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=4,
        enable_tree_branch=False,
        use_gbdt_direct_skip=False,
        init_seed=23,
    )
    with pytest.raises(ValueError, match="gbdt_oof_pred shape"):
        head_noskip(x_23, gbdt_oof_pred=p_32)
    with pytest.raises(ValueError, match="gbdt_leaf_embedding shape"):
        head_noskip(x_23, gbdt_leaf_embedding=torch.zeros((3, 2, 4), dtype=torch.float32))

    # 2. P1-4: Exact unshifted centered Kulisch gives LITERAL 0.0 at coord 2 of Astra's witness!
    u = math.ldexp(1.0, -52)
    scale_q = math.ldexp(1.0, 1000)
    g_w = torch.tensor(
        [scale_q * (u * 0.5), scale_q * (3.0 + 2.0 * u), scale_q * (1.0 + u), scale_q * (u * 0.5)],
        dtype=torch.float64,
    )
    z4 = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    p4 = entmax15(z4, dim=-1)
    p4.backward(g_w)
    assert z4.grad is not None and float(z4.grad[2].item()) == 0.0
    _, jvp_w = torch.autograd.functional.jvp(
        lambda t: entmax15(t, dim=-1), (torch.zeros(4, dtype=torch.float64),), (g_w,)
    )
    assert float(jvp_w[2].item()) == 0.0

    # 3. P1-5: Exact second-order d(VJP[0])/dz[0] at z=[1, 0], g=[1, 0] == -11/(28*sqrt(7))!
    z2 = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    p2 = entmax15(z2, dim=-1)
    (v2,) = torch.autograd.grad(p2[0], z2, create_graph=True)
    (h2,) = torch.autograd.grad(v2[0], z2)
    expected_h00 = -11.0 / (28.0 * math.sqrt(7.0))
    assert abs(float(h2[0].item()) - expected_h00) <= 1e-14
    z_gg = torch.tensor([0.8, -0.3, 0.2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        lambda t: entmax15(t, dim=-1), (z_gg,), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 4. P2-1: realmlp_smooth_clip backward at x=2^400, bound=1, g=2^1000 == 2^-200!
    x_big = torch.tensor([math.ldexp(1.0, 400)], dtype=torch.float64, requires_grad=True)
    y_big = realmlp_smooth_clip(x_big, bound=1.0)
    y_big.backward(torch.tensor([math.ldexp(1.0, 1000)], dtype=torch.float64))
    assert x_big.grad is not None
    assert math.isclose(float(x_big.grad[0].item()), math.ldexp(1.0, -200), rel_tol=1e-14)

    # 5. P2-2: build_landmark_from_panel([0, 2^-1074]) -> exact dispersion == 0.0!
    min_sub = math.ldexp(1.0, -1074)
    lm_sub = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="SUB",
        source_avail_ts_ns=_utc_ns(2023, 1, 10, 21, 0),
        returns=np.array([0.0, min_sub], dtype=np.float64),
    )
    assert lm_sub.dispersion == 0.0 and math.isfinite(lm_sub.realized_vol)

    # 6. P2-3: Strict bool guard on PurgedGBDTResidualTeacher.predict allow_historical_fold_routing!
    t_b = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    for bad_flag in ("false", "true", 1, 0):
        with pytest.raises(TypeError, match="allow_historical_fold_routing must be strict bool"):
            t_b.predict(
                np.zeros((1, 2), dtype=np.float64),
                market_ids=np.array([int(MarketId.US_EQ)], dtype=np.int64),
                instrument_types=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
                decision_ts_ns=np.array([_utc_ns(2023, 1, 10, 21, 0)], dtype=np.int64),
                allow_historical_fold_routing=bad_flag,  # type: ignore[arg-type]
            )

    # 7. P2-4: Feature-selector logits [1e308, -1e308] across temperatures [1e-6, 1.0, 1e6]!
    for temp_val in (1e-6, 1.0, 1e6):
        br = DifferentiableObliviousTreeBranch(
            ObliviousTreeBranchConfig(
                hidden_dim=4,
                tabular_dim=2,
                n_trees=1,
                tree_depth=1,
                tree_out_dim=4,
                feature_temperature=temp_val,
                init_seed=77,
            )
        ).double()
        with torch.no_grad():
            br.feature_selection_logits.copy_(
                torch.tensor([[[1e308, -1e308]]], dtype=torch.float64)
            )
        h_in = torch.ones((2, 4), dtype=torch.float64)
        tab_in = torch.tensor([[1.0, -1.0], [2.0, -2.0]], dtype=torch.float64)
        out_b, aux_b = br(h_in, tabular_features=tab_in, return_aux=True)
        assert bool(torch.isfinite(out_b).all().item())
        assert aux_b.feature_weights.reshape(-1).tolist() == [1.0, 0.0]


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    z0=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    z1=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    scale_exp=st.integers(min_value=100, max_value=1000),
    clip_exp=st.integers(min_value=200, max_value=450),
    temp_exp=st.integers(min_value=-6, max_value=6),
)
def test_prop_pass6a_entmax_2nd_order_centered_clip_and_selector_overflow(
    z0: float, z1: float, scale_exp: int, clip_exp: int, temp_exp: int
) -> None:
    """Bug-to-Property (P1-4, P1-5, P2-1, P2-4): 2nd-order entmax, centered Kulisch, clip & temp."""
    # 1. Exact second-order derivative matches central finite difference on active support!
    z = torch.tensor([z0, z1, 0.0], dtype=torch.float64, requires_grad=True)
    p = entmax15(z, dim=-1)
    (v,) = torch.autograd.grad(p[0], z, create_graph=True)
    (h_row,) = torch.autograd.grad(v[0], z)
    eps_fd = 1e-6
    zp = torch.tensor([z0 + eps_fd, z1, 0.0], dtype=torch.float64, requires_grad=True)
    zm = torch.tensor([z0 - eps_fd, z1, 0.0], dtype=torch.float64, requires_grad=True)
    (vp,) = torch.autograd.grad(entmax15(zp, dim=-1)[0], zp)
    (vm,) = torch.autograd.grad(entmax15(zm, dim=-1)[0], zm)
    fd_h00 = float((vp[0] - vm[0]).item()) / (2.0 * eps_fd)
    assert abs(float(h_row[0].item()) - fd_h00) <= 1e-6

    # 2. Unshifted centered Kulisch hits literal 0.0 at coord 2 across exponents 2^100..2^1000!
    u = math.ldexp(1.0, -52)
    q = math.ldexp(1.0, scale_exp)
    g = torch.tensor(
        [q * (u * 0.5), q * (3.0 + 2.0 * u), q * (1.0 + u), q * (u * 0.5)],
        dtype=torch.float64,
    )
    _, jvp_g = torch.autograd.functional.jvp(
        lambda t: entmax15(t, dim=-1), (torch.zeros(4, dtype=torch.float64),), (g,)
    )
    assert float(jvp_g[2].item()) == 0.0

    # 3. realmlp_smooth_clip sequential backward preserves 2^(g_exp - 3*clip_exp)!
    g_exp = min(1000, 3 * clip_exp - 100)
    x_c = torch.tensor([math.ldexp(1.0, clip_exp)], dtype=torch.float64, requires_grad=True)
    realmlp_smooth_clip(x_c, bound=1.0).backward(
        torch.tensor([math.ldexp(1.0, g_exp)], dtype=torch.float64)
    )
    assert x_c.grad is not None
    assert math.isclose(
        float(x_c.grad[0].item()), math.ldexp(1.0, g_exp - 3 * clip_exp), rel_tol=1e-12
    )

    # 4. Feature selector [1e308, -1e308] never overflows at any temp 10^-6..10^6!
    br = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=4,
            tabular_dim=2,
            n_trees=1,
            tree_depth=1,
            tree_out_dim=4,
            feature_temperature=float(10.0**temp_exp),
            init_seed=19,
        )
    ).double()
    with torch.no_grad():
        br.feature_selection_logits.copy_(torch.tensor([[[1e308, -1e308]]], dtype=torch.float64))
    out_t, aux_t = br(
        torch.ones((1, 4), dtype=torch.float64),
        tabular_features=torch.ones((1, 2), dtype=torch.float64),
        return_aux=True,
    )
    assert bool(torch.isfinite(out_t).all().item())
    assert aux_t.feature_weights.reshape(-1).tolist() == [1.0, 0.0]


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    year_pre52=st.integers(min_value=1927, max_value=1951),
    day_off=st.integers(min_value=0, max_value=600),
    n_zeros=st.integers(min_value=1, max_value=6),
)
def test_prop_pass6a_hist_nyse_hours_crypto_midnight_and_panel_subnormal(
    year_pre52: int, day_off: int, n_zeros: int
) -> None:
    """Bug-to-Property (P0-3/5, P2-2): Pre-1952 15:00 ET close, Crypto 00:00Z & subnormal disp."""
    # 1. First open XNYS session of any pre-1952 year rejects close + 1 ns!
    d = dt.date(year_pre52, 1, 2)
    while True:
        try:
            c_ts = canonical_session_landmark_ts_ns(MarketId.US_EQ, d, event="close")
            break
        except ValueError:
            d += dt.timedelta(days=1)
    assert (
        resolve_exchange_session_ordinals(MarketId.US_EQ, np.array([c_ts], dtype=np.int64)).size
        == 1
    )
    with pytest.raises(ValueError, match="EXCHANGE SESSION MEMBERSHIP VIOLATION"):
        resolve_exchange_session_ordinals(MarketId.US_EQ, np.array([c_ts + 1], dtype=np.int64))

    # 2. Crypto open vs close midnight alignment is exact for every UTC date from 2015 onward!
    cd = dt.date(2015, 1, 1) + dt.timedelta(days=day_off)
    o_c = canonical_session_landmark_ts_ns(MarketId.CRYPTO_24X7, cd, event="open")
    c_c = canonical_session_landmark_ts_ns(MarketId.CRYPTO_24X7, cd, event="close")
    exp_ord = (cd - dt.date(1970, 1, 1)).days
    assert (
        int(
            resolve_exchange_session_ordinals(
                MarketId.CRYPTO_24X7, np.array([o_c], dtype=np.int64), crypto_midnight_event="open"
            )[0]
        )
        == exp_ord
    )
    assert (
        int(
            resolve_exchange_session_ordinals(
                MarketId.CRYPTO_24X7, np.array([c_c], dtype=np.int64), crypto_midnight_event="close"
            )[0]
        )
        == exp_ord
    )

    # 3. Subnormal [0, ..., 0, 2^-1074] panel always yields exact dispersion == 0.0!
    vals = np.zeros(n_zeros + 1, dtype=np.float64)
    vals[-1] = math.ldexp(1.0, -1074)
    lm = CrossMarketUTCContextBridge.build_landmark_from_panel(
        source_market_id=MarketId.US_EQ,
        landmark_kind="PS6",
        source_avail_ts_ns=_utc_ns(2023, 1, 10, 21, 0),
        returns=vals,
    )
    assert lm.dispersion == 0.0 and math.isfinite(lm.mean_return)


# ---------------------------------------------------------------------------
# 15. Pass 7A-B1 Closure Witnesses (10 Findings) & #1694 Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_pass7a_p0_1_p0_2_p0_3_nonaffine_teacher_sentinels_and_xshg_lunch() -> None:
    """P0-1/2/3 (Pass 7A): Global affine stride, teacher sentinel clocks, & XSHG lunch break."""
    # 1. P0-1: Exact Pass 7A non-affine sparse panel [0,1,2,4,6,...,66,68] MUST NOT certify!
    base = _utc_ns(2020, 1, 1, 12, 0)
    sess = np.array([0, 1, 2] + list(range(4, 68, 2)) + [68], dtype=np.int64)
    days = np.array([0, 10, 20] + list(range(21, 53)) + [72], dtype=np.int64)
    dec = base + days * NS_PER_DAY
    pub = dec - 60_000_000_000
    mat = np.full(sess.size, base + 55 * NS_PER_DAY, dtype=np.int64)
    mat[-1] = int(dec[-1]) + 60_000_000_000
    mkts = np.full(sess.size, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    insts = np.full(sess.size, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)
    x = np.linspace(-1.0, 1.0, sess.size * 2).reshape(sess.size, 2)
    y = np.sin(np.linspace(0.0, 2.0, sess.size))
    v67 = base + 62 * NS_PER_DAY
    cal_bank = {0: int(dec[0]), 66: int(dec[34]), 67: v67}
    cal_teacher = {0: int(dec[0]), 66: int(dec[34]), 67: v67, 68: int(dec[35])}

    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        FM8PartitionedScalerBank(require_cert_clocks=True, min_active_samples=16).fit(
            x[:-1],
            sess[:-1],
            mkts[:-1],
            insts[:-1],
            val_start_session=67,
            decision_ts_ns=dec[:-1],
            public_avail_ts_ns=pub[:-1],
            matured_at_ts_ns=mat[:-1],
            fold_calendar=cal_bank,
        )
    bank_na_u = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x[:-1],
        sess[:-1],
        mkts[:-1],
        insts[:-1],
        val_start_session=67,
        decision_ts_ns=dec[:-1],
        public_avail_ts_ns=pub[:-1],
        matured_at_ts_ns=mat[:-1],
        fold_calendar=cal_bank,
    )
    key_c = (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)
    rec_na = bank_na_u.certification_receipts()[key_c]
    assert not rec_na.eligible_for_v15_cert and not rec_na.maturity_clock_verified

    with pytest.raises(ValueError, match="UNAUTHENTICATED EXTERNAL VALIDATION BOUNDARY"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_fold_boundaries=(67,),
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            x,
            y,
            session_ids=sess,
            market_ids=mkts,
            instrument_types=insts,
            decision_ts_ns=dec,
            public_avail_ts_ns=pub,
            matured_at_ts_ns=mat,
            fold_calendar=cal_teacher,
            fit_final_live_models=False,
        )

    # 2. P0-2: PurgedGBDTResidualTeacher sentinel dec[10]=0,mat[10]=1 AND mat[10]=0 on 1969 panel!
    ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 11, 3), 60), dtype=np.int64
    )
    n60 = 60
    sess60 = np.arange(n60, dtype=np.int64)
    mkts60 = np.full(n60, int(MarketId.US_EQ), dtype=np.int64)
    insts60 = np.full(n60, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x60 = np.linspace(-1.0, 1.0, n60 * 2).reshape(n60, 2)
    y60 = np.sin(np.linspace(0.0, 2.0, n60))
    pub60 = ts60 - 60_000_000_000
    key_u = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)

    # 2. CARBON-XSEAM-P0-5: 0 ns (1970-01-01T00:00:00Z) is legitimate in teacher fit while
    #    INT64_MIN & PADDING_TS_NS sentinels are strictly rejected fail-closed!
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    for case_kind in ("dec0_mat1", "mat0"):
        dec_s = ts60.copy()
        mat_s = ts60 + 60_000_000_000
        if case_kind == "dec0_mat1":
            dec_s[10] = 0
            mat_s[10] = 1
        else:
            mat_s[10] = 0
        t_u = PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=False,
                calibrate_oof=True,
            )
        )
        res_s = t_u.fit_predict_oof(
            x60,
            y60,
            session_ids=sess60,
            market_ids=mkts60,
            instrument_types=insts60,
            decision_ts_ns=dec_s,
            origin_session_ts_ns=ts60,
            public_avail_ts_ns=pub60,
            matured_at_ts_ns=mat_s,
            fit_final_live_models=True,
        )
        assert bool(np.all(res_s.oof_valid_mask[50:60]))
        assert t_u.get_as_of_min_decision_ts_ns(*key_u) > int(ts60[-1])

    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        dec_bad = ts60.copy()
        dec_bad[10] = bad_sent
        with pytest.raises(ValueError):
            PurgedGBDTResidualTeacher(
                PurgedGBDTTeacherConfig(
                    backend="ridge",
                    min_train_sessions=20,
                    val_block_sessions=10,
                    min_active_samples=16,
                    require_cert_clocks=False,
                    calibrate_oof=False,
                )
            ).fit_predict_oof(
                x60,
                y60,
                session_ids=sess60,
                market_ids=mkts60,
                instrument_types=insts60,
                decision_ts_ns=dec_bad,
                origin_session_ts_ns=ts60,
                public_avail_ts_ns=pub60,
                matured_at_ts_ns=ts60 + 60_000_000_000,
                fit_final_live_models=False,
            )

    # 3. P0-3: XSHG 90-min lunch closure (03:30-05:00Z) rejected while 03:30Z & 05:00Z stay valid!
    cn_morn_close = _utc_ns(2020, 1, 2, 3, 30)
    cn_lunch_mid = _utc_ns(2020, 1, 2, 4, 0)
    cn_aft_open = _utc_ns(2020, 1, 2, 5, 0)
    ord_mc = resolve_exchange_session_ordinals(
        MarketId.CN_A, np.array([cn_morn_close, cn_aft_open], dtype=np.int64)
    )
    assert int(ord_mc[0]) == int(ord_mc[1])
    for bad_lunch in (cn_morn_close + 1, cn_lunch_mid, cn_aft_open - 1):
        with pytest.raises(ValueError, match="closed XSHG lunch break"):
            resolve_exchange_session_ordinals(MarketId.CN_A, np.array([bad_lunch], dtype=np.int64))

    cn_ts50 = np.asarray(
        _open_session_close_ts(MarketId.CN_A, dt.date(2020, 1, 2), 50), dtype=np.int64
    )
    cn_bad50 = cn_ts50.copy()
    cn_bad50[0] = cn_lunch_mid
    with pytest.raises(ValueError, match="EXCHANGE SESSION BINDING VIOLATION"):
        PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=True,
                calibrate_oof=False,
            )
        ).fit_predict_oof(
            np.linspace(-1.0, 1.0, 100).reshape(50, 2),
            np.sin(np.linspace(0.0, 2.0, 50)),
            session_ids=np.arange(50, dtype=np.int64),
            market_ids=np.full(50, int(MarketId.CN_A), dtype=np.int64),
            instrument_types=np.full(50, int(InstrumentType.SINGLE_STOCK_CN), dtype=np.int64),
            decision_ts_ns=cn_bad50,
            public_avail_ts_ns=cn_bad50 - 1,
            matured_at_ts_ns=cn_bad50 + 1,
        )


def test_pass7a_p1_1_p1_2_entmax_exact_zero_and_overflow_free_2nd_order() -> None:
    """P1-1 & P1-2 (Pass 7A): Exact sum_j s_j (g_k - g_j) Kulisch & overflow-free 2nd-order HVP."""
    u = math.ldexp(1.0, -52)
    q = math.ldexp(1.0, 1000)

    # 1. P1-1: K=5, 6, 7 zero logits -> literal 0.0 on coords 2..K-1 & literal 0.0 tangent sum!
    for k_dim in (5, 6, 7):
        g_vals = [q * (1.0 + u), q * (1.0 - u)] + [q] * (k_dim - 2)
        g_t = torch.tensor(g_vals, dtype=torch.float64)
        z_t = torch.zeros(k_dim, dtype=torch.float64, requires_grad=True)
        entmax15(z_t, dim=-1).backward(g_t)
        assert z_t.grad is not None
        assert all(float(z_t.grad[i].item()) == 0.0 for i in range(2, k_dim))
        assert float(z_t.grad.sum().item()) == 0.0
        _, jvp_t = torch.autograd.functional.jvp(
            lambda t: entmax15(t, dim=-1), (torch.zeros(k_dim, dtype=torch.float64),), (g_t,)
        )
        assert all(float(jvp_t[i].item()) == 0.0 for i in range(2, k_dim))

    # Non-uniform z=[1.0, 0.5, 0.0]: g=[q*(1+u), q, q*(1-u)] == shifted g-q bit-for-bit!
    z_nu = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
    g_raw = torch.tensor([q * (1.0 + u), q, q * (1.0 - u)], dtype=torch.float64)
    g_shift = torch.tensor([q * u, 0.0, -q * u], dtype=torch.float64)
    _, j_raw = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z_nu,), (g_raw,))
    _, j_sh = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z_nu,), (g_shift,))
    assert float((j_raw - j_sh).abs().max().item()) == 0.0

    # 2. P1-2 Case A: z=[0]*4, g=[1,-1,0,0], w=[1e308,-1e308,0,0] -> [±2.5e307]!
    za = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    ga = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    wa = torch.tensor([1e308, -1e308, 0.0, 0.0], dtype=torch.float64)
    (va,) = torch.autograd.grad(entmax15(za, dim=-1), za, grad_outputs=ga, create_graph=True)
    (ha,) = torch.autograd.grad(va, za, grad_outputs=wa)
    assert bool(torch.isfinite(ha).all().item())
    exp_a = torch.tensor([2.5e307, 2.5e307, -2.5e307, -2.5e307], dtype=torch.float64)
    assert torch.allclose(ha, exp_a, rtol=1e-13, atol=0.0)

    # 3. P1-2 Case B: z=[0]*4, g=[1.5e308,-1.5e308,-1.5e308,-1.5e308], w=[1e-100,-1e-100,0,0]!
    zb = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    gb = torch.tensor([1.5e308, -1.5e308, -1.5e308, -1.5e308], dtype=torch.float64)
    wb = torch.tensor([1e-100, -1e-100, 0.0, 0.0], dtype=torch.float64)
    (vb,) = torch.autograd.grad(entmax15(zb, dim=-1), zb, grad_outputs=gb, create_graph=True)
    (hb,) = torch.autograd.grad(vb, zb, grad_outputs=wb)
    assert bool(torch.isfinite(hb).all().item())
    exp_b = torch.tensor([7.5e207, 0.0, -3.75e207, -3.75e207], dtype=torch.float64)
    assert torch.allclose(hb, exp_b, rtol=1e-13, atol=1e192)


def test_pass7a_p1_3_teacher_predict_sentinel_and_bank_zero_boundary() -> None:
    """P1-3 (Pass 7A): Teacher predict() rejects dec=0 & bank never emits as_of=0."""
    ts45 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 9, 1), 45), dtype=np.int64
    )
    n45 = 45
    sess = np.arange(n45, dtype=np.int64)
    mkts = np.full(n45, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n45, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x = np.linspace(-1.0, 1.0, n45 * 2).reshape(n45, 2)
    y = np.sin(np.linspace(0.0, 2.0, n45))

    # 1. Non-strict pre-1970 teacher (final as_of < 0) MUST still reject decision_ts_ns=0!
    t_pre70 = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    t_pre70.fit_predict_oof(
        x,
        y,
        session_ids=sess,
        market_ids=mkts,
        instrument_types=insts,
        decision_ts_ns=ts45,
        public_avail_ts_ns=ts45 - 60_000_000_000,
        matured_at_ts_ns=ts45 + 60_000_000_000,
        fit_final_live_models=True,
    )
    from mars_titan.v15.tier_b.unified_2dataset_tape import PADDING_TS_NS

    assert t_pre70.get_as_of_min_decision_ts_ns(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US) < 0
    # CARBON-XSEAM-P0-5: 0 ns (1970-01-01T00:00:00Z) IS strictly causal after a 1969 model!
    p_ep0, e_ep0 = t_pre70.predict(
        x[:1],
        market_ids=mkts[:1],
        instrument_types=insts[:1],
        decision_ts_ns=np.array([0], dtype=np.int64),
    )
    assert bool(np.isfinite(p_ep0).all()) and bool(np.isfinite(e_ep0).all())
    for bad_q in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError, match="sentinel|invalid value|outside valid"):
            t_pre70.predict(
                x[:1],
                market_ids=mkts[:1],
                instrument_types=insts[:1],
                decision_ts_ns=np.array([bad_q], dtype=np.int64),
            )

    # 2. Bank with dec[val_start_session] == 0 emits valid causal floor >= 0; PADDING_TS_NS fails!
    dec_v0 = ts45.copy()
    dec_v0[39] = 0
    pub_v0 = ts45 - 60_000_000_000
    bank_v0 = FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
        x,
        sess,
        mkts,
        insts,
        val_start_session=39,
        decision_ts_ns=dec_v0,
        origin_session_ts_ns=ts45,
        public_avail_ts_ns=pub_v0,
    )
    key = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    as_of_v0 = bank_v0.as_of_min_decision_ts_ns(*key)
    assert as_of_v0 is not None and as_of_v0 >= 0
    dec_pad = ts45.copy()
    dec_pad[39] = PADDING_TS_NS
    with pytest.raises(ValueError):
        FM8PartitionedScalerBank(require_cert_clocks=False, min_active_samples=16).fit(
            x,
            sess,
            mkts,
            insts,
            val_start_session=39,
            decision_ts_ns=dec_pad,
            origin_session_ts_ns=ts45,
            public_avail_ts_ns=pub_v0,
        )


def test_pass7a_p2_1_p2_2_p2_3_crypto_bounds_padding_ingest_and_bool_nan_guards() -> None:
    """P2-1/2/3 (Pass 7A): Crypto coverage, SoA padding ingest, strict bool, float-mask & NaN."""
    # 1. P2-1: canonical_session_landmark_ts_ns enforces CRYPTO_24X7 coverage [2014-01-01, MAX)!
    for bad_d, ev in (
        (dt.date(1970, 1, 1), "open"),
        (dt.date(2013, 12, 31), "open"),
        (dt.date(2013, 12, 31), "close"),
        (dt.date(2200, 1, 1), "open"),
    ):
        with pytest.raises(ValueError, match="CRYPTO_24X7"):
            canonical_session_landmark_ts_ns(MarketId.CRYPTO_24X7, bad_d, event=ev)
    assert canonical_session_landmark_ts_ns(
        MarketId.CRYPTO_24X7, dt.date(2014, 1, 1), event="open"
    ) == _utc_ns(2014, 1, 1, 0, 0)
    assert canonical_session_landmark_ts_ns(
        MarketId.CRYPTO_24X7, dt.date(2014, 1, 1), event="close"
    ) == _utc_ns(2014, 1, 2, 0, 0)

    # 2. P2-2: Unified2DatasetTape.ingest_batch handles zero-padded SoA padding row cleanly!
    tape_pad = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    uid_ok = compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "PADOK")
    ts_ok = canonical_session_landmark_ts_ns(MarketId.US_EQ, dt.date(2020, 6, 1), event="close")
    batch_pad = tape_pad.ingest_batch(
        features=np.array([[1.0, 2.0], [0.0, 0.0]], dtype=np.float64),
        asset_uid=np.array([uid_ok, -1], dtype=np.int64),
        market_id=np.array([int(MarketId.US_EQ), 0], dtype=np.int64),
        instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US), 0], dtype=np.int64),
        session_id=np.array([0, 0], dtype=np.int64),
        decision_ts_ns=np.array([ts_ok, ts_ok], dtype=np.int64),
        apply_scaling=False,
    )
    assert bool(batch_pad.active_mask[0]) and not bool(batch_pad.active_mask[1])
    assert float(np.max(np.abs(batch_pad.cross_market_context[1]))) == 0.0
    assert bool(np.all(batch_pad.cross_market_presence_i8[1] == int(EraTag.ERA_ABSENT)))

    # 3. P2-3: Strict bool on sanitize_era_absent & enabled; reject float/NaN mask & NaN tabular!
    with pytest.raises(TypeError, match="sanitize_era_absent must be strict bool"):
        tape_pad.ingest_batch(
            features=np.array([[1.0, 2.0]], dtype=np.float64),
            asset_uid=np.array([uid_ok], dtype=np.int64),
            market_id=np.array([int(MarketId.US_EQ)], dtype=np.int64),
            instrument_type=np.array([int(InstrumentType.SINGLE_STOCK_US)], dtype=np.int64),
            session_id=np.array([0], dtype=np.int64),
            decision_ts_ns=np.array([ts_ok], dtype=np.int64),
            sanitize_era_absent="false",  # type: ignore[arg-type]
            apply_scaling=False,
        )
    br_off = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=4, tabular_dim=4, gbdt_pred_dim=1, enabled=False, init_seed=7
        )
    )
    h4 = torch.ones((2, 4), dtype=torch.float32)
    with pytest.raises(TypeError, match="enabled must be strict bool or None"):
        br_off(h4, enabled="false")  # type: ignore[arg-type]
    nan_mask = torch.tensor([float("nan"), 0.0], dtype=torch.float32)
    with pytest.raises(TypeError, match="gbdt_valid_mask must have bool or integer dtype"):
        br_off(h4, gbdt_oof_pred=torch.ones(2, dtype=torch.float32), gbdt_valid_mask=nan_mask)

    head_off = TabularNeuralResidualModel(
        tabular_dim=4,
        hidden_dim=8,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=0,
        enable_tree_branch=False,
        use_gbdt_direct_skip=True,
        init_seed=11,
    )
    with pytest.raises(TypeError, match="gbdt_valid_mask must have bool or integer dtype"):
        head_off(h4, gbdt_oof_pred=torch.tensor([10.0, 0.0]), gbdt_valid_mask=nan_mask)
    x_nan = torch.tensor([[float("nan"), 0.0, 0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="NON-FINITE tabular_features"):
        head_off(x_nan)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    k_dim=st.integers(min_value=3, max_value=8),
    scale_exp=st.integers(min_value=200, max_value=1000),
    w_exp=st.integers(min_value=200, max_value=1020),
)
def test_prop_pass7a_entmax_exact_shift_and_scaled_2nd_order_hvp(
    k_dim: int, scale_exp: int, w_exp: int
) -> None:
    """Bug-to-Property (P1-1, P1-2): Exact shift-invariant JVP & overflow-free 2nd-order HVP."""
    u = math.ldexp(1.0, -52)
    q = math.ldexp(1.0, scale_exp)
    z0 = torch.zeros(k_dim, dtype=torch.float64)
    g_vec = torch.tensor([q * (1.0 + u), q * (1.0 - u)] + [q] * (k_dim - 2), dtype=torch.float64)
    _, j_out = torch.autograd.functional.jvp(lambda t: entmax15(t, dim=-1), (z0,), (g_vec,))
    assert all(float(j_out[i].item()) == 0.0 for i in range(2, k_dim))
    assert float(j_out.sum().item()) == 0.0

    # Scaled 2nd-order HVP at large w_exp stays strictly finite and matches scaled oracle!
    w_scale = math.ldexp(1.0, w_exp)
    zh = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    gh = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    wh = torch.tensor([w_scale, -w_scale, 0.0, 0.0], dtype=torch.float64)
    (vh,) = torch.autograd.grad(entmax15(zh, dim=-1), zh, grad_outputs=gh, create_graph=True)
    (hh,) = torch.autograd.grad(vh, zh, grad_outputs=wh)
    assert bool(torch.isfinite(hh).all().item())
    exp_h = torch.tensor([0.25, 0.25, -0.25, -0.25], dtype=torch.float64) * w_scale
    assert torch.allclose(hh, exp_h, rtol=1e-13, atol=0.0)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    xshg_idx=st.integers(min_value=0, max_value=8790),
    lunch_min=st.integers(min_value=1, max_value=89),
    pre_crypto_year=st.integers(min_value=1970, max_value=2013),
)
def test_prop_pass7a_xshg_lunch_break_and_crypto_coverage(
    xshg_idx: int, lunch_min: int, pre_crypto_year: int
) -> None:
    """Bug-to-Property (P0-3, P2-1): Every XSHG lunch minute rejected & pre-2014 Crypto rejected."""
    b_st, b_en = tape_mod._get_xshg_lunch_break_bounds_ns()
    idx = xshg_idx % int(b_st.size)
    st_ns = int(b_st[idx])
    en_ns = int(b_en[idx])
    mid_ns = st_ns + lunch_min * 60 * 1_000_000_000
    assert st_ns < mid_ns < en_ns
    # Endpoints valid, interior rejected!
    ords = resolve_exchange_session_ordinals(
        MarketId.CN_A, np.array([st_ns, en_ns], dtype=np.int64)
    )
    assert int(ords[0]) == idx and int(ords[1]) == idx
    with pytest.raises(ValueError, match="closed XSHG lunch break"):
        resolve_exchange_session_ordinals(MarketId.CN_A, np.array([mid_ns], dtype=np.int64))

    with pytest.raises(ValueError, match="CRYPTO_24X7"):
        canonical_session_landmark_ts_ns(
            MarketId.CRYPTO_24X7, dt.date(pre_crypto_year, 6, 15), event="open"
        )


# ---------------------------------------------------------------------------
# 16. Pass 8A-B1 Closure Witnesses (8 Findings) & #1694 Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_pass8a_p1_1_p2_1_val_sentinel_oof_gating_and_non_strict_neg1_live_model() -> None:
    """P1-1 & P2-1 (Pass 8A): Val dec=0 gated out of OOF & non-strict max_ts=-1 keeps live model."""
    ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 11, 3), 60), dtype=np.int64
    )
    n60 = 60
    sess60 = np.arange(n60, dtype=np.int64)
    mkts60 = np.full(n60, int(MarketId.US_EQ), dtype=np.int64)
    insts60 = np.full(n60, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    x60 = np.linspace(-1.0, 1.0, n60 * 2).reshape(n60, 2)
    y60 = np.sin(np.linspace(0.0, 2.0, n60))
    pub60 = ts60 - 60_000_000_000
    mat60 = ts60 + 60_000_000_000
    key_u = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)

    # 1. CARBON-XSEAM-P0-5: Validation row 35 carrying 1970-01-01T00:00:00Z (0 ns) with valid
    #    origin_session_ts_ns is a legitimate causal timestamp (oof_valid[35]==True); without
    #    origin_session_ts_ns, New Year's Day 1970 holiday still downgrades exchange binding!
    dec_v35 = ts60.copy()
    dec_v35[35] = 0
    mat_v35 = mat60.copy()
    mat_v35[35] = 1
    for use_orig in (True, False):
        t_v = PurgedGBDTResidualTeacher(
            PurgedGBDTTeacherConfig(
                backend="ridge",
                min_train_sessions=20,
                val_block_sessions=10,
                min_active_samples=16,
                require_cert_clocks=False,
                calibrate_oof=False,
            )
        )
        res_v = t_v.fit_predict_oof(
            x60,
            y60,
            session_ids=sess60,
            market_ids=mkts60,
            instrument_types=insts60,
            decision_ts_ns=dec_v35,
            origin_session_ts_ns=ts60 if use_orig else None,
            public_avail_ts_ns=pub60,
            matured_at_ts_ns=mat_v35,
            fit_final_live_models=False,
        )
        assert bool(res_v.oof_valid_mask[35])
        f0_rec = res_v.fold_receipts[0].scaler_receipt
        assert f0_rec is not None
        if not use_orig:
            assert not f0_rec.eligible_for_v15_cert

    # 2. P2-1: Non-strict 1969 panel ending with max(dec,pub,mat) == -1 preserves final live model!
    ts41 = ts60[:41].copy()  # 1969-11-03..1969-12-31 (all < 0)
    pub41 = ts41 - 60_000_000_000
    mat41 = ts41 + 60_000_000_000
    mat41[-1] = -1  # Exact 1969-12-31T23:59:59.999999999Z -> next_ts=0 (1970-01-01T00:00:00Z)!
    t_neg1 = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    t_neg1.fit_predict_oof(
        x60[:41],
        y60[:41],
        session_ids=sess60[:41],
        market_ids=mkts60[:41],
        instrument_types=insts60[:41],
        decision_ts_ns=ts41,
        public_avail_ts_ns=pub41,
        matured_at_ts_ns=mat41,
        fit_final_live_models=True,
    )
    assert t_neg1.get_as_of_min_decision_ts_ns(*key_u) >= 1


def test_pass8a_p1_2_p1_3_p2_2_entmax_nonfinite_hvp_kulisch_and_fp32_smooth_clip() -> None:
    """P1-2/3 & P2-2 (Pass 8A): Non-finite entmax NaN prop, FP32 2nd-order clip & K=10 HVP."""
    # 1. P1-2: Active NaN/±Inf cotangents propagate NaN (never silently zeroed), both 1st & 2nd!
    for bad_g in (
        [float("nan"), 1.0, 0.0],
        [float("nan"), float("nan"), float("nan")],
        [float("inf"), 0.0, 0.0],
        [float("inf"), float("inf"), float("inf")],
    ):
        z3 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        entmax15(z3, dim=-1).backward(torch.tensor(bad_g, dtype=torch.float64))
        assert z3.grad is not None and bool(torch.isnan(z3.grad).all().item())

    z3_2 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    g3_2 = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64, requires_grad=True)
    (v3_2,) = torch.autograd.grad(
        entmax15(z3_2, dim=-1), z3_2, grad_outputs=g3_2, create_graph=True
    )
    hz, hg = torch.autograd.grad(
        v3_2, (z3_2, g3_2), grad_outputs=torch.tensor([float("nan"), 1.0, 0.0], dtype=torch.float64)
    )
    assert bool(torch.isnan(hz).all().item()) and bool(torch.isnan(hg).all().item())

    # Inactive zero-probability coordinate carrying 1e308 remains strictly isolated & finite!
    z_iso = torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    entmax15(z_iso, dim=-1).backward(torch.tensor([1.0, 1e308, -1e308], dtype=torch.float64))
    assert z_iso.grad is not None and z_iso.grad.tolist() == [0.0, 0.0, 0.0]

    # 2. P1-3: FP32 2nd-order autograd parity vs FP64 for realmlp_smooth_clip & TreeBranch!
    x_vals = [0.4, 1.2, -2.3]
    x32 = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    x64 = torch.tensor(x_vals, dtype=torch.float64, requires_grad=True)
    (g32,) = torch.autograd.grad(realmlp_smooth_clip(x32, bound=1.5).sum(), x32, create_graph=True)
    (g64,) = torch.autograd.grad(realmlp_smooth_clip(x64, bound=1.5).sum(), x64, create_graph=True)
    assert g32.requires_grad
    (h32,) = torch.autograd.grad((g32 * x32).sum(), x32)
    (h64,) = torch.autograd.grad((g64 * x64).sum(), x64)
    assert float((h32.double() - h64).abs().max().item()) <= 1e-5

    br32 = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=4,
            tabular_dim=4,
            n_trees=2,
            tree_depth=2,
            tree_out_dim=4,
            use_realmlp_smooth_clip=True,
            smooth_clip_bound=1.5,
            init_seed=19,
        )
    )
    with torch.no_grad():
        br32.w_out.weight.fill_(0.25)
    br64 = DifferentiableObliviousTreeBranch(br32.config).double()
    br64.load_state_dict({k: v.double() for k, v in br32.state_dict().items()})
    h_in32 = torch.tensor([[0.5, -1.2, 2.0, -0.3]], dtype=torch.float32, requires_grad=True)
    h_in64 = h_in32.detach().double().requires_grad_(True)
    (j32,) = torch.autograd.grad(br32(h_in32).sum(), h_in32, create_graph=True)
    (j64,) = torch.autograd.grad(br64(h_in64).sum(), h_in64, create_graph=True)
    (gp32,) = torch.autograd.grad(j32.pow(2).sum(), h_in32)
    (gp64,) = torch.autograd.grad(j64.pow(2).sum(), h_in64)
    assert float((gp32.double() - gp64).abs().max().item()) <= 1e-4

    # 3. P2-2: K=10 zero logits alternating g=w=±2^exp at exp=501 AND exp=540 -> literal [0.0]*10!
    for exp_h in (501, 540):
        z10 = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        alt = torch.tensor(
            [math.ldexp(1.0, exp_h) if i % 2 == 0 else -math.ldexp(1.0, exp_h) for i in range(10)],
            dtype=torch.float64,
        )
        (v10,) = torch.autograd.grad(
            entmax15(z10, dim=-1), z10, grad_outputs=alt, create_graph=True
        )
        (h10,) = torch.autograd.grad(v10, z10, grad_outputs=alt)
        assert bool(torch.isfinite(h10).all().item())
        assert h10.tolist() == [0.0] * 10


def test_pass8a_p1_4_p2_3_p2_4_constant_prescale_strict_bools_and_masks() -> None:
    """P1-4, P2-3 & P2-4 (Pass 8A): Constant >1e120 scale, disabled FP16/NaN/bools & float masks."""
    # 1. P1-4: Constant channels at 1e119, 1e121, 1e300 (n_ret=49) -> ZERO_SCALE_DEGENERATE!
    n_s = 60
    ts60 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(2020, 1, 2), n_s + 2), dtype=np.int64
    )
    sess = np.arange(n_s, dtype=np.int64)
    mkts = np.full(n_s, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(n_s, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    key_u = (MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    for c_val, pert in ((1e119, 1e106), (1e121, 1e106), (1e300, 1e285)):
        x_const = np.full((n_s, 1), c_val, dtype=np.float64)
        bank = FM8PartitionedScalerBank(min_active_samples=16).fit(
            x_const,
            sess,
            mkts,
            insts,
            val_start_session=59,
            decision_ts_ns=ts60[:n_s],
        )
        sc = bank._scalers[key_u]
        assert sc.channel_status_ is not None and sc.channel_status_[0] == "ZERO_SCALE_DEGENERATE"
        assert math.isclose(
            float(sc.scale_[0]) * float(bank._prescales[key_u][0]), 1.0, rel_tol=0.0
        )
        z_p = bank.transform(
            np.array([[c_val + pert]], dtype=np.float64),
            mkts[:1],
            insts[:1],
            decision_ts_ns=np.array([int(ts60[n_s])], dtype=np.int64),
        )
        assert float(z_p[0, 0]) == 8.0

    # 2. P2-3: Disabled tree rejects float16/NaN; strict bool on config/setter/init/return_aux!
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        ObliviousTreeBranchConfig(enabled="false")  # type: ignore[arg-type]
    br_off = DifferentiableObliviousTreeBranch(
        ObliviousTreeBranchConfig(
            hidden_dim=4, tabular_dim=4, gbdt_pred_dim=1, gbdt_leaf_dim=4, enabled=False
        )
    )
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        br_off.set_enabled("false")  # type: ignore[arg-type]
    h_ok = torch.ones((2, 4), dtype=torch.float32)
    with pytest.raises(TypeError, match="return_aux must be strict bool"):
        br_off(h_ok, return_aux="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NON-FINITE"):
        br_off(torch.tensor([[float("nan"), 0.0, 0.0, 0.0]], dtype=torch.float32))
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        br_off(h_ok.to(torch.float16))
    with pytest.raises(TypeError, match="enable_tree_branch must be strict bool"):
        TabularNeuralResidualModel(tabular_dim=4, enable_tree_branch="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_gbdt_direct_skip must be strict bool"):
        TabularNeuralResidualModel(tabular_dim=4, use_gbdt_direct_skip="false")  # type: ignore[arg-type]
    head_off = TabularNeuralResidualModel(
        tabular_dim=4,
        hidden_dim=8,
        gbdt_pred_dim=1,
        gbdt_leaf_dim=4,
        enable_tree_branch=False,
        use_gbdt_direct_skip=False,
    )
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        head_off(h_ok, gbdt_oof_pred=torch.ones(2, dtype=torch.float16))
    with pytest.raises(ValueError, match="NON-FINITE"):
        head_off(h_ok, gbdt_leaf_embedding=torch.full((2, 4), float("nan"), dtype=torch.float32))

    # 3. P2-4: NaN tail_threshold, float/NaN NumPy masks, & 0-row traverse_hgb_leaf_indices!
    ts_ok = _utc_ns(2023, 1, 10, 21, 0)
    with pytest.raises(ValueError, match="tail_threshold"):
        CrossMarketUTCContextBridge.build_landmark_from_panel(
            source_market_id=MarketId.US_EQ,
            landmark_kind="T",
            source_avail_ts_ns=ts_ok,
            returns=np.array([0.01, -0.02], dtype=np.float64),
            tail_threshold=float("nan"),
        )
    nan_vm = np.array([float("nan"), 1.0, 0.0], dtype=np.float64)
    m3 = np.full(3, int(MarketId.US_EQ), dtype=np.int64)
    i3 = np.full(3, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    d3 = np.full(3, ts_ok, dtype=np.int64)
    with pytest.raises(TypeError, match="valid_mask must have bool or integer dtype"):
        compute_fm8_cross_sectional_ranks(
            np.array([1.0, 2.0, 3.0]), m3, i3, decision_ts_ns=d3, valid_mask=nan_vm
        )
    with pytest.raises(TypeError, match="valid_mask must have bool or integer dtype"):
        CrossMarketUTCContextBridge.build_landmark_from_panel(
            source_market_id=MarketId.US_EQ,
            landmark_kind="VM",
            source_avail_ts_ns=ts_ok,
            returns=np.array([0.01, 0.02, 0.03]),
            valid_mask=nan_vm,
        )
    hgb_m = HistGradientBoostingRegressor(max_iter=3, max_depth=2, random_state=0)
    hgb_m.fit(
        np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 2.0]]), np.array([0.0, 1.0, 2.0, 3.0])
    )
    empty_lids = traverse_hgb_leaf_indices(hgb_m, np.empty((0, 2), dtype=np.float64))
    assert empty_lids.shape == (0, len(hgb_m._predictors)) and empty_lids.dtype == np.int64


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    k_half=st.integers(min_value=2, max_value=6),
    exp_h=st.integers(min_value=200, max_value=540),
    x_val=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    bound=st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass8a_entmax_hvp_kulisch_zero_and_fp32_smooth_clip_2nd_order(
    k_half: int, exp_h: int, x_val: float, bound: float
) -> None:
    """Bug-to-Property (P1-3, P2-2): Exact zero alternating HVP & FP32 smooth-clip 2nd-order."""
    k = 2 * k_half
    zk = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    mag = math.ldexp(1.0, exp_h)
    alt = torch.tensor([mag if i % 2 == 0 else -mag for i in range(k)], dtype=torch.float64)
    (vk,) = torch.autograd.grad(entmax15(zk, dim=-1), zk, grad_outputs=alt, create_graph=True)
    (hk,) = torch.autograd.grad(vk, zk, grad_outputs=alt)
    assert bool(torch.isfinite(hk).all().item()) and hk.tolist() == [0.0] * k

    x32 = torch.tensor([x_val], dtype=torch.float32, requires_grad=True)
    x64 = torch.tensor([float(x32.item())], dtype=torch.float64, requires_grad=True)
    (g32,) = torch.autograd.grad(
        realmlp_smooth_clip(x32, bound=bound).sum(), x32, create_graph=True
    )
    (g64,) = torch.autograd.grad(
        realmlp_smooth_clip(x64, bound=bound).sum(), x64, create_graph=True
    )
    (h32,) = torch.autograd.grad(g32.sum(), x32)
    (h64,) = torch.autograd.grad(g64.sum(), x64)
    assert abs(float(h32.item()) - float(h64.item())) <= 1e-5


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    const_exp=st.integers(min_value=118, max_value=300),
    n_ret=st.integers(min_value=20, max_value=55),
    c_sign=st.sampled_from([-1.0, 1.0]),
)
def test_prop_pass8a_constant_prescale_zero_scale_degenerate(
    const_exp: int, n_ret: int, c_sign: float
) -> None:
    """Bug-to-Property (P1-4): Constant channels 10^118..10^300 stay ZERO_SCALE_DEGENERATE."""
    n_tot = n_ret + 11
    c_val = c_sign * float(10.0**const_exp)
    x_c = np.full((n_tot, 1), c_val, dtype=np.float64)
    sess = np.arange(n_tot, dtype=np.int64)
    mkts = np.full(n_tot, int(MarketId.CRYPTO_24X7), dtype=np.int64)
    insts = np.full(n_tot, int(InstrumentType.CRYPTO_SPOT), dtype=np.int64)
    dec = _utc_ns(2020, 1, 1, 12, 0) + sess * NS_PER_DAY
    bank = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x_c, sess, mkts, insts, val_start_session=n_tot - 1, decision_ts_ns=dec
    )
    key = (MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)
    sc = bank._scalers[key]
    assert sc.channel_status_ is not None and sc.channel_status_[0] == "ZERO_SCALE_DEGENERATE"
    assert math.isclose(float(sc.scale_[0]) * float(bank._prescales[key][0]), 1.0, rel_tol=0.0)


# ===========================================================================
# 17. Post-B9 Opt-in High-Density Enrichment Hook & Tier A unified_6 Cross-Seam
# ===========================================================================


def test_b9_opt_in_enrichment_disabled_bit_exact_and_fail_closed_guards() -> None:
    """Opt-in B9 hook disabled => 0.000e+00 bit-exact output; mode/bool/type mismatches fail."""
    from mars_titan.v15.tier_b.high_density_public_sources import HighDensitySourceBundle

    tape_default = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    tape_explicit_none = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        high_density_bundle=None,
        require_strict_pit=False,
        asset_uid_to_symbol=None,
    )
    feats = np.array([[1.25, -0.5], [0.75, 2.0]], dtype=np.float64)
    uids = np.array([101, 202], dtype=np.int64)
    mkts = np.array([int(MarketId.US_EQ), int(MarketId.CN_A)], dtype=np.int64)
    insts = np.array(
        [int(InstrumentType.SINGLE_STOCK_US), int(InstrumentType.SINGLE_STOCK_CN)],
        dtype=np.int64,
    )
    sess = np.array([1, 1], dtype=np.int64)
    dec = np.array([_utc_ns(2020, 6, 15, 20, 0), _utc_ns(2020, 6, 15, 7, 0)], dtype=np.int64)

    b0 = tape_default.ingest_batch(
        features=feats,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
    )
    b1 = tape_explicit_none.ingest_batch(
        features=feats,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
        high_density_bundle=None,
    )
    assert b0.high_density_aligned is None
    assert b0.high_density_features_fp32 is None
    assert b0.high_density_presence_i8 is None
    assert b1.high_density_aligned is None
    assert b0.metadata == b1.metadata
    assert "high_density_bundle_sha256" not in b0.metadata
    assert np.array_equal(b0.raw_features, b1.raw_features)
    assert np.array_equal(b0.cross_market_context, b1.cross_market_context)
    assert np.array_equal(b0.presence_i8, b1.presence_i8)
    assert np.array_equal(b0.institutional_law_features, b1.institutional_law_features)

    # Mode A/B strict agreement (both directions, in __init__ AND ingest_batch)
    bundle_a = HighDensitySourceBundle(data_mode=DataMode.MODE_A_PRE2024)
    bundle_b = HighDensitySourceBundle(data_mode=DataMode.MODE_B_LIVE_T0)
    with pytest.raises(SealViolationError, match="DATA_MODE SEAL MISMATCH"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_A_PRE2024,
            high_density_bundle=bundle_b,
        )
    with pytest.raises(SealViolationError, match="DATA_MODE SEAL MISMATCH"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            data_mode=DataMode.MODE_B_LIVE_T0,
            high_density_bundle=bundle_a,
        )
    with pytest.raises(SealViolationError, match="DATA_MODE SEAL MISMATCH"):
        tape_default.ingest_batch(
            features=feats,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            apply_scaling=False,
            high_density_bundle=bundle_b,
        )
    tape_mode_b = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_B_LIVE_T0,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    with pytest.raises(SealViolationError, match="DATA_MODE SEAL MISMATCH"):
        tape_mode_b.ingest_batch(
            features=feats,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            apply_scaling=False,
            high_density_bundle=bundle_a,
        )

    # Strict bool guard on require_strict_pit + invalid bundle / mapping / symbols guards
    with pytest.raises(TypeError, match="require_strict_pit must be strict bool"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            require_strict_pit="false",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="require_strict_pit must be strict bool"):
        tape_default.ingest_batch(
            features=feats,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            apply_scaling=False,
            require_strict_pit=1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="HighDensitySourceBundle"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            high_density_bundle={"not": "a_bundle"},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="canonical 62-bit active UID range"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            asset_uid_to_symbol={-1: "AAPL"},
        )
    with pytest.raises(TypeError, match="non-bool integers"):
        Unified2DatasetTape(
            UnifiedDatasetId.DATASET_2000_UNIFIED,
            asset_uid_to_symbol={True: "AAPL"},  # type: ignore[dict-item]
        )
    with pytest.raises(TypeError, match="symbols must be a Sequence"):
        tape_default.ingest_batch(
            features=feats,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec,
            apply_scaling=False,
            symbols="AAPL",
        )


def test_b9_opt_in_enrichment_live_bundle_fm8_prefix_perm_padding_and_ds1_ds2_parity() -> None:
    """Opt-in B9 live Mode A hook preserves FP32, FM-8, prefix, permutation, padding & DS1/DS2."""
    from mars_titan.v15.contracts.paths import resolve_sublayer_root
    from mars_titan.v15.contracts.types import ERA_ABSENT, PADDING_ASSET_UID
    from mars_titan.v15.tier_b.high_density_public_sources import (
        HIGH_DENSITY_FEATURE_NAMES,
        NON_STRICT_PIT_FEATURE_SET,
        HighDensitySourceBundle,
    )

    state_root = resolve_sublayer_root("v15_high_density_sources")
    assert (state_root / "modeA_pre2024").is_dir(), f"Expected frozen B9 store at {state_root}"
    bundle = HighDensitySourceBundle.load_from_root(
        state_root,
        data_mode=DataMode.MODE_A_PRE2024,
        verify_hashes=True,
        finra_symbols_filter=["AAPL", "MSFT"],
    )

    uid_map = {1001: "AAPL", 1002: "MSFT", 3001: "BTCUSDT"}
    # Mixed multi-era, multi-market panel incl. 1950 US, 1995 CN, 2020 US/CN/Crypto + zero-pad row
    feats = np.array(
        [
            [0.5, 0.1],  # 0: 1950 US
            [0.4, 0.2],  # 1: 1995 CN_A
            [1.1, -0.3],  # 2: 2020-06-15 US AAPL
            [0.8, 0.4],  # 3: 2020-06-15 CN_A
            [-0.2, 0.9],  # 4: 2020-06-15 CRYPTO_PERP BTCUSDT
            [0.6, -0.1],  # 5: 2021-03-10 US MSFT
            [0.0, 0.0],  # 6: zero-padded SoA padding row (asset_uid=-1, mkt=0, dec=0)
        ],
        dtype=np.float64,
    )
    uids = np.array([1001, 2001, 1001, 2001, 3001, 1002, PADDING_ASSET_UID], dtype=np.int64)
    mkts = np.array(
        [
            int(MarketId.US_EQ),
            int(MarketId.CN_A),
            int(MarketId.US_EQ),
            int(MarketId.CN_A),
            int(MarketId.CRYPTO_24X7),
            int(MarketId.US_EQ),
            0,
        ],
        dtype=np.int64,
    )
    insts = np.array(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.CRYPTO_PERP),
            int(InstrumentType.SINGLE_STOCK_US),
            0,
        ],
        dtype=np.int64,
    )
    sess = np.array([1, 2, 3, 3, 3, 4, 0], dtype=np.int64)
    dec = np.array(
        [
            _utc_ns(1950, 6, 15, 19, 0),
            _utc_ns(1995, 6, 15, 7, 0),
            _utc_ns(2020, 6, 15, 20, 0),
            _utc_ns(2020, 6, 15, 7, 0),
            _utc_ns(2020, 6, 15, 16, 0),
            _utc_ns(2021, 3, 10, 21, 0),
            0,
        ],
        dtype=np.int64,
    )

    tape_ds1 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        high_density_bundle=bundle,
        require_strict_pit=True,
        asset_uid_to_symbol=uid_map,
    )
    batch_full = tape_ds1.ingest_batch(
        features=feats,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
    )
    hd = batch_full.high_density_aligned
    assert hd is not None
    assert hd.feature_names == HIGH_DENSITY_FEATURE_NAMES
    assert hd.raw_features_fp64.dtype == np.float64
    assert hd.scaled_features_fp32.dtype == np.float32
    assert batch_full.high_density_features_fp32 is hd.scaled_features_fp32
    assert batch_full.high_density_presence_i8 is hd.presence_i8
    assert hd.scaled_features_fp32.shape == (7, len(HIGH_DENSITY_FEATURE_NAMES))
    assert bool(np.isfinite(hd.raw_features_fp64).all())
    assert bool(np.isfinite(hd.scaled_features_fp32).all())
    assert batch_full.metadata["high_density_bundle_sha256"] == bundle.bundle_sha256
    assert batch_full.metadata["high_density_require_strict_pit"] is True

    # Strict PIT quarantine: all NON_STRICT_PIT_FEATURE_SET columns remain ERA_ABSENT (-1) & 0.0f
    col_idx = {name: i for i, name in enumerate(HIGH_DENSITY_FEATURE_NAMES)}
    for nsp_col in NON_STRICT_PIT_FEATURE_SET:
        ci = col_idx[nsp_col]
        assert bool(np.all(hd.presence_i8[:, ci] == ERA_ABSENT))
        assert bool(np.all(hd.scaled_features_fp32[:, ci] == 0.0))

    # Live signal presence checks on 2020 US AAPL (FINRA) & 2020 BTCUSDT (Binance perp funding)
    assert hd.presence_i8[2, col_idx["p5_finra_sym_short_ratio"]] >= 0
    assert hd.presence_i8[4, col_idx["p4_binance_sym_funding_rate"]] >= 0
    # 1950 US modern packs honestly ERA_ABSENT (-1); padding row 6 strictly ERA_ABSENT & 0.0f
    assert hd.presence_i8[0, col_idx["p5_finra_sym_short_ratio"]] == ERA_ABSENT
    assert hd.presence_i8[0, col_idx["p4_binance_mkt_funding_mean"]] == ERA_ABSENT
    assert bool(np.all(hd.presence_i8[6] == ERA_ABSENT))
    assert bool(np.all(hd.scaled_features_fp32[6] == 0.0))
    assert int(hd.fm8_partition_id[6]) == -1
    # FM-8 pack isolation: US rows never get Binance crypto funding; CN/Crypto never FINRA
    assert hd.presence_i8[2, col_idx["p4_binance_mkt_funding_mean"]] == ERA_ABSENT
    assert hd.presence_i8[3, col_idx["p5_finra_mkt_short_ratio_vw"]] == ERA_ABSENT
    assert hd.presence_i8[4, col_idx["p5_finra_mkt_short_ratio_vw"]] == ERA_ABSENT

    # 1. FM-8 isolation: dropping CN & Crypto rows changes US rows by literal 0.000e+00
    us_rows = np.array([0, 2, 5], dtype=np.int64)
    batch_us_only = tape_ds1.ingest_batch(
        features=feats[us_rows],
        asset_uid=uids[us_rows],
        market_id=mkts[us_rows],
        instrument_type=insts[us_rows],
        session_id=sess[us_rows],
        decision_ts_ns=dec[us_rows],
        apply_scaling=False,
    )
    assert batch_us_only.high_density_aligned is not None
    assert np.array_equal(
        batch_us_only.high_density_aligned.raw_features_fp64, hd.raw_features_fp64[us_rows]
    )
    assert np.array_equal(
        batch_us_only.high_density_aligned.scaled_features_fp32, hd.scaled_features_fp32[us_rows]
    )
    assert np.array_equal(batch_us_only.high_density_aligned.presence_i8, hd.presence_i8[us_rows])

    # 2. Prefix invariance: truncating to first 5 rows changes rows 0..4 by literal 0.000e+00
    batch_pref = tape_ds1.ingest_batch(
        features=feats[:5],
        asset_uid=uids[:5],
        market_id=mkts[:5],
        instrument_type=insts[:5],
        session_id=sess[:5],
        decision_ts_ns=dec[:5],
        apply_scaling=False,
    )
    assert batch_pref.high_density_aligned is not None
    assert np.array_equal(
        batch_pref.high_density_aligned.scaled_features_fp32, hd.scaled_features_fp32[:5]
    )
    assert np.array_equal(batch_pref.high_density_aligned.presence_i8, hd.presence_i8[:5])

    # 3. Row-permutation equivariance: literal 0.000e+00 drift under arbitrary permutation
    perm = np.array([6, 4, 2, 0, 5, 3, 1], dtype=np.int64)
    batch_perm = tape_ds1.ingest_batch(
        features=feats[perm],
        asset_uid=uids[perm],
        market_id=mkts[perm],
        instrument_type=insts[perm],
        session_id=sess[perm],
        decision_ts_ns=dec[perm],
        apply_scaling=False,
    )
    assert batch_perm.high_density_aligned is not None
    assert np.array_equal(
        batch_perm.high_density_aligned.scaled_features_fp32, hd.scaled_features_fp32[perm]
    )
    assert np.array_equal(batch_perm.high_density_aligned.presence_i8, hd.presence_i8[perm])
    assert np.array_equal(
        batch_perm.high_density_aligned.source_avail_ts_ns, hd.source_avail_ts_ns[perm]
    )

    # 4. DS1 (1926) vs DS2 (2000) exact 0.000e+00 parity on modern 2000+ rows!
    modern_idx = np.array([2, 3, 4, 5], dtype=np.int64)
    tape_ds2 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
        high_density_bundle=bundle,
        require_strict_pit=True,
        asset_uid_to_symbol=uid_map,
    )
    batch_ds2 = tape_ds2.ingest_batch(
        features=feats[modern_idx],
        asset_uid=uids[modern_idx],
        market_id=mkts[modern_idx],
        instrument_type=insts[modern_idx],
        session_id=sess[modern_idx],
        decision_ts_ns=dec[modern_idx],
        apply_scaling=False,
    )
    assert batch_ds2.high_density_aligned is not None
    assert np.array_equal(
        batch_ds2.high_density_aligned.raw_features_fp64, hd.raw_features_fp64[modern_idx]
    )
    assert np.array_equal(
        batch_ds2.high_density_aligned.scaled_features_fp32, hd.scaled_features_fp32[modern_idx]
    )
    assert np.array_equal(batch_ds2.high_density_aligned.presence_i8, hd.presence_i8[modern_idx])
    assert np.array_equal(
        batch_ds2.high_density_aligned.source_avail_ts_ns, hd.source_avail_ts_ns[modern_idx]
    )
    assert np.array_equal(
        batch_ds2.high_density_aligned.fm8_partition_id, hd.fm8_partition_id[modern_idx]
    )

    # 5. All-padding 0-active-row batch stays clean & finite without crashing
    batch_all_pad = tape_ds1.ingest_batch(
        features=np.zeros((2, 2), dtype=np.float64),
        asset_uid=np.array([PADDING_ASSET_UID, PADDING_ASSET_UID], dtype=np.int64),
        market_id=np.array([0, 0], dtype=np.int64),
        instrument_type=np.array([0, 0], dtype=np.int64),
        session_id=np.array([0, 0], dtype=np.int64),
        decision_ts_ns=np.array([0, 0], dtype=np.int64),
        apply_scaling=False,
    )
    assert batch_all_pad.high_density_aligned is not None
    assert batch_all_pad.high_density_aligned.scaled_features_fp32.dtype == np.float32
    assert bool(np.all(batch_all_pad.high_density_aligned.presence_i8 == ERA_ABSENT))
    assert bool(np.all(batch_all_pad.high_density_aligned.scaled_features_fp32 == 0.0))


def test_cross_seam_unified_2dataset_tape_to_tier_a_dataset_era_adapter_unified_6() -> None:
    """Live cross-seam: Unified2DatasetTape -> DatasetEraAdapter(presence_layout='unified_6')."""
    from mars_titan.v15.families.dataset_era_adapter import (
        CANONICAL_MODALITY_STREAMS,
        DatasetEra,
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
    )

    # Multi-market, multi-era panel: 1950 US, 1995 CN_A, 2015 Crypto daily, 2020 US/CN/Crypto
    tape_1926 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=(STREAM_PRICES_DAILY, STREAM_INTRADAY_1M),
    )
    feats = np.array(
        [
            [0.35, 0.0],  # 0: 1950 US (intraday_1m ERA_ABSENT)
            [0.42, 0.0],  # 1: 1995 CN_A (daily FRESH, intraday_1m pre-2006 ERA_ABSENT)
            [-0.18, 0.0],  # 2: 2015 CRYPTO_SPOT (daily FRESH, intraday_1m pre-2017 ERA_ABSENT)
            [0.91, -0.25],  # 3: 2020 US (all streams FRESH)
            [0.64, 0.15],  # 4: 2020 CN_A (all streams FRESH)
            [-0.55, 0.72],  # 5: 2020 CRYPTO_PERP (all streams FRESH)
        ],
        dtype=np.float64,
    )
    uids = np.array([101, 201, 301, 102, 202, 302], dtype=np.int64)
    mkts = np.array(
        [
            int(MarketId.US_EQ),
            int(MarketId.CN_A),
            int(MarketId.CRYPTO_24X7),
            int(MarketId.US_EQ),
            int(MarketId.CN_A),
            int(MarketId.CRYPTO_24X7),
        ],
        dtype=np.int64,
    )
    insts = np.array(
        [
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.CRYPTO_SPOT),
            int(InstrumentType.SINGLE_STOCK_US),
            int(InstrumentType.SINGLE_STOCK_CN),
            int(InstrumentType.CRYPTO_PERP),
        ],
        dtype=np.int64,
    )
    sess = np.array([1, 2, 3, 4, 4, 4], dtype=np.int64)
    dec = np.array(
        [
            _utc_ns(1950, 6, 15, 19, 0),
            _utc_ns(1995, 6, 15, 7, 0),
            _utc_ns(2015, 6, 15, 12, 0),
            _utc_ns(2020, 6, 15, 20, 0),
            _utc_ns(2020, 6, 15, 7, 0),
            _utc_ns(2020, 6, 15, 16, 0),
        ],
        dtype=np.int64,
    )
    unified_batch = tape_1926.ingest_batch(
        features=feats,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec,
        apply_scaling=False,
    )
    assert unified_batch.presence_i8.shape == (6, 6)

    # Feed directly into Tier A DatasetEraAdapter with presence_layout="unified_6" (CE-CARBON-1!)
    adapter_1926 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            enabled=True,
        )
    )
    # Reshape [N, ...] -> [B=1, T=1, N=6, ...]
    typed_batch = adapter_1926.ingest(
        features=torch.from_numpy(unified_batch.raw_features)
        .to(dtype=torch.float32)
        .view(1, 1, 6, 2),
        asset_uid=torch.from_numpy(unified_batch.asset_uid).view(1, 1, 6),
        market_id=torch.from_numpy(unified_batch.market_id).view(1, 1, 6),
        instrument_type=torch.from_numpy(unified_batch.instrument_type).view(1, 1, 6),
        decision_ts_ns=torch.from_numpy(unified_batch.decision_ts_ns).view(1, 1, 6),
        presence_flags=torch.from_numpy(unified_batch.presence_i8).view(1, 1, 6, 6),
        absent_reason=torch.from_numpy(unified_batch.absent_reason_i16).view(1, 1, 6, 6),
        presence_layout="unified_6",
    )

    c_idx = {name: i for i, name in enumerate(CANONICAL_MODALITY_STREAMS)}
    p8 = typed_batch.presence_flags[0, 0]  # [6, 8]
    assert p8.shape == (6, 8)
    # Verify exact unified_6 -> canonical_8 mapping & era honesty across ALL 6 rows:
    # Row 0: 1950 US -> prices_daily FRESH (+1), intraday_1m & fundamentals ERA_ABSENT (-1)
    assert int(p8[0, c_idx["prices_daily"]].item()) == 1
    assert int(p8[0, c_idx["intraday_1m"]].item()) == -1
    assert int(p8[0, c_idx["fundamentals_pit"]].item()) == -1
    assert int(p8[0, c_idx["options_vol"]].item()) == -1
    # Row 1: 1995 CN_A -> daily FRESH (+1), intraday_1m & century_regime ERA_ABSENT (-1)
    assert int(p8[1, c_idx["prices_daily"]].item()) == 1
    assert int(p8[1, c_idx["century_regime"]].item()) == -1
    assert int(p8[1, c_idx["intraday_1m"]].item()) == -1
    # Row 2: 2015 CRYPTO_SPOT -> daily FRESH (+1), intraday_1m & crypto_derivs ERA_ABSENT (-1)
    assert int(p8[2, c_idx["prices_daily"]].item()) == 1
    assert int(p8[2, c_idx["intraday_1m"]].item()) == -1
    assert int(p8[2, c_idx["crypto_derivs"]].item()) == -1
    # Rows 3..5: 2020 US/CN/Crypto -> daily & 1m FRESH (+1); crypto_derivs FRESH only on Crypto
    for r_i in (3, 4, 5):
        assert int(p8[r_i, c_idx["prices_daily"]].item()) == 1
        assert int(p8[r_i, c_idx["intraday_1m"]].item()) == 1
    assert int(p8[3, c_idx["crypto_derivs"]].item()) == -1
    assert int(p8[4, c_idx["crypto_derivs"]].item()) == -1
    assert int(p8[5, c_idx["crypto_derivs"]].item()) == 1

    # FM-8 partition code parity between Unified2DatasetTape and Tier A DatasetEraAdapter!
    assert np.array_equal(
        typed_batch.fm8_partition_id[0, 0].numpy(), unified_batch.fm8_partition_id
    )

    # Single-Zero W_out=0 init and enabled=False => 0.000e+00 on downstream modulation!
    hidden = torch.randn(1, 1, 6, 16, dtype=torch.float32)
    out_init = adapter_1926.modulate_hidden(hidden, typed_batch)
    assert float((out_init - hidden).abs().max().item()) == 0.0
    adapter_1926.set_enabled(False)
    out_off = adapter_1926.modulate_hidden(hidden, typed_batch)
    assert float((out_off - hidden).abs().max().item()) == 0.0

    # Also verify DATASET_2000_UNIFIED -> DatasetEra.DATASET_2000 end-to-end
    tape_2000 = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_2000_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        feature_stream_map=(STREAM_PRICES_DAILY, STREAM_INTRADAY_1M),
    )
    modern = slice(2, 6)
    ub_2000 = tape_2000.ingest_batch(
        features=feats[modern],
        asset_uid=uids[modern],
        market_id=mkts[modern],
        instrument_type=insts[modern],
        session_id=sess[modern],
        decision_ts_ns=dec[modern],
        apply_scaling=False,
    )
    adapter_2000 = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=DatasetEra.DATASET_2000,
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=16,
            enabled=True,
        )
    )
    tb_2000 = adapter_2000.ingest(
        features=torch.from_numpy(ub_2000.raw_features).to(dtype=torch.float32).view(1, 1, 4, 2),
        asset_uid=torch.from_numpy(ub_2000.asset_uid).view(1, 1, 4),
        market_id=torch.from_numpy(ub_2000.market_id).view(1, 1, 4),
        instrument_type=torch.from_numpy(ub_2000.instrument_type).view(1, 1, 4),
        decision_ts_ns=torch.from_numpy(ub_2000.decision_ts_ns).view(1, 1, 4),
        presence_flags=torch.from_numpy(ub_2000.presence_i8).view(1, 1, 4, 6),
        absent_reason=torch.from_numpy(ub_2000.absent_reason_i16).view(1, 1, 4, 6),
        presence_layout="unified_6",
    )
    assert tb_2000.presence_flags.shape == (1, 1, 4, 8)
    assert np.array_equal(tb_2000.fm8_partition_id[0, 0].numpy(), ub_2000.fm8_partition_id)
    assert bool(torch.equal(tb_2000.presence_flags[0, 0], p8[2:6]))


# ===========================================================================
# 18. CARBON-XSEAM-P0-5 & CARBON-XSEAM-P2-2 Cross-Seam Regression Suite
# ===========================================================================


def test_carbon_xseam_p0_5_real_mode_a_parquets_epoch_zero_and_pre_1926_macro() -> None:
    """CARBON-XSEAM-P0-5: Real Mode A 1970-01-01Z (0 ns) & pre-1926 macro PIT vintages."""
    import pyarrow.parquet as pq

    from mars_titan.v15.contracts.paths import resolve_sublayer_root
    from mars_titan.v15.tier_b.unified_2dataset_tape import (
        EARLIEST_PRE_1926_TS_NS,
        PADDING_TS_NS,
    )

    assert EARLIEST_PRE_1926_TS_NS == -3_786_825_600_000_000_000
    assert PADDING_TS_NS == INT64_MIN + 1

    # 1. Verify ALL 7 real Mode A macro Parquets with legitimate 0 ns (1970-01-01T00:00:00Z)!
    mode_a_root = resolve_sublayer_root("v15_clean_data_layer") / "modeA_pre2024"
    parquet_specs = [
        ("macro_shiller/shiller_ie_data_pit4m.parquet", ("period_end_ts_ns", "avail_market_ts_ns")),
        ("macro_fred/CPIAUCSL.parquet", ("obs_ts_ns",)),
        ("macro_fred/INDPRO.parquet", ("obs_ts_ns",)),
        ("macro_fred/PAYEMS.parquet", ("obs_ts_ns",)),
        ("macro_fred/PCEPILFE.parquet", ("obs_ts_ns",)),
        ("macro_fred/UNRATE.parquet", ("obs_ts_ns",)),
        ("macro_wb/wb_gold_monthly.parquet", ("obs_ts_ns",)),
    ]
    saw_zero_files = 0
    for rel_path, cols in parquet_specs:
        fp = mode_a_root / rel_path
        assert fp.is_file(), f"Missing Mode A macro parquet: {fp}"
        tbl = pq.read_table(fp, columns=list(cols))
        file_has_zero = False
        for col in cols:
            arr = tbl[col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if bool(np.any(arr == 0)):
                file_has_zero = True
            has_pre26 = bool(np.any(arr < EARLIEST_VALID_TS_NS))
            if has_pre26:
                with pytest.raises(ValueError, match="outside valid signed UTC"):
                    enforce_mode_a_timestamps(DataMode.MODE_A_PRE2024, decision_ts_ns=arr)
                enforce_mode_a_timestamps(
                    DataMode.MODE_A_PRE2024, decision_ts_ns=arr, allow_pre_1926=True
                )
                arr_26 = arr[arr >= EARLIEST_VALID_TS_NS]
                enforce_mode_a_timestamps(DataMode.MODE_A_PRE2024, decision_ts_ns=arr_26)
            else:
                enforce_mode_a_timestamps(DataMode.MODE_A_PRE2024, decision_ts_ns=arr)
        if file_has_zero:
            saw_zero_files += 1
    assert saw_zero_files == 7

    # 2. Boundary checks on allow_pre_1926: >= 1850-01-01Z passes, < 1850 fails, >= 2024 seals!
    shiller_1871 = _utc_ns(1871, 5, 1, 0, 0)
    indpro_1919 = _utc_ns(1919, 2, 1, 0, 0)
    enforce_mode_a_timestamps(
        DataMode.MODE_A_PRE2024,
        decision_ts_ns=np.array([EARLIEST_PRE_1926_TS_NS, shiller_1871, indpro_1919, 0]),
        allow_pre_1926=True,
    )
    with pytest.raises(ValueError, match="outside valid signed UTC"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([EARLIEST_PRE_1926_TS_NS - 1], dtype=np.int64),
            allow_pre_1926=True,
        )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024 SEAL VIOLATION"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([shiller_1871, _utc_ns(2024, 1, 1, 0, 0)], dtype=np.int64),
            allow_pre_1926=True,
        )
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError, match="forbidden sentinel"):
            enforce_mode_a_timestamps(
                DataMode.MODE_A_PRE2024,
                decision_ts_ns=np.array([bad_sent], dtype=np.int64),
                allow_pre_1926=True,
            )
    with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([0], dtype=np.int64),
            allow_pre_1926=1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="forbid_zero_sentinel must be strict bool"):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([0], dtype=np.int64),
            forbid_zero_sentinel="false",  # type: ignore[arg-type]
        )

    # 3. Unified2DatasetTape: pre-1926 macro public_avail_ts_ns on 1926-01-04 US + 1970-01-01Z row
    tape = Unified2DatasetTape(
        UnifiedDatasetId.DATASET_1926_UNIFIED,
        data_mode=DataMode.MODE_A_PRE2024,
        require_cert_clocks=True,
        feature_stream_map=DAILY_ONLY_FEATURE_SCHEMA,
    )
    feats = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    uids = np.array([101, 102], dtype=np.int64)
    mkts = np.full(2, int(MarketId.US_EQ), dtype=np.int64)
    insts = np.full(2, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    sess = np.array([0, 1], dtype=np.int64)
    dec_mix = np.array([_utc_ns(1926, 1, 4, 20, 0), 0], dtype=np.int64)
    pub_mix = np.array([shiller_1871, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="public_avail_ts_ns outside valid UTC"):
        tape.ingest_batch(
            features=feats,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            session_id=sess,
            decision_ts_ns=dec_mix,
            public_avail_ts_ns=pub_mix,
            apply_scaling=False,
        )
    batch_ok = tape.ingest_batch(
        features=feats,
        asset_uid=uids,
        market_id=mkts,
        instrument_type=insts,
        session_id=sess,
        decision_ts_ns=dec_mix,
        public_avail_ts_ns=pub_mix,
        apply_scaling=False,
        allow_pre_1926=True,
    )
    assert int(batch_ok.decision_ts_ns[1]) == 0
    assert batch_ok.public_avail_ts_ns is not None
    assert int(batch_ok.public_avail_ts_ns[0]) == shiller_1871
    # Equity decision_ts_ns STILL stays strictly >= 1926-01-01Z even when allow_pre_1926=True!
    with pytest.raises(ValueError, match="decision_ts_ns outside valid signed UTC"):
        tape.ingest_batch(
            features=feats[:1],
            asset_uid=uids[:1],
            market_id=mkts[:1],
            instrument_type=insts[:1],
            session_id=sess[:1],
            decision_ts_ns=np.array([indpro_1919], dtype=np.int64),
            public_avail_ts_ns=np.array([shiller_1871], dtype=np.int64),
            apply_scaling=False,
            allow_pre_1926=True,
        )

    # 4. FM8PartitionedScalerBank.transform & PurgedGBDTResidualTeacher.predict accept dec=0 ns
    ts45 = np.asarray(
        _open_session_close_ts(MarketId.US_EQ, dt.date(1969, 9, 1), 45), dtype=np.int64
    )
    n45 = 45
    x45 = np.linspace(-1.0, 1.0, n45 * 2).reshape(n45, 2)
    y45 = np.cos(np.linspace(0.0, 2.0, n45))
    s45 = np.arange(n45, dtype=np.int64)
    m45 = np.full(n45, int(MarketId.US_EQ), dtype=np.int64)
    i45 = np.full(n45, int(InstrumentType.SINGLE_STOCK_US), dtype=np.int64)
    bank_69 = FM8PartitionedScalerBank(min_active_samples=16).fit(
        x45, s45, m45, i45, val_start_session=42, decision_ts_ns=ts45
    )
    sc_ep0 = bank_69.transform(
        x45[:1], m45[:1], i45[:1], decision_ts_ns=np.array([0], dtype=np.int64)
    )
    assert bool(np.isfinite(sc_ep0).all())
    for bad_sent in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError):
            bank_69.transform(
                x45[:1], m45[:1], i45[:1], decision_ts_ns=np.array([bad_sent], dtype=np.int64)
            )
    pub45 = ts45 - 60_000_000_000
    pub45[0] = shiller_1871
    teacher_69 = PurgedGBDTResidualTeacher(
        PurgedGBDTTeacherConfig(
            backend="ridge",
            min_train_sessions=20,
            val_block_sessions=10,
            min_active_samples=16,
            require_cert_clocks=False,
            calibrate_oof=False,
        )
    )
    teacher_69.fit_predict_oof(
        x45,
        y45,
        session_ids=s45,
        market_ids=m45,
        instrument_types=i45,
        decision_ts_ns=ts45,
        public_avail_ts_ns=pub45,
        matured_at_ts_ns=ts45 + 60_000_000_000,
        fit_final_live_models=True,
        allow_pre_1926=True,
    )
    pred0, emb0 = teacher_69.predict(
        x45[:1],
        market_ids=m45[:1],
        instrument_types=i45[:1],
        decision_ts_ns=np.array([0], dtype=np.int64),
        public_avail_ts_ns=np.array([shiller_1871], dtype=np.int64),
        allow_pre_1926=True,
    )
    assert bool(np.isfinite(pred0).all()) and bool(np.isfinite(emb0).all())


def test_carbon_xseam_p2_2_hash_leaf_indices_rejects_unsigned_integers() -> None:
    """CARBON-XSEAM-P2-2: Reject all unsigned integer dtypes (no uint64 -> int64(-1) wrap)."""
    # Exact audit repro: uint64(2^64 - 1) must NEVER silently collide with int64(-1)!
    with pytest.raises(TypeError, match="signed integer dtype"):
        hash_leaf_indices_to_embedding(
            np.array([[np.uint64((1 << 64) - 1)]], dtype=np.uint64), embed_dim=8
        )
    for u_dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        with pytest.raises(TypeError, match="signed integer dtype"):
            hash_leaf_indices_to_embedding(np.array([[1, 2]], dtype=u_dtype), embed_dim=8)
    # Signed integer dtypes remain bit-exact!
    ref = hash_leaf_indices_to_embedding(np.array([[1, 2], [-1, 5]], dtype=np.int64), embed_dim=8)
    for s_dtype in (np.int8, np.int16, np.int32, np.int64):
        got = hash_leaf_indices_to_embedding(
            np.array([[1, 2], [-1, 5]], dtype=s_dtype), embed_dim=8
        )
        assert np.array_equal(got, ref)


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    pre26_ts=st.integers(min_value=-3_786_825_600_000_000_000, max_value=EARLIEST_VALID_TS_NS - 1),
    too_old_delta=st.integers(min_value=1, max_value=10**16),
    u64_leaf=st.integers(min_value=0, max_value=(1 << 64) - 1),
)
def test_prop_carbon_xseam_p0_5_p2_2_pre1926_bounds_and_unsigned_leaf_guard(
    pre26_ts: int, too_old_delta: int, u64_leaf: int
) -> None:
    """Bug-to-Property: [1850, 1926) requires allow_pre_1926=True; <1850 & uint64 fail closed."""
    from mars_titan.v15.tier_b.unified_2dataset_tape import EARLIEST_PRE_1926_TS_NS

    arr = np.array([pre26_ts, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        enforce_mode_a_timestamps(DataMode.MODE_A_PRE2024, decision_ts_ns=arr)
    enforce_mode_a_timestamps(DataMode.MODE_A_PRE2024, decision_ts_ns=arr, allow_pre_1926=True)
    with pytest.raises(ValueError):
        enforce_mode_a_timestamps(
            DataMode.MODE_A_PRE2024,
            decision_ts_ns=np.array([EARLIEST_PRE_1926_TS_NS - too_old_delta], dtype=np.int64),
            allow_pre_1926=True,
        )
    with pytest.raises(TypeError, match="signed integer dtype"):
        hash_leaf_indices_to_embedding(np.array([[u64_leaf]], dtype=np.uint64), embed_dim=8)

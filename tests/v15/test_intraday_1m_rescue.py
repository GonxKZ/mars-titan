"""Comprehensive verification suite for V15 Tier A 1-Minute (`1m`) Intraday Rescue Layer.

Covers:
1. Strict minute-by-minute causal prefix invariance (`0.000e+00` across all 36 features).
2. Gate A positive-control proof (legacy full-day volume denominator fails; causal rescue passes).
3. Exact IEEE FP64 mathematical identities (`RS+ + RS- == RV_1m`, `JV_1m >= 0`, VWAP, TWAP,
   Roll spread, OFI, Kyle's lambda, Amihud, Parkinson, Garman-Klass, Rogers-Satchell,
   opening/close windows, path geometry, multi-scale `1m->5m->15m->30m->1h->4h` rollup,
   and 3-way parity across single-session Neumaier, DuckDB C++, and pure-NumPy backends).
4. Bad-tick, OHLC-violation, unsplit-jump, duplicate-ts, zero-vol, US half-day, CN lunch-break,
   and Crypto 24/7 calendar cleaners.
5. Honest pre-1992 (`1926-1991` US) & pre-2006 (`1990-2005` CN) `[ERA_ABSENT]=-1` bridge.
6. Pre-training feeder (`V15Intraday1mPretrainFeeder`) across F1-F5, both eras, Mode A + Mode B.
7. Real full-disk verification of the active `intraday_1m_rescued/` layer
   manifest SHA-256 checksums, Mode A `< 2024-01-01` seal, Mode B
   `>= 2024-01-01` isolation, and `< 450 MiB` total disk footprint.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mars_titan.v15.contracts.asset_uid import AssetRegistryV15
from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    LabelAbsentReason,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
    CAUSAL_1M_FEATURE_NAMES,
    CN_REGULAR_SLOTS,
    DEFAULT_RESCUE_OUT_ROOT,
    DEFAULT_STATE_ROOT,
    HARD_MAX_WRITTEN_BYTES,
    PER_ASSET_SESSION_FEATURE_COLS,
    SEAL_DATE_ISO,
    SEAL_EPOCH_DAY,
    US_NYSE_EARLY_CLOSES_1400_ET,
    US_NYSE_HALF_DAYS_1992_1999,
    US_NYSE_HALF_DAYS_2000_2023,
    BadTickFlag,
    DiskSafetyError,
    V15Intraday1mPretrainFeeder,
    audit_mode_a_rescued_seal,
    audit_mode_b_rescued_isolation,
    bar_avail_ts_ns,
    build_causal_checkpoints_and_tod_tables,
    build_pre1992_era_absent_bridge,
    causal_multiscale_rollup,
    clean_1m_bars,
    discover_intraday_archives,
    epoch_day_to_iso,
    extract_causal_1m_session_features,
    iso_to_epoch_day,
    load_canonical_asset_uid_master_index,
    neumaier_cumsum_1d,
    rescue_single_1m_parquet_file,
    resolve_canonical_asset_descriptor,
    run_gate_a_1m_positive_control,
    sha256_file,
    welford_prefix_mean_std_1d,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "reports" / "v15_intraday_1m_rescue_report.md"


# ---------------------------------------------------------------------------
# Synthetic Session Builders (deterministic FP64)
# ---------------------------------------------------------------------------


def _make_us_rth_session(
    session_date: str = "2023-06-15",
    n_minutes: int = 390,
    seed: int = 42,
    is_edt: bool = True,
) -> dict[str, np.ndarray]:
    """Build deterministic US RTH 1m bar dict starting 09:30 ET."""
    rng = np.random.default_rng(seed)
    utc_hour_open = 13 if is_edt else 14
    t0 = dt.datetime.fromisoformat(f"{session_date}T{utc_hour_open:02d}:30:00+00:00")
    ts_ns = (
        int(t0.timestamp()) * 1_000_000_000 + np.arange(n_minutes, dtype=np.int64) * 60_000_000_000
    )
    rets = rng.normal(0.0, 0.0012, size=n_minutes)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[100.0], closes[:-1]])
    spread = np.abs(rng.normal(0.0, 0.0006, size=n_minutes)) + 1e-4
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    vols = rng.uniform(5_000.0, 60_000.0, size=n_minutes)
    st = np.zeros(n_minutes, dtype=np.int8)
    return {
        "ts_ns": ts_ns,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
        "session_type": st,
    }


def _make_cn_rth_session(
    session_date: str = "2023-06-15",
    seed: int = 7,
    lunch_gap: float = 0.02,
) -> dict[str, np.ndarray]:
    """Build deterministic CN A-share 240-bar session (09:31-11:30 & 13:01-15:00 CST)."""
    rng = np.random.default_rng(seed)
    # 09:31 CST = 01:31 UTC; 13:01 CST = 05:01 UTC
    t_am = int(dt.datetime.fromisoformat(f"{session_date}T01:31:00+00:00").timestamp())
    t_pm = int(dt.datetime.fromisoformat(f"{session_date}T05:01:00+00:00").timestamp())
    ts_am = t_am * 1_000_000_000 + np.arange(120, dtype=np.int64) * 60_000_000_000
    ts_pm = t_pm * 1_000_000_000 + np.arange(120, dtype=np.int64) * 60_000_000_000
    ts_ns = np.concatenate([ts_am, ts_pm])

    rets = rng.normal(0.0, 0.001, size=240)
    closes = np.empty(240, dtype=np.float64)
    opens = np.empty(240, dtype=np.float64)
    p = 20.0
    for i in range(240):
        if i == 120:
            p = p * math.exp(lunch_gap)  # genuine lunch close-to-open jump
        opens[i] = p
        p = p * math.exp(rets[i])
        closes[i] = p
    highs = np.maximum(opens, closes) * 1.0008
    lows = np.minimum(opens, closes) * 0.9992
    vols = rng.uniform(10_000.0, 80_000.0, size=240)
    st = np.zeros(240, dtype=np.int8)
    return {
        "ts_ns": ts_ns,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
        "session_type": st,
    }


def _make_crypto_session(
    session_date: str = "2023-12-31",
    n_minutes: int = 1440,
    seed: int = 99,
) -> dict[str, np.ndarray]:
    """Build deterministic Crypto 24/7 UTC session with quote & taker buy volumes."""
    rng = np.random.default_rng(seed)
    t0 = int(dt.datetime.fromisoformat(f"{session_date}T00:00:00+00:00").timestamp())
    ts_ns = t0 * 1_000_000_000 + np.arange(n_minutes, dtype=np.int64) * 60_000_000_000
    bar_end_ns = ts_ns + 59_999_000_000
    rets = rng.normal(0.0, 0.0008, size=n_minutes)
    closes = 42_000.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[42_000.0], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.0005
    lows = np.minimum(opens, closes) * 0.9995
    vols = rng.uniform(5.0, 40.0, size=n_minutes)
    qvol = ((highs + lows + closes) / 3.0) * vols
    tbq = qvol * rng.uniform(0.2, 0.8, size=n_minutes)
    return {
        "ts_ns": ts_ns,
        "bar_end_ts_ns": bar_end_ns,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
        "quote_volume": qvol,
        "taker_buy_quote_volume": tbq,
    }


# ---------------------------------------------------------------------------
# 1. Strict Minute-by-Minute Causal Prefix Invariance & Gate A Positive Control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutoff_m", [3, 10, 20, 100, 195, 360])
def test_strict_causal_prefix_invariance_us_all_36_features(cutoff_m: int) -> None:
    """Mutating ANY bar m+1..end must cause literal 0.000e+00 change at minutes 0..m."""
    base = _make_us_rth_session(seed=101)
    tod = np.full(390, 25_000.0, dtype=np.float64)
    out_orig = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=base["ts_ns"],
        open_p=base["open"],
        high_p=base["high"],
        low_p=base["low"],
        close_p=base["close"],
        volume=base["volume"],
        session_type=base["session_type"],
        prev_session_close=98.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )

    # Apply extreme future shocks strictly after cutoff_m!
    shocked = {k: v.copy() for k, v in base.items()}
    shocked["open"][cutoff_m + 1 :] *= 1.35
    shocked["high"][cutoff_m + 1 :] *= 1.45
    shocked["low"][cutoff_m + 1 :] *= 1.25
    shocked["close"][cutoff_m + 1 :] *= 1.38
    shocked["volume"][cutoff_m + 1 :] *= 250.0

    out_mut = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=shocked["ts_ns"],
        open_p=shocked["open"],
        high_p=shocked["high"],
        low_p=shocked["low"],
        close_p=shocked["close"],
        volume=shocked["volume"],
        session_type=shocked["session_type"],
        prev_session_close=98.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )

    assert out_orig.features.shape == (390, len(CAUSAL_1M_FEATURE_NAMES))
    max_diff = float(
        np.max(np.abs(out_orig.features[: cutoff_m + 1] - out_mut.features[: cutoff_m + 1]))
    )
    assert max_diff == 0.0, f"Causal prefix violated at cutoff={cutoff_m}: max_diff={max_diff}"
    assert np.array_equal(
        out_orig.open_range_avail_flags[: cutoff_m + 1],
        out_mut.open_range_avail_flags[: cutoff_m + 1],
    )
    assert np.array_equal(
        out_orig.close_window_avail_flags[: cutoff_m + 1],
        out_mut.close_window_avail_flags[: cutoff_m + 1],
    )


def test_strict_causal_prefix_invariance_cn_and_crypto() -> None:
    """Zero future leakage across CN (pre- and post-lunch) and Crypto 24/7."""
    # CN: mutate afternoon (bars 120..239), check morning (0..119) is bit-identical!
    cn = _make_cn_rth_session(seed=17)
    out_cn_a = extract_causal_1m_session_features(
        market="CN",
        session_date="2023-06-15",
        ts_ns=cn["ts_ns"],
        open_p=cn["open"],
        high_p=cn["high"],
        low_p=cn["low"],
        close_p=cn["close"],
        volume=cn["volume"],
        session_type=cn["session_type"],
        prev_session_close=19.8,
        enforce_mode_a_seal=True,
    )
    cn_mut = {k: v.copy() for k, v in cn.items()}
    cn_mut["close"][120:] *= 1.15
    cn_mut["high"][120:] *= 1.18
    cn_mut["low"][120:] *= 1.12
    cn_mut["open"][120:] *= 1.15
    cn_mut["volume"][120:] *= 50.0
    out_cn_b = extract_causal_1m_session_features(
        market="CN",
        session_date="2023-06-15",
        ts_ns=cn_mut["ts_ns"],
        open_p=cn_mut["open"],
        high_p=cn_mut["high"],
        low_p=cn_mut["low"],
        close_p=cn_mut["close"],
        volume=cn_mut["volume"],
        session_type=cn_mut["session_type"],
        prev_session_close=19.8,
        enforce_mode_a_seal=True,
    )
    assert float(np.max(np.abs(out_cn_a.features[:120] - out_cn_b.features[:120]))) == 0.0

    # CRYPTO 24/7: 2023-12-31 00:00..23:58 (1439 bars, completing at 23:59:00Z < 2024-01-01Z)
    # Mutate second half (720..1438), verify 0..719 is literal 0.000e+00!
    cr = _make_crypto_session(session_date="2023-12-31", n_minutes=1439, seed=23)
    out_cr_a = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-31",
        ts_ns=cr["ts_ns"],
        bar_end_ts_ns=cr["bar_end_ts_ns"],
        open_p=cr["open"],
        high_p=cr["high"],
        low_p=cr["low"],
        close_p=cr["close"],
        volume=cr["volume"],
        quote_volume=cr["quote_volume"],
        taker_buy_quote_volume=cr["taker_buy_quote_volume"],
        enforce_mode_a_seal=True,
    )
    cr_mut = {k: v.copy() for k, v in cr.items()}
    cr_mut["close"][720:] *= 1.12
    cr_mut["high"][720:] *= 1.15
    cr_mut["low"][720:] *= 1.10
    cr_mut["open"][720:] *= 1.12
    cr_mut["quote_volume"][720:] *= 40.0
    cr_mut["taker_buy_quote_volume"][720:] *= 10.0
    out_cr_b = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-31",
        ts_ns=cr_mut["ts_ns"],
        bar_end_ts_ns=cr_mut["bar_end_ts_ns"],
        open_p=cr_mut["open"],
        high_p=cr_mut["high"],
        low_p=cr_mut["low"],
        close_p=cr_mut["close"],
        volume=cr_mut["volume"],
        quote_volume=cr_mut["quote_volume"],
        taker_buy_quote_volume=cr_mut["taker_buy_quote_volume"],
        enforce_mode_a_seal=True,
    )
    assert float(np.max(np.abs(out_cr_a.features[:720] - out_cr_b.features[:720]))) == 0.0
    assert int(out_cr_a.avail_ts_ns[-1]) < SEAL_CUTOFF_TS_NS

    # Exact +60s completion (zero -1ns shift hack!): 2023-12-31 23:59 bar completes at
    # exact 2024-01-01T00:00:00Z == SEAL_CUTOFF_TS_NS and MUST be rejected fail-closed!
    cr_full = _make_crypto_session(session_date="2023-12-31", n_minutes=1440, seed=23)
    with pytest.raises(SealViolationError):
        extract_causal_1m_session_features(
            market="CRYPTO",
            session_date="2023-12-31",
            ts_ns=cr_full["ts_ns"],
            bar_end_ts_ns=cr_full["bar_end_ts_ns"],
            open_p=cr_full["open"],
            high_p=cr_full["high"],
            low_p=cr_full["low"],
            close_p=cr_full["close"],
            volume=cr_full["volume"],
            enforce_mode_a_seal=True,
        )


def test_gate_a_positive_control_legacy_fails_and_causal_passes() -> None:
    """Positive control: legacy full-day volume denominator FAILS while causal extractor PASSES."""
    rep = run_gate_a_1m_positive_control(seed=2026)
    assert rep.passed is True
    assert rep.causal_max_morning_abs_diff == 0.0
    assert rep.positive_control_detected_leak is True
    assert rep.legacy_full_day_vol_max_diff > 0.50


def test_lagged_20d_tod_profile_has_zero_same_day_leakage() -> None:
    """Checkpoint TOD normalization on day d must depend ONLY on sessions [d-20 .. d-1]."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import get_exchange_open_days

    open_days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-05-01"), iso_to_epoch_day("2023-06-15")
    )[:25]
    slot_map_a: dict[tuple[int, int], list[float]] = {}
    for offset, day in enumerate(open_days):
        for sl in range(60):
            slot_map_a[(day, sl)] = [1000.0 + offset * 10.0, 50_000.0, 1e-5, 500.0, 10.0]

    slot_map_b = {k: list(v) for k, v in slot_map_a.items()}
    # Shock day 24 volume; day 24 lagged TOD expectation MUST remain bit-identical!
    target_day = open_days[24]
    for sl in range(60):
        slot_map_b[(target_day, sl)][0] *= 500.0

    cp_a, tod_a = build_causal_checkpoints_and_tod_tables(
        "US", slot_map_a, tod_window_sessions=20, enforce_mode_a_seal=True
    )
    cp_b, tod_b = build_causal_checkpoints_and_tod_tables(
        "US", slot_map_b, tod_window_sessions=20, enforce_mode_a_seal=True
    )
    row_a = tod_a[tod_a["effective_from_epoch_day"] == target_day].sort_values("rth_slot")
    row_b = tod_b[tod_b["effective_from_epoch_day"] == target_day].sort_values("rth_slot")
    assert len(row_a) == 60
    assert np.array_equal(
        row_a["lagged_20d_mean_vol"].to_numpy(), row_b["lagged_20d_mean_vol"].to_numpy()
    )
    # Checkpoint at slot 29 on target_day has 500x higher prefix_vol_ratio_lagged_20d!
    c29_a = cp_a[(cp_a["session_epoch_day"] == target_day) & (cp_a["checkpoint_slot"] == 29)]
    c29_b = cp_b[(cp_b["session_epoch_day"] == target_day) & (cp_b["checkpoint_slot"] == 29)]
    assert float(c29_b["prefix_vol_ratio_lagged_20d"].iloc[0]) == pytest.approx(
        500.0 * float(c29_a["prefix_vol_ratio_lagged_20d"].iloc[0]), rel=1e-12
    )


# ---------------------------------------------------------------------------
# 2. Exact IEEE FP64 Mathematical Identities & Hand-Computed Checks
# ---------------------------------------------------------------------------


def test_neumaier_and_welford_fp64_numerical_stability() -> None:
    """Neumaier eliminates catastrophic cancellation; Welford matches exact FP64 mean/std."""
    # Classic catastrophic cancellation stress test: 1e16 + 1 + 1 + ... - 1e16
    xs = np.array([1e16, 1.0, 1.0, 1.0, 1.0, -1e16], dtype=np.float64)
    c_neum = neumaier_cumsum_1d(xs)
    assert c_neum[-1] == pytest.approx(4.0, abs=0.0)

    vals = np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0], dtype=np.float64)
    m, s = welford_prefix_mean_std_1d(vals)
    assert m[-1] == pytest.approx(1e9 + 2.5, abs=1e-9)
    assert s[-1] == pytest.approx(math.sqrt(5.0 / 3.0), rel=1e-12)


def test_fp64_volatility_microstructure_and_path_geometry_identities() -> None:
    """Verify RS+ + RS- == RV_1m, JV >= 0, Roll spread, OFI, Kyle, Amihud, range vol, gap-fill."""
    # Construct a controlled 10-bar bid-ask bounce session for exact hand verification
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp())
    ts_ns = t0 * 1_000_000_000 + np.arange(10, dtype=np.int64) * 60_000_000_000
    # Alternating +1%, -1% closes -> negative lag-1 autocovariance -> strictly positive Roll spread!
    closes = np.array(
        [101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0],
        dtype=np.float64,
    )
    opens = np.array(
        [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0],
        dtype=np.float64,
    )
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    vols = np.full(10, 1000.0, dtype=np.float64)

    out = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_ns,
        open_p=opens,
        high_p=highs,
        low_p=lows,
        close_p=closes,
        volume=vols,
        prev_session_close=96.0,  # +4.0 gap up; min low 99.5 -> fill = (100 - 99.5) / 4 = 0.125
        enforce_mode_a_seal=True,
    )
    f = {k: out.features[:, i] for i, k in enumerate(out.feature_names)}

    # Exact identity RS+ + RS- == RV_1m to 0 ULP across every single minute!
    assert np.array_equal(f["rs_pos"] + f["rs_neg"], f["rv_1m"])
    assert np.array_equal(f["rs_pos"] - f["rs_neg"], f["signed_jump"])
    assert np.all(f["jv_1m"] >= 0.0)
    assert np.allclose(f["jv_1m"], np.maximum(f["rv_1m"] - f["bv_1m"], 0.0), atol=0.0)

    # Exact VWAP & TWAP at bar 0 and bar 9
    tp = (highs + lows + closes) / 3.0
    assert f["vwap_prefix"][-1] == pytest.approx(float(np.mean(tp)), rel=1e-14)
    assert f["twap_prefix"][-1] == pytest.approx(float(np.mean(tp)), rel=1e-14)

    # Exact Roll effective spread on pure bid-ask bounce: r = [+a, -a, +a, ...]
    r_hand = np.empty(10, dtype=np.float64)
    r_hand[0] = math.log(closes[0] / opens[0])
    r_hand[1:] = np.log(closes[1:] / closes[:-1])
    cov_hand = float(np.cov(r_hand[1:], r_hand[:-1], ddof=1)[0, 1])
    assert cov_hand < 0.0
    assert f["roll_spread_1m"][-1] == pytest.approx(2.0 * math.sqrt(-cov_hand), rel=1e-13)

    # Exact Kyle's lambda, Amihud, Parkinson, Garman-Klass, Rogers-Satchell > 0
    dvol = tp * vols
    assert f["kyle_lambda_1m"][-1] == pytest.approx(
        float(np.mean(np.abs(r_hand) / np.sqrt(dvol))), rel=1e-13
    )
    assert f["amihud_1m"][-1] == pytest.approx(float(np.mean(np.abs(r_hand) / dvol)), rel=1e-13)
    assert float(f["pk_1m"][-1]) > 0.0
    assert float(f["gk_1m"][-1]) > 0.0
    assert float(f["rs_1m"][-1]) > 0.0

    # Exact gap-fill ratio = (100.0 - 99.5) / (100.0 - 96.0) = 0.125
    assert f["gap_fill_ratio"][-1] == pytest.approx(0.125, rel=1e-14)
    # Exact open_5m_ret locked at slot 4 (index 4 -> close=101.0, open0=100.0)
    assert f["open_5m_ret"][3] == 0.0  # not yet available before slot 4!
    assert f["open_5m_ret"][4] == pytest.approx(math.log(101.0 / 100.0), rel=1e-14)
    assert f["open_5m_ret"][9] == pytest.approx(math.log(101.0 / 100.0), rel=1e-14)
    # Close windows MUST be strictly 0.0 before entering the final 30m/15m of the session!
    assert np.all(f["close_30m_ret"] == 0.0)
    assert np.all(f["close_15m_ret"] == 0.0)
    assert np.all(out.close_window_avail_flags == 0)

    # Running high/low minute index & drawdown-from-high
    assert f["running_high_min_idx"][-1] == 0.0  # first bar achieved 101.5
    assert f["running_low_min_idx"][-1] == 0.0  # first bar achieved 99.5
    assert f["running_dd_from_high"][-1] == pytest.approx((100.0 - 101.5) / 101.5, rel=1e-14)


def test_crypto_ofi_tick_rule_carry_forward_and_close_windows() -> None:
    """Verify exact taker-buy OFI, flat-bar tick-rule carry-forward, gap-down & close windows."""
    # 1. Exact crypto taker_buy_quote_volume OFI = (2*tbq - qv) / qv
    cr = _make_crypto_session(session_date="2023-12-15", n_minutes=30, seed=77)
    cr["taker_buy_quote_volume"] = 0.75 * cr["quote_volume"]
    out_cr = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-15",
        ts_ns=cr["ts_ns"],
        bar_end_ts_ns=cr["bar_end_ts_ns"],
        open_p=cr["open"],
        high_p=cr["high"],
        low_p=cr["low"],
        close_p=cr["close"],
        volume=cr["volume"],
        quote_volume=cr["quote_volume"],
        taker_buy_quote_volume=cr["taker_buy_quote_volume"],
        enforce_mode_a_seal=True,
    )
    f_cr = {k: out_cr.features[:, i] for i, k in enumerate(out_cr.feature_names)}
    assert np.allclose(f_cr["ofi_1m"], 0.5, atol=1e-14)

    # 2. Lee-Ready flat-bar tick-rule carry-forward: bar 0 up (+1), bars 1..4 flat -> stays +1!
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp())
    ts5 = t0 * 1_000_000_000 + np.arange(5, dtype=np.int64) * 60_000_000_000
    o5 = np.array([100.0, 101.0, 101.0, 101.0, 101.0], dtype=np.float64)
    c5 = np.array([101.0, 101.0, 101.0, 101.0, 101.0], dtype=np.float64)
    h5 = np.array([101.2, 101.1, 101.1, 101.1, 101.1], dtype=np.float64)
    l5 = np.array([99.9, 100.9, 100.9, 100.9, 100.9], dtype=np.float64)
    v5 = np.full(5, 1000.0, dtype=np.float64)
    out5 = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts5,
        open_p=o5,
        high_p=h5,
        low_p=l5,
        close_p=c5,
        volume=v5,
        enforce_mode_a_seal=True,
    )
    f5 = {k: out5.features[:, i] for i, k in enumerate(out5.feature_names)}
    assert np.allclose(f5["ofi_1m"], 1.0, atol=1e-14)

    # 3. Full 390m US session: close_30m/close_15m strictly 0 before windows, active inside,
    #    plus rough_vol_h_1m in (0.01, 0.99) and gap-down fill ratio in [0, 1]!
    us = _make_us_rth_session(n_minutes=390, seed=88)
    out_u = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=us["ts_ns"],
        open_p=us["open"],
        high_p=us["high"],
        low_p=us["low"],
        close_p=us["close"],
        volume=us["volume"],
        prev_session_close=104.0,  # gap-down
        enforce_mode_a_seal=True,
    )
    fu = {k: out_u.features[:, i] for i, k in enumerate(out_u.feature_names)}
    assert np.all(fu["close_30m_ret"][:360] == 0.0)
    assert np.all(fu["close_15m_ret"][:375] == 0.0)
    assert np.all((out_u.close_window_avail_flags[:360] & 2) == 0)
    assert np.all((out_u.close_window_avail_flags[360:] & 2) == 2)
    assert np.all((out_u.close_window_avail_flags[:375] & 1) == 0)
    assert np.all((out_u.close_window_avail_flags[375:] & 1) == 1)
    assert out_u.close_window_avail_ts_ns == int(out_u.avail_ts_ns[-1])
    assert 0.01 <= float(fu["rough_vol_h_1m"][-1]) <= 0.99
    assert 0.0 <= float(fu["gap_fill_ratio"][-1]) <= 1.0


def test_multiscale_1m_to_4h_rollup_strict_causality() -> None:
    """Verify causal multi-scale rollup produces 5m..4h bars with exact avail_ts_ns."""
    us = _make_us_rth_session(n_minutes=390, seed=55)
    cleaned = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=us["ts_ns"],
        open_p=us["open"],
        high_p=us["high"],
        low_p=us["low"],
        close_p=us["close"],
        volume=us["volume"],
        session_type=us["session_type"],
        enforce_mode_a_seal=True,
    )
    rolled = causal_multiscale_rollup(
        market="US",
        ts_ns=us["ts_ns"],
        rth_slot=cleaned.rth_slot,
        open_p=us["open"],
        high_p=us["high"],
        low_p=us["low"],
        close_p=us["close"],
        volume=us["volume"],
    )
    assert set(rolled.keys()) == {"5m", "15m", "30m", "1h", "4h"}
    assert len(rolled["5m"]["close"]) == 78
    assert len(rolled["15m"]["close"]) == 26
    assert len(rolled["30m"]["close"]) == 13
    assert len(rolled["1h"]["close"]) == 7  # 6x60m + 30m final bucket
    assert len(rolled["4h"]["close"]) == 2  # 240m + 150m
    # Each bucket's avail_ts_ns MUST equal its LAST 1m bar's close timestamp (never start!)
    assert int(rolled["5m"]["avail_ts_ns"][0]) == int(cleaned.avail_ts_ns[4])
    assert rolled["5m"]["high"][0] == pytest.approx(float(np.max(us["high"][:5])), rel=1e-15)
    assert rolled["5m"]["low"][0] == pytest.approx(float(np.min(us["low"][:5])), rel=1e-15)
    assert rolled["5m"]["open"][0] == pytest.approx(float(us["open"][0]), rel=1e-15)
    assert rolled["5m"]["close"][0] == pytest.approx(float(us["close"][4]), rel=1e-15)


# ---------------------------------------------------------------------------
# 3. Bad-Tick, OHLC-Violation & Exchange-Calendar Cleaner Tests
# ---------------------------------------------------------------------------


def test_bad_tick_cleaner_quarantines_all_defect_classes() -> None:
    """Cleaner detects non-positive, OHLC violation, unsplit >0.50 jump, dup ts, and zero-vol."""
    us = _make_us_rth_session(n_minutes=20, seed=11)
    # Inject one defect of each class on separate bars:
    us["close"][2] = -5.0  # non-positive price
    us["low"][4] = us["high"][4] + 2.0  # OHLC geometry violation
    us["close"][7] = us["close"][6] * math.exp(0.75)  # extreme unsplit >0.50 jump
    us["high"][7] = max(us["high"][7], us["close"][7])
    us["ts_ns"][10] = us["ts_ns"][9]  # duplicate timestamp
    us["volume"][12] = 0.0  # zero-volume/halt bar (flagged, kept cleanly)

    cl = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=us["ts_ns"],
        open_p=us["open"],
        high_p=us["high"],
        low_p=us["low"],
        close_p=us["close"],
        volume=us["volume"],
        session_type=us["session_type"],
        enforce_mode_a_seal=True,
    )
    assert cl.counts["n_nonpos"] == 1
    assert cl.counts["n_ohlc_bad"] == 1
    assert cl.counts["n_extreme_jump"] >= 1
    assert cl.counts["n_dup_nonmono"] == 1
    assert cl.counts["n_zero_vol_halt"] == 1
    assert not cl.keep_mask[2]
    assert not cl.keep_mask[4]
    assert not cl.keep_mask[7]
    assert not cl.keep_mask[10]
    assert cl.keep_mask[12]  # zero-vol halt preserved cleanly when keep_zero_volume_bars=True

    # Corporate action mask MUST allow genuine split/action jump when explicitly flagged!
    ca_mask = np.zeros(20, dtype=np.bool_)
    ca_mask[7] = True
    ca_mask[8] = True
    cl_ca = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=us["ts_ns"],
        open_p=us["open"],
        high_p=us["high"],
        low_p=us["low"],
        close_p=us["close"],
        volume=us["volume"],
        session_type=us["session_type"],
        corporate_action_mask=ca_mask,
        enforce_mode_a_seal=True,
    )
    assert cl_ca.counts["n_extreme_jump"] == 0
    assert cl_ca.keep_mask[7]


def test_exchange_calendars_us_half_day_and_cn_lunch_gap() -> None:
    """Verify 52 NYSE 2000-2023 + 15 1992-1999 half-days & CN lunch-gap quarantine."""
    assert len(US_NYSE_HALF_DAYS_2000_2023) == 52
    assert len(US_NYSE_HALF_DAYS_1992_1999) == 15

    # US Black Friday 2023-11-24 (EST = UTC-5, half-day closes at 13:00 ET = 210 RTH bars!)
    half_us = _make_us_rth_session(session_date="2023-11-24", n_minutes=390, seed=31, is_edt=False)
    cl_h = clean_1m_bars(
        market="US",
        session_date="2023-11-24",
        ts_ns=half_us["ts_ns"],
        open_p=half_us["open"],
        high_p=half_us["high"],
        low_p=half_us["low"],
        close_p=half_us["close"],
        volume=half_us["volume"],
        session_type=half_us["session_type"],
        enforce_mode_a_seal=True,
    )
    assert cl_h.is_half_day is True
    assert cl_h.counts["n_clean"] == 210
    assert cl_h.counts["n_after_half_day"] == 180

    # CN A-share: inject 3 bogus lunch bars at 12:00, 12:15, 12:30 CST (04:00-04:30 UTC)
    cn = _make_cn_rth_session(session_date="2023-06-15", seed=19, lunch_gap=0.04)
    t_lunch = int(dt.datetime.fromisoformat("2023-06-15T04:00:00+00:00").timestamp())
    lunch_ts = t_lunch * 1_000_000_000 + np.array([0, 15, 30], dtype=np.int64) * 60_000_000_000
    ts_all = np.concatenate([cn["ts_ns"][:120], lunch_ts, cn["ts_ns"][120:]])
    o_all = np.concatenate([cn["open"][:120], np.full(3, 20.0), cn["open"][120:]])
    h_all = np.concatenate([cn["high"][:120], np.full(3, 20.1), cn["high"][120:]])
    l_all = np.concatenate([cn["low"][:120], np.full(3, 19.9), cn["low"][120:]])
    c_all = np.concatenate([cn["close"][:120], np.full(3, 20.0), cn["close"][120:]])
    v_all = np.concatenate([cn["volume"][:120], np.full(3, 1000.0), cn["volume"][120:]])
    st_all = np.zeros(243, dtype=np.int8)

    out_cn = extract_causal_1m_session_features(
        market="CN",
        session_date="2023-06-15",
        ts_ns=ts_all,
        open_p=o_all,
        high_p=h_all,
        low_p=l_all,
        close_p=c_all,
        volume=v_all,
        session_type=st_all,
        enforce_mode_a_seal=True,
    )
    assert out_cn.cleaner_counts["n_cn_lunch_viol"] == 3
    assert out_cn.cleaner_counts["n_clean"] == 240
    # Bar 120 (13:01 CST) MUST use log(close/open), NOT the +4% lunch gap!
    f_idx = {k: i for i, k in enumerate(out_cn.feature_names)}
    r120 = float(out_cn.features[120, f_idx["r_1m"]])
    expected_r120 = math.log(float(cn["close"][120]) / float(cn["open"][120]))
    assert r120 == pytest.approx(expected_r120, abs=1e-15)
    assert abs(r120) < 0.01  # did NOT absorb the +0.04 lunch gap!


def test_mode_a_seal_rejects_2024_bars_fail_closed() -> None:
    """Mode A seal MUST fail closed with SealViolationError on any timestamp >= 2024-01-01."""
    us24 = _make_us_rth_session(session_date="2024-01-02", n_minutes=30, seed=5, is_edt=False)
    with pytest.raises(SealViolationError):
        clean_1m_bars(
            market="US",
            session_date="2024-01-02",
            ts_ns=us24["ts_ns"],
            open_p=us24["open"],
            high_p=us24["high"],
            low_p=us24["low"],
            close_p=us24["close"],
            volume=us24["volume"],
            session_type=us24["session_type"],
            enforce_mode_a_seal=True,
        )

    # Cross-enum normalization accepts ONLY official families.dataset_era_adapter.DataMode
    # (foreign enums with matching names are rejected fail-closed! P1-8)
    from mars_titan.v15.families.dataset_era_adapter import DataMode as AdapterDataMode

    f_alt = V15Intraday1mPretrainFeeder(
        DEFAULT_RESCUE_OUT_ROOT,
        dataset_era="dataset_2000",
        data_mode=AdapterDataMode.MODE_A_PRE2024,
        family_id="F1",
        market="US",
    )
    assert f_alt.data_mode == DataMode.MODE_A_PRE2024
    with pytest.raises(ValueError, match="Unsupported data_mode"):
        V15Intraday1mPretrainFeeder(
            DEFAULT_RESCUE_OUT_ROOT,
            dataset_era="dataset_2000",
            data_mode="UNKNOWN_MODE",
            family_id="F1",
            market="US",
        )
    # Bidirectional stream_raw_1m_session_causal seal (Mode A >= 2024, Mode B < 2024)
    with pytest.raises(SealViolationError):
        f_alt.stream_raw_1m_session_causal(
            Path("/nonexistent.parquet"), ticker="AAPL", session_date="2024-01-02"
        )
    f_b = V15Intraday1mPretrainFeeder(
        DEFAULT_RESCUE_OUT_ROOT,
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_B_LIVE_T0,
        family_id="F5",
        market="CN",
    )
    with pytest.raises(SealViolationError):
        f_b.stream_raw_1m_session_causal(
            Path("/nonexistent.parquet"), ticker="000001.SZ", session_date="2023-12-29"
        )


# ---------------------------------------------------------------------------
# 4. 3-Way Parity Test: DuckDB C++ vs Pure-NumPy vs Single-Session Neumaier
# ---------------------------------------------------------------------------


def test_three_way_fp64_parity_duckdb_numpy_single_session(tmp_path: Path) -> None:
    """All 32 session features MUST match across DuckDB, NumPy, and single-session Neumaier."""
    s1 = _make_cn_rth_session(session_date="2023-06-15", seed=41, lunch_gap=0.015)
    s2 = _make_cn_rth_session(session_date="2023-06-16", seed=42, lunch_gap=-0.012)
    # Shift s2 prices slightly to create a meaningful overnight gap for gap_fill_ratio!
    for k in ("open", "high", "low", "close"):
        s2[k] = s2[k] * 1.03

    ts_all = np.concatenate([s1["ts_ns"], s2["ts_ns"]])
    tbl = pa.table(
        {
            "ticker": pa.array(["000001.SZ"] * 480, type=pa.string()),
            "timestamp_utc": pa.array(ts_all, type=pa.timestamp("ns", tz="UTC")),
            "session_date": pa.array(["2023-06-15"] * 240 + ["2023-06-16"] * 240, type=pa.string()),
            "session_type": pa.array(
                np.concatenate([s1["session_type"], s2["session_type"]]), type=pa.int8()
            ),
            "open": pa.array(np.concatenate([s1["open"], s2["open"]]), type=pa.float64()),
            "high": pa.array(np.concatenate([s1["high"], s2["high"]]), type=pa.float64()),
            "low": pa.array(np.concatenate([s1["low"], s2["low"]]), type=pa.float64()),
            "close": pa.array(np.concatenate([s1["close"], s2["close"]]), type=pa.float64()),
            "volume": pa.array(np.concatenate([s1["volume"], s2["volume"]]), type=pa.float64()),
        }
    )
    pq_path = tmp_path / "cn_parity_2023.parquet"
    pq.write_table(tbl, pq_path)

    res_duck = rescue_single_1m_parquet_file(
        pq_path, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    res_np = rescue_single_1m_parquet_file(
        pq_path, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="numpy"
    )
    out_single = extract_causal_1m_session_features(
        market="CN",
        session_date="2023-06-16",
        ts_ns=s2["ts_ns"],
        open_p=s2["open"],
        high_p=s2["high"],
        low_p=s2["low"],
        close_p=s2["close"],
        volume=s2["volume"],
        session_type=s2["session_type"],
        prev_session_close=float(s1["close"][-1]),
        enforce_mode_a_seal=True,
    )
    f_idx = {k: i for i, k in enumerate(out_single.feature_names)}
    ks_duck = res_duck["kept_asset_sessions"]
    ks_np = res_np["kept_asset_sessions"]

    for col in PER_ASSET_SESSION_FEATURE_COLS:
        if col == "vwap_rel_close":
            vw = float(out_single.features[-1, f_idx["vwap_prefix"]])
            ref = (float(s2["close"][-1]) - vw) / vw
        elif col == "max_dd_from_high":
            ref = float(np.min(out_single.features[:, f_idx["running_dd_from_high"]]))
        elif col == "vwap_zscore_close":
            ref = float(out_single.features[-1, f_idx["vwap_zscore"]])
        else:
            ref = float(out_single.features[-1, f_idx[col]])
        v_duck = float(ks_duck[col][1])
        v_np = float(ks_np[col][1])
        assert abs(v_duck - ref) < 1e-11, f"DuckDB mismatch on {col}: {v_duck} vs {ref}"
        assert abs(v_np - ref) < 1e-11, f"NumPy mismatch on {col}: {v_np} vs {ref}"


# ---------------------------------------------------------------------------
# 5. Honest Pre-1992 (1926-1991) & Pre-2006 [ERA_ABSENT]=-1 Bridge Tests
# ---------------------------------------------------------------------------


def test_pre1992_era_absent_honesty_zero_fabricated_bars() -> None:
    """Pre-1992 US (1926-1991) & pre-2006 CN MUST emit [ERA_ABSENT]=-1 and 0 fabricated bars."""
    df = build_pre1992_era_absent_bridge()
    us_rows = df[df["market"] == "US"]
    cn_rows = df[df["market"] == "CN"]

    assert len(us_rows) > 16_000  # ~66 years of US pre-1992 trading days
    assert len(cn_rows) > 3_500  # ~15 years of CN pre-2006 trading days
    assert str(us_rows["session_date"].min()) >= "1926-01-01"
    assert str(us_rows["session_date"].max()) < "1992-01-01"
    assert str(cn_rows["session_date"].max()) < "2006-01-01"

    assert np.all(df["era_tag"].to_numpy() == int(EraTag.ERA_ABSENT))
    assert np.all(df["intraday_1m_avail"].to_numpy() == 0)
    assert np.all(df["absent_reason"].to_numpy() == int(LabelAbsentReason.ERA_ABSENT))
    assert int(df["n_bars_1m_raw"].sum()) == 0
    assert int(df["n_bars_1m_clean"].sum()) == 0
    assert int(df["session_epoch_day"].max()) < SEAL_EPOCH_DAY
    assert int(df["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS


# ---------------------------------------------------------------------------
# 6. Real Full-Disk Verification of Rescued Pre-Training Layer & Feeder (F1-F5)
# ---------------------------------------------------------------------------


def test_real_disk_rescued_layer_manifest_seal_and_disk_budget() -> None:
    """Verify REAL materialized layer on disk: SHA-256, Mode A seal, Mode B isolation, < 450 MiB."""
    manifest_path = DEFAULT_RESCUE_OUT_ROOT / "manifest_1m_sha256.json"
    mode_a_dir = DEFAULT_RESCUE_OUT_ROOT / "modeA_pre2024"
    mode_b_dir = DEFAULT_RESCUE_OUT_ROOT / "modeB_live_t0"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # 1. Exact footprint strictly < 450 MiB
        actual_bytes = sum(
            int(p.stat().st_size) for p in DEFAULT_RESCUE_OUT_ROOT.rglob("*") if p.is_file()
        )
        assert actual_bytes > 10 * 1024**2, "Rescued layer unexpectedly empty"
        assert actual_bytes < HARD_MAX_WRITTEN_BYTES, (
            f"Disk footprint violated budget: {actual_bytes / (1024**2):.2f} MiB >= 450 MiB"
        )
        assert manifest["disk_budget"]["within_budget"] is True

        # 2. Verify EVERY file SHA-256 in Mode A and Mode B matches real disk bytes
        # Structured Mode A manifest & catalog isolation check (P2-3: never fragile raw substring!)
        mode_a_man = json.loads(
            (mode_a_dir / "manifest_1m_sha256.json").read_text(encoding="utf-8")
        )
        assert mode_a_man["seal_passed"] is True
        assert mode_a_man["seal_violations"] == []
        for rel_p in mode_a_man["files"]:
            assert "modeB" not in rel_p
            assert "2024_plus" not in rel_p
            assert "holdout_2024" not in rel_p
        mode_a_cat = json.loads(
            (mode_a_dir / "archive_catalog_modeA.json").read_text(encoding="utf-8")
        )
        assert mode_a_cat["mode"] == "modeA_pre2024"
        for arc_entry in mode_a_cat["archives"]:
            assert arc_entry["data_mode"] == "modeA_pre2024"
            assert "holdout_2024" not in arc_entry["path"]
            if arc_entry.get("year_hint") is not None:
                assert int(arc_entry["year_hint"]) < 2024

        for mode_key, base_dir in (("modeA_pre2024", mode_a_dir), ("modeB_live_t0", mode_b_dir)):
            files = manifest[mode_key]["files"]
            assert len(files) >= 4, f"Too few parquets in {mode_key}: {list(files)}"
            for rel, meta in files.items():
                fp = base_dir / rel
                assert fp.is_file(), f"Missing parquet listed in manifest: {fp}"
                assert int(fp.stat().st_size) == int(meta["size_bytes"])
                assert sha256_file(fp) == meta["sha256"]
    else:
        # Standalone sealed corpus: verify against README_SEAL-pinned consolidated manifests
        sealed_root = DEFAULT_RESCUE_OUT_ROOT.parents[1]
        readme = json.loads((sealed_root / "README_SEAL.json").read_text(encoding="utf-8"))
        man_a_p = sealed_root / "manifests" / "manifest_modeA_pre2024_sha256.json"
        man_b_p = sealed_root / "manifests" / "manifest_modeB_2024plus_sha256.json"
        assert man_a_p.is_file() and man_b_p.is_file(), (
            f"Missing sealed manifests under {sealed_root}"
        )
        assert sha256_file(man_a_p) == readme["manifests"]["mode_a_sha256"]
        assert sha256_file(man_b_p) == readme["manifests"]["mode_b_sha256"]

        extra_root = sealed_root / "intraday_1m_extra"
        actual_bytes = sum(
            int(p.stat().st_size) for p in DEFAULT_RESCUE_OUT_ROOT.rglob("*") if p.is_file()
        ) + (
            sum(int(p.stat().st_size) for p in extra_root.rglob("*") if p.is_file())
            if extra_root.is_dir()
            else 0
        )
        assert actual_bytes > 10 * 1024**2, "Rescued layer unexpectedly empty"
        assert actual_bytes < HARD_MAX_WRITTEN_BYTES, (
            f"Disk footprint violated budget: {actual_bytes / (1024**2):.2f} MiB >= 450 MiB"
        )

        man_a = json.loads(man_a_p.read_text(encoding="utf-8"))
        man_b = json.loads(man_b_p.read_text(encoding="utf-8"))
        for ent in man_a["entries"]:
            rel_p = ent["rel_path"]
            assert "modeB" not in rel_p
            assert "2024_plus" not in rel_p
            assert "holdout_2024" not in rel_p

        covered_rescued: set[str] = set()
        for prefix, doc in (
            ("v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/", man_a),
            ("v15_clean_data_layer/intraday_1m_rescued/modeB_live_t0/", man_b),
        ):
            ents = [e for e in doc["entries"] if e["rel_path"].startswith(prefix)]
            assert len(ents) >= 5, f"Too few sealed entries for {prefix}: {len(ents)}"
            for ent in ents:
                fp = sealed_root / ent["rel_path"]
                assert fp.is_file(), f"Missing parquet listed in sealed manifest: {fp}"
                assert int(fp.stat().st_size) == int(ent["size_bytes"])
                assert sha256_file(fp) == ent["sha256"]
                covered_rescued.add(fp.relative_to(DEFAULT_RESCUE_OUT_ROOT).as_posix())
        disk_rescued = sorted(
            p.relative_to(DEFAULT_RESCUE_OUT_ROOT).as_posix()
            for p in DEFAULT_RESCUE_OUT_ROOT.rglob("*")
            if p.is_file()
        )
        assert sorted(covered_rescued) == disk_rescued

        ds1_p = sealed_root / "manifests" / "V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
        ds1_doc = json.loads(ds1_p.read_text(encoding="utf-8"))
        extra_ents = [
            e for e in ds1_doc["entries"] if e["rel_path"].startswith("intraday_1m_extra/")
        ]
        assert len(extra_ents) >= 5, (
            f"Expected >= 5 intraday_1m_extra entries, got {len(extra_ents)}"
        )
        for ent in extra_ents:
            fp = sealed_root / ent["rel_path"]
            assert fp.is_file(), f"Missing intraday_1m_extra file: {fp}"
            assert int(fp.stat().st_size) == int(ent["size_bytes"])
            assert sha256_file(fp) == ent["sha256"]

    # 3. Fail-closed Mode A seal audit (< 2024-01-01T00:00:00Z, 0 violations)
    seal_audit = audit_mode_a_rescued_seal(mode_a_dir, require_complete_artifact_set=True)
    assert seal_audit["seal_passed"] is True
    assert len(seal_audit["seal_violations"]) == 0

    # 4. Strict Mode B physical & temporal isolation (>= 2024-01-01T00:00:00Z, 0 pre-2024 leaks)
    mode_b_audit = audit_mode_b_rescued_isolation(mode_b_dir, require_complete_artifact_set=True)
    assert mode_b_audit["mode_b_isolation_passed"] is True
    assert len(mode_b_audit["pre2024_leaks"]) == 0
    if manifest is not None:
        assert manifest["modeB_live_t0"]["mode_b_isolation_passed"] is True
        assert len(manifest["modeB_live_t0"]["pre2024_leaks"]) == 0

    # Verify CN 2026-08-07 partial session is explicitly flagged AND stamped at sched_close (P0-1!)
    mb_mkt = pq.read_table(mode_b_dir / "market_session_1m_rescued_fp64.parquet").to_pandas()
    cn_aug7 = mb_mkt[(mb_mkt["market"] == "CN") & (mb_mkt["session_date"] == "2026-08-07")]
    assert len(cn_aug7) == 1
    assert bool(cn_aug7["is_partial_session"].iloc[0]) is True
    assert int(cn_aug7["close_window_avail_ts_ns"].iloc[0]) == -1
    assert int(cn_aug7["close_window_avail_flag"].iloc[0]) == 0
    assert int(cn_aug7["era_tag"].iloc[0]) == int(EraTag.STALE_PIT)
    cn_aug7_sched_close = (
        int(dt.datetime.fromisoformat("2026-08-07T07:00:00+00:00").timestamp()) * 1_000_000_000
    )
    assert int(cn_aug7["avail_ts_ns"].iloc[0]) == cn_aug7_sched_close
    assert int(cn_aug7["max_clean_avail_ts_ns"].iloc[0]) < cn_aug7_sched_close

    # Pass 4C P1-1: Verify live CN 2026-08-07 checkpoints carry causal last_obs_slot & staleness!
    mb_cp = pq.read_table(mode_b_dir / "market_intraday_checkpoints_fp64.parquet").to_pandas()
    assert "last_obs_slot" in mb_cp.columns and "is_stale_checkpoint" in mb_cp.columns
    cn_aug7_cp = mb_cp[(mb_cp["market"] == "CN") & (mb_cp["session_date"] == "2026-08-07")]
    assert len(cn_aug7_cp) >= 1
    stale_aug7 = cn_aug7_cp[cn_aug7_cp["checkpoint_slot"] > 51]
    fresh_aug7 = cn_aug7_cp[cn_aug7_cp["checkpoint_slot"] <= 51]
    if not stale_aug7.empty:
        assert bool(stale_aug7["is_stale_checkpoint"].all())
        assert bool((stale_aug7["last_obs_slot"] == 51).all())
    assert bool((~fresh_aug7["is_stale_checkpoint"]).all())

    # Pass 4C P1-4: Verify 0% cross-ticker avail_ts_ns shift on live US per-asset shard!
    us_shard_p = mode_a_dir / "per_asset_session_rescued" / "us_2000_2023_rescued_fp32.parquet"
    if not us_shard_p.is_file():
        us_shard_p = (
            DEFAULT_RESCUE_OUT_ROOT.parents[1]
            / "intraday_1m_extra"
            / "modeA_pre2024"
            / "per_asset_session_rescued"
            / "us_2000_2023_rescued_fp32.parquet"
        )
    assert us_shard_p.is_file(), f"Missing live US per-asset shard: {us_shard_p}"
    us_sh = pq.read_table(
        us_shard_p,
        columns=["is_partial_session", "avail_ts_ns", "close_window_avail_ts_ns"],
    ).to_pandas()
    non_part = us_sh[~us_sh["is_partial_session"]]
    assert len(non_part) > 0
    assert bool((non_part["avail_ts_ns"] == non_part["close_window_avail_ts_ns"]).all())

    # Verify explicit partial session detail, US 2023 March DST clocks, engines_used, 0-byte total!
    dst_mar10_ns = (
        int(dt.datetime.fromisoformat("2023-03-10T21:00:00+00:00").timestamp()) * 1_000_000_000
    )
    dst_mar13_ns = (
        int(dt.datetime.fromisoformat("2023-03-13T20:00:00+00:00").timestamp()) * 1_000_000_000
    )
    if manifest is not None:
        assert manifest.get("engines_used") == ["duckdb"]
        ga_m = manifest["gate_a_positive_control"]
        assert ga_m["passed"] is True
        assert float(ga_m["causal_max_morning_abs_diff"]) == 0.0
        assert float(ga_m["truncation_max_morning_abs_diff"]) == 0.0
        assert ga_m["aux_fields_identical"] is True
        assert float(ga_m["crypto_mutation_max_abs_diff"]) == 0.0
        for fc_m in manifest.get("feeder_checks", []):
            assert int(fc_m["shard_batches_tested"]) >= 1
        actual_total_bytes = sum(
            int(p.stat().st_size) for p in DEFAULT_RESCUE_OUT_ROOT.rglob("*") if p.is_file()
        )
        assert int(manifest["total_written_bytes"]) == actual_total_bytes
        assert int(manifest["total_bytes_excluding_manifest"]) == (
            actual_total_bytes - int(manifest_path.stat().st_size)
        )
        # Pass 5C P1-1: Verify 100% of ALL non-master files (parquets, archive catalogs,
        # sub-manifests) are cryptographically hashed in manifest_1m_sha256.json with 0-byte parity!
        all_art_hashes = manifest.get("all_artifact_hashes", {})
        disk_non_master = sorted(
            p.relative_to(DEFAULT_RESCUE_OUT_ROOT).as_posix()
            for p in DEFAULT_RESCUE_OUT_ROOT.rglob("*")
            if p.is_file() and p.resolve() != manifest_path.resolve()
        )
        assert sorted(all_art_hashes.keys()) == disk_non_master
        assert "modeA_pre2024/archive_catalog_modeA.json" in all_art_hashes
        assert "modeB_live_t0/archive_catalog_modeB.json" in all_art_hashes
        assert "modeA_pre2024/manifest_1m_sha256.json" in all_art_hashes
        assert "modeB_live_t0/manifest_1m_sha256.json" in all_art_hashes
        assert sum(int(v["size_bytes"]) for v in all_art_hashes.values()) == int(
            manifest["total_bytes_excluding_manifest"]
        )
        for rel_k, meta_k in all_art_hashes.items():
            fp_k = DEFAULT_RESCUE_OUT_ROOT / rel_k
            assert int(fp_k.stat().st_size) == int(meta_k["size_bytes"])
            assert sha256_file(fp_k) == str(meta_k["sha256"])
        assert (
            manifest["modeA_pre2024"]["archive_catalog"]["sha256"]
            == (all_art_hashes["modeA_pre2024/archive_catalog_modeA.json"]["sha256"])
        )
        assert (
            manifest["modeB_live_t0"]["archive_catalog"]["sha256"]
            == (all_art_hashes["modeB_live_t0/archive_catalog_modeB.json"]["sha256"])
        )
        assert len(manifest.get("partial_sessions_detail", [])) >= 1
        dst_rows = {
            r["session_date"]: r for r in manifest.get("us_2023_march_dst_verification", [])
        }
        assert "2023-03-10" in dst_rows and "2023-03-13" in dst_rows
        assert int(dst_rows["2023-03-10"]["sched_close_ts_ns"]) == dst_mar10_ns
        assert int(dst_rows["2023-03-13"]["sched_close_ts_ns"]) == dst_mar13_ns
    else:
        ma_mkt = pq.read_table(
            mode_a_dir / "market_session_1m_rescued_fp64.parquet",
            columns=["market", "era_bucket", "session_date", "sched_close_ts_ns", "n_bars_1m_raw"],
        ).to_pandas()
        us_mar10 = ma_mkt[(ma_mkt["market"] == "US") & (ma_mkt["session_date"] == "2023-03-10")]
        us_mar13 = ma_mkt[(ma_mkt["market"] == "US") & (ma_mkt["session_date"] == "2023-03-13")]
        assert len(us_mar10) == 1 and len(us_mar13) == 1
        assert int(us_mar10["sched_close_ts_ns"].iloc[0]) == dst_mar10_ns
        assert int(us_mar13["sched_close_ts_ns"].iloc[0]) == dst_mar13_ns

    # Verify Crypto 1m persisted causal flags ONLY (NO retrospective is_partial_session! New P0!)
    cr_a = pq.read_table(mode_a_dir / "crypto_1m_causal_prefix_fp64.parquet").to_pandas()
    assert "open_range_avail_flags" in cr_a.columns
    assert "close_window_avail_flags" in cr_a.columns
    assert "is_partial_session" not in cr_a.columns
    assert "gap_fill_anchor_avail" in cr_a.columns
    non_unit_tod = np.abs(cr_a["cum_vol_ratio_causal"].to_numpy() - 1.0) > 1e-6
    assert int(non_unit_tod.sum()) > 100_000, "Crypto 1m must compute genuine lagged TOD ratios!"

    # Verify canonical AssetRegistryV15 join parity against master map on disk (P0-6!)
    master_idx = load_canonical_asset_uid_master_index(mode_a_only=True)
    reg_a = pq.read_table(mode_a_dir / "asset_uid_registry_modeA.parquet").to_pandas()
    reg_b = pq.read_table(mode_b_dir / "asset_uid_registry_modeB.parquet").to_pandas()
    assert "permanent_sec_key" in reg_a.columns
    assert "listing_date_iso" in reg_a.columns
    assert int(reg_a["in_master_map"].sum()) >= 8_000
    assert bool(reg_a.loc[reg_a["market"] == "CN", "in_master_map"].all())
    assert bool(reg_a.loc[reg_a["market"] == "CRYPTO", "in_master_map"].all())
    assert bool(reg_b["in_master_map"].all())
    if (3, "BTCUSDT") in master_idx:
        btc_row = reg_a[(reg_a["market"] == "CRYPTO") & (reg_a["ticker"] == "BTCUSDT")]
        assert int(btc_row["asset_uid"].iloc[0]) == master_idx[(3, "BTCUSDT")].asset_uid
    if (2, "000001.SZ") in master_idx:
        sz_row = reg_a[(reg_a["market"] == "CN") & (reg_a["ticker"] == "000001.SZ")]
        assert int(sz_row["asset_uid"].iloc[0]) == master_idx[(2, "000001.SZ")].asset_uid

    # Verify committed per-asset rows reconcile strictly to actual parquet rows (P1-9!)
    actual_committed = 0
    for m_d in (mode_a_dir, mode_b_dir):
        pa_d = m_d / "per_asset_session_rescued"
        if not pa_d.is_dir():
            pa_d = (
                DEFAULT_RESCUE_OUT_ROOT.parents[1]
                / "intraday_1m_extra"
                / m_d.name
                / "per_asset_session_rescued"
            )
        if pa_d.is_dir():
            for p_f in pa_d.glob("*.parquet"):
                actual_committed += int(pq.read_metadata(p_f).num_rows)
    if manifest is not None:
        assert manifest["per_asset_shards_committed_rows"] == actual_committed

        # 5. All 55 unique 1m archives rescued across 1992-1999, 2000-2023, and 2024->HOY
        assert manifest["catalog_summary"]["unique_1m_count"] == 55
        era_totals = manifest["era_totals"]
        assert era_totals["us_1992_1999"]["n_bars_raw"] == 626_407_882
        assert era_totals["us_2000_2023"]["n_bars_raw"] >= 2_564_000_000
        assert era_totals["cn_2006_2023"]["n_bars_raw"] >= 618_000_000
        assert (
            era_totals["crypto_pre2024"]["n_bars_raw"]
            + era_totals["crypto_pre2024"]["n_bars_mode_a_boundary_excluded"]
            == 223_200
        )
        assert era_totals["cn_2024_plus"]["n_bars_raw"] >= 122_000_000
        assert era_totals["crypto_2024_plus"]["n_bars_raw"] == 223_200
        assert (
            manifest["total_1m_bars_raw"] + manifest["total_1m_bars_mode_a_boundary_excluded"]
            == 3_932_326_404
        )
    else:
        assert actual_committed == 135_259
        era_sums = ma_mkt.groupby("era_bucket")["n_bars_1m_raw"].sum().to_dict()
        assert int(era_sums["us_1992_1999"]) == 626_407_882
        assert int(era_sums["us_2000_2023"]) >= 2_564_000_000
        assert int(era_sums["cn_2006_2023"]) >= 618_000_000
        assert 223_000 <= int(era_sums["crypto_pre2024"]) <= 223_200

    assert REPORT_PATH.is_file()
    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    assert "3,932,326,404" in report_txt
    assert "626,407,882" in report_txt
    if manifest is not None:
        assert sha256_file(manifest_path)[:16] in report_txt


@pytest.mark.parametrize(
    ("family_id", "era", "mode", "market"),
    [
        ("F1", "dataset_1926", DataMode.MODE_A_PRE2024, "US"),
        ("F2", "dataset_2000", DataMode.MODE_A_PRE2024, "US"),
        ("F3", "dataset_2000", DataMode.MODE_A_PRE2024, "CN"),
        ("F4", "dataset_2000", DataMode.MODE_A_PRE2024, "CRYPTO"),
        ("F5", "dataset_2000", DataMode.MODE_B_LIVE_T0, "CN"),
    ],
)
def test_pretrain_feeder_all_five_families_and_on_demand_raw_stream(
    family_id: str,
    era: str,
    mode: DataMode,
    market: str,
) -> None:
    """Verify V15Intraday1mPretrainFeeder + REAL DatasetEraAdapter.ingest across F1-F5 (P0-7)."""
    import torch

    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
    )

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era=era,
            data_mode=mode,
            hidden_dim=32,
            enforce_invariant_columns=True,
            reject_any_nonfinite=True,
        )
    )
    feeder = V15Intraday1mPretrainFeeder(
        DEFAULT_RESCUE_OUT_ROOT,
        dataset_era=era,
        data_mode=mode,
        family_id=family_id,
        market=market,
        dtype=np.float64,
        allow_eval_2021_2023=(mode == DataMode.MODE_A_PRE2024),
    )
    batches = list(feeder.iter_market_session_batches(batch_sessions=2048))
    assert len(batches) >= 1
    total_era_absent = 0
    total_fresh = 0
    for b in batches:
        assert b.features.dtype == np.float64
        assert np.all(np.isfinite(b.features))
        assert b.family_id == family_id
        # REAL DatasetEraAdapter.ingest validation (P0-7!)
        typed = adapter.ingest(
            features=torch.from_numpy(b.features),
            asset_uid=torch.from_numpy(b.asset_uid),
            market_id=torch.from_numpy(b.market_id),
            instrument_type=torch.from_numpy(b.instrument_type),
            decision_ts_ns=torch.from_numpy(b.decision_ts_ns),
            public_avail_ts_ns=torch.from_numpy(b.public_avail_ts_ns),
            presence_flags=torch.from_numpy(b.presence_flags),
            absent_reason=torch.from_numpy(b.absent_reason),
        )
        assert int(typed.features.shape[-1]) == len(PER_ASSET_SESSION_FEATURE_COLS)
        total_era_absent += int(b.metadata.get("era_absent_rows", 0))
        total_fresh += int(b.metadata.get("fresh_1m_rows", 0))
        if mode == DataMode.MODE_A_PRE2024:
            assert int(b.public_avail_ts_ns.max()) < SEAL_CUTOFF_TS_NS
            assert max(b.session_dates) < SEAL_DATE_ISO
        else:
            assert min(b.session_dates) >= SEAL_DATE_ISO

    assert total_fresh > 0
    if era == "dataset_1926" and market == "US":
        assert total_era_absent > 16_000  # honest pre-1992 [ERA_ABSENT]=-1 preserved!
    elif era == "dataset_2000" and market == "CN" and mode == DataMode.MODE_A_PRE2024:
        # P1-7: Verified CN 2000-2005 sessions (1,442 real sessions) carry honest [ERA_ABSENT]=-1!
        assert total_era_absent == 1442
    else:
        assert total_era_absent == 0

    # Also test REAL per-asset (T, N, F) shards through DatasetEraAdapter.ingest (F1-F5!)
    shard_batches = list(feeder.iter_per_asset_session_batches(batch_sessions=16))[:2]
    assert len(shard_batches) >= 1, f"Expected >= 1 real committed shard batch for {family_id}"
    for s_b in shard_batches:
        assert s_b.features.ndim == 3
        assert s_b.listing_epoch_id is not None
        adapter.ingest(
            features=torch.from_numpy(s_b.features),
            asset_uid=torch.from_numpy(s_b.asset_uid),
            market_id=torch.from_numpy(s_b.market_id),
            instrument_type=torch.from_numpy(s_b.instrument_type),
            decision_ts_ns=torch.from_numpy(s_b.decision_ts_ns),
            public_avail_ts_ns=torch.from_numpy(s_b.public_avail_ts_ns),
            listing_epoch_id=torch.from_numpy(s_b.listing_epoch_id),
            presence_flags=torch.from_numpy(s_b.presence_flags),
            absent_reason=torch.from_numpy(s_b.absent_reason),
        )

    # Also verify daily lagged TOD profile + on-demand raw 1m streaming (including Dec 31 boundary!)
    if family_id == "F1":
        tod_prof = feeder.load_lagged_tod_profile("2023-06-15", scope="per_asset")
        assert tod_prof is not None and tod_prof.shape == (390,)
        cr_raw = (
            DEFAULT_STATE_ROOT
            / "dataset_v11_crypto_24x7_pre2024"
            / "CRYPTO/precios_multiresolucion/1m/sample_real_1m.parquet"
        )
        if cr_raw.is_file():
            cr_feeder = V15Intraday1mPretrainFeeder(
                DEFAULT_RESCUE_OUT_ROOT,
                dataset_era="dataset_2000",
                data_mode=DataMode.MODE_A_PRE2024,
                family_id="F4",
                market="CRYPTO",
                allow_eval_2021_2023=True,
            )
            sess_out = cr_feeder.stream_raw_1m_session_causal(
                cr_raw, ticker="BTCUSDT", session_date="2023-12-15"
            )
            assert sess_out.features.shape == (1440, len(CAUSAL_1M_FEATURE_NAMES))
            assert sess_out.tod_profile_scope == "same_asset"
            assert sess_out.gap_fill_anchor_avail is True
            assert np.all(np.isfinite(sess_out.features))
            # P0-4: 2023-12-31 streams all 1,439 eligible minutes cleanly without raising!
            dec31_out = cr_feeder.stream_raw_1m_session_causal(
                cr_raw, ticker="BTCUSDT", session_date="2023-12-31"
            )
            assert dec31_out.features.shape == (1439, len(CAUSAL_1M_FEATURE_NAMES))
            assert int(dec31_out.avail_ts_ns[-1]) < SEAL_CUTOFF_TS_NS
            assert dec31_out.is_partial_session is True
            assert dec31_out.close_window_avail_ts_ns == -1


# ---------------------------------------------------------------------------
# 7. Pass 1C Targeted Regression Suite (ALL 7 P0 + 11 P1 + 3 P2 Findings!)
# ---------------------------------------------------------------------------


def test_p0_1_partial_session_and_after_hours_counter_clock(tmp_path: Path) -> None:
    """P0-1: Partial early-ending tape withholds close window; after-hours advances avail clock."""
    # 1. Partial CN day ending at 10:21 Shanghai (02:21 UTC, 279 min before 15:00 close!)
    t_am = int(dt.datetime.fromisoformat("2026-08-07T01:30:00+00:00").timestamp())
    ts_part = t_am * 1_000_000_000 + np.arange(52, dtype=np.int64) * 60_000_000_000  # 09:30..10:21
    n = ts_part.shape[0]
    tbl_p = pa.table(
        {
            "ticker": pa.array(["000001.SZ"] * n, type=pa.string()),
            "timestamp_utc": pa.array(ts_part, type=pa.timestamp("ns", tz="UTC")),
            "session_date": pa.array(["2026-08-07"] * n, type=pa.string()),
            "session_type": pa.array(np.zeros(n, dtype=np.int8)),
            "open": pa.array(np.full(n, 10.0, dtype=np.float64)),
            "high": pa.array(np.full(n, 10.1, dtype=np.float64)),
            "low": pa.array(np.full(n, 9.9, dtype=np.float64)),
            "close": pa.array(np.full(n, 10.05, dtype=np.float64)),
            "volume": pa.array(np.full(n, 5000.0, dtype=np.float64)),
        }
    )
    pq_part = tmp_path / "cn_partial_2026.parquet"
    pq.write_table(tbl_p, pq_part)
    res_p = rescue_single_1m_parquet_file(
        pq_part, market="CN", era_bucket="cn_2024_plus", enforce_mode_a_seal=False, engine="duckdb"
    )
    row = res_p["market_day_rows"][0]
    assert row["is_partial_session"] is True
    assert row["session_status"] == "PARTIAL_EARLY_END"
    assert int(row["era_tag"]) == int(EraTag.STALE_PIT)
    assert int(row["close_window_avail_flag"]) == 0
    assert int(row["close_window_avail_ts_ns"]) == -1
    assert int(row["avail_ts_ns"]) == (
        int(dt.datetime.fromisoformat("2026-08-07T07:00:00+00:00").timestamp()) * 1_000_000_000
    )
    assert row["mean_close_15m_ret"] == 0.0
    assert row["mean_close_30m_ret"] == 0.0

    # 2. Complete US day + rejected after-hours print at 17:00 ET (21:00 UTC -> avail 21:01 UTC):
    # avail_ts_ns MUST be >= 21:01 UTC while close_window_avail_ts_ns stays 16:00 ET (20:00 UTC)!
    us = _make_us_rth_session(session_date="2023-06-15", n_minutes=390, seed=13)
    ah_ts = int(dt.datetime.fromisoformat("2023-06-15T21:00:00+00:00").timestamp()) * 1_000_000_000
    ts_all = np.append(us["ts_ns"], ah_ts)
    st_all = np.append(us["session_type"], np.int8(2))  # after-hours -> rejected
    tbl_ah = pa.table(
        {
            "ticker": pa.array(["AAPL"] * 391, type=pa.string()),
            "timestamp_utc": pa.array(ts_all, type=pa.timestamp("ns", tz="UTC")),
            "session_date": pa.array(["2023-06-15"] * 391, type=pa.string()),
            "session_type": pa.array(st_all),
            "open": pa.array(np.append(us["open"], 100.0)),
            "high": pa.array(np.append(us["high"], 100.5)),
            "low": pa.array(np.append(us["low"], 99.5)),
            "close": pa.array(np.append(us["close"], 100.0)),
            "volume": pa.array(np.append(us["volume"], 1000.0)),
        }
    )
    pq_ah = tmp_path / "us_afterhours_2023.parquet"
    pq.write_table(tbl_ah, pq_ah)
    res_ah = rescue_single_1m_parquet_file(
        pq_ah, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    row_ah = res_ah["market_day_rows"][0]
    sched_close_ns = (
        int(dt.datetime.fromisoformat("2023-06-15T20:00:00+00:00").timestamp()) * 1_000_000_000
    )
    ah_avail_ns = ah_ts + 60_000_000_000
    assert row_ah["is_partial_session"] is False
    assert int(row_ah["close_window_avail_ts_ns"]) == sched_close_ns
    assert int(row_ah["avail_ts_ns"]) >= ah_avail_ns
    assert int(row_ah["n_bars_1m_raw"]) == 391
    assert int(row_ah["n_bars_1m_clean"]) == 390


def test_p0_2_checkpoint_existence_and_minute_alignment(tmp_path: Path) -> None:
    """P0-2: Afternoon-only print creates NO morning checkpoint; 09:34:30 bar is quarantined."""
    day = iso_to_epoch_day("2023-06-15")
    # 1. Standalone mode: only slot 389 (15:59 ET) printed -> NO 09:35 open_5m row!
    cp_aft, _ = build_causal_checkpoints_and_tod_tables(
        "US", {(day, 389): [1000.0, 100_000.0, 1e-4, 500.0, 1.0]}, enforce_mode_a_seal=True
    )
    assert "open_5m" not in set(cp_aft["checkpoint_name"].tolist())
    assert "close" in set(cp_aft["checkpoint_name"].tolist())
    # Calendar mode: removing 15:59 print leaves 09:35 open_5m row completely unchanged!
    cp_cal_with, _ = build_causal_checkpoints_and_tod_tables(
        "US",
        {(day, 389): [1000.0, 100_000.0, 1e-4, 500.0, 1.0]},
        session_calendar_days=[day],
        enforce_mode_a_seal=True,
    )
    cp_cal_without, _ = build_causal_checkpoints_and_tod_tables(
        "US", {}, session_calendar_days=[day], enforce_mode_a_seal=True
    )
    r_with = cp_cal_with[cp_cal_with["checkpoint_name"] == "open_5m"].iloc[0]
    r_without = cp_cal_without[cp_cal_without["checkpoint_name"] == "open_5m"].iloc[0]
    assert int(r_with["prefix_bar_obs"]) == int(r_without["prefix_bar_obs"]) == 0
    assert float(r_with["prefix_volume"]) == float(r_without["prefix_volume"]) == 0.0

    # 2. Unaligned US bar at 09:34:30 (completes 09:35:30!) quarantined in BOTH scalar & DuckDB!
    t_093430 = (
        int(dt.datetime.fromisoformat("2023-06-15T13:34:30+00:00").timestamp()) * 1_000_000_000
    )
    t_093000 = (
        int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    )
    ts_m = np.array([t_093000, t_093430], dtype=np.int64)
    cl = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_m,
        open_p=np.array([100.0, 100.0]),
        high_p=np.array([101.0, 105.0]),
        low_p=np.array([99.0, 99.0]),
        close_p=np.array([100.0, 105.0]),
        volume=np.array([1000.0, 1000.0]),
        enforce_mode_a_seal=True,
    )
    assert bool(cl.keep_mask[0]) is True
    assert bool(cl.keep_mask[1]) is False
    assert (int(cl.flags[1]) & int(BadTickFlag.MISALIGNED_TIMESTAMP)) != 0
    assert cl.counts["n_misaligned"] == 1

    # Also verify through DuckDB SQL
    pq_mis = tmp_path / "us_misaligned.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL", "AAPL"]),
                "timestamp_utc": pa.array(ts_m, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15", "2023-06-15"]),
                "session_type": pa.array(np.zeros(2, dtype=np.int8)),
                "open": pa.array([100.0, 100.0]),
                "high": pa.array([101.0, 105.0]),
                "low": pa.array([99.0, 99.0]),
                "close": pa.array([100.0, 105.0]),
                "volume": pa.array([1000.0, 1000.0]),
            }
        ),
        pq_mis,
    )
    res_mis = rescue_single_1m_parquet_file(
        pq_mis, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    assert res_mis["file_stats"]["n_bad_misaligned"] == 1
    assert res_mis["file_stats"]["n_bars_clean"] == 1


def test_p0_3_duckdb_disordered_input_and_future_shock_zero_leak(tmp_path: Path) -> None:
    """P0-3: Codex exact counterexample 09:30, 15:00, 09:31, 09:32 in DuckDB + shuffled parity."""

    def _mk_disordered(p1500: float, fname: str) -> Path:
        t0930 = (
            int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
        )
        t1500 = (
            int(dt.datetime.fromisoformat("2023-06-15T19:00:00+00:00").timestamp()) * 1_000_000_000
        )
        t0931 = t0930 + 60_000_000_000
        t0932 = t0930 + 120_000_000_000
        ts = np.array([t0930, t1500, t0931, t0932], dtype=np.int64)
        px = np.array([100.0, p1500, 100.0, 100.0], dtype=np.float64)
        out_p = tmp_path / fname
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["AAPL"] * 4),
                    "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
                    "session_date": pa.array(["2023-06-15"] * 4),
                    "session_type": pa.array(np.zeros(4, dtype=np.int8)),
                    "open": pa.array(px),
                    "high": pa.array(px),
                    "low": pa.array(px),
                    "close": pa.array(px),
                    "volume": pa.array(np.full(4, 1000.0)),
                }
            ),
            out_p,
        )
        return out_p

    res_a = rescue_single_1m_parquet_file(
        _mk_disordered(100.0, "d_a.parquet"),
        market="US",
        era_bucket="us_2000_2023",
        enforce_mode_a_seal=True,
        engine="duckdb",
    )
    res_b = rescue_single_1m_parquet_file(
        _mk_disordered(110.0, "d_b.parquet"),
        market="US",
        era_bucket="us_2000_2023",
        enforce_mode_a_seal=True,
        engine="duckdb",
    )
    assert res_a["file_stats"]["n_bars_clean"] == 4
    assert res_b["file_stats"]["n_bars_clean"] == 4
    cp_a, _ = build_causal_checkpoints_and_tod_tables(
        "US", res_a["day_slot_tod"], enforce_mode_a_seal=True
    )
    cp_b, _ = build_causal_checkpoints_and_tod_tables(
        "US", res_b["day_slot_tod"], enforce_mode_a_seal=True
    )
    rv_a = float(cp_a[cp_a["checkpoint_name"] == "open_5m"]["prefix_mean_rv_1m"].iloc[0])
    rv_b = float(cp_b[cp_b["checkpoint_name"] == "open_5m"]["prefix_mean_rv_1m"].iloc[0])
    assert rv_a == 0.0
    assert rv_b == 0.0  # literal 0.000e+00 change!

    # Also test full random shuffle invariance across DuckDB and NumPy
    us = _make_us_rth_session(n_minutes=60, seed=77)
    rng = np.random.default_rng(1234)
    perm = rng.permutation(60)
    p_sorted = tmp_path / "us_sorted.parquet"
    p_shuf = tmp_path / "us_shuffled.parquet"
    for p_dst, idx_o in ((p_sorted, np.arange(60)), (p_shuf, perm)):
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["MSFT"] * 60),
                    "timestamp_utc": pa.array(
                        us["ts_ns"][idx_o], type=pa.timestamp("ns", tz="UTC")
                    ),
                    "session_date": pa.array(["2023-06-15"] * 60),
                    "session_type": pa.array(us["session_type"][idx_o]),
                    "open": pa.array(us["open"][idx_o]),
                    "high": pa.array(us["high"][idx_o]),
                    "low": pa.array(us["low"][idx_o]),
                    "close": pa.array(us["close"][idx_o]),
                    "volume": pa.array(us["volume"][idx_o]),
                }
            ),
            p_dst,
        )
    for eng in ("duckdb", "numpy"):
        r_s = rescue_single_1m_parquet_file(
            p_sorted, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        r_u = rescue_single_1m_parquet_file(
            p_shuf, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        for col in PER_ASSET_SESSION_FEATURE_COLS:
            assert float(r_s["kept_asset_sessions"][col][0]) == pytest.approx(
                float(r_u["kept_asset_sessions"][col][0]), abs=1e-13
            ), f"Shuffled mismatch on {eng}/{col}"


def test_p0_4_malformed_vendor_bar_end_and_consistent_dec31_boundary(tmp_path: Path) -> None:
    """P0-4: Malformed 23:59:30Z vendor end NEVER sneaks past Mode A seal; Dec 31 streams 1439m."""
    t_2359 = int(dt.datetime.fromisoformat("2023-12-31T23:59:00+00:00").timestamp()) * 1_000_000_000
    bad_end = t_2359 + 30_000_000_000  # malformed 23:59:30Z!
    # Contractual avail is ALWAYS 2024-01-01T00:00:00Z == SEAL_CUTOFF_TS_NS
    avail = bar_avail_ts_ns("CRYPTO", np.array([t_2359]), bar_end_ts_ns=np.array([bad_end]))
    assert int(avail[0]) == SEAL_CUTOFF_TS_NS

    # Scalar cleaner fails closed under Mode A seal AND quarantines MALFORMED_BAR_END_TS otherwise
    with pytest.raises(SealViolationError):
        clean_1m_bars(
            market="CRYPTO",
            session_date="2023-12-31",
            ts_ns=np.array([t_2359]),
            bar_end_ts_ns=np.array([bad_end]),
            open_p=np.array([42000.0]),
            high_p=np.array([42100.0]),
            low_p=np.array([41900.0]),
            close_p=np.array([42050.0]),
            volume=np.array([10.0]),
            enforce_mode_a_seal=True,
        )
    cl_b = clean_1m_bars(
        market="CRYPTO",
        session_date="2023-12-31",
        ts_ns=np.array([t_2359]),
        bar_end_ts_ns=np.array([bad_end]),
        open_p=np.array([42000.0]),
        high_p=np.array([42100.0]),
        low_p=np.array([41900.0]),
        close_p=np.array([42050.0]),
        volume=np.array([10.0]),
        enforce_mode_a_seal=False,
    )
    assert bool(cl_b.keep_mask[0]) is False
    assert (int(cl_b.flags[0]) & int(BadTickFlag.MALFORMED_BAR_END_TS)) != 0

    # DuckDB also excludes 23:59 from Mode A cleanly (0 clean bars) and rejects malformed end
    pq_cr = tmp_path / "cr_bad_end.parquet"
    t_2358 = t_2359 - 60_000_000_000
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT", "BTCUSDT", "BTCUSDT"]),
                "session_date": pa.array(["2023-12-31"] * 3),
                "bar_start_ts_ms": pa.array(
                    [t_2358 // 1_000_000 - 60_000, t_2358 // 1_000_000, t_2359 // 1_000_000]
                ),
                "bar_end_ts_ms": pa.array(
                    [
                        t_2358 // 1_000_000 - 1,  # valid 23:57 bar
                        t_2358 // 1_000_000 + 30_000,  # malformed 23:58:30 bar!
                        bad_end // 1_000_000,  # malformed 23:59:30 boundary bar!
                    ]
                ),
                "open": pa.array([42000.0] * 3),
                "high": pa.array([42100.0] * 3),
                "low": pa.array([41900.0] * 3),
                "close": pa.array([42050.0] * 3),
                "volume": pa.array([10.0] * 3),
            }
        ),
        pq_cr,
    )
    res_d = rescue_single_1m_parquet_file(
        pq_cr,
        market="CRYPTO",
        era_bucket="crypto_pre2024",
        enforce_mode_a_seal=True,
        engine="duckdb",
    )
    assert res_d["file_stats"]["n_bars_mode_a_boundary_excluded"] == 1
    assert res_d["file_stats"]["n_bad_malformed_end"] == 1
    assert res_d["file_stats"]["n_bars_clean"] == 1


def test_p0_5_daily_tod_append_invariance_and_scope_alignment(tmp_path: Path) -> None:
    """P0-5: Appending day 22 MUST leave day 21 TOD bit-identical (ratio 2.0, never 1.0)."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import get_exchange_open_days

    days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-05-01"), iso_to_epoch_day("2023-06-30")
    )[:22]
    slot_map_21: dict[tuple[int, int], list[float]] = {}
    for i in range(20):
        for sl in range(5):
            slot_map_21[(days[i], sl)] = [100.0, 10_000.0, 1e-5, 100.0, 10.0]  # 10/asset
    # Day 21 (index 20): volume 200 total (20/asset -> ratio 2.0!)
    for sl in range(5):
        slot_map_21[(days[20], sl)] = [200.0, 20_000.0, 1e-5, 200.0, 10.0]

    _, tod_21 = build_causal_checkpoints_and_tod_tables("US", slot_map_21, enforce_mode_a_seal=True)
    # Append day 22 (index 21) and rebuild!
    slot_map_22 = dict(slot_map_21)
    for sl in range(5):
        slot_map_22[(days[21], sl)] = [999.0, 99_900.0, 1e-5, 999.0, 10.0]
    _, tod_22 = build_causal_checkpoints_and_tod_tables("US", slot_map_22, enforce_mode_a_seal=True)

    d21_a = tod_21[tod_21["effective_from_epoch_day"] == days[20]].sort_values("rth_slot")
    d21_b = tod_22[tod_22["effective_from_epoch_day"] == days[20]].sort_values("rth_slot")
    assert len(d21_a) == 5 and len(d21_b) == 5
    assert np.array_equal(
        d21_a["lagged_20d_mean_vol"].to_numpy(), d21_b["lagged_20d_mean_vol"].to_numpy()
    )
    assert np.array_equal(
        d21_a["lagged_20d_per_asset_vol"].to_numpy(), d21_b["lagged_20d_per_asset_vol"].to_numpy()
    )
    # Per-asset scope == 10.0 while market-total scope == 100.0 (exact 10x alignment!)
    assert float(d21_b["lagged_20d_per_asset_vol"].iloc[0]) == pytest.approx(10.0)
    assert float(d21_b["lagged_20d_mean_vol"].iloc[0]) == pytest.approx(100.0)


def test_p0_6_canonical_asset_uid_factory_golden_parity() -> None:
    """P0-6: Standalone canonical factories reproduce exact BLAKE2b golden UIDs."""
    btc_desc, in_m_btc = resolve_canonical_asset_descriptor("CRYPTO", "BTCUSDT", master_index={})
    sz_desc, in_m_sz = resolve_canonical_asset_descriptor("CN", "000001.SZ", master_index={})
    assert in_m_btc is False and in_m_sz is False
    assert btc_desc.asset_uid == 2626583740041916216
    assert sz_desc.asset_uid == 4297604397865826020
    reg = AssetRegistryV15()
    reg.register(btc_desc)
    reg.register(sz_desc)
    assert len(reg) == 2


def test_p1_1_accepted_tick_jump_rule_both_sequences_in_sql_and_numpy(tmp_path: Path) -> None:
    """P1-1: Both [100, 200, 101] and [100, 200, 200] match clean_1m_bars bit-exact in SQL/NumPy."""
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    ts = t0 + np.arange(3, dtype=np.int64) * 60_000_000_000

    for name, closes, exp_clean, exp_jumps in (
        ("revert", np.array([100.0, 200.0, 101.0]), 2, 1),  # keeps 100 & 101, rejects 200!
        ("sustained", np.array([100.0, 200.0, 200.0]), 1, 2),  # keeps 100, rejects BOTH 200s!
    ):
        opens = closes.copy()
        cl = clean_1m_bars(
            market="US",
            session_date="2023-06-15",
            ts_ns=ts,
            open_p=opens,
            high_p=closes,
            low_p=closes,
            close_p=closes,
            volume=np.full(3, 1000.0),
            enforce_mode_a_seal=True,
        )
        assert cl.counts["n_clean"] == exp_clean
        assert cl.counts["n_extreme_jump"] == exp_jumps

        pq_p = tmp_path / f"jmp_{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["AAPL"] * 3),
                    "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
                    "session_date": pa.array(["2023-06-15"] * 3),
                    "session_type": pa.array(np.zeros(3, dtype=np.int8)),
                    "open": pa.array(opens),
                    "high": pa.array(closes),
                    "low": pa.array(closes),
                    "close": pa.array(closes),
                    "volume": pa.array(np.full(3, 1000.0)),
                }
            ),
            pq_p,
        )
        for eng in ("duckdb", "numpy"):
            res = rescue_single_1m_parquet_file(
                pq_p, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
            )
            assert res["file_stats"]["n_bars_clean"] == exp_clean, f"{eng}/{name}"
            assert res["file_stats"]["n_bad_extreme_jump"] == exp_jumps, f"{eng}/{name}"
            # On sustained [100, 200, 200], RV MUST be 0 (NO ln(2)^2 leak!)
            if name == "sustained":
                assert float(res["kept_asset_sessions"]["rv_1m"][0]) == 0.0


def test_p1_2_closed_holiday_and_1992_1400_et_early_closes(tmp_path: Path) -> None:
    """P1-2: Reject Christmas Day US print; reject 14:30 ET on 1992-11-27 & 1992-12-24."""
    assert US_NYSE_EARLY_CLOSES_1400_ET == frozenset({"1992-11-27", "1992-12-24"})

    # 1. Christmas Day 2023-12-25 labeled RTH (session_type=0) MUST be rejected!
    t_xmas = int(dt.datetime.fromisoformat("2023-12-25T15:00:00+00:00").timestamp()) * 1_000_000_000
    cl_x = clean_1m_bars(
        market="US",
        session_date="2023-12-25",
        ts_ns=np.array([t_xmas]),
        open_p=np.array([100.0]),
        high_p=np.array([101.0]),
        low_p=np.array([99.0]),
        close_p=np.array([100.5]),
        volume=np.array([500.0]),
        session_type=np.array([0], dtype=np.int8),
        enforce_mode_a_seal=True,
    )
    assert cl_x.is_open_day is False
    assert cl_x.counts["n_clean"] == 0
    assert cl_x.counts["n_outside_session"] == 1

    # 2. 1992-11-27 & 1992-12-24 (EST = UTC-5, 14:00 ET close -> 13:59 valid, 14:30 rejected!)
    for d_iso in ("1992-11-27", "1992-12-24"):
        t_1359 = (
            int(dt.datetime.fromisoformat(f"{d_iso}T18:59:00+00:00").timestamp()) * 1_000_000_000
        )
        t_1430 = (
            int(dt.datetime.fromisoformat(f"{d_iso}T19:30:00+00:00").timestamp()) * 1_000_000_000
        )
        ts2 = np.array([t_1359, t_1430], dtype=np.int64)
        cl_92 = clean_1m_bars(
            market="US",
            session_date=d_iso,
            ts_ns=ts2,
            open_p=np.array([50.0, 50.0]),
            high_p=np.array([50.5, 50.5]),
            low_p=np.array([49.5, 49.5]),
            close_p=np.array([50.1, 50.2]),
            volume=np.array([1000.0, 1000.0]),
            enforce_mode_a_seal=True,
        )
        assert cl_92.is_half_day is True
        assert cl_92.scheduled_close_min == 840
        assert bool(cl_92.keep_mask[0]) is True
        assert bool(cl_92.keep_mask[1]) is False
        assert cl_92.counts["n_after_half_day"] == 1

        pq_92 = tmp_path / f"us_{d_iso}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["IBM", "IBM"]),
                    "timestamp_utc": pa.array(ts2, type=pa.timestamp("ns", tz="UTC")),
                    "session_date": pa.array([d_iso, d_iso]),
                    "session_type": pa.array(np.zeros(2, dtype=np.int8)),
                    "open": pa.array([50.0, 50.0]),
                    "high": pa.array([50.5, 50.5]),
                    "low": pa.array([49.5, 49.5]),
                    "close": pa.array([50.1, 50.2]),
                    "volume": pa.array([1000.0, 1000.0]),
                }
            ),
            pq_92,
        )
        res_92 = rescue_single_1m_parquet_file(
            pq_92, market="US", era_bucket="us_1992_1999", enforce_mode_a_seal=True, engine="duckdb"
        )
        assert res_92["file_stats"]["n_bars_clean"] == 1
        assert res_92["file_stats"]["n_bad_after_half_day"] == 1


def test_p1_3_cn_auction_241_slots_and_lunch_continuity(tmp_path: Path) -> None:
    """P1-3: CN 09:30 -> slot 0, 09:31 -> slot 1, 13:00 excluded; lunch resets jump/OFI/rough."""
    assert CN_REGULAR_SLOTS == 241
    # Bars: 09:30 (auction), 09:31 (AM), 11:30 (C=100), 13:00 (excl!), 13:01 (PM O=110, C=109)
    t_0930 = int(dt.datetime.fromisoformat("2023-06-15T01:30:00+00:00").timestamp()) * 1_000_000_000
    t_0931 = t_0930 + 60_000_000_000
    t_1130 = int(dt.datetime.fromisoformat("2023-06-15T03:30:00+00:00").timestamp()) * 1_000_000_000
    t_1300 = int(dt.datetime.fromisoformat("2023-06-15T05:00:00+00:00").timestamp()) * 1_000_000_000
    t_1301 = t_1300 + 60_000_000_000
    ts = np.array([t_0930, t_0931, t_1130, t_1300, t_1301], dtype=np.int64)
    o = np.array([99.0, 100.0, 100.0, 105.0, 110.0])
    h = np.array([100.0, 100.5, 100.5, 106.0, 110.5])
    lo = np.array([99.0, 99.5, 99.5, 104.0, 108.5])
    c = np.array([100.0, 100.0, 100.0, 105.0, 109.0])
    v = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0])

    out = extract_causal_1m_session_features(
        market="CN",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v,
        enforce_mode_a_seal=True,
    )
    # 13:00 excluded -> 4 clean bars in distinct slots [0, 1, 120, 121]!
    assert out.cleaner_counts["n_clean"] == 4
    assert out.cleaner_counts["n_outside_session"] == 1
    assert out.rth_slot.tolist() == [0, 1, 120, 121]
    assert out.is_auction_bar.tolist() == [True, False, False, False]

    # At 13:01 (index 3): PM open=110, close=109 -> negative return AND negative tick sign (-1)!
    # Notice bars 0..2 had signed_dv = [+d0, 0, 0]; bar 3 MUST have -d3 (NOT +d3 from 109 > 100!)
    f_idx = {k: i for i, k in enumerate(out.feature_names)}
    assert float(out.features[3, f_idx["r_1m"]]) == pytest.approx(math.log(109.0 / 110.0))
    # Signed flow dropped from +d0/(d0+d1+d2) at bar 2 to (+d0 - d3)/(d0+d1+d2+d3) < 0 at bar 3!
    assert float(out.features[3, f_idx["ofi_1m"]]) < 0.0


def test_p1_4_opening_completeness_and_rollup_finalized_vs_provisional(tmp_path: Path) -> None:
    """P1-4: First bar at 10:00 sets NO opening flags; 3m prefix emits 0 finalized 5m bars."""
    t_1000 = int(dt.datetime.fromisoformat("2023-06-15T14:00:00+00:00").timestamp()) * 1_000_000_000
    out_late = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=np.array([t_1000]),
        open_p=np.array([100.0]),
        high_p=np.array([105.0]),
        low_p=np.array([100.0]),
        close_p=np.array([105.0]),
        volume=np.array([1000.0]),
        enforce_mode_a_seal=True,
    )
    f_idx = {k: i for i, k in enumerate(out_late.feature_names)}
    assert int(out_late.open_range_avail_flags[0]) == 0
    assert float(out_late.features[0, f_idx["open_5m_ret"]]) == 0.0
    assert float(out_late.features[0, f_idx["open_15m_ret"]]) == 0.0
    assert float(out_late.features[0, f_idx["open_30m_ret"]]) == 0.0

    # Rollup on 3-minute prefix (09:30..09:32) vs 5-minute finalized bar (09:30..09:34)
    us5 = _make_us_rth_session(n_minutes=5, seed=3)
    cl3 = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=us5["ts_ns"][:3],
        open_p=us5["open"][:3],
        high_p=us5["high"][:3],
        low_p=us5["low"][:3],
        close_p=us5["close"][:3],
        volume=us5["volume"][:3],
    )
    r3_fin = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=us5["ts_ns"][:3],
        rth_slot=cl3.rth_slot,
        open_p=us5["open"][:3],
        high_p=us5["high"][:3],
        low_p=us5["low"][:3],
        close_p=us5["close"][:3],
        volume=us5["volume"][:3],
        scales_minutes=(5,),
        include_provisional=False,
    )
    assert len(r3_fin["5m"]["close"]) == 0  # provisional 3m bar NOT emitted as finalized!
    r3_prov = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=us5["ts_ns"][:3],
        rth_slot=cl3.rth_slot,
        open_p=us5["open"][:3],
        high_p=us5["high"][:3],
        low_p=us5["low"][:3],
        close_p=us5["close"][:3],
        volume=us5["volume"][:3],
        scales_minutes=(5,),
        include_provisional=True,
    )
    assert len(r3_prov["5m"]["close"]) == 1
    assert bool(r3_prov["5m"]["is_finalized"][0]) is False


def test_p1_5_unified_ofi_checkpoint_matches_session_on_flat_bars(tmp_path: Path) -> None:
    """P1-5: 1 uptick + 4 flat equal-dollar bars -> BOTH checkpoint & session OFI == 1.0."""
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    ts5 = t0 + np.arange(5, dtype=np.int64) * 60_000_000_000
    pq_p = tmp_path / "flat_ofi.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 5),
                "timestamp_utc": pa.array(ts5, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"] * 5),
                "session_type": pa.array(np.zeros(5, dtype=np.int8)),
                "open": pa.array([100.0, 101.0, 101.0, 101.0, 101.0]),
                "high": pa.array([101.0, 101.0, 101.0, 101.0, 101.0]),
                "low": pa.array([100.0, 101.0, 101.0, 101.0, 101.0]),
                "close": pa.array([101.0, 101.0, 101.0, 101.0, 101.0]),
                "volume": pa.array([1000.0] * 5),
            }
        ),
        pq_p,
    )
    res = rescue_single_1m_parquet_file(
        pq_p, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    cp, _ = build_causal_checkpoints_and_tod_tables(
        "US", res["day_slot_tod"], enforce_mode_a_seal=True
    )
    sess_ofi = float(res["kept_asset_sessions"]["ofi_1m"][0])
    cp_ofi = float(cp[cp["checkpoint_name"] == "open_5m"]["prefix_ofi_1m"].iloc[0])
    assert sess_ofi == pytest.approx(1.0, abs=1e-14)
    assert cp_ofi == pytest.approx(1.0, abs=1e-14)


def test_p1_6_cross_archive_gap_fill_anchor_and_quarantined_close(tmp_path: Path) -> None:
    """P1-6: Cross-year accepted close yields gap_fill=1.0; quarantined bad close is ignored."""
    t_d1 = int(dt.datetime.fromisoformat("2022-12-30T14:30:00+00:00").timestamp()) * 1_000_000_000
    t_d2 = int(dt.datetime.fromisoformat("2023-01-03T14:30:00+00:00").timestamp()) * 1_000_000_000
    p1 = tmp_path / "y2022.parquet"
    p2 = tmp_path / "y2023.parquet"
    # Day 1: clean bar close=100.0, followed by quarantined spike close=999.0!
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL", "AAPL"]),
                "timestamp_utc": pa.array(
                    [t_d1, t_d1 + 60_000_000_000], type=pa.timestamp("ns", tz="UTC")
                ),
                "session_date": pa.array(["2022-12-30", "2022-12-30"]),
                "session_type": pa.array(np.zeros(2, dtype=np.int8)),
                "open": pa.array([100.0, 999.0]),
                "high": pa.array([100.0, 999.0]),
                "low": pa.array([100.0, 999.0]),
                "close": pa.array([100.0, 999.0]),
                "volume": pa.array([1000.0, 1000.0]),
            }
        ),
        p1,
    )
    # Day 2: open=110, low=100 -> gap=+10, fill=(110-100)/10 = 1.0!
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"]),
                "timestamp_utc": pa.array([t_d2], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-01-03"]),
                "session_type": pa.array(np.zeros(1, dtype=np.int8)),
                "open": pa.array([110.0]),
                "high": pa.array([111.0]),
                "low": pa.array([100.0]),
                "close": pa.array([105.0]),
                "volume": pa.array([1000.0]),
            }
        ),
        p2,
    )
    r1 = rescue_single_1m_parquet_file(
        p1, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    # Accepted last close MUST be 100.0 (ignoring quarantined 999.0!)
    assert r1["last_accepted_close_by_ticker"]["AAPL"][1] == pytest.approx(100.0)
    r2 = rescue_single_1m_parquet_file(
        p2,
        market="US",
        era_bucket="us_2000_2023",
        enforce_mode_a_seal=True,
        prior_close_by_ticker=r1["last_accepted_close_by_ticker"],
        engine="duckdb",
    )
    assert float(r2["kept_asset_sessions"]["gap_fill_ratio"][0]) == pytest.approx(1.0)
    assert bool(r2["kept_asset_sessions"]["gap_fill_anchor_avail"][0]) is True


def test_p1_7_cn_absence_bridge_covers_verified_2000_2005_without_holidays() -> None:
    """P1-7: CN absence bridge covers verified 2000-2005 XSHG sessions and excludes holidays."""
    df = build_pre1992_era_absent_bridge()
    cn = df[df["market"] == "CN"]
    cn_2000_2005 = cn[cn["session_date"] >= "2000-01-01"]
    assert len(cn_2000_2005) == 1442
    # Chinese National Day Oct 1, 2001 (Monday) was a holiday -> MUST NOT be invented!
    assert "2001-10-01" not in set(cn_2000_2005["session_date"].tolist())
    assert int(cn["n_bars_1m_raw"].sum()) == 0


def test_p1_8_strict_auditors_tod_clock_gate_and_enum_rejection(tmp_path: Path) -> None:
    """P1-8: Empty dirs fail closed; 2024 row w/ 2023 clock fails Mode B; EraTag.FRESH rejected."""
    # 1. Empty Mode A & Mode B dirs MUST fail closed!
    empty_a = tmp_path / "emptyA"
    empty_b = tmp_path / "emptyB"
    empty_a.mkdir()
    empty_b.mkdir()
    assert audit_mode_a_rescued_seal(empty_a)["seal_passed"] is False
    assert audit_mode_b_rescued_isolation(empty_b)["mode_b_isolation_passed"] is False

    # 2. Mode B auditor MUST reject a 2024-labeled row carrying a 2023 avail_ts_ns!
    t_2023 = int(dt.datetime.fromisoformat("2023-12-29T21:00:00+00:00").timestamp()) * 1_000_000_000
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["CN"]),
                "session_date": pa.array(["2024-01-02"]),
                "session_epoch_day": pa.array([iso_to_epoch_day("2024-01-02")], type=pa.int32()),
                "avail_ts_ns": pa.array([t_2023], type=pa.int64()),  # 2023 clock leak!
            }
        ),
        empty_b / "market_session_1m_rescued_fp64.parquet",
    )
    b_res = audit_mode_b_rescued_isolation(empty_b, require_complete_artifact_set=False)
    assert b_res["mode_b_isolation_passed"] is False
    assert any(v.get("col") == "avail_ts_ns" for v in b_res["pre2024_leaks"])

    # 3. load_lagged_tod_profile MUST enforce profile_avail_ts_ns < session_open_ts_ns!
    mode_a_tod = tmp_path / "tod_test" / "modeA_pre2024"
    mode_a_tod.mkdir(parents=True)
    t_after_open = (
        int(dt.datetime.fromisoformat("2023-06-15T15:00:00+00:00").timestamp()) * 1_000_000_000
    )
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["US"]),
                "effective_from_date": pa.array(["2023-06-15"]),
                "profile_avail_ts_ns": pa.array([t_after_open], type=pa.int64()),
                "rth_slot": pa.array([0], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([500.0], type=pa.float32()),
                "lagged_20d_per_asset_vol": pa.array([50.0], type=pa.float32()),
            }
        ),
        mode_a_tod / "causal_tod_20d_profiles_fp32.parquet",
    )
    f_tod = V15Intraday1mPretrainFeeder(
        tmp_path / "tod_test",
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        allow_eval_2021_2023=True,
    )
    assert f_tod.load_lagged_tod_profile("2023-06-15") is None  # blocked by profile_avail_ts_ns!

    # 4. Unrelated enum EraTag.FRESH (value == 1) MUST raise ValueError (never select Mode B!)
    with pytest.raises(ValueError, match="Unsupported foreign Enum"):
        V15Intraday1mPretrainFeeder(
            tmp_path / "tod_test",
            dataset_era="dataset_2000",
            data_mode=EraTag.FRESH,
            market="US",
        )


def test_p1_10_discovery_errors_and_multi_archive_crypto_merge(tmp_path: Path) -> None:
    """P1-10: Discovery surfaces corrupt parquet errors; multi-archive crypto merges cleanly."""
    import importlib.util

    # 1. Corrupt parquet in discovery root -> surfaced in discovery_errors (not silently dropped!)
    fake_state = tmp_path / "state"
    bad_dir = fake_state / "multiframe_market_lake_v10" / "US" / "1m"
    bad_dir.mkdir(parents=True)
    (bad_dir / "2023.parquet").write_bytes(b"NOT_A_VALID_PARQUET")
    cat = discover_intraday_archives(state_root=fake_state, workspace_root=tmp_path / "nowork")
    assert cat["discovery_error_count"] == 1
    assert "2023.parquet" in cat["discovery_errors"][0]["path"]

    # 2. Multi-archive Crypto merge preserves rows from BOTH archives + checks content fingerprint!
    spec = importlib.util.spec_from_file_location(
        "rescue_cli_mod", REPO_ROOT / "scripts" / "v15_rescue_1m_intraday_layer.py"
    )
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    cr1 = _make_crypto_session(session_date="2023-12-10", n_minutes=10, seed=1)
    cr2 = _make_crypto_session(session_date="2023-12-11", n_minutes=10, seed=2)
    p_c1 = tmp_path / "cr_part1.parquet"
    p_c2 = tmp_path / "cr_part2.parquet"
    for dst, cr, d_s in ((p_c1, cr1, "2023-12-10"), (p_c2, cr2, "2023-12-11")):
        pq.write_table(
            pa.table(
                {
                    "symbol": pa.array(["BTCUSDT"] * 10),
                    "session_date": pa.array([d_s] * 10),
                    "bar_start_ts_ms": pa.array(cr["ts_ns"] // 1_000_000),
                    "bar_end_ts_ms": pa.array(cr["bar_end_ts_ns"] // 1_000_000),
                    "open": pa.array(cr["open"]),
                    "high": pa.array(cr["high"]),
                    "low": pa.array(cr["low"]),
                    "close": pa.array(cr["close"]),
                    "volume": pa.array(cr["volume"]),
                    "quote_volume": pa.array(cr["quote_volume"]),
                    "taker_buy_quote_volume": pa.array(cr["taker_buy_quote_volume"]),
                }
            ),
            dst,
        )
    out_cr = tmp_path / "out_cr" / "crypto_merged.parquet"
    m_res = cli_mod._materialize_crypto_1m_prefix_table(
        [p_c1, p_c2],
        out_cr,
        out_root=tmp_path / "out_cr",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    assert m_res["num_rows"] == 20  # BOTH archives preserved (not overwritten to 10!)
    assert m_res["row_conservation_ok"] is True

    # 3. Same-size content replacement changes _file_content_fingerprint!
    f_fp = tmp_path / "same_size.bin"
    f_fp.write_bytes(b"A" * 128)
    fp1 = cli_mod._file_content_fingerprint(f_fp)
    f_fp.write_bytes(b"B" * 128)
    fp2 = cli_mod._file_content_fingerprint(f_fp)
    assert fp1 != fp2


def test_p1_11_and_p2_1_missing_cols_fp32_overflow_and_exact_running_high(tmp_path: Path) -> None:
    """P1-11: Missing feature cols & FP32 1e39 overflow raise fail-closed; P2-1 exact 0.0 dd."""
    root = tmp_path / "feeder_check"
    ma_dir = root / "modeA_pre2024"
    ma_dir.mkdir(parents=True)
    t_ok = int(dt.datetime.fromisoformat("2023-06-15T20:00:00+00:00").timestamp()) * 1_000_000_000

    # 1. Missing feature column MUST raise KeyError (never silently narrow!)
    base_cols: dict[str, Any] = {
        "market": pa.array(["US"]),
        "session_date": pa.array(["2023-06-15"]),
        "session_epoch_day": pa.array([iso_to_epoch_day("2023-06-15")], type=pa.int32()),
        "avail_ts_ns": pa.array([t_ok], type=pa.int64()),
        "era_tag": pa.array([int(EraTag.FRESH)], type=pa.int8()),
        "intraday_1m_avail": pa.array([1], type=pa.int8()),
        "absent_reason": pa.array([int(LabelAbsentReason.OK)], type=pa.int16()),
    }
    for c in PER_ASSET_SESSION_FEATURE_COLS[:-1]:  # omit last column!
        base_cols[f"mean_{c}"] = pa.array([0.0], type=pa.float64())
    pq.write_table(pa.table(base_cols), ma_dir / "market_session_1m_rescued_fp64.parquet")
    f_miss = V15Intraday1mPretrainFeeder(
        root,
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        dtype=np.float32,
        allow_eval_2021_2023=True,
    )
    with pytest.raises(KeyError, match="Missing 1 required"):
        list(f_miss.iter_market_session_batches())

    # 2. Finite FP64 1e39 overflowing to +Inf in FP32 MUST raise ValueError fail-closed!
    base_cols[f"mean_{PER_ASSET_SESSION_FEATURE_COLS[-1]}"] = pa.array([1e39], type=pa.float64())
    pq.write_table(pa.table(base_cols), ma_dir / "market_session_1m_rescued_fp64.parquet")
    with pytest.raises(ValueError, match="NON-FINITE FEATURE VIOLATION after cast"):
        list(f_miss.iter_market_session_batches())

    # 3. P2-1: Exact 0.0 drawdown on flat price 100.0 in DuckDB (no sid*64.0 float cancellation!)
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    pq_flat = tmp_path / "flat_dd.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 5),
                "timestamp_utc": pa.array(
                    t0 + np.arange(5, dtype=np.int64) * 60_000_000_000,
                    type=pa.timestamp("ns", tz="UTC"),
                ),
                "session_date": pa.array(["2023-06-15"] * 5),
                "session_type": pa.array(np.zeros(5, dtype=np.int8)),
                "open": pa.array([100.0] * 5),
                "high": pa.array([100.0] * 5),
                "low": pa.array([100.0] * 5),
                "close": pa.array([100.0] * 5),
                "volume": pa.array([1000.0] * 5),
            }
        ),
        pq_flat,
    )
    res_f = rescue_single_1m_parquet_file(
        pq_flat, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    assert float(res_f["kept_asset_sessions"]["max_dd_from_high"][0]) == 0.0


# ---------------------------------------------------------------------------
# 8. Deterministic Hypothesis Bug-to-Property & Implicit-Invariants Suite (#1694)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN", "CRYPTO"])
def test_prop_prefix_causality_and_fp64_identities_hypothesis(market: str) -> None:
    """Property (#1694): Arbitrary sessions satisfy 0.000e+00 prefix causality & FP64 identities."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=1, max_value=10_000),
        scale_exp=st.integers(min_value=-3, max_value=5),
        cutoff_frac=st.floats(
            min_value=0.15, max_value=0.80, allow_nan=False, allow_infinity=False
        ),
        vol_mult=st.one_of(
            st.floats(min_value=2.0, max_value=200.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([1e151, 1e200, 1e295]),
        ),
        px_mult=st.floats(min_value=1.05, max_value=1.40, allow_nan=False, allow_infinity=False),
    )
    def _check(
        seed: int, scale_exp: int, cutoff_frac: float, vol_mult: float, px_mult: float
    ) -> None:
        rng = np.random.default_rng(seed)
        n = 48
        scale = float(10.0**scale_exp)
        if market == "US":
            t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp())
            ts_ns = t0 * 1_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
            tod = np.full(390, 5000.0, dtype=np.float64)
        elif market == "CN":
            t0 = int(dt.datetime.fromisoformat("2023-06-15T01:30:00+00:00").timestamp())
            ts_ns = t0 * 1_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
            tod = np.full(CN_REGULAR_SLOTS, 5000.0, dtype=np.float64)
        else:
            t0 = int(dt.datetime.fromisoformat("2023-12-15T00:00:00+00:00").timestamp())
            ts_ns = t0 * 1_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
            tod = np.full(1440, 5000.0, dtype=np.float64)
        rets = rng.normal(0.0, 0.004, size=n)
        closes = scale * np.exp(np.cumsum(rets))
        opens = np.empty(n, dtype=np.float64)
        opens[0] = scale
        opens[1:] = closes[:-1]
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0, 0.002, size=n))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0, 0.002, size=n))
        vols = rng.uniform(10.0, 10000.0, size=n)
        s_date = "2023-12-15" if market == "CRYPTO" else "2023-06-15"

        out_a = extract_causal_1m_session_features(
            market=market,
            session_date=s_date,
            ts_ns=ts_ns,
            open_p=opens,
            high_p=highs,
            low_p=lows,
            close_p=closes,
            volume=vols,
            prev_session_close=scale * 0.99,
            tod_vol_profile=tod,
            enforce_mode_a_seal=True,
        )
        m = max(1, min(n - 2, int(n * cutoff_frac)))
        c_b, o_b, h_b, l_b, v_b = (
            closes.copy(),
            opens.copy(),
            highs.copy(),
            lows.copy(),
            vols.copy(),
        )
        c_b[m + 1 :] *= px_mult
        o_b[m + 1 :] *= px_mult
        h_b[m + 1 :] *= px_mult
        l_b[m + 1 :] *= px_mult
        with np.errstate(over="ignore"):
            v_b[m + 1 :] = np.minimum(v_b[m + 1 :] * vol_mult, 1e300)
        out_b = extract_causal_1m_session_features(
            market=market,
            session_date=s_date,
            ts_ns=ts_ns,
            open_p=o_b,
            high_p=h_b,
            low_p=l_b,
            close_p=c_b,
            volume=v_b,
            prev_session_close=scale * 0.99,
            tod_vol_profile=tod,
            enforce_mode_a_seal=True,
        )
        # Strict 0.000e+00 prefix causality invariant across ALL 36 features
        assert float(np.max(np.abs(out_a.features[: m + 1] - out_b.features[: m + 1]))) == 0.0
        # Exact mathematical invariants in FP64
        idx = {name: i for i, name in enumerate(CAUSAL_1M_FEATURE_NAMES)}
        rv = out_a.features[:, idx["rv_1m"]]
        rs_p = out_a.features[:, idx["rs_pos"]]
        rs_n = out_a.features[:, idx["rs_neg"]]
        jv = out_a.features[:, idx["jv_1m"]]
        ofi = out_a.features[:, idx["ofi_1m"]]
        dd = out_a.features[:, idx["running_dd_from_high"]]
        assert np.all(np.isfinite(out_a.features))
        assert np.allclose(rs_p + rs_n, rv, rtol=1e-13, atol=1e-15)
        assert bool(np.all(jv >= 0.0))
        assert bool(np.all((ofi >= -1.0 - 1e-12) & (ofi <= 1.0 + 1e-12)))
        assert bool(np.all(dd <= 1e-15))

    _check()


def test_prop_duckdb_permutation_and_jump_parity_hypothesis(tmp_path: Path) -> None:
    """Property (#1694): Arbitrary bar permutations & jump patterns match SQL == NumPy exactly."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, max_examples=15, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=1, max_value=50_000),
        jump_idx=st.integers(min_value=2, max_value=12),
        sustained=st.booleans(),
        perm_seed=st.integers(min_value=1, max_value=50_000),
    )
    def _check(seed: int, jump_idx: int, sustained: bool, perm_seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = 18
        t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp())
        ts_ns = t0 * 1_000_000_000 + np.arange(n, dtype=np.int64) * 60_000_000_000
        closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n)))
        opens = np.empty(n, dtype=np.float64)
        opens[0] = 100.0
        opens[1:] = closes[:-1]
        # Inject extreme unsplit jump (+120% -> |log_ret| ~ 0.79 > 0.50), either spike or sustained
        closes[jump_idx] = closes[jump_idx - 1] * 2.2
        if sustained and jump_idx + 1 < n:
            closes[jump_idx + 1] = closes[jump_idx]
        opens[jump_idx] = closes[jump_idx - 1]
        if jump_idx + 1 < n:
            opens[jump_idx + 1] = closes[jump_idx]
        highs = np.maximum(opens, closes) + 0.1
        lows = np.maximum(np.minimum(opens, closes) - 0.1, 0.01)
        vols = rng.uniform(500.0, 5000.0, size=n)

        # Reference NumPy cleaner & extractor
        ref_out = extract_causal_1m_session_features(
            market="US",
            session_date="2023-06-15",
            ts_ns=ts_ns,
            open_p=opens,
            high_p=highs,
            low_p=lows,
            close_p=closes,
            volume=vols,
            enforce_mode_a_seal=True,
        )

        # Permuted DuckDB parquet
        perm = np.random.default_rng(perm_seed).permutation(n)
        pq_p = tmp_path / f"perm_{seed}_{perm_seed}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["TEST"] * n),
                    "timestamp_utc": pa.array(ts_ns[perm], type=pa.timestamp("ns", tz="UTC")),
                    "session_date": pa.array(["2023-06-15"] * n),
                    "session_type": pa.array(np.zeros(n, dtype=np.int8)),
                    "open": pa.array(opens[perm]),
                    "high": pa.array(highs[perm]),
                    "low": pa.array(lows[perm]),
                    "close": pa.array(closes[perm]),
                    "volume": pa.array(vols[perm]),
                }
            ),
            pq_p,
        )
        res_sql = rescue_single_1m_parquet_file(
            pq_p, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
        )
        assert res_sql["file_stats"]["n_bars_clean"] == ref_out.features.shape[0]
        assert res_sql["file_stats"]["n_bad_extreme_jump"] == int(
            ref_out.cleaner_counts["n_extreme_jump"]
        )
        ks = res_sql["kept_asset_sessions"]
        idx = {name: i for i, name in enumerate(CAUSAL_1M_FEATURE_NAMES)}
        assert np.isclose(
            float(ks["rv_1m"][0]), float(ref_out.features[-1, idx["rv_1m"]]), rtol=1e-11, atol=1e-13
        )
        assert np.isclose(
            float(ks["ofi_1m"][0]),
            float(ref_out.features[-1, idx["ofi_1m"]]),
            rtol=1e-11,
            atol=1e-13,
        )
        assert np.isclose(
            float(ks["max_dd_from_high"][0]),
            float(np.min(ref_out.features[:, idx["running_dd_from_high"]])),
            rtol=1e-11,
            atol=1e-13,
        )

    _check()


def test_prop_daily_tod_append_invariance_and_mode_a_boundary_hypothesis() -> None:
    """Property (#1694): Daily TOD append causes 0.000e+00 drift; Mode A & enum gates hold."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from mars_titan.v15.contracts.types import InstrumentType, MarketId
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        _normalize_data_mode,
        get_exchange_open_days,
    )

    # 1. Universal foreign-IntEnum rejection invariant (P1-8)
    for bad_enum in (
        EraTag.FRESH,
        EraTag.STALE_PIT,
        EraTag.ERA_ABSENT,
        MarketId.US_EQ,
        MarketId.CN_A,
        MarketId.CRYPTO_24X7,
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.CRYPTO_SPOT,
        LabelAbsentReason.OK,
    ):
        with pytest.raises((TypeError, ValueError)):
            _normalize_data_mode(bad_enum)  # type: ignore[arg-type]

    # 2. Daily TOD append invariance across arbitrary volume sequences & future shocks (P0-5)
    open_days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-03-01"), iso_to_epoch_day("2023-05-01")
    )[:30]

    @settings(derandomize=True, max_examples=15, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=1, max_value=20_000),
        extra_days=st.integers(min_value=1, max_value=6),
        shock=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False),
    )
    def _check_tod(seed: int, extra_days: int, shock: float) -> None:
        rng = np.random.default_rng(seed)
        n_base = 22
        base_map: dict[tuple[int, int], list[float]] = {}
        for d in open_days[:n_base]:
            for sl in (0, 5, 195):
                v = float(rng.uniform(100.0, 50_000.0))
                base_map[(d, sl)] = [v, v * 100.0, 1e-4, 0.0, 10.0]
        ext_map = dict(base_map)
        for d in open_days[n_base : n_base + extra_days]:
            for sl in (0, 5, 195):
                v = float(rng.uniform(100.0, 50_000.0)) * shock
                ext_map[(d, sl)] = [v, v * 100.0, 1e-4, 0.0, 10.0]

        _, tod_a = build_causal_checkpoints_and_tod_tables(
            "US", base_map, enforce_mode_a_seal=True, min_obs=5
        )
        _, tod_b = build_causal_checkpoints_and_tod_tables(
            "US", ext_map, enforce_mode_a_seal=True, min_obs=5
        )
        d_chk = open_days[n_base - 1]
        sub_a = tod_a[tod_a["effective_from_epoch_day"] == d_chk].sort_values("rth_slot")
        sub_b = tod_b[tod_b["effective_from_epoch_day"] == d_chk].sort_values("rth_slot")
        assert np.array_equal(
            sub_a["lagged_20d_mean_vol"].to_numpy(), sub_b["lagged_20d_mean_vol"].to_numpy()
        )
        assert np.array_equal(
            sub_a["lagged_20d_per_asset_vol"].to_numpy(),
            sub_b["lagged_20d_per_asset_vol"].to_numpy(),
        )
        assert bool(np.all(tod_b["profile_avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))

    _check_tod()

    # 3. Mode A boundary & malformed bar-end duration property (P0-4)
    @settings(derandomize=True, max_examples=20, deadline=None, database=None)
    @given(
        bad_dur_ms=st.integers(min_value=-5000, max_value=120_000).filter(
            lambda x: x not in (59_999, 60_000)
        )
    )
    def _check_bend(bad_dur_ms: int) -> None:
        t_start = SEAL_CUTOFF_TS_NS - 120_000_000_000  # 23:58:00Z
        bar_end = np.array([t_start + bad_dur_ms * 1_000_000], dtype=np.int64)
        cl = clean_1m_bars(
            market="CRYPTO",
            session_date="2023-12-31",
            ts_ns=np.array([t_start], dtype=np.int64),
            open_p=np.array([42_000.0]),
            high_p=np.array([42_050.0]),
            low_p=np.array([41_990.0]),
            close_p=np.array([42_020.0]),
            volume=np.array([10.0]),
            bar_end_ts_ns=bar_end,
            enforce_mode_a_seal=True,
        )
        assert (int(cl.flags[0]) & int(BadTickFlag.MALFORMED_BAR_END_TS)) != 0
        assert not bool(cl.keep_mask[0])

    _check_bend()


# ---------------------------------------------------------------------------
# 9. Pass 2C Closure Regressions & Hypothesis Bug-to-Property Suites (#1721)
# ---------------------------------------------------------------------------


def _load_cli_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rescue_cli_mod_pass2c", REPO_ROOT / "scripts" / "v15_rescue_1m_intraday_layer.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pass2c_p0_1_partial_session_finalization_clock_and_zero_tolerance(tmp_path: Path) -> None:
    """Pass 2C P0-1: Partial row waits for scheduled close; 15:55 ET US tape is PARTIAL."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import session_close_ts_ns

    # 1. US tape ending at 15:55 ET (385 bars, last bar 15:54 completing 15:55 -> 5m short!)
    us_385 = _make_us_rth_session(session_date="2023-06-15", n_minutes=385, seed=91)
    p_385 = tmp_path / "us_1555.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 385),
                "timestamp_utc": pa.array(us_385["ts_ns"], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"] * 385),
                "session_type": pa.array(us_385["session_type"]),
                "open": pa.array(us_385["open"]),
                "high": pa.array(us_385["high"]),
                "low": pa.array(us_385["low"]),
                "close": pa.array(us_385["close"]),
                "volume": pa.array(us_385["volume"]),
            }
        ),
        p_385,
    )
    sched_close = session_close_ts_ns("US", iso_to_epoch_day("2023-06-15"))
    for eng in ("duckdb", "numpy"):
        res = rescue_single_1m_parquet_file(
            p_385, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        row = res["market_day_rows"][0]
        assert row["is_partial_session"] is True
        assert row["session_status"] == "PARTIAL_EARLY_END"
        assert int(row["avail_ts_ns"]) == sched_close  # NOT 15:55 ET!
        assert int(row["max_clean_avail_ts_ns"]) < sched_close
        assert int(row["close_window_avail_ts_ns"]) == -1

    # Scalar extractor also enforces zero tolerance & stamps final summary at sched_close
    sc_out = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=us_385["ts_ns"],
        open_p=us_385["open"],
        high_p=us_385["high"],
        low_p=us_385["low"],
        close_p=us_385["close"],
        volume=us_385["volume"],
        enforce_mode_a_seal=True,
    )
    assert sc_out.is_partial_session is True
    assert int(sc_out.session_summary["avail_ts_ns"]) == sched_close
    assert sc_out.close_window_avail_ts_ns == -1


def test_pass2c_p0_2_production_afternoon_only_final_day_zero_morning_drift(
    tmp_path: Path,
) -> None:
    """Pass 2C P0-2: Valid vs invalid 15:59 print on final day -> 0.000e+00 drift at 09:35 & TOD."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import get_exchange_open_days

    days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-06-01"), iso_to_epoch_day("2023-06-15")
    )[:5]
    base_days = days[:4]
    final_day = days[4]
    final_iso = epoch_day_to_iso(final_day)

    def _run_prod_flow(afternoon_price: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows: list[dict[str, Any]] = []
        for d in base_days:
            d_iso = epoch_day_to_iso(d)
            us = _make_us_rth_session(session_date=d_iso, n_minutes=390, seed=d)
            for i in range(390):
                rows.append(
                    {
                        "ticker": "AAPL",
                        "timestamp_utc": us["ts_ns"][i],
                        "session_date": d_iso,
                        "session_type": 0,
                        "open": us["open"][i],
                        "high": us["high"][i],
                        "low": us["low"][i],
                        "close": us["close"][i],
                        "volume": us["volume"][i],
                    }
                )
        # Final trading date has ONLY a single 15:59 ET print (valid vs invalid price!)
        t_1559 = (
            int(dt.datetime.fromisoformat(f"{final_iso}T19:59:00+00:00").timestamp())
            * 1_000_000_000
        )
        rows.append(
            {
                "ticker": "AAPL",
                "timestamp_utc": t_1559,
                "session_date": final_iso,
                "session_type": 0,
                "open": afternoon_price,
                "high": afternoon_price,
                "low": afternoon_price,
                "close": afternoon_price,
                "volume": 5000.0,
            }
        )
        df = pd.DataFrame(rows)
        p_in = tmp_path / f"p02_{int(afternoon_price)}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(df["ticker"].tolist()),
                    "timestamp_utc": pa.array(
                        df["timestamp_utc"].to_numpy(dtype=np.int64),
                        type=pa.timestamp("ns", tz="UTC"),
                    ),
                    "session_date": pa.array(df["session_date"].tolist()),
                    "session_type": pa.array(df["session_type"].to_numpy(dtype=np.int8)),
                    "open": pa.array(df["open"].to_numpy(dtype=np.float64)),
                    "high": pa.array(df["high"].to_numpy(dtype=np.float64)),
                    "low": pa.array(df["low"].to_numpy(dtype=np.float64)),
                    "close": pa.array(df["close"].to_numpy(dtype=np.float64)),
                    "volume": pa.array(df["volume"].to_numpy(dtype=np.float64)),
                }
            ),
            p_in,
        )
        res = rescue_single_1m_parquet_file(
            p_in, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
        )
        # Exact production CLI checkpoint/TOD invocation (Pass 3C P0-1: tape_end_ts_ns=None!)
        return build_causal_checkpoints_and_tod_tables(
            "US",
            res["day_slot_tod"],
            tod_window_sessions=20,
            min_obs=3,
            enforce_mode_a_seal=True,
            session_calendar_days=None,
            tape_end_ts_ns=None,
        )

    cp_valid, tod_valid = _run_prod_flow(100.0)
    cp_invalid, tod_invalid = _run_prod_flow(-10.0)
    # 09:35 open_5m on final_day MUST NOT exist in EITHER case!
    morn_v = cp_valid[
        (cp_valid["session_epoch_day"] == final_day) & (cp_valid["checkpoint_name"] == "open_5m")
    ]
    morn_i = cp_invalid[
        (cp_invalid["session_epoch_day"] == final_day)
        & (cp_invalid["checkpoint_name"] == "open_5m")
    ]
    assert len(morn_v) == 0 and len(morn_i) == 0
    # TOD rows for effective_from <= final_day MUST be bit-identical in both cases!
    tv_f = tod_valid[tod_valid["effective_from_epoch_day"] <= final_day].sort_values(
        ["effective_from_epoch_day", "rth_slot"]
    )
    ti_f = tod_invalid[tod_invalid["effective_from_epoch_day"] <= final_day].sort_values(
        ["effective_from_epoch_day", "rth_slot"]
    )
    assert len(tv_f) == len(ti_f) and len(tv_f) > 0
    assert np.array_equal(
        tv_f["lagged_20d_mean_vol"].to_numpy(), ti_f["lagged_20d_mean_vol"].to_numpy()
    )


def test_pass2c_p0_3_numpy_row_group_split_and_fail_closed_duckdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass 2C P0-3: 2-RG witness in NumPy gives 0.000e+00 drift; engine='duckdb' fails closed."""
    import mars_titan.v15.data_pipeline.intraday_1m_rescue as eng_mod

    t0930 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    t0931 = t0930 + 60_000_000_000
    t1500 = int(dt.datetime.fromisoformat("2023-06-15T19:00:00+00:00").timestamp()) * 1_000_000_000

    def _write_2rg(tk_1500: str, fname: str) -> Path:
        p = tmp_path / fname
        schema = pa.schema(
            [
                ("ticker", pa.string()),
                ("timestamp_utc", pa.timestamp("ns", tz="UTC")),
                ("session_date", pa.string()),
                ("session_type", pa.int8()),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
            ]
        )
        rg1 = pa.table(
            {
                "ticker": ["A", tk_1500],
                "timestamp_utc": [t0930, t1500],
                "session_date": ["2023-06-15", "2023-06-15"],
                "session_type": np.zeros(2, dtype=np.int8),
                "open": [100.0, 100.0],
                "high": [100.0, 100.0],
                "low": [100.0, 100.0],
                "close": [100.0, 100.0],
                "volume": [1000.0, 1000.0],
            },
            schema=schema,
        )
        rg2 = pa.table(
            {
                "ticker": ["A"],
                "timestamp_utc": [t0931],
                "session_date": ["2023-06-15"],
                "session_type": np.zeros(1, dtype=np.int8),
                "open": [101.0],
                "high": [101.0],
                "low": [101.0],
                "close": [101.0],
                "volume": [1000.0],
            },
            schema=schema,
        )
        with pq.ParquetWriter(p, schema) as w:
            w.write_table(rg1)
            w.write_table(rg2)
        return p

    p_a = _write_2rg("A", "rg_a.parquet")
    p_b = _write_2rg("B", "rg_b.parquet")
    expected_rv = 0.5 * (math.log(101.0 / 100.0) ** 2)

    for eng in ("numpy", "duckdb"):
        ra = rescue_single_1m_parquet_file(
            p_a, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        rb = rescue_single_1m_parquet_file(
            p_b, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        assert ra["file_stats"]["engine_used"] == eng
        assert rb["file_stats"]["engine_used"] == eng
        cp_a, _ = build_causal_checkpoints_and_tod_tables(
            "US", ra["day_slot_tod"], enforce_mode_a_seal=True
        )
        cp_b, _ = build_causal_checkpoints_and_tod_tables(
            "US", rb["day_slot_tod"], enforce_mode_a_seal=True
        )
        rv_a = float(cp_a[cp_a["checkpoint_name"] == "open_5m"]["prefix_mean_rv_1m"].iloc[0])
        rv_b = float(cp_b[cp_b["checkpoint_name"] == "open_5m"]["prefix_mean_rv_1m"].iloc[0])
        assert rv_a == pytest.approx(expected_rv, abs=1e-15)
        assert rv_b == rv_a  # 0.000e+00 drift when 15:00 ticker mutates A -> B!

    # Explicit engine="duckdb" MUST raise RuntimeError if DuckDB unavailable (never silent fallback)
    monkeypatch.setattr(eng_mod, "_duckdb", None)
    with pytest.raises(RuntimeError, match="refusing silent fallback"):
        rescue_single_1m_parquet_file(
            p_a, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
        )


def test_pass2c_new_p0_crypto_no_retrospective_flag_and_gate_a_truncation(tmp_path: Path) -> None:
    """Pass 2C New P0: Crypto minute drops retrospective is_partial_session; 0.000e+00 drift."""
    cli_mod = _load_cli_module()
    cr_full = _make_crypto_session(session_date="2023-12-15", n_minutes=1440, seed=42)
    p_noon = tmp_path / "cr_noon.parquet"
    p_full = tmp_path / "cr_full.parquet"
    for dst, n_m in ((p_noon, 720), (p_full, 1440)):
        pq.write_table(
            pa.table(
                {
                    "symbol": pa.array(["BTCUSDT"] * n_m),
                    "session_date": pa.array(["2023-12-15"] * n_m),
                    "bar_start_ts_ms": pa.array(cr_full["ts_ns"][:n_m] // 1_000_000),
                    "bar_end_ts_ms": pa.array(cr_full["bar_end_ts_ns"][:n_m] // 1_000_000),
                    "open": pa.array(cr_full["open"][:n_m]),
                    "high": pa.array(cr_full["high"][:n_m]),
                    "low": pa.array(cr_full["low"][:n_m]),
                    "close": pa.array(cr_full["close"][:n_m]),
                    "volume": pa.array(cr_full["volume"][:n_m]),
                    "quote_volume": pa.array(cr_full["quote_volume"][:n_m]),
                    "taker_buy_quote_volume": pa.array(cr_full["taker_buy_quote_volume"][:n_m]),
                }
            ),
            dst,
        )
    out_noon = tmp_path / "out_n" / "crypto_1m_causal_prefix_fp64.parquet"
    out_full = tmp_path / "out_f" / "crypto_1m_causal_prefix_fp64.parquet"
    cli_mod._materialize_crypto_1m_prefix_table(
        [p_noon],
        out_noon,
        out_root=tmp_path / "out_n",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    cli_mod._materialize_crypto_1m_prefix_table(
        [p_full],
        out_full,
        out_root=tmp_path / "out_f",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    df_n = pq.read_table(out_noon).to_pandas()
    df_f = pq.read_table(out_full).to_pandas()
    assert "is_partial_session" not in df_n.columns
    assert "is_partial_session" not in df_f.columns
    # EVERY SINGLE COLUMN on rows 0..719 (incl. 00:01Z row 0!) is bit-for-bit identical!
    pd.testing.assert_frame_equal(df_n, df_f.iloc[:720].reset_index(drop=True), check_exact=True)

    # Gate A positive control also checks truncation AND all per-minute auxiliary fields!
    ga = run_gate_a_1m_positive_control()
    assert ga.passed is True
    assert ga.truncation_max_morning_abs_diff == 0.0
    assert ga.aux_fields_identical is True

    # Auditor rejects any crypto_1m_causal_prefix_fp64.parquet that adds is_partial_session
    bad_cr_dir = tmp_path / "bad_cr"
    bad_cr_dir.mkdir()
    df_bad = df_n.copy()
    df_bad["is_partial_session"] = True
    pq.write_table(
        pa.Table.from_pandas(df_bad, preserve_index=False),
        bad_cr_dir / "crypto_1m_causal_prefix_fp64.parquet",
    )
    aud = audit_mode_a_rescued_seal(bad_cr_dir, require_complete_artifact_set=False)
    assert aud["seal_passed"] is False
    assert any(
        v.get("reason") == "retrospective_session_flag_in_minute_table"
        for v in aud["seal_violations"]
    )


def test_pass2c_p0_5_crypto_strict_lt_tod_clock_and_cross_archive_raw_feeder(
    tmp_path: Path,
) -> None:
    """Pass 2C P0-5: Crypto TOD uses strict `< session_open`; cross-archive raw uses same_asset."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import session_open_ts_ns

    # 1. Consecutive Crypto days in build_causal_checkpoints_and_tod_tables -> strict `<`!
    d0 = iso_to_epoch_day("2023-12-01")
    slot_map: dict[tuple[int, int], list[float]] = {}
    for k in range(8):
        dk = d0 + k
        for sl in (0, 5, 1438, 1439):
            v = 100.0 * (k + 1)
            slot_map[(dk, sl)] = [v, v * 40000.0, 1e-4, 0.0, 1.0]
    _, tod_cr = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_map, min_obs=3, enforce_mode_a_seal=True
    )
    assert not tod_cr.empty
    for row in tod_cr.itertuples(index=False):
        s_open = session_open_ts_ns("CRYPTO", int(row.effective_from_epoch_day))
        assert int(row.profile_avail_ts_ns) < s_open  # strict `<`, NEVER `==`!

    # Reader rejects equality (profile_avail_ts_ns == session_open_ts_ns) for Crypto too!
    eq_dir = tmp_path / "eq_tod" / "modeA_pre2024"
    eq_dir.mkdir(parents=True)
    d_chk = iso_to_epoch_day("2023-12-10")
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["CRYPTO"]),
                "effective_from_date": pa.array(["2023-12-10"]),
                "effective_from_epoch_day": pa.array([d_chk], type=pa.int32()),
                "profile_avail_ts_ns": pa.array(
                    [session_open_ts_ns("CRYPTO", d_chk)], type=pa.int64()
                ),
                "rth_slot": pa.array([0], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([100.0], type=pa.float32()),
                "lagged_20d_per_asset_vol": pa.array([100.0], type=pa.float32()),
            }
        ),
        eq_dir / "causal_tod_20d_profiles_fp32.parquet",
    )
    cr_f = V15Intraday1mPretrainFeeder(
        tmp_path / "eq_tod",
        dataset_era="dataset_2000",
        data_mode="MODE_A",
        market="CRYPTO",
        allow_eval_2021_2023=True,
    )
    assert cr_f.load_lagged_tod_profile("2023-12-10") is None  # equality strictly rejected!

    # 2. Cross-archive Crypto raw feeder resolves same_asset TOD from archive A for target in B!
    raw_dir = tmp_path / "cr_split"
    raw_dir.mkdir()
    p_a = raw_dir / "archive_a.parquet"
    p_b = raw_dir / "archive_b.parquet"
    rows_a = []
    for k in range(4):
        d_s = epoch_day_to_iso(d0 + k)
        cr = _make_crypto_session(session_date=d_s, n_minutes=15, seed=10 + k)
        for i in range(15):
            rows_a.append(
                {
                    "symbol": "BTCUSDT",
                    "session_date": d_s,
                    "bar_start_ts_ms": int(cr["ts_ns"][i] // 1_000_000),
                    "bar_end_ts_ms": int(cr["bar_end_ts_ns"][i] // 1_000_000),
                    "open": float(cr["open"][i]),
                    "high": float(cr["high"][i]),
                    "low": float(cr["low"][i]),
                    "close": float(cr["close"][i]),
                    "volume": 500.0,
                    "quote_volume": 500.0 * float(cr["close"][i]),
                    "taker_buy_quote_volume": 250.0 * float(cr["close"][i]),
                }
            )
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_a), preserve_index=False), p_a)
    d_t = epoch_day_to_iso(d0 + 4)
    cr_t = _make_crypto_session(session_date=d_t, n_minutes=15, seed=99)
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT"] * 15),
                "session_date": pa.array([d_t] * 15),
                "bar_start_ts_ms": pa.array(cr_t["ts_ns"] // 1_000_000),
                "bar_end_ts_ms": pa.array(cr_t["bar_end_ts_ns"] // 1_000_000),
                "open": pa.array(cr_t["open"]),
                "high": pa.array(cr_t["high"]),
                "low": pa.array(cr_t["low"]),
                "close": pa.array(cr_t["close"]),
                "volume": pa.array(np.full(15, 1000.0)),  # 2x prior 500.0!
                "quote_volume": pa.array(1000.0 * cr_t["close"]),
                "taker_buy_quote_volume": pa.array(500.0 * cr_t["close"]),
            }
        ),
        p_b,
    )
    out_b = cr_f.stream_raw_1m_session_causal(p_b, ticker="BTCUSDT", session_date=d_t)
    assert out_b.tod_profile_scope == "same_asset"
    idx_vr = CAUSAL_1M_FEATURE_NAMES.index("vol_ratio_causal")
    assert float(out_b.features[0, idx_vr]) == pytest.approx(2.0, rel=1e-9)


def test_pass2c_p0_6_and_p0_7_shard_uid_refresh_and_listing_epoch_ingest(tmp_path: Path) -> None:
    """Pass 2C P0-6 & P0-7: Shards refresh UIDs & preserve listing_epoch_id=2 in ingest."""
    import torch

    from mars_titan.v15.contracts.asset_uid import build_canonical_asset_descriptor
    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
    )

    desc_a = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="AAPL",
        exchange_code="XNAS",
        listing_date_iso="1980-12-12",
        listing_epoch_id=2,
    )
    desc_b = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="MSFT",
        exchange_code="XNAS",
        listing_date_iso="1986-03-13",
        listing_epoch_id=3,
    )

    # 1. P0-7: Non-empty per-asset shard ingest preserves listing_epoch_id={2, 3} (NOT default 1!)
    root = tmp_path / "shard_ingest"
    shard_dir = root / "modeA_pre2024" / "per_asset_session_rescued"
    shard_dir.mkdir(parents=True)
    d1 = iso_to_epoch_day("2023-06-15")
    d2 = iso_to_epoch_day("2023-06-16")
    t1 = int(dt.datetime.fromisoformat("2023-06-15T20:00:00+00:00").timestamp()) * 1_000_000_000
    t2 = int(dt.datetime.fromisoformat("2023-06-16T20:00:00+00:00").timestamp()) * 1_000_000_000

    # Day 1 has both AAPL (epoch 2) and MSFT (epoch 3); Day 2 has only AAPL (MSFT padded -> -1)
    cols: dict[str, Any] = {
        "asset_uid": pa.array(
            [desc_a.asset_uid, desc_b.asset_uid, desc_a.asset_uid], type=pa.int64()
        ),
        "instrument_type": pa.array([1, 1, 1], type=pa.int16()),
        "listing_epoch_id": pa.array([2, 3, 2], type=pa.int32()),
        "ticker": pa.array(["AAPL", "MSFT", "AAPL"]),
        "session_epoch_day": pa.array([d1, d1, d2], type=pa.int32()),
        "avail_ts_ns": pa.array([t1, t1, t2], type=pa.int64()),
        "close_window_avail_ts_ns": pa.array([t1, t1, t2], type=pa.int64()),
        "is_partial_session": pa.array([False, False, False]),
    }
    for c in PER_ASSET_SESSION_FEATURE_COLS:
        cols[c] = pa.array([0.01, 0.02, 0.015], type=pa.float64())
    pq.write_table(pa.table(cols), shard_dir / "us_2000_2023_rescued_fp32.parquet")

    feeder = V15Intraday1mPretrainFeeder(
        root,
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        family_id="F2",
        market="US",
        allow_eval_2021_2023=True,
    )
    batches = list(feeder.iter_per_asset_session_batches(batch_sessions=16))
    assert len(batches) == 1
    sb = batches[0]
    assert sb.listing_epoch_id is not None
    assert sb.features.shape == (2, 2, len(PER_ASSET_SESSION_FEATURE_COLS))

    adapter = DatasetEraAdapter(
        DatasetEraAdapterConfig(
            dataset_era="dataset_2000",
            data_mode=DataMode.MODE_A_PRE2024,
            hidden_dim=32,
            enforce_invariant_columns=True,
            reject_any_nonfinite=True,
        )
    )
    typed = adapter.ingest(
        features=torch.from_numpy(sb.features),
        asset_uid=torch.from_numpy(sb.asset_uid),
        market_id=torch.from_numpy(sb.market_id),
        instrument_type=torch.from_numpy(sb.instrument_type),
        decision_ts_ns=torch.from_numpy(sb.decision_ts_ns),
        public_avail_ts_ns=torch.from_numpy(sb.public_avail_ts_ns),
        listing_epoch_id=torch.from_numpy(sb.listing_epoch_id),
        presence_flags=torch.from_numpy(sb.presence_flags),
        absent_reason=torch.from_numpy(sb.absent_reason),
    )
    uid_order = sb.asset_uid[0].tolist()
    ep_row0 = typed.listing_epoch_id[0, 0, :].tolist()
    ep_row1 = typed.listing_epoch_id[0, 1, :].tolist()
    pos_a = uid_order.index(desc_a.asset_uid)
    pos_b = uid_order.index(desc_b.asset_uid)
    assert ep_row0[pos_a] == 2
    assert ep_row0[pos_b] == 3
    assert ep_row1[pos_a] == 2
    assert ep_row1[pos_b] == -1  # padded slot!

    # 2. P0-6: Verify production _refresh_committed_per_asset_shards_uids updates stale shard UIDs!
    cli_mod = _load_cli_module()
    stale_cols = dict(cols)
    stale_cols["asset_uid"] = pa.array([999_001, 999_002, 999_001], type=pa.int64())
    stale_cols["listing_epoch_id"] = pa.array([1, 1, 1], type=pa.int32())
    shard_p = shard_dir / "us_2000_2023_rescued_fp32.parquet"
    pq.write_table(pa.table(stale_cols), shard_p)

    master_idx = {(1, "AAPL"): desc_a, (1, "MSFT"): desc_b}
    reg_df, _, _ = cli_mod._build_asset_registry_df(
        {("US", "AAPL"): [d1, d2, 780, 2, 1e6], ("US", "MSFT"): [d1, d1, 390, 1, 5e5]},
        master_index=master_idx,
        perp_only_symbols=frozenset(),
    )
    n_ref = cli_mod._refresh_committed_per_asset_shards_uids(
        root / "modeA_pre2024",
        reg_df=reg_df,
        master_uid_index=master_idx,
        perp_only_symbols=frozenset(),
        out_root=root,
        dmode="modeA_pre2024",
        min_free_bytes=1,
        soft_cap_bytes=HARD_MAX_WRITTEN_BYTES,
    )
    assert n_ref == 3
    refreshed = pq.read_table(shard_p)
    assert refreshed["asset_uid"].to_pylist() == [
        desc_a.asset_uid,
        desc_b.asset_uid,
        desc_a.asset_uid,
    ]
    assert refreshed["listing_epoch_id"].to_pylist() == [2, 3, 2]


def test_pass2c_p1_1_and_new_p1_dup_after_spike_and_crypto_nan_taker_buy(tmp_path: Path) -> None:
    """Pass 2C P1-1 & New P1: (09:30,100),(09:31,200),(09:31,101) & Crypto NaN taker-buy parity."""
    # 1. Exact P1-1 witness: spike at 09:31 (200) rejected -> duplicate-ts 09:31 (101) ACCEPTED!
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    t1 = t0 + 60_000_000_000
    ts = np.array([t0, t1, t1], dtype=np.int64)
    px = np.array([100.0, 200.0, 101.0], dtype=np.float64)
    cl = clean_1m_bars(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=px,
        high_p=px,
        low_p=px,
        close_p=px,
        volume=np.array([1000.0, 1000.0, 1000.0]),
        enforce_mode_a_seal=True,
    )
    assert cl.keep_mask.tolist() == [True, False, True]
    assert cl.counts["n_extreme_jump"] == 1
    assert cl.counts["n_dup_nonmono"] == 0

    p_dup = tmp_path / "dup_after_spike.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 3),
                "timestamp_utc": pa.array(ts, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"] * 3),
                "session_type": pa.array(np.zeros(3, dtype=np.int8)),
                "open": pa.array(px),
                "high": pa.array(px),
                "low": pa.array(px),
                "close": pa.array(px),
                "volume": pa.array([1000.0, 1000.0, 1000.0]),
            }
        ),
        p_dup,
    )
    for eng in ("duckdb", "numpy"):
        res = rescue_single_1m_parquet_file(
            p_dup, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        assert res["file_stats"]["n_bars_clean"] == 2
        assert res["file_stats"]["n_bad_extreme_jump"] == 1
        assert res["file_stats"]["n_bad_dup_nonmono"] == 0
        assert float(res["kept_asset_sessions"]["sess_close"][0]) == pytest.approx(101.0)

    # 2. Exact New P1 witness: Crypto uptick with present NaN taker-buy -> +1.0 in ALL 3 engines!
    tc0 = int(dt.datetime.fromisoformat("2023-12-15T00:00:00+00:00").timestamp()) * 1_000_000_000
    sc_cr = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-15",
        ts_ns=np.array([tc0], dtype=np.int64),
        open_p=np.array([100.0]),
        high_p=np.array([101.0]),
        low_p=np.array([100.0]),
        close_p=np.array([101.0]),
        volume=np.array([10.0]),
        quote_volume=np.array([1005.0]),
        taker_buy_quote_volume=np.array([np.nan]),
        enforce_mode_a_seal=True,
    )
    assert float(sc_cr.session_summary["ofi_1m"]) == pytest.approx(1.0, abs=1e-14)
    p_cr = tmp_path / "cr_nan_tbq.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT"]),
                "session_date": pa.array(["2023-12-15"]),
                "bar_start_ts_ms": pa.array([tc0 // 1_000_000]),
                "bar_end_ts_ms": pa.array([tc0 // 1_000_000 + 59_999]),
                "open": pa.array([100.0]),
                "high": pa.array([101.0]),
                "low": pa.array([100.0]),
                "close": pa.array([101.0]),
                "volume": pa.array([10.0]),
                "quote_volume": pa.array([1005.0]),
                "taker_buy_quote_volume": pa.array([float("nan")]),
            }
        ),
        p_cr,
    )
    for eng in ("duckdb", "numpy"):
        r_cr = rescue_single_1m_parquet_file(
            p_cr, market="CRYPTO", era_bucket="crypto_pre2024", enforce_mode_a_seal=True, engine=eng
        )
        assert float(r_cr["kept_asset_sessions"]["ofi_1m"][0]) == pytest.approx(1.0, abs=1e-14)


def test_pass2c_p1_2_fail_closed_calendars_and_cn_1991_dst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass 2C P1-2: Missing exchange_calendars fails closed; CN 1991-06-03 uses UTC+9 DST."""
    import mars_titan.v15.data_pipeline.intraday_1m_rescue as eng_mod
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        is_exchange_open_day,
        session_close_ts_ns,
    )

    # 1. CN 1991-06-03 summer DST (Asia/Shanghai UTC+9 -> 15:00 local == 06:00:00Z!)
    d_1991 = iso_to_epoch_day("1991-06-03")
    c_1991 = session_close_ts_ns("CN", d_1991)
    exp_0600z = (
        int(dt.datetime.fromisoformat("1991-06-03T06:00:00+00:00").timestamp()) * 1_000_000_000
    )
    assert c_1991 == exp_0600z
    bridge = build_pre1992_era_absent_bridge()
    row_91 = bridge[(bridge["market"] == "CN") & (bridge["session_date"] == "1991-06-03")]
    assert len(row_91) == 1
    assert int(row_91["avail_ts_ns"].iloc[0]) == exp_0600z
    # Post-1991 CN summer (1992-06-03) uses fixed UTC+8 -> 15:00 local == 07:00:00Z
    c_1992 = session_close_ts_ns("CN", iso_to_epoch_day("1992-06-03"))
    assert c_1992 == (
        int(dt.datetime.fromisoformat("1992-06-03T07:00:00+00:00").timestamp()) * 1_000_000_000
    )

    # 2. Fail closed when exchange_calendars is absent (NEVER treat weekday Christmas as open!)
    monkeypatch.setattr(eng_mod, "_xcals", None)
    monkeypatch.setattr(eng_mod, "_NY_UTC_OFFSET_LUT", None)
    monkeypatch.setattr(eng_mod, "_CN_UTC_OFFSET_LUT", None)
    monkeypatch.setattr(eng_mod, "_US_HALF_DAY_LUT", None)
    monkeypatch.setattr(eng_mod, "_US_OPEN_DAY_LUT", None)
    monkeypatch.setattr(eng_mod, "_CN_OPEN_DAY_LUT", None)
    with pytest.raises(RuntimeError, match="exchange_calendars is required"):
        is_exchange_open_day("US", np.array([iso_to_epoch_day("2023-12-25")], dtype=np.int64))


def test_pass2c_p1_4_and_p1_6_sparse_open_cn_4h_clock_and_cross_year_raw(tmp_path: Path) -> None:
    """Pass 2C P1-4 & P1-6: Sole 09:30 bar reconciled; CN 4h 11:30->15:00; cross-year raw anchor."""
    # 1. Sole US 09:30 bar 100->105: scalar, bulk NumPy, AND DuckDB SQL ALL emit open_5m_ret == 0.0!
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    sc_1 = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=np.array([t0], dtype=np.int64),
        open_p=np.array([100.0]),
        high_p=np.array([105.0]),
        low_p=np.array([100.0]),
        close_p=np.array([105.0]),
        volume=np.array([1000.0]),
        enforce_mode_a_seal=True,
    )
    assert int(sc_1.open_range_avail_flags[0]) == 0
    assert float(sc_1.session_summary["open_5m_ret"]) == 0.0

    p_sole = tmp_path / "sole_0930.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"]),
                "timestamp_utc": pa.array([t0], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"]),
                "session_type": pa.array(np.zeros(1, dtype=np.int8)),
                "open": pa.array([100.0]),
                "high": pa.array([105.0]),
                "low": pa.array([100.0]),
                "close": pa.array([105.0]),
                "volume": pa.array([1000.0]),
            }
        ),
        p_sole,
    )
    for eng in ("duckdb", "numpy"):
        r_s = rescue_single_1m_parquet_file(
            p_sole, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        assert float(r_s["kept_asset_sessions"]["open_5m_ret"][0]) == 0.0

    # 2. CN 4h bucket with last print at 11:30 CST (03:30Z, slot 120) + session_complete=True
    #    MUST stamp 15:00 CST (07:00:00Z), NOT 13:30 CST (05:30:00Z)!
    t_1130 = int(dt.datetime.fromisoformat("2023-06-15T03:30:00+00:00").timestamp()) * 1_000_000_000
    exp_1500 = (
        int(dt.datetime.fromisoformat("2023-06-15T07:00:00+00:00").timestamp()) * 1_000_000_000
    )
    roll = causal_multiscale_rollup(
        market="CN",
        session_date="2023-06-15",
        ts_ns=np.array([t_1130], dtype=np.int64),
        rth_slot=np.array([120], dtype=np.int32),
        open_p=np.array([10.0]),
        high_p=np.array([10.1]),
        low_p=np.array([9.9]),
        close_p=np.array([10.05]),
        volume=np.array([1000.0]),
        scales_minutes=(240,),
        session_complete=True,
    )
    assert len(roll["4h"]["avail_ts_ns"]) == 1
    assert int(roll["4h"]["avail_ts_ns"][0]) == exp_1500

    # 3. P1-6: Default raw feeder discovers prior-year sibling parquet and computes gap_fill == 1.0!
    yr_dir = tmp_path / "us_yearly"
    yr_dir.mkdir()
    t_22 = int(dt.datetime.fromisoformat("2022-12-30T14:30:00+00:00").timestamp()) * 1_000_000_000
    t_23 = int(dt.datetime.fromisoformat("2023-01-03T14:30:00+00:00").timestamp()) * 1_000_000_000
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"]),
                "timestamp_utc": pa.array([t_22], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2022-12-30"]),
                "session_type": pa.array(np.zeros(1, dtype=np.int8)),
                "open": pa.array([100.0]),
                "high": pa.array([100.0]),
                "low": pa.array([100.0]),
                "close": pa.array([100.0]),
                "volume": pa.array([1000.0]),
            }
        ),
        yr_dir / "2022.parquet",
    )
    p23 = yr_dir / "2023.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"]),
                "timestamp_utc": pa.array([t_23], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-01-03"]),
                "session_type": pa.array(np.zeros(1, dtype=np.int8)),
                "open": pa.array([110.0]),
                "high": pa.array([111.0]),
                "low": pa.array([100.0]),
                "close": pa.array([105.0]),
                "volume": pa.array([1000.0]),
            }
        ),
        p23,
    )
    f_us = V15Intraday1mPretrainFeeder(
        tmp_path / "empty_root",
        dataset_era="dataset_2000",
        data_mode="MODE_A",
        market="US",
        allow_eval_2021_2023=True,
    )
    out_23 = f_us.stream_raw_1m_session_causal(p23, ticker="AAPL", session_date="2023-01-03")
    assert out_23.gap_fill_anchor_avail is True
    assert float(out_23.session_summary["gap_fill_ratio"]) == pytest.approx(1.0, abs=1e-14)


def test_pass2c_p1_8_missing_clocks_mode_b_tod_and_foreign_mode_b_enum(tmp_path: Path) -> None:
    """Pass 2C P1-8: Date-only files rejected; missing TOD clock raises; foreign MODE_B rejected."""
    from enum import IntEnum

    from mars_titan.v15.data_pipeline.intraday_1m_rescue import _normalize_data_mode

    # 1. Four correctly named artifacts with ONLY in-range session_date MUST FAIL CLOSED!
    fake_a = tmp_path / "fakeA"
    fake_a.mkdir()
    for name in (
        "market_session_1m_rescued_fp64.parquet",
        "market_intraday_checkpoints_fp64.parquet",
        "causal_tod_20d_profiles_fp32.parquet",
        "asset_uid_registry_modeA.parquet",
    ):
        pq.write_table(pa.table({"session_date": pa.array(["2023-06-15"])}), fake_a / name)
    aud_a = audit_mode_a_rescued_seal(fake_a, require_complete_artifact_set=True)
    assert aud_a["seal_passed"] is False
    miss_files = {
        v["file"]
        for v in aud_a["seal_violations"]
        if v.get("reason") == "missing_required_clock_columns"
    }
    assert len(miss_files) == 4

    # 2. TOD reader raises KeyError when profile_avail_ts_ns is missing (no open-1ns fabrication!)
    tod_root = tmp_path / "tod_bad"
    (tod_root / "modeA_pre2024").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["US"]),
                "effective_from_date": pa.array(["2023-06-15"]),
                "rth_slot": pa.array([0], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([100.0], type=pa.float32()),
            }
        ),
        tod_root / "modeA_pre2024" / "causal_tod_20d_profiles_fp32.parquet",
    )
    f_a = V15Intraday1mPretrainFeeder(
        tod_root,
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        allow_eval_2021_2023=True,
    )
    with pytest.raises(KeyError, match="profile_avail_ts_ns"):
        f_a.load_lagged_tod_profile("2023-06-15")

    # 3. Mode B TOD reader enforces lower bound profile_avail_ts_ns >= SEAL_CUTOFF_TS_NS!
    (tod_root / "modeB_live_t0").mkdir(parents=True)
    t_2023 = int(dt.datetime.fromisoformat("2023-12-29T21:00:00+00:00").timestamp()) * 1_000_000_000
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["CN"]),
                "effective_from_date": pa.array(["2024-01-02"]),
                "profile_avail_ts_ns": pa.array([t_2023], type=pa.int64()),
                "rth_slot": pa.array([0], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([100.0], type=pa.float32()),
                "lagged_20d_per_asset_vol": pa.array([10.0], type=pa.float32()),
            }
        ),
        tod_root / "modeB_live_t0" / "causal_tod_20d_profiles_fp32.parquet",
    )
    f_b = V15Intraday1mPretrainFeeder(
        tod_root, dataset_era="dataset_2000", data_mode=DataMode.MODE_B_LIVE_T0, market="CN"
    )
    assert f_b.load_lagged_tod_profile("2024-01-02") is None

    # 4. Foreign IntEnum declaring member named MODE_B MUST be rejected!
    class ForeignMode(IntEnum):
        MODE_B = 1

    with pytest.raises(ValueError, match="Unsupported foreign Enum"):
        _normalize_data_mode(ForeignMode.MODE_B)


def test_pass2c_p1_10_new_p1_atomic_and_p2_fixes(tmp_path: Path) -> None:
    """Pass 2C P1-10, New P1, P2-1, P2-3, New P2: full SHA, atomic merge, exact cummax & bytes."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import _segmented_cummax_idx

    cli_mod = _load_cli_module()

    # 1. P1-10: Middle-of-file edit preserving size + mtime + head/tail 64 KiB changes fingerprint!
    big_f = tmp_path / "mid_edit.bin"
    payload = bytearray(200_000)
    big_f.write_bytes(payload)
    st0 = big_f.stat()
    fp1 = cli_mod._file_content_fingerprint(big_f)
    payload[100_000] = 0xFF
    big_f.write_bytes(payload)
    os.utime(big_f, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    fp2 = cli_mod._file_content_fingerprint(big_f)
    assert fp1 != fp2

    # 2. New P1: _merge_per_asset_parts preserves staged parts intact if write fails!
    p_dir = tmp_path / "atomic_merge"
    p_dir.mkdir()
    part1 = p_dir / ".part_test_1.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), part1)
    with pytest.raises(DiskSafetyError):
        cli_mod._merge_per_asset_parts(
            [part1],
            p_dir / "merged.parquet",
            out_root=p_dir,
            min_free_bytes=10**18,  # force disk-safety abort!
        )
    assert part1.is_file(), "Staged part MUST survive failed atomic merge!"

    # 3. P2-1: Exact NumPy _segmented_cummax_idx preserves nearby distinct highs at high seg_id!
    vals = np.array([100.0, 100.0 + 1e-11], dtype=np.float64)
    starts = np.array([0], dtype=np.int64)
    segs = np.array([100_000, 100_000], dtype=np.int64)
    idx_out = _segmented_cummax_idx(vals, starts, segs)
    assert idx_out.tolist() == [0, 1]

    # 4. New P2: Boundary-only Crypto batch in engine="numpy" preserves n_boundary_excl == 1!
    t_2359 = int(dt.datetime.fromisoformat("2023-12-31T23:59:00+00:00").timestamp()) * 1_000_000_000
    p_bnd = tmp_path / "bnd_only.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT"]),
                "session_date": pa.array(["2023-12-31"]),
                "bar_start_ts_ms": pa.array([t_2359 // 1_000_000]),
                "bar_end_ts_ms": pa.array([t_2359 // 1_000_000 + 59_999]),
                "open": pa.array([42000.0]),
                "high": pa.array([42050.0]),
                "low": pa.array([41950.0]),
                "close": pa.array([42010.0]),
                "volume": pa.array([10.0]),
            }
        ),
        p_bnd,
    )
    for eng in ("numpy", "duckdb"):
        rb = rescue_single_1m_parquet_file(
            p_bnd,
            market="CRYPTO",
            era_bucket="crypto_pre2024",
            enforce_mode_a_seal=True,
            engine=eng,
        )
        assert rb["file_stats"]["n_bars_mode_a_boundary_excluded"] == 1
        assert rb["file_stats"]["n_bars_clean"] == 0

    # 5. P2-3: _finalize_manifest_exact_bytes converges to 0-byte exact physical parity!
    m_dir = tmp_path / "exact_man"
    m_dir.mkdir()
    (m_dir / "payload.bin").write_bytes(b"Z" * 1234)
    man_obj = {"total_written_bytes": 0, "disk_budget": {"total_written_bytes": 0}}
    man_p = m_dir / "manifest_1m_sha256.json"
    sha_f, fin_b = cli_mod._finalize_manifest_exact_bytes(m_dir, man_p, man_obj)
    actual_b = sum(int(p.stat().st_size) for p in m_dir.rglob("*") if p.is_file())
    loaded = json.loads(man_p.read_text(encoding="utf-8"))
    assert fin_b == actual_b
    assert loaded["total_written_bytes"] == actual_b
    assert loaded["total_bytes_excluding_manifest"] == 1234
    assert sha256_file(man_p) == sha_f


def test_prop_pass2c_multi_rg_numpy_duckdb_parity_and_dup_jump_hypothesis(tmp_path: Path) -> None:
    """Property (#1694): Multi-RG shuffled tickers + dup-after-spike + NaN tbq match 3-way."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=1, max_value=30_000),
        n_rgs=st.integers(min_value=2, max_value=4),
        inject_dup_after_spike=st.booleans(),
    )
    def _check(seed: int, n_rgs: int, inject_dup_after_spike: bool) -> None:
        rng = np.random.default_rng(seed)
        t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
        rows: list[dict[str, Any]] = []
        for tk in ("AAA", "BBB"):
            n_m = 10
            c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=n_m)))
            o = np.concatenate(([100.0], c[:-1]))
            h = np.maximum(o, c) + 0.05
            lo = np.maximum(np.minimum(o, c) - 0.05, 0.01)
            for i in range(n_m):
                ts_i = t0 + i * 60_000_000_000
                if inject_dup_after_spike and i == 3:
                    # Emit spike at same ts BEFORE clean bar -> reject spike, accept clean!
                    rows.append(
                        {
                            "ticker": tk,
                            "timestamp_utc": ts_i,
                            "session_date": "2023-06-15",
                            "session_type": 0,
                            "open": float(c[2] * 2.5),
                            "high": float(c[2] * 2.5),
                            "low": float(c[2] * 2.5),
                            "close": float(c[2] * 2.5),
                            "volume": 500.0,
                        }
                    )
                rows.append(
                    {
                        "ticker": tk,
                        "timestamp_utc": ts_i,
                        "session_date": "2023-06-15",
                        "session_type": 0,
                        "open": float(o[i]),
                        "high": float(h[i]),
                        "low": float(lo[i]),
                        "close": float(c[i]),
                        "volume": float(rng.uniform(100.0, 2000.0)),
                    }
                )
        # Shuffle all rows randomly EXCEPT preserving relative order of identical (ticker, ts)
        # so raw_rn tie-breaking stays deterministic; split across n_rgs row groups!
        df = pd.DataFrame(rows)
        # Shuffle across interleaved blocks preserving per-timestamp order
        df["_grp"] = df["ticker"] + "_" + df["timestamp_utc"].astype(str)
        uniq_g = df["_grp"].unique().tolist()
        rng.shuffle(uniq_g)
        g_rank = {g: r for r, g in enumerate(uniq_g)}
        df = df.assign(_rk=df["_grp"].map(g_rank)).sort_values("_rk", kind="mergesort")
        df = df.drop(columns=["_grp", "_rk"]).reset_index(drop=True)

        schema = pa.schema(
            [
                ("ticker", pa.string()),
                ("timestamp_utc", pa.timestamp("ns", tz="UTC")),
                ("session_date", pa.string()),
                ("session_type", pa.int8()),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
            ]
        )
        p_out = tmp_path / f"prop_rg_{seed}_{n_rgs}.parquet"
        splits = np.array_split(np.arange(len(df)), n_rgs)
        with pq.ParquetWriter(p_out, schema) as w:
            for sp in splits:
                if sp.size == 0:
                    continue
                sub = df.iloc[sp]
                w.write_table(
                    pa.table(
                        {
                            "ticker": sub["ticker"].tolist(),
                            "timestamp_utc": sub["timestamp_utc"].to_numpy(dtype=np.int64),
                            "session_date": sub["session_date"].tolist(),
                            "session_type": sub["session_type"].to_numpy(dtype=np.int8),
                            "open": sub["open"].to_numpy(dtype=np.float64),
                            "high": sub["high"].to_numpy(dtype=np.float64),
                            "low": sub["low"].to_numpy(dtype=np.float64),
                            "close": sub["close"].to_numpy(dtype=np.float64),
                            "volume": sub["volume"].to_numpy(dtype=np.float64),
                        },
                        schema=schema,
                    )
                )

        r_sql = rescue_single_1m_parquet_file(
            p_out, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
        )
        r_np = rescue_single_1m_parquet_file(
            p_out, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="numpy"
        )
        assert r_sql["file_stats"]["n_bars_clean"] == r_np["file_stats"]["n_bars_clean"]
        assert r_sql["file_stats"]["n_bad_extreme_jump"] == r_np["file_stats"]["n_bad_extreme_jump"]
        assert r_sql["file_stats"]["n_bad_dup_nonmono"] == r_np["file_stats"]["n_bad_dup_nonmono"]
        for col in ("rv_1m", "ofi_1m", "open_5m_ret", "max_dd_from_high", "rs_pos", "rs_neg"):
            assert np.allclose(
                r_sql["kept_asset_sessions"][col],
                r_np["kept_asset_sessions"][col],
                rtol=1e-11,
                atol=1e-13,
            )

    _check()


def test_prop_pass2c_crypto_truncation_all_cols_and_strict_lt_tod_hypothesis() -> None:
    """Property (#1694): Truncating Crypto session leaves ALL minute fields 0.000e+00 identical."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from mars_titan.v15.data_pipeline.intraday_1m_rescue import session_open_ts_ns

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        seed=st.integers(min_value=1, max_value=20_000),
        cutoff=st.integers(min_value=5, max_value=45),
        nan_tbq_idx=st.integers(min_value=0, max_value=4),
    )
    def _check(seed: int, cutoff: int, nan_tbq_idx: int) -> None:
        cr = _make_crypto_session(session_date="2023-12-15", n_minutes=60, seed=seed)
        tbq = cr["taker_buy_quote_volume"].copy()
        tbq[nan_tbq_idx] = np.nan
        full = extract_causal_1m_session_features(
            market="CRYPTO",
            session_date="2023-12-15",
            ts_ns=cr["ts_ns"],
            open_p=cr["open"],
            high_p=cr["high"],
            low_p=cr["low"],
            close_p=cr["close"],
            volume=cr["volume"],
            bar_end_ts_ns=cr["bar_end_ts_ns"],
            quote_volume=cr["quote_volume"],
            taker_buy_quote_volume=tbq,
            prev_session_close=41_900.0,
            enforce_mode_a_seal=True,
        )
        trunc = extract_causal_1m_session_features(
            market="CRYPTO",
            session_date="2023-12-15",
            ts_ns=cr["ts_ns"][:cutoff],
            open_p=cr["open"][:cutoff],
            high_p=cr["high"][:cutoff],
            low_p=cr["low"][:cutoff],
            close_p=cr["close"][:cutoff],
            volume=cr["volume"][:cutoff],
            bar_end_ts_ns=cr["bar_end_ts_ns"][:cutoff],
            quote_volume=cr["quote_volume"][:cutoff],
            taker_buy_quote_volume=tbq[:cutoff],
            prev_session_close=41_900.0,
            enforce_mode_a_seal=True,
        )
        assert float(np.max(np.abs(full.features[:cutoff] - trunc.features))) == 0.0
        assert np.array_equal(full.avail_ts_ns[:cutoff], trunc.avail_ts_ns)
        assert np.array_equal(full.rth_slot[:cutoff], trunc.rth_slot)
        assert np.array_equal(full.open_range_avail_flags[:cutoff], trunc.open_range_avail_flags)
        assert np.array_equal(
            full.close_window_avail_flags[:cutoff], trunc.close_window_avail_flags
        )
        assert full.gap_fill_anchor_avail == trunc.gap_fill_anchor_avail

    _check()

    # Universal strict `<` Crypto TOD clock property across arbitrary consecutive/gapped UTC days
    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        n_days=st.integers(min_value=4, max_value=10),
        gap_at=st.integers(min_value=1, max_value=8),
        gap_len=st.integers(min_value=0, max_value=3),
    )
    def _check_crypto_tod_lt(n_days: int, gap_at: int, gap_len: int) -> None:
        d0 = iso_to_epoch_day("2023-11-01")
        slot_map: dict[tuple[int, int], list[float]] = {}
        cur_d = d0
        for k in range(n_days):
            if k == gap_at:
                cur_d += gap_len
            for sl in (0, 1438, 1439):
                slot_map[(cur_d, sl)] = [100.0 + k, 1000.0, 1e-4, 0.0, 1.0]
            cur_d += 1
        _, tod_df = build_causal_checkpoints_and_tod_tables(
            "CRYPTO", slot_map, min_obs=3, enforce_mode_a_seal=True
        )
        if not tod_df.empty:
            eff_d = tod_df["effective_from_epoch_day"].to_numpy(dtype=np.int64)
            av_ns = tod_df["profile_avail_ts_ns"].to_numpy(dtype=np.int64)
            opens = np.array([session_open_ts_ns("CRYPTO", int(d)) for d in eff_d], dtype=np.int64)
            assert bool(np.all(av_ns < opens))
            assert bool(np.all(av_ns < SEAL_CUTOFF_TS_NS))

    _check_crypto_tod_lt()


# ---------------------------------------------------------------------------
# 10. Pass 3C Forensic Audit Closure Regressions & Hypothesis Suites (#1830)
# ---------------------------------------------------------------------------


def test_pass3c_p0_1_checkpoint_and_tod_decoupled_from_future_tape_prints() -> None:
    """Pass 3C P0-1: Decoupled horizon (tape_end_ts_ns=None) stops 15:59 from forging 09:35/TOD."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import get_exchange_open_days

    days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-06-01"), iso_to_epoch_day("2023-06-15")
    )[:5]
    d0, d1, d2, d3, d4 = days

    # Witness A1: Single 09:30 bar vs 09:30 + 15:59 bar -> 0.000e+00 drift on ALL morning CPs!
    # Witness A2: Afternoon-only 15:59 bar -> ZERO morning checkpoints fabricated!
    slot_a_only = {(d0, 0): [100.0, 10_000.0, 1e-5, 500.0, 1.0]}
    slot_a_plus = dict(slot_a_only)
    slot_a_plus[(d0, 389)] = [200.0, 20_000.0, 2e-5, -500.0, 1.0]
    slot_pm_only = {(d0, 389): [200.0, 20_000.0, 2e-5, -500.0, 1.0]}
    cp_only, _ = build_causal_checkpoints_and_tod_tables(
        "US", slot_a_only, min_obs=3, enforce_mode_a_seal=True, tape_end_ts_ns=None
    )
    cp_plus, _ = build_causal_checkpoints_and_tod_tables(
        "US", slot_a_plus, min_obs=3, enforce_mode_a_seal=True, tape_end_ts_ns=None
    )
    cp_pm, _ = build_causal_checkpoints_and_tod_tables(
        "US", slot_pm_only, min_obs=3, enforce_mode_a_seal=True, tape_end_ts_ns=None
    )
    morn_names = {"open_5m", "open_15m", "open_30m", "midday"}
    assert (
        cp_only[cp_only["checkpoint_name"].isin(morn_names)]
        .reset_index(drop=True)
        .equals(cp_plus[cp_plus["checkpoint_name"].isin(morn_names)].reset_index(drop=True))
    )
    assert len(cp_pm[cp_pm["checkpoint_name"].isin(morn_names)]) == 0

    # Witness B: 4 full days vs 4 full days + day5 15:59 -> ZERO day-5 TOD fabrication!
    slot_4d: dict[tuple[int, int], list[float]] = {}
    for d in (d0, d1, d2, d3):
        for sl in range(390):
            slot_4d[(d, sl)] = [100.0, 10_000.0, 1e-5, 0.0, 1.0]
    slot_4d_plus = dict(slot_4d)
    slot_4d_plus[(d4, 389)] = [500.0, 50_000.0, 1e-4, 0.0, 1.0]
    _, tod_4d = build_causal_checkpoints_and_tod_tables(
        "US", slot_4d, min_obs=3, enforce_mode_a_seal=True, tape_end_ts_ns=None
    )
    _, tod_4d_plus = build_causal_checkpoints_and_tod_tables(
        "US", slot_4d_plus, min_obs=3, enforce_mode_a_seal=True, tape_end_ts_ns=None
    )
    # Day d4 (index 4) has NO morning prints before 15:59; adding 15:59 on d4 MUST NOT
    # fabricate new TOD rows for d4 that were absent in slot_4d!
    assert len(tod_4d[tod_4d["effective_from_epoch_day"] == d4]) == len(
        tod_4d_plus[tod_4d_plus["effective_from_epoch_day"] == d4]
    )
    assert (
        tod_4d[tod_4d["effective_from_epoch_day"] <= d4]
        .sort_values(["effective_from_epoch_day", "rth_slot"])
        .reset_index(drop=True)
        .equals(
            tod_4d_plus[tod_4d_plus["effective_from_epoch_day"] <= d4]
            .sort_values(["effective_from_epoch_day", "rth_slot"])
            .reset_index(drop=True)
        )
    )

    # Verify production CLI literally passes tape_end_ts_ns=None (never data-derived!)
    cli_src = (REPO_ROOT / "scripts" / "v15_rescue_1m_intraday_layer.py").read_text(
        encoding="utf-8"
    )
    assert "tape_end_ts_ns=None" in cli_src
    assert "tape_end_ts_ns=tape_end" not in cli_src


def test_pass3c_p0_2_and_p2_2_canonical_sort_morning_ulp_and_exact_boundary_day(
    tmp_path: Path,
) -> None:
    """Pass 3C P0-2 & P2-2: 0-ULP morning invariance under afternoon rename; exact bnd day."""
    d_iso = "2023-06-15"
    d_ed = iso_to_epoch_day(d_iso)
    t_0930 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    t_1559 = int(dt.datetime.fromisoformat(f"{d_iso}T19:59:00+00:00").timestamp()) * 1_000_000_000

    def _write_case(name: str, pm_ticker: str) -> Path:
        p = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["B", "C", "A", pm_ticker]),
                    "timestamp_utc": pa.array(
                        [t_0930, t_0930, t_0930, t_1559], type=pa.timestamp("ns", tz="UTC")
                    ),
                    "session_date": pa.array([d_iso] * 4),
                    "session_type": pa.array([0, 0, 0, 0], type=pa.int8()),
                    "open": pa.array([100.01, 100.03, 100.05, 100.07]),
                    "high": pa.array([100.01, 100.03, 100.05, 100.07]),
                    "low": pa.array([100.01, 100.03, 100.05, 100.07]),
                    "close": pa.array([100.01, 100.03, 100.05, 100.07]),
                    "volume": pa.array([1.0, 1.0, 1.0, 1.0]),
                }
            ),
            p,
        )
        return p

    p_base = _write_case("p02_base", "A")
    p_mut = _write_case("p02_mut", "B")
    for eng in ("duckdb", "numpy"):
        r_base = rescue_single_1m_parquet_file(
            p_base, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        r_mut = rescue_single_1m_parquet_file(
            p_mut, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        assert r_base["day_slot_tod"][(d_ed, 0)] == r_mut["day_slot_tod"][(d_ed, 0)], (
            f"Pass 3C P0-2 morning ULP drift detected in {eng}!"
        )

    # P2-2: Mixed-date Crypto batch (2023-12-30 clean + 2023-12-31 23:59Z boundary-only) in NumPy
    t_30 = int(dt.datetime.fromisoformat("2023-12-30T00:00:00+00:00").timestamp()) * 1000
    t_31_end = int(dt.datetime.fromisoformat("2023-12-31T23:59:00+00:00").timestamp()) * 1000
    p_mix = tmp_path / "crypto_mix_bnd.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT", "BTCUSDT"]),
                "session_date": pa.array(["2023-12-30", "2023-12-31"]),
                "bar_start_ts_ms": pa.array([t_30, t_31_end], type=pa.int64()),
                "bar_end_ts_ms": pa.array([t_30 + 59_999, t_31_end + 59_999], type=pa.int64()),
                "open": pa.array([42000.0, 42100.0]),
                "high": pa.array([42050.0, 42150.0]),
                "low": pa.array([41950.0, 42050.0]),
                "close": pa.array([42010.0, 42110.0]),
                "volume": pa.array([10.0, 10.0]),
            }
        ),
        p_mix,
    )
    r_np = rescue_single_1m_parquet_file(
        p_mix,
        market="CRYPTO",
        era_bucket="crypto_pre2024",
        enforce_mode_a_seal=True,
        engine="numpy",
    )
    r_dk = rescue_single_1m_parquet_file(
        p_mix,
        market="CRYPTO",
        era_bucket="crypto_pre2024",
        enforce_mode_a_seal=True,
        engine="duckdb",
    )
    assert r_np["file_stats"]["n_bars_mode_a_boundary_excluded"] == 1
    assert r_dk["file_stats"]["n_bars_mode_a_boundary_excluded"] == 1
    assert r_np["file_stats"]["n_bars_raw"] == 1
    assert r_np["file_stats"]["n_bars_clean"] == 1
    assert len(r_np["market_day_rows"]) == 1
    assert r_np["market_day_rows"][0]["session_date"] == "2023-12-30"


def test_pass3c_p0_3_and_p1_8_crypto_midnight_only_day_and_positive_vol_tod(
    tmp_path: Path,
) -> None:
    """Pass 3C P0-3 & P1-8: Midnight-only Crypto d-1 never evicts d-21; slot 1439 filters vol>0."""
    cli_mod = _load_cli_module()
    d_base = iso_to_epoch_day("2023-11-01")
    d_target = d_base + 21  # d_base is d-21, d_base+20 is d-1

    # 1. Engine build_causal_checkpoints_and_tod_tables: d-1 with ONLY slot 1439 vs absent d-1
    slot_no_dm1: dict[tuple[int, int], list[float]] = {}
    for k in range(20):  # d-21 .. d-2 (20 days)
        vol_k = 999.0 if k == 0 else 10.0
        slot_no_dm1[(d_base + k, 0)] = [vol_k, vol_k * 100.0, 1e-5, 0.0, 1.0]
    slot_no_dm1[(d_target, 0)] = [10.0, 1000.0, 1e-5, 0.0, 1.0]

    slot_with_dm1 = dict(slot_no_dm1)
    # Consecutive d-1 has ONLY slot 1439 (completes at d_target 00:00:00Z == open(d_target))!
    slot_with_dm1[(d_target - 1, 1439)] = [500.0, 50_000.0, 1e-5, 0.0, 1.0]

    _, tod_no = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_no_dm1, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    _, tod_with = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_with_dm1, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    r_no = (
        tod_no[(tod_no["effective_from_epoch_day"] <= d_target) & (tod_no["rth_slot"] == 0)]
        .sort_values("effective_from_epoch_day")
        .tail(1)
    )
    r_wi = (
        tod_with[(tod_with["effective_from_epoch_day"] <= d_target) & (tod_with["rth_slot"] == 0)]
        .sort_values("effective_from_epoch_day")
        .tail(1)
    )
    assert len(r_no) == 1 and len(r_wi) == 1
    assert int(r_no["effective_from_epoch_day"].iloc[0]) == int(
        r_wi["effective_from_epoch_day"].iloc[0]
    )
    assert float(r_no["lagged_20d_mean_vol"].iloc[0]) == float(r_wi["lagged_20d_mean_vol"].iloc[0])
    # Must include d-21 (999.0) -> (999 + 19*10) / 20 = 59.45 (within 13-bit _rne_fp32 tol 1e-4)
    assert float(r_wi["lagged_20d_mean_vol"].iloc[0]) == pytest.approx(59.45, rel=1e-4)

    # 2. CLI _materialize_crypto_1m_prefix_table: P0-3 midnight-only d-1 AND P1-8 slot 1439 vol>0
    def _build_crypto_pq(path_out: Path, *, include_dm1_midnight: bool) -> Path:
        rows: list[dict[str, Any]] = []
        for k in range(20):
            ed = d_base + k
            d_s = epoch_day_to_iso(ed)
            t0_ms = int(dt.datetime.fromisoformat(f"{d_s}T00:00:00+00:00").timestamp()) * 1000
            t1439_ms = t0_ms + 1439 * 60_000
            vol0 = 999.0 if k == 0 else 10.0
            # Include zero-volume halt bars on slot 1439 for k >= 10 (P1-8 check!)
            vol1439 = 100.0 if k < 10 else 0.0
            for t_ms, v_val in ((t0_ms, vol0), (t1439_ms, vol1439)):
                rows.append(
                    {
                        "symbol": "BTCUSDT",
                        "session_date": d_s,
                        "bar_start_ts_ms": t_ms,
                        "bar_end_ts_ms": t_ms + 59_999,
                        "open": 35000.0,
                        "high": 35010.0,
                        "low": 34990.0,
                        "close": 35005.0,
                        "volume": v_val,
                        "quote_volume": v_val * 35000.0,
                        "taker_buy_quote_volume": v_val * 17500.0,
                    }
                )
        if include_dm1_midnight:
            d_dm1 = epoch_day_to_iso(d_target - 1)
            t_dm1 = int(dt.datetime.fromisoformat(f"{d_dm1}T23:59:00+00:00").timestamp()) * 1000
            rows.append(
                {
                    "symbol": "BTCUSDT",
                    "session_date": d_dm1,
                    "bar_start_ts_ms": t_dm1,
                    "bar_end_ts_ms": t_dm1 + 59_999,
                    "open": 35000.0,
                    "high": 35010.0,
                    "low": 34990.0,
                    "close": 35005.0,
                    "volume": 500.0,
                    "quote_volume": 500.0 * 35000.0,
                    "taker_buy_quote_volume": 250.0 * 35000.0,
                }
            )
        d_t = epoch_day_to_iso(d_target)
        t_t0 = int(dt.datetime.fromisoformat(f"{d_t}T00:00:00+00:00").timestamp()) * 1000
        t_t1439 = t_t0 + 1439 * 60_000
        for t_ms, v_val in ((t_t0, 59.45), (t_t1439, 100.0)):
            rows.append(
                {
                    "symbol": "BTCUSDT",
                    "session_date": d_t,
                    "bar_start_ts_ms": t_ms,
                    "bar_end_ts_ms": t_ms + 59_999,
                    "open": 35000.0,
                    "high": 35010.0,
                    "low": 34990.0,
                    "close": 35005.0,
                    "volume": v_val,
                    "quote_volume": v_val * 35000.0,
                    "taker_buy_quote_volume": v_val * 17500.0,
                }
            )
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), path_out)
        return path_out

    p_no = _build_crypto_pq(tmp_path / "cr_no_dm1.parquet", include_dm1_midnight=False)
    p_wi = _build_crypto_pq(tmp_path / "cr_wi_dm1.parquet", include_dm1_midnight=True)
    out_no = tmp_path / "out_cr_p03" / "no.parquet"
    out_wi = tmp_path / "out_cr_p03" / "wi.parquet"
    cli_mod._materialize_crypto_1m_prefix_table(
        [p_no],
        out_no,
        out_root=tmp_path / "out_cr_p03",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    cli_mod._materialize_crypto_1m_prefix_table(
        [p_wi],
        out_wi,
        out_root=tmp_path / "out_cr_p03",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    df_no = pq.read_table(out_no).to_pandas()
    df_wi = pq.read_table(out_wi).to_pandas()
    d_t_iso = epoch_day_to_iso(d_target)
    s0_no = df_no[(df_no["session_date"] == d_t_iso) & (df_no["rth_slot"] == 0)]
    s0_wi = df_wi[(df_wi["session_date"] == d_t_iso) & (df_wi["rth_slot"] == 0)]
    assert float(s0_no["cum_vol_ratio_causal"].iloc[0]) == float(
        s0_wi["cum_vol_ratio_causal"].iloc[0]
    )
    assert float(s0_wi["cum_vol_ratio_causal"].iloc[0]) == pytest.approx(1.0, abs=1e-12)
    # P1-8: Slot 1439 cumulative vol ratio reflects positive-only mean (100.0):
    # cum_vol = 59.45 + 100.0 = 159.45, expected cum_tod = 159.45 -> ratio == 1.0!
    s1439_wi = df_wi[(df_wi["session_date"] == d_t_iso) & (df_wi["rth_slot"] == 1439)]
    assert float(s1439_wi["cum_vol_ratio_causal"].iloc[0]) == pytest.approx(1.0, abs=1e-12)


def test_pass3c_p0_4_and_p1_6_raw_feeder_future_archive_and_20_rejected_days(
    tmp_path: Path,
) -> None:
    """Pass 3C P0-4 & P1-6: Future archive append causes 0 drift; >20 rejected days keep close."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        compute_single_asset_lagged_tod_profile,
        get_exchange_open_days,
    )

    days = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-05-01"), iso_to_epoch_day("2023-07-15")
    )
    assert len(days) >= 30

    def _make_us_rows(day_price_pairs: list[tuple[int, float]]) -> pa.Table:
        tks, tss, sds, sts, op, hi, lo, cl, vl = [], [], [], [], [], [], [], [], []
        for ed, px in day_price_pairs:
            d_s = epoch_day_to_iso(ed)
            t0 = int(dt.datetime.fromisoformat(f"{d_s}T13:30:00+00:00").timestamp()) * 1_000_000_000
            for m in range(5):
                tks.append("AAPL")
                tss.append(t0 + m * 60_000_000_000)
                sds.append(d_s)
                sts.append(0)
                op.append(px)
                hi.append(px)
                lo.append(px)
                cl.append(px)
                vl.append(100.0)
        return pa.table(
            {
                "ticker": pa.array(tks),
                "timestamp_utc": pa.array(tss, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(sds),
                "session_type": pa.array(sts, type=pa.int8()),
                "open": pa.array(op, type=pa.float64()),
                "high": pa.array(hi, type=pa.float64()),
                "low": pa.array(lo, type=pa.float64()),
                "close": pa.array(cl, type=pa.float64()),
                "volume": pa.array(vl, type=pa.float64()),
            }
        )

    # P0-4: Archive A has days[0..4]; Archive Z has days[5] (base) vs days[5] + future days[28]
    p_a = tmp_path / "a_early.parquet"
    p_z_base = tmp_path / "z_late_base.parquet"
    p_z_fut = tmp_path / "z_late_fut.parquet"
    pq.write_table(_make_us_rows([(d, 100.0 + i) for i, d in enumerate(days[:5])]), p_a)
    pq.write_table(_make_us_rows([(days[5], 110.0)]), p_z_base)
    pq.write_table(_make_us_rows([(days[5], 110.0), (days[28], 999.0)]), p_z_fut)
    target_iso = epoch_day_to_iso(days[6])

    tod_b, pc_b = compute_single_asset_lagged_tod_profile(
        [p_a, p_z_base],
        market="US",
        ticker="AAPL",
        session_date=target_iso,
        enforce_mode_a_seal=True,
    )
    tod_f, pc_f = compute_single_asset_lagged_tod_profile(
        [p_a, p_z_fut],
        market="US",
        ticker="AAPL",
        session_date=target_iso,
        enforce_mode_a_seal=True,
    )
    assert pc_b == pc_f == 110.0
    assert tod_b is not None and tod_f is not None
    assert np.array_equal(tod_b, tod_f, equal_nan=True)

    # P1-6: 1 valid day (close 123.45) followed by 25 ALL-REJECTED days (px=-5.0) before target!
    pairs_rej = [(days[0], 123.45)] + [(days[k], -5.0) for k in range(1, 26)]
    p_rej = tmp_path / "many_rejected.parquet"
    pq.write_table(_make_us_rows(pairs_rej), p_rej)
    _, pc_rej = compute_single_asset_lagged_tod_profile(
        [p_rej],
        market="US",
        ticker="AAPL",
        session_date=epoch_day_to_iso(days[27]),
        enforce_mode_a_seal=True,
    )
    assert pc_rej == 123.45


def test_pass3c_p0_5_and_p0_6_seal_day_fixed_clock_and_sparse_rollup_no_backdating(
    tmp_path: Path,
) -> None:
    """Pass 3C P0-5 & P0-6: Fixed 23:59:00Z seal-day clock; sparse rollup never backdates."""
    expected_seal_clk = SEAL_CUTOFF_TS_NS - 60_000_000_000  # 2023-12-31T23:59:00Z

    # P0-5: Truncated (10m) vs full eligible (1439m) Crypto 2023-12-31 in scalar AND bulk!
    cr_full = _make_crypto_session(session_date="2023-12-31", n_minutes=1439, seed=7)
    out_short = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-31",
        ts_ns=cr_full["ts_ns"][:10],
        open_p=cr_full["open"][:10],
        high_p=cr_full["high"][:10],
        low_p=cr_full["low"][:10],
        close_p=cr_full["close"][:10],
        volume=cr_full["volume"][:10],
        bar_end_ts_ns=cr_full["bar_end_ts_ns"][:10],
        enforce_mode_a_seal=True,
    )
    out_long = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-31",
        ts_ns=cr_full["ts_ns"],
        open_p=cr_full["open"],
        high_p=cr_full["high"],
        low_p=cr_full["low"],
        close_p=cr_full["close"],
        volume=cr_full["volume"],
        bar_end_ts_ns=cr_full["bar_end_ts_ns"],
        enforce_mode_a_seal=True,
    )
    assert int(out_short.session_summary["avail_ts_ns"]) == expected_seal_clk
    assert int(out_long.session_summary["avail_ts_ns"]) == expected_seal_clk

    p_sh = tmp_path / "seal_short.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array(["BTCUSDT"] * 10),
                "session_date": pa.array(["2023-12-31"] * 10),
                "bar_start_ts_ms": pa.array(cr_full["ts_ns"][:10] // 1_000_000),
                "bar_end_ts_ms": pa.array(cr_full["bar_end_ts_ns"][:10] // 1_000_000),
                "open": pa.array(cr_full["open"][:10]),
                "high": pa.array(cr_full["high"][:10]),
                "low": pa.array(cr_full["low"][:10]),
                "close": pa.array(cr_full["close"][:10]),
                "volume": pa.array(cr_full["volume"][:10]),
            }
        ),
        p_sh,
    )
    r_sh = rescue_single_1m_parquet_file(
        p_sh,
        market="CRYPTO",
        era_bucket="crypto_pre2024",
        enforce_mode_a_seal=True,
        engine="duckdb",
    )
    assert int(r_sh["market_day_rows"][0]["avail_ts_ns"]) == expected_seal_clk

    # P0-6: Sparse slots [0, 1, 2] vs [0, 1, 2, 10] -> bucket 0 MUST NOT flip to finalized!
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    sl_3 = np.array([0, 1, 2], dtype=np.int32)
    sl_4 = np.array([0, 1, 2, 10], dtype=np.int32)
    ts_3 = t0 + sl_3.astype(np.int64) * 60_000_000_000
    ts_4 = t0 + sl_4.astype(np.int64) * 60_000_000_000
    ru_3 = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_3,
        rth_slot=sl_3,
        open_p=np.full(3, 100.0),
        high_p=np.full(3, 101.0),
        low_p=np.full(3, 99.0),
        close_p=np.full(3, 100.5),
        volume=np.full(3, 100.0),
        scales_minutes=(5,),
        include_provisional=True,
        session_complete=False,
    )["5m"]
    ru_4 = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_4,
        rth_slot=sl_4,
        open_p=np.full(4, 100.0),
        high_p=np.full(4, 101.0),
        low_p=np.full(4, 99.0),
        close_p=np.full(4, 100.5),
        volume=np.full(4, 100.0),
        scales_minutes=(5,),
        include_provisional=True,
        session_complete=False,
    )["5m"]
    assert bool(ru_3["is_finalized"][0]) is False
    assert bool(ru_4["is_finalized"][0]) is False  # NO backdating from slot 10!
    assert int(ru_3["avail_ts_ns"][0]) == int(ru_4["avail_ts_ns"][0])
    # Explicit as_of_ts_ns >= bucket_end_avail_ts_ns finalizes bucket 0 honestly!
    ru_asof = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_3,
        rth_slot=sl_3,
        open_p=np.full(3, 100.0),
        high_p=np.full(3, 101.0),
        low_p=np.full(3, 99.0),
        close_p=np.full(3, 100.5),
        volume=np.full(3, 100.0),
        scales_minutes=(5,),
        include_provisional=True,
        as_of_ts_ns=t0 + 5 * 60_000_000_000,
    )["5m"]
    assert bool(ru_asof["is_finalized"][0]) is True


def test_pass3c_p1_1_p1_2_p1_3_gate_a_multi_epoch_strict_feeder_and_shard_gate(
    tmp_path: Path,
) -> None:
    """Pass 3C P1-1, P1-2, P1-3: Crypto Gate A, multi-epoch UIDs, strict feeder & shard gate."""
    from mars_titan.v15.contracts.asset_uid import build_canonical_asset_descriptor
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        load_canonical_asset_uid_master_epochs,
        resolve_canonical_asset_descriptor,
    )

    cli_mod = _load_cli_module()

    # 1. P1-1: Gate A includes Crypto mutation+truncation & zero morning diff!
    ga = run_gate_a_1m_positive_control()
    assert ga.passed is True
    assert ga.crypto_mutation_max_abs_diff == 0.0
    assert ga.truncation_max_morning_abs_diff == 0.0
    assert ga.aux_fields_identical is True

    # 2. P1-2: Multi-epoch master map preserves BOTH epochs and resolves by session_date / epoch!
    fake_state = tmp_path / "state_ep"
    map_dir = fake_state / "v15_clean_data_layer" / "full_dataset_overlays"
    map_dir.mkdir(parents=True)
    ep1 = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2005-01-03",
        listing_epoch_id=1,
    )
    ep2 = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2020-01-02",
        listing_epoch_id=2,
    )
    pq.write_table(
        pa.table(
            {
                "asset_uid": pa.array([ep1.asset_uid, ep2.asset_uid], type=pa.int64()),
                "market_id": pa.array([1, 1], type=pa.int16()),
                "instrument_type": pa.array([1, 1], type=pa.int16()),
                "canonical_symbol": pa.array(["ACME", "ACME"]),
                "exchange_code": pa.array(["XNYS", "XNYS"]),
                "listing_date_iso": pa.array(["2005-01-03", "2020-01-02"]),
                "listing_epoch_id": pa.array([1, 2], type=pa.int32()),
                "legacy_asset_id": pa.array([None, None], type=pa.int64()),
            }
        ),
        map_dir / "asset_uid_master_map.parquet",
    )
    ep_map = load_canonical_asset_uid_master_epochs(fake_state, mode_a_only=True)
    assert len(ep_map[(1, "ACME")]) == 2
    d_old, ok1 = resolve_canonical_asset_descriptor(
        "US", "ACME", master_index=ep_map, session_date_iso="2015-06-15"
    )
    d_new, ok2 = resolve_canonical_asset_descriptor(
        "US", "ACME", master_index=ep_map, session_date_iso="2022-06-15"
    )
    assert ok1 and ok2 and d_old.asset_uid == ep1.asset_uid and d_new.asset_uid == ep2.asset_uid
    assert d_old.listing_epoch_id == 1 and d_new.listing_epoch_id == 2

    # P1-2: _refresh_committed_per_asset_shards_uids fails closed if shard ticker missing from reg!
    sh_root = tmp_path / "sh_miss"
    pa_dir = sh_root / "modeA_pre2024" / "per_asset_session_rescued"
    pa_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["UNKNOWN_TK"]),
                "asset_uid": pa.array([123], type=pa.int64()),
                "instrument_type": pa.array([1], type=pa.int16()),
                "listing_epoch_id": pa.array([1], type=pa.int32()),
            }
        ),
        pa_dir / "us_2000_2023_rescued_fp32.parquet",
    )
    reg_empty = pd.DataFrame(
        {
            "market": ["US"],
            "ticker": ["AAPL"],
            "asset_uid": [1],
            "instrument_type": [1],
            "listing_epoch_id": [1],
        }
    )
    with pytest.raises(RuntimeError, match="missing from modeA_pre2024 asset_uid_registry"):
        cli_mod._refresh_committed_per_asset_shards_uids(
            sh_root / "modeA_pre2024",
            reg_df=reg_empty,
            master_uid_index={},
            perp_only_symbols=frozenset(),
            out_root=sh_root,
            dmode="modeA_pre2024",
            min_free_bytes=1,
            soft_cap_bytes=HARD_MAX_WRITTEN_BYTES,
        )

    # 3. P1-3: Feeder fails closed when listing_epoch_id is missing from per-asset shard!
    sh_noep = tmp_path / "sh_noep"
    pa_noep = sh_noep / "modeA_pre2024" / "per_asset_session_rescued"
    pa_noep.mkdir(parents=True)
    t_ok = int(dt.datetime.fromisoformat("2023-06-15T20:00:00+00:00").timestamp()) * 1_000_000_000
    noep_cols: dict[str, Any] = {
        "asset_uid": pa.array([ep1.asset_uid], type=pa.int64()),
        "instrument_type": pa.array([1], type=pa.int16()),
        "ticker": pa.array(["ACME"]),
        "session_epoch_day": pa.array([iso_to_epoch_day("2023-06-15")], type=pa.int32()),
        "avail_ts_ns": pa.array([t_ok], type=pa.int64()),
    }
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        noep_cols[col] = pa.array([0.0], type=pa.float64())
    pq.write_table(pa.table(noep_cols), pa_noep / "us_2000_2023_rescued_fp32.parquet")
    f_noep = V15Intraday1mPretrainFeeder(
        sh_noep,
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        allow_eval_2021_2023=True,
    )
    with pytest.raises(KeyError, match="listing_epoch_id"):
        list(f_noep.iter_per_asset_session_batches())


def test_pass3c_p1_4_p1_5_p1_7_p2_1_per_asset_partial_cn_1991_dst_mode_b_tod_and_low_idx(
    tmp_path: Path,
) -> None:
    """Pass 3C P1-4, P1-5, P1-7, P2-1: Per-asset partial, CN 1991 DST, per-slot TOD & exact low."""
    # 1. P1-4: Same day with full Asset A (09:30..15:59) and early-ending Asset B (09:30..11:00)
    d_iso = "2023-06-15"
    t0 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    us_a = _make_us_rth_session(session_date=d_iso, n_minutes=390, seed=1)
    us_b = _make_us_rth_session(session_date=d_iso, n_minutes=90, seed=2)
    p_part = tmp_path / "per_asset_partial.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAA"] * 390 + ["BBB"] * 90),
                "timestamp_utc": pa.array(
                    np.concatenate([us_a["ts_ns"], us_b["ts_ns"]]),
                    type=pa.timestamp("ns", tz="UTC"),
                ),
                "session_date": pa.array([d_iso] * 480),
                "session_type": pa.array(np.zeros(480, dtype=np.int8)),
                "open": pa.array(np.concatenate([us_a["open"], us_b["open"]])),
                "high": pa.array(np.concatenate([us_a["high"], us_b["high"]])),
                "low": pa.array(np.concatenate([us_a["low"], us_b["low"]])),
                "close": pa.array(np.concatenate([us_a["close"], us_b["close"]])),
                "volume": pa.array(np.concatenate([us_a["volume"], us_b["volume"]])),
            }
        ),
        p_part,
    )
    res_p = rescue_single_1m_parquet_file(
        p_part, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    ks = res_p["kept_asset_sessions"]
    tks_k = ks["ticker"].tolist()
    i_a, i_b = tks_k.index("AAA"), tks_k.index("BBB")
    assert bool(ks["is_partial_session"][i_a]) is False
    assert int(ks["close_window_avail_ts_ns"][i_a]) == t0 + 390 * 60_000_000_000
    assert bool(ks["is_partial_session"][i_b]) is True
    assert int(ks["close_window_avail_ts_ns"][i_b]) == -1
    assert float(ks["close_15m_ret"][i_b]) == 0.0
    assert float(ks["close_30m_ret"][i_b]) == 0.0

    # 2. P1-5: CN historical DST 1991-06-03 (Asia/Shanghai UTC+9 -> 09:30 local = 00:30 UTC!)
    t_cn91 = int(dt.datetime.fromisoformat("1991-06-03T00:30:00+00:00").timestamp()) * 1_000_000_000
    p_cn91 = tmp_path / "cn_1991_dst.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["000001.SZ"]),
                "timestamp_utc": pa.array([t_cn91], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["1991-06-03"]),
                "session_type": pa.array([0], type=pa.int8()),
                "open": pa.array([10.0]),
                "high": pa.array([10.1]),
                "low": pa.array([9.9]),
                "close": pa.array([10.05]),
                "volume": pa.array([1000.0]),
            }
        ),
        p_cn91,
    )
    r_cn_dk = rescue_single_1m_parquet_file(
        p_cn91, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    r_cn_np = rescue_single_1m_parquet_file(
        p_cn91, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="numpy"
    )
    assert r_cn_dk["file_stats"]["n_bars_clean"] == 1
    assert r_cn_np["file_stats"]["n_bars_clean"] == 1

    # 3. P1-7: Per-slot Mode B TOD filtering + missing daily clocks rejected by Mode A auditor!
    tod_root = tmp_path / "tod_perslot"
    mb_dir = tod_root / "modeB_live_t0"
    mb_dir.mkdir(parents=True)
    t_pre24 = (
        int(dt.datetime.fromisoformat("2023-12-29T07:00:00+00:00").timestamp()) * 1_000_000_000
    )
    t_in24 = int(dt.datetime.fromisoformat("2024-01-02T07:00:00+00:00").timestamp()) * 1_000_000_000
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["CN", "CN"]),
                "effective_from_date": pa.array(["2024-01-03", "2024-01-03"]),
                "profile_avail_ts_ns": pa.array([t_in24, t_pre24], type=pa.int64()),
                "rth_slot": pa.array([0, 1], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([100.0, 999.0], type=pa.float32()),
                "lagged_20d_per_asset_vol": pa.array([10.0, 99.0], type=pa.float32()),
            }
        ),
        mb_dir / "causal_tod_20d_profiles_fp32.parquet",
    )
    f_b = V15Intraday1mPretrainFeeder(
        tod_root, dataset_era="dataset_2000", data_mode=DataMode.MODE_B_LIVE_T0, market="CN"
    )
    prof_b = f_b.load_lagged_tod_profile("2024-01-03")
    assert prof_b is not None
    assert float(prof_b[0]) == pytest.approx(10.0)
    assert np.isnan(prof_b[1])  # Pre-2024 slot 1 filtered out per-slot!

    # Auditor rejects market_session_1m_rescued_fp64 missing sched_close/max_clean/max_raw clocks
    bad_ma = tmp_path / "bad_ma_clocks"
    bad_ma.mkdir()
    pq.write_table(
        pa.table(
            {
                "session_date": pa.array(["2023-06-15"]),
                "avail_ts_ns": pa.array([t0], type=pa.int64()),
            }
        ),
        bad_ma / "market_session_1m_rescued_fp64.parquet",
    )
    aud_miss = audit_mode_a_rescued_seal(bad_ma, require_complete_artifact_set=False)
    assert aud_miss["seal_passed"] is False
    assert any(
        v.get("reason") == "missing_required_clock_columns" for v in aud_miss["seal_violations"]
    )

    # 4. P2-1: NumPy running_low_min_idx uses exact price space (-lo_c, not -log(lo_c))!
    lo1 = 100.0
    lo2 = float(np.nextafter(lo1, 0.0))
    p_low = tmp_path / "exact_low.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL", "AAPL"]),
                "timestamp_utc": pa.array(
                    [t0, t0 + 60_000_000_000], type=pa.timestamp("ns", tz="UTC")
                ),
                "session_date": pa.array([d_iso, d_iso]),
                "session_type": pa.array([0, 0], type=pa.int8()),
                "open": pa.array([lo1, lo1]),
                "high": pa.array([lo1, lo1]),
                "low": pa.array([lo1, lo2]),
                "close": pa.array([lo1, lo1]),
                "volume": pa.array([100.0, 100.0]),
            }
        ),
        p_low,
    )
    r_lo_np = rescue_single_1m_parquet_file(
        p_low, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="numpy"
    )
    assert float(r_lo_np["kept_asset_sessions"]["running_low_min_idx"][0]) == 1.0


def test_pass3c_p1_9_and_p1_10_split_coalesce_and_atomic_staged_rollback(tmp_path: Path) -> None:
    """Pass 3C P1-9 & P1-10: Exact pooled split coalescing + atomic staged rollback safety."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import session_close_ts_ns

    cli_mod = _load_cli_module()
    ed = iso_to_epoch_day("2023-06-15")
    t_close = session_close_ts_ns("US", ed)

    row1: dict[str, Any] = {
        "market": "US",
        "session_epoch_day": ed,
        "session_date": "2023-06-15",
        "n_assets_active": 1,
        "n_bars_1m_raw": 390,
        "n_bars_1m_clean": 390,
        "n_bars_1m_quarantined": 0,
        "total_volume": 1000.0,
        "total_dollar_vol": 100_000.0,
        "max_clean_avail_ts_ns": t_close,
        "max_raw_avail_ts_ns": t_close,
    }
    row2 = dict(row1)
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        row1[f"mean_{col}"] = 1.0
        row1[f"median_{col}"] = 1.0
        row2[f"mean_{col}"] = 9.0
        row2[f"median_{col}"] = 9.0

    # P1-9a: Missing pooled per-asset sessions MUST fail closed (no fake median-of-medians!)
    with pytest.raises(ValueError, match="requires pooled_asset_sessions_by_day"):
        cli_mod._coalesce_duplicate_market_day_rows([row1, row2], enforce_mode_a_seal=True)

    # P1-9b: Overlapping ticker across split fragments MUST fail closed!
    pooled_dup: dict[str, Any] = {"ticker": ["AAPL", "AAPL"]}
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        pooled_dup[col] = np.array([1.0, 9.0], dtype=np.float64)
    with pytest.raises(ValueError, match="Overlapping ticker"):
        cli_mod._coalesce_duplicate_market_day_rows(
            [row1, row2],
            enforce_mode_a_seal=True,
            pooled_asset_sessions_by_day={("US", ed): pooled_dup},
        )

    # P1-9c: Disjoint pooled sessions compute EXACT mean & median (NOT median-of-medians!)
    pooled_ok: dict[str, Any] = {
        "ticker": ["A", "B", "C", "D"],
        "tot_volume": np.array([100.0, 200.0, 300.0, 400.0]),
        "tot_dollar_vol": np.array([1e4, 2e4, 3e4, 4e4]),
    }
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        pooled_ok[col] = np.array([1.0, 2.0, 3.0, 100.0], dtype=np.float64)
    merged = cli_mod._coalesce_duplicate_market_day_rows(
        [row1, row2],
        enforce_mode_a_seal=True,
        pooled_asset_sessions_by_day={("US", ed): pooled_ok},
    )
    assert len(merged) == 1
    assert int(merged[0]["n_assets_active"]) == 4
    assert float(merged[0]["mean_rv_1m"]) == pytest.approx(26.5)
    assert float(merged[0]["median_rv_1m"]) == pytest.approx(2.5)  # exact pooled median!

    # P1-10: Atomic swap rolls back cleanly on failure, preserving prior published files intact!
    pub_root = tmp_path / "pub_atomic"
    (pub_root / "modeA_pre2024").mkdir(parents=True)
    (pub_root / "modeB_live_t0").mkdir(parents=True)
    old_a = pub_root / "modeA_pre2024" / "sentinel.txt"
    old_b = pub_root / "modeB_live_t0" / "sentinel.txt"
    old_a.write_text("OLD_PUBLISHED_A", encoding="utf-8")
    old_b.write_text("OLD_PUBLISHED_B", encoding="utf-8")

    # Stage ONLY modeA_pre2024 (missing modeB_live_t0 forces failure on second os.replace!)
    stg_dir = pub_root / ".stage_testfail"
    (stg_dir / "modeA_pre2024").mkdir(parents=True)
    (stg_dir / "modeA_pre2024" / "sentinel.txt").write_text("NEW_STAGED_A", encoding="utf-8")
    with pytest.raises(OSError):
        cli_mod._atomic_promote_staged_modes(pub_root, stg_dir, "testfail")
    # Rollback MUST restore OLD_PUBLISHED_A & OLD_PUBLISHED_B byte-for-byte!
    assert old_a.read_text(encoding="utf-8") == "OLD_PUBLISHED_A"
    assert old_b.read_text(encoding="utf-8") == "OLD_PUBLISHED_B"
    assert not (pub_root / ".prev_testfail").exists()


def test_prop_pass3c_canonical_order_and_boundary_attribution_hypothesis(tmp_path: Path) -> None:
    """Pass 3C #1694 Property: Arbitrary ticker permutation & afternoon rename -> 0 ULP diff."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    d_iso = "2023-06-15"
    d_ed = iso_to_epoch_day(d_iso)
    t_0930 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    t_1559 = int(dt.datetime.fromisoformat(f"{d_iso}T19:59:00+00:00").timestamp()) * 1_000_000_000
    case_counter = [0]

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        perm=st.permutations(["A", "B", "C", "D"]),
        prices=st.lists(
            st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
            min_size=4,
            max_size=4,
        ),
        pm_idx_a=st.integers(min_value=0, max_value=3),
        pm_idx_b=st.integers(min_value=0, max_value=3),
    )
    def _check_perm(perm: list[str], prices: list[float], pm_idx_a: int, pm_idx_b: int) -> None:
        case_counter[0] += 1
        cid = case_counter[0]
        px_map = dict(zip(["A", "B", "C", "D"], prices, strict=True))

        def _make_pq(suffix: str, pm_tk: str) -> Path:
            p = tmp_path / f"hp3_{cid}_{suffix}.parquet"
            tks = list(perm) + [pm_tk]
            pxs = [px_map[t] for t in perm] + [px_map[pm_tk] * 1.01]
            pq.write_table(
                pa.table(
                    {
                        "ticker": pa.array(tks),
                        "timestamp_utc": pa.array(
                            [t_0930] * 4 + [t_1559], type=pa.timestamp("ns", tz="UTC")
                        ),
                        "session_date": pa.array([d_iso] * 5),
                        "session_type": pa.array([0] * 5, type=pa.int8()),
                        "open": pa.array(pxs),
                        "high": pa.array(pxs),
                        "low": pa.array(pxs),
                        "close": pa.array(pxs),
                        "volume": pa.array([1.0] * 5),
                    }
                ),
                p,
            )
            return p

        p1 = _make_pq("a", perm[pm_idx_a])
        p2 = _make_pq("b", perm[pm_idx_b])
        for eng in ("duckdb", "numpy"):
            r1 = rescue_single_1m_parquet_file(
                p1, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
            )
            r2 = rescue_single_1m_parquet_file(
                p2, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
            )
            assert r1["day_slot_tod"][(d_ed, 0)] == r2["day_slot_tod"][(d_ed, 0)]

    _check_perm()


def test_prop_pass3c_midnight_tod_sparse_rollup_and_mode_b_isolation_hypothesis() -> None:
    """Pass 3C #1694 Property: Midnight-only d-1 invariant TOD + sparse rollup never backdates."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        first_vol=st.one_of(
            st.floats(min_value=1e-12, max_value=1e-8, allow_nan=False, allow_infinity=False),
            st.floats(min_value=50.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        ),
        mid_vol=st.one_of(
            st.floats(min_value=1e-12, max_value=1e-8, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        ),
        dm1_vol=st.floats(min_value=1.0, max_value=9000.0, allow_nan=False, allow_infinity=False),
    )
    def _check_midnight_inv(first_vol: float, mid_vol: float, dm1_vol: float) -> None:
        d0 = iso_to_epoch_day("2023-10-01")
        dt_ed = d0 + 21
        base_m: dict[tuple[int, int], list[float]] = {}
        for k in range(20):
            v = first_vol if k == 0 else mid_vol
            base_m[(d0 + k, 0)] = [v, v * 100.0, 1e-5, 0.0, 1.0]
        base_m[(dt_ed, 0)] = [mid_vol, mid_vol * 100.0, 1e-5, 0.0, 1.0]
        with_dm1 = dict(base_m)
        with_dm1[(dt_ed - 1, 1439)] = [dm1_vol, dm1_vol * 100.0, 1e-5, 0.0, 1.0]
        cp_a, t_a = build_causal_checkpoints_and_tod_tables(
            "CRYPTO", base_m, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
        )
        cp_b, t_b = build_causal_checkpoints_and_tod_tables(
            "CRYPTO", with_dm1, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
        )
        va = (
            t_a[(t_a["effective_from_epoch_day"] <= dt_ed) & (t_a["rth_slot"] == 0)]
            .sort_values("effective_from_epoch_day")["lagged_20d_mean_vol"]
            .to_numpy()
        )
        vb = (
            t_b[(t_b["effective_from_epoch_day"] <= dt_ed) & (t_b["rth_slot"] == 0)]
            .sort_values("effective_from_epoch_day")["lagged_20d_mean_vol"]
            .to_numpy()
        )
        assert np.array_equal(va, vb)
        c_a = cp_a[cp_a["session_epoch_day"] == dt_ed]["prefix_vol_ratio_lagged_20d"].to_numpy()
        c_b = cp_b[cp_b["session_epoch_day"] == dt_ed]["prefix_vol_ratio_lagged_20d"].to_numpy()
        assert np.array_equal(c_a, c_b)

    _check_midnight_inv()

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        early_slots=st.lists(
            st.integers(min_value=0, max_value=3), min_size=1, max_size=3, unique=True
        ),
        late_slot=st.integers(min_value=5, max_value=30),
    )
    def _check_sparse_no_backdate(early_slots: list[int], late_slot: int) -> None:
        es = sorted(early_slots)
        t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
        sl_e = np.array(es, dtype=np.int32)
        sl_l = np.array(es + [late_slot], dtype=np.int32)
        ts_e = t0 + sl_e.astype(np.int64) * 60_000_000_000
        ts_l = t0 + sl_l.astype(np.int64) * 60_000_000_000
        re = causal_multiscale_rollup(
            market="US",
            session_date="2023-06-15",
            ts_ns=ts_e,
            rth_slot=sl_e,
            open_p=np.full(len(es), 100.0),
            high_p=np.full(len(es), 101.0),
            low_p=np.full(len(es), 99.0),
            close_p=np.full(len(es), 100.5),
            volume=np.full(len(es), 100.0),
            scales_minutes=(5,),
            include_provisional=True,
            session_complete=False,
        )["5m"]
        rl = causal_multiscale_rollup(
            market="US",
            session_date="2023-06-15",
            ts_ns=ts_l,
            rth_slot=sl_l,
            open_p=np.full(len(es) + 1, 100.0),
            high_p=np.full(len(es) + 1, 101.0),
            low_p=np.full(len(es) + 1, 99.0),
            close_p=np.full(len(es) + 1, 100.5),
            volume=np.full(len(es) + 1, 100.0),
            scales_minutes=(5,),
            include_provisional=True,
            session_complete=False,
        )["5m"]
        assert bool(re["is_finalized"][0]) is False
        assert bool(rl["is_finalized"][0]) is False
        assert int(re["avail_ts_ns"][0]) == int(rl["avail_ts_ns"][0])

    _check_sparse_no_backdate()


# ---------------------------------------------------------------------------
# 11. Pass 4C Forensic Audit Closure Regressions & Hypothesis Suites (#1936)
# ---------------------------------------------------------------------------


def test_pass4c_p0_1_default_sparse_rollup_zero_backdating() -> None:
    """Pass 4C P0-1: Default causal_multiscale_rollup (session_complete=None) NEVER backdates."""
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    t1559 = t0 + 389 * 60_000_000_000
    r1 = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=np.array([t0], dtype=np.int64),
        rth_slot=np.array([0], dtype=np.int32),
        open_p=np.array([100.0]),
        high_p=np.array([101.0]),
        low_p=np.array([99.0]),
        close_p=np.array([100.5]),
        volume=np.array([1000.0]),
        scales_minutes=(5,),
    )["5m"]
    r2 = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=np.array([t0, t1559], dtype=np.int64),
        rth_slot=np.array([0, 389], dtype=np.int32),
        open_p=np.array([100.0, 102.0]),
        high_p=np.array([101.0, 103.0]),
        low_p=np.array([99.0, 101.0]),
        close_p=np.array([100.5, 102.5]),
        volume=np.array([1000.0, 1000.0]),
        scales_minutes=(5,),
    )["5m"]
    assert r1["bucket_id"].tolist() == []
    # Only bucket 77 (whose own closing slot 389 arrived) finalizes; bucket 0 is NOT backdated!
    assert r2["bucket_id"].tolist() == [77]
    assert int(r2["avail_ts_ns"][0]) == t1559 + 60_000_000_000

    # Explicit session_complete=True OR as_of_ts_ns >= 13:35:00Z finalizes bucket 0 honestly!
    r_exp = causal_multiscale_rollup(
        market="US",
        session_date="2023-06-15",
        ts_ns=np.array([t0, t1559], dtype=np.int64),
        rth_slot=np.array([0, 389], dtype=np.int32),
        open_p=np.array([100.0, 102.0]),
        high_p=np.array([101.0, 103.0]),
        low_p=np.array([99.0, 101.0]),
        close_p=np.array([100.5, 102.5]),
        volume=np.array([1000.0, 1000.0]),
        scales_minutes=(5,),
        session_complete=True,
    )["5m"]
    assert r_exp["bucket_id"].tolist() == [0, 77]


def test_pass4c_p0_2_crypto_midnight_rv_bar_invariance_and_append_stability() -> None:
    """Pass 4C P0-2: Crypto midnight-only d-1 causes 0.0 drift on ALL cols incl. mean_rv_bar."""
    d_base = iso_to_epoch_day("2023-11-01")
    d_target = d_base + 21
    slot_no = {
        (d_base + k, 0): [100.0, 10_000.0, (0.0 if k % 2 == 0 else 2e-4), 0.0, 1.0]
        for k in range(20)
    }
    slot_no[(d_target, 0)] = [100.0, 10_000.0, 1e-4, 0.0, 1.0]
    slot_wi = dict(slot_no)
    slot_wi[(d_target - 1, 1439)] = [500.0, 50_000.0, 1e-4, 0.0, 1.0]
    slot_bef = {k: v for k, v in slot_wi.items() if k[0] < d_target}

    _, t_no = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_no, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    _, t_wi = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_wi, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    _, t_bef = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", slot_bef, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    s_no = (
        t_no[t_no["effective_from_epoch_day"] <= d_target]
        .sort_values(["effective_from_epoch_day", "rth_slot"])
        .reset_index(drop=True)
    )
    s_wi = (
        t_wi[t_wi["effective_from_epoch_day"] <= d_target]
        .sort_values(["effective_from_epoch_day", "rth_slot"])
        .reset_index(drop=True)
    )
    s_bef = (
        t_bef[t_bef["effective_from_epoch_day"] <= d_target]
        .sort_values(["effective_from_epoch_day", "rth_slot"])
        .reset_index(drop=True)
    )
    assert s_no.equals(s_wi), "Midnight-only d-1 leaked into <= d_target TOD table!"
    assert s_wi.equals(s_bef), "Appending d_target mutated its own pre-open TOD forecast!"
    rv_last = float(s_wi[s_wi["rth_slot"] == 0]["lagged_20d_mean_rv_bar"].iloc[-1])
    assert rv_last == pytest.approx(1e-4, rel=1e-3)


def test_pass4c_p0_3_gap_day_tod_no_retroactive_deletion(tmp_path: Path) -> None:
    """Pass 4C P0-3: Appending d+2 15:59 across gap day d+1 NEVER deletes d+1 TOD profile."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import get_exchange_open_days

    days_us = get_exchange_open_days(
        "US", iso_to_epoch_day("2023-06-01"), iso_to_epoch_day("2023-06-15")
    )[:6]
    # d0..d3 observed (vols 100,100,100,500), d4 ('2023-06-07') is a gap day, d5 is '2023-06-08'
    s_pre: dict[tuple[int, int], list[float]] = {}
    for d, v_val in zip(days_us[:4], (100.0, 100.0, 100.0, 500.0), strict=True):
        s_pre[(d, 0)] = [v_val, v_val * 100.0, 1e-4, 0.0, 1.0]
    s_fut = dict(s_pre)
    s_fut[(days_us[5], 389)] = [300.0, 30_000.0, 1e-4, 0.0, 1.0]

    _, tod_pre = build_causal_checkpoints_and_tod_tables(
        "US", s_pre, min_obs=3, enforce_mode_a_seal=True
    )
    _, tod_fut = build_causal_checkpoints_and_tod_tables(
        "US", s_fut, min_obs=3, enforce_mode_a_seal=True
    )
    gap_iso = epoch_day_to_iso(days_us[4])
    assert gap_iso in set(tod_pre["effective_from_date"])
    assert gap_iso in set(tod_fut["effective_from_date"])  # NEVER deleted!

    for lbl, df_t in (("pre", tod_pre), ("fut", tod_fut)):
        r_dir = tmp_path / f"gap_{lbl}"
        (r_dir / "modeA_pre2024").mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pandas(df_t, preserve_index=False),
            r_dir / "modeA_pre2024" / "causal_tod_20d_profiles_fp32.parquet",
        )
    f_pre = V15Intraday1mPretrainFeeder(
        tmp_path / "gap_pre",
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        allow_eval_2021_2023=True,
    )
    f_fut = V15Intraday1mPretrainFeeder(
        tmp_path / "gap_fut",
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        market="US",
        allow_eval_2021_2023=True,
    )
    p_pre = f_pre.load_lagged_tod_profile(gap_iso, scope="market_total")
    p_fut = f_fut.load_lagged_tod_profile(gap_iso, scope="market_total")
    assert p_pre is not None and p_fut is not None
    assert float(p_pre[0]) == pytest.approx(200.0, rel=1e-4)
    assert float(p_fut[0]) == float(p_pre[0])


def test_pass4c_p0_4_duckdb_multichunk_pruning_zero_ulp_morning_invariance(tmp_path: Path) -> None:
    """Pass 4C P0-4: Multi-RG DuckDB ticker pruning cut shift gives 0.0 (0 ULP) morning diff."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import _rescue_single_1m_parquet_duckdb

    d_iso = "2023-06-15"
    ed = iso_to_epoch_day(d_iso)
    t_0930 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    t_1559 = int(dt.datetime.fromisoformat(f"{d_iso}T19:59:00+00:00").timestamp()) * 1_000_000_000

    def _run_2rg(pm_tk: str) -> float:
        p = tmp_path / f"mc_{pm_tk}.parquet"
        tbl = pa.table(
            {
                "ticker": pa.array(["A", "B", "C", pm_tk]),
                "timestamp_utc": pa.array(
                    [t_0930, t_0930, t_0930, t_1559], type=pa.timestamp("ns", tz="UTC")
                ),
                "session_date": pa.array([d_iso] * 4),
                "session_type": pa.array([0, 0, 0, 0], type=pa.int8()),
                "open": pa.array([100.00, 100.01, 100.08, 100.05]),
                "high": pa.array([100.00, 100.01, 100.08, 100.05]),
                "low": pa.array([100.00, 100.01, 100.08, 100.05]),
                "close": pa.array([100.00, 100.01, 100.08, 100.05]),
                "volume": pa.array([1.0, 1.0, 1.0, 1.0]),
            }
        )
        pq.write_table(tbl, p, row_group_size=2)
        res = _rescue_single_1m_parquet_duckdb(
            p,
            market="US",
            era_bucket="us_2000_2023",
            enforce_mode_a_seal=True,
            chunk_target_rows=2,
        )
        return float(res["day_slot_tod"][(ed, 0)][1])

    dv_c = _run_2rg("C")
    dv_b = _run_2rg("B")
    assert dv_c == dv_b == math.fsum([100.00, 100.01, 100.08])


def test_pass4c_p1_1_checkpoint_staleness_and_external_capture_watermark() -> None:
    """Pass 4C P1-1: Causal last_obs_slot/is_stale_checkpoint + external capture watermark."""
    ed = iso_to_epoch_day("2026-08-07")
    slot_map = {(ed, sl): [100.0, 1000.0, 1e-4, 10.0, 10.0] for sl in range(52)}  # 09:30..10:21

    # 1. Without watermark: post-10:21 checkpoints explicitly flagged is_stale_checkpoint=True!
    cp_no_wm, _ = build_causal_checkpoints_and_tod_tables(
        "CN", slot_map, min_obs=3, enforce_mode_a_seal=False
    )
    fresh = cp_no_wm[cp_no_wm["checkpoint_slot"] <= 51]
    stale = cp_no_wm[cp_no_wm["checkpoint_slot"] > 51]
    assert len(fresh) >= 3 and len(stale) >= 5
    assert bool((~fresh["is_stale_checkpoint"]).all())
    assert bool(stale["is_stale_checkpoint"].all())
    assert bool((stale["last_obs_slot"] == 51).all())

    # 2. With external capture watermark at 10:21 CST (02:21Z): 0 post-capture checkpoints emitted!
    wm_ns = int(dt.datetime.fromisoformat("2026-08-07T02:21:00+00:00").timestamp()) * 1_000_000_000
    cp_wm, _ = build_causal_checkpoints_and_tod_tables(
        "CN",
        slot_map,
        min_obs=3,
        enforce_mode_a_seal=False,
        capture_watermark_ts_ns=wm_ns,
    )
    assert bool((cp_wm["checkpoint_avail_ts_ns"] <= wm_ns).all())
    assert bool((~cp_wm["is_stale_checkpoint"]).all())


def test_pass4c_p1_2_multi_epoch_registry_and_shard_refresh_separation(tmp_path: Path) -> None:
    """Pass 4C P1-2: Multi-epoch registry & shard refresh preserve Epoch-1 vs Epoch-2 UIDs."""
    from mars_titan.v15.contracts.asset_uid import build_canonical_asset_descriptor

    cli_mod = _load_cli_module()
    ep1 = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2005-01-03",
        listing_epoch_id=1,
    )
    ep2 = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2020-01-02",
        listing_epoch_id=2,
    )
    master_ep = {(1, "ACME"): [ep1, ep2]}
    d_2015 = iso_to_epoch_day("2015-06-15")
    d_2022 = iso_to_epoch_day("2022-06-15")

    reg_df, _, n_matched = cli_mod._build_asset_registry_df(
        {("US", "ACME"): [d_2015, d_2022, 780, 2, 1e6]},
        master_index=master_ep,
        perp_only_symbols=frozenset(),
    )
    assert n_matched == 2
    assert sorted(reg_df["listing_epoch_id"].tolist()) == [1, 2]

    root = tmp_path / "multi_ep"
    pa_dir = root / "modeA_pre2024" / "per_asset_session_rescued"
    pa_dir.mkdir(parents=True)
    sh_p = pa_dir / "us_2000_2023_rescued_fp32.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["ACME", "ACME"]),
                "session_epoch_day": pa.array([d_2015, d_2022], type=pa.int32()),
                "asset_uid": pa.array([999, 999], type=pa.int64()),
                "instrument_type": pa.array([1, 1], type=pa.int16()),
                "listing_epoch_id": pa.array([9, 9], type=pa.int32()),
            }
        ),
        sh_p,
    )
    n_ref = cli_mod._refresh_committed_per_asset_shards_uids(
        root / "modeA_pre2024",
        reg_df=reg_df,
        master_uid_index=master_ep,
        perp_only_symbols=frozenset(),
        out_root=root,
        dmode="modeA_pre2024",
        min_free_bytes=1,
        soft_cap_bytes=HARD_MAX_WRITTEN_BYTES,
    )
    assert n_ref == 2
    out_t = pq.read_table(sh_p)
    assert out_t["asset_uid"].to_pylist() == [ep1.asset_uid, ep2.asset_uid]
    assert out_t["listing_epoch_id"].to_pylist() == [1, 2]


def test_pass4c_p1_3_p1_4_p2_2_p2_3_p2_5_parity_per_asset_clock_pre1970_overflow_rg_stats(
    tmp_path: Path,
) -> None:
    """Pass 4C P1-3, P1-4, P2-2, P2-3, P2-5: Engine parity, per-asset clock, 1969, 1e308, RG."""
    # 1. P1-3a: 17-bar CN (9 AM + 8 PM -> 1 same-segment lag-8 pair < 2) -> all 3 engines = 0.5!
    d_cn = "2023-06-15"
    t_am = int(dt.datetime.fromisoformat(f"{d_cn}T01:31:00+00:00").timestamp()) * 1_000_000_000
    t_pm = int(dt.datetime.fromisoformat(f"{d_cn}T05:01:00+00:00").timestamp()) * 1_000_000_000
    ts_cn = np.concatenate(
        [
            t_am + np.arange(9, dtype=np.int64) * 60_000_000_000,
            t_pm + np.arange(8, dtype=np.int64) * 60_000_000_000,
        ]
    )
    rng = np.random.default_rng(77)
    c_cn = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, 17)))
    o_cn = np.concatenate([[10.0], c_cn[:-1]])
    h_cn = np.maximum(o_cn, c_cn) + 0.01
    l_cn = np.minimum(o_cn, c_cn) - 0.01
    v_cn = np.full(17, 1000.0)
    p_cn17 = tmp_path / "cn17.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["000001.SZ"] * 17),
                "timestamp_utc": pa.array(ts_cn, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array([d_cn] * 17),
                "session_type": pa.array(np.zeros(17, dtype=np.int8)),
                "open": pa.array(o_cn),
                "high": pa.array(h_cn),
                "low": pa.array(l_cn),
                "close": pa.array(c_cn),
                "volume": pa.array(v_cn),
            }
        ),
        p_cn17,
    )
    sc_17 = extract_causal_1m_session_features(
        market="CN",
        session_date=d_cn,
        ts_ns=ts_cn,
        open_p=o_cn,
        high_p=h_cn,
        low_p=l_cn,
        close_p=c_cn,
        volume=v_cn,
    )
    dk_17 = rescue_single_1m_parquet_file(
        p_cn17, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    np_17 = rescue_single_1m_parquet_file(
        p_cn17, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="numpy"
    )
    assert float(sc_17.session_summary["rough_vol_h_1m"]) == 0.5
    assert float(dk_17["kept_asset_sessions"]["rough_vol_h_1m"][0]) == 0.5
    assert float(np_17["kept_asset_sessions"]["rough_vol_h_1m"][0]) == 0.5

    # 2. P1-3b: Tiny vol 1e-15 -> DuckDB matches Scalar & NumPy (ofi_1m == 0.0, exact vwap_rel)!
    t_us = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
    ts5 = t_us + np.arange(5, dtype=np.int64) * 60_000_000_000
    o5 = np.array([100.0, 100.5, 101.0, 101.5, 102.0])
    c5 = np.array([100.5, 101.0, 101.5, 102.0, 102.5])
    h5 = c5 + 0.1
    l5 = o5 - 0.1
    v_tiny = np.full(5, 1e-15)
    p_tiny = tmp_path / "tiny_v.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 5),
                "timestamp_utc": pa.array(ts5, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"] * 5),
                "session_type": pa.array(np.zeros(5, dtype=np.int8)),
                "open": pa.array(o5),
                "high": pa.array(h5),
                "low": pa.array(l5),
                "close": pa.array(c5),
                "volume": pa.array(v_tiny),
            }
        ),
        p_tiny,
    )
    dk_t = rescue_single_1m_parquet_file(
        p_tiny, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    np_t = rescue_single_1m_parquet_file(
        p_tiny, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="numpy"
    )
    assert float(dk_t["kept_asset_sessions"]["ofi_1m"][0]) == 0.0
    assert float(dk_t["kept_asset_sessions"]["vwap_rel_close"][0]) == pytest.approx(
        float(np_t["kept_asset_sessions"]["vwap_rel_close"][0]), abs=1e-12
    )

    # 3. P1-4: Rejected 19:00 ET print on BBB NEVER shifts AAA's per-asset avail_ts_ns!
    us_a = _make_us_rth_session(session_date="2023-06-15", n_minutes=390, seed=11)
    t_1900 = int(dt.datetime.fromisoformat("2023-06-15T23:00:00+00:00").timestamp()) * 1_000_000_000
    t_1600 = t_us + 390 * 60_000_000_000
    p_ah = tmp_path / "cross_ah.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAA"] * 390 + ["BBB"]),
                "timestamp_utc": pa.array(
                    np.append(us_a["ts_ns"], t_1900), type=pa.timestamp("ns", tz="UTC")
                ),
                "session_date": pa.array(["2023-06-15"] * 391),
                "session_type": pa.array(np.zeros(391, dtype=np.int8)),
                "open": pa.array(np.append(us_a["open"], 50.0)),
                "high": pa.array(np.append(us_a["high"], 50.0)),
                "low": pa.array(np.append(us_a["low"], 50.0)),
                "close": pa.array(np.append(us_a["close"], 50.0)),
                "volume": pa.array(np.append(us_a["volume"], 100.0)),
            }
        ),
        p_ah,
    )
    r_ah = rescue_single_1m_parquet_file(
        p_ah, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    assert int(r_ah["kept_asset_sessions"]["avail_ts_ns"][0]) == t_1600
    assert int(r_ah["kept_asset_sessions"]["close_window_avail_ts_ns"][0]) == t_1600

    # 4. P2-2: Pre-1970 1969-12-31 clean bars kept identically by DuckDB & NumPy!
    t_69 = int(dt.datetime.fromisoformat("1969-12-31T14:30:00+00:00").timestamp()) * 1_000_000_000
    p_69 = tmp_path / "us1969.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["IBM"] * 5),
                "timestamp_utc": pa.array(
                    t_69 + np.arange(5, dtype=np.int64) * 60_000_000_000,
                    type=pa.timestamp("ns", tz="UTC"),
                ),
                "session_date": pa.array(["1969-12-31"] * 5),
                "session_type": pa.array(np.zeros(5, dtype=np.int8)),
                "open": pa.array(o5),
                "high": pa.array(h5),
                "low": pa.array(l5),
                "close": pa.array(c5),
                "volume": pa.array(np.full(5, 100.0)),
            }
        ),
        p_69,
    )
    r_69_dk = rescue_single_1m_parquet_file(
        p_69, market="US", era_bucket="us_1992_1999", enforce_mode_a_seal=True, engine="duckdb"
    )
    r_69_np = rescue_single_1m_parquet_file(
        p_69, market="US", era_bucket="us_1992_1999", enforce_mode_a_seal=True, engine="numpy"
    )
    assert r_69_dk["file_stats"]["n_bars_clean"] == 5
    assert r_69_np["file_stats"]["n_bars_clean"] == 5

    # 5. P2-3: Extreme volume 1e308 stays finite across Scalar, NumPy, and DuckDB!
    v_huge = np.full(5, 1e308)
    p_huge = tmp_path / "huge_v.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["AAPL"] * 5),
                "timestamp_utc": pa.array(ts5, type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15"] * 5),
                "session_type": pa.array(np.zeros(5, dtype=np.int8)),
                "open": pa.array(o5),
                "high": pa.array(h5),
                "low": pa.array(l5),
                "close": pa.array(c5),
                "volume": pa.array(v_huge),
            }
        ),
        p_huge,
    )
    sc_h = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts5,
        open_p=o5,
        high_p=h5,
        low_p=l5,
        close_p=c5,
        volume=v_huge,
    )
    assert bool(np.all(np.isfinite(sc_h.features)))
    for eng in ("duckdb", "numpy"):
        rh = rescue_single_1m_parquet_file(
            p_huge, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        for col_f in ("ofi_1m", "vwap_zscore_close", "vwap_rel_close"):
            assert np.isfinite(float(rh["kept_asset_sessions"][col_f][0])), f"{eng}:{col_f} NaN!"

    # 6. P2-5: Partial RG stats (write_statistics=False on RG) triggers full-scan fallback cleanly!
    p_nostat = tmp_path / "cn_nostats.parquet"
    t_91 = int(dt.datetime.fromisoformat("1991-06-03T00:30:00+00:00").timestamp()) * 1_000_000_000
    t_23 = int(dt.datetime.fromisoformat("2023-06-15T01:30:00+00:00").timestamp()) * 1_000_000_000
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["000001.SZ", "000001.SZ"]),
                "timestamp_utc": pa.array([t_23, t_91], type=pa.timestamp("ns", tz="UTC")),
                "session_date": pa.array(["2023-06-15", "1991-06-03"]),
                "session_type": pa.array([0, 0], type=pa.int8()),
                "open": pa.array([10.0, 10.0]),
                "high": pa.array([10.1, 10.1]),
                "low": pa.array([9.9, 9.9]),
                "close": pa.array([10.05, 10.05]),
                "volume": pa.array([1000.0, 1000.0]),
            }
        ),
        p_nostat,
        row_group_size=1,
        write_statistics=False,
    )
    r_ns = rescue_single_1m_parquet_file(
        p_nostat, market="CN", era_bucket="cn_2006_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    assert r_ns["file_stats"]["n_bars_clean"] == 2


def test_pass4c_p1_5_p1_6_p1_7_crypto_quarantined_mutation_cache_security_and_atomicity(
    tmp_path: Path,
) -> None:
    """Pass 4C P1-5, P1-6, P1-7: Crypto writer quar/mut, 0o700 JSON cache, 3-item atomic swap."""
    cli_mod = _load_cli_module()

    # 1. P1-5a: All-quarantined day d20 MUST NOT evict d0 in _materialize_crypto_1m_prefix_table!
    d0 = iso_to_epoch_day("2023-11-01")
    rows_q: list[dict[str, Any]] = []
    for k in range(20):
        d_s = epoch_day_to_iso(d0 + k)
        t_ms = int(dt.datetime.fromisoformat(f"{d_s}T00:00:00+00:00").timestamp()) * 1000
        vol_k = 200.0 if k == 0 else 100.0  # mean over 20 days = 105.0
        rows_q.append(
            {
                "symbol": "BTCUSDT",
                "session_date": d_s,
                "bar_start_ts_ms": t_ms,
                "bar_end_ts_ms": t_ms + 59_999,
                "open": 35000.0,
                "high": 35010.0,
                "low": 34990.0,
                "close": 35005.0,
                "volume": vol_k,
                "quote_volume": vol_k * 35000.0,
                "taker_buy_quote_volume": vol_k * 17500.0,
            }
        )
    # Add all-quarantined day d20 (negative price!) + non-consecutive target d22 (vol=105.0)
    d20_s = epoch_day_to_iso(d0 + 20)
    t20 = int(dt.datetime.fromisoformat(f"{d20_s}T12:00:00+00:00").timestamp()) * 1000
    rows_q.append(
        {
            "symbol": "BTCUSDT",
            "session_date": d20_s,
            "bar_start_ts_ms": t20,
            "bar_end_ts_ms": t20 + 59_999,
            "open": -1.0,
            "high": -1.0,
            "low": -1.0,
            "close": -1.0,
            "volume": 100.0,
            "quote_volume": 100.0,
            "taker_buy_quote_volume": 50.0,
        }
    )
    d22_s = epoch_day_to_iso(d0 + 22)
    t22 = int(dt.datetime.fromisoformat(f"{d22_s}T00:00:00+00:00").timestamp()) * 1000
    rows_q.append(
        {
            "symbol": "BTCUSDT",
            "session_date": d22_s,
            "bar_start_ts_ms": t22,
            "bar_end_ts_ms": t22 + 59_999,
            "open": 35000.0,
            "high": 35010.0,
            "low": 34990.0,
            "close": 35005.0,
            "volume": 105.0,
            "quote_volume": 105.0 * 35000.0,
            "taker_buy_quote_volume": 105.0 * 17500.0,
        }
    )
    p_q = tmp_path / "cr_quar.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_q), preserve_index=False), p_q)
    out_q = tmp_path / "out_q" / "cr.parquet"
    res_q = cli_mod._materialize_crypto_1m_prefix_table(
        [p_q],
        out_q,
        out_root=tmp_path / "out_q",
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1,
    )
    assert res_q["row_conservation_ok"] is True
    assert res_q["quarantined_rows"] == 1
    df_q = pq.read_table(out_q).to_pandas()
    r22 = df_q[df_q["session_date"] == d22_s]
    assert float(r22["vol_ratio_causal"].iloc[0]) == pytest.approx(1.0, abs=1e-12)

    # 1b. P1-5b: Writer-level afternoon mutation invariance on persisted Crypto parquet!
    cr_s = _make_crypto_session(session_date="2023-12-15", n_minutes=60, seed=5)
    df_base_c = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"] * 60,
            "session_date": ["2023-12-15"] * 60,
            "bar_start_ts_ms": cr_s["ts_ns"] // 1_000_000,
            "bar_end_ts_ms": cr_s["bar_end_ts_ns"] // 1_000_000,
            "open": cr_s["open"],
            "high": cr_s["high"],
            "low": cr_s["low"],
            "close": cr_s["close"],
            "volume": cr_s["volume"],
            "quote_volume": cr_s["quote_volume"],
            "taker_buy_quote_volume": cr_s["taker_buy_quote_volume"],
        }
    )
    df_mut_c = df_base_c.copy()
    df_mut_c.loc[30:, ["open", "high", "low", "close"]] *= 1.35
    df_mut_c.loc[30:, ["volume", "quote_volume", "taker_buy_quote_volume"]] *= 80.0
    p_cb, p_cm = tmp_path / "cb.parquet", tmp_path / "cm.parquet"
    pq.write_table(pa.Table.from_pandas(df_base_c, preserve_index=False), p_cb)
    pq.write_table(pa.Table.from_pandas(df_mut_c, preserve_index=False), p_cm)
    ob, om = tmp_path / "oc" / "b.parquet", tmp_path / "oc" / "m.parquet"
    for src_c, dst_c in ((p_cb, ob), (p_cm, om)):
        cli_mod._materialize_crypto_1m_prefix_table(
            [src_c],
            dst_c,
            out_root=tmp_path / "oc",
            enforce_mode_a_seal=True,
            master_index={},
            perp_only_symbols=frozenset(),
            min_free_bytes=1,
        )
    dfb = pq.read_table(ob).to_pandas().iloc[:30].reset_index(drop=True)
    dfm = pq.read_table(om).to_pandas().iloc[:30].reset_index(drop=True)
    assert dfb.equals(dfm)

    # 2. P1-6: Secure 0o700 cache dir rejects symlink + ZERO pickle in CLI source!
    real_d = tmp_path / "real_cache_target"
    real_d.mkdir()
    sym_d = tmp_path / "sym_cache"
    sym_d.symlink_to(real_d)
    with pytest.raises(PermissionError, match="symlink"):
        cli_mod._ensure_secure_cache_dir(sym_d)
    sec_d = cli_mod._ensure_secure_cache_dir(tmp_path / "ok_cache")
    assert (os.lstat(sec_d).st_mode & 0o777) == 0o700
    cli_src = (REPO_ROOT / "scripts" / "v15_rescue_1m_intraday_layer.py").read_text(
        encoding="utf-8"
    )
    assert "import pickle" not in cli_src
    assert "pickle.load" not in cli_src

    # 3. P1-7: 3-item atomic promotion (modeA + modeB + manifest) rolls back ALL 3 on failure!
    pub = tmp_path / "pub3"
    (pub / "modeA_pre2024").mkdir(parents=True)
    (pub / "modeB_live_t0").mkdir(parents=True)
    (pub / "modeA_pre2024" / "a.txt").write_text("OLD_A", encoding="utf-8")
    (pub / "modeB_live_t0" / "b.txt").write_text("OLD_B", encoding="utf-8")
    (pub / "manifest_1m_sha256.json").write_text('{"v":"OLD"}', encoding="utf-8")
    stg = pub / ".stage_p17"
    (stg / "modeA_pre2024").mkdir(parents=True)
    (stg / "modeB_live_t0").mkdir(parents=True)
    (stg / "modeA_pre2024" / "a.txt").write_text("NEW_A", encoding="utf-8")
    (stg / "modeB_live_t0" / "b.txt").write_text("NEW_B", encoding="utf-8")
    # Missing manifest_1m_sha256.json in stage_dir MUST abort BEFORE moving anything!
    with pytest.raises(FileNotFoundError):
        cli_mod._atomic_promote_staged_modes(pub, stg, "p17")
    assert (pub / "modeA_pre2024" / "a.txt").read_text(encoding="utf-8") == "OLD_A"
    assert (pub / "modeB_live_t0" / "b.txt").read_text(encoding="utf-8") == "OLD_B"
    assert (pub / "manifest_1m_sha256.json").read_text(encoding="utf-8") == '{"v":"OLD"}'


def test_prop_pass4c_default_rollup_gap_tod_and_multichunk_duckdb_hypothesis(
    tmp_path: Path,
) -> None:
    """Pass 4C #1694 Property: Default sparse rollup, gap-day TOD, and multi-chunk DuckDB 0 ULP."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from mars_titan.v15.data_pipeline.intraday_1m_rescue import _rescue_single_1m_parquet_duckdb

    # Property 1: Default causal_multiscale_rollup (session_complete=None) never backdates bkt 0!
    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        early_slots=st.lists(
            st.integers(min_value=0, max_value=3), min_size=1, max_size=3, unique=True
        ),
        late_slot=st.sampled_from([5, 10, 60, 200, 389]),
    )
    def _prop_default_rollup(early_slots: list[int], late_slot: int) -> None:
        es = sorted(early_slots)
        t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 1_000_000_000
        sl_e = np.array(es, dtype=np.int32)
        sl_l = np.array(es + [late_slot], dtype=np.int32)
        r_e = causal_multiscale_rollup(
            market="US",
            session_date="2023-06-15",
            ts_ns=t0 + sl_e.astype(np.int64) * 60_000_000_000,
            rth_slot=sl_e,
            open_p=np.full(len(es), 100.0),
            high_p=np.full(len(es), 101.0),
            low_p=np.full(len(es), 99.0),
            close_p=np.full(len(es), 100.5),
            volume=np.full(len(es), 100.0),
            scales_minutes=(5,),
        )["5m"]
        r_l = causal_multiscale_rollup(
            market="US",
            session_date="2023-06-15",
            ts_ns=t0 + sl_l.astype(np.int64) * 60_000_000_000,
            rth_slot=sl_l,
            open_p=np.full(len(es) + 1, 100.0),
            high_p=np.full(len(es) + 1, 101.0),
            low_p=np.full(len(es) + 1, 99.0),
            close_p=np.full(len(es) + 1, 100.5),
            volume=np.full(len(es) + 1, 100.0),
            scales_minutes=(5,),
        )["5m"]
        assert 0 not in r_e["bucket_id"].tolist()
        assert 0 not in r_l["bucket_id"].tolist()

    _prop_default_rollup()

    # Property 2: Arbitrary multi-chunk DuckDB afternoon rename with wide dynamic-range volumes
    # and opposing sdv signs -> EXACT 0-ULP Kulisch superaccumulator match with math.fsum!
    cnt_p = [0]
    d_iso = "2023-06-15"
    ed = iso_to_epoch_day(d_iso)
    t_0930 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    t_1559 = int(dt.datetime.fromisoformat(f"{d_iso}T19:59:00+00:00").timestamp()) * 1_000_000_000

    @settings(derandomize=True, max_examples=12, deadline=None, database=None)
    @given(
        pxs=st.lists(
            st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
            min_size=3,
            max_size=3,
        ),
        vols=st.lists(
            st.sampled_from([2.0**-92, 2.0**-53, 1.0, 100.0, 1e28]),
            min_size=3,
            max_size=3,
        ),
        signs=st.lists(st.sampled_from([-1, 1]), min_size=3, max_size=3),
    )
    def _prop_multichunk_ulp(pxs: list[float], vols: list[float], signs: list[int]) -> None:
        cnt_p[0] += 1
        vals_v, vals_dv, vals_sdv = [], [], []
        o_l = [p - 0.5 * s for p, s in zip(pxs, signs, strict=True)]
        c_l = [p + 0.5 * s for p, s in zip(pxs, signs, strict=True)]
        h_l = [max(o, c) for o, c in zip(o_l, c_l, strict=True)]
        l_l = [min(o, c) for o, c in zip(o_l, c_l, strict=True)]
        for pm_tk in ("C", "B"):
            p = tmp_path / f"h4c_{cnt_p[0]}_{pm_tk}.parquet"
            pq.write_table(
                pa.table(
                    {
                        "ticker": pa.array(["A", "B", "C", pm_tk]),
                        "timestamp_utc": pa.array(
                            [t_0930, t_0930, t_0930, t_1559], type=pa.timestamp("ns", tz="UTC")
                        ),
                        "session_date": pa.array([d_iso] * 4),
                        "session_type": pa.array([0, 0, 0, 0], type=pa.int8()),
                        "open": pa.array(o_l + [o_l[0]]),
                        "high": pa.array(h_l + [h_l[0]]),
                        "low": pa.array(l_l + [l_l[0]]),
                        "close": pa.array(c_l + [c_l[0]]),
                        "volume": pa.array(vols + [1.0]),
                    }
                ),
                p,
                row_group_size=2,
            )
            r = _rescue_single_1m_parquet_duckdb(
                p,
                market="US",
                era_bucket="us_2000_2023",
                enforce_mode_a_seal=True,
                chunk_target_rows=2,
            )
            t_slot = r["day_slot_tod"][(ed, 0)]
            vals_v.append(float(t_slot[0]))
            vals_dv.append(float(t_slot[1]))
            vals_sdv.append(float(t_slot[3]))
        exp_v = math.fsum(vols)
        dvs = [((h + lo + c) / 3.0) * v for h, lo, c, v in zip(h_l, l_l, c_l, vols, strict=True)]
        sdvs = [float(s) * dv for s, dv in zip(signs, dvs, strict=True)]
        assert vals_v[0] == vals_v[1] == exp_v
        assert vals_dv[0] == vals_dv[1] == math.fsum(dvs)
        assert vals_sdv[0] == vals_sdv[1] == math.fsum(sdvs)

    _prop_multichunk_ulp()


# ---------------------------------------------------------------------------
# 12. Pass 5C Adversarial Closure Regression Suite (3 P0 + 4 P1 + 3 P2)
# ---------------------------------------------------------------------------


def test_pass5c_p0_1_gate_a_extreme_afternoon_volume_zero_morning_leak() -> None:
    """Pass 5C P0-1: Mutating bar 389 to 1e151 causes literal 0.000e+00 drift on bars 0..120."""
    rng = np.random.default_rng(17)
    n_m = 390
    t0 = int(dt.datetime.fromisoformat("2023-06-15T13:30:00+00:00").timestamp()) * 10**9
    ts = t0 + np.arange(n_m, dtype=np.int64) * 60 * 10**9
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n_m)))
    o = np.concatenate(([100.0], c[:-1]))
    sp = rng.uniform(0.02, 0.15, size=n_m)
    h = np.maximum(o, c) + sp
    lo = np.maximum(np.minimum(o, c) - sp, 1e-3)
    v = rng.uniform(5000.0, 25000.0, size=n_m)
    v_mut = v.copy()
    v_mut[389] = 1e151
    tod = np.full(n_m, 15000.0, dtype=np.float64)

    ob = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v,
        prev_session_close=99.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )
    om = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v_mut,
        prev_session_close=99.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )
    assert float(np.max(np.abs(ob.features[:389] - om.features[:389]))) == 0.0
    assert bool(np.all(np.isfinite(om.features)))

    # Also test Probe 3 high-condition Neumaier prefix (v[0]=1e16, v[1:]=1.0, v[389]=1e308)
    v2 = np.ones(n_m, dtype=np.float64)
    v2[0] = 1e16
    v2_mut = v2.copy()
    v2_mut[389] = 1e308
    o2b = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v2,
        prev_session_close=99.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )
    o2m = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v2_mut,
        prev_session_close=99.5,
        tod_vol_profile=tod,
        enforce_mode_a_seal=True,
    )
    assert float(np.max(np.abs(o2b.features[:389] - o2m.features[:389]))) == 0.0
    assert bool(np.all(np.isfinite(o2m.features)))


def test_pass5c_p0_2_crypto_tiny_vol_midnight_only_checkpoint_and_writer_parity(
    tmp_path: Path,
) -> None:
    """Pass 5C P0-2: Tiny volume < 1e-8 preserves exact eps=1e-8 floor on midnight-only d-1."""
    d_base = iso_to_epoch_day("2023-11-01")
    d_target = d_base + 21
    s_no: dict[tuple[int, int], list[float]] = {
        (d_base + k, 0): [1e-10, 1e-6, 1e-4, 0.0, 1.0] for k in range(20)
    }
    s_no[(d_target, 0)] = [1e-10, 1e-6, 1e-4, 0.0, 1.0]
    s_wi = dict(s_no)
    s_wi[(d_target - 1, 1439)] = [500.0, 50000.0, 1e-4, 0.0, 1.0]

    cp_no, tod_no = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", s_no, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    cp_wi, tod_wi = build_causal_checkpoints_and_tod_tables(
        "CRYPTO", s_wi, tod_window_sessions=20, min_obs=3, enforce_mode_a_seal=True
    )
    r_no = cp_no[cp_no["session_epoch_day"] == d_target]["prefix_vol_ratio_lagged_20d"].to_numpy()
    r_wi = cp_wi[cp_wi["session_epoch_day"] == d_target]["prefix_vol_ratio_lagged_20d"].to_numpy()
    assert np.array_equal(r_no, r_wi)
    assert np.isclose(r_no[0], 0.01, rtol=0.0, atol=1e-12)
    assert (
        tod_no[tod_no["effective_from_epoch_day"] <= d_target]
        .reset_index(drop=True)
        .equals(tod_wi[tod_wi["effective_from_epoch_day"] <= d_target].reset_index(drop=True))
    )

    # Also verify persisted Crypto writer _materialize_crypto_1m_prefix_table (Probe 2B)
    cli = _load_cli_module()

    def _mk_crypto(name: str, with_mid: bool) -> Path:
        rows_ts, rows_be, rows_sd, rows_v = [], [], [], []
        for k in range(20):
            ed_k = d_base + k
            rows_ts.append(ed_k * 86_400_000)
            rows_be.append(ed_k * 86_400_000 + 59_999)
            rows_sd.append(epoch_day_to_iso(ed_k))
            rows_v.append(1e-10)
        if with_mid:
            ed_m = d_target - 1
            t_m = ed_m * 86_400_000 + 1439 * 60_000
            rows_ts.append(t_m)
            rows_be.append(t_m + 59_999)
            rows_sd.append(epoch_day_to_iso(ed_m))
            rows_v.append(500.0)
        rows_ts.append(d_target * 86_400_000)
        rows_be.append(d_target * 86_400_000 + 59_999)
        rows_sd.append(epoch_day_to_iso(d_target))
        rows_v.append(1e-10)
        n_r = len(rows_ts)
        p = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "symbol": pa.array(["BTCUSDT"] * n_r),
                    "bar_start_ts_ms": pa.array(rows_ts, type=pa.int64()),
                    "bar_end_ts_ms": pa.array(rows_be, type=pa.int64()),
                    "session_date": pa.array(rows_sd),
                    "open": pa.array([100.0] * n_r),
                    "high": pa.array([101.0] * n_r),
                    "low": pa.array([99.0] * n_r),
                    "close": pa.array([100.5] * n_r),
                    "volume": pa.array(rows_v, type=pa.float64()),
                }
            ),
            p,
        )
        return p

    out_no = tmp_path / "cr_no.parquet"
    out_wi = tmp_path / "cr_wi.parquet"
    cli._materialize_crypto_1m_prefix_table(
        [_mk_crypto("in_no", False)],
        out_no,
        out_root=tmp_path,
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1024,
    )
    cli._materialize_crypto_1m_prefix_table(
        [_mk_crypto("in_wi", True)],
        out_wi,
        out_root=tmp_path,
        enforce_mode_a_seal=True,
        master_index={},
        perp_only_symbols=frozenset(),
        min_free_bytes=1024,
    )
    df_no = pq.read_table(out_no).to_pandas()
    df_wi = pq.read_table(out_wi).to_pandas()
    vr_no = float(
        df_no[df_no["session_date"] == epoch_day_to_iso(d_target)]["vol_ratio_causal"].iloc[0]
    )
    vr_wi = float(
        df_wi[df_wi["session_date"] == epoch_day_to_iso(d_target)]["vol_ratio_causal"].iloc[0]
    )
    assert vr_no == vr_wi
    assert np.isclose(vr_no, 0.01, rtol=0.0, atol=1e-12)


def test_pass5c_p0_3_duckdb_kulisch_multichunk_sdv_cancellation_and_tie_break(
    tmp_path: Path,
) -> None:
    """Pass 5C P0-3: Exact Kulisch 0-ULP sdv cancellation & 1-ULP tie-break across chunks."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import _rescue_single_1m_parquet_duckdb

    d_iso = "2023-06-15"
    ed = iso_to_epoch_day(d_iso)
    t_0930 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    t_1559 = int(dt.datetime.fromisoformat(f"{d_iso}T19:59:00+00:00").timestamp()) * 1_000_000_000

    # Witness 1 (Probe 4C-EXACT): sdv cancellation [+1.01e30, +101, +101, -1.01e30, -101] -> 101.0
    sdv_results = []
    for pm_tk in ("C", "B"):
        p = tmp_path / f"p5c_sdv_{pm_tk}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["A", "B", "C", "D", "E", pm_tk]),
                    "timestamp_utc": pa.array(
                        [t_0930] * 5 + [t_1559], type=pa.timestamp("ns", tz="UTC")
                    ),
                    "session_date": pa.array([d_iso] * 6),
                    "session_type": pa.array([0] * 6, type=pa.int8()),
                    "open": pa.array([100.0, 100.0, 100.0, 102.0, 102.0, 100.0]),
                    "high": pa.array([102.0, 102.0, 102.0, 102.0, 102.0, 102.0]),
                    "low": pa.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
                    "close": pa.array([101.0, 101.0, 101.0, 101.0, 101.0, 101.0]),
                    "volume": pa.array([1e28, 1.0, 1.0, 1e28, 1.0, 1.0]),
                }
            ),
            p,
            row_group_size=2,
        )
        r = _rescue_single_1m_parquet_duckdb(
            p,
            market="US",
            era_bucket="us_2000_2023",
            enforce_mode_a_seal=True,
            chunk_target_rows=2,
        )
        sdv_results.append(float(r["day_slot_tod"][(ed, 0)][3]))
    assert sdv_results[0] == sdv_results[1] == 101.0

    # Witness 2 (Probe 4b): v tie-break [1.0, 2^-92, 2^-53] -> exact 1.0 + 2^-52
    v_results = []
    for pm_tk in ("C", "B"):
        p = tmp_path / f"p5c_v_{pm_tk}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array(["A", "B", "C", pm_tk]),
                    "timestamp_utc": pa.array(
                        [t_0930, t_0930, t_0930, t_1559], type=pa.timestamp("ns", tz="UTC")
                    ),
                    "session_date": pa.array([d_iso] * 4),
                    "session_type": pa.array([0] * 4, type=pa.int8()),
                    "open": pa.array([100.0] * 4),
                    "high": pa.array([100.0] * 4),
                    "low": pa.array([100.0] * 4),
                    "close": pa.array([100.0] * 4),
                    "volume": pa.array([1.0, 2.0**-92, 2.0**-53, 1.0]),
                }
            ),
            p,
            row_group_size=2,
        )
        r = _rescue_single_1m_parquet_duckdb(
            p,
            market="US",
            era_bucket="us_2000_2023",
            enforce_mode_a_seal=True,
            chunk_target_rows=2,
        )
        v_results.append(float(r["day_slot_tod"][(ed, 0)][0]))
    assert v_results[0] == v_results[1] == math.fsum([1.0, 2.0**-92, 2.0**-53])


def test_pass5c_p1_1_archive_catalog_sha256_integrity_and_tamper_rejection(
    tmp_path: Path,
) -> None:
    """Pass 5C P1-1: _discover_prior_raw_archives enforces SHA-256, mode, seal & no-symlink."""
    root = tmp_path / "rescued"
    mode_a = root / "modeA_pre2024"
    mode_a.mkdir(parents=True)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    p23 = raw_dir / "2023.parquet"
    p24 = raw_dir / "2024.parquet"
    p23.write_bytes(b"stub23")
    p24.write_bytes(b"stub24")

    cat_p = mode_a / "archive_catalog_modeA.json"
    cat_good = {
        "mode": "modeA_pre2024",
        "archives": [
            {
                "market": "US",
                "era_bucket": "us_2000_2023",
                "data_mode": "modeA_pre2024",
                "year_hint": 2023,
                "path": str(p23),
            }
        ],
    }
    cat_p.write_text(json.dumps(cat_good), encoding="utf-8")
    good_sha = sha256_file(cat_p)
    (root / "manifest_1m_sha256.json").write_text(
        json.dumps(
            {
                "all_artifact_hashes": {
                    "modeA_pre2024/archive_catalog_modeA.json": {
                        "size_bytes": cat_p.stat().st_size,
                        "sha256": good_sha,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    feeder = V15Intraday1mPretrainFeeder(
        root, dataset_era="dataset_2000", data_mode="MODE_A_PRE2024", family_id="F1", market="US"
    )
    cands = feeder._discover_prior_raw_archives(p23)
    assert p23 in cands and p24 not in cands

    # 1. Tamper catalog to inject us_2024.parquet -> SHA-256 mismatch raises ValueError!
    cat_tampered = dict(cat_good)
    cat_tampered["archives"] = [
        *cat_good["archives"],
        {
            "market": "US",
            "era_bucket": "us_2024_plus",
            "data_mode": "modeA_pre2024",
            "year_hint": 2024,
            "path": str(p24),
        },
    ]
    cat_p.write_text(json.dumps(cat_tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        feeder._discover_prior_raw_archives(p23)

    # 2. Even WITHOUT a manifest, injecting 2024 or wrong data_mode raises SealViolationError!
    (root / "manifest_1m_sha256.json").unlink()
    with pytest.raises(SealViolationError):
        feeder._discover_prior_raw_archives(p23)

    # 3. Corrupted JSON raises ValueError/JSONDecodeError (NO bare except Exception: pass!)
    cat_p.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        feeder._discover_prior_raw_archives(p23)


def test_pass5c_p1_2_split_day_coalescing_preserves_step3b_gap_fill_stitch(
    tmp_path: Path,
) -> None:
    """Pass 5C P1-2: Split-day coalescing preserves Step 3b cross-archive gap-fill stitches."""
    cli = _load_cli_module()

    def _mk_us(name: str, tk: str, d_iso: str, o: float, h: float, lo: float, c: float) -> Path:
        t0 = int(dt.datetime.fromisoformat(f"{d_iso}T14:30:00+00:00").timestamp()) * 1_000_000_000
        p = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "ticker": pa.array([tk]),
                    "timestamp_utc": pa.array([t0], type=pa.timestamp("ns", tz="UTC")),
                    "session_date": pa.array([d_iso]),
                    "session_type": pa.array([0], type=pa.int8()),
                    "open": pa.array([o]),
                    "high": pa.array([h]),
                    "low": pa.array([lo]),
                    "close": pa.array([c]),
                    "volume": pa.array([1000.0]),
                }
            ),
            p,
        )
        return p

    p22 = _mk_us("2022", "AAPL", "2022-12-30", 100.0, 101.0, 99.0, 100.0)
    p23a = _mk_us("2023_a", "AAPL", "2023-01-03", 110.0, 110.0, 100.0, 105.0)
    p23b = _mk_us("2023_b", "MSFT", "2023-01-03", 200.0, 201.0, 199.0, 200.0)
    r22 = rescue_single_1m_parquet_file(
        p22, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    r23a = rescue_single_1m_parquet_file(
        p23a, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    r23b = rescue_single_1m_parquet_file(
        p23b, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine="duckdb"
    )
    carry_snap: dict[str, dict[str, tuple[int, float, int]]] = {}
    stitched = cli._apply_cross_archive_gap_fill_stitching(
        [r22, r23a, r23b], market="US", carry_close_before_out=carry_snap
    )
    assert stitched == 1
    assert str(p23a) in carry_snap and "AAPL" in carry_snap[str(p23a)]

    # Re-rescue split files WITH carry_snap (exact production split-day coalescing path!)
    ed_23 = iso_to_epoch_day("2023-01-03")
    pooled: dict[tuple[str, int], dict[str, Any]] = {}
    for p_s in (p23a, p23b):
        fr = rescue_single_1m_parquet_file(
            p_s,
            market="US",
            era_bucket="us_2000_2023",
            enforce_mode_a_seal=True,
            keep_tickers=None,
            prior_close_by_ticker=carry_snap.get(str(p_s)),
            engine="duckdb",
            duckdb_threads=1,
        )
        ks = fr["kept_asset_sessions"]
        slot = pooled.setdefault(("US", ed_23), {})
        for k_col in ("ticker", "tot_volume", "tot_dollar_vol", *PER_ASSET_SESSION_FEATURE_COLS):
            slot[k_col] = (
                ks[k_col] if k_col not in slot else np.concatenate([slot[k_col], ks[k_col]])
            )
    merged = cli._coalesce_duplicate_market_day_rows(
        [*r23a["market_day_rows"], *r23b["market_day_rows"]],
        enforce_mode_a_seal=True,
        pooled_asset_sessions_by_day=pooled,
    )
    assert len(merged) == 1
    assert np.isclose(float(merged[0]["mean_gap_fill_ratio"]), 0.50, rtol=0.0, atol=1e-12)


def test_pass5c_p1_3_prelisting_multi_epoch_falls_back_to_earliest_epoch() -> None:
    """Pass 5C P1-3: Pre-listing session_date < descs[0] selects Epoch 1, NEVER future Epoch 2."""
    from mars_titan.v15.contracts.asset_uid import build_canonical_asset_descriptor
    from mars_titan.v15.contracts.types import InstrumentType
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import market_to_id

    cli = _load_cli_module()
    ep1 = build_canonical_asset_descriptor(
        market_id=int(market_to_id("US")),
        instrument_type=int(InstrumentType.SINGLE_STOCK_US),
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2010-01-04",
        listing_epoch_id=1,
    )
    ep2 = build_canonical_asset_descriptor(
        market_id=int(market_to_id("US")),
        instrument_type=int(InstrumentType.SINGLE_STOCK_US),
        canonical_symbol="ACME",
        exchange_code="XNYS",
        listing_date_iso="2020-01-02",
        listing_epoch_id=2,
    )
    master_ep = {(int(market_to_id("US")), "ACME"): [ep1, ep2]}
    d_pre, in_m = resolve_canonical_asset_descriptor(
        "US", "ACME", master_index=master_ep, session_date_iso="2008-06-15"
    )
    assert in_m is True
    assert d_pre.listing_epoch_id == 1 and d_pre.asset_uid == ep1.asset_uid

    reg_df, _, _ = cli._build_asset_registry_df(
        {
            ("US", "ACME"): [
                iso_to_epoch_day("2008-06-15"),
                iso_to_epoch_day("2008-12-31"),
                100,
                10,
                1e6,
            ]
        },
        master_index=master_ep,
        perp_only_symbols=frozenset(),
    )
    assert list(reg_df["listing_epoch_id"]) == [1]
    assert list(reg_df["asset_uid"]) == [ep1.asset_uid]


def test_pass5c_p1_4_calendar_mode_tod_respects_capture_watermark() -> None:
    """Pass 5C P1-4: Calendar-mode tod_df enforces capture_watermark_ts_ns / tape_end_ts_ns."""
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import session_close_ts_ns

    cal = [
        iso_to_epoch_day(d)
        for d in (
            "2023-06-01",
            "2023-06-02",
            "2023-06-05",
            "2023-06-06",
            "2023-06-07",
            "2023-06-08",
        )
    ]
    slot_m = {(d, 0): [100.0, 10000.0, 1e-4, 0.0, 1.0] for d in cal}
    wm = session_close_ts_ns("US", iso_to_epoch_day("2023-06-06"))
    cp_df, tod_df = build_causal_checkpoints_and_tod_tables(
        "US",
        slot_m,
        tod_window_sessions=20,
        min_obs=3,
        enforce_mode_a_seal=True,
        session_calendar_days=cal,
        capture_watermark_ts_ns=wm,
    )
    assert not cp_df.empty and int(cp_df["checkpoint_avail_ts_ns"].max()) <= wm
    assert not tod_df.empty and int(tod_df["profile_avail_ts_ns"].max()) <= wm


def test_pass5c_p2_2_extreme_volume_market_day_totals_stay_finite(tmp_path: Path) -> None:
    """Pass 5C P2-2: 5 x 1e308 bars keep market_day_rows total_volume & total_dollar_vol finite."""
    d_iso = "2023-06-15"
    t0 = int(dt.datetime.fromisoformat(f"{d_iso}T13:30:00+00:00").timestamp()) * 1_000_000_000
    p = tmp_path / "p5c_huge_mkt.parquet"
    pq.write_table(
        pa.table(
            {
                "ticker": pa.array(["HUGE"] * 5),
                "timestamp_utc": pa.array(
                    [t0 + i * 60_000_000_000 for i in range(5)], type=pa.timestamp("ns", tz="UTC")
                ),
                "session_date": pa.array([d_iso] * 5),
                "session_type": pa.array([0] * 5, type=pa.int8()),
                "open": pa.array([100.0, 101.0, 102.0, 103.0, 104.0]),
                "high": pa.array([101.0, 102.0, 103.0, 104.0, 105.0]),
                "low": pa.array([99.5, 100.5, 101.5, 102.5, 103.5]),
                "close": pa.array([100.5, 101.5, 102.5, 103.5, 104.5]),
                "volume": pa.array([1e308] * 5),
            }
        ),
        p,
    )
    for eng in ("duckdb", "numpy"):
        r = rescue_single_1m_parquet_file(
            p, market="US", era_bucket="us_2000_2023", enforce_mode_a_seal=True, engine=eng
        )
        mr = r["market_day_rows"][0]
        assert math.isfinite(float(mr["total_volume"]))
        assert math.isfinite(float(mr["total_dollar_vol"]))
        assert float(mr["total_volume"]) <= float(np.finfo(np.float64).max)
        assert float(mr["total_dollar_vol"]) <= float(np.finfo(np.float64).max)


def test_v15_5_slice2_feeder_discovery_seal_and_portable_workspace_root(tmp_path: Path) -> None:
    """V15.5 Slice-2: Default Mode-A feeder blocks Reserve (13149..14609) & EVAL (>18627)."""
    import os

    from mars_titan.v15.contracts.asset_uid import build_canonical_asset_descriptor
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        DEFAULT_WORKSPACE_ROOT,
        DEV_END_EPOCH_DAY,
        RESERVE_END_EPOCH_DAY,
        RESERVE_START_EPOCH_DAY,
    )

    # 1. Portable DEFAULT_WORKSPACE_ROOT fallback (no stale ~/TITANS-IA when env unset)
    if "MARS_TITAN_WORKSPACE_ROOT" not in os.environ:
        assert "TITANS-IA" not in str(DEFAULT_WORKSPACE_ROOT)
        assert (DEFAULT_WORKSPACE_ROOT / "pyproject.toml").is_file()

    # 2. Constructor enforces max_allowed_day <= 18627 when allow_eval_2021_2023=False
    with pytest.raises(SealViolationError, match="EVAL_2021_2023_FORBIDDEN"):
        V15Intraday1mPretrainFeeder(
            tmp_path, data_mode=DataMode.MODE_A_PRE2024, market="US", max_allowed_day=18628
        )
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024"):
        V15Intraday1mPretrainFeeder(
            tmp_path,
            data_mode=DataMode.MODE_A_PRE2024,
            market="US",
            allow_eval_2021_2023=True,
            max_allowed_day=19723,
        )

    # 3. Synthetic tables spanning pre-reserve, Reserve (2006-2009), DEV (<=2020), EVAL (2021-2023)
    root = tmp_path / "disc_seal"
    ma_dir = root / "modeA_pre2024"
    sh_dir = ma_dir / "per_asset_session_rescued"
    sh_dir.mkdir(parents=True)

    test_dates = [
        "2005-12-30",  # legal pre-reserve
        "2006-01-03",  # Reserve start
        "2008-09-15",  # Reserve GFC
        "2009-12-31",  # Reserve end
        "2010-01-04",  # legal post-reserve
        "2020-12-31",  # legal DEV end (18627)
        "2021-01-04",  # EVAL start (18631)
        "2023-06-15",  # EVAL
    ]
    test_days = [iso_to_epoch_day(d) for d in test_dates]
    test_avails = [
        int(dt.datetime.fromisoformat(f"{d}T21:00:00+00:00").timestamp()) * 1_000_000_000
        for d in test_dates
    ]

    mkt_cols: dict[str, Any] = {
        "market": pa.array(["US"] * len(test_dates)),
        "session_date": pa.array(test_dates),
        "session_epoch_day": pa.array(test_days, type=pa.int32()),
        "avail_ts_ns": pa.array(test_avails, type=pa.int64()),
        "era_tag": pa.array([int(EraTag.FRESH)] * len(test_dates), type=pa.int8()),
        "intraday_1m_avail": pa.array([1] * len(test_dates), type=pa.int8()),
        "absent_reason": pa.array([int(LabelAbsentReason.OK)] * len(test_dates), type=pa.int16()),
    }
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        mkt_cols[f"mean_{col}"] = pa.array([0.01] * len(test_dates), type=pa.float64())
    pq.write_table(pa.table(mkt_cols), ma_dir / "market_session_1m_rescued_fp64.parquet")

    desc = build_canonical_asset_descriptor(
        market_id=1,
        instrument_type=1,
        canonical_symbol="AAPL",
        exchange_code="XNAS",
        listing_date_iso="1980-12-12",
        listing_epoch_id=1,
    )
    sh_cols: dict[str, Any] = {
        "asset_uid": pa.array([desc.asset_uid] * len(test_dates), type=pa.int64()),
        "instrument_type": pa.array([1] * len(test_dates), type=pa.int16()),
        "listing_epoch_id": pa.array([1] * len(test_dates), type=pa.int32()),
        "ticker": pa.array(["AAPL"] * len(test_dates)),
        "session_epoch_day": pa.array(test_days, type=pa.int32()),
        "avail_ts_ns": pa.array(test_avails, type=pa.int64()),
        "close_window_avail_ts_ns": pa.array(test_avails, type=pa.int64()),
        "is_partial_session": pa.array([False] * len(test_dates)),
    }
    for col in PER_ASSET_SESSION_FEATURE_COLS:
        sh_cols[col] = pa.array([0.02] * len(test_dates), type=pa.float64())
    pq.write_table(pa.table(sh_cols), sh_dir / "us_2000_2023_rescued_fp32.parquet")

    # TOD table with a Reserve-origin profile (2009-12-31 avail) effective on 2010-01-04
    t_res_avail = (
        int(dt.datetime.fromisoformat("2009-12-31T21:00:00+00:00").timestamp()) * 1_000_000_000
    )
    pq.write_table(
        pa.table(
            {
                "market": pa.array(["US", "US"]),
                "effective_from_date": pa.array(["2009-12-31", "2010-01-04"]),
                "profile_avail_ts_ns": pa.array([t_res_avail, t_res_avail], type=pa.int64()),
                "rth_slot": pa.array([0, 0], type=pa.int16()),
                "lagged_20d_mean_vol": pa.array([777.0, 888.0], type=pa.float32()),
                "lagged_20d_per_asset_vol": pa.array([77.0, 88.0], type=pa.float32()),
            }
        ),
        ma_dir / "causal_tod_20d_profiles_fp32.parquet",
    )

    f_disc = V15Intraday1mPretrainFeeder(
        root, dataset_era="dataset_2000", data_mode=DataMode.MODE_A_PRE2024, market="US"
    )
    assert f_disc.allow_eval_2021_2023 is False
    assert f_disc.forbid_reserve is True
    assert f_disc.max_allowed_day == DEV_END_EPOCH_DAY == 18_627

    expected_legal = ("2005-12-30", "2010-01-04", "2020-12-31")
    mkt_batches = list(f_disc.iter_market_session_batches(batch_sessions=64))
    assert len(mkt_batches) == 1
    assert mkt_batches[0].session_dates == expected_legal

    sh_batches = list(f_disc.iter_per_asset_session_batches(batch_sessions=64))
    assert len(sh_batches) == 1
    assert sh_batches[0].session_dates == expected_legal

    # load_lagged_tod_profile blocks Reserve & EVAL and never leaks 2009-12-31 Reserve TOD!
    with pytest.raises(SealViolationError, match="RESERVE_2006_2009_SEAL_VIOLATION"):
        f_disc.load_lagged_tod_profile("2008-09-15")
    with pytest.raises(SealViolationError, match="DISCOVERY_EVAL_SEAL_VIOLATION"):
        f_disc.load_lagged_tod_profile("2021-01-04")
    with pytest.raises(SealViolationError, match="DISCOVERY_EVAL_SEAL_VIOLATION"):
        f_disc.load_lagged_tod_profile("2023-06-15")
    assert f_disc.load_lagged_tod_profile("2010-01-04") is None

    # stream_raw_1m_session_causal blocks Reserve & EVAL fail-closed before reading file
    with pytest.raises(SealViolationError, match="RESERVE_2006_2009_SEAL_VIOLATION"):
        f_disc.stream_raw_1m_session_causal(
            Path("/nonexistent.parquet"), ticker="AAPL", session_date="2008-09-15"
        )
    with pytest.raises(SealViolationError, match="DISCOVERY_EVAL_SEAL_VIOLATION"):
        f_disc.stream_raw_1m_session_causal(
            Path("/nonexistent.parquet"), ticker="AAPL", session_date="2021-01-04"
        )

    # 4. Real on-disk Mode-A rescued table: default feeder yields 0 Reserve & 0 EVAL sessions!
    real_mkt_pq = (
        DEFAULT_RESCUE_OUT_ROOT / "modeA_pre2024" / "market_session_1m_rescued_fp64.parquet"
    )
    if real_mkt_pq.is_file():
        for mkt_name in ("US", "CN"):
            real_f = V15Intraday1mPretrainFeeder(
                DEFAULT_RESCUE_OUT_ROOT,
                dataset_era="dataset_2000",
                data_mode=DataMode.MODE_A_PRE2024,
                market=mkt_name,
            )
            all_days: list[int] = []
            for b in real_f.iter_market_session_batches(batch_sessions=4096):
                all_days.extend(iso_to_epoch_day(d) for d in b.session_dates)
            assert len(all_days) > 0
            assert max(all_days) <= DEV_END_EPOCH_DAY
            assert not any(RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY for d in all_days)

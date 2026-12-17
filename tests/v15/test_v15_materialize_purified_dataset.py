"""Comprehensive tests for the V15 non-destructive causal dataset purifier & sealer.

Covers:
  - Literal ``0.000e+00`` strict causality (unit + Hypothesis ``@given``)
  - Exact OHLC invariants ``0 < L' <= min(O', C') <= max(O', C') <= H'`` (or all-``NaN``)
  - Anti-fabrication open/close clamp (``VIX 2004-11-08``, ``VIX 2006-02-08``, ``EMX``, ``PETQ``,
    ``EPR-C`` decimal shift vs ``AMCA`` H/L swap, ``WMLP`` zero low, partial-NaN bars)
  - Genuine bankruptcy (``p_ruin``) and high-volume earnings shock (``TPST``, ``AAPL``) preservation
  - Multiplicative scale invariance of single-bar repair (Hypothesis ``@given``)
  - Bit-exact idempotency (unit + Hypothesis ``@given``)
  - Bit-exact IEEE-754 reversibility incl. custom quiet-NaN payloads & ``-0.0`` (Hypothesis)
  - FINRA legacy sample ``"NA"`` recovery, T+1 XNYS clock shift, Mode A/B split, & interleaved
    row-order inverse replay (unit + Hypothesis ``@given``)
  - ``CARBON-XSEAM-P1-4`` Moody's ``DBAA - DAAA`` exact FP64 credit spread overlay & firewall
  - Fail-closed read-only source root guards, path-traversal defense, config & ``#1934`` FP32 guards
  - Multi-chunk streaming panel round-trip + live sealed dataset & witness verification
"""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import sys
from collections import UserList
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v15_materialize_purified_dataset as mat  # noqa: E402

from mars_titan.v15.contracts.types import SEAL_CUTOFF_TS_NS, DataMode  # noqa: E402

F = mat.OHLCVRepairFlag
SEALED_ROOT = mat.DEFAULT_OUTPUT_DIR


# ---------------------------------------------------------------------------
# Helpers & deterministic Hypothesis strategies
# ---------------------------------------------------------------------------


def _epoch_day(y: int, m: int, d: int) -> int:
    return (date(y, m, d) - date(1970, 1, 1)).days


def _f32_special_strategy() -> st.SearchStrategy[np.float32]:
    return st.one_of(
        st.floats(
            min_value=float(np.float32(1e-4)),
            max_value=float(np.float32(5e4)),
            allow_nan=False,
            allow_infinity=False,
            width=32,
        ).map(np.float32),
        st.sampled_from(
            [
                np.float32(0.0),
                np.float32(-0.0),
                np.float32(-1.5),
                np.float32(0.0001),
                np.float32(200_000.0),
                np.float32(np.nan),
                np.float32(np.inf),
                np.float32(-np.inf),
                np.asarray(np.uint32(0x7FC01234), dtype=np.uint32).view(np.float32).item(),
                np.asarray(np.uint32(0xFFC0DEAD), dtype=np.uint32).view(np.float32).item(),
            ]
        ),
    )


def _assert_ohlc_bar_invariant(o: float, h: float, lo: float, c: float) -> None:
    finites = [math.isfinite(x) for x in (o, h, lo, c)]
    if not any(finites):
        assert all(math.isnan(x) for x in (o, h, lo, c))
        return
    assert all(finites), f"Partial non-finite bar returned: {(o, h, lo, c)}"
    assert o > 0.0 and h > 0.0 and lo > 0.0 and c > 0.0, f"Non-positive bar: {(o, h, lo, c)}"
    assert lo <= min(o, c) <= max(o, c) <= h, f"Inverted OHLC bar: {(o, h, lo, c)}"


def _assert_panel_invariants(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> None:
    assert o.dtype == h.dtype == lo.dtype == c.dtype == np.float32
    assert not bool(np.any(np.isinf(o) | np.isinf(h) | np.isinf(lo) | np.isinf(c)))
    fo, fh, fl, fc = np.isfinite(o), np.isfinite(h), np.isfinite(lo), np.isfinite(c)
    fin_all = fo & fh & fl & fc
    fin_any = fo | fh | fl | fc
    assert int(np.sum(fin_any & (~fin_all))) == 0, "Partial NaN bar remained"
    if np.any(fin_all):
        assert int(np.sum(fin_all & ((o <= 0) | (h <= 0) | (lo <= 0) | (c <= 0)))) == 0
        assert int(np.sum(fin_all & (h < lo))) == 0
        assert int(np.sum(fin_all & (lo > np.minimum(o, c)))) == 0
        assert int(np.sum(fin_all & (h < np.maximum(o, c)))) == 0


def _make_vix_table(rows: list[tuple[str, float, float, float, float]]) -> pa.Table:
    obs_dates = [r[0] for r in rows]
    obs_ts = [(date.fromisoformat(d) - date(1970, 1, 1)).days * mat.NS_PER_DAY for d in obs_dates]
    return pa.table(
        {
            "obs_date": pa.array(obs_dates, type=pa.large_string()),
            "obs_ts_ns": pa.array(obs_ts, type=pa.int64()),
            "open": pa.array([r[1] for r in rows], type=pa.float64()),
            "high": pa.array([r[2] for r in rows], type=pa.float64()),
            "low": pa.array([r[3] for r in rows], type=pa.float64()),
            "close": pa.array([r[4] for r in rows], type=pa.float64()),
        }
    )


def _make_finra_table(rows: list[tuple[str, str | None, int, int]]) -> pa.Table:
    obs_dates = [r[0] for r in rows]
    obs_ts = [(date.fromisoformat(d) - date(1970, 1, 1)).days * mat.NS_PER_DAY for d in obs_dates]
    return pa.table(
        {
            "obs_date": pa.array(obs_dates, type=pa.large_string()),
            "avail_date": pa.array(obs_dates, type=pa.large_string()),
            "obs_ts_ns": pa.array(obs_ts, type=pa.int64()),
            "avail_ts_ns": pa.array(obs_ts, type=pa.int64()),
            "symbol": pa.array([r[1] for r in rows], type=pa.large_string()),
            "short_volume": pa.array([r[2] for r in rows], type=pa.int64()),
            "total_volume": pa.array([r[3] for r in rows], type=pa.int64()),
        }
    )


def _make_fred_leg(rows: list[tuple[str, str, float | None]]) -> pa.Table:
    obs_d = [r[0] for r in rows]
    avail_d = [r[1] for r in rows]
    obs_ns = [(date.fromisoformat(d) - date(1970, 1, 1)).days * mat.NS_PER_DAY for d in obs_d]
    avail_ns = [(date.fromisoformat(d) - date(1970, 1, 1)).days * mat.NS_PER_DAY for d in avail_d]
    return pa.table(
        {
            "obs_date": pa.array(obs_d, type=pa.large_string()),
            "avail_date": pa.array(avail_d, type=pa.large_string()),
            "obs_ts_ns": pa.array(obs_ns, type=pa.int64()),
            "avail_ts_ns": pa.array(avail_ns, type=pa.int64()),
            "value": pa.array([r[2] for r in rows], type=pa.float64()),
        }
    )


# ---------------------------------------------------------------------------
# 1. Exact 0.000e+00 strict causality proofs
# ---------------------------------------------------------------------------


def test_strict_causality_panel_future_poisoning_zero_diff() -> None:
    rng = np.random.default_rng(20261206)
    n_t, n_a = 40, 6
    base = np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_t, n_a)), axis=0)) * 25.0
    o = (base * rng.uniform(0.98, 1.02, size=(n_t, n_a))).astype(np.float32)
    c = (base * rng.uniform(0.98, 1.02, size=(n_t, n_a))).astype(np.float32)
    h = np.maximum(o, c) * np.float32(1.01)
    lo = np.minimum(o, c) * np.float32(0.99)
    vol = rng.uniform(1e3, 1e6, size=(n_t, n_a)).astype(np.float32)
    # Inject real dirt inside the prefix too
    o[5, 0] = np.float32(199_999.98)
    lo[8, 1] = np.float32(0.0)
    h[12, 2], lo[12, 2] = np.float32(1.9081), np.float32(18.905)
    c[12, 2] = np.float32(1.9081)
    o[15, 3] = np.float32(np.nan)
    c[18, 4] = c[17, 4] * np.float32(2.5)
    vol[18, 4] = np.float32(1e7)

    ro1, rh1, rl1, rc1, flg1, _, _ = mat.repair_ohlc_panel_causal(o, h, lo, c, vol_f32=vol)

    t0 = 19
    po, ph, pl, pc, pv = o.copy(), h.copy(), lo.copy(), c.copy(), vol.copy()
    po[t0 + 1 :, 0] = np.float32(1e6)
    ph[t0 + 1 :, 1] = np.float32(np.nan)
    pl[t0 + 1 :, 2] = np.float32(-999.0)
    pc[t0 + 1 :, 3] = np.float32(0.0)
    po[t0 + 1 :, 4] = np.float32(np.inf)
    pc[t0 + 1 :, 5] = np.float32(-np.inf)
    pv[t0 + 1 :, :] = np.float32(1e12)

    ro2, rh2, rl2, rc2, flg2, _, _ = mat.repair_ohlc_panel_causal(po, ph, pl, pc, vol_f32=pv)

    for a1, a2 in ((ro1, ro2), (rh1, rh2), (rl1, rl2), (rc1, rc2)):
        assert np.array_equal(a1[: t0 + 1].view(np.uint32), a2[: t0 + 1].view(np.uint32))
    assert np.array_equal(flg1[: t0 + 1], flg2[: t0 + 1])


@settings(max_examples=40, derandomize=True, database=None)
@given(
    n_t=st.integers(min_value=4, max_value=14),
    n_a=st.integers(min_value=1, max_value=4),
    cut_frac=st.floats(min_value=0.0, max_value=0.85, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=100_000),
    poison_val=st.sampled_from([1e6, -1e6, 0.0, float("nan"), float("inf"), float("-inf"), 1e-4]),
)
def test_prop_strict_causality_hypothesis(
    n_t: int, n_a: int, cut_frac: float, seed: int, poison_val: float
) -> None:
    rng = np.random.default_rng(seed)
    t0 = min(n_t - 2, max(0, int(cut_frac * (n_t - 1))))
    o = rng.uniform(-2.0, 200.0, size=(n_t, n_a)).astype(np.float32)
    h = rng.uniform(-2.0, 200.0, size=(n_t, n_a)).astype(np.float32)
    lo = rng.uniform(-2.0, 200.0, size=(n_t, n_a)).astype(np.float32)
    c = rng.uniform(-2.0, 200.0, size=(n_t, n_a)).astype(np.float32)
    nan_mask = rng.random((n_t, n_a)) < 0.12
    o[nan_mask] = np.float32(np.nan)
    vol = rng.uniform(0.0, 1e6, size=(n_t, n_a)).astype(np.float32)
    tm = rng.random((n_t, n_a)) > 0.15

    r1 = mat.repair_ohlc_panel_causal(o, h, lo, c, vol_f32=vol, traded_mask=tm)
    po, ph, pl, pc, pv = o.copy(), h.copy(), lo.copy(), c.copy(), vol.copy()
    ptm = tm.copy()
    p32 = np.float32(poison_val)
    po[t0 + 1 :] = p32
    ph[t0 + 1 :] = p32
    pl[t0 + 1 :] = p32
    pc[t0 + 1 :] = p32
    pv[t0 + 1 :] = np.float32(9.9e9)
    ptm[t0 + 1 :] = ~ptm[t0 + 1 :]

    r2 = mat.repair_ohlc_panel_causal(po, ph, pl, pc, vol_f32=pv, traded_mask=ptm)
    for k in range(4):
        assert np.array_equal(r1[k][: t0 + 1].view(np.uint32), r2[k][: t0 + 1].view(np.uint32))
    assert np.array_equal(r1[4][: t0 + 1], r2[4][: t0 + 1])


# ---------------------------------------------------------------------------
# 2. Single-bar & panel OHLC invariants, idempotency, scale invariance
# ---------------------------------------------------------------------------


@settings(max_examples=120, derandomize=True, database=None)
@given(
    o=st.floats(allow_nan=True, allow_infinity=True),
    h=st.floats(allow_nan=True, allow_infinity=True),
    lo=st.floats(allow_nan=True, allow_infinity=True),
    c=st.floats(allow_nan=True, allow_infinity=True),
    c_prev=st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True)),
    is_traded=st.booleans(),
)
def test_prop_single_bar_ohlc_invariants_and_idempotency(
    o: float, h: float, lo: float, c: float, c_prev: float | None, is_traded: bool
) -> None:
    o1, h1, l1, c1, _f1 = mat.repair_ohlc_bar_causal(o, h, lo, c, c_prev, is_traded=is_traded)
    _assert_ohlc_bar_invariant(o1, h1, l1, c1)

    o2, h2, l2, c2, f2 = mat.repair_ohlc_bar_causal(o1, h1, l1, c1, c_prev, is_traded=is_traded)
    assert f2 == int(F.FLAG_NONE)
    for v1, v2 in ((o1, o2), (h1, h2), (l1, l2), (c1, c2)):
        assert mat._f64_bits(v1) == mat._f64_bits(v2)


@settings(max_examples=80, derandomize=True, database=None)
@given(
    o=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    lo=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    c=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    cp=st.floats(min_value=1e-4, max_value=1e5, allow_nan=False, allow_infinity=False),
    scale=st.sampled_from([1e-6, 1e-3, 0.25, 16.0, 1e3, 1e6]),
)
def test_prop_scale_invariance_repair_ohlc_bar(
    o: float, h: float, lo: float, c: float, cp: float, scale: float
) -> None:
    # Avoid razor-edge float rounding ties right on threshold boundaries
    o1, h1, l1, c1, f1 = mat.repair_ohlc_bar_causal(o, h, lo, c, cp)
    o2, h2, l2, c2, f2 = mat.repair_ohlc_bar_causal(
        o * scale, h * scale, lo * scale, c * scale, cp * scale
    )
    if f1 == f2:
        for v1, v2 in ((o1, o2), (h1, h2), (l1, l2), (c1, c2)):
            assert math.isclose(v2, v1 * scale, rel_tol=1e-12, abs_tol=0.0)
    else:
        # Exact power-of-two scaling (0.25, 16.0) changes only IEEE exponent -> zero boundary drift!
        if scale in (0.25, 16.0):
            raise AssertionError(f"Power-of-two scale {scale} changed flags: {f1} != {f2}")


@settings(max_examples=40, derandomize=True, database=None)
@given(
    rows=st.lists(
        st.tuples(
            _f32_special_strategy(),
            _f32_special_strategy(),
            _f32_special_strategy(),
            _f32_special_strategy(),
            st.booleans(),
        ),
        min_size=1,
        max_size=16,
    ),
)
def test_prop_panel_ohlc_invariants_idempotency_and_reversibility(
    rows: list[tuple[np.float32, np.float32, np.float32, np.float32, bool]],
) -> None:
    o = np.array([[r[0]] for r in rows], dtype=np.float32)
    h = np.array([[r[1]] for r in rows], dtype=np.float32)
    lo = np.array([[r[2]] for r in rows], dtype=np.float32)
    c = np.array([[r[3]] for r in rows], dtype=np.float32)
    tm = np.array([[r[4]] for r in rows], dtype=np.bool_)

    ro, rh, rl, rc, _flg, ledger, _stats = mat.repair_ohlc_panel_causal(
        o, h, lo, c, traded_mask=tm, source_file="synth/US"
    )
    _assert_panel_invariants(ro, rh, rl, rc)

    # Exact idempotency on second pass (zero further cell edits!)
    ro2, rh2, rl2, rc2, _flg2, ledger2, stats2 = mat.repair_ohlc_panel_causal(
        ro, rh, rl, rc, traded_mask=tm, source_file="synth/US"
    )
    assert ledger2.num_rows == 0
    assert stats2["bars_repaired"] == 0 and stats2["cells_modified"] == 0
    for a1, a2 in ((ro, ro2), (rh, rh2), (rl, rl2), (rc, rc2)):
        assert np.array_equal(a1.view(np.uint32), a2.view(np.uint32))

    # Bit-exact reversibility including custom NaN payloads & -0.0
    rest = mat.apply_inverse_ledger_fp32(
        {"open_adj": ro, "high_adj": rh, "low_adj": rl, "close_adj": rc},
        ledger,
        source_file="synth/US",
    )
    for fn, orig in (("open_adj", o), ("high_adj", h), ("low_adj", lo), ("close_adj", c)):
        assert np.array_equal(rest[fn].view(np.uint32), orig.view(np.uint32))


@settings(max_examples=30, derandomize=True, database=None)
@given(
    payload=st.integers(min_value=1, max_value=0x003FFFFF),
    sign=st.sampled_from([0, 0x80000000]),
)
def test_prop_non_canonical_nan_and_neg_zero_bit_exact_reversibility(
    payload: int, sign: int
) -> None:
    custom_nan_bits = np.uint32(sign | 0x7FC00000 | payload)
    custom_nan = np.asarray(custom_nan_bits, dtype=np.uint32).view(np.float32).item()
    neg_zero = np.asarray(np.uint32(0x80000000), dtype=np.uint32).view(np.float32).item()

    o = np.array([[custom_nan], [neg_zero]], dtype=np.float32)
    h = np.array([[np.float32(20.0)], [np.float32(20.0)]], dtype=np.float32)
    lo = np.array([[np.float32(18.0)], [neg_zero]], dtype=np.float32)
    c = np.array([[np.float32(19.0)], [np.float32(19.5)]], dtype=np.float32)

    ro, rh, rl, rc, _, ledger, _ = mat.repair_ohlc_panel_causal(o, h, lo, c, source_file="nan_test")
    assert ledger.num_rows >= 3
    rest = mat.apply_inverse_ledger_fp32(
        {"open_adj": ro, "high_adj": rh, "low_adj": rl, "close_adj": rc},
        ledger,
        source_file="nan_test",
    )
    assert int(rest["open_adj"][0, 0].view(np.uint32)) == int(custom_nan_bits)
    assert int(rest["open_adj"][1, 0].view(np.uint32)) == 0x80000000
    assert int(rest["low_adj"][1, 0].view(np.uint32)) == 0x80000000


# ---------------------------------------------------------------------------
# 3. Anti-fabrication witnesses & full branch coverage of single-bar repair
# ---------------------------------------------------------------------------


def test_vix_corrupt_open_anti_fabrication_and_real_witnesses() -> None:
    # VIX 2004-11-08: O=2.58 corrupt open -> MUST NOT stretch L from 13.68 down to 2.58!
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(2.58, 14.48, 13.68, 13.80, 13.84)
    assert (o, h, lo, c) == (13.68, 14.48, 13.68, 13.80)
    assert flg & int(F.FLAG_CORRUPT_OPEN_CLAMP)
    assert not (flg & int(F.FLAG_ENVELOPE_LOW_EXTEND))

    # VIX 2006-02-08: O=41.60 corrupt open -> MUST NOT stretch H from 13.61 up to 41.60!
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(41.60, 13.61, 12.76, 12.83, 13.59)
    assert (o, h, lo, c) == (13.61, 13.61, 12.76, 12.83)
    assert flg & int(F.FLAG_CORRUPT_OPEN_CLAMP)
    assert not (flg & int(F.FLAG_ENVELOPE_HIGH_EXTEND))

    # Genuine gap-open closer to c_prev (rel=10% <= 25%) -> extend envelope instead of clamping
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(22.0, 20.0, 18.0, 19.0, 22.5)
    assert (o, h, lo, c) == (22.0, 22.0, 18.0, 19.0)
    assert flg == int(F.FLAG_ENVELOPE_HIGH_EXTEND)

    # Minor <=5% auction rounding breach -> minimal envelope extend
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(9.80, 10.50, 10.00, 10.20, 10.10)
    assert (o, h, lo, c) == (9.80, 10.50, 9.80, 10.20)
    assert flg == int(F.FLAG_ENVELOPE_LOW_EXTEND)

    # EMX 2012-02-24: NASDAQ $100,001 stub quote -> clamped to H=2.66 + quarantined
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(100_001.05, 2.66, 2.55, 2.60, 2.62)
    assert (o, h, lo, c) == (2.66, 2.66, 2.55, 2.60)
    assert flg & int(F.FLAG_CORRUPT_OPEN_CLAMP)
    assert flg & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # PETQ 2020-03-16: $0.0001 stub quote -> clamped to L=16.64 + quarantined
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(0.0001, 18.00, 16.64, 17.10, 17.50)
    assert (o, h, lo, c) == (16.64, 18.00, 16.64, 17.10)
    assert flg & int(F.FLAG_CORRUPT_OPEN_CLAMP)
    assert flg & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # EPR-C 2012-12-28: 0.1x decimal shift (L/H = 9.91 >= 5.0) -> NOT swapped into -90% wick!
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(19.029, 1.9081, 18.905, 1.9081, 18.983)
    assert math.isclose(o, 19.029)
    assert math.isclose(h, 19.029)
    assert math.isclose(lo, 18.905)
    assert math.isclose(c, 18.983)
    assert flg & int(F.FLAG_DECIMAL_SHIFT_QUARANTINED)
    assert not (flg & int(F.FLAG_HL_SWAPPED))

    # AMCA 2020-09-25: genuine H/L swap (ratio 1.025 < 5.0)
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(29.218, 28.492, 29.218, 29.218, 28.449)
    assert (o, h, lo, c) == (29.218, 29.218, 28.492, 29.218)
    assert flg == int(F.FLAG_HL_SWAPPED)

    # WMLP 2010-08-05: traded zero-low glitch
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(97.017, 97.017, 0.0, 95.960, 96.500)
    assert (o, h, lo, c) == (97.017, 97.017, 95.960, 95.960)
    assert flg == int(F.FLAG_ZERO_LOW_REPAIRED)

    # GBB 2007-05-08: untraded O=L=0 glitch
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(0.0, 50.0, 0.0, 50.0, 50.0, is_traded=False)
    assert (o, h, lo, c) == (50.0, 50.0, 50.0, 50.0)
    assert flg & int(F.FLAG_ZERO_LOW_REPAIRED | F.FLAG_ZERO_OPEN_REPAIRED)

    # Untraded orphan H-only bar -> masked to all-NaN
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(
        math.nan, 12.0, math.nan, math.nan, 11.5, is_traded=False
    )
    assert all(math.isnan(x) for x in (o, h, lo, c))
    assert flg == int(F.FLAG_PARTIAL_NAN_REPAIRED)

    # Active bar missing O (LLEN-like) -> anchored causally to c_prev clamped in [L, H]
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(math.nan, 10.5, 9.5, 10.2, 9.8, is_traded=True)
    assert (o, h, lo, c) == (9.8, 10.5, 9.5, 10.2)
    assert flg == int(F.FLAG_PARTIAL_NAN_REPAIRED)


def test_upward_decimal_shift_corrupt_close_both_outside_and_extreme_floats() -> None:
    # Upward decimal shift where H=10 is sane and L=100 suffered 10x shift
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(100.0, 10.0, 100.0, 100.0, 10.1)
    assert (o, h, lo, c) == (10.0, 10.0, 10.0, 10.0)
    assert flg & int(F.FLAG_DECIMAL_SHIFT_QUARANTINED | F.FLAG_CORRUPT_OPEN_CLAMP)
    assert flg & int(F.FLAG_CORRUPT_CLOSE_CLAMP)

    # Single corrupt close below & above [L, H]
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(10.2, 10.5, 10.0, 0.5, 10.1)
    assert (o, h, lo, c) == (10.2, 10.5, 10.0, 10.0)
    assert flg & int(F.FLAG_CORRUPT_CLOSE_CLAMP | F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(10.2, 10.5, 10.0, 200.0, 10.1)
    assert (o, h, lo, c) == (10.2, 10.5, 10.0, 10.5)
    assert flg & int(F.FLAG_CORRUPT_CLOSE_CLAMP | F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # Both O and C outside: extreme stubs clamped vs tiny breaches extended
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(0.1, 10.5, 10.0, 500.0, 10.2)
    assert (o, h, lo, c) == (10.0, 10.5, 10.0, 10.5)
    assert flg & int(F.FLAG_BOTH_OC_OUTSIDE_RANGE | F.FLAG_CORRUPT_OPEN_CLAMP)
    assert flg & int(F.FLAG_CORRUPT_CLOSE_CLAMP)

    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(9.9, 10.5, 10.0, 10.6, 10.2)
    assert (o, h, lo, c) == (9.9, 10.6, 9.9, 10.6)
    assert flg & int(F.FLAG_BOTH_OC_OUTSIDE_RANGE | F.FLAG_ENVELOPE_LOW_EXTEND)
    assert flg & int(F.FLAG_ENVELOPE_HIGH_EXTEND)

    # Overflow-free 1e308 / 1e-308 ratio handling
    o, h, lo, c, _ = mat.repair_ohlc_bar_causal(1e308, 1e-308, 1e-308, 1e-308, 1e-308)
    _assert_ohlc_bar_invariant(o, h, lo, c)
    assert o == 1e-308

    # All-non-positive bar quarantined to NaN
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(0.0, -1.0, -2.0, 0.0, 10.0)
    assert all(math.isnan(x) for x in (o, h, lo, c))
    assert flg == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)


def test_bankruptcy_genuine_shock_and_split_cliff_preservation() -> None:
    # TPST 2023-10-11: +3,973% genuine biotech shock -> preserved!
    flg, lbl = mat.classify_causal_cliff(2.0, 9.77, 0.24, 1452.8, 38613.0)
    assert lbl == "GENUINE_SHOCK"
    assert flg & int(F.FLAG_GENUINE_SHOCK)

    # AAPL 2000-09-29: -51.87% high-volume earnings shock -> preserved!
    flg, lbl = mat.classify_causal_cliff(28.0, 25.75, 53.50, 18.0, 8.7)
    assert lbl == "GENUINE_SHOCK"
    assert flg & int(F.FLAG_GENUINE_SHOCK)

    # Real bankruptcy / p_ruin tail: $3.00 -> $0.40 -> preserved!
    flg, lbl = mat.classify_causal_cliff(0.55, 0.40, 3.00, 4.5, 0.6)
    assert lbl == "BANKRUPTCY_DELIST_PRESERVED"
    assert flg & int(F.FLAG_BANKRUPTCY_DELIST_PRESERVED)

    # Canonical 3:2 split gap (low body, low dollar-volume; reachable with split_ret_thresh=0.30)
    flg, lbl = mat.classify_causal_cliff(20.0, 20.0, 30.0, 1.4, 0.93)
    assert lbl == "UNADJUSTED_SPLIT_CANDIDATE"
    assert flg & int(F.FLAG_UNADJUSTED_SPLIT_CANDIDATE)

    # CLAR 2012-04-09: $9.23 -> $0.0015 low-vol -> unphysical quote quarantined
    flg, lbl = mat.classify_causal_cliff(0.0015, 0.0015, 9.23, 1.1, 0.0002)
    assert lbl == "UNPHYSICAL_QUOTE_QUARANTINED"
    assert flg & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED | F.FLAG_PENNY_TAIL)

    # Low-share-volume price jump (AMR-like vr=0.07x, dvr=24.6x) MUST NOT be labeled GENUINE_SHOCK
    flg, lbl = mat.classify_causal_cliff(52.0, 52.69, 0.1559, 0.07, 24.63)
    assert lbl == "BAD_TICK_LOW_VOL"
    assert not (flg & int(F.FLAG_GENUINE_SHOCK))

    # Extreme float64 underflow safety (1e-200 / 1e200 -> no ZeroDivisionError)
    flg, lbl = mat.classify_causal_cliff(1e-200, 1e-200, 1e200, 0.5, 0.5)
    assert lbl == "UNPHYSICAL_QUOTE_QUARANTINED"
    assert flg & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # Non-destructive guarantee inside panel repair: C_t is NEVER mutated on valid-envelope cliffs!
    o = np.full((6, 2), 10.0, dtype=np.float32)
    h = np.full((6, 2), 10.5, dtype=np.float32)
    lo = np.full((6, 2), 9.5, dtype=np.float32)
    c = np.full((6, 2), 10.0, dtype=np.float32)
    vol = np.full((6, 2), 1000.0, dtype=np.float32)
    # Asset 0: genuine earnings surge; Asset 1: bankruptcy crash
    o[5, 0], h[5, 0], lo[5, 0], c[5, 0], vol[5, 0] = 28.0, 35.0, 27.0, 34.0, 50_000.0
    o[5, 1], h[5, 1], lo[5, 1], c[5, 1], vol[5, 1] = 0.6, 0.7, 0.35, 0.40, 25_000.0
    _, _, _, rc, flags, ledger, stats = mat.repair_ohlc_panel_causal(o, h, lo, c, vol_f32=vol)
    assert float(rc[5, 0]) == 34.0
    assert float(rc[5, 1]) == pytest.approx(0.40)
    assert ledger.num_rows == 0
    assert stats["cliffs_gt_50pct"] == 2
    assert int(flags[5, 0]) & int(F.FLAG_GENUINE_SHOCK)
    assert int(flags[5, 1]) & int(F.FLAG_BANKRUPTCY_DELIST_PRESERVED)


# ---------------------------------------------------------------------------
# 4. VIX, FINRA legacy sample, and Moody's BAA-AAA spread tables
# ---------------------------------------------------------------------------


def test_vix_table_repair_causality_idempotency_and_reversibility() -> None:
    tbl = _make_vix_table(
        [
            ("2004-11-05", 13.90, 14.20, 13.70, 13.84),
            ("2004-11-08", 2.58, 14.48, 13.68, 13.80),  # corrupt open low -> clamp
            ("2006-02-07", 13.20, 13.70, 13.00, 13.59),
            ("2006-02-08", 41.60, 13.61, 12.76, 12.83),  # corrupt open high -> clamp
            ("2006-02-09", 12.60, 13.10, 12.70, 12.90),  # minor <1% breach -> extend low
        ]
    )
    rep, flg, ledger, stats = mat.repair_vix_table(tbl)
    assert stats["bars_repaired"] == 3
    assert stats["corrupt_open_clamped"] == 2
    assert stats["envelope_low_extended"] == 1
    assert rep["open"][1].as_py() == 13.68 and rep["low"][1].as_py() == 13.68
    assert rep["open"][3].as_py() == 13.61 and rep["high"][3].as_py() == 13.61
    assert rep["low"][4].as_py() == 12.60
    assert int(flg[1]) & int(F.FLAG_CORRUPT_OPEN_CLAMP)

    # Idempotency
    rep2, flg2, ledger2, stats2 = mat.repair_vix_table(rep)
    assert stats2["bars_repaired"] == 0 and ledger2.num_rows == 0
    assert int(np.sum(flg2)) == 0
    assert rep2.equals(rep)

    # Bit-exact reversibility
    inv = mat.apply_inverse_vix_ledger(rep, ledger)
    for k in ("open", "high", "low", "close"):
        assert np.array_equal(tbl[k].to_numpy().view(np.uint64), inv[k].to_numpy().view(np.uint64))


def test_finra_sample_repair_split_idempotency_and_interleaved_reversibility() -> None:
    # Interleaved Mode B (2023-12-29) BEFORE Mode A (2023-12-27) with null "NA" symbols!
    raw = _make_finra_table(
        [
            ("2023-12-29", None, 3229, 4898),
            ("2023-12-27", "AAPL", 100, 200),
            ("2023-12-29", "MSFT", 500, 900),
            ("2023-12-28", None, 1672, 3343),
            ("2023-12-27", None, 1553, 2615),
        ]
    )
    ta, tb, ledger, stats = mat.repair_finra_sample_table(raw)
    assert stats == {
        "orig_rows": 5,
        "mode_a_rows": 3,
        "mode_b_rows": 2,
        "null_na_symbols_repaired": 3,
        "rows_avail_clock_shifted_tplus1": 5,
    }
    assert ta["symbol"].null_count == 0 and tb["symbol"].null_count == 0
    assert bool(np.all(ta["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))
    assert bool(np.all(tb["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS))
    assert tb["avail_date"].to_pylist() == ["2024-01-02", "2024-01-02"]

    # Idempotency on combined already-repaired table
    ta2, tb2, led2, stats2 = mat.repair_finra_sample_table(pa.concat_tables([ta, tb]))
    assert stats2["null_na_symbols_repaired"] == 0
    assert stats2["rows_avail_clock_shifted_tplus1"] == 0
    assert led2.num_rows == 0
    assert ta2.equals(ta) and tb2.equals(tb)

    # Exact inverse replay even with interleaved rows!
    restored = mat.apply_inverse_finra_ledger(ta, tb, ledger)
    assert restored.equals(raw)


@settings(max_examples=35, derandomize=True, database=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["2023-12-27", "2023-12-28", "2023-12-29"]),
            st.sampled_from([None, "AAPL", "NA", "NVDA", "SPY"]),
            st.integers(min_value=0, max_value=1_000_000),
            st.integers(min_value=1, max_value=2_000_000),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_prop_finra_reversibility_hypothesis(
    rows: list[tuple[str, str | None, int, int]],
) -> None:
    raw = _make_finra_table(rows)
    ta, tb, ledger, _ = mat.repair_finra_sample_table(raw)
    assert ta.num_rows + tb.num_rows == raw.num_rows
    assert ta["symbol"].null_count == 0 and tb["symbol"].null_count == 0
    if ta.num_rows > 0:
        assert bool(np.all(ta["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))
    if tb.num_rows > 0:
        assert bool(np.all(tb["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS))
    assert mat.apply_inverse_finra_ledger(ta, tb, ledger).equals(raw)


def test_moodys_baa_aaa_spread_exact_pit_and_mode_firewall() -> None:
    # Empty / None -> 0-row schema-identical placeholder
    empty = mat.build_moodys_baa_aaa_spread_table(None, None, data_mode=DataMode.MODE_B_LIVE_T0)
    assert empty.num_rows == 0 and empty.schema.equals(mat.MOODYS_SPREAD_SCHEMA)

    dbaa = _make_fred_leg(
        [
            ("2023-12-27", "2023-12-28", 5.65),
            ("2023-12-28", "2023-12-29", 5.60),
            ("2023-12-29", "2024-01-02", 5.58),  # avail crosses into Mode B!
            ("2024-01-02", "2024-01-03", 5.72),
            ("2024-01-03", "2024-01-04", None),  # dropped cleanly
        ]
    )
    daaa = _make_fred_leg(
        [
            ("2023-12-27", "2023-12-29", 4.70),  # later avail leg wins -> 2023-12-29!
            ("2023-12-28", "2023-12-29", 4.65),
            ("2023-12-29", "2024-01-02", 4.62),
            ("2024-01-02", "2024-01-03", 4.74),
            ("2024-01-03", "2024-01-04", 4.75),
        ]
    )
    ma = mat.build_moodys_baa_aaa_spread_table(dbaa, daaa, data_mode=DataMode.MODE_A_PRE2024)
    assert ma.num_rows == 2
    assert ma["avail_date"].to_pylist() == ["2023-12-29", "2023-12-29"]
    np.testing.assert_allclose(ma["value"].to_numpy(), [5.65 - 4.70, 5.60 - 4.65], atol=0.0)
    assert ma["value_fp32"].type == pa.float32()
    assert bool(np.all(ma["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))

    mb = mat.build_moodys_baa_aaa_spread_table(dbaa, daaa, data_mode=DataMode.MODE_B_LIVE_T0)
    assert mb.num_rows == 2
    assert mb["obs_date"].to_pylist() == ["2023-12-29", "2024-01-02"]
    assert bool(np.all(mb["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS))

    # Reject duplicates & PIT violations
    dup_aaa = _make_fred_leg([("2020-01-02", "2020-01-03", 3.0), ("2020-01-02", "2020-01-03", 3.1)])
    with pytest.raises(ValueError, match="Duplicate DAAA obs_date"):
        mat.build_moodys_baa_aaa_spread_table(dbaa, dup_aaa, data_mode=DataMode.MODE_A_PRE2024)

    dup_baa = _make_fred_leg([("2023-12-27", "2023-12-28", 5.0), ("2023-12-27", "2023-12-28", 5.1)])
    with pytest.raises(ValueError, match="Duplicate DBAA obs_date"):
        mat.build_moodys_baa_aaa_spread_table(dup_baa, daaa, data_mode=DataMode.MODE_A_PRE2024)

    pit_bad = _make_fred_leg([("2023-12-27", "2023-12-26", 5.0)])
    pit_aaa = _make_fred_leg([("2023-12-27", "2023-12-26", 4.0)])
    with pytest.raises(ValueError, match="PIT violation"):
        mat.build_moodys_baa_aaa_spread_table(pit_bad, pit_aaa, data_mode=DataMode.MODE_A_PRE2024)


@settings(max_examples=30, derandomize=True, database=None)
@given(
    n_days=st.integers(min_value=1, max_value=12),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_prop_moodys_spread_hypothesis(n_days: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    start = date(2023, 12, 26)
    b_rows: list[tuple[str, str, float]] = []
    a_rows: list[tuple[str, str, float]] = []
    for i in range(n_days):
        od = start + timedelta(days=i)
        ad = od + timedelta(days=1)
        bv = float(rng.uniform(3.0, 12.0))
        av = float(rng.uniform(2.0, 10.0))
        b_rows.append((od.isoformat(), ad.isoformat(), bv))
        a_rows.append((od.isoformat(), ad.isoformat(), av))
    tb, ta = _make_fred_leg(b_rows), _make_fred_leg(a_rows)
    out_a = mat.build_moodys_baa_aaa_spread_table(tb, ta, data_mode=DataMode.MODE_A_PRE2024)
    out_b = mat.build_moodys_baa_aaa_spread_table(tb, ta, data_mode=DataMode.MODE_B_LIVE_T0)
    assert out_a.num_rows + out_b.num_rows == n_days
    for out, is_a in ((out_a, True), (out_b, False)):
        if out.num_rows == 0:
            continue
        ats = out["avail_ts_ns"].to_numpy()
        ots = out["obs_ts_ns"].to_numpy()
        assert bool(np.all(ats >= ots))
        assert bool(np.all(ats < SEAL_CUTOFF_TS_NS if is_a else ats >= SEAL_CUTOFF_TS_NS))
        diff = out["dbaa_pct"].to_numpy() - out["daaa_pct"].to_numpy()
        assert np.array_equal(out["value"].to_numpy().view(np.uint64), diff.view(np.uint64))


# ---------------------------------------------------------------------------
# 5. Fail-closed safety, path-traversal, config, #1934 FP32 & streaming test
# ---------------------------------------------------------------------------


def test_safety_guards_forbidden_roots_config_and_dtype_1934(tmp_path: Path) -> None:
    src_ro = tmp_path / "readonly_src"
    src_ro.mkdir()
    out_dir = tmp_path / "safe_out"
    out_dir.mkdir()
    escape_link = out_dir / "link_into_ro"
    os.symlink(src_ro, escape_link)

    for bad in (src_ro, src_ro / "sub/file.npy", out_dir / "../readonly_src/x", escape_link / "z"):
        with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
            mat.assert_safe_output_path(bad, (src_ro,))

    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.atomic_write_bytes(src_ro / "evil.bin", b"x", (src_ro,))
    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.atomic_write_parquet(src_ro / "evil.parquet", pa.table({"a": [1]}), (src_ro,))
    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.atomic_symlink(src_ro / "evil.lnk", out_dir, (src_ro,))
    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.atomic_symlink(src_ro, out_dir, (src_ro,))
    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.atomic_symlink(escape_link / "evil.lnk", out_dir, (src_ro,))

    # Idempotent overwrite of an existing symlink pointing into a read-only source MUST succeed
    ro_file = src_ro / "clean.bin"
    ro_file.write_bytes(b"immutable")
    lnk = out_dir / "clean.bin"
    mat.atomic_symlink(lnk, ro_file, (src_ro,))
    mat.atomic_symlink(lnk, ro_file, (src_ro,))
    assert lnk.is_symlink() and lnk.resolve() == ro_file.resolve()
    assert ro_file.read_bytes() == b"immutable"

    # Config validation
    with pytest.raises(ValueError, match="must be a finite float"):
        mat.CausalRepairConfig(corrupt_print_rel_thresh=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be > 0"):
        mat.CausalRepairConfig(corrupt_print_rel_thresh=-0.1)
    with pytest.raises(ValueError, match="extreme_stub_rel_thresh"):
        mat.CausalRepairConfig(corrupt_print_rel_thresh=0.3, extreme_stub_rel_thresh=0.1)
    with pytest.raises(ValueError, match="hl_decimal_shift_ratio"):
        mat.CausalRepairConfig(hl_decimal_shift_ratio=1.0)
    with pytest.raises(ValueError, match="unphysical_jump_factor"):
        mat.CausalRepairConfig(unphysical_jump_factor=0.5)
    with pytest.raises(ValueError, match="vol_window"):
        mat.CausalRepairConfig(vol_window=1)
    with pytest.raises(ValueError, match="vol_min_obs"):
        mat.CausalRepairConfig(vol_window=5, vol_min_obs=6)
    with pytest.raises(ValueError, match="row_chunk"):
        mat.CausalRepairConfig(row_chunk=0)

    # #1934 pure IEEE FP32 guard
    z16 = np.ones((3, 2), dtype=np.float16)
    z32 = np.ones((3, 2), dtype=np.float32)
    z64 = np.ones((3, 2), dtype=np.float64)
    with pytest.raises(TypeError, match="pure IEEE float32"):
        mat.repair_ohlc_panel_causal(z16, z32, z32, z32)
    with pytest.raises(TypeError, match="pure IEEE float32"):
        mat.repair_ohlc_panel_causal(z32, z64, z32, z32)
    with pytest.raises(ValueError, match="must be 2D"):
        mat.repair_ohlc_panel_causal(np.ones(4, dtype=np.float32), z32, z32, z32)
    with pytest.raises(ValueError, match="identical 2D shape"):
        mat.repair_ohlc_panel_causal(z32, np.ones((3, 3), dtype=np.float32), z32, z32)
    with pytest.raises(ValueError, match="vol_f32 must be float32"):
        mat.repair_ohlc_panel_causal(z32, z32, z32, z32, vol_f32=z64)
    with pytest.raises(ValueError, match="tickers length"):
        mat.repair_ohlc_panel_causal(z32, z32, z32, z32, tickers=["ONLY_ONE"])

    # Manifest path-traversal & tampering guards
    for bad_rel in ("../escape.parquet", "/etc/passwd"):
        mp = out_dir / "bad_man.json"
        mp.write_text(json.dumps({"entries": [{"rel_path": bad_rel, "sha256": "0" * 64}]}))
        with pytest.raises(ValueError, match="Unsafe manifest rel_path"):
            mat.verify_sealed_manifest(out_dir, mp, expected_mode=DataMode.MODE_A_PRE2024)

    legit = out_dir / "sample.parquet"
    pq.write_table(
        pa.table({"avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS + 10], type=pa.int64())}), legit
    )
    mp_leak = out_dir / "leak_man.json"
    mp_leak.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "rel_path": "sample.parquet",
                        "sha256": mat.sha256_file(legit),
                        "kind": "repaired",
                    }
                ]
            }
        )
    )
    ver = mat.verify_sealed_manifest(out_dir, mp_leak, expected_mode=DataMode.MODE_A_PRE2024)
    assert not ver["ok"] and ver["mode_leaks"] == ["sample.parquet"]


def test_end_to_end_synthetic_streaming_panel_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src_us"
    dst = tmp_path / "dst_us"
    src.mkdir()
    n_t, n_a = 11, 5
    base = np.full((n_t, n_a), 20.0, dtype=np.float32)
    o, h, lo, c = base.copy(), base * 1.02, base * 0.98, base.copy()
    o[2, 0] = np.float32(150_000.0)  # stub quote
    h[3, 1], lo[3, 1], c[3, 1] = np.float32(2.0), np.float32(19.9), np.float32(2.0)  # 0.1x shift
    h[4, 2], lo[4, 2] = np.float32(19.5), np.float32(20.1)  # swap
    lo[5, 3] = np.float32(0.0)  # zero low
    o[6, 4] = np.float32(np.nan)  # traded partial NaN
    tm = np.ones((n_t, n_a), dtype=np.bool_)
    vol = np.full((n_t, n_a), 5000.0, dtype=np.float32)
    epochs = np.arange(_epoch_day(2020, 1, 2), _epoch_day(2020, 1, 2) + n_t, dtype=np.int32)

    for nm, arr in (
        ("open_adj", o),
        ("high_adj", h),
        ("low_adj", lo),
        ("close_adj", c),
        ("vol_adj", vol),
        ("traded_mask", tm),
        ("session_epochs", epochs),
    ):
        np.save(src / f"{nm}.npy", arr)
    (src / "tickers.json").write_text(json.dumps([f"T{i}" for i in range(n_a)]))

    cfg = mat.CausalRepairConfig(row_chunk=3)
    src_hashes = {fn: mat.sha256_file(src / f"{fn}.npy") for fn in ("open_adj", "high_adj")}
    ledger, _cliffs, stats = mat.materialize_us_panel_streaming(src, dst, (src,), config=cfg)
    assert stats["bars_repaired_traded"] == 5 and stats["bars_repaired_untraded"] == 0
    # Symlink unchanged companion arrays for verify_panel_post_invariants
    mat.atomic_symlink(dst / "vol_adj.npy", src / "vol_adj.npy", (src,))
    mat.atomic_symlink(dst / "traded_mask.npy", src / "traded_mask.npy", (src,))

    inv = mat.verify_panel_post_invariants(dst, row_chunk=3)
    for k in (
        "h_lt_l",
        "l_gt_min_oc",
        "h_lt_max_oc",
        "nonpos_price",
        "neg_vol",
        "ieee_inf",
        "traded_nan_ohlc",
        "partial_nan_ohlc",
    ):
        assert inv[k] == 0, f"{k}={inv[k]}"

    rev = mat.verify_us_panel_reversibility_sha256(src, dst, ledger, row_chunk=3)
    assert all(rev.values())
    for fn, h0 in src_hashes.items():
        assert mat.sha256_file(src / f"{fn}.npy") == h0


@pytest.mark.parametrize("mode", ["hardlink", "copy"])
def test_dereference_symlinks_standalone_hardlink_and_copy(tmp_path: Path, mode: str) -> None:
    src = tmp_path / "ext_src"
    (src / "sub_dir/nested").mkdir(parents=True)
    f_dir = src / "sub_dir/nested/a.bin"
    f_leaf = src / "leaf.bin"
    f_dir.write_bytes(b"alpha-century-bytes")
    f_leaf.write_bytes(b"beta-leaf-bytes")
    os.chmod(f_dir, 0o640)
    os.chmod(f_leaf, 0o640)
    ino_dir_src = f_dir.stat().st_ino
    mode_dir_src = f_dir.stat().st_mode
    sha_dir = mat.sha256_file(f_dir)
    sha_leaf = mat.sha256_file(f_leaf)

    sealed = tmp_path / "sealed"
    sealed.mkdir()
    os.symlink(src / "sub_dir", sealed / "linked_dir")
    os.symlink(f_leaf, sealed / "linked_leaf.bin")
    (sealed / "owned.bin").write_bytes(b"owned")

    res = mat.dereference_symlinks_standalone(sealed, mode=mode, forbidden_roots=(src,))
    assert res["dir_symlinks_replaced"] == 1
    assert res["file_symlinks_replaced"] == 1
    assert res["files_materialized"] == 2
    assert res["bytes_dereferenced"] == len(b"alpha-century-bytes") + len(b"beta-leaf-bytes")
    assert res["remaining_symlinks"] == 0
    assert not (sealed / "linked_dir").is_symlink()
    assert not (sealed / "linked_leaf.bin").is_symlink()

    dst_a = sealed / "linked_dir/nested/a.bin"
    if mode == "hardlink":
        assert res["extra_disk_bytes"] == 0
        assert dst_a.stat().st_ino == ino_dir_src
        # Crucial safety check: hardlink MUST NOT mutate source inode permissions!
        assert f_dir.stat().st_mode == mode_dir_src
    else:
        assert res["extra_disk_bytes"] == res["bytes_dereferenced"]
        assert dst_a.stat().st_ino != ino_dir_src
        assert (dst_a.stat().st_mode & 0o777) == 0o444

    # Idempotent second call does 0 work cleanly
    res2 = mat.dereference_symlinks_standalone(sealed, mode=mode, forbidden_roots=(src,))
    assert res2["dir_symlinks_replaced"] == 0 and res2["file_symlinks_replaced"] == 0

    # Deleting external source leaves sealed tree 100% intact with identical SHA-256!
    shutil.rmtree(src)
    assert mat.sha256_file(dst_a) == sha_dir
    assert mat.sha256_file(sealed / "linked_leaf.bin") == sha_leaf


def test_dereference_symlinks_standalone_guards(tmp_path: Path) -> None:
    src = tmp_path / "ro"
    src.mkdir()
    with pytest.raises(ValueError, match="standalone mode"):
        mat.dereference_symlinks_standalone(tmp_path, mode="symlink")
    with pytest.raises(PermissionError, match="SAFETY VIOLATION"):
        mat.dereference_symlinks_standalone(src, mode="hardlink", forbidden_roots=(src,))
    with pytest.raises(ValueError, match="mutually exclusive"):
        mat.main(["--verify-only", "--standalone", "hardlink"])


# ---------------------------------------------------------------------------
# 6. Live verification of sealed dataset on disk
# ---------------------------------------------------------------------------


def test_live_sealed_dataset_manifests_budget_and_readonly_proof() -> None:
    assert SEALED_ROOT.is_dir(), f"Missing sealed dataset at {SEALED_ROOT}"
    readme = json.loads((SEALED_ROOT / "README_SEAL.json").read_text(encoding="utf-8"))
    assert readme["physical_bytes"] <= mat.HARD_DISK_BUDGET_BYTES
    assert shutil.disk_usage(SEALED_ROOT).free >= mat.MIN_FREE_DISK_BYTES
    has_symlinks = any(p.is_symlink() for p in SEALED_ROOT.rglob("*"))
    if has_symlinks:
        assert mat.compute_real_disk_bytes(SEALED_ROOT) <= mat.HARD_DISK_BUDGET_BYTES
    else:
        # Standalone dereferenced bundle (0 symlinks + dereferenced V14 + Wave-1/Wave-2):
        # enforce BOTH Phase-1 own payload <= 12 GiB AND full standalone corpus <= 32 GiB.
        _ma = json.loads((SEALED_ROOT / "manifests/manifest_modeA_pre2024_sha256.json").read_text())
        _mb = json.loads(
            (SEALED_ROOT / "manifests/manifest_modeB_2024plus_sha256.json").read_text()
        )
        phase1_own_bytes = sum(
            int((SEALED_ROOT / e["rel_path"]).stat().st_size)
            for _doc in (_ma, _mb)
            for e in _doc["entries"]
            if e["kind"] != "symlink_clean"
        ) + sum(
            int((SEALED_ROOT / "manifests" / fn).stat().st_size)
            for fn in (
                "manifest_modeA_pre2024_sha256.json",
                "manifest_modeB_2024plus_sha256.json",
                "manifest_source_readonly_proof_sha256.json",
                "large_stores_readonly_audit.json",
            )
        )
        assert phase1_own_bytes <= mat.HARD_DISK_BUDGET_BYTES
        assert abs(phase1_own_bytes - int(readme["physical_bytes"])) <= 64 * 1024
        standalone_budget = 32 * 1024 * 1024 * 1024  # 32 GiB hard ceiling for full standalone tree
        assert mat.compute_real_disk_bytes(SEALED_ROOT) <= standalone_budget
    assert readme["manifests"]["all_sources_untouched"] is True
    assert all(readme["us_panel_reversibility_sha256_match"].values())
    assert readme["vix_reversibility_bit_exact"] is True
    assert readme["finra_reversibility_exact"] is True

    src_proof = json.loads(
        (SEALED_ROOT / "manifests/manifest_source_readonly_proof_sha256.json").read_text()
    )
    assert src_proof["all_sources_untouched"] is True
    assert all(f["match"] for f in src_proof["files"])

    large = json.loads((SEALED_ROOT / "manifests/large_stores_readonly_audit.json").read_text())
    assert large["cloned"] is False

    man_a = SEALED_ROOT / "manifests/manifest_modeA_pre2024_sha256.json"
    man_b = SEALED_ROOT / "manifests/manifest_modeB_2024plus_sha256.json"
    va = mat.verify_sealed_manifest(SEALED_ROOT, man_a, expected_mode=DataMode.MODE_A_PRE2024)
    vb = mat.verify_sealed_manifest(SEALED_ROOT, man_b, expected_mode=DataMode.MODE_B_LIVE_T0)
    assert va["ok"] and va["parquets_checked"] == 97, f"Mode A manifest verify failed: {va}"
    assert vb["ok"] and vb["parquets_checked"] == 40, f"Mode B manifest verify failed: {vb}"

    ma_data = json.loads(man_a.read_text())
    mb_data = json.loads(man_b.read_text())
    paths_a = {e["rel_path"] for e in ma_data["entries"]}
    paths_b = {e["rel_path"] for e in mb_data["entries"]}
    assert paths_a.isdisjoint(paths_b), "Mode A and Mode B manifest entries must be disjoint"

    # Semantic tags check (NFCI/ANFCI quarantine, ICE BofA low coverage, FINRA primary)
    by_name = {Path(e["rel_path"]).name: set(e["tags"]) for e in ma_data["entries"]}
    assert "NON_STRICT_PIT_QUARANTINE" in by_name["fred_NFCI.parquet"]
    assert "NON_STRICT_PIT_QUARANTINE" in by_name["fred_ANFCI.parquet"]
    assert "LOW_COVERAGE_MODE_A" in by_name["BAMLC0A0CM.parquet"]
    assert "LOW_COVERAGE_MODE_A" in by_name["BAMLH0A0HYM2.parquet"]
    assert "LOW_COVERAGE_MODE_A" in by_name["fred_BAMLH0A3HYC.parquet"]
    assert "PRIMARY_CANONICAL_FINRA" in by_name["finra_cnms_symbol_daily.parquet"]
    assert "LEGACY_SAMPLE_USE_B9_PRIMARY" in by_name["finra_cnms_shortvol_sample.parquet"]


def test_live_sealed_witness_cells_before_after() -> None:
    # VIX witnesses
    vix = pq.read_table(SEALED_ROOT / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet")
    vdates = vix["obs_date"].to_pylist()
    vo = vix["open"].to_numpy()
    vh = vix["high"].to_numpy()
    vl = vix["low"].to_numpy()
    vc = vix["close"].to_numpy()
    assert int(np.sum((vh < vl) | (vl > np.minimum(vo, vc)) | (vh < np.maximum(vo, vc)))) == 0
    i04 = vdates.index("2004-11-08")
    assert vo[i04] == pytest.approx(13.68) and vl[i04] == pytest.approx(13.68)
    i06 = vdates.index("2006-02-08")
    assert vo[i06] == pytest.approx(13.61) and vh[i06] == pytest.approx(13.61)

    # US panel witnesses
    us = SEALED_ROOT / "dataset_v14_complete/panels/US"
    epochs = np.load(us / "session_epochs.npy")
    day_to_row = {int(d): i for i, d in enumerate(epochs)}
    Om = np.load(us / "open_adj.npy", mmap_mode="r")
    Hm = np.load(us / "high_adj.npy", mmap_mode="r")
    Lm = np.load(us / "low_adj.npy", mmap_mode="r")
    Cm = np.load(us / "close_adj.npy", mmap_mode="r")
    Fm = np.load(us / "quality_flags_u16.npy", mmap_mode="r")

    # EPR-C 2012-12-28 (col=7284): 0.1x decimal shift quarantined, NOT swapped!
    r_epr = day_to_row[_epoch_day(2012, 12, 28)]
    assert float(Lm[r_epr, 7284]) == pytest.approx(18.905, rel=1e-3)
    assert float(Hm[r_epr, 7284]) >= float(Lm[r_epr, 7284])
    assert float(Cm[r_epr, 7284]) > 18.0
    assert int(Fm[r_epr, 7284]) & int(F.FLAG_DECIMAL_SHIFT_QUARANTINED)

    # AMCA 2020-09-25 (col=4608): H/L swap repaired
    r_amca = day_to_row[_epoch_day(2020, 9, 25)]
    assert float(Lm[r_amca, 4608]) == pytest.approx(28.492, rel=1e-3)
    assert float(Hm[r_amca, 4608]) == pytest.approx(29.218, rel=1e-3)
    assert int(Fm[r_amca, 4608]) & int(F.FLAG_HL_SWAPPED)

    # WMLP 2010-08-05 (col=14947): L=0 -> 95.96
    r_wmlp = day_to_row[_epoch_day(2010, 8, 5)]
    assert float(Lm[r_wmlp, 14947]) == pytest.approx(float(Cm[r_wmlp, 14947]), rel=1e-6)
    assert int(Fm[r_wmlp, 14947]) & int(F.FLAG_ZERO_LOW_REPAIRED)

    # EMX 2012-02-24 (col=7223): O=100,001 -> clamped to H without fake spike wick!
    r_emx = day_to_row[_epoch_day(2012, 2, 24)]
    assert float(Om[r_emx, 7223]) == pytest.approx(float(Hm[r_emx, 7223]), rel=1e-6)
    assert float(Hm[r_emx, 7223]) < 10.0
    assert int(Fm[r_emx, 7223]) & int(F.FLAG_CORRUPT_OPEN_CLAMP)

    # TPST 2023-10-11: real +3,973% shock close preserved byte-exact vs source!
    tickers = json.loads((us / "tickers.json").read_text())
    c_tpst = tickers.index("TPST")
    r_tpst = day_to_row[_epoch_day(2023, 10, 11)]
    raw_src_path = mat.DEFAULT_V14_DIR / "panels/US/close_adj.npy"
    if raw_src_path.is_file() and raw_src_path.resolve() != (us / "close_adj.npy").resolve():
        src_c = np.load(raw_src_path, mmap_mode="r")
        assert int(Cm[r_tpst, c_tpst].view(np.uint32)) == int(src_c[r_tpst, c_tpst].view(np.uint32))
    else:
        # Standalone sealed bundle (unpurified DGX raw tree uncloned): prove non-tautologically
        # via reversible repair ledger (0 mutations) + forensic cliff ledger + exact IEEE u32 bits!
        led_df = pq.read_table(
            SEALED_ROOT / "ledger/cell_repair_ledger.parquet",
            columns=["row_idx", "col_idx", "field"],
        ).to_pandas()
        tpst_edits = led_df[
            (led_df["row_idx"] == r_tpst)
            & (led_df["col_idx"] == c_tpst)
            & (led_df["field"] == "close_adj")
        ]
        assert len(tpst_edits) == 0, "TPST 2023-10-11 close_adj must have 0 repair mutations"
        cliff_df = pq.read_table(
            SEALED_ROOT / "ledger/us_top_cliffs_forensic_review.parquet"
        ).to_pandas()
        tpst_cliff = cliff_df[
            (cliff_df["ticker"] == "TPST") & (cliff_df["obs_date"] == "2023-10-11")
        ]
        assert len(tpst_cliff) == 1
        assert tpst_cliff["classification"].iloc[0] == "GENUINE_SHOCK"
        assert float(tpst_cliff["simple_ret"].iloc[0]) > 30.0
        assert float(tpst_cliff["close_repaired"].iloc[0]) == pytest.approx(
            float(Cm[r_tpst, c_tpst]), rel=1e-7
        )
        assert int(Cm[r_tpst, c_tpst].view(np.uint32)) == 0x3F26BDC8
    assert int(Fm[r_tpst, c_tpst]) & int(F.FLAG_GENUINE_SHOCK)

    # FINRA legacy sample Mode A / Mode B split + literal "NA" recovery
    fa = pq.read_table(
        SEALED_ROOT
        / "v15_clean_data_layer/modeA_pre2024/equity_finra_regsho"
        / "finra_cnms_shortvol_sample.parquet"
    )
    fb = pq.read_table(
        SEALED_ROOT
        / "v15_clean_data_layer/modeB_2024plus/equity_finra_regsho"
        / "finra_cnms_shortvol_sample.parquet"
    )
    assert fa.num_rows == 19_707 and fb.num_rows == 9_900
    assert fa["symbol"].null_count == 0 and fb["symbol"].null_count == 0
    assert fa["symbol"].to_pylist().count("NA") == 2
    assert fb["symbol"].to_pylist().count("NA") == 1
    assert bool(np.all(fa["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))
    assert bool(np.all(fb["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS))

    # Moody's BAA - AAA spread overlay (CARBON-XSEAM-P1-4)
    ma = pq.read_table(
        SEALED_ROOT
        / "v15_clean_data_layer/modeA_pre2024/macro_fred/moodys_baa_aaa_spread_pct.parquet"
    )
    mb = pq.read_table(
        SEALED_ROOT
        / "v15_clean_data_layer/modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet"
    )
    assert ma.num_rows == 9_536 and mb.num_rows == 0
    assert ma.schema.equals(mb.schema)
    diff = ma["dbaa_pct"].to_numpy() - ma["daaa_pct"].to_numpy()
    assert np.array_equal(ma["value"].to_numpy().view(np.uint64), diff.view(np.uint64))
    assert bool(np.all(ma["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS))


# ---------------------------------------------------------------------------
# 7. Pass 2 regression & Hypothesis tests (P1-1..5 & P2-1..4)
# ---------------------------------------------------------------------------


def test_p1_1_all_inf_inf_nan_and_custom_nan_payloads(tmp_path: Path) -> None:
    # Single-bar all-Inf and Inf+NaN must emit FLAG_UNPHYSICAL_QUOTE_QUARANTINED
    for bar in (
        (math.inf, math.inf, math.inf, math.inf),
        (-math.inf, -math.inf, -math.inf, -math.inf),
        (math.inf, math.nan, math.nan, math.nan),
        (math.nan, -math.inf, math.nan, math.inf),
    ):
        o1, h1, l1, c1, flg = mat.repair_ohlc_bar_causal(*bar, 10.0)
        assert all(math.isnan(x) for x in (o1, h1, l1, c1))
        assert flg == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # Single-bar all-custom-NaN preserves exact uint64 payloads with FLAG_NONE
    qn1 = mat._u64_to_f64(0x7FF8000000001234)
    qn2 = mat._u64_to_f64(0xFFF800000000DEAD)
    o_n, h_n, l_n, c_n, flg_n = mat.repair_ohlc_bar_causal(qn1, qn2, qn1, qn2, 10.0)
    assert flg_n == int(F.FLAG_NONE)
    assert mat._f64_bits(o_n) == 0x7FF8000000001234
    assert mat._f64_bits(h_n) == 0xFFF800000000DEAD
    assert mat._f64_bits(l_n) == 0x7FF8000000001234
    assert mat._f64_bits(c_n) == 0xFFF800000000DEAD

    # In-memory panel repair: all-+Inf, all--Inf, (+Inf, custom_qnan32, NaN, NaN), all-custom-NaN
    q32 = mat._u32_to_f32(0x7FC01234)
    o = np.array([[np.inf], [-np.inf], [np.inf], [q32]], dtype=np.float32)
    h = np.array([[np.inf], [-np.inf], [q32], [q32]], dtype=np.float32)
    lo = np.array([[np.inf], [-np.inf], [np.nan], [q32]], dtype=np.float32)
    c = np.array([[np.inf], [-np.inf], [np.nan], [q32]], dtype=np.float32)
    ro, rh, rl, rc, flags, ledger, stats = mat.repair_ohlc_panel_causal(
        o, h, lo, c, source_file="inf_panel"
    )
    _assert_panel_invariants(ro, rh, rl, rc)
    assert stats["bars_repaired"] == 3
    assert int(flags[0, 0]) == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
    assert int(flags[1, 0]) == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
    assert int(flags[2, 0]) == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
    assert int(flags[3, 0]) == int(F.FLAG_NONE)
    assert int(ro[3, 0].view(np.uint32)) == 0x7FC01234
    rest = mat.apply_inverse_ledger_fp32(
        {"open_adj": ro, "high_adj": rh, "low_adj": rl, "close_adj": rc},
        ledger,
        source_file="inf_panel",
    )
    for k, orig in (("open_adj", o), ("high_adj", h), ("low_adj", lo), ("close_adj", c)):
        assert np.array_equal(rest[k].view(np.uint32), orig.view(np.uint32))

    # Streaming panel repair on (+Inf, NaN, NaN, NaN)
    src, dst = tmp_path / "src_inf", tmp_path / "dst_inf"
    src.mkdir()
    for nm, arr in (
        ("open_adj", o),
        ("high_adj", h),
        ("low_adj", lo),
        ("close_adj", c),
        ("vol_adj", np.zeros_like(o)),
        ("traded_mask", np.zeros(o.shape, dtype=np.bool_)),
        (
            "session_epochs",
            np.arange(_epoch_day(2020, 1, 2), _epoch_day(2020, 1, 6), dtype=np.int32),
        ),
    ):
        np.save(src / f"{nm}.npy", arr)
    (src / "tickers.json").write_text(json.dumps(["INF0"]))
    s_led, _, s_stats = mat.materialize_us_panel_streaming(src, dst, (src,))
    assert s_stats["bars_repaired_untraded"] == 3
    inv = mat.verify_panel_post_invariants(dst)
    assert inv["ieee_inf"] == 0 and inv["partial_nan_ohlc"] == 0
    assert all(mat.verify_us_panel_reversibility_sha256(src, dst, s_led).values())

    # VIX table: all-+Inf flagged & reversible; all-custom-NaN untouched (0 edits, 0 flags)
    vt = _make_vix_table(
        [
            ("2020-01-02", math.inf, math.inf, math.inf, math.inf),
            ("2020-01-03", qn1, qn2, qn1, qn2),
        ]
    )
    vrep, vflg, vled, vstats = mat.repair_vix_table(vt)
    assert vstats["bars_repaired"] == 1 and vstats["cells_modified"] == 4
    assert int(vflg[0]) == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
    assert int(vflg[1]) == int(F.FLAG_NONE)
    vinv = mat.apply_inverse_vix_ledger(vrep, vled)
    for k in ("open", "high", "low", "close"):
        assert np.array_equal(vt[k].to_numpy().view(np.uint64), vinv[k].to_numpy().view(np.uint64))


@settings(max_examples=40, derandomize=True, database=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from([np.float32(np.inf), np.float32(-np.inf), np.float32(np.nan)]),
            st.sampled_from([np.float32(np.inf), np.float32(-np.inf), np.float32(np.nan)]),
            st.sampled_from([np.float32(np.inf), np.float32(-np.inf), np.float32(np.nan)]),
            st.sampled_from([np.float32(np.inf), np.float32(-np.inf), np.float32(np.nan)]),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_prop_p1_1_all_nonfinite_bars_zero_residual_inf(
    rows: list[tuple[np.float32, np.float32, np.float32, np.float32]],
) -> None:
    o = np.array([[r[0]] for r in rows], dtype=np.float32)
    h = np.array([[r[1]] for r in rows], dtype=np.float32)
    lo = np.array([[r[2]] for r in rows], dtype=np.float32)
    c = np.array([[r[3]] for r in rows], dtype=np.float32)
    ro, rh, rl, rc, flg, led, _ = mat.repair_ohlc_panel_causal(o, h, lo, c, source_file="p_inf")
    _assert_panel_invariants(ro, rh, rl, rc)
    for t, r in enumerate(rows):
        if any(np.isinf(x) for x in r):
            assert int(flg[t, 0]) == int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
        else:
            assert int(flg[t, 0]) == int(F.FLAG_NONE)
    rest = mat.apply_inverse_ledger_fp32(
        {"open_adj": ro, "high_adj": rh, "low_adj": rl, "close_adj": rc}, led, source_file="p_inf"
    )
    for k, orig in (("open_adj", o), ("high_adj", h), ("low_adj", lo), ("close_adj", c)):
        assert np.array_equal(rest[k].view(np.uint32), orig.view(np.uint32))


def test_p1_2_standalone_cycle_escape_nonreg_and_stale_tmp(tmp_path: Path) -> None:
    # 1. Cyclic directory symlink -> RuntimeError (no infinite loop!)
    src_cyc = tmp_path / "src_cyc"
    (src_cyc / "sub").mkdir(parents=True)
    os.symlink(src_cyc, src_cyc / "sub/loop")
    s_cyc = tmp_path / "s_cyc"
    s_cyc.mkdir()
    os.symlink(src_cyc, s_cyc / "d")
    with pytest.raises(RuntimeError, match="Symlink cycle detected"):
        mat.dereference_symlinks_standalone(s_cyc, mode="copy", forbidden_roots=(src_cyc,))
    assert (s_cyc / "d").is_symlink()

    # 2. Nested symlink escaping resolved_dir -> PermissionError
    secret = tmp_path / "outside_secret.txt"
    secret.write_bytes(b"SECRET")
    src_esc = tmp_path / "src_esc"
    src_esc.mkdir()
    os.symlink(secret, src_esc / "leak.txt")
    s_esc = tmp_path / "s_esc"
    s_esc.mkdir()
    os.symlink(src_esc, s_esc / "d")
    with pytest.raises(PermissionError, match="Nested symlink escapes"):
        mat.dereference_symlinks_standalone(s_esc, mode="copy", forbidden_roots=(src_esc,))
    assert (s_esc / "d").is_symlink()

    # 3. Non-regular FIFO refused in both directory symlink and file symlink (never hangs!)
    src_fifo = tmp_path / "src_fifo"
    src_fifo.mkdir()
    os.mkfifo(src_fifo / "pipe")
    s_fifo = tmp_path / "s_fifo"
    s_fifo.mkdir()
    os.symlink(src_fifo, s_fifo / "d")
    with pytest.raises(ValueError, match="Non-regular"):
        mat.dereference_symlinks_standalone(s_fifo, mode="copy", forbidden_roots=(src_fifo,))
    s_fifo2 = tmp_path / "s_fifo2"
    s_fifo2.mkdir()
    os.symlink(src_fifo / "pipe", s_fifo2 / "p")
    with pytest.raises(ValueError, match="Non-regular"):
        mat.dereference_symlinks_standalone(s_fifo2, mode="copy", forbidden_roots=(src_fifo,))

    # 4. Stale .standalone.tmp symlinks (dangling, file-link, dir-link) never crash or collide
    src_ok = tmp_path / "src_ok"
    src_ok.mkdir()
    (src_ok / "x.bin").write_bytes(b"ok")
    s_ok = tmp_path / "s_ok"
    s_ok.mkdir()
    os.symlink(src_ok, s_ok / "d")
    os.symlink(tmp_path / "missing_target", s_ok / f".d.{os.getpid()}.standalone.tmp")
    os.symlink(src_ok / "x.bin", s_ok / ".stale_file.standalone.tmp")
    os.symlink(src_ok, s_ok / ".stale_dir.standalone.tmp")
    res = mat.dereference_symlinks_standalone(s_ok, mode="copy", forbidden_roots=(src_ok,))
    assert res["dir_symlinks_replaced"] == 1 and res["remaining_symlinks"] == 0
    assert (s_ok / "d/x.bin").read_bytes() == b"ok"


def test_p1_3_standalone_preflight_disk_budget_exdev_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub/d.bin").write_bytes(b"d" * 64)
    (src / "f1.bin").write_bytes(b"1" * 64)
    (src / "f2.bin").write_bytes(b"2" * 64)

    sealed = tmp_path / "sealed"
    sealed.mkdir()
    os.symlink(src / "sub", sealed / "d")
    os.symlink(src / "f1.bin", sealed / "f1.bin")
    os.symlink(src / "f2.bin", sealed / "f2.bin")

    # 1. Pre-flight min_free_bytes rejection leaves ALL symlinks untouched
    huge_floor = shutil.disk_usage(sealed).free + 1024
    with pytest.raises(RuntimeError, match="Insufficient free disk"):
        mat.dereference_symlinks_standalone(
            sealed, mode="copy", forbidden_roots=(src,), min_free_bytes=huge_floor
        )
    assert (sealed / "d").is_symlink() and (sealed / "f1.bin").is_symlink()

    # 2. Pre-flight max_total_bytes rejection leaves ALL symlinks untouched
    with pytest.raises(RuntimeError, match="Disk budget exceeded"):
        mat.dereference_symlinks_standalone(
            sealed, mode="copy", forbidden_roots=(src,), max_total_bytes=10
        )
    assert (sealed / "d").is_symlink() and (sealed / "f2.bin").is_symlink()

    # 3. Mid-flight EXDEV on 3rd os.link rolls back BOTH d and f1.bin back to symlinks!
    real_link = os.link
    calls = {"n": 0}

    def _flaky_link(s: os.PathLike[str] | str, d: os.PathLike[str] | str) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError(errno.EXDEV, "Simulated cross-device link")
        real_link(s, d)

    monkeypatch.setattr(os, "link", _flaky_link)
    with pytest.raises(OSError, match="Simulated cross-device link"):
        mat.dereference_symlinks_standalone(sealed, mode="hardlink", forbidden_roots=(src,))
    assert (sealed / "d").is_symlink()
    assert (sealed / "f1.bin").is_symlink()
    assert (sealed / "f2.bin").is_symlink()
    assert not [p for p in sealed.iterdir() if p.name.endswith(".standalone.tmp")]


def test_p1_4_strict_timestamp_dtypes_nulls_and_epoch_overflow(tmp_path: Path) -> None:
    # epoch_day_to_ns guards
    assert mat.epoch_day_to_ns(0) == 0
    with pytest.raises(TypeError, match="signed integer"):
        mat.epoch_day_to_ns(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflows int64"):
        mat.epoch_day_to_ns(213_504)
    with pytest.raises(ValueError, match="overflows int64"):
        mat.epoch_day_to_ns(-213_504)

    # Streaming panel session_epochs overflow, bool, uint32, timedelta64 rejected!
    def _prep(ep_arr: np.ndarray, name: str) -> Path:
        sd = tmp_path / name
        sd.mkdir()
        one = np.array([[10.0]], dtype=np.float32)
        for nm in ("open_adj", "high_adj", "low_adj", "close_adj", "vol_adj"):
            np.save(sd / f"{nm}.npy", one)
        np.save(sd / "traded_mask.npy", np.array([[True]], dtype=np.bool_))
        np.save(sd / "session_epochs.npy", ep_arr)
        (sd / "tickers.json").write_text(json.dumps(["X"]))
        return sd

    with pytest.raises(ValueError, match="overflows int64"):
        mat.materialize_us_panel_streaming(
            _prep(np.array([213_504], dtype=np.int64), "ep_ov"), tmp_path / "o1", ()
        )
    for bad_ep, lbl in (
        (np.array([False], dtype=np.bool_), "ep_bool"),
        (np.array([10], dtype=np.uint32), "ep_u32"),
        (np.array([10], dtype="timedelta64[D]"), "ep_td"),
    ):
        with pytest.raises(TypeError, match="signed integer"):
            mat.materialize_us_panel_streaming(_prep(bad_ep, lbl), tmp_path / f"o_{lbl}", ())

    # Moody's rejects uint64, bool, duration("ns"), and nullable int64
    good = _make_fred_leg([("2020-01-02", "2020-01-03", 4.0)])
    for bad_col in (
        pa.array([0], type=pa.uint64()),
        pa.array([True], type=pa.bool_()),
        pa.array([0], type=pa.duration("ns")),
    ):
        bad_t = good.set_column(good.schema.get_field_index("obs_ts_ns"), "obs_ts_ns", bad_col)
        with pytest.raises(TypeError, match="Arrow int64"):
            mat.build_moodys_baa_aaa_spread_table(bad_t, good, data_mode=DataMode.MODE_A_PRE2024)
    null_t = good.set_column(
        good.schema.get_field_index("obs_ts_ns"), "obs_ts_ns", pa.array([None], type=pa.int64())
    )
    with pytest.raises(ValueError, match="null timestamp"):
        mat.build_moodys_baa_aaa_spread_table(null_t, good, data_mode=DataMode.MODE_A_PRE2024)

    # VIX rejects null & uint64 obs_ts_ns
    v_ok = _make_vix_table([("2020-01-02", 12.0, 13.0, 11.0, 12.5)])
    with pytest.raises(ValueError, match="null timestamp"):
        mat.repair_vix_table(v_ok.set_column(1, "obs_ts_ns", pa.array([None], type=pa.int64())))
    with pytest.raises(TypeError, match="Arrow int64"):
        mat.repair_vix_table(v_ok.set_column(1, "obs_ts_ns", pa.array([0], type=pa.uint64())))

    # FINRA rejects null avail_ts_ns (preventing aarch64 NaN -> 0 ns routing into Mode A!)
    f_ok = _make_finra_table([("2024-01-05", "AAPL", 10, 20)])
    with pytest.raises(ValueError, match="null timestamp"):
        mat.repair_finra_sample_table(
            f_ok.set_column(3, "avail_ts_ns", pa.array([None], type=pa.int64()))
        )
    with pytest.raises(TypeError, match="Arrow int64"):
        mat.repair_finra_sample_table(
            f_ok.set_column(3, "avail_ts_ns", pa.array([False], type=pa.bool_()))
        )


def test_p1_5_verify_sealed_manifest_all_parquets_and_exact_int64(tmp_path: Path) -> None:
    def _check(name: str, tbl: pa.Table, kind: str, mode: DataMode) -> dict[str, object]:
        p = tmp_path / name
        pq.write_table(tbl, p)
        mp = tmp_path / f"{name}.json"
        mp.write_text(
            json.dumps(
                {"entries": [{"rel_path": name, "sha256": mat.sha256_file(p), "kind": kind}]}
            )
        )
        return mat.verify_sealed_manifest(tmp_path, mp, expected_mode=mode)

    # 1. symlink_clean with Mode A leak is caught!
    v1 = _check(
        "sym_leak.parquet",
        pa.table({"avail_ts_ns": pa.array([SEAL_CUTOFF_TS_NS], type=pa.int64())}),
        "symlink_clean",
        DataMode.MODE_A_PRE2024,
    )
    assert not v1["ok"] and v1["mode_leaks"] == ["sym_leak.parquet"]

    # 2. Nullable int64 [None, SEAL_CUTOFF - 1]: exact int64 without float64 ±128 ns rounding!
    t_edge = pa.table({"avail_ts_ns": pa.array([None, SEAL_CUTOFF_TS_NS - 1], type=pa.int64())})
    vb = _check("edge_b.parquet", t_edge, "symlink_clean", DataMode.MODE_B_LIVE_T0)
    assert not vb["ok"] and vb["mode_leaks"] == ["edge_b.parquet"]
    va = _check("edge_a.parquet", t_edge, "symlink_clean", DataMode.MODE_A_PRE2024)
    assert va["ok"] and va["mode_leaks"] == []

    # 3. pa.bool_() and all-null rejected
    v_bool = _check(
        "bool.parquet",
        pa.table({"avail_ts_ns": pa.array([False], type=pa.bool_())}),
        "symlink_clean",
        DataMode.MODE_A_PRE2024,
    )
    assert not v_bool["ok"]
    v_null = _check(
        "allnull.parquet",
        pa.table({"avail_ts_ns": pa.array([None, None], type=pa.int64())}),
        "symlink_clean",
        DataMode.MODE_A_PRE2024,
    )
    assert not v_null["ok"]

    # 4. Mode A obs_ts_ns-only leak caught
    v_obs = _check(
        "obs_leak.parquet",
        pa.table({"obs_ts_ns": pa.array([SEAL_CUTOFF_TS_NS], type=pa.int64())}),
        "symlink_clean",
        DataMode.MODE_A_PRE2024,
    )
    assert not v_obs["ok"] and v_obs["mode_leaks"] == ["obs_leak.parquet"]


def test_p2_1_atomic_symlink_cleanup_and_standalone_dir_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src_dir"
    src.mkdir()
    standalone_dst = tmp_path / "standalone_dir"
    standalone_dst.mkdir()
    with pytest.raises(RuntimeError, match="standalone directory"):
        mat.atomic_symlink(standalone_dst, src, (src,))
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".symlink.tmp")]

    def _boom(_a: object, _b: object) -> None:
        raise OSError("forced replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="forced replace failure"):
        mat.atomic_symlink(tmp_path / "new_link", src, (src,))
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".symlink.tmp")]


def test_p2_2_step4c_unphysical_flag_requires_10x_and_live_mlpz_moxc() -> None:
    # +25.2% both-outside bar (MLPZ-like): clamped, NOT flagged UNPHYSICAL_QUOTE_QUARANTINED!
    o, h, lo, c, flg = mat.repair_ohlc_bar_causal(46.66, 37.27, 34.00, 33.50, 35.00)
    assert o == 37.27 and h == 37.27 and lo == 33.50 and c == 33.50
    assert flg & int(F.FLAG_CORRUPT_OPEN_CLAMP)
    assert not (flg & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED))

    # >10x both-outside bar: IS flagged UNPHYSICAL_QUOTE_QUARANTINED
    _, _, _, _, flg_hi = mat.repair_ohlc_bar_causal(500.0, 10.5, 10.0, 9.5, 10.2)
    assert flg_hi & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    # Verify live re-sealed MLPZ & MOXC bars cleared bit 15 and total == 19
    readme = json.loads((SEALED_ROOT / "README_SEAL.json").read_text(encoding="utf-8"))
    assert readme["us_panel_repair"]["flag_counts"]["FLAG_UNPHYSICAL_QUOTE_QUARANTINED"] == 19
    us = SEALED_ROOT / "dataset_v14_complete/panels/US"
    epochs = np.load(us / "session_epochs.npy")
    d2r = {int(d): i for i, d in enumerate(epochs)}
    tks = json.loads((us / "tickers.json").read_text())
    Fm = np.load(us / "quality_flags_u16.npy", mmap_mode="r")
    for tk, ymd in (("MLPZ", (2018, 10, 29)), ("MOXC", (2018, 12, 19)), ("MLPZ", (2019, 2, 12))):
        fv = int(Fm[d2r[_epoch_day(*ymd)], tks.index(tk)])
        assert fv & int(F.FLAG_CORRUPT_OPEN_CLAMP)
        assert not (fv & int(F.FLAG_UNPHYSICAL_QUOTE_QUARANTINED))


def test_p2_3_config_cross_field_and_type_invariants() -> None:
    with pytest.raises(ValueError, match="split_ret_thresh must be <= cliff_abs_ret_thresh"):
        mat.CausalRepairConfig(split_ret_thresh=0.9, cliff_abs_ret_thresh=0.5)
    with pytest.raises(ValueError, match="unphysical_stub_rel_thresh must be > 1.0"):
        mat.CausalRepairConfig(unphysical_stub_rel_thresh=0.5)
    with pytest.raises(ValueError, match="unphysical_stub_rel_thresh must be > 1.0"):
        mat.CausalRepairConfig(unphysical_stub_rel_thresh=1.0)
    with pytest.raises(ValueError, match="hl_decimal_shift_ratio must be a finite float"):
        mat.CausalRepairConfig(hl_decimal_shift_ratio="5.0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hl_decimal_shift_ratio must be a finite float"):
        mat.CausalRepairConfig(hl_decimal_shift_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unphysical_jump_factor must be a finite float"):
        mat.CausalRepairConfig(unphysical_jump_factor="10.0")  # type: ignore[arg-type]


def test_p2_4_finra_heterogeneous_avail_vix_null_and_value_sync() -> None:
    # FINRA heterogeneous avail_date / avail_ts_ns on same obs_date (incl. row already at target!)
    t_het = pa.table(
        {
            "obs_date": pa.array(
                ["2023-12-27", "2023-12-27", "2023-12-27", "2023-12-29", "2023-12-29"],
                type=pa.large_string(),
            ),
            "avail_date": pa.array(
                ["2023-12-28", "2023-12-27", "2023-12-26", "2023-12-29", "2024-01-01"],
                type=pa.large_string(),
            ),
            "obs_ts_ns": pa.array(
                [1_703_635_200_000_000_000] * 3 + [1_703_808_000_000_000_000] * 2, type=pa.int64()
            ),
            "avail_ts_ns": pa.array(
                [
                    1_703_773_800_000_000_000,  # already matches target before row 1 creates rule!
                    1_703_719_800_000_000_000,
                    1_703_548_800_000_000_000,
                    1_703_892_600_000_000_000,
                    1_704_067_200_000_000_000,
                ],
                type=pa.int64(),
            ),
            "symbol": pa.array(["A", None, "B", "C", None], type=pa.large_string()),
        }
    )
    ta, tb, led, _ = mat.repair_finra_sample_table(t_het)
    assert mat.apply_inverse_finra_ledger(ta, tb, led).equals(t_het)

    # VIX Arrow null rejected fail-closed
    v_null = pa.table(
        {
            "obs_ts_ns": pa.array([0], type=pa.int64()),
            "open": pa.array([None], type=pa.float64()),
            "high": pa.array([14.0], type=pa.float64()),
            "low": pa.array([13.0], type=pa.float64()),
            "close": pa.array([13.5], type=pa.float64()),
        }
    )
    with pytest.raises(ValueError, match="Arrow null"):
        mat.repair_vix_table(v_null)

    # VIX mirror column `value` synced when `close` is repaired & originally matched `value`
    v_sync = pa.table(
        {
            "obs_ts_ns": pa.array([0, mat.NS_PER_DAY], type=pa.int64()),
            "open": pa.array([14.0, 13.9], type=pa.float64()),
            "high": pa.array([14.5, 14.5], type=pa.float64()),
            "low": pa.array([13.5, 13.68], type=pa.float64()),
            "close": pa.array([14.1, 1.0], type=pa.float64()),
            "value": pa.array([14.1, 1.0], type=pa.float64()),
        }
    )
    vrep, _, vled, _ = mat.repair_vix_table(v_sync)
    assert vrep["close"][1].as_py() == 13.68
    assert vrep["value"][1].as_py() == 13.68
    assert mat.apply_inverse_vix_ledger(vrep, vled).equals(v_sync)

    # Mixed (0.0, NaN, 10.0, 10.0) sets BOTH FLAG_PARTIAL_NAN_REPAIRED and FLAG_ZERO_OPEN_REPAIRED
    o_m, h_m, l_m, c_m, f_m = mat.repair_ohlc_bar_causal(0.0, math.nan, 10.0, 10.0, 10.0)
    assert (o_m, h_m, l_m, c_m) == (10.0, 10.0, 10.0, 10.0)
    assert (f_m & int(F.FLAG_PARTIAL_NAN_REPAIRED)) and (f_m & int(F.FLAG_ZERO_OPEN_REPAIRED))


@settings(max_examples=30, derandomize=True, database=None)
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["2023-12-27", "2023-12-28", "2023-12-29"]),
            st.sampled_from(
                [
                    ("2023-12-26", 1_703_548_800_000_000_000),
                    ("2023-12-27", 1_703_719_800_000_000_000),
                    ("2023-12-28", 1_703_773_800_000_000_000),
                    ("2023-12-29", 1_703_860_200_000_000_000),
                    ("2024-01-02", 1_704_205_800_000_000_000),
                ]
            ),
            st.sampled_from([None, "AAPL", "NA"]),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_prop_p2_4_finra_heterogeneous_interleaved_inverse(
    rows: list[tuple[str, tuple[str, int], str | None]],
) -> None:
    tbl = pa.table(
        {
            "obs_date": pa.array([r[0] for r in rows], type=pa.large_string()),
            "avail_date": pa.array([r[1][0] for r in rows], type=pa.large_string()),
            "obs_ts_ns": pa.array([1_703_635_200_000_000_000] * len(rows), type=pa.int64()),
            "avail_ts_ns": pa.array([r[1][1] for r in rows], type=pa.int64()),
            "symbol": pa.array([r[2] for r in rows], type=pa.large_string()),
        }
    )
    ta, tb, led, _ = mat.repair_finra_sample_table(tbl)
    assert mat.apply_inverse_finra_ledger(ta, tb, led).equals(tbl)


# ---------------------------------------------------------------------------
# 8. Pass 3 regression tests (residual P2-1, P2-2, P2-3 from #2502)
# ---------------------------------------------------------------------------


def test_p3_p2_1_epoch_day_to_ns_rejects_unsigned_and_int_subclasses() -> None:
    assert mat.epoch_day_to_ns(np.int64(1)) == mat.NS_PER_DAY
    assert mat.epoch_day_to_ns(np.int32(-1)) == -mat.NS_PER_DAY
    for bad in (
        np.uint8(1),
        np.uint16(1),
        np.uint32(1),
        np.uint64(1),
        F.FLAG_HL_SWAPPED,
        np.bool_(True),
        np.timedelta64(1, "D"),
    ):
        with pytest.raises(TypeError, match="signed integer"):
            mat.epoch_day_to_ns(bad)  # type: ignore[arg-type]


def test_p3_p2_2_strict_epoch_days_rejects_masked_and_non_ndarray(tmp_path: Path) -> None:
    ma_partial = np.ma.MaskedArray([213_504, 1], mask=[True, False], dtype=np.int64)
    ma_all = np.ma.MaskedArray([213_504], mask=[True], dtype=np.int64)
    for bad in (ma_partial, ma_all, UserList([True, 1]), [0, 1]):
        with pytest.raises(TypeError, match="plain numpy.ndarray"):
            mat._strict_epoch_days_to_ns(bad, context="test_ep")  # type: ignore[arg-type]

    # Plain memmap remains accepted and returns a plain np.ndarray (never memmap subclass)
    ep_path = tmp_path / "ep.npy"
    np.save(ep_path, np.array([0, 1], dtype=np.int32))
    mm = np.load(ep_path, mmap_mode="r")
    out = mat._strict_epoch_days_to_ns(mm, context="memmap_ep")
    assert type(out) is np.ndarray and out.dtype == np.int64
    assert out.tolist() == [0, mat.NS_PER_DAY]


def test_p3_p2_3_standalone_phase3_prune_and_rollback_dir_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "real.bin").write_bytes(b"real")
    (src / "f2.bin").write_bytes(b"two")

    # 1. Stale real *.standalone.tmp directory containing a symlink must be pruned in Phase 3
    s1 = tmp_path / "seal_stale_dir"
    s1.mkdir()
    stale_dir = s1 / ".prev_crash.standalone.tmp"
    stale_dir.mkdir()
    os.symlink(src / "real.bin", stale_dir / "nested_link.bin")
    os.symlink(src / "real.bin", s1 / "real.bin")
    res = mat.dereference_symlinks_standalone(s1, mode="copy", forbidden_roots=(src,))
    assert res["file_symlinks_replaced"] == 1 and res["remaining_symlinks"] == 0
    assert not (s1 / "real.bin").is_symlink() and (stale_dir / "nested_link.bin").is_symlink()

    # 2. Stale directory at old deterministic rb_tmp name must NOT break rollback with EISDIR
    s2 = tmp_path / "seal_rb_collision"
    s2.mkdir()
    os.symlink(src / "real.bin", s2 / "f1.bin")
    os.symlink(src / "f2.bin", s2 / "f2.bin")
    collider = s2 / f".f1.bin.{os.getpid()}.rb.standalone.tmp"
    collider.mkdir()

    real_link = os.link
    calls = {"n": 0}

    def _fail_second(a: os.PathLike[str] | str, b: os.PathLike[str] | str) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.EXDEV, "boom on second")
        real_link(a, b)

    monkeypatch.setattr(os, "link", _fail_second)
    with pytest.raises(OSError, match="boom on second"):
        mat.dereference_symlinks_standalone(s2, mode="hardlink", forbidden_roots=(src,))
    assert (s2 / "f1.bin").is_symlink() and (s2 / "f2.bin").is_symlink()
    assert collider.is_dir()
    leaked = [p for p in s2.iterdir() if p.name.endswith(".rb.standalone.tmp") and p != collider]
    assert leaked == []

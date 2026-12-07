"""Adversarial & deterministic Hypothesis test suite for V15 Wave-2 Encyclopedia Builder (Pass-2).

Covers:
  - 24 deterministic Hypothesis properties (inline ``@settings(derandomize=True, database=None)``)
    verifying strict ``0.000e+00`` suffix-mutation causality, PIT calendar lag gaps, sentinel
    timestamp rejection & explicit-NaN forward-fill reset, two-sided bijective ``EraTag``
    contract (``(era_i8 == -1) <=> ~isfinite(x)``), ``STALE_PIT (0)`` hint propagation, causal
    FX unit conversion (CNY -> USD), strictly-causal ``FEP`` spike quarantine (zero ``t+1`` peek),
    reversible ``BRK-A``/``CRRS``/``vol_adj`` cell repairs, strict Gregorian calendar validation,
    month-end enforcement preventing Dec/Q4 period-start leakage, strict signed-integer & float
    container enforcement (rejecting ``float16``, ``np.longdouble``, ``timedelta64``,
    ``MaskedArray``, ``ndarray`` subclasses, ``uint64``, ``bool``), Mode A (< 2024-01-01Z) vs
    Mode B (>= 2024-01-01Z) hard wall isolation, Mode-A-only intra-W2 + cross-wave W2xW1
    collinearity gate isolation, dyadic ``frexp``/``ldexp`` FP64 overflow/underflow/cancellation
    immunity up to ``±1e308``, hardened single-hop ``curl`` argv injection rejection, fixed-K
    liquid core invariance, and ``TEDRATE`` staleness expiry.
  - AST & tokenizer hygiene checks: ZERO ``ast.Assert``, ZERO ``hasattr``, ZERO ``# noqa`` inside
    multi-line string literals in production script.
  - Security & DoS boundary tests: strict RFC-8259 JSON (rejecting ``NaN``/``Infinity``/oversized
    ints), bounded date parser, zip-bomb decompression cap, pinned redirect-host allowlist (zero
    wildcards), normalized path traversal/symlink rejection, and fail-closed manifest verifier
    (tampered SHA, ``../`` traversal, duplicate ``rel_path``, unmanifested extra file, NULL
    ``avail_ts_ns``, corrupt JSON, ``.tmp``, symlink).
  - Live sealed Pass-2 audit-closure regression suite verifying all `#2658` & `#2659` defects.

Zero mocks, zero bare asserts, tight ``match=`` on every ``pytest.raises``, pure IEEE FP64 CPU.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import io
import json
import math
import os
import sys
import tokenize
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
SCRIPT_PATH = _SCRIPTS_ROOT / "v15_wave2_encyclopedia_builder.py"
_SPEC = importlib.util.spec_from_file_location("v15_wave2_encyclopedia_builder", SCRIPT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Unable to load Wave-2 builder module from {SCRIPT_PATH}")
w2 = importlib.util.module_from_spec(_SPEC)
sys.modules["v15_wave2_encyclopedia_builder"] = w2
_SPEC.loader.exec_module(w2)

SEAL_CUTOFF_NS = w2.SEAL_CUTOFF_TS_NS


class _IntArraySubclass(np.ndarray):
    """Minimal ndarray subclass used to verify strict container rejection."""


class _FloatArraySubclass(np.ndarray):
    """Minimal float ndarray subclass used to verify strict container rejection."""


def _assert_bit_equal_prefix(a: np.ndarray, b: np.ndarray, cut: int, label: str) -> None:
    """Assert ``a[:cut]`` and ``b[:cut]`` are bit-identical including NaN mask."""
    pa_s = np.asarray(a[:cut], dtype=np.float64)
    pb_s = np.asarray(b[:cut], dtype=np.float64)
    nan_a = np.isnan(pa_s)
    nan_b = np.isnan(pb_s)
    assert np.array_equal(nan_a, nan_b), f"{label}: NaN mask diverged before cutoff {cut}"
    fin = ~nan_a
    if bool(np.any(fin)):
        bits_a = pa_s[fin].view(np.uint64)
        bits_b = pb_s[fin].view(np.uint64)
        diff = float(np.max(np.abs(pa_s[fin] - pb_s[fin])))
        assert diff == 0.0 and np.array_equal(bits_a, bits_b), (
            f"{label}: prefix causality violated (max_abs_diff={diff:.3e})"
        )


def _assert_bijective_era(table: pa.Table, label: str) -> None:
    """Assert exact two-sided bijection ``(era_i8 == -1) <=> ~isfinite(x)``."""
    rep = w2.audit_wave2_overlay_bijection(table)
    assert rep["total_active_nonfinite"] == 0, (
        f"{label}: active non-finite detected: {rep['active_nonfinite_cols'][:5]}"
    )
    assert rep["total_inactive_finite"] == 0, (
        f"{label}: inactive finite detected: {rep['inactive_finite_cols'][:5]}"
    )
    assert rep["total_invalid_era_codes"] == 0, (
        f"{label}: invalid era_i8 codes detected: {rep['invalid_era_cols'][:5]}"
    )


# ---------------------------------------------------------------------------
# 1. Production Script AST & Tokenizer Hygiene
# ---------------------------------------------------------------------------


def test_production_script_zero_bare_assert_and_zero_hasattr() -> None:
    """Production Wave-2 builder must contain ZERO ``ast.Assert`` and ZERO ``hasattr`` calls."""
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SCRIPT_PATH))
    assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    hasattr_lines = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hasattr"
    ]
    assert not assert_lines, f"Production script contains ast.Assert at lines {assert_lines}"
    assert not hasattr_lines, f"Production script contains hasattr() at lines {hasattr_lines}"


def test_production_script_zero_noqa_inside_string_literals() -> None:
    """No stray ``# noqa`` marker may appear inside Python string/SQL literals."""
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    bad_lines: list[int] = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.STRING and "# noqa" in tok.string:
            bad_lines.append(tok.start[0])
    assert not bad_lines, f"Stray '# noqa' inside string literals at lines {bad_lines}"


# ---------------------------------------------------------------------------
# 2. Deterministic Hypothesis Properties (24 properties)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=40, max_value=110),
    cut_frac=st.floats(min_value=0.3, max_value=0.8),
)
def test_prop_01_causal_rolling_primitives_suffix_invariance(
    seed: int, n: int, cut_frac: float
) -> None:
    """Mutating suffix to 1e30/NaN/±Inf leaves all 1D causal FP64 primitives bit-equal on [:cut]."""
    rng = np.random.default_rng(seed)
    x = np.exp(np.cumsum(rng.normal(0.0, 0.025, size=n))) * 100.0
    r = rng.normal(0.0, 0.02, size=n)
    x[rng.random(n) < 0.06] = np.nan
    r[rng.random(n) < 0.06] = np.nan
    cut = max(10, min(n - 3, int(n * cut_frac)))

    x_mut = x.copy()
    r_mut = r.copy()
    x_mut[cut] = 1e30
    x_mut[cut + 1] = np.nan
    x_mut[cut + 2 :] = np.inf
    r_mut[cut] = -1e30
    r_mut[cut + 1] = np.inf
    r_mut[cut + 2 :] = -np.inf

    pairs = [
        ("mean_21", w2.causal_rolling_mean(x, 21), w2.causal_rolling_mean(x_mut, 21)),
        ("sum_21", w2.causal_rolling_sum(r, 21), w2.causal_rolling_sum(r_mut, 21)),
        ("zscore_21", w2.causal_rolling_zscore(x, 21), w2.causal_rolling_zscore(x_mut, 21)),
        ("pct_21", w2.causal_rolling_pct_rank(x, 21), w2.causal_rolling_pct_rank(x_mut, 21)),
        ("std_21", w2.causal_rolling_std(r, 21), w2.causal_rolling_std(r_mut, 21)),
        ("skew_21", w2.causal_rolling_skew(r, 21), w2.causal_rolling_skew(r_mut, 21)),
        ("sharpe_21", w2.causal_rolling_sharpe(r, 21), w2.causal_rolling_sharpe(r_mut, 21)),
        (
            "semivol_21",
            w2.causal_rolling_downside_vol(r, 21),
            w2.causal_rolling_downside_vol(r_mut, 21),
        ),
        ("dd_21", w2.causal_rolling_drawdown(x, 21), w2.causal_rolling_drawdown(x_mut, 21)),
        ("ar1_21", w2.causal_rolling_ar1(r, 21), w2.causal_rolling_ar1(r_mut, 21)),
        ("vr5_30", w2.causal_variance_ratio(r, 5, 30), w2.causal_variance_ratio(r_mut, 5, 30)),
        ("logret_5", w2.causal_log_return(x, 5), w2.causal_log_return(x_mut, 5)),
        ("chg_5", w2.causal_diff(x, 5), w2.causal_diff(x_mut, 5)),
    ]
    for name, a, b in pairs:
        _assert_bit_equal_prefix(a, b, cut, name)
        assert not np.any(np.isinf(a)), f"{name}: produced IEEE ±Inf on clean input"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=75, max_value=140),
    cut_frac=st.floats(min_value=0.55, max_value=0.85),
)
def test_prop_02_rough_vol_entropy_hill_suffix_invariance(
    seed: int, n: int, cut_frac: float
) -> None:
    """Rough-vol Hurst, spectral entropy, permutation entropy, LZ & Hill tails have 0 lookahead."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.018, size=n)
    rv = np.exp(rng.normal(-4.0, 0.5, size=n))
    cut = max(65, min(n - 3, int(n * cut_frac)))

    r_mut = r.copy()
    rv_mut = rv.copy()
    r_mut[cut:] = np.where(np.arange(n - cut) % 2 == 0, 1e30, np.nan)
    rv_mut[cut:] = np.where(np.arange(n - cut) % 2 == 0, np.inf, -1e30)

    pairs = [
        (
            "rough_h_q1",
            w2.causal_rough_vol_hurst(rv, 42, q=1.0),
            w2.causal_rough_vol_hurst(rv_mut, 42, q=1.0),
        ),
        ("rs_hurst", w2.causal_rs_hurst(r, 42), w2.causal_rs_hurst(r_mut, 42)),
        ("spec_ent", w2.causal_spectral_entropy(r, 32), w2.causal_spectral_entropy(r_mut, 32)),
        (
            "perm_ent",
            w2.causal_permutation_entropy(r, 32, order=3),
            w2.causal_permutation_entropy(r_mut, 32, order=3),
        ),
        (
            "lz_comp",
            w2.causal_lempel_ziv_complexity(r, 32),
            w2.causal_lempel_ziv_complexity(r_mut, 32),
        ),
        (
            "hill_left",
            w2.causal_hill_tail_index(r, 42, side="left"),
            w2.causal_hill_tail_index(r_mut, 42, side="left"),
        ),
        (
            "hill_right",
            w2.causal_hill_tail_index(r, 42, side="right"),
            w2.causal_hill_tail_index(r_mut, 42, side="right"),
        ),
    ]
    for name, a, b in pairs:
        _assert_bit_equal_prefix(a, b, cut, name)
        assert not np.any(np.isinf(a)), f"{name}: produced ±Inf"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=45, max_value=80),
    p=st.integers(min_value=3, max_value=6),
)
def test_prop_03_mahalanobis_turbulence_zero_lookahead(seed: int, n: int, p: int) -> None:
    """Shrunk Kritzman-Li Mahalanobis turbulence excludes t from μ/Σ and has 0 suffix leak."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 0.015, size=(n, p))
    cut = n - 6
    mat_mut = mat.copy()
    mat_mut[cut:] = 1e30
    mat_mut[cut + 1, 0] = np.nan
    mat_mut[cut + 2, :] = -np.inf

    t1 = w2.causal_mahalanobis_turbulence(mat, window=25)
    t2 = w2.causal_mahalanobis_turbulence(mat_mut, window=25)
    _assert_bit_equal_prefix(t1, t2, cut, "mahalanobis_turbulence")
    fin = np.isfinite(t1)
    assert np.all(t1[fin] >= 0.0), "Mahalanobis turbulence must be non-negative"


@settings(derandomize=True, database=None, max_examples=30)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n_grid=st.integers(min_value=15, max_value=60),
    max_stale_days=st.integers(min_value=1, max_value=30),
)
def test_prop_04_pit_asof_alignment_strict_calendar_lag_and_expiry(
    seed: int, n_grid: int, max_stale_days: int
) -> None:
    """Backward PIT as-of join never sees future avail_ts_ns and expires stale observations."""
    rng = np.random.default_rng(seed)
    base_ns = 1_600_000_000 * 1_000_000_000
    grid_days = np.cumsum(rng.integers(1, 5, size=n_grid))
    grid_ts = (base_ns + grid_days * w2.NS_PER_DAY).astype(np.int64)

    n_obs = max(3, n_grid // 3)
    obs_days = np.sort(rng.choice(np.arange(0, int(grid_days[-1]) + 15), size=n_obs, replace=False))
    obs_avail_ts = (base_ns + obs_days * w2.NS_PER_DAY).astype(np.int64)
    obs_vals = rng.normal(10.0, 3.0, size=n_obs).astype(np.float64)

    vals, era, age_days = w2.pit_asof_align_fp64(
        grid_ts, obs_avail_ts, obs_vals, max_staleness_days=max_stale_days
    )
    assert np.array_equal(era == -1, ~np.isfinite(vals)), "Bijection broken in pit_asof_align_fp64"
    for i in range(n_grid):
        eligible = np.where(obs_avail_ts <= grid_ts[i])[0]
        if eligible.size == 0:
            assert era[i] == -1 and math.isnan(vals[i]), f"Row {i}: leaked future observation"
        else:
            j = int(eligible[-1])
            dt_days = (int(grid_ts[i]) - int(obs_avail_ts[j])) / float(w2.NS_PER_DAY)
            if dt_days > max_stale_days:
                assert era[i] == -1 and math.isnan(vals[i]), f"Row {i}: failed staleness expiry"
            else:
                assert vals[i] == obs_vals[j], f"Row {i}: wrong backward matched value"
                assert era[i] in (0, 1), f"Row {i}: active value must have era 0 or +1"
                assert math.isclose(age_days[i], dt_days, rel_tol=0.0, abs_tol=1e-9), (
                    f"Row {i}: age_days mismatch"
                )

    cut = n_grid // 2
    obs_mut = obs_vals.copy()
    obs_mut[obs_avail_ts > grid_ts[cut - 1]] = 1e30
    vals_m, era_m, _ = w2.pit_asof_align_fp64(
        grid_ts, obs_avail_ts, obs_mut, max_staleness_days=max_stale_days
    )
    _assert_bit_equal_prefix(vals, vals_m, cut, "pit_asof_vals")
    assert np.array_equal(era[:cut], era_m[:cut]), "pit_asof era diverged before cutoff"


@settings(derandomize=True, database=None, max_examples=30)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n_rows=st.integers(min_value=10, max_value=50),
    n_cols=st.integers(min_value=2, max_value=8),
)
def test_prop_05_bijective_era_tag_table_builder_strict(
    seed: int, n_rows: int, n_cols: int
) -> None:
    """Built tables under ``strict_hints=True`` enforce ``(era_i8 == -1) <=> ~isfinite(x)``."""
    rng = np.random.default_rng(seed)
    feat_dict: dict[str, np.ndarray] = {}
    era_dict: dict[str, np.ndarray] = {}
    for j in range(n_cols):
        arr = rng.normal(0.0, 5.0, size=n_rows)
        arr[rng.random(n_rows) < 0.2] = np.nan
        arr[rng.random(n_rows) < 0.08] = np.inf
        arr[rng.random(n_rows) < 0.08] = -np.inf
        active_hint = rng.choice(np.array([0, 1], dtype=np.int8), size=n_rows)
        hint = np.where(np.isfinite(arr), active_hint, np.int8(-1)).astype(np.int8)
        name = f"w2_synth_f{j}"
        feat_dict[name] = arr
        era_dict[name] = hint

    dates = [f"2020-01-{i + 1:02d}" if i < 28 else f"2020-02-{i - 27:02d}" for i in range(n_rows)]
    ts = np.arange(n_rows, dtype=np.int64) * w2.NS_PER_DAY
    tbl = w2.build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(ts, type=pa.int64()),
        },
        features=feat_dict,
        era_hints=era_dict,
        data_mode="MODE_A_PRE2024",
        strict_hints=True,
    )
    _assert_bijective_era(tbl, "synth_bijective_strict")
    x_mat, e_mat, cols = w2.load_wave2_multimodal_overlay(tbl)
    assert x_mat.shape == (n_rows, n_cols), "Unexpected loaded matrix shape"
    assert e_mat.dtype == np.int8, "era_i8 matrix must be int8"
    assert len(cols) == n_cols, "Column list length mismatch"
    assert not np.any(np.isinf(x_mat)), "Loaded matrix must contain zero ±Inf"
    assert np.array_equal(e_mat == -1, ~np.isfinite(x_mat)), "Loaded bijection violated"


@settings(derandomize=True, database=None, max_examples=30)
@given(
    adv_cny=st.floats(min_value=1e4, max_value=1e12, allow_nan=False, allow_infinity=False),
    fx_rate=st.floats(min_value=5.5, max_value=9.0, allow_nan=False, allow_infinity=False),
)
def test_prop_06_cn_adv_fx_conversion_causal_and_invertible(adv_cny: float, fx_rate: float) -> None:
    """CNY -> USD causal conversion scales strictly by 1/DEXCHUS and preserves exact inverse."""
    cny_arr = np.array([[adv_cny]], dtype=np.float64)
    fx_arr = np.array([fx_rate], dtype=np.float64)
    usd = w2.convert_cn_adv_cny_to_usd_fp64(cny_arr, fx_arr)
    assert usd.dtype == np.float64, "FX conversion must output IEEE FP64"
    assert math.isclose(float(usd[0, 0]), adv_cny / fx_rate, rel_tol=1e-14, abs_tol=0.0), (
        "Incorrect CNY -> USD FX ratio"
    )
    assert math.isclose(float(usd[0, 0]) * fx_rate, adv_cny, rel_tol=1e-14, abs_tol=0.0), (
        "FX conversion lost round-trip reversibility"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=10, max_value=40),
    cliff=st.integers(min_value=4, max_value=35),
)
def test_prop_07_brk_a_volume_normalization_reversible(seed: int, n: int, cliff: int) -> None:
    """Dividing pre-cliff BRK-A WIKI volume by 100 removes the 100x cliff and is bit-reversible."""
    cliff_i = min(cliff, n - 2)
    rng = np.random.default_rng(seed)
    true_shares = rng.integers(150, 900, size=n).astype(np.float64)
    raw_vol = true_shares.copy()
    raw_vol[:cliff_i] *= 100.0
    epochs = np.arange(n, dtype=np.int64)
    repaired, ledger_rows = w2.repair_brk_a_roundlot_volume(
        raw_vol, epochs, cutoff_epoch_inclusive=int(epochs[cliff_i - 1])
    )
    assert np.allclose(repaired, true_shares, rtol=1e-14, atol=0.0), "100x scaling not removed"
    assert len(ledger_rows) == cliff_i, "Ledger must record every scaled bar"
    restored = w2.revert_scalar_series_from_ledger(repaired, ledger_rows)
    assert np.array_equal(restored.view(np.uint64), raw_vol.view(np.uint64)), (
        "BRK-A repair not IEEE-754 bit-reversible"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    price=st.floats(min_value=5.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    spike_dvol=st.floats(min_value=6e9, max_value=1e11, allow_nan=False, allow_infinity=False),
)
def test_prop_08_fep_isolated_volume_spike_quarantine_reversible(
    price: float, spike_dvol: float
) -> None:
    """Isolated 1-bar ETF volume print > $5B is quarantined to NaN and bit-reversible."""
    vol = np.array([np.nan, spike_dvol / price, np.nan], dtype=np.float64)
    px = np.array([np.nan, price, np.nan], dtype=np.float64)
    adv = np.array([0.0, spike_dvol, 0.0], dtype=np.float64)
    vol_r, adv_r, mask, ledger = w2.quarantine_isolated_dvol_spikes(
        vol, px, adv, dvol_threshold_usd=5.0e9, vol_adj=vol, dollar_vol_raw=adv
    )
    assert bool(mask[1]) and not bool(mask[0]) and not bool(mask[2]), "Isolated spike not detected"
    assert math.isnan(float(vol_r[1])) and math.isnan(float(adv_r[1])), "Spike not masked to NaN"
    assert len(ledger) == 4, (
        f"Expected 4 ledger fields (vol_raw/adv/vol_adj/dvol), got {len(ledger)}"
    )
    vol_back = w2.revert_scalar_series_from_ledger(
        vol_r, [r for r in ledger if r["field"] == "vol_raw"]
    )
    assert math.isclose(float(vol_back[1]), float(vol[1]), rel_tol=0.0, abs_tol=0.0), (
        "FEP vol_raw repair not bit-reversible"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    split_ratio=st.floats(min_value=5.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_prop_09_crrs_seam_split_reconciliation_tames_skew_kurt(
    seed: int, split_ratio: float
) -> None:
    """Reconciling day-0 open_adj split ratio removes artificial seam return explosion."""
    rng = np.random.default_rng(seed)
    n_assets = 200
    c_prev = rng.uniform(5.0, 100.0, size=n_assets)
    true_ret = rng.normal(0.0, 0.03, size=n_assets)
    o_curr = c_prev * (1.0 + rng.normal(0.0, 0.005, size=n_assets))
    c_curr = c_prev * (1.0 + true_ret)
    o_curr_bad = o_curr.copy()
    c_curr_bad = c_curr.copy()
    o_curr_bad[0] *= split_ratio
    c_curr_bad[0] *= split_ratio

    raw_stats = w2.compute_cs_return_moments_fp64((c_curr_bad / c_prev) - 1.0)
    fixed_c_prev, adjusted_idx = w2.reconcile_seam_open_split_ratio(
        c_prev, o_curr_bad, ratio_hi=2.0, ratio_lo=0.5
    )
    fixed_stats = w2.compute_cs_return_moments_fp64((c_curr_bad / fixed_c_prev) - 1.0)
    assert 0 in adjusted_idx, "Unadjusted seam split asset 0 must be reconciled"
    assert abs(fixed_stats["skew"]) < abs(raw_stats["skew"]), "Skew did not drop after split fix"
    assert fixed_stats["kurt_excess"] < raw_stats["kurt_excess"], (
        "Excess kurtosis did not drop after split fix"
    )


@settings(derandomize=True, database=None, max_examples=40)
@given(
    year=st.integers(min_value=1800, max_value=2100),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=31),
)
def test_prop_10_strict_gregorian_date_validator(year: int, month: int, day: int) -> None:
    """Strict Gregorian validator accepts iff ``datetime.date(y, m, d)`` is valid."""
    s = f"{year:04d}-{month:02d}-{day:02d}"
    try:
        expected = dt.date(year, month, day)
        is_valid = True
    except ValueError:
        expected = None
        is_valid = False

    if is_valid:
        assert w2.parse_strict_iso_date(s) == expected, f"Valid date rejected: {s}"
    else:
        with pytest.raises(ValueError, match="Invalid Gregorian ISO date"):
            w2.parse_strict_iso_date(s)


@settings(derandomize=True, database=None, max_examples=30)
@given(
    bad_suffix=st.sampled_from([" ", "\n", "T00:00", "Z", "x", "-1"]),
    date_core=st.sampled_from(["2024-02-29", "2020-01-15", "1999-12-31"]),
)
def test_prop_11_strict_gregorian_rejects_trailing_and_malformed(
    date_core: str, bad_suffix: str
) -> None:
    """Strict ISO date validator rejects any trailing whitespace, newline, or timestamp."""
    with pytest.raises(ValueError, match="Invalid Gregorian ISO date"):
        w2.parse_strict_iso_date(date_core + bad_suffix)


@settings(derandomize=True, database=None, max_examples=25)
@given(vals=st.lists(st.integers(min_value=-(10**12), max_value=10**12), min_size=1, max_size=20))
def test_prop_12_strict_signed_int_1d_accepts_plain_signed_rejects_invalid(
    vals: list[int],
) -> None:
    """Strict signed-int validator rejects timedelta64, MaskedArray, subclasses, uint, bool."""
    arr_ok = np.array(vals, dtype=np.int64)
    out = w2.require_strict_signed_int_1d(arr_ok, "ts")
    assert out.dtype == np.int64 and np.array_equal(out, arr_ok), "Valid int64 rejected"

    with pytest.raises(TypeError, match="strict signed integer"):
        w2.require_strict_signed_int_1d(np.array(vals, dtype="timedelta64[ns]"), "ts")
    with pytest.raises(TypeError, match="MaskedArray is forbidden"):
        w2.require_strict_signed_int_1d(np.ma.array(arr_ok, mask=False), "ts")
    with pytest.raises(TypeError, match="plain np.ndarray"):
        w2.require_strict_signed_int_1d(arr_ok.view(_IntArraySubclass), "ts")
    with pytest.raises(TypeError, match="strict signed integer"):
        w2.require_strict_signed_int_1d(np.array([abs(v) for v in vals], dtype=np.uint64), "ts")
    with pytest.raises(TypeError, match="strict signed integer"):
        w2.require_strict_signed_int_1d(np.array([v % 2 == 0 for v in vals], dtype=np.bool_), "ts")


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=20, max_value=80),
)
def test_prop_13_mode_a_b_hard_wall_partition(seed: int, n: int) -> None:
    """Mode A retains strictly ``avail_ts_ns < SEAL_CUTOFF_TS_NS``; Mode B strictly ``>=``."""
    rng = np.random.default_rng(seed)
    offsets = rng.integers(-400, 400, size=n)
    avail_ts = (SEAL_CUTOFF_NS + offsets * w2.NS_PER_DAY).astype(np.int64)
    tbl = pa.table(
        {
            "avail_ts_ns": pa.array(avail_ts, type=pa.int64()),
            "w2_x": pa.array(rng.normal(size=n), type=pa.float64()),
            "w2_x__era_i8": pa.array(np.ones(n, dtype=np.int8), type=pa.int8()),
        }
    )
    ta, tb = w2.split_table_mode_a_b(tbl, ts_col="avail_ts_ns")
    assert ta.num_rows + tb.num_rows == n, "Split dropped or duplicated rows"
    if ta.num_rows > 0:
        assert int(np.max(ta["avail_ts_ns"].to_numpy())) < SEAL_CUTOFF_NS, "Mode A leak!"
    if tb.num_rows > 0:
        assert int(np.min(tb["avail_ts_ns"].to_numpy())) >= SEAL_CUTOFF_NS, "Mode B leak!"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n_a=st.integers(min_value=50, max_value=90),
    n_b=st.integers(min_value=20, max_value=45),
)
def test_prop_14_anti_noise_gate_mode_a_only_isolation(seed: int, n_a: int, n_b: int) -> None:
    """Mutating Mode B arbitrarily NEVER changes which features Mode-A anti-noise gate keeps."""
    rng = np.random.default_rng(seed)
    base_a = rng.normal(0.0, 1.0, size=n_a)
    feats_a = {
        "w2_keep_1": base_a,
        "w2_dup_1": base_a * 2.0 + 3.0,
        "w2_keep_2": rng.normal(0.0, 1.0, size=n_a),
        "w2_const": np.full(n_a, 7.0, dtype=np.float64),
        "w2_allnan": np.full(n_a, np.nan, dtype=np.float64),
    }
    ts_a = SEAL_CUTOFF_NS - np.arange(n_a, 0, -1, dtype=np.int64) * w2.NS_PER_DAY
    ta = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array(ts_a, type=pa.int64())},
        features=feats_a,
        data_mode="MODE_A_PRE2024",
    )

    ts_b = SEAL_CUTOFF_NS + np.arange(n_b, dtype=np.int64) * w2.NS_PER_DAY
    feats_b1 = {k: rng.normal(0.0, 1.0, size=n_b) for k in feats_a}
    feats_b2 = {
        "w2_keep_1": np.full(n_b, 1.0),
        "w2_dup_1": rng.normal(0.0, 100.0, size=n_b),
        "w2_keep_2": np.full(n_b, np.nan),
        "w2_const": rng.normal(0.0, 50.0, size=n_b),
        "w2_allnan": rng.normal(0.0, 50.0, size=n_b),
    }
    tb1 = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array(ts_b, type=pa.int64())},
        features=feats_b1,
        data_mode="MODE_B_2024PLUS",
    )
    tb2 = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array(ts_b, type=pa.int64())},
        features=feats_b2,
        data_mode="MODE_B_2024PLUS",
    )

    _, out_b1, rep1 = w2.run_wave2_mode_a_anti_noise_gate(ta, tb1, table_name="t1")
    _, out_b2, rep2 = w2.run_wave2_mode_a_anti_noise_gate(ta, tb2, table_name="t2")
    assert rep1["kept_features"] == rep2["kept_features"], "Mode B influenced feature selection!"
    assert rep1["dropped_reasons"] == rep2["dropped_reasons"], "Mode B influenced drop reasons!"
    assert "w2_keep_1" in rep1["kept_features"] and "w2_dup_1" not in rep1["kept_features"], (
        "Collinear duplicate was not dropped"
    )
    assert "w2_const" not in rep1["kept_features"] and "w2_allnan" not in rep1["kept_features"], (
        "Zero-var or all-NaN feature was not dropped"
    )
    assert out_b1.schema.names == out_b2.schema.names, "Mode B schemas diverged"
    _assert_bijective_era(out_b1, "gate_b1")
    _assert_bijective_era(out_b2, "gate_b2")


@settings(derandomize=True, database=None, max_examples=30)
@given(
    bad_url=st.sampled_from(
        [
            "http://www.federalreserve.gov/data.csv",
            "file:///etc/passwd",
            "ftp://cdn.cboe.com/vix.csv",
            "https://127.0.0.1/secret",
            "https://localhost/secret",
            "https://169.254.169.254/latest/meta-data/",
            "https://evil.example.com/payload.csv",
            "https://bucket.s3.amazonaws.com/pwn.csv",
            "https://d1234.cloudfront.net/pwn.csv",
            "https://evil.hf.co/pwn.csv",
            "https://cdn.cboe.com:8443/vix.csv",
            "-K /etc/passwd",
            "https://cdn.cboe.com/api/vix.csv\n--output=/tmp/pwn",
            "https://cdn.cboe.com/api/vix.csv --next",
            "https://user:pass@cdn.cboe.com/vix.csv",
        ]
    )
)
def test_prop_15_hardened_curl_argv_rejects_injection_ssrf_and_wildcards(bad_url: str) -> None:
    """Hardened single-hop ``curl`` argv rejects non-HTTPS, wildcards, bad ports & SSRF."""
    with pytest.raises(ValueError, match="Unsafe or disallowed harvest URL"):
        w2.build_hardened_curl_argv(
            "/usr/bin/curl", bad_url, Path("/tmp/out.dat"), allow_redirect_hosts=True
        )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    offset=st.floats(min_value=1e6, max_value=1e9, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=1e-3, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_16_dyadic_fp64_variance_shift_invariance(
    offset: float, scale: float, seed: int
) -> None:
    """Dyadic shifted-anchor FP64 std resists catastrophic cancellation under huge offsets."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, scale, size=45)
    shifted = base + offset
    base_quant = shifted - offset
    s_base = w2.causal_rolling_std(base, 21)
    s_quant = w2.causal_rolling_std(base_quant, 21)
    s_shift = w2.causal_rolling_std(shifted, 21)
    fin = np.isfinite(s_base)
    assert bool(np.any(fin)), "Expected finite rolling std values"
    assert np.allclose(s_shift[fin], s_quant[fin], rtol=1e-10, atol=1e-12), (
        "Catastrophic cancellation inside dyadic rolling std"
    )
    assert np.allclose(s_shift[fin], s_base[fin], rtol=5e-4, atol=1e-6), (
        "Excessive drift vs unshifted rolling std"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=15, max_value=60),
)
def test_prop_17_fixed_k_liquid_core_scale_invariance(seed: int, n: int) -> None:
    """Adding tiny illiquid microcaps below rank K leaves top-K fixed-core HHI unchanged."""
    rng = np.random.default_rng(seed)
    k = 10
    dvol_core = rng.uniform(1e8, 1e9, size=(3, n))
    ret_core = rng.normal(0.0, 0.02, size=(3, n))
    dvol_tiny = rng.uniform(1e2, 1e4, size=(3, 50))
    ret_tiny = rng.normal(0.0, 0.08, size=(3, 50))
    dvol_aug = np.concatenate([dvol_core, dvol_tiny], axis=1)
    ret_aug = np.concatenate([ret_core, ret_tiny], axis=1)

    hhi1, top5_1, _ = w2.compute_fixed_k_core_breadth(ret_core, dvol_core, k=k, top_m=5)
    hhi2, top5_2, _ = w2.compute_fixed_k_core_breadth(ret_aug, dvol_aug, k=k, top_m=5)
    assert np.allclose(hhi1[1:], hhi2[1:], rtol=0.0, atol=0.0, equal_nan=True), (
        "Fixed-K core HHI shifted when adding illiquid tail stocks"
    )
    assert np.allclose(top5_1[1:], top5_2[1:], rtol=0.0, atol=0.0, equal_nan=True), (
        "Fixed-K top-M share shifted when adding illiquid tail stocks"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    stale_gap=st.integers(min_value=31, max_value=2000),
    fresh_gap=st.integers(min_value=0, max_value=30),
)
def test_prop_18_tedrate_staleness_expiry_boundary(stale_gap: int, fresh_gap: int) -> None:
    """Discontinued series like TEDRATE stay active within <=30d and expire to NaN/-1 after >30d."""
    last_ns = 1_643_034_600 * 1_000_000_000  # 2022-01-24T14:30:00Z
    grid = np.array(
        [last_ns + fresh_gap * w2.NS_PER_DAY, last_ns + stale_gap * w2.NS_PER_DAY],
        dtype=np.int64,
    )
    vals, era, _ = w2.pit_asof_align_fp64(
        grid,
        np.array([last_ns], dtype=np.int64),
        np.array([0.15], dtype=np.float64),
        max_staleness_days=30,
    )
    assert math.isfinite(float(vals[0])) and int(era[0]) in (0, 1), (
        "Fresh value erroneously expired"
    )
    assert math.isnan(float(vals[1])) and int(era[1]) == -1, "Stale value failed to expire"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=20_000),
    exp_pow=st.sampled_from([-200, -100, -15, 0, 15, 100, 180, 290]),
)
def test_prop_19_dyadic_fp64_extreme_scale_homogeneity(seed: int, exp_pow: int) -> None:
    """Scale-invariant rolling stats stay finite and exact across 10^-200 .. 10^+290."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.05, 1.0, size=55)
    scale = 10.0**exp_pow
    scaled = base * scale

    for label, fn in (
        ("zscore", lambda a: w2.causal_rolling_zscore(a, 21)),
        ("skew", lambda a: w2.causal_rolling_skew(a, 21)),
        ("sharpe", lambda a: w2.causal_rolling_sharpe(a, 21)),
        ("ar1", lambda a: w2.causal_rolling_ar1(a, 21)),
        ("vr5", lambda a: w2.causal_variance_ratio(a, 5, 30)),
        ("rs_hurst", lambda a: w2.causal_rs_hurst(a, 35)),
    ):
        r0 = fn(base)
        rs = fn(scaled)
        assert not np.any(np.isinf(rs)), f"{label}: overflowed to ±Inf at 1e{exp_pow}"
        fin = np.isfinite(r0)
        assert np.array_equal(fin, np.isfinite(rs)), f"{label}: NaN mask shifted at 1e{exp_pow}"
        if bool(np.any(fin)):
            assert np.allclose(r0[fin], rs[fin], rtol=1e-11, atol=1e-11), (
                f"{label}: lost scale invariance at 1e{exp_pow}"
            )

    sd0 = w2.causal_rolling_std(base, 21)
    sds = w2.causal_rolling_std(scaled, 21)
    assert not np.any(np.isinf(sds)), f"std overflowed at 1e{exp_pow}"
    fin_s = np.isfinite(sd0)
    assert np.allclose(sds[fin_s] / scale, sd0[fin_s], rtol=1e-12, atol=0.0), (
        f"std lost positive homogeneity at 1e{exp_pow}"
    )


@settings(derandomize=True, database=None, max_examples=25)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=15, max_value=50),
)
def test_prop_20_quarantine_isolated_dvol_spikes_zero_lookahead(seed: int, n: int) -> None:
    """Mutating future bars t+1..T NEVER alters ``quarantine_isolated_dvol_spikes`` on [:cut]."""
    rng = np.random.default_rng(seed)
    px = rng.uniform(10.0, 100.0, size=n)
    vol = rng.uniform(1e4, 1e6, size=n)
    vol[rng.random(n) < 0.2] = np.nan
    spike_t = n // 3
    vol[spike_t] = 2e10 / px[spike_t]
    adv = vol * px

    cut = spike_t + 1
    vol_m = vol.copy()
    px_m = px.copy()
    adv_m = adv.copy()
    vol_m[cut:] = 1e12
    px_m[cut:] = 500.0
    adv_m[cut:] = 5e14

    v1, a1, m1, _ = w2.quarantine_isolated_dvol_spikes(vol, px, adv, dvol_threshold_usd=5.0e9)
    v2, a2, m2, _ = w2.quarantine_isolated_dvol_spikes(vol_m, px_m, adv_m, dvol_threshold_usd=5.0e9)
    _assert_bit_equal_prefix(v1, v2, cut, "quarantine_vol_raw")
    _assert_bit_equal_prefix(a1, a2, cut, "quarantine_adv_usd")
    assert np.array_equal(m1[:cut], m2[:cut]), "Quarantine mask peeked at t+1!"


@settings(derandomize=True, database=None, max_examples=30)
@given(
    year=st.integers(min_value=1990, max_value=2030),
    lag_days=st.integers(min_value=1, max_value=60),
)
def test_prop_21_month_end_enforcement_prevents_dec_leak(year: int, lag_days: int) -> None:
    """Any ``YYYY-12-01`` period-start stamp with ``to_month_end=True`` cannot leak into YYYY."""
    dec_start = dt.date(year, 12, 1)
    dec_end_grid = np.array(
        [
            w2.date_to_utc_ns(dt.date(year, 12, 31), hour=23, minute=59),
            w2.date_to_utc_ns(dt.date(year, 12, 31) + dt.timedelta(days=lag_days), hour=12),
        ],
        dtype=np.int64,
    )
    vals, era, _ = w2._pit_align_dated_series(
        dec_end_grid,
        [dec_start],
        np.array([42.0], dtype=np.float64),
        bday_lag=0,
        cal_lag_days=lag_days,
        hour_utc=12,
        max_staleness_days=90,
        to_month_end=True,
    )
    assert math.isnan(float(vals[0])) and int(era[0]) == -1, (
        f"Dec {year} leaked into {year}-12-31 with lag={lag_days}!"
    )
    assert float(vals[1]) == 42.0 and int(era[1]) == 1, "Dec release missing on avail date"


@settings(derandomize=True, database=None, max_examples=25)
@given(
    sent=st.sampled_from([w2.INT64_MIN, w2.INT64_MIN_PLUS_1]),
    v_before=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    v_after=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_22_pit_asof_sentinels_ignored_and_explicit_nan_resets(
    sent: int, v_before: float, v_after: float
) -> None:
    """Global sentinels in ``obs_avail_ts_ns`` are ignored & explicit NaN breaks stale fill."""
    base = 1_650_000_000 * 1_000_000_000
    obs_ts = np.array(
        [sent, base, base + 2 * w2.NS_PER_DAY, base + 5 * w2.NS_PER_DAY], dtype=np.int64
    )
    obs_v = np.array([999.0, v_before, math.nan, v_after], dtype=np.float64)
    grid = np.array(
        [
            base + 1 * w2.NS_PER_DAY,
            base + 3 * w2.NS_PER_DAY,
            base + 6 * w2.NS_PER_DAY,
        ],
        dtype=np.int64,
    )
    vals, era, _ = w2.pit_asof_align_fp64(grid, obs_ts, obs_v, max_staleness_days=30)
    assert float(vals[0]) == v_before and int(era[0]) == 1, "Pre-NaN observation mismatched"
    assert math.isnan(float(vals[1])) and int(era[1]) == -1, (
        "Explicit NaN failed to mask forward-fill!"
    )
    assert float(vals[2]) == v_after and int(era[2]) == 1, "Post-NaN observation mismatched"


@settings(derandomize=True, database=None, max_examples=30)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n=st.integers(min_value=5, max_value=40),
)
def test_prop_23_combine_era_hints_propagates_stale_pit(seed: int, n: int) -> None:
    """``combine_era_hints`` yields ``-1`` if any absent, ``0`` if all stale, ``+1`` if fresh."""
    rng = np.random.default_rng(seed)
    h1 = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=n)
    h2 = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=n)
    out = w2.combine_era_hints(h1, h2)
    any_abs = (h1 == -1) | (h2 == -1)
    any_fresh = (h1 == 1) | (h2 == 1)
    expected = np.where(any_abs, -1, np.where(any_fresh, 1, 0)).astype(np.int8)
    assert np.array_equal(out, expected), "combine_era_hints failed documented freshness semantics"
    assert np.all(
        w2.combine_era_hints(np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.int8)) == 0
    ), "All-stale inputs must stay STALE_PIT (0)"
    out_any = w2.combine_era_hints_any_active(h1, h2)
    exp_any = np.where((h1 < 0) & (h2 < 0), -1, np.where(any_fresh, 1, 0)).astype(np.int8)
    assert np.array_equal(out_any, exp_any), "combine_era_hints_any_active mismatch"


@settings(derandomize=True, database=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    n_a=st.integers(min_value=45, max_value=80),
)
def test_prop_24_cross_wave_collinearity_gate_drops_w1_duplicates(seed: int, n_a: int) -> None:
    """Cross-wave W2xW1 ``|r| > 0.999`` check drops W1 clones strictly on Mode A."""
    rng = np.random.default_rng(seed)
    w1_ref = rng.normal(0.0, 1.0, size=n_a)
    indep = rng.normal(0.0, 1.0, size=n_a)
    ts_a = SEAL_CUTOFF_NS - np.arange(n_a, 0, -1, dtype=np.int64) * w2.NS_PER_DAY
    ta = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array(ts_a, type=pa.int64())},
        features={"w2_clone": w1_ref * -3.5 + 11.0, "w2_fresh": indep},
        data_mode="MODE_A_PRE2024",
    )
    ts_b = SEAL_CUTOFF_NS + np.arange(15, dtype=np.int64) * w2.NS_PER_DAY
    tb = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array(ts_b, type=pa.int64())},
        features={"w2_clone": rng.normal(size=15), "w2_fresh": rng.normal(size=15)},
        data_mode="MODE_B_2024PLUS",
    )
    _, _, rep = w2.run_wave2_mode_a_anti_noise_gate(
        ta,
        tb,
        table_name="xwave",
        ref_mode_a_aligned_vecs={"macro::VIXCLS": w1_ref},
    )
    assert "w2_clone" not in rep["kept_features"], "Cross-wave W1 clone was not dropped!"
    assert rep["dropped_reasons"]["w2_clone"].startswith("collinear_with_wave1:macro::VIXCLS:"), (
        f"Unexpected drop reason: {rep['dropped_reasons']['w2_clone']}"
    )
    assert "w2_fresh" in rep["kept_features"], "Independent feature erroneously dropped!"


@settings(max_examples=25, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=0, max_value=9999),
    n=st.integers(min_value=15, max_value=60),
    window=st.integers(min_value=2, max_value=12),
    t_cut=st.integers(min_value=1, max_value=14),
)
def test_prop_25_causal_rolling_median_and_active_median_suffix_invariance(
    seed: int, n: int, window: int, t_cut: int
) -> None:
    """Rolling median and active-bar median are exact and bit-invariant to suffix corruption."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 1e6, size=n)
    x[rng.random(n) < 0.25] = np.nan
    cut = min(t_cut, n - 2)
    x_mut = x.copy()
    x_mut[cut + 1 :] = np.where(np.arange(n - cut - 1) % 3 == 0, 1e30, np.nan)
    x_mut[-1] = -np.inf

    m_orig = w2.causal_rolling_median(x, window, min_periods=1)
    m_mut = w2.causal_rolling_median(x_mut, window, min_periods=1)
    np.testing.assert_array_equal(m_orig[: cut + 1], m_mut[: cut + 1])

    # Spot-check exact brute-force median on every bar in [0..cut]
    for t in range(cut + 1):
        seg = x[max(0, t - window + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size == 0:
            assert math.isnan(float(m_orig[t])), f"Expected NaN at t={t}, got {m_orig[t]}"
        else:
            assert float(m_orig[t]) == float(np.median(fin)), f"Median mismatch at t={t}"

    a_orig = w2._causal_rolling_active_median(x, window)
    a_mut = w2._causal_rolling_active_median(x_mut, window)
    np.testing.assert_array_equal(a_orig[: cut + 1], a_mut[: cut + 1])


@settings(max_examples=25, derandomize=True, database=None)
@given(
    seed=st.integers(min_value=0, max_value=9999),
    n=st.integers(min_value=5, max_value=60),
)
def test_prop_26_mask_to_active_parent_forbids_ghost_fresh(seed: int, n: int) -> None:
    """``_mask_to_active_parent`` enforces ``~isfinite(parent) => NaN`` with exact pass-through."""
    rng = np.random.default_rng(seed)
    parent = rng.normal(size=n)
    parent[rng.random(n) < 0.35] = np.nan
    parent[rng.random(n) < 0.1] = np.inf
    derived = rng.normal(size=n)
    masked = w2._mask_to_active_parent(derived, parent)
    p_fin = np.isfinite(parent)
    assert bool(np.all(np.isnan(masked[~p_fin]))), "Ghost finite value survived on inactive parent!"
    np.testing.assert_array_equal(masked[p_fin], derived[p_fin])
    with pytest.raises(ValueError, match="!= parent shape"):
        w2._mask_to_active_parent(derived[:-1], parent)


# ---------------------------------------------------------------------------
# 3. Deterministic Unit, Numerical, Security & Sandbox Tests
# ---------------------------------------------------------------------------


def test_build_bijective_table_fail_closed_strict_hints() -> None:
    """``build_bijective_wave2_table`` rejects invalid codes, inactive_finite & active_nonfinite."""
    meta = {"avail_ts_ns": pa.array([100, 200], type=pa.int64())}
    with pytest.raises(ValueError, match="Invalid era_i8 hint code"):
        w2.build_bijective_wave2_table(
            meta_cols=meta,
            features={"w2_a": np.array([1.0, 2.0])},
            era_hints={"w2_a": np.array([1, 99], dtype=np.int8)},
            data_mode="MODE_A_PRE2024",
            strict_hints=True,
        )
    with pytest.raises(ValueError, match="inactive_finite"):
        w2.build_bijective_wave2_table(
            meta_cols=meta,
            features={"w2_a": np.array([1.0, 2.0])},
            era_hints={"w2_a": np.array([1, -1], dtype=np.int8)},
            data_mode="MODE_A_PRE2024",
            strict_hints=True,
        )
    for bad_h in (0, 1):
        with pytest.raises(ValueError, match="active_nonfinite"):
            w2.build_bijective_wave2_table(
                meta_cols=meta,
                features={"w2_a": np.array([1.0, float("nan")])},
                era_hints={"w2_a": np.array([1, bad_h], dtype=np.int8)},
                data_mode="MODE_A_PRE2024",
                strict_hints=True,
            )


def test_hardened_curl_argv_single_hop_and_pinned_redirects() -> None:
    """Single-hop ``curl`` argv forbids ``-L``, enforces TLS1.2/size/time, pins redirect hosts."""
    argv = w2.build_hardened_curl_argv(
        "/usr/bin/curl",
        "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
        Path("/tmp/vix.csv"),
        timeout_s=30,
        max_filesize_bytes=67_108_864,
    )
    assert "-L" not in argv and "--location" not in argv, "Manual redirect loop must NOT pass -L"
    assert "--proto" in argv and "=https" in argv, "Missing --proto =https"
    assert "-g" in argv, "Missing -g (--globoff) curl glob-injection guard"
    assert "--tlsv1.2" in argv, "Missing --tlsv1.2"
    assert "--max-time" in argv and "30" in argv, "Missing --max-time 30"
    assert "--max-filesize" in argv and "67108864" in argv, "Missing --max-filesize 67108864"
    assert "--" in argv and argv[-2] == "--", "URL must immediately follow -- terminator"

    redir_url = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    with pytest.raises(ValueError, match="not allowlisted"):
        w2.validate_harvest_url(redir_url, allow_redirect_hosts=False)
    assert w2.validate_harvest_url(redir_url, allow_redirect_hosts=True) == "cdn-api.cboe.com", (
        "Pinned CBOE redirect host rejected when allow_redirect_hosts=True"
    )


def test_strict_numeric_rejects_subclasses_float16_longdouble_and_bool() -> None:
    """Float validator rejects subclasses, float16, np.longdouble, MaskedArray, bool, complex."""
    base = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(TypeError, match="plain np.ndarray"):
        w2.require_strict_numeric_1d(base.view(_FloatArraySubclass), "x")
    with pytest.raises(TypeError, match="MaskedArray is forbidden"):
        w2.require_strict_numeric_1d(np.ma.array(base), "x")
    with pytest.raises(TypeError, match="strict float32/float64 or signed int"):
        w2.require_strict_numeric_1d(np.array([1.0, 2.0], dtype=np.float16), "x")
    if np.dtype(np.longdouble) != np.dtype(np.float64):
        with pytest.raises(TypeError, match="strict float32/float64 or signed int"):
            w2.require_strict_numeric_1d(np.array([1.0, 2.0], dtype=np.longdouble), "x")
    with pytest.raises(TypeError, match="strict float32/float64 or signed int"):
        w2.require_strict_numeric_1d(np.array([True, False], dtype=np.bool_), "x")
    with pytest.raises(TypeError, match="strict float32/float64 or signed int"):
        w2.require_strict_numeric_1d(np.array([1 + 2j], dtype=np.complex128), "x")


def test_scale_safe_pearson_and_extreme_max_float_difference() -> None:
    """Dyadic helpers handle ``±1e308``, ``1e180``, ``1e-100``, and ``1e12 + 1e-4`` cleanly."""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=45)
    r_big = w2._scaled_pearson_abs(base * 1e180, base * 2e180)
    r_tiny = w2._scaled_pearson_abs(base * 1e-100, base * 3e-100)
    assert r_big is not None and math.isclose(r_big, 1.0, rel_tol=1e-12), f"got {r_big}"
    assert r_tiny is not None and math.isclose(r_tiny, 1.0, rel_tol=1e-12), f"got {r_tiny}"

    ext = np.array([-1e308, 1e308, 0.0, -5e307, 5e307], dtype=np.float64)
    sd_s, tot_e, _, _, _ = w2._dyadic_sample_std_fp64(ext)
    assert math.isfinite(sd_s) and sd_s > 0.0 and tot_e > 1000, (
        f"Dyadic std failed on ±1e308: sd_s={sd_s}, tot_e={tot_e}"
    )
    # At 1e12, IEEE-754 ulp(1e12)=1.22e-4; shifted vs (shifted - 1e12) must be exact (|r|==1.0)
    shifted_tiny = 1e12 + np.array([1e-4, 2e-4, 3e-4, 4e-4, 5e-4], dtype=np.float64)
    r_exact = w2._scaled_pearson_abs(shifted_tiny, shifted_tiny - 1e12)
    assert r_exact is not None and math.isclose(r_exact, 1.0, rel_tol=1e-12), (
        f"Cancellation in Pearson vs binary64 quantized 1e12+1e-4: {r_exact}"
    )
    shifted_ok = 1e12 + np.array([1e-2, 2e-2, 3e-2, 4e-2, 5e-2], dtype=np.float64)
    r_sh = w2._scaled_pearson_abs(shifted_ok, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert r_sh is not None and r_sh > 0.99999, f"Cancellation in Pearson at 1e12+1e-2: {r_sh}"


def test_strict_json_bounded_date_and_zip_bomb_guards(tmp_path: Path) -> None:
    """RFC-8259 JSON, bounded date parser, literal 'null' cleaner, and zip-bomb cap hold."""
    with pytest.raises(ValueError, match="Non-standard JSON constant forbidden"):
        w2.loads_strict_json('{"a": NaN}')
    with pytest.raises(ValueError, match="Non-standard JSON constant forbidden"):
        w2.loads_strict_json('{"a": Infinity}')
    with pytest.raises(ValueError, match="exceeds 100 digits"):
        w2.loads_strict_json('{"x": ' + ("9" * 5000) + "}")

    assert w2._flex_parse_date(("9" * 5000) + "/01/01") is None, "Oversized date must return None"
    assert math.isnan(w2._clean_json_num("null")), "Literal 'null' must parse to NaN"
    assert math.isnan(w2._clean_json_num("NULL")), "Literal 'NULL' must parse to NaN"

    zp = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 2048)
    with zipfile.ZipFile(zp, "r") as zf:
        with pytest.raises(ValueError, match="exceeds limit"):
            w2.safe_zip_read_bytes(zf, "big.txt", max_bytes=1024)


def test_cn_board_limit_band_and_normalize_us_ticker() -> None:
    """Board-exact CN limit bands and US dot-ticker normalization match official exchange rules."""
    assert w2.cn_board_limit_band("600519.SS", "2025-01-02") == 0.098, "Main board must be 9.8%"
    assert w2.cn_board_limit_band("002594.SZ", "2025-07-29") == 0.098, "SME board must be 9.8%"
    assert w2.cn_board_limit_band("688981.SS", "2023-06-01") == 0.198, "STAR board must be 19.8%"
    assert w2.cn_board_limit_band("300750.SZ", "2020-08-21") == 0.098, "ChiNext pre-reform 9.8%"
    assert w2.cn_board_limit_band("300750.SZ", "2020-08-24") == 0.198, "ChiNext post-reform 19.8%"
    assert w2.cn_board_limit_band("832566.BJ", "2024-05-10") == 0.298, "BSE board must be 29.8%"
    assert w2.normalize_us_ticker("BRK.B") == "BRK-B", "BRK.B must normalize to BRK-B"
    assert w2.normalize_us_ticker("BF.B") == "BF-B", "BF.B must normalize to BF-B"


def test_safe_output_path_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    """Normalized path guard rejects ``..`` escape and symlink targets."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    link = allowed / "sym.parquet"
    os.symlink(outside, link)

    with pytest.raises(ValueError, match="escapes allowed root"):
        w2.require_safe_path(allowed / ".." / "outside.txt", allowed)
    with pytest.raises(ValueError, match="Symlink forbidden"):
        w2.require_safe_path(link, allowed)
    ok_path = w2.require_safe_path(allowed / "sub" / "ok.parquet", allowed)
    assert str(ok_path).startswith(str(allowed.resolve())), "Normalized path outside allowed root"


def test_loader_rejects_missing_metadata_and_active_nonfinite() -> None:
    """``load_wave2_multimodal_overlay`` fails loudly on missing metadata or active NaN."""
    bad_meta = pa.table({"w2_a": pa.array([1.0], type=pa.float64())})
    with pytest.raises(ValueError, match="v15_feature_presence_map_json"):
        w2.load_wave2_multimodal_overlay(bad_meta)

    pmap = {"w2_a": "w2_a__era_i8"}
    bad_act = pa.table(
        {
            "w2_a": pa.array([float("nan")], type=pa.float64()),
            "w2_a__era_i8": pa.array([1], type=pa.int8()),
        },
        metadata={
            b"v15_feature_presence_map_json": json.dumps(pmap).encode("utf-8"),
            b"v15_feature_cols_json": json.dumps(["w2_a"]).encode("utf-8"),
        },
    )
    with pytest.raises(ValueError, match="Active non-finite"):
        w2.load_wave2_multimodal_overlay(bad_act)


def test_sandbox_verify_catches_all_adversarial_mutations(tmp_path: Path) -> None:
    """Fail-closed verifier catches tamper, traversal, dups, extras, NULL ts & corrupt JSON."""
    sealed = tmp_path / "sealed"
    w2_dir = sealed / "wave2_overlays"
    m_dir = w2_dir / "manifests"
    m_dir.mkdir(parents=True)
    p = w2_dir / "modeA_pre2024" / "sample.parquet"
    p.parent.mkdir(parents=True)
    tbl = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array([SEAL_CUTOFF_NS - w2.NS_PER_DAY], type=pa.int64())},
        features={"w2_demo": np.array([1.25], dtype=np.float64)},
        era_hints={"w2_demo": np.array([1], dtype=np.int8)},
        data_mode="MODE_A_PRE2024",
    )
    pq.write_table(tbl, p, compression="zstd")
    h = w2.sha256_file(p)
    base_entry = {
        "rel_path": "wave2_overlays/modeA_pre2024/sample.parquet",
        "data_mode": "MODE_A_PRE2024",
        "size_bytes": p.stat().st_size,
        "sha256": h,
        "is_symlink": False,
    }
    mp = m_dir / "test_manifest.json"
    mp.write_text(json.dumps({"entries": [base_entry]}), encoding="utf-8")

    ok_res = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert ok_res["all_ok"] is True, f"Clean sandbox failed verification: {ok_res}"

    # 1) Unmanifested extra file
    extra_f = w2_dir / "modeA_pre2024" / "rogue.txt"
    extra_f.write_text("rogue", encoding="utf-8")
    r_ex = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert r_ex["all_ok"] is False and r_ex["extra_unmanifested_files"] == 1, "Missed extra file"
    extra_f.unlink()

    # 2) Duplicate rel_path
    mp.write_text(json.dumps({"entries": [base_entry, base_entry]}), encoding="utf-8")
    r_dup = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert r_dup["all_ok"] is False and r_dup["duplicate_rel_paths"] == 1, "Missed duplicate entry"

    # 3) Path traversal ../
    trav = dict(base_entry, rel_path="../escape.parquet")
    mp.write_text(json.dumps({"entries": [base_entry, trav]}), encoding="utf-8")
    r_tr = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert r_tr["all_ok"] is False and r_tr["unsafe_paths"] == 1, "Missed ../ traversal"

    # 4) Corrupt JSON returns all_ok=False cleanly without raising
    mp.write_text("{corrupt json", encoding="utf-8")
    r_bad = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert r_bad["all_ok"] is False, "Corrupt manifest JSON did not return all_ok=False"

    # Restore clean manifest
    mp.write_text(json.dumps({"entries": [base_entry]}), encoding="utf-8")

    # 5) Inject .tmp
    tmp_f = w2_dir / "stray.tmp"
    tmp_f.write_text("bad", encoding="utf-8")
    res_tmp = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert res_tmp["all_ok"] is False and res_tmp["tmp_count"] == 1, "Failed to detect .tmp file"
    tmp_f.unlink()

    # 6) Inject symlink
    sym_f = w2_dir / "bad_link"
    os.symlink(p, sym_f)
    res_sym = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert res_sym["all_ok"] is False and res_sym["symlink_count"] == 1, "Failed to detect symlink"
    sym_f.unlink()

    # 7) NULL avail_ts_ns
    t_null = pa.table({"avail_ts_ns": pa.array([None], type=pa.int64())})
    pq.write_table(t_null, p, compression="zstd")
    null_entry = dict(base_entry, size_bytes=p.stat().st_size, sha256=w2.sha256_file(p))
    mp.write_text(json.dumps({"entries": [null_entry]}), encoding="utf-8")
    res_null = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert res_null["all_ok"] is False and res_null["null_or_sentinel_ts"] == 1, (
        "Failed to detect NULL avail_ts_ns"
    )

    # 8) Tamper bytes -> SHA mismatch without raising ArrowInvalid
    p.write_bytes(p.read_bytes() + b"X")
    res_sha = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert res_sha["all_ok"] is False and res_sha["sha_mismatches"] == 1, "Failed to detect tamper"


def test_verify_all_wave2_handles_truncated_mode_a_parquet(tmp_path: Path) -> None:
    """``verify_all_wave2`` returns ``all_ok=False`` cleanly on truncated Mode A parquet."""
    sealed = tmp_path / "sealed"
    ma_dir = sealed / "wave2_overlays" / "modeA_pre2024"
    ma_dir.mkdir(parents=True)
    (ma_dir / "w2_truncated_demo.parquet").write_bytes(b"PAR1\x00trunc")
    res = w2.verify_all_wave2(sealed_root=sealed)
    assert res["all_ok"] is False, "Truncated Mode A parquet must fail verify_all_wave2"
    assert res["schema_read_ok"] is False, "Expected schema_read_ok=False on truncated parquet"


# ---------------------------------------------------------------------------
# 4. Live Sealed Wave-2 Integrity & Pass-2 Audit-Closure Regressions
# ---------------------------------------------------------------------------


def test_live_sealed_wave2_overlays_and_manifests_integrity() -> None:
    """Verify full materialized Wave-2 overlays on disk (SHA-256, 0 leak, 0 active non-finite)."""
    sealed = w2.DEFAULT_SEALED_ROOT
    w2_dir = sealed / "wave2_overlays"
    m1 = w2_dir / "manifests" / w2.DS1_WAVE2_MANIFEST_NAME
    m2 = w2_dir / "manifests" / w2.DS2_WAVE2_MANIFEST_NAME
    assert m1.exists() and m2.exists(), "Wave-2 unified DS1/DS2 manifests must be materialized"

    res = w2.verify_all_wave2(sealed_root=sealed)
    assert res["all_ok"] is True, f"Wave-2 verification failed: {json.dumps(res, indent=2)}"
    assert res["original_ds1_sha256_preserved"] is True, "Original DS1 manifest mutated!"
    assert res["original_ds2_sha256_preserved"] is True, "Original DS2 manifest mutated!"
    assert res["total_active_nonfinite"] == 0, "Active non-finite cell in Wave-2 overlay!"
    assert res["total_inactive_finite"] == 0, "Inactive finite cell in Wave-2 overlay!"
    assert res["symlink_count"] == 0, "Symlink found under wave2_overlays/"
    assert res["tmp_count"] == 0, "Lingering .tmp file under wave2_overlays/"
    assert res["mode_a_leaks"] == 0, "Mode A temporal leak detected!"
    assert res["mode_b_leaks"] == 0, "Mode B temporal leak detected!"
    assert res["overlap_with_existing_330"] == 0, "Feature name collision with existing 330!"
    assert res["distinct_new_wave2_features"] >= 300, (
        f"Expected >= 300 distinct new Wave-2 features, got {res['distinct_new_wave2_features']}"
    )
    assert res["net_new_bytes"] <= w2.MAX_WAVE2_NET_BYTES, (
        f"Exceeded 4.0 GiB disk budget: {res['net_new_bytes']}"
    )


def test_live_sealed_pass2_audit_closure_regressions() -> None:
    """Verify live closure of EVERY P0/P1/P2 defect reported in hostile audits #2658 & #2659."""
    w2_dir = w2.DEFAULT_SEALED_ROOT / "wave2_overlays"
    ma_dir = w2_dir / "modeA_pre2024"
    mb_dir = w2_dir / "modeB_2024plus"
    rep_dir = w2_dir / "repairs"

    # 1) P0-1 (#2658/#2659): Zero Dec/Q4 2023 CN NBS prints leaked into Mode A
    cn_a = pq.read_table(ma_dir / "w2_cn_ashare_physics_macro.parquet")
    cn_dates = [str(d) for d in cn_a["session_date"].to_pylist()]
    idx_231229 = cn_dates.index("2023-12-29")
    if "w2_cn_nbs_pmi_mfg" in cn_a.schema.names:
        # Official NBS Mfg PMI: Nov 2023 = 49.4, Dec 2023 = 49.0 (must NOT see 49.0 on 2023-12-29!)
        pmi_last = float(cn_a["w2_cn_nbs_pmi_mfg"][idx_231229].as_py())
        assert not math.isclose(pmi_last, 49.0, abs_tol=1e-6), (
            f"Dec 2023 CN PMI (49.0) leaked into 2023-12-29 Mode A: {pmi_last}"
        )
    if "w2_cn_nbs_gdp_yoy" in cn_a.schema.names:
        # Post-census NBS em_nbs_gdp.parquet carries SUM_SAME=5.4 for both Q1-Q3 and Q1-Q4 2023;
        # verify exact PIT arrival via era_i8: stale (0) on 2023-12-29, fresh (+1) on 2024-01-25!
        gdp_era_last = int(cn_a["w2_cn_nbs_gdp_yoy__era_i8"][idx_231229].as_py())
        assert gdp_era_last == 0, (
            f"Expected stale Q1-Q3 GDP carry (era_i8==0) on 2023-12-29, got {gdp_era_last}"
        )
        cn_b_chk = pq.read_table(
            mb_dir / "w2_cn_ashare_physics_macro.parquet",
            columns=["session_date", "w2_cn_nbs_gdp_yoy__era_i8"],
        )
        cn_b_dates = [str(d) for d in cn_b_chk["session_date"].to_pylist()]
        idx_240125 = cn_b_dates.index("2024-01-25")
        assert int(cn_b_chk["w2_cn_nbs_gdp_yoy__era_i8"][idx_240125].as_py()) == 1, (
            "Q1-Q4 2023 CN GDP must arrive fresh (+1) on 2024-01-25 in Mode B!"
        )

    # 2) P0-2: FOMC emergency unscheduled meeting zero leak on 2008-10-06 (surprise cut 2008-10-07)
    us_a = pq.read_table(ma_dir / "w2_us_equity_physics_intraday.parquet")
    us_b = pq.read_table(mb_dir / "w2_us_equity_physics_intraday.parquet")
    us_ad = [str(d) for d in us_a["session_date"].to_pylist()]
    us_bd = [str(d) for d in us_b["session_date"].to_pylist()]
    idx_081006 = us_ad.index("2008-10-06")
    drift_val = float(us_a["w2_fomc_pre_drift_flag"][idx_081006].as_py())
    assert drift_val != 1.0, f"Emergency FOMC 2008-10-07 leaked to 2008-10-06: {drift_val}"

    # 3) P1-1: SEC 8-K UTC grouping + after_market/pre_market + Earnings Calls 10-char date
    s8_tot = us_a["w2_sec8k_total_log"].to_numpy(zero_copy_only=False).astype(np.float64)
    assert float(np.nanmedian(s8_tot)) > 5.0, (
        f"SEC 8-K median log count collapsed (expected >5.0): {np.nanmedian(s8_tot)}"
    )
    s8_ah = us_a["w2_sec8k_afterhours_share"].to_numpy(zero_copy_only=False).astype(np.float64)
    assert float(np.nanmean(s8_ah)) > 0.10, (
        f"SEC 8-K afterhours share broken (expected >0.10): {np.nanmean(s8_ah)}"
    )
    ec_cnt = us_a["w2_ecall_count_log"].to_numpy(zero_copy_only=False).astype(np.float64)
    assert float(np.nanmax(ec_cnt)) > 3.0, (
        f"Earnings call daily grouping broken (max log <= 3.0): {np.nanmax(ec_cnt)}"
    )

    # 4) P1-4: OAP 212 positive fraction without bogus /100.0
    fac_a = pq.read_table(ma_dir / "w2_academic_factors_1926_2026.parquet")
    oap_pos = fac_a["w2_oap212_d_ls_pos"].to_numpy(zero_copy_only=False).astype(np.float64)
    oap_mu = float(np.nanmean(oap_pos))
    assert 0.40 < oap_mu < 0.70, f"w2_oap212_d_ls_pos mean out of (0.4, 0.7): {oap_mu}"

    # 5) P1-5 & P2-6 & SOMA: TGA active in Mode B, BKEVEN5F05 & SOMA active
    mac_a = pq.read_table(ma_dir / "w2_macro_curves_stress_policy.parquet")
    mac_b = pq.read_table(mb_dir / "w2_macro_curves_stress_policy.parquet")
    assert (
        int(np.sum(np.isfinite(mac_b["w2_gsw_sveny10"].to_numpy(zero_copy_only=False))))
        == mac_b.num_rows
    ), "GSW SVENY10 must cover 100% of Mode B without cliffing!"
    assert (
        int(np.sum(np.isfinite(mac_b["w2_tga_balance_bn"].to_numpy(zero_copy_only=False))))
        == mac_b.num_rows
    ), "TGA balance must cover 100% of Mode B!"
    tga_b = mac_b["w2_tga_balance_bn"].to_numpy(zero_copy_only=False).astype(np.float64)
    assert int(np.sum(np.isfinite(tga_b))) > 200, (
        f"TGA Mode B missing/null: only {int(np.sum(np.isfinite(tga_b)))} finite rows"
    )
    assert "w2_tips_bkeven5f05" in mac_a.schema.names, "BKEVEN5F05 missing from Overlay 1"
    assert "w2_soma_total_tn" in mac_a.schema.names, "NY Fed SOMA missing from Overlay 1"

    # 6) BRK-A/B post-2018 backfill: 0 OHLC inversions + 19-session ADV warm-start
    brk_bf = pq.read_table(rep_dir / "us_panel_brk_post2018_backfill_modeA.parquet").to_pandas()
    hi_ok = brk_bf["high_adj"] >= np.maximum(brk_bf["open_adj"], brk_bf["close_adj"])
    lo_ok = brk_bf["low_adj"] <= np.minimum(brk_bf["open_adj"], brk_bf["close_adj"])
    assert bool(hi_ok.all() and lo_ok.all()), "OHLC inversion remains in BRK post-2018 backfill!"
    assert int(brk_bf["adv_seed_obs"].min()) == 20, (
        f"BRK ADV warm-start expected 20 obs from day 1, got min={brk_bf['adv_seed_obs'].min()}"
    )

    # 7) Repaired BRK-A fed into core500 HHI on 2010-02-12 + SP500 2025-01-02 split seam fixed
    hhi_2010 = float(us_a["w2_us_core500_hhi"][us_ad.index("2010-02-12")].as_py())
    assert hhi_2010 < 0.10, f"Unrepaired BRK-A bloated 2010-02-12 core500 HHI: {hhi_2010}"
    std_250102 = float(us_b["w2_us_core500_cs_std"][us_bd.index("2025-01-02")].as_py())
    assert std_250102 < 0.03, f"Unreconciled 2025-01-02 SP500 splits inflated std: {std_250102}"

    # 8) Dot ticker normalization & survivorship caveat in SP500 Mode B + BYD split in CN Mode B
    sp_t = pq.read_table(rep_dir / "us_modeB_sp500_2024_2025_clean.parquet")
    sp_tks = set(sp_t["ticker"].to_pylist())
    assert "BRK-B" in sp_tks and "BRK.B" not in sp_tks, "BRK.B was not normalized to BRK-B"
    assert "BF-B" in sp_tks and "BF.B" not in sp_tks, "BF.B was not normalized to BF-B"
    assert (sp_t.schema.metadata or {}).get(b"survivorship_caveat") == b"SP500_CONSTITUENTS_MIT_HF"

    cn_mb = pq.read_table(rep_dir / "cn_modeB_daily_2024_2026_clean.parquet").to_pandas()
    byd = cn_mb[(cn_mb["ticker"] == "002594.SZ") & (cn_mb["session_date"] == "2025-07-29")]
    assert len(byd) == 1, "Expected BYD 002594.SZ on 2025-07-29"
    assert float(byd["split_factor_causal"].iloc[0]) < 0.40, "BYD 3:1 split factor not detected"
    assert abs(float(byd["ret_close_causal_reconciled"].iloc[0])) < 0.15, (
        "BYD 3:1 split return not causally reconciled"
    )

    # 9) P1-7: Intraday 1m close_window sentinel masking on US & CN
    for d_bad in ("1996-01-08", "2022-09-30", "2023-03-10", "2023-03-13"):
        gi = us_ad.index(d_bad)
        assert math.isnan(float(us_a["w2_us_1m_vwap_close_sp"][gi].as_py())), (
            f"US {d_bad} close_window sentinel leaked into w2_us_1m_vwap_close_sp"
        )
    cn_b = pq.read_table(mb_dir / "w2_cn_ashare_physics_macro.parquet")
    cn_bd = [str(d) for d in cn_b["session_date"].to_pylist()]
    gi_cn = cn_bd.index("2026-08-07")
    assert math.isnan(float(cn_b["w2_cn_1m_vwap_close_sp"][gi_cn].as_py())), (
        "CN 2026-08-07 close_window sentinel leaked into w2_cn_1m_vwap_close_sp"
    )

    # 10) W2A-P1-01: EDT 12:00Z prior-close alignment — SVB 2023-03-13 sees Fri 2023-03-10 VIX=24.80
    vix_parsed = w2._read_cboe_csv(w2_dir / "raw_harvest/cboe/VIX_History.csv")["close"]
    svb_grid = np.array(
        [w2.date_to_utc_ns(dt.date(2023, 3, 13), hour=13, minute=30)], dtype=np.int64
    )
    svb_v, svb_e, _ = w2._pit_align_dated_series(
        svb_grid, vix_parsed[0], vix_parsed[1], bday_lag=1, hour_utc=12, max_staleness_days=15
    )
    assert math.isclose(float(svb_v[0]), 24.80, abs_tol=1e-6) and int(svb_e[0]) == 1, (
        f"SVB 2023-03-13 VIX expected 24.80 (fresh T-1), got {svb_v[0]} (era={svb_e[0]})"
    )

    # 11) P1-8 dedicated live Shiller & Gold unfreeze overlay active in Mode B
    sg_b = pq.read_table(rep_dir / "macro_shiller_gold_live_repaired_modeB.parquet")
    ecy_b = sg_b["rep_excess_cape_yield_official_pct"].to_numpy(zero_copy_only=False)
    au_b = sg_b["rep_gold_usd_oz_monthly_live"].to_numpy(zero_copy_only=False)
    assert int(np.sum(np.isfinite(ecy_b))) >= 400, (
        f"Live Shiller ECY Mode B repair too sparse: {int(np.sum(np.isfinite(ecy_b)))}"
    )
    assert int(np.sum(np.isfinite(au_b))) == sg_b.num_rows, (
        "Live Gold replacement must cover 100% of Mode B"
    )

    # 12) Crypto caveat metadata & fixed BTC+ETH funding rate continuity
    cry_a = pq.read_table(ma_dir / "w2_crypto_derivs_onchain_physics.parquet")
    assert (cry_a.schema.metadata or {}).get(
        b"crypto_core_universe_caveat"
    ) == b"BINANCE_CORE_20_SYMBOLS_HINDSIGHT_LIQUID_CORE", "Missing crypto caveat metadata"
    assert "w2_cry_btc_eth_fr_ann_mean" in cry_a.schema.names, "Missing fixed BTC+ETH funding"

    # 13) Complete repair ledger coverage (FEP 4, BRK-A div100 x4, BRK backfill x6, CN FX, TEDRATE)
    led = pq.read_table(rep_dir / "wave2_repair_ledger.parquet", columns=["defect_id"])
    counts: dict[str, int] = {}
    for did in led["defect_id"].to_pylist():
        counts[str(did)] = counts.get(str(did), 0) + 1
    assert counts.get("P0-2", 0) >= 4, f"Incomplete P0-2 ledger: {counts.get('P0-2', 0)}"
    assert counts.get("P0-3a", 0) >= 13_648, f"Incomplete P0-3a ledger: {counts.get('P0-3a', 0)}"
    assert counts.get("P0-3b", 0) >= 17_298, f"Incomplete P0-3b ledger: {counts.get('P0-3b', 0)}"
    assert counts.get("P0-3b-ohlc", 0) == 3, (
        f"Expected 3 OHLC clamps, got {counts.get('P0-3b-ohlc', 0)}"
    )
    assert counts.get("P0-4", 0) == 1, (
        f"Expected exact 1 CRRS seam row, got {counts.get('P0-4', 0)}"
    )
    assert counts.get("P1-5", 0) == 5_816, f"Incomplete P1-5 ledger: {counts.get('P1-5', 0)}"
    assert counts.get("P1-10", 0) == 1_201, f"Incomplete P1-10 ledger: {counts.get('P1-10', 0)}"
    assert us_b.num_rows == 499, f"Expected 499 US Mode B sessions (2024-2025), got {us_b.num_rows}"
    cry_b = pq.read_table(mb_dir / "w2_crypto_derivs_onchain_physics.parquet")
    assert cry_b.num_rows >= 1070, f"Expected >=1070 CRYPTO Mode B sessions, got {cry_b.num_rows}"

    # 14) Zero Wave-2 x Wave-1 collinear pairs > 0.999 verified via gate metadata
    gate = w2.loads_strict_json(
        (ma_dir / "w2_anti_noise_redundancy_gate_modeA.json").read_text(encoding="utf-8")
    )
    assert gate["schema_version"] == w2.WAVE2_SCHEMA_VERSION, "Stale Pass-1 gate JSON!"
    for tname, trep in gate["tables"].items():
        assert int(trep["w1_ref_features_checked"]) >= 140, (
            f"{tname}: cross-wave W1 reference check did not execute!"
        )


def test_live_sealed_pass3_audit_closure_regressions() -> None:
    """Verify live closure of EVERY P0/P1/P2 finding from Pass-2 hostile audits #2696 & #2705."""
    sealed = w2.DEFAULT_SEALED_ROOT
    w2_dir = sealed / "wave2_overlays"
    ma_dir = w2_dir / "modeA_pre2024"
    mb_dir = w2_dir / "modeB_2024plus"
    rep_dir = w2_dir / "repairs"
    raw_dir = w2_dir / "raw_harvest"

    # 1) W2A2-P0-01: ChFinAnn uses true CNINFO disclosure date in doc_id (2009-01-05..2018-12-29)
    cn_a = pq.read_table(ma_dir / "w2_cn_ashare_physics_macro.parquet")
    cn_ad = [str(d) for d in cn_a["session_date"].to_pylist()]
    chf_v = cn_a["w2_cn_chfinann_ev_log"].to_numpy(zero_copy_only=False).astype(np.float64)
    chf_dates = [cn_ad[i] for i in np.where(np.isfinite(chf_v))[0].tolist()]
    assert len(chf_dates) > 1000, f"w2_cn_chfinann_ev_log unexpectedly sparse: {len(chf_dates)}"
    assert chf_dates[0] >= "2009-01-05", f"Pre-2009 ChFinAnn body-date leak: {chf_dates[0]}"
    assert chf_dates[-1] <= "2019-02-01", f"Post-2018 bogus ChFinAnn plateau: {chf_dates[-1]}"

    # Cross-pack W2xW2 reference checks execute on ALL packs (incl. session_date packs 4/5/6)
    gate = w2.loads_strict_json(
        (ma_dir / "w2_anti_noise_redundancy_gate_modeA.json").read_text(encoding="utf-8")
    )
    assert int(gate["tables"]["w2_cn_ashare_physics_macro"]["w1_ref_features_checked"]) > 600, (
        "Cross-pack W2xW2 reference alignment did not include prior macro/vol/factor/US packs!"
    )

    # 2) W2A2-P0-02: Publication-schedule batch lags (GSW/TIPS 7 bdays; KF/AQR 75 cal days!)
    mac_a = pq.read_table(ma_dir / "w2_macro_curves_stress_policy.parquet")
    mac_b = pq.read_table(mb_dir / "w2_macro_curves_stress_policy.parquet")
    assert (
        int(np.sum(np.isfinite(mac_b["w2_gsw_sveny10"].to_numpy(zero_copy_only=False))))
        == mac_b.num_rows
    ), "GSW SVENY10 must cover 100% of Mode B without cliffing!"
    assert (
        int(np.sum(np.isfinite(mac_b["w2_tga_balance_bn"].to_numpy(zero_copy_only=False))))
        == mac_b.num_rows
    ), "TGA balance must cover 100% of Mode B!"
    mac_ad = [str(d) for d in mac_a["decision_date"].to_pylist()]
    gsw_raw = w2._read_fed_nss_csv(raw_dir / "macro/feds200628.csv", ["SVENY10"])["SVENY10"]
    gsw_map = dict(zip(gsw_raw[0], gsw_raw[1].tolist(), strict=True))
    gsw_231229 = float(mac_a["w2_gsw_sveny10"][mac_ad.index("2023-12-29")].as_py())
    for leaked_d in (
        dt.date(2023, 12, 22),
        dt.date(2023, 12, 26),
        dt.date(2023, 12, 27),
        dt.date(2023, 12, 28),
    ):
        if leaked_d in gsw_map:
            assert not math.isclose(gsw_231229, gsw_map[leaked_d], abs_tol=1e-9), (
                f"GSW {leaked_d} leaked into 2023-12-29 Mode A: {gsw_231229}"
            )
    fac_a = pq.read_table(ma_dir / "w2_academic_factors_1926_2026.parquet")
    fac_b = pq.read_table(mb_dir / "w2_academic_factors_1926_2026.parquet")
    assert fac_b.num_rows == 736, f"Expected 736 Mode B macro rows, got {fac_b.num_rows}"
    for col in ("w2_kf_mktrf_ret1d", "w2_aqr_bab_usa_ret1d", "w2_kf_m_beta_hml_1m"):
        vb = fac_b[col].to_numpy(zero_copy_only=False).astype(np.float64)
        assert int(np.sum(np.isfinite(vb))) == fac_b.num_rows, (
            f"{col} cliffed in Mode B: {int(np.sum(np.isfinite(vb)))}/{fac_b.num_rows}"
        )
    kf_raw = w2._parse_ken_french_zip(
        raw_dir / "ken_french/F-F_Research_Data_Factors_daily_CSV.zip"
    )["Mkt-RF"]
    kf_map = dict(zip(kf_raw[0], kf_raw[1].tolist(), strict=True))
    kf_231229 = float(fac_a["w2_kf_mktrf_ret1d"][-1].as_py())
    expected_kf = kf_map[dt.date(2023, 10, 13)]
    assert math.isclose(kf_231229, expected_kf, abs_tol=1e-12), (
        f"Expected 75d-lagged KF 2023-10-13 ({expected_kf}) on 2023-12-29, got {kf_231229}"
    )

    # 3) W2A2-P0-03 / W2A2-P1-01: Exhaustive 0 bit-mismatch rollback on ALL P0-3b rows (x8 fields!)
    us_p = sealed / "dataset_v14_complete/panels/US"
    mm = {
        fn: np.load(us_p / f"{fn}.npy", mmap_mode="r")
        for fn in (
            "open_adj",
            "high_adj",
            "low_adj",
            "close_adj",
            "vol_raw",
            "vol_adj",
            "dollar_vol_raw",
            "adv_usd",
        )
    }
    led_df = pq.read_table(rep_dir / "wave2_repair_ledger.parquet").to_pandas()
    p03b = led_df[led_df["defect_id"] == "P0-3b"]
    assert len(p03b) == 2883 * 8, f"Expected 23,064 P0-3b rows (2,883 x 8), got {len(p03b)}"
    mismatches = 0
    for fn, grp in p03b.groupby("field"):
        r_idx = grp["row_idx"].to_numpy(dtype=np.int64)
        c_idx = grp["col_idx"].to_numpy(dtype=np.int64)
        raw_vals = np.asarray(mm[str(fn)][r_idx, c_idx], dtype=np.float64)
        raw_bits = np.array([w2._f64_to_u64_bits(float(v)) for v in raw_vals], dtype=np.uint64)
        led_bits = grp["old_u64_bits"].to_numpy(dtype=np.uint64)
        mismatches += int(np.sum(raw_bits != led_bits))
    assert mismatches == 0, f"Found {mismatches} P0-3b IEEE-754 rollback bit mismatches!"

    # 4) W2A2-P1-01/02: PhilFed RTDSM within-vintage 1-yr change (0 NIPA rebasing spikes!)
    rgdp = mac_a["w2_rtdsm_routputqvqd_rt_chg"].to_numpy(zero_copy_only=False).astype(np.float64)
    assert float(np.nanmax(np.abs(rgdp))) < 0.25, (
        f"Cross-vintage NIPA rebasing spike survived in routputqvqd: {np.nanmax(np.abs(rgdp))}"
    )
    pq_last = float(mac_a["w2_rtdsm_pqvqd_rt_chg"][mac_ad.index("2023-12-29")].as_py())
    assert pq_last > 0.01, f"Expected positive Q3 2023 GDP deflator YoY, got {pq_last}"

    # 5) W2A2-P1-03: Treasury TGA 2021-10..2022-04 hole closed + no bogus +544.3B chg21d_bn
    i_t0 = mac_ad.index("2021-10-19")
    i_t1 = mac_ad.index("2022-04-19")
    tga_slice = (
        mac_a["w2_tga_balance_bn"]
        .to_numpy(zero_copy_only=False)
        .astype(np.float64)[i_t0 : i_t1 + 1]
    )
    assert int(np.sum(~np.isfinite(tga_slice))) == 0, (
        f"TGA 2021-10..2022-04 hole still has {int(np.sum(~np.isfinite(tga_slice)))} NaNs!"
    )
    tga_chg_0420 = float(mac_a["w2_tga_chg21d_bn"][mac_ad.index("2022-04-20")].as_py())
    assert abs(tga_chg_0420) < 300.0, f"Bogus TGA 7.5m chg21d_bn survived: {tga_chg_0420}"

    # 6) W2A2-P1-04 & P2-03: FEP 2011-05-03 ADV bleed + BRK-B P0-3c 9 bars + BRK-A median ADV
    fep_b = led_df[
        (led_df["defect_id"] == "P0-2-adv-bleed") & (led_df["session_date"] == "2011-05-03")
    ]
    assert len(fep_b) == 1, f"Missing FEP 2011-05-03 P0-2-adv-bleed ledger row: {len(fep_b)}"
    assert math.isclose(float(fep_b["new_f64"].iloc[0]), 29557.44, rel_tol=1e-3), (
        f"Unexpected FEP 2011-05-03 fixed ADV: {fep_b['new_f64'].iloc[0]}"
    )
    brkb_q = led_df[(led_df["defect_id"] == "P0-3c") & (led_df["field"] == "vol_raw")]
    assert len(brkb_q) == 9, f"Expected exact 9 quarantined BRK-B Feb-2010 bars, got {len(brkb_q)}"
    assert "2010-02-12" not in set(brkb_q["session_date"].tolist()), (
        "Genuine 2010-02-12 BRK-B S&P 500 inclusion bar must NOT be quarantined!"
    )
    us_a = pq.read_table(ma_dir / "w2_us_equity_physics_intraday.parquet")
    max_hhi = float(np.nanmax(us_a["w2_us_core500_hhi"].to_numpy(zero_copy_only=False)))
    assert max_hhi < 0.15, f"BRK-B Feb-2010 HHI distortion survived: max={max_hhi}"
    ba_0822 = led_df[
        (led_df["defect_id"] == "P0-3a-adv-bleed") & (led_df["session_date"] == "2013-08-22")
    ]
    if len(ba_0822) == 1:
        ba_v = float(ba_0822["new_f64"].iloc[0])
        assert 45e6 < ba_v < 60e6, f"BRK-A 2013-08-22 median ADV out of smooth range: {ba_v}"

    # 7) W2A2-P1-02 / P2-01: CN Mode B 42 splits (3 delistings preserved) & US Mode B DOC 2024-03-04
    cn_mb = pq.read_table(rep_dir / "cn_modeB_daily_2024_2026_clean.parquet").to_pandas()
    cn_splits = cn_mb[cn_mb["split_factor_causal"] != 1.0]
    assert len(cn_splits) == 42, f"Expected exact 42 CN Mode B splits, got {len(cn_splits)}"
    tr_row = cn_mb[(cn_mb["ticker"] == "688036.SS") & (cn_mb["session_date"] == "2024-06-07")]
    assert float(tr_row["split_factor_causal"].iloc[0]) < 0.72, "688036.SS 10转4 split missed!"
    for d_tk, d_dt in (
        ("600190.SS", "2025-06-30"),
        ("600200.SS", "2025-12-09"),
        ("600804.SS", "2025-06-10"),
    ):
        dr = cn_mb[(cn_mb["ticker"] == d_tk) & (cn_mb["session_date"] == d_dt)]
        assert len(dr) == 1 and float(dr["split_factor_causal"].iloc[0]) == 1.0, (
            f"Real CN delisting crash {d_tk} {d_dt} erroneously erased as split!"
        )
    sp_mb = pq.read_table(rep_dir / "us_modeB_sp500_2024_2025_clean.parquet").to_pandas()
    sp_splits = sp_mb[sp_mb["split_seam_factor_causal"] != 1.0]
    assert len(sp_splits) == 6, f"Expected exact 6 US Mode B seams (5+DOC), got {len(sp_splits)}"
    doc_r = sp_mb[(sp_mb["ticker"] == "DOC") & (sp_mb["session_date"] == "2024-03-04")]
    assert len(doc_r) == 1 and float(doc_r["split_seam_factor_causal"].iloc[0]) > 1.45, (
        "DOC 2024-03-04 ticker-reuse seam not reconciled!"
    )
    doc_ret = float(doc_r["ret_close_causal_reconciled"].iloc[0])
    assert abs(doc_ret) < 0.02, f"DOC 2024-03-04 return not reconciled to open: {doc_ret}"

    # 8) W2A2-P1-03 / P2-02: ZERO ghost FRESH (+1) rolling cells when parent is NaN / -1
    for m_lbl, m_dir in (("modeA", ma_dir), ("modeB", mb_dir)):
        cry = pq.read_table(m_dir / "w2_crypto_derivs_onchain_physics.parquet")
        for child, parent in (
            ("w2_cry_um_prem_idx_ma7", "w2_cry_um_prem_idx_mean"),
            ("w2_cry_um_fr_cum7d", "w2_cry_um_fr_ann_mean"),
            ("w2_cry_um_fr_cum30d", "w2_cry_um_fr_ann_mean"),
            ("w2_cry_btc_eth_fr_cum30d", "w2_cry_btc_eth_fr_ann_mean"),
        ):
            ce = cry[f"{child}__era_i8"].to_numpy(zero_copy_only=False)
            pe = cry[f"{parent}__era_i8"].to_numpy(zero_copy_only=False)
            ghost = int(np.sum((ce >= 0) & (pe == -1)))
            assert ghost == 0, f"{m_lbl} {child} has {ghost} ghost active cells over absent parent!"
    cry_b = pq.read_table(mb_dir / "w2_crypto_derivs_onchain_physics.parquet")
    assert (
        int(np.sum(np.isfinite(cry_b["w2_cry_um_prem_idx_ma7"].to_numpy(zero_copy_only=False))))
        == 0
    ), "w2_cry_um_prem_idx_ma7 bled into Mode B after parent ended on 2023-12-31!"
    # 9) W2A2-P2-06: Verify exact 17 repair Parquets (12 overlays + 17 repairs = 29 total)
    assert len(list(rep_dir.glob("*.parquet"))) == 17, "Expected exact 17 repair Parquets!"


def test_valid_pre1970_minus_one_ns_accepted_globally_and_scoped_to_p2_17(tmp_path: Path) -> None:
    """Valid UTC ``-1 ns`` (1969-12-31T23:59:59.999999999Z) passes global paths; P2-17 keeps it."""
    assert -1 not in w2.MISSING_TS_SENTINELS, "-1 ns must NOT be a global sentinel (W2A3-P2-02b)!"
    assert -1 in w2.CLOSE_WINDOW_MISSING_TS_SENTINELS, "-1 must stay in P2-17 close_window set!"
    ts_probe = np.array([-1, 0, w2.INT64_MIN, w2.INT64_MIN_PLUS_1], dtype=np.int64)
    assert w2._is_missing_ts_sentinel_arr(ts_probe).tolist() == [False, False, True, True], (
        "Global sentinel mask must flag ONLY {INT64_MIN, INT64_MIN+1}!"
    )
    assert w2._is_close_window_missing_ts_sentinel_arr(ts_probe).tolist() == [
        True,
        False,
        True,
        True,
    ], "Legacy P2-17 close_window sentinel mask must flag {-1, INT64_MIN, INT64_MIN+1}!"

    # pit_asof_align_fp64 accepts -1 ns as valid pre-1970 UTC timestamp
    vals, era, _ = w2.pit_asof_align_fp64(
        np.array([0], dtype=np.int64),
        np.array([-1], dtype=np.int64),
        np.array([7.5], dtype=np.float64),
        max_staleness_days=5,
    )
    assert float(vals[0]) == 7.5 and int(era[0]) == 1, "pit_asof dropped valid -1 ns observation!"

    # split_table_mode_a_b & verify_wave2_manifest accept -1 ns cleanly in Mode A
    tbl = w2.build_bijective_wave2_table(
        meta_cols={"avail_ts_ns": pa.array([-1, SEAL_CUTOFF_NS], type=pa.int64())},
        features={"w2_demo": np.array([1.5, 2.5], dtype=np.float64)},
        era_hints={"w2_demo": np.array([1, 1], dtype=np.int8)},
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
    )
    ta, tb = w2.split_table_mode_a_b(tbl, ts_col="avail_ts_ns")
    assert ta.num_rows == 1 and tb.num_rows == 1, "Valid -1 ns failed Mode A/B split!"
    sealed = tmp_path / "sealed"
    w2_dir = sealed / "wave2_overlays"
    p = w2_dir / "modeA_pre2024" / "pre1970.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(ta, p, compression="zstd")
    mp = w2_dir / "manifests" / "m.json"
    mp.parent.mkdir(parents=True)
    mp.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "rel_path": "wave2_overlays/modeA_pre2024/pre1970.parquet",
                        "data_mode": "MODE_A_PRE2024",
                        "size_bytes": p.stat().st_size,
                        "sha256": w2.sha256_file(p),
                        "is_symlink": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res = w2.verify_wave2_manifest(mp, sealed_root=sealed, wave2_dir=w2_dir)
    assert res["all_ok"] is True and res["null_or_sentinel_ts"] == 0, (
        f"verify_wave2_manifest falsely rejected valid UTC -1 ns: {res}"
    )

    # INT64_MIN is still rejected cleanly by split_table_mode_a_b
    tbl_bad = pa.table({"avail_ts_ns": pa.array([w2.INT64_MIN], type=pa.int64())})
    with pytest.raises(ValueError, match="sentinel timestamp"):
        w2.split_table_mode_a_b(tbl_bad, ts_col="avail_ts_ns")


def test_live_sealed_pass4_audit_closure_regressions() -> None:
    """Verify live closure of ALL 5 Pass-4 findings from Neon XHigh #2728 (1 P0 / 2 P1 / 2 P2)."""
    sealed = w2.DEFAULT_SEALED_ROOT
    w2_dir = sealed / "wave2_overlays"
    ma_dir = w2_dir / "modeA_pre2024"
    mb_dir = w2_dir / "modeB_2024plus"
    rep_dir = w2_dir / "repairs"
    raw_dir = w2_dir / "raw_harvest"

    # 1) W2A3-P0-01: BIS Total Credit cal_lag_days=180, max_staleness_days=300
    mac_b = pq.read_table(mb_dir / "w2_macro_curves_stress_policy.parquet")
    mb_dates = [str(d) for d in mac_b["decision_date"].to_pylist()]
    bis_us = mac_b["w2_bis_cred_us_p_gdp"].to_numpy(zero_copy_only=False).astype(np.float64)
    bis_us_e = mac_b["w2_bis_cred_us_p_gdp__era_i8"].to_numpy(zero_copy_only=False)
    n_bis_fin = int(np.sum(np.isfinite(bis_us)))
    assert n_bis_fin == mac_b.num_rows, (
        f"BIS US private credit cliffed in Mode B: {n_bis_fin}/{mac_b.num_rows}"
    )
    # 2026-Q1 (139.7, server built 2026-09-10) must NOT appear before 2026-09-27 (+180d)!
    idx_sep25 = mb_dates.index("2026-09-25")
    idx_sep28 = mb_dates.index("2026-09-28")
    assert not math.isclose(float(bis_us[idx_sep25]), 139.7, abs_tol=1e-6), (
        f"BIS 2026-Q1 (139.7) leaked onto 2026-09-25: {bis_us[idx_sep25]}"
    )
    v28, e28 = float(bis_us[idx_sep28]), int(bis_us_e[idx_sep28])
    assert math.isclose(v28, 139.7, abs_tol=1e-6) and e28 == 1, (
        f"BIS 2026-Q1 expected fresh on 2026-09-28, got {v28} (era={e28})"
    )

    # 2) W2A3-P1-01: ALL 20 P0-3a-adv-bleed rows materialized in us_panel_fep_brka_vol_repairs
    fep_brk = pq.read_table(rep_dir / "us_panel_fep_brka_vol_repairs_modeA.parquet").to_pandas()
    assert len(fep_brk) == 3477, f"Expected exact 3,477 repair rows, got {len(fep_brk)}"
    p03a_b = fep_brk[fep_brk["defect_id"] == "P0-3a-adv-bleed"]
    assert len(p03a_b) == 20, f"Expected exact 20 P0-3a-adv-bleed rows, got {len(p03a_b)}"
    r_0729 = p03a_b[p03a_b["session_date"] == "2013-07-29"]
    assert len(r_0729) == 1, "Missing BRK-A 2013-07-29 P0-3a-adv-bleed row!"
    av_b = float(r_0729["adv_usd_before"].iloc[0])
    av_a = float(r_0729["adv_usd_after"].iloc[0])
    assert av_b > 5e9 and 50e6 < av_a < 60e6, (
        f"Unexpected BRK-A 2013-07-29 ADV bleed fix: before={av_b}, after={av_a}"
    )

    # 3) W2A3-P1-02: 4d-cadence Blockchain.com BTC on-chain ~30d (8-step = 32d) horizon
    cry_a = pq.read_table(ma_dir / "w2_crypto_derivs_onchain_physics.parquet")
    cry_ad = [str(d) for d in cry_a["session_date"].to_pylist()]
    raw_h = w2.loads_strict_json(
        (raw_dir / "crypto/btc_hash_rate.json").read_text(encoding="utf-8")
    )
    h_mp = {
        dt.datetime.fromtimestamp(float(r["x"]), tz=dt.UTC).date(): float(r["y"])
        for r in raw_h["values"]
        if float(r["y"]) > 0.0
    }
    h_sd = sorted(h_mp.keys())
    i_dec28 = h_sd.index(dt.date(2023, 12, 28))
    expected_32d = math.log(h_mp[h_sd[i_dec28]] / h_mp[h_sd[i_dec28 - 8]])
    stale_120d = math.log(h_mp[h_sd[i_dec28]] / h_mp[h_sd[i_dec28 - 30]])
    actual_231229 = float(cry_a["w2_btc_oc_hash_ret30d"][cry_ad.index("2023-12-29")].as_py())
    assert math.isclose(actual_231229, expected_32d, rel_tol=1e-12, abs_tol=1e-12), (
        f"BTC hash ret30d expected 8-step (32d) {expected_32d}, got {actual_231229}"
    )
    assert not math.isclose(actual_231229, stale_120d, abs_tol=1e-3), (
        f"BTC hash ret30d still computes 120d return: {actual_231229}"
    )

    # 4) W2A3-P2-01: Fri+Sat+Sun weekend->Monday CN event aggregation (0% dropped!)
    cn_a = pq.read_table(ma_dir / "w2_cn_ashare_physics_macro.parquet")
    cn_ad = [str(d) for d in cn_a["session_date"].to_pylist()]
    # Fri 2009-01-09 (1 event) + Sat 2009-01-10 (1 event) both arrive Mon 2009-01-12 -> log1p(2)
    chf_mon = float(cn_a["w2_cn_chfinann_ev_log"][cn_ad.index("2009-01-12")].as_py())
    exp_mon = math.log1p(2.0)
    assert math.isclose(chf_mon, exp_mon, rel_tol=1e-12), (
        f"Mon 2009-01-12 ChFinAnn expected log1p(2)={exp_mon:.6f}, got {chf_mon:.6f}"
    )

    # 5) W2A3-P2-02: Uniform post-write pq.read_table dense_arrow_bytes & zero lint-ignore tags
    gate = w2.loads_strict_json(
        (ma_dir / "w2_anti_noise_redundancy_gate_modeA.json").read_text(encoding="utf-8")
    )
    assert gate["schema_version"] == w2.WAVE2_SCHEMA_VERSION, (
        f"Expected {w2.WAVE2_SCHEMA_VERSION} gate, got {gate['schema_version']}"
    )
    disk_ov_dense = sum(
        sum(int(col.nbytes) for col in pq.read_table(p).columns)
        for p in sorted(ma_dir.glob("*.parquet")) + sorted(mb_dir.glob("*.parquet"))
    )
    gate_ov_dense = int(gate["compression_audit"]["overlay_dense_arrow_bytes"])
    assert gate_ov_dense == disk_ov_dense, (
        f"overlay_dense_arrow_bytes mismatch: gate={gate_ov_dense} vs disk={disk_ov_dense}"
    )
    for src_f in (SCRIPT_PATH, Path(__file__)):
        toks = list(
            tokenize.generate_tokens(io.StringIO(src_f.read_text(encoding="utf-8")).readline)
        )
        noqa_comments = [
            t.start[0] for t in toks if t.type == tokenize.COMMENT and "noqa" in t.string.lower()
        ]
        assert not noqa_comments, f"Unexpected noqa comment in {src_f.name}: lines {noqa_comments}"


@settings(max_examples=40, derandomize=True, database=None)
@given(
    day_offset=st.integers(min_value=0, max_value=36500),
)
def test_prop_27_weekday_avail_date_sql_matches_add_business_days(day_offset: int) -> None:
    """ISODOW mapping (Fri->+3d, Sat->+2d, Sun..Thu->+1d) matches ``add_business_days(d, 1)``."""
    d = dt.date(1970, 1, 1) + dt.timedelta(days=day_offset)
    iso_dow = d.isoweekday()
    delta = 3 if iso_dow == 5 else (2 if iso_dow == 6 else 1)
    av_sql = d + dt.timedelta(days=delta)
    assert av_sql == w2.add_business_days(d, 1), f"Mismatch on {d} (isodow={iso_dow})"
    assert av_sql > d and av_sql.isoweekday() <= 5, f"Non-weekday avail_date {av_sql} for {d}"
    if iso_dow == 5:
        sat = d + dt.timedelta(days=1)
        sun = d + dt.timedelta(days=2)
        assert w2.add_business_days(sat, 1) == av_sql and w2.add_business_days(sun, 1) == av_sql, (
            "Fri, Sat, Sun must aggregate onto the exact same Monday avail_date!"
        )


def test_live_sealed_pass5_audit_closure_regressions() -> None:
    """Verify live closure of ALL 3 Pass-5 findings from Carbon High #2751 (1 P0 / 1 P1 / 1 P2)."""
    w2_dir = w2.DEFAULT_SEALED_ROOT / "wave2_overlays"
    ma_dir = w2_dir / "modeA_pre2024"
    mb_dir = w2_dir / "modeB_2024plus"
    raw_dir = w2_dir / "raw_harvest"

    # 1) W2A4-P0-01: AQR daily cal_lag_days=95, max_staleness_days=140 (0 pre-2026-11-27 leak!)
    fac_b = pq.read_table(mb_dir / "w2_academic_factors_1926_2026.parquet")
    fb_dates = [str(d) for d in fac_b["decision_date"].to_pylist()]
    for col in ("w2_aqr_bab_usa_ret1d", "w2_aqr_qmj_usa_ret1d"):
        vb = fac_b[col].to_numpy(zero_copy_only=False).astype(np.float64)
        n_fin = int(np.sum(np.isfinite(vb)))
        assert n_fin == fac_b.num_rows, f"{col} cliffed in Mode B: {n_fin}/{fac_b.num_rows}"
    # 2026-09-02 BAB USA (-0.00032025) must NOT arrive on 2026-11-16 (11d before 2026-11-27 build!)
    v_nov16 = float(fac_b["w2_aqr_bab_usa_ret1d"][fb_dates.index("2026-11-16")].as_py())
    assert not math.isclose(v_nov16, -0.00032025, abs_tol=1e-6), (
        f"AQR 2026-09-02 leaked onto 2026-11-16 before 2026-11-27 build: {v_nov16}"
    )
    # 2026-09-01 + 95d = 2026-12-05 -> first arrives Mon 2026-12-07 strictly after 2026-11-27!
    i_dec04 = fb_dates.index("2026-12-04")
    v_dec04 = float(fac_b["w2_aqr_bab_usa_ret1d"][i_dec04].as_py())
    assert not math.isclose(v_dec04, -0.00032025, abs_tol=1e-6), (
        f"AQR Sep-2026 leaked onto 2026-12-04: {v_dec04}"
    )

    # 2) W2A4-P1-01: US Weekend->Monday aggregation across all 4 US event families (0% drop!)
    us_a = pq.read_table(ma_dir / "w2_us_equity_physics_intraday.parquet")
    us_ad = [str(d) for d in us_a["session_date"].to_pylist()]
    # Benzinga Mon 2009-12-07: Fri 158 + Sat 1 + Sun 15 = 174 -> ln(175) = 5.164786
    bz_v = float(us_a["w2_benzinga_news_log"][us_ad.index("2009-12-07")].as_py())
    assert math.isclose(bz_v, math.log1p(174.0), rel_tol=1e-9), (
        f"Benzinga Mon 2009-12-07 expected ln(175)={math.log1p(174.0):.6f}, got {bz_v:.6f}"
    )
    # SEC 8-K Mon 2004-09-13: Fri 574 + Sat 2 = 576 -> ln(577) = 6.357842 (and full-sum shares!)
    i_s8 = us_ad.index("2004-09-13")
    s8_v = float(us_a["w2_sec8k_total_log"][i_s8].as_py())
    s8_ah = float(us_a["w2_sec8k_afterhours_share"][i_s8].as_py())
    assert math.isclose(s8_v, math.log1p(576.0), rel_tol=1e-9), (
        f"SEC 8-K Mon 2004-09-13 expected ln(577)={math.log1p(576.0):.6f}, got {s8_v:.6f}"
    )
    assert s8_ah < 0.95, f"SEC 8-K Mon 2004-09-13 afterhours share corrupted by Sat n=2: {s8_ah}"
    # EDGAR Mon 1994-05-16: Fri 569 + Sun 1 = 570 -> ln(571) = 6.347389
    ed_v = float(us_a["w2_edgar_filings_log"][us_ad.index("1994-05-16")].as_py())
    assert math.isclose(ed_v, math.log1p(570.0), rel_tol=1e-9), (
        f"EDGAR Mon 1994-05-16 expected ln(571)={math.log1p(570.0):.6f}, got {ed_v:.6f}"
    )
    # Earnings Calls: verify weekend-collided Monday equals full Fri+Sat+Sun sum (not Sun-only)
    ec_p = w2.DEFAULT_V14_DIR / "us_earnings_calls/episodes_pre2024.parquet"
    if ec_p.exists():
        con = w2._new_duckdb_conn()
        try:
            ec_chk = con.execute(
                """
                WITH base AS (
                    SELECT TRY_CAST(LEFT(CAST(date AS VARCHAR), 10) AS DATE) AS d_dt
                    FROM read_parquet(?) WHERE date IS NOT NULL
                ),
                mapped AS (
                    SELECT d_dt,
                           CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d
                    FROM base WHERE d_dt IS NOT NULL
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS md, COUNT(*) AS tot,
                       COUNT(DISTINCT d_dt) AS n_days
                FROM mapped GROUP BY 1 HAVING COUNT(DISTINCT d_dt) >= 2 ORDER BY 2 DESC LIMIT 1
                """,
                [str(ec_p)],
            ).fetchone()
        finally:
            con.close()
        assert ec_chk is not None and str(ec_chk[0]) in us_ad, "Expected collided ecall Monday"
        ec_v = float(us_a["w2_ecall_count_log"][us_ad.index(str(ec_chk[0]))].as_py())
        assert math.isclose(ec_v, math.log1p(float(ec_chk[1])), rel_tol=1e-9), (
            f"Earnings call {ec_chk[0]} expected ln(1+{ec_chk[1]}), got {ec_v}"
        )

    # 3) W2A4-P2-01: International OECD/IMF monthly FRED 90d month-end lag vs fast US 35d
    mac_a = pq.read_table(ma_dir / "w2_macro_curves_stress_policy.parquet")
    mac_ad = [str(d) for d in mac_a["decision_date"].to_pylist()]
    idx_231229 = mac_ad.index("2023-12-29")
    # CPALTT01CNM657N (OECD MEI China CPI): Oct 2023 (-0.1) arrives 2023-10-31+90d = 2024-01-29!
    # Sep 2023 arrives 2023-09-30+90d = 2023-12-29 (fresh +1, NOT Oct 2023 -0.1!).
    cn_cpi_p = w2.DEFAULT_V14_DIR / "macros_fred/CPALTT01CNM657N.parquet"
    if cn_cpi_p.exists():
        sd_c, sv_c = w2._read_v14_fred_series(cn_cpi_p)
        c_mp = dict(zip(sd_c, sv_c.tolist(), strict=True))
        sep23 = c_mp[dt.date(2023, 9, 1)]
        got_231229 = float(mac_a["w2_fred_cpaltt01cnm657n_lvl"][idx_231229].as_py())
        assert math.isclose(got_231229, sep23, abs_tol=1e-12), (
            f"CPALTT01CNM657N 2023-12-29 expected Sep 2023 ({sep23}), got {got_231229}"
        )
    # Fast US WPU101707 retains 35d lag: Oct 2023 (360.958) arrives 2023-12-05
    wpu_1205 = float(mac_a["w2_fred_wpu101707_lvl"][mac_ad.index("2023-12-05")].as_py())
    assert math.isclose(wpu_1205, 360.958, abs_tol=1e-3), (
        f"Fast US WPU101707 2023-12-05 expected Oct 2023 360.958, got {wpu_1205}"
    )
    # Verify harvest audit records updated AQR 95d pit_rule
    ha = w2.loads_strict_json((raw_dir / "wave2_harvest_audit.json").read_text(encoding="utf-8"))
    aqr_rules = {r["id"]: r["pit_rule"] for r in ha["receipts"] if r["id"].startswith("aqr_")}
    assert all("95 cal days" in v for v in aqr_rules.values()), f"Stale AQR pit_rule: {aqr_rules}"

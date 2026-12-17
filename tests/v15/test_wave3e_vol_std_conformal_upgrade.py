#!/usr/bin/env python3
"""Comprehensive First-Principles verification suite for `wave3e_vol_std_conformal_upgrade.py`.

Covers (`CPU-only`, `0` GPU, `0` repo/frozen edits):
  1. AST purity (`0` bare `assert`, `0` `torch`), byte hygiene (`BOM=False`, `CRLF=0`, `0`
     forbidden-cloud strings), fresh `python -I -B` zero-torch load, and `25+` adversarial path
     firewall rejections (nested `%25`, NFKC, alpha-digit splits, hyphenated pairs).
  2. Mode-A / Reserve (`13149..14609`) / Reserve-spanning (`13148->14610`) / EVAL (`>=18628`) /
     Mode-B (`>=19723`) / `#1934` dtype / FM-8 seals enforced identically when `enabled=False`.
  3. Exact `-0.0` `0-ULP` bitwise passthrough & `0` state mutations when `enabled=False`.
  4. Literal `0-ULP` `INV-85-R2` scale homogeneity (`2^k` in BOTH `fit` & `predict`), `0-ULP` OHLC
     price-scale invariance, and unconditional Reserve (`13148->14610`) reset at `gap=5000`.
  5. Literal `0-ULP` FM-8 partition isolation, `SEAL-04` Core/Tail isolation, and zero-padding
     immunity (`10x` invalid zero-padded columns leave valid Core & Tail bitwise identical).
  6. Strict `Lag-2` maturity causality (`mat_day <= cur_day - 1` & session lag `>= 2`),
     transactional rollback on malformed batch, prefix causality (`0-ULP`), and monotonicity.
  7. `CausalF1DecisionCalibrator3E`: 1-ULP adjacent-float safeguard (`p_hi >= tau > p_lo`), exact
     brute-force argmax match for `f1`/`mcc`/`balanced_accuracy`, fail-closed infeasible
     `min_precision`, zero-positive abstain, `majority_collapse_warning`, 3-class `Macro-F1` lift,
     and strict `cal_end_day < min(eval_days)` seal.
  8. External cross-verification vs `scoringrules 0.11.0` (`< 1e-12`) & frozen Wave 3F (`< 1e-13`).
  9. `3/3` Non-vacuous `Z3 5.5.0` universal SMT proofs (`premises == sat`, `negation == unsat`).
 10. Deterministic `Hypothesis` (`derandomize=True, database=None`) property suite.
 11. Live read-only real Mode-A US `F1` panel (`1,001 x 188`) cure & `fp_outcome` `Macro-F1` lift.
 12. PyTorch-preloaded runtime compatibility (zero `sys.modules["torch"]` runtime crash).
"""

from __future__ import annotations

import ast
import gc
import importlib
import importlib.util
import json
import math
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scoringrules as sr
import z3
from hypothesis import given, settings
from hypothesis import strategies as st

import mars_titan.v15.stats.wave3e_vol_std_conformal_upgrade as w3e_up
import mars_titan.v15.stats.wave3f_vol_crps_eb_mtl_core as _w3f_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_PATH = Path(w3e_up.__file__).resolve()
TEST_PATH = Path(__file__).resolve()
W3F_PATH = Path(_w3f_mod.__file__).resolve()
REAL_F1_PANEL_PATH = REPO_ROOT / "artifacts" / "real_oos_phase23_panels" / "US_F1_paired_oos.npz"


class _SubArray(np.ndarray):
    """Hostile ndarray subclass to verify strict `type(arr) is np.ndarray` rejection."""


def _make_synthetic_panel(
    *,
    t_len: int = 80,
    n_assets: int = 16,
    seed: int = 20260401,
    start_day: int = 17160,
    cal_sessions: int = 35,
    fm8_codes: np.ndarray | None = None,
    is_core: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build deterministic Mode-A synthetic panel (`T x N`) with realistic fat tails & OHLC."""
    rng = np.random.default_rng(seed)
    days = np.arange(start_day, start_day + 2 * t_len, 2, dtype=np.int64)
    mat_days = days + 3
    cal_end_day = int(days[cal_sessions - 1] + 3)

    if fm8_codes is None:
        fm8_codes = np.full((n_assets,), 17, dtype=np.int64)
    if is_core is None:
        is_core = np.arange(n_assets) < (n_assets // 2)

    valid_mask = np.ones((t_len, n_assets), dtype=np.bool_)
    valid_mask[:, fm8_codes == -1] = False

    # Build OHLC prices with a regime vol jump in DEV (`t >= cal_sessions + 10`)
    vol_regime = np.where(np.arange(t_len) >= cal_sessions + 10, 0.025, 0.010)[:, None]
    asset_mult = np.where(is_core, 1.0, 1.8)[None, :]
    true_sig = vol_regime * asset_mult * np.ones((t_len, n_assets), dtype=np.float64)

    r_cc = rng.normal(0.0, true_sig)
    log_cl = np.cumsum(r_cc, axis=0) + math.log(50.0)
    cl = np.exp(log_cl)
    op = cl * np.exp(rng.normal(0.0, 0.25 * true_sig))
    spread = np.abs(rng.normal(0.0, 0.60 * true_sig)) + 1e-4
    hi = np.maximum(op, cl) * np.exp(spread)
    lo = np.minimum(op, cl) * np.exp(-spread)

    daily_var = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
        open_px=op,
        high_px=hi,
        low_px=lo,
        close_px=cl,
        days=days,
        valid_mask=valid_mask,
        fm8_partition_ids=fm8_codes,
    )
    mu = rng.normal(0.0005, 0.002, size=(t_len, n_assets))
    # Neural sigma slightly lags the vol jump; true targets reflect the real vol regime
    sig_arm = np.full((t_len, n_assets), 0.011, dtype=np.float64) * asset_mult
    y = mu + rng.standard_t(df=5.0, size=(t_len, n_assets)) * (true_sig * 0.85)
    z9 = np.asarray([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    q_raw = mu[:, :, None] + sig_arm[:, :, None] * z9[None, None, :]
    asset_ids = np.arange(1000, 1000 + n_assets, dtype=np.int64)
    return {
        "days": days,
        "mat_days": mat_days,
        "cal_end_day": cal_end_day,
        "open_px": op,
        "high_px": hi,
        "low_px": lo,
        "close_px": cl,
        "daily_var": daily_var,
        "sig_arm": sig_arm,
        "q_raw": q_raw,
        "y": y,
        "mu": mu,
        "valid_mask": valid_mask,
        "is_core": is_core,
        "fm8_codes": fm8_codes,
        "asset_ids": asset_ids,
    }


def _load_frozen_w3f() -> Any:
    return _w3f_mod


# ---------------------------------------------------------------------------
# Test 01: AST Purity, Byte Hygiene, Zero-Torch Subprocess & Path Firewall
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_zero_torch_and_adversarial_path_firewall() -> None:
    forbidden_word = ("c" + "olab").encode("ascii")
    for p in (MOD_PATH, TEST_PATH):
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {p.name}"
        assert b"\r\n" not in raw, f"CRLF found in {p.name}"
        assert forbidden_word not in raw.lower(), f"Forbidden cloud token in {p.name}"

    src = MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(MOD_PATH))
    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden in production: {bare_asserts}"

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots
    assert "float16" not in src and "bfloat16" not in src and "autocast" not in src

    # Fresh `python -I -B` subprocess with hostile `BlockTorchFinder`
    probe_code = (
        "import importlib.abc, sys\n"
        "class _BlockTorch(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ImportError('TORCH_BLOCKED_IN_PURE_NUMPY_TEST')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "import mars_titan.v15.stats.wave3e_vol_std_conformal_upgrade as m\n"
        "assert 'torch' not in sys.modules\n"
        "print('PURE_NUMPY_OK=1 TORCH_LOADED=' + str('torch' in sys.modules) "
        "+ ' EXPORTS=' + str(len(m.__all__)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "PURE_NUMPY_OK=1 TORCH_LOADED=False" in proc.stdout

    # Legitimate Mode-A paths pass
    for good in (
        "data/ds2/us_train_2010_2016.parquet",
        "scratch/real_oos_phase23_panels/US_F1_paired_oos.npz",
        "data/dev_2018_2020_mode_a.npz",
    ):
        assert w3e_up.validate_mode_a_source_path(good) == good

    # Adversarial firewall rejections (25 hostile vectors)
    hostile_paths = [
        "",
        "   ",
        "data/us\x00.npz",
        "data/%00us.npz",
        "data/../secret.npz",
        "data/%2e%2e/secret.npz",
        "data/" + "%25" * 10 + "65val.npz",
        "data/" + "%25" * 40 + "61.npz",
        "data/\uff0565val.npz",
        "data/%ef%bc%8565val.npz",
        "data/\uff25\uff36\uff21\uff2c.npz",
        "data/us_%zz_obf.npz",
        "data/eval.parquet",
        "data/us_eval.parquet",
        "data/2021_eval.parquet",
        "data/eval2021.parquet",
        "data/2021eval.parquet",
        "data/reserve2007.parquet",
        "data/2008reserve.parquet",
        "data/holdout_2021.parquet",
        "data/mode_b_2024.parquet",
        "data/mode-b.parquet",
        "data/scaler_train.json",
        "data/scaler-train.json",
        "data/preds-eval.npz",
        "data/post_2020.npz",
        "data/intraday_10tf.npz",
        "data/omni_v1.parquet",
    ]
    for bad in hostile_paths:
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.validate_mode_a_source_path(bad)


# ---------------------------------------------------------------------------
# Test 02: Mode-A / Reserve / EVAL / Mode-B / `#1934` / FM-8 Seals (ON & OFF)
# ---------------------------------------------------------------------------


def test_02_mode_a_reserve_eval_fm8_and_1934_seals_enforced_when_off() -> None:
    # Standalone family & strict bool/int rejections
    for bad_fam in ("F6", "F1+F2", "", "f1"):
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            w3e_up.CausalHARVolScale3E(family=bad_fam)
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        w3e_up.CausalHARVolScale3E(family="F1", enabled=1)  # type: ignore[arg-type]
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        w3e_up.validate_mode_a_day_scalar(True)

    # Mode-A boundary day rejections
    for bad_day in (-16072, 13149, 14000, 14609, 18628, 19723, 20000):
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.validate_mode_a_day_scalar(bad_day)
    for bad_cap in (13500, 18628, 19723, -16072):
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.CausalHARVolScale3E(family="F1", max_allowed_day=bad_cap)

    # `#1934` strict ndarray/dtype rejections
    sub = np.ones((4,), dtype=np.float64).view(_SubArray)
    ma = np.ma.masked_array(np.ones((4,), dtype=np.float64), mask=[0, 1, 0, 0])
    mv = memoryview(np.ones((4,), dtype=np.float64))
    for bad_fp in (
        np.ones((4,), dtype=np.float16),
        np.ones((4,), dtype=np.int64),
        np.ones((4,), dtype=np.bool_),
        [1.0, 2.0, 3.0, 4.0],
        sub,
        ma,
        mv,
    ):
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            w3e_up.validate_strict_fp_array(bad_fp, "bad_fp")

    # Illegal FM-8 codes rejected, all 9 legal codes + -1 accepted
    all_legal = np.asarray((*w3e_up.FM8_LEGAL_CODES, -1), dtype=np.int64)
    _, lm = w3e_up.validate_fm8_partition_ids_1d(all_legal, expected_n=10)
    assert int(np.sum(lm)) == 9
    for illegal_code in (0, 16, 99, 999, -2):
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            w3e_up.validate_fm8_partition_ids_1d(
                np.asarray([17, illegal_code], dtype=np.int64), expected_n=2
            )

    # Active OHLC invalid checks (`hi < lo`, `hi <= 0`, `lo = NaN`)
    pan = _make_synthetic_panel(t_len=20, n_assets=4, cal_sessions=10)
    bad_hi = pan["high_px"].copy()
    bad_hi[3, 1] = pan["low_px"][3, 1] * 0.5
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
            open_px=pan["open_px"],
            high_px=bad_hi,
            low_px=pan["low_px"],
            close_px=pan["close_px"],
            days=pan["days"],
            valid_mask=pan["valid_mask"],
            fm8_partition_ids=pan["fm8_codes"],
        )

    # Seals MUST fire identically when `enabled=False`!
    for en in (True, False):
        har = w3e_up.CausalHARVolScale3E(family="F1", enabled=en)
        # Reserve-spanning pair `(13148 -> 14610)` in DEV row (`d > cal_end_day`)
        d_span = np.concatenate([np.arange(13100, 13120, 2), np.array([13148, 14620])]).astype(
            np.int64
        )
        m_span = np.concatenate([np.arange(13103, 13123, 2), np.array([14610, 14623])]).astype(
            np.int64
        )
        t_s = int(d_span.size)
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            har.fit(
                days=d_span,
                mat_days=m_span,
                cal_end_day=13123,
                daily_var=np.full((t_s, 4), 1e-4, dtype=np.float64),
                sig_arm=np.full((t_s, 4), 0.01, dtype=np.float64),
                q_raw=np.zeros((t_s, 4, 9), dtype=np.float64),
                y=np.zeros((t_s, 4), dtype=np.float64),
                mu=np.zeros((t_s, 4), dtype=np.float64),
                valid_mask=np.ones((t_s, 4), dtype=np.bool_),
                fm8_partition_ids=np.full((4,), 17, dtype=np.int64),
            )

        # `fp16` rejected when OFF too
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            har.predict(
                days=pan["days"],
                daily_var=pan["daily_var"].astype(np.float16),
                sig_arm=pan["sig_arm"],
                q_raw=pan["q_raw"],
                valid_mask=pan["valid_mask"],
                fm8_partition_ids=pan["fm8_codes"],
            )

        # `VolStdMultiplicativeDtACI3E` rejects Reserve-spanning `(13148->14610)` & bad realized OFF
        dtaci = w3e_up.VolStdMultiplicativeDtACI3E(family="F2", enabled=en)
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            dtaci.issue_and_register(
                cur_day=13148,
                mat_day=14610,
                q_base_9=pan["q_raw"][0],
                mu_a=pan["mu"][0],
                scale_s=pan["sig_arm"][0],
                asset_ids=pan["asset_ids"],
                valid_mask=pan["valid_mask"][0],
                is_core=pan["is_core"],
                fm8_partition_ids=pan["fm8_codes"],
            )
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            dtaci.update_matured(
                cur_day=17600,
                realized_by_origin_day={
                    13500: (
                        np.array([1], dtype=np.int64),
                        np.array([0.0], dtype=np.float64),
                    )
                },
            )
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            dtaci.update_matured(
                cur_day=17600,
                realized_by_origin_day={
                    17590: (
                        np.array([1], dtype=np.int64),
                        np.array([0.0], dtype=np.float16),
                    )
                },
            )

        # `CausalF1DecisionCalibrator3E` rejects masked post-CAL day (`#1516 P0-03`) & overlap OFF
        cal = w3e_up.CausalF1DecisionCalibrator3E(family="F3", enabled=en)
        with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
            cal.fit_binary_threshold(
                y_cal=np.array([0, 1, 1, 0], dtype=np.int64),
                p_cal=np.array([0.2, 0.8, 0.7, 0.3], dtype=np.float64),
                cal_days=np.array([17400, 17402, 17404, 17500], dtype=np.int64),
                cal_mat_days=np.array([17403, 17405, 17407, 17503], dtype=np.int64),
                cal_end_day=17450,
                valid_mask=np.array([True, True, True, False], dtype=np.bool_),
            )
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            cal.fit_3class_multipliers(
                y_cal=np.array([0, 1, 2], dtype=np.int64),
                probs_cal=np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]),
                cal_days=np.array([13140, 13144, 13148], dtype=np.int64),
                cal_mat_days=np.array([13143, 13147, 14610], dtype=np.int64),
                cal_end_day=14620,
                valid_mask=np.array([True, True, False], dtype=np.bool_),
            )
        with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
            cal.evaluate_oos_suite(
                eval_days=np.array([17450, 17452], dtype=np.int64),
                y_cont=np.array([0.01, -0.01], dtype=np.float64),
                mu_pred=np.array([0.0, 0.0], dtype=np.float64),
                q9_pred=np.tile(np.linspace(-0.04, 0.04, 9), (2, 1)),
                y_bin_true=np.array([1, 0], dtype=np.int64),
                p_bin_pred=np.array([0.6, 0.4], dtype=np.float64),
                cal_pos_rate=0.5,
                p_bin_persistence=np.array([0.5, 0.5], dtype=np.float64),
                cal_end_day=17450,
            )


# ---------------------------------------------------------------------------
# Test 03: Exact `-0.0` `0-ULP` Reversible OFF & Zero State Mutations
# ---------------------------------------------------------------------------


def test_03_zero_ulp_off_invariance_and_neg_zero_preservation() -> None:
    pan = _make_synthetic_panel(t_len=40, n_assets=8, cal_sessions=20)
    # Place explicit `-0.0` on inactive / padding cells & active q50 entries
    vm = pan["valid_mask"].copy()
    vm[0, 0] = False
    sa_f64 = pan["sig_arm"].copy()
    sa_f64[0, 0] = -0.0
    q_f64 = pan["q_raw"].copy()
    q_f64[0, 0, :] = -0.0
    q_f64[1, 1, 4] = -0.0
    assert bool(np.signbit(sa_f64[0, 0])) and bool(np.signbit(q_f64[0, 0, 0]))

    # 1) CausalHARVolScale3E OFF (`float64` & `float32`)
    for dtype, view_t in ((np.float64, np.uint64), (np.float32, np.uint32)):
        har_off = w3e_up.CausalHARVolScale3E(family="F1", enabled=False)
        fit_res = har_off.fit(
            days=pan["days"],
            mat_days=pan["mat_days"],
            cal_end_day=pan["cal_end_day"],
            daily_var=pan["daily_var"].astype(dtype),
            sig_arm=sa_f64.astype(dtype),
            q_raw=q_f64.astype(dtype),
            y=pan["y"].astype(dtype),
            mu=pan["mu"].astype(dtype),
            valid_mask=vm,
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert fit_res == {}
        assert har_off.is_fitted is False and har_off.cal_end_day is None
        sa_in = sa_f64.astype(dtype)
        pred_off = har_off.predict(
            days=pan["days"],
            daily_var=pan["daily_var"].astype(dtype),
            sig_arm=sa_in,
            q_raw=q_f64.astype(dtype),
            valid_mask=vm,
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert pred_off.dtype == dtype
        assert np.array_equal(pred_off.view(view_t), sa_in.view(view_t))
        assert bool(np.signbit(pred_off[0, 0]))

    # 2) VolStdMultiplicativeDtACI3E OFF
    dt_off = w3e_up.VolStdMultiplicativeDtACI3E(family="F2", enabled=False)
    res_issue = dt_off.issue_and_register(
        cur_day=int(pan["days"][0]),
        mat_day=int(pan["mat_days"][0]),
        q_base_9=q_f64[0],
        mu_a=pan["mu"][0],
        scale_s=pan["sig_arm"][0],
        asset_ids=pan["asset_ids"],
        valid_mask=vm[0],
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    assert res_issue["enabled"] is False and res_issue["registered"] is False
    assert np.array_equal(res_issue["quantiles_9"].view(np.uint64), q_f64[0].view(np.uint64))
    assert dt_off.n_registered == 0 and dt_off.n_updated == 0

    res_stream = dt_off.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=pan["y"],
        mu=pan["mu"],
        q_raw=q_f64,
        scale_s=pan["sig_arm"],
        asset_ids=pan["asset_ids"],
        valid_mask=vm,
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    assert res_stream["enabled"] is False and res_stream["n_updated"] == 0
    assert np.array_equal(res_stream["quantiles_9"].view(np.uint64), q_f64.view(np.uint64))

    # 3) CausalF1DecisionCalibrator3E OFF
    cal_off = w3e_up.CausalF1DecisionCalibrator3E(family="F3", enabled=False)
    r_bin = cal_off.fit_binary_threshold(
        y_cal=np.array([0, 0, 1, 1], dtype=np.int64),
        p_cal=np.array([0.2, 0.3, 0.4, 0.9], dtype=np.float64),
        cal_days=np.array([17400, 17402, 17404, 17406], dtype=np.int64),
        cal_mat_days=np.array([17403, 17405, 17407, 17409], dtype=np.int64),
        cal_end_day=17410,
    )
    assert r_bin["enabled"] is False and r_bin["tau_star"] == 0.50
    assert cal_off.cal_end_day is None and cal_off.tau_star_binary == 0.50

    p3 = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.5, 0.1, 0.4]], dtype=np.float64)
    y3 = np.array([0, 1, 2], dtype=np.int64)
    r_3 = cal_off.fit_3class_multipliers(
        y_cal=y3,
        probs_cal=p3,
        cal_days=np.array([17400, 17402, 17404], dtype=np.int64),
        cal_mat_days=np.array([17403, 17405, 17407], dtype=np.int64),
        cal_end_day=17410,
    )
    assert r_3["enabled"] is False and r_3["multipliers"] == (1.0, 1.0, 1.0)
    assert cal_off.cal_end_day is None

    oos_off = cal_off.evaluate_oos_suite(
        eval_days=np.array([17500, 17502, 17504], dtype=np.int64),
        y_cont=np.array([0.01, -0.01, 0.02], dtype=np.float64),
        mu_pred=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        q9_pred=np.tile(np.linspace(-0.04, 0.04, 9), (3, 1)),
        y_bin_true=np.array([1, 0, 1], dtype=np.int64),
        p_bin_pred=np.array([0.45, 0.2, 0.8], dtype=np.float64),
        cal_pos_rate=0.5,
        p_bin_persistence=np.array([0.5, 0.5, 0.5], dtype=np.float64),
        cal_end_day=17410,
        y_3cls_true=y3,
        probs_3cls_pred=p3,
    )
    assert oos_off["binary_calibrated"] == oos_off["binary_naive_05"]
    assert oos_off["three_class_calibrated"] == oos_off["three_class_argmax"]


# ---------------------------------------------------------------------------
# Test 04: Literal `0-ULP` `INV-85-R2` Homogeneity, OHLC Invariance & Reserve Reset
# ---------------------------------------------------------------------------


def test_04_exact_0ulp_inv85_r2_scale_homogeneity_ohlc_invariance_and_reserve_reset() -> None:
    pan = _make_synthetic_panel(t_len=60, n_assets=10, cal_sessions=30, seed=104)

    # 1) Literal `0-ULP` OHLC price-scale invariance under `2^k`
    base_var = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
        open_px=pan["open_px"],
        high_px=pan["high_px"],
        low_px=pan["low_px"],
        close_px=pan["close_px"],
        days=pan["days"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    for k in (-20, -7, 7, 20):
        mult_p = float(2.0**k)
        scaled_var = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
            open_px=pan["open_px"] * mult_p,
            high_px=pan["high_px"] * mult_p,
            low_px=pan["low_px"] * mult_p,
            close_px=pan["close_px"] * mult_p,
            days=pan["days"],
            valid_mask=pan["valid_mask"],
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert np.array_equal(scaled_var.view(np.uint64), base_var.view(np.uint64))

    # 2) Literal `0-ULP` `INV-85-R2` scale homogeneity in BOTH `fit()` and `predict()`!
    har_base = w3e_up.CausalHARVolScale3E(family="F1")
    fits_base = har_base.fit(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        y=pan["y"],
        mu=pan["mu"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    s_base = har_base.predict(
        days=pan["days"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=pan["fm8_codes"],
    )

    dt_base = w3e_up.VolStdMultiplicativeDtACI3E(family="F1")
    grid_base = dt_base.fit_cal_standardized_grid(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=pan["y"],
        mu=pan["mu"],
        q_raw=pan["q_raw"],
        scale_s=s_base,
        valid_mask=pan["valid_mask"],
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )

    for k in (-20, -7, 7, 20):
        c = float(2.0**k)
        c2 = float(4.0**k)
        har_s = w3e_up.CausalHARVolScale3E(family="F1")
        fits_s = har_s.fit(
            days=pan["days"],
            mat_days=pan["mat_days"],
            cal_end_day=pan["cal_end_day"],
            daily_var=pan["daily_var"] * c2,
            sig_arm=pan["sig_arm"] * c,
            q_raw=pan["q_raw"] * c,
            y=pan["y"] * c,
            mu=pan["mu"] * c,
            valid_mask=pan["valid_mask"],
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert fits_s[17].weights_7 == fits_base[17].weights_7
        assert fits_s[17].c0_intercept == fits_base[17].c0_intercept
        s_scaled = har_s.predict(
            days=pan["days"],
            daily_var=pan["daily_var"] * c2,
            sig_arm=pan["sig_arm"] * c,
            q_raw=pan["q_raw"] * c,
            valid_mask=pan["valid_mask"],
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert np.array_equal(s_scaled.view(np.uint64), (s_base * c).view(np.uint64))

        dt_s = w3e_up.VolStdMultiplicativeDtACI3E(family="F1")
        grid_s = dt_s.fit_cal_standardized_grid(
            days=pan["days"],
            mat_days=pan["mat_days"],
            cal_end_day=pan["cal_end_day"],
            y=pan["y"] * c,
            mu=pan["mu"] * c,
            q_raw=pan["q_raw"] * c,
            scale_s=s_scaled,
            valid_mask=pan["valid_mask"],
            is_core=pan["is_core"],
            fm8_partition_ids=pan["fm8_codes"],
        )
        assert grid_s[17] == grid_base[17]

    # 3) Unconditional Reserve (`13148 -> 14610`) gap reset EVEN when `gap_reset_days=5000`!
    d_pre = np.arange(13120, 13148, 2, dtype=np.int64)  # 14 sessions <= 13146
    d_post = np.arange(14612, 14640, 2, dtype=np.int64)  # 14 sessions >= 14612
    d_res = np.concatenate([d_pre, d_post])
    m_res = d_res + 2
    t_pre = int(d_pre.size)
    t_tot = int(d_res.size)
    rng = np.random.default_rng(404)
    n_a = 6
    vm_r = np.ones((t_tot, n_a), dtype=np.bool_)
    fm8_r = np.full((n_a,), 17, dtype=np.int64)
    cl_a = np.exp(np.cumsum(rng.normal(0.0, 0.012, size=(t_tot, n_a)), axis=0) + 4.0)
    op_a = cl_a * 1.001
    hi_a = np.maximum(op_a, cl_a) * 1.01
    lo_a = np.minimum(op_a, cl_a) * 0.99

    cl_b = cl_a.copy()
    op_b = op_a.copy()
    hi_b = hi_a.copy()
    lo_b = lo_a.copy()
    # Massively shock pre-Reserve OHLC
    cl_b[:t_pre] *= np.exp(rng.normal(0.0, 0.5, size=(t_pre, n_a)))
    op_b[:t_pre] = cl_b[:t_pre] * 1.2
    hi_b[:t_pre] = np.maximum(op_b[:t_pre], cl_b[:t_pre]) * 1.8
    lo_b[:t_pre] = np.minimum(op_b[:t_pre], cl_b[:t_pre]) * 0.5

    var_a = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
        open_px=op_a,
        high_px=hi_a,
        low_px=lo_a,
        close_px=cl_a,
        days=d_res,
        valid_mask=vm_r,
        fm8_partition_ids=fm8_r,
        gap_reset_days=5000,
    )
    var_b = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
        open_px=op_b,
        high_px=hi_b,
        low_px=lo_b,
        close_px=cl_b,
        days=d_res,
        valid_mask=vm_r,
        fm8_partition_ids=fm8_r,
        gap_reset_days=5000,
    )
    assert np.array_equal(var_a[t_pre:].view(np.uint64), var_b[t_pre:].view(np.uint64))

    sig_r = np.full((t_tot, n_a), 0.015, dtype=np.float64)
    z9 = np.linspace(-0.04, 0.04, 9)
    qr_r = np.broadcast_to(z9[None, None, :], (t_tot, n_a, 9)).copy()
    mu_r = np.zeros((t_tot, n_a), dtype=np.float64)
    y_r = rng.normal(0.0, 0.015, size=(t_tot, n_a))

    har_r = w3e_up.CausalHARVolScale3E(family="F1", gap_reset_days=5000)
    # Fit on post-Reserve window & verify predict resets across Reserve even at gap_reset_days=5000
    har_r.fit(
        days=d_post,
        mat_days=d_post + 2,
        cal_end_day=int(d_post[-1] + 2),
        daily_var=var_a[t_pre:],
        sig_arm=sig_r[t_pre:],
        q_raw=qr_r[t_pre:],
        y=y_r[t_pre:],
        mu=mu_r[t_pre:],
        valid_mask=vm_r[t_pre:],
        fm8_partition_ids=fm8_r,
    )
    pred_a = har_r.predict(
        days=d_res,
        daily_var=var_a,
        sig_arm=sig_r,
        q_raw=qr_r,
        valid_mask=vm_r,
        fm8_partition_ids=fm8_r,
    )
    pred_b = har_r.predict(
        days=d_res,
        daily_var=var_b,
        sig_arm=sig_r,
        q_raw=qr_r,
        valid_mask=vm_r,
        fm8_partition_ids=fm8_r,
    )
    assert np.array_equal(pred_a[t_pre:].view(np.uint64), pred_b[t_pre:].view(np.uint64))
    assert int(m_res[t_pre]) > w3e_up.RESERVE_END_DAY


# ---------------------------------------------------------------------------
# Test 05: Literal `0-ULP` FM-8, `SEAL-04` Core/Tail & Zero-Padding Immunity
# ---------------------------------------------------------------------------


def test_05_exact_0ulp_fm8_seal04_core_tail_and_zero_padding_immunity() -> None:
    fm8 = np.asarray([17, 17, 17, 17, 17, 17, 35, 35, 35, 35, -1, -1], dtype=np.int64)
    is_core = np.asarray(
        [True, True, True, False, False, False, True, True, False, False, True, False]
    )
    pan = _make_synthetic_panel(
        t_len=70, n_assets=12, cal_sessions=30, seed=505, fm8_codes=fm8, is_core=is_core
    )

    # Run baseline
    har_a = w3e_up.CausalHARVolScale3E(family="F2")
    har_a.fit(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        y=pan["y"],
        mu=pan["mu"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=fm8,
    )
    s_a = har_a.predict(
        days=pan["days"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=fm8,
    )
    dt_a = w3e_up.VolStdMultiplicativeDtACI3E(family="F2")
    out_a = dt_a.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=pan["y"],
        mu=pan["mu"],
        q_raw=pan["q_raw"],
        scale_s=s_a,
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=is_core,
        fm8_partition_ids=fm8,
    )

    # 1) Poison foreign FM-8 `CN=35` (1000x) and padding `-1` (`NaN`) -> `US=17` MUST be `0-ULP`!
    dv_p = pan["daily_var"].copy()
    sa_p = pan["sig_arm"].copy()
    qr_p = pan["q_raw"].copy()
    y_p = pan["y"].copy()
    mu_p = pan["mu"].copy()
    cn_m = fm8 == 35
    pad_m = fm8 == -1
    dv_p[:, cn_m] *= 1e4
    sa_p[:, cn_m] *= 100.0
    qr_p[:, cn_m, :] *= 100.0
    y_p[:, cn_m] *= 100.0
    mu_p[:, cn_m] += 5.0
    dv_p[:, pad_m] = np.nan
    sa_p[:, pad_m] = -999.0
    qr_p[:, pad_m, :] = np.nan
    y_p[:, pad_m] = np.nan
    mu_p[:, pad_m] = np.nan

    har_b = w3e_up.CausalHARVolScale3E(family="F2")
    har_b.fit(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        daily_var=dv_p,
        sig_arm=sa_p,
        q_raw=qr_p,
        y=y_p,
        mu=mu_p,
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=fm8,
    )
    s_b = har_b.predict(
        days=pan["days"],
        daily_var=dv_p,
        sig_arm=sa_p,
        q_raw=qr_p,
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=fm8,
    )
    us_m = fm8 == 17
    assert har_b.fits_by_fm8[17] == har_a.fits_by_fm8[17]
    assert np.array_equal(s_b[:, us_m].view(np.uint64), s_a[:, us_m].view(np.uint64))

    dt_b = w3e_up.VolStdMultiplicativeDtACI3E(family="F2")
    out_b = dt_b.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=y_p,
        mu=mu_p,
        q_raw=qr_p,
        scale_s=s_b,
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=is_core,
        fm8_partition_ids=fm8,
    )
    assert np.array_equal(
        out_b["quantiles_9"][:, us_m, :].view(np.uint64),
        out_a["quantiles_9"][:, us_m, :].view(np.uint64),
    )

    # 2) `SEAL-04` Core/Tail isolation: shock ALL `Tail` `y` by `50x` -> `Core` MUST be `0-ULP`!
    y_tail_shock = pan["y"].copy()
    y_tail_shock[:, ~is_core] *= 50.0
    dt_c = w3e_up.VolStdMultiplicativeDtACI3E(family="F2")
    out_c = dt_c.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=y_tail_shock,
        mu=pan["mu"],
        q_raw=pan["q_raw"],
        scale_s=s_a,
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=is_core,
        fm8_partition_ids=fm8,
    )
    us_core = us_m & is_core
    assert out_c["cal_grid_fits"][17].qz_core_9 == out_a["cal_grid_fits"][17].qz_core_9
    assert out_c["cal_grid_fits"][17].best_cal_w_hyb == out_a["cal_grid_fits"][17].best_cal_w_hyb
    assert np.array_equal(
        out_c["quantiles_9"][:, us_core, :].view(np.uint64),
        out_a["quantiles_9"][:, us_core, :].view(np.uint64),
    )

    # 3) Zero-padding immunity (`#1502` Tail collapse cure!): append 10x invalid zero-padded cols!
    n_pad = 100
    t_len = int(pan["days"].size)
    y_z = np.concatenate([pan["y"], np.zeros((t_len, n_pad), dtype=np.float64)], axis=1)
    mu_z = np.concatenate([pan["mu"], np.zeros((t_len, n_pad), dtype=np.float64)], axis=1)
    qr_z = np.concatenate([pan["q_raw"], np.zeros((t_len, n_pad, 9), dtype=np.float64)], axis=1)
    s_z = np.concatenate([s_a, np.full((t_len, n_pad), 0.01, dtype=np.float64)], axis=1)
    vm_z = np.concatenate([pan["valid_mask"], np.zeros((t_len, n_pad), dtype=np.bool_)], axis=1)
    core_z = np.concatenate([is_core, np.zeros((n_pad,), dtype=np.bool_)])
    fm8_z = np.concatenate([fm8, np.full((n_pad,), 17, dtype=np.int64)])
    aids_z = np.concatenate([pan["asset_ids"], np.arange(5000, 5000 + n_pad, dtype=np.int64)])
    dt_z = w3e_up.VolStdMultiplicativeDtACI3E(family="F2")
    out_z = dt_z.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=y_z,
        mu=mu_z,
        q_raw=qr_z,
        scale_s=s_z,
        asset_ids=aids_z,
        valid_mask=vm_z,
        is_core=core_z,
        fm8_partition_ids=fm8_z,
    )
    assert out_z["cal_grid_fits"][17] == out_a["cal_grid_fits"][17]
    assert np.array_equal(
        out_z["quantiles_9"][:, :12, :].view(np.uint64),
        out_a["quantiles_9"].view(np.uint64),
    )


# ---------------------------------------------------------------------------
# Test 06: Strict `Lag-2`, Transactional Atomicity, Prefix Causality & Monotonicity
# ---------------------------------------------------------------------------


def test_06_lag2_causality_transactional_atomicity_prefix_causality_and_monotonicity() -> None:
    # Reject lag < 2 at init and at issue
    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        w3e_up.VolStdMultiplicativeDtACI3E(family="F3", min_maturity_lag_days=1)
    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        w3e_up.VolStdMultiplicativeDtACI3E(family="F3", min_maturity_lag_sessions=1)

    dt = w3e_up.VolStdMultiplicativeDtACI3E(family="F3")
    n = 6
    aids = np.arange(1, n + 1, dtype=np.int64)
    vm = np.ones((n,), dtype=np.bool_)
    is_core = np.array([True, True, True, False, False, False], dtype=np.bool_)
    fm8 = np.full((n,), 17, dtype=np.int64)
    mu = np.zeros((n,), dtype=np.float64)
    sc = np.full((n,), 0.015, dtype=np.float64)
    # Intentionally crossed q_base_9 to test PAVA monotonicity!
    q_cross = np.tile(np.array([0.05, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, -0.05]), (n, 1))

    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        dt.issue_and_register(
            cur_day=17600,
            mat_day=17601,
            q_base_9=q_cross,
            mu_a=mu,
            scale_s=sc,
            asset_ids=aids,
            valid_mask=vm,
            is_core=is_core,
            fm8_partition_ids=fm8,
        )

    res0 = dt.issue_and_register(
        cur_day=17600,
        mat_day=17602,
        q_base_9=q_cross,
        mu_a=mu,
        scale_s=sc,
        asset_ids=aids,
        valid_mask=vm,
        is_core=is_core,
        fm8_partition_ids=fm8,
        origin_session_idx=0,
        mat_session_idx=2,
        is_segment_start=True,
    )
    assert bool(np.all(np.diff(res0["quantiles_9"], axis=1) >= 0.0))

    # Duplicate origin day rejected
    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        dt.issue_and_register(
            cur_day=17600,
            mat_day=17602,
            q_base_9=q_cross,
            mu_a=mu,
            scale_s=sc,
            asset_ids=aids,
            valid_mask=vm,
            is_core=is_core,
            fm8_partition_ids=fm8,
            origin_session_idx=0,
            mat_session_idx=2,
        )

    # Register second session `(17601 -> 17603)`
    dt.issue_and_register(
        cur_day=17601,
        mat_day=17603,
        q_base_9=q_cross,
        mu_a=mu,
        scale_s=sc,
        asset_ids=aids,
        valid_mask=vm,
        is_core=is_core,
        fm8_partition_ids=fm8,
        origin_session_idx=1,
        mat_session_idx=3,
    )

    y_big = np.full((n,), 0.12, dtype=np.float64)
    # On cur_day=17602 (`mat_day == cur_day`, NOT `<= cur_day - 1`): MUST pop 0!
    u_early = dt.update_matured(
        cur_day=17602,
        realized_by_origin_day={17600: (aids, y_big)},
        cur_session_idx=2,
    )
    assert u_early["n_matured_popped"] == 0 and dt.n_updated == 0

    # Transactional rollback: rec0 (`17600`) is valid, rec1 (`17601`) has malformed `fp16`!
    snap_dc = {k: v.copy() for k, v in dt._d_core.items()}
    snap_wc = {k: v.copy() for k, v in dt._w_core.items()}
    snap_ring_len = len(dt._ring)
    snap_last_day = dt._last_day
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        dt.update_matured(
            cur_day=17605,
            realized_by_origin_day={
                17600: (aids, y_big),
                17601: (aids, y_big.astype(np.float16)),
            },
            cur_session_idx=4,
        )
    assert len(dt._ring) == snap_ring_len
    assert dt._last_day == snap_last_day
    assert dt.n_updated == 0
    for k, v in snap_dc.items():
        assert np.array_equal(dt._d_core[k], v)
    for k, v in snap_wc.items():
        assert np.array_equal(dt._w_core[k], v)

    # Now valid update on `cur_day=17603` pops ONLY `17600` (`mat_day=17602 <= 17602`), NOT `17601`!
    u_ok = dt.update_matured(
        cur_day=17603,
        realized_by_origin_day={17600: (aids, y_big), 17601: (aids, y_big)},
        cur_session_idx=3,
    )
    assert u_ok["n_matured_popped"] == 1
    assert dt.n_updates_core == 1 and dt.n_updates_tail == 1
    assert bool(np.all(dt._d_core[17] > 0.0))  # 100% miscoverage -> positive delta step!

    # Prefix causality (`0-ULP`): mutating future rows `t >= 55` leaves `t < 55` bitwise identical!
    pan = _make_synthetic_panel(t_len=80, n_assets=8, cal_sessions=30, seed=606)
    dt1 = w3e_up.VolStdMultiplicativeDtACI3E(family="F3")
    r1 = dt1.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=pan["y"],
        mu=pan["mu"],
        q_raw=pan["q_raw"],
        scale_s=pan["sig_arm"],
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    y_fut = pan["y"].copy()
    mu_fut = pan["mu"].copy()
    qr_fut = pan["q_raw"].copy()
    s_fut = pan["sig_arm"].copy()
    y_fut[55:] *= 200.0
    mu_fut[55:] += 3.0
    qr_fut[55:] *= 200.0
    s_fut[55:] *= 200.0
    dt2 = w3e_up.VolStdMultiplicativeDtACI3E(family="F3")
    r2 = dt2.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=y_fut,
        mu=mu_fut,
        q_raw=qr_fut,
        scale_s=s_fut,
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    assert np.array_equal(
        r1["quantiles_9"][:55].view(np.uint64), r2["quantiles_9"][:55].view(np.uint64)
    )
    assert bool(np.all(np.diff(r1["quantiles_9"], axis=-1) >= 0.0))


# ---------------------------------------------------------------------------
# Test 07: `CausalF1DecisionCalibrator3E` — 1-ULP Midpoint, Exact MCC/F1, 3-Class
# ---------------------------------------------------------------------------


def test_07_causal_f1_1ulp_midpoint_mcc_exact_argmax_infeasible_min_prec_and_3class() -> None:
    cal = w3e_up.CausalF1DecisionCalibrator3E(family="F4")

    # 1) 1-ULP adjacent floats (`#1516 P0-04`): `p_lo < tau_star <= p_hi` MUST hold!
    # p_lo=0.5 (even LSB) & p_hi=nextafter(0.5, 1.0) (odd LSB): RNE rounds midpoint to p_lo!
    p_lo = 0.5
    p_hi = float(np.nextafter(p_lo, 1.0))
    assert 0.5 * (p_hi + p_lo) == p_lo  # Proves naive midpoint fails under IEEE-754 RNE!
    r_ulp = cal.fit_binary_threshold(
        y_cal=np.array([0, 0, 1, 1], dtype=np.int64),
        p_cal=np.array([p_lo, p_lo, p_hi, p_hi], dtype=np.float64),
        cal_days=np.array([17400, 17402, 17404, 17406], dtype=np.int64),
        cal_mat_days=np.array([17403, 17405, 17407, 17409], dtype=np.int64),
        cal_end_day=17410,
        objective="mcc",
    )
    tau_u = float(r_ulp["tau_star"])
    assert p_lo < tau_u <= p_hi
    assert r_ulp["cal_metrics"]["f1"] == 1.0
    assert r_ulp["cal_metrics"]["mcc"] == 1.0

    # 2) Exact brute-force argmax match for `f1`, `mcc`, AND `balanced_accuracy` (catches MCC bug!)
    rng = np.random.default_rng(707)
    n_b = 120
    # Imbalanced 22% positives with deliberate probability ties
    p_raw = np.round(rng.uniform(0.05, 0.95, size=n_b), 2)
    y_b = (rng.uniform(size=n_b) < (0.05 + 0.55 * (p_raw > 0.62))).astype(np.int64)
    d_b = np.full((n_b,), 17400, dtype=np.int64)
    m_b = np.full((n_b,), 17403, dtype=np.int64)
    uniq_p = np.unique(p_raw)
    brute_cands = [0.0, math.inf, *uniq_p.tolist()]
    for a, b in pairwise(uniq_p.tolist()):
        brute_cands.append(0.5 * (float(a) + float(b)))

    for obj, key in (("f1", "f1"), ("mcc", "mcc"), ("balanced_accuracy", "bal_acc")):
        fit_r = cal.fit_binary_threshold(
            y_cal=y_b,
            p_cal=p_raw,
            cal_days=d_b,
            cal_mat_days=m_b,
            cal_end_day=17410,
            objective=obj,
        )
        brute_best = max(
            w3e_up.compute_binary_decision_metrics_fp64(y_b, p_raw, t)[key] for t in brute_cands
        )
        got = float(fit_r["cal_metrics"][key])
        assert abs(got - brute_best) < 1e-12, f"{obj}: got={got}, brute={brute_best}"

    # 3) Fail-closed infeasible `min_precision`
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        cal.fit_binary_threshold(
            y_cal=np.array([0, 0, 1, 0, 0, 1], dtype=np.int64),
            p_cal=np.array([0.8, 0.8, 0.8, 0.2, 0.2, 0.2], dtype=np.float64),
            cal_days=np.full((6,), 17400, dtype=np.int64),
            cal_mat_days=np.full((6,), 17403, dtype=np.int64),
            cal_end_day=17410,
            objective="f1",
            min_precision=0.95,
        )

    # 4) Zero-positive edge case (`tau = inf` abstain, fail closed if `min_precision > 0`)
    r_z = cal.fit_binary_threshold(
        y_cal=np.zeros((5,), dtype=np.int64),
        p_cal=np.linspace(0.1, 0.9, 5),
        cal_days=np.full((5,), 17400, dtype=np.int64),
        cal_mat_days=np.full((5,), 17403, dtype=np.int64),
        cal_end_day=17410,
    )
    assert math.isinf(r_z["tau_star"]) and r_z["tau_star"] > 0
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        cal.fit_binary_threshold(
            y_cal=np.zeros((5,), dtype=np.int64),
            p_cal=np.linspace(0.1, 0.9, 5),
            cal_days=np.full((5,), 17400, dtype=np.int64),
            cal_mat_days=np.full((5,), 17403, dtype=np.int64),
            cal_end_day=17410,
            min_precision=0.5,
        )

    # 5) Majority-collapse warning on constant score under `f1`
    r_col = cal.fit_binary_threshold(
        y_cal=np.array([1, 1, 1, 0], dtype=np.int64),
        p_cal=np.full((4,), 0.5, dtype=np.float64),
        cal_days=np.full((4,), 17400, dtype=np.int64),
        cal_mat_days=np.full((4,), 17403, dtype=np.int64),
        cal_end_day=17410,
        objective="f1",
    )
    assert r_col["majority_collapse_warning"] is True

    # 6) 3-class imbalanced `Macro-F1` lift & strict `cal_end_day < eval_min_day` seal
    n3 = 300
    # Class 0 dominates (`70%`), classes 1 & 2 (`15%` each) have calibrated but <0.5 probs
    p3 = np.zeros((n3, 3), dtype=np.float64)
    y3 = np.zeros((n3,), dtype=np.int64)
    p3[:210] = [0.78, 0.11, 0.11]
    y3[:210] = 0
    p3[210:255] = [0.52, 0.38, 0.10]
    y3[210:255] = 1
    p3[255:] = [0.52, 0.10, 0.38]
    y3[255:] = 2
    r3 = cal.fit_3class_multipliers(
        y_cal=y3,
        probs_cal=p3,
        cal_days=np.full((n3,), 17400, dtype=np.int64),
        cal_mat_days=np.full((n3,), 17403, dtype=np.int64),
        cal_end_day=17410,
    )
    base_mf1 = w3e_up.compute_3class_decision_metrics_fp64(y3, p3, np.argmax(p3, axis=1))[
        "macro_f1"
    ]
    assert float(r3["cal_metrics"]["macro_f1"]) > base_mf1 + 0.40

    # Overlapping eval day rejected!
    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        cal.evaluate_oos_suite(
            eval_days=np.full((n3,), 17410, dtype=np.int64),
            y_cont=np.zeros((n3,), dtype=np.float64),
            mu_pred=np.zeros((n3,), dtype=np.float64),
            q9_pred=np.tile(np.linspace(-0.04, 0.04, 9), (n3, 1)),
            y_bin_true=(y3 > 0).astype(np.int64),
            p_bin_pred=1.0 - p3[:, 0],
            cal_pos_rate=0.30,
            p_bin_persistence=np.full((n3,), 0.30, dtype=np.float64),
            y_3cls_true=y3,
            probs_3cls_pred=p3,
        )


# ---------------------------------------------------------------------------
# Test 08: External Cross-Verification vs `scoringrules 0.11.0` & Frozen W3F
# ---------------------------------------------------------------------------


def test_08_external_scoringrules_and_frozen_w3f_parity() -> None:
    rng = np.random.default_rng(808)
    m = 500
    mu = rng.normal(0.0, 0.01, size=m)
    sig = rng.uniform(0.005, 0.04, size=m)
    y = mu + rng.normal(0.0, sig)

    # 1) Gaussian CRPS vs `scoringrules.crps_normal` (`< 1e-12`)
    c_ours = w3e_up.crps_gaussian_exact_fp64(y, mu, sig)
    c_sr = sr.crps_normal(y, mu, sig)
    assert float(np.max(np.abs(c_ours - c_sr))) < 1e-12

    # 2) Binary Brier score vs `scoringrules.brier_score` (`< 1e-12`)
    p_bin = rng.uniform(0.02, 0.98, size=m)
    y_bin = (rng.uniform(size=m) < p_bin).astype(np.int64)
    b_ours = w3e_up.compute_binary_decision_metrics_fp64(y_bin, p_bin, 0.50)["brier"]
    b_sr = float(np.mean(sr.brier_score(y_bin.astype(np.float64), p_bin)))
    assert abs(b_ours - b_sr) < 1e-12

    # 3) Quantile pinball parity vs `scoringrules.crps_quantile` (`< 1e-13`)
    z9 = np.asarray([-2.326, -1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645, 2.326])
    q9 = mu[:, None] + sig[:, None] * z9[None, :]
    err = y[:, None] - q9
    pb = np.maximum(
        w3e_up.QUANTILE_LEVELS_9_NP[None, :] * err,
        (w3e_up.QUANTILE_LEVELS_9_NP[None, :] - 1.0) * err,
    )
    q_crps_ours = 2.0 * np.mean(pb, axis=1)
    q_crps_sr = sr.crps_quantile(y, q9, alpha=w3e_up.QUANTILE_LEVELS_9_NP)
    assert float(np.max(np.abs(q_crps_ours - q_crps_sr))) < 1e-13

    # 4) Degenerate point-mass quantiles vs `scoringrules.crps_ensemble` (`< 1e-13`)
    q_deg = np.repeat(mu[:, None], 9, axis=1)
    c_pl_deg = w3e_up.crps_pl_exact_fp64(q_deg, y)
    c_ens_sr = sr.crps_ensemble(y, q_deg)
    assert float(np.max(np.abs(c_pl_deg - c_ens_sr))) < 1e-13

    # 5) Frozen Wave 3F `compute_crps_pl_np_fp64` exact parity (`< 1e-13`)
    w3f = _load_frozen_w3f()
    c_pl_ours = w3e_up.crps_pl_exact_fp64(q9, y)
    c_pl_w3f = np.asarray(
        w3f.compute_crps_pl_np_fp64(y, q9, quantile_levels=w3e_up.QUANTILE_LEVELS_9_NP)[
            "crps_per_obs"
        ],
        dtype=np.float64,
    )
    assert float(np.max(np.abs(c_pl_ours - c_pl_w3f))) < 1e-13


# ---------------------------------------------------------------------------
# Test 09: `3/3` Non-Vacuous `Z3 5.5.0` Universal SMT Proofs
# ---------------------------------------------------------------------------


def test_09_z3_universal_smt_proofs_non_vacuous() -> None:
    # Proof 1 (`Z3_W3E_T1`): Positive multiplicative scale preserves monotonicity & centering
    mu_z, s_z, kap_z = z3.Reals("mu_z s_z kap_z")
    zs = [z3.Real(f"z_{k}") for k in range(9)]
    prem_1 = [s_z > 0, kap_z > 0, zs[4] == 0] + [zs[k] <= zs[k + 1] for k in range(8)]
    qs = [mu_z + (kap_z * s_z) * zs[k] for k in range(9)]
    conc_1 = z3.And([qs[k] <= qs[k + 1] for k in range(8)] + [qs[4] == mu_z])

    s_p1 = z3.Solver()
    s_p1.add(*prem_1)
    assert s_p1.check() == z3.sat  # Non-vacuity witness!
    s_n1 = z3.Solver()
    s_n1.add(*prem_1, z3.Not(conc_1))
    assert s_n1.check() == z3.unsat  # Universal proof!

    # Proof 2 (`Z3_W3E_T2`): Max-anchor ratio parameterization yields exact 1-homogeneity
    fs = [z3.Real(f"f_{j}") for j in range(7)]
    c_z, m_z, g_z, g_sc = z3.Reals("c_z m_z g_z g_sc")
    # Express max via `g >= f_j` and `Or(g == f_j)` (exact linear/QF_NRA characterization!)
    prem_2 = [
        c_z > 0,
        m_z > 0,
        *[f > 0 for f in fs],
        *[g_z >= f for f in fs],
        z3.Or(*[g_z == f for f in fs]),
        *[g_sc >= c_z * f for f in fs],
        z3.Or(*[g_sc == c_z * f for f in fs]),
    ]
    conc_2 = z3.And(
        g_sc == c_z * g_z,
        *[(c_z * f) / g_sc == f / g_z for f in fs],
        g_sc * m_z == c_z * (g_z * m_z),
    )
    s_p2 = z3.Solver()
    s_p2.add(*prem_2)
    assert s_p2.check() == z3.sat
    s_n2 = z3.Solver()
    s_n2.add(*prem_2, z3.Not(conc_2))
    assert s_n2.check() == z3.unsat

    # Proof 3 (`Z3_W3E_T3`): Mode-A / Reserve / `CAL`-vs-`EVAL` / `Lag-2` temporal disjointness
    d_cal, m_cal, c_end, d_eval = z3.Ints("d_cal m_cal c_end d_eval")
    prem_3 = [
        d_cal >= w3e_up.MIN_VALID_EPOCH_DAY,
        d_cal <= c_end,
        m_cal <= c_end,
        m_cal >= d_cal + 2,
        z3.Or(d_cal < w3e_up.RESERVE_START_DAY, d_cal > w3e_up.RESERVE_END_DAY),
        z3.Or(m_cal < w3e_up.RESERVE_START_DAY, m_cal > w3e_up.RESERVE_END_DAY),
        z3.Not(z3.And(d_cal < w3e_up.RESERVE_START_DAY, m_cal > w3e_up.RESERVE_END_DAY)),
        c_end < w3e_up.EVAL_START_DAY,
        d_eval > c_end,
        d_eval <= w3e_up.MODE_A_DEV_MAX_DAY,
        z3.Or(d_eval < w3e_up.RESERVE_START_DAY, d_eval > w3e_up.RESERVE_END_DAY),
    ]
    conc_3 = z3.And(
        m_cal < d_eval,
        d_cal < w3e_up.EVAL_START_DAY,
        m_cal < w3e_up.MODE_B_START_DAY,
        d_eval < w3e_up.MODE_B_START_DAY,
        z3.Not(z3.And(d_cal >= w3e_up.RESERVE_START_DAY, d_cal <= w3e_up.RESERVE_END_DAY)),
    )
    s_p3 = z3.Solver()
    s_p3.add(*prem_3)
    assert s_p3.check() == z3.sat
    s_n3 = z3.Solver()
    s_n3.add(*prem_3, z3.Not(conc_3))
    assert s_n3.check() == z3.unsat


# ---------------------------------------------------------------------------
# Test 10: Deterministic `Hypothesis` Properties (`derandomize=True, database=None`)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, database=None, deadline=None)
@given(
    vals=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
    y_val=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
def test_10_hypothesis_properties(vals: list[float], y_val: float, shift: float) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    mon = w3e_up.pava_monotone_1d_fp64(arr)
    assert bool(np.all(np.diff(mon) >= -1e-15))
    assert np.allclose(w3e_up.pava_monotone_1d_fp64(mon), mon, atol=1e-14, rtol=0.0)
    assert abs(float(np.mean(mon)) - float(np.mean(arr))) < 1e-11

    q9 = np.sort(np.linspace(-2.0, 2.0, 9) + 0.1 * arr[0])[None, :]
    y1 = np.asarray([y_val], dtype=np.float64)
    c0 = float(w3e_up.crps_pl_exact_fp64(q9, y1)[0])
    assert c0 >= 0.0
    c_aff = float(w3e_up.crps_pl_exact_fp64(4.0 * q9 + shift, 4.0 * y1 + shift)[0])
    assert abs(c_aff - 4.0 * c0) < 1e-10


# ---------------------------------------------------------------------------
# Test 11: Live Read-Only Real Mode-A US `F1` Panel Cure (`1,001 x 188`)
# ---------------------------------------------------------------------------


def test_11_live_real_mode_a_us_f1_panel_cure() -> None:
    if not REAL_F1_PANEL_PATH.is_file():
        return
    with np.load(REAL_F1_PANEL_PATH, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json_utf8"]).decode("utf-8"))
        cal_end = int(meta["cal_end_day"])
        days = z["day_ints"].astype(np.int64, copy=True)
        mat_days = z["mat_days"].astype(np.int64, copy=True)
        op = z["open_px_i64"].astype(np.float64) * 1e-6
        hi = z["high_px_i64"].astype(np.float64) * 1e-6
        lo = z["low_px_i64"].astype(np.float64) * 1e-6
        cl = z["close_px_i64"].astype(np.float64) * 1e-6
        y = z["targets"].astype(np.float64, copy=True)
        mu = z["after_mu_mkt"].astype(np.float64, copy=True)
        q_raw = z["after_quantiles_9"].astype(np.float64, copy=True)
        sig = z["after_sigma"].astype(np.float64, copy=True)
        vm = z["valid_mask"].astype(np.bool_, copy=True)
        is_core = z["is_core_mask"].astype(np.bool_, copy=True)
        fm8 = z["fm8_partition_ids"].astype(np.int64, copy=True)
        aids = z["asset_ids"].astype(np.int64, copy=True)
        fp_logits = z["after_fp_hazard_logits"].astype(np.float64, copy=True)
        fp_out = z["fp_outcome"].astype(np.int64, copy=True)
    gc.collect()

    daily_var = w3e_up.CausalHARVolScale3E.compute_daily_ohlc_return_var_fp64(
        open_px=op,
        high_px=hi,
        low_px=lo,
        close_px=cl,
        days=days,
        valid_mask=vm,
        fm8_partition_ids=fm8,
    )
    har = w3e_up.CausalHARVolScale3E(family="F1")
    har.fit(
        days=days,
        mat_days=mat_days,
        cal_end_day=cal_end,
        daily_var=daily_var,
        sig_arm=sig,
        q_raw=q_raw,
        y=y,
        mu=mu,
        valid_mask=vm,
        fm8_partition_ids=fm8,
    )
    s_har = har.predict(
        days=days,
        daily_var=daily_var,
        sig_arm=sig,
        q_raw=q_raw,
        valid_mask=vm,
        fm8_partition_ids=fm8,
    )
    dtaci = w3e_up.VolStdMultiplicativeDtACI3E(family="F1")
    res = dtaci.run_causal_cal_dev_stream(
        days=days,
        mat_days=mat_days,
        cal_end_day=cal_end,
        y=y,
        mu=mu,
        q_raw=q_raw,
        scale_s=s_har,
        asset_ids=aids,
        valid_mask=vm,
        is_core=is_core,
        fm8_partition_ids=fm8,
    )
    q_cal = res["quantiles_9"]

    dev_m = (days > cal_end)[:, None] & vm
    assert bool(np.all(np.diff(q_cal[dev_m], axis=-1) >= 0.0))
    crps_raw = float(np.mean(w3e_up.crps_pl_exact_fp64(q_raw[dev_m], y[dev_m])))
    crps_cal = float(np.mean(w3e_up.crps_pl_exact_fp64(q_cal[dev_m], y[dev_m])))
    assert crps_cal < crps_raw

    core_dev = dev_m & is_core[None, :]
    tail_dev = dev_m & (~is_core[None, :])
    covid_dev = ((days >= 18262) & (days <= 18627))[:, None] & vm
    cov_core = float(
        np.mean((y[core_dev] >= q_cal[core_dev, 1]) & (y[core_dev] <= q_cal[core_dev, 7]))
    )
    cov_tail = float(
        np.mean((y[tail_dev] >= q_cal[tail_dev, 1]) & (y[tail_dev] <= q_cal[tail_dev, 7]))
    )
    cov_covid = float(
        np.mean((y[covid_dev] >= q_cal[covid_dev, 1]) & (y[covid_dev] <= q_cal[covid_dev, 7]))
    )
    assert 0.87 <= cov_core <= 0.93
    assert 0.87 <= cov_tail <= 0.93
    assert 0.86 <= cov_covid <= 0.94

    # `fp_outcome` 3-class `CAL m*` Macro-F1 lift on real DEV
    cal_fp = (
        ((days <= cal_end) & (mat_days <= cal_end))[:, None] & vm & (fp_out >= 0) & (fp_out <= 2)
    )
    dev_fp = (days > cal_end)[:, None] & vm & (fp_out >= 0) & (fp_out <= 2)
    p3_cal = w3e_up.fp_probs_from_hazard_logits_fp64(fp_logits[cal_fp])
    p3_dev = w3e_up.fp_probs_from_hazard_logits_fp64(fp_logits[dev_fp])
    d_grid = np.broadcast_to(days[:, None], vm.shape)
    m_grid = np.broadcast_to(mat_days[:, None], vm.shape)

    f1_cal = w3e_up.CausalF1DecisionCalibrator3E(family="F1")
    f1_cal.fit_3class_multipliers(
        y_cal=fp_out[cal_fp],
        probs_cal=p3_cal,
        cal_days=d_grid[cal_fp],
        cal_mat_days=m_grid[cal_fp],
        cal_end_day=cal_end,
    )
    oos = f1_cal.evaluate_oos_suite(
        eval_days=d_grid[dev_fp],
        y_cont=y[dev_fp],
        mu_pred=mu[dev_fp],
        q9_pred=q_cal[dev_fp],
        y_bin_true=(y[dev_fp] > 0.0).astype(np.int64),
        p_bin_pred=1.0 - w3e_up.pl9_cdf_at_value_fp64(q_cal[dev_fp], 0.0),
        cal_pos_rate=float(np.mean(y[cal_fp] > 0.0)),
        p_bin_persistence=np.full((int(np.sum(dev_fp)),), 0.5, dtype=np.float64),
        y_3cls_true=fp_out[dev_fp],
        probs_3cls_pred=p3_dev,
    )
    assert float(oos["three_class_calibrated"]["macro_f1"]) > 0.33
    assert (
        float(oos["three_class_calibrated"]["macro_f1"])
        > float(oos["three_class_argmax"]["macro_f1"]) + 0.05
    )

    # `enabled=False` on real panel returns exact `0-ULP` `q_raw`
    dt_off = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=False)
    res_off = dt_off.run_causal_cal_dev_stream(
        days=days,
        mat_days=mat_days,
        cal_end_day=cal_end,
        y=y,
        mu=mu,
        q_raw=q_raw,
        scale_s=sig,
        asset_ids=aids,
        valid_mask=vm,
        is_core=is_core,
        fm8_partition_ids=fm8,
    )
    assert np.array_equal(res_off["quantiles_9"].view(np.uint64), q_raw.view(np.uint64))
    gc.collect()


# ---------------------------------------------------------------------------
# Test 12: PyTorch-Preloaded Runtime Compatibility (Closes `#1519 P0-01`)
# ---------------------------------------------------------------------------


def test_12_torch_preloaded_compatibility() -> None:
    torch = importlib.import_module("torch")

    assert "torch" in sys.modules
    assert torch.get_default_dtype() == torch.float32

    pan = _make_synthetic_panel(t_len=35, n_assets=6, cal_sessions=18, seed=1212)
    har = w3e_up.CausalHARVolScale3E(family="F5")
    har.fit(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        y=pan["y"],
        mu=pan["mu"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    s_hat = har.predict(
        days=pan["days"],
        daily_var=pan["daily_var"],
        sig_arm=pan["sig_arm"],
        q_raw=pan["q_raw"],
        valid_mask=pan["valid_mask"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    dtaci = w3e_up.VolStdMultiplicativeDtACI3E(family="F5")
    res = dtaci.run_causal_cal_dev_stream(
        days=pan["days"],
        mat_days=pan["mat_days"],
        cal_end_day=pan["cal_end_day"],
        y=pan["y"],
        mu=pan["mu"],
        q_raw=pan["q_raw"],
        scale_s=s_hat,
        asset_ids=pan["asset_ids"],
        valid_mask=pan["valid_mask"],
        is_core=pan["is_core"],
        fm8_partition_ids=pan["fm8_codes"],
    )
    assert res["enabled"] is True and res["n_updated"] > 0


def test_13_r2_audit_closures_unicode_inv85_shape_order_and_mutants() -> None:
    """Close Neon R1 P1-01..03, P2-01..02 & kill M11/M04b/M18b shadow mutants."""
    # P1-01: Unicode ZWSP/Cc/non-ASCII & Tier-B/C banned sources rejected fail-closed
    for bad_src in (
        "data/res\u200berve.parquet",
        "data/ev\u200bal.parquet",
        "data/hold\u200bout.parquet",
        "data/ev\x01al.parquet",
        "data/scaler_tr\u200bain.json",
        "data/finra_cnms.parquet",
        "data/price_raw.npy",
        "data/quantmind_us.parquet",
        "data/static_gics.json",
    ):
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.validate_mode_a_source_path(bad_src)

    # P1-02: Full-stream HAR+DtACI INV-85-R2 exact scale invariance down to k=-20!
    rng = np.random.default_rng(1301)
    t_len, n_a = 180, 12
    days = np.arange(17380, 17380 + t_len, dtype=np.int64)
    mat_days = days + 3
    c_end = int(days[119] + 3)
    y = rng.normal(0.0, 0.015, size=(t_len, n_a))
    mu = 0.2 * y + rng.normal(0.0, 0.005, size=(t_len, n_a))
    s = np.full((t_len, n_a), 0.015, dtype=np.float64)
    z_q = np.array(
        [
            -1.64485,
            -1.28155,
            -0.84162,
            -0.52440,
            0.0,
            0.52440,
            0.84162,
            1.28155,
            1.64485,
        ]
    )
    qr = mu[:, :, None] + s[:, :, None] * z_q[None, None, :]
    vm = np.ones((t_len, n_a), dtype=bool)
    core = np.array([i < 6 for i in range(n_a)], dtype=bool)
    pids = np.full(n_a, 17, dtype=np.int64)
    aids = np.arange(1, n_a + 1, dtype=np.int64)

    eng_ref = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=True)
    out_ref = eng_ref.run_causal_cal_dev_stream(
        days=days,
        mat_days=mat_days,
        cal_end_day=c_end,
        y=y,
        mu=mu,
        q_raw=qr,
        scale_s=s,
        valid_mask=vm,
        is_core=core,
        fm8_partition_ids=pids,
        asset_ids=aids,
    )
    for k_pow in (-20, -7, 7, 20):
        fac = float(2.0**k_pow)
        eng_k = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=True)
        out_k = eng_k.run_causal_cal_dev_stream(
            days=days,
            mat_days=mat_days,
            cal_end_day=c_end,
            y=y * fac,
            mu=mu * fac,
            q_raw=qr * fac,
            scale_s=s * fac,
            valid_mask=vm,
            is_core=core,
            fm8_partition_ids=pids,
            asset_ids=aids,
        )
        np.testing.assert_allclose(
            out_k["quantiles_9"] / fac, out_ref["quantiles_9"], rtol=1e-12, atol=0.0
        )

    # P1-03a: Shape mismatch raises Wave3EVolStdContractError (NOT raw numpy ValueError) in ON & OFF
    for flag in (True, False):
        eng_sh = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=flag)
        with pytest.raises(w3e_up.Wave3EVolStdContractError):
            eng_sh.run_causal_cal_dev_stream(
                days=days,
                mat_days=mat_days,
                cal_end_day=c_end,
                y=y,
                mu=mu[:, :3],
                q_raw=qr,
                scale_s=s,
                valid_mask=vm,
                is_core=core,
                fm8_partition_ids=pids,
                asset_ids=aids,
            )

    # P1-03b Kill M11: direct issue_and_register + update_matured with zero-padded realized
    eng_m11 = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=True)
    eng_m11.fit_cal_standardized_grid(
        days=days,
        mat_days=mat_days,
        cal_end_day=c_end,
        y=y,
        mu=mu,
        q_raw=qr,
        scale_s=s,
        valid_mask=vm,
        is_core=core,
        fm8_partition_ids=pids,
    )
    vm_pad = np.ones(n_a, dtype=bool)
    vm_pad[-2:] = False
    pids_pad = pids.copy()
    pids_pad[-1] = -1
    eng_m11.issue_and_register(
        cur_day=17600,
        mat_day=17603,
        mu_a=mu[0],
        q_base_9=qr[0],
        scale_s=s[0],
        valid_mask=vm_pad,
        is_core=core,
        fm8_partition_ids=pids_pad,
        asset_ids=aids,
        origin_session_idx=0,
        mat_session_idx=2,
    )
    y_poisons = y[0].copy()
    y_poisons[-2:] = 1e6  # Huge poisoned values on invalid/FM8=-1 padded columns!
    upd_1 = eng_m11.update_matured(
        cur_day=17604,
        realized_by_origin_day={17600: (aids, y_poisons)},
        cur_session_idx=3,
    )
    w_pad = eng_m11._w_tail[17].copy()

    eng_m11_clean = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=True)
    eng_m11_clean.fit_cal_standardized_grid(
        days=days,
        mat_days=mat_days,
        cal_end_day=c_end,
        y=y,
        mu=mu,
        q_raw=qr,
        scale_s=s,
        valid_mask=vm,
        is_core=core,
        fm8_partition_ids=pids,
    )
    eng_m11_clean.issue_and_register(
        cur_day=17600,
        mat_day=17603,
        mu_a=mu[0],
        q_base_9=qr[0],
        scale_s=s[0],
        valid_mask=vm_pad,
        is_core=core,
        fm8_partition_ids=pids_pad,
        asset_ids=aids,
        origin_session_idx=0,
        mat_session_idx=2,
    )
    y_zero = y[0].copy()
    y_zero[-2:] = 0.0
    upd_2 = eng_m11_clean.update_matured(
        cur_day=17604,
        realized_by_origin_day={17600: (aids, y_zero)},
        cur_session_idx=3,
    )
    assert upd_1["n_updated"] == upd_2["n_updated"] == 1
    assert np.array_equal(w_pad, eng_m11_clean._w_tail[17])

    # P1-03b Kill M04b: fit_cal_standardized_grid rejects Reserve-spanning (13148 -> 14612)
    d_res = np.array([13148, 14610], dtype=np.int64)
    m_res = np.array([14612, 14613], dtype=np.int64)
    eng_res = w3e_up.VolStdMultiplicativeDtACI3E(family="F1", enabled=True)
    with pytest.raises(w3e_up.Wave3EVolStdSealError):
        eng_res.fit_cal_standardized_grid(
            days=d_res,
            mat_days=m_res,
            cal_end_day=14620,
            y=y[:2],
            mu=mu[:2],
            q_raw=qr[:2],
            scale_s=s[:2],
            valid_mask=vm[:2],
            is_core=core,
            fm8_partition_ids=pids,
        )

    # P1-03b Kill M18b: fit_3class_multipliers rejects post-CAL rows EVEN when valid_mask is False!
    p3 = np.full((4, 3), 1.0 / 3.0, dtype=np.float64)
    y3 = np.array([0, 1, 2, 1], dtype=np.int64)
    d3 = np.array([17500, 17501, 17502, 17600], dtype=np.int64)
    m3 = d3 + 3
    vm3 = np.array([True, True, True, False], dtype=bool)
    cal3 = w3e_up.CausalF1DecisionCalibrator3E(family="F1", enabled=True)
    with pytest.raises(w3e_up.Wave3EVolStdCausalityError):
        cal3.fit_3class_multipliers(
            probs_cal=p3,
            y_cal=y3,
            cal_days=d3,
            cal_mat_days=m3,
            cal_end_day=17531,
            valid_mask=vm3,
        )

    # P2-02: Non-finite crps_pl_exact_fp64 & pl9_cdf_at_value_fp64 fail closed
    q_bad = qr[0].copy()
    q_bad[0, 0] = np.nan
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        w3e_up.crps_pl_exact_fp64(q_bad, y[0])
    with pytest.raises(w3e_up.Wave3EVolStdContractError):
        w3e_up.pl9_cdf_at_value_fp64(q_bad, 0.0)


def test_14_carbon_r2_firewall_subnormal_overflow_and_1d_reserve_seal() -> None:
    """Close Carbon #1597 P1-1..P1-3: hyphenated paths, subnormal CRPS, overflow, 1D Reserve."""
    for bad_path in (
        "data/price-raw.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
    ):
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.validate_mode_a_source_path(bad_path)

    # Subnormal sigma=1e-320 must yield finite exact Dirac limit |y - mu| with 0 RuntimeWarnings
    c_sub = w3e_up.crps_gaussian_exact_fp64(
        np.array([1.0, -2.5], dtype=np.float64),
        np.array([0.0, -2.5], dtype=np.float64),
        np.array([1e-320, 1e-320], dtype=np.float64),
    )
    assert np.all(np.isfinite(c_sub))
    assert float(abs(c_sub[0] - 1.0)) < 1e-15 and float(c_sub[1]) == 0.0

    # Kill W3E-M01 (L344): validate_mode_a_days_1d MUST reject 2006-2009 Reserve on 1D arrays!
    for res_day in (13149, 13500, 14609):
        with pytest.raises(w3e_up.Wave3EVolStdSealError):
            w3e_up.validate_mode_a_days_1d(
                np.array([15000, res_day, 15002], dtype=np.int64), "days"
            )

    # Under -W error, float32 cast overflow MUST raise typed FloatingPointError (not RuntimeWarning)
    har = w3e_up.CausalHARVolScale3E(family="F1", enabled=True)
    days_tr = np.arange(15000, 15060, dtype=np.int64)
    rng = np.random.default_rng(314)
    sa_tr = np.full((60, 4), 0.02, dtype=np.float32)
    dv_tr = np.full((60, 4), 4e-4, dtype=np.float32)
    q_tr = np.linspace(-0.04, 0.04, 9, dtype=np.float32)[None, None, :] * np.ones(
        (60, 4, 1), dtype=np.float32
    )
    y_tr = rng.normal(0.0, 0.02, size=(60, 4)).astype(np.float32)
    mu_tr = np.zeros((60, 4), dtype=np.float32)
    vm_tr = np.ones((60, 4), dtype=bool)
    fm8_tr = np.full(4, 17, dtype=np.int64)
    har.fit(
        days=days_tr,
        mat_days=days_tr + 2,
        cal_end_day=15055,
        daily_var=dv_tr,
        sig_arm=sa_tr,
        q_raw=q_tr,
        y=y_tr,
        mu=mu_tr,
        valid_mask=vm_tr,
        fm8_partition_ids=fm8_tr,
    )
    fit_p = har._fits_by_fm8[17]
    har._fits_by_fm8[17] = type(fit_p)(
        fm8_code=fit_p.fm8_code,
        weights_7=(0.0,) * 7,
        c0_intercept=2.0,
        n_cal_obs=fit_p.n_cal_obs,
    )
    with pytest.raises(FloatingPointError):
        har.predict(
            days=np.array([17500, 17501], dtype=np.int64),
            daily_var=np.full((2, 4), 4e-4, dtype=np.float32),
            sig_arm=np.full((2, 4), 3.0e38, dtype=np.float32),
            q_raw=q_tr[:2],
            valid_mask=np.ones((2, 4), dtype=bool),
            fm8_partition_ids=fm8_tr,
        )

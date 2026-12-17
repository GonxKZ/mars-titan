#!/usr/bin/env python3
"""Comprehensive `-W error` verification suite for `v15_gpu_campaign_telemetry_hook.py`."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import mars_titan.ops.v15_gpu_campaign_telemetry_hook as hook_mod
import mars_titan.ops.v15_live_tui_monitor as monitor_mod


def _eval_actual_binary_metrics(
    probs: np.ndarray, labels: np.ndarray, tau: float
) -> tuple[float, float, float]:
    yhat = probs >= tau
    tp = int(np.sum((labels == 1) & yhat))
    fp = int(np.sum((labels == 0) & yhat))
    fn = int(np.sum((labels == 1) & (~yhat)))
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return f1, prec, rec


def test_01_zero_torch_import_and_static_hygiene() -> None:
    """Verify pure-NumPy importability (`0` torch/triton), `0` bare asserts, `0` BOM/CRLF."""
    target = Path(hook_mod.__file__).resolve()
    raw = target.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\x0d\x0a" not in raw
    tree = ast.parse(raw.decode("utf-8"), filename=str(target))
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
            assert "orjson" not in names
            assert "nvitop" not in names
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("orjson")
            assert not node.module.startswith("nvitop")

    # Fresh isolated subprocess blocking torch & triton imports completely
    probe_code = (
        "import importlib.abc, sys\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in ('torch', 'triton'):\n"
        "            raise ImportError('blocked')\n"
        "sys.meta_path.insert(0, _Block())\n"
        "sys.path.insert(0, " + repr(str(Path(__file__).resolve().parents[2] / "src")) + ")\n"
        "import mars_titan.ops.v15_gpu_campaign_telemetry_hook as m\n"
        "assert 'torch' not in sys.modules and 'triton' not in sys.modules\n"
        "assert m.validate_standalone_family('f3') == 'F3'\n"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0


def test_02_causal_f1_threshold_anti_cheat_and_premask_seals() -> None:
    """Verify causal validation-only threshold fit, pre-mask seals (5/5), and `#1934` guards."""
    rng = np.random.default_rng(2026)
    n = 300
    days_val = np.linspace(16000, 17149, n, dtype=np.int64)
    y_cont = rng.normal(0.0, 0.02, size=n).astype(np.float64)
    y_bin = (y_cont > 0.0).astype(np.int64)
    logits = 2.0 * (y_cont / 0.02) + rng.normal(0.0, 0.8, size=n)
    probs = (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)

    art = hook_mod.fit_causal_f1_threshold_fp64(probs, y_bin, days_val, eval_start_day=17150)
    assert 0.0 <= art.tau_star <= 1.0
    assert art.val_max_day == 17149
    assert art.eval_start_day == 17150
    assert art.val_f1 > 0.65
    assert art.lena_fixed_point_tau == pytest.approx(0.5 * art.val_f1)
    f1_a, p_a, r_a = _eval_actual_binary_metrics(probs, y_bin, art.tau_star)
    assert art.val_f1 == pytest.approx(f1_a, abs=1e-12)
    assert art.val_precision == pytest.approx(p_a, abs=1e-12)
    assert art.val_recall == pytest.approx(r_a, abs=1e-12)

    # Anti-cheat: eval_start_day <= val_max_day MUST fail closed!
    with pytest.raises(hook_mod.TelemetryAntiCheatError):
        hook_mod.fit_causal_f1_threshold_fp64(probs, y_bin, days_val, eval_start_day=17149)
    with pytest.raises(hook_mod.TelemetryAntiCheatError):
        hook_mod.validate_causal_threshold_split(
            np.array([17000, 17500], dtype=np.int64),
            np.array([17500, 18000], dtype=np.int64),
        )

    # Temporal seals: Reserve (13149..14609), out-of-bounds (18628), sealed (19723), pre-1926
    for bad_day in (13149, 14000, 14609, 18628, 19723, -16072):
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.fit_causal_f1_threshold_fp64(
                probs[:4],
                y_bin[:4],
                np.array([15000, 15001, 15002, bad_day], dtype=np.int64),
                eval_start_day=18000,
            )

    # P0-03A: ALL 5 temporal-seal bypasses behind valid_mask=False / NaN / p=1.5 / y=2 fail closed!
    base_p = np.array([0.8, 0.7, 0.2, 0.1], dtype=np.float64)
    base_y = np.array([1, 1, 0, 0], dtype=np.int64)
    vm_hide_last = np.array([True, True, True, False], dtype=np.bool_)
    with pytest.raises(hook_mod.TelemetrySealError):
        hook_mod.fit_causal_f1_threshold_fp64(
            base_p,
            base_y,
            np.array([15000, 15001, 15002, 19723], dtype=np.int64),
            eval_start_day=17500,
            valid_mask=vm_hide_last,
        )
    with pytest.raises(hook_mod.TelemetrySealError):
        hook_mod.fit_causal_f1_threshold_fp64(
            base_p,
            base_y,
            np.array([15000, 15001, 15002, 13500], dtype=np.int64),
            eval_start_day=17500,
            valid_mask=vm_hide_last,
        )
    with pytest.raises(hook_mod.TelemetrySealError):
        hook_mod.fit_causal_f1_threshold_fp64(
            np.array([0.8, 0.7, 0.2, float("nan")], dtype=np.float64),
            base_y,
            np.array([15000, 15001, 15002, 19723], dtype=np.int64),
            eval_start_day=17500,
        )
    with pytest.raises(hook_mod.TelemetryAntiCheatError):
        hook_mod.fit_causal_f1_threshold_fp64(
            np.array([0.8, 0.7, 0.2, 1.5], dtype=np.float64),
            base_y,
            np.array([15000, 15001, 15002, 18000], dtype=np.int64),
            eval_start_day=17500,
        )
    with pytest.raises(hook_mod.TelemetrySealError):
        hook_mod.fit_causal_f1_threshold_fp64(
            base_p,
            np.array([1, 1, 0, 2], dtype=np.int64),
            np.array([15000, 15001, 15002, 19723], dtype=np.int64),
            eval_start_day=17500,
        )

    # Unmasked invalid probs/labels MUST fail closed (no silent dropping); valid_mask excludes!
    with pytest.raises(ValueError, match="UNMASKED_INVALID_PROBS"):
        hook_mod.fit_causal_f1_threshold_fp64(
            np.array([0.8, 0.7, 0.2, float("nan")], dtype=np.float64),
            base_y,
            np.array([15000, 15001, 15002, 15003], dtype=np.int64),
            eval_start_day=17500,
        )
    with pytest.raises(ValueError, match="UNMASKED_INVALID_LABELS"):
        hook_mod.fit_causal_f1_threshold_fp64(
            base_p,
            np.array([1, 1, 0, 2], dtype=np.int64),
            np.array([15000, 15001, 15002, 15003], dtype=np.int64),
            eval_start_day=17500,
        )
    # Valid mask genuinely excludes masked rows (kills T_M13_drop_valid_mask_f1!)
    p_vm = np.array([0.9, 0.8, 0.4, 0.3, float("nan")], dtype=np.float64)
    y_vm = np.array([1, 0, 1, 0, 1], dtype=np.int64)
    d_vm = np.array([15000, 15001, 15002, 15003, 15004], dtype=np.int64)
    vm_sub = np.array([True, False, True, True, False], dtype=np.bool_)
    art_vm = hook_mod.fit_causal_f1_threshold_fp64(
        p_vm, y_vm, d_vm, eval_start_day=17500, valid_mask=vm_sub
    )
    assert art_vm.val_n_obs == 3
    assert art_vm.val_max_day == 15003
    assert art_vm.val_f1 == pytest.approx(1.0, abs=1e-12)
    assert art_vm.val_precision == pytest.approx(1.0, abs=1e-12)
    assert art_vm.val_recall == pytest.approx(1.0, abs=1e-12)

    # Strict #1934 boundary: float16 & MaskedArray rejected fail-closed!
    with pytest.raises(TypeError):
        hook_mod.fit_causal_f1_threshold_fp64(
            probs.astype(np.float16), y_bin, days_val, eval_start_day=17150
        )
    with pytest.raises(TypeError):
        hook_mod.fit_causal_f1_threshold_fp64(
            np.ma.masked_array(probs), y_bin, days_val, eval_start_day=17150
        )


def test_03_exact_f1_threshold_boundary_math_and_min_precision() -> None:
    """Close ALL 4 `#1516` P0-04 edge cases (clamps, 1-ULP midpoint, min_precision, 0 positives)."""
    d3 = np.array([16000, 16001, 16002], dtype=np.int64)
    # P04A: lower p=0.0 must NOT be broken by 1e-6 clamp
    p_a = np.array([0.9, 0.8, 0.0], dtype=np.float64)
    y_a = np.array([1, 1, 1], dtype=np.int64)
    art_a = hook_mod.fit_causal_f1_threshold_fp64(p_a, y_a, d3, eval_start_day=17000)
    assert art_a.tau_star == 0.0
    assert _eval_actual_binary_metrics(p_a, y_a, art_a.tau_star) == pytest.approx((1.0, 1.0, 1.0))

    # P04B: upper p=1.0 vs 1.0-1e-7 must NOT be broken by 1-1e-6 clamp
    d2 = np.array([16000, 16001], dtype=np.int64)
    p_b = np.array([1.0, 1.0 - 1e-7], dtype=np.float64)
    y_b = np.array([1, 0], dtype=np.int64)
    art_b = hook_mod.fit_causal_f1_threshold_fp64(
        p_b, y_b, d2, eval_start_day=17000, min_precision=0.9
    )
    f1_b, prec_b, rec_b = _eval_actual_binary_metrics(p_b, y_b, art_b.tau_star)
    assert f1_b == pytest.approx(1.0, abs=1e-12)
    assert prec_b == pytest.approx(1.0, abs=1e-12)
    assert rec_b == pytest.approx(1.0, abs=1e-12)
    assert prec_b >= 0.9

    # P04C: IEEE-754 1-ULP adjacent midpoint round-to-even (nextafter(0.5, 1.0) vs 0.5)
    p_hi = float(np.nextafter(0.5, 1.0))
    p_c = np.array([p_hi, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    y_c = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    d5 = np.array([16000, 16001, 16002, 16003, 16004], dtype=np.int64)
    art_c = hook_mod.fit_causal_f1_threshold_fp64(p_c, y_c, d5, eval_start_day=17000)
    assert art_c.tau_star == p_hi
    assert _eval_actual_binary_metrics(p_c, y_c, art_c.tau_star) == pytest.approx((1.0, 1.0, 1.0))

    # P04D: infeasible min_precision MUST fail closed with ValueError (never bogus tau=0.5!)
    p_d = np.array([0.9, 0.8], dtype=np.float64)
    y_d = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="INFEASIBLE_MIN_PRECISION"):
        hook_mod.fit_causal_f1_threshold_fp64(
            p_d, y_d, d2, eval_start_day=17000, min_precision=0.95
        )

    # Active min_precision constraint forces stricter tau* (kills T_M11_drop_min_precision_chk!)
    p_mp = np.array([0.95, 0.70, 0.60, 0.55, 0.10], dtype=np.float64)
    y_mp = np.array([1, 0, 1, 1, 0], dtype=np.int64)
    art_free = hook_mod.fit_causal_f1_threshold_fp64(
        p_mp, y_mp, d5, eval_start_day=17000, min_precision=0.0
    )
    art_strict = hook_mod.fit_causal_f1_threshold_fp64(
        p_mp, y_mp, d5, eval_start_day=17000, min_precision=0.90
    )
    assert art_free.val_precision == pytest.approx(0.75, abs=1e-12)
    assert art_strict.val_precision == pytest.approx(1.0, abs=1e-12)
    assert art_strict.tau_star > art_free.tau_star

    # total_pos == 0: abstains cleanly at tau_star=1.0 when min_precision=0, raises if min_p > 0
    y_zero = np.array([0, 0, 0], dtype=np.int64)
    art_z = hook_mod.fit_causal_f1_threshold_fp64(p_a, y_zero, d3, eval_start_day=17000)
    assert art_z.tau_star == 1.0
    assert art_z.val_f1 == 0.0
    assert _eval_actual_binary_metrics(p_a, y_zero, art_z.tau_star) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="INFEASIBLE_MIN_PRECISION"):
        hook_mod.fit_causal_f1_threshold_fp64(
            p_a, y_zero, d3, eval_start_day=17000, min_precision=0.5
        )


def test_04_exact_analytic_oracles_and_scoringrules_tamper_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact closed-form checks for PR-AUC, ROC-AUC, ECE, Macro-F1, Persistence & scoringrules."""
    # Exact deterministic 6-sample fixture with ties in p_up -> hand-verified exact fractions!
    yt = np.array([0.05, 0.02, -0.001, 0.0005, -0.04, -0.06], dtype=np.float64)
    yp = np.array([0.04, -0.001, 0.001, 0.03, -0.05, 0.0002], dtype=np.float64)
    pu = np.array([0.90, 0.60, 0.60, 0.30, 0.15, 0.15], dtype=np.float64)
    prev_yt = np.array([0.03, 0.01, 0.02, -0.02, -0.01, 0.04], dtype=np.float64)
    # y_bin = [1, 1, 0, 1, 0, 0] (3 pos, 3 neg)
    # PR-AUC (runs: 0.9->tp1/1 r=1/3; 0.6->tp2/3 r=2/3; 0.3->tp3/4 r=1; 0.15->tp3/6 r=1):
    expected_pr_auc = (1.0 / 3.0) * 1.0 + (1.0 / 3.0) * (2.0 / 3.0) + (1.0 / 3.0) * (3.0 / 4.0)
    # ROC-AUC (ranks of [0.9,0.6,0.6,0.3,0.15,0.15] = [6, 4.5, 4.5, 3, 1.5, 1.5]):
    # pos ranks sum = 6 + 4.5 + 3 = 13.5 -> U = 13.5 - 6 = 7.5 -> 7.5 / 9 = 5/6
    expected_roc_auc = 5.0 / 6.0
    # ECE (10 bins [0,0.1)...[0.9,1.0]):
    # bin1 [0.1,0.2): [0.15,0.15] y=[0,0] -> 2/6 * 0.15
    # bin3 [0.3,0.4): [0.30] y=[1] -> 1/6 * 0.70
    # bin6 [0.6,0.7): [0.60,0.60] y=[1,0] acc=0.5 -> 2/6 * 0.10
    # bin9 [0.9,1.0]: [0.90] y=[1] -> 1/6 * 0.10
    expected_ece = (2.0 * 0.15 + 1.0 * 0.70 + 2.0 * 0.10 + 1.0 * 0.10) / 6.0
    # 3-class (dz=0.0025): c_true=[+1,+1,0,0,-1,-1], c_pred=[+1,0,0,+1,-1,0]
    # cls -1: tp=1,fp=0,fn=1 (2/3); cls 0: tp=1,fp=2,fn=1 (2/5); cls +1: tp=1,fp=1,fn=1 (1/2)
    expected_macro_f1 = (2.0 / 3.0 + 2.0 / 5.0 + 0.5) / 3.0
    # Persistence F1: pb=[1,1,0,1,0,0], ph=[1,1,1,0,0,1] -> tp=2, fp=2, fn=1 -> 4/7
    expected_pers_f1 = 4.0 / 7.0

    sc = hook_mod.compute_honest_f1_and_error_metrics_fp64(
        y_true_cont=yt,
        y_pred_cont=yp,
        p_up=pu,
        tau_star=0.5,
        crps_mean=0.012,
        prev_y_true_cont=prev_yt,
        deadzone_3class=0.0025,
        verify_with_scoringrules=True,
    )
    assert sc["scoringrules_verified"] is True
    assert sc["pr_auc"] == pytest.approx(expected_pr_auc, abs=1e-12)  # kills T_M07
    assert sc["roc_auc"] == pytest.approx(expected_roc_auc, abs=1e-12)  # kills T_M08
    assert sc["ece"] == pytest.approx(expected_ece, abs=1e-12)  # kills T_M09
    assert sc["macro_f1"] == pytest.approx(expected_macro_f1, abs=1e-12)  # kills T_M10
    assert sc["persistence_f1"] == pytest.approx(expected_pers_f1, abs=1e-12)  # kills T_M14
    assert sc["crps"] == pytest.approx(0.012, abs=1e-12)

    # P0-03B: 99%-drop NaN/out-of-range cherry-pick exploit MUST fail closed!
    yt_cp = np.ones((100,), dtype=np.float64) * 0.01
    yp_cp = np.full((100,), float("nan"), dtype=np.float64)
    pu_cp = np.full((100,), 1.5, dtype=np.float64)
    yp_cp[0] = 0.01
    pu_cp[0] = 0.99
    with pytest.raises(ValueError, match="UNMASKED_NONFINITE_Y_PRED"):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=yt_cp, y_pred_cont=yp_cp, p_up=pu_cp, tau_star=0.5
        )
    yp_cp[:] = 0.01
    with pytest.raises(ValueError, match="UNMASKED_INVALID_P_UP"):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=yt_cp, y_pred_cont=yp_cp, p_up=pu_cp, tau_star=0.5
        )

    # Tampered scoringrules oracle MUST trigger TelemetryAntiCheatError (kills T_M06!)
    import scoringrules as sr

    orig_brier = sr.brier_score
    monkeypatch.setattr(sr, "brier_score", lambda y, p: orig_brier(y, p) + 1e-9)
    with pytest.raises(hook_mod.TelemetryAntiCheatError, match="SCORINGRULES_PARITY_BREACH"):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=yt,
            y_pred_cont=yp,
            p_up=pu,
            tau_star=0.5,
            verify_with_scoringrules=True,
        )


@settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    n=st.integers(min_value=12, max_value=80),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_05_hypothesis_f1_scorecard_and_threshold_invariants(n: int, seed: int) -> None:
    """Property test: F1 harmonic bounds, calibration bounds, and causal tau* optimality."""
    rng = np.random.default_rng(seed)
    yt = rng.normal(0.0, 0.02, size=n).astype(np.float64)
    yp = (0.3 * yt + rng.normal(0.0, 0.02, size=n)).astype(np.float64)
    pu = np.clip(1.0 / (1.0 + np.exp(-yp * 40.0)), 0.0, 1.0).astype(np.float64)
    y_bin = (yt > 0.0).astype(np.int64)
    days_val = np.arange(16000, 16000 + n, dtype=np.int64)

    art = hook_mod.fit_causal_f1_threshold_fp64(pu, y_bin, days_val, eval_start_day=17000)
    sc_opt = hook_mod.compute_honest_f1_and_error_metrics_fp64(
        y_true_cont=yt, y_pred_cont=yp, p_up=pu, tau_star=art.tau_star
    )
    sc_half = hook_mod.compute_honest_f1_and_error_metrics_fp64(
        y_true_cont=yt, y_pred_cont=yp, p_up=pu, tau_star=0.5
    )
    assert sc_opt["f1"] == pytest.approx(art.val_f1, abs=1e-12)
    assert sc_opt["f1"] + 1e-12 >= sc_half["f1"]
    if sc_opt["tp"] > 0:
        lo_pr = min(sc_opt["precision"], sc_opt["recall"])
        hi_pr = max(sc_opt["precision"], sc_opt["recall"])
        assert lo_pr - 1e-12 <= sc_opt["f1"] <= hi_pr + 1e-12
    assert 0.0 <= sc_opt["brier"] <= 1.0
    assert 0.0 <= sc_opt["ece"] <= 1.0
    assert 0.0 <= sc_opt["roc_auc"] <= 1.0


def test_06_config_identifier_and_path_firewall_strict_pre_off(tmp_path: Path) -> None:
    """Close P0-02 & T_M12: fail-closed seals on jsonl/trackio/proton paths & run/project/scope."""
    ok_jsonl = tmp_path / "ok_trace.jsonl"
    # 1) Sealed paths rejected on jsonl_path, trackio_dir (kills T_M12!), AND proton_out_dir
    for bad in (
        "mode_b.jsonl",
        "%6d%6f%64%65%5f%62.jsonl",
        "%" + "25" * 12 + "6dode_b.jsonl",
        "eval_holdout.jsonl",
        "eval2021.jsonl",
        "scaler-train.json",
        "mode-b.jsonl",
        "scaler_train.json",
    ):
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.CampaignTelemetryConfig(
                run_id="r1", family="F1", jsonl_path=tmp_path / bad, enabled=False
            )
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.CampaignTelemetryConfig(
                run_id="r1",
                family="F1",
                jsonl_path=ok_jsonl,
                trackio_dir=tmp_path / bad,
                enabled=False,
            )
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.CampaignTelemetryConfig(
                run_id="r1",
                family="F1",
                jsonl_path=ok_jsonl,
                proton_out_dir=tmp_path / bad,
                enabled=False,
            )

    # 2) Sealed tokens & traversal rejected on run_id, trackio_project, and scope_name (even OFF!)
    for bad_id in (
        "mode_b_secret",
        "../escaped_proj",
        "a/b",
        "a\\b",
        "proj_2024",
        "f1_eval",
        "reserve_run",
        "bad\x00id",
    ):
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.CampaignTelemetryConfig(
                run_id=bad_id, family="F1", jsonl_path=ok_jsonl, enabled=False
            )
        with pytest.raises(hook_mod.TelemetrySealError):
            hook_mod.CampaignTelemetryConfig(
                run_id="r1",
                family="F1",
                jsonl_path=ok_jsonl,
                trackio_project=bad_id,
                enabled=False,
            )

    # 3) str proton_out_dir coerces cleanly to Path; proton_scope rejects bad scope_name even OFF
    p_str = str(tmp_path / "proton_out")
    cfg_str = hook_mod.CampaignTelemetryConfig(
        run_id="us_f1_clean",
        family="F1",
        jsonl_path=str(ok_jsonl),  # type: ignore[arg-type]
        proton_out_dir=p_str,  # type: ignore[arg-type]
        enabled=False,
    )
    assert isinstance(cfg_str.jsonl_path, Path)
    assert isinstance(cfg_str.proton_out_dir, Path)
    with (
        hook_mod.V15CampaignTelemetryHook(cfg_str) as h_off,
        pytest.raises(hook_mod.TelemetrySealError),
    ):
        h_off.proton_scope("../mode_b_scope").__enter__()

    # Illegal family token rejected
    with pytest.raises(ValueError):
        hook_mod.CampaignTelemetryConfig(
            run_id="r1", family="F1+F2", jsonl_path=ok_jsonl, enabled=False
        )


def test_07_header_spoof_hygiene_off_parity_and_trackio_r2_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close P0-01 + P1-01: reserved keys, np.bool_, OFF NaN check, close() error, & Trackio R2."""
    # 1) Scalar hygiene (P1-01): reject np.bool_, negative crps, NaN/negative deadzone
    v3 = np.array([0.02, -0.01, 0.03], dtype=np.float64)
    p3 = np.array([0.8, 0.2, 0.9], dtype=np.float64)
    y3 = np.array([1, 0, 1], dtype=np.int64)
    d3 = np.array([16000, 16001, 16002], dtype=np.int64)
    with pytest.raises(TypeError):
        hook_mod.fit_causal_f1_threshold_fp64(
            p3,
            y3,
            d3,
            eval_start_day=17000,
            min_precision=np.bool_(True),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=v3,
            y_pred_cont=v3,
            p_up=p3,
            tau_star=np.bool_(True),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=v3, y_pred_cont=v3, p_up=p3, tau_star=0.5, crps_mean=-0.01
        )
    with pytest.raises(ValueError):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=v3, y_pred_cont=v3, p_up=p3, tau_star=0.5, deadzone_3class=float("nan")
        )
    with pytest.raises(ValueError):
        hook_mod.compute_honest_f1_and_error_metrics_fp64(
            y_true_cont=v3, y_pred_cont=v3, p_up=p3, tau_star=0.5, deadzone_3class=-0.01
        )

    # 2) OFF mode: ZERO files written, STILL rejects NaN, reserved-key overwrite & sealed payload!
    off_path = tmp_path / "off_mode_a.jsonl"
    off_cfg = hook_mod.CampaignTelemetryConfig(
        run_id="us_f1_off", family="F1", jsonl_path=off_path, enabled=False
    )
    with hook_mod.V15CampaignTelemetryHook(off_cfg) as h_off:
        res_off = h_off.log_epoch(
            epoch=np.int64(1),  # type: ignore[arg-type]
            step=np.int64(10),  # type: ignore[arg-type]
            metrics={"mse": 0.001, "np_flag": np.bool_(True)},
            eval_min_day=17500,
            tau_fit_max_day=17149,
        )
        assert res_off == {"enabled": False, "written": False}
        assert not off_path.exists()
        with h_off.proton_scope("ep1_fwd") as pinfo:
            assert pinfo["mode"] == "disabled_noop"
        assert h_off.sync_to_trackio()["rows_logged"] == 0
        assert h_off.render_live_snapshot() == ""
        with pytest.raises(ValueError):
            h_off.log_epoch(epoch=1, step=10, metrics={"mse": float("nan")})
        with pytest.raises(hook_mod.TelemetryAntiCheatError):
            h_off.log_epoch(epoch=1, step=10, metrics={"day_int": 19723})
        with pytest.raises(hook_mod.TelemetrySealError):
            h_off.log_epoch(epoch=1, step=10, metrics={"split": "mode_b"})

    # 3) ON mode end-to-end: reserved-key overwrite blocked, np.bool_ native bool, 3-epoch Trackio!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    log_path = tmp_path / "g4_us_f4_trace.jsonl"
    trackio_dir = tmp_path / "trackio_db"
    on_cfg = hook_mod.CampaignTelemetryConfig(
        run_id="us_f4_wave3f",
        family="F4",
        jsonl_path=log_path,
        enabled=True,
        trackio_project="v15_hook_pytest",
        trackio_dir=trackio_dir,
        enable_proton=True,
    )
    rng = np.random.default_rng(11)
    yt = rng.normal(0.0, 0.02, size=128).astype(np.float64)
    yp = (0.4 * yt + rng.normal(0.0, 0.015, size=128)).astype(np.float64)
    pu = (1.0 / (1.0 + np.exp(-yp * 45.0))).astype(np.float64)
    sc = hook_mod.compute_honest_f1_and_error_metrics_fp64(
        y_true_cont=yt,
        y_pred_cont=yp,
        p_up=pu,
        tau_star=0.5,
        crps_mean=0.0114,
        verify_with_scoringrules=True,
    )

    hook = hook_mod.V15CampaignTelemetryHook(on_cfg)
    try:
        with hook.proton_scope("ep1_train_fwd") as pinfo:
            assert pinfo["mode"] in ("cpu_fallback", "proton_cuda_active")

        # P0-01: EVERY reserved header key & sealed split payload blocked BEFORE disk write!
        for rkey in sorted(hook_mod.RESERVED_EPOCH_HEADER_KEYS):
            with pytest.raises(hook_mod.TelemetryAntiCheatError):
                hook.log_epoch(epoch=0, step=1, metrics={rkey: 19723})
        with pytest.raises(hook_mod.TelemetrySealError):
            hook.log_epoch(epoch=0, step=1, metrics={"split": "mode_b"})
        assert hook.records_written == 0

        # Log 3 distinct epochs (using np.int64 + np.bool_!)
        for ep in (1, 2, 3):
            sc_ep = dict(sc)
            sc_ep["np_flag"] = np.bool_(True)
            sc_ep["mse"] = float(sc["mse"]) * (1.0 - 0.02 * ep)
            rec = hook.log_epoch(
                epoch=np.int64(ep),  # type: ignore[arg-type]
                step=np.int64(ep * 100),  # type: ignore[arg-type]
                metrics=sc_ep,
                eval_min_day=17500,
                tau_fit_max_day=17149,
                plasticity={"r_eff_pr": 18.5 + ep, "dormant_pct": 2.4, "grad_snr": 0.19},
                hardware={"vram_mib": 2150.0, "sm_util_pct": 74.5, "wall_ms": 412.3},
            )
            assert rec["np_flag"] is True
        assert hook.records_written == 3

        # Sync ALL 3 epochs & ALL Gonzalo-R2 metrics into Trackio SQLite (and verify idempotency!)
        sync1 = hook.sync_to_trackio()
        assert sync1["rows_logged"] == 3
        db_path = Path(sync1["db_path"])
        assert db_path.exists()
        sync2 = hook.sync_to_trackio()
        assert sync2["rows_logged"] == 0

        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute("SELECT step, metrics FROM metrics ORDER BY step").fetchall()
        finally:
            conn.close()
        assert len(rows) == 3
        assert [int(r[0]) for r in rows] == [100, 200, 300]
        m0 = json.loads(rows[0][1])
        for r2_key in (
            "f1",
            "precision",
            "recall",
            "macro_f1",
            "mcc",
            "balanced_acc",
            "pr_auc",
            "roc_auc",
            "coverage",
            "brier",
            "ece",
            "mse",
            "crps",
            "oos_r2",
            "rank_ic",
        ):
            assert r2_key in m0, f"Trackio SQLite missing R2 key {r2_key!r}"

        rich_txt = hook.render_live_snapshot()
        assert "us_f4_wave3f" in rich_txt
    finally:
        hook.close()

    # P1-01: log_epoch() after close() raises typed TelemetryHookError (never raw AttributeError!)
    with pytest.raises(hook_mod.TelemetryHookError, match="TELEMETRY_HOOK_CLOSED"):
        hook.log_epoch(epoch=4, step=400, metrics={"mse": 0.001})

    # Verify v15_live_tui_monitor.TelemetryLogTailer ingests all 3 JSONL records with 0 rejections!
    snap = monitor_mod.TelemetryLogTailer([log_path]).poll()
    assert snap.files_scanned == 1
    assert snap.sealed_files_skipped == 0
    assert snap.sealed_records_rejected == 0
    assert len(snap.runs) == 1
    assert snap.runs[0].run_id == "us_f4_wave3f"
    assert snap.runs[0].r_eff_pr == pytest.approx(21.5)
    stored = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert stored["np_flag"] is True

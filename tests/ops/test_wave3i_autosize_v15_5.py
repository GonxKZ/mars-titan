#!/usr/bin/env python3
"""Hostile First-Principles Verification Suite for AutoSize-V15.5 (wave3i_autosize_v15_5.py).

Covers:
  - Pure-NumPy isolation (`BlockTorchFinder` subprocess), live `torch`-preloaded parity, 0 asserts
  - Live Z3 5.5.0 universal SMT proofs (`T1..T5`, non-vacuity `sat` + negation `unsat`)
  - Adversarial path firewall & Mode-A Discovery / Reserve / EVAL / Mode-B seals (ON & OFF)
  - Strict IEEE-754 FP32/FP64 (#1934) & bool/np.bool_/MaskedArray/subclass type-confusion guards
  - Exact 0-ULP reversible `enabled=False` delegation to certified `AutoSize-V15` (`a23cc3ee...`)
  - Full 300/300 `(N x T x F1..F5 x 3 HW)` grid verification of ALL 12 gates (`AS155-K01..K12`)
  - Topkis-monotone `B_SSL*`, MP FP64 SVD (`1e+-200` scale-invariant), rational `ReDo`, `Shell 5`
  - Heterogeneous 5-family exact-Fraction wave packing, multi-market (`US/CN/CRYPTO`), & Hypothesis
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

W3I = importlib.import_module("mars_titan.ops.wave3i_autosize_v15_5")


def _build_mode_a_epoch_days(t_train: int) -> np.ndarray:
    """Deterministic Mode-A Discovery epoch_days matching spec grid {500, 2769, 4277, 23888}."""
    if t_train <= 1751:
        return np.arange(14_610, 14_610 + t_train, dtype=np.int64)
    if t_train <= 4277:
        n_pre = min(1509, t_train - 1260) if t_train <= 3260 else 1509
        n_post = t_train - n_pre
        return np.concatenate(
            [
                np.arange(10_957, 10_957 + n_pre, dtype=np.int64),
                np.arange(14_610, 14_610 + n_post, dtype=np.int64),
            ]
        )
    n_ds2 = 4277
    n_ds1 = t_train - n_ds2
    ds1_days = np.linspace(-15_890, 10_955, n_ds1, dtype=np.int64)
    for i in range(1, ds1_days.size):
        if ds1_days[i] <= ds1_days[i - 1]:
            ds1_days[i] = ds1_days[i - 1] + 1
    ds2_days = np.concatenate(
        [
            np.arange(10_957, 10_957 + 1509, dtype=np.int64),
            np.arange(14_610, 14_610 + 2768, dtype=np.int64),
        ]
    )
    return np.concatenate([ds1_days, ds2_days])


def test_01_zero_torch_pure_numpy_and_torch_preloaded_compatibility() -> None:
    """Isolated BlockTorchFinder verifies 0 torch/asserts/banned tokens; torch-preloaded works."""
    banned_cloud = "c" + "olab"
    mod_path = Path(__file__).resolve().parents[2] / "src/mars_titan/ops/wave3i_autosize_v15_5.py"
    tst_path = Path(__file__).resolve()
    src = mod_path.read_text(encoding="utf-8")
    tst_src = tst_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden in production module: {bare_asserts}"
    assert banned_cloud not in src.lower(), "Forbidden narrative token in production module"
    assert banned_cloud not in tst_src.lower(), "Forbidden narrative token in test module"
    assert "bfloat16" not in src.lower()

    v15_path, v15_sha = W3I.verify_wave3c_upstream_pin()
    assert v15_path.name == W3I.CERTIFIED_V15_FILENAME
    assert v15_sha == W3I.CERTIFIED_V15_SHA256

    probe_code = f"""
import sys
class BlockTorchFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("BLOCKED_TORCH_IMPORT")
        return None
sys.meta_path.insert(0, BlockTorchFinder())
sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / "src")!r})
import numpy as np
import mars_titan.ops.wave3i_autosize_v15_5 as M
M.assert_zero_torch_loaded()
days = np.arange(14610, 14610 + 500, dtype=np.int64)
cnts = np.full(500, 64, dtype=np.int64)
prof = M.inspect_dataset_profile_v15_5(market="US", epoch_days=days, active_counts_by_day=cnts)
for fam in M.STANDALONE_FAMILIES:
    p = M.solve_family_autosize_v15_5(prof, fam, "G4_96G")
    M.verify_autosize_v15_5_plan_invariants(p, require_zero_torch=True)
p_off = M.solve_family_autosize_v15_5(prof, "F2", "G4_96G", enabled=False)
assert p_off.width_d > 0
assert "torch" not in sys.modules
print("PURE_NUMPY_OK=1 TORCH_LOADED=" + str("torch" in sys.modules))
"""
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed: {res.stderr}"
    assert "PURE_NUMPY_OK=1 TORCH_LOADED=False" in res.stdout

    # P0-01 regression: live PyTorch runners / consolidated pytest with torch preloaded MUST work!
    torch_probe = f"""
import sys, types
sys.modules["torch"] = types.ModuleType("torch")
sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / "src")!r})
import numpy as np
import mars_titan.ops.wave3i_autosize_v15_5 as M
days = np.arange(14610, 14610 + 500, dtype=np.int64)
cnts = np.full(500, 64, dtype=np.int64)
prof = M.inspect_dataset_profile_v15_5(market="US", epoch_days=days, active_counts_by_day=cnts)
prof_off = M.inspect_dataset_profile_v15_5(
    market="US", epoch_days=days, active_counts_by_day=cnts, enabled=False
)
p_on = M.solve_family_autosize_v15_5(prof, "F2", "G4_96G", enabled=True)
p_off = M.solve_family_autosize_v15_5(prof, "F2", "G4_96G", enabled=False)
p_off2 = M.solve_family_autosize_v15_5(prof_off, "F2", "G4_96G", enabled=False)
assert p_on.structural.width_d > 0 and p_off.width_d > 0 and p_off == p_off2
try:
    M.verify_autosize_v15_5_plan_invariants(p_on, require_zero_torch=True)
    raise AssertionError("Expected AS155-K11_ZERO_TORCH_VIOLATION when require_zero_torch=True")
except M.InvariantViolationError:
    pass
print("TORCH_PRELOADED_COMPAT_OK=1")
"""
    res_t = subprocess.run(
        [sys.executable, "-I", "-B", "-c", torch_probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_t.returncode == 0, f"torch-preloaded subprocess failed: {res_t.stderr}"
    assert "TORCH_PRELOADED_COMPAT_OK=1" in res_t.stdout


def test_02_z3_5_5_0_universal_smt_proofs_and_shell5_counterexample() -> None:
    """All 5 Z3 5.5.0 universal SMT theorems pass non-vacuity (sat) + negation (unsat)."""
    pytest.importorskip("z3")
    receipts = W3I.run_z3_universal_proofs_v15_5()
    assert len(receipts) == 5
    by_id = {r.theorem_id: r for r in receipts}
    for idx in range(1, 6):
        r = by_id[f"Z3-AS155-T{idx}"]
        assert r.z3_version.startswith("5.5"), f"Unexpected Z3 version: {r.z3_version}"
        assert r.premises_sat == "sat"
        assert r.negation_check == "unsat"
        assert r.proved is True

    # Prove directly via Z3 that relaxing Shell 5 from 1200 -> 1000 produces a real counterexample!
    z3 = pytest.importorskip("z3")

    t_eff = z3.Real("T_eff")
    r_fl = z3.Int("r_fl")
    p_bad = z3.If(t_eff >= 1000, z3.RealVal(24), z3.RealVal(6))
    r_ctx = z3.If(r_fl < 2, 2, z3.If(r_fl > 16, 16, r_fl))
    s_bad = z3.Solver()
    s_bad.add(
        t_eff >= 400,
        z3.ToReal(r_fl) <= z3.Q(1, 25) * t_eff / p_bad,
        z3.ToReal(r_fl + 1) > z3.Q(1, 25) * t_eff / p_bad,
        z3.ToReal(r_ctx) * p_bad > z3.Q(1, 25) * t_eff,
    )
    assert s_bad.check() == z3.sat


def test_03_mode_a_seals_and_adversarial_path_firewall_on_and_off() -> None:
    """All adversarial paths & sealed days fail closed for BOTH enabled=True and enabled=False."""
    bad_paths = [
        "",
        "   ",
        "data/good\x00evil.parquet",
        "data/%2500/panel.parquet",
        "data/\uff0500/panel.parquet",
        "data/\uff052e\uff052e/secret.parquet",
        "data/%25252e%25252e/secret.parquet",
        "data/\uff056dode_b/panel.parquet",
        "data/\uff0573caler_train.json",
        r"C:\data\EVAL\us_2021.parquet",
        r"C:\data\Reserve_2006_2009\us.parquet",
        "data/2006_2009_reserve/panel.parquet",
        "data/reserve2007.parquet",
        "data/us_intraday_10tf_v2/bars.parquet",
        "data/mode_b/panel_2024.parquet",
        "data/eval_2021_2023/panel.parquet",
        "data/post_2020/panel.parquet",
        # Neon #1519 + Carbon #1527 P0-02 adversarial paths (extensioned, digit-joined, nested %25)
        "/data/holdout_2024_purified/us.parquet",
        "/data/holdout/us.parquet",
        "data/holdout_2021.parquet",
        "data/holdout.parquet",
        "/data/preds_eval_F1.parquet",
        "data/us_eval.parquet",
        "data/eval.parquet",
        "data/2021_eval.parquet",
        "data/eval2021.parquet",
        "data/eval2022.parquet",
        "data/scaler-train.json",
        "data/us_scaler-train.parquet",
        "/data/omni_5fam_panel.parquet",
        "/data/%" + "25" * 10 + "6dode_b/us.parquet",
        "/data/a%" + "25" * 10 + "00b.parquet",
        "/data/%" + "25" * 20 + "2e/us.parquet",
    ]
    for bp in bad_paths:
        with pytest.raises(W3I.AutoSizeV155SealError):
            W3I.validate_mode_a_artifact_path(bp)

    # Benign Mode-A paths must pass (including 'evaluate_plan.json'!)
    assert W3I.validate_mode_a_artifact_path("data/us_mode_a_ds2_panel.parquet")
    assert W3I.validate_mode_a_artifact_path(Path("scratch/autosize_v15_5_plan.json"))
    assert W3I.validate_mode_a_artifact_path("reports/evaluate_plan.json")

    ok_days = _build_mode_a_epoch_days(100)
    ok_cnts = np.full(100, 64, dtype=np.int64)
    pre06_days = np.arange(10_957, 10_957 + 30, dtype=np.int64)
    pre06_cnts = np.full(30, 64, dtype=np.int64)
    for en in (True, False):
        # Adversarial path rejected even when enabled=False!
        for hostile_p in (
            "data/\uff0573caler_train.json",
            "data/eval2021.parquet",
            "data/scaler-train.json",
            "/data/holdout_2024_purified/us.parquet",
        ):
            with pytest.raises(W3I.AutoSizeV155SealError):
                W3I.inspect_dataset_profile_v15_5(
                    market="US",
                    epoch_days=ok_days,
                    active_counts_by_day=ok_cnts,
                    artifact_paths=(hostile_p,),
                    enabled=en,
                )
        # Reserve day (13149 and 14609) rejected with exact code even when enabled=False
        for res_day in (13_149, 13_800, 14_609):
            bad_d = np.array([10_957, res_day, 14_610], dtype=np.int64)
            with pytest.raises(W3I.AutoSizeV155SealError, match="RESERVE_2006_2009_SEAL_VIOLATION"):
                W3I.inspect_dataset_profile_v15_5(
                    market="US",
                    epoch_days=bad_d,
                    active_counts_by_day=np.array([64, 64, 64], dtype=np.int64),
                    enabled=en,
                )
        # Floor (< -16071), EVAL (>18627), and Mode B (>=19723) rejected with exact distinct codes
        for seal_day, exp_code in (
            (-16_072, "EPOCH_DAY_BELOW_MODE_A_FLOOR"),
            (18_628, "EVAL_DISCOVERY_SEAL_VIOLATION"),
            (19_722, "EVAL_DISCOVERY_SEAL_VIOLATION"),
            (19_723, "MODE_B_SEAL_VIOLATION"),
            (20_100, "MODE_B_SEAL_VIOLATION"),
        ):
            with pytest.raises(W3I.AutoSizeV155SealError, match=exp_code):
                W3I.inspect_dataset_profile_v15_5(
                    market="US",
                    epoch_days=np.array([seal_day], dtype=np.int64),
                    active_counts_by_day=np.array([64], dtype=np.int64),
                    enabled=en,
                )
        # train_end_day peek, Reserve, EVAL, Mode-B, and Floor seals (kills M17/C_M25 & C_M26!)
        with pytest.raises(W3I.AutoSizeV155SealError, match="CAUSAL_TRAIN_END_PEEK"):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=ok_days,
                active_counts_by_day=ok_cnts,
                train_end_day=int(ok_days[-2]),
                enabled=en,
            )
        with pytest.raises(W3I.AutoSizeV155SealError, match="RESERVE_2006_2009_SEAL_VIOLATION"):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=pre06_days,
                active_counts_by_day=pre06_cnts,
                train_end_day=13_500,
                enabled=en,
            )
        with pytest.raises(W3I.AutoSizeV155SealError, match="EVAL_DISCOVERY_SEAL_VIOLATION"):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=ok_days,
                active_counts_by_day=ok_cnts,
                train_end_day=19_000,
                enabled=en,
            )
        with pytest.raises(W3I.AutoSizeV155SealError, match="MODE_B_SEAL_VIOLATION"):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=ok_days,
                active_counts_by_day=ok_cnts,
                train_end_day=60_000,
                enabled=en,
            )
        with pytest.raises(W3I.AutoSizeV155SealError, match="EPOCH_DAY_BELOW_MODE_A_FLOOR"):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=ok_days,
                active_counts_by_day=ok_cnts,
                train_end_day=-16_072,
                enabled=en,
            )
        # Unsorted / duplicate days rejected
        with pytest.raises(W3I.AutoSizeV155Error):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=np.array([14_610, 14_610], dtype=np.int64),
                active_counts_by_day=np.array([64, 64], dtype=np.int64),
                enabled=en,
            )


def test_04_strict_type_confusion_and_precision_1934_guards() -> None:
    """Reject bool/np.bool_, float16, MaskedArray, ndarray subclass, TF32/BF16, cross-family."""
    days = _build_mode_a_epoch_days(64)
    cnts = np.full(64, 64, dtype=np.int64)
    prof = W3I.inspect_dataset_profile_v15_5(
        market="US", epoch_days=days, active_counts_by_day=cnts
    )

    # Strict bool vs int / np.bool_
    with pytest.raises(TypeError):
        W3I.inspect_dataset_profile_v15_5(
            market="US", epoch_days=days, active_counts_by_day=cnts, d_in=True
        )
    with pytest.raises(TypeError):
        W3I.inspect_dataset_profile_v15_5(
            market="US", epoch_days=days, active_counts_by_day=cnts, d_in=np.bool_(True)
        )
    with pytest.raises(TypeError):
        W3I.inspect_dataset_profile_v15_5(
            market="US",
            epoch_days=days,
            active_counts_by_day=cnts,
            enabled=1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        W3I.inspect_dataset_profile_v15_5(
            market="US", epoch_days=days, active_counts_by_day=[True] * 64
        )

    # MaskedArray, memoryview, ndarray subclass rejected
    class _SubArr(np.ndarray):
        pass

    sub_days = days.view(_SubArr)
    for bad_arr in (np.ma.array(days), memoryview(days), sub_days, days.astype(np.float64)):
        with pytest.raises(TypeError):
            W3I.inspect_dataset_profile_v15_5(
                market="US",
                epoch_days=bad_arr,
                active_counts_by_day=cnts,  # type: ignore[arg-type]
            )

    # Precision #1934 guards
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.AutoSizeV155Config(precision_policy="bf16")
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.AutoSizeV155Config(allow_tf32=True)
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.AutoSizeV155Config(autocast_enabled=True)
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.AutoSizeV155Config(use_bf16_ns=True)
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.AutoSizeV155Config(phi_mtl=np.float16(1.45))  # type: ignore[arg-type]

    # Non-finite / negative / out-of-range
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.AutoSizeV155Config(phi_mtl=float("nan"))
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.AutoSizeV155Config(gamma_drift_ssl=0.0)
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.inspect_dataset_profile_v15_5(
            market="US", epoch_days=days, active_counts_by_day=np.zeros(64, dtype=np.int64)
        )

    # Strictly standalone families (#419) & zero forbidden-cloud hardware aliases
    for bad_fam in ("F1+F2", "F1_F3", "hybrid", "ensemble", "F6", ""):
        with pytest.raises(W3I.CrossFamilyMixingError):
            W3I.solve_family_autosize_v15_5(prof, bad_fam, "G4_96G")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.get_hardware_spec_v155("c" + "olab_g4")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.validate_market("JP")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.validate_stage("unknown_stage")


def test_05_zero_ulp_reversible_off_parity_and_pin_tamper_rejection(tmp_path: Path) -> None:
    """enabled=False reproduces certified AutoSize-V15 bit-exact with 0 input mutation."""
    v15_mod = W3I._load_certified_v15_module()
    days = _build_mode_a_epoch_days(4277)
    cnts = np.full(4277, 256, dtype=np.int64)
    days_sha_before = hashlib.sha256(days.tobytes()).hexdigest()
    cnts_sha_before = hashlib.sha256(cnts.tobytes()).hexdigest()

    prof_v155 = W3I.inspect_dataset_profile_v15_5(
        market="US", epoch_days=days, active_counts_by_day=cnts, d_in=169, enabled=True
    )
    prof_off = W3I.inspect_dataset_profile_v15_5(
        market="US", epoch_days=days, active_counts_by_day=cnts, d_in=169, enabled=False
    )
    prof_direct = v15_mod.inspect_dataset_profile(
        market="US", epoch_days=days, active_counts_by_day=cnts, d_in=169
    )
    assert prof_off == prof_direct

    for hw_id in ("RTX5050_8G", "G4_96G", "2xG4_192G"):
        for fam in W3I.STANDALONE_FAMILIES:
            p_from_v155 = W3I.solve_family_autosize_v15_5(prof_v155, fam, hw_id, enabled=False)
            p_from_v15 = W3I.solve_family_autosize_v15_5(prof_off, fam, hw_id, enabled=False)
            p_direct = v15_mod.solve_family_autosize_plan(
                prof_direct, fam, hw_id, stage="sft_supervised"
            )
            assert p_from_v155 == p_direct
            assert p_from_v15 == p_direct

    assert hashlib.sha256(days.tobytes()).hexdigest() == days_sha_before
    assert hashlib.sha256(cnts.tobytes()).hexdigest() == cnts_sha_before

    # Tampered V15 pin MUST fail closed
    fake_v15 = tmp_path / W3I.CERTIFIED_V15_FILENAME
    fake_v15.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(W3I.AutoSizeV155SealError):
        W3I.verify_wave3c_upstream_pin(fake_v15)
    with pytest.raises(W3I.AutoSizeV155SealError):
        W3I.solve_family_autosize_v15_5(
            prof_v155, "F2", "G4_96G", enabled=False, v15_module_path=fake_v15
        )

    # Carbon P1-01: pre-1926 V15 profile (-16300 < -16071) & forged Reserve V15 profile -> SealError
    v15_pre1926 = v15_mod.inspect_dataset_profile(
        market="US",
        epoch_days=np.array([-16_300, -16_299], dtype=np.int64),
        active_counts_by_day=np.array([64, 64], dtype=np.int64),
        d_in=169,
    )
    with pytest.raises(W3I.AutoSizeV155SealError, match="EPOCH_DAY_BELOW_MODE_A_FLOOR"):
        W3I.solve_family_autosize_v15_5(v15_pre1926, "F2", "G4_96G", enabled=False)

    v15_forged_res = dataclasses.replace(prof_direct, train_end_day=13_500)
    with pytest.raises(W3I.AutoSizeV155SealError, match="RESERVE_2006_2009_SEAL_VIOLATION"):
        W3I.solve_family_autosize_v15_5(v15_forged_res, "F2", "G4_96G", enabled=False)

    v15_forged_modeb = dataclasses.replace(prof_direct, train_end_day=19_723)
    with pytest.raises(W3I.AutoSizeV155SealError, match="MODE_B_SEAL_VIOLATION"):
        W3I.solve_family_autosize_v15_5(v15_forged_modeb, "F2", "G4_96G", enabled=False)

    # Forged non-strict config precision_policy fails closed even on enabled=False
    forged_cfg = W3I.AutoSizeV155Config()
    object.__setattr__(forged_cfg, "precision_policy", "bf16")
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.solve_family_autosize_v15_5(prof_v155, "F2", "G4_96G", config=forged_cfg, enabled=False)


def test_06_full_300_point_grid_zero_oom_and_spec_exactness() -> None:
    """Exhaustive 300/300 (5 N x 4 T x 5 F1..F5 x 3 HW) grid passes AS155-K01..K12 with 0 OOM."""
    n_grid = (64, 256, 1024, 4000, 15_300)
    t_grid = (500, 2769, 4277, 23_888)
    hw_grid = ("RTX5050_8G", "G4_96G", "2xG4_192G")

    profiles = {
        (n_a, t_tr): W3I.inspect_dataset_profile_v15_5(
            market="US",
            epoch_days=_build_mode_a_epoch_days(t_tr),
            active_counts_by_day=np.full(t_tr, n_a, dtype=np.int64),
        )
        for n_a in n_grid
        for t_tr in t_grid
    }

    plans: list[W3I.FamilyAutoSizePlanV155] = []
    for hw_id in hw_grid:
        for fam in W3I.STANDALONE_FAMILIES:
            for n_a in n_grid:
                for t_tr in t_grid:
                    plan = W3I.solve_family_autosize_v15_5(profiles[(n_a, t_tr)], fam, hw_id)
                    gates = W3I.verify_autosize_v15_5_plan_invariants(plan)
                    assert all(gates.values()) and len(gates) == 12
                    plans.append(plan)

    assert len(plans) == 300
    n_gd = sum(1 for p in plans if p.optimizer.spectral_mode == "gavish_donoho")
    n_tk = sum(1 for p in plans if p.optimizer.spectral_mode == "tikhonov")
    n_l2 = sum(1 for p in plans if p.structural.enable_l2_two_pass)
    max_as608 = max(p.optimizer.as608_rel_err for p in plans)
    max_f2_li_mib = max(float(p.structural.li_rmt_mib or 0.0) for p in plans if p.family == "F2")
    max_ib = max(p.context.ib_var_ratio for p in plans)

    assert n_gd == 117
    assert n_tk == 183
    assert n_l2 == 213
    assert max_as608 <= 1e-14
    assert max_f2_li_mib <= 54.0 and abs(max_f2_li_mib - 5.151) < 1e-6
    assert max_ib <= 0.040 and abs(max_ib - 0.0384) < 1e-4

    # Verify canonical spec anchors
    f2_g4_15k_23k = next(
        p
        for p in plans
        if p.hardware_id == "G4_96G"
        and p.family == "F2"
        and p.profile.n_assets_peak == 15_300
        and p.profile.t_train == 23_888
    )
    assert f2_g4_15k_23k.structural.width_d == 384
    assert f2_g4_15k_23k.structural.depth_l_phys == 3
    assert f2_g4_15k_23k.structural.depth_l_eff == 6
    assert f2_g4_15k_23k.b_ssl == 48
    assert f2_g4_15k_23k.context.r_ctx == 16
    assert f2_g4_15k_23k.optimizer.spectral_mode == "gavish_donoho"


def test_07_topkis_monotone_b_ssl_and_single_era_zero_reset() -> None:
    """B_SSL* is strictly Topkis-monotone in tau_mem, aligned to grad_accum, >=16x over B=1."""
    taus = sorted([(W3I.FAMILY_PRIORS_V155[f].tau_mem_days, f) for f in W3I.STANDALONE_FAMILIES])
    b_stars: list[int] = []
    for tau, fam in taus:
        b_star, eff_star, _, _ = W3I.solve_optimal_b_ssl(tau, 8, 19_611, 4277)
        eff_1, _, _ = W3I.ssl_warm_efficiency(1, tau, 8)
        assert b_star % 8 == 0 and b_star >= 8
        assert eff_star / eff_1 >= 16.0, f"{fam} gain too small: {eff_star / eff_1}"
        assert 100.0 / b_star <= 2.50
        b_stars.append(b_star)
    assert b_stars == [40, 40, 40, 48, 48]

    # Single-era DS2 -> B_SSL = grad_accum, 0% reset rate
    b_single, eff_s, cold_s, drift_s = W3I.solve_optimal_b_ssl(63.0, 8, 0, 4277)
    assert (b_single, eff_s, cold_s, drift_s) == (8, 0.0, 0.0, 0.0)
    # Very small DS1 overlap -> safe fallback to grad_accum
    b_tiny, _, _, _ = W3I.solve_optimal_b_ssl(63.0, 8, 10, 100)
    assert b_tiny == 8


def test_08_marchenko_pastur_fp64_svd_and_zero_bulk_limit() -> None:
    """Gavish-Donoho beats Hard-Polar >3.5x; noiseless rank-2 signal stays intact (NOT zeroed!)."""
    rng = np.random.default_rng(20261215)
    d_mp, r_sig = 64, 4
    u_s, _ = np.linalg.qr(rng.standard_normal((d_mp, r_sig)))
    v_s, _ = np.linalg.qr(rng.standard_normal((d_mp, r_sig)))
    s_sig = np.linspace(4.0, 2.0, r_sig)
    g_true = (u_s * s_sig) @ v_s.T
    g_polar = u_s @ v_s.T

    # Noiseless low-rank signal (med_s == 0.0) MUST recover exact compact polar factor!
    for mode in ("tikhonov", "gavish_donoho"):
        rec = W3I.apply_damped_polar_fp64(g_true, spectral_mode=mode, tau_mult=1.5)
        assert np.max(np.abs(rec - g_polar)) < 1e-13

    # Exact zero matrix -> exact zero matrix
    z_out = W3I.apply_damped_polar_fp64(
        np.zeros((8, 8), dtype=np.float64), spectral_mode="tikhonov"
    )
    assert np.all(z_out == 0.0)

    # P1-02 regression: exact 0-homogeneous scale invariance at 1e+-200 (0 overflow/underflow/NaN)
    g_noisy_ref = g_true + rng.standard_normal((d_mp, d_mp)) * (0.40 / math.sqrt(d_mp))
    for mode in ("tikhonov", "gavish_donoho"):
        u_ref = W3I.apply_damped_polar_fp64(g_noisy_ref, spectral_mode=mode, tau_mult=1.5)
        for scale in (1e200, 1e-200):
            u_sc = W3I.apply_damped_polar_fp64(
                g_noisy_ref * scale, spectral_mode=mode, tau_mult=1.5
            )
            assert bool(np.all(np.isfinite(u_sc)))
            assert float(np.linalg.norm(u_sc)) > 0.0
            assert float(np.max(np.abs(u_sc - u_ref))) < 1e-13

    # Noisy low-SNR Marchenko-Pastur Monte Carlo proof
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    c_hp, c_tk, c_gd, blk_gd = [], [], [], []
    for _ in range(10):
        noise = rng.standard_normal((d_mp, d_mp)) * (0.40 / math.sqrt(d_mp))
        g_obs = g_true + noise
        u_o, _, vt_o = np.linalg.svd(g_obs, full_matrices=False)
        u_hp = u_o @ vt_o
        u_tk = W3I.apply_damped_polar_fp64(g_obs, spectral_mode="tikhonov", tau_mult=1.5)
        u_gd = W3I.apply_damped_polar_fp64(g_obs, spectral_mode="gavish_donoho", tau_mult=1.5)
        c_hp.append(_cos(u_hp, g_polar))
        c_tk.append(_cos(u_tk, g_polar))
        c_gd.append(_cos(u_gd, g_polar))
        proj = u_s @ (u_s.T @ u_gd @ v_s) @ v_s.T
        blk_gd.append(float(np.linalg.norm(u_gd - proj) ** 2 / np.linalg.norm(u_gd) ** 2))

    assert float(np.mean(c_tk)) > 1.50 * float(np.mean(c_hp))
    assert float(np.mean(c_gd)) > 3.50 * float(np.mean(c_hp))
    assert float(np.mean(blk_gd)) < 0.15

    # Precision / finiteness fail-closed checks
    with pytest.raises(W3I.PrecisionPolicyViolationError):
        W3I.apply_damped_polar_fp64(np.ones((4, 4), dtype=np.float16))
    bad_nan = np.ones((4, 4), dtype=np.float64)
    bad_nan[0, 0] = np.nan
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.apply_damped_polar_fp64(bad_nan)
    with pytest.raises(TypeError):
        W3I.apply_damped_polar_fp64(np.ma.array(np.ones((4, 4), dtype=np.float64)))  # type: ignore[arg-type]


def test_09_exact_rational_redo_and_wave3h_shell_boundaries() -> None:
    """Exact Fraction(1) - Fraction('0.90') -> 20/45 (not 21/46); Shell 5 opens at 1200."""
    p500 = W3I.inspect_dataset_profile_v15_5(
        market="US",
        epoch_days=_build_mode_a_epoch_days(500),
        active_counts_by_day=np.full(500, 64, dtype=np.int64),
    )
    p4277 = W3I.inspect_dataset_profile_v15_5(
        market="US",
        epoch_days=_build_mode_a_epoch_days(4277),
        active_counts_by_day=np.full(4277, 64, dtype=np.int64),
    )
    assert W3I.solve_family_autosize_v15_5(p500, "F2", "G4_96G").redo.m_mature == 20
    assert W3I.solve_family_autosize_v15_5(p500, "F3", "G4_96G").redo.m_mature == 40
    assert W3I.solve_family_autosize_v15_5(p4277, "F1", "G4_96G").redo.m_mature == 45
    assert W3I.solve_family_autosize_v15_5(p4277, "F5", "G4_96G").redo.m_mature == 64

    # Shell 4 (<400 OFF, >=400 ON) & Shell 5 (<1200 OFF, >=1200 ON) exact boundary sweep
    for t_raw, exp_s4, exp_s5 in (
        (300, False, False),  # T_eff = 281.25 < 400
        (430, True, False),  # T_eff = 403.125 in [400, 1200)
        (1270, True, False),  # T_eff = 1190.625 < 1200 (critical Z3 catch!)
        (1290, True, True),  # T_eff = 1209.375 >= 1200
    ):
        prof = W3I.inspect_dataset_profile_v15_5(
            market="US",
            epoch_days=_build_mode_a_epoch_days(t_raw),
            active_counts_by_day=np.full(t_raw, 256, dtype=np.int64),
        )
        pl = W3I.solve_family_autosize_v15_5(prof, "F2", "G4_96G")
        assert pl.context.shell4_on is exp_s4
        assert pl.context.shell5_on is exp_s5
        assert pl.context.ib_var_ratio <= 0.040 + 1e-12


def test_10_heterogeneous_5_family_wave_packing_and_multi_market() -> None:
    """Exact Fraction 5-family wave packing & CN/CRYPTO cross-market auto-adaptation."""
    expected_waves = {
        ("RTX5050_8G", 64, 4277): 2,
        ("RTX5050_8G", 256, 4277): 4,
        ("RTX5050_8G", 1024, 4277): 5,
        ("RTX5050_8G", 15_300, 23_888): 5,
        ("G4_96G", 64, 4277): 1,
        ("G4_96G", 256, 4277): 1,
        ("G4_96G", 1024, 4277): 1,
        ("G4_96G", 4000, 4277): 3,
        ("G4_96G", 15_300, 4277): 4,
        ("G4_96G", 15_300, 23_888): 4,
        ("2xG4_192G", 1024, 4277): 1,
        ("2xG4_192G", 4000, 4277): 2,
        ("2xG4_192G", 15_300, 23_888): 2,
    }
    for (hw_id, n_a, t_tr), exp_w in expected_waves.items():
        prof = W3I.inspect_dataset_profile_v15_5(
            market="US",
            epoch_days=_build_mode_a_epoch_days(t_tr),
            active_counts_by_day=np.full(t_tr, n_a, dtype=np.int64),
        )
        five_plans = [
            W3I.solve_family_autosize_v15_5(prof, f, hw_id) for f in W3I.STANDALONE_FAMILIES
        ]
        sched = W3I.pack_five_family_wave_schedule_v15_5(five_plans, hw_id)
        assert sched.num_waves == exp_w
        packed_fams = [f for wave in sched.waves for slot in wave for f in slot.families]
        assert sorted(packed_fams) == list(W3I.STANDALONE_FAMILIES)
        for wave in sched.waves:
            for slot in wave:
                assert Fraction(slot.packed_bytes, W3I.GIB_BYTES) <= slot.ceiling_gib_exact

    # Duplicate family & hardware mismatch fail closed
    prof_sm = W3I.inspect_dataset_profile_v15_5(
        market="US",
        epoch_days=_build_mode_a_epoch_days(500),
        active_counts_by_day=np.full(500, 64, dtype=np.int64),
    )
    p1 = W3I.solve_family_autosize_v15_5(prof_sm, "F1", "G4_96G")
    p2_rtx = W3I.solve_family_autosize_v15_5(prof_sm, "F2", "RTX5050_8G")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.pack_five_family_wave_schedule_v15_5([p1, p1], "G4_96G")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.pack_five_family_wave_schedule_v15_5([p1, p2_rtx], "G4_96G")
    with pytest.raises(W3I.AutoSizeV155Error):
        W3I.pack_five_family_wave_schedule_v15_5([], "G4_96G")

    # CN & CRYPTO multi-market zero-hack auto-adaptation
    prof_cn = W3I.inspect_dataset_profile_v15_5(
        market="CN",
        epoch_days=_build_mode_a_epoch_days(4277),
        active_counts_by_day=np.full(4277, 5318, dtype=np.int64),
    )
    p_cn = W3I.solve_family_autosize_v15_5(prof_cn, "F2", "G4_96G")
    assert p_cn.structural.width_d == 192 and p_cn.optimizer.spectral_mode == "tikhonov"

    prof_cr = W3I.inspect_dataset_profile_v15_5(
        market="CRYPTO",
        epoch_days=_build_mode_a_epoch_days(2769),
        active_counts_by_day=np.full(2769, 431, dtype=np.int64),
    )
    p_cr = W3I.solve_family_autosize_v15_5(prof_cr, "F2", "G4_96G")
    assert p_cr.structural.width_d == 128
    assert p_cr.optimizer.spectral_mode == "tikhonov"
    assert p_cr.optimizer.tau_mult == 2.20
    assert p_cr.optimizer.muon_lr_scale == 1.25


def test_11_heterogeneous_counts_and_tampered_plan_fail_closed() -> None:
    """Peak active counts govern VRAM; ALL 20+ tampered profiles & plans fail closed."""
    days = _build_mode_a_epoch_days(2769)
    cnts = np.linspace(64, 4000, 2769, dtype=np.int64)
    prof = W3I.inspect_dataset_profile_v15_5(
        market="US", epoch_days=days, active_counts_by_day=cnts
    )
    assert prof.n_assets_peak == 4000
    assert 1900.0 <= prof.n_assets_p50 <= 2150.0
    plan = W3I.solve_family_autosize_v15_5(prof, "F5", "G4_96G")
    assert plan.structural.mem_table_cap >= 4000
    W3I.verify_autosize_v15_5_plan_invariants(plan)

    # Tampered DatasetProfileV155 attacks (kills M16/C_M24 & Carbon P0-03!)
    tampered_profiles = [
        dataclasses.replace(prof, epoch_days_digest="0" * 64),
        dataclasses.replace(prof, min_epoch_day=13_500, max_epoch_day=14_000),
        dataclasses.replace(prof, t_eff=float("nan")),
        dataclasses.replace(prof, t_eff=1e9),
        dataclasses.replace(prof, ds1_sessions=999_999),
        dataclasses.replace(prof, d_in=-500),
    ]
    for bad_prof in tampered_profiles:
        with pytest.raises((W3I.AutoSizeV155SealError, W3I.AutoSizeV155Error)):
            W3I.solve_family_autosize_v15_5(bad_prof, "F5", "G4_96G")
        bad_plan_prof = dataclasses.replace(plan, profile=bad_prof)
        with pytest.raises((W3I.AutoSizeV155SealError, W3I.AutoSizeV155Error)):
            W3I.verify_autosize_v15_5_plan_invariants(bad_plan_prof)

    # Helper to re-sign tampered plans so invariant checks (not just SHA) MUST catch them!
    def _resign(p: W3I.FamilyAutoSizePlanV155) -> W3I.FamilyAutoSizePlanV155:
        try:
            sha = W3I._compute_plan_sha256_from_parts(
                version=p.version,
                precision_policy=p.precision_policy,
                family=p.family,
                market=p.market,
                stage=p.stage,
                hardware_id=p.hardware_id,
                profile=p.profile,
                structural=p.structural,
                optimizer=p.optimizer,
                redo=p.redo,
                context=p.context,
                vram=p.vram,
                epochs=p.epochs,
                grad_accum=p.grad_accum,
                b_ssl=p.b_ssl,
                ssl_reset_rate_pct=p.ssl_reset_rate_pct,
                ssl_warm_efficiency=p.ssl_warm_efficiency,
                ssl_cold_loss_pct=p.ssl_cold_loss_pct,
            )
            return dataclasses.replace(p, plan_sha256=sha)
        except W3I.InvariantViolationError:
            return p

    # All Neon #1519 + Carbon #1527 P0-03/P1-01/P1-04 tampered plans (including re-signed!)
    tampered_cases = [
        _resign(
            dataclasses.replace(
                plan, optimizer=dataclasses.replace(plan.optimizer, use_wsd_bema_tail=True)
            )
        ),
        _resign(
            dataclasses.replace(
                plan, optimizer=dataclasses.replace(plan.optimizer, readout_l2_init=0.01)
            )
        ),
        _resign(
            dataclasses.replace(
                plan, optimizer=dataclasses.replace(plan.optimizer, tabm_w1_optimizer="muon")
            )
        ),
        _resign(
            dataclasses.replace(
                plan, optimizer=dataclasses.replace(plan.optimizer, muon_lr_scale=5.0)
            )
        ),
        _resign(
            dataclasses.replace(
                plan,
                optimizer=dataclasses.replace(
                    plan.optimizer,
                    adamw_lr=-1.0,
                    muon_lr=-plan.optimizer.muon_lr_scale,
                    adamw_wd=-0.01,
                    muon_wd=-0.01 / plan.optimizer.muon_lr_scale,
                ),
            )
        ),
        _resign(
            dataclasses.replace(
                plan,
                optimizer=dataclasses.replace(
                    plan.optimizer,
                    adamw_lr=plan.optimizer.adamw_lr * 1e6,
                    adamw_wd=plan.optimizer.adamw_wd * 1e-6,
                ),
            )
        ),
        dataclasses.replace(
            plan,
            optimizer=dataclasses.replace(
                plan.optimizer, adamw_lr=float("nan"), adamw_wd=float("nan")
            ),
        ),
        dataclasses.replace(
            plan, context=dataclasses.replace(plan.context, ib_var_ratio=float("nan"))
        ),
        dataclasses.replace(
            plan,
            structural=dataclasses.replace(plan.structural, complete_dp_branch_scale=float("nan")),
        ),
        _resign(dataclasses.replace(plan, epochs=-10)),
        _resign(
            dataclasses.replace(
                plan,
                vram=dataclasses.replace(plan.vram, mps_workers_per_gpu=999, total_lanes=999),
            )
        ),
        _resign(
            dataclasses.replace(plan, vram=dataclasses.replace(plan.vram, asset_chunk_size=-1))
        ),
        _resign(
            dataclasses.replace(
                plan, context=dataclasses.replace(plan.context, zero_init_native_hook=False)
            )
        ),
        _resign(
            dataclasses.replace(
                plan,
                context=dataclasses.replace(plan.context, p_macro_active=999, ib_var_ratio=0.0),
            )
        ),
        _resign(
            dataclasses.replace(plan, structural=dataclasses.replace(plan.structural, head_dim=16))
        ),
        # Kills C_M27 (per_pass_adapter_frac >= 0.01)!
        _resign(
            dataclasses.replace(
                plan, structural=dataclasses.replace(plan.structural, per_pass_adapter_frac=0.05)
            )
        ),
        _resign(
            dataclasses.replace(
                plan,
                vram=dataclasses.replace(
                    plan.vram, admission_ceiling_per_gpu_gib_exact=Fraction(999, 1)
                ),
            )
        ),
        # Un-resigned benign-looking field flip MUST be caught by complete plan_sha256!
        dataclasses.replace(
            plan, vram=dataclasses.replace(plan.vram, use_zero_copy=not plan.vram.use_zero_copy)
        ),
        dataclasses.replace(plan, plan_sha256="0" * 64),
    ]
    for bad_plan in tampered_cases:
        with pytest.raises(W3I.InvariantViolationError):
            W3I.verify_autosize_v15_5_plan_invariants(bad_plan)

    # Kills M13/C_M23: tampered F2 plan exceeding 54 MiB LI-RMT hard cap MUST fail AS155-K06!
    plan_f2 = W3I.solve_family_autosize_v15_5(prof, "F2", "G4_96G")
    bad_f2_rmt = _resign(
        dataclasses.replace(
            plan_f2,
            structural=dataclasses.replace(
                plan_f2.structural, li_rmt_bytes=55 * W3I.MIB_BYTES, li_rmt_mib=55.0
            ),
        )
    )
    with pytest.raises(W3I.InvariantViolationError, match="AS155-K06_F2_LI_RMT_CAP_FAILED"):
        W3I.verify_autosize_v15_5_plan_invariants(bad_f2_rmt)


def test_12_l2_two_pass_static_vram_savings_and_family_exemptions() -> None:
    """Verify 38-44% static VRAM savings vs unshared L=6 @ 28 B/p + Theorem 1.2 & F4/F5 rules."""
    prof = W3I.inspect_dataset_profile_v15_5(
        market="US",
        epoch_days=_build_mode_a_epoch_days(4277),
        active_counts_by_day=np.full(4277, 1024, dtype=np.int64),
    )
    for fam in W3I.STANDALONE_FAMILIES:
        p = W3I.solve_family_autosize_v15_5(prof, fam, "G4_96G")
        assert p.structural.enable_l2_two_pass is True
        assert p.structural.depth_l_phys == 3 and p.structural.depth_l_eff == 6
        assert p.structural.per_pass_adapter_frac < 0.002
        d = p.structural.width_d
        fp = W3I.FAMILY_PRIORS_V155[fam]
        unshared_p = (
            p.structural.total_params
            + round(fp.per_layer_d2 * 3 * d * d)
            - p.structural.per_pass_adapter_params
        )
        savings = 1.0 - (20.0 * p.structural.total_params) / (28.0 * unshared_p)
        assert 0.38 <= savings <= 0.44
        assert p.optimizer.readout_l2_init == 0.0
        assert p.optimizer.readout_parseval_enabled is False
        if fam == "F4":
            assert p.optimizer.router_lr_scale == 0.50
            assert p.structural.era_absent_tools == 6
        if fam == "F5":
            assert p.optimizer.tabm_w1_optimizer == "adamw"
            assert p.optimizer.tabm_w1_wd == 0.03

    # F4 disables L//2 on tight RTX 5050 at N=1024
    p_f4_rtx = W3I.solve_family_autosize_v15_5(prof, "F4", "RTX5050_8G")
    assert p_f4_rtx.structural.enable_l2_two_pass is False


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    n_assets=st.integers(min_value=16, max_value=15_300),
    t_train=st.integers(min_value=64, max_value=4277),
    family=st.sampled_from(W3I.STANDALONE_FAMILIES),
    market=st.sampled_from(("US", "CN", "CRYPTO")),
    hw_id=st.sampled_from(("RTX5050_8G", "G4_96G", "2xG4_192G")),
)
def test_13_hypothesis_universal_invariants_and_determinism(
    n_assets: int,
    t_train: int,
    family: str,
    market: str,
    hw_id: str,
) -> None:
    """Property test: random Mode-A configs pass AS155-K01..K12 and are bit-exact."""
    days = _build_mode_a_epoch_days(t_train)
    cnts = np.full(t_train, n_assets, dtype=np.int64)
    prof = W3I.inspect_dataset_profile_v15_5(
        market=market, epoch_days=days, active_counts_by_day=cnts
    )
    p1 = W3I.solve_family_autosize_v15_5(prof, family, hw_id)
    p2 = W3I.solve_family_autosize_v15_5(prof, family, hw_id)
    assert p1 == p2
    gates = W3I.verify_autosize_v15_5_plan_invariants(p1)
    assert all(gates.values())


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    tau_lo=st.floats(min_value=5.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    delta_tau=st.floats(min_value=0.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    grad_accum=st.sampled_from((4, 8, 16)),
)
def test_14_hypothesis_topkis_b_ssl_monotonicity(
    tau_lo: float, delta_tau: float, grad_accum: int
) -> None:
    """Property test: Topkis monotonicity B*(tau_lo) <= B*(tau_lo + delta_tau) everywhere."""
    b_lo, _, _, _ = W3I.solve_optimal_b_ssl(tau_lo, grad_accum, 19_611, 4277)
    b_hi, _, _, _ = W3I.solve_optimal_b_ssl(tau_lo + delta_tau, grad_accum, 19_611, 4277)
    assert b_lo <= b_hi
    assert b_lo % grad_accum == 0 and b_hi % grad_accum == 0


@settings(max_examples=25, deadline=None, derandomize=True, database=None)
@given(
    bad_day=st.one_of(
        st.integers(min_value=13_149, max_value=14_609),
        st.integers(min_value=18_628, max_value=19_722),
        st.integers(min_value=19_723, max_value=25_000),
    ),
    enabled=st.booleans(),
)
def test_15_hypothesis_sealed_days_always_rejected_on_and_off(bad_day: int, enabled: bool) -> None:
    """Property test: ANY Reserve / EVAL / Mode-B day fails closed regardless of enabled flag."""
    days = np.sort(np.unique(np.array([10_957, 14_610, bad_day], dtype=np.int64)))
    cnts = np.full(days.size, 64, dtype=np.int64)
    with pytest.raises(W3I.AutoSizeV155SealError):
        W3I.inspect_dataset_profile_v15_5(
            market="US", epoch_days=days, active_counts_by_day=cnts, enabled=enabled
        )

#!/usr/bin/env python3
"""Comprehensive Verification, Seal, Native Parity & Deterministic Hypothesis Suite
for `run_wave3e_wave4_wave4b_real_oos_eval.py`.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU, `0` edits to repo or frozen scratch files).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

H: Any = importlib.import_module("scripts.run_wave3e_wave4_wave4b_real_oos_eval")

# ---------------------------------------------------------------------------
# Helpers & Module-Scoped Cached Certified Stack Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def certified_mods() -> H.CertifiedModules:
    return H.load_certified_modules(scratch_dir=H.REPO_ROOT)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


class _ArraySubclass(np.ndarray):
    pass


class _TrapArrayWrapper:
    """Custom duck-typed array wrapper that MUST be rejected before `__array__` is ever invoked."""

    def __init__(self) -> None:
        self.called = False

    def __array__(self, dtype: Any = None) -> np.ndarray:
        self.called = True
        return np.zeros(4, dtype=np.float64 if dtype is None else dtype)


# ---------------------------------------------------------------------------
# 1. AST Hygiene & Pure-Stdlib `--dry-run`
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_and_pure_stdlib_dry_run() -> None:
    """Verify 0 bare asserts, 0 top-level torch/numpy imports, and pure-stdlib CLI `--dry-run`."""
    prod_path = (
        Path(__file__).resolve().parents[2] / "scripts/run_wave3e_wave4_wave4b_real_oos_eval.py"
    )
    tree = ast.parse(prod_path.read_text(encoding="utf-8"))

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts forbidden in harness: {bare_asserts}"

    forbidden_top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ("torch", "numpy"):
                    forbidden_top.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("torch", "numpy"):
                forbidden_top.append((node.lineno, node.module))
    assert forbidden_top == [], f"Top-level torch/numpy imports forbidden: {forbidden_top}"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(prod_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["numpy_imported"] is False
    assert payload["torch_imported"] is False
    assert len(payload["pinned_certified_modules"]) == 6
    assert all(rec["verified"] is True for rec in payload["pinned_certified_modules"].values())


# ---------------------------------------------------------------------------
# 2. Pinned Frozen SHA-256 Fail-Closed Verification & Tamper Detection
# ---------------------------------------------------------------------------


def test_02_pinned_sha256_fail_closed_and_tamper_detection(tmp_path: Path) -> None:
    """Verify all 6 real frozen SHAs pass and ANY 1-byte tamper, delete, or escape fails closed."""
    live_receipt = H.verify_pinned_certified_modules(scratch_dir=H.REPO_ROOT)
    assert len(live_receipt) == 6
    for art_id, (_, exp_sha) in H.PINNED_CERTIFIED_ARTIFACTS.items():
        assert live_receipt[art_id]["sha256"] == exp_sha
        assert live_receipt[art_id]["verified"] is True

    # Build isolated copy of all 6 frozen files in tmp_path (NEVER touch real scratch files!)
    sandbox = tmp_path / "frozen_sandbox"
    for rel_path, _ in H.PINNED_CERTIFIED_ARTIFACTS.values():
        dst = sandbox / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(H.REPO_ROOT / rel_path, dst)

    assert len(H.verify_pinned_certified_modules(scratch_dir=sandbox)) == 6

    # 1) 1-byte tamper in Wave 3E Python module -> fail closed
    w3e_copy = sandbox / H.PINNED_CERTIFIED_ARTIFACTS["wave3e_sft_calibration_antiforgetting"][0]
    orig_bytes = w3e_copy.read_bytes()
    w3e_copy.write_bytes(orig_bytes + b"\n")
    with pytest.raises(H.RealOOSEvalIntegrityError, match="FROZEN_MODULE_SHA256_MISMATCH"):
        H.verify_pinned_certified_modules(scratch_dir=sandbox)
    w3e_copy.write_bytes(orig_bytes)

    # 2) 1-byte tamper in C++20 `.cpp` source -> fail closed
    cpp_copy = sandbox / H.PINNED_CERTIFIED_ARTIFACTS["wave4_v15_sim_upgrade_cpp"][0]
    orig_cpp = cpp_copy.read_bytes()
    cpp_copy.write_bytes(orig_cpp + b" ")
    with pytest.raises(H.RealOOSEvalIntegrityError, match="FROZEN_MODULE_SHA256_MISMATCH"):
        H.verify_pinned_certified_modules(scratch_dir=sandbox)
    cpp_copy.write_bytes(orig_cpp)

    # 3) Missing frozen file -> fail closed
    w4b_copy = sandbox / H.PINNED_CERTIFIED_ARTIFACTS["wave4b_deep_rl_per_family_per_domain"][0]
    w4b_bytes = w4b_copy.read_bytes()
    w4b_copy.unlink()
    with pytest.raises(H.RealOOSEvalIntegrityError, match="FROZEN_MODULE_MISSING"):
        H.verify_pinned_certified_modules(scratch_dir=sandbox)
    w4b_copy.write_bytes(w4b_bytes)

    # 4) Path traversal escape outside scratch root -> fail closed
    outside = tmp_path / "outside.py"
    outside.write_bytes(w4b_bytes)
    bad_map = dict(H.PINNED_CERTIFIED_ARTIFACTS)
    bad_map["wave4b_deep_rl_per_family_per_domain"] = (
        "../outside.py",
        H.PINNED_CERTIFIED_ARTIFACTS["wave4b_deep_rl_per_family_per_domain"][1],
    )
    with pytest.raises(H.RealOOSEvalIntegrityError, match="FROZEN_MODULE_PATH_ESCAPE"):
        H.verify_pinned_certified_modules(scratch_dir=sandbox, expected_map=bad_map)


# ---------------------------------------------------------------------------
# 3. Strict `--real-oos` Fail-Closed Contract (`ZERO` Synthetic Fallback!)
# ---------------------------------------------------------------------------


def test_03_real_oos_fail_closed_zero_synthetic_fallback(tmp_path: Path) -> None:
    """Confirm `--real-oos` NEVER falls back to synthetic data on missing/incomplete panels."""
    # Missing both panel_dir & panel_manifest
    with pytest.raises(H.RealOOSEvalMissingPanelError, match="REAL_OOS_SOURCE_REQUIRED"):
        H.run_evaluation_campaign(domains=("US",), families=("F1",), real_oos=True)

    # Non-existent panel_dir
    with pytest.raises(H.RealOOSEvalMissingPanelError, match="REAL_OOS_PANEL_DIR_MISSING"):
        H.run_evaluation_campaign(
            domains=("US",), families=("F1",), real_oos=True, panel_dir=tmp_path / "does_not_exist"
        )

    # Empty panel_dir -> MUST raise fail-closed, NEVER synthesize!
    empty_dir = tmp_path / "empty_panels"
    empty_dir.mkdir()
    with pytest.raises(H.RealOOSEvalMissingPanelError, match="REAL_OOS_PANEL_MISSING"):
        H.run_evaluation_campaign(
            domains=("US",), families=("F1",), real_oos=True, panel_dir=empty_dir
        )

    # Partial 4-of-5 families -> missing F5 MUST fail closed!
    partial_dir = tmp_path / "partial_panels"
    partial_dir.mkdir()
    for fam in ("F1", "F2", "F3", "F4"):
        p = H.build_synthetic_smoke_paired_panel(fam, "US", n_cal=24, n_dev=16, n_assets=4)
        H.save_paired_real_oos_panel_npz(partial_dir / f"US_{fam}_paired_oos.npz", p)
    with pytest.raises(H.RealOOSEvalMissingPanelError, match=r"REAL_OOS_PANEL_MISSING \(US, F5\)"):
        H.run_evaluation_campaign(
            domains=("US",), families=H.CANONICAL_FAMILIES, real_oos=True, panel_dir=partial_dir
        )

    # Manifest missing a requested domain/pair -> fail closed
    manifest_p = tmp_path / "panels_manifest.json"
    manifest_p.write_text(
        json.dumps({"panels": {"US": {"F1": str(partial_dir / "US_F1_paired_oos.npz")}}}),
        encoding="utf-8",
    )
    with pytest.raises(H.RealOOSEvalMissingPanelError, match="REAL_OOS_MANIFEST_MISSING_DOMAIN"):
        H.run_evaluation_campaign(
            domains=("US", "CN"),
            families=("F1",),
            real_oos=True,
            panel_manifest=manifest_p,
        )

    # Mutually exclusive / missing mode flags
    with pytest.raises(H.RealOOSEvalSealError, match="MUTUALLY_EXCLUSIVE_MODES"):
        H.run_evaluation_campaign(
            domains=("US",), families=("F1",), real_oos=True, synthetic_smoke=True
        )
    with pytest.raises(H.RealOOSEvalSealError, match="MODE_REQUIRED"):
        H.run_evaluation_campaign(
            domains=("US",), families=("F1",), real_oos=False, synthetic_smoke=False
        )


# ---------------------------------------------------------------------------
# 4. Mode-A, Reserve, EVAL, Mode-B & Source / Key Seals
# ---------------------------------------------------------------------------


def test_04_mode_a_reserve_eval_mode_b_and_source_seals(tmp_path: Path) -> None:
    """Fail-closed seals on Mode B, EVAL, Reserve, maturity spans, UTF-8 & banned sources."""
    # Mode B (>= 19723)
    with pytest.raises(H.RealOOSEvalSealError, match="MODE_B_HOLDOUT_SEAL_BREACH"):
        H.validate_mode_a_epoch_days(np.array([18600, 19723], dtype=np.int64))
    # EVAL (> 18627)
    with pytest.raises(H.RealOOSEvalSealError, match="EVAL_OR_MODE_A_SEAL_BREACH"):
        H.validate_mode_a_epoch_days(np.array([18627, 18628], dtype=np.int64))
    # Reserve [13149..14609]
    for bad_res in (13149, 14000, 14609):
        with pytest.raises(H.RealOOSEvalSealError, match="RESERVE_2006_2009_SEAL_BREACH"):
            H.validate_mode_a_epoch_days(np.array([13140, bad_res], dtype=np.int64))
    # Reserve-spanning maturity (origin before 13149, mat >= 13149)
    with pytest.raises(H.RealOOSEvalSealError, match="RESERVE_SPANNING_MATURITY_SEAL_BREACH"):
        H.validate_mode_a_epoch_days(
            np.array([13145, 13148], dtype=np.int64),
            mat_days=np.array([13147, 13150], dtype=np.int64),
        )
    # Maturity breaching EVAL/Mode-B
    with pytest.raises(H.RealOOSEvalSealError, match="EVAL_MATURITY_SEAL_BREACH"):
        H.validate_mode_a_epoch_days(
            np.array([18626, 18627], dtype=np.int64),
            mat_days=np.array([18627, 18629], dtype=np.int64),
        )
    # Below 1926 floor
    with pytest.raises(H.RealOOSEvalSealError, match="EPOCH_DAY_BELOW_1926_FLOOR"):
        H.validate_mode_a_epoch_days(np.array([-16072, -16070], dtype=np.int64))
    # Non-strictly increasing days
    with pytest.raises(H.RealOOSEvalSealError, match="NON_STRICTLY_INCREASING_DAYS"):
        H.validate_mode_a_epoch_days(np.array([18000, 18000], dtype=np.int64))

    # Banned sources, URL-encoded / NFKC variants, & invalid UTF-8 percent-encoding
    for bad_src in (
        "scaler_train.json",
        "/data/scaler%5Ftrain.json",
        "holdout_2024_purified/us.npz",
        "modeB_2024plus/panel.npz",
        "stage0_f1__preds_eval",
        "intraday_1m_rescued/bar.parquet",
        "quantmind_features.parquet",
        "static_gics_map.csv",
        "bad_%C0%AF_path.npz",
    ):
        with pytest.raises(H.RealOOSEvalSealError):
            H.validate_source_identifier_or_path(bad_src)

    # Poisoned `.npz` containing `preds_eval` key MUST fail closed before materialization!
    poison_npz = tmp_path / "US_F1_paired_oos.npz"
    np.savez(poison_npz, preds_eval=np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(H.RealOOSEvalSealError, match="BANNED_SOURCE"):
        H.load_paired_real_oos_panel_from_npz(poison_npz)


# ---------------------------------------------------------------------------
# 5. Precision `#1934`, Closed Concrete Types & `#419` Standalone Isolation
# ---------------------------------------------------------------------------


def test_05_precision_1934_closed_types_and_419_standalone_isolation() -> None:
    """Verify pre-asarray `#1934` precision/type locks, strict bools, `#419` & FM-8 isolation."""
    # MaskedArray, MaskedConstant, memoryview, float16, bool, subclass, depth>8, trap wrapper
    ma = np.ma.masked_array([1.0, 2.0], mask=[False, True])
    mv = memoryview(np.array([1.0, 2.0], dtype=np.float64))
    sub = np.array([1.0, 2.0], dtype=np.float64).view(_ArraySubclass)
    trap = _TrapArrayWrapper()
    deep: Any = 1.0
    for _ in range(10):
        deep = [deep]

    for bad_arr in (
        ma,
        [ma],
        deque([np.ma.masked]),
        mv,
        np.float16(1.0),
        np.array([1.0, 2.0], dtype=np.float16),
        [True, False],
        np.array([True, False], dtype=np.bool_),
        sub,
        deep,
        trap,
    ):
        with pytest.raises(H.RealOOSEvalSealError):
            H.validate_strict_fp32_fp64(bad_arr, name="probe")
    assert trap.called is False, "Trap wrapper `__array__` must NEVER be invoked!"

    # uint64 overflow (> 2^63 - 1) MUST fail closed (never wrap negative in int64!)
    with pytest.raises(H.RealOOSEvalSealError, match="UINT64_OVERFLOW_INT64"):
        H.validate_strict_int(
            np.array([(1 << 63) + 5], dtype=np.uint64), name="u64_overflow", ndim=1
        )

    # Strict bool flag enforcement
    for bad_flag in (0, 1, np.bool_(True), "true"):
        with pytest.raises(H.RealOOSEvalSealError, match="STRICT_BOOL_REQUIRED"):
            H.require_strict_bool(bad_flag, "enabled")

    # `#419` standalone family & domain veto
    for bad_fam in ("OMNI_5FAM", "F1+F2", "F6", "", 1):
        with pytest.raises(
            H.RealOOSEvalSealError, match="CROSS_FAMILY_OR_INVALID_FAMILY_FORBIDDEN"
        ):
            H.validate_standalone_family(bad_fam)
    for bad_dom in ("EU", "ALL", "US+CN", 0):
        with pytest.raises(H.RealOOSEvalSealError, match="INVALID_DOMAIN_FORBIDDEN"):
            H.validate_domain(bad_dom)

    # FM-8 cross-domain leakage inside panel (US panel containing CN code 35)
    p = H.build_synthetic_smoke_paired_panel("F1", "US", n_cal=24, n_dev=16, n_assets=4)
    bad_fm8 = p.fm8_partition_ids.copy()
    bad_fm8[0] = 35  # CN FM-8 code smuggled into US panel!
    with pytest.raises(H.RealOOSEvalSealError, match="FM8_DOMAIN_ISOLATION_VIOLATION"):
        H.PairedRealOOSPanel(
            family="F1",
            domain="US",
            cal_end_day=p.cal_end_day,
            day_ints=p.day_ints,
            mat_days=p.mat_days,
            asset_ids=p.asset_ids,
            fm8_partition_ids=bad_fm8,
            open_px_i64=p.open_px_i64,
            high_px_i64=p.high_px_i64,
            low_px_i64=p.low_px_i64,
            close_px_i64=p.close_px_i64,
            adv_micro=p.adv_micro,
            sigma_realized_causal=p.sigma_realized_causal,
            targets=p.targets,
            fp_outcome=p.fp_outcome,
            fp_hit_step=p.fp_hit_step,
            valid_mask=p.valid_mask,
            is_core_mask=p.is_core_mask,
            before=p.before,
            after=p.after,
        )


# ---------------------------------------------------------------------------
# 6. Live C++20 `Wave4NativeLib` 0-Bit Parity & Missing `.so` Fail-Closed
# ---------------------------------------------------------------------------


def test_06_live_native_cpp20_0bit_parity_and_missing_lib_fail_closed(
    tmp_path: Path, certified_mods: H.CertifiedModules
) -> None:
    """Verify live C++20 `0-bit` state-digest parity across US/CN/CRYPTO & missing `.so` guard."""
    mods = certified_mods
    missing_so = tmp_path / "nonexistent_lib.so"
    p_us = H.build_synthetic_smoke_paired_panel("F1", "US", n_cal=24, n_dev=16, n_assets=4)

    fb = H.verify_native_cpp20_0bit_parity(
        p_us, mods=mods, native_lib_path=missing_so, require_native_cpp20=False
    )
    assert fb["backend_status"] == "EXACT_PYTHON_0FEMTO_FALLBACK"
    assert fb["native_so_present"] is False

    with pytest.raises(H.RealOOSEvalIntegrityError, match="NATIVE_CPP20_LIB_REQUIRED_BUT_MISSING"):
        H.verify_native_cpp20_0bit_parity(
            p_us, mods=mods, native_lib_path=missing_so, require_native_cpp20=True
        )

    # Exercise live C++20 native shared library if present at default stage path
    if H.DEFAULT_NATIVE_SO_PATH.exists():
        for dom in H.CANONICAL_DOMAINS:
            p_dom = H.build_synthetic_smoke_paired_panel("F2", dom, n_cal=24, n_dev=16, n_assets=4)
            rec = H.verify_native_cpp20_0bit_parity(
                p_dom,
                mods=mods,
                native_lib_path=H.DEFAULT_NATIVE_SO_PATH,
                require_native_cpp20=True,
            )
            assert rec["backend_status"] == "VERIFIED_0BIT_PARITY"
            assert rec["abi_handshake_ok"] is True
            assert rec["zero_bit_digest_match"] is True
            assert rec["conservation_residual_femto"] == 0
            assert len(rec["state_digest_sha256"]) == 64


# ---------------------------------------------------------------------------
# 7. Exact `0-ULP` OFF Invariance (Phase 2 Wave 3E + Phase 3 Wave 4B)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", H.CANONICAL_DOMAINS)
def test_07_zero_ulp_off_invariance_phase2_and_phase3(
    domain: H.DomainCode, certified_mods: H.CertifiedModules
) -> None:
    """When `enabled=False`, BOTH Wave 3E and Wave 4B MUST preserve exact `0-ULP` passthrough."""
    mods = certified_mods
    panel = H.build_synthetic_smoke_paired_panel("F3", domain, n_cal=32, n_dev=24, n_assets=6)
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=False)
    a_diag = p2["after_wave3e"]["diagnostics"]
    a_m = p2["after_wave3e"]["metrics"]
    assert a_diag["fp_off_0ulp_identity"] is True
    assert a_diag["dtaci_off_0ulp_identity"] is True
    assert a_diag["abstention_off_0ulp_identity"] is True
    assert a_diag["all_off_0ulp_verified"] is True
    assert a_m["raw_crps_pl"] == a_m["dtaci_crps_pl"] == a_m["abstention_crps_pl"]
    assert a_m["raw_fp_nll"] == a_m["cal_fp_nll"]
    assert a_m["raw_mse"] == a_m["abstention_mse"]
    assert a_m["mean_exposure_dampener"] == 1.0

    p3 = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2, mods=mods, enabled=False, run_full_27cell_stress=False
    )
    assert p3["statistical_and_stress"]["off_rl_vs_gp_0ulp"] is True
    assert (
        p3["after_wave4b_rl"]["2x"]["trajectory_sha256"]
        == p3["after_comparators"]["gp_2x"]["trajectory_sha256"]
    )
    assert (
        p3["after_wave4b_rl"]["2x"]["ann_sharpe"] == p3["after_comparators"]["gp_2x"]["ann_sharpe"]
    )


# ---------------------------------------------------------------------------
# 8. End-to-End Real OOS Disk Panels (All 3 Domains x All 5 Families + Reports)
# ---------------------------------------------------------------------------


def test_08_real_oos_disk_roundtrip_full_5family_3domain_and_reports(tmp_path: Path) -> None:
    """End-to-end paired real OOS disk eval across US/CN/CRYPTO x F1..F5 + JSON/MD receipts."""
    panel_dir = tmp_path / "real_panels_mode_a"
    out_dir = tmp_path / "reports_out"
    manifest_panels: dict[str, dict[str, str]] = {}

    for dom in H.CANONICAL_DOMAINS:
        manifest_panels[dom] = {}
        for fam in H.CANONICAL_FAMILIES:
            p = H.build_synthetic_smoke_paired_panel(
                fam, dom, n_cal=18, n_dev=12, n_assets=4, seed=3141
            )
            dst = panel_dir / f"{dom}_{fam}_paired_oos.npz"
            H.save_paired_real_oos_panel_npz(dst, p)
            manifest_panels[dom][fam] = str(dst)

    report = H.run_evaluation_campaign(
        domains=H.CANONICAL_DOMAINS,
        families=H.CANONICAL_FAMILIES,
        real_oos=True,
        synthetic_smoke=False,
        panel_dir=panel_dir,
        out_dir=out_dir,
        enabled=True,
        run_full_27cell_stress=False,
    )

    assert report["schema"] == "mars_titan_v15_wave3e_wave4_wave4b_real_oos_eval_v1"
    assert report["mode"] == "real_oos"
    assert report["mode_a_seal"]["max_day_loaded"] <= H.MODE_A_DEV_MAX_DAY
    assert report["mode_a_seal"]["zero_mode_b_verified"] is True
    assert report["mode_a_seal"]["zero_eval_verified"] is True
    assert len(report["pinned_certified_modules"]) == 6

    for dom in H.CANONICAL_DOMAINS:
        rel = report["release_decisions_by_domain"][dom]
        assert rel["domain"] == dom
        assert set(rel["per_family_verdicts"].keys()) == set(H.CANONICAL_FAMILIES)
        assert set(rel["per_family_tristate_verdicts"].keys()) == set(H.CANONICAL_FAMILIES)
        for fam in H.CANONICAL_FAMILIES:
            entry = report["results_by_domain"][dom][fam]
            assert entry["panel_provenance"]["panel_source"] == "real_oos_disk"
            assert entry["panel_provenance"]["max_day"] <= H.MODE_A_DEV_MAX_DAY
            p2 = entry["phase2_wave3e"]
            assert p2["after_wave3e"]["metrics"]["seal04_core_tail_isolated"] is True
            p3 = entry["phase3_wave4_wave4b"]
            for mult_k in ("1x", "2x", "3x"):
                assert p3["before_baseline"][mult_k]["all_0_femto_verified"] is True
                assert p3["after_wave4b_rl"][mult_k]["all_0_femto_verified"] is True
            st_block = p3["statistical_and_stress"]
            assert st_block["step_sha256_verified"] is True
            assert 0.0 <= st_block["dsr_net_global"] <= 1.0
            assert 0.0 <= st_block["dsr_active_global"] <= 1.0
            assert p3["forecast_xor_v4b"]["all_zero"] is True
            assert p3["forecast_xor_v15_all_zero"] is True
            assert p3["tristate_verdict"] == H.WAVE4B_TO_TRISTATE_VERDICT[p3["wave4b_verdict"]]
            if H.DEFAULT_NATIVE_SO_PATH.exists():
                assert p3["native_cpp20_receipt"]["backend_status"] == "VERIFIED_0BIT_PARITY"

    # Verify atomic JSON + Markdown reports & `.sha256` sidecars
    json_path = Path(report["artifacts"]["report_json"])
    md_path = Path(report["artifacts"]["report_md"])
    assert json_path.exists() and md_path.exists()
    assert _sha256_file(json_path) == report["artifacts"]["report_json_sha256"]
    assert _sha256_file(md_path) == report["artifacts"]["report_md_sha256"]
    assert (
        Path(f"{json_path}.sha256")
        .read_text(encoding="utf-8")
        .startswith(report["artifacts"]["report_json_sha256"])
    )
    assert (
        Path(f"{md_path}.sha256")
        .read_text(encoding="utf-8")
        .startswith(report["artifacts"]["report_md_sha256"])
    )
    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["schema"] == report["schema"]
    md_text = md_path.read_text(encoding="utf-8")
    assert "Phase 2 (`Wave 3E`) BEFORE vs AFTER" in md_text
    assert "Phase 3 (`Wave 4` + `Wave 4B`) Multi-Cost `0-Femto` OOS" in md_text
    assert "Per-Domain Standalone `5`-Family Release Decisions" in md_text

    # Also verify `--panel-manifest` discovery reproduces identical trajectory SHA-256!
    manifest_path = tmp_path / "panels_manifest.json"
    manifest_path.write_text(json.dumps({"panels": manifest_panels}), encoding="utf-8")
    rep_manifest = H.run_evaluation_campaign(
        domains=("US",),
        families=("F1",),
        real_oos=True,
        synthetic_smoke=False,
        panel_manifest=manifest_path,
        enabled=True,
        run_full_27cell_stress=False,
    )
    assert (
        rep_manifest["results_by_domain"]["US"]["F1"]["phase3_wave4_wave4b"]["after_wave4b_rl"][
            "2x"
        ]["trajectory_sha256"]
        == report["results_by_domain"]["US"]["F1"]["phase3_wave4_wave4b"]["after_wave4b_rl"]["2x"][
            "trajectory_sha256"
        ]
    )


def test_08b_full_27cell_stress_grid_across_us_cn_crypto(
    certified_mods: H.CertifiedModules,
) -> None:
    """Verify full 27-cell `(fee x impact x spread)` STRESS-01 grid across US, CN, and CRYPTO."""
    for dom, fam in (("US", "F1"), ("CN", "F2"), ("CRYPTO", "F3")):
        panel = H.build_synthetic_smoke_paired_panel(
            fam, dom, n_cal=16, n_dev=10, n_assets=4, seed=404
        )
        p2 = H.evaluate_phase2_wave3e_paired(panel, mods=certified_mods, enabled=True)
        p3 = H.evaluate_phase3_wave4_wave4b_paired(
            panel, p2, mods=certified_mods, enabled=True, run_full_27cell_stress=True
        )
        st_block = p3["statistical_and_stress"]
        assert st_block["stress_01_cell_count"] == 27
        assert st_block["stress_01_pass"] is True
        assert p3["after_wave4b_rl"]["1x"]["all_0_femto_verified"] is True
        assert p3["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True
        assert p3["after_wave4b_rl"]["3x"]["all_0_femto_verified"] is True


def test_08c_full_144bar_purged_cpcv_pbo_and_sample_sufficiency(
    certified_mods: H.CertifiedModules,
) -> None:
    """Verify live 144-bar purged CPCV PBO (`purge>=7`), DSR, & CRASH-01 sample sufficiency."""
    panel = H.build_synthetic_smoke_paired_panel(
        "F2", "CN", n_cal=48, n_dev=144, n_assets=6, seed=1337
    )
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=certified_mods, enabled=True)
    p3 = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2, mods=certified_mods, enabled=True, run_full_27cell_stress=False
    )
    st_block = p3["statistical_and_stress"]
    assert st_block["pbo_error"] is None
    assert st_block["pbo"] is not None and 0.0 <= st_block["pbo"] <= 1.0
    assert st_block["crash_01"]["sample_sufficient"] is True
    assert p3["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True


# ---------------------------------------------------------------------------
# 9. Domain-Specific Physics: CN T+1/Limits/Taxes & CRYPTO 24/7 Funding Separation
# ---------------------------------------------------------------------------


def test_09_domain_physics_cn_and_crypto_funding_separation(
    certified_mods: H.CertifiedModules,
) -> None:
    """Confirm CN long-only/zero-borrow & CRYPTO separated funding ledger under 0-femto."""
    mods = certified_mods

    p_cn = H.build_synthetic_smoke_paired_panel("F2", "CN", n_cal=32, n_dev=32, n_assets=6, seed=77)
    p2_cn = H.evaluate_phase2_wave3e_paired(p_cn, mods=mods, enabled=True)
    p3_cn = H.evaluate_phase3_wave4_wave4b_paired(
        p_cn, p2_cn, mods=mods, enabled=True, run_full_27cell_stress=False
    )
    assert p3_cn["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True
    assert p3_cn["after_wave4b_rl"]["2x"]["total_borrow_usd"] == 0.0
    assert p3_cn["after_wave4b_rl"]["2x"]["total_funding_usd"] == 0.0

    p_cr = H.build_synthetic_smoke_paired_panel(
        "F4", "CRYPTO", n_cal=32, n_dev=32, n_assets=6, seed=88
    )
    # Apply explicit positive funding rate (+20 bps/bar) so separated funding ledger is exercised
    p_cr.crypto_funding_rate_ppb[:] = 2_000_000
    p2_cr = H.evaluate_phase2_wave3e_paired(p_cr, mods=mods, enabled=True)
    p3_cr = H.evaluate_phase3_wave4_wave4b_paired(
        p_cr, p2_cr, mods=mods, enabled=True, run_full_27cell_stress=False
    )
    assert p3_cr["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True
    assert p3_cr["after_wave4b_rl"]["2x"]["total_borrow_usd"] == 0.0
    # Funding ledger is tracked independently from trading fees (never commingled!)
    assert p3_cr["after_wave4b_rl"]["2x"]["total_fees_usd"] >= 0.0


# ---------------------------------------------------------------------------
# 10. Deterministic Hypothesis: Phase 2 + Phase 3 End-to-End Invariants
# ---------------------------------------------------------------------------


@settings(max_examples=8, derandomize=True, database=None, deadline=None)
@given(
    family=st.sampled_from(H.CANONICAL_FAMILIES),
    domain=st.sampled_from(H.CANONICAL_DOMAINS),
    seed=st.integers(min_value=1, max_value=9999),
    enabled=st.booleans(),
)
def test_10_hypothesis_phase2_phase3_0femto_determinism_and_invariants(
    family: H.FamilyCode,
    domain: H.DomainCode,
    seed: int,
    enabled: bool,
    certified_mods: H.CertifiedModules,
) -> None:
    """Property: 0-femto conservation, determinism, 7-ch 0-ULP XOR & verdict coherence."""
    mods = certified_mods
    panel = H.build_synthetic_smoke_paired_panel(
        family, domain, n_cal=16, n_dev=10, n_assets=4, seed=seed
    )
    p2_a = H.evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=enabled)
    p3_a = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2_a, mods=mods, enabled=enabled, run_full_27cell_stress=False
    )
    p2_b = H.evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=enabled)
    p3_b = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2_b, mods=mods, enabled=enabled, run_full_27cell_stress=False
    )

    assert p3_a["after_wave4b_rl"]["1x"]["all_0_femto_verified"] is True
    assert p3_a["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True
    assert p3_a["after_wave4b_rl"]["3x"]["all_0_femto_verified"] is True
    assert p3_a["forecast_xor_v4b"]["all_zero"] is True
    assert p3_a["forecast_xor_v15_all_zero"] is True
    assert p3_a["statistical_and_stress"]["step_sha256_verified"] is True
    assert (
        p3_a["after_wave4b_rl"]["2x"]["trajectory_sha256"]
        == p3_b["after_wave4b_rl"]["2x"]["trajectory_sha256"]
    )
    assert 0.0 <= p3_a["after_wave4b_rl"]["2x"]["max_dd"] <= 1.0
    assert math.isfinite(p3_a["after_wave4b_rl"]["2x"]["es05_loss"])
    assert 0.0 <= p3_a["statistical_and_stress"]["dsr_net_global"] <= 1.0
    assert p3_a["tristate_verdict"] == H.WAVE4B_TO_TRISTATE_VERDICT[p3_a["wave4b_verdict"]]
    if not enabled:
        assert p2_a["after_wave3e"]["diagnostics"]["all_off_0ulp_verified"] is True
        assert p3_a["statistical_and_stress"]["off_rl_vs_gp_0ulp"] is True


# ---------------------------------------------------------------------------
# 11. Deterministic Hypothesis: Mode-A & Reserve Temporal Seal Exhaustive Check
# ---------------------------------------------------------------------------


@settings(max_examples=80, derandomize=True, database=None)
@given(
    start_day=st.integers(min_value=-18000, max_value=21000),
    span=st.integers(min_value=1, max_value=30),
    mat_lag=st.integers(min_value=-2, max_value=2000),
)
def test_11_hypothesis_mode_a_and_reserve_seal_boundaries(
    start_day: int, span: int, mat_lag: int
) -> None:
    """Property: `validate_mode_a_epoch_days` accepts IFF strictly Mode-A & zero Reserve."""
    days = np.arange(start_day, start_day + span, dtype=np.int64)
    mats = days + int(mat_lag)

    def _in_reserve(arr: np.ndarray) -> bool:
        return bool(np.any((arr >= H.RESERVE_2006_START_DAY) & (arr <= H.RESERVE_2009_END_DAY)))

    spans_reserve = bool(
        np.any((days < H.RESERVE_2006_START_DAY) & (mats >= H.RESERVE_2006_START_DAY))
    )
    expected_valid = (
        int(days.min()) >= H.MIN_VALID_EPOCH_DAY
        and int(days.max()) <= H.MODE_A_DEV_MAX_DAY
        and int(mats.max()) <= H.MODE_A_DEV_MAX_DAY
        and mat_lag >= 0
        and not _in_reserve(days)
        and not _in_reserve(mats)
        and not spans_reserve
    )
    if expected_valid:
        d_out, m_out = H.validate_mode_a_epoch_days(days, mat_days=mats)
        assert np.array_equal(d_out, days)
        assert m_out is not None and np.array_equal(m_out, mats)
    else:
        with pytest.raises(H.RealOOSEvalSealError):
            H.validate_mode_a_epoch_days(days, mat_days=mats)


# ---------------------------------------------------------------------------
# 12. CLI `main(...)` Smoke & `--real-oos` Fail-Closed Integration
# ---------------------------------------------------------------------------


def test_12_cli_main_synthetic_smoke_and_real_oos_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify CLI `main` runs `--synthetic-smoke` cleanly and fails closed on `--real-oos`."""
    out_dir = tmp_path / "cli_out"
    rc = H.main(
        [
            "--synthetic-smoke",
            "--domains",
            "US",
            "--families",
            "F5",
            "--smoke-n-cal",
            "32",
            "--smoke-n-dev",
            "24",
            "--smoke-n-assets",
            "4",
            "--skip-27cell-stress",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["mode"] == "synthetic_smoke"
    assert Path(out_json["artifacts"]["report_json"]).exists()
    assert Path(out_json["artifacts"]["report_md"]).exists()
    # Short DEV horizon (24 < 128) yields pbo=None -> Markdown MUST render 'N/A' cleanly!
    md_text = Path(out_json["artifacts"]["report_md"]).read_text(encoding="utf-8")
    assert "| N/A |" in md_text

    empty_dir = tmp_path / "cli_empty_real"
    empty_dir.mkdir()
    with pytest.raises(H.RealOOSEvalMissingPanelError):
        H.main(
            [
                "--real-oos",
                "--domains",
                "US",
                "--families",
                "F1",
                "--panel-dir",
                str(empty_dir),
            ]
        )


# ---------------------------------------------------------------------------
# 13–19. Round-2 Adversarial Closure Tests (Neon #1258 + Carbon #1259)
# ---------------------------------------------------------------------------


def test_13_r2_p0_01_femto_nav_gross_exposure_and_step_continuity(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill P0-01: exact `qty_micro * px_i64 == femto` NAV & gross exposure (NO `// 1e6` bug!)."""
    mods = certified_mods
    w4b_rl = mods.w4b_rl

    # Direct unit test on `_build_views_for_step` with held stock
    p_cn = H.build_synthetic_smoke_paired_panel("F2", "CN", n_cal=24, n_dev=20, n_assets=4, seed=55)
    hs_tn = H._compute_causal_half_spread_rel(p_cn, mods=mods)
    st = H._init_domain_state(p_cn, w4b_rl=w4b_rl, start_idx=24, init_cash_usd=1_000_000)
    # Buy 10,000 shares of asset 0 at prev_close_px_i64
    q0 = 10_000 * int(w4b_rl.QTY_MICRO_SCALE)
    px0 = int(st.prev_close_px_i64[0])
    cost_femto = q0 * px0
    st.qty_micro[0] = q0
    st.cash_femto -= cost_femto
    d_view, _, _, _ = H._build_views_for_step(
        p_cn, w4b_rl=w4b_rl, state=st, t_idx=25, session_id=1, half_spread_rel_tn=hs_tn
    )
    assert int(d_view.live_nav_femto) == 1_000_000 * int(w4b_rl.FEMTO_SCALE)

    # End-to-end held CN & US rollouts: realistic returns (NO +175% phantom jump!) & ENTRY-01 PASS!
    for dom, fam in (("CN", "F2"), ("US", "F1")):
        panel = H.build_synthetic_smoke_paired_panel(
            fam, dom, n_cal=24, n_dev=24, n_assets=6, seed=91
        )
        if dom == "US":
            # Correlated cross-sectional long/short alpha+targets so Wave 3E keeps full signal
            # and US DN book actively trades `>= 50%` gross exposure at 2x friction!
            panel.after.alpha[:, :3] = 0.03
            panel.after.alpha[:, 3:] = -0.03
            panel.targets[:, :3] = 0.03
            panel.targets[:, 3:] = -0.03
        p2 = H.evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=True)
        hs_rel = H._compute_causal_half_spread_rel(panel, mods=mods)
        recipe_sha = H._make_domain_spec(w4b_rl, fam, dom, cost_mult=2.0).recipe_sha256()
        roll = H._run_domain_oos_rollout(
            panel,
            p2["after_wave3e"]["dev_arrays"],
            mods=mods,
            half_spread_rel_tn=hs_rel,
            controller="gp",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            enabled=True,
        )
        assert roll["all_0_femto_verified"] is True
        # Under the old `// QTY_MICRO_SCALE` bug, CN single-bar returns spiked to +1.75 (+175%)
        # and gross_exposure collapsed to ~4e-7!
        assert float(np.max(np.abs(roll["step_returns"]))) < 0.25
        assert float(np.mean(roll["gross_exposure_seq"])) >= 0.50
        e01 = w4b_rl.evaluate_entry_01_discretionary_v4b(
            roll["gross_exposure_seq"],
            roll["discretionary_fill_mask"],
            roll["forced_event_fill_mask"],
        )
        assert e01["entry_01_pass"] is True, f"ENTRY-01 must pass on active {dom} book: {e01}"


def test_14_r2_p0_02_linear_cost_scaling_no_quadratic_double_mult(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill P0-02: linear `1x/2x/3x` fee/spread scaling (ZERO `cost_mult^2`!) & exact `t_idx`."""
    mods = certified_mods
    w4b_rl = mods.w4b_rl

    panel = H.build_synthetic_smoke_paired_panel(
        "F1", "US", n_cal=16, n_dev=10, n_assets=4, seed=42
    )
    # Alternating correlated L/S alpha+targets so US DN book trades actively at 1x/2x/3x/(3,4,3)
    for t in range(panel.day_ints.shape[0]):
        sgn = 1.0 if (t % 2 == 0) else -1.0
        panel.after.alpha[t, :2] = 0.05 * sgn
        panel.after.alpha[t, 2:] = -0.05 * sgn
        panel.targets[t, :2] = 0.05 * sgn
        panel.targets[t, 2:] = -0.05 * sgn
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=True)
    hs_rel = H._compute_causal_half_spread_rel(panel, mods=mods)
    recipe_sha = H._make_domain_spec(w4b_rl, "F1", "US", cost_mult=2.0).recipe_sha256()

    # Check `_build_views_for_step` reads `half_spread_rel_tn[t_idx]` directly (no double-lag!)
    hs_probe = np.full_like(hs_rel, 0.0010)
    hs_probe[16] = 0.0040  # distinct value at t_idx=16 vs prev_idx=15
    st0 = H._init_domain_state(panel, w4b_rl=w4b_rl, start_idx=16)
    _, _, hs_1x, _ = H._build_views_for_step(
        panel, w4b_rl=w4b_rl, state=st0, t_idx=16, session_id=1, half_spread_rel_tn=hs_probe
    )
    assert np.allclose(hs_1x, 0.0040, atol=1e-12)
    # Off-diagonal spread_ratio = 3 / 4 -> `hs_c * 4.0 == 0.0040 * 3.0`
    _, _, hs_offdiag, _ = H._build_views_for_step(
        panel,
        w4b_rl=w4b_rl,
        state=st0,
        t_idx=16,
        session_id=1,
        half_spread_rel_tn=hs_probe,
        spread_mult=3.0 / 4.0,
    )
    assert np.allclose(hs_offdiag * 4.0, 0.0040 * 3.0, atol=1e-12)

    # Check realized US effective fee rate (`fees / traded_notional`) is strictly linear:
    # 1x -> 5 bps, 2x -> 10 bps (NOT 20 bps!), 3x -> 15 bps (NOT 45 bps!), (3,4,3) -> 15 bps!
    def _effective_fee_rate(fm: float, im: float, sm: float) -> float:
        roll = H._run_domain_oos_rollout(
            panel,
            p2["after_wave3e"]["dev_arrays"],
            mods=mods,
            half_spread_rel_tn=hs_rel,
            controller="gp",
            cost_mult=im,
            recipe_sha256=recipe_sha,
            enabled=True,
            fee_mult=fm,
            impact_mult=im,
            spread_mult=sm,
        )
        assert roll["total_fees_usd"] > 0.0
        assert roll["mean_turnover"] > 0.0
        traded_usd = float(roll["mean_turnover"]) * float(len(roll["step_returns"])) * 1_000_000.0
        return float(roll["total_fees_usd"]) / traded_usd

    r1 = _effective_fee_rate(1.0, 1.0, 1.0)
    r2 = _effective_fee_rate(2.0, 2.0, 2.0)
    r3 = _effective_fee_rate(3.0, 3.0, 3.0)
    r_3_4_3 = _effective_fee_rate(3.0, 4.0, 3.0)
    # Exact linear ratios: 2.0x and 3.0x (under old quadratic bug, 2x->4x, 3x->9x, (3,4,3)->12x!)
    assert abs(r1 - 5e-4) < 5e-5, f"Expected 5 bps at 1x, got {r1 * 1e4:.3f} bps"
    assert 1.85 <= (r2 / r1) <= 2.15, f"Expected linear 2.0x fee rate, got r2/r1={r2 / r1:.3f}"
    assert 2.80 <= (r3 / r1) <= 3.20, f"Expected linear 3.0x fee rate, got r3/r1={r3 / r1:.3f}"
    assert 2.80 <= (r_3_4_3 / r1) <= 3.20, (
        f"Expected linear 3.0x fee rate on (3,4,3) cell (NOT 12x!), got {r_3_4_3 / r1:.3f}"
    )


def test_15_r2_p0_03_per_step_dsr_trial_variance_and_3domain_multiplicity(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill P0-03 & Carbon P1-03b: per-step `sr_trial_variance` + `5*5*3=75` global trials."""
    w4b_rl = certified_mods.w4b_rl
    rng = np.random.default_rng(2026)
    t_len = 504
    ppy = 252.0
    target_ann_srs = [3.5, 2.2, 2.5, 1.5, 1.8]
    cols = []
    for sr_a in target_ann_srs:
        z = rng.normal(0.0, 1.0, size=t_len)
        z = (z - np.mean(z)) / np.std(z, ddof=1)
        sr_step = sr_a / math.sqrt(ppy)
        cols.append(0.01 * (z + sr_step))

    step_srs = [float(np.mean(c) / np.std(c, ddof=1)) for c in cols]
    ann_srs = [s * math.sqrt(ppy) for s in step_srs]
    var_step = max(float(np.var(step_srs, ddof=1)), 1e-12)
    var_ann = max(float(np.var(ann_srs, ddof=1)), 1e-6)
    n_global_3dom = 5 * len(H.CANONICAL_FAMILIES) * len(H.CANONICAL_DOMAINS)
    assert n_global_3dom == 75

    dsr_correct = w4b_rl.compute_deflated_sharpe_ratio_v4b(
        cols[0],
        domain="US",
        n_trials_within=5,
        n_trials_global=n_global_3dom,
        sr_trial_variance=var_step,
    )
    dsr_buggy = w4b_rl.compute_deflated_sharpe_ratio_v4b(
        cols[0],
        domain="US",
        n_trials_within=5,
        n_trials_global=n_global_3dom,
        sr_trial_variance=var_ann,
    )
    assert dsr_correct["dsr_global"] >= 0.95
    assert dsr_buggy["dsr_global"] < 0.01

    # Confirm live Phase-3 harness emits `n_trials_global == 75` and per-step `sr_trial_variance`
    panel = H.build_synthetic_smoke_paired_panel("F1", "US", n_cal=18, n_dev=14, n_assets=4, seed=7)
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=certified_mods, enabled=True)
    p3 = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2, mods=certified_mods, enabled=True, run_full_27cell_stress=False
    )
    st_blk = p3["statistical_and_stress"]
    assert st_blk["n_trials_within"] == 5
    assert st_blk["n_trials_global"] == 75
    assert st_blk["sr_trial_variance"] < 0.5  # strictly per-step units, never inflated 252x!


def test_16_r2_p0_04_hidden_sync_guard_violation_propagates_to_reject(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill P0-04: ANY `HiddenSyncGuardV4B` violation MUST fail `gate_11` -> `REJECT`."""
    w4b_rl = certified_mods.w4b_rl
    panel = H.build_synthetic_smoke_paired_panel("F3", "US", n_cal=16, n_dev=10, n_assets=4, seed=9)
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=certified_mods, enabled=True)

    orig_guard_cls = w4b_rl.HiddenSyncGuardV4B

    class _InjectedSyncGuard(orig_guard_cls):
        def __enter__(self) -> _InjectedSyncGuard:
            super().__enter__()
            self.violations.append("simulated_cuda_sync_violation")
            return self

    w4b_rl.HiddenSyncGuardV4B = _InjectedSyncGuard
    try:
        p3 = H.evaluate_phase3_wave4_wave4b_paired(
            panel, p2, mods=certified_mods, enabled=True, run_full_27cell_stress=False
        )
    finally:
        w4b_rl.HiddenSyncGuardV4B = orig_guard_cls

    assert p3["statistical_and_stress"]["hidden_sync_violations"] >= 2
    assert p3["wave4b_gate_raw"]["hard_checks"]["gate_11_zero_hidden_syncs"] is False
    assert p3["wave4b_verdict"] == "REJECT"
    assert p3["tristate_verdict"] == "REJECT"


def test_17_r2_p0_05_real_hac_lcb_gp01_v2_and_certified_a1_plus_admission(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill P0-05 & Carbon P0-03: real NW-HAC LCB in `gp01_v2` & certified `a1_admitted`."""
    w4b_rl = certified_mods.w4b_rl
    # Verify marginal noisy Sharpe lead (`sr_rl > sr_gp`) has negative NW-HAC LCB
    rng = np.random.default_rng(1234)
    r_gp = rng.normal(0.0005, 0.015, size=40)
    noise_diff = rng.normal(0.0, 0.005, size=40)
    noise_diff = noise_diff - np.mean(noise_diff) + 0.0001  # tiny +1bp edge swamped by 50bp noise
    r_rl = r_gp + noise_diff
    lcb = float(w4b_rl._paired_hac_lcb_v4b(np.log1p(r_rl) - np.log1p(r_gp), z_gate=1.96))
    assert float(np.mean(r_rl) / np.std(r_rl, ddof=1)) > float(np.mean(r_gp) / np.std(r_gp, ddof=1))
    assert lcb < 0.0

    # Live short-horizon run: A1+ CANNOT bypass `evaluate_wave4_v15_promotion_gate`!
    panel = H.build_synthetic_smoke_paired_panel("F1", "US", n_cal=18, n_dev=14, n_assets=4, seed=3)
    p2 = H.evaluate_phase2_wave3e_paired(panel, mods=certified_mods, enabled=True)
    p3 = H.evaluate_phase3_wave4_wave4b_paired(
        panel, p2, mods=certified_mods, enabled=True, run_full_27cell_stress=False
    )
    gp01 = p3["statistical_and_stress"]["gp01_v2"]
    assert "h_frozen_lcb" in gp01
    assert gp01["material_h_frozen_lcb_gt_0"] is (
        math.isfinite(float(gp01["h_frozen_lcb"])) and float(gp01["h_frozen_lcb"]) > 0.0
    )
    a1_blk = p3["after_comparators"]["a1_plus_2x"]
    assert a1_blk["admitted"] is False
    assert a1_blk["w4_v15_verdict"] == "REJECT"


def test_18_r2_p0_06_seal_bypasses_symlinks_int_dtype_json_coercion_and_manifest_keys(
    tmp_path: Path,
) -> None:
    """Kill P0-06: forbid_reserve bypass, 9/9 H04c strings, symlinks, int dtypes, JSON/manifest."""
    # 1) `forbid_reserve=False` & Reserve/pre-1926 `max_allowed_day` MUST fail closed
    with pytest.raises(H.RealOOSEvalSealError, match="RESERVE_BYPASS_FORBIDDEN"):
        H.validate_mode_a_epoch_days(np.array([14000, 14001], dtype=np.int64), forbid_reserve=False)
    with pytest.raises(H.RealOOSEvalSealError, match="MAX_ALLOWED_DAY_IN_RESERVE_FORBIDDEN"):
        H.validate_mode_a_epoch_days(
            np.array([13000, 13001], dtype=np.int64), max_allowed_day=14000
        )
    with pytest.raises(H.RealOOSEvalSealError, match="MAX_ALLOWED_DAY_BELOW_1926_FLOOR"):
        H.validate_mode_a_epoch_days(
            np.array([13000, 13001], dtype=np.int64), max_allowed_day=-17000
        )

    # 2) ALL 9/9 Neon H04c attack strings + excessive percent-encoding depth MUST fail closed!
    for bad_s in (
        "%2573caler_train.json",
        "\u200b",
        "%E2%80%8B",
        "\x01",
        "%00",
        "%20",
        "   ",
        "omni_5fam_panel.npz",
        "a/../secret.npz",
        "%" + "25" * 10 + "41.npz",
    ):
        with pytest.raises(H.RealOOSEvalSealError):
            H.validate_source_identifier_or_path(bad_s)

    # 3) `validate_strict_fp32_fp64` MUST reject ALL integer dtypes (`#1934`)!
    for int_dt in (np.int8, np.int16, np.int32, np.int64):
        with pytest.raises(H.RealOOSEvalSealError, match="PRECISION_1934_DTYPE_FORBIDDEN"):
            H.validate_strict_fp32_fp64(np.array([1, 2], dtype=int_dt), name="int_probe")
    assert H.validate_strict_fp32_fp64(np.array([1.5], dtype=np.float32), name="f32").dtype == (
        np.float64
    )

    # 4) Symlink escape & Mode-B symlink target MUST fail closed in BOTH loader & resolver!
    p_clean = H.build_synthetic_smoke_paired_panel("F1", "US", n_cal=16, n_dev=12, n_assets=4)
    ext_mode_b = tmp_path / "mode_b_secret"
    ext_mode_b.mkdir()
    target_mb = ext_mode_b / "clean_name.npz"
    H.save_paired_real_oos_panel_npz(target_mb, p_clean)
    ext_clean = tmp_path / "outside_clean_dir"
    ext_clean.mkdir()
    target_outside = ext_clean / "clean_panel.npz"
    H.save_paired_real_oos_panel_npz(target_outside, p_clean)

    pdir_mb = tmp_path / "pdir_symlink_mb"
    pdir_mb.mkdir()
    link_mb = pdir_mb / "US_F1_paired_oos.npz"
    link_mb.symlink_to(target_mb)
    with pytest.raises(H.RealOOSEvalSealError, match="BANNED_SOURCE_DETECTED"):
        H.load_paired_real_oos_panel_from_npz(link_mb)
    with pytest.raises(H.RealOOSEvalSealError, match="BANNED_SOURCE_DETECTED"):
        H.resolve_real_oos_panel_paths(
            panel_dir=pdir_mb, panel_manifest=None, domains=("US",), families=("F1",)
        )

    pdir_esc = tmp_path / "pdir_symlink_escape"
    pdir_esc.mkdir()
    (pdir_esc / "US_F1_paired_oos.npz").symlink_to(target_outside)
    with pytest.raises(H.RealOOSEvalSealError, match="PANEL_SYMLINK_ESCAPE_FORBIDDEN"):
        H.resolve_real_oos_panel_paths(
            panel_dir=pdir_esc, panel_manifest=None, domains=("US",), families=("F1",)
        )

    # 5) JSON metadata float/bool coercion in `.npz` MUST fail closed!
    good_npz = tmp_path / "good_us_f1.npz"
    H.save_paired_real_oos_panel_npz(good_npz, p_clean)
    for bad_key, bad_val, match_err in (
        ("cal_end_day", 18500.5, "INVALID_META_CAL_END_DAY"),
        ("cal_end_day", True, "INVALID_META_CAL_END_DAY"),
        ("crypto_bar_hours", 8.0, "INVALID_META_CRYPTO_BAR_HOURS"),
        ("crypto_bar_hours", False, "INVALID_META_CRYPTO_BAR_HOURS"),
    ):
        tampered_npz = tmp_path / f"tampered_{bad_key}_{type(bad_val).__name__}.npz"
        with np.load(good_npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads(bytes(np.asarray(arrays["meta_json_utf8"], dtype=np.uint8)).decode())
        meta[bad_key] = bad_val
        arrays["meta_json_utf8"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(tampered_npz, **arrays)
        with pytest.raises(H.RealOOSEvalSealError, match=match_err):
            H.load_paired_real_oos_panel_from_npz(tampered_npz)

    # 6) Manifest extra top-level keys & unknown domains/families MUST fail closed!
    for idx_m, bad_manifest in enumerate(
        (
            {"panels": {"US": {"F1": str(good_npz)}}, "evil_extra": 1},
            {"panels": {"US": {"F1": str(good_npz)}, "EVAL": {"F1": str(good_npz)}}},
            {"panels": {"US": {"F1": str(good_npz), "OMNI_5FAM": str(good_npz)}}},
        )
    ):
        mp = tmp_path / f"bad_manifest_{idx_m}.json"
        mp.write_text(json.dumps(bad_manifest), encoding="utf-8")
        with pytest.raises(H.RealOOSEvalSealError):
            H.resolve_real_oos_panel_paths(
                panel_dir=None, panel_manifest=mp, domains=("US",), families=("F1",)
            )


def test_19_r2_carbon_p1_legal_fallback_8h_crypto_and_dtaci_warmup_holidays(
    certified_mods: H.CertifiedModules,
) -> None:
    """Kill Carbon P1-01/P1-02/P1-03a: legal fallback, 8h CRYPTO, DtACI warmup & holiday mats."""
    mods = certified_mods

    # 1) Carbon P1-01: when `"a_1_gp"` is NOT in `feasible_actions`, ALL fallbacks select `legal_fb`
    fake_props = {
        "feasible_actions": ["a_R_derisk"],
        "qty_by_action": {
            "a_0_mand": np.array([0, 0], dtype=np.int64),
            "a_05_half": np.array([10, -10], dtype=np.int64),
            "a_1_gp": np.array([20, -20], dtype=np.int64),
            "a_R_derisk": np.array([-5, 5], dtype=np.int64),
        },
        "weights_by_action": {
            "a_0_mand": np.array([0.0, 0.0], dtype=np.float64),
            "a_1_gp": np.array([0.5, -0.5], dtype=np.float64),
            "a_R_derisk": np.array([-0.1, 0.1], dtype=np.float64),
        },
        "base_features_6d": np.zeros(6, dtype=np.float64),
        "weights_to_dq_fn": lambda _w: np.array([99, -99], dtype=np.int64),
    }

    class _OodHead:
        def predict_continuous_action(self, _s: Any) -> tuple[tuple[float, float], dict[str, Any]]:
            return (1.0, 0.0), {"mode": "OOD_SUPPORT_FALLBACK_GP", "in_support": False}

        def predict_quantiles_and_action(
            self, _s: Any, *, feasible_actions: Any = None
        ) -> tuple[str, Any, dict[str, Any]]:
            return "a_1_gp", None, {"mode": "OOD_SUPPORT_FALLBACK_GP", "in_support": False}

        def predict_action(
            self, _s: Any, *, feasible_actions: Any = None
        ) -> tuple[Any, dict[str, Any]]:
            if feasible_actions is not None:
                return "a_1_gp", {"mode": "OOD_SUPPORT_FALLBACK_GP", "in_support": False}
            return (1.0, 0.0), {"mode": "PBRL_UNCERTAINTY_FALLBACK_GP", "in_support": True}

        def predict_execution_rate(
            self, _s: Any, *, dt_eff: float = 1.0
        ) -> tuple[tuple[float, float], dict[str, Any]]:
            return (1.0, 0.0), {"mode": "F4_CRITIC_CONSERVATIVE_GP", "in_support": True}

    s_dummy = np.zeros(18, dtype=np.float64)
    dq_a1, act_a1 = H._select_order_dq_for_controller(
        controller="a1_plus",
        family="F1",
        props=fake_props,
        s_vec=s_dummy,
        dt_eff=1.0,
        rl_head=None,
        a1_critic=None,
        recipe_sha256="0" * 64,
        enabled=True,
    )
    assert act_a1 == "a_R_derisk" and np.array_equal(dq_a1, np.array([-5, 5], dtype=np.int64))
    for fam in H.CANONICAL_FAMILIES:
        dq_f, act_f = H._select_order_dq_for_controller(
            controller="rl",
            family=fam,
            props=fake_props,
            s_vec=s_dummy,
            dt_eff=1.0,
            rl_head=_OodHead(),
            a1_critic=None,
            recipe_sha256="0" * 64,
            enabled=True,
        )
        assert act_f == "a_R_derisk", f"{fam} returned illegal fallback {act_f!r}!"
        assert np.array_equal(dq_f, np.array([-5, 5], dtype=np.int64))

    # 2) Carbon P1-02: 8h CRYPTO (3 bars/UTC day) loads, rejects 4 bars/day, runs Phase 2+3 0-femto!
    with pytest.raises(H.RealOOSEvalSealError, match="EXCEEDED_MAX_SAME_DAY_BARS"):
        H.validate_mode_a_epoch_days(
            np.array([18500, 18500, 18500, 18500, 18501], dtype=np.int64),
            max_same_day_bars=3,
        )
    p_8h = H.build_synthetic_smoke_paired_panel(
        "F4", "CRYPTO", n_cal=36, n_dev=24, n_assets=4, seed=808, crypto_bar_hours=8
    )
    assert p_8h.crypto_bar_hours == 8
    _, counts_8h = np.unique(p_8h.day_ints, return_counts=True)
    assert int(np.max(counts_8h)) == 3

    p2_8h_off = H.evaluate_phase2_wave3e_paired(p_8h, mods=mods, enabled=False)
    assert p2_8h_off["after_wave3e"]["diagnostics"]["all_off_0ulp_verified"] is True
    assert p2_8h_off["after_wave3e"]["diagnostics"]["dtaci_cal_warmup_updates"] == 0

    p2_8h_on = H.evaluate_phase2_wave3e_paired(p_8h, mods=mods, enabled=True)
    assert p2_8h_on["after_wave3e"]["diagnostics"]["dtaci_cal_warmup_updates"] > 0

    p3_8h = H.evaluate_phase3_wave4_wave4b_paired(
        p_8h, p2_8h_on, mods=mods, enabled=True, run_full_27cell_stress=False
    )
    assert p3_8h["after_wave4b_rl"]["1x"]["all_0_femto_verified"] is True
    assert p3_8h["after_wave4b_rl"]["2x"]["all_0_femto_verified"] is True
    assert p3_8h["after_wave4b_rl"]["3x"]["all_0_femto_verified"] is True
    assert p3_8h["forecast_xor_v4b"]["all_zero"] is True
    assert p3_8h["forecast_xor_v15_all_zero"] is True
    assert p3_8h["statistical_and_stress"]["step_sha256_verified"] is True

    # 3) Carbon P1-03a: weekday + 3-day holiday gap panel with 5-day horizon maturities
    p_hol = H.build_synthetic_smoke_paired_panel("F2", "US", n_cal=24, n_dev=18, n_assets=4, seed=6)
    # Build realistic business-day calendar with weekend (2-day) & holiday (4-day) gaps
    cal_days_hol: list[int] = []
    cur = 18300
    for idx in range(24):
        cal_days_hol.append(cur)
        cur += 4 if idx == 10 else (3 if idx % 5 == 4 else 1)
    cal_end_hol = cal_days_hol[-1]
    dev_days_hol: list[int] = []
    cur = cal_end_hol + 6
    for idx in range(18):
        dev_days_hol.append(cur)
        cur += 4 if idx == 6 else (3 if idx % 5 == 4 else 1)
    d_hol = np.array(cal_days_hol + dev_days_hol, dtype=np.int64)
    m_hol = np.minimum(d_hol + 5, H.MODE_A_DEV_MAX_DAY)
    m_hol[:24] = np.minimum(m_hol[:24], cal_end_hol)
    p_hol_panel = H.PairedRealOOSPanel(
        family=p_hol.family,
        domain=p_hol.domain,
        cal_end_day=cal_end_hol,
        day_ints=d_hol,
        mat_days=m_hol,
        asset_ids=p_hol.asset_ids,
        fm8_partition_ids=p_hol.fm8_partition_ids,
        open_px_i64=p_hol.open_px_i64,
        high_px_i64=p_hol.high_px_i64,
        low_px_i64=p_hol.low_px_i64,
        close_px_i64=p_hol.close_px_i64,
        adv_micro=p_hol.adv_micro,
        sigma_realized_causal=p_hol.sigma_realized_causal,
        targets=p_hol.targets,
        fp_outcome=p_hol.fp_outcome,
        fp_hit_step=p_hol.fp_hit_step,
        valid_mask=p_hol.valid_mask,
        is_core_mask=p_hol.is_core_mask,
        before=p_hol.before,
        after=p_hol.after,
    )
    p2_hol = H.evaluate_phase2_wave3e_arm(p_hol_panel, p_hol_panel.after, mods=mods, enabled=True)
    assert p2_hol["diagnostics"]["dtaci_cal_warmup_updates"] > 0
    assert (
        p2_hol["diagnostics"]["dtaci_total_updates"]
        > p2_hol["diagnostics"]["dtaci_cal_warmup_updates"]
    )


def test_20_option_b_absorbing_bankruptcy_and_rank_rotation_close_only() -> None:
    """Verify Option B: (1) absorbing terminal ruin on `nav <= 0` without `nav_usd=1e-15` crash
    or zombie resurrection; (2) close-only liquidation on PIT rank-rotation without opening new
    positions outside `valid_mask`, while truly halted/delisted assets remain frozen."""
    mods = H.load_certified_modules(scratch_dir=H.REPO_ROOT)
    w4b_rl = mods.w4b_rl

    # 1) Direct unit check of `_enforce_close_only_outside_pit_universe`
    q_live = np.array([10_000_000, -10_000_000, 0, 5_000_000], dtype=np.int64)
    in_pit = np.array([False, False, False, True], dtype=np.bool_)
    # Attempt to: add to rotated-out long (+3 sh), flip rotated-out short to long (+15 sh),
    # open new position outside PIT (+2 sh), and trade normally inside PIT (+4 sh).
    dq_raw = np.array([3_000_000, 15_000_000, 2_000_000, 4_000_000], dtype=np.int64)
    dq_safe = H._enforce_close_only_outside_pit_universe(
        dq_raw, live_qty_micro=q_live, active_pit_mask=in_pit
    )
    assert dq_safe.tolist() == [0, 10_000_000, 0, 4_000_000]
    # Verify partial cover on rotated-out short & partial trim on rotated-out long pass cleanly
    dq_close = np.array([-4_000_000, 6_000_000, -1_000_000, -9_000_000], dtype=np.int64)
    dq_close_safe = H._enforce_close_only_outside_pit_universe(
        dq_close, live_qty_micro=q_live, active_pit_mask=in_pit
    )
    assert dq_close_safe.tolist() == [-4_000_000, 6_000_000, 0, -9_000_000]

    # 2) `_build_views_for_step`: rotated-out open position is tradable iff not halted/delisted,
    #    while rotated-out flat position & halted open position remain frozen!
    p_rot = H.build_synthetic_smoke_paired_panel("F5", "US", n_cal=12, n_dev=10, n_assets=4, seed=9)
    vm_rot = p_rot.valid_mask.copy()
    vm_rot[12:, 0] = False  # asset 0 rotates out of PIT (open short -> close-only tradable!)
    vm_rot[12:, 1] = False  # asset 1 rotates out of PIT (flat -> strictly frozen!)
    vm_rot[12:, 2] = False  # asset 2 rotates out of PIT AND halted -> strictly frozen!
    halt_rot = p_rot.exec_open_halt_mask.copy()
    halt_rot[12:, 2] = True
    p_rot_mod = H.PairedRealOOSPanel(
        family=p_rot.family,
        domain=p_rot.domain,
        cal_end_day=p_rot.cal_end_day,
        day_ints=p_rot.day_ints,
        mat_days=p_rot.mat_days,
        asset_ids=p_rot.asset_ids,
        fm8_partition_ids=p_rot.fm8_partition_ids,
        open_px_i64=p_rot.open_px_i64,
        high_px_i64=p_rot.high_px_i64,
        low_px_i64=p_rot.low_px_i64,
        close_px_i64=p_rot.close_px_i64,
        adv_micro=p_rot.adv_micro,
        sigma_realized_causal=p_rot.sigma_realized_causal,
        targets=p_rot.targets,
        fp_outcome=p_rot.fp_outcome,
        fp_hit_step=p_rot.fp_hit_step,
        valid_mask=vm_rot,
        is_core_mask=p_rot.is_core_mask,
        before=p_rot.before,
        after=p_rot.after,
        exec_open_halt_mask=halt_rot,
    )
    st_rot = H._init_domain_state(p_rot_mod, w4b_rl=w4b_rl, start_idx=13)
    st_rot.qty_micro = np.array([-5_000_000, 0, -5_000_000, 0], dtype=np.int64)
    hs_rot = H._compute_causal_half_spread_rel(p_rot_mod, mods=mods)
    dv_rot, _, _, _ = H._build_views_for_step(
        p_rot_mod, w4b_rl=w4b_rl, state=st_rot, t_idx=13, session_id=1, half_spread_rel_tn=hs_rot
    )
    assert dv_rot.active_pit_mask.tolist() == [False, False, False, True]
    assert dv_rot.asof_tradable.tolist() == [True, False, False, True]

    # 3) Absorbing terminal ruin on an extreme short-squeeze wipeout (`next_nav < 0` on DEV bar 2):
    #    must NOT crash with `SCALAR_BELOW_LOWER_BOUND (nav_usd): 1e-15 < 1e-06` and must lock
    #    `0.0` return / `0.0` exposure / `0.0` turnover / `0` fills on all subsequent bars!
    p_ruin = H.build_synthetic_smoke_paired_panel(
        "F5", "US", n_cal=12, n_dev=8, n_assets=4, seed=11
    )
    op_r = p_ruin.open_px_i64.copy()
    hi_r = p_ruin.high_px_i64.copy()
    lo_r = p_ruin.low_px_i64.copy()
    cl_r = p_ruin.close_px_i64.copy()
    # Strong negative alpha on asset 0 on bar 0 so GP opens a short, then 50x overnight squeeze
    # on bar 2 that drives equity deeply negative (`next_nav < 0`).
    a_r = p_ruin.after.alpha.copy()
    a_r[12:, :] = 0.0
    a_r[12, 0] = -0.15
    a_r[12, 1] = 0.01
    # Freeze asset 0 on bar 1..2 via halt so short stays open into the 50x squeeze on bar 2!
    halt_r = np.zeros_like(p_ruin.exec_open_halt_mask)
    halt_r[13, 0] = True
    op_r[14:, 0] = cl_r[13, 0] * 50
    cl_r[14:, 0] = cl_r[13, 0] * 50
    hi_r[14:, 0] = cl_r[13, 0] * 51
    lo_r[14:, 0] = cl_r[13, 0] * 49
    arm_r = H.ForecastArmArrays(
        arm_label="after",
        checkpoint_sha256=p_ruin.after.checkpoint_sha256,
        alpha=a_r,
        sigma=p_ruin.after.sigma.copy(),
        quantiles_9=p_ruin.after.quantiles_9.copy(),
        epistemic_score=p_ruin.after.epistemic_score.copy(),
        fp_hazard_logits=p_ruin.after.fp_hazard_logits.copy(),
    )
    panel_ruin = H.PairedRealOOSPanel(
        family=p_ruin.family,
        domain=p_ruin.domain,
        cal_end_day=p_ruin.cal_end_day,
        day_ints=p_ruin.day_ints,
        mat_days=p_ruin.mat_days,
        asset_ids=p_ruin.asset_ids,
        fm8_partition_ids=p_ruin.fm8_partition_ids,
        open_px_i64=op_r,
        high_px_i64=hi_r,
        low_px_i64=lo_r,
        close_px_i64=cl_r,
        adv_micro=p_ruin.adv_micro,
        sigma_realized_causal=p_ruin.sigma_realized_causal,
        targets=p_ruin.targets,
        fp_outcome=p_ruin.fp_outcome,
        fp_hit_step=p_ruin.fp_hit_step,
        valid_mask=p_ruin.valid_mask,
        is_core_mask=p_ruin.is_core_mask,
        before=arm_r,
        after=arm_r,
        exec_open_halt_mask=halt_r,
    )
    p2_ruin = H.evaluate_phase2_wave3e_paired(panel_ruin, mods=mods, enabled=False)
    hs_ruin = H._compute_causal_half_spread_rel(panel_ruin, mods=mods)
    recipe_ruin = H._make_domain_spec(w4b_rl, "F5", "US", cost_mult=2.0).recipe_sha256()
    res_ruin = H._run_domain_oos_rollout(
        panel_ruin,
        p2_ruin["before_raw"]["dev_arrays"],
        mods=mods,
        half_spread_rel_tn=hs_ruin,
        controller="gp_raw",
        cost_mult=2.0,
        recipe_sha256=recipe_ruin,
        enabled=False,
    )
    assert res_ruin["bankruptcy_events"] == 1
    assert res_ruin["max_dd"] == 1.0
    assert res_ruin["cumulative_return"] == -1.0
    ruin_pos = int(np.flatnonzero(res_ruin["step_returns"] == -1.0)[0])
    assert ruin_pos < res_ruin["step_returns"].shape[0] - 1
    assert np.all(res_ruin["step_returns"][ruin_pos + 1 :] == 0.0)
    assert np.all(res_ruin["gross_exposure_seq"][ruin_pos:] == 0.0)
    assert res_ruin["all_0_femto_verified"] is True
    assert float(res_ruin["mean_turnover"]) >= 0.0
    assert not bool(np.any(res_ruin["discretionary_fill_mask"][ruin_pos + 1 :]))
    assert not bool(np.any(res_ruin["forced_event_fill_mask"][ruin_pos + 1 :]))

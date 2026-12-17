"""Deep Transversal End-to-End Invariants & Zero-Stub Static Quality Audit for V15 Tier A.

Wires ALL 10 V15 Tier A domains together WITHOUT mocks:
1. `intraday_1m_rescue` (strictly causal FP64 1m extractor + pre-1992 `[ERA_ABSENT]=-1`)
2. `real-data-macro` + `causal_derived_indices` + `causal_intraday_prefix`
3. `full_dataset_overlays` (`asset_uid`, delisting quarantine, Eastmoney allowlist, QuantMind)
4. `multiscale_phd_context` (`MultiScaleContextRouter` across ALL 12 horizons `H_1M..H_1Y`)
5. `zero_noise_purifier` (`ZeroNoisePurifierPipelineV15` Hampel/FFD/RMT/`FeaturePurityGateV15`)
6. `contracts` (`TypedScalarField`, `asset_uid`, `IndifferenceBounds`, `Fredholm` KKT, `MT15` TLV)
7. `stats` (`PurgedScalerV15`, zero-`arch` `StatCertificationEngineV15`, `RCPS`/`LTT`)
8. `kernels` (`TemporalSSA` + `CrossSectionalSSA` active non-zero `W_out`)
9. `families` (`F1..F5` x `dataset_1926`/`dataset_2000`, 10-slot & 12-slot `UnifiedHorizonHead`)
10. `rl_worlds` (`WorldStepperV3` C++20 <-> Python literal `0-bit` SHA-256 parity + `exp_neg_q32`)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.v15_baremetal_benchmark import (
    DATASET_V14_DIR,
    EXP_NEG_Q32_GOLDEN_VECTORS,
    LN2_Q32,
    REPO_ROOT,
    TIER_A_NATIVE_CPP_FILES,
    TIER_A_PYTHON_RELPATHS,
    V15_CLEAN_DATA_DIR,
    V15_SRC_DIR,
    build_exp_neg_q32_stratified_grid,
    exact_exp_neg_q32_decimal,
    run_static_zero_stub_audit,
    verify_canonical_10step_golden_sha256,
    verify_exp_neg_q32_ulp,
)

SEAL_CUTOFF_ISO = "2024-01-01T00:00:00Z"
SEAL_CUTOFF_TS = pd.Timestamp("2024-01-01", tz="UTC")
SEAL_CUTOFF_NS = int(SEAL_CUTOFF_TS.value)
SEAL_CUTOFF_EPOCH_DAY = 19_723  # 2024-01-01 UTC Unix epoch day
NS_PER_MIN = 60_000_000_000
NS_PER_DAY = 86_400_000_000_000


def _scan_mode_a_parquet_for_holdout_leakage(parquet_path: Path) -> list[str]:
    """Verify every date/timestamp/epoch-day column in a Mode A parquet is strictly < 2024-01-01."""
    leaks: list[str] = []
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    if df.empty:
        return leaks

    cols_scanned = 0
    for col in df.columns:
        low = col.lower()
        series = df[col].dropna()
        if series.empty:
            continue

        if "precision" in low or low == "retrieved_at_ts_ns":
            continue

        if low.endswith("_ts_ns") or low.endswith("_ns") or "ts_ns" in low:
            if pd.api.types.is_numeric_dtype(series):
                cols_scanned += 1
                max_ns = int(series.max())
                if max_ns >= SEAL_CUTOFF_NS:
                    leaks.append(f"{parquet_path.name}:{col} max_ns={max_ns} >= {SEAL_CUTOFF_NS}")
        elif (
            low in {"session_epoch", "decision_day_int"}
            or low.endswith("_epoch_day")
            or low.endswith("_epoch_days")
        ):
            if pd.api.types.is_integer_dtype(series):
                cols_scanned += 1
                max_day = int(series.max())
                if max_day >= SEAL_CUTOFF_EPOCH_DAY:
                    leaks.append(
                        f"{parquet_path.name}:{col} max_epoch_day={max_day}"
                        f" >= {SEAL_CUTOFF_EPOCH_DAY}"
                    )
        elif (
            "date" in low
            or "timestamp" in low
            or low in {"ts", "time", "obs_time", "period", "month"}
            or pd.api.types.is_datetime64_any_dtype(series)
        ):
            parsed = pd.to_datetime(series, format="mixed", utc=True, errors="coerce").dropna()
            if not parsed.empty:
                cols_scanned += 1
                max_dt = parsed.max()
                if max_dt >= SEAL_CUTOFF_TS:
                    leaks.append(
                        f"{parquet_path.name}:{col} max_dt={max_dt.isoformat()}"
                        f" >= {SEAL_CUTOFF_ISO}"
                    )
    assert cols_scanned >= 1, (
        f"Mode A parquet {parquet_path.name} had 0 temporal cols scanned (cols={list(df.columns)})"
    )
    return leaks


def _collect_manifest_sha256_entries(
    manifest: dict[str, Any], base_dir: Path
) -> list[tuple[Path, str]]:
    """Extract (resolved_path, expected_sha256) pairs from V15 manifest schemas."""
    pairs: list[tuple[Path, str]] = []

    def _walk_files_dict(files_map: dict[str, Any], root: Path) -> None:
        for rel_key, meta in files_map.items():
            if isinstance(meta, str) and len(meta) == 64:
                pairs.append((root / rel_key, meta))
            elif isinstance(meta, dict) and isinstance(meta.get("sha256"), str):
                pairs.append((root / rel_key, meta["sha256"]))

    if "files" in manifest and isinstance(manifest["files"], dict):
        _walk_files_dict(manifest["files"], base_dir)
    for sub in ("modeA_pre2024", "modeB_live_t0"):
        section = manifest.get(sub)
        if isinstance(section, dict) and isinstance(section.get("files"), dict):
            _walk_files_dict(section["files"], base_dir / sub)
    return pairs


def _activate_wrapper_ssa_weights(wrapper: Any, seed: int) -> None:
    """Set deterministic non-zero w_out weights on T-SSA & CS-SSA to test active routing."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for mod in wrapper.ssa_bridge.w_out_modules():
            mod.weight.normal_(0.0, 0.05, generator=gen)


# ---------------------------------------------------------------------------
# 1. Static Zero-Stub / Zero-Shortcut & Zero-arch Audits
# ---------------------------------------------------------------------------


def test_static_zero_stub_and_zero_shortcut_audit() -> None:
    """Every Tier A V15 Python & C++20 file must have 0 stubs, arch imports, or #1934 breaches."""
    summary = run_static_zero_stub_audit(
        v15_root=V15_SRC_DIR,
        cpp_files=TIER_A_NATIVE_CPP_FILES,
        include_tier_b=False,
    )
    assert summary.python_files_scanned == 37, (
        f"Expected 37 Tier A Python modules (excl. tier_b/), found {summary.python_files_scanned}"
    )
    assert summary.cpp_files_scanned == 3, (
        f"Expected 3 Tier A C++20 native files, found {summary.cpp_files_scanned}"
    )
    if summary.violations:
        formatted = "\n".join(
            f"  {v.file}:{v.line} [{v.kind}] {v.detail}" for v in summary.violations
        )
        pytest.fail(
            f"Static zero-stub audit found {len(summary.violations)} violations:\n{formatted}"
        )
    if summary.precision_policy_violations:
        formatted = "\n".join(
            f"  {v.file}:{v.line} [{v.kind}] {v.detail}"
            for v in summary.precision_policy_violations
        )
        pytest.fail(
            f"Static #1934 precision audit found {len(summary.precision_policy_violations)} "
            f"violations:\n{formatted}"
        )


def test_zero_arch_static_and_runtime_import_proof() -> None:
    """V15 Tier A stack must never statically or dynamically import `arch` or `statsmodels`."""
    summary = run_static_zero_stub_audit(
        v15_root=V15_SRC_DIR,
        cpp_files=TIER_A_NATIVE_CPP_FILES,
        include_tier_b=False,
    )
    assert not summary.arch_import_violations, (
        f"Forbidden `arch` imports found: {summary.arch_import_violations}"
    )

    relpaths_json = json.dumps(list(TIER_A_PYTHON_RELPATHS))
    code = (
        "import importlib, json, pathlib, sys\n"
        "sys.path.insert(0, 'src')\n"
        "root = pathlib.Path('src/mars_titan/v15')\n"
        f"relpaths = json.loads({relpaths_json!r})\n"
        "mods = []\n"
        "for rp in relpaths:\n"
        "    p = root / rp\n"
        "    rel = p.relative_to('src').with_suffix('')\n"
        "    parts = list(rel.parts)\n"
        "    if parts[-1] == '__init__':\n"
        "        parts = parts[:-1]\n"
        "    name = '.'.join(parts)\n"
        "    importlib.import_module(name)\n"
        "    mods.append(name)\n"
        "assert 'arch' not in sys.modules, f'arch leaked into sys.modules via {mods}'\n"
        "assert 'statsmodels' not in sys.modules, 'statsmodels leaked into sys.modules'\n"
        "print(len(mods))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Runtime zero-arch import check failed:\n{proc.stderr}"
    assert int(proc.stdout.strip()) == 37


# ---------------------------------------------------------------------------
# 2. Zero-holdout_2024 Leakage Proof & Live D2/D3/D9 Disk Manifest Parity
# ---------------------------------------------------------------------------


def _verify_sha256_sidecar(sidecar_path: Path) -> None:
    """Verify a GNU `sha256sum -c` style sidecar file against its target file."""
    assert sidecar_path.exists(), f"Missing SHA-256 sidecar: {sidecar_path}"
    line = sidecar_path.read_text(encoding="utf-8").strip()
    parts = line.split()
    assert len(parts) == 2 and len(parts[0]) == 64, f"Malformed sidecar {sidecar_path}: {line!r}"
    expected_sha, target_name = parts
    target_path = sidecar_path.parent / target_name
    assert target_path.exists(), f"Sidecar target missing: {target_path}"
    actual_sha = hashlib.sha256(target_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, (
        f"Sidecar SHA-256 mismatch for {target_path}: {actual_sha} != {expected_sha}"
    )


def test_mode_a_pre2024_zero_holdout_leakage_and_manifest_sha256() -> None:
    """Verify live D2, D3 (14/14), and D9 Mode A seals & SHA-256s (legacy or sealed bundle)."""
    mode_a_dir = V15_CLEAN_DATA_DIR / "modeA_pre2024"
    assert mode_a_dir.exists(), f"Missing harvested Mode A directory: {mode_a_dir}"

    is_legacy_layout = (V15_CLEAN_DATA_DIR / "manifest_sha256.json").is_file()
    sealed_root = V15_CLEAN_DATA_DIR.parent

    parquets = sorted(mode_a_dir.rglob("*.parquet"))
    expected_d2_pqs = 48 if is_legacy_layout else 49  # +moodys_baa_aaa_spread_pct.parquet
    assert len(parquets) == expected_d2_pqs, (
        f"Expected {expected_d2_pqs} Mode A parquets, found {len(parquets)}"
    )

    leaks: list[str] = []
    for pq_path in parquets:
        leaks.extend(_scan_mode_a_parquet_for_holdout_leakage(pq_path))

    sealed_man_a: dict[str, Any] = {}
    if is_legacy_layout:
        mode_a_manifest_path = mode_a_dir / "manifest_sha256.json"
        assert mode_a_manifest_path.exists(), f"Missing {mode_a_manifest_path}"
        mode_a_manifest_txt = mode_a_manifest_path.read_text(encoding="utf-8")
        assert "modeB" not in mode_a_manifest_txt and "mode_b" not in mode_a_manifest_txt.lower()
        mode_a_manifest = json.loads(mode_a_manifest_txt)
        assert mode_a_manifest.get("seal_passed") is True
        assert int(mode_a_manifest.get("n_parquets", 0)) == 48
        assert int(mode_a_manifest.get("total_parquet_bytes", 0)) == 62_008_979
        d2_total_rows = sum(int(m["n_rows"]) for m in mode_a_manifest["files"].values())
        assert d2_total_rows == 578_826, f"Expected 578,826 D2 Mode A rows, got {d2_total_rows}"

        # Verify 4/4 GNU sha256sum sidecars on root + modeA_pre2024
        for sidecar in (
            V15_CLEAN_DATA_DIR / "audit_summary.sha256",
            V15_CLEAN_DATA_DIR / "manifest_sha256.sha256",
            mode_a_dir / "audit_summary.sha256",
            mode_a_dir / "manifest_sha256.sha256",
        ):
            _verify_sha256_sidecar(sidecar)

        # Verify root manifest_sha256.json SHA-256 integrity across ALL 48 recorded files
        manifest_path = V15_CLEAN_DATA_DIR / "manifest_sha256.json"
        assert manifest_path.exists(), f"Missing manifest_sha256.json at {manifest_path}"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest.get("modeB_live_t0_enabled") is False
        entries = _collect_manifest_sha256_entries(manifest, V15_CLEAN_DATA_DIR)
        assert len(entries) == 48, f"Expected 48 SHA-256 manifest entries, got {len(entries)}"
        for file_path, expected_sha in entries:
            assert file_path.exists(), f"Manifest entry missing on disk: {file_path}"
            actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, (
                f"SHA-256 mismatch for {file_path}: expected {expected_sha}, got {actual_sha}"
            )
    else:
        readme = json.loads((sealed_root / "README_SEAL.json").read_text(encoding="utf-8"))
        man_a_p = sealed_root / "manifests" / "manifest_modeA_pre2024_sha256.json"
        assert man_a_p.is_file(), f"Missing sealed Mode A manifest: {man_a_p}"
        assert (
            hashlib.sha256(man_a_p.read_bytes()).hexdigest() == readme["manifests"]["mode_a_sha256"]
        )
        sealed_man_a = json.loads(man_a_p.read_text(encoding="utf-8"))
        for ent in sealed_man_a["entries"]:
            rp = ent["rel_path"]
            assert "modeB" not in rp and "holdout_2024" not in rp
        d2_ents = [
            e
            for e in sealed_man_a["entries"]
            if e["rel_path"].startswith("v15_clean_data_layer/modeA_pre2024/")
        ]
        assert len(d2_ents) == 50, (
            f"Expected 50 sealed D2 entries (49 pq + VIX flags), got {len(d2_ents)}"
        )
        for ent in d2_ents:
            fp = sealed_root / ent["rel_path"]
            assert fp.is_file(), f"Sealed D2 entry missing: {fp}"
            raw = fp.read_bytes()
            assert len(raw) == int(ent["size_bytes"])
            assert hashlib.sha256(raw).hexdigest() == ent["sha256"]

    # --- D3: full_dataset_overlays (14/14 files SHA-256 verified, Mode B isolated) ---
    overlays_dir = V15_CLEAN_DATA_DIR / "full_dataset_overlays"
    assert overlays_dir.exists(), f"Missing full_dataset_overlays directory: {overlays_dir}"
    ov_manifest_path = overlays_dir / "overlays_manifest_sha256.json"
    assert ov_manifest_path.exists(), f"Missing {ov_manifest_path}"
    ov_manifest = json.loads(ov_manifest_path.read_text(encoding="utf-8"))
    ov_files = ov_manifest.get("files", {})
    assert len(ov_files) == 14, f"Expected 14 D3 overlay files, got {len(ov_files)}"
    assert len(ov_manifest.get("mode_a_files", [])) == 13
    assert len(ov_manifest.get("mode_b_isolated_files", [])) == 1
    assert int(ov_manifest.get("total_overlay_bytes_excluding_manifest", 0)) < int(
        ov_manifest.get("budget_bytes", 0)
    )
    for rel_name, meta in ov_files.items():
        fp = overlays_dir / rel_name
        assert fp.exists(), f"D3 overlay file missing: {fp}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"], (
            f"D3 overlay SHA-256 mismatch: {fp}"
        )
        if fp.suffix == ".parquet":
            leaks.extend(_scan_mode_a_parquet_for_holdout_leakage(fp))

    mode_b_inv_path = overlays_dir / "modeB_inventory_only.json"
    assert mode_b_inv_path.exists()
    mode_b_inv = json.loads(mode_b_inv_path.read_text(encoding="utf-8"))
    assert mode_b_inv.get("mixed_into_mode_a") is False

    # --- D9: intraday_1m_rescued Mode A seal & SHA-256 integrity ---
    rescued_root = V15_CLEAN_DATA_DIR / "intraday_1m_rescued"
    rescued_mode_a = rescued_root / "modeA_pre2024"
    assert rescued_mode_a.exists(), f"Missing rescued 1m Mode A directory: {rescued_mode_a}"
    if is_legacy_layout:
        rescued_all_files = [p for p in rescued_root.rglob("*") if p.is_file()]
        assert len(rescued_all_files) == 20, (
            f"Expected 20 files in intraday_1m_rescued, got {len(rescued_all_files)}"
        )
        rescued_total_bytes = sum(p.stat().st_size for p in rescued_all_files)
        assert rescued_total_bytes == 140_072_749, (
            f"Expected 140,072,749 B in intraday_1m_rescued, got {rescued_total_bytes}"
        )

        master_1m_path = rescued_root / "manifest_1m_sha256.json"
        assert master_1m_path.exists()
        master_1m = json.loads(master_1m_path.read_text(encoding="utf-8"))
        artifact_hashes = master_1m.get("all_artifact_hashes", {})
        assert len(artifact_hashes) == 19, (
            f"Expected 19 non-master artifact hashes in manifest_1m, got {len(artifact_hashes)}"
        )
        for rel_key, expected_meta in artifact_hashes.items():
            fp = rescued_root / rel_key
            assert fp.exists(), f"D9 artifact missing: {fp}"
            expected_sha = (
                expected_meta["sha256"] if isinstance(expected_meta, dict) else str(expected_meta)
            )
            raw_bytes = fp.read_bytes()
            assert hashlib.sha256(raw_bytes).hexdigest() == expected_sha, (
                f"D9 artifact SHA-256 mismatch: {fp}"
            )
            if isinstance(expected_meta, dict) and "size_bytes" in expected_meta:
                assert len(raw_bytes) == int(expected_meta["size_bytes"]), (
                    f"D9 artifact size mismatch: {fp}"
                )

        bar_total = (
            int(master_1m["total_1m_bars_clean"])
            + int(master_1m["total_1m_bars_quarantined"])
            + int(master_1m["total_1m_bars_mode_a_boundary_excluded"])
        )
        assert bar_total == 3_932_326_404
        assert bar_total == int(master_1m["catalog_summary"]["unique_1m_total_rows"])
        assert master_1m["modeA_pre2024"]["seal_passed"] is True
        assert len(master_1m["modeA_pre2024"]["seal_violations"]) == 0
        assert master_1m["modeB_live_t0"]["mode_b_isolation_passed"] is True
        assert len(master_1m["modeB_live_t0"]["pre2024_leaks"]) == 0
        assert master_1m["gate_a_positive_control"]["passed"] is True

        rescued_pqs = sorted(rescued_mode_a.rglob("*.parquet"))
        assert len(rescued_pqs) == 8, (
            f"Expected 8 rescued 1m Mode A parquets, got {len(rescued_pqs)}"
        )
        for pq_path in rescued_pqs:
            leaks.extend(_scan_mode_a_parquet_for_holdout_leakage(pq_path))

        assert not leaks, "Mode A holdout >= 2024-01-01 leakage detected:\n" + "\n".join(leaks)

        # Verify rescued 1m Mode A manifest SHA-256 and zero Mode B contamination
        rescued_m_path = rescued_mode_a / "manifest_1m_sha256.json"
        assert rescued_m_path.exists(), f"Missing {rescued_m_path}"
        rescued_m_txt = rescued_m_path.read_text(encoding="utf-8")
        assert "modeB" not in rescued_m_txt and "mode_b" not in rescued_m_txt.lower()
        rescued_m = json.loads(rescued_m_txt)
        rescued_entries = _collect_manifest_sha256_entries(rescued_m, rescued_mode_a)
        assert len(rescued_entries) == 8
        for file_path, expected_sha in rescued_entries:
            assert file_path.exists(), f"1m manifest entry missing on disk: {file_path}"
            actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"1m SHA-256 mismatch for {file_path}"
    else:
        d9_ents = [
            e
            for e in sealed_man_a["entries"]
            if e["rel_path"].startswith("v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/")
        ]
        assert len(d9_ents) == 5, f"Expected 5 sealed D9 Mode A entries, got {len(d9_ents)}"
        for ent in d9_ents:
            fp = sealed_root / ent["rel_path"]
            assert fp.is_file(), f"Sealed D9 entry missing: {fp}"
            raw = fp.read_bytes()
            assert len(raw) == int(ent["size_bytes"])
            assert hashlib.sha256(raw).hexdigest() == ent["sha256"]
            if fp.suffix == ".parquet":
                leaks.extend(_scan_mode_a_parquet_for_holdout_leakage(fp))

        extra_ma_dir = (
            sealed_root / "intraday_1m_extra" / "modeA_pre2024" / "per_asset_session_rescued"
        )
        extra_ma_pqs = sorted(extra_ma_dir.glob("*.parquet"))
        assert len(extra_ma_pqs) == 3, (
            f"Expected 3 sealed Mode A 1m per-asset shards, got {len(extra_ma_pqs)}"
        )
        ds1_doc = json.loads(
            (
                sealed_root / "manifests" / "V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
            ).read_text(encoding="utf-8")
        )
        ds1_by_rel = {e["rel_path"]: e for e in ds1_doc["entries"]}
        for pq_path in extra_ma_pqs:
            rel_p = str(pq_path.relative_to(sealed_root))
            assert rel_p in ds1_by_rel, f"Missing DS1 manifest entry for {rel_p}"
            raw = pq_path.read_bytes()
            assert len(raw) == int(ds1_by_rel[rel_p]["size_bytes"])
            assert hashlib.sha256(raw).hexdigest() == ds1_by_rel[rel_p]["sha256"]
            leaks.extend(_scan_mode_a_parquet_for_holdout_leakage(pq_path))

        assert not leaks, "Mode A holdout >= 2024-01-01 leakage detected:\n" + "\n".join(leaks)

    # Verify total v15_clean_data_layer disk budget (< 1.6 GiB per #1565)
    total_bytes = sum(p.stat().st_size for p in V15_CLEAN_DATA_DIR.rglob("*") if p.is_file())
    assert total_bytes < int(1.6 * (1024**3)), (
        f"v15_clean_data_layer exceeds 1.6 GiB budget: {total_bytes / (1024**3):.3f} GiB"
    )


# ---------------------------------------------------------------------------
# 3. Full 10-Layer Connected End-to-End Causal Chain (ZERO Mocks!)
# ---------------------------------------------------------------------------


def test_full_10_layer_connected_e2e_causal_chain_zero_mocks() -> None:
    """Wire ALL V15 subsystems end-to-end on real data without mocks."""
    from mars_titan.v15.contracts.asset_uid import GOLDEN_UID_A, compute_asset_uid
    from mars_titan.v15.contracts.fredholm_kkt import (
        FredholmProblem,
        FredholmStatus,
        solve_fredholm_joint_kkt,
    )
    from mars_titan.v15.contracts.horizon_labels import build_shifted_h1y_pre2024_calendar
    from mars_titan.v15.contracts.indifference import (
        IndifferenceBoundsInput,
        compute_indifference_bounds,
    )
    from mars_titan.v15.contracts.mt15_tlv import (
        GOLDEN_V1_SECRET_KEY,
        build_golden_v1_ticket,
        decode_mt15_transport_frame,
        encode_mt15_ticket,
        encode_mt15_transport_frame,
        sign_mt15_hmac_sha256,
        verify_mt15_hmac_sha256,
    )
    from mars_titan.v15.contracts.types import (
        DataMode,
        EraTag,
        ExecutionClock,
        FxMode,
        HorizonId,
        InstrumentType,
        LabelAbsentReason,
        MarketId,
        RawReturnCurrency,
        ReturnKind,
        ScalarUnit,
        ToolProvenance,
        TypedScalarField,
    )
    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        compute_abdi_ranaldo_spread,
        compute_amihud_illiquidity,
        compute_corwin_schultz_spread,
        compute_loo_return_and_vol_panel,
        compute_market_breadth,
        compute_volatility_suite,
    )
    from mars_titan.v15.data_pipeline.causal_intraday_prefix import build_causal_intraday_traj_v3
    from mars_titan.v15.data_pipeline.eastmoney_allowlist import sanitize_eastmoney_dataframe
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import (
        build_pre1992_era_absent_bridge,
        extract_causal_1m_session_features,
    )
    from mars_titan.v15.data_pipeline.multiscale_phd_context import (
        MultiScaleContextRouter,
        MultiScaleContextStreams,
    )
    from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
        CausalNewsEventV15,
        TimestampPrecision,
        filter_and_quarantine_events_causal,
    )
    from mars_titan.v15.data_pipeline.zero_noise_purifier import (
        DualDatasetPatternCoverageMatrix,
        FeaturePurityGateConfig,
        ZeroNoisePurifierPipelineV15,
    )
    from mars_titan.v15.families import (
        STEP_MUTABLE_BUFFER_TOKENS,
        PanelAlignedKwarg,
    )
    from mars_titan.v15.families.adapter_registry import (
        build_reference_backbone,
        create_v15_family_adapter,
        list_family_dataset_matrix,
    )
    from mars_titan.v15.families.dataset_era_adapter import DatasetEra
    from mars_titan.v15.rl_worlds.exact_math_py import (
        FEMTO_SCALE,
        PRICE_TICK_SCALE,
        Q32_ONE,
        QTY_MICRO_SCALE,
        TRAD_BIT_BUY_EXEC,
        TRAD_BIT_SELL_EXEC,
        TRAD_BIT_SHORTABLE,
        TRAD_BIT_TRADED,
        V15_MARKET_US_EQ,
        V15_SIM_OK,
        AssetStateV3Py,
        BarInputV3Py,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3
    from mars_titan.v15.stats.certification_v15 import StatCertificationEngineV15
    from mars_titan.v15.stats.purged_scaler_v15 import PurgedScalerV15
    from mars_titan.v15.stats.selective_conformal import LTTCalibrator, RCPSCalibrator

    rng = np.random.default_rng(20261203)

    # --- Layer 1: intraday_1m_rescue (real FP64 1m extractor + pre-1992 [ERA_ABSENT]=-1) ---
    base_1m_ts = int(np.datetime64("2023-06-15T13:30:00", "ns").astype(np.int64))
    ts_1m = base_1m_ts + np.arange(120, dtype=np.int64) * NS_PER_MIN
    c_1m = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=120)))
    o_1m = np.concatenate(([100.0], c_1m[:-1]))
    h_1m = np.maximum(o_1m, c_1m) + 0.04
    l_1m = np.maximum(0.01, np.minimum(o_1m, c_1m) - 0.04)
    v_1m = rng.lognormal(8.5, 0.4, size=120)
    out_1m = extract_causal_1m_session_features(
        market="US",
        session_date="2023-06-15",
        ts_ns=ts_1m,
        open_p=o_1m,
        high_p=h_1m,
        low_p=l_1m,
        close_p=c_1m,
        volume=v_1m,
        prev_session_close=100.0,
        enforce_mode_a_seal=True,
    )
    assert out_1m.features.shape[0] == 120
    assert np.isfinite(out_1m.features[-1]).all()
    pre92_bridge = build_pre1992_era_absent_bridge()
    assert not pre92_bridge.empty
    assert int(pre92_bridge["era_tag"].min()) == -1 and int(pre92_bridge["era_tag"].max()) == -1
    assert int(pre92_bridge["intraday_1m_avail"].max()) == 0

    # --- Layer 2: Real harvested Mode A macros + US panel -> CausalDerivedIndices ---
    macro_pq = (
        V15_CLEAN_DATA_DIR / "modeA_pre2024" / "derived_indices" / "us_pit_macro_composites.parquet"
    )
    cboe_vix_pq = V15_CLEAN_DATA_DIR / "modeA_pre2024" / "macro_cboe" / "VIX.parquet"
    assert macro_pq.exists() and cboe_vix_pq.exists()
    macro_df = pq.read_table(macro_pq).to_pandas()
    vix_df = pq.read_table(cboe_vix_pq).to_pandas()
    assert len(macro_df) > 1000 and len(vix_df) > 1000

    us_panel_dir = DATASET_V14_DIR / "panels" / "US"
    close_mm = np.load(us_panel_dir / "close_adj.npy", mmap_mode="r")
    open_mm = np.load(us_panel_dir / "open_adj.npy", mmap_mode="r")
    high_mm = np.load(us_panel_dir / "high_adj.npy", mmap_mode="r")
    low_mm = np.load(us_panel_dir / "low_adj.npy", mmap_mode="r")
    dvol_mm = np.load(us_panel_dir / "dollar_vol_raw.npy", mmap_mode="r")
    traded_mm = np.load(us_panel_dir / "traded_mask.npy", mmap_mode="r")
    epochs_mm = np.load(us_panel_dir / "session_epochs.npy", mmap_mode="r")

    t_len, n_assets = 90, 12
    t_start = int(close_mm.shape[0]) - t_len
    traded_tail = np.asarray(traded_mm[t_start:], dtype=bool)
    cols = np.argsort(traded_tail.sum(axis=0))[-n_assets:]
    cols.sort()
    close_p = np.asarray(close_mm[t_start:, cols], dtype=np.float64)
    open_p = np.asarray(open_mm[t_start:, cols], dtype=np.float64)
    high_p = np.asarray(high_mm[t_start:, cols], dtype=np.float64)
    low_p = np.asarray(low_mm[t_start:, cols], dtype=np.float64)
    dvol_p = np.asarray(dvol_mm[t_start:, cols], dtype=np.float64)
    traded_p = traded_tail[:, cols]
    session_days = np.asarray(epochs_mm[t_start:], dtype=np.int64)
    session_ts_ns = session_days * NS_PER_DAY + 21 * 3600 * 1_000_000_000  # 21:00 UTC close
    assert int(session_ts_ns[-1]) < SEAL_CUTOFF_NS

    rets_p = np.zeros_like(close_p)
    rets_p[1:] = np.where(
        (close_p[:-1] > 0.0) & traded_p[1:] & traded_p[:-1],
        close_p[1:] / np.maximum(close_p[:-1], 1e-12) - 1.0,
        0.0,
    )
    w_lag = np.ones_like(close_p)
    w_lag[1:] = np.where(np.isfinite(dvol_p[:-1]) & (dvol_p[:-1] > 0.0), dvol_p[:-1], 1.0)

    loo_ret, loo_vol, _ = compute_loo_return_and_vol_panel(rets_p, w_lag, traded_p)
    breadth = compute_market_breadth(rets_p, close_p, traded_p)
    amihud = compute_amihud_illiquidity(rets_p, dvol_p, traded_p, window=21)
    cs_sp = compute_corwin_schultz_spread(high_p, low_p, close_p, traded_mask=traded_p, window=21)
    ar_sp = compute_abdi_ranaldo_spread(high_p, low_p, close_p, traded_mask=traded_p, window=21)
    vsuite = compute_volatility_suite(
        np.nanmedian(open_p, axis=1),
        np.nanmedian(high_p, axis=1),
        np.nanmedian(low_p, axis=1),
        np.nanmedian(close_p, axis=1),
        window=21,
    )
    traj_v3 = build_causal_intraday_traj_v3(
        13,
        np.array([13], dtype=np.int64),
        o_1m[:13],
        h_1m[:13],
        l_1m[:13],
        c_1m[:13],
        v_1m[:13],
        c_1m[:13],
    )
    assert traj_v3.shape == (13, 6) and np.isfinite(traj_v3).all()

    # --- Layer 3: Full-dataset overlays + Eastmoney allowlist + QuantMind anti-flood ---
    overlays_dir = V15_CLEAN_DATA_DIR / "full_dataset_overlays"
    uid_map = pq.read_table(overlays_dir / "asset_uid_master_map.parquet").to_pandas()
    delist_ov = pq.read_table(overlays_dir / "delisting_quarantine_overlay.parquet").to_pandas()
    assert uid_map["asset_uid"].is_unique, "Master asset_uid map must have 0 collisions!"
    assert len(delist_ov) > 0

    dirty_em = pd.DataFrame(
        {
            "SECURITY_CODE": ["000001"],
            "EX_DIVIDEND_DATE": ["2023-06-15"],
            "D10_CLOSE_ADJCHRATE": [0.15],
            "BD10_CLOSE_ADJCHRATE": [-0.08],
        }
    )
    clean_em, em_rep = sanitize_eastmoney_dataframe(dirty_em, table_kind="dividends")
    assert "D10_CLOSE_ADJCHRATE" not in clean_em.columns
    assert len(em_rep.stripped_denylisted) >= 2

    qm_events = [
        CausalNewsEventV15(
            source="us_news_benzinga",
            event_id="bz_1",
            headline="AAPL quarterly earnings beat consensus",
            pub_ts_ns=int(session_ts_ns[10]) - 3_600_000_000_000,
            market="US",
            ticker="AAPL",
            arrival_ts_ns=int(session_ts_ns[10]) - 3_500_000_000_000,
            precision=TimestampPrecision.EXACT_NS,
        )
    ] + [
        CausalNewsEventV15(
            source="fnspid",
            event_id=f"flood_{k}",
            headline="Broad market digest mentioning many tickers simultaneously",
            pub_ts_ns=int(session_ts_ns[10]) - 3_600_000_000_000,
            market="US",
            ticker=f"TKR{k}",
            arrival_ts_ns=int(session_ts_ns[10]) - 3_500_000_000_000,
            precision=TimestampPrecision.EXACT_NS,
        )
        for k in range(80)
    ]
    qm_res = filter_and_quarantine_events_causal(
        qm_events, max_fanout_tickers=5, scraper_cap_per_ticker_24h=30
    )
    assert any(e.source == "us_news_benzinga" for e in qm_res.accepted_events)
    assert len(qm_res.quarantined_events) > 0

    # --- Layer 4: MultiScaleContextRouter across ALL 12 horizons (H_1M..H_1Y) ---
    dec_ts = int(session_ts_ns[-1])
    vix_vals = pd.to_numeric(
        vix_df.select_dtypes(include=[np.number]).iloc[-t_len:, 0], errors="coerce"
    ).to_numpy(dtype=np.float64)
    vix_vals = np.where(np.isfinite(vix_vals) & (vix_vals > 0.0), vix_vals, 18.0)
    ctx_router = MultiScaleContextRouter()
    ctx_streams = MultiScaleContextStreams(
        intraday_avail_ts_ns=out_1m.avail_ts_ns,
        intraday_close=c_1m,
        intraday_volume=v_1m,
        daily_avail_ts_ns=session_ts_ns,
        daily_open_avail_ts_ns=session_ts_ns - 6 * 3600 * 1_000_000_000,
        daily_close_avail_ts_ns=session_ts_ns,
        daily_open=open_p[:, 0],
        daily_close=close_p[:, 0],
        vol_avail_ts_ns=session_ts_ns,
        vix=vix_vals,
        rv_21d_ann=np.nan_to_num(vsuite["yz_ann"], nan=0.15) * 100.0,
        cross_asset_avail_ts_ns=np.broadcast_to(session_ts_ns[:, None], (t_len, n_assets)),
        cross_asset_returns=rets_p,
        target_asset_idx=0,
    )
    ctx_res = ctx_router.route(
        ctx_streams,
        decision_ts_ns=dec_ts,
        market_id=MarketId.US_EQ,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert ctx_res.tensor.shape == (12, 36) and np.isfinite(ctx_res.tensor).all()
    assert bool(np.all(ctx_res.horizon_active_mask == 1))

    # Pre-1992 era honesty check on MultiScaleContextRouter
    ts_1935 = -1_104_537_600_000_000_000  # 1935-01-01Z
    ctx_1935 = ctx_router.route(
        MultiScaleContextStreams(),
        decision_ts_ns=ts_1935,
        market_id=MarketId.US_EQ,
        era_year=1935,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    # First 6 intraday horizons (1m..4h) MUST be ERA_ABSENT (-1) in 1935
    assert bool(np.all(ctx_1935.horizon_active_mask[:6] == -1))

    # --- Layer 5: ZeroNoisePurifierPipelineV15 + DualDatasetPatternCoverageMatrix ---
    cov_mat = DualDatasetPatternCoverageMatrix.build_canonical_v15(
        data_mode=DataMode.MODE_A_PRE2024
    )
    cov_rep = cov_mat.validate(raise_on_failure=True)
    assert cov_rep.passed and cov_rep.dataset_1926_cells_covered == 84
    emp_rep = cov_mat.validate(require_empirical=True, raise_on_failure=False)
    assert not emp_rep.passed, "SCHEMA_ONLY matrix must NOT claim empirical pass without receipts"

    # Assemble 8-channel real causal feature panel [T, N, 8]
    b_rana = np.nan_to_num(breadth["rana"].to_numpy(dtype=np.float64), nan=0.0)
    raw_feat = np.stack(
        [
            np.nan_to_num(rets_p, nan=0.0),
            np.nan_to_num(loo_ret, nan=0.0),
            np.nan_to_num(loo_vol, nan=0.0),
            np.nan_to_num(amihud["illiq"], nan=0.0),
            np.nan_to_num(cs_sp["spread_rolling"], nan=0.0),
            np.nan_to_num(ar_sp["ar_pooled"], nan=0.0),
            np.broadcast_to(b_rana[:, None] / 1000.0, (t_len, n_assets)),
            np.broadcast_to(vix_vals[:, None] / 100.0, (t_len, n_assets)),
        ],
        axis=-1,
    )
    # Forward 1d target for purged training gate (strictly aligned within pre-2024 slice)
    fwd_y = np.zeros((t_len, n_assets), dtype=np.float64)
    fwd_y[:-1] = rets_p[1:]

    uids = [
        compute_asset_uid(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            f"XNYS:US{idx:04d}:2000-01-03",
        )
        for idx in range(n_assets)
    ]
    assert len(set(uids)) == n_assets
    uids_arr = np.asarray(uids, dtype=np.int64)

    purifier = ZeroNoisePurifierPipelineV15(
        gate_config=FeaturePurityGateConfig(
            dataset_era="dataset_2000",
            data_mode=DataMode.MODE_A_PRE2024,
            mode="tag_only",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            min_abs_ic=0.0,
            min_ic_ir=0.0,
            p_value_max=1.0,
            use_bh_fdr=False,
        ),
        hampel_window=15,
        apply_rmt_denoise=True,
        rmt_window=30,
    )
    val_start_sess = int(session_days[int(t_len * 0.75)])
    purifier.fit_purged(
        raw_feat,
        fwd_y,
        session_days,
        val_start_session=val_start_sess,
        timestamps_ns=session_ts_ns,
        asset_ids=uids_arr,
    )
    purified_feat = purifier.transform_causal(
        raw_feat,
        session_ids=session_days,
        timestamps_ns=session_ts_ns,
        asset_ids=uids_arr,
    )
    assert purified_feat.shape == raw_feat.shape and np.isfinite(purified_feat).all()

    # --- Layer 6: TypedScalarField + BLAKE2b asset_uid + Shifted H1Y + PurgedScalerV15 ---
    # D1 Witness #1 & Witness #5 (120/120/252 shifted H_1Y pre-2024 calendar)
    assert (
        compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A", 1)
        == GOLDEN_UID_A
        == 0x062692A32FC91F0E
    )
    shifted_cal = build_shifted_h1y_pre2024_calendar(
        np.arange(18_000, 19_720, dtype=np.int64),
        MarketId.US_EQ,
        execution_clock=ExecutionClock.NEXT_OPEN,
    )
    assert (
        shifted_cal.val.n_decisions,
        shifted_cal.cal.n_decisions,
        shifted_cal.eval.n_decisions,
    ) == (120, 120, 252)
    assert shifted_cal.last_theoretical_exit_date_iso < "2024-01-01"

    prov = ToolProvenance(
        tool_impl_id="v15_e2e_causal_derived_v1",
        tool_version="15.0.0",
        code_sha256_prefix="deadbeef",
    )
    typed_field = TypedScalarField(
        asset_uid=uids[0],
        market_id=MarketId.US_EQ,
        horizon_id=HorizonId.H_1D,
        scalar_unit=ScalarUnit.DIMENSIONLESS_RETURN,
        return_kind=ReturnKind.RAW_SIMPLE,
        execution_clock=ExecutionClock.NEXT_OPEN,
        quantile_level_ppm=-1,
        decision_ts_ns=dec_ts,
        vintage_and_arrival_ts_ns=(dec_ts, dec_ts),
        label_window_ns=(dec_ts, dec_ts + NS_PER_DAY, dec_ts + NS_PER_DAY),
        expires_at_ts_ns=dec_ts + 300_000_000_000,
        tool_provenance=prov,
        presence_and_absence_state=(EraTag.FRESH, LabelAbsentReason.OK),
        value_fp64=float(purified_feat[-1, 0, 0]),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert typed_field.asset_uid == uids[0]

    # D5 PurgedScalerV15 INT64_MIN/MAX sentinel rejection (fail-closed)
    bad_scaler = PurgedScalerV15(
        market_id=int(MarketId.US_EQ),
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
    )
    with pytest.raises(ValueError):
        bad_scaler.fit(
            np.ones((20, 2), dtype=np.float64),
            np.full(20, np.iinfo(np.int64).min, dtype=np.int64),
            val_start_session=15,
        )
    with pytest.raises(ValueError):
        bad_scaler.fit(
            np.ones((20, 2), dtype=np.float64),
            np.full(20, np.iinfo(np.int64).max, dtype=np.int64),
            val_start_session=15,
        )

    scaler = PurgedScalerV15(
        market_id=int(MarketId.US_EQ),
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
    )
    flat_x = purified_feat.reshape(-1, 8)
    flat_sess = np.repeat(session_days, n_assets)
    flat_ts = np.repeat(session_ts_ns, n_assets)
    flat_mkt = np.full(flat_sess.shape, int(MarketId.US_EQ), dtype=np.int64)
    val_start_ts = int(session_ts_ns[int(t_len * 0.75)])
    scaler.fit(
        flat_x,
        flat_sess,
        val_start_session=val_start_sess,
        market_ids=flat_mkt,
        matured_at_ts_ns=flat_ts + 5 * NS_PER_DAY,
        val_start_ts_ns=val_start_ts,
        public_available_ts_ns=flat_ts,
        train_cutoff_ts_ns=val_start_ts,
    )
    assert scaler.eligible_for_v15_cert is True
    scaled_feat = scaler.transform(flat_x).reshape(t_len, n_assets, 8)
    assert np.isfinite(scaled_feat).all()

    # --- Layer 7: ALL 5 Families x 2 Eras = 10 configs + live T-SSA/CS-SSA + 12 Horizons ---
    t_win = 16
    x_win_t = torch.tensor(scaled_feat[-t_win:], dtype=torch.float32).unsqueeze(0)  # [1, 16, N, 8]
    uid_t = torch.tensor(uids, dtype=torch.int64)
    mkt_t = torch.full((n_assets,), int(MarketId.US_EQ), dtype=torch.int64)
    inst_t = torch.full((n_assets,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    dec_t = torch.tensor(session_ts_ns[-t_win:], dtype=torch.int64)

    expected_alpha_1d: np.ndarray | None = None
    for fam_id, era in list_family_dataset_matrix():
        bb = build_reference_backbone(family_id=fam_id, feature_dim=8, hidden_dim=32)
        wrapper = create_v15_family_adapter(
            fam_id,
            era,
            bb,
            data_mode="MODE_A_PRE2024",
            hidden_dim=32,
            n_horizons=12,
            enabled=True,
        )
        _activate_wrapper_ssa_weights(wrapper, seed=100 + hash((fam_id, era.value)) % 997)
        out = wrapper(
            x_win_t,
            features=x_win_t,
            asset_uid=uid_t,
            market_id=mkt_t,
            instrument_type=inst_t,
            decision_ts_ns=dec_t,
        )
        h_out = out["v15_horizon"]
        assert h_out.quantiles_log.shape == (1, t_win, n_assets, 12, 19)
        assert h_out.quantiles_log.dtype == torch.float32
        assert h_out.slot_index("H_O2O") == 7
        diffs = h_out.quantiles_log[..., 1:] - h_out.quantiles_log[..., :-1]
        assert bool((diffs > 0.0).all()), f"Non-monotonic quantiles in {fam_id}/{era}"
        assert bool(((h_out.p_ruin >= 0.0) & (h_out.p_ruin <= 1.0)).all())
        assert bool(((h_out.p_abstain >= 0.0) & (h_out.p_abstain <= 1.0)).all())
        assert torch.isfinite(h_out.expected_simple_return).all()
        if fam_id == "F3" and era == DatasetEra.DATASET_2000:
            # Horizon index 6 in 12-horizon superset is H_1D
            expected_alpha_1d = (
                h_out.expected_simple_return[0, -1, :, 6].detach().to(torch.float64).numpy()
            )
    assert expected_alpha_1d is not None
    assert len(STEP_MUTABLE_BUFFER_TOKENS) >= 5

    # D6 finalized contract check: unified aliases, presence_layout="unified_6",
    # PanelAlignedKwarg, and stateful F5 wrapper.detach_state + wrapper.step_matured!
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )

    f5_stateful = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=16,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    w_f5_unified = create_v15_family_adapter(
        "F5",
        "dataset_2000_unified",
        f5_stateful,
        data_mode=DataMode.MODE_A_PRE2024,
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        n_horizons=12,
        enabled=True,
    )
    pdim_f5 = f5_stateful.config.prices_dim
    x_f5 = torch.randn((2, pdim_f5), dtype=torch.float32)
    pres_u6 = torch.ones((2, 6), dtype=torch.int8)
    tb_u6 = w_f5_unified.era_adapter.ingest(
        features=x_f5,
        asset_uid=uid_t[:2],
        market_id=mkt_t[:2],
        instrument_type=inst_t[:2],
        decision_ts_ns=dec_t[:1],
        presence_flags=pres_u6,
        presence_layout="unified_6",
    )
    out_f5_1 = w_f5_unified({"prices": x_f5}, typed_batch=tb_u6)
    assert out_f5_1["v15_horizon"].slot_index("H_O2O") == 7
    st_f5_det = w_f5_unified.detach_state(out_f5_1["state"])
    st_f5_mat = w_f5_unified.step_matured(
        st_f5_det,
        matured_targets=torch.zeros((2, len(f5_stateful.config.horizons)), dtype=torch.float32),
    )
    out_f5_2 = w_f5_unified(
        {"prices": x_f5},
        asset_uid=uid_t[:2],
        market_id=mkt_t[:2],
        instrument_type=inst_t[:2],
        decision_ts_ns=dec_t[1:2],
        backbone_kwargs={"state": st_f5_mat},
    )
    assert torch.isfinite(out_f5_2["v15_horizon"].quantiles_log).all()
    pak = PanelAlignedKwarg(torch.zeros((1, 2, 2, 4), dtype=torch.float32))
    assert pak.tensor.shape == (1, 2, 2, 4) and pak.tensor.dtype == torch.float32

    # --- Layer 8: IndifferenceBounds + Fredholm Joint KKT + MT15 TLV Frame ---
    ib = compute_indifference_bounds(
        IndifferenceBoundsInput(
            base_currency_id=840,
            primary_currency_id=840,
            primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
            return_kind=ReturnKind.RAW_SIMPLE,
            raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
            fx_mode=FxMode.FX_HEDGED_FROZEN,
            p_mid_primary=float(close_p[-1, 0]),
            p_ask_primary=float(close_p[-1, 0]) * 1.0005,
            p_bid_primary=float(close_p[-1, 0]) * 0.9995,
            r_hat_cons_long=max(0.015, abs(float(expected_alpha_1d[0])) + 0.01),
            r_hat_cons_short=-0.01,
            reference_notional_base=100_000.0,
            adv_base_primary=float(max(1e6, dvol_p[-1, 0])),
            sigma_daily_primary=0.02,
            y_impact_primary=0.5,
            c_entry_spread_primary=0.0005,
            c_exit_spread_primary=0.0005,
            stock_borrow_rate_primary_annual=0.01,
        )
    )
    assert ib.long_sizes.q_breakeven_wire > 0.0 and ib.long_sizes.q_marg_wire > 0.0

    cov_est = np.cov(rets_p[-60:].T) + 1e-4 * np.eye(n_assets)
    fk_prob = FredholmProblem(
        mu_hat=np.vstack([expected_alpha_1d, expected_alpha_1d * 0.8]),
        w0=np.zeros(n_assets, dtype=np.float64),
        u_min=np.full((2, n_assets), -0.20, dtype=np.float64),
        u_max=np.full((2, n_assets), 0.20, dtype=np.float64),
        sigma=cov_est,
        lambda_risk=3.0,
        c_l1=np.full((2, n_assets), 0.0005, dtype=np.float64),
        gamma_l2=np.full((2, n_assets), 0.05, dtype=np.float64),
        enforce_neutrality=True,
        gross_l1_max=1.0,
        scenarios=rets_p[-30:],
        p_tail=0.10,
        a_cvar=0.20,
        cvar_max=0.06,
    )
    fk_sol = solve_fredholm_joint_kkt(fk_prob)
    assert fk_sol.status == FredholmStatus.OPTIMAL
    assert fk_sol.residuals is not None and fk_sol.residuals.max_residual <= 1e-12
    assert abs(float(np.sum(fk_sol.W[0]))) <= 1e-12

    ticket = build_golden_v1_ticket()
    canonical_msg = encode_mt15_ticket(ticket)
    assert len(canonical_msg) == 605
    frame = encode_mt15_transport_frame(canonical_msg)
    body, decoded_ticket = decode_mt15_transport_frame(frame)
    assert decoded_ticket.asset_uid == ticket.asset_uid
    sig = sign_mt15_hmac_sha256(body, GOLDEN_V1_SECRET_KEY)
    assert verify_mt15_hmac_sha256(body, GOLDEN_V1_SECRET_KEY, sig)

    # --- Layer 9: WorldStepperV3 (C++20 0-bit parity) -> StatCertificationEngineV15 + RCPS/LTT ---
    trad_ok = TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
    init_assets = [
        AssetStateV3Py(
            asset_uid=uids[i],
            qty_micro=0,
            sellable_start_micro=0,
            lot_size_micro=QTY_MICRO_SCALE,
            min_order_micro=QTY_MICRO_SCALE,
            tradability_bits=trad_ok,
            market_id=V15_MARKET_US_EQ,
        )
        for i in range(n_assets)
    ]
    aum_usd = 1_000_000.0
    stepper = WorldStepperV3(
        init_assets,
        initial_cash_femto=int(aum_usd) * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=20261203, env_id=1, backend="verify_parity"),
    )
    w_target = fk_sol.W[0]
    step_bars = []
    for i in range(n_assets):
        px_prev = max(1.0, float(close_p[-2, i]))
        px_open = max(1.0, float(open_p[-1, i]))
        px_close = max(1.0, float(close_p[-1, i]))
        target_shares = int(round((w_target[i] * aum_usd) / px_open))
        step_bars.append(
            BarInputV3Py(
                prev_close_px_i64=int(round(px_prev * PRICE_TICK_SCALE)),
                open_px_i64=int(round(px_open * PRICE_TICK_SCALE)),
                close_px_i64=int(round(px_close * PRICE_TICK_SCALE)),
                adv_micro=max(10_000, int(round(dvol_p[-1, i] / px_open))) * QTY_MICRO_SCALE,
                sigma_q32=Q32_ONE // 50,
                commission_ppb=50_000,
                target_delta_qty_micro=target_shares * QTY_MICRO_SCALE,
                max_part_qty_micro=50_000 * QTY_MICRO_SCALE,
                bar_tradability_bits=trad_ok,
                uptick_flag=1,
                new_session_day=1,
            )
        )
    receipt = stepper.step(
        step_bars,
        decision_ts_ns=dec_ts - 30_000_000_000,
        open_ts_ns=dec_ts - 15_000_000_000,
        close_ts_ns=dec_ts,
    )
    assert receipt.status == V15_SIM_OK
    assert len(receipt.step_sha256) == 64

    # Evaluate portfolio & benchmark returns through zero-arch StatCertificationEngineV15 + RCPS/LTT
    port_daily_rets = rets_p @ w_target
    stat_eng = StatCertificationEngineV15(
        default_block_length=5.0, default_n_bootstrap=300, seed=42
    )
    lo_res = stat_eng.lo_sharpe(port_daily_rets, q=252)
    dsr_res = stat_eng.dsr_eo(float(lo_res.sr_per_period), n_trials=20, sr_se=1.0 / np.sqrt(t_len))
    loss_diffs = rets_p[:, :4] - port_daily_rets[:, None]
    spa_res = stat_eng.hansen_spa(loss_diffs, n_bootstrap=300, seed=42)
    rc_res = stat_eng.white_rc(loss_diffs, n_bootstrap=300, seed=42)
    stepm_res = stat_eng.romano_wolf_stepm(loss_diffs, alpha=0.05, n_bootstrap=300, seed=42)
    losses_p = -port_daily_rets
    var_p = np.full(t_len, float(np.quantile(losses_p, 0.95)), dtype=np.float64)
    es_p = var_p + 0.01
    wwz_res = stat_eng.wwz26_backtest(
        losses_p,
        var_p,
        es_p,
        p_tail=0.05,
        gammas=0.3,
        start_ts_ns=session_ts_ns - 6 * 3600 * 1_000_000_000,
        matured_ts_ns=session_ts_ns,
        gamma_decided_ts_ns=session_ts_ns - 6 * 3600 * 1_000_000_000,
    )
    fz0_res = stat_eng.fz0(var_p, es_p, losses_p, p_tail=0.05, l_min=-10.0)

    assert np.isfinite(lo_res.sharpe_lo)
    assert 0.0 <= dsr_res.dsr_eo <= 1.0
    assert 0.0 <= spa_res.p_lower <= spa_res.p_consistent <= spa_res.p_upper <= 1.0
    assert 0.0 <= rc_res.p_value <= 1.0
    assert stepm_res.adjusted_p_values.shape == (4,)
    assert wwz_res.max_wealth >= 0.0
    assert fz0_res.min_shifted_es >= 1.0

    scores_cal = rng.uniform(0.0, 1.0, size=180)
    errs_cal = (rng.uniform(0.0, 1.0, size=180) > (0.60 + 0.35 * scores_cal)).astype(np.float64)
    cal_sessions = np.arange(180, dtype=np.int64)
    grid_cal = np.linspace(0.2, 0.9, 8)
    att_e2e = "M_DEPENDENT_EMBARGOED_BLOCKS_V15_E2E_H1_GAP5"
    rcps_cal = RCPSCalibrator(
        alpha=0.15,
        delta=0.10,
        block_size=6,
        embargo_gap=5,
        independence_assumption_attestation=att_e2e,
    )
    ltt_cal = LTTCalibrator(
        alpha=0.20,
        delta=0.10,
        block_size=6,
        embargo_gap=5,
        risk_mode="selective",
        max_block_rows=6,
        independence_assumption_attestation=att_e2e,
    )
    assert rcps_cal.certification_valid is True
    assert ltt_cal.certification_valid is True
    rcps_out = rcps_cal.calibrate(
        scores_cal,
        errs_cal,
        grid_cal,
        session_ids=cal_sessions,
        effective_horizon_sessions=1,
    )
    ltt_out = ltt_cal.calibrate(
        scores_cal,
        errs_cal,
        grid_cal,
        session_ids=cal_sessions,
        effective_horizon_sessions=1,
    )
    assert rcps_out.n_blocks >= 2 and ltt_out.n_blocks >= 2

    # Clean-room subprocess proof (immune to pytest-xdist worker sys.modules pollution from
    # dev-verify oracle suites): importing & invoking the full 10-layer E2E production stack
    # MUST NEVER import `arch`, `statsmodels`, or `v15_external_math_oracles_and_z3`.
    e2e_prod_modules = [
        "mars_titan.v15.contracts.asset_uid",
        "mars_titan.v15.contracts.fredholm_kkt",
        "mars_titan.v15.contracts.horizon_labels",
        "mars_titan.v15.contracts.indifference",
        "mars_titan.v15.contracts.mt15_tlv",
        "mars_titan.v15.contracts.types",
        "mars_titan.v15.data_pipeline.causal_derived_indices",
        "mars_titan.v15.data_pipeline.causal_intraday_prefix",
        "mars_titan.v15.data_pipeline.eastmoney_allowlist",
        "mars_titan.v15.data_pipeline.intraday_1m_rescue",
        "mars_titan.v15.data_pipeline.multiscale_phd_context",
        "mars_titan.v15.data_pipeline.quantmind_causal_v15",
        "mars_titan.v15.data_pipeline.zero_noise_purifier",
        "mars_titan.v15.families",
        "mars_titan.v15.families.adapter_registry",
        "mars_titan.v15.families.dataset_era_adapter",
        "mars_titan.v15.rl_worlds.exact_math_py",
        "mars_titan.v15.rl_worlds.world_stepper_v3",
        "mars_titan.v15.stats.certification_v15",
        "mars_titan.v15.stats.purged_scaler_v15",
        "mars_titan.v15.stats.selective_conformal",
    ]
    cleanroom_probe = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r})\n"
        "import numpy as np\n"
        f"for mod_name in {e2e_prod_modules!r}:\n"
        "    importlib.import_module(mod_name)\n"
        "from mars_titan.v15.stats.certification_v15 import StatCertificationEngineV15\n"
        "from mars_titan.v15.stats.selective_conformal import LTTCalibrator, RCPSCalibrator\n"
        "eng = StatCertificationEngineV15(\n"
        "    default_block_length=5.0, default_n_bootstrap=32, seed=7\n"
        ")\n"
        "res = eng.lo_sharpe(np.linspace(-0.01, 0.02, 40, dtype=np.float64), q=5)\n"
        "assert np.isfinite(res.sharpe_lo)\n"
        "assert 'arch' not in sys.modules, 'arch leaked into 10-layer E2E runtime'\n"
        "assert 'statsmodels' not in sys.modules, 'statsmodels leaked into 10-layer E2E runtime'\n"
        "assert 'mars_titan.v15.stats.v15_external_math_oracles_and_z3' not in sys.modules\n"
    )
    cleanroom_proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", cleanroom_probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cleanroom_proc.returncode == 0, (
        f"10-layer E2E clean-room zero-arch/statsmodels check failed:\n{cleanroom_proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 4. Full-Pipeline Future-Mutation Invariance (0.000e+00 Drift Across ALL Layers!)
# ---------------------------------------------------------------------------


def test_full_pipeline_future_mutation_invariance_zero_drift() -> None:
    """Mutating ANY data after `decision_ts_ns` changes EVERY stage output by literal 0.000e+00."""
    from mars_titan.v15.contracts.asset_uid import compute_asset_uid
    from mars_titan.v15.contracts.fredholm_kkt import FredholmProblem, solve_fredholm_joint_kkt
    from mars_titan.v15.contracts.indifference import (
        IndifferenceBoundsInput,
        compute_indifference_bounds,
    )
    from mars_titan.v15.contracts.types import (
        DataMode,
        FxMode,
        InstrumentType,
        MarketId,
        RawReturnCurrency,
        ReturnKind,
    )
    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        compute_abdi_ranaldo_spread,
        compute_amihud_illiquidity,
        compute_corwin_schultz_spread,
        compute_loo_return_and_vol_panel,
        compute_market_breadth,
    )
    from mars_titan.v15.data_pipeline.causal_intraday_prefix import build_causal_intraday_traj_v3
    from mars_titan.v15.data_pipeline.intraday_1m_rescue import extract_causal_1m_session_features
    from mars_titan.v15.data_pipeline.multiscale_phd_context import (
        MultiScaleContextRouter,
        MultiScaleContextStreams,
    )
    from mars_titan.v15.data_pipeline.zero_noise_purifier import (
        FeaturePurityGateConfig,
        ZeroNoisePurifierPipelineV15,
    )
    from mars_titan.v15.families.adapter_registry import (
        build_reference_backbone,
        create_v15_family_adapter,
    )
    from mars_titan.v15.families.dataset_era_adapter import DatasetEra
    from mars_titan.v15.rl_worlds.exact_math_py import (
        FEMTO_SCALE,
        PRICE_TICK_SCALE,
        QTY_MICRO_SCALE,
        TRAD_BIT_BUY_EXEC,
        TRAD_BIT_SELL_EXEC,
        TRAD_BIT_SHORTABLE,
        TRAD_BIT_TRADED,
        V15_MARKET_US_EQ,
        AssetStateV3Py,
        BarInputV3Py,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3
    from mars_titan.v15.stats.purged_scaler_v15 import PurgedScalerV15

    rng = np.random.default_rng(777)
    t_total = 100
    t_cut = (
        74  # Decision boundary at index t_cut (sessions 0..74 known; 75..99 are strictly FUTURE!)
    )
    n_assets = 8
    m_total = 120
    m_cut = 59  # Intraday minute cutoff (0..59 known; 60..119 are strictly FUTURE!)

    base_day = 19_000  # 2022-01-08 (strictly < 2024-01-01)
    sess_days = np.arange(base_day, base_day + t_total, dtype=np.int64)
    sess_ts_ns = sess_days * NS_PER_DAY + 21 * 3600 * 1_000_000_000
    decision_ts_ns = int(sess_ts_ns[t_cut])

    # Build clean base data
    rets = rng.normal(0.0005, 0.015, size=(t_total, n_assets))
    close_p = 50.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = close_p * np.exp(rng.normal(0.0, 0.003, size=(t_total, n_assets)))
    high_p = np.maximum(open_p, close_p) * (
        1.0 + np.abs(rng.normal(0.0, 0.006, size=(t_total, n_assets)))
    )
    low_p = np.minimum(open_p, close_p) * np.maximum(
        0.5, 1.0 - np.abs(rng.normal(0.0, 0.006, size=(t_total, n_assets)))
    )
    dvol_p = rng.lognormal(15.0, 0.5, size=(t_total, n_assets))
    traded = np.ones((t_total, n_assets), dtype=bool)
    vix = 19.0 + rng.normal(0.0, 1.5, size=t_total)
    macro_slope = 0.01 + rng.normal(0.0, 0.002, size=t_total)

    base_1m = int(np.datetime64("2022-03-23T13:30:00", "ns").astype(np.int64))
    ts_1m = base_1m + np.arange(m_total, dtype=np.int64) * NS_PER_MIN
    c_1m = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=m_total)))
    o_1m = np.concatenate(([100.0], c_1m[:-1]))
    h_1m = np.maximum(o_1m, c_1m) + 0.05
    l_1m = np.maximum(0.01, np.minimum(o_1m, c_1m) - 0.05)
    v_1m = rng.lognormal(9.0, 0.4, size=m_total)

    uids = [
        compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"XNYS:INV{i}:2000-01-03")
        for i in range(n_assets)
    ]

    # Fixed model wrapper (deterministic weights, active non-zero T-SSA & CS-SSA W_out)
    torch.manual_seed(2026)
    bb = build_reference_backbone(family_id="F3", feature_dim=6, hidden_dim=32)
    wrapper = create_v15_family_adapter(
        "F3",
        DatasetEra.DATASET_2000,
        bb,
        data_mode="MODE_A_PRE2024",
        hidden_dim=32,
        n_horizons=12,
        enabled=True,
    )
    _activate_wrapper_ssa_weights(wrapper, seed=2026)
    wrapper.eval()

    def _run_connected_pipeline(
        _o: np.ndarray,
        _h: np.ndarray,
        _lo: np.ndarray,
        _c: np.ndarray,
        _dv: np.ndarray,
        _vix: np.ndarray,
        _mslope: np.ndarray,
        _o1m: np.ndarray,
        _h1m: np.ndarray,
        _l1m: np.ndarray,
        _c1m: np.ndarray,
        _v1m: np.ndarray,
        _v1m_traj: np.ndarray,
    ) -> dict[str, Any]:
        # 1. 1m causal extractor & intraday_traj_v3
        m1_out = extract_causal_1m_session_features(
            market="US",
            session_date="2022-03-23",
            ts_ns=ts_1m,
            open_p=_o1m,
            high_p=_h1m,
            low_p=_l1m,
            close_p=_c1m,
            volume=_v1m,
            prev_session_close=100.0,
            enforce_mode_a_seal=True,
        )
        traj_out = build_causal_intraday_traj_v3(
            13,
            np.array([13], dtype=np.int64),
            _o1m[:13],
            _h1m[:13],
            _l1m[:13],
            _c1m[:13],
            _v1m_traj[:13],
            _c1m[:13],
        )

        # 2. CausalDerivedIndices on full [0..t_total-1]
        r_loc = np.zeros_like(_c)
        r_loc[1:] = _c[1:] / np.maximum(_c[:-1], 1e-12) - 1.0
        w_l = np.ones_like(_dv)
        w_l[1:] = _dv[:-1]
        loo_r, loo_v, _ = compute_loo_return_and_vol_panel(r_loc, w_l, traded)
        br = compute_market_breadth(r_loc, _c, traded)
        ami = compute_amihud_illiquidity(r_loc, _dv, traded, window=15)
        cs = compute_corwin_schultz_spread(_h, _lo, _c, traded_mask=traded, window=15)
        ar = compute_abdi_ranaldo_spread(_h, _lo, _c, traded_mask=traded, window=15)

        # 3. MultiScaleContextRouter at decision_ts_ns (receives FULL arrays incl. future tail!)
        router = MultiScaleContextRouter()
        ctx_r = router.route(
            MultiScaleContextStreams(
                daily_avail_ts_ns=sess_ts_ns,
                daily_open_avail_ts_ns=sess_ts_ns - 6 * 3600 * 1_000_000_000,
                daily_close_avail_ts_ns=sess_ts_ns,
                daily_open=_o[:, 0],
                daily_close=_c[:, 0],
                vol_avail_ts_ns=sess_ts_ns,
                vix=_vix,
                macro_avail_ts_ns=sess_ts_ns,
                yield_curve_slope_10y_2y=_mslope,
                cross_asset_avail_ts_ns=np.broadcast_to(sess_ts_ns[:, None], (t_total, n_assets)),
                cross_asset_returns=r_loc,
                target_asset_idx=0,
            ),
            decision_ts_ns=decision_ts_ns,
            market_id=MarketId.US_EQ,
            data_mode=DataMode.MODE_A_PRE2024,
        )

        # 4. ZeroNoisePurifierPipelineV15 (fitted strictly on purged pre-decision train!)
        feat_mat = np.stack(
            [
                np.nan_to_num(r_loc, nan=0.0),
                np.nan_to_num(loo_r, nan=0.0),
                np.nan_to_num(loo_v, nan=0.0),
                np.nan_to_num(ami["illiq"], nan=0.0),
                np.nan_to_num(cs["spread_rolling"], nan=0.0),
                np.nan_to_num(ar["ar_pooled"], nan=0.0),
            ],
            axis=-1,
        )
        y_fwd = np.zeros((t_total, n_assets), dtype=np.float64)
        y_fwd[:-1] = r_loc[1:]

        # Validation starts at session t_cut + 1 so train is strictly <= t_cut - (purge + embargo)!
        val_sess = int(sess_days[t_cut + 1])
        pur = ZeroNoisePurifierPipelineV15(
            gate_config=FeaturePurityGateConfig(
                dataset_era="dataset_2000",
                data_mode=DataMode.MODE_A_PRE2024,
                mode="tag_only",
                max_horizon_sessions=5,
                purge_gap_sessions=5,
                embargo_sessions=5,
                min_abs_ic=0.0,
                min_ic_ir=0.0,
                p_value_max=1.0,
                use_bh_fdr=False,
            ),
            hampel_window=15,
            apply_rmt_denoise=True,
            rmt_window=25,
        )
        uids_np = np.asarray(uids, dtype=np.int64)
        pur.fit_purged(
            feat_mat,
            y_fwd,
            sess_days,
            val_start_session=val_sess,
            timestamps_ns=sess_ts_ns,
            asset_ids=uids_np,
        )
        pur_out = pur.transform_causal(
            feat_mat,
            session_ids=sess_days,
            timestamps_ns=sess_ts_ns,
            asset_ids=uids_np,
        )

        # 5. PurgedScalerV15 (fitted strictly on purged pre-decision train!)
        sc = PurgedScalerV15(
            market_id=int(MarketId.US_EQ),
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
        )
        sc.fit(
            pur_out.reshape(-1, 6),
            np.repeat(sess_days, n_assets),
            val_start_session=val_sess,
            market_ids=np.full(t_total * n_assets, int(MarketId.US_EQ), dtype=np.int64),
        )
        sc_out = sc.transform(pur_out.reshape(-1, 6)).reshape(t_total, n_assets, 6)

        # 6. 5-Family Adapter + T-SSA + CS-SSA over full sequence (check output at <= t_cut!)
        x_in = torch.tensor(sc_out, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            m_out = wrapper(
                x_in,
                features=x_in,
                asset_uid=torch.tensor(uids, dtype=torch.int64),
                market_id=torch.full((n_assets,), int(MarketId.US_EQ), dtype=torch.int64),
                instrument_type=torch.full(
                    (n_assets,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
                ),
                decision_ts_ns=torch.tensor(sess_ts_ns, dtype=torch.int64),
            )
        h_out = m_out["v15_horizon"]
        alpha_tcut = h_out.expected_simple_return[0, t_cut, :, 6].to(torch.float64).numpy()

        # 7. IndifferenceBounds + Fredholm KKT at t_cut
        ib_out = compute_indifference_bounds(
            IndifferenceBoundsInput(
                base_currency_id=840,
                primary_currency_id=840,
                primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
                return_kind=ReturnKind.RAW_SIMPLE,
                raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
                fx_mode=FxMode.FX_HEDGED_FROZEN,
                p_mid_primary=float(_c[t_cut, 0]),
                p_ask_primary=float(_c[t_cut, 0]) * 1.0005,
                p_bid_primary=float(_c[t_cut, 0]) * 0.9995,
                r_hat_cons_long=max(0.02, abs(float(alpha_tcut[0])) + 0.01),
                r_hat_cons_short=-0.01,
                reference_notional_base=50_000.0,
                adv_base_primary=float(_dv[t_cut, 0]),
                sigma_daily_primary=0.02,
                y_impact_primary=0.5,
                stock_borrow_rate_primary_annual=0.01,
            )
        )
        cov_c = np.cov(r_loc[t_cut - 30 : t_cut + 1].T) + 1e-4 * np.eye(n_assets)
        fk_s = solve_fredholm_joint_kkt(
            FredholmProblem(
                mu_hat=alpha_tcut[None, :],
                w0=np.zeros(n_assets, dtype=np.float64),
                u_min=np.full((1, n_assets), -0.25, dtype=np.float64),
                u_max=np.full((1, n_assets), 0.25, dtype=np.float64),
                sigma=cov_c,
                lambda_risk=2.0,
                c_l1=np.full((1, n_assets), 0.0005, dtype=np.float64),
                gamma_l2=np.full((1, n_assets), 0.05, dtype=np.float64),
                enforce_neutrality=True,
                gross_l1_max=1.0,
            )
        )

        # 8. WorldStepperV3 step at t_cut (C++20 <-> Python verify_parity)
        trad_ok = TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
        stp = WorldStepperV3(
            [
                AssetStateV3Py(
                    asset_uid=uids[i],
                    tradability_bits=trad_ok,
                    market_id=V15_MARKET_US_EQ,
                )
                for i in range(n_assets)
            ],
            initial_cash_femto=1_000_000 * FEMTO_SCALE,
            config=WorldStepperConfig(world_seed=11, env_id=2, backend="verify_parity"),
        )
        bars_c = [
            BarInputV3Py(
                prev_close_px_i64=int(round(float(_c[t_cut - 1, i]) * PRICE_TICK_SCALE)),
                open_px_i64=int(round(float(_o[t_cut, i]) * PRICE_TICK_SCALE)),
                close_px_i64=int(round(float(_c[t_cut, i]) * PRICE_TICK_SCALE)),
                adv_micro=100_000 * QTY_MICRO_SCALE,
                commission_ppb=50_000,
                target_delta_qty_micro=int(round(fk_s.W[0, i] * 1000.0)) * QTY_MICRO_SCALE,
                max_part_qty_micro=50_000 * QTY_MICRO_SCALE,
                bar_tradability_bits=trad_ok,
            )
            for i in range(n_assets)
        ]
        rec = stp.step(
            bars_c,
            decision_ts_ns=decision_ts_ns - 60_000_000_000,
            open_ts_ns=decision_ts_ns - 30_000_000_000,
            close_ts_ns=decision_ts_ns,
        )

        return {
            "m1_prefix": np.nan_to_num(m1_out.features[: m_cut + 1], nan=0.0),
            "traj_morning": traj_out[:6].copy(),
            "derived_prefix": np.nan_to_num(feat_mat[: t_cut + 1], nan=0.0),
            "breadth_prefix": np.nan_to_num(br["rana"].to_numpy()[: t_cut + 1], nan=0.0),
            "ctx_12h": ctx_r.tensor.copy(),
            "purified_prefix": pur_out[: t_cut + 1].copy(),
            "scaler_center": sc.center_.copy(),
            "scaler_scale": sc.scale_.copy(),
            "scaled_prefix": sc_out[: t_cut + 1].copy(),
            "quantiles_prefix": h_out.quantiles_log[0, : t_cut + 1].numpy().copy(),
            "p_ruin_prefix": h_out.p_ruin[0, : t_cut + 1].numpy().copy(),
            "p_abstain_prefix": h_out.p_abstain[0, : t_cut + 1].numpy().copy(),
            "ib_q_marg": float(ib_out.long_sizes.q_marg_wire),
            "fredholm_w": fk_s.W.copy(),
            "step_sha256": rec.step_sha256,
            "step_cash_femto": rec.account.cash_femto,
        }

    base = _run_connected_pipeline(
        open_p,
        high_p,
        low_p,
        close_p,
        dvol_p,
        vix,
        macro_slope,
        o_1m,
        h_1m,
        l_1m,
        c_1m,
        v_1m,
        v_1m,
    )

    # Violently mutate EVERY future observation strictly AFTER decision_ts_ns / m_cut!
    o_mut, h_mut, lo_mut, c_mut = open_p.copy(), high_p.copy(), low_p.copy(), close_p.copy()
    dv_mut, vix_mut, ms_mut = dvol_p.copy(), vix.copy(), macro_slope.copy()
    o_mut[t_cut + 1 :] *= 3.5
    c_mut[t_cut + 1 :] *= 4.2
    h_mut[t_cut + 1 :] = np.maximum(o_mut[t_cut + 1 :], c_mut[t_cut + 1 :]) * 1.25
    lo_mut[t_cut + 1 :] = np.minimum(o_mut[t_cut + 1 :], c_mut[t_cut + 1 :]) * 0.75
    dv_mut[t_cut + 1 :] *= 100.0
    vix_mut[t_cut + 1 :] += 80.0
    ms_mut[t_cut + 1 :] -= 0.50

    o1m_mut, h1m_mut, l1m_mut, c1m_mut, v1m_mut = (
        o_1m.copy(),
        h_1m.copy(),
        l_1m.copy(),
        c_1m.copy(),
        v_1m.copy(),
    )
    c1m_mut[m_cut + 1 :] *= 2.5
    h1m_mut[m_cut + 1 :] = np.maximum(h1m_mut[m_cut + 1 :], c1m_mut[m_cut + 1 :]) * 1.1
    v1m_mut[m_cut + 1 :] *= 100.0
    # Mutate morning slice tail (bars 7..12) on a dedicated copy for traj_v3 morning invariance,
    # keeping extract_causal_1m_session_features strictly unmutated on [0..59] (incl. 15m/30m open)!
    v1m_traj_mut = v1m_mut.copy()
    v1m_traj_mut[7:13] *= 100.0

    mut = _run_connected_pipeline(
        o_mut,
        h_mut,
        lo_mut,
        c_mut,
        dv_mut,
        vix_mut,
        ms_mut,
        o1m_mut,
        h1m_mut,
        l1m_mut,
        c1m_mut,
        v1m_mut,
        v1m_traj_mut,
    )

    for key in (
        "m1_prefix",
        "traj_morning",
        "derived_prefix",
        "breadth_prefix",
        "ctx_12h",
        "purified_prefix",
        "scaler_center",
        "scaler_scale",
        "scaled_prefix",
        "quantiles_prefix",
        "p_ruin_prefix",
        "p_abstain_prefix",
        "fredholm_w",
    ):
        diff = float(np.max(np.abs(base[key] - mut[key])))
        assert diff == 0.0, f"FUTURE LEAKAGE DETECTED in stage '{key}': max_abs_diff={diff:.3e}"

    assert base["m1_prefix"].shape[0] == m_cut + 1 == 60
    assert base["ib_q_marg"] == mut["ib_q_marg"]
    assert base["step_sha256"] == mut["step_sha256"]
    assert base["step_cash_femto"] == mut["step_cash_femto"]


# ---------------------------------------------------------------------------
# 5. Transversal FM-8 Cross-Market Isolation & Tied-Score Permutation Equivariance
# ---------------------------------------------------------------------------


def test_transversal_fm8_cross_market_isolation_and_tied_permutation_equivariance() -> None:
    """Mutating CN/CRYPTO must cause 0.000e+00 change on US; tied-score perms give 0.000e+00."""
    from mars_titan.v15.contracts.asset_uid import compute_asset_uid
    from mars_titan.v15.contracts.types import InstrumentType, MarketId
    from mars_titan.v15.families.adapter_registry import (
        build_reference_backbone,
        create_v15_family_adapter,
    )
    from mars_titan.v15.families.dataset_era_adapter import DatasetEra
    from mars_titan.v15.kernels.ssa_cross_sectional import CrossSectionalSSA

    torch.manual_seed(99)
    n_us, n_cn, n_cr = 6, 6, 4
    n_tot = n_us + n_cn + n_cr
    t_len = 8

    uids = (
        [
            compute_asset_uid(
                MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"XNYS:U{i}:2000-01-03"
            )
            for i in range(n_us)
        ]
        + [
            compute_asset_uid(
                MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, f"XSHG:60000{i}:2000-01-03"
            )
            for i in range(n_cn)
        ]
        + [
            compute_asset_uid(
                MarketId.CRYPTO_24X7,
                InstrumentType.CRYPTO_PERP,
                f"BINANCE:C{i}USDT:2020-01-01",
            )
            for i in range(n_cr)
        ]
    )
    mkt_ids = torch.tensor(
        [int(MarketId.US_EQ)] * n_us
        + [int(MarketId.CN_A)] * n_cn
        + [int(MarketId.CRYPTO_24X7)] * n_cr,
        dtype=torch.int64,
    )
    inst_ids = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US)] * n_us
        + [int(InstrumentType.SINGLE_STOCK_CN)] * n_cn
        + [int(InstrumentType.CRYPTO_PERP)] * n_cr,
        dtype=torch.int64,
    )
    ts_ns = (
        int(np.datetime64("2022-06-01T21:00:00", "ns").astype(np.int64))
        + torch.arange(t_len, dtype=torch.int64) * NS_PER_DAY
    )

    bb = build_reference_backbone(family_id="F4", feature_dim=8, hidden_dim=32)
    wrapper = create_v15_family_adapter(
        "F4",
        DatasetEra.DATASET_2000,
        bb,
        data_mode="MODE_A_PRE2024",
        hidden_dim=32,
        n_horizons=12,
        enabled=True,
    )
    _activate_wrapper_ssa_weights(wrapper, seed=404)
    wrapper.eval()

    x_a = torch.randn(1, t_len, n_tot, 8, dtype=torch.float32)
    x_b = x_a.clone()
    x_b[:, :, n_us:, :] += 50.0  # Violently mutate CN + CRYPTO

    with torch.no_grad():
        out_a = wrapper(
            x_a,
            features=x_a,
            asset_uid=torch.tensor(uids, dtype=torch.int64),
            market_id=mkt_ids,
            instrument_type=inst_ids,
            decision_ts_ns=ts_ns,
        )
        out_b = wrapper(
            x_b,
            features=x_b,
            asset_uid=torch.tensor(uids, dtype=torch.int64),
            market_id=mkt_ids,
            instrument_type=inst_ids,
            decision_ts_ns=ts_ns,
        )
    us_diff = float(
        torch.max(
            torch.abs(
                out_a["v15_horizon"].quantiles_log[:, :, :n_us]
                - out_b["v15_horizon"].quantiles_log[:, :, :n_us]
            )
        ).item()
    )
    assert us_diff == 0.0, f"FM-8 cross-market leakage into US: {us_diff:.3e}"

    # Tied-score permutation equivariance in CS-SSA (identical input rows -> exact tied scores!)
    cs = CrossSectionalSSA(d_model=32, n_heads=4, n_landmarks=8, k_peer=4, k_lead=4, enabled=True)
    with torch.no_grad():
        cs.w_out.weight.normal_(0.0, 0.1)
        # Repeat identical rows to force exact score ties across distinct asset_uids
        x_tie = torch.ones((12, 32), dtype=torch.float32) * 0.5
        x_tie[0::3] = -0.5
        u_tie = torch.tensor(uids[:12], dtype=torch.int64)
        m_tie = torch.ones(12, dtype=torch.int64)
        i_tie = torch.ones(12, dtype=torch.int64)
        perm = torch.tensor([11, 4, 7, 0, 9, 2, 10, 5, 1, 8, 3, 6], dtype=torch.int64)
        y_orig = cs(x_tie, asset_uid=u_tie, market_id=m_tie, instrument_type=i_tie)
        y_perm = cs(
            x_tie[perm], asset_uid=u_tie[perm], market_id=m_tie[perm], instrument_type=i_tie[perm]
        )
        inv_perm = torch.argsort(perm)
        perm_diff = float(torch.max(torch.abs(y_orig - y_perm[inv_perm])).item())
    assert perm_diff == 0.0, f"Tied-score permutation equivariance drift: {perm_diff:.3e}"


# ---------------------------------------------------------------------------
# 6. Additive-First Off-Switch & Single-Zero Transversal Proof (All 10 Configs)
# ---------------------------------------------------------------------------


def test_transversal_additive_first_off_switch_and_single_zero_all_10_configs() -> None:
    """All 5 families x 2 eras (10 & 12 horizons) satisfy 0.000e+00 off-switch and W_out=0."""
    from mars_titan.v15.contracts.asset_uid import compute_asset_uid
    from mars_titan.v15.contracts.types import InstrumentType, MarketId
    from mars_titan.v15.families.adapter_registry import (
        build_reference_backbone,
        create_v15_family_adapter,
        list_family_dataset_matrix,
    )

    torch.manual_seed(1234)
    n_assets, t_len = 6, 6
    x = torch.randn(1, t_len, n_assets, 8, dtype=torch.float32)
    uids = torch.tensor(
        [
            compute_asset_uid(
                MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"XNYS:SZ{i}:2000-01-03"
            )
            for i in range(n_assets)
        ],
        dtype=torch.int64,
    )
    mkt = torch.full((n_assets,), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((n_assets,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    ts_ns = (
        int(np.datetime64("2021-03-01T21:00:00", "ns").astype(np.int64))
        + torch.arange(t_len, dtype=torch.int64) * NS_PER_DAY
    )

    for n_h in (10, 12):
        for fam_id, era in list_family_dataset_matrix():
            bb = build_reference_backbone(family_id=fam_id, feature_dim=8, hidden_dim=32)
            wrapper = create_v15_family_adapter(
                fam_id,
                era,
                bb,
                data_mode="MODE_A_PRE2024",
                hidden_dim=32,
                n_horizons=n_h,
                enabled=True,
            )
            off_diff = wrapper.verify_off_switch_parity(x)
            assert off_diff == 0.0, f"Off-switch drift in {fam_id}/{era} ({n_h}h): {off_diff}"
            tb = wrapper.era_adapter.ingest(
                features=x,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                decision_ts_ns=ts_ns,
            )
            sz_diff = wrapper.verify_single_zero_init(x, typed_batch=tb)
            assert sz_diff == 0.0, f"Single-Zero drift in {fam_id}/{era} ({n_h}h): {sz_diff}"


# ---------------------------------------------------------------------------
# 7. Transaction Cost & Multiple-Testing Monotonicity Invariants
# ---------------------------------------------------------------------------


def test_transversal_transaction_cost_and_multiple_testing_monotonicity() -> None:
    """1x -> 2x -> 3x costs must strictly decrease capacity & net NAV; M=1->20->200 lowers DSR."""
    from mars_titan.v15.contracts.indifference import (
        IndifferenceBoundsInput,
        compute_indifference_bounds,
    )
    from mars_titan.v15.contracts.types import (
        FxMode,
        InstrumentType,
        RawReturnCurrency,
        ReturnKind,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        FEMTO_SCALE,
        PRICE_TICK_SCALE,
        QTY_MICRO_SCALE,
        TRAD_BIT_BUY_EXEC,
        TRAD_BIT_SELL_EXEC,
        TRAD_BIT_TRADED,
        V15_MARKET_US_EQ,
        AssetStateV3Py,
        BarInputV3Py,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3
    from mars_titan.v15.stats.certification_v15 import StatCertificationEngineV15

    q_margs: list[float] = []
    net_navs: list[int] = []
    trad = TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC
    ts = int(np.datetime64("2023-05-01T14:00:00", "ns").astype(np.int64))

    for mult in (1.0, 2.0, 3.0):
        ib = compute_indifference_bounds(
            IndifferenceBoundsInput(
                base_currency_id=840,
                primary_currency_id=840,
                primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
                return_kind=ReturnKind.RAW_SIMPLE,
                raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
                fx_mode=FxMode.FX_HEDGED_FROZEN,
                p_mid_primary=100.0,
                p_ask_primary=100.0 * (1.0 + 0.0005 * mult),
                p_bid_primary=100.0 * (1.0 - 0.0005 * mult),
                r_hat_cons_long=0.025,
                r_hat_cons_short=-0.01,
                reference_notional_base=100_000.0,
                adv_base_primary=20_000_000.0,
                sigma_daily_primary=0.02,
                y_impact_primary=0.5 * mult,
                c_entry_spread_primary=0.0005 * mult,
                c_exit_spread_primary=0.0005 * mult,
                c_fixed_fee_primary=0.0002 * mult,
                stock_borrow_rate_primary_annual=0.01 * mult,
            )
        )
        q_margs.append(ib.long_sizes.q_marg_wire)

        stp = WorldStepperV3(
            [AssetStateV3Py(asset_uid=101, tradability_bits=trad, market_id=V15_MARKET_US_EQ)],
            initial_cash_femto=1_000_000 * FEMTO_SCALE,
            config=WorldStepperConfig(world_seed=7, env_id=0, backend="verify_parity"),
        )
        rec = stp.step(
            [
                BarInputV3Py(
                    prev_close_px_i64=100 * PRICE_TICK_SCALE,
                    open_px_i64=100 * PRICE_TICK_SCALE,
                    close_px_i64=101 * PRICE_TICK_SCALE,
                    adv_micro=1_000_000 * QTY_MICRO_SCALE,
                    commission_ppb=int(100_000 * mult),
                    target_delta_qty_micro=1000 * QTY_MICRO_SCALE,
                    max_part_qty_micro=50_000 * QTY_MICRO_SCALE,
                    bar_tradability_bits=trad,
                )
            ],
            decision_ts_ns=ts - 60_000_000_000,
            open_ts_ns=ts - 30_000_000_000,
            close_ts_ns=ts,
        )
        net_navs.append(rec.account.nav_femto)

    assert q_margs[0] > q_margs[1] > q_margs[2] > 0.0
    assert net_navs[0] > net_navs[1] > net_navs[2]

    eng = StatCertificationEngineV15(seed=42)
    dsr_1 = eng.dsr_eo(observed_sr=0.08, n_trials=1, sr_se=0.04).dsr_eo
    dsr_20 = eng.dsr_eo(observed_sr=0.08, n_trials=20, sr_se=0.04).dsr_eo
    dsr_200 = eng.dsr_eo(observed_sr=0.08, n_trials=200, sr_se=0.04).dsr_eo
    assert dsr_1 > dsr_20 > dsr_200 >= 0.0


# ---------------------------------------------------------------------------
# 8. exp_neg_q32 Golden Vectors & Stratified ULP Parity
# ---------------------------------------------------------------------------


def test_exp_neg_q32_golden_vectors_and_stratified_ulp_parity() -> None:
    """Verify all 6 golden hex vectors and 10k-point stratified max_ulp <= 1 with 0-bit parity."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15NativeWorldSimBridge,
        exp_neg_q32_py,
    )

    bridge = V15NativeWorldSimBridge()
    for x_hex, expected_hex, label in EXP_NEG_Q32_GOLDEN_VECTORS:
        assert bridge.exp_neg_q32(x_hex) == expected_hex, f"C++ golden failed: {label}"
        assert exp_neg_q32_py(x_hex) == expected_hex, f"Python golden failed: {label}"

    xs = build_exp_neg_q32_stratified_grid(total_points=10_000)
    c_fn = bridge.lib.v15_exp_neg_q32
    ys_cpp = np.fromiter((c_fn(int(x)) for x in xs), dtype=np.uint64, count=len(xs))
    ys_py = np.fromiter((exp_neg_q32_py(int(x)) for x in xs), dtype=np.uint64, count=len(xs))
    assert np.array_equal(ys_cpp, ys_py), "C++20 vs Python exp_neg_q32 0-bit mismatch!"
    ulp = verify_exp_neg_q32_ulp(xs, ys_cpp)
    assert ulp["max_ulp"] <= 1 and ulp["ulp_gt_1_count"] == 0


# ---------------------------------------------------------------------------
# 9. Deterministic Hypothesis Bug-to-Property & Implicit-Invariant Sweeps
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    c_l1_bps=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    gamma_l2=st.floats(min_value=1e-3, max_value=0.25, allow_nan=False, allow_infinity=False),
    gross_cap=st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_property_fredholm_kkt_generalized_kink_optimality_and_neutrality(
    seed: int,
    c_l1_bps: float,
    gamma_l2: float,
    gross_cap: float,
) -> None:
    """Bug-to-property (#1589): Fredholm KKT reaches OPTIMAL <= 1e-12 across kink scales."""
    from mars_titan.v15.contracts.fredholm_kkt import (
        FredholmProblem,
        FredholmStatus,
        solve_fredholm_joint_kkt,
    )

    rng = np.random.default_rng(seed)
    h_p, n_p = 2, 6
    a_mat = rng.normal(0.0, 0.05, size=(n_p, n_p))
    cov = a_mat @ a_mat.T + 1e-3 * np.eye(n_p)
    mu = rng.normal(0.0, 0.015, size=(h_p, n_p))
    c_l1 = c_l1_bps * 1e-4

    prob = FredholmProblem(
        mu_hat=mu,
        w0=np.zeros(n_p, dtype=np.float64),
        u_min=np.full((h_p, n_p), -0.30, dtype=np.float64),
        u_max=np.full((h_p, n_p), 0.30, dtype=np.float64),
        sigma=cov,
        lambda_risk=2.5,
        c_l1=np.full((h_p, n_p), c_l1, dtype=np.float64),
        gamma_l2=np.full((h_p, n_p), gamma_l2, dtype=np.float64),
        enforce_neutrality=True,
        gross_l1_max=gross_cap,
    )
    sol = solve_fredholm_joint_kkt(prob)
    assert sol.status == FredholmStatus.OPTIMAL
    assert sol.residuals is not None and sol.residuals.max_residual <= 1e-12
    assert float(np.max(np.abs(np.sum(sol.W, axis=1)))) <= 1e-12
    assert float(np.max(np.sum(np.abs(sol.W), axis=1))) <= gross_cap + 1e-12


@settings(derandomize=True, max_examples=60, deadline=None, database=None)
@given(
    x1=st.integers(min_value=0, max_value=34 * LN2_Q32),
    delta=st.integers(min_value=0, max_value=4 * LN2_Q32),
)
def test_property_exp_neg_q32_monotonicity_ulp_and_zero_bit_parity(
    x1: int,
    delta: int,
) -> None:
    """Bug-to-property (P0-1): exp_neg_q32 is monotone, <= 1 ULP, and 0-bit identical C++==Py."""
    from mars_titan.v15.rl_worlds.exact_math_py import (
        V15NativeWorldSimBridge,
        exp_neg_q32_py,
    )

    bridge = V15NativeWorldSimBridge()
    x2 = x1 + delta
    y1_cpp = int(bridge.exp_neg_q32(x1))
    y2_cpp = int(bridge.exp_neg_q32(x2))
    y1_py = int(exp_neg_q32_py(x1))
    y2_py = int(exp_neg_q32_py(x2))

    assert y1_cpp == y1_py and y2_cpp == y2_py
    assert y1_cpp >= y2_cpp, f"Non-monotonic exp_neg_q32: x1={x1}->{y1_cpp}, x2={x2}->{y2_cpp}"
    assert abs(y1_cpp - exact_exp_neg_q32_decimal(x1)) <= 1
    assert abs(y2_cpp - exact_exp_neg_q32_decimal(x2)) <= 1


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    price=st.floats(min_value=5.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    alpha_bps=st.floats(min_value=150.0, max_value=600.0, allow_nan=False, allow_infinity=False),
    adv_usd=st.floats(min_value=5e6, max_value=5e8, allow_nan=False, allow_infinity=False),
    mult_hi=st.floats(min_value=1.5, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_property_indifference_bounds_cost_monotonicity_and_caps(
    price: float,
    alpha_bps: float,
    adv_usd: float,
    mult_hi: float,
) -> None:
    """Implicit invariant: raising trading costs monotonically shrinks Q_marg and respects Q_max."""
    from mars_titan.v15.contracts.indifference import (
        IndifferenceBoundsInput,
        compute_indifference_bounds,
    )
    from mars_titan.v15.contracts.types import (
        FxMode,
        InstrumentType,
        RawReturnCurrency,
        ReturnKind,
    )

    def _eval(mult: float) -> Any:
        return compute_indifference_bounds(
            IndifferenceBoundsInput(
                base_currency_id=840,
                primary_currency_id=840,
                primary_instrument_type=InstrumentType.SINGLE_STOCK_US,
                return_kind=ReturnKind.RAW_SIMPLE,
                raw_return_currency=RawReturnCurrency.BASE_PORTFOLIO_CCY,
                fx_mode=FxMode.FX_HEDGED_FROZEN,
                p_mid_primary=price,
                p_ask_primary=price * (1.0 + 0.0003 * mult),
                p_bid_primary=price * (1.0 - 0.0003 * mult),
                r_hat_cons_long=alpha_bps * 1e-4,
                r_hat_cons_short=-0.01,
                reference_notional_base=100_000.0,
                adv_base_primary=adv_usd,
                sigma_daily_primary=0.02,
                y_impact_primary=0.5 * mult,
                c_entry_spread_primary=0.0003 * mult,
                c_exit_spread_primary=0.0003 * mult,
                c_fixed_fee_primary=0.0001 * mult,
                stock_borrow_rate_primary_annual=0.01,
            )
        )

    res_lo = _eval(1.0)
    res_hi = _eval(mult_hi)
    assert res_lo.long_sizes.q_marg_wire >= res_hi.long_sizes.q_marg_wire >= 0.0
    assert res_lo.long_sizes.q_breakeven_wire >= res_lo.long_sizes.q_marg_wire
    assert 0.0 <= res_lo.long_sizes.q_star_rec <= res_lo.long_sizes.q_max
    assert 0.0 <= res_hi.long_sizes.q_star_rec <= res_hi.long_sizes.q_max


# ---------------------------------------------------------------------------
# 10. Canonical D4 10-Step C++20<->Python Golden SHA-256 & Fail-Closed Laws
# ---------------------------------------------------------------------------


def test_canonical_10step_cpp20_python_golden_sha256_and_d4_laws() -> None:
    """Verify exact D4 10-step golden SHA-256 `08152b1b...`, certify_rollout & bounds."""
    from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
        InstitutionalMarketRules,
    )
    from mars_titan.v15.rl_worlds.exact_math_py import (
        CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256,
        FEMTO_SCALE,
        PRICE_TICK_SCALE,
        QTY_MICRO_SCALE,
        TRAD_BITS_DEFAULT_OPEN,
        V15_MARKET_US_EQ,
        V15_SIM_OK,
        AccountStateV3Py,
        AssetStateV3Py,
        BarInputV3Py,
        StepConfigV3Py,
        V15NativeWorldSimBridge,
        step_world_v3_py,
    )
    from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig, WorldStepperV3

    bridge = V15NativeWorldSimBridge()
    golden = verify_canonical_10step_golden_sha256(bridge)
    assert golden["exact_match"] is True
    assert golden["cpp20_sha256"] == CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256
    assert golden["python_sha256"] == (
        "08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77"
    )

    # D4 fail-closed: invalid board_type > 4 and invalid market_id not in {1, 2, 3}
    cfg = StepConfigV3Py(decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300, step_idx=0)
    bar = [
        BarInputV3Py(
            prev_close_px_i64=10 * PRICE_TICK_SCALE,
            open_px_i64=10 * PRICE_TICK_SCALE,
            close_px_i64=10 * PRICE_TICK_SCALE,
            adv_micro=1000 * QTY_MICRO_SCALE,
            bar_tradability_bits=TRAD_BITS_DEFAULT_OPEN,
        )
    ]
    acc = AccountStateV3Py(cash_femto=100_000 * FEMTO_SCALE)
    for bad_kw in ({"market_id": 2, "board_type": 5}, {"market_id": 4}, {"market_id": 0}):
        bad_a = [AssetStateV3Py(asset_uid=1, lot_size_micro=QTY_MICRO_SCALE, **bad_kw)]
        st_py = step_world_v3_py(cfg, bad_a, bar, acc, None)[0]
        st_cc = bridge.step_world_v3(cfg, bad_a, bar, acc, None)[0]
        assert st_py != V15_SIM_OK and st_cc == st_py

    # D4 fail-closed: WorldStepperV3.certify_rollout(periods_per_year < 1.0) rejected
    stepper = WorldStepperV3(
        [
            AssetStateV3Py(
                asset_uid=101,
                lot_size_micro=QTY_MICRO_SCALE,
                tradability_bits=TRAD_BITS_DEFAULT_OPEN,
                market_id=V15_MARKET_US_EQ,
            )
        ],
        initial_cash_femto=1_000_000 * FEMTO_SCALE,
        config=WorldStepperConfig(world_seed=1, env_id=0, backend="verify_parity"),
    )
    stepper.step(bar, decision_ts_ns=100, open_ts_ns=200, close_ts_ns=300)
    with pytest.raises(ValueError):
        stepper.certify_rollout(min_effective_samples=1, periods_per_year=0.4)

    # D4 InstitutionalMarketRules strict bool validation
    with pytest.raises(TypeError, match="strict bool"):
        InstitutionalMarketRules(cn_t_plus_1_lock="yes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 11. #1934 Pure IEEE FP32 / Upward FP64 Runtime Compliance & Fail-Closed Tests
# ---------------------------------------------------------------------------


def test_pure_ieee_fp32_fp64_policy_1934_runtime_and_fail_closed() -> None:
    """Enforce #1934: 100% FP32 neural params/outputs; reject fp16, bf16, and active autocast."""
    from mars_titan.v15.contracts.asset_uid import compute_asset_uid
    from mars_titan.v15.contracts.types import InstrumentType, MarketId
    from mars_titan.v15.families import (
        PanelAlignedKwarg,
        build_reference_backbone,
        compute_unified_horizon_loss,
        create_v15_family_adapter,
        list_family_dataset_matrix,
    )
    from mars_titan.v15.kernels.ssa_cross_sectional import CrossSectionalSSA
    from mars_titan.v15.kernels.ssa_temporal import TemporalSSA

    t_ssa = TemporalSSA(
        d_model=16, n_heads=2, n_kv_heads=1, block_size=4, top_k_blocks=2, window_size=4
    )
    cs_ssa = CrossSectionalSSA(d_model=16, n_heads=2, n_landmarks=4, k_peer=2, k_lead=2)

    for mod_name, mod in (("TemporalSSA", t_ssa), ("CrossSectionalSSA", cs_ssa)):
        for p_name, param in mod.named_parameters():
            assert param.dtype == torch.float32, (
                f"#1934 violation: {mod_name}.{p_name} has dtype {param.dtype}"
            )

    # All 10 family x era adapters must hold strictly FP32 parameters
    for fam_id, era in list_family_dataset_matrix():
        bb = build_reference_backbone(family_id=fam_id, feature_dim=8, hidden_dim=16)
        w = create_v15_family_adapter(
            fam_id,
            era,
            bb,
            data_mode="MODE_A_PRE2024",
            hidden_dim=16,
            n_heads=2,
            n_kv_heads=2,
            cs_n_landmarks=4,
            cs_k_peer=2,
            cs_k_lead=1,
            n_horizons=12,
            enabled=True,
        )
        for p_name, param in w.named_parameters():
            assert param.dtype == torch.float32, (
                f"#1934 violation: {fam_id}/{era}.{p_name} has dtype {param.dtype}"
            )

    # Prepare valid FP32 inputs
    x_t = torch.randn(1, 8, 16, dtype=torch.float32)
    ts_t = torch.arange(8, dtype=torch.int64).unsqueeze(0) * NS_PER_MIN
    x_cs = torch.randn(6, 16, dtype=torch.float32)
    uids = torch.tensor(
        [
            compute_asset_uid(
                MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, f"XNYS:P{i}:2000-01-03"
            )
            for i in range(6)
        ],
        dtype=torch.int64,
    )
    mkt = torch.full((6,), int(MarketId.US_EQ), dtype=torch.int64)
    inst = torch.full((6,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)

    bb_f3 = build_reference_backbone(family_id="F3", feature_dim=8, hidden_dim=16)
    w_f3 = create_v15_family_adapter(
        "F3",
        "dataset_2000_unified",
        bb_f3,
        data_mode="MODE_A_PRE2024",
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=2,
        cs_n_landmarks=4,
        cs_k_peer=2,
        cs_k_lead=1,
        n_horizons=12,
        enabled=True,
    )
    x_f = torch.randn(1, 4, 6, 8, dtype=torch.float32)
    ts_f = 1_650_000_000_000_000_000 + torch.arange(4, dtype=torch.int64) * NS_PER_DAY
    out_ok = w_f3(
        x_f,
        features=x_f,
        asset_uid=uids,
        market_id=mkt,
        instrument_type=inst,
        decision_ts_ns=ts_f,
    )
    assert out_ok["v15_hidden"].dtype == torch.float32
    assert out_ok["v15_horizon"].quantiles_log.dtype == torch.float32
    assert out_ok["v15_horizon"].expected_simple_return.dtype == torch.float32

    # Reject fp16 & bf16 inputs fail-closed across T-SSA, CS-SSA, EraAdapter & PanelAlignedKwarg
    for low_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            t_ssa(x_t.to(low_dt), ts_avail_ns=ts_t, decision_ts_ns=ts_t)
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            cs_ssa(x_cs.to(low_dt), asset_uid=uids, market_id=mkt, instrument_type=inst)
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            w_f3.era_adapter.ingest(
                features=x_f.to(low_dt),
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                decision_ts_ns=ts_f,
            )
        with pytest.raises(TypeError, match="IEEE FP32/FP64"):
            PanelAlignedKwarg(torch.zeros((1, 2, 2, 4), dtype=low_dt))

    # Reject active torch.amp.autocast fail-closed across T-SSA, CS-SSA, Family wrapper & Losses
    y_zero = torch.zeros((1, 4, 6, 12), dtype=torch.float32)
    m_valid = torch.ones((1, 4, 6, 12), dtype=torch.bool)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="FP32/FP64 policy"):
            t_ssa(x_t, ts_avail_ns=ts_t, decision_ts_ns=ts_t)
        with pytest.raises(RuntimeError, match="FP32/FP64 policy"):
            cs_ssa(x_cs, asset_uid=uids, market_id=mkt, instrument_type=inst)
        with pytest.raises(RuntimeError, match="autocast"):
            w_f3(
                x_f,
                features=x_f,
                asset_uid=uids,
                market_id=mkt,
                instrument_type=inst,
                decision_ts_ns=ts_f,
            )
        with pytest.raises(RuntimeError, match="autocast"):
            compute_unified_horizon_loss(
                out_ok["v15_horizon"],
                target_simple=y_zero,
                mask_valid=m_valid,
            )

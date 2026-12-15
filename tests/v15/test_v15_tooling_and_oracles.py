#!/usr/bin/env python3
"""Comprehensive `-W error` verification suite for `#1394` Tier-1 Tooling & Oracles Pack."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import mars_titan.ops.v15_blackwell_proton_memray_harness as harness_mod
import mars_titan.ops.v15_live_tui_monitor as monitor_mod
import mars_titan.v15.stats.v15_external_math_oracles_and_z3 as oracles_mod

try:
    from beartype.roar import BeartypeCallHintParamViolation
except ImportError:  # pragma: no cover - optional dev-verify group
    BeartypeCallHintParamViolation = TypeError  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# 1. `v15_live_tui_monitor.py` Tests
# ---------------------------------------------------------------------------


def _write_sample_telemetry_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)

    # 1) Epoch & V15HyperProfiler JSONL stream (incl. 1 intentionally malformed line)
    jsonl_path = base / "g4_f1_trace.jsonl"
    lines = [
        json.dumps(
            {
                "run_id": "us_f1_wave3f",
                "family": "F1",
                "epoch": 4,
                "step": 400,
                "mse": 0.00042,
                "crps": 0.01125,
                "fp": 0.048,
                "rank_ic": 0.0315,
                "oos_r2": 0.0082,
                "r_eff_pr": 21.6,
                "dormant_pct": 3.12,
                "grad_snr": 0.145,
                "vram_mib": 4120.5,
                "sm_util_pct": 88.4,
            }
        ),
        "{not valid json torn write",
        json.dumps(
            {
                "event": "anomaly",
                "ts_ns": 1700000000000000000,
                "code": "LOSS_SPIKE",
                "severity": "WARNING",
                "step": 401,
                "span": "train/backward",
                "detail": "Synthetic test spike alert",
            }
        ),
    ]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2) V15HyperProfiler summary JSON
    summary_path = base / "profiler_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema": "mars_titan_v15_hyper_profiler_summary_v1",
                "enabled": True,
                "spans": {
                    "train/forward": {
                        "count": 100,
                        "total_wall_ms": 250.5,
                        "mean_wall_ms": 2.505,
                        "p95_wall_ms": 3.1,
                        "pct_total_wall": 62.5,
                        "peak_vram_res_mib": 4200.0,
                        "peak_rss_mib": 980.0,
                    },
                    "train/backward": {
                        "count": 100,
                        "total_wall_ms": 150.0,
                        "mean_wall_ms": 1.5,
                        "p95_wall_ms": 2.0,
                        "pct_total_wall": 37.5,
                        "peak_vram_res_mib": 4300.0,
                        "peak_rss_mib": 990.0,
                    },
                },
                "anomalies": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3) Local campaign JSON with BOTH dev (allowed) and eval (must be skipped!)
    camp_path = base / "campaign_dev.json"
    camp_path.write_text(
        json.dumps(
            {
                "incumbents_dev": {
                    "F5_tabm": {
                        "family": "F5",
                        "rank_ic": 0.0294,
                        "oos_r2": 0.0061,
                        "crps": 0.0119,
                    }
                },
                "incumbents_eval": {
                    "FORBIDDEN_EVAL_ROW": {
                        "family": "F5",
                        "rank_ic": 0.9999,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return base


def test_monitor_tailer_incremental_jsonl_and_profiler_summary(tmp_path: Path) -> None:
    log_dir = _write_sample_telemetry_dir(tmp_path / "logs")
    tailer = monitor_mod.TelemetryLogTailer([log_dir])

    snap1 = tailer.poll()
    assert snap1.files_scanned == 3
    assert snap1.malformed_lines_skipped == 1
    assert len(snap1.anomalies) == 1
    assert snap1.anomalies[0].code == "LOSS_SPIKE"
    assert len(snap1.top_spans) == 2
    assert snap1.top_spans[0].span == "train/forward"

    run_ids = {r.run_id for r in snap1.runs}
    assert "us_f1_wave3f" in run_ids
    assert any("F5_tabm" in rid for rid in run_ids)
    # Sealed `_eval` section MUST be skipped!
    assert not any("FORBIDDEN_EVAL_ROW" in rid for rid in run_ids)

    f1_row = next(r for r in snap1.runs if r.run_id == "us_f1_wave3f")
    assert f1_row.mse == pytest.approx(0.00042)
    assert f1_row.crps == pytest.approx(0.01125)
    assert f1_row.r_eff_pr == pytest.approx(21.6)
    assert f1_row.dormant_pct == pytest.approx(3.12)
    assert f1_row.grad_snr == pytest.approx(0.145)
    assert f1_row.sm_util_pct == pytest.approx(88.4)

    # Incremental append: poll must only process newly appended complete line
    with (log_dir / "g4_f1_trace.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"run_id": "us_f1_wave3f", "family": "F1", "epoch": 5, "oos_r2": 0.0115})
            + "\n"
        )
    snap2 = tailer.poll()
    f1_row2 = next(r for r in snap2.runs if r.run_id == "us_f1_wave3f")
    assert f1_row2.epoch == 5
    assert f1_row2.oos_r2 == pytest.approx(0.0115)
    assert snap2.records_ingested == snap1.records_ingested + 1


def test_monitor_fail_closed_seal_rejection(tmp_path: Path) -> None:
    forbidden_paths = (
        "mode_b_results.json",
        "scaler_train.json",
        "reserve_2006_dump.jsonl",
        "reserve_2007_dump.jsonl",
        "reserve_2008_dump.jsonl",
        "eval_holdout_us.json",
        "preds_eval_F1.jsonl",
        "holdout_2024.json",
        "omni_5fam_panel.json",
        "%6d%6f%64%65%5f%62.json",
        "%256d%256f%2564%2565%255f%2562.json",
        "\uff056d\uff056f\uff0564\uff0565\uff055f\uff0562.json",
        "sub/\uff052e\uff052e/secret.json",
        "nested/eval/us_panel.json",
        "nested/reserve/us_panel.json",
        "bad\x00name.json",
        "finra_cnms_dump.json",
        "quantmind_signal.json",
    )
    for bad in forbidden_paths:
        with pytest.raises(monitor_mod.MonitorSealError):
            monitor_mod.validate_monitor_source_path(str(tmp_path / bad))


def test_monitor_adversarial_seal_firewall_all_layers(tmp_path: Path) -> None:
    """Verify 0/8 forbidden files + 0 nested eval/holdout sections + 0 sealed records leak."""
    watch_dir = tmp_path / "clean_mode_a_root"
    watch_dir.mkdir(parents=True, exist_ok=True)

    # 8 forbidden files (incl. all 7 Carbon-reproduced filenames + fullwidth NFKC obfuscation)
    forbidden_files = (
        "eval_holdout_us.json",
        "preds_eval_F1.jsonl",
        "holdout_2024.json",
        "omni_5fam_panel.json",
        "reserve_2007_dump.jsonl",
        "reserve_2008_dump.jsonl",
        "%6d%6f%64%65%5f%62.json",
        "\uff056d\uff056f\uff0564\uff0565\uff055f\uff0562.json",
    )
    for fname in forbidden_files:
        payload = json.dumps(
            {
                "run_id": f"LEAK_{fname}",
                "family": "F1",
                "oos_r2": 0.9876,
                "split": "eval",
                "mode": "mode_b",
                "day_int": 19725,
            }
        )
        (watch_dir / fname).write_text(payload + "\n", encoding="utf-8")

    # Clean-named campaign JSON containing valid dev row + poisoned sections + poisoned sub-rows
    (watch_dir / "campaign_summary.json").write_text(
        json.dumps(
            {
                "dev": {
                    "F1_clean": {"family": "F1", "oos_r2": 0.0123, "day_int": 18000},
                    "F2_eval_day_leak": {"family": "F2", "oos_r2": 0.7777, "day_int": 19000},
                    "F3_reserve_day_leak": {"family": "F3", "oos_r2": 0.6666, "day_int": 14000},
                    "F4_split_leak": {"family": "F4", "oos_r2": 0.5555, "split": "eval"},
                },
                "eval": {"F1": {"family": "F1", "oos_r2": 0.7777, "day_int": 19000}},
                "holdout": {"F2": {"family": "F2", "oos_r2": 0.8888, "day_int": 19800}},
                "reserve": {"F3": {"family": "F3", "oos_r2": 0.4444, "day_int": 13500}},
                "omni": {"F4": {"family": "F4", "oos_r2": 0.3333}},
            }
        ),
        encoding="utf-8",
    )

    # Clean-named JSONL stream containing 1 valid Mode-A line + 5 poisoned lines
    stream_lines = [
        json.dumps(
            {"run_id": "us_f5_mode_a_ok", "family": "F5", "oos_r2": 0.0091, "day_int": 18627}
        ),
        json.dumps({"run_id": "bad_split", "family": "F1", "oos_r2": 0.99, "split": "eval"}),
        json.dumps({"run_id": "bad_mode", "family": "F2", "oos_r2": 0.99, "mode": "mode_b"}),
        json.dumps({"run_id": "bad_day_eval", "family": "F3", "oos_r2": 0.99, "day_int": 18628}),
        json.dumps({"run_id": "bad_day_res", "family": "F4", "oos_r2": 0.99, "epoch_day": 14609}),
        json.dumps({"run_id": "preds_eval_F5", "family": "F5", "oos_r2": 0.99, "day_int": 18000}),
    ]
    (watch_dir / "stream_trace.jsonl").write_text("\n".join(stream_lines) + "\n", encoding="utf-8")

    tailer = monitor_mod.TelemetryLogTailer([watch_dir])
    snap = tailer.poll()
    assert snap.files_scanned == 2
    assert snap.sealed_files_skipped == len(forbidden_files)
    assert snap.sealed_records_rejected >= 12
    assert {r.run_id for r in snap.runs} == {"campaign_summary:dev:F1_clean", "us_f5_mode_a_ok"}


def test_monitor_trackio_local_sqlite_and_duckdb_forensics(tmp_path: Path) -> None:
    pytest.importorskip("trackio")
    pytest.importorskip("duckdb")
    log_dir = _write_sample_telemetry_dir(tmp_path / "logs")
    tailer = monitor_mod.TelemetryLogTailer([log_dir])
    snap = tailer.poll()

    trackio_dir = tmp_path / "trackio_sqlite"
    bridge = monitor_mod.TrackioLocalBridge("v15_pytest_local", trackio_dir=trackio_dir)
    receipt = bridge.sync_snapshot(snap)
    assert receipt["rows_logged"] == 2
    assert Path(receipt["db_path"]).exists()

    logs = bridge.read_logs(run="us_f1_wave3f")
    assert len(logs) == 1
    assert logs[0]["r_eff_pr"] == pytest.approx(21.6)

    duck_summary = bridge.summarize_with_duckdb()
    assert duck_summary["total_metric_rows"] == 2
    assert len(duck_summary["runs_summary"]) == 2


def test_monitor_headless_once_rich_and_json_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = _write_sample_telemetry_dir(tmp_path / "logs")
    trackio_dir = tmp_path / "trackio_cli"

    rc_rich = monitor_mod.main(["--watch", str(log_dir), "--once"])
    assert rc_rich == 0
    out_rich = capsys.readouterr().out
    assert "us_f1_wave3f" in out_rich
    assert "train/forward" in out_rich
    assert "LOSS_SPIKE" in out_rich

    rc_json = monitor_mod.main(
        [
            "--watch",
            str(log_dir),
            "--json",
            "--trackio-project",
            "v15_cli_test",
            "--trackio-dir",
            str(trackio_dir),
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "mars_titan_v15_live_monitor_snapshot_v1"
    assert payload["trackio_sync"]["rows_logged"] == 2


def test_monitor_textual_app_headless_pilot(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    log_dir = _write_sample_telemetry_dir(tmp_path / "logs")
    tailer = monitor_mod.TelemetryLogTailer([log_dir])
    bridge = monitor_mod.TrackioLocalBridge("v15_tui_pilot", trackio_dir=tmp_path / "trackio_tui")
    app = monitor_mod.V15LiveMonitorApp(tailer, refresh_interval_s=10.0, trackio_bridge=bridge)

    async def _run_pilot() -> None:
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("r")
            await pilot.press("s")
            assert app.last_snapshot is not None
            assert len(app.last_snapshot.runs) == 2
            assert app.last_sync_receipt is not None
            assert app.last_sync_receipt["rows_logged"] == 2

    asyncio.run(_run_pilot())


# ---------------------------------------------------------------------------
# 2. `v15_external_math_oracles_and_z3.py` Tests
# ---------------------------------------------------------------------------


def test_scoringrules_crps_oracle_parity() -> None:
    pytest.importorskip("scoringrules")
    pytest.importorskip("beartype")
    res = oracles_mod.verify_crps_against_scoringrules(seed=42)
    assert res["pass"] is True
    assert res["gaussian_exact_mean_abs_err"] < 1e-12
    assert res["gaussian_exact_max_abs_err"] < 1e-12
    assert res["w3e_torch_vs_w3f_np_max_abs_err"] < 1e-13
    assert res["pl99_vs_sr_crps_normal_max_abs_err"] < 1e-3
    assert res["pl9_vs_sr_crps_quantile_corr"] > 0.99
    assert res["point_mass_w3f_max_abs_err"] < 1e-13


def test_arch_spa_mcs_vs_wave3c_dm_im() -> None:
    pytest.importorskip("arch")
    res = oracles_mod.verify_stats_against_arch_spa_mcs(seed=123)
    assert res["pass"] is True
    assert res["dm_strong_t"] < -3.0
    assert res["arch_spa_p_with_strong"] < 0.01
    assert res["arch_spa_p_null_only"] > 0.10
    assert 0 in res["arch_mcs_included_cols"]
    assert 3 in res["arch_mcs_excluded_cols"]


def test_clarabel_qp_oracle_vs_wave4_ow2_kkt() -> None:
    pytest.importorskip("clarabel")
    res = oracles_mod.verify_ow2_kkt_against_clarabel(seed=77)
    assert res["pass"] is True
    for mode in ("dollar_neutral", "long_only"):
        mres = res["modes"][mode]
        assert "Solved" in mres["clarabel_status"]
        assert mres["kkt_vs_clarabel_max_abs_weight_err"] < 1e-6
        assert mres["kkt_vs_clarabel_obj_err"] < 1e-9
        assert mres["legal_proj_vs_clarabel_max_abs_err"] < 1e-6


def test_z3_formal_smt_invariant_proofs() -> None:
    pytest.importorskip("z3")
    res = oracles_mod.run_z3_formal_invariant_proofs()
    assert res["pass"] is True
    assert res["theorems_proven"] == 4
    assert all(p["premises_sat"] is True for p in res["proofs"])
    assert all(p["status"] == "PROVEN_UNSAT_OF_NEGATION" for p in res["proofs"])


def test_hypothesis_stateful_causality_machines() -> None:
    res = oracles_mod.run_stateful_hypothesis_fuzzers(max_examples=20, stateful_step_count=20)
    assert res["pass"] is True
    assert res["machines_verified"] == [
        "MaturedOriginQueueStateMachine",
        "CausalO2OVolClock3FStateMachine",
    ]


def test_pandera_polars_and_beartype_jaxtyping_contracts() -> None:
    pytest.importorskip("pandera")
    pytest.importorskip("polars")
    pytest.importorskip("beartype")
    res = oracles_mod.verify_pandera_polars_contract()
    assert res["pass"] is True
    assert res["reserve_rejected"] is True

    # Verify `beartype` + `jaxtyping` rejects wrong dtype (`float32` into `Float64` contract)
    with pytest.raises(BeartypeCallHintParamViolation):
        oracles_mod._check_fp64_1d_contract(np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(oracles_mod.OracleParityError):
        oracles_mod._check_fp64_1d_contract(np.array([1.0, np.nan], dtype=np.float64))


# ---------------------------------------------------------------------------
# 3. `v15_blackwell_proton_memray_harness.py` Tests
# ---------------------------------------------------------------------------


def test_harness_capabilities_probe_and_fp32_subnormal_canary() -> None:
    caps = harness_mod.probe_profiling_capabilities()
    assert caps["schema"] == "mars_titan_v15_profiling_capabilities_v1"
    assert caps["strict_fp32_subnormal_canary"]["preserved"] is True
    assert caps["strict_fp32_subnormal_canary"]["output_hex"] == "0x00022d84"
    assert caps["python_profilers"]["triton_proton"] is True
    assert caps["python_profilers"]["tritonparse"] is True
    if sys.platform.startswith("linux"):
        assert caps["python_profilers"]["memray_linux"] is True
    # Confirm GPL `nvitop` was never imported into sys.modules!
    assert "nvitop" not in sys.modules


def test_harness_memray_byte_level_native_capture(tmp_path: Path) -> None:
    def _alloc_workload() -> float:
        buf = np.ones((256_000,), dtype=np.float64)  # ~2.0 MB native C heap allocation
        return float(np.sum(buf))

    val, summary = harness_mod.profile_with_memray(
        _alloc_workload,
        out_dir=tmp_path / "memray_out",
        capture_name="pytest_alloc",
        native_traces=True,
        keep_bin=False,
    )
    assert val == pytest.approx(256_000.0)
    if sys.platform.startswith("linux"):
        assert summary.mode == "memray_linux_native"
        assert summary.total_allocations > 0
        assert summary.total_bytes_allocated >= 1_000_000
        assert summary.peak_memory_bytes > 0
        assert summary.bin_path is None  # Cleaned up cleanly when keep_bin=False


def test_harness_cpu_safe_fallbacks_and_cli_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Force deterministic CPU-only mode regardless of host GPU visibility
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(
        harness_mod,
        "_safe_cuda_status",
        lambda: {
            "torch_installed": True,
            "cuda_available": False,
            "device_name": None,
            "compute_capability": None,
            "is_blackwell_sm120": False,
        },
    )

    harness = harness_mod.BlackwellDiagnosticHarness(out_dir=tmp_path / "diag")
    val, bundle = harness.run_diagnostic_bundle(
        lambda: 42.0,
        label="cpu_fallback_smoke",
        run_memray=True,
        run_proton=True,
        run_tritonparse=True,
        run_cuda_snapshot=True,
    )
    assert val == pytest.approx(42.0)
    assert bundle["proton"]["mode"] == "cpu_fallback"
    assert bundle["tritonparse"]["mode"] == "cpu_fallback"
    assert bundle["cuda_memory_snapshot"]["mode"] == "cpu_fallback"

    rc = harness_mod.main(["--probe"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema"] == "mars_titan_v15_blackwell_diagnostic_bundle_v1"

    # Lazy out_dir: __init__(out_dir=None) MUST NOT eagerly create a /tmp directory!
    lazy_h = harness_mod.BlackwellDiagnosticHarness()
    assert lazy_h.out_dir is None


def test_harness_pyspy_command_builder_validation(tmp_path: Path) -> None:
    cmd_pid = harness_mod.build_pyspy_record_command(
        output_path=tmp_path / "out.json",
        pid=12345,
        rate_hz=200,
        output_format="speedscope",
        native=True,
    )
    assert "--pid" in cmd_pid and "12345" in cmd_pid and "--native" in cmd_pid

    cmd_sub = harness_mod.build_pyspy_record_command(
        output_path=tmp_path / "out.svg",
        target_cmd=["python", "script.py"],
        output_format="flamegraph",
    )
    assert "--" in cmd_sub and "script.py" in cmd_sub

    with pytest.raises(ValueError):
        harness_mod.build_pyspy_record_command(output_path=tmp_path / "x.json")
    with pytest.raises(ValueError):
        harness_mod.build_pyspy_record_command(
            output_path=tmp_path / "x.json", pid=10, output_format="badfmt"
        )


# ---------------------------------------------------------------------------
# 4. Static Hygiene Self-Audit (Zero BOM, Zero CRLF, Zero Bare Assert, Zero GPL/Orjson)
# ---------------------------------------------------------------------------


def test_zero_bare_asserts_no_bom_no_orjson_in_modules() -> None:
    module_files = [
        Path(monitor_mod.__file__).resolve(),
        Path(oracles_mod.__file__).resolve(),
        Path(harness_mod.__file__).resolve(),
    ]
    for fpath in module_files:
        raw = fpath.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {fpath.name}"
        assert b"\r\n" not in raw, f"CRLF found in {fpath.name}"
        tree = ast.parse(raw.decode("utf-8"), filename=str(fpath))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert len(assert_nodes) == 0, f"Bare assert found in {fpath.name}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
                assert "orjson" not in names, f"Direct orjson import in {fpath.name}"
                assert "nvitop" not in names, f"Direct nvitop import in {fpath.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("orjson"), f"orjson import in {fpath.name}"
                assert not node.module.startswith("nvitop"), f"nvitop import in {fpath.name}"

"""Cold-CPU `-W error` certification suite for the 3-Epoch Wave-6 9-Axis Stress Profiler.

Tests cover:
1. Static hygiene (AST `0` bare `assert`s in prod script, UTF-8 LF no-BOM).
2. Pure-stdlib CLI `--dry-run` (`0` eager `torch`/`numpy`) for BOTH legacy `v15_48`
   AND canonical `--hyper-3epoch-wave6` (`v15_v2_multimodal` `P=114`, unified `DS1` + `DS2`,
   `epochs=3`, `9/9` axes armed).
3. `--kernel-bench-only` short Triton/CUDA kernel launch mode (`0` host syncs, W1-K3 AST clean).
4. Full end-to-end `--hyper-3epoch-wave6 --synthetic-v15b-smoke` across BOTH unified multi-market
   datasets (`DS1` 1926+ & `DS2` 2000+, `P=114`), ALL `5/5` standalone families (`F1..F5`),
   ALL `4` phases x `3` epochs (`120` phase-epoch cells), ALL `19/19` Wave 6 components,
   ALL `9/9` fault-localization axes, and live `v15_live_tui_monitor.py --once --json`.
5. Legacy `v15_48` + `mode_a_reserve_sealed` (`wave6_enabled=False`) backward compatibility.
6. Fail-closed `StressConfig.validate()`, live `sys.addaudithook` banned-open spy detection,
   and exact `_localize_nonfinite_param_or_grad` fault pinpointing.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_live_gpu_hyperexhaustive_stress_profiler.py"


def _load_stress_module() -> Any:
    mod_name = "mars_titan_stress_profiler_under_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cold_cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def test_01_static_hygiene_ast_zero_bare_asserts_lf_nobom() -> None:
    """Verify UTF-8 LF no-BOM and ZERO bare `assert` statements in production script."""
    raw = SCRIPT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    assert b"\r" not in raw, "CRLF line endings forbidden"
    src = raw.decode("utf-8")
    tree = ast.parse(src, filename=str(SCRIPT_PATH))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts found at lines: {bare_asserts}"


def test_02_cli_dry_run_zero_eager_torch_legacy_and_hyper_3epoch_wave6() -> None:
    """Verify `--dry-run` loads ZERO torch/numpy for BOTH legacy AND `--hyper-3epoch-wave6`."""
    env = _cold_cpu_env()

    # (a) Legacy CLI backward-compatible defaults
    p_leg = subprocess.run(
        [sys.executable, "-W", "error", str(SCRIPT_PATH), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_leg.returncode == 0, f"legacy dry-run failed: {p_leg.stderr}"
    leg = json.loads(p_leg.stdout)
    assert leg["dry_run"] is True
    assert leg["torch_loaded"] is False
    assert leg["numpy_loaded"] is False
    assert leg["feature_profile"] == "v15_48"
    assert leg["protocol_mode"] == "mode_a_reserve_sealed"
    assert leg["wave6_enabled"] is False
    assert leg["config"]["epochs"] == 2
    assert leg["config"]["markets_to_stream"] == ["US", "CN", "CRYPTO", "DS1"]

    # (b) Canonical `--hyper-3epoch-wave6` preset (`v15_v2_multimodal` P=114, DS1 + DS2, 3 epochs)
    p_hyp = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPT_PATH),
            "--hyper-3epoch-wave6",
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert p_hyp.returncode == 0, f"hyper-3epoch dry-run failed: {p_hyp.stderr}"
    hyp = json.loads(p_hyp.stdout)
    assert hyp["dry_run"] is True
    assert hyp["torch_loaded"] is False
    assert hyp["numpy_loaded"] is False
    assert hyp["feature_profile"] == "v15_v2_multimodal"
    assert hyp["protocol_mode"] == "continuous_expanding"
    assert hyp["train_datasets"] == ["DS1", "DS2"]
    assert hyp["wave6_enabled"] is True
    assert hyp["hyper_3epoch_wave6"] is True
    assert hyp["config"]["epochs"] == 3
    assert hyp["config"]["d_in_cap"] == 114
    assert hyp["config"]["markets_to_stream"] == ["DS1", "DS2"]
    assert hyp["config"]["families"] == ["F1", "F2", "F3", "F4", "F5"]
    assert hyp["config"]["l2_passes_list"] == [2, 3]
    assert hyp["config"]["enable_detect_anomaly"] is True
    assert hyp["config"]["enable_cuda_memory_snapshot"] is True
    assert hyp["config"]["run_scaling_gate"] is True
    assert hyp["config"]["scaling_d_max"] == 5128
    assert hyp["config"]["scaling_n_max"] == 15300
    assert hyp["config"]["enable_w5_e2_sim_suite"] is True
    assert len(hyp["nine_axes_armed"]) == 9


def test_03_kernel_bench_only_mode_cold_cpu(tmp_path: Path) -> None:
    """Verify `--kernel-bench-only` short kernel bench executes cleanly with 0 syncs."""
    out_dir = tmp_path / "kbench"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPT_PATH),
            "--kernel-bench-only",
            "--device",
            "cpu",
            "--profile-steps",
            "2",
            "--d-model",
            "32",
            "--top-k-assets",
            "32",
            "--out-dir",
            str(out_dir),
        ],
        env=_cold_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"kernel-bench failed:\n{proc.stderr}\n{proc.stdout}"
    summary = json.loads(proc.stdout)
    assert summary["ALL_GATES_PASS"] is True
    assert summary["violations"] == []
    rep = json.loads((out_dir / "kernel_bench_report.json").read_text(encoding="utf-8"))
    assert rep["kernel_bench_only"] is True
    assert rep["steps_executed"] == 2
    assert rep["zero_host_syncs"] == 0
    assert rep["w1_k3_ast"]["ast_clean"] is True


def test_04_hyper_3epoch_wave6_ds1_ds2_multimodal_all_9_axes_end_to_end(
    tmp_path: Path,
) -> None:
    """Full 3-Epoch x 4-Phase x 5-Family x Unified DS1+DS2 (P=114) x 9-Axis Gauntlet."""
    out_dir = tmp_path / "hyper_3ep_wave6"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPT_PATH),
            "--hyper-3epoch-wave6",
            "--synthetic-v15b-smoke",
            "--device",
            "cpu",
            "--epochs",
            "3",
            "--d-model",
            "16",
            "--n-phys-layers",
            "1",
            "--top-k-assets",
            "12",
            "--seq-len",
            "4",
            "--max-train-sessions",
            "8",
            "--max-cal-sessions",
            "6",
            "--max-dev-sessions",
            "10",
            "--scaling-d-max",
            "128",
            "--scaling-n-max",
            "128",
            "--families",
            "F1,F2,F3,F4,F5",
            "--l2-passes",
            "2,3",
            "--profile-steps",
            "1",
            "--leak-probe-steps",
            "2",
            "--out-dir",
            str(out_dir),
        ],
        env=_cold_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert proc.returncode == 0, f"hyper-3epoch run failed:\n{proc.stderr}\n{proc.stdout}"
    rep_path = out_dir / "hyperexhaustive_stress_report.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    assert rep["ALL_GATES_PASS"] is True, f"Violations: {rep['violations']}"
    assert rep["violations"] == []
    assert rep["upstream_pins"]["strict_full"] is True
    assert rep["upstream_pins"]["w5b_upstream_pins_verified"] >= 9
    assert rep["feature_profile"] == "v15_v2_multimodal"
    assert rep["train_datasets"] == ["DS1", "DS2"]
    assert rep["wave6_enabled"] is True

    # Axis 1: Both unified DS1 & DS2 P=114 slabs validated via Pandera/Polars & overlay honesty
    s1 = rep["stage1_v15b_slabs"]
    for ds_name in ("DS1", "DS2"):
        assert s1[ds_name]["n_features"] == 114
        assert s1[ds_name]["pandera_polars_valid"] is True
        assert s1[ds_name]["v2_schema_valid"] is True
        assert s1[ds_name]["pre2000_modern_overlay_lies"] == 0
        v2s = s1[ds_name]["v2_multimodal_schema"]
        assert v2s["schema_v2_present"] is True
        assert v2s["schema_v2_valid"] is True
        assert v2s["col_group_id_groups_covered"] == 8
        assert v2s["n_modern_overlay_cols"] > 0
        assert v2s["is_modern_overlay_honest"] is True
        assert s1[ds_name]["fm8_domain_legal"] is True
        assert s1[ds_name]["aligned_64b"] is True
        assert s1[ds_name]["zero_ulp_roundtrip"] is True
        assert s1[ds_name]["hot_path_host_syncs"] == 0

    # Stage 2: W1-K3 Flash32 + StaticBucketedCUDAGraphRunner6 + sm_120 PTX + Bwd BF16 0-ULP
    fe = rep["stage2_preflight_triton_wave5c"]["full_encode_sequence_eager_audit"]
    assert fe["passed"] is True
    assert fe["wave6_enabled_on_probe"] is True
    assert fe["autocast_bf16_zero_ulp_match"] is True
    assert fe["autocast_bf16_bwd_zero_ulp_match"] is True
    assert fe["bwd_grad_tensors_checked"] > 0
    k3 = rep["stage2_preflight_triton_wave5c"]["wave6_w1_k3_flash32_cudagraph_ptx"]
    assert k3["passed"] is True
    assert k3["flash32_fwd_bwd_finite"] is True
    assert k3["flash32_off_0ulp_neg0_preserved"] is True
    assert k3["bucketed_cuda_graph_0ulp"] is True
    assert k3["bucketed_cuda_graph_padded_bleed"] == 0.0
    assert k3["ast_clean"] is True
    assert k3["ptx_sm120_passed"] is True
    assert k3["ptx_sm120_failures"] == []

    # Stage 3: Both DS1 & DS2 x 5 Families x 4 Phases x 3 Epochs = 120 cells!
    s3_all = rep["stage3_by_dataset"]
    assert set(s3_all.keys()) == {"DS1", "DS2"}
    for ds_name in ("DS1", "DS2"):
        s3 = s3_all[ds_name]
        assert len(s3["phase_epoch_matrix"]) == 5 * 3 * 4
        assert all(row["passed"] is True for row in s3["phase_epoch_matrix"])
        for fam in ("F1", "F2", "F3", "F4", "F5"):
            fr = s3["families"][fam]
            assert fr["off_vs_on_0ulp_parity"] is True
            assert fr["wave6_off_vs_on_0ulp_parity"] is True
            assert fr["fortress_s1_to_s10_healthy"] is True
            assert fr["p2_modern_overlay_dropout_applied"] is True
            assert fr["detect_anomaly_verified"] == {"p1_ep1": True, "p2_ep1": True}
            if fam == "F1":
                assert fr["f1_matured_commits_count"] > 0
            assert fr["wave6_component_audit"]["p3_dfl_3ascore_cka"]["passed"] is True
            p4_w6 = fr["wave6_component_audit"]["p4_hlgauss_calql_spo_sota54"]
            assert p4_w6["passed"] is True
            assert p4_w6["hl_critic_trained_on_cal_only"] is True
            assert p4_w6["hl_critic_dev_no_backprop_verified"] is True
            assert set(p4_w6["p4_domains_exercised"]) == {"US", "CN", "CRYPTO"}
            assert p4_w6["sota54_n_metrics"] == 54
            assert p4_w6["sota54_train_std_y_used"] > 0.0
            assert fr["phase4_wave4f_arena"]["dual_ledger_residual_femto"] == 0
            assert fr["phase4_wave4f_arena"]["sft_unmodified_verified"] is True

    # Stage 4: ALL 5/5 families audited zero-sync!
    tp4 = rep["stage4_profilers_and_anti_explosion"]["torch_profiler"]
    assert set(tp4["steady_hot_path_syncs_by_family"].keys()) == {"F1", "F2", "F3", "F4", "F5"}
    assert tp4["steady_hot_path_host_syncs"] == 0
    assert tp4["steady_hot_path_3k_syncs"] == 0

    # Axis 6: Reproducibility, FP64 lock & Live Ep2->Ep3 Checkpoint 0-ULP Resume
    ax6 = rep["axis6_reproducibility_and_checkpoint"]
    assert ax6["passed"] is True
    assert ax6["same_seed_0ulp_determinism"] is True
    assert ax6["fp64_buffers_checked"] > 0
    assert ax6["fp64_buffers_preserved_0ulp"] is True
    assert ax6["checkpoint_resume_ep2_to_ep3_0ulp"] is True
    assert ax6["checkpoint_resume_max_abs_diff"] == 0.0

    # Axis 7: Adversarial Chaos & Institutional D/N Scaling
    ax7 = rep["axis7_adversarial_chaos_and_scaling"]
    assert ax7["passed"] is True
    assert ax7["dfl_halted_50pct_zero_weight"] is True
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        assert ax7["chaos_by_family"][fam]["passed"] is True
    assert ax7["institutional_scaling_gate"]["executed"] is True
    assert ax7["institutional_scaling_gate"]["passed"] is True

    # Axis 8: Causality, US/CN/CRYPTO FM-8 Isolation, OS Spy & W5 [E2] INV-RH-1..5
    ax8 = rep["axis8_causality_and_anti_cheating"]
    assert ax8["passed"] is True
    assert ax8["future_bar_causality_0ulp"] is True
    assert ax8["future_bar_max_abs_diff"] == 0.0
    assert ax8["cross_market_fm8_us_cn_crypto_0ulp_isolated"] is True
    assert ax8["cross_market_fm8_max_abs_diff"] == 0.0
    assert ax8["cross_market_fm8_p2_rank_us_max_abs_diff"] == 0.0
    assert ax8["cross_market_fm8_p2_grad_us_max_abs_diff"] == 0.0
    assert ax8["os_spy_zero_banned_opens"] is True
    assert ax8["os_file_open_audit_spy"]["banned_os_opens_count"] == 0
    assert ax8["os_file_open_audit_spy"]["total_os_opens_monitored"] > 0
    w5_e2 = ax8["w5_e2_sim_and_inv_rh_suite"]
    assert w5_e2["passed"] is True
    assert w5_e2["inv_rh_1_to_5_all_passed"] is True
    assert w5_e2["inv_rh3_zero_live_exposure_floor"] is True
    assert w5_e2["cpp20_vs_python_ow3_cross_0bit_parity"] is True

    # Axis 9: OS & Bare-Metal Resources
    ax9 = rep["axis9_os_and_baremetal_resources"]
    assert ax9["passed"] is True

    # 9-Axis Fault Localization Matrix: 9 / 9 PASSED, 0 faults!
    mat = rep["nine_axis_fault_localization_matrix"]
    assert mat["axes_total"] == 9
    assert mat["axes_passed"] == 9
    assert mat["all_axes_passed"] is True
    assert mat["total_faults"] == 0

    # Stage 5: Live TUI Monitor (`0` anomalies, `0` sealed rejections)
    tui = rep["stage5_live_tui_monitor"]
    assert tui["executed"] is True
    assert tui["passed"] is True
    assert tui["anomalies_count"] == 0
    assert tui["sealed_records_rejected"] == 0


def test_05_legacy_v15_48_backward_compat_smoke(tmp_path: Path) -> None:
    """Verify legacy `v15_48` + `mode_a_reserve_sealed` + `wave6_enabled=False` passes 100%."""
    out_dir = tmp_path / "legacy_v15_48"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            str(SCRIPT_PATH),
            "--synthetic-v15b-smoke",
            "--device",
            "cpu",
            "--markets",
            "US",
            "--train-market",
            "US",
            "--families",
            "F1,F5",
            "--epochs",
            "2",
            "--d-model",
            "32",
            "--top-k-assets",
            "12",
            "--seq-len",
            "4",
            "--max-train-sessions",
            "12",
            "--max-cal-sessions",
            "10",
            "--max-dev-sessions",
            "10",
            "--profile-steps",
            "1",
            "--leak-probe-steps",
            "2",
            "--protocol-mode",
            "mode_a_reserve_sealed",
            "--out-dir",
            str(out_dir),
        ],
        env=_cold_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, f"legacy run failed:\n{proc.stderr}\n{proc.stdout}"
    rep = json.loads((out_dir / "hyperexhaustive_stress_report.json").read_text(encoding="utf-8"))
    assert rep["ALL_GATES_PASS"] is True, f"Violations: {rep['violations']}"
    assert rep["upstream_pins"]["strict_full"] is True
    assert rep["feature_profile"] == "v15_48"
    assert rep["wave6_enabled"] is False
    assert rep["protocol_mode"] == "mode_a_reserve_sealed"
    assert rep["stage1_v15b_slabs"]["US"]["reserve_days"] == 0
    assert rep["nine_axis_fault_localization_matrix"]["all_axes_passed"] is True


def test_06_fail_closed_config_os_spy_and_fault_localization(tmp_path: Path) -> None:
    """Verify fail-closed config validation, live OS-open spy detection & fault localization."""
    mod = _load_stress_module()

    # 1. Fail-closed StressConfig validation
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(feature_profile="invalid_profile").validate()  # type: ignore[arg-type]
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(epochs=0).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(
            markets_to_stream=("DS1",),
            train_market="DS1",
            train_datasets=("DS1", "DS2"),
        ).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(scaling_d_max=16).validate()

    # 2. Live `sys.addaudithook` OS file-open spy catches banned opens & passes clean opens
    clean_p = tmp_path / "us_ds2_mode_a.v15b"
    clean_p.write_bytes(b"ok")
    banned_1 = tmp_path / "scaler_train.json"
    banned_1.write_text("{}", encoding="utf-8")
    banned_2 = tmp_path / "mode_b_secret.parquet"
    banned_2.write_bytes(b"bad")

    with mod._OS_OPEN_AUDIT_SPY.monitor(protocol_mode="mode_a_reserve_sealed") as clean_rec:
        _ = clean_p.read_bytes()
    assert clean_rec["audit_hook_installed"] is True
    assert clean_rec["banned_os_opens_count"] == 0

    with mod._OS_OPEN_AUDIT_SPY.monitor(protocol_mode="mode_a_reserve_sealed") as bad_rec:
        _ = banned_1.read_text(encoding="utf-8")
        _ = banned_2.read_bytes()
    assert bad_rec["banned_os_opens_count"] >= 2

    # 3. Exact non-finite parameter / gradient fault localization
    import torch

    lin = torch.nn.Linear(4, 2, dtype=torch.float32)
    assert (
        mod._localize_nonfinite_param_or_grad(
            lin,
            dataset="DS1",
            family="F5",
            phase="P2_sft",
            epoch=2,
            step=7,
        )
        is None
    )
    lin.weight.grad = torch.full_like(lin.weight, float("inf"))
    g_fault = mod._localize_nonfinite_param_or_grad(
        lin,
        dataset="DS1",
        family="F5",
        phase="P2_sft",
        epoch=2,
        step=7,
    )
    assert g_fault is not None
    assert g_fault["kind"] == "nonfinite_grad"
    assert g_fault["param_name"] == "weight"
    lin.weight.grad = None
    with torch.no_grad():
        lin.bias[0] = float("nan")
    fault = mod._localize_nonfinite_param_or_grad(
        lin,
        dataset="DS1",
        family="F5",
        phase="P2_sft",
        epoch=2,
        step=7,
    )
    assert fault is not None
    assert fault["kind"] == "nonfinite_param"
    assert fault["dataset"] == "DS1"
    assert fault["family"] == "F5"
    assert fault["phase"] == "P2_sft"
    assert fault["epoch"] == 2
    assert fault["step"] == 7
    assert fault["axis"] == "axis_gradients_and_stability"
    assert fault["component"] == "bias"
    assert fault["param_name"] == "bias"


def test_07_r2_anti_vacuity_and_sabotage_regressions() -> None:
    """Permanent R2 regressions proving ALL 7 P0 + 6 P1 gates fail CLOSED under sabotage."""
    import numpy as np
    import torch

    mod = _load_stress_module()
    rt = mod._load_runtime(REPO_ROOT, load_wave6=True)
    dev = torch.device("cpu")

    # 1. [STRESS-CARBON-P1-1] Lower-bound StressConfig.validate() rejections
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(profile_steps=0).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(leak_probe_steps=0).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(seq_len=8, max_train_sessions=8).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(max_cal_sessions=2).validate()
    with pytest.raises(mod.StressHarnessError):
        mod.StressConfig(wave6_enabled=True, max_dev_sessions=6).validate()

    # 2. [SP3EP-NEON-P0-1] Fortress S1..S8 collapse fails even with s9_nonfinite_count == 0!
    f1_m = mod._build_family_model(
        rt,
        family="F1",
        d_in=16,
        d_model=16,
        seq_len=4,
        n_phys_layers=1,
        l2_passes=2,
        d_star=0.30,
        seed=42,
        device=dev,
        w3m_enabled=True,
        w3n_enabled=True,
        wave6_enabled=True,
        n_assets_hint=8,
        protocol_mode="continuous_expanding",
    )
    collapsed_out = {
        "h_cur": torch.full((1, 8, 16), 0.5, dtype=torch.float32),
        "h_mid": torch.full((1, 8, 16), 0.5, dtype=torch.float32),
        "sigma": torch.full((1, 8), 1e-9, dtype=torch.float32),
        "mhc_matrix": None,
        "w6_aux": {},
    }
    fort_bad = mod._eval_fortress_s1_s10(
        rt,
        f1_m,
        collapsed_out,
        valid_mask=torch.ones((1, 8), dtype=torch.bool),
        fm8_ids=torch.full((1, 8), 17, dtype=torch.int64),
    )
    assert fort_bad["s9_nonfinite_count"] == 0.0
    assert fort_bad["fortress_alert_count"] >= 1.0
    assert mod._is_fortress_healthy(fort_bad) is False

    # Fail-closed B != 1 on unbatched Wave-6 F1
    with pytest.raises(mod.StressHarnessError):
        f1_m.encode_sequence(
            torch.randn((2, 8, 4, 16), dtype=torch.float32),
            fm8_ids=torch.full((2, 8), 17, dtype=torch.int64),
            valid_mask=torch.ones((2, 8), dtype=torch.bool),
            cur_day=17_000,
        )

    # 3. [SP3EP-NEON-P0-2] W1-K3 PTX evaluator fails closed on strict_ieee_pass=False / ftz / spill
    good_k = {
        "strict_ieee_pass": True,
        "ftz_count": 0,
        "approx_count": 0,
        "low_prec_count": 0,
        "tc_count": 0,
        "atom_f32_count": 0,
        "f64_ops_count": 0,
        "local_spill_bytes": 0,
    }
    ok_g, fails_g = mod._evaluate_w1_k3_ptx_reports({"k0": good_k})
    assert ok_g is True and fails_g == []
    assert mod._evaluate_w1_k3_ptx_reports({})[0] is False
    assert (
        mod._evaluate_w1_k3_ptx_reports({"k0": {**good_k, "strict_ieee_pass": False}})[0] is False
    )
    assert mod._evaluate_w1_k3_ptx_reports({"k0": {**good_k, "ftz_count": 1}})[0] is False
    assert mod._evaluate_w1_k3_ptx_reports({"k0": {**good_k, "local_spill_bytes": 8}})[0] is False

    # 4. [SP3EP-NEON-P0-3] _StrictRoleRoutedOptimizer isolates ROLE_SO2_OR_ODE & ROLE_EMBED_INPUT!
    f5_m = mod._build_family_model(
        rt,
        family="F5",
        d_in=16,
        d_model=16,
        seq_len=4,
        n_phys_layers=1,
        l2_passes=2,
        d_star=0.30,
        seed=42,
        device=dev,
        w3m_enabled=True,
        w3n_enabled=True,
        wave6_enabled=True,
        n_assets_hint=8,
        protocol_mode="continuous_expanding",
    )
    opt_f5 = mod._StrictRoleRoutedOptimizer(rt, f5_m.named_parameters())
    assert mod._audit_muon_role_leaks(opt_f5) == []
    assert "backbone.input_proj.weight" not in opt_f5.muon_names
    assert "backbone.tabm_r" not in opt_f5.muon_names
    assert "backbone.input_proj.weight" in opt_f5.adam_names
    assert "backbone.tabm_r" in opt_f5.adam_names
    # Sabotage: manually inject a ROLE_SO2_OR_ODE param into muon_params -> auditor MUST catch it!
    p_so2 = f5_m.backbone.tabm_r
    opt_f5.muon_names.append("sabotaged_hidden_matrix")
    opt_f5.muon_params.append(p_so2)
    assert len(mod._audit_muon_role_leaks(opt_f5)) == 1

    # 5. [STRESS-CARBON-P0-1] Per-FM-8 rank targets isolate US from CRYPTO (+100.0) at 0-ULP!
    y_a = np.array([[0.01, -0.02, 0.03, -0.01, 0.02, -0.03]], dtype=np.float64)
    y_b = y_a.copy()
    y_b[0, 2:] += 100.0
    vm_6 = np.ones((1, 6), dtype=bool)
    fm8_6 = np.array([[17, 17, 35, 35, 52, 52]], dtype=np.int64)
    rk_a = mod._compute_per_fm8_rank_targets(rt, y_a, vm_6, fm8_6, (17, 35, 52))
    rk_b = mod._compute_per_fm8_rank_targets(rt, y_b, vm_6, fm8_6, (17, 35, 52))
    assert float(np.max(np.abs(rk_a[0, :2] - rk_b[0, :2]))) == 0.0

    # 6. [STRESS-CARBON-P0-2] Sabotaged phase_epoch_matrix cell fails Axis 2 & all_axes_passed!
    cfg_min = mod.StressConfig(
        families=("F1",),
        epochs=1,
        markets_to_stream=("US",),
        train_market="US",
        wave6_enabled=False,
    )
    stub_s3 = {
        "US": {
            "phase_epoch_matrix": [
                {
                    "dataset": "US",
                    "family": "F1",
                    "phase": "P1_pretrain",
                    "epoch": 1,
                    "passed": False,
                },
                {"dataset": "US", "family": "F1", "phase": "P2_sft", "epoch": 1, "passed": True},
                {"dataset": "US", "family": "F1", "phase": "P3_post", "epoch": 1, "passed": True},
                {"dataset": "US", "family": "F1", "phase": "P4_rl", "epoch": 1, "passed": True},
            ],
            "families": {
                "F1": {
                    "phase1_losses": [0.1],
                    "off_vs_on_0ulp_parity": True,
                    "param_routing": {"so2_or_gate_leaked_to_muon": []},
                    "oplora_max_nullspace_ratio": 0.0,
                    "max_grad_norm_total": 1.0,
                    "r_eff_pr": 3.0,
                    "dormant_pct": 0.0,
                    "fortress_s1_to_s10_healthy": True,
                    "l2_passes_comparison": {
                        "L2_pass_2": {"mse": 0.01, "crps": 0.01},
                        "L2_pass_3": {"mse": 0.01, "crps": 0.01},
                    },
                    "crc_receipt": {"min_ess_dev": 10.0, "target_ess": 5.0},
                    "phase4_wave4f_arena": {
                        "cpp20_native_used": True,
                        "dual_ledger_residual_femto": 0,
                        "order_flow_residual_micro": 0,
                        "inventory_residual_micro": 0,
                        "sft_unmodified_verified": True,
                    },
                }
            },
        }
    }
    mat_sab = mod._build_nine_axis_fault_localization_matrix(
        cfg=cfg_min,
        hw={"is_cuda": False, "tf32_matmul": False, "tf32_cudnn": False},
        stage1={
            "US": {
                "mode_b_days": 0,
                "reserve_days": 0,
                "eval_days": 0,
                "aligned_64b": True,
                "zero_ulp_roundtrip": True,
                "fm8_domain_legal": True,
                "pandera_polars_valid": True,
                "v2_schema_valid": True,
                "pre2000_modern_overlay_lies": 0,
                "hot_path_host_syncs": 0,
            }
        },
        stage2={
            "wave5d_preflight": {
                "passed": True,
                "ptx_gate_passed": True,
                "ptx_total_ftz": 0,
                "ptx_total_approx": 0,
                "ptx_total_atom_f32": 0,
                "ptx_total_f64_ops": 0,
                "ptx_total_spill_bytes": 0,
            },
            "wave5d_cuda_graph_audit": {
                "passed": True,
                "zero_ulp_bitwise_match": True,
                "autocast_bf16_zero_ulp_match": True,
                "hot_path_host_syncs": 0,
            },
            "full_encode_sequence_eager_audit": {
                "passed": True,
                "autocast_bf16_zero_ulp_match": True,
                "autocast_bf16_bwd_zero_ulp_match": True,
                "hot_path_host_syncs": 0,
            },
            "wave3k_triton_live": {
                "sigreg_epps_pulley": {"finite": True},
                "mhc_birkhoff_sinkhorn": {"off_0ulp_neg0_preserved": True},
                "causal_haar_diff_score": {"out_finite": True},
            },
        },
        stage3_by_dataset=stub_s3,
        stage4={
            "torch_profiler": {"steady_hot_path_host_syncs": 0, "steady_hot_path_3k_syncs": 0},
            "memory_and_allocator": {
                "rss_leak_bytes_per_step": 0.0,
                "memray_leak_bytes_per_step": 0.0,
                "gpu_leak_bytes_per_step": 0.0,
            },
            "anti_explosion_and_panel_invariants": {
                "nan_grad_rejected_fail_closed": True,
                "nan_grad_zero_weight_corruption": True,
                "step_no_sync_adam_nan_0ulp_intact": True,
                "step_no_sync_muon_nan_0ulp_intact": True,
                "shock_50sigma_all_finite_clipped": True,
                "near_zero_vol_1e8_stable": True,
                "i64_overflow_trap_verified": True,
                "padded_slot_max_bleed": 0.0,
                "asset_permutation_max_err": 0.0,
                "phase1_ssl_zero_label_0ulp": True,
            },
            "protocol_mode_seal_verification": {"passed": True},
        },
        axis6={
            "strict_tf32_disabled": True,
            "float32_matmul_precision": "highest",
            "same_seed_0ulp_determinism": True,
            "fp64_buffers_checked": 1,
            "fp64_buffers_preserved_0ulp": True,
            "checkpoint_resume_ep2_to_ep3_0ulp": True,
            "checkpoint_resume_max_abs_diff": 0.0,
        },
        axis7={
            "chaos_by_family": {"F1": {"passed": True}},
            "dfl_halted_50pct_zero_weight": True,
            "institutional_scaling_gate": {"executed": False, "passed": True},
            "faults": [],
        },
        axis8={
            "future_bar_causality_0ulp": True,
            "future_bar_max_abs_diff": 0.0,
            "cross_market_fm8_us_cn_crypto_0ulp_isolated": True,
            "cross_market_fm8_max_abs_diff": 0.0,
            "os_spy_zero_banned_opens": True,
            "os_file_open_audit_spy": {"banned_os_opens_count": 0},
            "w5_e2_sim_and_inv_rh_suite": {"executed": False, "passed": True},
        },
        axis9={"checks": {"clean": True}, "receipts": {}},
        all_stage3_faults=[],
    )
    assert mat_sab["axes"]["axis_learning_and_phase"]["passed"] is False
    assert mat_sab["all_axes_passed"] is False
    assert any(
        f.get("phase") == "P1_pretrain" and f.get("epoch") == 1
        for f in mat_sab["axes"]["axis_learning_and_phase"]["faults"]
    )

    # 7. [SP3EP-NEON-P1-3] Future-leaking backbone.encode fails Axis 8 future_bar_causality_0ulp!
    orig_encode = f1_m.backbone.encode

    def _leaky_backbone_encode(x: Any, **kw: Any) -> Any:
        h = orig_encode(x, **kw)
        # Sabotage: leak last bar L-1 backward into bar 0!
        h_bad = h.clone()
        h_bad[:, :, 0, :] = h_bad[:, :, 0, :] + 0.1 * h[:, :, -1, :]
        return h_bad

    f1_m.backbone.encode = _leaky_backbone_encode
    from types import SimpleNamespace

    fake_bundle = SimpleNamespace(
        x_train=torch.randn((2, 6, 4, 16), dtype=torch.float32),
        fm8_train=torch.full((2, 6), 17, dtype=torch.int64),
        valid_train=torch.ones((2, 6), dtype=torch.bool),
        origin_days_train=np.array([17_000, 17_001], dtype=np.int64),
        origin_days_cal=np.array([17_002], dtype=np.int64),
    )
    ax8_sab = mod._run_axis8_causality_and_anti_cheating(
        rt,
        cfg_min,
        dev,
        fake_bundle,
        {},
        [f1_m],
        None,
        {"audit_hook_installed": True, "banned_os_opens_count": 0},
    )
    assert ax8_sab["future_bar_causality_0ulp"] is False
    assert ax8_sab["future_bar_max_abs_diff"] > 0.0
    assert ax8_sab["passed"] is False
    # 8. [STRESS-R2-CARBON-P1-1] Single-family Stage 2 BF16 backward parity on F2..F5 (0-D grads!)
    for fam_s2 in ("F2", "F3", "F4", "F5"):
        cfg_s2 = mod.StressConfig(
            families=(fam_s2,),
            d_model=16,
            n_phys_layers=1,
            epochs=1,
            wave6_enabled=True,
            top_k_assets=4,
            seq_len=3,
            verify_upstream_pins=False,
        )
        import tempfile

        with tempfile.TemporaryDirectory() as _td_s2:
            s2_res = mod._run_stage2_preflight_and_kernels(
                rt,
                cfg_s2,
                dev,
                fake_bundle,
                {"d_in": 16, "seq_len": 4, "n_assets": 6},
                Path(_td_s2),
            )
        assert (
            s2_res["full_encode_sequence_eager_audit"]["autocast_bf16_bwd_zero_ulp_match"] is True
        )
        assert int(s2_res["full_encode_sequence_eager_audit"]["bwd_grad_tensors_checked"]) > 0

    # 9. [STRESS-R2-CARBON-P1-2] Small-breadth Fortress S1 (N=2 CRYPTO, N=4 US) healthy + collapse!
    for n_small in (2, 4):
        torch.manual_seed(100 + n_small)
        h_ok = torch.randn((n_small, 16), dtype=torch.float32)
        h_col = torch.ones((n_small, 16), dtype=torch.float32)
        vm_s = torch.ones((n_small,), dtype=torch.bool)
        fm8_s = torch.full((n_small,), 52 if n_small == 2 else 17, dtype=torch.int64)
        sig_s = torch.full((n_small,), 0.02, dtype=torch.float32)
        f_ok = mod._eval_fortress_s1_s10(
            rt, f1_m, {"h_cur": h_ok, "sigma": sig_s}, valid_mask=vm_s, fm8_ids=fm8_s
        )
        assert mod._is_fortress_healthy(f_ok) is True
        f_bad = mod._eval_fortress_s1_s10(
            rt, f1_m, {"h_cur": h_col, "sigma": sig_s}, valid_mask=vm_s, fm8_ids=fm8_s
        )
        assert mod._is_fortress_healthy(f_bad) is False

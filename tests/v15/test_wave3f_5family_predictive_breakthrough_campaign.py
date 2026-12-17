#!/usr/bin/env python3
"""Comprehensive CPU-Only Verification & Hostile Falsification Suite for Wave 3F Campaign Runner.

Verifies `scratch/run_wave3f_5family_predictive_breakthrough_campaign.py` end-to-end across:
  - Pure-stdlib `--dry-run` on all 3 Blackwell profiles (`<= 45 MiB`, `torch=False`, `numpy=False`),
    AST hygiene (`0` bare asserts, `0` top-level torch/numpy, `0` TRAIN per-session syncs),
    and `9/9` frozen upstream + `4/4` frozen Wave 3F peer cryptographic SHA-256 pins;
  - Fail-closed Wave 3F seals (`use_wsd_bema_tail=True` veto, `muon_lr_scale > 5.0` veto,
    Tier-B/Tier-C/Mode-B/encoded/traversal source bans, `#419` family isolation);
  - Exact `< 1e-13` + bit-identical `eval_panel_sha256` parity between zero-allocation
    `StreamingOOSValidationAccumulatorFP64` and frozen `w3d.evaluate_oos_validation_metrics_fp64`,
    plus Murphy identity `MSE == V0 - 2*C + Q`, `FZ0`/`Z2`, 10-bin Manski `ECE-DOWN [lo, hi]`,
    and `H0`-empty / `FP`-matured session handling (`P1-T10-01`);
  - Multi-lag NW-HAC DM (`2, 5, 10, 21`), Holm-Bonferroni, `3F-K01/K02` anti-triviality,
    `3F-K07` tail-collapse kill, and `3F-K11` Gasthaus CRPS `0-XOR` (`mu.grad is None`);
  - Strictly disjoint 3-optimizer `(opt_a, opt_b, opt_fp)` with `AS6-08`, `use_wsd_bema_tail=False`,
    `0.0` WD on biases/scales/norms, `F4` router `0.50x`, `F5` `tabm_head.w1` off Muon (`WD=0.03`),
    `DecoupledParamEMA` `0-ULP` restore, LP-FT warmup+cosine, pre-clip 2-microbatch grad SNR,
    TRAIN-only Jeffreys FP prior, and block-coherent SSL;
  - Live integration with 4 frozen Wave 3F peer modules (`W3F-A1`, `W3F-A2`, `W3F-B1`, `W3F-B2`),
    pre-forward Blackwell PT `2.14+cu130` FP32/SDP ordering (`#1295`/`#1296`), pre-JSON MPS
    finiteness preservation (`P1-T10-05`), `12` integrity-gate tamper kills, all `5/5` standalone
    families (`F1..F5`) paired `BEFORE` vs `AFTER`, and `4` deterministic `Hypothesis` suites!
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

RUNNER_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts/run_wave3f_5family_predictive_breakthrough_campaign.py"
)

w3f = importlib.import_module("scripts.run_wave3f_5family_predictive_breakthrough_campaign")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dev_panel_fixture(
    *,
    n_sessions: int = 5,
    n_assets: int = 10,
    include_h0_empty_fp_matured: bool = True,
    seed: int = 777,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray]]]:
    """Deterministic RAW `H_O2O` DEV panel fixture for exact batch-vs-stream testing."""
    rng = np.random.default_rng(seed)
    base_day = w3f.MODE_A_DEV_START_DAY + 20
    sessions: list[dict[str, Any]] = []
    preds: list[np.ndarray] = []
    q9s: list[np.ndarray] = []
    fps: list[dict[str, np.ndarray]] = []
    z_grid = np.array([-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33], dtype=np.float64)

    for t in range(n_sessions):
        cur_d = base_day + 3 * t
        is_h0_empty = include_h0_empty_fp_matured and (t == n_sessions - 1)
        mat_h0 = cur_d + (2000 if is_h0_empty else 2)
        mat_fp = cur_d + 2

        y_raw = rng.normal(0.0, 0.022, size=(n_assets,)).astype(np.float64)
        pred_raw = (0.30 * y_raw + rng.normal(0.0, 0.010, size=(n_assets,))).astype(np.float64)
        sig = rng.uniform(0.012, 0.035, size=(n_assets,)).astype(np.float64)
        q9 = pred_raw[:, None] + sig[:, None] * z_grid[None, :]

        elig = np.ones((n_assets,), dtype=bool)
        if n_assets >= 6:
            elig[-1] = False
        vh0 = elig.copy()
        if n_assets >= 6:
            vh0[-2] = False
        y_h4 = np.zeros((n_assets, 4), dtype=np.float64)
        v_h4 = np.zeros((n_assets, 4), dtype=bool)
        y_h4[:, 0] = y_raw
        v_h4[:, 0] = vh0
        mat_days_h4 = np.full((n_assets, 4), mat_h0, dtype=np.int64)

        # Strict simplex FP probabilities (sum == 1.0) + mixed uncensored/ambiguous/censored labels
        raw_p = rng.uniform(0.05, 0.30, size=(n_assets, 5)).astype(np.float64)
        raw_p = raw_p / np.sum(raw_p, axis=1, keepdims=True)
        pu = raw_p[:, 0:2]
        pd = raw_p[:, 2:4]
        ps = raw_p[:, 4]
        outcomes = np.array(
            [0, 1, 2, 3, 4, 0, 1, 2, 0, 2][:n_assets]
            if n_assets <= 10
            else rng.integers(0, 5, size=(n_assets,)),
            dtype=np.int64,
        )
        hit_steps = np.where((outcomes == 1) | (outcomes == 2), (np.arange(n_assets) % 2), -1)
        fp_valid = elig.copy()

        sess: dict[str, Any] = {
            "day_int": int(cur_d),
            "asset_ids": np.arange(1, n_assets + 1, dtype=np.int64),
            "fm8_partition_ids": np.full((n_assets,), 17, dtype=np.int64),
            "active_mask": elig,
            "valid_mask": elig,
            "y_h4": y_h4,
            "valid_h4": v_h4,
            "mat_days_h4": mat_days_h4,
            "maturity_day": int(mat_h0),
            "fp_mat_day": int(mat_fp),
            "fp_outcome": outcomes,
            "fp_hit_step": hit_steps.astype(np.int64),
            "fp_valid": fp_valid,
            "realized_vol": sig.astype(np.float32),
            "dds_sigma": sig.astype(np.float32),
        }
        sessions.append(sess)
        preds.append(pred_raw)
        q9s.append(q9)
        fps.append({"p_up_steps": pu, "p_down_steps": pd, "p_surv_terminal": ps})
    return sessions, preds, q9s, fps


def _make_clean_integrity_run(cfg: w3f.Wave3FCampaignConfig, family: str = "F1") -> dict[str, Any]:
    """Build a synthetic structurally valid Wave 3F run record for integrity tamper testing."""
    sha = "a" * 64
    q_m, c_m, v0_m = 0.0002, 0.0001, 0.0009
    mse_b = v0_m - 2.0 * c_m + q_m
    mse_a = v0_m - 2.0 * (c_m * 1.2) + q_m

    def _arm(label: str, en: bool, mse_v: float, c_v: float) -> dict[str, Any]:
        return {
            "family": family,
            "seed": int(cfg.seeds[0]),
            "arm": label,
            "wave3f_enabled": en,
            "optimizer_receipt": {
                "bijection_ok": True,
                "as6_08_ok": True,
                "disjoint_a_b_fp_ok": True,
                "use_wsd_bema_tail": False,
                "muon_lr_scale_eff": 3.0,
            },
            "training_receipt": {
                "total_active_sessions": 8,
                "total_backward_calls": 8,
                "total_optimizer_steps": 4,
                "f5_tabm_train_steps": 8 if (family == "F5" and en) else 0,
                "f5_tabm_dev_steps": 5 if (family == "F5" and en) else 0,
            },
            "epoch_trace": [
                {
                    "epoch": ep,
                    "train_active_sessions": 4,
                    "train_backward_calls": 4,
                    "train_optimizer_steps": 2,
                    "train_loss_a": 0.5,
                    "train_loss_b": 0.2,
                    "train_loss_fp": 0.8,
                }
                for ep in range(1, int(cfg.epochs) + 1)
            ],
            "oos_metrics": {
                "n_dev_obs": 50,
                "n_dev_sessions": 5,
                "eval_panel_sha256": sha,
                "streaming_dev_scoring_used": True,
                "oos_mse": mse_v,
                "oos_rank_ic": 0.04,
                "oos_r2": 1.0 - mse_v / v0_m,
                "oos_brier3": 0.60,
                "oos_crps": 0.012 if en else 0.014,
                "oos_fp_nll": 0.90,
                "oos_sr": 0.8,
                "moment_q_mean": q_m,
                "moment_c_mean": c_v,
                "moment_v0_mean": v0_m,
                "rms_pred": math.sqrt(q_m),
                "rms_y": math.sqrt(v0_m),
                "pearson_rho": 0.10,
                "tail_var05_rate": 0.05,
                "tail_picp90_rate": 0.90,
            },
            "profiler_summary": {"anomalies": []},
        }

    b_arm = _arm("before_baseline", False, mse_b, c_m)
    a_arm = _arm("after_wave3f", True, mse_a, c_m * 1.2)
    b_o, a_o = b_arm["oos_metrics"], a_arm["oos_metrics"]
    return {
        "family": family,
        "seed": int(cfg.seeds[0]),
        "zero_ulp_off_receipt": {
            "zero_ulp_off_verified": True,
            "wave3f_off_zero_ulp_verified": True,
        },
        "before_baseline": b_arm,
        "after_wave3f": a_arm,
        "paired_delta_after_minus_before": {
            "delta_oos_mse": a_o["oos_mse"] - b_o["oos_mse"],
            "delta_oos_mse_pct": 100.0 * (a_o["oos_mse"] - b_o["oos_mse"]) / b_o["oos_mse"],
            "delta_oos_rank_ic": a_o["oos_rank_ic"] - b_o["oos_rank_ic"],
            "delta_oos_r2": a_o["oos_r2"] - b_o["oos_r2"],
            "delta_oos_brier3": a_o["oos_brier3"] - b_o["oos_brier3"],
            "delta_oos_crps": a_o["oos_crps"] - b_o["oos_crps"],
            "delta_oos_sr": a_o["oos_sr"] - b_o["oos_sr"],
        },
    }


# ---------------------------------------------------------------------------
# Tests 1..12: Structural, Contract, Numerical, Peer Integration & Tamper Gates
# ---------------------------------------------------------------------------


def test_01_ast_hygiene_zero_train_syncs_and_pure_stdlib_dry_run_all_profiles() -> None:
    """Prove `0` bare asserts, `0` top-level torch/numpy, `0` TRAIN syncs, `<=45 MiB` dry-run."""
    src = RUNNER_PATH.read_text(encoding="utf-8")
    assert not src.startswith("\ufeff"), "UTF-8 BOM forbidden"
    tree = ast.parse(src)

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts found in production runner: {bare_asserts}"

    top_heavy: list[tuple[int, str]] = []
    for n in tree.body:
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in ("torch", "numpy", "scipy", "pandas", "pyarrow"):
                    top_heavy.append((n.lineno, a.name))
        elif (
            isinstance(n, ast.ImportFrom)
            and n.module
            and n.module.split(".")[0] in ("torch", "numpy", "scipy", "pandas", "pyarrow")
        ):
            top_heavy.append((n.lineno, n.module))
    assert top_heavy == [], f"Heavy top-level imports break pure-stdlib --dry-run: {top_heavy}"

    # Verify ZERO `.item()`/`.cpu()`/`.numpy()`/`.tolist()` inside the per-session TRAIN loop!
    train_syncs: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_single_family_arm_wave3f":
            for sub in ast.walk(node):
                if isinstance(sub, ast.With):
                    is_train_span = any(
                        isinstance(it.context_expr, ast.Call)
                        and isinstance(it.context_expr.func, ast.Attribute)
                        and it.context_expr.func.attr == "span"
                        and it.context_expr.args
                        and "train_epoch_" in ast.unparse(it.context_expr.args[0])
                        for it in sub.items
                    )
                    if is_train_span:
                        for call in ast.walk(sub):
                            if (
                                isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Attribute)
                                and call.func.attr in ("item", "cpu", "numpy", "tolist")
                            ):
                                train_syncs.append((call.lineno, call.func.attr))
    assert train_syncs == [], f"Host syncs found inside TRAIN per-session loop: {train_syncs}"

    # Pure-stdlib `--dry-run` subprocess across all 3 Dual-Blackwell hardware profiles
    for prof in ("rtx5050_8g", "g4_pro6000_96g", "g4_2x_pro6000_192g"):
        res = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                str(RUNNER_PATH),
                "--dry-run",
                "--hardware-profile",
                prof,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads(res.stdout)
        assert manifest["dry_run"] is True
        assert manifest["hardware_profile"] == prof
        assert manifest["use_wsd_bema_tail"] is False
        assert manifest["seals"]["torch_imported_in_dry_run"] is False
        assert manifest["seals"]["numpy_imported_in_dry_run"] is False
        assert manifest["seals"]["streaming_dev_scoring_enforced"] is True
        assert float(manifest["peak_rss_mib"]) <= 45.0
        pins = manifest["pins"]
        assert pins["upstream_pins_verified"] == pins["upstream_pins_total"] == 9
        assert pins["peer_modules_present"] == pins["peer_modules_total"] == 4
        for fam, rates in manifest["as6_08_family_rates"].items():
            assert math.isclose(
                rates["lr_wd_product"], rates["muon_lr_wd_product"], rel_tol=1e-12
            ), f"AS6-08 breach in dry-run for {fam}"


def test_02_fail_closed_config_seals_tier_bc_bans_and_pin_tamper() -> None:
    """Verify hard Wave 3F config seals, Tier-B/C/Mode-B bans, and pin tamper rejection."""
    with pytest.raises(w3f.Wave3FSealError, match="WSD_BEMA_TAIL_FORBIDDEN"):
        w3f.Wave3FCampaignConfig(use_wsd_bema_tail=True)

    with pytest.raises(w3f.Wave3FSealError, match="MUON_LR_SCALE_EXCEEDS_WAVE3F_CAP"):
        w3f.Wave3FCampaignConfig(muon_lr_scale=10.0)

    with pytest.raises(w3f.Wave3FSealError, match="ILLEGAL_STANDALONE_FAMILY_419"):
        w3f.Wave3FCampaignConfig(families=("F6",))

    with pytest.raises(w3f.Wave3FSealError, match="DUPLICATE_FAMILY_IN_CAMPAIGN"):
        w3f.Wave3FCampaignConfig(families=("F1", "F1"))

    with pytest.raises(w3f.Wave3FSealError, match="INVALID_LP_EPOCHS"):
        w3f.Wave3FCampaignConfig(epochs=2, lp_epochs=3)

    banned_samples = [
        "finra_cnms_symbol_daily.parquet",
        "us_2000_2023_rescued_fp32.parquet",
        "intraday_10tf_v2_panel",
        "scaler_train.json",
        "mode_b_2024",
        "%6d%6f%64%65%5f%62",
        "../secret_eval",
        "amex_panel",
        "v14_fund_compact",
        "quantmind_v15_dual_mask_csr_us",
        "eval_holdout_us.parquet",
        "preds_eval_F1.parquet",
        "omni_5fam_panel.parquet",
    ]
    for bad in banned_samples:
        with pytest.raises(w3f.Wave3FSealError):
            w3f.validate_wave3f_source_names((bad,))

    assert w3f.validate_wave3f_source_names(("sealed_v15_mode_a_us",)) == ("sealed_v15_mode_a_us",)

    with pytest.raises(w3f.Wave3FSealError, match="PINNED_ARTIFACT_SHA256_MISMATCH"):
        w3f.verify_pinned_artifact("run_wave3d_5family_mastery_campaign.py", "0" * 64)

    # Reserve-spanning maturity and mat_day < origin_day fail closed (`#1404`)
    with pytest.raises(w3f.Wave3FSealError, match="RESERVE_SPANNING_MATURITY"):
        w3f._assert_no_reserve_spanning_maturity(13148, 14610, label="test_span")
    with pytest.raises(w3f.Wave3FSealError, match="CAUSALITY_VIOLATION_MAT_LT_ORIGIN"):
        w3f._assert_no_reserve_spanning_maturity(16000, 15990, label="test_rev")


def test_03_streaming_oos_accumulator_exact_batch_parity_and_h0_empty_fp_matured() -> None:
    """Prove `<1e-13` metric parity & bit-exact `eval_panel_sha256` vs frozen Wave 3D evaluator."""
    w3d = w3f._load_frozen_wave3d_runner()
    sessions, preds, q9s, fps = _make_dev_panel_fixture(
        n_sessions=5, n_assets=10, include_h0_empty_fp_matured=True, seed=101
    )
    dev_cutoff = max(int(s["day_int"]) for s in sessions) + 5
    s_train = 0.02

    ref = w3d.evaluate_oos_validation_metrics_fp64(
        sessions,
        preds,
        q9s,
        s_train=s_train,
        dev_cutoff_day=dev_cutoff,
        cost_bps_one_way=5.0,
        fp_p_up_steps=[f["p_up_steps"] for f in fps],
        fp_p_down_steps=[f["p_down_steps"] for f in fps],
        fp_p_surv=[f["p_surv_terminal"] for f in fps],
    )

    acc = w3f.StreamingOOSValidationAccumulatorFP64(
        s_train=s_train, dev_cutoff_day=dev_cutoff, cost_bps_one_way=5.0
    )
    for i, s in enumerate(sessions):
        acc.update_session(
            s,
            pred_raw_1d=preds[i],
            q9_raw_2d=q9s[i],
            fp_p_up_2d=fps[i]["p_up_steps"],
            fp_p_down_2d=fps[i]["p_down_steps"],
            fp_p_surv_1d=fps[i]["p_surv_terminal"],
            session_idx=i,
        )
    got = acc.finalize()

    assert got["eval_panel_sha256"] == ref["eval_panel_sha256"]
    assert got["n_dev_obs"] == ref["n_dev_obs"]
    assert got["n_dev_sessions"] == ref["n_dev_sessions"] == 4
    assert got["fp_n_nll_obs"] > got["n_dev_obs"]  # H0-empty 5th session STILL scored FP!
    for key in (
        "oos_mse",
        "oos_rank_ic",
        "oos_icir",
        "oos_r2",
        "oos_brier3",
        "oos_crps",
        "oos_fp_nll",
        "oos_sr",
    ):
        assert math.isclose(float(got[key]), float(ref[key]), rel_tol=1e-12, abs_tol=1e-13), (
            f"Parity breach on {key}: got={got[key]} ref={ref[key]}"
        )

    # Exact Murphy moment identity + tail & Manski ECE-DOWN bounds + daily series
    assert got["moment_identity_err"] < 1e-14
    assert 0.0 <= got["fp_ece_down_lo"] <= got["fp_ece_down_hi"] <= 1.0
    assert got["tail_fz0_mean"] is not None and math.isfinite(got["tail_fz0_mean"])
    assert got["tail_acerbi_szekely_z2"] is not None
    assert (
        len(got["daily_q_series"]) == len(got["daily_c_series"]) == len(got["daily_v0_series"]) == 4
    )

    # `3F-K09`: Non-finite eligible prediction fails closed
    bad_pred = preds[0].copy()
    bad_pred[0] = float("nan")
    acc_bad = w3f.StreamingOOSValidationAccumulatorFP64(s_train=s_train, dev_cutoff_day=dev_cutoff)
    with pytest.raises(w3f.Wave3FSealError, match="NON_FINITE_ELIGIBLE_PREDICTION"):
        acc_bad.update_session(sessions[0], pred_raw_1d=bad_pred, q9_raw_2d=q9s[0])


def test_04_paired_delta_multilag_dm_hac_holm_and_anti_cheating_gates() -> None:
    """Verify multi-lag NW-HAC DM, Holm-Bonferroni, `3F-K01/K02` triviality & `3F-K07` tail kill."""
    b_m = {
        "eval_panel_sha256": "b" * 64,
        "oos_mse": 0.0010,
        "oos_rank_ic": 0.02,
        "oos_r2": 0.0,
        "oos_brier3": 0.65,
        "oos_crps": 0.015,
        "oos_fp_nll": 0.95,
        "oos_sr": 0.2,
        "rms_pred": 0.015,
        "rms_y": 0.031,
        "pearson_rho": 0.03,
        "amplitude_ratio_vs_bayes": 1.0,
        "tail_var05_rate": 0.05,
        "tail_picp90_rate": 0.90,
        "daily_n_obs_series": [50] * 12,
        "daily_mse_series": [0.0010 + 1e-5 * ((-1) ** i) for i in range(12)],
        "daily_crps_series": [0.0150 + 2e-4 * ((-1) ** i) for i in range(12)],
    }
    a_good = copy.deepcopy(b_m)
    a_good["oos_mse"] = 0.00085
    a_good["oos_crps"] = 0.0135
    a_good["daily_mse_series"] = [
        v - 0.00015 + 1.5e-5 * ((i % 3) - 1) for i, v in enumerate(b_m["daily_mse_series"])
    ]
    a_good["daily_crps_series"] = [
        v - 0.0015 + 1.5e-4 * ((i % 3) - 1) for i, v in enumerate(b_m["daily_crps_series"])
    ]

    d_good = w3f.compute_paired_wave3f_before_after_delta(b_m, a_good)
    assert set(d_good["dm_hac_mse_by_lag"].keys()) == {"lag_2", "lag_5", "lag_10", "lag_21"}
    assert d_good["anti_triviality_non_zero_pred_ok"] is True
    assert d_good["tail_non_collapse_ok"] is True
    assert d_good["wave3f_strict_breakthrough_win"] is True
    for lag_k in ("lag_2", "lag_5", "lag_10", "lag_21"):
        assert d_good["dm_hac_mse_by_lag"][lag_k] is not None
        assert d_good["dm_hac_mse_by_lag"][lag_k] < -5.0

    # Zero-variance identical daily series returns None cleanly (no div-by-zero / fake inf)
    d_eq = w3f.compute_paired_wave3f_before_after_delta(b_m, b_m)
    assert d_eq["dm_hac_mse_by_lag"]["lag_5"] is None

    # `3F-K01/K02`: Zero-collapsing predictor claiming lower MSE MUST be killed!
    a_zero = copy.deepcopy(a_good)
    a_zero["rms_pred"] = 0.0
    a_zero["pearson_rho"] = 0.0
    d_zero = w3f.compute_paired_wave3f_before_after_delta(b_m, a_zero)
    assert d_zero["anti_triviality_non_zero_pred_ok"] is False
    assert d_zero["wave3f_strict_breakthrough_win"] is False

    # `3F-K07`: Collapsed tails MUST be killed!
    a_tail_bad = copy.deepcopy(a_good)
    a_tail_bad["tail_var05_rate"] = 0.25
    a_tail_bad["tail_picp90_rate"] = 0.45
    d_tail = w3f.compute_paired_wave3f_before_after_delta(b_m, a_tail_bad)
    assert d_tail["tail_non_collapse_ok"] is False
    assert d_tail["wave3f_strict_breakthrough_win"] is False

    # Holm-Bonferroni exact step-down check
    adj = w3f.compute_holm_bonferroni_pvalues_fp64({"F1": 0.01, "F2": 0.04, "F3": 0.03, "F4": None})
    assert math.isclose(adj["F1"], 0.03, rel_tol=1e-12)
    assert math.isclose(adj["F3"], 0.06, rel_tol=1e-12)
    assert math.isclose(adj["F2"], 0.06, rel_tol=1e-12)
    assert adj["F4"] is None


def test_05_standardized_gasthaus_crps_zero_xor_and_pl_mean_coherence() -> None:
    """Prove `3F-K11`: `mu_emitted_raw.grad is None` (`0-XOR`) & exact `E_PL[q_raw] == mu`."""
    torch.manual_seed(42)
    n = 32
    mu_raw = torch.randn(n, dtype=torch.float32, requires_grad=True)
    sigma_b = torch.full((n,), 1.0, dtype=torch.float32, requires_grad=True)
    z_base = (
        torch.tensor([-2.2, -1.6, -1.2, -0.6, 0.0, 0.6, 1.2, 1.6, 2.2], dtype=torch.float32)
        .view(1, 9)
        .repeat(n, 1)
    )
    z_cent = (z_base + 0.05 * torch.randn_like(z_base)).detach().requires_grad_(True)
    y_raw = 0.02 * torch.randn(n, dtype=torch.float32)
    sig_scale = torch.full((n,), 0.02, dtype=torch.float32)
    valid = torch.ones(n, dtype=torch.bool)
    w_pl = torch.tensor(w3f.PL_MEAN_WEIGHTS_9, dtype=torch.float64)
    taus = torch.tensor(w3f.QUANTILE_LEVELS_9, dtype=torch.float32)

    loss_b, q_raw = w3f._compute_standardized_gasthaus_crps_loss_torch(
        mu_emitted_raw=mu_raw,
        sigma_b_raw=sigma_b,
        z_cent_b=z_cent,
        y_raw=y_raw,
        sigma_scale=sig_scale,
        valid_mask=valid,
        crps_peer=None,
        w_pl_dev=w_pl,
        taus_dev=taus,
        torch_mod=torch,
    )
    loss_b.backward()

    assert mu_raw.grad is None, "3F-K11 0-XOR BREACH: Channel-B CRPS leaked gradient into mu!"
    assert sigma_b.grad is not None and torch.isfinite(sigma_b.grad).all()
    assert z_cent.grad is not None and torch.isfinite(z_cent.grad).all()
    assert float(sigma_b.grad.abs().sum().item()) > 0.0

    # Exact `E_PL[q_raw] == mu_raw` coherence
    mean_q = (q_raw.detach().to(torch.float64) * w_pl.view(1, 9)).sum(dim=-1)
    max_err = float((mean_q - mu_raw.detach().to(torch.float64)).abs().max().item())
    assert max_err < 1e-6, f"Location coherence drift: {max_err}"


def test_06_decoupled_3_optimizer_as6_08_f4_router_f5_tabm_w1_and_ema_restore() -> None:
    """Verify disjoint `(opt_a, opt_b, opt_fp)`, `AS6-08`, `F4` 0.5x router, `F5` w1 off Muon."""
    w3d = w3f._load_frozen_wave3d_runner()
    dev = torch.device("cpu")
    enr_meta = {"channel_a_dim": 15, "channel_b_dim": 12, "titans_table_cap": 32768}
    fm8 = (17,)

    for fam in ("F1", "F4", "F5"):
        cfg = w3f.Wave3FCampaignConfig(
            families=(fam,),
            optimizer="sf_muon_pe_k5",
            breadth=16,
            hidden_dim=32,
            override_hidden_dim=True,
            use_autosize=False,
            data_source="synthetic",
        )
        b = w3d._build_base_family_bundle_for_wave3d(
            fam,
            seed=42,
            cfg=cfg.to_wave3d_compat_config(),
            device=dev,
            enrichment_meta=enr_meta,
            active_fm8_codes=fm8,
            wave3d_enabled=True,
            hidden_dim_override=32,
            attach_wave3d=True,
        )
        w3f_h = w3f._attach_wave3f_standalone_upgrade(
            b["model"],
            fam,
            cfg=cfg,
            w3d_handle=b["w3d_handle"],
            active_fm8_codes=fm8,
            device=dev,
            enabled=True,
            hidden_dim=32,
            ch_a_dim=15,
        )
        try:
            ob = w3f.build_wave3f_decoupled_optimizers(
                b["model"],
                b["decoupled_head"],
                b["fp_head_b"],
                family=fam,
                cfg=cfg,
                w3d_handle=b["w3d_handle"],
                w3f_family_handle=w3f_h,
                arm_wave3f_enabled=True,
                torch_mod=torch,
            )
            rec = ob["receipt"]
            assert rec["bijection_ok"] is True
            assert rec["as6_08_ok"] is True
            assert rec["disjoint_a_b_fp_ok"] is True
            assert rec["use_wsd_bema_tail"] is False
            assert rec["muon_lr_scale_eff"] <= w3f.MAX_WAVE3F_MUON_LR_SCALE
            assert getattr(ob["opt_a"], "use_wsd_bema_tail", False) is False

            # Strict 3-way disjointness across live optimizer objects
            ids_a = {id(p) for g in ob["opt_a"].param_groups for p in g["params"]}
            ids_b = {id(p) for g in ob["opt_b"].param_groups for p in g["params"]}
            ids_fp = {id(p) for g in ob["opt_fp"].param_groups for p in g["params"]}
            assert ids_a.isdisjoint(ids_b)
            assert ids_a.isdisjoint(ids_fp)
            assert ids_b.isdisjoint(ids_fp)

            if fam == "F5":
                tabm_w1 = getattr(b["model"].w3d_f5_tabm_head, "w1", None)
                assert tabm_w1 is not None
                matched_g = [
                    g for g in ob["opt_a"].param_groups if any(p is tabm_w1 for p in g["params"])
                ]
                assert len(matched_g) == 1
                assert matched_g[0]["use_muon"] is False
                assert math.isclose(matched_g[0]["weight_decay"], 0.03, rel_tol=1e-9)
                # Also verify `3b` fallback enforces `tabm_w1` OFF Muon + WD=0.03 w/o peer handle
                ob_nopeer = w3f.build_wave3f_decoupled_optimizers(
                    b["model"],
                    b["decoupled_head"],
                    b["fp_head_b"],
                    family="F5",
                    cfg=cfg,
                    w3d_handle=b["w3d_handle"],
                    w3f_family_handle=None,
                    arm_wave3f_enabled=True,
                    torch_mod=torch,
                )
                matched_np = [
                    g
                    for g in ob_nopeer["opt_a"].param_groups
                    if any(p is tabm_w1 for p in g["params"])
                ]
                assert len(matched_np) == 1
                assert matched_np[0]["use_muon"] is False
                assert math.isclose(matched_np[0]["weight_decay"], 0.03, rel_tol=1e-9)

            if fam == "F4":
                hp4 = cfg.effective_family_hparams("F4")
                router_g = [
                    g
                    for g in ob["opt_a"].param_groups
                    if "router" in str(g.get("name", "")).lower()
                ]
                assert router_g, "Expected dedicated F4 router param group"
                for rg in router_g:
                    assert rg["use_muon"] is False
                    assert math.isclose(
                        rg["lr"], hp4["base_lr"] * hp4["router_lr_scale"], rel_tol=1e-9
                    )

            # Verify DecoupledParamEMA 0-ULP live backup/restore
            ema_b: w3f.DecoupledParamEMA = ob["ema_b"]
            assert ema_b.enabled is True
            snaps = [p.detach().clone() for p in ob["b_params"]]
            with torch.no_grad():
                for p in ob["b_params"]:
                    p.add_(0.25)
            ema_b.update()
            live_after = [p.detach().clone() for p in ob["b_params"]]
            ema_b.swap_in_ema()
            ema_b.restore_live()
            for p, ref_p in zip(ob["b_params"], live_after, strict=True):
                assert torch.equal(p, ref_p), "DecoupledParamEMA restore not bit-exact!"
            assert not torch.equal(ob["b_params"][0], snaps[0])
        finally:
            if w3f_h is not None:
                w3f_h.remove()
            if b["w3d_handle"] is not None:
                b["w3d_handle"].remove()


def test_07_warmup_cosine_grad_snr_jeffreys_prior_and_block_ssl() -> None:
    """Verify warmup+cosine, unbiased 2-microbatch grad SNR, TRAIN-only Jeffreys & block SSL."""
    # Warmup + cosine monotonicity
    m1 = w3f.compute_warmup_cosine_lr_mult(1, total_steps=100, warmup_steps=10, min_ratio=0.05)
    m10 = w3f.compute_warmup_cosine_lr_mult(10, total_steps=100, warmup_steps=10, min_ratio=0.05)
    m55 = w3f.compute_warmup_cosine_lr_mult(55, total_steps=100, warmup_steps=10, min_ratio=0.05)
    m100 = w3f.compute_warmup_cosine_lr_mult(100, total_steps=100, warmup_steps=10, min_ratio=0.05)
    assert math.isclose(m1, 0.1, rel_tol=1e-12)
    assert math.isclose(m10, 1.0, rel_tol=1e-12)
    assert 0.45 < m55 < 0.60
    assert math.isclose(m100, 0.05, rel_tol=1e-12)

    # Pre-clip unbiased 2-microbatch grad SNR: signal s=[1,0], noise +-n=[0,1] -> SNR = 1 / 1 = 1.0
    p_test = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    acc = w3f.PreClipMicrobatchGradSNRAccumulator({"head_a": [p_test]})
    p_test.grad = torch.tensor([1.0, 1.0], dtype=torch.float32)
    acc.record_pre_clip(torch)
    p_test.grad = torch.tensor([1.0, -1.0], dtype=torch.float32)
    acc.record_pre_clip(torch)
    s_snr = acc.summary()
    # g1=(1,1), g2=(1,-1) => <g1,g2>=0, 0.5*||g1-g2||^2=2 => SNR=0.0!
    assert math.isclose(s_snr["head_a"]["snr"], 0.0, abs_tol=1e-12)
    # Now signal=(2,0), noise=+-(0,1) => <g1,g2>=4-1=3, 0.5*||g1-g2||^2=2 => SNR=1.5
    acc2 = w3f.PreClipMicrobatchGradSNRAccumulator({"head_a": [p_test]})
    p_test.grad = torch.tensor([2.0, 1.0], dtype=torch.float32)
    acc2.record_pre_clip(torch)
    p_test.grad = torch.tensor([2.0, -1.0], dtype=torch.float32)
    acc2.record_pre_clip(torch)
    assert math.isclose(acc2.summary()["head_a"]["snr"], 1.5, rel_tol=1e-12)

    # TRAIN-only Jeffreys FP prior: MUST ignore sessions maturing AFTER `train_cutoff_day`!
    train_cut = w3f.MODE_A_TRAIN_MAX_DAY - 10
    s_mat = {
        "day_int": train_cut - 5,
        "fp_mat_day": train_cut - 3,
        "fp_outcome": np.array([0, 1, 2, 0, 2, 1], dtype=np.int64),
        "fp_hit_step": np.array([-1, 0, 0, -1, 1, 1], dtype=np.int64),
        "fp_valid": np.ones(6, dtype=bool),
        "active_mask": np.ones(6, dtype=bool),
    }
    s_unmat = {
        "day_int": train_cut - 1,
        "fp_mat_day": train_cut + 2,  # crosses cutoff -> MUST be ignored!
        "fp_outcome": np.array([2, 2, 2, 2, 2, 2], dtype=np.int64),
        "fp_hit_step": np.array([0, 0, 0, 0, 0, 0], dtype=np.int64),
        "fp_valid": np.ones(6, dtype=bool),
        "active_mask": np.ones(6, dtype=bool),
    }
    p_a = w3f.compute_train_only_jeffreys_fp_prior([s_mat], train_cutoff_day=train_cut)
    p_b = w3f.compute_train_only_jeffreys_fp_prior([s_mat, s_unmat], train_cutoff_day=train_cut)
    assert p_a is not None and p_b is not None
    assert np.array_equal(p_a["biases_fp64"], p_b["biases_fp64"]), (
        "Jeffreys prior leaked unmatured session!"
    )

    # Explicit Reserve-spanning maturity `(13148 -> 14610)` fail-closed kill (`M11`!)
    with pytest.raises(w3f.Wave3FSealError, match="RESERVE_SPANNING_MATURITY_FORBIDDEN"):
        w3f._assert_no_reserve_spanning_maturity(13148, 14610, label="test_span")
    s_span = {
        "day_int": 13148,
        "fp_mat_day": 14610,  # spans 2006-2009 Reserve -> MUST be excluded (0 rows ingested)!
        "fp_outcome": np.array([1, 2, 0, 1, 2, 0], dtype=np.int64),
        "fp_hit_step": np.array([0, 0, -1, 1, 1, -1], dtype=np.int64),
        "fp_valid": np.ones(6, dtype=bool),
        "active_mask": np.ones(6, dtype=bool),
    }
    assert w3f.compute_train_only_jeffreys_fp_prior([s_span], train_cutoff_day=train_cut) is None

    # Block-coherent SSL interleaving via frozen peer `wave3f_tier_a_signal_stack`
    sched_on, rec_on = w3f.build_block_coherent_ssl_schedule(160, accum_steps=8, enabled=True)
    _sched_off, rec_off = w3f.build_block_coherent_ssl_schedule(160, accum_steps=8, enabled=False)
    assert len(sched_on) == len(_sched_off) == 160
    assert sorted(idx for _, idx in sched_on) == list(range(160))
    assert float(rec_on["reset_rate"]) < 0.20
    assert float(rec_off["reset_rate"]) > 0.90


def test_08_live_tier_a_15_to_43_signal_enrichment_and_off_parity() -> None:
    """Exercise frozen peer `wave3f_tier_a_signal_stack.py` live (`15 -> 43` + `0-ULP` OFF)."""
    rng = np.random.default_rng(123)
    t_tr, t_dv, n_a = 260, 6, 8
    base_d = w3f.MODE_A_TRAIN_MAX_DAY - 300
    px_base = np.full((n_a,), 100.0, dtype=np.float64)

    def _mk_sess(t: int, day_v: int) -> dict[str, Any]:
        nonlocal px_base
        r_o = rng.normal(0.0, 0.01, size=(n_a,))
        op = px_base * np.exp(r_o)
        cl = op * np.exp(rng.normal(0.0, 0.015, size=(n_a,)))
        hi = np.maximum(op, cl) * (1.0 + rng.uniform(0.001, 0.01, size=(n_a,)))
        lo = np.minimum(op, cl) * (1.0 - rng.uniform(0.001, 0.01, size=(n_a,)))
        px_base = cl
        return {
            "day_int": day_v,
            "prices": torch.as_tensor(np.stack([op, hi, lo, cl], axis=-1), dtype=torch.float32),
            "open_adj": op,
            "high_adj": hi,
            "low_adj": lo,
            "close_adj": cl,
            "dollar_vol_raw": rng.uniform(1e6, 5e7, size=(n_a,)).astype(np.float64),
            "active_mask": torch.ones(n_a, dtype=torch.bool),
            "fm8_partition_ids": torch.tensor(
                [17 if (t % 3 != 0 or j != n_a - 1) else -1 for j in range(n_a)],
                dtype=torch.int64,
            ),
            "sym_channel_a_15": torch.randn(n_a, 15, dtype=torch.float32),
            "channel_b_features": torch.randn(n_a, 12, dtype=torch.float32),
        }

    splits = {
        "train": [_mk_sess(i, base_d + i) for i in range(t_tr)],
        "dev": [_mk_sess(t_tr + j, w3f.MODE_A_DEV_START_DAY + 5 + j) for j in range(t_dv)],
    }
    cfg = w3f.Wave3FCampaignConfig(data_source="synthetic", breadth=n_a)
    meta_in = {"channel_a_dim": 15, "channel_b_dim": 12}

    sp_off, meta_off, rec_off = w3f._enrich_splits_wave3f_tier_a(
        splits, meta_in, cfg=cfg, enabled=False
    )
    assert rec_off["tier_a_applied"] is False
    assert meta_off["channel_a_dim"] == 15
    assert meta_off["channel_b_dim"] == 12
    assert sp_off is splits

    sp_on, meta_on, rec_on = w3f._enrich_splits_wave3f_tier_a(
        splits, meta_in, cfg=cfg, enabled=True
    )
    assert rec_on["tier_a_applied"] is True
    assert rec_on["train_cutoff_day"] == int(splits["train"][-1]["day_int"])
    assert rec_on["market_1m_5_wired_to_channel_b"] is True
    assert meta_on["channel_a_dim"] == 43
    assert meta_on["channel_b_dim"] == 17
    assert tuple(sp_on["train"][0]["channel_a_features"].shape) == (n_a, 43)
    assert tuple(sp_on["train"][0]["sym_channel_a_15"].shape) == (n_a, 43)
    assert tuple(sp_on["train"][0]["channel_b_features"].shape) == (n_a, 17)
    assert tuple(sp_on["dev"][-1]["wave3f_market_1m_5"].shape) == (5,)
    assert torch.isfinite(sp_on["dev"][-1]["channel_a_features"]).all()
    assert torch.isfinite(sp_on["dev"][-1]["channel_b_features"]).all()

    # True cross-FM8 code mutation on the same slot (17 -> 35) MUST still fail closed
    splits_bad = {
        "train": [dict(s) for s in splits["train"]],
        "dev": [dict(s) for s in splits["dev"]],
    }
    bad_f = splits_bad["train"][10]["fm8_partition_ids"].clone()
    bad_f[0] = 35
    splits_bad["train"][10]["fm8_partition_ids"] = bad_f
    _, _, rec_bad = w3f._enrich_splits_wave3f_tier_a(splits_bad, meta_in, cfg=cfg, enabled=True)
    assert rec_bad["tier_a_applied"] is False
    assert "non_static_fm8_partition_across_time" in str(rec_bad.get("reason", ""))


def test_09_pre_forward_blackwell_fp32_lock_ordering_and_mps_pre_json_finiteness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prove `#1295`/`#1296` pre-forward FP32/SDP lock ordering AND `P1-T10-05` MPS pre-JSON NaN."""
    w3d = w3f._load_frozen_wave3d_runner()
    cfg = w3f.Wave3FCampaignConfig(
        families=("F1",),
        seeds=(42,),
        epochs=2,
        lp_epochs=1,
        breadth=8,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=4,
        max_dev_sessions=3,
    )

    # Part A: Prove `enforce_wave3d_strict_fp32_and_sdp_policy` runs BEFORE `verify_wave3d_zero_ulp`
    call_log: list[str] = []
    orig_enforce = w3d.enforce_wave3d_strict_fp32_and_sdp_policy
    orig_verify = w3d.verify_wave3d_zero_ulp_off_invariance

    def _spy_enforce(*args: Any, **kwargs: Any) -> dict[str, Any]:
        call_log.append("enforce_fp32_sdp")
        return orig_enforce(*args, **kwargs)

    def _spy_verify(*args: Any, **kwargs: Any) -> dict[str, Any]:
        call_log.append("verify_w3d_0ulp")
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(w3d, "enforce_wave3d_strict_fp32_and_sdp_policy", _spy_enforce)
    monkeypatch.setattr(w3d, "verify_wave3d_zero_ulp_off_invariance", _spy_verify)
    splits, meta = w3d.load_mode_a_splits_for_wave3d(cfg.to_wave3d_compat_config())
    z_rec = w3f.verify_wave3f_zero_ulp_off_invariance(
        "F1",
        splits["train"][0],
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=w3d._extract_canonical_active_fm8_codes(splits["train"]),
        hidden_dim_override=16,
    )
    assert z_rec["wave3f_off_zero_ulp_verified"] is True
    assert z_rec["wave3f_attach_remove_zero_ulp_verified"] is True
    assert call_log.index("enforce_fp32_sdp") < call_log.index("verify_w3d_0ulp")

    # Part B: Prove `_mps_worker_entrypoint_v3f` locks FP32/SDP pre-load AND preserves NaN pre-JSON
    mps_log: list[str] = []
    orig_load = w3d.load_mode_a_splits_for_wave3d

    def _spy_mps_enforce(*args: Any, **kwargs: Any) -> dict[str, Any]:
        mps_log.append("mps_enforce_fp32_sdp")
        return orig_enforce(*args, **kwargs)

    def _spy_mps_load(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        mps_log.append("mps_load_splits")
        return orig_load(*args, **kwargs)

    def _fake_pair_nan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        clean = _make_clean_integrity_run(cfg, family="F1")
        # Inject NaN in a nested non-required scalar so ONLY `_find_non_finite_scalars_pre_json`
        # catches it before RFC-8259 JSON serialization (`P1-T10-05`!)
        clean["after_wave3f"]["training_receipt"]["pre_json_probe_nan"] = float("nan")
        return clean

    monkeypatch.setattr(w3d, "enforce_wave3d_strict_fp32_and_sdp_policy", _spy_mps_enforce)
    monkeypatch.setattr(w3d, "load_mode_a_splits_for_wave3d", _spy_mps_load)
    monkeypatch.setattr(w3f, "_run_wave3f_family_seed_pair", _fake_pair_nan)

    out_json_p = tmp_path / "mps_worker_f1.json"
    ret_path = w3f._mps_worker_entrypoint_v3f(
        {
            "cfg": cfg,
            "family": "F1",
            "mps_pct": 100,
            "device_str": "cpu",
            "out_file": str(out_json_p),
        }
    )
    assert mps_log.index("mps_enforce_fp32_sdp") < mps_log.index("mps_load_splits")
    parsed_obj = json.loads(Path(ret_path).read_text(encoding="utf-8"))
    runs_p = parsed_obj["runs"]
    assert runs_p[0]["after_wave3f"]["training_receipt"]["pre_json_probe_nan"] is None
    assert any(
        "PRE_JSON_NON_FINITE_METRIC" in m for m in runs_p[0]["worker_pre_json_integrity_failures"]
    )
    parent_fails = w3f.evaluate_wave3f_campaign_integrity_failures(cfg, runs_p)
    assert parent_fails, "Parent integrity gate MUST catch worker pre-JSON NaN!"


def test_10_integrity_gate_exhaustive_12_tamper_kills() -> None:
    """Prove `evaluate_wave3f_campaign_integrity_failures` kills ALL 12 distinct tamper vectors."""
    cfg_f1 = w3f.Wave3FCampaignConfig(
        families=("F1",), seeds=(42,), epochs=2, data_source="synthetic"
    )
    base = _make_clean_integrity_run(cfg_f1, family="F1")
    assert w3f.evaluate_wave3f_campaign_integrity_failures(cfg_f1, [base]) == []

    def _tamper(
        mut_fn: Any, cfg_use: w3f.Wave3FCampaignConfig = cfg_f1, fam: str = "F1"
    ) -> list[str]:
        r = _make_clean_integrity_run(cfg_use, family=fam)
        mut_fn(r)
        return w3f.evaluate_wave3f_campaign_integrity_failures(cfg_use, [r])

    assert _tamper(
        lambda r: r["after_wave3f"]["optimizer_receipt"].__setitem__("use_wsd_bema_tail", True)
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["optimizer_receipt"].__setitem__("muon_lr_scale_eff", 10.0)
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["optimizer_receipt"].__setitem__("disjoint_a_b_fp_ok", False)
    )
    assert _tamper(
        lambda r: r["zero_ulp_off_receipt"].__setitem__("wave3f_off_zero_ulp_verified", False)
    )
    assert _tamper(lambda r: r["after_wave3f"]["oos_metrics"].__setitem__("moment_q_mean", 0.5))
    assert _tamper(
        lambda r: r["after_wave3f"]["oos_metrics"].__setitem__("streaming_dev_scoring_used", False)
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["training_receipt"].__setitem__("total_optimizer_steps", 99)
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["oos_metrics"].__setitem__("eval_panel_sha256", "z" * 64)
    )
    assert _tamper(lambda r: r["after_wave3f"]["oos_metrics"].__setitem__("n_dev_obs", 49))
    assert _tamper(
        lambda r: r["paired_delta_after_minus_before"].__setitem__("delta_oos_mse_pct", 300.0)
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["profiler_summary"]["anomalies"].append(
            {"code": "VRAM_CAP_EXCEEDED", "severity": "CRITICAL"}
        )
    )
    cfg_f5 = w3f.Wave3FCampaignConfig(
        families=("F5",), seeds=(42,), epochs=2, data_source="synthetic"
    )
    assert _tamper(
        lambda r: r["after_wave3f"]["training_receipt"].__setitem__("f5_tabm_train_steps", 0),
        cfg_use=cfg_f5,
        fam="F5",
    )


def test_11_end_to_end_paired_f1_f5_with_sf_muon_pe_k5_and_all_4_frozen_peers(
    tmp_path: Path,
) -> None:
    """Full CPU paired BEFORE vs AFTER campaign on `F1` & `F5` with SF-Muon + all 4 peers."""
    cfg = w3f.Wave3FCampaignConfig(
        families=("F1", "F5"),
        seeds=(42,),
        epochs=2,
        lp_epochs=1,
        ssl_epochs=1,
        grad_accum_steps=2,
        optimizer="sf_muon_pe_k5",
        breadth=12,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=6,
        max_dev_sessions=5,
        mps_workers=1,
        verify_zero_ulp_off=True,
        out_dir=tmp_path,
    )
    rep = w3f.run_wave3f_mastery_campaign(cfg)
    assert rep["campaign_integrity_pass"] is True, rep["integrity_failures"]
    assert rep["integrity_failures"] == []
    assert rep["use_wsd_bema_tail"] is False
    assert len(rep["runs"]) == 2

    for r in rep["runs"]:
        assert r["zero_ulp_off_receipt"]["wave3f_off_zero_ulp_verified"] is True
        assert r["zero_ulp_off_receipt"]["wave3f_attach_remove_zero_ulp_verified"] is True
        tr_a = r["after_wave3f"]["training_receipt"]
        assert tr_a["w3f_core_peer_loaded"] is True
        assert tr_a["w3f_fam_upgrade_attached"] is True
        assert tr_a["vol_clock_active"] is True
        assert tr_a["crps_peer_active"] is True
        assert tr_a["mtl_aux_active"] is True
        assert tr_a["eb_cal_active"] is True
        assert tr_a["eb_cal_warmup_sessions"] > 0
        assert tr_a["fp_cal_active"] is True
        assert tr_a["ema_b_updates"] > 0
        assert r["after_wave3f"]["ssl_receipt"]["ssl_steps"] > 0
        assert r["after_wave3f"]["ssl_receipt"]["ssl_backward_calls"] > 0
        assert r["after_wave3f"]["ssl_receipt"]["ssl_optimizer_steps"] > 0
        assert math.isfinite(float(r["after_wave3f"]["ssl_receipt"]["ssl_mean_loss"]))
        assert r["after_wave3f"]["tier_a_enrichment_receipt"]["tier_a_applied"] is True
        assert r["after_wave3f"]["tier_a_enrichment_receipt"]["channel_a_dim"] == 43
        assert r["after_wave3f"]["jeffreys_fp_prior_used"] is True
        om_b = r["before_baseline"]["oos_metrics"]
        om_a = r["after_wave3f"]["oos_metrics"]
        assert om_b["eval_panel_sha256"] == om_a["eval_panel_sha256"]
        assert om_a["moment_identity_err"] < 1e-13
        if r["family"] == "F5":
            assert tr_a["f5_tabm_train_steps"] > 0
            assert tr_a["f5_tabm_dev_steps"] > 0

    # Verify atomic JSON + Markdown + SHA-256 sidecars written cleanly
    json_p = Path(rep["artifacts"]["report_json"])
    md_p = Path(rep["artifacts"]["report_md"])
    assert json_p.is_file() and md_p.is_file()
    sha_txt = json_p.with_suffix(".json.sha256").read_text(encoding="utf-8").strip().split()[0]
    assert sha_txt == hashlib.sha256(json_p.read_bytes()).hexdigest()


def test_12_end_to_end_paired_f2_f3_f4_standalone_isolation(tmp_path: Path) -> None:
    """Full CPU paired BEFORE vs AFTER campaign on `F2`, `F3`, `F4` completing 5/5 family proof."""
    cfg = w3f.Wave3FCampaignConfig(
        families=("F2", "F3", "F4"),
        seeds=(42,),
        epochs=2,
        lp_epochs=1,
        ssl_epochs=0,
        grad_accum_steps=2,
        optimizer="adamw",
        breadth=12,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=6,
        max_dev_sessions=5,
        mps_workers=1,
        verify_zero_ulp_off=True,
        out_dir=tmp_path,
    )
    rep = w3f.run_wave3f_mastery_campaign(cfg)
    assert rep["campaign_integrity_pass"] is True, rep["integrity_failures"]
    assert len(rep["runs"]) == 3
    for r in rep["runs"]:
        assert r["standalone_419_isolated"] is True
        assert r["zero_ulp_off_receipt"]["wave3f_off_zero_ulp_verified"] is True
        assert r["zero_ulp_off_receipt"]["wave3f_attach_remove_zero_ulp_verified"] is True
        tr_a = r["after_wave3f"]["training_receipt"]
        assert tr_a["w3f_core_peer_loaded"] is True
        assert tr_a["w3f_fam_upgrade_attached"] is True
        assert (
            r["before_baseline"]["oos_metrics"]["eval_panel_sha256"]
            == (r["after_wave3f"]["oos_metrics"]["eval_panel_sha256"])
        )


# ---------------------------------------------------------------------------
# Tests 13..16: Deterministic Hypothesis Property Verification
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=50, deadline=None)
@given(
    total=st.integers(min_value=2, max_value=400),
    warmup=st.integers(min_value=0, max_value=64),
    min_r=st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False),
    pvals=st.lists(
        st.one_of(
            st.none(),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=8,
    ),
)
def test_13_hypothesis_warmup_cosine_and_holm_bonferroni(
    total: int, warmup: int, min_r: float, pvals: list[float | None]
) -> None:
    """Property check on warmup+cosine LR schedule and Holm-Bonferroni monotonicity/bounds."""
    w_eff = min(warmup, total)
    prev = 0.0
    for s in range(1, w_eff + 1):
        m = w3f.compute_warmup_cosine_lr_mult(
            s, total_steps=total, warmup_steps=w_eff, min_ratio=min_r
        )
        assert 0.0 <= m <= 1.0 + 1e-12
        assert m >= prev - 1e-12
        prev = m
    if w_eff < total:
        prev_d = 1.0
        for s in (w_eff + 1, (w_eff + total) // 2, total):
            m = w3f.compute_warmup_cosine_lr_mult(
                s, total_steps=total, warmup_steps=w_eff, min_ratio=min_r
            )
            assert min_r - 1e-12 <= m <= 1.0 + 1e-12
            assert m <= prev_d + 1e-12
            prev_d = m

    p_map = {f"F{i}": p for i, p in enumerate(pvals)}
    adj = w3f.compute_holm_bonferroni_pvalues_fp64(p_map)
    for k, raw_p in p_map.items():
        if raw_p is None:
            assert adj[k] is None
        else:
            assert adj[k] is not None
            assert raw_p - 1e-12 <= adj[k] <= 1.0 + 1e-12


@settings(derandomize=True, max_examples=20, deadline=None)
@given(
    n_sess=st.integers(min_value=2, max_value=5),
    n_assets=st.integers(min_value=4, max_value=10),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_14_hypothesis_streaming_oos_exact_murphy_and_batch_parity(
    n_sess: int, n_assets: int, seed: int
) -> None:
    """Property check: StreamingOOSValidationAccumulatorFP64 == batch evaluator (<1e-12)."""
    w3d = w3f._load_frozen_wave3d_runner()
    sessions, preds, q9s, fps = _make_dev_panel_fixture(
        n_sessions=n_sess, n_assets=n_assets, include_h0_empty_fp_matured=False, seed=seed
    )
    dev_cut = max(int(s["day_int"]) for s in sessions) + 5
    ref = w3d.evaluate_oos_validation_metrics_fp64(
        sessions,
        preds,
        q9s,
        s_train=0.02,
        dev_cutoff_day=dev_cut,
        fp_p_up_steps=[f["p_up_steps"] for f in fps],
        fp_p_down_steps=[f["p_down_steps"] for f in fps],
        fp_p_surv=[f["p_surv_terminal"] for f in fps],
    )
    acc = w3f.StreamingOOSValidationAccumulatorFP64(s_train=0.02, dev_cutoff_day=dev_cut)
    for i, s in enumerate(sessions):
        acc.update_session(
            s,
            pred_raw_1d=preds[i],
            q9_raw_2d=q9s[i],
            fp_p_up_2d=fps[i]["p_up_steps"],
            fp_p_down_2d=fps[i]["p_down_steps"],
            fp_p_surv_1d=fps[i]["p_surv_terminal"],
            session_idx=i,
        )
    got = acc.finalize()
    assert got["eval_panel_sha256"] == ref["eval_panel_sha256"]
    assert got["moment_identity_err"] < 1e-13
    assert math.isclose(got["oos_mse"], ref["oos_mse"], rel_tol=1e-12, abs_tol=1e-13)
    assert math.isclose(got["oos_crps"], ref["oos_crps"], rel_tol=1e-12, abs_tol=1e-13)


@settings(derandomize=True, max_examples=40, deadline=None)
@given(
    n_train=st.integers(min_value=8, max_value=200),
    accum=st.integers(min_value=2, max_value=16),
)
def test_15_hypothesis_block_coherent_ssl_bijection_and_reset_bound(
    n_train: int, accum: int
) -> None:
    """Property check: exact bijection, chronological order per stream, reduced reset rate."""
    sched_on, rec_on = w3f.build_block_coherent_ssl_schedule(
        n_train, accum_steps=accum, enabled=True
    )
    _sched_off, rec_off = w3f.build_block_coherent_ssl_schedule(
        n_train, accum_steps=accum, enabled=False
    )
    assert len(sched_on) == n_train
    assert sorted(idx for _, idx in sched_on) == list(range(n_train))
    ds1_seq = [idx for tag, idx in sched_on if tag == "DS1"]
    ds2_seq = [idx for tag, idx in sched_on if tag == "DS2"]
    assert ds1_seq == sorted(ds1_seq)
    assert ds2_seq == sorted(ds2_seq)
    assert float(rec_on["reset_rate"]) <= float(rec_off["reset_rate"]) + 1e-12


@settings(derandomize=True, max_examples=35, deadline=None)
@given(
    g1=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    g2=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    scale=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_16_hypothesis_pre_clip_grad_snr_scale_invariance(
    g1: list[float], g2: list[float], scale: float
) -> None:
    """Property check: unbiased 2-microbatch grad SNR is strictly invariant to scalar rescaling."""
    k = min(len(g1), len(g2))
    v1 = torch.tensor(g1[:k], dtype=torch.float32)
    v2 = torch.tensor(g2[:k], dtype=torch.float32)
    if float((v1 - v2).pow(2).sum().item()) < 1e-4:
        return

    def _run_snr(c: float) -> float:
        p = torch.nn.Parameter(torch.zeros(k, dtype=torch.float32))
        acc = w3f.PreClipMicrobatchGradSNRAccumulator({"g": [p]})
        p.grad = (v1 * c).clone()
        acc.record_pre_clip(torch)
        p.grad = (v2 * c).clone()
        acc.record_pre_clip(torch)
        val = acc.summary()["g"]["snr"]
        assert val is not None and math.isfinite(val)
        return float(val)

    s1 = _run_snr(1.0)
    sc = _run_snr(scale)
    assert math.isclose(s1, sc, rel_tol=1e-4, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# Tests 17..21: Permanent Hostile Audit Regression Suite (`#1445` + `#1461`)
# ---------------------------------------------------------------------------


def test_17_reserve_gap_and_inter_epoch_memory_reset_causality() -> None:
    """Close `[M5-CARBON-P0-01]`: `>30d`/Reserve gap reset in TRAIN & DEV + inter-epoch reset."""
    w3d = w3f._load_frozen_wave3d_runner()
    cfg = w3f.Wave3FCampaignConfig(
        families=("F1",),
        seeds=(42,),
        epochs=2,
        lp_epochs=0,
        ssl_epochs=0,
        grad_accum_steps=2,
        optimizer="adamw",
        breadth=8,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=10,
        max_dev_sessions=6,
        switches=w3f.Wave3FSwitches(
            enable_tier_a_signals=False,
            enable_multi_horizon_rv_rank_aux=False,
        ),
    )
    splits, meta = w3d.load_mode_a_splits_for_wave3d(cfg.to_wave3d_compat_config())
    # Construct 2-segment Mode-A TRAIN crossing 2006-2009 Reserve (`13143..13148 -> 14610..14613`)
    # and DEV with an internal `>30d` gap (`17155..17157 -> 17250..17252`)
    tr_days = [13143, 13144, 13145, 13146, 13147, 13148, 14610, 14611, 14612, 14613]
    dv_days = [17155, 17156, 17157, 17250, 17251, 17252]
    tr_mod: list[dict[str, Any]] = []
    for s_orig, d_new in zip(splits["train"][: len(tr_days)], tr_days, strict=True):
        s_c = dict(s_orig)
        s_c["day_int"] = d_new
        m0_v = d_new + 2 if d_new < 13147 or d_new >= 14610 else None
        s_c["mat_day_h0"] = m0_v
        s_c["fp_mat_day"] = m0_v
        m4_list = []
        for off in (2, 5, 10, 21):
            cand = d_new + off
            if d_new < w3f.RESERVE_2006_START_DAY and cand >= w3f.RESERVE_2006_START_DAY:
                m4_list.append(w3f.MODE_B_START_DAY)
            else:
                m4_list.append(cand)
        s_c["mat_days_h4"] = torch.tensor(m4_list, dtype=torch.int64)
        tr_mod.append(s_c)
    dv_mod: list[dict[str, Any]] = []
    for s_orig, d_new in zip(splits["dev"][: len(dv_days)], dv_days, strict=True):
        s_c = dict(s_orig)
        s_c["day_int"] = d_new
        s_c["mat_day_h0"] = d_new + 2
        s_c["fp_mat_day"] = d_new + 2
        s_c["mat_days_h4"] = torch.tensor(
            [d_new + 2, d_new + 5, d_new + 10, d_new + 21], dtype=torch.int64
        )
        dv_mod.append(s_c)

    splits_gap = {"train": tr_mod, "dev": dv_mod}
    res_a = w3f.run_single_family_arm_wave3f(
        "F1",
        seed=42,
        arm_label="after_wave3f",
        wave3f_enabled=True,
        splits=splits_gap,
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
    )
    assert res_a["training_receipt"]["train_segment_resets"] == 2
    assert res_a["training_receipt"]["dev_segment_resets"] >= 1
    assert math.isfinite(float(res_a["oos_metrics"]["oos_mse"]))


def test_18_ungated_rv5_causality_seal_train_dev_and_pre_reserve() -> None:
    """Close `[W3F-M5-NEON-P0-01]`: unmatured 5d `rv5_sq` MUST have exact `0.0` leak."""
    w3d = w3f._load_frozen_wave3d_runner()
    cfg = w3f.Wave3FCampaignConfig(
        families=("F3",),
        seeds=(42,),
        epochs=1,
        lp_epochs=0,
        ssl_epochs=0,
        grad_accum_steps=2,
        optimizer="adamw",
        breadth=8,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=6,
        max_dev_sessions=4,
        switches=w3f.Wave3FSwitches(enable_tier_a_signals=False),
    )
    splits_base, meta = w3d.load_mode_a_splits_for_wave3d(cfg.to_wave3d_compat_config())
    tr_days = [13144, 13145, 13146, 17145, 17146, 17147]

    def _build_with_rv5(shock_val: float) -> dict[str, list[dict[str, Any]]]:
        tr_out: list[dict[str, Any]] = []
        for idx, (s_orig, d_v) in enumerate(
            zip(splits_base["train"][: len(tr_days)], tr_days, strict=True)
        ):
            s_c = dict(s_orig)
            n_a = int(s_c["prices"].shape[0])
            s_c["day_int"] = d_v
            s_c["mat_day_h0"] = d_v + 2
            s_c["fp_mat_day"] = d_v + 2
            # idx=2 (`13146 -> 5d mat 13153` in Reserve) & idx=5 (`17147 -> 5d mat 17154` > 17149)
            m4 = torch.tensor(
                [
                    d_v + 2,
                    d_v + 7 if idx in (2, 5) else d_v + 3,
                    d_v + 12 if idx in (2, 5) else d_v + 4,
                    d_v + 25 if idx in (2, 5) else d_v + 5,
                ],
                dtype=torch.int64,
            )
            s_c["mat_days_h4"] = m4
            val_rv = shock_val if idx in (2, 5) else 0.0004
            s_c["rv5_sq"] = torch.full((n_a,), val_rv, dtype=torch.float32)
            s_c["valid_rv5"] = torch.ones((n_a,), dtype=torch.bool)
            tr_out.append(s_c)
        return {"train": tr_out, "dev": [dict(s) for s in splits_base["dev"][:4]]}

    r0 = w3f.run_single_family_arm_wave3f(
        "F3",
        seed=42,
        arm_label="after_wave3f",
        wave3f_enabled=True,
        splits=_build_with_rv5(0.0004),
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
    )
    r1 = w3f.run_single_family_arm_wave3f(
        "F3",
        seed=42,
        arm_label="after_wave3f",
        wave3f_enabled=True,
        splits=_build_with_rv5(100.0),
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
    )
    assert r0["epoch_trace"][0]["train_loss_a"] == r1["epoch_trace"][0]["train_loss_a"]
    assert r0["oos_metrics"]["oos_mse"] == r1["oos_metrics"]["oos_mse"]

    # Close `[W3F-M5-NEON-R2-P1-01]` / `[M5-CARBON-R2-P1-01]`: explicit per-asset `rv5_mat_day`
    # across 1D `[N]` (`N=4` silent-leak & `N=12 > 8` crash!) and 2D `(N, 1)` with anchor `17149`
    days_r2 = [17140, 17141, 17142, 17149]

    def _mk_r2(
        sp_in: dict[str, Any],
        n_assets: int,
        *,
        shock_unmat: float,
        shock_mat: float = 0.0004,
    ) -> dict[str, list[dict[str, Any]]]:
        tr_l: list[dict[str, Any]] = []
        for idx_k, (s_o, d_k) in enumerate(zip(sp_in["train"][:4], days_r2, strict=True)):
            sc = dict(s_o)
            sc["day_int"] = d_k
            sc["mat_day_h0"] = d_k + 2
            sc["fp_mat_day"] = d_k + 2
            # Keep `mat_days_h4[1] <= 17149` on idx 0/1/2 so `rv5_mat_day` alone gates `rv5_sq`!
            sc["mat_days_h4"] = torch.tensor(
                [d_k + 2, d_k + 3, d_k + 4, d_k + 4], dtype=torch.int64
            )
            rv_m = torch.full((n_assets,), d_k + 3, dtype=torch.int64)
            # idx 0/1 use 1D `[N]`; idx 2/3 use 2D `(N, 1)` so BOTH shapes execute in every run!
            if idx_k in (1, 2):
                # Last asset crosses `train_cutoff_day=17149` -> MUST gate `rv5_sq` OFF!
                rv_m[-1] = w3f.MODE_A_TRAIN_MAX_DAY + 5
            sc["rv5_mat_day"] = rv_m.unsqueeze(-1) if idx_k in (2, 3) else rv_m
            if idx_k in (1, 2):
                rv_val = shock_unmat
            elif idx_k == 0:
                rv_val = shock_mat
            else:
                rv_val = 0.0004
            sc["rv5_sq"] = torch.full((n_assets,), rv_val, dtype=torch.float32)
            sc["valid_rv5"] = torch.ones((n_assets,), dtype=torch.bool)
            tr_l.append(sc)
        return {"train": tr_l, "dev": [dict(s) for s in sp_in["dev"][:4]]}

    for n_b in (4, 12):
        cfg_r2 = w3f.Wave3FCampaignConfig(
            families=("F3",),
            seeds=(42,),
            epochs=1,
            lp_epochs=0,
            ssl_epochs=0,
            grad_accum_steps=2,
            optimizer="adamw",
            breadth=n_b,
            hidden_dim=16,
            override_hidden_dim=True,
            use_autosize=False,
            data_source="synthetic",
            max_train_sessions=4,
            max_dev_sessions=4,
            switches=w3f.Wave3FSwitches(enable_tier_a_signals=False),
        )
        sp_r2, meta_r2 = w3d.load_mode_a_splits_for_wave3d(cfg_r2.to_wave3d_compat_config())
        rr0 = w3f.run_single_family_arm_wave3f(
            "F3",
            seed=42,
            arm_label="after_wave3f",
            wave3f_enabled=True,
            splits=_mk_r2(sp_r2, n_b, shock_unmat=0.0004),
            cfg=cfg_r2,
            device=torch.device("cpu"),
            enrichment_meta=meta_r2["enrichment_meta"],
            active_fm8_codes=(17,),
        )
        rr1 = w3f.run_single_family_arm_wave3f(
            "F3",
            seed=42,
            arm_label="after_wave3f",
            wave3f_enabled=True,
            splits=_mk_r2(sp_r2, n_b, shock_unmat=100.0),
            cfg=cfg_r2,
            device=torch.device("cpu"),
            enrichment_meta=meta_r2["enrichment_meta"],
            active_fm8_codes=(17,),
        )
        assert rr0["epoch_trace"][0]["train_loss_a"] == rr1["epoch_trace"][0]["train_loss_a"]
        assert rr0["oos_metrics"]["oos_mse"] == rr1["oos_metrics"]["oos_mse"]
        if n_b == 4:
            # Positive activation: matured `idx_k=0` shock MUST change `train_loss_a`!
            rr_mat = w3f.run_single_family_arm_wave3f(
                "F3",
                seed=42,
                arm_label="after_wave3f",
                wave3f_enabled=True,
                splits=_mk_r2(sp_r2, n_b, shock_unmat=0.0004, shock_mat=100.0),
                cfg=cfg_r2,
                device=torch.device("cpu"),
                enrichment_meta=meta_r2["enrichment_meta"],
                active_fm8_codes=(17,),
            )
            assert rr_mat["epoch_trace"][0]["train_loss_a"] != rr0["epoch_trace"][0]["train_loss_a"]


def test_19_f5_lp_ft_tabm_head_trainable_and_grad_snr_nonzero() -> None:
    """Close `[W3F-M5-NEON-P0-02]`: `F5` `tabm_head` MUST stay unfrozen (`is_trunk=False`) in LP."""
    w3d = w3f._load_frozen_wave3d_runner()
    cfg = w3f.Wave3FCampaignConfig(
        families=("F5",),
        seeds=(42,),
        epochs=1,
        lp_epochs=1,
        ssl_epochs=0,
        grad_accum_steps=2,
        optimizer="sf_muon_pe_k5",
        breadth=8,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=6,
        max_dev_sessions=3,
        switches=w3f.Wave3FSwitches(
            enable_tier_a_signals=False,
            enable_multi_horizon_rv_rank_aux=False,
        ),
    )
    splits, meta = w3d.load_mode_a_splits_for_wave3d(cfg.to_wave3d_compat_config())
    # Verify 0 F5 tabm_head params land in `trunk_params`
    bundle = w3d._build_base_family_bundle_for_wave3d(
        "F5",
        seed=42,
        cfg=cfg.to_wave3d_compat_config(),
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
        wave3d_enabled=True,
        hidden_dim_override=16,
        attach_wave3d=True,
    )
    w3f_h = w3f._attach_wave3f_standalone_upgrade(
        bundle["model"],
        "F5",
        cfg=cfg,
        w3d_handle=bundle["w3d_handle"],
        active_fm8_codes=(17,),
        device=torch.device("cpu"),
        enabled=True,
        hidden_dim=16,
        ch_a_dim=15,
    )
    try:
        opt_b = w3f.build_wave3f_decoupled_optimizers(
            bundle["model"],
            bundle["decoupled_head"],
            bundle["fp_head_b"],
            family="F5",
            cfg=cfg,
            w3d_handle=bundle["w3d_handle"],
            w3f_family_handle=w3f_h,
            torch_mod=torch,
        )
        trunk_ids = {id(p) for p in opt_b["trunk_params"]}
        tabm_ids = {id(p) for n, p in bundle["model"].named_parameters() if "tabm" in n.lower()}
        assert len(tabm_ids) > 0
        assert tabm_ids.isdisjoint(trunk_ids), (
            "F5 tabm_head params were mistakenly frozen in trunk!"
        )
    finally:
        if w3f_h is not None:
            w3f_h.remove()
        bundle["w3d_handle"].remove()

    # Live LP epoch on F5 (with MTL aux OFF) MUST produce nonzero `head_a` pre-clip grad SNR!
    res = w3f.run_single_family_arm_wave3f(
        "F5",
        seed=42,
        arm_label="after_wave3f",
        wave3f_enabled=True,
        splits=splits,
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
    )
    assert res["epoch_trace"][0]["lp_frozen_trunk"] is True
    snr_ha = res["epoch_trace"][0]["pre_clip_grad_snr"]["head_a"]
    assert abs(float(snr_ha["signal_mean"])) > 0.0 and float(snr_ha["noise_mean"]) > 0.0


def test_20_crps_1_homogeneity_eb_warm_start_fp_cal_f4_step_matured() -> None:
    """Close `[W3F-M5-NEON-P1-01]` & `[M5-CARBON-P1-02]`: CRPS 10x scaling, warm EB, FP cal, F4."""
    w3d = w3f._load_frozen_wave3d_runner()
    m1 = w3f._load_wave3f_peer_module("vol_crps_eb_mtl", required=True)
    crps_peer = m1.Wave3FStandardizedCRPSLoss(
        m1.Wave3FStandardizedCRPSConfig(enabled=True, family="F1")
    )
    w_pl = torch.tensor(w3f.PL_MEAN_WEIGHTS_9, dtype=torch.float64)
    taus = torch.tensor(w3f.QUANTILE_LEVELS_9, dtype=torch.float32)
    n = 8
    mu = torch.zeros(n, dtype=torch.float32)
    sb = torch.ones(n, dtype=torch.float32)
    z_base = torch.tensor([-2.3, -1.6, -1.2, -0.6, 0.0, 0.6, 1.2, 1.6, 2.3], dtype=torch.float32)
    z_c = z_base.unsqueeze(0).expand(n, 9).clone()
    vm = torch.ones(n, dtype=torch.bool)
    raw_gaps = torch.zeros(n, 8, dtype=torch.float64)
    raw_ls = torch.zeros(n, dtype=torch.float64)

    # Part A1: Direct standardized Gasthaus path MUST satisfy exact 10x crash/calm 1-homogeneity
    l_calm, _ = w3f._compute_standardized_gasthaus_crps_loss_torch(
        mu_emitted_raw=mu,
        sigma_b_raw=sb,
        z_cent_b=z_c,
        y_raw=torch.full((n,), 0.01, dtype=torch.float32),
        sigma_scale=torch.full((n,), 0.01, dtype=torch.float32),
        valid_mask=vm,
        crps_peer=None,
        w_pl_dev=w_pl,
        taus_dev=taus,
        torch_mod=torch,
        s_ref_const=0.02,
    )
    l_crash, _ = w3f._compute_standardized_gasthaus_crps_loss_torch(
        mu_emitted_raw=mu,
        sigma_b_raw=sb,
        z_cent_b=z_c,
        y_raw=torch.full((n,), 0.10, dtype=torch.float32),
        sigma_scale=torch.full((n,), 0.10, dtype=torch.float32),
        valid_mask=vm,
        crps_peer=None,
        w_pl_dev=w_pl,
        taus_dev=taus,
        torch_mod=torch,
        s_ref_const=0.02,
    )
    assert math.isclose(float(l_crash.item()) / float(l_calm.item()), 10.0, rel_tol=1e-5)

    # Part A2: Live `M1.Wave3FStandardizedCRPSLoss` peer path ALSO satisfies exact 10x 1-homogeneity
    lp_calm, _ = w3f._compute_standardized_gasthaus_crps_loss_torch(
        mu_emitted_raw=mu,
        sigma_b_raw=sb,
        z_cent_b=z_c,
        y_raw=torch.full((n,), 0.01, dtype=torch.float32),
        sigma_scale=torch.full((n,), 0.01, dtype=torch.float32),
        valid_mask=vm,
        crps_peer=crps_peer,
        w_pl_dev=w_pl,
        taus_dev=taus,
        torch_mod=torch,
        s_ref_const=0.02,
        raw_gaps=raw_gaps,
        raw_log_sigma_norm=raw_ls,
    )
    lp_crash, _ = w3f._compute_standardized_gasthaus_crps_loss_torch(
        mu_emitted_raw=mu,
        sigma_b_raw=sb,
        z_cent_b=z_c,
        y_raw=torch.full((n,), 0.10, dtype=torch.float32),
        sigma_scale=torch.full((n,), 0.10, dtype=torch.float32),
        valid_mask=vm,
        crps_peer=crps_peer,
        w_pl_dev=w_pl,
        taus_dev=taus,
        torch_mod=torch,
        s_ref_const=0.02,
        raw_gaps=raw_gaps,
        raw_log_sigma_norm=raw_ls,
    )
    assert math.isclose(float(lp_crash.item()) / float(lp_calm.item()), 10.0, rel_tol=1e-5)

    # Part B: Warm EB start on DEV Session 0 (`n_sess >= 20`) + live FP cal + F4 step_matured
    cfg = w3f.Wave3FCampaignConfig(
        families=("F4",),
        seeds=(42,),
        epochs=1,
        lp_epochs=0,
        ssl_epochs=0,
        grad_accum_steps=4,
        optimizer="adamw",
        breadth=8,
        hidden_dim=16,
        override_hidden_dim=True,
        use_autosize=False,
        data_source="synthetic",
        max_train_sessions=26,
        max_dev_sessions=5,
        switches=w3f.Wave3FSwitches(enable_tier_a_signals=False),
    )
    splits, meta = w3d.load_mode_a_splits_for_wave3d(cfg.to_wave3d_compat_config())
    # Ensure contiguous TRAIN -> DEV seam (`<= 30d`) so EB warm state carries cleanly into DEV!
    tr_list = [dict(s) for s in splits["train"][:26]]
    dv_list = [dict(s) for s in splits["dev"][:5]]
    base_tr_start = w3f.MODE_A_TRAIN_MAX_DAY - len(tr_list) + 1
    for i, s in enumerate(tr_list):
        d_i = base_tr_start + i
        s["day_int"] = d_i
        m0 = d_i + 2
        s["mat_day_h0"] = m0
        s["fp_mat_day"] = m0
        s["mat_days_h4"] = torch.tensor([m0, d_i + 5, d_i + 10, d_i + 21], dtype=torch.int64)
    for j, s in enumerate(dv_list):
        d_j = w3f.MODE_A_DEV_START_DAY + 2 + j
        s["day_int"] = d_j
        m0 = d_j + 2
        s["mat_day_h0"] = m0
        s["fp_mat_day"] = m0
        s["mat_days_h4"] = torch.tensor([m0, d_j + 5, d_j + 10, d_j + 21], dtype=torch.int64)
    splits_eb = {"train": tr_list, "dev": dv_list}

    res = w3f.run_single_family_arm_wave3f(
        "F4",
        seed=42,
        arm_label="after_wave3f",
        wave3f_enabled=True,
        splits=splits_eb,
        cfg=cfg,
        device=torch.device("cpu"),
        enrichment_meta=meta["enrichment_meta"],
        active_fm8_codes=(17,),
    )
    tr_r = res["training_receipt"]
    assert tr_r["eb_cal_warmup_sessions"] == 26
    assert sum(float(v) for v in tr_r["eb_cal_dev_first_n_sess"].values()) >= 20.0
    assert tr_r["fp_cal_active"] is True
    assert tr_r["crps_peer_active"] is True


def test_21_vol_inputs_mask_intersection_user_hparams_cap_and_reserve_firewall() -> None:
    """Close `[M5-CARBON-P1-03]` & `[W3F-M5-NEON-P1-02]`: vol mask, user caps, root, Reserve ban."""
    # Exact Carbon `#1445` P1-03 reproduction
    s_bad = {
        "active_mask": np.array([True, True, True, True], dtype=bool),
        "valid_mask": np.array([True, False, False, False], dtype=bool),
        "asset_ids": np.array([101, 102, 103, -1], dtype=np.int64),
        "fm8_partition_ids": None,
        "fm8_partition_id": np.array([17, 18, -1, -1], dtype=np.int64),
        "is_core_mask": np.array([True, True, True, True], dtype=bool),
    }
    aids, core, vm, fm8, _fb = w3f._extract_cpu_session_vol_inputs(
        s_bad, n_a=4, s_train=0.02, np_mod=np
    )
    assert aids.tolist() == [101, 102, 103, -1]
    assert fm8.tolist() == [17, 18, -1, -1]
    assert vm.tolist() == [True, False, False, False]
    assert core.tolist() == [True, False, False, False]

    # Also verify `-1` FM-8 padding & negative `asset_ids` mask out rows even when both masks True
    s_pad = {
        "active_mask": np.array([True, True, True, True], dtype=bool),
        "valid_mask": np.array([True, True, True, True], dtype=bool),
        "asset_ids": np.array([101, 102, 103, -1], dtype=np.int64),
        "fm8_partition_ids": np.array([17, 18, -1, 17], dtype=np.int64),
    }
    _, core_p, vm_p, _, _ = w3f._extract_cpu_session_vol_inputs(
        s_pad, n_a=4, s_train=0.02, np_mod=np
    )
    assert vm_p.tolist() == [True, True, False, False]
    assert core_p.tolist() == [True, True, False, False]

    # Explicit narrower user caps in `effective_family_hparams` MUST be honored
    cfg_cap = w3f.Wave3FCampaignConfig(muon_lr_scale=2.0, base_lr=1.0e-4)
    hp_f1 = cfg_cap.effective_family_hparams("F1")
    assert math.isclose(hp_f1["muon_lr_scale"], 2.0)
    assert math.isclose(hp_f1["base_lr"], 1.0e-4)
    cfg_def = w3f.Wave3FCampaignConfig()
    assert math.isclose(cfg_def.effective_family_hparams("F1")["muon_lr_scale"], 5.0)
    assert math.isclose(cfg_def.effective_family_hparams("F3")["muon_lr_scale"], 3.0)
    cfg_custom = w3f.Wave3FCampaignConfig(
        base_lr=3.5e-4,
        weight_decay=2.0e-2,
        muon_lr_scale=4.0,
        use_family_sft_defaults=False,
    )
    hp_c4 = cfg_custom.effective_family_hparams("F4")
    assert math.isclose(hp_c4["base_lr"], 3.5e-4)
    assert math.isclose(hp_c4["weight_decay"], 2.0e-2)
    assert math.isclose(hp_c4["muon_lr_scale"], 4.0)
    assert math.isclose(hp_c4["router_lr_scale"], 0.50)

    # Canonical sealed root & Reserve source firewall (`#1461` P1-02)
    assert w3f.DEFAULT_SEALED_ROOT == Path(
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed"
    )
    for bad_res in ("reserve_2006", "reserve_2006_2009", "panel_reserve_2008.parquet"):
        with pytest.raises(w3f.Wave3FSealError):
            w3f.validate_wave3f_source_names((bad_res,))

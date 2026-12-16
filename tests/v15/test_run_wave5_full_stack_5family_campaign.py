#!/usr/bin/env python3
"""CPU-verified `-W error` R2 test suite for Wave 5 Full-Stack 5-Family Bridge.

Proves 100% of `#1804` + `#1805` + `#1806` invariants:
  1. Static hygiene, zero eager `torch` on `--help`/`--dry-run`, & 25/25 hostile
     firewall traps rejected fail-closed.
  2. Exact `0-ULP` OFF parity (`all 5 switches False`) vs Wave 5B + `epochs` honor.
  3. `[CARBON-5B-BUG-1]` BM01 killer (`w3m=False, w3n=False` & full ON) + `n_a==1`.
  4. `[CARBON-5B-BUG-2]` true matured `(1,5,10,21)` targets, cross-array Reserve
     blocking, `mat < origin` blocking, and `#1934` `float16` rejection.
  5. `F5` safe at real `DS2` start `cday=14610` + bounded `O(N)` (`<= 256`) bank.
  6. `[CARBON-CRC-4]` adaptive-ESS `ndtri` CRC, continuous `CAL->DEV` holiday-safe
     `Wave 3L` EB, and `NaN`-safe bounded `[0.35, 0.65]` Macro-F1 threshold.
  7. `[CARBON-F2-F4-6]` `SO(2)`/`mhc`/`router`/`gate` excluded from NS-5, `NaN` grad
     anti-poisoning guard, and `--disable-wave3n` isolation.
  8. `[CARBON-RL-5]` single trained Phase-4 policy across `1x/2x/3x`, `0-femto`,
     white-noise zero turnover, AND tautology killer (negative `safety_margin_x` on
     losing alpha, exact `0.0` on abstention).
  9. Non-cheating ML4T scorecard (per-session `RankIC_t`, tie-safe constant-pred
     `Q5-Q1 == 0.0`, real `rl_s=None` friction, empirical `sr_trial_var` DSR).
 10. Real `Wave 5E` 3-channel Active-CSR `.v15b` slab end-to-end training &
     fail-closed missing/mismatched-slab guards.
 11. Full 5-family (`F1..F5`) end-to-end campaign with real diagnostics, governor
     best-CAL rollback, Phase-3 `l2_star_cal` + WiSE-FT, and `make monitor` JSONL.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BRIDGE_PATH = _REPO_ROOT / "scripts" / "run_wave5_full_stack_5family_campaign.py"


def _load_bridge_module() -> Any:
    spec = importlib.util.spec_from_file_location("wave5_bridge_mod", _BRIDGE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load bridge module from {_BRIDGE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wave5_bridge_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


B = _load_bridge_module()


def test_static_hygiene_cli_and_all_hostile_firewall_paths(tmp_path: Path) -> None:
    src_text = _BRIDGE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Assert)]) == 0
    for bad_op in ("scatter_add_", "index_add_", "allow_tf32"):
        assert bad_op not in src_text
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "dumps":
                kw = {k.arg: k.value for k in node.keywords}
                assert isinstance(kw.get("allow_nan"), ast.Constant)
                assert kw["allow_nan"].value is False
            if node.func.attr == "loads":
                assert "parse_constant" in {k.arg for k in node.keywords}

    banned = (
        "co" + "lab",
        "run" + "pod",
        "vast" + ".ai",
        "vast" + "ai",
        "lambda_" + "labs",
        "sage" + "maker",
        "vertex" + "_ai",
        "ka" + "ggle",
        "paper" + "space",
        "azure" + "ml",
        "bed" + "rock",
    )
    test_text = Path(__file__).read_text(encoding="utf-8")
    for label, txt in (("prod", src_text.lower()), ("test", test_text.lower())):
        for tok in banned:
            assert tok not in txt, f"Banned token {tok!r} in {label}"

    help_res = subprocess.run(
        [sys.executable, "-I", "-B", str(_BRIDGE_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    for flag in ("--hardware-profile", "--device", "--batch-sessions", "--v15b-slab"):
        assert flag in help_res.stdout

    dry_out = tmp_path / "dry_run_plan.json"
    probe = (
        "import importlib.util, sys; "
        f"s = importlib.util.spec_from_file_location('b', {str(_BRIDGE_PATH)!r}); "
        "m = importlib.util.module_from_spec(s); sys.modules['b'] = m; "
        "s.loader.exec_module(m); "
        "rc = m.main(['--dry-run', '--hardware-profile', 'gcp_2x_pro6000_192g', "
        "'--market', 'US', '--device', 'cpu', '--batch-sessions', '4', "
        f"'--families', 'F1,F2,F3,F4,F5', '--output-json', {str(dry_out)!r}]); "
        "assert rc == 0 and 'torch' not in sys.modules"
    )
    dry_res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_res.returncode == 0, dry_res.stderr
    plan = B.strict_json_loads(dry_out.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True and plan["torch_loaded"] is False
    assert plan["device"] == "cpu" and plan["batch_sessions"] == 4
    assert plan["hardware_spec"]["within_91_eur_ceiling"] is True
    assert plan["hardware_spec"]["budget_eur_cap"] <= 91.0

    # 25 hostile firewall traps (covers 100% of #1804 H01 vector classes)
    hostile_paths = (
        "",
        "   ",
        "../secret/data",
        "a/../../etc/passwd",
        "/abs/path/dataset_v15",
        "C:\\abs\\path\\dataset_v15",
        "~/dataset_v15_mode_a",
        "dataset/mode_b/US",
        "dataset/mode%5fb/US",
        "dataset/mode%255fb/US",
        "dataset/mode-b/US",
        "dataset/mode0b/US",
        "dataset/modeb/US",
        "dataset/oos_vault/US",
        "dataset/scaler_train.json",
        "dataset/train_scaler.json",
        "dataset/reserve_2008/US",
        "dataset/eval_2021/US",
        "dataset/US/intraday_10tf_v2",
        "dataset/CN/intraday_10tf_v2",
        "dataset/intraday_10tf_v2",
        "dataset/price_raw/US",
        "dataset/bloomberg_taq/US",
        "dataset/m\u00f6de_b/US",
        "dataset/US\x00evil",
    )
    for hp in hostile_paths:
        with pytest.raises(B.Wave5BridgeSealError):
            B._validate_source_name_5(hp, allow_abs_path=False)
    # Legitimate Mode-A & Tier-A CRYPTO paths pass cleanly
    assert B._validate_source_name_5("dataset_v15_mode_a/active_csr/US")
    assert B._validate_source_name_5("dataset_v15_mode_a/crypto/intraday_10tf_v2")


def test_zero_ulp_off_parity_and_epochs_validation(tmp_path: Path) -> None:
    from mars_titan.ops import (
        wave5b_unified_4phase_5family_production_trainer as w5b,
    )

    bundle = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=8,
        seq_len=6,
        d_in=8,
        seed=101,
    )
    cfg_off = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1",),
        device="cpu",
        breadth=8,
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        seq_len=6,
        l2_passes=3,
        epochs="1",
        max_epochs_per_phase=1,
        seed=77,
        switches=B.FullStackSwitches5.all_disabled(),
    )
    res_off = B.run_single_family_full_stack(
        cfg_off,
        family="F1",
        bundle=bundle,
        work_dir=tmp_path / "bridge_off_1",
    )
    assert res_off["mode"] == "WAVE5B_BASELINE_0ULP_OFF"

    w5b_cfg = w5b.Wave5BConfig(
        enabled=True,
        family="F1",
        domain="US",
        hardware_id="rtx5050_8g_dual_mps",
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        n_assets_requested=8,
        available_panel_width=8,
        allow_panel_cap=True,
        seq_len=6,
        seed=77,
        use_normuon=True,
        enable_autonomous_stop=False,
        telemetry_dir=str(tmp_path / "direct_w5b" / "telemetry_w5b"),
        source_paths=cfg_off.source_paths,
        verify_upstream_pins=True,
        phase1=w5b.Phase1PretrainConfig5B(enabled=True, epochs=1),
        phase2=w5b.Phase2SFTConfig5B(enabled=True, lp_warmup_epochs=1, ft_epochs=1),
        phase3=w5b.Phase3SpecConfig5B(
            enabled=True,
            spec_epochs=1,
            l2_passes_canonical=2,
            l2_passes_comparative=3,
        ),
        phase4=w5b.Phase4RLConfig5B(
            enabled=True,
            domain="US",
            rl_steps=2,
            verify_white_noise_abstention=True,
            verify_zero_femto_smoke=True,
        ),
    )
    direct = w5b.UnifiedFourPhaseOrchestrator5B(
        w5b_cfg,
        dtype=torch.float32,
    ).run_full_4phase_curriculum(bundle)
    for sk, drep in direct.stage_reports.items():
        grep = res_off["stage_reports"][sk]
        assert grep["model_sha256"] == drep.model_sha256
        for mk, mv in drep.dev_metrics.items():
            assert abs(float(grep["dev_metrics"][mk]) - float(mv)) == 0.0

    # Verify all_off() honors epochs="2" (distinct weights from epochs="1")
    cfg_off_2 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1",),
        device="cpu",
        breadth=8,
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        seq_len=6,
        l2_passes=3,
        epochs="2",
        max_epochs_per_phase=2,
        seed=77,
        switches=B.FullStackSwitches5.all_disabled(),
    )
    res_off_2 = B.run_single_family_full_stack(
        cfg_off_2,
        family="F1",
        bundle=bundle,
        work_dir=tmp_path / "bridge_off_2",
    )
    r1, r2 = res_off["stage_reports"], res_off_2["stage_reports"]
    assert any(r1[k]["model_sha256"] != r2[k]["model_sha256"] for k in r1)

    for bad_ep in ("abc", "0", "-3", True, 2):
        with pytest.raises(B.Wave5BridgeContractError):
            B.FullStackWave5Config(epochs=bad_ep)  # type: ignore[arg-type]


@pytest.mark.parametrize("family", ("F1", "F2", "F3", "F4", "F5"))
def test_carbon_5b_bug1_bm01_killer_and_n_a_equals_1(family: str) -> None:
    bundle = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=6,
        n_cal=4,
        n_dev=4,
        n_assets=6,
        seq_len=8,
        d_in=8,
        seed=202,
    )
    # Test BOTH isolated (w3m=False, w3n=False -> BM01 killer!) AND full-stack ON
    for sw in (
        B.FullStackSwitches5(
            enable_wave5e_purified_v15b=False,
            enable_wave5d_zerocopy_preflight=False,
            enable_wave3m_logsig_engram_jepa=False,
            enable_wave3n_frontier_sota=False,
            enable_wave4f_multiagent_arena=False,
        ),
        B.FullStackSwitches5(),
    ):
        model = B.build_full_stack_family_model(
            family=family,
            d_in=8,
            d_model=16,
            n_phys_layers=2,
            l2_passes=3,
            seq_len=8,
            d_star_fracdiff=0.35,
            switches=sw,
            seed=202,
        )
        model.eval()
        x0 = bundle.x_train[:1].clone()
        xm = x0.clone()
        xm[:, :, 0, :] = xm[:, :, 0, :] + 3.5
        with torch.no_grad():
            kw = {
                "fm8_ids": bundle.fm8_train[:1],
                "valid_mask": bundle.valid_train[:1],
                "cur_day": int(bundle.origin_days_train[0]),
            }
            h0 = model.encode_full_sequence(x0, **kw)["h_cur"]
            hm = model.encode_full_sequence(xm, **kw)["h_cur"]
        assert float((hm - h0).abs().max().item()) > 1e-4

    # n_a == 1 zero-warning check under `-W error`
    b1 = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=4,
        n_cal=4,
        n_dev=4,
        n_assets=1,
        seq_len=6,
        d_in=8,
        seed=209,
    )
    m1 = B.build_full_stack_family_model(
        family=family,
        d_in=8,
        d_model=16,
        seq_len=6,
        switches=B.FullStackSwitches5(),
        seed=209,
    )
    m1.eval()
    with torch.no_grad():
        o1 = m1(
            b1.x_train[:1],
            sigma_causal=b1.sigma_train[:1],
            fm8_ids=b1.fm8_train[:1],
            valid_mask=b1.valid_train[:1],
            cur_day=int(b1.origin_days_train[0]),
        )
    assert bool(torch.isfinite(o1["mu"]).all().item())
    assert bool(torch.isfinite(o1["sigma"]).all().item())


def test_carbon_5b_bug2_multihorizon_reserve_and_fp16_guard() -> None:
    rng = np.random.default_rng(303)
    y_1d = rng.standard_normal((32, 6)).astype(np.float64) * 0.015
    vm = np.ones((32, 6), dtype=bool)
    od = np.arange(16000, 16032, dtype=np.int64)
    md = od + 2
    cutoff = int(od[25])
    mh_a = B.build_matured_multihorizon_targets_fp64(
        y_1d,
        vm,
        od,
        md,
        horizons=(1, 5, 10, 21),
        cutoff_day=cutoff,
    )
    assert not np.allclose(mh_a["y_mh"][0, :, 0], mh_a["y_mh"][0, :, 1])
    assert not np.allclose(mh_a["y_mh"][0, :, 1], mh_a["y_mh"][0, :, 2])
    assert not np.allclose(mh_a["y_mh"][0, :, 2], mh_a["y_mh"][0, :, 3])
    np.testing.assert_allclose(
        mh_a["y_mh"][0, :, 1],
        np.sum(y_1d[0:5], axis=0),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        mh_a["y_mh"][0, :, 3],
        np.sum(y_1d[0:21], axis=0),
        atol=1e-12,
    )
    assert not bool(np.any(mh_a["horizon_mask"][24, :, 1]))
    assert not bool(np.any(mh_a["horizon_mask"][10, :, 3]))
    assert int(mh_a["target_mat_day"][24, 1]) == cutoff

    y_mut = y_1d.copy()
    y_mut[md >= cutoff, :] = 999.0
    mh_b = B.build_matured_multihorizon_targets_fp64(
        y_mut,
        vm,
        od,
        md,
        horizons=(1, 5, 10, 21),
        cutoff_day=cutoff,
    )
    assert np.array_equal(mh_a["horizon_mask"], mh_b["horizon_mask"])
    assert float(np.max(np.abs(mh_a["y_mh"] - mh_b["y_mh"]))) == 0.0

    # Cross-array Reserve bridging & mat < origin rejection
    with pytest.raises(B.Wave5BridgeSealError):
        B.build_matured_multihorizon_targets_fp64(
            y_1d[:2],
            vm[:2],
            [13147, 13148],
            [14610, 14611],
            cutoff_day=14612,
        )
    with pytest.raises(B.Wave5BridgeSealError):
        B.build_matured_multihorizon_targets_fp64(
            y_1d[:2],
            vm[:2],
            [16000, 16001],
            [15999, 16002],
            cutoff_day=16005,
        )
    # Strict #1934 float16 precision rejection
    with pytest.raises(B.Wave5BridgePrecisionError):
        B.build_matured_multihorizon_targets_fp64(
            y_1d.astype(np.float16),
            vm,
            od,
            md,
            cutoff_day=cutoff,
        )


def test_f5_ds2_start_14610_and_bounded_causal_bank() -> None:
    b = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=4,
        n_cal=4,
        n_dev=4,
        n_assets=6,
        seq_len=8,
        d_in=8,
        seed=333,
    )
    m5 = B.build_full_stack_family_model(
        family="F5",
        d_in=8,
        d_model=16,
        seq_len=8,
        switches=B.FullStackSwitches5(),
        seed=333,
    )
    m5.eval()
    # Real DS2 start day 14610 (2010-01-01): must NOT crash on Reserve [13149..14609]
    with torch.no_grad():
        o_cold = m5(
            b.x_train[:1],
            sigma_causal=b.sigma_train[:1],
            fm8_ids=b.fm8_train[:1],
            valid_mask=b.valid_train[:1],
            cur_day=14610,
        )
    assert bool(torch.isfinite(o_cold["mu"]).all().item())

    # Bounded O(K <= 256) prototype bank filtering Reserve days
    rt = B._import_runtime_stack()
    rng = np.random.default_rng(334)
    h_big = rng.standard_normal((400, 6, 16)).astype(np.float64)
    fm8_big = np.full((400, 6), 17, dtype=np.int64)
    vm_big = np.ones((400, 6), dtype=bool)
    od_big = np.arange(15000, 15400, dtype=np.int64)
    md_big = od_big + 2
    bank = B._build_causal_f5_bank(rt, h_big, fm8_big, vm_big, od_big, md_big)
    assert bank["keys"].shape == (256, 16)
    with torch.no_grad():
        o_bank = m5(
            b.x_train[:1],
            sigma_causal=b.sigma_train[:1],
            fm8_ids=b.fm8_train[:1],
            valid_mask=b.valid_train[:1],
            cur_day=15500,
            f5_bank=bank,
        )
    assert bool(torch.isfinite(o_bank["mu"]).all().item())


def test_carbon_crc4_ndtri_continuous_eb_and_nan_safe_tau() -> None:
    rng = np.random.default_rng(404)
    m = 160
    h_reg = rng.standard_normal((m, 2)).astype(np.float64) * 2.5
    h_res = np.abs(rng.standard_normal((m,)).astype(np.float64))
    h_res[0] = 25.0
    h_mat = np.arange(16000, 16000 + m, dtype=np.int64)
    c_reg = np.array([[0.0, 0.0], [1.5, -1.5]], dtype=np.float64)
    r10 = B.calibrate_adaptive_ess_crc3n(
        h_res,
        h_reg,
        h_mat,
        c_reg,
        cur_day=16200,
        alpha=0.10,
        h_init=0.35,
        target_ess=100.0,
    )
    r20 = B.calibrate_adaptive_ess_crc3n(
        h_res,
        h_reg,
        h_mat,
        c_reg,
        cur_day=16200,
        alpha=0.20,
        h_init=0.35,
        target_ess=100.0,
    )
    assert r10["n_escalations"] >= 1 and r10["h_used"] > 0.35
    assert float(r10["ess"].min().item()) >= 100.0 - 1e-6
    assert float(r10["q_hat"].max().item()) < 10.0
    assert r10["z_alpha"] > r20["z_alpha"]
    # Strict causal h_mat < cur_day check
    h_res_fut = h_res.copy()
    h_res_fut[h_mat >= 16120] = 999.0
    ra = B.calibrate_adaptive_ess_crc3n(
        h_res,
        h_reg,
        h_mat,
        c_reg,
        cur_day=16120,
        alpha=0.10,
    )
    rb = B.calibrate_adaptive_ess_crc3n(
        h_res_fut,
        h_reg,
        h_mat,
        c_reg,
        cur_day=16120,
        alpha=0.10,
    )
    assert float((ra["q_hat"] - rb["q_hat"]).abs().max().item()) == 0.0

    # Continuous CAL->DEV Wave 3L EB: holiday mat_day=od+4 MUST NOT leak at od+2/3/4
    rt = B._import_runtime_stack()
    n_c, n_d, n_a = 8, 5, 6
    mu_c = rng.standard_normal((n_c, n_a)) * 0.01
    y_c = 0.8 * mu_c + rng.standard_normal((n_c, n_a)) * 0.005
    sig_c = np.full((n_c, n_a), 0.015)
    fm8_c = np.full((n_c, n_a), 17, dtype=np.int64)
    vm_c = np.ones((n_c, n_a), dtype=bool)
    od_c = np.arange(17200, 17200 + n_c, dtype=np.int64)
    md_c = od_c + 2
    md_c[0] = 17204  # holiday!
    mu_d = rng.standard_normal((n_d, n_a)) * 0.01
    y_d = rng.standard_normal((n_d, n_a)) * 0.01
    sig_d = np.full((n_d, n_a), 0.015)
    fm8_d = np.full((n_d, n_a), 17, dtype=np.int64)
    vm_d = np.ones((n_d, n_a), dtype=bool)
    od_d = np.arange(17600, 17600 + n_d, dtype=np.int64)
    md_d = od_d + 2

    y_c_mut = y_c.copy()
    y_c_mut[0, :] = 10.0
    mc_a, md_a = B._apply_wave3l_eb_continuous(
        rt,
        mu_c,
        y_c,
        sig_c,
        fm8_c,
        vm_c,
        od_c,
        md_c,
        mu_d,
        y_d,
        sig_d,
        fm8_d,
        vm_d,
        od_d,
        md_d,
    )
    mc_b, _md_b = B._apply_wave3l_eb_continuous(
        rt,
        mu_c,
        y_c_mut,
        sig_c,
        fm8_c,
        vm_c,
        od_c,
        md_c,
        mu_d,
        y_d,
        sig_d,
        fm8_d,
        vm_d,
        od_d,
        md_d,
    )
    # Rows 0..4 (cur_d = 17200..17204) must be bit-identical (md_c[0]=17204 not < cur!)
    assert float(np.max(np.abs(mc_a[:5] - mc_b[:5]))) == 0.0
    # DEV[0] uses matured CAL statistics (differs from raw cold-start mu_d[0])
    assert float(np.max(np.abs(md_a[0] - mu_d[0]))) > 1e-6

    # NaN-safe bounded Macro-F1 threshold in [0.35, 0.65]
    p_sk = np.linspace(0.05, 0.95, 200, dtype=np.float64)
    y_sk = np.where(np.arange(200) < 190, 0.01, -0.01)
    p_sk[0] = float("nan")
    y_sk[1] = float("nan")
    tau = B.fit_bounded_macro_f1_threshold_fp64(p_sk, y_sk)
    assert 0.35 <= tau <= 0.65


def test_optimizer_role_routing_nan_guard_and_disable_wave3n() -> None:
    model_f2 = B.build_full_stack_family_model(
        family="F2",
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        l2_passes=3,
        seq_len=6,
        seed=505,
    )
    opt = B.RoleRoutedCautiousOptimizer5(model_f2.named_parameters())
    rec = opt.routing_receipt()
    assert rec["so2_isolated_from_ns5"] is True and rec["normuon_count"] > 0
    normuon_set = set(rec["normuon_params"])
    so2_set = set(rec["so2_phase_decay_params"])
    for tok in ("omega_proj.weight", "omega0", "decay_raw", "so2_theta"):
        assert any(tok in n for n in so2_set)
    assert normuon_set.isdisjoint(so2_set)
    for bad_tok in ("mhc", "gamma", "router", "gate", "head", "engram", "proto"):
        assert not any(bad_tok in n.lower() for n in normuon_set)

    # Check F3 router/gate also excluded from NorMuon NS-5
    model_f3 = B.build_full_stack_family_model(
        family="F3",
        d_in=8,
        d_model=16,
        seq_len=6,
        seed=506,
    )
    opt_f3 = B.RoleRoutedCautiousOptimizer5(model_f3.named_parameters())
    rec_f3 = opt_f3.routing_receipt()
    for bad_tok in ("mhc", "gamma", "router", "gate", "head"):
        assert not any(bad_tok in n.lower() for n in rec_f3["normuon_params"])

    # Inject NaN grad into BOTH a NorMuon param and a Cautious AdamW param: 0 poisoning!
    p_nm = opt._normuon_params[0]
    p_aw = opt._adamw_params[0]
    p_nm_before = p_nm.detach().clone()
    p_aw_before = p_aw.detach().clone()
    p_nm.grad = torch.full_like(p_nm, float("nan"))
    p_aw.grad = torch.full_like(p_aw, float("nan"))
    opt.step()
    assert opt.nonfinite_grad_skips >= 2
    assert torch.equal(p_nm.detach(), p_nm_before)
    assert torch.equal(p_aw.detach(), p_aw_before)
    assert id(p_aw) not in opt._adamw_state

    # enable_normuon=False disables NorMuon completely
    opt_off = B.RoleRoutedCautiousOptimizer5(
        model_f2.named_parameters(),
        enable_normuon=False,
    )
    assert opt_off.routing_receipt()["normuon_count"] == 0
    assert opt_off._normuon is None

    # --disable-wave3n isolation check
    sw_no3n = B.FullStackSwitches5(enable_wave3n_frontier_sota=False)
    m_no3n = B.build_full_stack_family_model(
        family="F2",
        d_in=8,
        d_model=16,
        seq_len=6,
        switches=sw_no3n,
        seed=507,
    )
    assert m_no3n.fracdiff is None and m_no3n.w3n_engine is None


def test_carbon_rl5_trained_policy_tautology_killer_and_abstention() -> None:
    bundle = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=6,
        n_cal=14,
        n_dev=10,
        n_assets=8,
        seq_len=6,
        d_in=8,
        seed=808,
    )
    model = B.build_full_stack_family_model(
        family="F3",
        d_in=8,
        d_model=16,
        seq_len=6,
        seed=808,
    )
    cfg = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        families=("F3",),
        device="cpu",
        breadth=8,
        d_in=8,
        d_model=16,
        seq_len=6,
        seed=808,
    )
    yc = bundle.y_cal.numpy().astype(np.float64)
    yd = bundle.y_dev.numpy().astype(np.float64)
    sc = bundle.sigma_cal.numpy().astype(np.float64)
    sd = bundle.sigma_dev.numpy().astype(np.float64)

    # 1. Positive alpha on CAL & DEV -> trades cleanly, positive safety_margin_x
    rl_pos = B.run_phase4_stateful_wave4f_arena(
        cfg=cfg,
        family="F3",
        model=model,
        bundle=bundle,
        mu_cal=0.6 * yc + 0.004 * np.sign(yc),
        sigma_cal=sc,
        mu_dev=0.6 * yd + 0.008 * np.sign(yd),
        sigma_dev=sd,
    )
    assert rl_pos["max_dual_ledger_residual_femto"] == 0
    assert rl_pos["frozen_sft_verified"] is True
    assert rl_pos["white_noise_turnover"] == 0.0
    assert rl_pos["white_noise_passed"] is True
    assert rl_pos["rl_cal_training"]["n_rl_updates"] >= 1
    assert rl_pos["stateful_w_prev_queried_steps"] == 3 * 9
    assert rl_pos["max_abs_w_prev_t_gt_0"] > 0.01
    assert rl_pos["safety_margin_x"] > 0.0

    # 2. Tautology killer: positive CAL alpha + INVERTED DEV alpha -> NEGATIVE ratio!
    rl_neg = B.run_phase4_stateful_wave4f_arena(
        cfg=cfg,
        family="F3",
        model=model,
        bundle=bundle,
        mu_cal=0.6 * yc + 0.004 * np.sign(yc),
        sigma_cal=sc,
        mu_dev=-(0.6 * yd + 0.008 * np.sign(yd)),
        sigma_dev=sd,
    )
    assert rl_neg["max_dual_ledger_residual_femto"] == 0
    assert rl_neg["realized_friction_usd"] > 0.0
    assert rl_neg["safety_margin_x"] < 0.0

    # 3. Zero-skill white-noise CAL alpha -> abstains cleanly, safety_margin_x == 0.0
    rl_wn = B.run_phase4_stateful_wave4f_arena(
        cfg=cfg,
        family="F3",
        model=model,
        bundle=bundle,
        mu_cal=np.zeros_like(yc),
        sigma_cal=sc,
        mu_dev=np.zeros_like(yd),
        sigma_dev=sd,
    )
    assert rl_wn["wave4d_cal_fit"]["abstain_enforced"] is True
    assert rl_wn["daily_turnover"] == 0.0
    assert rl_wn["safety_margin_x"] == 0.0


def test_ml4t_scorecard_ties_real_friction_dsr_and_seals() -> None:
    shifts = np.linspace(-5.0, 5.0, 12)[:, None]
    x_cs = np.linspace(-0.01, 0.01, 10)[None, :]
    sig = np.full((12, 10), 0.02, dtype=np.float64)
    sc = B.compute_ml4t_6block_scorecard_fp64(
        y_dev=shifts - x_cs,
        mu_dev=shifts + x_cs,
        sigma_dev_cal=sig,
        valid_dev=np.ones((12, 10), dtype=bool),
        sigma_ex_ante_cal=sig,
        sigma_ex_ante_dev=sig,
        tau_dir_cal=0.50,
        domain="US",
        n_trials=20,
    )
    assert sc["block1_signal_quality"]["mean_rank_ic"] < -0.99

    # Constant all-zero predictions -> Q5 - Q1 == 0.0 and RankIC == 0.0
    rng = np.random.default_rng(605)
    y_r = rng.normal(0.0, 0.015, size=(16, 10))
    sig_r = np.full((16, 10), 0.015, dtype=np.float64)
    sc_zero = B.compute_ml4t_6block_scorecard_fp64(
        y_dev=y_r,
        mu_dev=np.zeros_like(y_r),
        sigma_dev_cal=sig_r,
        valid_dev=np.ones((16, 10), dtype=bool),
        sigma_ex_ante_cal=sig_r,
        sigma_ex_ante_dev=sig_r,
        tau_dir_cal=0.50,
        domain="US",
        n_trials=20,
    )
    assert sc_zero["block1_signal_quality"]["q5_minus_q1_spread"] == 0.0
    assert sc_zero["block1_signal_quality"]["mean_rank_ic"] == 0.0

    # Real friction when rl_cost_summary is None: sr_3x <= sr_2x <= sr_1x
    sc_fric = B.compute_ml4t_6block_scorecard_fp64(
        y_dev=y_r,
        mu_dev=0.4 * y_r + rng.normal(0.0, 0.005, size=y_r.shape),
        sigma_dev_cal=sig_r,
        valid_dev=np.ones((16, 10), dtype=bool),
        sigma_ex_ante_cal=sig_r,
        sigma_ex_ante_dev=sig_r,
        tau_dir_cal=0.50,
        domain="US",
        n_trials=20,
    )
    b5 = sc_fric["block5_cost_sensitivity"]
    assert b5["sr_3x"] <= b5["sr_2x"] <= b5["sr_1x"]

    rets = np.random.default_rng(606).normal(0.0012, 0.01, size=120)
    d1 = B.compute_deflated_sharpe_fp64(rets, n_trials=1)["dsr"]
    d50 = B.compute_deflated_sharpe_fp64(rets, n_trials=50)["dsr"]
    d50_hi = B.compute_deflated_sharpe_fp64(
        rets,
        n_trials=50,
        sr_trial_var=0.04,
    )["dsr"]
    assert 0.0 <= d50 < d1 <= 1.0
    assert d50_hi < d50

    with pytest.raises(B.Wave5BridgeContractError):
        B.strict_json_loads('{"x": NaN}')
    with pytest.raises(ValueError):
        B.strict_json_dumps({"x": float("nan")})
    for bad in ([13500], [13000, 15000], [18628], [19723]):
        with pytest.raises(B.Wave5BridgeSealError):
            B.validate_mode_a_days_5(bad)


def test_real_wave5e_3ch_v15b_slab_end_to_end_and_fail_closed(tmp_path: Path) -> None:
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    # Fail-closed when neither bundle, v15b_slab_path, nor synthetic_smoke is provided
    cfg_empty = B.FullStackWave5Config(families=("F1",), device="cpu")
    with pytest.raises(B.Wave5BridgeContractError, match="REAL_DATA_REQUIRED"):
        B.run_full_stack_campaign(cfg_empty)

    # Fail-closed when v15b_slab_path does not exist
    with pytest.raises(B.Wave5BridgeContractError, match="V15B_SLAB_NOT_FOUND"):
        B.run_full_stack_campaign(
            B.FullStackWave5Config(
                families=("F1",),
                device="cpu",
                v15b_slab_path=str(tmp_path / "missing_slab.v15b"),
            )
        )

    # Build a REAL Wave 5E 3-channel Active-CSR `.v15b` slab (24 sessions x 8 assets)
    rng = np.random.default_rng(909)
    n_t, n_a = 24, 8
    nnz = n_t * n_a
    days = np.concatenate(
        [
            np.arange(16000, 16010, dtype=np.int64),
            np.arange(17200, 17207, dtype=np.int64),
            np.arange(17600, 17607, dtype=np.int64),
        ]
    )
    row_ptr = np.arange(0, (n_t + 1) * n_a, n_a, dtype=np.int64)
    col_idx = np.tile(np.arange(n_a, dtype=np.int64), n_t)
    asset_ids = np.tile(np.arange(100, 100 + n_a, dtype=np.int64), n_t)
    fm8_ids = np.tile(np.array([17, 18, 22, 23] * 2, dtype=np.int64), n_t)
    ch_a = rng.standard_normal((nnz, 6)).astype(np.float32)
    ch_b = rng.standard_normal((nnz, 4)).astype(np.float32)
    ch_c = rng.standard_normal((nnz, 2)).astype(np.float32)
    # Exact real Wave 5E 16-col log-return/microstructure `prices` schema!
    px = np.zeros((nnz, 16), dtype=np.float32)
    px[:, 0] = (0.01 * rng.standard_normal(nnz)).astype(np.float32)
    px[:, 1] = np.abs(0.015 * rng.standard_normal(nnz)).astype(np.float32)
    adv = np.full((nnz,), 8e6, dtype=np.float32)
    rvol = np.full((nnz,), 0.018, dtype=np.float32)
    px[:, 2] = np.log1p(adv).astype(np.float32)
    px[:, 3] = rvol
    mod_mask = np.ones((nnz, 3), dtype=np.float32)
    y_true = (0.006 * ch_a[:, 0] + 0.01 * rng.standard_normal(nnz)).astype(np.float64)
    valid_m = np.ones((nnz,), dtype=np.bool_)
    slab_path = tmp_path / "real_us_ds2.v15b"

    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_path,
        market="US",
        era="DS2",
        breadth=n_a,
        day_int=days,
        row_ptr=row_ptr,
        col_idx=col_idx,
        asset_ids=asset_ids,
        fm8_partition_ids=fm8_ids,
        prices=px,
        channel_a_features=ch_a,
        channel_b_features=ch_b,
        channel_c_features=ch_c,
        adv_usd=adv,
        realized_vol=rvol,
        modality_mask=mod_mask,
        target_returns=y_true,
        target_valid_mask=valid_m,
        mat_day_h4_0=days + 2,
        y_o2o_unclipped_fp64=y_true,
        actual_train_end_day=16009,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )

    # Fail-closed on d_in mismatch (slab has 6+4+2=12 features, cfg asks 16)
    with pytest.raises(B.Wave5BridgeContractError, match="V15B_FEATURE_DIM_MISMATCH"):
        B.load_mode_a_v15b_panel_5(
            slab_path,
            B.FullStackWave5Config(
                families=("F1",),
                device="cpu",
                breadth=n_a,
                d_in=16,
            ),
        )

    # Real Wave 5E 16-col slab end-to-end training & causal price-path verification!
    cfg_real = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1", "F3"),
        device="cpu",
        breadth=n_a,
        d_in=12,
        d_model=16,
        n_phys_layers=2,
        seq_len=6,
        batch_sessions=4,
        epochs="auto",
        max_epochs_per_phase=2,
        seed=909,
        v15b_slab_path=str(slab_path),
    )
    loaded_p = B.load_mode_a_v15b_panel_5(slab_path, cfg_real)
    assert loaded_p.slab_schema == "wave5e_3ch_active_csr"
    assert float(loaded_p.bundle.y_train.abs().max().item()) > 1e-4
    assert loaded_p.prices_dev is not None and loaded_p.adv_usd_dev is not None
    # Verify 16-col prices[:,3]=rvol (0.018) did NOT corrupt reconstructed $100 prices!
    assert float(np.min(loaded_p.prices_dev)) >= 10.0

    rep = B.run_full_stack_campaign(cfg_real, work_dir=tmp_path / "real_work")
    assert rep["data_source"] == "wave5e_3ch_active_csr"
    assert rep["families_executed"] == ["F1", "F3"]
    for fam in ("F1", "F3"):
        fr = rep["results_by_family"][fam]
        assert fr["wave5e_5d_receipt"]["v15b_slab_path"] == str(slab_path)
        assert len(fr["autonomous_governor_decisions"]) >= 1
        assert fr["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0


def test_end_to_end_full_stack_all_5_families_real_diagnostics_and_telemetry(
    tmp_path: Path,
) -> None:
    bundle = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=6,
        seq_len=8,
        d_in=8,
        seed=707,
    )
    out_json = tmp_path / "wave5_full_stack_report.json"
    cfg = B.FullStackWave5Config(
        hardware_profile="gcp_2x_pro6000_192g",
        market="US",
        era="DS2",
        families=("F1", "F2", "F3", "F4", "F5"),
        device="cpu",
        breadth=6,
        d_in=8,
        d_model=16,
        n_phys_layers=2,
        seq_len=8,
        l2_passes=3,
        batch_sessions=4,
        epochs="auto",
        max_epochs_per_phase=1,
        seed=707,
        telemetry_dir=str(tmp_path / "telemetry"),
        output_json=str(out_json),
        switches=B.FullStackSwitches5(),
    )
    report = B.run_full_stack_campaign(
        cfg,
        bundle=bundle,
        work_dir=tmp_path / "work",
    )
    loaded = B.strict_json_loads(out_json.read_text(encoding="utf-8"))
    assert loaded["families_executed"] == ["F1", "F2", "F3", "F4", "F5"]
    assert len(loaded["report_sha256"]) == 64

    exp_phases = {
        "0_ridge_baseline",
        "1_phase1_pretrain_only",
        "2_phase1_2_sft_cmtl",
        "3_phase1_2_3_spec_crc",
        "4_phase1_2_3_4_deep_rl",
    }
    exp_blocks = {
        "block1_signal_quality",
        "block2_predictive_precision",
        "block3_directional",
        "block4_deflated_sharpe",
        "block5_cost_sensitivity",
        "block6_regime_slices",
    }
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        fr = report["results_by_family"][fam]
        assert fr["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
        assert fr["l2_star_cal"] in (2, 3)
        assert fr["f5_bank_size"] > 0
        assert set(fr["phases"].keys()) == exp_phases
        assert set(fr["delta_vs_ridge"].keys()) == exp_phases
        for pv in fr["phases"].values():
            assert set(pv.keys()) == exp_blocks
            assert 0.35 <= pv["block3_directional"]["tau_dir_cal"] <= 0.65
            assert set(pv["block6_regime_slices"]["slices"].keys()) == {
                "low_vol",
                "mid_vol",
                "high_vol",
            }
        # Real non-hardcoded governor diagnostics & best-CAL rollback receipt
        decs = fr["autonomous_governor_decisions"]
        assert len(decs) >= 1
        assert decs[0]["srank"] >= 1.0 and decs[0]["grad_snr"] > 0.0
        assert "best_cal_epoch" in fr["governor_best_cal_rollback"]
        assert fr["wave5e_5d_receipt"]["v15b_slab_verified"] is True
        assert fr["wave5e_5d_receipt"]["preflight_passed"] is True
        assert fr["wave5e_5d_receipt"]["zerocopy_sessions_streamed"] >= 1
        assert fr["wave5c_budget_receipt"]["within_91_eur_ceiling"] is True
        assert fr["wave5c_budget_receipt"]["budget_eur_cap"] <= 91.0
        assert fr["crc_adaptive_ess_receipt"]["applied_to_dev"] is True
        assert fr["optimizer_role_routing"]["so2_isolated_from_ns5"] is True
        rl = fr["phase4_wave4f_arena"]
        assert rl is not None and rl["max_dual_ledger_residual_femto"] == 0
        assert rl["frozen_sft_verified"] is True and rl["white_noise_turnover"] == 0.0
        assert rl["white_noise_passed"] is True
        assert rl["deadzone_mult_enforced"] >= 2.5
        assert rl["stateful_w_prev_queried_steps"] == 3 * 7
    assert len(list((tmp_path / "telemetry").rglob("*.jsonl"))) >= 5


def test_r3_cn_zero_trade_fx_parity_and_no_600pct_return() -> None:
    bundle_cn = B.build_synthetic_mode_a_bundle_5(
        market="CN",
        n_train=6,
        n_cal=10,
        n_dev=8,
        n_assets=6,
        seq_len=6,
        d_in=8,
        seed=1201,
    )
    model_cn = B.build_full_stack_family_model(
        family="F1",
        d_in=8,
        d_model=16,
        seq_len=6,
        seed=1201,
    )
    cfg_cn = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="CN",
        families=("F1",),
        device="cpu",
        breadth=6,
        d_in=8,
        d_model=16,
        seq_len=6,
        seed=1201,
        source_paths=("dataset_v15_mode_a/active_csr/CN",),
    )
    yc = bundle_cn.y_cal.numpy().astype(np.float64)
    yd = bundle_cn.y_dev.numpy().astype(np.float64)
    sc = bundle_cn.sigma_cal.numpy().astype(np.float64)
    sd = bundle_cn.sigma_dev.numpy().astype(np.float64)
    rl_cn = B.run_phase4_stateful_wave4f_arena(
        cfg=cfg_cn,
        family="F1",
        model=model_cn,
        bundle=bundle_cn,
        mu_cal=np.zeros_like(yc),
        sigma_cal=sc,
        mu_dev=np.zeros_like(yd),
        sigma_dev=sd,
    )
    assert rl_cn["max_dual_ledger_residual_femto"] == 0
    assert rl_cn["daily_turnover"] == 0.0
    assert rl_cn["sr_1x"] == 0.0
    assert rl_cn["realized_friction_usd"] == 0.0
    assert rl_cn["safety_margin_x"] == 0.0
    assert all(r == 0.0 for r in rl_cn["period_returns_1x"])


def test_r3_split_boundary_maturity_purge_and_4col_delist_ffill(
    tmp_path: Path,
) -> None:
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    # 1. Exact TRAIN_END=17149 / CAL_END=17531 / DEV=18625 boundary slab
    rng = np.random.default_rng(1202)
    days_b = np.concatenate(
        [
            np.arange(17140, 17150, dtype=np.int64),
            np.arange(17522, 17532, dtype=np.int64),
            np.arange(18618, 18626, dtype=np.int64),
        ]
    )
    n_t, n_a = int(days_b.size), 6
    nnz = n_t * n_a
    row_ptr = np.arange(0, (n_t + 1) * n_a, n_a, dtype=np.int64)
    col_idx = np.tile(np.arange(n_a, dtype=np.int64), n_t)
    asset_ids = np.tile(np.arange(200, 200 + n_a, dtype=np.int64), n_t)
    fm8_ids = np.tile(np.array([17, 18, 22, 23, 17, 18], dtype=np.int64), n_t)
    ch_a = rng.standard_normal((nnz, 6)).astype(np.float32)
    ch_b = rng.standard_normal((nnz, 4)).astype(np.float32)
    ch_c = rng.standard_normal((nnz, 2)).astype(np.float32)
    px16 = np.zeros((nnz, 16), dtype=np.float32)
    px16[:, 2] = np.log1p(5e6)
    px16[:, 3] = 0.018
    y_v = (0.005 * ch_a[:, 0] + 0.01 * rng.standard_normal(nnz)).astype(np.float64)
    slab_b = tmp_path / "boundary_17149_17531_18625.v15b"
    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_b,
        market="US",
        era="DS2",
        breadth=n_a,
        day_int=days_b,
        row_ptr=row_ptr,
        col_idx=col_idx,
        asset_ids=asset_ids,
        fm8_partition_ids=fm8_ids,
        prices=px16,
        channel_a_features=ch_a,
        channel_b_features=ch_b,
        channel_c_features=ch_c,
        adv_usd=np.full((nnz,), 5e6, dtype=np.float32),
        realized_vol=np.full((nnz,), 0.018, dtype=np.float32),
        modality_mask=np.ones((nnz, 3), dtype=np.float32),
        target_returns=y_v,
        target_valid_mask=np.ones((nnz,), dtype=np.bool_),
        mat_day_h4_0=days_b + 2,
        y_o2o_unclipped_fp64=y_v,
        actual_train_end_day=17149,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )
    cfg_b = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1",),
        device="cpu",
        breadth=n_a,
        d_in=12,
        d_model=16,
        seq_len=6,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1202,
        v15b_slab_path=str(slab_b),
    )
    lp = B.load_mode_a_v15b_panel_5(slab_b, cfg_b)
    b_p = lp.bundle
    assert int(b_p.mat_days_train[-1]) <= B.TRAIN_END_EPOCH_DAY
    assert int(b_p.mat_days_train[-1]) < int(b_p.origin_days_cal[0])
    assert int(b_p.mat_days_cal[-1]) <= B.CAL_END_EPOCH_DAY
    assert int(b_p.mat_days_cal[-1]) < int(b_p.origin_days_dev[0])
    assert int(b_p.mat_days_dev[-1]) <= B.MODE_A_DEV_MAX_DAY
    rep_b = B.run_full_stack_campaign(cfg_b, work_dir=tmp_path / "b_work")
    assert rep_b["results_by_family"]["F1"]["mode"] == "WAVE5_FULL_STACK_SOTA_ON"

    # 2. 4-col raw-dollar OHLC delisting forward-fill (NO fake $25 -> $100 jump!)
    days_d = np.concatenate(
        [
            np.arange(16000, 16008, dtype=np.int64),
            np.arange(17200, 17206, dtype=np.int64),
            np.arange(17600, 17606, dtype=np.int64),
        ]
    )
    rp_d = [0]
    ci_l, ai_l, fm_l, px_l = [], [], [], []
    ca_l, cb_l, cc_l, adv_l = [], [], [], []
    rv_l, mm_l, y_l, v_l = [], [], [], []
    for si in range(int(days_d.size)):
        # Asset 0 delists on the last DEV session!
        active_cols = [1, 2, 3] if si == int(days_d.size) - 1 else [0, 1, 2, 3]
        rp_d.append(rp_d[-1] + len(active_cols))
        for c in active_cols:
            ci_l.append(c)
            ai_l.append(300 + c)
            fm_l.append(17)
            px_l.append([25.0, 25.5, 24.5, 25.0])
            ca_l.append([0.1] * 6)
            cb_l.append([0.1] * 4)
            cc_l.append([0.1] * 2)
            adv_l.append(5e6)
            rv_l.append(0.015)
            mm_l.append([1.0, 1.0, 1.0])
            y_l.append(0.001)
            v_l.append(True)
    slab_d = tmp_path / "ohlc4_delist.v15b"
    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_d,
        market="US",
        era="DS2",
        breadth=4,
        day_int=days_d,
        row_ptr=np.asarray(rp_d, dtype=np.int64),
        col_idx=np.asarray(ci_l, dtype=np.int64),
        asset_ids=np.asarray(ai_l, dtype=np.int64),
        fm8_partition_ids=np.asarray(fm_l, dtype=np.int64),
        prices=np.asarray(px_l, dtype=np.float32),
        channel_a_features=np.asarray(ca_l, dtype=np.float32),
        channel_b_features=np.asarray(cb_l, dtype=np.float32),
        channel_c_features=np.asarray(cc_l, dtype=np.float32),
        adv_usd=np.asarray(adv_l, dtype=np.float32),
        realized_vol=np.asarray(rv_l, dtype=np.float32),
        modality_mask=np.asarray(mm_l, dtype=np.float32),
        target_returns=np.asarray(y_l, dtype=np.float64),
        target_valid_mask=np.asarray(v_l, dtype=np.bool_),
        mat_day_h4_0=days_d + 2,
        y_o2o_unclipped_fp64=np.asarray(y_l, dtype=np.float64),
        actual_train_end_day=16007,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )
    cfg_d = B.FullStackWave5Config(
        families=("F1",),
        device="cpu",
        breadth=4,
        d_in=12,
        v15b_slab_path=str(slab_d),
    )
    lp_d = B.load_mode_a_v15b_panel_5(slab_d, cfg_d)
    assert lp_d.prices_dev is not None
    assert float(lp_d.prices_dev[-1, 0]) == 25.0
    assert int(lp_d.bundle.fm8_dev[-1, 0].item()) == -1


def test_r3_conformal_picp90_gaussian_preservation_and_w_sum_guard() -> None:
    rt = B._import_runtime_stack()
    rng = np.random.default_rng(1203)
    s_cal, s_dev, n_a = 80, 80, 100
    sig_val = 0.02
    y_cal = rng.normal(0.0, sig_val, size=(s_cal, n_a))
    y_dev = rng.normal(0.0, sig_val, size=(s_dev, n_a))
    mu_cal = np.zeros_like(y_cal)
    mu_dev = np.zeros_like(y_dev)
    sig_cal = np.full_like(y_cal, sig_val)
    sig_dev = np.full_like(y_dev, sig_val)
    fm8_cal = np.full((s_cal, n_a), 17, dtype=np.int64)
    fm8_dev = np.full((s_dev, n_a), 17, dtype=np.int64)
    v_cal = np.ones((s_cal, n_a), dtype=bool)
    v_dev = np.ones((s_dev, n_a), dtype=bool)
    md_cal = np.arange(17202, 17202 + s_cal, dtype=np.int64)
    od_dev = np.arange(17600, 17600 + s_dev, dtype=np.int64)
    md_dev = od_dev + 2
    cfg = B.FullStackWave5Config(crc_alpha=0.10, crc_h_init=0.35, crc_target_ess=100.0)
    p3_sig, rec = B._apply_session_crc_cal_to_dev(
        rt,
        cfg,
        y_cal,
        mu_cal,
        sig_cal,
        sig_cal,
        fm8_cal,
        v_cal,
        md_cal,
        y_dev,
        mu_dev,
        sig_dev,
        sig_dev,
        fm8_dev,
        v_dev,
        od_dev,
        md_dev,
    )
    z90 = 1.6448536269514722
    picp_after = float(np.mean(np.abs(y_dev - mu_dev) <= z90 * p3_sig))
    assert 0.87 <= picp_after <= 0.94
    assert 0.85 <= float(rec["mean_q_scale_dev"]) <= 1.15

    # OOD regime shift: w_sum guard must prevent Kish ESS spoofing onto r_max!
    m = 200
    h_reg = rng.normal(0.0, 0.2, size=(m, 2))
    h_res = np.full((m,), 0.5, dtype=np.float64)
    h_res[0] = 99.0
    h_mat = np.arange(16000, 16000 + m, dtype=np.int64)
    ood = B.calibrate_adaptive_ess_crc3n(
        h_res,
        h_reg,
        h_mat,
        np.array([[4.0, 4.0]], dtype=np.float64),
        cur_day=16300,
        alpha=0.10,
        h_init=0.35,
        target_ess=100.0,
    )
    assert ood["w_sum_min"] >= 99.0
    assert float(ood["q_hat"].max().item()) < 5.0


def test_r3_sparse_active_csr_masked_cal_r2_and_multi_fm8_f5_bank() -> None:
    rt = B._import_runtime_stack()
    rng = np.random.default_rng(1204)
    s_cal, n_a, d_m = 10, 8, 16
    v_cal = np.zeros((s_cal, n_a), dtype=bool)
    v_cal[:, :3] = True  # active_frac = 0.375
    y_cal = np.zeros((s_cal, n_a), dtype=np.float64)
    y_cal[v_cal] = rng.normal(0.0, 0.02, size=int(np.sum(v_cal)))
    mu_oracle = np.full((s_cal, n_a), 5.0, dtype=np.float64)
    mu_oracle[v_cal] = y_cal[v_cal]
    cmse, ccrps, cal_r2 = B._compute_masked_cal_diagnostics(
        np,
        mu_oracle,
        y_cal,
        v_cal,
    )
    assert abs(cal_r2 - 1.0) < 1e-12
    assert float(np.max(cmse)) == 0.0 and float(np.max(ccrps)) == 0.0

    h_cal = rng.normal(0.0, 1.0, size=(s_cal, n_a, d_m))
    h_cal[~v_cal] = 1e6
    srank_m, dorm_m = B._compute_real_latent_health(np, h_cal, v_cal=v_cal)
    assert srank_m > 1.5 and dorm_m < 50.0

    # Multi-partition FM-8 = [17, 18, 22, 23] F5 bank must cover ALL 4 partitions!
    h_hist = rng.normal(0.0, 1.0, size=(20, 8, d_m))
    row_fm8 = np.array([17, 18, 22, 23, 17, 18, 22, 23], dtype=np.int64)
    fm8_hist = np.tile(row_fm8, (20, 1))
    vm_hist = np.ones((20, 8), dtype=bool)
    od_hist = np.arange(15500, 15520, dtype=np.int64)
    bank = B._build_causal_f5_bank(rt, h_hist, fm8_hist, vm_hist, od_hist, od_hist + 2)
    bank_codes = set(bank["fm8"].tolist())
    assert bank_codes == {17, 18, 22, 23}
    assert bank["keys"].shape[0] <= 256


def test_r4_segmented_wave5e_dual_era_slabs_ds2_ds1_and_ds1_to_ds2(
    tmp_path: Path,
) -> None:
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    # Real `#1837` segmented Pre+Post-Reserve 3-channel `.v15b` slab (15+12+5=32 feats)
    pre_days = np.arange(13125, 13145, dtype=np.int64)  # 20 DS1 sessions (< 13149)
    post_tr = np.arange(17135, 17145, dtype=np.int64)  # 10 DS2 TRAIN (mat <= 17149)
    post_ca = np.arange(17515, 17523, dtype=np.int64)  # 8 DS2 CAL (mat <= 17531)
    post_dv = np.arange(18615, 18623, dtype=np.int64)  # 8 DS2 DEV (mat <= 18627)
    days_seg = np.concatenate([pre_days, post_tr, post_ca, post_dv])
    seg_start = np.zeros((int(days_seg.size),), dtype=np.bool_)
    seg_start[0] = True
    seg_start[int(pre_days.size)] = True  # Explicit post-Reserve segment start!

    n_s, n_a = int(days_seg.size), 6
    n_tot = n_s * n_a
    rng = np.random.default_rng(1401)
    ch_a = np.empty((n_tot, 15), dtype=np.float32)
    ch_b = np.empty((n_tot, 12), dtype=np.float32)
    ch_c = np.empty((n_tot, 5), dtype=np.float32)
    px = np.empty((n_tot, 4), dtype=np.float32)
    for si, d_val in enumerate(days_seg.tolist()):
        r0, r1 = si * n_a, (si + 1) * n_a
        is_pre = int(d_val) < B.RESERVE_START_EPOCH_DAY
        base_f = -10.0 if is_pre else 2.0
        base_p = 20.0 if is_pre else 95.0
        ch_a[r0:r1] = base_f + 0.05 * rng.standard_normal((n_a, 15)).astype(np.float32)
        ch_b[r0:r1] = base_f + 0.05 * rng.standard_normal((n_a, 12)).astype(np.float32)
        ch_c[r0:r1] = base_f + 0.05 * rng.standard_normal((n_a, 5)).astype(np.float32)
        px[r0:r1] = base_p

    y_fp64 = (0.002 * rng.standard_normal(n_tot)).astype(np.float64)
    slab_seg = tmp_path / "segmented_dual_era_32f.v15b"
    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_seg,
        market="US",
        era="DS2",
        breadth=n_a,
        day_int=days_seg,
        row_ptr=np.arange(0, (n_s + 1) * n_a, n_a, dtype=np.int64),
        col_idx=np.tile(np.arange(n_a, dtype=np.int64), n_s),
        asset_ids=np.tile(np.arange(100, 100 + n_a, dtype=np.int64), n_s),
        fm8_partition_ids=np.full((n_tot,), 17, dtype=np.int64),
        prices=px,
        channel_a_features=ch_a,
        channel_b_features=ch_b,
        channel_c_features=ch_c,
        adv_usd=np.full((n_tot,), 8e6, dtype=np.float32),
        realized_vol=np.full((n_tot,), 0.015, dtype=np.float32),
        modality_mask=np.ones((n_tot, 3), dtype=np.float32),
        target_returns=y_fp64,
        target_valid_mask=np.ones((n_tot,), dtype=np.bool_),
        mat_day_h4_0=days_seg + 2,
        y_o2o_unclipped_fp64=y_fp64,
        is_segment_start=seg_start,
        allow_segmented_pre_post_reserve=True,
        actual_train_end_day=int(post_tr[-1]),
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )

    # A. DS2 on `#1837` segmented slab with auto-inferred `--d-in 0` (15+12+5 = 32)
    cfg_ds2 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1",),
        device="cpu",
        breadth=n_a,
        d_in=0,
        d_model=16,
        seq_len=6,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1402,
        v15b_slab_path=str(slab_seg),
    )
    lp_ds2 = B.load_mode_a_v15b_panel_5(slab_seg, cfg_ds2)
    assert lp_ds2.bundle.x_train.shape[-1] == 32
    assert int(lp_ds2.bundle.origin_days_train[0]) > B.RESERVE_END_EPOCH_DAY
    assert float(lp_ds2.bundle.x_train.min().item()) > 0.0
    rep_ds2 = B.run_full_stack_campaign(cfg_ds2, work_dir=tmp_path / "ds2_work")
    f1_ds2 = rep_ds2["results_by_family"]["F1"]
    assert f1_ds2["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
    assert f1_ds2["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0
    assert f1_ds2["wave5e_5d_receipt"]["preflight_passed"] is True

    # B. DS1_TO_DS2 on SAME `#1837` segmented slab (`0` Reserve bridging!)
    cfg_x = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS1_TO_DS2",
        families=("F1",),
        device="cpu",
        breadth=n_a,
        d_in=0,
        d_model=16,
        seq_len=6,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1403,
        v15b_slab_path=str(slab_seg),
    )
    lp_x = B.load_mode_a_v15b_panel_5(slab_seg, cfg_x)
    assert lp_x.bundle.x_train.shape[-1] == 32
    assert int(lp_x.bundle.mat_days_train[-1]) < B.RESERVE_START_EPOCH_DAY
    assert int(lp_x.bundle.origin_days_cal[0]) > B.RESERVE_END_EPOCH_DAY
    assert int(lp_x.bundle.mat_days_cal[-1]) <= B.CAL_END_EPOCH_DAY
    assert int(lp_x.bundle.origin_days_dev[0]) > B.CAL_END_EPOCH_DAY
    assert float(lp_x.bundle.x_cal.min().item()) > 0.0
    assert lp_x.prices_cal is not None and float(lp_x.prices_cal.min()) >= 90.0
    rep_x = B.run_full_stack_campaign(cfg_x, work_dir=tmp_path / "xera_work")
    f1_x = rep_x["results_by_family"]["F1"]
    assert f1_x["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
    assert f1_x["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0

    # C. DS1 on SAME `#1837` segmented slab
    cfg_ds1 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS1",
        families=("F1",),
        device="cpu",
        breadth=n_a,
        d_in=0,
        d_model=16,
        seq_len=4,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1404,
        v15b_slab_path=str(slab_seg),
    )
    lp_ds1 = B.load_mode_a_v15b_panel_5(slab_seg, cfg_ds1)
    assert int(lp_ds1.bundle.mat_days_dev[-1]) < B.RESERVE_START_EPOCH_DAY

    # D. Fail-closed on missing or False `is_segment_start` + multi-horizon Reserve wall
    with pytest.raises(B.Wave5BridgeSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        B._validate_segmented_slab_days_5(np, days_seg, days_seg + 2, None)
    with pytest.raises(B.Wave5BridgeSealError, match="RESERVE_BRIDGING_FORBIDDEN"):
        B._validate_segmented_slab_days_5(
            np,
            days_seg,
            days_seg + 2,
            np.zeros_like(seg_start),
        )
    od_gap = np.array([13143, 13144, 13145, 13146, 14610, 14611, 14612, 14613])
    with pytest.raises(B.Wave5BridgeSealError, match="RESERVE_BRIDGING"):
        B.build_matured_multihorizon_targets_fp64(
            np.full((8, 2), 0.01, dtype=np.float64),
            np.ones((8, 2), dtype=bool),
            od_gap,
            od_gap + 2,
            cutoff_day=18627,
        )


def test_r4_ds1_1926_negative_and_zero_epoch_days_epochs3_all_5_families(
    tmp_path: Path,
) -> None:
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    # Real DS1 `.v15b` slab starting at 1926 (-16070) and spanning -1, 0, +1 (1970)
    days_1926 = np.concatenate(
        [
            np.arange(-16070, -16049, dtype=np.int64),
            np.array([-4], dtype=np.int64),
            np.arange(-1, 6, dtype=np.int64),
            np.arange(14, 22, dtype=np.int64),
        ]
    )
    n_s, n_a = int(days_1926.size), 6
    n_tot = n_s * n_a
    rng = np.random.default_rng(1410)
    y_fp64 = (0.002 * rng.standard_normal(n_tot)).astype(np.float64)
    slab_1926 = tmp_path / "ds1_1926_zero_day_32f.v15b"
    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_1926,
        market="US",
        era="DS1",
        breadth=n_a,
        day_int=days_1926,
        row_ptr=np.arange(0, (n_s + 1) * n_a, n_a, dtype=np.int64),
        col_idx=np.tile(np.arange(n_a, dtype=np.int64), n_s),
        asset_ids=np.tile(np.arange(200, 200 + n_a, dtype=np.int64), n_s),
        fm8_partition_ids=np.full((n_tot,), 17, dtype=np.int64),
        prices=np.full((n_tot, 4), 45.0, dtype=np.float32),
        channel_a_features=rng.standard_normal((n_tot, 15)).astype(np.float32),
        channel_b_features=rng.standard_normal((n_tot, 12)).astype(np.float32),
        channel_c_features=rng.standard_normal((n_tot, 5)).astype(np.float32),
        adv_usd=np.full((n_tot,), 5e6, dtype=np.float32),
        realized_vol=np.full((n_tot,), 0.015, dtype=np.float32),
        modality_mask=np.ones((n_tot, 3), dtype=np.float32),
        target_returns=y_fp64,
        target_valid_mask=np.ones((n_tot,), dtype=np.bool_),
        mat_day_h4_0=days_1926 + 2,
        y_o2o_unclipped_fp64=y_fp64,
        actual_train_end_day=-4,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )

    cfg_1926 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS1",
        families=B.CANONICAL_FAMILIES,
        device="cpu",
        breadth=n_a,
        d_in=0,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=4,
        epochs="3",
        max_epochs_per_phase=3,
        seed=1411,
        v15b_slab_path=str(slab_1926),
    )
    lp_1926 = B.load_mode_a_v15b_panel_5(slab_1926, cfg_1926)
    assert lp_1926.bundle.x_train.shape[-1] == 32
    assert int(lp_1926.bundle.origin_days_train[0]) == -16070
    assert 0 in lp_1926.bundle.origin_days_cal.tolist()
    rep_1926 = B.run_full_stack_campaign(cfg_1926, work_dir=tmp_path / "ds1_1926_work")
    assert len(rep_1926["families_executed"]) == 5
    for fam in B.CANONICAL_FAMILIES:
        fr = rep_1926["results_by_family"][fam]
        assert fr["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
        assert len(fr["autonomous_governor_decisions"]) == 3
        assert fr["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0
        b2 = fr["phases"]["4_phase1_2_3_4_deep_rl"]["block2_predictive_precision"]
        assert math.isfinite(float(b2["oos_r2_zero"]))
        assert math.isfinite(float(b2["crps"]))

    # DS1_TO_DS2 starting at 1926 (-16070) for epochs="3" across ALL 5 families
    b_xera = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=6,
        seq_len=4,
        d_in=12,
        seed=1412,
        era="DS1_TO_DS2",
        ds1_start_day=-16070,
    )
    assert int(b_xera.origin_days_train[0]) == -16070
    assert int(b_xera.origin_days_cal[0]) > B.RESERVE_END_EPOCH_DAY
    cfg_x3 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS1_TO_DS2",
        families=B.CANONICAL_FAMILIES,
        device="cpu",
        breadth=6,
        d_in=0,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=4,
        epochs="3",
        max_epochs_per_phase=3,
        seed=1412,
    )
    rep_x3 = B.run_full_stack_campaign(
        cfg_x3,
        bundle=b_xera,
        work_dir=tmp_path / "xera_ep3_work",
    )
    for fam in B.CANONICAL_FAMILIES:
        fr = rep_x3["results_by_family"][fam]
        assert len(fr["autonomous_governor_decisions"]) == 3
        assert fr["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0


def test_r4_spectral_mup_readout_router_breadth_critic_and_crc_n100(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A. Spectral muP 1/D readout/router param_group scaling at d_model=512
    class _MiniMuPNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = torch.nn.Linear(16, 16, bias=False)
            self.readout_head = torch.nn.Linear(16, 2, bias=True)
            self.router_gate = torch.nn.Linear(16, 4, bias=False)
            self.so2_phase = torch.nn.Parameter(torch.zeros(16))

    net = _MiniMuPNet()
    opt = B.RoleRoutedCautiousOptimizer5(
        net.named_parameters(),
        lr_matrix=2e-3,
        lr_adamw=1e-3,
        weight_decay=1e-2,
        enable_normuon=True,
        d_model=512,
    )
    rec = opt.routing_receipt()
    assert abs(float(rec["mup_inv_d_scale"]) - 0.5) < 1e-12
    assert int(rec["readout_count"]) == 2
    assert int(rec["router_gate_count"]) == 1
    assert opt._normuon is not None
    assert opt._normuon.param_groups[0]["use_muon"] is True
    by_id = {id(p): (lr, wd) for p, lr, wd in opt._adamw_meta}
    assert abs(by_id[id(net.readout_head.weight)][0] - 5e-4) < 1e-12
    assert abs(by_id[id(net.readout_head.weight)][1] - 1e-2) < 1e-12
    assert abs(by_id[id(net.readout_head.bias)][0] - 5e-4) < 1e-12
    assert by_id[id(net.readout_head.bias)][1] == 0.0
    assert abs(by_id[id(net.router_gate.weight)][0] - 2.5e-4) < 1e-12
    assert by_id[id(net.router_gate.weight)][1] == 0.0
    assert abs(by_id[id(net.so2_phase)][0] - 1e-3) < 1e-12
    assert by_id[id(net.so2_phase)][1] == 0.0

    x_t = torch.randn(4, 16)
    h_t = net.trunk(x_t) + net.so2_phase
    loss_t = net.readout_head(h_t).pow(2).mean() + net.router_gate(h_t).pow(2).mean()
    opt.zero_grad()
    loss_t.backward()
    opt.step()
    for p in net.parameters():
        assert bool(torch.isfinite(p).all().item())

    # Atomic NaN guard across BOTH NorMuon AND AdamW (`[1926-P1-02]`)
    snap_tr = net.trunk.weight.detach().clone()
    snap_ro = net.readout_head.weight.detach().clone()
    opt.zero_grad()
    (net.readout_head(net.trunk(x_t)).pow(2).mean()).backward()
    assert net.trunk.weight.grad is not None
    net.trunk.weight.grad[0, 0] = float("nan")
    opt.step()
    assert torch.equal(net.trunk.weight.detach(), snap_tr)
    assert torch.equal(net.readout_head.weight.detach(), snap_ro)
    assert opt.nonfinite_grad_skips >= 1

    # Pure AdamW 2D hidden trunk also scales as 1/D (`[CARBON-1839-P1-1]`)
    opt_aw = B.RoleRoutedCautiousOptimizer5(
        net.named_parameters(),
        lr_adamw=1e-3,
        enable_normuon=False,
        d_model=512,
    )
    by_id_aw = {id(p): (lr, wd) for p, lr, wd in opt_aw._adamw_meta}
    assert abs(by_id_aw[id(net.trunk.weight)][0] - 5e-4) < 1e-12
    assert int(opt_aw.routing_receipt()["adamw_2d_trunk_count"]) == 1

    # Contiguous 26-session `DS1_CN` maturity-span split (`[1926-P0-05]`)
    d26 = np.arange(10925, 10951, dtype=np.int64)
    m26 = d26 + 2
    itr26, ica26, idv26 = B._split_era_indices(
        np,
        d26,
        m26,
        "DS1",
        B.FullStackWave5Config(era="DS1"),
    )
    assert itr26.size >= 4 and ica26.size >= 4 and idv26.size >= 4
    assert int(m26[ica26[0]]) < int(d26[ica26[-1]])
    assert int(m26[ica26[-1]]) < int(d26[idv26[0]])

    # B. CLI `--use-breadth-invariant-critic` & `--d-in 0` + live Phase-4 critic wiring
    rc = B.main(["--dry-run", "--use-breadth-invariant-critic", "--era", "DS1_TO_DS2"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["d_in"] == 0
    assert plan["use_breadth_invariant_critic"] is True
    assert plan["era"] == "DS1_TO_DS2"

    cfg_bi = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS2",
        families=("F1",),
        device="cpu",
        breadth=8,
        d_in=0,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1415,
        use_breadth_invariant_critic=True,
    )
    b_bi = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=8,
        seq_len=4,
        d_in=12,
        seed=1415,
    )
    rt = B._import_runtime_stack()
    mod_bi = B.build_full_stack_family_model(
        rt=rt,
        family="F1",
        d_in=12,
        d_model=16,
        seq_len=4,
        n_phys_layers=1,
        l2_passes=2,
        d_star_fracdiff=0.3,
        switches=cfg_bi.switches,
        seed=1415,
    )
    rng_bi = np.random.default_rng(1416)
    rl_bi = B.run_phase4_stateful_wave4f_arena(
        cfg=cfg_bi,
        family="F1",
        model=mod_bi,
        bundle=b_bi,
        mu_cal=rng_bi.normal(0.0, 0.004, size=(8, 8)),
        sigma_cal=np.full((8, 8), 0.015, dtype=np.float64),
        mu_dev=rng_bi.normal(0.0, 0.004, size=(8, 8)),
        sigma_dev=np.full((8, 8), 0.015, dtype=np.float64),
        rt=rt,
    )
    assert rl_bi["use_breadth_invariant_critic"] is True
    assert rl_bi["rl_cal_training"]["n_rl_updates"] >= 1
    assert rl_bi["max_dual_ledger_residual_femto"] == 0

    # C. `calibrate_adaptive_ess_crc3n` at exact n_mat == 100 (`n_escalations < 16`!)
    rng_c = np.random.default_rng(1417)
    m_c = 100
    out_c = B.calibrate_adaptive_ess_crc3n(
        np.abs(rng_c.normal(0.0, 1.0, size=(m_c,))),
        rng_c.normal(0.0, 0.25, size=(m_c, 2)),
        np.arange(16000, 16000 + m_c, dtype=np.int64),
        np.zeros((1, 2), dtype=np.float64),
        cur_day=16200,
        alpha=0.10,
        h_init=0.35,
        target_ess=100.0,
    )
    assert int(out_c["n_escalations"]) < 16
    assert float(out_c["ess"].min().item()) >= 80.0
    assert float(out_c["q_hat"].max().item()) < 5.0


def test_r5_window2_continuous_expanding_all_5_families_profiles_and_crypto(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mars_titan.ops import (
        wave5d_blackwell_baremetal_zerocopy_and_profiler as w5d,
    )

    assert B.Wave5CampaignConfig is B.FullStackWave5Config
    cli_w2 = ["--dry-run", "--protocol-mode", "continuous_expanding", "--era", "DS1"]
    rc = B.main(cli_w2)
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["protocol_mode"] == "continuous_expanding"

    with pytest.raises(B.Wave5BridgeSealError, match="INVALID_PROTOCOL_MODE"):
        B.FullStackWave5Config(protocol_mode="invalid_mode")  # type: ignore[arg-type]

    # Default mode_a_reserve_sealed STILL rejects [13149..14609]!
    with pytest.raises(B.Wave5BridgeSealError, match="FORBIDDEN_RANGE"):
        B.validate_mode_a_days_5([13148, 13880, 14610])
    # Window 2 continuous_expanding STILL blocks pre-1926, EVAL (18628), Mode B (19723)!
    for bad_d in (-16072, 18628, 19723):
        with pytest.raises(B.Wave5BridgeSealError):
            B.validate_mode_a_days_5(
                [13880, bad_d] if bad_d > 0 else [bad_d, 13880],
                protocol_mode="continuous_expanding",
            )

    # Build a REAL Window-2 continuous `.v15b` slab spanning 1926 -> 2006..2009 -> 2020
    d_tr = np.concatenate(
        [
            np.arange(-16070, -16065, dtype=np.int64),
            np.array([13149, 13514, 13880, 14137, 14609], dtype=np.int64),
            np.arange(16420, 16424, dtype=np.int64),
        ]
    )
    d_ca = np.arange(16440, 16448, dtype=np.int64)
    d_dv = np.arange(17540, 17548, dtype=np.int64)
    days_w2 = np.concatenate([d_tr, d_ca, d_dv])
    n_s, n_a, d_f = int(days_w2.size), 6, 12
    nnz = n_s * n_a
    rng = np.random.default_rng(1501)
    feats = rng.standard_normal((nnz, d_f)).astype(np.float32)
    y_fp64 = (0.004 * feats[:, 0] + 0.006 * rng.standard_normal(nnz)).astype(np.float64)
    slab_w2 = tmp_path / "window2_continuous_1926_2020.v15b"
    w5d.build_active_csr_v15b_slab_5d(
        slab_w2,
        epoch_days=days_w2,
        row_ptr=np.arange(0, (n_s + 1) * n_a, n_a, dtype=np.int64),
        features_fp32=feats,
        asset_ids_i64=np.tile(np.arange(100, 100 + n_a, dtype=np.int64), n_s),
        fm8_partition_ids_i64=np.full((nnz,), 17, dtype=np.int64),
        market="US",
        era="DS2",
        actual_train_end_day=int(d_tr[-1]),
        source_names=("dataset_v15_mode_a/active_csr/US",),
        cpu_eval_tape={
            "mat_day_h4_0": days_w2 + 2,
            "y_o2o_unclipped_fp64": y_fp64,
            "target_valid_mask": np.ones((nnz,), dtype=np.uint8),
        },
        protocol_mode="continuous_expanding",
    )

    # Default mode_a_reserve_sealed MUST reject the Window-2 slab!
    cfg_sealed = B.FullStackWave5Config(
        market="US",
        era="DS2",
        protocol_mode="mode_a_reserve_sealed",
        families=("F1",),
        device="cpu",
        breadth=n_a,
        d_in=0,
        v15b_slab_path=str(slab_w2),
    )
    with pytest.raises((B.Wave5BridgeSealError, w5d.Wave5DSealError)):
        B.load_mode_a_v15b_panel_5(slab_w2, cfg_sealed)

    # Window 2 continuous_expanding runs ALL 5 families cleanly with optimal profiles!
    cfg_w2 = B.FullStackWave5Config(
        hardware_profile="rtx5050_8g",
        market="US",
        era="DS1",
        protocol_mode="continuous_expanding",
        families=B.CANONICAL_FAMILIES,
        device="cpu",
        breadth=n_a,
        d_in=0,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1502,
        v15b_slab_path=str(slab_w2),
    )
    lp_w2 = B.load_mode_a_v15b_panel_5(slab_w2, cfg_w2)
    assert int(lp_w2.bundle.origin_days_train[0]) == -16070
    assert 13880 in lp_w2.bundle.origin_days_train.tolist()
    assert int(lp_w2.bundle.mat_days_train[-1]) <= B.WINDOW2_US_CN_TRAIN_END_DAY
    assert int(lp_w2.bundle.origin_days_cal[0]) > B.WINDOW2_US_CN_TRAIN_END_DAY
    assert int(lp_w2.bundle.mat_days_cal[-1]) <= B.WINDOW2_US_CN_CAL_END_DAY
    assert int(lp_w2.bundle.origin_days_dev[0]) > B.WINDOW2_US_CN_CAL_END_DAY
    assert int(lp_w2.bundle.mat_days_dev[-1]) <= B.WINDOW2_DEV_MAX_DAY

    rep_w2 = B.run_full_stack_campaign(cfg_w2, work_dir=tmp_path / "w2_all5_work")
    assert rep_w2["protocol_mode"] == "continuous_expanding"
    for fam in B.CANONICAL_FAMILIES:
        fr = rep_w2["results_by_family"][fam]
        assert fr["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
        assert fr["protocol_mode"] == "continuous_expanding"
        assert fr["wave5e_5d_receipt"]["protocol_mode"] == "continuous_expanding"
        assert fr["crc_adaptive_ess_receipt"]["protocol_mode"] == "continuous_expanding"
        assert fr["phase4_wave4f_arena"]["protocol_mode"] == "continuous_expanding"
        assert fr["phase4_wave4f_arena"]["max_dual_ledger_residual_femto"] == 0
        prof = fr["family_optimal_phase_profile"]
        assert prof["family"] == fam
        assert bool(prof["enable_psgd_kron"]) is (fam == "F4")

    # CRYPTO Window-2 boundaries (TRAIN<=17149, CAL=17150..17896, DEV=17897..18627)
    d_cry = np.concatenate(
        [
            np.arange(17135, 17145, dtype=np.int64),
            np.arange(17880, 17888, dtype=np.int64),
            np.arange(18610, 18618, dtype=np.int64),
        ]
    )
    cfg_cry = B.FullStackWave5Config(
        market="CRYPTO",
        era="DS2",
        protocol_mode="continuous_expanding",
        families=("F1",),
        device="cpu",
        breadth=6,
        d_in=12,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1503,
        synthetic_smoke=True,
        switches=B.FullStackSwitches5.all_disabled(),
        source_paths=("dataset_v15_mode_a/active_csr/CRYPTO",),
    )
    itr_c, ica_c, idv_c = B._split_era_indices(np, d_cry, d_cry + 2, "DS2", cfg_cry)
    assert int((d_cry + 2)[itr_c[-1]]) <= B.WINDOW2_CRYPTO_TRAIN_END_DAY
    assert int(d_cry[ica_c[0]]) > B.WINDOW2_CRYPTO_TRAIN_END_DAY
    assert int((d_cry + 2)[ica_c[-1]]) <= B.WINDOW2_CRYPTO_CAL_END_DAY
    assert int(d_cry[idv_c[0]]) > B.WINDOW2_CRYPTO_CAL_END_DAY

    # Verify all_off() remains 0-ULP Wave 5B untouched under Window 2!
    b_cry = B.build_synthetic_mode_a_bundle_5(
        market="CRYPTO",
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=6,
        seq_len=4,
        d_in=12,
        seed=1503,
        protocol_mode="continuous_expanding",
    )
    rep_off_w2 = B.run_full_stack_campaign(
        cfg_cry,
        bundle=b_cry,
        work_dir=tmp_path / "w2_cry_off",
    )
    fr_off = rep_off_w2["results_by_family"]["F1"]
    assert rep_off_w2["protocol_mode"] == "continuous_expanding"
    assert fr_off["mode"] == "WAVE5B_BASELINE_0ULP_OFF"
    assert fr_off["protocol_mode"] == "continuous_expanding"
    assert "family_optimal_phase_profile" not in fr_off


def test_r6_p0_1_jepa_target_shift_cutoff_and_reserve_guards() -> None:
    """[R5-P0-1]: Phase-1 Prior-JEPA predicts sj == si + h (never sj == si)."""
    rt = B._import_runtime_stack()
    b_syn = B.build_synthetic_mode_a_bundle_5(
        market="US",
        n_train=30,
        n_cal=8,
        n_dev=8,
        n_assets=4,
        seq_len=4,
        d_in=8,
        seed=1601,
    )
    model = B.build_full_stack_family_model(
        rt=rt,
        family="F2",
        d_in=8,
        d_model=16,
        seq_len=4,
        n_phys_layers=1,
        l2_passes=2,
        seed=1601,
    )
    ema = B.build_full_stack_family_model(
        rt=rt,
        family="F2",
        d_in=8,
        d_model=16,
        seq_len=4,
        n_phys_layers=1,
        l2_passes=2,
        seed=1601,
    ).eval()
    od_tr = b_syn.origin_days_train
    tr_cut = int(od_tr[-1])
    mh_tr = B.build_matured_multihorizon_targets_fp64(
        b_syn.y_train.numpy(),
        b_syn.valid_train.numpy(),
        od_tr,
        b_syn.mat_days_train,
        cutoff_day=tr_cut,
    )
    seen_targets: list[tuple[int, int]] = []
    orig_enc = ema.encode_full_sequence

    def _spy_ema(x_t: Any, **kw: Any) -> dict[str, Any]:
        cday = int(kw["cur_day"])
        matches = np.flatnonzero(od_tr == cday)
        assert matches.size == 1
        seen_targets.append((cday, int(matches[0])))
        return orig_enc(x_t, **kw)

    ema.encode_full_sequence = _spy_ema
    loss = B._compute_jepa_multihorizon_loss(
        torch,
        model,
        ema,
        b_syn,
        "train",
        mh_tr,
        [0, 1, 2],
        2,
        torch.device("cpu"),
        1601,
    )
    assert torch.isfinite(loss)
    assert len(seen_targets) > 0
    # For si=0, all 4 horizons (1, 5, 10, 21) MUST map to sj = (1, 5, 10, 21), NEVER 0!
    first_four_sj = [sj for _, sj in seen_targets[:4]]
    assert first_four_sj == [1, 5, 10, 21]
    assert seen_targets[4][1] == 2  # si=1, h=1 -> sj=2 (never sj==1)
    assert all(day <= tr_cut for day, _ in seen_targets)

    # Tight cutoff_day strictly blocks sj with od_arr[sj] > cutoff_day!
    seen_targets.clear()
    tight_cut = int(od_tr[4])
    mh_tight = dict(mh_tr)
    mh_tight["cutoff_day"] = tight_cut
    loss_t = B._compute_jepa_multihorizon_loss(
        torch,
        model,
        ema,
        b_syn,
        "train",
        mh_tight,
        [0],
        2,
        torch.device("cpu"),
        1601,
    )
    assert torch.isfinite(loss_t)
    assert [sj for _, sj in seen_targets] == [1]
    assert all(day <= tight_cut for day, _ in seen_targets)


def test_r6_p0_2_sparse_masked_sft_spec_zero_dilution_and_nan_immunity(
    tmp_path: Path,
) -> None:
    """[R5-P0-2]: 1.000x sparse/dense grad invariance, 0 inactive vr grad, NaN-safe."""
    rt = B._import_runtime_stack()
    dev = torch.device("cpu")

    def _run_probe(
        n_assets: int,
        active_count: int,
        poison_nan: bool,
    ) -> tuple[float, float, float]:
        class _ProbeModel(torch.nn.Module):
            def __init__(self, n_a: int) -> None:
                super().__init__()
                self.d_model = 8
                p0 = torch.full((1, n_a), 0.20, dtype=torch.float32)
                s0 = torch.full((1, n_a), 0.08, dtype=torch.float32)
                self.mu_p = torch.nn.Parameter(p0)
                self.sig_p = torch.nn.Parameter(s0)

            def forward(self, x: Any, **kw: Any) -> dict[str, Any]:
                b, n_a = x.shape[0], x.shape[1]
                return {
                    "h_cur": torch.zeros((b, n_a, self.d_model), dtype=torch.float32),
                    "z_prior": torch.zeros((b, n_a, self.d_model), dtype=torch.float32),
                    "aux_loss": torch.zeros((), dtype=torch.float32),
                    "mu": self.mu_p,
                    "sigma": self.sig_p,
                    "p_up": torch.full((b, n_a), 0.5, dtype=torch.float32),
                    "epistemic_std": torch.zeros((b, n_a), dtype=torch.float32),
                    "scenarios": torch.zeros((b, n_a, 4, 4), dtype=torch.float32),
                }

        m = _ProbeModel(n_assets)
        captured: dict[str, torch.Tensor] = {}

        class _NoStepOpt:
            def zero_grad(self) -> None:
                for p in m.parameters():
                    p.grad = None

            def step(self) -> None:
                assert m.mu_p.grad is not None and m.sig_p.grad is not None
                captured["mu_grad"] = m.mu_p.grad.detach().clone()
                captured["sig_grad"] = m.sig_p.grad.detach().clone()

        s_tr, s_ca = 1, 2
        x_tr = torch.zeros((s_tr, n_assets, 4, 4), dtype=torch.float32)
        y_tr = torch.full((s_tr, n_assets), 0.05, dtype=torch.float32)
        sig_tr = torch.full((s_tr, n_assets), 0.02, dtype=torch.float32)
        vm_tr = torch.zeros((s_tr, n_assets), dtype=torch.bool)
        vm_tr[:, :active_count] = True
        if poison_nan and active_count < n_assets:
            y_tr[:, active_count:] = float("nan")
            sig_tr[:, active_count:] = float("nan")
        b_probe = rt["w5b"].FourPhaseDatasetBundle5B(
            x_train=x_tr,
            y_train=y_tr,
            sigma_train=sig_tr,
            fm8_train=torch.full((s_tr, n_assets), 17, dtype=torch.int64),
            valid_train=vm_tr,
            origin_days_train=np.array([16000], dtype=np.int64),
            mat_days_train=np.array([16002], dtype=np.int64),
            x_cal=torch.zeros((s_ca, n_assets, 4, 4), dtype=torch.float32),
            y_cal=torch.zeros((s_ca, n_assets), dtype=torch.float32),
            sigma_cal=torch.full((s_ca, n_assets), 0.02, dtype=torch.float32),
            fm8_cal=torch.full((s_ca, n_assets), 17, dtype=torch.int64),
            valid_cal=torch.ones((s_ca, n_assets), dtype=torch.bool),
            origin_days_cal=np.array([17200, 17201], dtype=np.int64),
            mat_days_cal=np.array([17202, 17203], dtype=np.int64),
            x_dev=torch.zeros((s_ca, n_assets, 4, 4), dtype=torch.float32),
            y_dev=torch.zeros((s_ca, n_assets), dtype=torch.float32),
            sigma_dev=torch.full((s_ca, n_assets), 0.02, dtype=torch.float32),
            fm8_dev=torch.full((s_ca, n_assets), 17, dtype=torch.int64),
            valid_dev=torch.ones((s_ca, n_assets), dtype=torch.bool),
            origin_days_dev=np.array([17600, 17601], dtype=np.int64),
            mat_days_dev=np.array([17602, 17603], dtype=np.int64),
        )
        mh_dummy = {
            "y_mh": np.zeros((s_tr, n_assets, 4), dtype=np.float64),
            "horizon_mask": np.zeros((s_tr, n_assets, 4), dtype=bool),
            "target_mat_day": np.full((s_tr, 4), 16002, dtype=np.int64),
            "horizons": B.DEFAULT_MULTI_HORIZONS,
            "cutoff_day": 16002,
        }
        sw = B.FullStackSwitches5(enable_wave3n_frontier_sota=False)
        cfg_p = B.FullStackWave5Config(
            families=("F1",),
            device="cpu",
            breadth=n_assets,
            d_in=4,
            d_model=8,
            seq_len=4,
            batch_sessions=1,
            epochs="1",
            max_epochs_per_phase=1,
            switches=sw,
        )
        gov = rt["w5a"].AutonomousConvergenceGovernor5A(
            rt["w5a"].AutonomousConvergenceConfig5A(enabled=False, family="F1")
        )
        tel = rt["w5a"].ProductionTelemetryStreamer5A(
            rt["w5a"].ProductionTelemetryConfig5A(
                enabled=False,
                run_id="r6_p0_2",
                family="F1",
                out_dir=str(tmp_path / f"tel_{n_assets}_{active_count}"),
            )
        )
        B._train_phase2_sft(
            rt,
            cfg_p,
            m,
            _NoStepOpt(),  # type: ignore[arg-type]
            b_probe,
            mh_dummy,
            None,
            gov,
            tel,
            {},
            1,
            dev,
            None,
        )
        mg = captured["mu_grad"]
        sg = captured["sig_grad"]
        assert torch.isfinite(mg).all() and torch.isfinite(sg).all()
        sg_in = sg[0, active_count:].abs()
        mg_in = mg[0, active_count:].abs()
        inactive_vr_max = float(sg_in.max().item()) if active_count < n_assets else 0.0
        inactive_mu_max = float(mg_in.max().item()) if active_count < n_assets else 0.0
        assert inactive_mu_max == 0.0
        return float(mg[0, 0].item()), float(sg[0, 0].item()), inactive_vr_max

    g_mu_dense, g_sig_dense, _ = _run_probe(1, 1, False)
    g_mu_sparse, g_sig_sparse, inact_vr = _run_probe(20, 1, True)
    assert math.isclose(g_mu_sparse, g_mu_dense, rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(g_sig_sparse, g_sig_dense, rel_tol=1e-6, abs_tol=1e-7)
    assert inact_vr == 0.0

    # End-to-end sparse Phase-2 + Phase-3 (padded inactive slots finite & masked)
    b_e2e = B.build_synthetic_mode_a_bundle_5(
        n_train=10,
        n_cal=8,
        n_dev=8,
        n_assets=6,
        seq_len=4,
        d_in=8,
        seed=1602,
    )
    b_e2e.valid_train[:, 4:] = False
    b_e2e.y_train[:, 4:] = 100.0
    b_e2e.sigma_train[:, 4:] = 50.0
    cfg_e2e = B.FullStackWave5Config(
        families=("F1",),
        device="cpu",
        breadth=6,
        d_in=8,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=4,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1602,
    )
    rep_e2e = B.run_full_stack_campaign(
        cfg_e2e,
        bundle=b_e2e,
        work_dir=tmp_path / "r6_sparse_e2e",
    )
    fr_e2e = rep_e2e["results_by_family"]["F1"]
    assert fr_e2e["mode"] == "WAVE5_FULL_STACK_SOTA_ON"
    p3_prec = fr_e2e["phases"]["3_phase1_2_3_spec_crc"]["block2_predictive_precision"]
    assert math.isfinite(float(p3_prec["oos_r2_zero"]))
    assert math.isfinite(float(p3_prec["crps"]))


def test_r6_p1_1_adapter_ns5_isolation_and_100pct_trunk_oplora_all_5_families(
    tmp_path: Path,
) -> None:
    """[R5-P1-1]: 0 adapters in NS-5 + 100% ROLE_MATRIX_TRUNK protected by OPLoRA."""
    rt = B._import_runtime_stack()
    w3n = rt["w3n"]
    dev = torch.device("cpu")
    forbidden_ns5 = (
        "lane_in_scale",
        "lane_delta_scale",
        "lane_out_logits",
        "moe_experts",
        "tabm_r",
    )
    zero_wd_toks = (
        "lane_in_scale",
        "lane_delta_scale",
        "lane_out_logits",
        "tabm_r",
    )
    b_op = B.build_synthetic_mode_a_bundle_5(
        n_train=6,
        n_cal=4,
        n_dev=4,
        n_assets=4,
        seq_len=4,
        d_in=8,
        seed=1603,
    )
    mh_op = B.build_matured_multihorizon_targets_fp64(
        b_op.y_train.numpy(),
        b_op.valid_train.numpy(),
        b_op.origin_days_train,
        b_op.mat_days_train,
        cutoff_day=int(b_op.origin_days_train[-1]),
    )
    cfg_op = B.FullStackWave5Config(
        families=("F1",),
        device="cpu",
        breadth=4,
        d_in=8,
        d_model=16,
        n_phys_layers=1,
        seq_len=4,
        l2_passes=2,
        batch_sessions=6,
        epochs="1",
        max_epochs_per_phase=1,
        seed=1603,
    )

    for fam in B.CANONICAL_FAMILIES:
        prof = rt["w5b"].get_family_optimal_phase_profile_5b(fam)
        model = B.build_full_stack_family_model(
            rt=rt,
            family=fam,
            d_in=8,
            d_model=16,
            seq_len=4,
            n_phys_layers=1,
            l2_passes=2,
            seed=1603,
        )
        # Check BOTH with family wd_exempt_tokens AND with empty wd_exempt_tokens=()
        for exempt in (prof.wd_exempt_family_params, ()):
            opt = B.RoleRoutedCautiousOptimizer5(
                model.named_parameters(),
                enable_normuon=True,
                d_model=16,
                wd_exempt_tokens=exempt,
            )
            nm_lower = [n.lower() for n in opt.normuon_names]
            for bad_tok in forbidden_ns5:
                assert not any(bad_tok in n for n in nm_lower), (
                    f"{fam}: {bad_tok} leaked into NorMuon NS-5!"
                )
            p_to_wd = {id(p): p_wd for p, _, p_wd in opt._adamw_meta}
            for name, p in model.named_parameters():
                if any(tok in name.lower() for tok in zero_wd_toks):
                    msg = f"{fam}: {name} expected wd=0.0!"
                    assert p_to_wd.get(id(p), -1.0) == 0.0, msg

        opt_run = B.RoleRoutedCautiousOptimizer5(
            model.named_parameters(),
            enable_normuon=True,
            d_model=16,
            wd_exempt_tokens=prof.wd_exempt_family_params,
        )
        expected_trunk_d = [
            n
            for n, p in model.named_parameters()
            if p.requires_grad
            and getattr(p, "_v15_param_role", "") == "ROLE_MATRIX_TRUNK"
            and p.ndim == 2
            and int(p.shape[1]) == model.d_model
        ]
        assert len(expected_trunk_d) >= 3, f"{fam}: expected >=3 trunk matrices"

        q_mat = torch.linalg.qr(torch.randn((16, 3), dtype=torch.float64)).Q
        basis = q_mat.to(torch.float32)
        oplora = w3n.OPLoRANullSpaceConsolidator3N(basis, eps_null=0.05, enabled=True)
        proj_shapes: list[tuple[int, ...]] = []
        orig_proj = oplora.project_gradient

        def _spy_proj(
            g: Any,
            _orig: Any = orig_proj,
            _out: list[tuple[int, ...]] = proj_shapes,
        ) -> Any:
            _out.append(tuple(int(d) for d in g.shape))
            return _orig(g)

        oplora.project_gradient = _spy_proj
        gov = rt["w5a"].AutonomousConvergenceGovernor5A(
            rt["w5a"].AutonomousConvergenceConfig5A(enabled=False, family=fam)
        )
        tel = rt["w5a"].ProductionTelemetryStreamer5A(
            rt["w5a"].ProductionTelemetryConfig5A(
                enabled=False,
                run_id=f"r6_oplora_{fam}",
                family=fam,
                out_dir=str(tmp_path / f"tel_op_{fam}"),
            )
        )
        B._train_phase2_sft(
            rt,
            cfg_op,
            model,
            opt_run,
            b_op,
            mh_op,
            oplora,
            gov,
            tel,
            {},
            1,
            dev,
            None,
        )
        assert len(proj_shapes) == len(expected_trunk_d), (
            f"{fam}: OPLoRA projected {len(proj_shapes)} != {len(expected_trunk_d)}"
        )
        assert all(sh[1] == 16 for sh in proj_shapes)


def test_r6_p1_2_true_p_up_epistemic_std_and_p2_cleanups(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[R5-P1-2] + 3 P2 cleanups: true p_up/epistemic_std, W5E mode, dry-run, 4col."""
    from mars_titan.v15.data_pipeline import (
        wave5e_ds1_ds2_purifier_and_v15b_builder as w5e,
    )

    rt = B._import_runtime_stack()
    rng = torch.Generator().manual_seed(1604)
    x = torch.randn((1, 4, 4, 8), generator=rng, dtype=torch.float32)
    sig = torch.full((1, 4), 0.5, dtype=torch.float32)
    fm8 = torch.full((1, 4), 17, dtype=torch.int64)
    vm = torch.ones((1, 4), dtype=torch.bool)
    for fam in B.CANONICAL_FAMILIES:
        model = B.build_full_stack_family_model(
            rt=rt,
            family=fam,
            d_in=8,
            d_model=16,
            seq_len=4,
            n_phys_layers=1,
            l2_passes=2,
            seed=1604,
        ).eval()
        with torch.no_grad():
            model.backbone.head_mu.bias.fill_(1.0)
            out = model(x, sigma_causal=sig, fm8_ids=fm8, valid_mask=vm, cur_day=16000)
            ac_ctx = torch.amp.autocast(
                device_type="cpu",
                dtype=torch.bfloat16,
                enabled=True,
            )
            with ac_ctx:
                out_ac = model(
                    x,
                    sigma_causal=sig,
                    fm8_ids=fm8,
                    valid_mask=vm,
                    cur_day=16000,
                )
        assert "p_up" in out and "epistemic_std" in out
        expected_p_up = 0.5 * (
            1.0 + torch.erf((out["mu"] / out["sigma"].clamp_min(1e-5)) * B.INV_SQRT2)
        )
        assert torch.allclose(out["p_up"], expected_p_up, atol=1e-6, rtol=1e-6)
        assert bool(((out["p_up"] >= 0.0) & (out["p_up"] <= 1.0)).all().item())
        assert float(out["mu"].mean().item()) > 0.0
        assert float(out["p_up"].mean().item()) > 0.5
        assert torch.equal(out["p_up"], out_ac["p_up"])
        assert torch.equal(out["epistemic_std"], out_ac["epistemic_std"])
        if fam == "F5":
            assert float(out["epistemic_std"].max().item()) > 0.0
        else:
            assert float(out["epistemic_std"].abs().max().item()) == 0.0
        with torch.no_grad():
            model.backbone.head_mu.bias.fill_(-1.0)
            out_neg = model(
                x,
                sigma_causal=sig,
                fm8_ids=fm8,
                valid_mask=vm,
                cur_day=16000,
            )
        assert float(out_neg["mu"].mean().item()) < 0.0
        assert float(out_neg["p_up"].mean().item()) < 0.5

    # P2-b: --dry-run under continuous_expanding sets reserve_forbidden to None
    assert B.main(["--dry-run", "--protocol-mode", "continuous_expanding"]) == 0
    plan_w2 = json.loads(capsys.readouterr().out)
    assert plan_w2["mode_a_seals"]["reserve_forbidden"] is None
    assert B.main(["--dry-run"]) == 0
    plan_s = json.loads(capsys.readouterr().out)
    assert plan_s["mode_a_seals"]["reserve_forbidden"] == [
        B.RESERVE_START_EPOCH_DAY,
        B.RESERVE_END_EPOCH_DAY,
    ]

    # P2-a: _run_wave5e_5d_preflight forwards protocol_mode to validate_wave5e
    seen_pm: list[str] = []
    orig_val = w5e.validate_wave5e_source_names

    def _spy_val(names: Any, *, protocol_mode: str = "mode_a_reserve_sealed") -> Any:
        seen_pm.append(protocol_mode)
        return orig_val(names, protocol_mode=protocol_mode)

    rt_spy = dict(rt)
    w5e_proxy = type("_W5EProxy", (), {})()
    for attr in dir(w5e):
        if not attr.startswith("__"):
            setattr(w5e_proxy, attr, getattr(w5e, attr))
    w5e_proxy.validate_wave5e_source_names = _spy_val
    rt_spy["w5e"] = w5e_proxy
    b_pf = B.build_synthetic_mode_a_bundle_5(
        n_train=6,
        n_cal=4,
        n_dev=4,
        n_assets=4,
        seq_len=4,
        d_in=8,
        seed=1605,
        protocol_mode="continuous_expanding",
    )
    cfg_pf = B.FullStackWave5Config(
        families=("F1",),
        device="cpu",
        breadth=4,
        d_in=8,
        seq_len=4,
        protocol_mode="continuous_expanding",
        switches=B.FullStackSwitches5(enable_wave5d_zerocopy_preflight=False),
    )
    pf_dir = tmp_path / "pf_w2"
    B._run_wave5e_5d_preflight(
        rt_spy,
        cfg_pf,
        "F1",
        b_pf,
        pf_dir,
        torch.device("cpu"),
    )
    assert seen_pm == ["continuous_expanding"]

    # P2-c: 4-col raw-dollar slab pre-IPO leading NaN -> constant 100.0 (causal!)
    days_ipo = np.concatenate(
        [
            np.arange(16000, 16008, dtype=np.int64),
            np.arange(17200, 17206, dtype=np.int64),
            np.arange(17600, 17606, dtype=np.int64),
        ]
    )
    rp_i = [0]
    ci_i, ai_i, fm_i, px_i = [], [], [], []
    ca_i, cb_i, cc_i, adv_i = [], [], [], []
    rv_i, mm_i, y_i, v_i = [], [], [], []
    n_pre_dev = 8 + 6
    for si in range(int(days_ipo.size)):
        # DEV asset 0: pre-IPO days 0..1, IPO at $42 days 2..4, delist day 5
        if si in (n_pre_dev, n_pre_dev + 1, int(days_ipo.size) - 1):
            active = [1, 2, 3]
        else:
            active = [0, 1, 2, 3]
        rp_i.append(rp_i[-1] + len(active))
        for c in active:
            ci_i.append(c)
            ai_i.append(400 + c)
            fm_i.append(17)
            px_i.append([42.0, 42.5, 41.5, 42.0])
            ca_i.append([0.1] * 6)
            cb_i.append([0.1] * 4)
            cc_i.append([0.1] * 2)
            adv_i.append(5e6)
            rv_i.append(0.015)
            mm_i.append([1.0, 1.0, 1.0])
            y_i.append(0.001)
            v_i.append(True)
    slab_ipo = tmp_path / "ohlc4_preipo_causal.v15b"
    w5e.build_active_csr_v15b_slab_5e(
        out_path=slab_ipo,
        market="US",
        era="DS2",
        breadth=4,
        day_int=days_ipo,
        row_ptr=np.asarray(rp_i, dtype=np.int64),
        col_idx=np.asarray(ci_i, dtype=np.int64),
        asset_ids=np.asarray(ai_i, dtype=np.int64),
        fm8_partition_ids=np.asarray(fm_i, dtype=np.int64),
        prices=np.asarray(px_i, dtype=np.float32),
        channel_a_features=np.asarray(ca_i, dtype=np.float32),
        channel_b_features=np.asarray(cb_i, dtype=np.float32),
        channel_c_features=np.asarray(cc_i, dtype=np.float32),
        adv_usd=np.asarray(adv_i, dtype=np.float32),
        realized_vol=np.asarray(rv_i, dtype=np.float32),
        modality_mask=np.asarray(mm_i, dtype=np.float32),
        target_returns=np.asarray(y_i, dtype=np.float64),
        target_valid_mask=np.asarray(v_i, dtype=np.bool_),
        mat_day_h4_0=days_ipo + 2,
        y_o2o_unclipped_fp64=np.asarray(y_i, dtype=np.float64),
        actual_train_end_day=16007,
        source_names=("dataset_v15_mode_a/active_csr/US",),
    )
    cfg_ipo = B.FullStackWave5Config(
        families=("F1",),
        device="cpu",
        breadth=4,
        d_in=12,
        v15b_slab_path=str(slab_ipo),
    )
    lp_ipo = B.load_mode_a_v15b_panel_5(slab_ipo, cfg_ipo)
    assert lp_ipo.prices_dev is not None
    # Pre-IPO leading rows MUST be constant 100.0 (NOT future IPO $42.0!)
    assert float(lp_ipo.prices_dev[0, 0]) == 100.0
    assert float(lp_ipo.prices_dev[1, 0]) == 100.0
    # IPO row and post-delisting forward-fill MUST be $42.0!
    assert float(lp_ipo.prices_dev[2, 0]) == 42.0
    assert float(lp_ipo.prices_dev[-1, 0]) == 42.0

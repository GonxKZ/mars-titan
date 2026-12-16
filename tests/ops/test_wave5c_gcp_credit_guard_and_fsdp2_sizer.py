#!/usr/bin/env python3
"""
Hostile First-Principles Test Suite for MARS-TITAN V15 Wave 5C:
  - Static AST purity (0 bare asserts, 0 reduced precision, 0 banned tokens, 0 live cloud calls)
  - 47/47 adversarial path firewall, Mode-A Reserve-bridging seal, & shell-injection defenses
  - #1934 strict FP32/FP64, #419 family isolation, ambient autocast 0-ULP, -0.0, subnormals, 0 sync
  - Exact byte-by-byte strict-FP32 FSDP2 physics (`1B/4B/7B/9B` across 4 tiers & F1..F5)
  - Legacy FP64-buf vs fixed FP32-buf NorMuon tables & P_total vs P_active 13h FLOP-budget math
  - Hard zero-overage `91 EUR` GCP credit guard (`Fraction` exact) & 4-layer kill-chain verification
  - Offline atomic bundle write + `enabled=False` 0-side-effect reversibility
  - 7/7 non-vacuous universal Z3 SMT formal proofs (`premises_sat=True`, `neg_unsat=True`)
  - Deterministic Hypothesis property-based universal zero-overage & VRAM monotonicity verification
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.ops import wave5c_gcp_credit_guard_and_fsdp2_sizer as w5c

MOD_PATH = Path(w5c.__file__).resolve()


class _DummyStandaloneModel(nn.Module):
    def __init__(self, family: str, family_id: str | None = None, d: int = 32) -> None:
        super().__init__()
        self.family = family
        self.family_id = family if family_id is None else family_id
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("scale_buf", torch.ones(d, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(self.norm(x)))) * self.scale_buf


# ---------------------------------------------------------------------------
# 1. Static AST Purity & Zero-Live-Cloud-Execution Verification
# ---------------------------------------------------------------------------


def test_01_ast_purity_zero_assert_zero_low_precision_zero_live_cloud() -> None:
    raw_bytes = MOD_PATH.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    assert b"\r\n" not in raw_bytes, "CRLF forbidden"

    src = raw_bytes.decode("utf-8")
    tree = ast.parse(src)
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"Bare asserts found: {asserts}"

    # Verify ZERO live cloud/subprocess/network imports exist in production module
    forbidden_imports = {
        "subprocess",
        "socket",
        "http",
        "requests",
        "httpx",
        "urllib.request",
        "google",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden_imports), (
        f"Forbidden live I/O imports: {imported & forbidden_imports}"
    )

    low = src.lower()
    assert ("co" + "lab") not in low
    assert ("or\u00e1" + "culo") not in low
    assert "os.system" not in src
    assert "scatter_add_" not in src
    assert "index_add_" not in src
    assert "float16" not in low
    assert "bfloat16" not in low
    assert ".half(" not in low


# ---------------------------------------------------------------------------
# 2. 47/47 Adversarial Path Firewall, Mode-A Reserve-Bridging, & Shell Seals
# ---------------------------------------------------------------------------


def test_02_adversarial_47_firewall_mode_a_reserve_bridge_and_shell_injection() -> None:
    hostile_47 = [
        "/data/mode_b/us.parquet",
        "/data/mode-b/us.parquet",
        "/data/mode/b/us.parquet",
        "/data/modeb/us.parquet",
        "/data/holdout/us.parquet",
        "/data/holdout_2024/us.parquet",
        "/data/holdout2024.parquet",
        "/data/preds_eval_F1.parquet",
        "/data/preds-eval/us.parquet",
        "/data/us_eval.parquet",
        "/data/eval.parquet",
        "/data/eval2021.parquet",
        "/data/2021eval.parquet",
        "/data/reserve/us.parquet",
        "/data/reserve2007/us.parquet",
        "/data/2007reserve/us.parquet",
        "/data/2006_2009/us.parquet",
        "/data/2006/2009/us.parquet",
        "/data/scaler_train.json",
        "/data/scaler-train.json",
        "/data/scaler.train.json",
        "/data/omni_5fam.parquet",
        "/data/post_2020.parquet",
        "/data/post-2020.parquet",
        "/data/intraday_10tf.parquet",
        "/data/intraday-10tf-v2.parquet",
        "/data/finra_cnms.parquet",
        "/data/price_raw.parquet",
        "/data/quantmind_us.parquet",
        "/data/static_gics.parquet",
        "data/2021evalv2.parquet",
        "data/post_2023.parquet",
        "data/post_2024.parquet",
        "data/static-gics.parquet",
        "data/static-sic.parquet",
        "data/rescued-fp32.parquet",
        "data/per-asset-session-rescued.parquet",
        "data/./train.parquet",
        "data/fin\x7fra.parquet",
        "/data/res%e2%80%8berve.parquet",
        "/data/res\u200berve.parquet",
        "/data/ev\x01al.parquet",
        "/data/\u0435val.parquet",
        "/data/" + "%" + "25" * 10 + "6dode_b/us.parquet",
        "/data/../secret/us.parquet",
        "/data/raw\x00evil.parquet",
        "",
        # R2 (#1688 / #1690) hostile tilde, vendor, tier-b/c, mode2024b, & sealed test-year vectors
        "~/secret/train.parquet",
        "~/train.parquet",
        "~root/secret/train.parquet",
        "%7e/secret/train.parquet",
        "data/test_2024.parquet",
        "data/test-2024.parquet",
        "data/2024_test.parquet",
        "data/test_2021.parquet",
        "data/2021_test.parquet",
        "data/mode2024b.parquet",
        "data/mode2019b.parquet",
        "data/us_2024_bars.parquet",
        "data/optionmetrics_us.parquet",
        "data/polygon_bars.parquet",
        "data/polygon_quotes.parquet",
        "data/taq_trades.parquet",
        "data/crsp_taq.parquet",
        "data/tier_b_panel.parquet",
        "data/tier-b/daily.parquet",
        "data/tier_c_micro.parquet",
        "data/tierc_panel.parquet",
    ]
    assert len(hostile_47) == 68
    for hp in hostile_47:
        with pytest.raises(w5c.Wave5CSealError):
            w5c.validate_wave5c_source_path(hp)

    # Clean benign Mode-A paths pass cleanly (0 false positives, incl. test_2017_cal.parquet!)
    clean_paths = (
        "/data/reports/evaluate_plan.json",
        "test_2017_cal.parquet",
        "data/train_2018_us_panel.parquet",
        "sealed_v15_mode_a_wave5c_fsdp2",
        "gdrive:mars_titan_v15/checkpoints",
        "gs://mars-titan-v15-prod/checkpoints/f1",
    )
    for cp in clean_paths:
        assert w5c.validate_wave5c_source_path(cp) == cp

    # Disjoint pre-reserve & post-reserve Mode-A eras pass
    w5c.validate_mode_a_epoch_days_5c([-16071, 13148])
    w5c.validate_mode_a_epoch_days_5c([14610, 18627])
    w5c.validate_mode_a_epoch_days_5c([14610, 19722], allow_pre2024_span=True)

    # Single bad days rejected (pre-1926, Reserve, EVAL, Mode-B)
    for bad_day in (-16072, 13149, 13800, 14609, 18628, 19723):
        with pytest.raises(w5c.Wave5CSealError):
            w5c.validate_mode_a_epoch_days_5c([15000, bad_day])
    with pytest.raises(w5c.Wave5CSealError):
        w5c.validate_mode_a_epoch_days_5c([19723], allow_pre2024_span=True)

    # Full-sequence Reserve-bridging rejected across origin_days AND (origin_days, mat_days)
    for bridge in (
        [13140, 14620],
        [13148, 14610],
        [14610, 13148],
        np.concatenate([np.arange(13120, 13149), np.arange(14610, 14645)]),
    ):
        with pytest.raises(w5c.Wave5CSealError, match="RESERVE_BRIDGING"):
            w5c.validate_mode_a_epoch_days_5c(bridge)
    with pytest.raises(w5c.Wave5CSealError, match="RESERVE_BRIDGING"):
        w5c.validate_mode_a_epoch_days_5c([13145], mat_days=[14625])
    with pytest.raises(w5c.Wave5CSealError):
        w5c.validate_mode_a_epoch_days_5c([15010], mat_days=[15000])

    # Shell injection defenses across GCP CLI identifiers
    for bad_inst in ("vm;rm -rf /", "vm$(id)", "vm`id`", "VM_UPPER", "1bad-start", "vm-eval-1"):
        with pytest.raises(w5c.Wave5CSealError):
            w5c.validate_gcp_identifier_5c(bad_inst, "instance_name", "instance_name")
    for bad_uri in (
        "gdrive:ckpts;reboot",
        "gdrive:ckpts/$(whoami)",
        "gdrive:ckpts/../secret",
        "gdrive:mode_b/ckpts",
        "gs://bucket/a|b",
        "-flag-injection-uri",
        "gdrive:bad space/ckpts",
        # R2 (#1688 / #1690) strict remote_uri & scheme/flag/GCS bucket hardening
        "backups/local_ephemeral_only_no_remote_scheme",
        "local_dir/ckpts",
        "gdrive:--flag",
        "gdrive:ckpts/--evil",
        "gdrive:ckpts:extra",
        "gdrive:",
        "gdrive://bucket/path",
        "gs:bucket/path",
        "gs://INVALID_UPPERCASE_BUCKET/ckpts",
        "gs:///empty-bucket/ckpts",
        "gs://-bad-bucket-/ckpts",
        "gs://a/ckpts",
        "gs://bad--bucket/ckpts",
        "gs://good-bucket/--flag",
        "http://evil.example.com/exfil",
        "https://evil.example.com/exfil",
        "ftp://1.2.3.4/ckpts",
        "file:///tmp/ckpts",
        "ssh://host/ckpts",
    ):
        with pytest.raises(w5c.Wave5CSealError):
            w5c.validate_gcp_identifier_5c(bad_uri, "remote_uri", "checkpoint_remote_uri")

    # Valid remote URIs & tightened RFC-1035 _IMAGE_TOKEN_RE checks
    for good_uri in (
        "gdrive:mars_titan_v15/checkpoints",
        "gs://mars-titan-v15-prod/checkpoints/f1",
        "gs://mars-titan-v15-prod",
    ):
        assert (
            w5c.validate_gcp_identifier_5c(good_uri, "remote_uri", "checkpoint_remote_uri")
            == good_uri
        )
    for bad_img in ("bad--trailing-", "1numeric-start", "-leading-dash"):
        with pytest.raises(w5c.Wave5CSealError):
            w5c.validate_gcp_identifier_5c(bad_img, "image_token", "image_family")


# ---------------------------------------------------------------------------
# 3. Strict #1934 / #419, Ambient Autocast 0-ULP, -0.0, Subnormals, & 0 Syncs
# ---------------------------------------------------------------------------


def test_03_strict_1934_419_ambient_autocast_neg_zero_subnormal_and_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reject non-FP32/FP64 even when enabled=False
    for bad_t in (
        torch.ones(4, dtype=torch.float16),
        torch.ones(4, dtype=torch.bfloat16),
        torch.ones(4, dtype=torch.int64),
    ):
        with pytest.raises(w5c.Wave5CContractError):
            w5c.scale_fsdp2_loss_tensor_5c(bad_t, world_size=2, enabled=False)

    # Strict NumPy validation rejects float16 & MaskedArray subclass
    with pytest.raises(w5c.Wave5CContractError):
        w5c.validate_strict_fp_numpy_5c(np.ones(4, dtype=np.float16), "x")
    with pytest.raises(w5c.Wave5CContractError):
        w5c.validate_strict_fp_numpy_5c(np.ma.masked_array([1.0, 2.0], dtype=np.float64), "x")
    # R2 (#1690 P1-02): #1934 scalar np.float16 & complex64/complex128 rejected cleanly
    for bad_scalar in (np.float16(91.03), np.complex64(91.0 + 0j), np.complex128(91.0 + 0j)):
        with pytest.raises(w5c.Wave5CContractError):
            w5c.GCPCreditGuardConfig5C(budget_eur=bad_scalar)  # type: ignore[arg-type]

    # enabled=False preserves exact -0.0 signbit (0-ULP) and leaves RNG untouched
    neg_zero = torch.tensor([-0.0, 0.0, -1.5, 2.25], dtype=torch.float32)
    rng_before = torch.get_rng_state().clone()
    out_off = w5c.scale_fsdp2_loss_tensor_5c(neg_zero, world_size=2, enabled=False)
    assert torch.equal(torch.signbit(out_off), torch.signbit(neg_zero))
    assert torch.equal(out_off, neg_zero)
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Ambient autocast(bfloat16) immunity (0-ULP identical to eager FP32)
    x_fp32 = torch.tensor([1.125, -3.5, 1e-25, 1e20], dtype=torch.float32)
    ref = w5c.scale_fsdp2_loss_tensor_5c(x_fp32, world_size=2, grad_accum_steps=4, enabled=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        under_ac = w5c.scale_fsdp2_loss_tensor_5c(
            x_fp32, world_size=2, grad_accum_steps=4, enabled=True
        )
    assert under_ac.dtype == torch.float32
    assert torch.equal(under_ac, ref)

    # Subnormal 1e-300, extreme 1e200, & NaN gradient immunity + zero hot-path .item() syncs
    def _ban_item(self: torch.Tensor) -> object:
        raise AssertionError("Hot-path .item() host sync forbidden!")

    monkeypatch.setattr(torch.Tensor, "item", _ban_item)
    x_ext = torch.tensor(
        [1e-300, float("nan"), 1e200, -1e-300], dtype=torch.float64, requires_grad=True
    )
    y_ext = w5c.scale_fsdp2_loss_tensor_5c(x_ext, world_size=2, grad_accum_steps=2, enabled=True)
    assert bool(torch.isfinite(y_ext).all())
    y_ext.sum().backward()
    assert x_ext.grad is not None
    assert bool(torch.isfinite(x_ext.grad).all())
    assert float(x_ext.grad[1].detach().numpy()) == 0.0
    monkeypatch.undo()

    # #419 family & family_id isolation + #1934 model parameter & buffer checks
    m_f1 = _DummyStandaloneModel("F1", "F1", d=32)
    assert w5c.validate_model_family_419_5c(m_f1, "F1") == "F1"
    with pytest.raises(w5c.Wave5CFamilyIsolationError):
        w5c.validate_model_family_419_5c(m_f1, "F2")
    m_bad_fid = _DummyStandaloneModel("F1", "F3", d=32)
    with pytest.raises(w5c.Wave5CFamilyIsolationError):
        w5c.validate_model_family_419_5c(m_bad_fid, "F1")

    m_fp16_param = _DummyStandaloneModel("F2", "F2", d=32)
    m_fp16_param.fc1.weight.data = m_fp16_param.fc1.weight.data.to(torch.float16)
    with pytest.raises(w5c.Wave5CContractError):
        w5c.validate_model_family_419_5c(m_fp16_param, "F2")

    m_bf16_buf = _DummyStandaloneModel("F2", "F2", d=32)
    m_bf16_buf.scale_buf = m_bf16_buf.scale_buf.to(torch.bfloat16)
    with pytest.raises(w5c.Wave5CContractError):
        w5c.validate_model_family_419_5c(m_bf16_buf, "F2")

    # Live real nn.Module FSDP2 audit matches exact parameter counts
    eng = w5c.FSDP2MemoryPhysicsEngine5C()
    bd = eng.audit_real_module_fp32(
        m_f1,
        family="F1",
        hardware_id="gcp_2x_pro6000_192g",
        optimizer_profile="normuon_fp64_state",
        d_model=32,
        n_layers=2,
        fail_closed=True,
    )
    expected_p = sum(p.numel() for p in m_f1.parameters())
    assert bd.total_params == expected_p
    assert bd.matrix_2d_params == (32 * 64 + 64 * 32)
    assert bd.non_matrix_params == expected_p - bd.matrix_2d_params
    assert bd.fits_safe_cap is True


# ---------------------------------------------------------------------------
# 4. Exact Strict-FP32 FSDP2 7B vs 9B Physics Across All 4 Hardware Tiers & F1..F5
# ---------------------------------------------------------------------------


def test_04_fsdp2_strict_fp32_7b_vs_9b_physics_and_fail_closed_oom() -> None:
    eng = w5c.FSDP2MemoryPhysicsEngine5C()

    # Exact byte-sum identity on 7B 2x PRO 6000
    cfg_7b = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family="F1",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        n_layers=30,
        target_params_override=7_000_000_000,
        micro_batch_n=32,
        seq_len=64,
        l2_passes=2,
        activation_checkpointing=True,
    )
    bd_7b = eng.compute_memory_breakdown(cfg_7b, fail_closed=True)
    exact_sum = (
        bd_7b.sharded_param_bytes_per_gpu
        + bd_7b.sharded_grad_bytes_per_gpu
        + bd_7b.sharded_opt_bytes_per_gpu
        + bd_7b.fsdp2_comm_buffer_bytes_per_gpu
        + bd_7b.ns_polar_fp64_workspace_bytes_per_gpu
        + bd_7b.activation_peak_bytes_per_gpu
        + bd_7b.cuda_nccl_fixed_bytes_per_gpu
        + bd_7b.allocator_frag_bytes_per_gpu
    )
    assert bd_7b.total_peak_bytes_per_gpu == exact_sum
    assert bd_7b.fsdp2_comm_buffer_bytes_per_gpu > 2 * w5c.GIB_BYTES
    assert bd_7b.allocator_frag_bytes_per_gpu > 5 * w5c.GIB_BYTES
    assert bd_7b.fits_safe_cap is True
    assert 55.0 <= bd_7b.total_peak_gib_per_gpu <= 78.0
    assert bd_7b.headroom_gib_per_gpu >= 12.0

    # Activation checkpointing OFF must dramatically blow up VRAM (> 90 GiB OOM!)
    cfg_7b_no_ckpt = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family="F1",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        n_layers=30,
        target_params_override=7_000_000_000,
        micro_batch_n=32,
        seq_len=64,
        l2_passes=2,
        activation_checkpointing=False,
    )
    bd_no_ckpt = eng.compute_memory_breakdown(cfg_7b_no_ckpt, fail_closed=False)
    assert bd_no_ckpt.activation_peak_bytes_per_gpu > bd_7b.activation_peak_bytes_per_gpu * 4
    assert bd_no_ckpt.fits_safe_cap is False
    with pytest.raises(w5c.Wave5CVRAMBudgetError):
        eng.compute_memory_breakdown(cfg_7b_no_ckpt, fail_closed=True)

    # Full 1B / 4B / 7B / 9B comparative verdict matrix
    mat = eng.compare_7b_vs_9b_matrix(family="F1", d_model=4096, micro_batch_n=32)
    assert mat["recommended_2x_pro6000_scale_b"] == 7.0
    assert mat["all_6_profiles_7b_fit_90gib_cap"] is True
    assert mat["all_5_full_v15_profiles_9b_overflow_90gib_cap"] is True

    # Fail-closed OOM checks: 9B V15 (2x PRO 6000), 7B (1x PRO 6000), & 1B/7B (RTX 5050)
    for hw_id, opt_id, p_ovr in (
        ("gcp_2x_pro6000_192g", "normuon_fp64_state", 9_000_000_000),
        ("gcp_2x_pro6000_192g", "normuon_fp32_sf_l2init", 9_000_000_000),
        ("g4_pro6000_96g", "normuon_fp64_state", 7_000_000_000),
        ("rtx5050_8g", "normuon_fp32", 1_000_000_000),
        ("rtx5050_8g_dual_mps", "normuon_fp32", 1_000_000_000),
        ("rtx5050_8g", "normuon_fp32", 7_000_000_000),
    ):
        bad_cfg = w5c.FSDP2SizingConfig5C(
            hardware_id=hw_id,
            family="F1",
            optimizer_profile=opt_id,
            d_model=4096 if p_ovr >= 4_000_000_000 else 1024,
            n_layers=1,
            target_params_override=p_ovr,
            micro_batch_n=32,
        )
        with pytest.raises(w5c.Wave5CVRAMBudgetError):
            eng.compute_memory_breakdown(bad_cfg, fail_closed=True)

    # 1x RTX PRO 6000 96G cleanly fits 4B under normuon_fp64_state
    cfg_4b_1gpu = w5c.FSDP2SizingConfig5C(
        hardware_id="g4_pro6000_96g",
        family="F1",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        n_layers=1,
        target_params_override=4_000_000_000,
        micro_batch_n=32,
    )
    bd_4b = eng.compute_memory_breakdown(cfg_4b_1gpu, fail_closed=True)
    assert bd_4b.fits_safe_cap is True
    assert bd_4b.total_peak_gib_per_gpu <= 88.0

    # Arbitrary non-power-of-2 D (5128 = 8*641) exact divisibility
    g5128 = w5c.resolve_head_geometry_5c(5128)
    assert g5128["n_heads"] * g5128["head_dim"] == 5128
    assert g5128["head_dim"] % 2 == 0
    assert g5128["so2_pairs"] == 2564
    assert g5128["mhc_lane_dim"] == 1282

    # Standalone 5-family production recommendation (F1..F5 all <= 90.0 GiB/GPU & ~7B scale)
    recs = eng.recommend_5family_production_configs(
        hardware_id="gcp_2x_pro6000_192g",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        micro_batch_n=32,
    )
    assert tuple(recs.keys()) == w5c.STANDALONE_FAMILIES
    for fam_id, bd in recs.items():
        assert bd.family == fam_id
        assert bd.fits_safe_cap is True
        assert bd.total_peak_gib_per_gpu <= 90.0
        assert 6.5e9 <= bd.total_params <= 7.5e9

    # Exact max-safe-params solver boundary: P_max fits, P_max + 1M overflows!
    sol = eng.solve_max_safe_params(
        hardware_id="gcp_2x_pro6000_192g",
        family="F1",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        micro_batch_n=32,
    )
    assert sol["fits_safe_cap"] is True
    assert 7.5e9 <= sol["max_safe_params"] < 9.0e9
    over_cfg = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family="F1",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        n_layers=1,
        target_params_override=int(sol["max_safe_params"]) + 1_000_000,
        micro_batch_n=32,
    )
    assert eng.compute_memory_breakdown(over_cfg, fail_closed=False).fits_safe_cap is False

    # #1670: Legacy FP64-buf vs fixed FP32-buf NorMuon table & 13h P_total vs P_active FLOP physics
    tbl = eng.compare_fp64_vs_fp32_normuon_table(
        hardware_id="gcp_2x_pro6000_192g", family="F1", d_model=4096, micro_batch_n=32
    )
    by_s = {e["scale_b"]: e for e in tbl["entries"]}
    assert by_s[7.0]["fp64_buf_bpp"] > 15.9
    assert 12.0 <= by_s[7.0]["fp32_buf_bpp"] <= 12.3
    assert by_s[7.0]["vram_saved_gib_per_gpu"] >= 14.0
    assert by_s[7.0]["fp64_buf_fits_safe_cap"] is True
    assert by_s[7.0]["fp32_buf_fits_safe_cap"] is True
    assert by_s[9.0]["fp64_buf_fits_safe_cap"] is False

    # 13h strict-FP32 sm_120 FLOP budget: dense 7B overflows 13h, decoupled P_active fits!
    fb_ds12 = eng.analyze_flop_budget(
        hardware_id="gcp_2x_pro6000_192g",
        wall_budget_hours=13.0,
        tokens_per_epoch=2_000_000_000,
        target_epochs=1,
        p_total=7_000_000_000,
        p_active=300_000_000,
        activation_checkpointing=True,
    )
    assert 5.3e18 <= fb_ds12.total_wall_flop_budget <= 5.5e18
    assert fb_ds12.flops_per_token_per_active_param == 8
    assert fb_ds12.dense_fits_wall_budget is False
    assert fb_ds12.dense_hours_per_epoch > 200.0
    assert fb_ds12.active_fits_wall_budget is True
    assert fb_ds12.max_feasible_p_active < fb_ds12.p_total

    # R2 (#1688 P1-03): Verify activation_checkpointing True (8x) vs False (6x) exact 4/3 ratio
    fb_ds12_no_ckpt = eng.analyze_flop_budget(
        hardware_id="gcp_2x_pro6000_192g",
        wall_budget_hours=13.0,
        tokens_per_epoch=2_000_000_000,
        target_epochs=1,
        p_total=7_000_000_000,
        p_active=300_000_000,
        activation_checkpointing=False,
    )
    assert fb_ds12_no_ckpt.flops_per_token_per_active_param == 6
    assert fb_ds12.dense_flops_per_epoch == pytest.approx(
        fb_ds12_no_ckpt.dense_flops_per_epoch * (4.0 / 3.0), rel=1e-12
    )
    assert fb_ds12.active_hours_per_epoch == pytest.approx(
        fb_ds12_no_ckpt.active_hours_per_epoch * (4.0 / 3.0), rel=1e-12
    )

    fb_ds2 = eng.analyze_flop_budget(
        hardware_id="gcp_2x_pro6000_192g",
        wall_budget_hours=13.0,
        tokens_per_epoch=400_000_000,
        target_epochs=2,
        p_total=7_000_000_000,
        p_active=600_000_000,
        activation_checkpointing=True,
    )
    assert fb_ds2.dense_fits_wall_budget is False
    assert fb_ds2.active_fits_wall_budget is True
    assert fb_ds2.active_total_hours <= 13.0


# ---------------------------------------------------------------------------
# 5. Hard 91 EUR Zero-Overage GCP Credit Guard & 4-Layer Kill-Chain
# ---------------------------------------------------------------------------


def test_05_gcp_credit_guard_91_eur_zero_overage_and_4layer_killchain() -> None:
    envelopes: dict[tuple[str, str, str], w5c.GCPBudgetEnvelope5C] = {}
    for (mt, reg, pm), sku in w5c.GCP_G4_PRICING_CATALOG_5C.items():
        cfg = w5c.GCPCreditGuardConfig5C(
            budget_eur=91.0,
            safety_margin=0.15,
            machine_type=mt,
            region=reg,
            zone=sku.default_zone,
            provisioning_model=pm,
            family="F1",
        )
        guard = w5c.GCPCreditGuard5C(cfg)
        env = guard.compute_budget_envelope()
        envelopes[(mt, reg, pm)] = env
        assert env.spend_cap_eur == pytest.approx(77.35, rel=0.0, abs=1e-12)
        assert env.worst_case_total_spend_eur <= env.spend_cap_eur
        assert env.worst_case_total_spend_eur < env.budget_eur
        assert env.guaranteed_unspent_eur >= 13.65 - 1e-12
        assert env.deadman_trigger_sec == env.max_run_duration_sec - 900
        assert 0 < env.deadman_trigger_sec < env.max_run_duration_sec <= 604_800

    # Relative ordering invariants across SKUs
    us_spot = envelopes[("g4-standard-96", "us-central1", "SPOT")]
    us_std = envelopes[("g4-standard-96", "us-central1", "STANDARD")]
    eu_spot = envelopes[("g4-standard-96", "europe-west4", "SPOT")]
    assert us_spot.max_run_duration_sec > us_std.max_run_duration_sec
    assert us_spot.max_run_duration_sec > eu_spot.max_run_duration_sec
    assert 17.5 <= us_spot.max_run_duration_hours <= 19.5
    assert 7.5 <= us_std.max_run_duration_hours <= 8.8

    # Adding Titanium Local SSD increases hourly rate and strictly shortens max_run_duration_sec
    cfg_lssd = w5c.GCPCreditGuardConfig5C(
        budget_eur=91.0,
        safety_margin=0.15,
        machine_type="g4-standard-96",
        region="us-central1",
        zone="us-central1-a",
        provisioning_model="SPOT",
        local_ssd_count=4,
    )
    env_lssd = w5c.GCPCreditGuard5C(cfg_lssd).compute_budget_envelope()
    assert env_lssd.hourly_local_ssd_eur > 0.0
    assert env_lssd.max_run_duration_sec < us_spot.max_run_duration_sec
    assert env_lssd.worst_case_total_spend_eur <= env_lssd.spend_cap_eur

    # Increasing billing_teardown_cushion_sec by +480s shortens max_run_duration_sec by 480s
    cfg_cush = w5c.GCPCreditGuardConfig5C(
        budget_eur=91.0,
        safety_margin=0.15,
        machine_type="g4-standard-96",
        region="us-central1",
        zone="us-central1-a",
        provisioning_model="SPOT",
        billing_teardown_cushion_sec=600,
    )
    env_cush = w5c.GCPCreditGuard5C(cfg_cush).compute_budget_envelope()
    assert env_cush.max_run_duration_sec == us_spot.max_run_duration_sec - 480
    assert env_cush.worst_case_total_spend_eur <= env_cush.spend_cap_eur

    # Full coupled launch plan with 7B FSDP2 verifies all 4 kill-switch layers
    guard_2gpu = w5c.GCPCreditGuard5C(
        w5c.GCPCreditGuardConfig5C(
            budget_eur=91.0,
            safety_margin=0.15,
            machine_type="g4-standard-96",
            region="us-central1",
            zone="us-central1-a",
            provisioning_model="SPOT",
            family="F2",
            instance_name="mars-titan-v15-f2-g4-96",
            local_ssd_count=2,
        )
    )
    fsdp_7b_f2 = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family="F2",
        optimizer_profile="normuon_fp64_state",
        d_model=4096,
        n_layers=32,
        target_params_override=7_000_000_000,
    )
    plan = guard_2gpu.build_launch_plan(
        fsdp2_cfg=fsdp_7b_f2,
        epoch_days=[15000, 18627],
        mat_days=[15005, 18627],
    )
    assert plan.enabled is True
    assert plan.dry_run_only is True
    assert plan.fsdp2_breakdown is not None and plan.fsdp2_breakdown.fits_safe_cap is True
    # Layer 1: GCP hard control-plane delete + auto-delete disk + NO --accelerator
    assert f"--max-run-duration={plan.budget_envelope.max_run_duration_sec}s" in plan.gcloud_argv
    assert "--instance-termination-action=DELETE" in plan.gcloud_argv
    assert "--boot-disk-auto-delete" in plan.gcloud_argv
    assert "--maintenance-policy=TERMINATE" in plan.gcloud_argv
    assert "--no-restart-on-failure" in plan.gcloud_argv
    assert "--provisioning-model=SPOT" in plan.gcloud_argv
    assert plan.gcloud_argv.count("--local-ssd=interface=NVMe") == 2
    assert not any(tok.startswith("--accelerator") for tok in plan.gcloud_argv)
    assert "NCCL_P2P_LEVEL=PHB" in plan.gcloud_command
    # Layer 2: VM-side dead-man's-switch targets /checkpoints/{family} directly (no F2/F2/ nest!)
    assert (
        f"DEADMAN_TRIGGER_SEC={plan.budget_envelope.deadman_trigger_sec}"
        in plan.deadman_systemd_script
    )
    assert "/var/lib/mars_titan/checkpoints/F2" in plan.deadman_systemd_script
    assert "find . -maxdepth 2 -type f" in plan.deadman_systemd_script
    assert (
        "rclone copy --checksum /var/lib/mars_titan/checkpoints/F2 "
        "gdrive:mars_titan_v15/checkpoints/F2/"
    ) in plan.deadman_systemd_script
    assert "systemd-run" in plan.deadman_systemd_script
    assert "sha256sum" in plan.deadman_systemd_script
    assert "sudo poweroff" in plan.deadman_systemd_script
    # Layer 3: Spot preemption ACPI hook targets family dir directly
    assert (
        "rclone copy --checksum /var/lib/mars_titan/checkpoints/F2 "
        "gdrive:mars_titan_v15/checkpoints/F2/"
    ) in plan.preemption_shutdown_script
    # Strict-FP32 torchrun FSDP2
    assert "--nproc_per_node=2" in plan.torchrun_fsdp2_command
    assert "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0" in plan.torchrun_fsdp2_command
    assert "NVIDIA_TF32_OVERRIDE=0" in plan.torchrun_fsdp2_command
    # Layer 4: Billing budget alert floors to exact cents (never rounds up!)
    assert (
        f"--budget-amount={plan.budget_envelope.spend_cap_eur:.2f}EUR"
        in plan.billing_budget_alert_command
    )
    # 91.01 * 0.85 = 77.3585 -> MUST floor to 77.35EUR, never round up to 77.36EUR!
    plan_floor = w5c.GCPCreditGuard5C(
        w5c.GCPCreditGuardConfig5C(budget_eur=91.01, safety_margin=0.15)
    ).build_launch_plan()
    assert "--budget-amount=77.35EUR" in plan_floor.billing_budget_alert_command

    # Fail-closed guard rejections (incl. R2 #1690 P1-01 deadman_lead_sec < 900!)
    with pytest.raises(w5c.Wave5CContractError):
        w5c.GCPCreditGuardConfig5C(deadman_lead_sec=899)
    with pytest.raises(w5c.Wave5CContractError):
        w5c.GCPCreditGuardConfig5C(deadman_lead_sec=300)
    with pytest.raises(w5c.Wave5CCreditGuardError, match="LIVE_CLOUD_EXECUTION_FORBIDDEN"):
        w5c.GCPCreditGuardConfig5C(dry_run_only=False)
    with pytest.raises(w5c.Wave5CCreditGuardError, match="ZOMBIE_DISK_FORBIDDEN"):
        w5c.GCPCreditGuardConfig5C(boot_disk_auto_delete=False)
    with pytest.raises(w5c.Wave5CCreditGuardError, match="UNSAFE_TERMINATION_ACTION"):
        w5c.GCPCreditGuardConfig5C(instance_termination_action="STOP")
    with pytest.raises(w5c.Wave5CContractError):
        w5c.GCPCreditGuardConfig5C(safety_margin=0.01)
    with pytest.raises(w5c.Wave5CCreditGuardError, match="zone"):
        w5c.GCPCreditGuardConfig5C(region="us-central1", zone="europe-west4-a")
    with pytest.raises(w5c.Wave5CCreditGuardError, match="INSUFFICIENT_BUDGET"):
        w5c.GCPCreditGuard5C(w5c.GCPCreditGuardConfig5C(budget_eur=5.0)).compute_budget_envelope()
    with pytest.raises(w5c.Wave5CCreditGuardError, match="BUDGET_TOO_SMALL_FOR_DEADMAN"):
        w5c.GCPCreditGuard5C(
            w5c.GCPCreditGuardConfig5C(budget_eur=9.0, provisioning_model="STANDARD")
        ).compute_budget_envelope()

    # Cross-family (#419), GPU count mismatch, 9B VRAM overflow, & Reserve-bridging all fail closed
    with pytest.raises(w5c.Wave5CFamilyIsolationError):
        guard_2gpu.build_launch_plan(
            fsdp2_cfg=w5c.FSDP2SizingConfig5C(family="F3", hardware_id="gcp_2x_pro6000_192g")
        )
    with pytest.raises(w5c.Wave5CContractError):
        guard_2gpu.build_launch_plan(
            fsdp2_cfg=w5c.FSDP2SizingConfig5C(
                family="F2", hardware_id="g4_pro6000_96g", target_params_override=1_000_000_000
            )
        )
    with pytest.raises(w5c.Wave5CVRAMBudgetError):
        guard_2gpu.build_launch_plan(
            fsdp2_cfg=w5c.FSDP2SizingConfig5C(
                family="F2",
                hardware_id="gcp_2x_pro6000_192g",
                optimizer_profile="normuon_fp64_state",
                d_model=4096,
                target_params_override=9_000_000_000,
            )
        )


# ---------------------------------------------------------------------------
# 6. Offline Atomic Bundle Write, 7-Day Clamp, & enabled=False Reversibility
# ---------------------------------------------------------------------------


def test_06_offline_bundle_atomic_write_and_enabled_false_zero_side_effects(
    tmp_path: Path,
) -> None:
    # enabled=False STILL enforces Mode-A Reserve-bridging & firewall before returning empty plan!
    guard_off = w5c.GCPCreditGuard5C(w5c.GCPCreditGuardConfig5C(enabled=False))
    with pytest.raises(w5c.Wave5CSealError, match="RESERVE_BRIDGING"):
        guard_off.build_launch_plan(epoch_days=[13140, 14620])
    plan_off = guard_off.build_launch_plan(epoch_days=[15000, 18627])
    assert plan_off.enabled is False
    assert plan_off.gcloud_argv == ()
    assert plan_off.gcloud_command == ""
    assert plan_off.deadman_systemd_script == ""

    with pytest.raises(w5c.Wave5CSealError):
        guard_off.write_offline_launch_bundle("/tmp/mode_b/bundle", plan_off)
    out_off = tmp_path / "disabled_bundle"
    assert guard_off.write_offline_launch_bundle(out_off, plan_off) == {}
    assert not out_off.exists()

    # enabled=True atomically writes 6 artifacts with verified SHA-256 & deterministic plan_sha256
    guard_on = w5c.GCPCreditGuard5C(w5c.GCPCreditGuardConfig5C(enabled=True))
    p1 = guard_on.build_launch_plan()
    p2 = guard_on.build_launch_plan()
    assert p1.plan_sha256 == p2.plan_sha256

    out_on = tmp_path / "w5c_bundle"
    hashes = guard_on.write_offline_launch_bundle(out_on, p1)
    assert len(hashes) == 6
    for fname, expected_sha in hashes.items():
        fp = out_on / fname
        assert fp.exists()
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_sha
    manifest = json.loads((out_on / "launch_plan_manifest.json").read_text(encoding="utf-8"))
    assert manifest["plan_sha256"] == p1.plan_sha256
    assert manifest["dry_run_only"] is True
    # R2 (#1688 P2-02): launch_gcloud_dryrun.sh resolves relative metadata files from any CWD
    launch_sh = (out_on / "launch_gcloud_dryrun.sh").read_text(encoding="utf-8")
    assert 'cd "$(dirname "$0")"' in launch_sh

    # R2 (#1690 P0-01): Live bash execution of the exact generated dead-man checksum block!
    fam_dir = tmp_path / "ckpts" / "F1"
    (fam_dir / "nested").mkdir(parents=True)
    (fam_dir / "best_cal.pt").write_bytes(b"mars-titan-fp32-weights-v15")
    (fam_dir / "nested" / "meta.json").write_text('{"epoch": 1}\n', encoding="utf-8")
    dm_lines = p1.deadman_systemd_script.splitlines()
    start_idx = next(
        i for i, ln in enumerate(dm_lines) if "(cd /var/lib/mars_titan/checkpoints/F1" in ln
    )
    end_idx = next(i for i in range(start_idx, len(dm_lines)) if "SHA256SUMS.txt)" in dm_lines[i])
    exec_script = (
        "set -euo pipefail\n"
        + "\n".join(dm_lines[start_idx : end_idx + 1]).replace(
            "/var/lib/mars_titan/checkpoints/F1", str(fam_dir)
        )
        + "\n"
    )
    res_hash = subprocess.run(
        ["bash", "-c", exec_script], check=True, capture_output=True, text=True
    )
    assert res_hash.returncode == 0
    sums_file = fam_dir / "SHA256SUMS.txt"
    sums_lines = [ln for ln in sums_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sums_lines) == 2
    assert any("best_cal.pt" in ln for ln in sums_lines)
    assert any("nested/meta.json" in ln for ln in sums_lines)
    res_verify = subprocess.run(
        ["bash", "-c", f"cd {fam_dir} && sha256sum -c SHA256SUMS.txt"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res_verify.returncode == 0

    # Large budget clamps cleanly to GCP's 7-day (604,800s) hard ceiling without overage
    big_env = w5c.GCPCreditGuard5C(
        w5c.GCPCreditGuardConfig5C(budget_eur=50_000.0, safety_margin=0.15)
    ).compute_budget_envelope()
    assert big_env.clamped_to_gcp_7d_limit is True
    assert big_env.max_run_duration_sec == 604_800
    assert big_env.worst_case_total_spend_eur <= big_env.spend_cap_eur < 50_000.0


# ---------------------------------------------------------------------------
# 7. 7/7 Non-Vacuous Universal Z3 SMT Formal Proofs
# ---------------------------------------------------------------------------


def test_07_seven_non_vacuous_z3_smt_theorems() -> None:
    res = w5c.verify_wave5c_z3_theorems()
    expected = {
        "T1_ZERO_OVERAGE_CREDIT_GUARD",
        "T2_DEADMAN_PRECEDES_HARD_DELETE",
        "T3_FSDP2_PER_GPU_VRAM_CEILING_90G",
        "T4_7B_FITS_VS_9B_OVERFLOWS_V15_FULL",
        "T5_CREDIT_DURATION_MONOTONICITY",
        "T6_MODE_A_TEMPORAL_ZERO_RESERVE_BRIDGE",
        "T7_P_ACTIVE_FLOP_BUDGET_SOUNDNESS",
    }
    assert set(res.keys()) == expected
    for name, verdict in res.items():
        assert verdict["premises_sat"] is True, f"{name} premises UNSAT (vacuous!)"
        assert verdict["neg_unsat"] is True, f"{name} negation SAT (counterexample exists!)"
        assert verdict["proved"] is True, f"{name} not proved"


# ---------------------------------------------------------------------------
# 8. Deterministic Hypothesis Universal Zero-Overage & FSDP2 Monotonicity
# ---------------------------------------------------------------------------

_SKU_LIST = sorted(w5c.GCP_G4_PRICING_CATALOG_5C.items())


@settings(max_examples=80, derandomize=True, deadline=None)
@given(
    budget_eur=st.floats(min_value=45.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    safety_margin=st.floats(min_value=0.05, max_value=0.50, allow_nan=False, allow_infinity=False),
    sku_idx=st.integers(min_value=0, max_value=len(_SKU_LIST) - 1),
    boot_disk_gib=st.integers(min_value=50, max_value=2000),
    local_ssd_count=st.integers(min_value=0, max_value=4),
    egress_gb=st.floats(min_value=0.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    usd_to_eur=st.floats(min_value=0.75, max_value=1.20, allow_nan=False, allow_infinity=False),
    spot_buf=st.floats(min_value=1.0, max_value=1.40, allow_nan=False, allow_infinity=False),
)
def test_08a_hypothesis_universal_zero_overage_credit_guard(
    budget_eur: float,
    safety_margin: float,
    sku_idx: int,
    boot_disk_gib: int,
    local_ssd_count: int,
    egress_gb: float,
    usd_to_eur: float,
    spot_buf: float,
) -> None:
    (mt, reg, pm), sku = _SKU_LIST[sku_idx]
    b_round = round(budget_eur, 2)
    m_round = round(safety_margin, 4)
    e_round = round(egress_gb, 2)
    fx_round = round(usd_to_eur, 4)
    sb_round = round(spot_buf, 3)

    cfg = w5c.GCPCreditGuardConfig5C(
        budget_eur=b_round,
        safety_margin=m_round,
        machine_type=mt,
        region=reg,
        zone=sku.default_zone,
        provisioning_model=pm,
        boot_disk_gib=boot_disk_gib,
        local_ssd_count=min(local_ssd_count, sku.max_local_ssd_count),
        egress_budget_gb=e_round,
        usd_to_eur_rate=fx_round,
        spot_price_buffer=sb_round,
    )
    env = w5c.GCPCreditGuard5C(cfg).compute_budget_envelope()

    # Exact rational & FP64 zero-overage verification
    cap_q = Fraction(str(b_round)) * (Fraction(1, 1) - Fraction(str(m_round)))
    assert env.worst_case_total_spend_eur <= float(cap_q)
    assert env.worst_case_total_spend_eur < b_round
    assert env.guaranteed_unspent_eur > 0.0
    assert (
        env.guaranteed_unspent_eur >= float(Fraction(str(b_round)) * Fraction(str(m_round))) - 1e-9
    )
    assert 0 < env.deadman_trigger_sec < env.max_run_duration_sec <= 604_800


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    family=st.sampled_from(w5c.STANDALONE_FAMILIES),
    opt_profile=st.sampled_from(tuple(w5c.OPTIMIZER_PROFILES_5C.keys())),
    d_mult=st.integers(min_value=16, max_value=128),
    n_l1=st.integers(min_value=2, max_value=20),
    delta_l=st.integers(min_value=1, max_value=12),
    micro_batch_n=st.integers(min_value=1, max_value=64),
)
def test_08b_hypothesis_fsdp2_byte_exactness_and_monotonicity(
    family: str,
    opt_profile: str,
    d_mult: int,
    n_l1: int,
    delta_l: int,
    micro_batch_n: int,
) -> None:
    eng = w5c.FSDP2MemoryPhysicsEngine5C()
    d_model = d_mult * 8  # Arbitrary non-pow2 width divisible by 8 (2|D, 4|D, even head_dim)
    c1 = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family=family,
        optimizer_profile=opt_profile,
        d_model=d_model,
        n_layers=n_l1,
        micro_batch_n=micro_batch_n,
    )
    c2 = w5c.FSDP2SizingConfig5C(
        hardware_id="gcp_2x_pro6000_192g",
        family=family,
        optimizer_profile=opt_profile,
        d_model=d_model,
        n_layers=n_l1 + delta_l,
        micro_batch_n=micro_batch_n,
    )
    b1 = eng.compute_memory_breakdown(c1, fail_closed=False)
    b2 = eng.compute_memory_breakdown(c2, fail_closed=False)
    assert b1.n_heads * b1.head_dim == d_model
    assert b2.total_peak_bytes_per_gpu > b1.total_peak_bytes_per_gpu
    assert b2.total_params > b1.total_params
    assert b1.total_peak_bytes_per_gpu == (
        b1.sharded_param_bytes_per_gpu
        + b1.sharded_grad_bytes_per_gpu
        + b1.sharded_opt_bytes_per_gpu
        + b1.fsdp2_comm_buffer_bytes_per_gpu
        + b1.ns_polar_fp64_workspace_bytes_per_gpu
        + b1.activation_peak_bytes_per_gpu
        + b1.cuda_nccl_fixed_bytes_per_gpu
        + b1.allocator_frag_bytes_per_gpu
    )

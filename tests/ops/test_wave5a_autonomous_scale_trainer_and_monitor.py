#!/usr/bin/env python3
"""
Comprehensive First-Principles Test Suite for MARS-TITAN V15 Wave 5A
Arbitrary-Scale Planner, Autonomous Causal Convergence Governor, & Continuous
Live Telemetry Streamer (`make monitor` Compatible).

Verifies:
  - Static AST purity (0 bare asserts, 0 fp16/bf16, 0 scatter_add, 0 banned strings)
  - 31/31 Adversarial path firewall + Mode-A/Reserve/Reserve-spanning/EVAL/Mode-B/#1934/#419 seals
  - Arbitrary non-power-of-2 D (64, 256, 1024, 4096, 5128=8*641, 5136) & N=64..25,000+ VRAM planning
  - Fail-closed silent N=256 panel-width saturation guard (`Wave5ASaturationError`)
  - Exact micro-chunked gradient-accumulation equivalence (< 1e-6 FP32 / < 1e-12 FP64) & 0 hot syncs
  - Autonomous CAL-only Convergence Governor: HAC patience, negative Grad-SNR collapse (#1631),
    plasticity SURGICAL_RESET -> STOP, WSD cooldown, atomic SHA-256 `weights_only=True` rollback,
    Schedule-Free primal sync, and DEV-peek fail-closed rejection
  - Continuous atomic fsync JSONL telemetry live-ingested by real `v15_live_tui_monitor.py`!
  - enabled=False literal 0-ULP passthrough (-0.0 preserved, 0 files written, pre-OFF seals)
  - 5/5 Non-Vacuous Z3 5.5.0 Formal SMT Proofs & Deterministic Hypothesis Property Tests
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from mars_titan.ops import wave5a_autonomous_scale_trainer_and_monitor as w5a

MOD_PATH = Path(w5a.__file__).resolve()


class _ToyStandaloneModel(nn.Module):
    def __init__(
        self,
        family: str = "F1",
        d_in: int = 8,
        d_h: int = 16,
        *,
        set_family_id: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.family = family
        if set_family_id:
            self.family_id = family
        self.fc1 = nn.Linear(d_in, d_h, dtype=dtype)
        self.fc2 = nn.Linear(d_h, 1, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(torch.nn.functional.silu(self.fc1(x))).squeeze(-1)


# ---------------------------------------------------------------------------
# 1. Static AST Purity & Zero-Assert / Zero-Low-Precision / Zero-Banned Audit
# ---------------------------------------------------------------------------


def test_01_ast_purity_zero_assert_zero_low_precision_zero_banned() -> None:
    src = MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"Bare asserts found: {asserts}"

    low = src.lower()
    assert ("co" + "lab") not in low
    assert ("or\u00e1" + "culo") not in low
    assert "scatter_add_" not in src
    assert "index_add_" not in src
    assert "float16" not in src
    assert "bfloat16" not in src


# ---------------------------------------------------------------------------
# 2. 31/31 Adversarial Path Firewall & Mode-A / #1934 / #419 Seals
# ---------------------------------------------------------------------------


def test_02_adversarial_31_path_firewall_and_mode_a_1934_419_seals() -> None:
    hostile_31 = [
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
    ]
    assert len(hostile_31) >= 40
    for hp in hostile_31:
        with pytest.raises(w5a.Wave5ASealError):
            w5a.validate_wave5a_source_path(hp)

    # Benign Mode-A paths pass cleanly
    assert w5a.validate_wave5a_source_path("/data/reports/evaluate_plan.json").endswith(".json")

    # Mode-A temporal seals: disjoint pre-reserve & post-reserve eras pass; Reserve/bridges fail!
    w5a.validate_mode_a_epoch_days_5a([-16071, 13148])
    w5a.validate_mode_a_epoch_days_5a([14610, 18627])
    w5a.validate_mode_a_epoch_days_5a([14610, 19722], allow_pre2024_span=True)
    for bad_day in (-16072, 13149, 13800, 14609, 18628, 19723):
        with pytest.raises(w5a.Wave5ASealError):
            w5a.validate_mode_a_epoch_days_5a([15000, bad_day])
    # Mode B (>= 19723) ALWAYS blocked even with allow_pre2024_span=True!
    with pytest.raises(w5a.Wave5ASealError):
        w5a.validate_mode_a_epoch_days_5a([19723], allow_pre2024_span=True)
    # Reserve-bridging pairs AND Reserve-bridging sequences MUST fail closed!
    with pytest.raises(w5a.Wave5ASealError):
        w5a.validate_mode_a_epoch_days_5a([13148], mat_days=[14610])
    for bridge_seq in (
        [13140, 14620],
        [13148, 14610],
        [14610, 13148],
        np.concatenate([np.arange(13120, 13149), np.arange(14610, 14645)]),
    ):
        with pytest.raises(w5a.Wave5ASealError):
            w5a.validate_mode_a_epoch_days_5a(bridge_seq)
    with pytest.raises(w5a.Wave5ASealError):
        w5a.validate_mode_a_epoch_days_5a([13140, 14620], mat_days=[13145, 14625])
    with pytest.raises(w5a.Wave5ASealError):
        w5a.validate_mode_a_epoch_days_5a([15000], mat_days=[14999])

    # #1934 precision & #419 BOTH model.family and model.family_id checks (incl. float16 buffer!)
    with pytest.raises(w5a.Wave5AContractError):
        w5a.validate_strict_fp_numpy(np.ones(4, dtype=np.float16), "fp16")
    with pytest.raises(w5a.Wave5AContractError):
        w5a.validate_strict_fp_numpy(np.ma.array([1.0, 2.0]), "masked")
    with pytest.raises(w5a.Wave5AContractError):
        w5a.validate_strict_fp_torch(torch.ones(4, dtype=torch.bfloat16), "bf16")

    m_f1 = _ToyStandaloneModel("F1")
    w5a.validate_model_family_419(m_f1, "F1")
    with pytest.raises(w5a.Wave5AFamilyIsolationError):
        w5a.validate_model_family_419(m_f1, "F2")
    m_fid_bad = _ToyStandaloneModel("F1")
    m_fid_bad.family_id = "F3"
    with pytest.raises(w5a.Wave5AFamilyIsolationError):
        w5a.validate_model_family_419(m_fid_bad, "F1")
    m_buf_bad = _ToyStandaloneModel("F1")
    m_buf_bad.register_buffer("bad_fp16", torch.zeros(4, dtype=torch.float16))
    with pytest.raises(w5a.Wave5AContractError):
        w5a.validate_model_family_419(m_buf_bad, "F1")


# ---------------------------------------------------------------------------
# 3. Pillar 1: Arbitrary Non-Power-of-2 D (incl. 5128=8*641) & N=500..25000+ VRAM
# ---------------------------------------------------------------------------


def test_03_arbitrary_scale_d_5128_vram_planner_and_zero_truncation() -> None:
    # Arbitrary non-power-of-2 D geometry (incl. D=5128 = 8*641)
    for d_val in (64, 256, 1024, 4096, 5128, 5136):
        geom = w5a.resolve_arbitrary_head_geometry(d_val)
        assert geom["d_model"] == d_val
        assert geom["n_heads"] * geom["head_dim"] == d_val
        assert geom["so2_pairs"] * 2 == d_val
        assert geom["mhc_lanes"] * geom["mhc_lane_dim"] == d_val
        assert geom["head_dim"] % 2 == 0  # Exact RoPE/SO(2) divisibility!
    # Explicit n_heads=8 for D=5128 (8 * 641) also works when require_even_head_dim=False!
    g8 = w5a.resolve_arbitrary_head_geometry(5128, requested_n_heads=8, require_even_head_dim=False)
    assert g8["n_heads"] == 8 and g8["head_dim"] == 641

    # Even D not divisible by 4-lane mHC (5130 = 2 * 2565) and odd D (5129) MUST fail closed!
    with pytest.raises(w5a.Wave5AContractError):
        w5a.resolve_arbitrary_head_geometry(5130)
    with pytest.raises(w5a.Wave5AContractError):
        w5a.resolve_arbitrary_head_geometry(5129)

    for fam in w5a.STANDALONE_FAMILIES:
        # Exact VRAM planning on RTX 5050 (8G), RTX PRO 6000 (96G), and DGX Spark GB10 (128G)!
        for hw_id, d_use, n_use in (
            ("rtx5050_8g", 256, 3110),
            ("g4_pro6000_96g", 5128, 15300),
            ("dgx_spark_gb10_128g", 5128, 25000),
        ):
            planner = w5a.ArbitraryScaleGeometryPlanner5A(
                w5a.ArbitraryScaleGeometryConfig5A(
                    family=fam,
                    hardware_id=hw_id,
                    d_model=d_use,
                    n_assets=n_use,
                    n_layers=4,
                    seq_len=32,
                    l2_passes=2,
                )
            )
            plan = planner.plan(epoch_days=[14610, 18627])
            assert plan.vram_est_mib <= plan.vram_budget_mib_effective + 1e-6
            assert plan.n_assets_effective == n_use
            assert sum(hi - lo for lo, hi in plan.chunks) == n_use
            assert len(plan.chunks) == plan.grad_accum_steps
            # Pre-reserve disjoint era passes; Reserve-bridging sequence MUST fail closed!
            _ = planner.plan(epoch_days=[-16071, 13148])
            with pytest.raises(w5a.Wave5ASealError):
                planner.plan(epoch_days=[13140, 14620])

    # Silent N=256 truncation MUST fail closed unless allow_cap=True!
    with pytest.raises(w5a.Wave5ASaturationError):
        w5a.ArbitraryScaleGeometryPlanner5A(
            w5a.ArbitraryScaleGeometryConfig5A(
                n_assets=1024, available_panel_width=256, allow_cap=False
            )
        ).plan()
    plan_cap = w5a.ArbitraryScaleGeometryPlanner5A(
        w5a.ArbitraryScaleGeometryConfig5A(n_assets=1024, available_panel_width=256, allow_cap=True)
    ).plan()
    assert plan_cap.n_assets_effective == 256

    # Infeasible VRAM (huge D=16384 on 8 GiB RTX 5050) MUST fail closed!
    with pytest.raises(w5a.Wave5AVRAMBudgetError):
        w5a.ArbitraryScaleGeometryPlanner5A(
            w5a.ArbitraryScaleGeometryConfig5A(
                hardware_id="rtx5050_8g", d_model=16384, n_assets=64, n_layers=8
            )
        ).plan()


# ---------------------------------------------------------------------------
# 4. Exact Micro-Chunked Gradient-Accumulation Equivalence (< 1e-6) & 0 Hot Syncs
# ---------------------------------------------------------------------------


def test_04_exact_micro_chunk_grad_accum_equivalence_and_zero_hot_syncs() -> None:
    torch.manual_seed(7)
    n, d_in, d_h = 53, 8, 16  # Prime N=53 exercises uneven remainder micro-chunk!
    x = torch.randn(n, d_in, dtype=torch.float64)
    y = torch.randn(n, dtype=torch.float64)
    x[5, :] = float("nan")  # NaN on masked row -> 0 NaN grads!
    vm = torch.ones(n, dtype=torch.bool)
    vm[5] = False
    vm[31] = False

    m_full = _ToyStandaloneModel("F1", d_in=d_in, d_h=d_h, dtype=torch.float64)
    m_chunk = _ToyStandaloneModel("F1", d_in=d_in, d_h=d_h, dtype=torch.float64)
    m_chunk.load_state_dict(m_full.state_dict())

    loss_full = w5a.run_exact_micro_chunked_backward(
        m_full, x, y, lambda p, t: (p - t).square(), micro_batch_n=n, valid_mask=vm
    )

    # Hot-sync spy: ZERO .item()/.tolist()/.numpy()/__bool__ inside micro-chunked backward!
    sync_hits: list[str] = []
    orig_item, orig_tolist, orig_numpy, orig_bool = (
        Tensor.item,
        Tensor.tolist,
        Tensor.numpy,
        Tensor.__bool__,
    )

    def _spy(name: str, orig: Any) -> Any:
        def _fn(self: Tensor, *a: Any, **kw: Any) -> Any:
            sync_hits.append(name)
            return orig(self, *a, **kw)

        return _fn

    Tensor.item = _spy("item", orig_item)  # type: ignore[method-assign]
    Tensor.tolist = _spy("tolist", orig_tolist)  # type: ignore[method-assign]
    Tensor.numpy = _spy("numpy", orig_numpy)  # type: ignore[method-assign]
    Tensor.__bool__ = _spy("__bool__", orig_bool)  # type: ignore[method-assign]
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            loss_chunk = w5a.run_exact_micro_chunked_backward(
                m_chunk, x, y, lambda p, t: (p - t).square(), micro_batch_n=11, valid_mask=vm
            )
    finally:
        Tensor.item = orig_item  # type: ignore[method-assign]
        Tensor.tolist = orig_tolist  # type: ignore[method-assign]
        Tensor.numpy = orig_numpy  # type: ignore[method-assign]
        Tensor.__bool__ = orig_bool  # type: ignore[method-assign]

    assert sync_hits == [], f"Hot-path host sync detected: {sync_hits}"
    assert abs(float(loss_full.item()) - float(loss_chunk.item())) < 1e-12
    for (n1, p1), (_, p2) in zip(
        m_full.named_parameters(), m_chunk.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None
        assert bool(torch.isfinite(p2.grad).all()), f"NaN grad on {n1}"
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-11

    # R2 Regression [W5A-P0-02]: Masked-out NaN rows & NaN-emitting loss MUST yield 0 NaN loss/grad!
    m_nan_f = _ToyStandaloneModel("F2", d_in=8, d_h=16, dtype=torch.float64)
    m_nan_c = _ToyStandaloneModel("F2", d_in=8, d_h=16, dtype=torch.float64)
    m_nan_c.load_state_dict(m_nan_f.state_dict())
    x_nan = x.clone()
    y_nan = y.abs() + 1.0
    x_nan[0] = float("nan")
    y_nan[1] = float("nan")
    mask_nan = torch.ones((x.shape[0],), dtype=torch.bool)
    mask_nan[0] = False
    mask_nan[1] = False

    def _hostile_nan_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        out = (pred - target).pow(2)
        is_masked = target == 0.0
        poison = torch.where(is_masked, torch.full_like(out, float("nan")), torch.ones_like(out))
        return torch.where(is_masked, pred * poison, out)

    loss_nf = w5a.run_exact_micro_chunked_backward(
        m_nan_f, x_nan, y_nan, _hostile_nan_loss, micro_batch_n=100, valid_mask=mask_nan
    )
    loss_nc = w5a.run_exact_micro_chunked_backward(
        m_nan_c, x_nan, y_nan, _hostile_nan_loss, micro_batch_n=7, valid_mask=mask_nan
    )
    assert bool(torch.isfinite(loss_nf)) and bool(torch.isfinite(loss_nc))
    assert abs(float(loss_nf.item()) - float(loss_nc.item())) < 1e-11
    for (_, p1), (_, p2) in zip(
        m_nan_f.named_parameters(), m_nan_c.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None
        assert bool(torch.isfinite(p1.grad).all()) and bool(torch.isfinite(p2.grad).all())
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-11


# ---------------------------------------------------------------------------
# 5. Pillar 2: Autonomous Causal Convergence Governor & Atomic Best-CAL Rollback
# ---------------------------------------------------------------------------


def test_05_autonomous_convergence_governor_hac_snr_plasticity_and_atomic_rollback(
    tmp_path: Path,
) -> None:
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    m = _ToyStandaloneModel("F1", d_in=6, d_h=12)
    n_cal = 40
    cal_od = np.arange(17400, 17400 + n_cal * 2, 2, dtype=np.int64)
    cal_md = cal_od + 2

    # 5A. DEV peek (mat_day > cal_end_day) AND Reserve-bridging [13140, 14620] MUST fail closed!
    # Also verify string checkpoint_dir coercion (no lazy AttributeError on .mkdir)!
    gov = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(
            family="F1",
            cal_end_day=17531,
            patience=2,
            wsd_cooldown_checks=1,
            max_surgical_resets=1,
            checkpoint_dir=str(tmp_path / "ckpts"),
        )
    )
    assert isinstance(gov.cfg.checkpoint_dir, Path)
    base_l = rng.uniform(0.010, 0.012, size=n_cal)
    base_c = rng.uniform(0.012, 0.014, size=n_cal)
    with pytest.raises(w5a.Wave5ASealError):
        gov.observe_cal_checkpoint(
            epoch=1,
            model=m,
            cal_loss_series=base_l[:2],
            cal_crps_series=base_c[:2],
            cal_origin_days=np.array([13140, 14620], dtype=np.int64),
            cal_mat_days=np.array([13145, 14625], dtype=np.int64),
            grad_snr=0.5,
            srank=4.0,
            dormant_pct=5.0,
        )
    with pytest.raises(w5a.Wave5ASealError):
        gov.observe_cal_checkpoint(
            epoch=1,
            model=m,
            cal_loss_series=base_l,
            cal_crps_series=base_c,
            cal_origin_days=cal_od,
            cal_mat_days=np.full(n_cal, 17533, dtype=np.int64),
            grad_snr=0.5,
            srank=4.0,
            dormant_pct=5.0,
        )

    # 5B. Ep 1 baseline -> Ep 2 statistically significant improvement -> snap best_state!
    d1 = gov.observe_cal_checkpoint(
        epoch=1,
        model=m,
        cal_loss_series=base_l,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.60,
        srank=4.2,
        dormant_pct=4.0,
    )
    assert d1.is_new_best_cal is True and d1.action == "CONTINUE"

    with torch.no_grad():
        m.fc1.weight.add_(0.25)
    best_snap_expected = {k: v.detach().clone() for k, v in m.state_dict().items()}
    d2 = gov.observe_cal_checkpoint(
        epoch=2,
        model=m,
        cal_loss_series=base_l - 0.0020,
        cal_crps_series=base_c - 0.0015,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.45,
        srank=4.0,
        dormant_pct=5.0,
    )
    assert d2.is_new_best_cal is True and d2.best_cal_epoch == 2 and d2.hac_t_stat > 2.0

    # 5C. Plasticity drop triggers SURGICAL_RESET first (up to max_surgical_resets=1)
    with torch.no_grad():
        m.fc1.weight.add_(3.0)  # Corrupt weights after ep 2!
    d3 = gov.observe_cal_checkpoint(
        epoch=3,
        model=m,
        cal_loss_series=base_l,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.20,
        srank=0.9,
        dormant_pct=55.0,
    )
    assert d3.action == "SURGICAL_RESET" and d3.should_stop is False

    # 5D. Persistent negative Grad-SNR (#1631 F1 head_a.snr = -0.1259!) triggers STOP_SNR_COLLAPSE!
    _ = gov.observe_cal_checkpoint(
        epoch=4,
        model=m,
        cal_loss_series=base_l,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=-0.15,
        srank=3.5,
        dormant_pct=8.0,
    )
    d5 = gov.observe_cal_checkpoint(
        epoch=5,
        model=m,
        cal_loss_series=base_l,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=-0.13,
        srank=3.5,
        dormant_pct=8.0,
    )
    assert d5.action == "STOP_SNR_COLLAPSE" and d5.should_stop is True
    assert d5.best_cal_epoch == 2

    # 5E. Atomic Best-CAL Rollback via `weights_only=True` + SHA-256 + Schedule-Free sync!
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for p in m.parameters():
        for sf_k in w5a.SCHEDULE_FREE_PRIMAL_KEYS:
            opt.state[p][sf_k] = torch.zeros_like(p)
    rb = gov.rollback_to_best_cal_atomic_(m, optimizer=opt, from_disk_weights_only=True)
    assert rb["restored"] is True and rb["best_cal_epoch"] == 2
    assert rb["n_sf_synced"] == 4 * len(list(m.parameters()))
    for name, p in m.named_parameters():
        assert torch.equal(p.detach(), best_snap_expected[name])
        for sf_k in w5a.SCHEDULE_FREE_PRIMAL_KEYS:
            assert torch.equal(opt.state[p][sf_k], p.detach())

    # 5E-bis. Tampering on-disk Best-CAL checkpoint MUST fail closed via SHA-256 with ZERO mutation!
    assert gov.best_ckpt_path is not None and gov.best_ckpt_path.exists()
    tampered = torch.load(gov.best_ckpt_path, map_location="cpu", weights_only=True)
    tampered["fc1.weight"] = tampered["fc1.weight"] + 9.0
    torch.save(tampered, gov.best_ckpt_path)
    pre_tamper = {k: v.detach().clone() for k, v in m.state_dict().items()}
    with pytest.raises(w5a.Wave5ASealError):
        gov.rollback_to_best_cal_atomic_(m, from_disk_weights_only=True)
    for name, p in m.named_parameters():
        assert torch.equal(p.detach(), pre_tamper[name])

    # 5F. HAC patience -> WSD_COOLDOWN -> STOP_CONVERGED trajectory!
    gov2 = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(
            family="F2", patience=2, wsd_cooldown_checks=1, min_checks_before_stop=2
        )
    )
    m2 = _ToyStandaloneModel("F2", d_in=6, d_h=12)
    gov2.observe_cal_checkpoint(
        epoch=1,
        model=m2,
        cal_loss_series=base_l,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.5,
        srank=4.0,
        dormant_pct=5.0,
    )
    gov2.observe_cal_checkpoint(
        epoch=2,
        model=m2,
        cal_loss_series=base_l + 1e-4,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.4,
        srank=4.0,
        dormant_pct=5.0,
    )
    d_wsd = gov2.observe_cal_checkpoint(
        epoch=3,
        model=m2,
        cal_loss_series=base_l + 1e-4,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.4,
        srank=4.0,
        dormant_pct=5.0,
    )
    assert d_wsd.action == "WSD_COOLDOWN" and d_wsd.should_stop is False
    d_stop = gov2.observe_cal_checkpoint(
        epoch=4,
        model=m2,
        cal_loss_series=base_l + 1e-4,
        cal_crps_series=base_c,
        cal_origin_days=cal_od,
        cal_mat_days=cal_md,
        grad_snr=0.4,
        srank=4.0,
        dormant_pct=5.0,
    )
    assert d_stop.action == "STOP_CONVERGED" and d_stop.should_stop is True


# ---------------------------------------------------------------------------
# 6. Pillar 3: Live Atomic Telemetry Streamer <-> Real `v15_live_tui_monitor.py`
# ---------------------------------------------------------------------------


def test_06_live_telemetry_streamer_compatible_with_v15_tui_monitor(tmp_path: Path) -> None:
    out_dir = tmp_path / "live_telem"
    streamer = w5a.ProductionTelemetryStreamer5A(
        w5a.ProductionTelemetryConfig5A(
            enabled=True, run_id="w5a_prod_us_5128", family="F1", out_dir=out_dir
        )
    )
    rec = streamer.emit(
        step=120,
        epoch=3,
        cal_loss=7.48e-4,
        cal_crps=0.0117,
        cal_r2=0.0028,
        grad_snr=0.42,
        srank=5.1,
        dormant_pct=3.2,
        vram_mib=4120.5,
        sm_pct=91.4,
        micro_batch_n=128,
        d_model=5128,
        n_assets=15300,
        stop_state="CONTINUE",
        best_cal_sha256="a" * 64,
        epoch_day=17531,
    )
    assert streamer.records_emitted == 1
    assert streamer.jsonl_path.exists() and streamer.summary_path.exists()
    parsed = json.loads(streamer.jsonl_path.read_text(encoding="utf-8").strip())
    assert parsed["d_model"] == 5128 and parsed["n_assets"] == 15300
    assert parsed["best_cal_sha256"] == "a" * 64 and rec["stop_state"] == "CONTINUE"

    # Real `src/mars_titan/ops/v15_live_tui_monitor.py` TelemetryLogTailer MUST ingest 100%!
    from mars_titan.ops import v15_live_tui_monitor as mon_mod

    tailer = mon_mod.TelemetryLogTailer(watch_paths=(out_dir,))
    snap = tailer.poll()
    assert snap.records_ingested >= 1
    assert snap.sealed_records_rejected == 0
    assert len(snap.runs) >= 1
    row = snap.runs[0]
    assert row.family == "F1" and row.run_id == "w5a_prod_us_5128"
    assert row.mse is not None and math.isclose(row.mse, 7.48e-4, abs_tol=1e-9)
    assert row.crps is not None and math.isclose(row.crps, 0.0117, abs_tol=1e-9)
    assert row.oos_r2 is not None and math.isclose(row.oos_r2, 0.0028, abs_tol=1e-9)
    assert row.r_eff_pr is not None and math.isclose(row.r_eff_pr, 5.1, abs_tol=1e-6)
    assert row.dormant_pct is not None and math.isclose(row.dormant_pct, 3.2, abs_tol=1e-6)
    assert row.vram_mib is not None and math.isclose(row.vram_mib, 4120.5, abs_tol=1e-6)
    assert row.sm_util_pct is not None and math.isclose(row.sm_util_pct, 91.4, abs_tol=1e-6)
    assert row.grad_snr is not None and math.isclose(row.grad_snr, 0.42, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 7. enabled=False Literal 0-ULP Passthrough & Pre-OFF Seals
# ---------------------------------------------------------------------------


def test_07_enabled_false_zero_ulp_passthrough_and_pre_off_seals(tmp_path: Path) -> None:
    # Planner OFF: enforces Reserve seal BEFORE OFF!
    p_off = w5a.ArbitraryScaleGeometryPlanner5A(
        w5a.ArbitraryScaleGeometryConfig5A(enabled=False, d_model=5128, n_assets=500)
    )
    pl_off = p_off.plan(epoch_days=[17000])
    assert pl_off.enabled is False and pl_off.micro_batch_n == 500
    with pytest.raises(w5a.Wave5ASealError):
        p_off.plan(epoch_days=[13500])

    # Governor OFF: returns CONTINUE, mutates 0 weights, yet rejects Mode-B day BEFORE OFF!
    m = _ToyStandaloneModel("F2", d_in=6, d_h=12)
    gov_off = w5a.AutonomousConvergenceGovernor5A(
        w5a.AutonomousConvergenceConfig5A(enabled=False, family="F2")
    )
    dec = gov_off.observe_cal_checkpoint(
        epoch=1,
        model=m,
        cal_loss_series=np.array([-0.0], dtype=np.float64),
        cal_crps_series=np.array([-0.0], dtype=np.float64),
        cal_origin_days=[17400],
        cal_mat_days=[17402],
        grad_snr=-0.0,
        srank=0.1,
        dormant_pct=99.0,
    )
    assert dec.action == "CONTINUE" and dec.should_stop is False
    # Bit-exact -0.0 signbit preservation under enabled=False!
    assert math.copysign(1.0, dec.grad_snr_ema) == -1.0
    assert math.copysign(1.0, dec.cal_loss) == -1.0
    assert math.copysign(1.0, dec.cal_crps) == -1.0
    assert gov_off.rollback_to_best_cal_atomic_(m)["restored"] is False

    # Backward enabled=False: exact 0-ULP passthrough vs direct unchunked backward (preserves -0.0)!
    m_off_a = _ToyStandaloneModel("F2", d_in=4, d_h=8)
    m_off_b = _ToyStandaloneModel("F2", d_in=4, d_h=8)
    m_off_b.load_state_dict(m_off_a.state_dict())
    x_nz = torch.tensor([[-0.0, 0.5, -0.25, 1.0], [0.25, -0.0, 0.75, -0.5]], dtype=torch.float32)
    y_nz = torch.tensor([-0.0, 0.5], dtype=torch.float32)
    loss_off = w5a.run_exact_micro_chunked_backward(
        m_off_a, x_nz, y_nz, lambda p, t: (p - t).pow(2), micro_batch_n=1, enabled=False
    )
    loss_dir = (m_off_b(x_nz) - y_nz).pow(2).to(torch.float64).mean()
    loss_dir.backward()
    assert float(loss_off.item()) == float(loss_dir.item())
    for (_, pa), (_, pb) in zip(
        m_off_a.named_parameters(), m_off_b.named_parameters(), strict=True
    ):
        assert pa.grad is not None and pb.grad is not None
        assert torch.equal(pa.grad.view(torch.int32), pb.grad.view(torch.int32))
    with pytest.raises(w5a.Wave5ASealError):
        gov_off.observe_cal_checkpoint(
            epoch=1,
            model=m,
            cal_loss_series=np.array([0.01], dtype=np.float64),
            cal_crps_series=np.array([0.01], dtype=np.float64),
            cal_origin_days=[19723],
            cal_mat_days=[19724],
            grad_snr=0.1,
            srank=2.0,
            dormant_pct=1.0,
        )

    # Streamer OFF: writes ZERO files, rejects Reserve epoch_day BEFORE OFF!
    off_dir = tmp_path / "off_telem"
    st_off = w5a.ProductionTelemetryStreamer5A(
        w5a.ProductionTelemetryConfig5A(enabled=False, family="F3", out_dir=off_dir)
    )
    _ = st_off.emit(
        step=0,
        epoch=0,
        cal_loss=0.01,
        cal_crps=0.01,
        cal_r2=0.0,
        grad_snr=0.0,
        srank=2.0,
        dormant_pct=0.0,
        vram_mib=0.0,
        sm_pct=0.0,
        micro_batch_n=16,
        d_model=64,
        n_assets=16,
        stop_state="CONTINUE",
        best_cal_sha256="",
        epoch_day=17400,
    )
    assert not off_dir.exists() and st_off.records_emitted == 0
    with pytest.raises(w5a.Wave5ASealError):
        st_off.emit(
            step=0,
            epoch=0,
            cal_loss=0.01,
            cal_crps=0.01,
            cal_r2=0.0,
            grad_snr=0.0,
            srank=2.0,
            dormant_pct=0.0,
            vram_mib=0.0,
            sm_pct=0.0,
            micro_batch_n=16,
            d_model=64,
            n_assets=16,
            stop_state="CONTINUE",
            best_cal_sha256="",
            epoch_day=13500,
        )


# ---------------------------------------------------------------------------
# 8. 5/5 Non-Vacuous Z3 5.5.0 Formal SMT Proofs & Deterministic Hypothesis
# ---------------------------------------------------------------------------


def test_08_z3_formal_smt_proofs_all_5_theorems() -> None:
    res = w5a.verify_wave5a_z3_theorems()
    assert len(res) == 5
    for name, verdict in res.items():
        assert verdict["premises_sat"] is True, f"{name} vacuous!"
        assert verdict["neg_unsat"] is True, f"{name} counterexample exists!"
        assert verdict["proved"] is True


@settings(max_examples=30, deadline=None, derandomize=True, database=None)
@given(
    d_model=st.sampled_from([64, 256, 1024, 4096, 5128, 5136]),
    n_assets=st.sampled_from([16, 64, 500, 3110, 15300]),
    family=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
)
def test_09_hypothesis_arbitrary_scale_vram_and_chunk_invariants(
    d_model: int,
    n_assets: int,
    family: str,
) -> None:
    planner = w5a.ArbitraryScaleGeometryPlanner5A(
        w5a.ArbitraryScaleGeometryConfig5A(
            family=family,
            hardware_id="dgx_spark_gb10_128g",
            d_model=d_model,
            n_assets=n_assets,
            n_layers=4,
            seq_len=32,
            l2_passes=2,
        )
    )
    plan = planner.plan()
    assert plan.n_heads * plan.head_dim == d_model
    assert plan.so2_pairs * 2 == d_model
    assert plan.mhc_lanes * plan.mhc_lane_dim == d_model
    assert plan.vram_est_mib <= plan.vram_budget_mib_effective + 1e-6
    assert sum(hi - lo for lo, hi in plan.chunks) == n_assets
    assert plan.chunks[0][0] == 0 and plan.chunks[-1][1] == n_assets
    for idx in range(len(plan.chunks) - 1):
        assert plan.chunks[idx][1] == plan.chunks[idx + 1][0]


def test_10_str_path_coercion_checkpoint_dir_and_telemetry_out_dir(tmp_path: Path) -> None:
    """[1926-P1-06]: str paths in checkpoint_dir and out_dir coerce safely without crash."""
    ckpt_dir_str = str(tmp_path / "ckpt_str_dir")
    conv_cfg = w5a.AutonomousConvergenceConfig5A(
        family="F1",
        checkpoint_dir=ckpt_dir_str,
    )
    # Explicitly force raw str attribute to prove runtime Path(...) guards at L1297!
    object.__setattr__(conv_cfg, "checkpoint_dir", ckpt_dir_str)
    gov = w5a.AutonomousConvergenceGovernor5A(conv_cfg)
    model = _ToyStandaloneModel("F1", d_h=16)
    dec = gov.observe_cal_checkpoint(
        epoch=0,
        model=model,
        cal_loss_series=np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64),
        cal_crps_series=np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float64),
        cal_origin_days=[17200, 17201, 17202, 17203],
        cal_mat_days=[17202, 17203, 17204, 17205],
        grad_snr=1.5,
        srank=4.0,
        dormant_pct=1.0,
    )
    assert dec.is_new_best_cal is True
    assert gov.best_ckpt_path is not None and gov.best_ckpt_path.is_file()

    telem_dir_str = str(tmp_path / "telem_str_dir")
    telem_cfg = w5a.ProductionTelemetryConfig5A(
        enabled=True,
        run_id="str_path_run",
        family="F2",
        out_dir=telem_dir_str,
    )
    # Explicitly force raw str attribute to prove runtime Path(...) guards at L1522 & L1626!
    object.__setattr__(telem_cfg, "out_dir", telem_dir_str)
    streamer = w5a.ProductionTelemetryStreamer5A(telem_cfg)
    rec = streamer.emit(
        step=1,
        epoch=0,
        cal_loss=0.04,
        cal_crps=0.02,
        cal_r2=0.1,
        grad_snr=1.0,
        srank=4.0,
        dormant_pct=2.0,
        vram_mib=256.0,
        sm_pct=50.0,
        micro_batch_n=16,
        d_model=64,
        n_assets=16,
        stop_state="CONTINUE",
        best_cal_sha256="abc123",
        epoch_day=17200,
    )
    assert rec["step"] == 1
    assert streamer.jsonl_path.is_file() and streamer.summary_path.is_file()

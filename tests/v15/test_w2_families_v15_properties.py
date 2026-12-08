"""Deterministic Hypothesis & invariant tests for Wave-2 Unit W2-B1 (``#2646``).

Covers:
  - Clean-boot ``python -B -W error`` import purity on all 10 owned modules (``F-08/P0-5/S1-P1-01``)
  - Split-cuDNN mixed-API recovery without ``hasattr`` on ``ContextProp`` (``F-07/P1-1``)
  - ``autocast(bf16)`` ``.backward()`` fail-closed guards (``S1-P1-02``)
  - Tri-state ``EraTag`` ``modality_mask`` (``STALE_PIT=0`` preserved active) & JEPA ``fresh_scale``
    applied AFTER ``fp64_safe_rmsnorm`` (``F-10``)
  - ``UnifiedHorizonHead`` ``FIX-05`` (``denom_v`` ruin recovery norm, detached abstain trunk,
    smooth recovery STE clamp with exact ``0.0``/``eps_ruin`` endpoints) & ``U-02``
    (``horizon_scale_norm``, ``use_gaussian_gap_init``, ``discrete_oq``, ``sqf_linear``)
  - ``DifferentiableKKTDecisionHead`` ``FIX-06`` (soft-box STE zero primal drift, ``0%`` zero-grad
    on US 2%-cap & CN ``T+1`` sell-locked, ``0.000e+00`` FM-8 bleed, ``w_crps >= 0.25`` guard)
  - Overflow/underflow/cancellation-safe ``_annualized_sharpe_fp64`` (``P1-8``)
  - Strict scalar/array/bool validation (``P1-3/P1-4/P1-6/P1-9``)
  - Deferred ``out_err_flag`` device bitmask checks (``F-14``)
  - Exact double-double compensated ``wealth_curve_stats`` scan (``CX-W2-10`` <= 2 ULPs)
  - Certified Blackwell kernel wiring parity (``K1, K2, K3, K4, K6, FE-1, FE-4``)
  - Opt-in V15 upgrades: ``U-14`` (128-bucket factor decompose + ``DyadicRotarySO2PhaseBank``),
    ``U-10`` (``ObservedSlotEncoder``), ``FIX-11`` (``DualSSABridge`` ``force_sparse``)
  - Zero bare ``ast.Assert`` & zero ``hasattr(..., "fp32_precision")`` across all 10 owned files.
"""

from __future__ import annotations

import ast
import decimal
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.evaluation.granular_evaluator import compound_wealth_curve, wealth_curve_stats
from mars_titan.models.titans.differential_attention import DifferentialMap
from mars_titan.v15.contracts.types import DataMode, EraTag, InstrumentType, MarketId
from mars_titan.v15.families import (
    DatasetEra,
    DualSSABridge,
    DualSSABridgeConfig,
    ObservedSlotEncoder,
    TypedEraBatch,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    compute_unified_horizon_loss,
    crps_mix_loss_fp64,
    pinball_loss_fp64,
)
from mars_titan.v15.families.adapter_registry import _sanitize_mapping_by_era_presence
from mars_titan.v15.kernels.ssa_cross_sectional import CrossSectionalSSA
from mars_titan.v15.kernels.ssa_temporal import TemporalSSA
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    DyadicRotarySO2PhaseBank,
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15IntraFamilyCoupling,
    V15KillSwitchSignal,
    _assert_nonneg_finite_float,
    _assert_positive_finite_float,
    _coerce_data_mode,
    _validate_unit_scale,
    assert_v15_strict_fp32_runtime,
    configure_v15_strict_fp32_runtime,
    fm8_partitioned_factor_decompose,
    fm8_partitioned_gaussian_rank_features,
    pairwise_phase_sphere_retract_fp64,
    project_box_neutral_exact_fp64,
    titans_mac_qknorm_differential,
)
from mars_titan.v15.tier_b.posttrain_sft_rl_engine import (
    DifferentiableKKTDecisionHead,
    PostTrainSFTConfig,
    _annualized_sharpe_fp64,
    _is_strict_signed_int_ndarray,
    _require_finite_float,
    _require_strict_int,
    compute_20atom_crps_fz0_loss_fp64,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OWNED_PROD_FILES: tuple[str, ...] = (
    "src/mars_titan/v15/families/__init__.py",
    "src/mars_titan/v15/families/dataset_era_adapter.py",
    "src/mars_titan/v15/families/dual_ssa_bridge.py",
    "src/mars_titan/v15/families/unified_horizon_head.py",
    "src/mars_titan/v15/families/adapter_registry.py",
    "src/mars_titan/v15/kernels/ssa_temporal.py",
    "src/mars_titan/v15/kernels/ssa_cross_sectional.py",
    "src/mars_titan/v15/tier_b/intra_family_deep_coupling.py",
    "src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py",
    "src/mars_titan/evaluation/granular_evaluator.py",
)
OWNED_MODULES: tuple[str, ...] = (
    "mars_titan.v15.families",
    "mars_titan.v15.families.dataset_era_adapter",
    "mars_titan.v15.families.dual_ssa_bridge",
    "mars_titan.v15.families.unified_horizon_head",
    "mars_titan.v15.families.adapter_registry",
    "mars_titan.v15.kernels.ssa_temporal",
    "mars_titan.v15.kernels.ssa_cross_sectional",
    "mars_titan.v15.tier_b.intra_family_deep_coupling",
    "mars_titan.v15.tier_b.posttrain_sft_rl_engine",
    "mars_titan.evaluation.granular_evaluator",
)


def _ulp_distance_f64(a: float, b: float) -> int:
    ia = int(np.frombuffer(np.float64(a).tobytes(), dtype=np.int64)[0])
    ib = int(np.frombuffer(np.float64(b).tobytes(), dtype=np.int64)[0])
    if ia < 0:
        ia = -(1 << 63) - ia
    if ib < 0:
        ib = -(1 << 63) - ib
    return abs(ia - ib)


# ---------------------------------------------------------------------------
# 1. Clean-Boot Import Purity & P1-1 Split-cuDNN Recovery & AST Hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod_name", OWNED_MODULES)
def test_clean_boot_import_leaves_all_fp32_knobs_untouched(mod_name: str) -> None:
    code = (
        "import importlib, torch\n"
        "def snap():\n"
        "    be = torch.backends\n"
        "    return (\n"
        "        be.fp32_precision,\n"
        "        be.cuda.matmul.fp32_precision,\n"
        "        be.cuda.matmul.allow_tf32,\n"
        "        be.cudnn.fp32_precision,\n"
        "        be.cudnn.conv.fp32_precision,\n"
        "        be.cudnn.rnn.fp32_precision,\n"
        "        be.cudnn.allow_tf32,\n"
        "        be.mkldnn.fp32_precision,\n"
        "        be.mkldnn.matmul.fp32_precision,\n"
        "        be.mkldnn.conv.fp32_precision,\n"
        "        be.mkldnn.rnn.fp32_precision,\n"
        "        torch.get_float32_matmul_precision(),\n"
        "        str(torch.get_default_dtype()),\n"
        "    )\n"
        "before = snap()\n"
        f"importlib.import_module({mod_name!r})\n"
        "after = snap()\n"
        "if before != after:\n"
        "    raise SystemExit(f'KNOB_MUTATION {before!r} -> {after!r}')\n"
        "print('PURE')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"{mod_name}: rc={proc.returncode} err={proc.stderr!r}"
    assert proc.stdout.strip() == "PURE"


def test_p1_1_configure_strict_fp32_recovers_from_split_cudnn_mixed_api() -> None:
    cudnn_be = torch.backends.cudnn
    cudnn_be.conv.fp32_precision = "ieee"
    cudnn_be.rnn.fp32_precision = "tf32"
    configure_v15_strict_fp32_runtime()
    assert_v15_strict_fp32_runtime()
    # Must NOT raise mixed-API RuntimeError on subsequent cudnn.allow_tf32 read
    assert bool(cudnn_be.allow_tf32) is False


def test_zero_bare_asserts_and_zero_hasattr_fp32_precision_ast() -> None:
    for rel in OWNED_PROD_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert assert_lines == [], f"Bare assert found in {rel} at lines {assert_lines}"
        bad_hasattr: list[int] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "hasattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "fp32_precision"
            ):
                bad_hasattr.append(node.lineno)
        assert bad_hasattr == [], f"hasattr(..., 'fp32_precision') in {rel} at lines {bad_hasattr}"


# ---------------------------------------------------------------------------
# 2. S1-P1-02: autocast(bf16) .backward() Guards
# ---------------------------------------------------------------------------


def test_s1_p1_02_autocast_bf16_backward_guards() -> None:
    torch.manual_seed(7)
    # UnifiedHorizonHead
    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    h1 = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
    out1 = uhh(h1)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|autocast|mixed-precision"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        out1.quantiles_log.sum().backward()

    # TemporalSSA
    tssa = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
    h2 = torch.randn(1, 6, 16, dtype=torch.float32, requires_grad=True)
    out2 = tssa(h2)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|mixed-precision|autocast"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        out2.sum().backward()

    # CrossSectionalSSA
    cssa = CrossSectionalSSA(d_model=16, n_heads=2, n_landmarks=4, k_peer=2, k_lead=2, d_idx=8)
    h3 = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    uid = torch.arange(1, 5, dtype=torch.int64)
    mkt = torch.full((4,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((4,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    out3 = cssa(h3, asset_uid=uid, market_id=mkt, instrument_type=inst)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|mixed-precision|autocast"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        out3.sum().backward()

    # DualSSABridge
    bridge = DualSSABridge(DualSSABridgeConfig(hidden_dim=16, n_heads=2, n_kv_heads=1))
    h4 = torch.randn(1, 3, 4, 16, dtype=torch.float32, requires_grad=True)
    out4 = bridge(h4, asset_uid=uid, market_id=mkt, instrument_type=inst)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|mixed-precision|autocast"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        out4.sum().backward()

    # ObservedSlotEncoder (U-10)
    enc = ObservedSlotEncoder(n_features=12, hidden_dim=16)
    vals = torch.randn(2, 12, dtype=torch.float32, requires_grad=True)
    tags = torch.ones((2, 12), dtype=torch.int8)
    eo = enc.encode(vals, tags)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|autocast|mixed-precision"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        eo.sum().backward()

    # DyadicRotarySO2PhaseBank (U-14)
    bank = DyadicRotarySO2PhaseBank(hidden_dim=16)
    h5 = torch.randn(2, 16, dtype=torch.float32, requires_grad=True)
    bo = bank(h5)
    with (
        pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION|autocast|mixed-precision"),
        torch.amp.autocast("cpu", dtype=torch.bfloat16),
    ):
        bo.sum().backward()


# ---------------------------------------------------------------------------
# 3. F-10: Tri-State EraTag modality_mask & JEPA fresh_scale After RMSNorm
# ---------------------------------------------------------------------------


def test_f10_tristate_eratag_modality_mask_preserves_stale_pit() -> None:
    ts_2020 = 1_577_836_800_000_000_000  # 2020-01-01Z (all modern streams era-available)
    n = 3
    tb = TypedEraBatch(
        features=torch.randn(1, 1, n, 4, dtype=torch.float32),
        dataset_era=DatasetEra.DATASET_2000,
        data_mode=DataMode.MODE_A_PRE2024,
        asset_uid=torch.tensor([[[1, 2, 3]]], dtype=torch.int64),
        market_id=torch.full((1, 1, n), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (1, 1, n), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.full((1, 1, n), ts_2020, dtype=torch.int64),
        public_avail_ts_ns=torch.full((1, 1, n), ts_2020, dtype=torch.int64),
        valid_mask=torch.ones((1, 1, n), dtype=torch.bool),
        presence_flags=torch.ones((1, 1, n, 8), dtype=torch.int8),
        absent_reason=torch.zeros((1, 1, n, 8), dtype=torch.int8),
        label_avail_ts_ns=None,
        fm8_partition_id=torch.full(
            (1, 1, n),
            int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US),
            dtype=torch.int64,
        ),
        original_ndim=3,
    )
    # Row 0: FRESH (+1), Row 1: STALE_PIT (0) MUST STAY ACTIVE (1.0), Row 2: ERA_ABSENT (-1) -> 0.0
    mm_i8 = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int8,
    )
    out_map = _sanitize_mapping_by_era_presence({"modality_mask": mm_i8}, tb, torch.nn.Identity())
    mm_out = out_map["modality_mask"]
    assert mm_out.dtype == torch.float32
    assert torch.equal(mm_out[0], torch.ones(5, dtype=torch.float32))
    assert torch.equal(mm_out[1], torch.ones(5, dtype=torch.float32))
    assert torch.equal(mm_out[2], torch.zeros(5, dtype=torch.float32))

    bad_mm = torch.full((n, 5), 2, dtype=torch.int8)
    with pytest.raises(ValueError, match="INVALID TRI-STATE EraTag modality_mask"):
        _sanitize_mapping_by_era_presence({"modality_mask": bad_mm}, tb, torch.nn.Identity())


def test_f10_jepa_fresh_scale_applied_after_rmsnorm() -> None:
    torch.manual_seed(11)
    cfg = V15DeepCouplingConfig(family_id="F1", hidden_dim=16, physics_latent_dim=8)
    coup = V15IntraFamilyCoupling(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(coup.jepa_w_out.weight, mean=0.0, std=0.25)
        if coup.jepa_w_out.bias is not None:
            coup.jepa_w_out.bias.zero_()
    h = torch.randn(4, 16, dtype=torch.float32)
    p = torch.randn(4, 8, dtype=torch.float32)
    out_fresh = coup.apply_jepa_physics_conditioning(
        h, physics_latent=p, era_mask=torch.full((4,), int(EraTag.FRESH), dtype=torch.int8)
    )
    out_stale = coup.apply_jepa_physics_conditioning(
        h, physics_latent=p, era_mask=torch.full((4,), int(EraTag.STALE_PIT), dtype=torch.int8)
    )
    out_abs = coup.apply_jepa_physics_conditioning(
        h, physics_latent=p, era_mask=torch.full((4,), int(EraTag.ERA_ABSENT), dtype=torch.int8)
    )
    d_fresh = out_fresh - h
    d_stale = out_stale - h
    d_abs = out_abs - h
    assert torch.allclose(d_stale, 0.5 * d_fresh, rtol=1e-5, atol=1e-6)
    ratio = float((d_stale.norm() / d_fresh.norm()).item())
    assert math.isclose(ratio, 0.5, rel_tol=1e-5)
    assert float(d_abs.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. FIX-05 & U-02: UnifiedHorizonHead
# ---------------------------------------------------------------------------


def test_fix05_ruin_recovery_norm_abstain_detach_and_smooth_clamp() -> None:
    torch.manual_seed(42)
    head = UnifiedHorizonHead(hidden_dim=32, n_horizons=10)
    with torch.no_grad():
        torch.nn.init.normal_(head.recovery_head.weight, mean=0.0, std=0.75)
    head.train()

    h = torch.randn(8, 32, 32, dtype=torch.float32, requires_grad=True)
    y = torch.randn(8, 32, 10, dtype=torch.float32) * 0.02
    y[0, 0, 0] = -1.0  # single ruin cell out of 2560

    out = head(h)
    bd_valid = compute_unified_horizon_loss(out, target_simple=y)
    bd_rc = compute_unified_horizon_loss(out, target_simple=y, ruin_recovery_norm_mode="ruin_count")
    assert float(bd_valid.ruin_recovery_loss.item()) == pytest.approx(
        float(bd_rc.ruin_recovery_loss.item()) / 2560.0, rel=1e-12
    )

    g_crps = torch.autograd.grad(bd_valid.crps_mix_loss, h, retain_graph=True)[0]
    g_rec = torch.autograd.grad(bd_valid.ruin_recovery_loss, h, retain_graph=True)[0]
    g_abst = torch.autograd.grad(
        bd_valid.abstain_calibration_loss, h, retain_graph=True, allow_unused=True
    )[0]
    g_abst_w = torch.autograd.grad(
        bd_valid.abstain_calibration_loss, head.abstain_head.weight, retain_graph=True
    )[0]
    assert float(g_rec.norm().item()) / float(g_crps.norm().item()) < 0.05
    assert g_abst is None or float(g_abst.abs().max().item()) == 0.0
    assert float(g_abst_w.norm().item()) > 0.0

    # Smooth recovery clamp: exact 0.0 and eps_ruin forward endpoints, 0% dead cells in training!
    h_rec = torch.randn(8, 32, 32, dtype=torch.float32, requires_grad=True)
    out_r = head(h_rec)
    g_rec_cells = torch.autograd.grad(out_r.ruin_recovery_factor.sum(), h_rec)[0]
    dead_frac = float((g_rec_cells.abs().sum(dim=-1) == 0.0).float().mean().item())
    assert dead_frac == 0.0

    with torch.no_grad():
        head.recovery_head.weight.zero_()
        head.recovery_head.bias.fill_(-4.0)
        assert float(head(torch.randn(2, 32)).ruin_recovery_factor.max().item()) == 0.0
        head.recovery_head.bias.fill_(4.0)
        assert math.isclose(
            float(head(torch.randn(2, 32)).ruin_recovery_factor.min().item()),
            head.config.eps_ruin,
            rel_tol=1e-6,
        )

    with pytest.raises(ValueError, match="ruin_recovery_norm_mode must be 'valid' or 'ruin_count'"):
        compute_unified_horizon_loss(
            out,
            target_simple=y,
            ruin_recovery_norm_mode="bad",  # type: ignore[arg-type]
        )


@given(
    med=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    step=st.floats(min_value=1e-3, max_value=0.08, allow_nan=False, allow_infinity=False),
    p_ruin=st.floats(min_value=0.0, max_value=0.4, allow_nan=False, allow_infinity=False),
    y_val=st.floats(min_value=-1.0, max_value=1.5, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=40)
def test_u02_crps_discrete_oq_matches_discrete_q2_and_sqf_nonneg(
    med: float, step: float, p_ruin: float, y_val: float
) -> None:
    offsets = torch.arange(-9, 10, dtype=torch.float64) * step
    q = (med + offsets).view(1, 1, 19)
    p = torch.tensor([[p_ruin]], dtype=torch.float64)
    rec = torch.tensor([[0.0]], dtype=torch.float64)
    y = torch.tensor([[y_val]], dtype=torch.float64)
    c_q2 = crps_mix_loss_fp64(q, p, rec, y, crps_mode="discrete_q2")
    c_oq = crps_mix_loss_fp64(q, p, rec, y, crps_mode="discrete_oq")
    c_sqf = crps_mix_loss_fp64(q, p, rec, y, crps_mode="sqf_linear")
    assert abs(float(c_oq.item()) - float(c_q2.item())) <= 1e-13
    assert math.isfinite(float(c_sqf.item())) and float(c_sqf.item()) >= 0.0


def test_u02_horizon_scale_norm_and_gaussian_gap_init() -> None:
    torch.manual_seed(9)
    cfg_raw = UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10, horizon_scale_norm=False)
    cfg_u02 = UnifiedHorizonHeadConfig(
        hidden_dim=16,
        n_horizons=10,
        horizon_scale_norm=True,
        use_gaussian_gap_init=True,
    )
    head_raw = UnifiedHorizonHead(cfg_raw)
    head_u02 = UnifiedHorizonHead(cfg_u02)
    h = torch.randn(4, 16, dtype=torch.float32)
    out_u02 = head_u02(h)
    # Strictly non-crossing and H_1Y (slot 9) spread strictly wider than H_5M (slot 0)
    diffs = out_u02.quantiles_log[..., 1:] - out_u02.quantiles_log[..., :-1]
    assert bool((diffs > 0.0).all().item())
    iqr_5m = float((out_u02.quantiles_log[:, 0, 13] - out_u02.quantiles_log[:, 0, 5]).mean().item())
    iqr_1y = float((out_u02.quantiles_log[:, 9, 13] - out_u02.quantiles_log[:, 9, 5]).mean().item())
    assert iqr_1y > 10.0 * iqr_5m

    # Verify gradient balance between H_5M (small scale) and H_1Y (large scale)
    scales = (0.001, 0.002, 0.004, 0.008, 0.015, 0.015, 0.035, 0.07, 0.12, 0.25)
    y = torch.randn(4, 10, dtype=torch.float32) * torch.tensor(scales, dtype=torch.float32)
    q_r = head_raw(h).quantiles_log.detach().requires_grad_(True)
    p_r = torch.full((4, 10), 0.005, dtype=torch.float32)
    g_r = torch.zeros((4, 10), dtype=torch.float32)
    crps_mix_loss_fp64(q_r, p_r, g_r, y).backward()
    assert q_r.grad is not None
    raw_ratio = float((q_r.grad[:, 9].norm() / q_r.grad[:, 0].norm().clamp_min(1e-12)).item())

    q_s = head_raw(h).quantiles_log.detach().requires_grad_(True)
    crps_mix_loss_fp64(q_s, p_r, g_r, y, horizon_scales=scales).backward()
    assert q_s.grad is not None
    # H_1Y divided by 0.25 vs H_5M divided by 0.001 boosts short-horizon grad relative to H_1Y
    norm_ratio = float((q_s.grad[:, 9].norm() / q_s.grad[:, 0].norm().clamp_min(1e-12)).item())
    assert norm_ratio < raw_ratio

    with pytest.raises(TypeError, match="horizon_scale_norm must be a strict bool"):
        UnifiedHorizonHeadConfig(hidden_dim=16, horizon_scale_norm="false")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. FIX-06: DifferentiableKKTDecisionHead Soft-Box STE & w_crps >= 0.25
# ---------------------------------------------------------------------------


def test_fix06_soft_box_ste_eliminates_zero_grad_with_zero_primal_drift_and_fm8_bleed() -> None:
    torch.manual_seed(42)
    n = 64
    head_ref = DifferentiableKKTDecisionHead(
        max_abs_weight=0.02, gross_cap=1.0, soft_box_ste_weight=0.0
    )
    head_ste = DifferentiableKKTDecisionHead(
        max_abs_weight=0.02, gross_cap=1.0, soft_box_ste_weight=0.25
    )
    head_ste.load_state_dict(head_ref.state_dict())

    # US 2%-cap high-saturation scenario
    mu_us = (torch.randn(1, n, dtype=torch.float32) * 0.5).requires_grad_(True)
    q05 = torch.full((1, n), -0.05, dtype=torch.float32)
    pr = torch.full((1, n), 0.002, dtype=torch.float32)
    fm8_us = torch.full(
        (n,), int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
    )
    ret = torch.randn(1, n, dtype=torch.float32) * 0.03

    w_ref = head_ref(mu_us.detach(), q05, pr, fm8_us)
    w_ste = head_ste(mu_us, q05, pr, fm8_us)
    assert float((w_ste.detach() - w_ref).abs().max().item()) == 0.0
    (-(w_ste * ret).sum()).backward()
    assert mu_us.grad is not None
    assert float((mu_us.grad == 0.0).float().mean().item()) == 0.0

    # CN_A 100% T+1 sell-locked scenario (BEFORE: 100.0% zero grad -> AFTER: 0.0%!)
    mu_cn = (torch.randn(1, n, dtype=torch.float32) * 0.3 - 0.5).requires_grad_(True)
    fm8_cn = torch.full(
        (n,), int(MarketId.CN_A) * 16 + int(InstrumentType.SINGLE_STOCK_CN), dtype=torch.int64
    )
    locked = torch.full((1, n), 0.015, dtype=torch.float32)
    w_cn_ref = head_ref(mu_cn.detach(), q05, pr, fm8_cn, cn_t1_locked_weights=locked)
    w_cn_ste = head_ste(mu_cn, q05, pr, fm8_cn, cn_t1_locked_weights=locked)
    assert float((w_cn_ste.detach() - w_cn_ref).abs().max().item()) == 0.0
    (-(w_cn_ste * ret).sum()).backward()
    assert mu_cn.grad is not None
    assert float((mu_cn.grad == 0.0).float().mean().item()) == 0.0

    # Literal 0.000e+00 cross-FM-8 bleed under soft-box STE
    fm8_mix = torch.cat([fm8_us[:16], fm8_cn[:16]], dim=0)
    mu_mix = torch.randn(1, 32, dtype=torch.float32, requires_grad=True)
    w_mix = head_ste(mu_mix, q05[:, :32], pr[:, :32], fm8_mix)
    w_mix[:, :16].pow(2).sum().backward()
    assert mu_mix.grad is not None
    assert float(mu_mix.grad[:, 16:].abs().max().item()) == 0.0

    # w_crps >= 0.25 anchor guard
    with pytest.raises(ValueError, match="w_crps must be >= 0.25"):
        PostTrainSFTConfig(w_crps=0.24)
    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    out_h = uhh(torch.randn(2, 16, dtype=torch.float32))
    with pytest.raises(ValueError, match="w_crps must be >= 0.25"):
        compute_20atom_crps_fz0_loss_fp64(
            out_h, torch.zeros(2, 10, dtype=torch.float32), w_crps=0.10
        )


# ---------------------------------------------------------------------------
# 6. P1-8: Overflow / Underflow / Cancellation-Safe _annualized_sharpe_fp64
# ---------------------------------------------------------------------------


def test_p1_8_annualized_sharpe_extreme_scales_and_cancellation() -> None:
    base = np.array([1.0, 1.0, 1.5], dtype=np.float64)
    s_base = _annualized_sharpe_fp64(base, periods_per_year=252.0)
    for scale in (1e308, 1e200, 1e-40, 1e-310):
        s_scaled = _annualized_sharpe_fp64(base * scale, periods_per_year=252.0)
        assert math.isfinite(s_scaled)
        assert math.isclose(s_scaled, s_base, rel_tol=1e-12)

    # Catastrophic cancellation: [1e16, 1.0, -1e16] -> true mean = 1/3 != 0!
    canc = np.array([1e16, 1.0, -1e16], dtype=np.float64)
    s_canc = _annualized_sharpe_fp64(canc, periods_per_year=1.0)
    expected = (1.0 / 3.0) / 1e16
    assert math.isclose(s_canc, expected, rel_tol=1e-12)

    # Constant non-binary float array returns exact 0.0
    assert _annualized_sharpe_fp64(np.array([0.3, 0.3, 0.3], dtype=np.float64)) == 0.0


@given(
    vals=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=12,
    ),
    exp_pow=st.integers(min_value=-900, max_value=900),
)
@settings(derandomize=True, database=None, max_examples=40)
def test_p1_8_annualized_sharpe_exact_dyadic_scale_invariance(
    vals: list[float], exp_pow: int
) -> None:
    arr = np.array(vals, dtype=np.float64)
    if np.all(arr == arr[0]):
        assert _annualized_sharpe_fp64(arr) == 0.0
        return
    half = exp_pow // 2
    rem = exp_pow - half
    scaled = np.array([math.ldexp(math.ldexp(v, half), rem) for v in vals], dtype=np.float64)
    if not bool(np.isfinite(scaled).all()) or bool(np.all(scaled == scaled[0])):
        return
    if any(v != 0.0 and sv == 0.0 for v, sv in zip(vals, scaled, strict=True)):
        return
    s0 = _annualized_sharpe_fp64(arr, periods_per_year=252.0)
    s1 = _annualized_sharpe_fp64(scaled, periods_per_year=252.0)
    assert math.isclose(s0, s1, rel_tol=1e-12, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 7. P1-3 / P1-4 / P1-6 / P1-9: Strict Scalar, Array & Bool Validators
# ---------------------------------------------------------------------------


def test_p1_3_4_6_9_strict_validators_reject_bad_scalars_bools_and_arrays() -> None:
    huge = 10**5000
    for bad in (
        np.float16(1.0),
        np.longdouble(1.0),
        np.timedelta64(5, "ns"),
        np.datetime64("2020-01-01"),
        np.uint64(2**63),
    ):
        with pytest.raises(TypeError, match="rejects|STRICT_FP32_POLICY_VIOLATION|real scalar"):
            _assert_positive_finite_float(bad, "x")
        with pytest.raises(TypeError, match="rejects|STRICT_FP32_POLICY_VIOLATION|real scalar"):
            _assert_nonneg_finite_float(bad, "x")
        with pytest.raises(TypeError, match="rejects|STRICT_FP32_POLICY_VIOLATION|real scalar"):
            _validate_unit_scale(bad, "x")
        with pytest.raises(TypeError, match="strict real scalar|STRICT|FP32/FP64"):
            _require_finite_float(bad, "x")

    for bad_int in (np.timedelta64(1, "ns"), np.uint64(2**63), True):
        with pytest.raises(TypeError, match="exact signed integer"):
            _require_strict_int(bad_int, "k")

    with pytest.raises(ValueError, match="overflows IEEE FP64.*bit_length="):
        _assert_positive_finite_float(huge, "x")
    with pytest.raises(ValueError, match="overflows IEEE FP64.*bit_length="):
        _require_finite_float(huge, "x")
    with pytest.raises(TypeError, match="data_mode rejects"):
        _coerce_data_mode(np.timedelta64(1, "ns"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        V15DeepCouplingConfig(enabled="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        V15KillSwitchSignal(enabled="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        V15CouplingContext(enabled="false")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="enabled must be strict bool"):
        PostTrainSFTConfig(enabled="false")  # type: ignore[arg-type]

    assert not _is_strict_signed_int_ndarray(np.ma.masked_array([1, 2], mask=[False, True]))
    assert not _is_strict_signed_int_ndarray(np.array([1, 2], dtype=np.uint64))
    assert not _is_strict_signed_int_ndarray(np.array([1, 2], dtype="timedelta64[ns]"))
    assert _is_strict_signed_int_ndarray(np.array([1, 2], dtype=np.int64))


# ---------------------------------------------------------------------------
# 8. F-14: Deferred Device Error Flag Accumulator
# ---------------------------------------------------------------------------


def test_f14_deferred_out_err_flag_accumulators() -> None:
    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    flag = torch.zeros(1, dtype=torch.int32)
    h_bad = torch.randn(2, 16, dtype=torch.float32)
    h_bad[0, 0] = float("nan")
    out = uhh(h_bad, out_err_flag=flag)
    assert int(flag.item()) & 1 == 1
    assert bool(torch.isfinite(out.quantiles_log).all().item())

    flag2 = torch.zeros(1, dtype=torch.int32)
    y_bad = torch.zeros(2, 10, dtype=torch.float32)
    y_bad[1, 3] = float("inf")
    loss_p = pinball_loss_fp64(out.quantiles_log, y_bad, out_err_flag=flag2)
    assert int(flag2.item()) & 2 == 2
    assert math.isfinite(float(loss_p.item()))

    bridge = DualSSABridge(DualSSABridgeConfig(hidden_dim=16, n_heads=2, n_kv_heads=1))
    flag3 = torch.zeros(1, dtype=torch.int32)
    uid = torch.arange(1, 3, dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    out_b = bridge(
        h_bad.view(1, 1, 2, 16),
        asset_uid=uid,
        market_id=mkt,
        instrument_type=inst,
        out_err_flag=flag3,
    )
    assert int(flag3.item()) & 1 == 1
    assert bool(torch.isfinite(out_b).all().item())


# ---------------------------------------------------------------------------
# 9. CX-W2-10: Double-Double Compensated wealth_curve_stats <= 2 ULPs
# ---------------------------------------------------------------------------


def test_cx_w2_10_wealth_curve_stats_10k_alternating_exact_ulps() -> None:
    r = np.array([0.01, 1.0 / 1.01 - 1.0 + 1e-15] * 5000, dtype=np.float64)
    st_out = wealth_curve_stats(r, periods_per_year=252.0)
    with decimal.localcontext() as ctx:
        ctx.prec = 120
        d_sum = decimal.Decimal(0)
        for v in r:
            d_sum += (decimal.Decimal(1) + decimal.Decimal.from_float(float(v))).ln()
        oracle_cagr = float(
            (d_sum * (decimal.Decimal(252) / decimal.Decimal(len(r)))).exp() - decimal.Decimal(1)
        )
        oracle_net = float(d_sum.exp() - decimal.Decimal(1))
    assert _ulp_distance_f64(st_out["cagr"], oracle_cagr) <= 2
    assert _ulp_distance_f64(st_out["net_return_cum"], oracle_net) <= 2
    wc = compound_wealth_curve(r)
    assert wc.shape == (r.shape[0] + 1,) and bool(np.isfinite(wc).all())


@given(
    amp=st.floats(min_value=1e-4, max_value=0.05, allow_nan=False, allow_infinity=False),
    drift=st.floats(min_value=-1e-13, max_value=1e-13, allow_nan=False, allow_infinity=False),
    pairs=st.integers(min_value=10, max_value=80),
)
@settings(derandomize=True, database=None, max_examples=25)
def test_cx_w2_10_hypothesis_alternating_paths(amp: float, drift: float, pairs: int) -> None:
    r_down = 1.0 / (1.0 + amp) - 1.0 + drift
    r = np.array([amp, r_down] * pairs, dtype=np.float64)
    st_out = wealth_curve_stats(r, periods_per_year=252.0)
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        d_pair = (decimal.Decimal(1) + decimal.Decimal.from_float(float(amp))).ln() + (
            decimal.Decimal(1) + decimal.Decimal.from_float(float(r_down))
        ).ln()
        d_sum = d_pair * pairs
        oracle_cagr = float(
            (d_sum * (decimal.Decimal(252) / decimal.Decimal(len(r)))).exp() - decimal.Decimal(1)
        )
    if abs(oracle_cagr) > 1e-300:
        assert _ulp_distance_f64(st_out["cagr"], oracle_cagr) <= 2


# ---------------------------------------------------------------------------
# 10. Certified Kernel Wiring Parity (K1, K2, K3, K4, K6, FE-1, FE-4)
# ---------------------------------------------------------------------------


def test_certified_kernels_k1_k2_k3_k4_k6_fe1_fe4_parity() -> None:
    torch.manual_seed(123)
    # K1-TSSA (dense + sparse SWA branch)
    tssa = TemporalSSA(d_model=16, n_heads=2, n_kv_heads=1, block_size=4, window_size=4)
    with torch.no_grad():
        torch.nn.init.normal_(tssa.w_out.weight, std=0.2)
    x_t = torch.randn(2, 12, 16, dtype=torch.float32)
    o_ref = tssa(x_t, use_fused_triton=False)
    o_k1 = tssa(x_t, use_fused_triton=True)
    assert float((o_k1 - o_ref).abs().max().item()) < 1e-5
    os_ref = tssa(x_t, force_sparse=True, use_fused_triton=False)
    os_k1 = tssa(x_t, force_sparse=True, use_fused_triton=True)
    assert float((os_k1 - os_ref).abs().max().item()) < 1e-5

    # K2-CSSSA (CrossSectionalSSA + DualSSABridge batched zero-loop FM-8 bleed == 0.0)
    bridge_k2 = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=16,
            n_heads=2,
            n_kv_heads=1,
            use_temporal_ssa=False,
            use_fused_triton_csssa=True,
        )
    )
    assert bridge_k2.cross_sectional_ssa is not None
    with torch.no_grad():
        torch.nn.init.normal_(bridge_k2.cross_sectional_ssa.w_out.weight, std=0.2)
    uid = torch.arange(1, 7, dtype=torch.int64)
    mkt = torch.tensor(
        [int(MarketId.US)] * 3 + [int(MarketId.CN_A)] * 3,
        dtype=torch.int64,
    )
    inst = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US)] * 3 + [int(InstrumentType.SINGLE_STOCK_CN)] * 3,
        dtype=torch.int64,
    )
    h_cs = torch.randn(2, 3, 6, 16, dtype=torch.float32, requires_grad=True)
    o_k2 = bridge_k2(h_cs, asset_uid=uid, market_id=mkt, instrument_type=inst)
    o_k2[:, :, :3, :].pow(2).sum().backward()
    assert h_cs.grad is not None
    assert float(h_cs.grad[:, :, 3:, :].abs().max().item()) == 0.0

    # K3-CRPS-FZ0 (direct + via posttrain_sft_rl_engine)
    uhh = UnifiedHorizonHead(hidden_dim=16, n_horizons=10)
    out_h = uhh(torch.randn(4, 10, 16, dtype=torch.float32))
    y_s = torch.randn(4, 10, 10, dtype=torch.float32) * 0.05
    c_ref = crps_mix_loss_fp64(
        out_h.quantiles_log, out_h.p_ruin, out_h.ruin_recovery_factor, y_s, use_fused_kernel=False
    )
    c_k3 = crps_mix_loss_fp64(
        out_h.quantiles_log, out_h.p_ruin, out_h.ruin_recovery_factor, y_s, use_fused_kernel=True
    )
    assert c_k3.dtype == torch.float64
    assert abs(float(c_k3.item()) - float(c_ref.item())) < 1e-6
    d_ref = compute_20atom_crps_fz0_loss_fp64(out_h, y_s, use_fused_kernel=False)
    d_k3 = compute_20atom_crps_fz0_loss_fp64(out_h, y_s, use_fused_kernel=True)
    assert abs(float(d_k3["crps_mix_loss"].item()) - float(d_ref["crps_mix_loss"].item())) < 1e-6

    # K4-KKT-VAL
    z = torch.randn(4, 12, dtype=torch.float32)
    lo = torch.full_like(z, -0.2)
    hi = torch.full_like(z, 0.2)
    tgt = torch.zeros(4, dtype=torch.float32)
    p_ref = project_box_neutral_exact_fp64(z, lo, hi, tgt, use_fused_kernel=False)
    p_k4 = project_box_neutral_exact_fp64(z, lo, hi, tgt, use_fused_kernel=True)
    assert float((p_k4 - p_ref).abs().max().item()) <= 1e-6

    # K6-F2-SO2 (preserve_radius=True!)
    hf = torch.randn(4, 8, dtype=torch.float32) * 3.0
    df = torch.randn(4, 8, dtype=torch.float32) * 0.5
    r_ref = pairwise_phase_sphere_retract_fp64(hf, df, use_fused_kernel=False)
    r_k6 = pairwise_phase_sphere_retract_fp64(hf, df, use_fused_kernel=True)
    assert float((r_k6 - r_ref).abs().max().item()) < 1e-5
    # Verify individual pairwise radii are preserved (NOT unit-clamped to 1.0!)
    rad_in = torch.linalg.vector_norm(hf.view(4, 4, 2), dim=-1)
    rad_out = torch.linalg.vector_norm(r_k6.view(4, 4, 2), dim=-1)
    assert torch.allclose(rad_out, rad_in, rtol=1e-5, atol=1e-6)

    # FE-1 (plotting_alpha=0.5 Hazen + nonfinite_policy="quarantine", incl. negative partition IDs)
    xr = torch.randn(3, 10, 5, dtype=torch.float32)
    xr[0, 2, 1] = float("nan")
    xr[1, 4, 3] = float("inf")
    pids_neg = torch.tensor([-7, -7, -7, -7, -7, 17, 17, 17, 17, 17], dtype=torch.int64)
    g_ref = fm8_partitioned_gaussian_rank_features(
        xr, fm8_partition_ids=pids_neg, clip_val=6.0, use_fused_kernel=False
    )
    g_fe1 = fm8_partitioned_gaussian_rank_features(
        xr, fm8_partition_ids=pids_neg, clip_val=6.0, use_fused_kernel=True
    )
    assert float((g_fe1 - g_ref).abs().max().item()) < 1e-5
    assert float(g_fe1[0, 2, 1].item()) == 0.0
    assert float(g_fe1[1, 4, 3].item()) == 0.0

    # FE-4 opt-in hook in UnifiedHorizonHead.forward
    h_fe4 = torch.randn(3, 16, dtype=torch.float32)
    b_load = torch.randn(3, 10, 2, dtype=torch.float64) * 0.2
    f_cov = torch.eye(2, dtype=torch.float64).view(1, 1, 2, 2).expand(3, 10, 2, 2) * 0.04
    out_idio = uhh(h_fe4)
    out_tot = uhh(h_fe4, factor_loadings=b_load, factor_cov=f_cov)
    assert bool(
        ((out_tot.quantiles_log[..., 1:] - out_tot.quantiles_log[..., :-1]) > 0.0).all().item()
    )
    # Convolving with positive factor variance strictly widens spread
    iqr_idio = (out_idio.quantiles_log[..., 15] - out_idio.quantiles_log[..., 3]).mean()
    iqr_tot = (out_tot.quantiles_log[..., 15] - out_tot.quantiles_log[..., 3]).mean()
    assert float(iqr_tot.item()) > float(iqr_idio.item())


# ---------------------------------------------------------------------------
# 11. U-14, U-10, FIX-11 Opt-In V15 Arch Upgrades
# ---------------------------------------------------------------------------


@given(
    n_assets=st.integers(min_value=6, max_value=24),
    k_dim=st.integers(min_value=1, max_value=4),
    use_negative_pid=st.booleans(),
)
@settings(derandomize=True, database=None, max_examples=25)
def test_u14_128_bucket_factor_decompose_parity_and_isolation(
    n_assets: int, k_dim: int, use_negative_pid: bool
) -> None:
    torch.manual_seed(n_assets * 100 + k_dim)
    h = torch.randn(n_assets, 8, dtype=torch.float64)
    exp_m = torch.randn(n_assets, k_dim, dtype=torch.float64)
    pids = torch.tensor(
        [(-99 if use_negative_pid else 17) if i < n_assets // 2 else 52 for i in range(n_assets)],
        dtype=torch.int64,
    )
    sys_b, idio_b = fm8_partitioned_factor_decompose(
        h, fm8_partition_ids=pids, exposures=exp_m, use_128_bucket_fm8=True
    )
    sys_l, idio_l = fm8_partitioned_factor_decompose(
        h, fm8_partition_ids=pids, exposures=exp_m, use_128_bucket_fm8=False
    )
    assert float((sys_b - sys_l).abs().max().item()) < 1e-13
    assert float((idio_b - idio_l).abs().max().item()) < 1e-13

    # Exact 0.000e+00 cross-partition bleed when perturbing partition 1
    h_pert = h.clone()
    h_pert[n_assets // 2 :] += 1e3
    sys_p, _ = fm8_partitioned_factor_decompose(
        h_pert, fm8_partition_ids=pids, exposures=exp_m, use_128_bucket_fm8=True
    )
    assert float((sys_p[: n_assets // 2] - sys_b[: n_assets // 2]).abs().max().item()) == 0.0


def test_u14_dyadic_rotary_so2_phase_bank_invariants() -> None:
    bank = DyadicRotarySO2PhaseBank(hidden_dim=12, tau_min=2.0, tau_max=252.0)
    omegas = bank.effective_omegas_fp64()
    assert bool((omegas.abs() < 0.5 * math.pi).all().item())
    rmats = bank.rotation_matrices_fp64(dt=3.5)
    dets = torch.linalg.det(rmats)
    assert torch.allclose(dets, torch.ones_like(dets), atol=1e-14, rtol=0.0)

    h = torch.randn(4, 12, dtype=torch.float32) * 2.5
    # Single-Zero w_out = 0 => exact 0.000e+00 residual delta at init + non-zero step-0 w_out grad
    out_init = bank(h)
    assert float((out_init - h).abs().max().item()) == 0.0
    out_init.pow(2).sum().backward()
    assert bank.w_out.weight.grad is not None
    assert float(bank.w_out.weight.grad.norm().item()) > 0.0

    # Non-zero w_out still preserves exact pairwise phasor norms!
    with torch.no_grad():
        torch.nn.init.normal_(bank.w_out.weight, std=0.3)
    out_act = bank(h)
    r_in = torch.linalg.vector_norm(h.view(4, 6, 2), dim=-1)
    r_out = torch.linalg.vector_norm(out_act.view(4, 6, 2), dim=-1)
    assert torch.allclose(r_out, r_in, rtol=1e-5, atol=1e-6)
    # enabled=False => 0.000e+00 bypass
    assert float((bank(h, enabled=False) - h).abs().max().item()) == 0.0


def test_u10_observed_slot_encoder_arbitrary_dim_and_era_honesty() -> None:
    torch.manual_seed(17)
    n_feat = 620  # strictly exceeds legacy hardcoded 78 / 420 limits!
    enc = ObservedSlotEncoder(n_features=n_feat, hidden_dim=16)
    vals_a = torch.randn(2, n_feat, dtype=torch.float32, requires_grad=True)
    tags = torch.zeros((2, n_feat), dtype=torch.int8)
    tags[:, :200] = int(EraTag.FRESH)
    tags[:, 200:400] = int(EraTag.STALE_PIT)
    tags[:, 400:] = int(EraTag.ERA_ABSENT)

    vals_b = vals_a.detach().clone()
    vals_b[:, 400:] = float("nan")
    vals_b[0, 400] = 1e6
    vals_b[1, 401] = -1e6
    vals_b.requires_grad_(True)

    ea = enc.encode(vals_a, tags)
    eb = enc.encode(vals_b, tags)
    assert float((ea - eb).abs().max().item()) == 0.0
    ea.pow(2).sum().backward()
    assert vals_a.grad is not None
    assert float(vals_a.grad[:, 400:].abs().max().item()) == 0.0  # ERA_ABSENT exact 0 grad
    assert float(vals_a.grad[:, 200:400].norm().item()) > 0.0  # STALE_PIT stays ACTIVE!

    # Single-Zero modulate() & enabled=False => 0.000e+00
    h = torch.randn(2, 16, dtype=torch.float32)
    assert float((enc.modulate(h, vals_a.detach(), tags) - h).abs().max().item()) == 0.0
    with torch.no_grad():
        torch.nn.init.normal_(enc.w_out.weight, std=0.2)
    assert (
        float((enc.modulate(h, vals_a.detach(), tags, enabled=False) - h).abs().max().item()) == 0.0
    )

    # unpack_triplets arbitrary slot count (valid exact {-1, 0, +1} era_tag & log_age >= 0)
    ages = torch.rand(2, n_feat, dtype=torch.float32)
    packed = torch.stack([vals_a.detach(), tags.to(dtype=torch.float32), ages], dim=-1).reshape(
        2, 3 * n_feat
    )
    uv, ut, ua = ObservedSlotEncoder.unpack_triplets(packed)
    assert uv.shape == ut.shape == ua.shape == (2, n_feat)


def test_fix11_dual_ssa_bridge_force_sparse_and_deterministic_schedule() -> None:
    torch.manual_seed(99)
    cfg = DualSSABridgeConfig(
        hidden_dim=16,
        n_heads=2,
        n_kv_heads=1,
        use_cross_sectional_ssa=False,
        t_block_size=4,
        t_window_size=4,
        t_dense_threshold=1024,
        train_force_sparse_prob=0.2,
    )
    bridge = DualSSABridge(cfg)
    assert bridge.temporal_ssa is not None
    with torch.no_grad():
        torch.nn.init.normal_(bridge.temporal_ssa.w_out.weight, std=0.2)
    bridge.train()

    uid = torch.arange(1, 3, dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    h = torch.randn(1, 12, 2, 16, dtype=torch.float32)

    rng_before = torch.get_rng_state()
    sparse_hits = 0
    for _ in range(10):
        _, tr = bridge(h, asset_uid=uid, market_id=mkt, instrument_type=inst, return_trace=True)
        assert tr.temporal_trace is not None
        if tr.temporal_trace.mode == "sparse":
            sparse_hits += 1
    assert torch.equal(rng_before, torch.get_rng_state())
    assert sparse_hits == 2  # exact 20% over 10 steps!

    # Explicit force_sparse=True gives non-zero gradient to sparse gate_mlp on T=12 <= 1024!
    bridge.zero_grad()
    out_sp = bridge(h, asset_uid=uid, market_id=mkt, instrument_type=inst, force_sparse=True)
    out_sp.pow(2).sum().backward()
    gate_gnorm = sum(
        float(p.grad.norm().item())
        for p in bridge.temporal_ssa.gate_mlp.parameters()
        if p.grad is not None
    )
    assert gate_gnorm > 0.0

    with pytest.raises(
        ValueError, match="Cannot specify both force_sparse=True and force_dense=True"
    ):
        bridge(
            h,
            asset_uid=uid,
            market_id=mkt,
            instrument_type=inst,
            force_sparse=True,
            force_dense=True,
        )


# ---------------------------------------------------------------------------
# 12. Pass-2 Surgical Audit Closure Regression & Hypothesis Properties
#     (#2695 Carbon High & #2700 Neon XHigh -> 0 P0 / 0 P1 / 0 P2)
# ---------------------------------------------------------------------------


@given(k_exp=st.integers(min_value=-45, max_value=1023).filter(lambda k: k != 0))
@settings(derandomize=True, database=None, max_examples=60)
def test_pass2_p0_dd_log1p_exact_powers_of_two_zero_ulp(k_exp: int) -> None:
    """#2700 #1: exact powers of 2 ``1 + r = 2^k`` must never corrupt ``ln(1+r)`` with ``+r``."""
    from mars_titan.evaluation.granular_evaluator import _dd_log1p_array

    r_val = math.ldexp(1.0, k_exp) - 1.0 if k_exp <= 52 else math.ldexp(1.0, k_exp)
    arr = np.array([r_val], dtype=np.float64)
    l_hi, l_lo = _dd_log1p_array(arr)
    got = float(l_hi[0] + l_lo[0])
    with decimal.localcontext() as ctx:
        ctx.prec = 400
        oracle = float((decimal.Decimal(1) + decimal.Decimal.from_float(r_val)).ln())
    assert _ulp_distance_f64(got, oracle) <= 1


def test_pass2_p0_dd_log1p_wealth_curves_and_domain_boundaries() -> None:
    """#2700 #1 + #2695 P1-5: exact power-of-2 round-trips & IEEE-754 ``r <= -1`` / ``+inf``."""
    from mars_titan.evaluation.granular_evaluator import _dd_log1p_array

    st_half = wealth_curve_stats(np.array([-0.5, 1.0], dtype=np.float64), 252.0)
    assert math.isclose(st_half["net_return_cum"], 0.0, abs_tol=1e-15)
    assert math.isclose(st_half["max_drawdown"], 0.5, rel_tol=0.0, abs_tol=1e-15)

    st_quad = wealth_curve_stats(np.array([3.0, -0.75], dtype=np.float64), 252.0)
    assert math.isclose(st_quad["net_return_cum"], 0.0, abs_tol=1e-15)

    wc = compound_wealth_curve(np.array([1.0, 0.0], dtype=np.float64))
    assert math.isclose(float(wc[-1]), 2.0, rel_tol=0.0, abs_tol=1e-15)

    special = np.array([-1.0, -1.3, -2.0, -np.inf, np.inf, np.nan], dtype=np.float64)
    hi, lo = _dd_log1p_array(special)
    assert hi[0] == float("-inf")
    assert math.isnan(float(hi[1]))
    assert math.isnan(float(hi[2]))
    assert math.isnan(float(hi[3]))
    assert hi[4] == float("inf")
    assert math.isnan(float(hi[5]))
    assert bool(np.all(lo == 0.0))


@given(
    y_val=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    c_val=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=30)
def test_pass2_p1_crps_collapsed_quantiles_match_oq2_subgradient(
    y_val: float, c_val: float
) -> None:
    """#2695 P1-4: collapsed quantiles never starve ``Q-1`` entries with zero gradient."""
    from mars_titan.v15.families.unified_horizon_head import _crps_step_cdf_oq_fp64

    masses = torch.tensor([[0.1, 0.2, 0.4, 0.2, 0.1]], dtype=torch.float64)
    y_t = torch.tensor([y_val], dtype=torch.float64)

    a_oq = torch.full((1, 5), c_val, dtype=torch.float64, requires_grad=True)
    l_oq = _crps_step_cdf_oq_fp64(a_oq, masses, y_t).sum()
    l_oq.backward()

    a_q2 = torch.full((1, 5), c_val, dtype=torch.float64, requires_grad=True)
    t1 = (masses * torch.abs(a_q2 - y_t.unsqueeze(-1))).sum(dim=-1)
    t2 = 0.5 * (
        (masses.unsqueeze(-1) * masses.unsqueeze(-2))
        * torch.abs(a_q2.unsqueeze(-1) - a_q2.unsqueeze(-2))
    ).sum(dim=(-1, -2))
    torch.clamp(t1 - t2, min=0.0).sum().backward()

    assert a_oq.grad is not None and a_q2.grad is not None
    assert torch.allclose(a_oq.grad, a_q2.grad, atol=1e-14, rtol=1e-12)
    if y_val != c_val:
        assert bool((a_oq.grad.abs() > 0.0).all().item())


def test_pass2_p1_sqf_collapsed_and_ruin_crossing_exact_gradient() -> None:
    """#2695 P1-4: SQF keeps 19/19 non-zero grads on collapse & exact ``dCRPS/drec`` on crossing."""
    for yv in (-1.0, 1.0):
        q_c = torch.zeros(1, 19, dtype=torch.float64, requires_grad=True)
        crps_mix_loss_fp64(
            q_c,
            torch.zeros(1, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            torch.tensor([yv], dtype=torch.float64),
            crps_mode="sqf_linear",
        ).backward()
        assert q_c.grad is not None
        assert int((q_c.grad.abs() > 0.0).sum().item()) == 19
        assert math.isclose(float(q_c.grad.sum().item()), 1.0 if yv < 0 else -1.0, abs_tol=1e-12)

    # Ruin atom strictly inside [s_0, s_1] (expm1(-6.0) = -0.99752 < 0.009 - 1.0 = -0.991)
    q_rc = torch.linspace(-6.0, 0.2, 19, dtype=torch.float64).unsqueeze(0)
    p_rc = torch.tensor([0.3], dtype=torch.float64)
    rec_rc = torch.tensor([0.009], dtype=torch.float64, requires_grad=True)
    y_rc = torch.tensor([-0.995], dtype=torch.float64)
    loss_rc = crps_mix_loss_fp64(q_rc, p_rc, rec_rc, y_rc, crps_mode="sqf_linear")
    loss_rc.backward()
    assert rec_rc.grad is not None and abs(float(rec_rc.grad.item())) > 0.1
    eps = 1e-7
    with torch.no_grad():
        lp = float(
            crps_mix_loss_fp64(q_rc, p_rc, rec_rc + eps, y_rc, crps_mode="sqf_linear").item()
        )
        lm = float(
            crps_mix_loss_fp64(q_rc, p_rc, rec_rc - eps, y_rc, crps_mode="sqf_linear").item()
        )
    assert math.isclose(float(rec_rc.grad.item()), (lp - lm) / (2.0 * eps), rel_tol=1e-6)


@given(
    hi_bits=st.integers(min_value=1, max_value=(1 << 30) - 1),
    neg_mkt=st.integers(min_value=-(1 << 40), max_value=-1),
)
@settings(derandomize=True, database=None, max_examples=20)
def test_pass2_p1_k2_csssa_collision_free_64bit_and_negative_keys(
    hi_bits: int, neg_mkt: int
) -> None:
    """#2700 #8: ``(mkts << 32) | insts`` upper-bit collisions & ``market_id < 0`` drop fixed."""
    torch.manual_seed(5)
    cssa = CrossSectionalSSA(
        d_model=16,
        n_heads=2,
        n_landmarks=4,
        k_peer=2,
        k_lead=2,
        d_idx=8,
        use_fused_triton_csssa=True,
    )
    with torch.no_grad():
        torch.nn.init.normal_(cssa.w_out.weight, std=0.25)
    uid = torch.arange(1, 9, dtype=torch.int64)
    coll_id = (hi_bits << 32) | 1
    mkt_hi = torch.tensor([1] * 4 + [coll_id] * 4, dtype=torch.int64)
    inst_1 = torch.ones(8, dtype=torch.int64)
    x1 = torch.randn(8, 16, dtype=torch.float32)
    x2 = x1.clone()
    x2[4:] += 1e4
    assert (
        float(
            (
                cssa(x1, asset_uid=uid, market_id=mkt_hi, instrument_type=inst_1)[:4]
                - cssa(x2, asset_uid=uid, market_id=mkt_hi, instrument_type=inst_1)[:4]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    assert (
        float(
            (
                cssa(x1, asset_uid=uid, market_id=inst_1, instrument_type=mkt_hi)[:4]
                - cssa(x2, asset_uid=uid, market_id=inst_1, instrument_type=mkt_hi)[:4]
            )
            .abs()
            .max()
            .item()
        )
        == 0.0
    )
    # Negative market_id stays active (non-zero delta) and strictly isolated (0.000e+00 bleed)
    mkt_neg = torch.tensor([neg_mkt, neg_mkt, 1, 1, 1, 1, 3, 3], dtype=torch.int64)
    on1 = cssa(x1, asset_uid=uid, market_id=mkt_neg, instrument_type=inst_1)
    xp = x1.clone()
    xp[2:] += 1e4
    on2 = cssa(xp, asset_uid=uid, market_id=mkt_neg, instrument_type=inst_1)
    assert float((on1[:2] - x1[:2]).abs().max().item()) > 0.0
    assert float((on1[:2] - on2[:2]).abs().max().item()) == 0.0


def test_pass2_p2_fp64_phase_norm_uint8_mask_int_subclass_and_ks_zero() -> None:
    """#2700 #9, #13: FP64 SO(2) modulate, strict int subclasses, uint8 mask, KS=0 STE grad."""
    torch.manual_seed(21)
    enc = ObservedSlotEncoder(n_features=8, hidden_dim=12, preserve_phase_norm=True)
    with torch.no_grad():
        torch.nn.init.normal_(enc.w_out.weight, std=0.4)
    h64 = torch.randn(4, 12, dtype=torch.float64) * 3.0
    v64 = torch.randn(4, 8, dtype=torch.float64)
    tags = torch.ones(4, 8, dtype=torch.int8)
    o64 = enc.modulate(h64, v64, tags)
    assert o64.dtype == torch.float64
    r_in = torch.linalg.vector_norm(h64.view(4, 6, 2), dim=-1)
    r_out = torch.linalg.vector_norm(o64.view(4, 6, 2), dim=-1)
    assert float((r_out - r_in).abs().max().item()) < 1e-13

    class _MyInt(int):
        pass

    with pytest.raises(TypeError, match="must be exact int"):
        UnifiedHorizonHeadConfig(hidden_dim=_MyInt(16))
    with pytest.raises(TypeError, match="must be exact int"):
        DualSSABridgeConfig(hidden_dim=_MyInt(16))
    with pytest.raises(TypeError, match="must be exact int"):
        V15DeepCouplingConfig(hidden_dim=_MyInt(16))

    # uint8 modality_mask strictly validated in {0, 1}
    ts_2020 = 1_577_836_800_000_000_000
    tb = TypedEraBatch(
        features=torch.randn(1, 1, 2, 4, dtype=torch.float32),
        dataset_era=DatasetEra.DATASET_2000,
        data_mode=DataMode.MODE_A_PRE2024,
        asset_uid=torch.tensor([[[1, 2]]], dtype=torch.int64),
        market_id=torch.full((1, 1, 2), int(MarketId.US), dtype=torch.int64),
        instrument_type=torch.full(
            (1, 1, 2), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
        ),
        decision_ts_ns=torch.full((1, 1, 2), ts_2020, dtype=torch.int64),
        public_avail_ts_ns=torch.full((1, 1, 2), ts_2020, dtype=torch.int64),
        valid_mask=torch.ones((1, 1, 2), dtype=torch.bool),
        presence_flags=torch.ones((1, 1, 2, 8), dtype=torch.int8),
        absent_reason=torch.zeros((1, 1, 2, 8), dtype=torch.int8),
        label_avail_ts_ns=None,
        fm8_partition_id=torch.full(
            (1, 1, 2),
            int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US),
            dtype=torch.int64,
        ),
        original_ndim=3,
    )
    ok_u8 = _sanitize_mapping_by_era_presence(
        {"modality_mask": torch.tensor([[1, 0, 1, 0, 1], [0, 1, 1, 1, 0]], dtype=torch.uint8)},
        tb,
        torch.nn.Identity(),
    )["modality_mask"]
    assert ok_u8.dtype == torch.float32
    assert float(ok_u8[0, 1].item()) == 0.0 and float(ok_u8[0, 0].item()) == 1.0
    with pytest.raises(ValueError, match="INVALID uint8 modality_mask"):
        _sanitize_mapping_by_era_presence(
            {"modality_mask": torch.full((2, 5), 2, dtype=torch.uint8)}, tb, torch.nn.Identity()
        )

    # KillSwitch gross_cap == 0.0 zeroes soft-box STE gradients identically
    kh = DifferentiableKKTDecisionHead(max_abs_weight=0.02, gross_cap=1.0, soft_box_ste_weight=0.25)
    mu = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    fm8 = torch.full(
        (16,), int(MarketId.US) * 16 + int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64
    )
    w0 = kh(
        mu,
        torch.full((1, 16), -0.05),
        torch.full((1, 16), 0.002),
        fm8,
        killswitch_gross_cap=0.0,
    )
    (w0 * torch.randn_like(w0)).sum().backward()
    assert mu.grad is not None
    assert float(w0.abs().max().item()) == 0.0
    assert float(mu.grad.abs().max().item()) == 0.0

    # conftest restores default_dtype=float64 -> float32 (#2700 #13)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_v15_conftest", REPO_ROOT / "tests/v15/conftest.py"
    )
    assert spec is not None and spec.loader is not None
    cf_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf_mod)
    torch.set_default_dtype(torch.float64)
    cf_mod._reset_and_enforce_strict_ieee_fp32()
    assert torch.get_default_dtype() == torch.float32


@pytest.mark.parametrize("t_len", [6, 16, 40])
def test_pass2_p2_fix11_short_window_wakes_compression_weights(t_len: int) -> None:
    """#2695 P2-2: ``train_force_sparse_prob=1.0`` wakes ``w_k_cmp``/``w_v_cmp`` for ``T < 64``."""
    torch.manual_seed(t_len)
    br = DualSSABridge(
        DualSSABridgeConfig(
            hidden_dim=16,
            n_heads=2,
            n_kv_heads=1,
            use_cross_sectional_ssa=False,
            t_block_size=64,
            train_force_sparse_prob=1.0,
        )
    ).train()
    assert br.temporal_ssa is not None
    with torch.no_grad():
        torch.nn.init.normal_(br.temporal_ssa.w_out.weight, std=0.2)
    h = torch.randn(1, t_len, 2, 16, dtype=torch.float32)
    uid = torch.tensor([1, 2], dtype=torch.int64)
    mkt = torch.full((2,), int(MarketId.US), dtype=torch.int64)
    inst = torch.full((2,), int(InstrumentType.SINGLE_STOCK_US), dtype=torch.int64)
    out = br(h, asset_uid=uid, market_id=mkt, instrument_type=inst)
    out.pow(2).sum().backward()
    assert br.temporal_ssa.w_k_cmp.weight.grad is not None
    assert br.temporal_ssa.w_v_cmp.weight.grad is not None
    assert float(br.temporal_ssa.w_k_cmp.weight.grad.norm().item()) > 0.0
    assert float(br.temporal_ssa.w_v_cmp.weight.grad.norm().item()) > 0.0


def test_pass2_p2_zero_host_sync_ast_factor_decompose_and_kkt_ste() -> None:
    """#2695 P2-3: 0 ``.item()``/``.tolist()``/``torch.unique`` in factor_decompose & KKT STE."""
    idc_src = (REPO_ROOT / "src/mars_titan/v15/tier_b/intra_family_deep_coupling.py").read_text(
        encoding="utf-8"
    )
    idc_tree = ast.parse(idc_src)
    fd_fn = next(
        n
        for n in ast.walk(idc_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "fm8_partitioned_factor_decompose"
    )
    bad_fd = [
        n.attr
        for n in ast.walk(fd_fn)
        if isinstance(n, ast.Attribute) and n.attr in ("item", "tolist", "unique")
    ]
    assert bad_fd == [], f"Host-sync call in fm8_partitioned_factor_decompose: {bad_fd}"

    pt_src = (REPO_ROOT / "src/mars_titan/v15/tier_b/posttrain_sft_rl_engine.py").read_text(
        encoding="utf-8"
    )
    pt_tree = ast.parse(pt_src)
    kkt_cls = next(
        n
        for n in ast.walk(pt_tree)
        if isinstance(n, ast.ClassDef) and n.name == "DifferentiableKKTDecisionHead"
    )
    kkt_fwd = next(
        n for n in kkt_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    bad_kkt = [
        n.attr
        for n in ast.walk(kkt_fwd)
        if isinstance(n, ast.Attribute) and n.attr in ("item", "tolist", "unique")
    ]
    assert bad_kkt == [], f"Host-sync call in DifferentiableKKTDecisionHead.forward: {bad_kkt}"
    # Also exercise N > 128 factor_decompose with > 128 distinct synthetic partitions on CPU
    torch.manual_seed(3)
    h_big = torch.randn(140, 4, dtype=torch.float64)
    e_big = torch.randn(140, 2, dtype=torch.float64)
    p_big = torch.arange(140, dtype=torch.int64) - 50
    s_b, _ = fm8_partitioned_factor_decompose(
        h_big, fm8_partition_ids=p_big, exposures=e_big, use_128_bucket_fm8=True
    )
    s_l, _ = fm8_partitioned_factor_decompose(
        h_big, fm8_partition_ids=p_big, exposures=e_big, use_128_bucket_fm8=False
    )
    assert float((s_b - s_l).abs().max().item()) < 1e-13


@given(
    seed=st.integers(min_value=1, max_value=500),
    heads=st.sampled_from([2, 4]),
    lambda_init=st.floats(min_value=0.05, max_value=0.8, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, max_examples=12)
def test_pass3_p1_1_titans_mac_qknorm_differential_v2_live_grads_and_gate(
    seed: int, heads: int, lambda_init: float
) -> None:
    """#2756 P1-1: ``titans_mac_qknorm_differential`` honors v2 when ``v2_blend_gate is None``."""
    torch.manual_seed(seed)
    batch, seq_len, length, dim = 2, 6, 4, 16
    dm = DifferentialMap(
        dim=dim,
        heads=heads,
        seed=seed,
        dtype=torch.float32,
        use_group_rmsnorm=True,
        lambda_init=lambda_init,
    )
    assert dm.v2_blend_gate is None
    packed = torch.randn(batch, seq_len, dim, dtype=torch.float32)
    values_weight = torch.randn(dim, dim, dtype=torch.float32) * 0.25
    out_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
    attn_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    probe_w = torch.randn(batch, length, dim, dtype=torch.float32)

    out = titans_mac_qknorm_differential(packed, dm, values_weight, out_proj, attn_mask, length)
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) > 0.0
    (out * probe_w).sum().backward()

    v2_params = ("head_rms_weight", "lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2")
    for pname in (*v2_params, "query", "key", "weight"):
        param = getattr(dm, pname)
        assert param is not None and param.grad is not None, f"{pname}.grad is None"
        assert torch.isfinite(param.grad).all(), f"{pname}.grad non-finite"
        assert float(param.grad.abs().max().item()) > 0.0, f"{pname}.grad is zero"


def test_pass3_p1_1_titans_mac_qknorm_differential_v2_single_zero_and_explicit_gate() -> None:
    """#2756 P1-1: Single-Zero at ``lambda_init=0.0``, explicit Tensor gate scaling & #1934."""
    torch.manual_seed(7)
    batch, seq_len, length, dim, heads = 2, 6, 4, 16, 4
    packed = torch.randn(batch, seq_len, dim, dtype=torch.float32)
    values_weight = torch.randn(dim, dim, dtype=torch.float32) * 0.25
    out_proj = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
    attn_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    probe_w = torch.randn(batch, length, dim, dtype=torch.float32)

    # 1. Exact Single-Zero identity at birth when lambda_init == 0.0 with live lambda grads
    dm0 = DifferentialMap(
        dim=dim,
        heads=heads,
        seed=7,
        dtype=torch.float32,
        use_group_rmsnorm=True,
        lambda_init=0.0,
    )
    out0 = titans_mac_qknorm_differential(packed, dm0, values_weight, out_proj, attn_mask, length)
    assert float(out0.abs().max().item()) == 0.0
    (out0 * probe_w).sum().backward()
    assert dm0.head_rms_weight is not None and dm0.head_rms_weight.grad is not None
    assert torch.isfinite(dm0.head_rms_weight.grad).all()
    for pname in ("weight", "lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
        p = getattr(dm0, pname)
        assert p is not None and p.grad is not None
        assert float(p.grad.abs().max().item()) > 0.0

    # 2. Explicit Tensor v2_blend_gate scales output linearly and receives live gradient
    dm_ref = DifferentialMap(
        dim=dim,
        heads=heads,
        seed=7,
        dtype=torch.float32,
        use_group_rmsnorm=True,
        lambda_init=0.2,
    )
    out_none = titans_mac_qknorm_differential(
        packed, dm_ref, values_weight, out_proj, attn_mask, length
    ).detach()
    dm_gated = DifferentialMap(
        dim=dim,
        heads=heads,
        seed=7,
        dtype=torch.float32,
        use_group_rmsnorm=True,
        lambda_init=0.2,
    )
    gate_param = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
    dm_gated.v2_blend_gate = gate_param
    out_gated = titans_mac_qknorm_differential(
        packed, dm_gated, values_weight, out_proj, attn_mask, length
    )
    assert float((out_gated.detach() - 0.5 * out_none).abs().max().item()) < 1e-6
    (out_gated * probe_w).sum().backward()
    assert gate_param.grad is not None and torch.isfinite(gate_param.grad).all()
    assert float(gate_param.grad.abs().max().item()) > 0.0

    # 3. Non-IEEE Tensor v2_blend_gate (both nn.Parameter and plain Tensor) fails closed (#1934)
    dm_bad = DifferentialMap(
        dim=dim,
        heads=heads,
        seed=7,
        dtype=torch.float32,
        use_group_rmsnorm=True,
        lambda_init=0.2,
    )
    dm_bad.v2_blend_gate = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        titans_mac_qknorm_differential(packed, dm_bad, values_weight, out_proj, attn_mask, length)
    dm_bad._parameters.pop("v2_blend_gate", None)
    dm_bad.v2_blend_gate = torch.tensor(0.5, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="v2_blend_gate violates strict IEEE FP32/FP64 policy"):
        titans_mac_qknorm_differential(packed, dm_bad, values_weight, out_proj, attn_mask, length)

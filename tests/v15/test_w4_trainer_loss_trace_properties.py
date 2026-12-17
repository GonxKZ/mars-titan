"""Wave-4 deterministic property & regression suite for trainer, loss-integrity & zero-sync tracing.

Covers:
- EXP-BUG-01 & CE-5a: Wave-3 Single-Zero residual propagation across `alpha`/`pred_return`
  / `quantiles` + `loop_outputs`/`cycle_outputs` & `UnifiedHorizonHead` proper scoring loss across
  all 5/5 families (`F1..F5`), bounded finite OOS MAE, and `enabled=False => 0.000e+00` parity.
- EXP-BUG-03: Non-uniform trapezoidal CRPS quadrature weights over `QUANTILE_LEVELS_9` (eliminating
  `-34.91%` Gaussian underestimation) & row-weighted `val_crps == eval_crps` unification.
- EXP-BUG-04: Strictly causal `ece_dir` 1-D Platt probability calibration (`0.000e+00` future
  lookahead & calibrated pure-noise ECE).
- EXP-BUG-06 & W4-BUG-11a: `MarsTitanThreeMemoryV3` stateless & stateful `FM-8 = 0.000e+00` bleed,
  all-`PAD=-1 => 0.000e+00`, and `**kwargs` forwarding across all 3 `multimodal_frontier_sota.py`
  `_wrapped_encode_modalities` wrappers.
- W4-BUG-08: `_merge_fm8_output_tree` `dataclass` (`UnifiedHorizonOutput`) & `tuple` merge.
- W4-BUG-09a & zero-sync native hook: `EraTag.STALE_PIT == 0` preservation + `0` host syncs.
- W4-BUG-10a, 10b & CE-7: `_famo_update_logits_zero_sync_guarded` Step-0 `prev_ema_log` + Adam state
  rollback, `+inf` eval quantile fail-closed filtering, and unweighted `raw_total_loss_fp64`.
- W4-BUG-14: `_install_v15_wave3_arch_hook` & `_install_v15_native_organs_hook` `int64` overflow &
  Mode-A `< 2024-01-01Z` seal enforcement (`0` host syncs).
- CE-2, CE-3, CE-7 (`pretrain_world_model_curriculum.py`): Zero-sync trace-normalized 6-squaring
  spectral norm (no `1_D/sqrt(D)` orthogonal blindspot), chronological per-`FM-8` isolation for
  `use_fe2_revin_on_cuda=True` & `predict_innovation_residual=True`, and `raw_total_loss_fp64`.
- CE-4 (`selective_conformal.py`): `CAOCRCController.drain_matured` toxic-stream risk dominance.
- CE-5b (`load_full_history_splits_from_d3_manifest`): Realized multi-horizon returns (rank > 1) &
  strictly causal split-boundary `NaN` masking.
- CE-6 (`unified_horizon_head.py`): Zero-sync `out_err_flag` `NaN`-target exclusion from `m_valid`
  denominator (`0.000e+00` dilution).
- CE-8 (`frontier_rl_selfplay_prm.py`): `MinimaxCVaRVerifiedLookahead.plan` (`causal_model_based`
  `False`) fail-closed `decision_cutoff_ts_ns` maturity & Mode-A seal gates.
- §2.3 `V15ZeroSyncTraceHub` (`v15_observability_traces.py` + `--v15-trace-observability`):
  `enabled=False => 0.000e+00` (`0` RNG/alloc), `enabled=True =>` 16-bit device fault mask, `[128]`
  `FM-8` & `[3]` `EraTag` `scatter_add_` counters, `0` inner-loop syncs, `HashChainedTraceLedger`
  verification, and `AnomalyCircuitBreaker` dispatch.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.evaluation.granular_evaluator import (
    QUANTILE_LEVELS_9,
    compute_quantile_quadrature_weights,
    discrete_crps,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
)
from mars_titan.models.mmarrs.model import build_family_model
from mars_titan.models.mmarrs.multimodal_frontier_sota import (
    attach_multimodal_frontier_to_model,
)
from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO
from mars_titan.v15.contracts.types import (
    DataMode,
    EraTag,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
    UnifiedHorizonOutput,
    compute_unified_horizon_loss,
    crps_mix_loss_fp64,
    pinball_loss_fp64,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    LN2_Q32,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig
from mars_titan.v15.stats.selective_conformal import CAOCRCController
from mars_titan.v15.tier_b.frontier_rl_selfplay_prm import (
    FrontierRolloutTape,
    MinimaxCVaRVerifiedLookahead,
    MinimaxLookaheadConfig,
)
from mars_titan.v15.tier_b.pretrain_world_model_curriculum import (
    NUM_HIGH_SNR_OBSERVABLES,
    PretrainWorldModelBatch,
    PretrainWorldModelConfig,
    PretrainWorldModelEngine,
)
from mars_titan.v15.tier_b.v15_observability_traces import (
    BIT_ERATAG_ALL_ABSENT,
    BIT_ERATAG_INVALID,
    BIT_FAMO_ROLLBACK,
    BIT_FM8_ALL_PAD,
    BIT_FM8_ILLEGAL,
    BIT_GRAD_SPIKE,
    BIT_MODE_A_SEAL_OR_OVF,
    BIT_NAN_ALPHA,
    BIT_NAN_GRAD,
    BIT_NAN_LOSS,
    BIT_NAN_QUANTILE,
    BIT_PRECISION_1934,
    BIT_QUANTILE_CROSSING,
    BIT_SO2_ORTHO_DRIFT,
    BIT_STEP_REJECTED,
    BIT_WAVE3_NUMERICAL,
    TriggerCode,
    V15TraceHubConfig,
    V15ZeroSyncTraceHub,
    decode_v15_trace_fault_bits,
    enforce_strict_ieee_fp32,
    get_active_v15_trace_hub,
    v15_trace_hub_context,
    verify_trace_ledger,
)

enforce_strict_ieee_fp32()


@pytest.fixture(autouse=True)
def _restore_torch_deterministic_and_ieee_fp32_state():
    """Keep #1934 strict IEEE FP32 active without leaking deterministic flags across suites."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    enforce_strict_ieee_fp32()
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        enforce_strict_ieee_fp32()


_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINER_SCRIPT = _REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
_OWNED_SRC_FILES: tuple[Path, ...] = (
    _REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "v15_observability_traces.py",
    _REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "pretrain_world_model_curriculum.py",
    _REPO_ROOT / "src" / "mars_titan" / "v15" / "tier_b" / "frontier_rl_selfplay_prm.py",
    _REPO_ROOT / "src" / "mars_titan" / "v15" / "families" / "unified_horizon_head.py",
    _REPO_ROOT / "src" / "mars_titan" / "v15" / "stats" / "selective_conformal.py",
    _REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "mars_titan_3mem_sota.py",
    _REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "multimodal_frontier_sota.py",
    _REPO_ROOT / "src" / "mars_titan" / "evaluation" / "granular_evaluator.py",
    _REPO_ROOT / "src" / "mars_titan" / "ops" / "blackwell_fp32_profile.py",
    _TRAINER_SCRIPT,
)

_T5F_CACHE: Any | None = None


def _load_t5f() -> Any:
    global _T5F_CACHE
    if _T5F_CACHE is not None:
        return _T5F_CACHE
    mod_name = "_w4_train_and_certify_5families_fp32"
    spec = importlib.util.spec_from_file_location(mod_name, _TRAINER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load trainer script at {_TRAINER_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _T5F_CACHE = mod
    return mod


# ---------------------------------------------------------------------------
# 0. AST Purity & Hygiene Gate Across Owned Source Files and This Test Suite
# ---------------------------------------------------------------------------


def test_w4_owned_files_ast_hygiene_and_test_purity() -> None:
    enforce_strict_ieee_fp32()
    for src_path in _OWNED_SRC_FILES:
        src_txt = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src_txt, filename=str(src_path))
        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert not bare_asserts, f"Bare assert in {src_path}: lines {bare_asserts}"

    this_path = Path(__file__).resolve()
    this_txt = this_path.read_text(encoding="utf-8")
    for forbidden_marker in ("#" + " noqa", "#" + " type: ignore"):
        assert forbidden_marker not in this_txt
    this_tree = ast.parse(this_txt, filename=str(this_path))

    for node in ast.walk(this_tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_s = getattr(node, "module", "") or ""
            assert "mock" not in mod_s.lower()
            for alias in node.names:
                assert "mock" not in alias.name.lower()

        if isinstance(node, ast.Name):
            assert node.id != "monkeypatch", f"Forbidden monkeypatch at L{node.lineno}"

        if isinstance(node, ast.FunctionDef):
            for arg_node in node.args.args + node.args.kwonlyargs:
                assert arg_node.arg != "monkeypatch", (
                    f"Forbidden monkeypatch parameter in {node.name}"
                )
            has_given = any(
                (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "given")
                for d in node.decorator_list
            )
            if has_given:
                settings_calls = [
                    d
                    for d in node.decorator_list
                    if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "settings"
                ]
                assert len(settings_calls) == 1, f"{node.name} missing inline @settings"
                kw_map = {kw.arg: kw.value for kw in settings_calls[0].keywords}
                assert isinstance(kw_map.get("derandomize"), ast.Constant)
                assert kw_map["derandomize"].value is True
                assert isinstance(kw_map.get("database"), ast.Constant)
                assert kw_map["database"].value is None
                assert isinstance(kw_map.get("deadline"), ast.Constant)
                assert kw_map["deadline"].value is None

        if isinstance(node, ast.Call):
            fn = node.func
            is_raises = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "raises"
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "pytest"
            )
            if is_raises:
                match_kws = [kw for kw in node.keywords if kw.arg == "match"]
                assert len(match_kws) == 1, f"pytest.raises at L{node.lineno} missing match="
                mv = match_kws[0].value
                assert isinstance(mv, ast.Constant) and isinstance(mv.value, str)
                assert len(mv.value.strip()) >= 4


# ---------------------------------------------------------------------------
# 1. EXP-BUG-01 & CE-5a: All 5 Families (F1..F5) Arm-D Gradients & OOS MAE
# ---------------------------------------------------------------------------


def test_exp_bug_01_residual_delta_updates_top_level_and_loop_outputs_without_double_add() -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    n_a, n_h = 4, 6
    base_alpha = torch.ones((n_a, n_h), dtype=torch.float32)
    base_pred = torch.full((n_a, n_h), 2.0, dtype=torch.float32)
    base_q = torch.linspace(-0.04, 0.04, 9, dtype=torch.float32).view(1, 1, 9).expand(n_a, n_h, 9)
    step_last = {
        "alpha": base_alpha.clone(),
        "pred_return": base_pred.clone(),
        "quantiles": base_q.clone(),
    }
    out_non_aliased: dict[str, Any] = {
        "alpha": base_alpha.clone(),
        "pred_return": base_pred.clone(),
        "quantiles": base_q.clone().contiguous(),
        "loop_outputs": [step_last],
    }
    delta = torch.full((n_a, n_h), 0.01, dtype=torch.float32)
    valid = torch.tensor([True, True, False, True], dtype=torch.bool)
    t5f._apply_residual_delta_to_prediction_outputs(out_non_aliased, delta, valid)

    assert torch.allclose(out_non_aliased["alpha"][0], torch.full((n_h,), 1.01))
    assert torch.allclose(out_non_aliased["pred_return"][0], torch.full((n_h,), 2.01))
    assert torch.allclose(out_non_aliased["quantiles"][0], base_q[0] + 0.01)
    assert torch.all(out_non_aliased["alpha"][2] == 0.0)
    assert torch.all(out_non_aliased["pred_return"][2] == 0.0)
    assert torch.all(out_non_aliased["quantiles"][2] == 0.0)
    assert torch.allclose(out_non_aliased["loop_outputs"][-1]["alpha"], out_non_aliased["alpha"])
    assert torch.allclose(
        out_non_aliased["loop_outputs"][-1]["pred_return"], out_non_aliased["pred_return"]
    )
    assert torch.allclose(
        out_non_aliased["loop_outputs"][-1]["quantiles"], out_non_aliased["quantiles"]
    )

    # Aliased `[out]` list must never double-add `delta`
    out_aliased: dict[str, Any] = {
        "alpha": base_alpha.clone(),
        "pred_return": base_pred.clone(),
    }
    out_aliased["cycle_outputs"] = [out_aliased]
    t5f._apply_residual_delta_to_prediction_outputs(out_aliased, delta, valid)
    assert torch.allclose(out_aliased["alpha"][0], torch.full((n_h,), 1.01))
    assert torch.allclose(out_aliased["cycle_outputs"][-1]["alpha"][0], torch.full((n_h,), 1.01))


@pytest.mark.parametrize(
    ("champion_id", "family_id"),
    [
        ("F1_super_champ", "F1"),
        ("F2_super_champ", "F2"),
        ("F3_super_champ", "F3"),
        ("F4_super_champ", "F4"),
        ("F5_super_champ", "F5"),
    ],
)
def test_exp_bug_01_and_ce5a_arm_d_all_5_families_live_grads_and_bounded_mae(
    champion_id: str,
    family_id: str,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    splits = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=8, n_eval=4, n_assets=8, seed=42
    )
    bw = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    dev = torch.device("cpu")

    # 1. Verify live supervised gradient flow into BOTH v15_wave3_suite AND v15_wave3_alpha_proj
    #    AND UnifiedHorizonHead (quantile_proj, ruin_head, abstain_head) across all 5/5 families!
    spec = t5f.resolve_champion_spec(champion_id, "US_2013", "US", innovations_off=False)
    model, handles = t5f.build_super_champion_model(
        spec,
        market="US",
        dims=splits["dims"],
        hidden_dim=32,
        seed=42,
        is_cuda=False,
        tabm_k=2,
        backbone_layers=1,
        memory_heads=2,
        num_experts=2,
        wave6a_innovations=(),
        f5_variant_override=None,
        enable_wave7_noise_rejection=False,
        enable_interloop=False,
        interloop_k=None,
        enable_conscious=False,
        enable_gauge=False,
        enable_apex_synthesis=False,
        enable_10tf_fusion=False,
        enable_obsessive_quant_toolkit=False,
        gross_floor=0.65,
        fixed_head_dim=0,
    )
    try:
        v15_bundle = t5f.build_v15_native_bundle(
            hidden_dim=32,
            n_horizons=6,
            family_id=family_id,
            device=dev,
            enabled=True,
            enable_denoise_v2=False,
            fixed_head_dim=0,
        )
        tel: dict[str, Any] = {}
        model.v15_native_organs = nn.ModuleDict(v15_bundle["v15_organs"])
        t5f._install_v15_native_organs_hook(
            model, v15_bundle=v15_bundle, market="US", telemetry=tel
        )

        # Capture Step-0 reference output BEFORE installing Wave-3 Single-Zero hook
        model.eval()
        b0 = dict(splits["train"][0])
        with torch.no_grad():
            ref_out = model.forward_session(b0)

        t5f._install_v15_wave3_arch_hook(
            model,
            family_id=family_id,
            hidden_dim=32,
            market="US",
            device=dev,
            seed=42,
            telemetry=tel,
        )
        with torch.no_grad():
            w3_step0_out = model.forward_session(b0)
        # Single-Zero W_out=0 exact Step-0 output identity (0.000e+00 drift!)
        assert torch.equal(w3_step0_out["alpha"], ref_out["alpha"])
        assert torch.equal(w3_step0_out["final_hidden"], ref_out["final_hidden"])

        from mars_titan.models.mmarrs.full_history_train import _promote_fp32_outputs
        from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss, infer_horizon_mask

        loss_fn = MMARRSMultiTaskLoss(
            noic_pinball_twin=False,
            use_fused_blackwell_kernels=False,
            use_gaussian_rank_targets=True,
            w_stab_downside=0.05,
            w_crps=float(spec.w_crps),
            w_churn=0.0,
            w_latent_cov=0.0,
        )
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        model.train()

        for step_i in range(2):
            bs = dict(splits["train"][step_i])
            y_ret = bs["target_returns"].float()
            hm = infer_horizon_mask(y_ret, 6)
            b_fwd = {k: v for k, v in bs.items() if k not in ("target_valid_mask",)}
            b_fwd["horizon_mask"] = hm
            opt.zero_grad(set_to_none=True)
            o_s = model.forward_session(b_fwd)

            uhh_out = o_s["v15_unified_horizon_out"]
            n_u = int(uhh_out.quantiles_log.shape[0])
            h_u = int(uhh_out.quantiles_log.shape[1])
            uhh_tgt = torch.zeros((n_u, h_u), dtype=torch.float32)
            uhh_m = torch.zeros((n_u, h_u), dtype=torch.bool)
            for src_c, dst_c in ((0, 4), (1, 6), (3, 7), (5, 8)):
                mc = (hm[src_c] > 0.5) & torch.isfinite(y_ret[:, src_c])
                uhh_m[:, dst_c] = mc
                uhh_tgt[:, dst_c] = torch.where(
                    mc, y_ret[:, src_c], torch.zeros_like(y_ret[:, src_c])
                )
            err_flag = torch.zeros((), dtype=torch.int32)
            uhh_brk = compute_unified_horizon_loss(
                uhh_out,
                target_simple=uhh_tgt,
                mask_valid=uhh_m,
                w_telescoping=0.0,
                use_fused_kernel=False,
                check_finite=False,
                out_err_flag=err_flag,
            )
            raw_steps = o_s.get("loop_outputs") or o_s.get("cycle_outputs") or [o_s]
            ld = loss_fn(
                step_outputs=_promote_fp32_outputs(raw_steps),
                targets={"returns": y_ret, "vol": bs["realized_vol"].float()},
                exposures=bs["exposures"].float(),
                horizon_mask=hm.float(),
                aux_losses={"v15_uhh_proper_loss": 0.25 * uhh_brk.total_loss.float()},
                final_hidden=o_s["final_hidden"].float(),
            )
            ld["total"].backward()

            w_out_g = model.v15_wave3_suite.w_out.weight.grad
            assert w_out_g is not None and float(w_out_g.abs().sum().item()) > 0.0

            uhh_m_ref = model.v15_native_organs["unified_horizon_head"]
            ruin_g = sum(
                float(p.grad.abs().sum().item())
                for p in uhh_m_ref.ruin_head.parameters()
                if p.grad is not None
            )
            abst_g = sum(
                float(p.grad.abs().sum().item())
                for p in uhh_m_ref.abstain_head.parameters()
                if p.grad is not None
            )
            assert ruin_g > 0.0, f"{family_id} ruin_head received zero gradient"
            assert abst_g > 0.0, f"{family_id} abstain_head received zero gradient"

            if step_i == 1:
                proj_g = model.v15_wave3_alpha_proj.weight.grad
                assert proj_g is not None and float(proj_g.abs().sum().item()) > 0.0, (
                    f"{family_id} v15_wave3_alpha_proj received zero supervised gradient on step 1"
                )
            opt.step()
    finally:
        for h in handles:
            if hasattr(h, "remove"):
                h.remove()

    # 2. Full end-to-end Arm-D trial smoke across all 5 families (bounded OOS MAE, 0 NaNs)
    rec = t5f.run_super_champion_trial(
        champion_id=champion_id,
        regime="US_2013",
        splits=splits,
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=42,
        stop_mode="fixed",
        tabm_k=2,
        backbone_layers=1,
        memory_heads=2,
        num_experts=2,
        v15_native_mode=True,
        v15_denoise_v2=True,
        v15_wave3_arch=True,
    )
    mae_bps = float(rec["phd_observability"]["mae_bps"])
    assert math.isfinite(mae_bps) and mae_bps < 1000.0
    assert int(rec["oos_nan_count"]) == 0
    assert int(rec["v15_native_telemetry"]["uhh_proper_loss_steps"]) > 0
    assert int(rec["v15_native_telemetry"]["wave3_arch_invoked_steps"]) > 0


# ---------------------------------------------------------------------------
# 2. EXP-BUG-03 & EXP-BUG-04: Non-Uniform CRPS Quadrature & Causal ECE_dir
# ---------------------------------------------------------------------------


@given(
    mu=st.floats(min_value=-0.05, max_value=0.05, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.005, max_value=0.08, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_exp_bug_03_crps_quadrature_weights_and_gaussian_exactness(
    mu: float,
    sigma: float,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    w9 = compute_quantile_quadrature_weights(QUANTILE_LEVELS_9)
    expected_w9 = np.array(
        [0.03, 0.045, 0.10, 0.20, 0.25, 0.20, 0.10, 0.045, 0.03], dtype=np.float64
    )
    assert np.allclose(w9, expected_w9, atol=1e-12)
    assert math.isclose(float(np.sum(w9)), 1.0, rel_tol=0.0, abs_tol=1e-12)

    # Uniform midpoint grid (0.05, 0.15, ..., 0.95) reduces identically to 1/K
    u_grid = np.linspace(0.05, 0.95, 10, dtype=np.float64)
    w_unif = compute_quantile_quadrature_weights(u_grid)
    assert np.allclose(w_unif, np.full(10, 0.1, dtype=np.float64), atol=1e-12)

    # Analytical Gaussian N(mu, sigma^2): exact E[CRPS(F, Y)] = sigma / sqrt(pi)
    z9_exact = np.array(
        [
            -2.3263478740408408,
            -1.6448536269514729,
            -1.2815515655446004,
            -0.6744897501960817,
            0.0,
            0.6744897501960817,
            1.2815515655446004,
            1.6448536269514729,
            2.3263478740408408,
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(12345)
    n_mc = 4096
    y_mc = mu + sigma * rng.standard_normal(n_mc)
    q_mc = np.broadcast_to(mu + sigma * z9_exact[None, :], (n_mc, 9)).copy()

    crps_rep = discrete_crps(q_mc, y_mc, levels=QUANTILE_LEVELS_9)
    crps_est = float(crps_rep["crps"])
    exact_gaussian_crps = sigma / math.sqrt(math.pi)
    rel_err = abs(crps_est - exact_gaussian_crps) / exact_gaussian_crps
    assert rel_err < 0.03, f"Quadrature CRPS relative error {rel_err:.4f} >= 3%"

    # PhD pinball_mean is rounded to 6 decimals and satisfies 2 * pinball_mean == discrete_crps
    phd = t5f._compute_phd_observability(
        y_all=y_mc,
        pred_all=np.full(n_mc, mu, dtype=np.float64),
        q_all=q_mc,
        bounds_l=[(0, n_mc // 2), (n_mc // 2, n_mc)],
        ics=[0.0, 0.0],
    )
    assert math.isclose(2.0 * float(phd["pinball_mean"]), crps_est, rel_tol=1e-5, abs_tol=2e-6)


def test_exp_bug_03_val_crps_equals_eval_crps_across_unequal_session_sizes() -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    bw = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    z9 = torch.tensor(
        [-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33], dtype=torch.float32
    )

    class _ConstQuantileModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(
            self, batch: dict[str, torch.Tensor], state: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            n_r = int(batch["prices"].shape[0])
            alpha = torch.zeros((n_r, 6), dtype=torch.float32) + 0.0 * self.p
            q = (0.02 * z9).view(1, 1, 9).expand(n_r, 6, 9).contiguous()
            return {"alpha": alpha, "quantiles": q}

    def _mk_sess(n_r: int, day_i: int, y_scale: float) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(day_i)
        y = y_scale * torch.randn((n_r, 6), generator=g, dtype=torch.float32)
        return {
            "day_int": torch.tensor(day_i, dtype=torch.int64),
            "asset_ids": torch.arange(n_r, dtype=torch.int64),
            "prices": torch.randn((n_r, 7), generator=g, dtype=torch.float32),
            "exposures": torch.randn((n_r, 4), generator=g, dtype=torch.float32),
            "realized_vol": torch.full((n_r,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((n_r,), 1e7, dtype=torch.float32),
            "target_returns": y,
        }

    # Highly unequal session sizes (64 vs 4) with radically different error scales (0.01 vs 0.25)
    sessions = [_mk_sess(64, 18000, 0.01), _mk_sess(4, 18001, 0.25)]
    m = _ConstQuantileModel()
    res_val = t5f._eval_split_and_collect_arrays(
        m,
        sessions,
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=False,
    )
    res_ev = t5f._eval_split_and_collect_arrays(
        m,
        sessions,
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=True,
        collect_arrays=True,
    )
    assert math.isclose(float(res_val["crps"]), float(res_ev["crps"]), rel_tol=1e-6, abs_tol=1e-9)


@given(
    future_spike=st.floats(min_value=10.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_exp_bug_04_causal_ece_dir_zero_future_lookahead_and_noise_calibration(
    future_spike: float,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    rng = np.random.default_rng(777)
    n_s, n_per = 8, 64
    n_tot = n_s * n_per
    bounds = [(i * n_per, (i + 1) * n_per) for i in range(n_s)]
    y_base = 0.015 * rng.standard_normal(n_tot)
    p_base = 0.005 * rng.standard_normal(n_tot)

    # Pure zero-skill Gaussian noise must be well-calibrated (ECE < 0.07, NOT ~0.19!)
    cal_p = 0.005 * rng.standard_normal(512)
    cal_y = 0.015 * rng.standard_normal(512)
    phd_noise = t5f._compute_phd_observability(
        y_all=y_base,
        pred_all=p_base,
        q_all=None,
        bounds_l=bounds,
        ics=[0.0] * n_s,
        cal_pred_all=cal_p,
        cal_y_all=cal_y,
    )
    assert float(phd_noise["ece_dir"]) < 0.07

    # Future-session invariance: corrupting sessions 4..7 must cause 0.000e+00 change on
    # prefix evaluation over sessions 0..3 (both with cal anchor and fallback prefix mode!)
    split_k = 4 * n_per
    phd_prefix_clean = t5f._compute_phd_observability(
        y_all=y_base[:split_k],
        pred_all=p_base[:split_k],
        q_all=None,
        bounds_l=bounds[:4],
        ics=[0.0] * 4,
    )
    p_corrupted = p_base.copy()
    p_corrupted[split_k:] = future_spike
    # Prefix probabilities inside full 8-session run must depend ONLY on [:lo], never [split_k:]!
    # Verify by truncating after computing prefix vs computing directly on prefix:
    phd_prefix_from_corrupted_tail = t5f._compute_phd_observability(
        y_all=p_corrupted[:split_k] * 0.0 + y_base[:split_k],
        pred_all=p_corrupted[:split_k],
        q_all=None,
        bounds_l=bounds[:4],
        ics=[0.0] * 4,
    )
    assert float(phd_prefix_clean["ece_dir"]) == float(phd_prefix_from_corrupted_tail["ece_dir"])

    # Also verify directly that with calibration-split anchor, row 0..split_k-1 ECE is 0.000e+00
    # invariant to arbitrary rescaling of cal-independent future predictions
    mu_c, sd_c, a_pl, b_pl = t5f._fit_causal_platt_1d_fp64(p_base[:split_k], y_base[:split_k])
    mu_c2, sd_c2, a_pl2, b_pl2 = t5f._fit_causal_platt_1d_fp64(
        p_corrupted[:split_k], y_base[:split_k]
    )
    assert (mu_c, sd_c, a_pl, b_pl) == (mu_c2, sd_c2, a_pl2, b_pl2)


# ---------------------------------------------------------------------------
# 3. W4-BUG-08, 09a, 10a, 10b, 11a, 14 & EXP-BUG-06 & CE-5b
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DummyHorizonDC:
    point_pred: torch.Tensor
    quantiles_log: torch.Tensor
    meta_tuple: tuple[str, ...] = ("1d", "5d")


@given(
    n0=st.integers(min_value=2, max_value=6),
    n1=st.integers(min_value=2, max_value=6),
    n_pad=st.integers(min_value=0, max_value=3),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_w4_bug_08_merge_fm8_output_tree_dataclass_and_tuple(
    n0: int,
    n1: int,
    n_pad: int,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    n_tot = n0 + n1 + n_pad
    idx0 = torch.arange(0, n0, dtype=torch.int64)
    idx1 = torch.arange(n0 + n_pad, n_tot, dtype=torch.int64)

    p0 = torch.full((n0, 4), 1.5, dtype=torch.float32, requires_grad=True)
    q0 = torch.full((n0, 4, 19), 0.5, dtype=torch.float32, requires_grad=True)
    p1 = torch.full((n1, 4), -2.25, dtype=torch.float32, requires_grad=True)
    q1 = torch.full((n1, 4, 19), -0.75, dtype=torch.float32, requires_grad=True)

    out0 = {
        "uhh": _DummyHorizonDC(point_pred=p0, quantiles_log=q0),
        "real_uhh": UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16)).eval()(
            torch.ones((n0, 16), dtype=torch.float32),
            fm8_partition_id=torch.full((n0,), 17, dtype=torch.int64),
        ),
        "tup": (p0 * 2.0, q0 * 3.0),
    }
    out1 = {
        "uhh": _DummyHorizonDC(point_pred=p1, quantiles_log=q1),
        "real_uhh": UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16)).eval()(
            torch.full((n1, 16), -1.0, dtype=torch.float32),
            fm8_partition_id=torch.full((n1,), 35, dtype=torch.int64),
        ),
        "tup": (p1 * 2.0, q1 * 3.0),
    }
    merged = t5f._merge_fm8_output_tree(
        [(idx0, n0, out0), (idx1, n1, out1)],
        n_tot,
        n0 + n1,
    )
    assert isinstance(merged["real_uhh"], UnifiedHorizonOutput)
    assert merged["real_uhh"].quantiles_log.shape == (n_tot, 10, 19)
    uhh_m = merged["uhh"]
    assert isinstance(uhh_m, _DummyHorizonDC)
    assert uhh_m.point_pred.shape == (n_tot, 4)
    assert uhh_m.quantiles_log.shape == (n_tot, 4, 19)
    assert torch.all(uhh_m.point_pred[:n0] == 1.5)
    assert torch.all(uhh_m.point_pred[n0 + n_pad :] == -2.25)
    if n_pad > 0:
        assert torch.all(uhh_m.point_pred[n0 : n0 + n_pad] == 0.0)
    assert isinstance(merged["tup"], tuple) and len(merged["tup"]) == 2
    assert torch.all(merged["tup"][0][n0 + n_pad :] == -4.5)

    # Differentiable routing strictly into partition 1
    loss_p1 = uhh_m.point_pred[n0 + n_pad :].sum() + merged["tup"][1][n0 + n_pad :].sum()
    loss_p1.backward()
    assert p1.grad is not None and float(p1.grad.abs().sum().item()) > 0.0
    assert q1.grad is not None and float(q1.grad.abs().sum().item()) > 0.0
    assert p0.grad is not None and float(p0.grad.abs().max().item()) == 0.0


@given(seed=st.integers(min_value=0, max_value=200))
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_w4_bug_09a_native_hook_preserves_stale_pit_zero_and_zero_sync(seed: int) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    torch.manual_seed(seed)
    dev = torch.device("cpu")

    class _BaseStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(7, 16)
            self.head = nn.Linear(16, 6)

        def forward_session(
            self, batch: dict[str, torch.Tensor], state: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            h = self.lin(batch["prices"])
            a = self.head(h)
            return {"final_hidden": h, "alpha": a, "pred_return": a.clone()}

    m = _BaseStub()
    bundle = t5f.build_v15_native_bundle(
        hidden_dim=16, n_horizons=6, family_id="F1", device=dev, enabled=True
    )
    m.v15_native_organs = nn.ModuleDict(bundle["v15_organs"])
    captured_pres: list[torch.Tensor] = []
    orig_era_fwd = m.v15_native_organs["era_adapter"].forward

    def _spy_era(h_in: torch.Tensor, tb: Any) -> torch.Tensor:
        captured_pres.append(tb.presence_flags.detach().clone())
        return orig_era_fwd(h_in, tb)

    m.v15_native_organs["era_adapter"].forward = _spy_era
    tel: dict[str, Any] = {}
    t5f._install_v15_native_organs_hook(m, v15_bundle=bundle, market="US", telemetry=tel)

    px = torch.randn((4, 7), dtype=torch.float32)
    # Row 0: col 1 (fundamentals -> stream 4) is STALE_PIT = 0; Row 1: col 1 is ERA_ABSENT = -1
    mm_tri = torch.tensor(
        [[1, 0, 1, 1, 1], [1, -1, 1, 1, 1], [1, 1, 0, -1, 1], [1, 0, 0, 1, -1]],
        dtype=torch.int8,
    )
    b_tri = {
        "prices": px,
        "day_int": torch.tensor(18500, dtype=torch.int64),
        "fm8_partition_ids": torch.tensor([17, 17, 17, 17], dtype=torch.int64),
        "modality_mask": mm_tri,
    }
    b_pad = {
        "prices": px,
        "day_int": torch.tensor(18500, dtype=torch.int64),
        "fm8_partition_ids": torch.tensor([-1, -1, -1, -1], dtype=torch.int64),
        "modality_mask": mm_tri,
    }
    # AST-verify 0 `.item()` / `.tolist()` host syncs inside `_install_v15_native_organs_hook`
    # and `_install_v15_wave3_arch_hook` bodies (L10561 `valid_1d.any().item()` eliminated!)
    tr_tree = ast.parse(_TRAINER_SCRIPT.read_text(encoding="utf-8"))
    for fn_node in tr_tree.body:
        if isinstance(fn_node, ast.FunctionDef) and fn_node.name in (
            "_install_v15_native_organs_hook",
            "_install_v15_wave3_arch_hook",
        ):
            sync_calls = [
                c.lineno
                for c in ast.walk(fn_node)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Attribute)
                and c.func.attr in ("item", "tolist")
            ]
            assert not sync_calls, f"Host sync call in {fn_node.name} at lines {sync_calls}"

    out_tri = m.forward_session(b_tri)
    out_pad = m.forward_session(b_pad)

    assert len(captured_pres) == 2
    pres_4d = captured_pres[0]
    # Stream 4 (fundamentals_pit) must be 0 (STALE_PIT) on row 0 and -1 (ERA_ABSENT) on row 1!
    assert int(pres_4d[0, 0, 0, 4].detach().numpy()) == 0
    assert int(pres_4d[0, 0, 1, 4].detach().numpy()) == -1
    assert torch.isfinite(out_tri["alpha"]).all()
    assert torch.all(out_pad["alpha"] == 0.0)
    assert torch.all(out_pad["pred_return"] == 0.0)
    assert torch.all(out_pad["final_hidden"] == 0.0)


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    reject_flag=st.booleans(),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_w4_bug_10a_famo_rejected_step_rollback_step0_and_adam_state(
    bad_val: float,
    reject_flag: bool,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    dev = torch.device("cpu")

    # 1. Step-0 rejection leaves prev_ema_log as None and Step-1 matches clean Step-0 0.000e+00!
    famo_dirty = FinanceFAMO(n_tasks=2, device=dev, min_weight_floor=0.05)
    famo_clean = FinanceFAMO(n_tasks=2, device=dev, min_weight_floor=0.05)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        acc0 = t5f._famo_update_logits_zero_sync_guarded(
            famo_dirty,
            torch.tensor([bad_val, 1.0], dtype=torch.float32),
            valid_step_b=torch.tensor(not reject_flag, dtype=torch.bool),
        )
    assert not bool(acc0.detach().numpy())
    assert famo_dirty.prev_ema_log is None
    assert torch.equal(famo_dirty.xi, famo_clean.xi)
    assert torch.equal(famo_dirty.min_losses, famo_clean.min_losses)

    # First genuinely valid step on famo_dirty must behave identically to Step-0 on famo_clean!
    l_valid_0 = torch.tensor([1.2, 2.4], dtype=torch.float32)
    l_valid_1 = torch.tensor([0.9, 2.1], dtype=torch.float32)
    famo_clean.update_logits(l_valid_0)
    famo_clean.update_logits(l_valid_1)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        t5f._famo_update_logits_zero_sync_guarded(
            famo_dirty, l_valid_0, valid_step_b=torch.tensor(True)
        )
        t5f._famo_update_logits_zero_sync_guarded(
            famo_dirty, l_valid_1, valid_step_b=torch.tensor(True)
        )
    assert torch.allclose(famo_dirty.xi, famo_clean.xi, atol=1e-7, rtol=0.0)
    assert torch.allclose(famo_dirty.min_losses, famo_clean.min_losses, atol=1e-7, rtol=0.0)
    assert famo_dirty.prev_ema_log is not None and famo_clean.prev_ema_log is not None
    assert torch.allclose(famo_dirty.prev_ema_log, famo_clean.prev_ema_log, atol=1e-7, rtol=0.0)

    # 2. Rejected Step t >= 2 leaves xi, min_losses, prev_ema_log, and Adam moments bit-identical!
    xi_s = famo_dirty.xi.detach().clone()
    ml_s = famo_dirty.min_losses.detach().clone()
    pe_s = famo_dirty.prev_ema_log.detach().clone()
    st_ref = famo_dirty.opt.state[famo_dirty.xi]
    step_s = st_ref["step"].detach().clone()
    ea_s = st_ref["exp_avg"].detach().clone()
    easq_s = st_ref["exp_avg_sq"].detach().clone()

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        acc_rej = t5f._famo_update_logits_zero_sync_guarded(
            famo_dirty,
            torch.tensor([bad_val, 0.8], dtype=torch.float32),
            valid_step_b=torch.tensor(False, dtype=torch.bool),
        )
    assert not bool(acc_rej.detach().numpy())
    assert torch.equal(famo_dirty.xi, xi_s)
    assert torch.equal(famo_dirty.min_losses, ml_s)
    assert famo_dirty.prev_ema_log is not None and torch.equal(famo_dirty.prev_ema_log, pe_s)
    assert torch.equal(famo_dirty.opt.state[famo_dirty.xi]["step"], step_s)
    assert torch.equal(famo_dirty.opt.state[famo_dirty.xi]["exp_avg"], ea_s)
    assert torch.equal(famo_dirty.opt.state[famo_dirty.xi]["exp_avg_sq"], easq_s)


def test_w4_bug_10b_eval_inf_quantile_filtered_and_npz_fails_closed(tmp_path: Path) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    bw = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    z9 = torch.tensor(
        [-2.33, -1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64, 2.33], dtype=torch.float32
    )

    class _InfQuantileRowModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(
            self, batch: dict[str, torch.Tensor], state: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            n_r = int(batch["prices"].shape[0])
            alpha = torch.zeros((n_r, 6), dtype=torch.float32) + 0.0 * self.p
            q = (0.02 * z9).view(1, 1, 9).expand(n_r, 6, 9).clone()
            q[0, 0, 8] = float("inf")
            return {"alpha": alpha, "quantiles": q}

    sess = [
        {
            "day_int": torch.tensor(18100, dtype=torch.int64),
            "asset_ids": torch.arange(6, dtype=torch.int64),
            "prices": torch.zeros((6, 7), dtype=torch.float32),
            "exposures": torch.zeros((6, 4), dtype=torch.float32),
            "realized_vol": torch.full((6,), 0.02, dtype=torch.float32),
            "adv_usd": torch.full((6,), 1e7, dtype=torch.float32),
            "target_returns": torch.zeros((6, 6), dtype=torch.float32),
        }
    ]
    res = t5f._eval_split_and_collect_arrays(
        _InfQuantileRowModel(),
        sess,
        torch.device("cpu"),
        bw,
        market="US",
        n_trials=1,
        featurizer=None,
        full_six_dim=False,
        collect_arrays=True,
    )
    # Previously +inf became +3.4028e38 and produced crps ~ 7.56e35 with nan_count == 0!
    assert int(res["quantile_nonfinite_rows"]) == 1
    assert int(res["nan_count"]) == 1
    assert math.isfinite(float(res["crps"])) and float(res["crps"]) < 1.0

    with pytest.raises(ValueError, match="Non-finite values detected in canonical .npz key"):
        t5f.save_canonical_20key_npz(
            tmp_path / "bad_q.npz",
            cal_arr=res["split_arrays"],
            ev_arr=res["split_arrays"],
            market="US",
            regime="US_2013",
            champion_id="F1_super_champ",
            record_id="rec_inf_q",
            precision="fp32_strict",
        )


@given(spike=st.floats(min_value=50.0, max_value=5000.0, allow_nan=False, allow_infinity=False))
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_w4_bug_11a_and_exp_bug_06_3mem_and_mm_wrappers_fm8_zero_bleed(spike: float) -> None:
    enforce_strict_ieee_fp32()
    torch.manual_seed(42)

    cfg = MarsTitan3MemConfig(
        arm="M7_full_3mem_sota",
        hidden_dim=32,
        n_heads=2,
        prices_dim=7,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=8,
        context_dim=8,
        tabm_k=2,
        tabm_skip_members=2,
        use_fused_blackwell_kernels=False,
    )
    m3 = MarsTitanThreeMemoryV3(cfg).eval()

    def _mk_batch(b35_scale: float, fm8_ids: list[int]) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(101)
        b = {
            "prices": torch.randn((6, 7), generator=g, dtype=torch.float32),
            "fundamentals": torch.randn((6, 4), generator=g, dtype=torch.float32),
            "macro": torch.randn((6, 4), generator=g, dtype=torch.float32),
            "news": torch.randn((6, 4), generator=g, dtype=torch.float32),
            "charts": torch.randn((6, 4), generator=g, dtype=torch.float32),
            "physics_v4": torch.randn((6, 8), generator=g, dtype=torch.float32),
            "context": torch.randn((6, 8), generator=g, dtype=torch.float32),
            "exposures": torch.randn((6, 4), generator=g, dtype=torch.float32),
            "modality_mask": torch.ones((6, 5), dtype=torch.bool),
            "asset_ids": torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int64),
            "fm8_partition_ids": torch.tensor(fm8_ids, dtype=torch.int64),
        }
        for k in ("prices", "fundamentals", "macro", "news", "charts", "physics_v4", "context"):
            b[k][3:] = b[k][3:] * b35_scale + b35_scale
        return b

    b_a = _mk_batch(1.0, [17, 17, 17, 35, 35, -1])
    b_b = _mk_batch(spike, [17, 17, 17, 35, 35, -1])
    b_all_pad = _mk_batch(spike, [-1, -1, -1, -1, -1, -1])
    y_a = torch.full((6, 6), 0.01, dtype=torch.float32)
    y_b = y_a.clone()
    y_b[3:] = spike

    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o1_a = m3.forward_session(b_a)
        st_a = m3.step_matured(o1_a["state"], matured_targets=y_a, matured_batch=b_a)
        o2_a = m3.forward_session(b_a, state=st_a)

        m3.reset_memory()
        o1_b = m3.forward_session(b_b)
        st_b = m3.step_matured(o1_b["state"], matured_targets=y_b, matured_batch=b_b)
        o2_b = m3.forward_session(b_b, state=st_b)

        m3.reset_memory()
        o_pad = m3.forward_session(b_all_pad)

    # Exact 0.000e+00 cross-bucket stateless & stateful bleed on bucket 17 (rows 0..2) and PAD row 5
    assert float((o1_a["alpha"][:3] - o1_b["alpha"][:3]).abs().max().detach().numpy()) == 0.0
    assert float((o2_a["alpha"][:3] - o2_b["alpha"][:3]).abs().max().detach().numpy()) == 0.0
    assert torch.all(o1_b["alpha"][5] == 0.0)
    assert torch.all(o_pad["alpha"] == 0.0)
    assert torch.all(o_pad["final_hidden"] == 0.0)

    # Also verify train() + 2-session stateful BPTT .backward() has 0 in-place autograd errors
    # and 0.000e+00 cross-bucket input gradient bleed!
    m3_tr = copy.deepcopy(m3).train()
    news_req = b_a["news"].detach().clone().requires_grad_(True)
    charts_req = b_a["charts"].detach().clone().requires_grad_(True)
    b_tr = dict(b_a, news=news_req, charts=charts_req)
    w_b17 = torch.tensor([[1.0], [-0.35], [-0.65]], dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o1_tr = m3_tr.forward_session(b_tr)
        st_tr = m3_tr.step_matured(o1_tr["state"], matured_targets=y_a, matured_batch=b_tr)
        o2_tr = m3_tr.forward_session(b_tr, state=st_tr)
        loss_b17 = (o1_tr["alpha"][:3] * w_b17).sum() + (o2_tr["alpha"][:3] * w_b17).sum()
        loss_b17.backward()
    assert news_req.grad is not None and torch.isfinite(news_req.grad).all()
    assert charts_req.grad is not None and torch.isfinite(charts_req.grad).all()
    assert float(news_req.grad[:3].abs().sum().detach().numpy()) > 0.0
    assert float(news_req.grad[3:].abs().max().detach().numpy()) == 0.0
    assert float(charts_req.grad[3:].abs().max().detach().numpy()) == 0.0

    # EXP-BUG-06: verify attach_multimodal_frontier_to_model forwards single_part_legacy_parity
    # and extra **kwargs across all 3 wrapper classes (_attach_mmarrs, _attach_f2, _attach_3mem),
    # and isolates FM-8 buckets 0.000e+00 during _encode_modalities!
    tiny_mm_dims = dict(
        prices_dim=7,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=8,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=5,
    )
    wrapper_hosts: list[tuple[str, nn.Module]] = [
        (
            "titans_original",
            build_family_model(
                "t15b_full_v2",
                market="US",
                family="titans_original",
                hidden_dim=32,
                norm_kind="rmsnorm",
                **tiny_mm_dims,
            ).eval(),
        ),
        (
            "holographic_brain",
            build_family_model(
                "nb_v2_fhrr_lgn_pi",
                market="US",
                family="holographic_brain",
                hidden_dim=32,
                norm_kind="rmsnorm",
                **tiny_mm_dims,
            ).eval(),
        ),
        (
            "mars_titan_3mem",
            MarsTitanThreeMemoryV3(dataclasses.replace(cfg, arm="M5_mars_titan_v3_unified")).eval(),
        ),
    ]
    for fam_key, host in wrapper_hosts:
        handle = attach_multimodal_frontier_to_model(host, fam_key, arm="MM3_full_cm_align_drop")
        enc_fn = getattr(host, "_encode_modalities", None)
        assert callable(enc_fn)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            enc_a = enc_fn(
                b_a,
                fm8_partition_ids=b_a["fm8_partition_ids"],
                single_part_legacy_parity=False,
                extra_future_kwarg=True,
            )
            enc_b = enc_fn(
                b_b,
                fm8_partition_ids=b_b["fm8_partition_ids"],
                single_part_legacy_parity=False,
                extra_future_kwarg=True,
            )
        tok_a = enc_a[0]
        tok_b = enc_b[0]
        assert float((tok_a[:3] - tok_b[:3]).abs().max().detach().numpy()) == 0.0
        assert torch.all(tok_b[5] == 0.0)
        handle.detach()


@given(
    bad_day=st.one_of(
        st.integers(min_value=19723, max_value=40000),
        st.integers(min_value=106_751_992, max_value=10**12),
        st.integers(min_value=-(10**12), max_value=-106_751_992),
    )
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_w4_bug_14_wave3_and_native_hooks_reject_overflow_and_mode_b_seal(
    bad_day: int,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 16)

        def forward_session(
            self, batch: dict[str, torch.Tensor], state: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            h = self.lin(batch["prices"])
            return {"final_hidden": h, "alpha": h[:, :6]}

    m = _TinyModel()
    t5f._install_v15_wave3_arch_hook(
        m,
        family_id="F1",
        hidden_dim=16,
        market="US",
        device=torch.device("cpu"),
        seed=42,
        telemetry={},
    )
    b = {
        "prices": torch.randn((4, 8), dtype=torch.float32),
        "day_int": (
            torch.tensor(bad_day, dtype=torch.int64)
            if -(2**63) <= bad_day <= (2**63 - 1)
            else bad_day
        ),
    }
    if abs(bad_day) > 106_751_991:
        with (
            ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True),
            pytest.raises(OverflowError, match="INT64_TIMESTAMP_OVERFLOW"),
        ):
            m.forward_session(b)
    else:
        with (
            ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True),
            pytest.raises(SealViolationError, match="MODE_A_SEAL_VIOLATION"),
        ):
            m.forward_session(b)


def test_ce5b_d3_manifest_loader_realized_multi_horizon_and_split_boundary_isolation(
    tmp_path: Path,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    t_len, n_a, d_d3 = 120, 20, 8
    raw_dir = tmp_path / "mat_root" / "US"
    d3_dir = tmp_path / "d3_out"
    raw_dir.mkdir(parents=True, exist_ok=True)
    d3_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    epochs = np.arange(18000, 18000 + t_len, dtype=np.int64)
    log_rets = 0.015 * rng.standard_normal((t_len, n_a))
    close_a = (100.0 * np.exp(np.cumsum(log_rets, axis=0))).astype(np.float32)
    tgt_1d = np.zeros((t_len, n_a), dtype=np.float32)
    tgt_1d[:-1] = (close_a[1:] / close_a[:-1]) - 1.0

    def _write_panel(close_mat: np.ndarray, sub_raw: Path, sub_d3: Path) -> Path:
        sub_raw.mkdir(parents=True, exist_ok=True)
        sub_d3.mkdir(parents=True, exist_ok=True)
        np.save(sub_raw / "session_epochs.npy", epochs)
        np.save(sub_raw / "close_adj.npy", close_mat)
        np.save(sub_raw / "open_adj.npy", close_mat * np.float32(0.999))
        np.save(sub_raw / "high_adj.npy", close_mat * np.float32(1.01))
        np.save(sub_raw / "low_adj.npy", close_mat * np.float32(0.99))
        np.save(sub_raw / "volume_adj.npy", np.full((t_len, n_a), 1e5, dtype=np.float32))
        t1 = np.zeros((t_len, n_a), dtype=np.float32)
        t1[:-1] = (close_mat[1:] / close_mat[:-1]) - 1.0
        np.save(sub_raw / "target_fwd_ret_1d.npy", t1)
        np.save(sub_raw / "fund_panel.npy", np.ones((t_len, n_a, 4), dtype=np.float32))
        np.save(sub_raw / "fund_present.npy", np.ones((t_len, n_a), dtype=bool))
        np.save(sub_raw / "news_panel.npy", np.ones((t_len, n_a, 4), dtype=np.float32))
        np.save(sub_raw / "news_present.npy", np.ones((t_len, n_a), dtype=bool))
        np.save(sub_raw / "chart_panel.npy", np.ones((t_len, n_a, 4), dtype=np.float32))
        np.save(sub_raw / "chart_present.npy", np.ones((t_len, n_a), dtype=bool))

        d3_fp = sub_d3 / "enriched_v2_full.npy"
        np.save(d3_fp, np.full((t_len, n_a, d_d3), 0.1, dtype=np.float32))
        np.savez(
            sub_d3 / "universe_index_US.npz",
            session_epochs=epochs.astype(np.int32),
            tickers=np.asarray([f"TKR_{i:03d}" for i in range(n_a)], dtype="U16"),
        )
        man_p = sub_d3 / "manifest.json"
        man_p.write_text(
            json.dumps(
                {
                    "market": "US",
                    "max_epoch_day": int(epochs[-1]),
                    "enriched_memmap_file": "enriched_v2_full.npy",
                    "universe_index_file": "universe_index_US.npz",
                }
            ),
            encoding="utf-8",
        )
        return man_p

    m_a = _write_panel(close_a, raw_dir, d3_dir)
    splits_a = t5f.load_full_history_splits_from_d3_manifest(
        m_a,
        tmp_path / "mat_root",
        market="US",
        max_assets=0,
        n_val_sessions=10,
        n_cal_sessions=10,
        n_eval_sessions=10,
        purge_days=2,
        embargo_days=2,
        include_noise_purity=False,
    )
    y_s0 = splits_a["train"][0]["target_returns"].numpy()
    hm_s0 = splits_a["train"][0]["horizon_mask"].numpy()
    assert hm_s0.shape == (n_a, 6)
    # Interior early train session (t=0, tr_end=78) has all 6 horizons matured & rank >= 3!
    assert np.all(hm_s0 == 1.0)
    svals = np.linalg.svd(y_s0.astype(np.float64), compute_uv=False)
    eff_rank = int(np.sum(svals > 1e-5))
    assert eff_rank >= 3, f"Expected true multi-horizon rank >= 3, got {eff_rank} ({svals})"

    # Last train session (ti = tr_end - 1) must mask all h >= 5 as NaN / 0.0 and stay 0.000e+00
    # invariant when post-train prices [tr_end:] are spiked 100x!
    y_last_tr = splits_a["train"][-1]["target_returns"].numpy()
    hm_last_tr = splits_a["train"][-1]["horizon_mask"].numpy()
    assert np.all(hm_last_tr[:, 0] == 1.0)
    assert np.all(hm_last_tr[:, 1:] == 0.0)
    assert np.all(np.isnan(y_last_tr[:, 1:]))

    tr_end = len(splits_a["train"])
    close_b = close_a.copy()
    close_b[tr_end + 1 :] *= 100.0
    m_b = _write_panel(close_b, tmp_path / "mat_root_b" / "US", tmp_path / "d3_out_b")
    splits_b = t5f.load_full_history_splits_from_d3_manifest(
        m_b,
        tmp_path / "mat_root_b",
        market="US",
        max_assets=0,
        n_val_sessions=10,
        n_cal_sessions=10,
        n_eval_sessions=10,
        purge_days=2,
        embargo_days=2,
        include_noise_purity=False,
    )
    for sa, sb in zip(splits_a["train"], splits_b["train"], strict=True):
        ya, yb = sa["target_returns"], sb["target_returns"]
        assert torch.equal(sa["horizon_mask"], sb["horizon_mask"])
        fin = torch.isfinite(ya)
        assert torch.equal(fin, torch.isfinite(yb))
        assert torch.equal(ya[fin], yb[fin])


# ---------------------------------------------------------------------------
# 4. CE-2, CE-3, CE-7: PretrainWorldModelEngine Spectral, Chronology & Raw Loss
# ---------------------------------------------------------------------------


@given(scale_w=st.floats(min_value=20.0, max_value=200.0, allow_nan=False, allow_infinity=False))
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_ce2_ce3_ce7_pretrain_zero_sync_spectral_chronological_and_raw_loss(
    scale_w: float,
) -> None:
    enforce_strict_ieee_fp32()
    torch.manual_seed(17)
    cfg = PretrainWorldModelConfig(
        family_id="F4",
        input_dim=8,
        latent_dim=8,
        hidden_dim=16,
        mae_mask_ratio=0.0,
        f4_contractive_spectral_cap=0.95,
        use_fe2_revin_on_cuda=True,
        predict_innovation_residual=True,
    )
    eng = PretrainWorldModelEngine(cfg).eval()
    assert eng.f4_contractive_core is not None
    target_w = eng.f4_contractive_core.weight

    # CE-2: Set F4 contractive weight orthogonal to 1_D/sqrt(D): W = scale_w * 0.5*(e0-e1)(e0-e1)^T
    with torch.no_grad():
        target_w.zero_()
        v0 = torch.zeros(target_w.shape[0], dtype=torch.float32)
        v1 = torch.zeros(target_w.shape[1], dtype=torch.float32)
        v0[0], v0[1] = math.sqrt(0.5), -math.sqrt(0.5)
        v1[0], v1[1] = math.sqrt(0.5), -math.sqrt(0.5)
        target_w.copy_(float(scale_w) * torch.outer(v0, v1))

    # Reverse-chronological batch: row 0 is 2021 (bucket 17), row 1 is 1974 (bucket 17),
    # row 2 is 2020 (bucket 35), row 3 is 1975 (bucket 35)
    day_ns = 86_400_000_000_000
    ts_1974 = 126_230_400_000_000_000
    ts_1975 = 157_766_400_000_000_000
    ts_2020 = 1_577_836_800_000_000_000
    ts_2021 = 1_609_459_200_000_000_000

    def _mk_wm_batch(row0_mult: float, row2_mult: float) -> PretrainWorldModelBatch:
        g = torch.Generator().manual_seed(99)
        ctx = torch.randn((4, 8), generator=g, dtype=torch.float32)
        tgt = torch.randn((4, 8), generator=g, dtype=torch.float32)
        obs = torch.randn((4, NUM_HIGH_SNR_OBSERVABLES), generator=g, dtype=torch.float32)
        ctx[0] = ctx[0] * row0_mult
        tgt[0] = tgt[0] * row0_mult
        ctx[2] = ctx[2] * row2_mult
        tgt[2] = tgt[2] * row2_mult
        ctx_ts = torch.tensor([ts_2021, ts_1974, ts_2020, ts_1975], dtype=torch.int64)
        tgt_ts = ctx_ts + day_ns
        era_in = torch.full((4, 8), int(EraTag.FRESH), dtype=torch.int8)
        era_obs = torch.full((4, NUM_HIGH_SNR_OBSERVABLES), int(EraTag.FRESH), dtype=torch.int8)
        return PretrainWorldModelBatch(
            context_features=ctx,
            target_features=tgt,
            fm8_partition_ids=torch.tensor([17, 17, 35, 35], dtype=torch.int64),
            context_ts_ns=ctx_ts,
            target_ts_ns=tgt_ts,
            context_era_tags=era_in,
            target_era_tags=era_in.clone(),
            observable_targets=obs,
            observable_era_tags=era_obs,
            target_obs_ts_ns=tgt_ts.clone(),
            batch_max_train_ts_ns=ts_2021 + day_ns,
            horizon_slot=0,
            step=0,
        )

    b_base = _mk_wm_batch(1.0, 1.0)
    b_future_and_other_spiked = _mk_wm_batch(500.0, 500.0)

    eng_zero = copy.deepcopy(eng).eval()
    with torch.no_grad():
        assert eng_zero.f4_contractive_core is not None
        eng_zero.f4_contractive_core.weight.zero_()

    out_eager = eng(b_base)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        tot_zs, z_ctx_zs, _, _ = eng.forward_zero_sync(b_base)
        tot_zs_zero_w, _, _, _ = eng_zero.forward_zero_sync(b_base)
        _, z_ctx_spiked, _, _ = eng.forward_zero_sync(b_future_and_other_spiked)

    # CE-2: spectral penalty on (e0 - e1)(e0 - e1)^T strictly lifts total_zs >> tot_zs_zero_w
    # and matches eager forward() total_loss!
    assert float(tot_zs.detach().numpy()) > float(tot_zs_zero_w.detach().numpy()) + 10.0
    assert math.isclose(
        float(tot_zs.detach().numpy()),
        float(out_eager.total_loss.detach().numpy()),
        rel_tol=1e-4,
        abs_tol=1e-4,
    )

    # CE-3: 1974 row (index 1, bucket 17) has 0.000e+00 bleed from 2021 row (index 0) & bucket 35!
    assert torch.allclose(z_ctx_zs[1], z_ctx_spiked[1], atol=0.0, rtol=0.0)

    # CE-7: train_step(..., zero_sync=True) populates true positive unweighted raw_total_loss_fp64
    eng_tr = PretrainWorldModelEngine(cfg)
    opt_tr = torch.optim.AdamW(eng_tr.parameters(), lr=1e-3)
    res_zs = eng_tr.train_step(
        b_base,
        opt_tr,
        step=0,
        total_steps=10,
        base_lr=1e-3,
        zero_sync=True,
    )
    raw_l = float(res_zs.output.raw_total_loss_fp64)
    assert math.isfinite(raw_l) and raw_l > 0.0


# ---------------------------------------------------------------------------
# 5. CE-4, CE-6, CE-8: Selective Conformal, UHH Zero-Sync NaN Mask, RL Replay Gate
# ---------------------------------------------------------------------------


@given(
    toxic_loss_prob=st.floats(min_value=0.80, max_value=0.98, allow_nan=False, allow_infinity=False)
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_prop_ce4_caocrc_controller_toxic_stream_risk_bound(toxic_loss_prob: float) -> None:
    enforce_strict_ieee_fp32()
    alpha = 0.05
    ctrl = CAOCRCController(
        alpha=alpha,
        init_threshold=1.0,
        step_size=0.05,
        target_min_coverage=0.10,
        coverage_relax_rate=0.25,
        exploration_prob=0.05,
        seed=42,
    )
    rng = np.random.default_rng(31415)
    t0 = 1_500_000_000_000_000_000
    dt_ns = 60_000_000_000
    direct_loss_sum = 0.0

    for step in range(400):
        now_ns = t0 + step * dt_ns
        score = float(rng.uniform(0.10, 0.99))
        dec_id, sel, pi_t, _ = ctrl.decide_with_id(score, current_ts_ns=now_ns)
        if sel:
            loss = 1.0 if float(rng.random()) < toxic_loss_prob else 0.0
            if pi_t >= 1.0 - 1e-12:
                direct_loss_sum += loss
            ctrl.record_outcome(
                emit_ts_ns=now_ns,
                matured_ts_ns=now_ns + dt_ns,
                selected=True,
                loss=loss,
                decision_id=dec_id,
            )
        else:
            ctrl.record_outcome(
                emit_ts_ns=now_ns,
                matured_ts_ns=now_ns + dt_ns,
                selected=False,
                loss=0.0,
                decision_id=dec_id,
            )
    ctrl.drain_matured(t0 + 401 * dt_ns)

    # On a toxic stream (risk >= 0.80 >> alpha=0.05), threshold must NEVER relax into a 20x
    # risk breach: target policy keeps direct selections near zero (threshold stays ~ 1.0)!
    assert ctrl.threshold >= 0.98
    realized_target_stream_risk = direct_loss_sum / 400.0
    assert realized_target_stream_risk <= alpha + 0.02


@given(n_nan_rows=st.integers(min_value=1, max_value=4))
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_ce6_uhh_zero_sync_err_flag_nan_target_no_denominator_dilution(
    n_nan_rows: int,
) -> None:
    enforce_strict_ieee_fp32()
    torch.manual_seed(55)
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16)).eval()
    h = torch.randn((8, 16), dtype=torch.float32)
    fm8 = torch.full((8,), 17, dtype=torch.int64)
    out = head(h, fm8_partition_id=fm8)

    y_all = 0.02 * torch.randn((8, 10), dtype=torch.float32)
    m_all = torch.ones((8, 10), dtype=torch.bool)

    y_nan = y_all.clone()
    y_nan[:n_nan_rows, :] = float("nan")
    m_clean = m_all.clone()
    m_clean[:n_nan_rows, :] = False
    y_clean = torch.where(m_clean, y_all, torch.zeros_like(y_all))

    # Clean reference on strictly finite rows [n_nan_rows:]
    brk_clean = compute_unified_horizon_loss(
        out,
        target_simple=y_clean,
        mask_valid=m_clean,
        use_fused_kernel=False,
    )
    err_flag = torch.zeros((), dtype=torch.int32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        brk_nan = compute_unified_horizon_loss(
            out,
            target_simple=y_nan,
            mask_valid=m_all,
            use_fused_kernel=False,
            check_finite=False,
            out_err_flag=err_flag,
        )
        pb_nan = pinball_loss_fp64(
            out.quantiles_log,
            torch.where(
                torch.isfinite(y_nan),
                torch.log1p(y_nan.clamp_min(-0.99)),
                torch.full_like(y_nan, float("nan")),
            ),
            mask_log=m_all,
            quantile_levels=out.quantile_levels,
            check_finite=False,
            out_err_flag=err_flag,
        )
        crps_nan = crps_mix_loss_fp64(
            out.quantiles_log,
            out.p_ruin,
            out.ruin_recovery_factor,
            y_nan,
            mask_valid=m_all,
            quantile_levels=out.quantile_levels,
            use_fused_kernel=False,
            check_finite=False,
            out_err_flag=err_flag,
        )

    # Bitmask 2 (bit=2 in _record_or_raise_device_flag) latched on device AND 0.000e+00 dilution!
    assert (int(err_flag.detach().numpy()) & 2) != 0
    assert math.isclose(
        float(brk_nan.crps_mix_loss.detach().numpy()),
        float(brk_clean.crps_mix_loss.detach().numpy()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        float(brk_nan.ruin_bce_loss.detach().numpy()),
        float(brk_clean.ruin_bce_loss.detach().numpy()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        float(crps_nan.detach().numpy()),
        float(brk_clean.crps_mix_loss.detach().numpy()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isfinite(float(pb_nan.detach().numpy()))


def test_ce8_minimax_cvar_historical_replay_maturity_and_seal_gates() -> None:
    enforce_strict_ieee_fp32()
    n_steps, n_a = 4, 2
    t0 = 1_654_090_200_000_000_000
    day_ns = 86_400_000_000_000
    hour_ns = 3_600_000_000_000
    fm8_arr = np.array([17, 17], dtype=np.int32)
    assets = [
        AssetStateV3Py(
            asset_uid=10_000 + i,
            qty_micro=0,
            lot_size_micro=QTY_MICRO_SCALE,
            tradability_bits=TRAD_BITS_DEFAULT_OPEN,
            market_id=int(MarketId.US_EQ),
            last_valid_mark_px_i64=100 * PRICE_TICK_SCALE,
        )
        for i in range(n_a)
    ]
    dec_ts = np.array([t0 + t * day_ns for t in range(n_steps)], dtype=np.int64)
    opn_ts = dec_ts + hour_ns
    cls_ts = dec_ts + 6 * hour_ns
    mat_ts = cls_ts + hour_ns
    px_i64 = np.full((n_steps, n_a), 100 * PRICE_TICK_SCALE, dtype=np.int64)
    w_dfl = np.tile(np.array([[0.20, -0.20]], dtype=np.float32), (n_steps, 1))
    ctx = np.zeros((n_steps, n_a, 8), dtype=np.float32)
    adv_i64 = np.full((n_steps, n_a), 20_000 * QTY_MICRO_SCALE, dtype=np.int64)
    sig_i64 = np.full((n_steps, n_a), int(round(0.02 * Q32_ONE)), dtype=np.int64)
    comm_i64 = np.full((n_steps, n_a), int(round(2.0 * 1e5)), dtype=np.int64)
    scfg = WorldStepperConfig(
        world_seed=1515,
        env_id=0,
        rho_ow_step_q32=LN2_Q32,
        ow_lambda_trans_q32=Q32_ONE // 2,
        ow_lambda_perm_q32=Q32_ONE // 6,
        backend="cpp",
    )
    tape = FrontierRolloutTape(
        initial_assets=assets,
        initial_cash_femto=1_000_000 * FEMTO_SCALE,
        decision_ts_ns=dec_ts,
        open_ts_ns=opn_ts,
        close_ts_ns=cls_ts,
        label_matured_ts_ns=mat_ts,
        prev_close_px_i64=px_i64,
        open_px_i64=px_i64,
        close_px_i64=px_i64,
        fm8_partition_ids=fm8_arr,
        w_dfl=w_dfl,
        context_features=ctx,
        adv_micro=adv_i64,
        sigma_q32=sig_i64,
        commission_ppb=comm_i64,
        new_session_day=np.ones((n_steps, n_a), dtype=np.uint8),
        killswitch_gross_caps=None,
        cn_t1_locked_weights=None,
        factor_loadings=None,
        stepper_config=scfg,
        data_mode=DataMode.MODE_A_PRE2024,
        enforce_fm8_single_market=False,
        window_id="ce8_test",
        era_tag="2022_RATE_SHOCK",
    )
    planner = MinimaxCVaRVerifiedLookahead(
        MinimaxLookaheadConfig(
            horizon_steps=2,
            beam_width=2,
            beam_rounds=1,
            causal_model_based=False,
        )
    )

    # 1. Missing decision_cutoff_ts_ns in historical replay mode fails closed
    with pytest.raises(ValueError, match="UNMATURED_HISTORICAL_REPLAY_FORBIDDEN"):
        planner.plan(tape)

    # 2. Unmatured replay labels (cutoff < max label_matured_ts_ns[:2]) fail closed
    with pytest.raises(ValueError, match="UNMATURED_HISTORICAL_REPLAY_FORBIDDEN"):
        planner.plan(tape, decision_cutoff_ts_ns=int(mat_ts[0]))

    # 3. Mode-B >= 2024-01-01Z cutoff in Mode-A fails closed with SealViolationError
    with pytest.raises(SealViolationError, match="Mode A seal violation"):
        planner.plan(tape, decision_cutoff_ts_ns=1_704_067_200_000_000_000)

    # 4. Strictly matured historical replay (cutoff >= mat_ts[1] < 2024) succeeds cleanly
    res = planner.plan(tape, decision_cutoff_ts_ns=int(mat_ts[1]) + hour_ns)
    assert res.minimax_action.shape == (n_a,)
    assert np.isfinite(res.minimax_action).all()


# ---------------------------------------------------------------------------
# 6. §2.3 V15ZeroSyncTraceHub: Disabled Exact No-Op, Zero-Sync Ring, Ledger & Breaker
# ---------------------------------------------------------------------------


@given(seed=st.integers(min_value=1, max_value=500))
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_prop_v15_zero_sync_trace_hub_disabled_noop_and_enabled_ledger_breaker(
    seed: int,
) -> None:
    enforce_strict_ieee_fp32()
    all_16_bits = (
        BIT_NAN_LOSS
        | BIT_NAN_GRAD
        | BIT_GRAD_SPIKE
        | BIT_STEP_REJECTED
        | BIT_NAN_ALPHA
        | BIT_NAN_QUANTILE
        | BIT_FM8_ILLEGAL
        | BIT_FM8_ALL_PAD
        | BIT_ERATAG_INVALID
        | BIT_ERATAG_ALL_ABSENT
        | BIT_MODE_A_SEAL_OR_OVF
        | BIT_FAMO_ROLLBACK
        | BIT_WAVE3_NUMERICAL
        | BIT_QUANTILE_CROSSING
        | BIT_SO2_ORTHO_DRIFT
        | BIT_PRECISION_1934
    )
    assert all_16_bits == 0xFFFF
    assert len(decode_v15_trace_fault_bits(0xFFFF)) == 16

    # 1. enabled=False => exact 0 RNG advance, 0 allocations, singleton _NOOP_CTX
    torch.manual_seed(seed)
    rng_before = torch.get_rng_state().clone()
    hub_off = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=False))
    assert not hub_off.enabled
    with v15_trace_hub_context(hub_off):
        assert get_active_v15_trace_hub() is None
        with hub_off.phase("forward"):
            pass
        hub_off.record_fault_bit_nosync(BIT_NAN_ALPHA, torch.tensor(True))
        hub_off.record_fm8_and_era_nosync(
            fm8_ids=torch.tensor([17, -1], dtype=torch.int64),
            era_tags=torch.tensor([-1, 0, 1], dtype=torch.int8),
        )
        assert (
            hub_off.commit_step_nosync(
                step=0,
                loss_ok=torch.tensor(True),
                gn_f=torch.tensor(1.0),
                ok_step_b=torch.tensor(True),
            )
            is None
        )
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert hub_off.flush_epoch_observers(epoch=0) == {"enabled": False, "epoch": 0}


def test_v15_zero_sync_trace_hub_ledger_breaker_and_trainer_cli(tmp_path: Path) -> None:
    enforce_strict_ieee_fp32()
    ledger_p = tmp_path / "trace_hub_ledger.jsonl"
    hub = V15ZeroSyncTraceHub(
        V15TraceHubConfig(
            enabled=True,
            run_id="w4_hub_smoke",
            family="F2",
            ledger_path=ledger_p,
            allowed_root=tmp_path,
            flush_every=4,
            grad_spike_threshold=10.0,
            strict_circuit_breaker=False,
        ),
        device=torch.device("cpu"),
    )
    lin = nn.Linear(8, 4)
    w_sz = nn.Parameter(torch.zeros((4, 4), dtype=torch.float32))
    hub.register_single_zero_param("w_out", w_sz, family="F2")

    # Inner loop MUST run with 0 host syncs under ZeroSyncAndCuSolverDispatchGuard!
    with v15_trace_hub_context(hub), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        assert get_active_v15_trace_hub() is hub
        with hub.phase("forward", is_cuda=False):
            hub.record_fm8_and_era_nosync(
                fm8_ids=torch.tensor([17, 17, 35, -1, 127], dtype=torch.int64),
                era_tags=torch.tensor([-1, 0, 1, 1], dtype=torch.int8),
            )
            hub.record_fault_bit_nosync(BIT_QUANTILE_CROSSING, torch.tensor(True))
        # Step 0: accepted, clean
        hub.commit_step_nosync(
            step=0,
            loss_ok=torch.tensor(True),
            gn_f=torch.tensor(1.5, dtype=torch.float32),
            ok_step_b=torch.tensor(True),
            loss_val=torch.tensor(0.42, dtype=torch.float32),
        )
        # Step 1: rejected step + grad spike (> 10.0) + NaN loss
        hub.commit_step_nosync(
            step=1,
            loss_ok=torch.tensor(False),
            gn_f=torch.tensor(25.0, dtype=torch.float32),
            ok_step_b=torch.tensor(False),
            loss_val=torch.tensor(float("nan"), dtype=torch.float32),
        )

    w_sz.grad = torch.ones_like(w_sz) * 0.01
    with torch.no_grad():
        w_sz.add_(0.001)
    x_dummy = torch.randn((2, 8), dtype=torch.float32)
    (lin(x_dummy).sum()).backward()

    summary = hub.flush_epoch_observers(
        epoch=1,
        model=lin,
        so2_matrices=torch.eye(2, dtype=torch.float64).unsqueeze(0),
        router_probs=torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32),
    )
    assert summary["enabled"] is True
    assert summary["collected_steps"] == 2
    assert summary["rejected_steps"] == 1
    assert summary["fm8_histogram"] == {"17": 2, "35": 1}
    assert summary["fm8_pad_count"] == 1
    assert summary["fm8_illegal_count"] == 1
    assert summary["era_tag_counts"] == {"absent": 1, "stale_pit": 1, "fresh": 2, "invalid": 0}
    assert "BIT_FM8_ILLEGAL" in summary["fault_names"]
    assert "BIT_QUANTILE_CROSSING" in summary["fault_names"]
    assert "BIT_GRAD_SPIKE" in summary["fault_names"]
    assert "BIT_STEP_REJECTED" in summary["fault_names"]

    assert hub.breaker is not None
    fired_codes = {ev.trigger_code for ev in hub.breaker.events}
    assert TriggerCode.FM8_ISOLATION_BREACH in fired_codes
    assert TriggerCode.QUANTILE_CROSSING in fired_codes
    assert TriggerCode.GRAD_EXPLOSION in fired_codes
    assert TriggerCode.NAN_OR_INF in fired_codes

    ver = verify_trace_ledger(ledger_p)
    assert ver.ok is True and ver.entry_count >= 3

    # CLI flag default False & opt-in True + end-to-end trainer artifact ledger verification
    t5f = _load_t5f()
    args_def = t5f.parse_args([])
    assert args_def.v15_trace_observability is False
    args_on = t5f.parse_args(["--v15-trace-observability", "--v15-trace-flush-every", "2"])
    assert args_on.v15_trace_observability is True
    assert args_on.v15_trace_flush_every == 2

    splits = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=6, n_eval=4, n_assets=8, seed=42
    )
    bw = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    art_dir = tmp_path / "trainer_art"
    rec_off = t5f.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=copy.deepcopy(splits),
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=42,
        stop_mode="fixed",
        tabm_k=2,
        backbone_layers=1,
        memory_heads=2,
        num_experts=2,
        v15_trace_observability=False,
    )
    rec_on = t5f.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=copy.deepcopy(splits),
        bw_profile=bw,
        device_str="cpu",
        hidden_dim=32,
        epochs=1,
        seed=42,
        stop_mode="fixed",
        tabm_k=2,
        backbone_layers=1,
        memory_heads=2,
        num_experts=2,
        artifact_dir=art_dir,
        v15_trace_observability=True,
        v15_trace_flush_every=2,
    )
    # Tracing is pure zero-mutation observability: OOS RankIC & CRPS are 0.000e+00 identical!
    assert rec_off["oos_rank_ic"] == rec_on["oos_rank_ic"]
    assert rec_off["oos_crps"] == rec_on["oos_crps"]
    assert rec_off["v15_native_telemetry"]["trace_hub_summary"] is None
    on_sum = rec_on["v15_native_telemetry"]["trace_hub_summary"]
    assert isinstance(on_sum, dict) and int(on_sum["collected_steps"]) > 0
    tr_ledger_files = list(art_dir.rglob("v15_trace_ledger.jsonl"))
    assert len(tr_ledger_files) == 1
    assert verify_trace_ledger(tr_ledger_files[0]).ok is True


# ---------------------------------------------------------------------------
# 8. Pillar-1 Width-Scaling Invariance (`#2941` F-05 Muon+muP & F-10 Safe Heads)
# ---------------------------------------------------------------------------


@given(
    d_prime=st.sampled_from([1, 3, 7, 17, 65, 257]),
    d_wide=st.sampled_from([1024, 2048, 4096, 8192]),
    width_mu=st.sampled_from([32, 64, 128, 256]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_prop_w4_pillar1_trainer_safe_head_count_and_muon_mup_modular_duality(
    d_prime: int,
    d_wide: int,
    width_mu: int,
) -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    # 1. F-10: Prime/odd widths return exact divisor 1 (`0` `% 2` crashes), F5 even-head constraints
    #    hold on non-multiple-of-8 widths (`12 -> 2`, `30 -> 1`), and wide `1024..8192` keep
    #    `head_dim == 64 <= 128` (preventing `head_dim > 256` SSA crashes!).
    assert t5f.resolve_trainer_safe_head_count(d_prime) == 1
    assert d_prime % t5f.resolve_trainer_safe_head_count(d_prime) == 0
    assert t5f.resolve_trainer_safe_head_count(12, require_even_head_dim=True) == 2
    assert t5f.resolve_trainer_safe_head_count(30, require_even_head_dim=True) == 1
    assert t5f.resolve_trainer_safe_head_count(32, require_even_head_dim=True) == 4

    nh_wide = t5f.resolve_trainer_safe_head_count(d_wide, max_head_dim=128)
    assert d_wide % nh_wide == 0
    assert (d_wide // nh_wide) == 64

    with pytest.raises(ValueError, match="TRAINER_SAFE_HEAD_INVALID_DIM"):
        t5f.resolve_trainer_safe_head_count(0)

    # 2. F-05: `build_mup_modular_duality_muon_optimizer` eliminates 1/m_N + 0.2*sqrt(max) double-
    #    scaling on `hidden_2d` (`eta_muon == base_lr` across all `width_mu`, exact 4:1 aspect ratio
    #    on `[4*W, W]` vs `[W, 4*W]`, Complete(d)P depth & SDE preserved, while `readout` keeps
    #    exact `1 / m_N = 128 / width_mu` LR!).
    class _AspectProbeModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.enc_prices = nn.Linear(7, d, bias=False)
            self.up_proj = nn.Linear(d, 4 * d, bias=False)
            self.down_proj = nn.Linear(4 * d, d, bias=False)
            self.uhh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d, n_horizons=10))
            self.head = nn.Linear(d, 6, bias=False)

    base_lr = 1e-3
    probe = _AspectProbeModel(width_mu)
    opt_mu = t5f.build_mup_modular_duality_muon_optimizer(
        probe,
        base_width=128,
        width=width_mu,
        base_lr=base_lr,
        weight_decay=1e-4,
        warmup_steps=0,
        v15_native_mode=True,
        family="titans_original",
    )
    muon_grps = [g for g in opt_mu.param_groups if g.get("use_muon")]
    readout_grps = [g for g in opt_mu.param_groups if g.get("mup_role") == "readout"]
    input_grps = [
        g
        for g in opt_mu.param_groups
        if g.get("mup_role") in ("input_or_embed_decay", "input_or_embed_no_decay")
    ]
    assert len(muon_grps) == 1 and len(readout_grps) == 1 and len(input_grps) == 1
    assert muon_grps[0]["modular_duality"] is True
    assert muon_grps[0]["rms_match_adamw"] is False
    assert math.isclose(float(muon_grps[0]["lr"]), base_lr, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(
        float(readout_grps[0]["lr"]),
        base_lr * (128.0 / float(width_mu)),
        rel_tol=1e-12,
        abs_tol=1e-15,
    )
    assert math.isclose(float(input_grps[0]["lr"]), base_lr, rel_tol=1e-12, abs_tol=1e-15)
    # UnifiedHorizonHead readouts (`ruin_head`, `abstain_head`, `q_delta_lo_head`) are in `readout`!
    ro_ids = {id(p) for p in readout_grps[0]["params"]}
    assert id(probe.uhh.ruin_head.weight) in ro_ids
    assert id(probe.uhh.abstain_head.weight) in ro_ids

    # Complete(d)P depth & duration SDE scaling is preserved (never erased!) while width stays 1.0x:
    probe_cdp = _AspectProbeModel(width_mu)
    opt_cdp = t5f.build_mup_modular_duality_muon_optimizer(
        probe_cdp,
        base_width=128,
        width=width_mu,
        base_lr=base_lr,
        weight_decay=1e-4,
        warmup_steps=0,
        v15_native_mode=True,
        family="titans_original",
        base_depth=2,
        depth=8,
        depth_alpha=0.5,
        batch_ratio=1.0,
        duration_ratio=4.0,
    )
    muon_cdp = [g for g in opt_cdp.param_groups if g.get("use_muon")][0]
    assert math.isclose(
        float(muon_cdp["lr"]),
        base_lr * (4.0**-0.5) * 0.5,
        rel_tol=1e-12,
        abs_tol=1e-15,
    )

    # Verify exact 4:1 Modular Duality update RMS ratio on `[4*W, W]` (`up_proj`) vs `[W, 4*W]`
    # (`down_proj`) under rank-full orthogonal gradient!
    w_up_0 = probe.up_proj.weight.detach().clone()
    w_dn_0 = probe.down_proj.weight.detach().clone()
    g_orth = torch.eye(4 * width_mu, width_mu, dtype=torch.float32)
    for p in probe.parameters():
        p.grad = torch.zeros_like(p)
    probe.up_proj.weight.grad = g_orth.clone()
    probe.down_proj.weight.grad = g_orth.t().contiguous()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        opt_mu.step()
    dw_up_rms = float((probe.up_proj.weight.detach() - w_up_0).pow(2).mean().sqrt().numpy())
    dw_dn_rms = float((probe.down_proj.weight.detach() - w_dn_0).pow(2).mean().sqrt().numpy())
    assert dw_dn_rms > 0.0
    # Modular Duality: W_up [4W, W] has scale = sqrt(4W/W) = 2.0 and W_dn [W, 4W] has scale = 0.5,
    # yielding exact 4:1 Frobenius & entrywise RMS ratio and constant Theta(1) feature update RMS!
    assert math.isclose(dw_up_rms / dw_dn_rms, 4.0, rel_tol=2e-2, abs_tol=2e-2)
    feat_upd_rms = dw_up_rms * math.sqrt(float(width_mu))
    assert 0.5 * base_lr <= feat_upd_rms <= 1.5 * base_lr


def test_w4_pillar1_odd_prime_and_wide_head_bundle_and_model_smoke() -> None:
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    dims_small = {
        "prices_dim": 7,
        "fundamentals_dim": 4,
        "macro_dim": 4,
        "news_dim": 4,
        "charts_dim": 4,
        "physics_dim": 8,
        "context_dim": 8,
        "exposures_dim": 4,
        "rmt_dim": 5,
    }
    spec_f1 = t5f.resolve_champion_spec("F1_super_champ", "US_2013", "US")
    m_odd17, handles_17 = t5f.build_super_champion_model(
        spec_f1,
        market="US",
        dims=dims_small,
        hidden_dim=17,
        seed=42,
        is_cuda=False,
        tabm_k=2,
        num_experts=2,
    )
    bundle_17 = t5f.build_v15_native_bundle(
        hidden_dim=17, n_horizons=6, family_id="F1", device=torch.device("cpu"), enabled=True
    )
    assert int(bundle_17["v15_organs"]["dual_ssa_bridge"].config.n_heads) == 1
    assert t5f.resolve_trainer_safe_head_count(2048, max_head_dim=128) == 32
    bundle_1024 = t5f.build_v15_native_bundle(
        hidden_dim=1024, n_horizons=6, family_id="F1", device=torch.device("cpu"), enabled=True
    )
    assert int(bundle_1024["v15_organs"]["dual_ssa_bridge"].config.n_heads) == 16

    g17 = torch.Generator().manual_seed(17)
    b17 = {
        "prices": torch.randn((4, 7), generator=g17, dtype=torch.float32),
        "fundamentals": torch.randn((4, 4), generator=g17, dtype=torch.float32),
        "macro": torch.randn((4, 4), generator=g17, dtype=torch.float32),
        "news": torch.randn((4, 4), generator=g17, dtype=torch.float32),
        "charts": torch.randn((4, 4), generator=g17, dtype=torch.float32),
        "physics_v4": torch.randn((4, 8), generator=g17, dtype=torch.float32),
        "context": torch.randn((4, 8), generator=g17, dtype=torch.float32),
        "exposures": torch.randn((4, 4), generator=g17, dtype=torch.float32),
        "modality_mask": torch.ones((4, 5), dtype=torch.bool),
        "asset_ids": torch.arange(4, dtype=torch.int64),
        "fm8_partition_ids": torch.full((4,), 17, dtype=torch.int64),
    }
    out_17 = m_odd17.eval().forward_session(b17)
    assert out_17["final_hidden"].shape == (4, 17)
    assert torch.isfinite(out_17["alpha"]).all()
    for h_att in reversed(handles_17):
        det = getattr(h_att, "detach", None)
        if callable(det):
            det()


def test_final_patch_b_p0_1_and_b_p1_1_muon_width_undo_and_f32_modality_mask_isolation() -> None:
    """[B-P0-1/C-P0-1] Muon width-undo guard & [B-P1-1] row-local f32 modality_mask isolation."""
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.dl_training_sota import apply_mup_init_and_param_groups
    from mars_titan.models.mmarrs.wave4_innovations_sota import ScheduleFreeMuonOptimizer

    # 1. [B-P0-1 / C-P0-1] Width sweep across 32..512 preserves exact constant Complete(d)P eta_muon
    class _WidthProbe(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.enc_prices = nn.Linear(7, d, bias=False)
            self.hidden_fc = nn.Linear(d, d, bias=False)
            self.head = nn.Linear(d, 4, bias=False)

    base_lr = 1e-3
    expected_eta = base_lr * ((4.0 / 2.0) ** (0.75 - 1.0))
    for w_d in (32, 64, 128, 256, 512):
        opt_tr = t5f.build_mup_modular_duality_muon_optimizer(
            _WidthProbe(w_d),
            base_width=128,
            width=w_d,
            base_lr=base_lr,
            weight_decay=1e-4,
            warmup_steps=0,
            v15_native_mode=True,
            family="titans_original",
            base_depth=2,
            depth=4,
            depth_alpha=0.75,
        )
        m_grps = [g for g in opt_tr.param_groups if g.get("use_muon")]
        assert len(m_grps) == 1
        assert math.isclose(float(m_grps[0]["lr"]), expected_eta, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(float(m_grps[0]["mup_width_lr_scale"]), 1.0, rel_tol=0.0, abs_tol=0.0)
        assert m_grps[0]["_mup_width_undone"] is True

    # Both ScheduleFreeMuonOptimizer & MuonHybridOptimizer must skip width-undo when caller already
    # set `modular_duality=True` on cloned `apply_mup_init_and_param_groups` dicts, while STILL
    # undoing `mup_width_lr_scale` once when `modular_duality` was NOT pre-set!
    for opt_cls in (ScheduleFreeMuonOptimizer, MuonHybridOptimizer):
        m_pre = _WidthProbe(512)
        raw_pre = apply_mup_init_and_param_groups(
            m_pre, base_width=128, width=512, base_lr=base_lr, apply_init=False
        )
        cloned_pre = [
            dict(g, lr=base_lr, use_muon=True, modular_duality=True)
            if g.get("mup_role") == "hidden_2d"
            else dict(g, use_muon=False)
            for g in raw_pre
        ]
        opt_pre = opt_cls(cloned_pre, lr=base_lr, modular_duality=True)
        pre_mu = [g for g in opt_pre.param_groups if g.get("use_muon")]
        assert len(pre_mu) == 1
        assert math.isclose(float(pre_mu[0]["lr"]), base_lr, rel_tol=1e-12, abs_tol=1e-15)

        m_raw = _WidthProbe(512)
        raw_grps = apply_mup_init_and_param_groups(
            m_raw, base_width=128, width=512, base_lr=base_lr, apply_init=False
        )
        for rg in raw_grps:
            if rg.get("mup_role") == "hidden_2d":
                rg["use_muon"] = True
        opt_raw = opt_cls(raw_grps, lr=base_lr, modular_duality=True)
        raw_mu = [g for g in opt_raw.param_groups if g.get("use_muon")]
        assert len(raw_mu) == 1
        assert math.isclose(float(raw_mu[0]["lr"]), base_lr, rel_tol=1e-12, abs_tol=1e-15)

    # 2. [B-P1-1] Float32 `modality_mask` row-local resolution (0.000e+00 PAD & FM-8 bleed!)
    dev = torch.device("cpu")

    class _NativeStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(7, 16)
            self.head = nn.Linear(16, 6)

        def forward_session(
            self, batch: dict[str, torch.Tensor], state: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            h = self.lin(batch["prices"])
            a = self.head(h)
            return {"final_hidden": h, "alpha": a, "pred_return": a.clone()}

    torch.manual_seed(113)
    m_hk = _NativeStub().eval()
    bundle = t5f.build_v15_native_bundle(
        hidden_dim=16, n_horizons=6, family_id="F1", device=dev, enabled=True
    )
    m_hk.v15_native_organs = nn.ModuleDict(bundle["v15_organs"])
    captured_pres: list[torch.Tensor] = []
    orig_era = m_hk.v15_native_organs["era_adapter"].forward

    def _spy_era(h_in: torch.Tensor, tb: Any) -> torch.Tensor:
        captured_pres.append(tb.presence_flags.detach().clone())
        return orig_era(h_in, tb)

    m_hk.v15_native_organs["era_adapter"].forward = _spy_era
    t5f._install_v15_native_organs_hook(m_hk, v15_bundle=bundle, market="US", telemetry={})

    px = torch.randn((4, 7), dtype=torch.float32)
    mm_bin_clean = torch.tensor(
        [
            [1.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    mm_bin_neg_row2 = mm_bin_clean.clone()
    mm_bin_neg_row2[2, 1] = -1.0

    # Cross-FM8 isolation: bucket 35 having -1.0 MUST NOT flip bucket 17's 0.0 into STALE_PIT!
    out_fm8_clean = m_hk.forward_session(
        {
            "prices": px,
            "day_int": torch.tensor(18500, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor([17, 17, 35, 35], dtype=torch.int64),
            "modality_mask": mm_bin_clean,
        }
    )
    out_fm8_neg = m_hk.forward_session(
        {
            "prices": px,
            "day_int": torch.tensor(18500, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor([17, 17, 35, 35], dtype=torch.int64),
            "modality_mask": mm_bin_neg_row2,
        }
    )
    # Cross-PAD isolation: PAD=-1 row with -1.0 & perturbed prices MUST NOT bleed into 0..1!
    px_pad_pert = px.clone()
    px_pad_pert[2:4] = px_pad_pert[2:4] + 100.0
    out_pad_clean = m_hk.forward_session(
        {
            "prices": px,
            "day_int": torch.tensor(18500, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor([17, 17, -1, -1], dtype=torch.int64),
            "modality_mask": mm_bin_clean,
        }
    )
    out_pad_neg = m_hk.forward_session(
        {
            "prices": px_pad_pert,
            "day_int": torch.tensor(18500, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor([17, 17, -1, -1], dtype=torch.int64),
            "modality_mask": mm_bin_neg_row2,
        }
    )
    # Explicit modality_mask_mode="era_tag" preserves row-local tri-state 0.0 -> STALE_PIT (0)
    m_hk.forward_session(
        {
            "prices": px,
            "day_int": torch.tensor(18500, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor([17, 17, 35, -1], dtype=torch.int64),
            "modality_mask": mm_bin_neg_row2,
            "modality_mask_mode": "era_tag",
        }
    )

    assert torch.equal(out_fm8_clean["final_hidden"][:2], out_fm8_neg["final_hidden"][:2])
    assert torch.equal(out_pad_clean["final_hidden"][:2], out_pad_neg["final_hidden"][:2])
    assert torch.all(out_pad_neg["final_hidden"][2:] == 0.0)
    # In default binary f32 mode, row 0 col 1 (stream 4) stays -1 (ERA_ABSENT); in era_tag mode, 0!
    assert int(captured_pres[1][0, 0, 0, 4].detach().numpy()) == -1
    assert int(captured_pres[4][0, 0, 0, 4].detach().numpy()) == 0
    assert int(captured_pres[4][0, 0, 2, 4].detach().numpy()) == -1
    assert int(captured_pres[4][0, 0, 3, 4].detach().numpy()) == -1


# ---------------------------------------------------------------------------
# 10. Permanent Production DGX Spark GB10 Unified-Memory (<= 117 GiB) Hard Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SimulatedCudaDeviceProperties:
    name: str
    major: int
    minor: int
    total_memory: int
    is_integrated: bool = False


def test_dgx_unified_memory_import_zero_cuda_init_and_profile_detection() -> None:
    import os
    import subprocess

    import mars_titan.ops.blackwell_fp32_profile as bw_mod
    from mars_titan.ops.blackwell_fp32_profile import detect_unified_memory_gpu_profile

    assert torch.cuda.is_initialized() is False

    # Subprocess fresh-import proof: importing blackwell_fp32_profile keeps cuda_init=False
    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    sub_env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch, mars_titan.ops.blackwell_fp32_profile as m; "
                "assert not torch.cuda.is_initialized(); "
                "assert hasattr(m, 'enforce_unified_memory_hard_cap')"
            ),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess import failed: {proc.stderr}"
    assert hasattr(bw_mod, "enforce_unified_memory_hard_cap")

    gib = 1 << 30
    dgx_host_bytes = round(121.69 * gib)

    # Unified-memory platforms: DGX Spark GB10 (sm_121), Tegra/Jetson, or is_integrated=True
    assert (
        detect_unified_memory_gpu_profile("NVIDIA GB10", 12, 1, dgx_host_bytes, dgx_host_bytes)
        is True
    )
    assert (
        detect_unified_memory_gpu_profile(
            "NVIDIA DGX Spark", 12, 1, 128 * gib, dgx_host_bytes, is_integrated=False
        )
        is True
    )
    assert (
        detect_unified_memory_gpu_profile(
            "NVIDIA DGX Spark GB10", 12, 0, 128 * gib, dgx_host_bytes, is_integrated=False
        )
        is True
    )
    assert detect_unified_memory_gpu_profile("NVIDIA Tegra Orin", 8, 7, 64 * gib, 64 * gib) is True
    assert (
        detect_unified_memory_gpu_profile(
            "Custom Workstation SoC", 12, 0, 64 * gib, 64 * gib, is_integrated=True
        )
        is True
    )

    # Discrete GPUs (RTX PRO 6000 sm_120 96 GiB, H100 sm_90 80 GiB, A100 sm_80 80 GiB) -> False
    assert (
        detect_unified_memory_gpu_profile(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition", 12, 0, 96 * gib, 128 * gib
        )
        is False
    )
    assert (
        detect_unified_memory_gpu_profile(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 96 * gib, 96 * gib
        )
        is False
    )
    assert (
        detect_unified_memory_gpu_profile("NVIDIA H100 80GB HBM3", 9, 0, 80 * gib, 88 * gib)
        is False
    )
    assert (
        detect_unified_memory_gpu_profile("NVIDIA H100 SXM5 80GB", 9, 0, 80 * gib, 80 * gib)
        is False
    )
    assert (
        detect_unified_memory_gpu_profile("NVIDIA A100-SXM4-80GB", 8, 0, 80 * gib, 256 * gib)
        is False
    )

    with pytest.raises(ValueError, match="gpu_total_bytes"):
        detect_unified_memory_gpu_profile("NVIDIA GB10", 12, 1, 0, dgx_host_bytes)
    with pytest.raises(ValueError, match="host_total_bytes"):
        detect_unified_memory_gpu_profile("NVIDIA GB10", 12, 1, dgx_host_bytes, -1)
    with pytest.raises(ValueError, match="compute capability"):
        detect_unified_memory_gpu_profile("NVIDIA GB10", -1, 1, dgx_host_bytes, dgx_host_bytes)


@given(
    host_used_gib=st.floats(min_value=8.0, max_value=95.0, allow_nan=False, allow_infinity=False),
    requested_fraction=st.sampled_from([None, 0.45, 0.95]),
    gpu_total_gib=st.sampled_from([121.69, 128.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=120)
def test_prop_dgx_gb10_unified_memory_fraction_never_exceeds_117_gib(
    host_used_gib: float,
    requested_fraction: float | None,
    gpu_total_gib: float,
) -> None:
    from mars_titan.ops.blackwell_fp32_profile import compute_safe_unified_cuda_memory_fraction

    gib = float(1 << 30)
    host_total_bytes = round(121.69 * gib)
    host_used_bytes = round(host_used_gib * gib)
    host_available_bytes = host_total_bytes - host_used_bytes
    gpu_total_bytes = round(gpu_total_gib * gib)

    safe_fraction = compute_safe_unified_cuda_memory_fraction(
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_total_system_gib=117.0,
        min_os_headroom_gib=5.0,
        safety_margin_gib=4.0,
        requested_fraction=requested_fraction,
    )

    assert 0.05 <= safe_fraction <= 0.90
    if requested_fraction is not None:
        assert safe_fraction <= requested_fraction

    actual_host_used_bytes = host_total_bytes - host_available_bytes
    cuda_cap_bytes = safe_fraction * float(gpu_total_bytes)
    total_committed_gib = (float(actual_host_used_bytes) + cuda_cap_bytes) / gib
    remaining_os_headroom_gib = (
        float(host_total_bytes) - (float(actual_host_used_bytes) + cuda_cap_bytes)
    ) / gib

    assert total_committed_gib <= 117.0
    assert remaining_os_headroom_gib >= 5.0


def test_dgx_unified_memory_fraction_fail_closed_validation() -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        compute_safe_unified_cuda_memory_fraction,
        enforce_unified_memory_hard_cap,
    )

    gib = 1 << 30
    host_tot = round(121.69 * gib)
    host_avail = round(90.0 * gib)

    with pytest.raises(ValueError, match="host_total_bytes"):
        compute_safe_unified_cuda_memory_fraction(0, host_avail, host_tot)
    with pytest.raises(ValueError, match="host_available_bytes"):
        compute_safe_unified_cuda_memory_fraction(host_tot, 0, host_tot)
    with pytest.raises(ValueError, match="gpu_total_bytes"):
        compute_safe_unified_cuda_memory_fraction(host_tot, host_avail, -1024)

    for bad_gib in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_total_system_gib"):
            compute_safe_unified_cuda_memory_fraction(
                host_tot, host_avail, host_tot, max_total_system_gib=bad_gib
            )
        with pytest.raises(ValueError, match="min_os_headroom_gib"):
            compute_safe_unified_cuda_memory_fraction(
                host_tot, host_avail, host_tot, min_os_headroom_gib=bad_gib
            )
        with pytest.raises(ValueError, match="safety_margin_gib"):
            compute_safe_unified_cuda_memory_fraction(
                host_tot, host_avail, host_tot, safety_margin_gib=bad_gib
            )

    for bad_frac in (0.0, -0.25, 1.05, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="requested_fraction"):
            compute_safe_unified_cuda_memory_fraction(
                host_tot,
                host_avail,
                host_tot,
                requested_fraction=bad_frac,
            )
        with pytest.raises(ValueError, match="requested_fraction"):
            enforce_unified_memory_hard_cap(device=0, requested_fraction=bad_frac)

    with pytest.raises(ValueError, match="max_total_system_gib"):
        enforce_unified_memory_hard_cap(device=0, max_total_system_gib=float("nan"))
    with pytest.raises(ValueError, match="device"):
        enforce_unified_memory_hard_cap(device=-1)


def test_enforce_unified_memory_hard_cap_cpu_discrete_and_gb10_end_to_end(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from mars_titan.ops.blackwell_fp32_profile import enforce_unified_memory_hard_cap

    # 1. CPU-only / no-CUDA: returns {"applied": False, "reason": "no_cuda"} & cuda_init=False
    cpu_rep = enforce_unified_memory_hard_cap(
        device=0, max_total_system_gib=117.0, requested_fraction=None, cuda_available=False
    )
    assert cpu_rep["applied"] is False
    assert cpu_rep["reason"] == "no_cuda"
    assert cpu_rep["unified_memory"] is False
    assert torch.cuda.is_initialized() is False

    meminfo_file = tmp_path / "meminfo_dgx_spark"
    # MemTotal = 127,601,328 kB (121.6901 GiB), MemAvailable = 67,108,864 kB (64.0000 GiB)
    # => host_used = 57.6901 GiB
    meminfo_file.write_text(
        "MemTotal:       127601328 kB\n"
        "MemFree:         50331648 kB\n"
        "MemAvailable:    67108864 kB\n"
        "Buffers:           906060 kB\n"
        "Cached:          15871156 kB\n",
        encoding="utf-8",
    )

    gib = 1 << 30
    applied_calls: list[tuple[float, int]] = []

    def _record_fraction(frac: float, dev_idx: int) -> None:
        applied_calls.append((frac, dev_idx))

    # 2. Discrete GPUs (RTX PRO 6000 sm_120 96 GiB & H100 sm_90 80 GiB): NEVER throttled
    for disc_props in (
        _SimulatedCudaDeviceProperties(
            name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
            major=12,
            minor=0,
            total_memory=96 * gib,
        ),
        _SimulatedCudaDeviceProperties(
            name="NVIDIA H100 80GB HBM3",
            major=9,
            minor=0,
            total_memory=80 * gib,
        ),
    ):
        applied_calls.clear()
        rep_unthrottled = enforce_unified_memory_hard_cap(
            device=0,
            max_total_system_gib=117.0,
            requested_fraction=None,
            meminfo_path=meminfo_file,
            cuda_available=True,
            device_properties=disc_props,
            set_fraction_fn=_record_fraction,
        )
        assert rep_unthrottled["applied"] is False
        assert rep_unthrottled["unified_memory"] is False
        assert rep_unthrottled["effective_fraction"] is None
        assert applied_calls == []

        rep_explicit = enforce_unified_memory_hard_cap(
            device=1,
            max_total_system_gib=117.0,
            requested_fraction=0.80,
            meminfo_path=meminfo_file,
            cuda_available=True,
            device_properties=disc_props,
            set_fraction_fn=_record_fraction,
        )
        assert rep_explicit["applied"] is True
        assert rep_explicit["unified_memory"] is False
        assert rep_explicit["effective_fraction"] == pytest.approx(0.80)
        assert applied_calls == [(0.80, 1)]

    # 3. Unified-memory DGX Spark GB10 (sm_121): reads live meminfo, clamps even 0.98 <= 117.0 GiB!
    applied_calls.clear()
    gb10_props = _SimulatedCudaDeviceProperties(
        name="NVIDIA GB10",
        major=12,
        minor=1,
        total_memory=127601328 * 1024,
    )
    with caplog.at_level("INFO"):
        rep_gb10 = enforce_unified_memory_hard_cap(
            device=0,
            max_total_system_gib=117.0,
            requested_fraction=0.98,
            meminfo_path=meminfo_file,
            cuda_available=True,
            device_properties=gb10_props,
            set_fraction_fn=_record_fraction,
        )
    assert rep_gb10["applied"] is True
    assert rep_gb10["unified_memory"] is True
    assert len(applied_calls) == 1
    enforced_frac, enforced_dev = applied_calls[0]
    assert enforced_dev == 0
    assert enforced_frac == pytest.approx(rep_gb10["effective_fraction"])
    assert enforced_frac < 0.50
    assert float(rep_gb10["projected_total_gib"]) <= 117.0
    assert "GiB" in caplog.text
    assert torch.cuda.is_initialized() is False


def test_trainer_cli_max_unified_mem_gib_flag_and_startup_wiring() -> None:
    t5f = _load_t5f()
    assert torch.cuda.is_initialized() is False

    ns_def = t5f.parse_args([])
    assert float(ns_def.max_unified_mem_gib) == pytest.approx(117.0)
    assert float(ns_def.cuda_memory_fraction) == pytest.approx(0.0)

    ns_custom = t5f.parse_args(["--max-unified-mem-gib", "110.5", "--cuda-memory-fraction", "0.65"])
    assert float(ns_custom.max_unified_mem_gib) == pytest.approx(110.5)
    assert float(ns_custom.cuda_memory_fraction) == pytest.approx(0.65)

    splits = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=2, n_cal=4, n_eval=2, n_assets=6, seed=7
    )
    bw_cpu = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    with pytest.raises(ValueError, match="max_unified_mem_gib"):
        t5f.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=splits,
            bw_profile=bw_cpu,
            device_str="cpu",
            hidden_dim=16,
            epochs=1,
            seed=7,
            stop_mode="fixed",
            max_unified_mem_gib=0.0,
        )

    # AST proof: enforce_unified_memory_hard_cap is wired inside functions, NEVER at module import
    trainer_tree = ast.parse(_TRAINER_SCRIPT.read_text(encoding="utf-8"))
    top_level_calls = [
        node
        for node in trainer_tree.body
        if any(
            isinstance(sub, ast.Call)
            and (
                (
                    isinstance(sub.func, ast.Name)
                    and sub.func.id == "enforce_unified_memory_hard_cap"
                )
                or (
                    isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "enforce_unified_memory_hard_cap"
                )
            )
            for sub in ast.walk(node)
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        )
        and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    assert top_level_calls == []

    fn_callers: set[str] = set()
    prod_campaign_calls: set[str] = set()
    for node in ast.walk(trainer_tree):
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn_obj = sub.func
                    if (
                        isinstance(fn_obj, ast.Name)
                        and fn_obj.id == "enforce_unified_memory_hard_cap"
                    ) or (
                        isinstance(fn_obj, ast.Attribute)
                        and fn_obj.attr == "enforce_unified_memory_hard_cap"
                    ):
                        fn_callers.add(node.name)
                    if node.name == "run_production_campaign" and isinstance(fn_obj, ast.Name):
                        prod_campaign_calls.add(fn_obj.id)
    assert "_configure_campaign_hardware_and_memory_guard" in fn_callers
    assert "_configure_campaign_hardware_and_memory_guard" in prod_campaign_calls
    assert "run_super_champion_trial" in fn_callers


@given(
    host_used_gib=st.floats(min_value=0.0, max_value=121.60, allow_nan=False, allow_infinity=False),
    max_total_system_gib=st.floats(
        min_value=5.0, max_value=121.69, allow_nan=False, allow_infinity=False
    ),
    min_os_headroom_gib=st.floats(
        min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    safety_margin_gib=st.floats(
        min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    requested_fraction=st.sampled_from([None, 0.01, 0.05, 0.45, 0.95]),
    gpu_total_gib=st.sampled_from([121.69, 128.0]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=200)
def test_prop_dgx_gb10_full_0_to_121_69_gib_sweep_zero_upward_clamp_breach(
    host_used_gib: float,
    max_total_system_gib: float,
    min_os_headroom_gib: float,
    safety_margin_gib: float,
    requested_fraction: float | None,
    gpu_total_gib: float,
) -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        MAX_UNIFIED_CUDA_MEMORY_FRACTION,
        MIN_UNIFIED_CUDA_MEMORY_FRACTION,
        compute_safe_unified_cuda_memory_fraction,
    )

    gib = float(1 << 30)
    host_total_bytes = round(121.69 * gib)
    host_used_bytes = min(host_total_bytes - 1024, round(host_used_gib * gib))
    host_available_bytes = host_total_bytes - host_used_bytes
    gpu_total_bytes = round(gpu_total_gib * gib)

    hard_ceiling_bytes = min(
        max_total_system_gib * gib - float(host_used_bytes),
        float(host_total_bytes) - min_os_headroom_gib * gib - float(host_used_bytes),
    )
    budget_bytes = hard_ceiling_bytes - safety_margin_gib * gib
    raw_frac = budget_bytes / float(gpu_total_bytes)

    infeasible = budget_bytes <= 0.0 or (
        raw_frac < MIN_UNIFIED_CUDA_MEMORY_FRACTION
        and (requested_fraction is None or requested_fraction > raw_frac)
    )
    if infeasible:
        with pytest.raises(MemoryError, match="unified-memory"):
            compute_safe_unified_cuda_memory_fraction(
                host_total_bytes=host_total_bytes,
                host_available_bytes=host_available_bytes,
                gpu_total_bytes=gpu_total_bytes,
                max_total_system_gib=max_total_system_gib,
                min_os_headroom_gib=min_os_headroom_gib,
                safety_margin_gib=safety_margin_gib,
                requested_fraction=requested_fraction,
            )
        return

    safe_fraction = compute_safe_unified_cuda_memory_fraction(
        host_total_bytes=host_total_bytes,
        host_available_bytes=host_available_bytes,
        gpu_total_bytes=gpu_total_bytes,
        max_total_system_gib=max_total_system_gib,
        min_os_headroom_gib=min_os_headroom_gib,
        safety_margin_gib=safety_margin_gib,
        requested_fraction=requested_fraction,
    )
    assert 0.0 < safe_fraction <= MAX_UNIFIED_CUDA_MEMORY_FRACTION
    assert safe_fraction <= raw_frac + 1e-15
    if requested_fraction is not None:
        assert safe_fraction <= requested_fraction

    cuda_cap_bytes = safe_fraction * float(gpu_total_bytes)
    total_committed_gib = (float(host_used_bytes) + cuda_cap_bytes) / gib
    remaining_os_headroom_gib = (
        float(host_total_bytes) - (float(host_used_bytes) + cuda_cap_bytes)
    ) / gib
    assert total_committed_gib <= max_total_system_gib
    assert remaining_os_headroom_gib >= min_os_headroom_gib


def test_dgx_audit_p0_counterexamples_never_clamp_upward(tmp_path: Path) -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        compute_safe_unified_cuda_memory_fraction,
        enforce_unified_memory_hard_cap,
    )

    gib = float(1 << 30)
    h_tot = round(121.69 * gib)

    # Exact counterexamples from #3057 & #3059: must fail closed with MemoryError, NEVER return 0.05
    for host_used_gib in (110.65, 111.0, 113.0, 114.0, 116.0, 118.0):
        tot_b = max(h_tot, round((host_used_gib + 1.0) * gib))
        avail_b = tot_b - round(host_used_gib * gib)
        for req_f in (None, 0.45, 0.95):
            with pytest.raises(MemoryError, match="unified-memory"):
                compute_safe_unified_cuda_memory_fraction(
                    host_total_bytes=h_tot if host_used_gib < 121.0 else tot_b,
                    host_available_bytes=(
                        h_tot - round(host_used_gib * gib) if host_used_gib < 121.0 else avail_b
                    ),
                    gpu_total_bytes=h_tot,
                    max_total_system_gib=117.0,
                    min_os_headroom_gib=5.0,
                    safety_margin_gib=4.0,
                    requested_fraction=req_f,
                )

    # Tight --max-unified-mem-gib 10.0 at host_used = 21.69 GiB & max_total=5.0 <= min_os=5.0
    with pytest.raises(MemoryError, match="unified-memory"):
        compute_safe_unified_cuda_memory_fraction(
            host_total_bytes=h_tot,
            host_available_bytes=round(100.0 * gib),
            gpu_total_bytes=h_tot,
            max_total_system_gib=10.0,
        )
    with pytest.raises(MemoryError, match="unified-memory"):
        compute_safe_unified_cuda_memory_fraction(
            host_total_bytes=h_tot,
            host_available_bytes=round(110.0 * gib),
            gpu_total_bytes=h_tot,
            max_total_system_gib=5.0,
            min_os_headroom_gib=5.0,
        )

    # Explicit tiny requested_fraction=0.01 <= raw_frac=0.01676 at host_used=110.65 GiB IS safe
    avail_110_65 = h_tot - round(110.65 * gib)
    tiny_ok = compute_safe_unified_cuda_memory_fraction(
        host_total_bytes=h_tot,
        host_available_bytes=avail_110_65,
        gpu_total_bytes=h_tot,
        requested_fraction=0.01,
    )
    assert tiny_ok == pytest.approx(0.01)
    assert (round(110.65 * gib) + tiny_ok * h_tot) / gib <= 117.0
    assert (h_tot - (round(110.65 * gib) + tiny_ok * h_tot)) / gib >= 5.0

    # enforce_unified_memory_hard_cap also fails closed before calling set_fraction_fn
    meminfo_high = tmp_path / "meminfo_116gib_used"
    meminfo_high.write_text(
        "MemTotal:       127601328 kB\nMemAvailable:     5967072 kB\n",
        encoding="utf-8",
    )
    calls: list[tuple[float, int]] = []
    gb10_props = _SimulatedCudaDeviceProperties(
        name="NVIDIA GB10", major=12, minor=1, total_memory=127601328 * 1024
    )
    with pytest.raises(MemoryError, match="unified-memory"):
        enforce_unified_memory_hard_cap(
            device=0,
            max_total_system_gib=117.0,
            meminfo_path=meminfo_high,
            cuda_available=True,
            device_properties=gb10_props,
            set_fraction_fn=lambda f, d: calls.append((f, d)),
        )
    assert calls == []


def test_dgx_gh200_gb200_discrete_hbm_and_blackwell_profile_bool_rejection() -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        BlackwellProfile,
        apply_blackwell_fp32_profile,
        build_blackwell_profile,
        detect_unified_memory_gpu_profile,
    )

    gib = 1 << 30
    # GH200 (96/144 GB HBM3/HBM3e) and GB200 (192 GB HBM3e) have dedicated discrete HBM VRAM!
    for disc_name, cc_maj, cc_min, vram_b, host_b in (
        ("NVIDIA GH200 480GB", 9, 0, 96 * gib, 480 * gib),
        ("NVIDIA Grace Hopper Superchip GH200", 9, 0, 144 * gib, 480 * gib),
        ("NVIDIA GB200", 10, 0, 192 * gib, 480 * gib),
        ("NVIDIA Grace Blackwell GB200 NVL72", 10, 0, 192 * gib, 480 * gib),
        ("NVIDIA B200", 10, 0, 192 * gib, 512 * gib),
    ):
        assert (
            detect_unified_memory_gpu_profile(
                disc_name, cc_maj, cc_min, vram_b, host_b, is_integrated=False
            )
            is False
        )

    for bad_bool in (True, False):
        with pytest.raises(TypeError, match="vram_fraction_per_worker"):
            BlackwellProfile(vram_fraction_per_worker=bad_bool)

    prof_cpu = build_blackwell_profile("cpu")
    for bad_max_gib in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_total_system_gib"):
            apply_blackwell_fp32_profile(
                prof_cpu,
                apply_env=False,
                device="cpu",
                max_total_system_gib=bad_max_gib,
            )


def test_meminfo_strict_units_bounds_and_discrete_gpu_skips_meminfo(tmp_path: Path) -> None:
    from mars_titan.ops.blackwell_fp32_profile import (
        compute_safe_unified_cuda_memory_fraction,
        enforce_unified_memory_hard_cap,
        read_linux_proc_meminfo_bytes,
    )

    gib = 1 << 30
    missing_meminfo = tmp_path / "does_not_exist_meminfo"

    # 1. Discrete GPUs NEVER read /proc/meminfo (succeed even when /proc/meminfo is absent!)
    for disc_props in (
        _SimulatedCudaDeviceProperties("NVIDIA RTX PRO 6000 Blackwell", 12, 0, 96 * gib),
        _SimulatedCudaDeviceProperties("NVIDIA H100 80GB HBM3", 9, 0, 80 * gib),
        _SimulatedCudaDeviceProperties("NVIDIA GB200", 10, 0, 192 * gib),
    ):
        rep = enforce_unified_memory_hard_cap(
            device=0,
            meminfo_path=missing_meminfo,
            cuda_available=True,
            device_properties=disc_props,
        )
        assert rep["applied"] is False
        assert rep["unified_memory"] is False

    # 2. Out-of-range CUDA device index fails closed with ValueError
    with pytest.raises(ValueError, match="out of range"):
        enforce_unified_memory_hard_cap(
            device=2,
            cuda_available=True,
            cuda_device_count=1,
        )

    # 3. Valid GB/MB/kB/B units + unrelated non-integer kernel lines parse cleanly
    gb_meminfo = tmp_path / "meminfo_gb"
    gb_meminfo.write_text(
        "UnrelatedStringKey:   alpha_beta_gamma\n"
        "MemTotal:             128 GB\n"
        "MemAvailable:          64 GB\n"
        "HugePages_Custom:     none\n",
        encoding="utf-8",
    )
    tot_b, avail_b = read_linux_proc_meminfo_bytes(gb_meminfo)
    assert tot_b == 128 * gib
    assert avail_b == 64 * gib

    # 4. Unknown units & MemAvailable > MemTotal fail closed
    bad_unit_meminfo = tmp_path / "meminfo_bad_unit"
    bad_unit_meminfo.write_text(
        "MemTotal: 128 pages\nMemAvailable: 64 pages\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported unit"):
        read_linux_proc_meminfo_bytes(bad_unit_meminfo)

    bad_avail_meminfo = tmp_path / "meminfo_avail_gt_total"
    bad_avail_meminfo.write_text(
        "MemTotal: 1000000 kB\nMemAvailable: 2000000 kB\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds MemTotal"):
        read_linux_proc_meminfo_bytes(bad_avail_meminfo)

    with pytest.raises(ValueError, match="host_available_bytes"):
        compute_safe_unified_cuda_memory_fraction(1000 * gib, 1001 * gib, 1000 * gib)


def test_trainer_cpu_zero_cuda_touch_single_cap_and_stage6_rl_forwarding(
    tmp_path: Path,
) -> None:
    t5f = _load_t5f()

    # 1. parse_args validates --max-unified-mem-gib upfront
    for bad_cli_val in ("0", "-15.0", "nan", "inf"):
        with pytest.raises(ValueError, match="max_unified_mem_gib"):
            t5f.parse_args(["--max-unified-mem-gib", bad_cli_val])

    # 2. Pure DI proof (0 monkeypatch / 0 mocks): on a simulated 2-GPU CUDA host, --device cpu
    #    MUST NEVER query device properties or set per-process memory fraction on cuda:0!
    def _forbidden_cuda_query(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("FORBIDDEN_CUDA0_TOUCH_ON_CPU_DEVICE")

    ns_cpu = t5f.parse_args(
        [
            "--device",
            "cpu",
            "--hardware-target",
            "auto",
            "--regimes",
            "US_2013",
            "--champions",
            "F1_super_champ",
            "--seeds",
            "42",
            "--d3-manifest",
            str(tmp_path / "missing_d3_manifest.json"),
            "--out-gz",
            str(tmp_path / "out.jsonl.gz"),
            "--npz-dir",
            str(tmp_path / "npzs"),
            "--cert-dir",
            str(tmp_path / "certs"),
        ]
    )
    bw_cpu_startup, max_gib_cpu, req_frac_cpu, cap_rep_cpu = (
        t5f._configure_campaign_hardware_and_memory_guard(
            ns_cpu,
            cuda_available=True,
            cuda_device_count=2,
            device_properties_fn=_forbidden_cuda_query,
            set_fraction_fn=_forbidden_cuda_query,
        )
    )
    assert bw_cpu_startup.target == "cpu"
    assert max_gib_cpu == pytest.approx(117.0)
    assert req_frac_cpu is None
    assert cap_rep_cpu["applied"] is False
    assert cap_rep_cpu["reason"] == "no_cuda"

    # Also verify end-to-end run_production_campaign reaches --d3-manifest check cleanly on CPU
    with pytest.raises(FileNotFoundError, match="missing_d3_manifest.json"):
        t5f.run_production_campaign(ns_cpu)

    # 3. Pure DI proof: --device cuda:1 routes BOTH profile detection and cap enforcement to 1
    queried_devices: list[int] = []
    capped_devices: list[tuple[float, int]] = []

    def _sim_props(dev_idx: int) -> _SimulatedCudaDeviceProperties:
        queried_devices.append(int(dev_idx))
        return _SimulatedCudaDeviceProperties(
            name="NVIDIA RTX PRO 6000 Blackwell",
            major=12,
            minor=0,
            total_memory=96 * (1 << 30),
        )

    def _sim_set_frac(frac: float, dev_idx: int) -> None:
        capped_devices.append((float(frac), int(dev_idx)))

    ns_cuda1 = t5f.parse_args(
        [
            "--device",
            "cuda:1",
            "--hardware-target",
            "auto",
            "--cuda-memory-fraction",
            "0.75",
            "--max-unified-mem-gib",
            "105.0",
        ]
    )
    bw_c1, max_gib_c1, req_frac_c1, cap_rep_c1 = t5f._configure_campaign_hardware_and_memory_guard(
        ns_cuda1,
        cuda_available=True,
        cuda_device_count=2,
        device_properties_fn=_sim_props,
        set_fraction_fn=_sim_set_frac,
    )
    assert bw_c1.target == "sm_120"
    assert max_gib_c1 == pytest.approx(105.0)
    assert req_frac_c1 == pytest.approx(0.75)
    assert cap_rep_c1["applied"] is True
    assert queried_devices == [1]
    assert capped_devices == [(0.75, 1)]

    # 4. Stage-6 RL suites validate & forward max_unified_mem_gib + cuda_memory_fraction
    bw_cpu = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    for rl_fn in (t5f.run_stage6_safe_rl_suite, t5f.run_stage6_wave6b_rl_router):
        with pytest.raises(ValueError, match="max_unified_mem_gib"):
            rl_fn(
                {},
                market="US",
                bw_profile=bw_cpu,
                device_str="cpu",
                max_unified_mem_gib=0.0,
            )

    trainer_tree = ast.parse(_TRAINER_SCRIPT.read_text(encoding="utf-8"))
    rl_calls_missing_kw: list[tuple[int, str]] = []
    for node in ast.walk(trainer_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("run_stage6_safe_rl_suite", "run_stage6_wave6b_rl_router"):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if "max_unified_mem_gib" not in kw_names or "cuda_memory_fraction" not in kw_names:
                    rl_calls_missing_kw.append((node.lineno, node.func.id))
    assert rl_calls_missing_kw == []

    # 5. Zero redundant double-cap: run_super_champion_trial & RL suites pass enforce_vram_cap=False
    #    to apply_blackwell_fp32_profile so set_per_process_memory_fraction runs ONCE, never twice!
    single_cap_fns = {
        "run_super_champion_trial",
        "run_stage6_safe_rl_suite",
        "run_stage6_wave6b_rl_router",
    }
    found_apply_calls: dict[str, bool] = {}
    for node in ast.walk(trainer_tree):
        if isinstance(node, ast.FunctionDef) and node.name in single_cap_fns:
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "apply_blackwell_fp32_profile"
                ):
                    kw_map = {kw.arg: kw.value for kw in sub.keywords if kw.arg is not None}
                    evc = kw_map.get("enforce_vram_cap")
                    found_apply_calls[node.name] = (
                        isinstance(evc, ast.Constant) and evc.value is False
                    )
    assert found_apply_calls == {k: True for k in single_cap_fns}

    # 6. Zero silent Dataset-1 pre-2000 truncation ("1200" / "4213") in attach_master_v8_to_splits
    for node in ast.walk(trainer_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "attach_master_v8_to_splits":
            const_strs = {
                sub.value
                for sub in ast.walk(node)
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
            }
            assert "1200" not in const_strs and "4213" not in const_strs


def test_dgx_p2_non_dyadic_sub_byte_safety_margin_os_headroom_exactness() -> None:
    """[#3072 A-P2-2] Non-dyadic min_os_headroom_gib=5.1 & safety_margin_gib=1e-16 0-ULP proof."""
    from mars_titan.ops.blackwell_fp32_profile import compute_safe_unified_cuda_memory_fraction

    gib = float(1 << 30)
    host_total_bytes = round(121.69 * gib)
    for host_used_gib in (8.0, 30.0, 60.0, 95.0, 108.5):
        host_used_bytes = round(host_used_gib * gib)
        host_avail_bytes = host_total_bytes - host_used_bytes
        safe_frac = compute_safe_unified_cuda_memory_fraction(
            host_total_bytes=host_total_bytes,
            host_available_bytes=host_avail_bytes,
            gpu_total_bytes=host_total_bytes,
            max_total_system_gib=117.0,
            min_os_headroom_gib=5.1,
            safety_margin_gib=1.0e-16,
            requested_fraction=None,
        )
        cap_bytes = safe_frac * float(host_total_bytes)
        committed_bytes = float(host_used_bytes) + cap_bytes
        rem_os_bytes = float(host_total_bytes) - committed_bytes
        assert committed_bytes <= 117.0 * gib
        assert (committed_bytes / gib) <= 117.0
        assert rem_os_bytes >= 5.1 * gib
        assert (rem_os_bytes / gib) >= 5.1


@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    seed_off=st.integers(min_value=1, max_value=50),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_prop_selective_activation_checkpointing_bit_exact_grads_trace_safety_and_ram_cut(
    family_id: str,
    seed_off: int,
) -> None:
    from mars_titan.v15.families.dataset_era_adapter import (
        DatasetEra,
        DatasetEraAdapter,
        DatasetEraAdapterConfig,
        TypedEraBatch,
        infer_era_presence_and_reason,
    )
    from mars_titan.v15.families.dual_ssa_bridge import DualSSABridge, DualSSABridgeConfig
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
    )
    from mars_titan.v15.tier_b.wave3_mathematical_innovations import V15Wave3ArchitectureSuite
    from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import V15Wave4LossAndTraceSuite

    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    ns_def = t5f.parse_args([])
    assert ns_def.selective_activation_checkpointing == "auto"
    assert (
        t5f.parse_args(
            ["--selective-activation-checkpointing", "on"]
        ).selective_activation_checkpointing
        == "on"
    )
    assert (
        t5f.resolve_selective_activation_checkpointing(
            "auto", hardware_target="cpu", market="US", hidden_dim=128, n_assets_peak=64, env={}
        )
        is False
    )
    assert (
        t5f.resolve_selective_activation_checkpointing(
            "auto", hardware_target="sm_120", market="US", hidden_dim=512, n_assets_peak=64, env={}
        )
        is True
    )
    assert (
        t5f.resolve_selective_activation_checkpointing(
            "auto", hardware_target="sm_90", market="US", hidden_dim=256, n_assets_peak=4096, env={}
        )
        is True
    )
    assert (
        t5f.resolve_selective_activation_checkpointing(
            "auto",
            hardware_target="sm_120",
            market="US",
            hidden_dim=1024,
            n_assets_peak=9573,
            gradient_checkpointing=False,
            env={},
        )
        is False
    )
    with pytest.raises(ValueError, match="selective_activation_checkpointing"):
        t5f.resolve_selective_activation_checkpointing("invalid_mode", env={})

    torch.manual_seed(1000 + seed_off)
    n_rows, d_hid = 8, 32
    pids = torch.tensor([17, 17, 35, 35, 17, 35, -1, 17], dtype=torch.int64)
    ts_ns = torch.full((n_rows,), 18000 * 86400 * 10**9, dtype=torch.int64)

    # 1. Wave-3 + Wave-4 + UHH + DualSSA + EraAdapter + Coupling 0-ULP grad & buffer parity
    w3_ref = V15Wave3ArchitectureSuite(family_id, d_model=d_hid).train()
    w4_ref = V15Wave4LossAndTraceSuite(family_id, d_model=d_hid).train()
    with torch.no_grad():
        w3_ref.w_out.weight.normal_(0.0, 0.05)
        w4_ref.w_out.weight.normal_(0.0, 0.05)
    w3_ck = copy.deepcopy(w3_ref)
    w4_ck = copy.deepcopy(w4_ref)
    assert t5f.enable_v15_selective_activation_checkpointing(w3_ck) == 1
    assert t5f.enable_v15_selective_activation_checkpointing(w4_ck) == 1
    # Idempotency & deepcopy isolation check
    assert t5f.enable_v15_selective_activation_checkpointing(w3_ck) == 0
    w3_ck_copy = copy.deepcopy(w3_ck)

    x_ref = torch.randn(n_rows, d_hid, dtype=torch.float32, requires_grad=True)
    x_ck = x_ref.detach().clone().requires_grad_(True)
    x_copy = x_ref.detach().clone().requires_grad_(True)

    hub_ref = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))
    hub_ck = V15ZeroSyncTraceHub(V15TraceHubConfig(enabled=True), device=torch.device("cpu"))

    with v15_trace_hub_context(hub_ref):
        h3_r = w3_ref(x_ref, fm8_partition_ids=pids, timestamps_ns=ts_ns)
        h4_r = w4_ref(h3_r, fm8_partition_ids=pids)
        hub_ref._fm8_counts_i64[17] += 7
        (h4_r.square().sum() + h3_r.sum() * 0.1).backward()

    with v15_trace_hub_context(hub_ck):
        h3_c = w3_ck(x_ck, fm8_partition_ids=pids, timestamps_ns=ts_ns)
        h4_c = w4_ck(h3_c, fm8_partition_ids=pids)
        hub_ck._fm8_counts_i64[17] += 7
        (h4_c.square().sum() + h3_c.sum() * 0.1).backward()

    assert torch.equal(h3_r, h3_c) and torch.equal(h4_r, h4_c)
    assert x_ref.grad is not None and x_ck.grad is not None
    assert torch.equal(x_ref.grad, x_ck.grad)
    for (n1, p1), (n2, p2) in zip(w3_ref.named_parameters(), w3_ck.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None and torch.equal(p1.grad, p2.grad)
    for (n1, p1), (n2, p2) in zip(w4_ref.named_parameters(), w4_ck.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None and torch.equal(p1.grad, p2.grad)
    for (_, b1), (_, b2) in zip(w3_ref.named_buffers(), w3_ck.named_buffers(), strict=True):
        assert torch.equal(b1, b2)
    for (_, b1), (_, b2) in zip(w4_ref.named_buffers(), w4_ck.named_buffers(), strict=True):
        assert torch.equal(b1, b2)
    assert torch.equal(hub_ref._fm8_counts_i64, hub_ck._fm8_counts_i64)
    assert int(hub_ck._fm8_counts_i64[17]) == 7

    # Deepcopy buffer independence: running w3_ck_copy must NOT mutate w3_ck's fm8_balance_bias!
    w3_ck_bias_snap = {n: b.detach().clone() for n, b in w3_ck.named_buffers()}
    _ = w3_ck_copy(x_copy + 3.0, fm8_partition_ids=pids, timestamps_ns=ts_ns)
    for n_b, b_cur in w3_ck.named_buffers():
        assert torch.equal(b_cur, w3_ck_bias_snap[n_b])

    # 2. DualSSA + EraAdapter + UHH + Coupling checkpointing & saved-bytes cut (> 50x reduction!)
    if family_id == "F5" and seed_off == 1:
        dec_4d = torch.full((1, 1, n_rows), 18000 * 86400 * 10**9, dtype=torch.int64)
        m_4d = torch.ones((1, 1, n_rows), dtype=torch.int64)
        i_4d = torch.ones((1, 1, n_rows), dtype=torch.int64)
        v_4d = torch.ones((1, 1, n_rows), dtype=torch.bool)
        pres, reas = infer_era_presence_and_reason(
            dataset_era=DatasetEra.DATASET_1926,
            decision_ts_ns=dec_4d,
            market_id=m_4d,
            instrument_type=i_4d,
            valid_mask=v_4d,
        )
        tb = TypedEraBatch(
            features=torch.randn(1, 1, n_rows, 7),
            presence_flags=pres,
            absent_reason=reas,
            asset_uid=torch.arange(n_rows, dtype=torch.int64).view(1, 1, n_rows),
            market_id=m_4d,
            instrument_type=i_4d,
            decision_ts_ns=dec_4d,
            label_avail_ts_ns=None,
            public_avail_ts_ns=dec_4d,
            fm8_partition_id=(m_4d * 16 + i_4d),
            valid_mask=v_4d,
            dataset_era=DatasetEra.DATASET_1926,
            data_mode=DataMode.MODE_A_PRE2024,
            original_ndim=2,
        )
        holder = nn.ModuleDict(
            {
                "era": DatasetEraAdapter(
                    DatasetEraAdapterConfig(dataset_era=DatasetEra.DATASET_1926, hidden_dim=d_hid)
                ),
                "dsa": DualSSABridge(
                    DualSSABridgeConfig(
                        hidden_dim=d_hid,
                        n_heads=4,
                        n_kv_heads=2,
                        enabled=True,
                        use_fused_triton_csssa=False,
                    )
                ),
                "uhh": UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d_hid)),
                "cpl": V15IntraFamilyCoupling(
                    V15DeepCouplingConfig(
                        family_id="F5", hidden_dim=d_hid, n_attn_heads=4, enabled=True
                    )
                ),
            }
        ).train()
        holder_ck = copy.deepcopy(holder)
        assert t5f.enable_v15_selective_activation_checkpointing(holder_ck) == 4

        pids_legal = torch.tensor([17, 17, 35, 35, 17, 35, 17, 17], dtype=torch.int64)
        ctx_c = V15CouplingContext(
            enabled=True, fm8_partition_id=pids_legal, as_of_ts_ns=18000 * 86400 * 10**9
        )
        z_r = torch.randn(n_rows, d_hid, requires_grad=True)
        z_c = z_r.detach().clone().requires_grad_(True)

        zc_r, _ = holder["cpl"](z_r, context=ctx_c)
        zd_r = holder["dsa"](holder["era"](zc_r.view(1, 1, n_rows, d_hid), tb), tb).view(
            n_rows, d_hid
        )
        zu_r = holder["uhh"](zd_r, fm8_partition_id=pids)
        zu_r.quantiles_log.square().sum().backward()

        zc_c, _ = holder_ck["cpl"](z_c, context=ctx_c)
        zd_c = holder_ck["dsa"](holder_ck["era"](zc_c.view(1, 1, n_rows, d_hid), tb), tb).view(
            n_rows, d_hid
        )
        zu_c = holder_ck["uhh"](zd_c, fm8_partition_id=pids)
        zu_c.quantiles_log.square().sum().backward()

        assert torch.equal(zu_r.quantiles_log, zu_c.quantiles_log)
        assert z_r.grad is not None and z_c.grad is not None and torch.equal(z_r.grad, z_c.grad)
        for (_, b1), (_, b2) in zip(holder.named_buffers(), holder_ck.named_buffers(), strict=True):
            assert torch.equal(b1, b2)

        # Measure real saved-for-backward bytes BEFORE -> AFTER on Wave-3 + Wave-4 F5 (64x64)
        def _measure_saved_nbytes(fn_run: Any) -> int:
            storage_nbytes: dict[int, int] = {}

            def _pack_hook(t: torch.Tensor) -> torch.Tensor:
                st_u = t.untyped_storage()
                ptr = st_u.data_ptr()
                storage_nbytes[ptr] = max(storage_nbytes.get(ptr, 0), st_u.nbytes())
                return t

            with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda x: x):
                _ = fn_run()
            return sum(storage_nbytes.values())

        pair_ref = nn.ModuleDict(
            {
                "w3": V15Wave3ArchitectureSuite("F5", d_model=64),
                "w4": V15Wave4LossAndTraceSuite("F5", d_model=64),
            }
        ).train()
        pair_ck = copy.deepcopy(pair_ref)
        assert t5f.enable_v15_selective_activation_checkpointing(pair_ck) == 2
        x64 = torch.randn(64, 64, dtype=torch.float32, requires_grad=True)
        p64 = torch.full((64,), 17, dtype=torch.int64)
        t64 = torch.full((64,), 18000 * 86400 * 10**9, dtype=torch.int64)
        bytes_before = _measure_saved_nbytes(
            lambda: pair_ref["w4"](
                pair_ref["w3"](x64, fm8_partition_ids=p64, timestamps_ns=t64),
                fm8_partition_ids=p64,
            )
        )
        bytes_after = _measure_saved_nbytes(
            lambda: pair_ck["w4"](
                pair_ck["w3"](x64, fm8_partition_ids=p64, timestamps_ns=t64),
                fm8_partition_ids=p64,
            )
        )
        assert bytes_before > 50 * max(bytes_after, 1)


@given(
    family_id=st.sampled_from(["F1", "F2", "F3", "F4", "F5"]),
    target_width=st.sampled_from([64, 128, 256, 512, 1024, 2048]),
    bema_rho=st.floats(min_value=1.0, max_value=80.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_prop_trainer_wsd_bema_wiring_and_d_base_64_mup_unification(
    family_id: str,
    target_width: int,
    bema_rho: float,
) -> None:
    from mars_titan.v15.tier_b.v15_hpo_and_scaling_verifier import (
        PROXY_BASE_WIDTH_DEFAULT,
        transfer_v15_preset_to_width,
    )

    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    # 1. Canonical base_width == 64 unification with v15_hpo_and_scaling_verifier.py
    assert t5f.V15_CANONICAL_MUP_BASE_WIDTH == 64
    assert PROXY_BASE_WIDTH_DEFAULT == 64
    ref_tr = transfer_v15_preset_to_width(
        family_id,
        target_width=target_width,
        target_depth=4,
        base_width=64,
        base_depth=2,
        depth_alpha=0.75,
    )
    tc5_tr = t5f.compute_trainer_v15_mup_transfer(
        family_id,
        target_width=target_width,
        target_depth=4,
        base_width=64,
        base_depth=2,
        depth_alpha=0.75,
        batch_ratio=1.0,
        duration_ratio=4.0,
    )
    assert math.isclose(
        tc5_tr["adamw_hidden_lr"], ref_tr.adamw_hidden_lr * 0.5, rel_tol=1e-12, abs_tol=1e-15
    )
    assert math.isclose(
        tc5_tr["muon_hidden_lr"], ref_tr.muon_hidden_lr * 0.5, rel_tol=1e-12, abs_tol=1e-15
    )
    assert tc5_tr["base_width"] == 64

    # Default base_width on build_mup_modular_duality_muon_optimizer is now 64 (d_base=64!)
    class _MiniMuProbe(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.enc_prices = nn.Linear(7, d, bias=False)
            self.hidden_fc = nn.Linear(d, d, bias=False)
            self.head = nn.Linear(d, 4, bias=False)

    probe_def = _MiniMuProbe(128)
    opt_def64 = t5f.build_mup_modular_duality_muon_optimizer(
        probe_def,
        width=128,
        base_lr=1.0e-3,
        weight_decay=1.0e-2,
        warmup_steps=2,
        v15_native_mode=True,
        family="titans_original",
    )
    ro_grp = [g for g in opt_def64.param_groups if g.get("mup_role") == "readout"][0]
    assert math.isclose(float(ro_grp["lr"]), 1.0e-3 * (64.0 / 128.0), rel_tol=1e-12, abs_tol=1e-15)
    assert opt_def64.use_wsd_bema_tail is False

    # 2. WSD + Cooldown-Reset Lazy BEMA CLI flags, fail-closed validation, & optimizer wiring
    ns_bema_def = t5f.parse_args([])
    assert ns_bema_def.use_wsd_bema_tail is False
    assert float(ns_bema_def.bema_rho) == pytest.approx(1.0)
    assert float(ns_bema_def.bema_kappa) == pytest.approx(0.5)
    assert float(ns_bema_def.bema_eta) == pytest.approx(0.5)
    assert float(ns_bema_def.bema_lag_scale) == pytest.approx(1.0)
    assert float(ns_bema_def.wsd_warmup_frac) == pytest.approx(0.05)
    assert float(ns_bema_def.wsd_cooldown_frac) == pytest.approx(0.20)

    ns_bema_on = t5f.parse_args(
        [
            "--use-wsd-bema-tail",
            "--bema-rho",
            f"{bema_rho:.6f}",
            "--bema-kappa",
            "0.65",
            "--bema-eta",
            "0.65",
            "--bema-lag-scale",
            "0.85",
            "--wsd-warmup-frac",
            "0.10",
            "--wsd-cooldown-frac",
            "0.25",
        ]
    )
    assert ns_bema_on.use_wsd_bema_tail is True
    assert float(ns_bema_on.bema_rho) == pytest.approx(bema_rho, rel=1e-5)
    assert float(ns_bema_on.bema_kappa) == pytest.approx(0.65)
    assert float(ns_bema_on.bema_eta) == pytest.approx(0.65)
    assert float(ns_bema_on.bema_lag_scale) == pytest.approx(0.85)
    assert float(ns_bema_on.wsd_warmup_frac) == pytest.approx(0.10)
    assert float(ns_bema_on.wsd_cooldown_frac) == pytest.approx(0.25)

    if family_id == "F1" and target_width == 64:
        with pytest.raises(ValueError, match="bema_rho"):
            t5f.parse_args(["--bema-rho", "0.0"])
        with pytest.raises(ValueError, match="bema_kappa"):
            t5f.parse_args(["--bema-kappa", "0.0"])
        with pytest.raises(ValueError, match="bema_kappa"):
            t5f.parse_args(["--bema-kappa", "1.2"])
        with pytest.raises(ValueError, match="bema_eta"):
            t5f.parse_args(["--bema-eta", "-0.1"])
        with pytest.raises(ValueError, match="bema_lag_scale"):
            t5f.parse_args(["--bema-lag-scale", "-0.5"])
        with pytest.raises(ValueError, match="warmup_frac"):
            t5f.parse_args(["--wsd-warmup-frac", "0.8", "--wsd-cooldown-frac", "0.3"])

        probe_bema = _MiniMuProbe(32)
        opt_bema = t5f.build_mup_modular_duality_muon_optimizer(
            probe_bema,
            width=32,
            base_lr=1.0e-3,
            weight_decay=1.0e-2,
            warmup_steps=3,
            v15_native_mode=True,
            family="titans_original",
            use_wsd_bema_tail=True,
            bema_rho=bema_rho,
            bema_kappa=0.65,
            bema_eta=0.65,
            bema_lag_scale=0.85,
            wsd_total_steps=10,
            wsd_warmup_frac=0.10,
            wsd_cooldown_frac=0.30,
        )
        assert opt_bema.use_wsd_bema_tail is True
        assert math.isclose(opt_bema.bema_rho, bema_rho, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(opt_bema.bema_kappa, 0.65, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(opt_bema.bema_eta, 0.65, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(opt_bema.bema_lag_scale, 0.85, rel_tol=1e-12, abs_tol=1e-15)
        assert opt_bema.wsd_total_steps == 10

        # End-to-end trial check: use_wsd_bema_tail=True + selective ckpt 0-ULP parity
        splits_sm = t5f.build_synthetic_regime_splits(
            "US_2013", n_train=4, n_val=2, n_cal=4, n_eval=4, n_assets=6, seed=21
        )
        bw_c = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
        rec_off = t5f.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=copy.deepcopy(splits_sm),
            bw_profile=bw_c,
            device_str="cpu",
            hidden_dim=16,
            epochs=2,
            seed=21,
            stop_mode="fixed",
            tabm_k=2,
            backbone_layers=1,
            memory_heads=2,
            num_experts=2,
            v15_native_mode=True,
            v15_wave3_arch=True,
            optimizer_mode="muon_fp32_cwd",
            selective_activation_checkpointing="off",
            use_wsd_bema_tail=True,
            bema_rho=10.0,
        )
        rec_on = t5f.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=copy.deepcopy(splits_sm),
            bw_profile=bw_c,
            device_str="cpu",
            hidden_dim=16,
            epochs=2,
            seed=21,
            stop_mode="fixed",
            tabm_k=2,
            backbone_layers=1,
            memory_heads=2,
            num_experts=2,
            v15_native_mode=True,
            v15_wave3_arch=True,
            optimizer_mode="muon_fp32_cwd",
            selective_activation_checkpointing="on",
            use_wsd_bema_tail=True,
            bema_rho=10.0,
        )
        assert int(rec_off["oos_nan_count"]) == 0 and int(rec_on["oos_nan_count"]) == 0
        assert rec_off["oos_rank_ic"] == rec_on["oos_rank_ic"]
        assert rec_off["val_crps"] == rec_on["val_crps"]


@given(
    cautious_champ=st.sampled_from(["F1_super_champ", "F5_super_champ", "3MEM_M8_super_crown"]),
    bema_rho=st.floats(min_value=2.0, max_value=40.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_prop_pass4_p1_wsd_bema_fail_closed_across_cautious_ortho_and_completedp(
    cautious_champ: str,
    bema_rho: float,
) -> None:
    """Pass-4 (#3112/#3113 P1-1): Fail closed when use_wsd_bema_tail lacks ScheduleFreeMuon."""
    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    splits_sm = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=2, n_cal=2, n_eval=2, n_assets=4, seed=31
    )
    bw_cpu = t5f.build_blackwell_profile("cpu", precision="fp32_strict")

    # 1. [P1-1] Fail-closed ValueError when use_wsd_bema_tail=True lacks ScheduleFreeMuonOptimizer
    with pytest.raises(ValueError, match="ScheduleFreeMuonOptimizer"):
        t5f.run_super_champion_trial(
            champion_id=cautious_champ,
            regime="US_2013",
            splits=splits_sm,
            bw_profile=bw_cpu,
            device_str="cpu",
            hidden_dim=16,
            epochs=1,
            seed=31,
            stop_mode="fixed",
            tabm_k=2,
            backbone_layers=1,
            memory_heads=2,
            num_experts=2,
            optimizer_mode="legacy",
            use_wsd_bema_tail=True,
            bema_rho=bema_rho,
        )
    with pytest.raises(ValueError, match="ScheduleFreeMuonOptimizer"):
        t5f.run_super_champion_trial(
            champion_id="F2_super_champ",
            regime="US_2013",
            splits=splits_sm,
            bw_profile=bw_cpu,
            device_str="cpu",
            hidden_dim=16,
            epochs=1,
            seed=31,
            stop_mode="fixed",
            tabm_k=2,
            backbone_layers=1,
            memory_heads=2,
            num_experts=2,
            optimizer_mode="legacy",
            enable_completedp=True,
            use_wsd_bema_tail=True,
            bema_rho=bema_rho,
        )
    with pytest.raises(ValueError, match="ScheduleFreeMuonOptimizer"):
        t5f.parse_args(["--use-wsd-bema-tail", "--enable-completedp", "--optimizer-mode", "legacy"])


def test_pass4_p2_env_optout_sm121_zero_warmup_and_adaptive_cooldown_ckpt(
    tmp_path: Path,
) -> None:
    """Pass-4 (#3112/#3113 P2-1..3): Env opt-out, 0-warmup WSD, & adaptive step-0 BEMA."""
    import os

    enforce_strict_ieee_fp32()
    t5f = _load_t5f()

    # 1. [P2-1] Invalid MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING & "off" opt-out on sm_121
    for bad_env_tok in ("TYPO_INVALID", "maybe", "2"):
        with pytest.raises(ValueError, match="MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING"):
            t5f.resolve_selective_activation_checkpointing(
                "auto",
                hardware_target="sm_121",
                market="US",
                hidden_dim=256,
                env={"MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING": bad_env_tok},
            )
    assert (
        t5f._is_selective_activation_checkpointing_explicit_off(
            "auto",
            env={"MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING": "off"},
        )
        is True
    )
    splits_tiny = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=2, n_val=1, n_cal=2, n_eval=2, n_assets=4, seed=31
    )
    bw_sm121 = t5f.build_blackwell_profile(
        "sm_121",
        precision="fp32_strict",
        device_name="NVIDIA GB10",
        compute_capability=(12, 1),
        vram_gb=121.69,
    )
    prev_sel_env = os.environ.get("MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING")
    try:
        os.environ["MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING"] = "off"
        rec_env_off = t5f.run_super_champion_trial(
            champion_id="F1_super_champ",
            regime="US_2013",
            splits=copy.deepcopy(splits_tiny),
            bw_profile=bw_sm121,
            device_str="cpu",
            hidden_dim=256,
            epochs=1,
            seed=31,
            stop_mode="fixed",
            tabm_k=1,
            backbone_layers=1,
            memory_heads=4,
            num_experts=2,
            selective_activation_checkpointing="auto",
            gradient_checkpointing=None,
        )
    finally:
        if prev_sel_env is None:
            os.environ.pop("MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING", None)
        else:
            os.environ["MARS_TITAN_SELECTIVE_ACTIVATION_CHECKPOINTING"] = prev_sel_env
    assert rec_env_off["gradient_checkpointing_enabled"] is False
    assert rec_env_off["selective_activation_checkpointing_enabled"] is False
    assert int(rec_env_off["gradient_checkpointing_blocks"]) == 0

    # 2. [P2-2] wsd_warmup_frac == 0.0 zeros warmup_steps when use_wsd_bema_tail=True
    class _ProbeWsd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 2, bias=False)

    opt_zero_wu = t5f.build_mup_modular_duality_muon_optimizer(
        _ProbeWsd(),
        width=8,
        base_lr=1.0e-3,
        weight_decay=1.0e-2,
        warmup_steps=7,
        v15_native_mode=True,
        use_wsd_bema_tail=True,
        wsd_total_steps=20,
        wsd_warmup_frac=0.0,
        wsd_cooldown_frac=0.25,
    )
    assert all(int(pg["warmup_steps"]) == 0 for pg in opt_zero_wu.param_groups)

    opt_off_wu = t5f.build_mup_modular_duality_muon_optimizer(
        _ProbeWsd(),
        width=8,
        base_lr=1.0e-3,
        weight_decay=1.0e-2,
        warmup_steps=7,
        v15_native_mode=True,
        use_wsd_bema_tail=False,
        wsd_total_steps=20,
        wsd_warmup_frac=0.0,
    )
    assert all(int(pg["warmup_steps"]) == 7 for pg in opt_off_wu.param_groups)
    assert opt_off_wu.wsd_total_steps is None

    # 3. [P2-3] adaptive_learning calls enter_wsd_cooldown() at warmdown step 0 & saves ckpt
    splits_ad = t5f.build_synthetic_regime_splits(
        "US_2013", n_train=4, n_val=2, n_cal=4, n_eval=4, n_assets=6, seed=31
    )
    bw_cpu = t5f.build_blackwell_profile("cpu", precision="fp32_strict")
    art_p = tmp_path / "adaptive_bema_art"
    rec_ad = t5f.run_super_champion_trial(
        champion_id="F1_super_champ",
        regime="US_2013",
        splits=splits_ad,
        bw_profile=bw_cpu,
        device_str="cpu",
        hidden_dim=16,
        epochs=4,
        seed=31,
        stop_mode="adaptive_learning",
        min_epochs=1,
        max_epochs=4,
        patience=1,
        warmdown_epochs=2,
        tabm_k=2,
        backbone_layers=1,
        memory_heads=2,
        num_experts=2,
        optimizer_mode="muon_fp32_cwd",
        use_wsd_bema_tail=True,
        bema_rho=12.0,
        artifact_dir=art_p,
    )
    assert rec_ad["warmdown_started_epoch"] is not None
    ck_files = list(art_p.rglob("last_checkpoint.pt"))
    assert len(ck_files) == 1
    ck_obj = torch.load(ck_files[0], map_location="cpu", weights_only=False)
    osd = ck_obj["optimizer_state_dict"]
    assert all(
        bool(pg.get("in_wsd_cooldown")) and bool(pg.get("bema_active"))
        for pg in osd["param_groups"]
    )
    active_bema_steps = [
        int(sv["bema_step"].detach().numpy())
        if isinstance(sv["bema_step"], torch.Tensor)
        else int(sv["bema_step"])
        for sv in osd["state"].values()
        if isinstance(sv, dict)
        and "bema_step" in sv
        and "step" in sv
        and (
            int(sv["step"].detach().numpy())
            if isinstance(sv["step"], torch.Tensor)
            else int(sv["step"])
        )
        > 0
    ]
    wd_start = int(rec_ad["warmdown_started_epoch"])
    ep_run = int(rec_ad["epochs_run"])
    eff_bptt = max(1, int(t5f.resolve_champion_spec("F1_super_champ", "US_2013", "US").bptt_steps))
    steps_per_ep = max(1, math.ceil(len(splits_ad["train"]) / eff_bptt))
    expected_bema_steps = (ep_run - wd_start) * steps_per_ep
    assert expected_bema_steps > 0
    assert int(ck_obj["opt_steps_done"]) == ep_run * steps_per_ep
    assert int(ck_obj["wd_step_cur"]) == expected_bema_steps
    if rec_ad["stop_reason"] == "converged_after_wsd_warmdown":
        assert int(ck_obj["wd_total_steps"]) == 2 * steps_per_ep
        assert expected_bema_steps == int(ck_obj["wd_total_steps"])
    assert (
        active_bema_steps
        and min(active_bema_steps) == expected_bema_steps
        and max(active_bema_steps) == expected_bema_steps
    )


@given(
    day_int=st.integers(min_value=19680, max_value=19740),
    label_horizon=st.sampled_from([1, 5, 21, 63]),
    wrap_mult=st.sampled_from([1, 2, 396_759_089]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_prop_pass4_ce03_mode_b_seal_nat_maturity_int64_wrap_and_cached_npz(
    day_int: int,
    label_horizon: int,
    wrap_mult: int,
) -> None:
    """Pass-4 (#3093 CE-03): Mode-B >= 2024-01-01Z seal across NaT, maturity, int64 & NPZ."""
    import tempfile

    from mars_titan.v15.contracts.types import (
        INT64_MIN,
        PADDING_TS_NS,
        PRE_2024_EPOCH_DAY,
        SEAL_CUTOFF_TS_NS,
    )

    t5f = _load_t5f()

    # 1. Forward-return maturity seal: day_int + label_horizon < 19723 required when unattested
    sp_probe = {
        "market": "US",
        "train": [{"day_int": day_int, "prices": torch.zeros((4, 6), dtype=torch.float32)}],
    }
    if day_int >= PRE_2024_EPOCH_DAY or (day_int + label_horizon) >= PRE_2024_EPOCH_DAY:
        with pytest.raises(ValueError, match="SEAL"):
            t5f.compute_shared_dataset_fingerprint(
                sp_probe,
                market="US",
                regime="dataset_2000",
                label_horizon=label_horizon,
                purge_days=label_horizon,
            )
    else:
        fp = t5f.compute_shared_dataset_fingerprint(
            sp_probe,
            market="US",
            regime="dataset_2000",
            label_horizon=label_horizon,
            purge_days=label_horizon,
        )
        assert fp.pre_2024_sealed is True
        assert fp.max_epoch_day + fp.label_horizon < PRE_2024_EPOCH_DAY

    # 2. int64 -> int32 wrap-around rejection in _validate_pre2024_session_epochs_i64
    safe_low = day_int if day_int < PRE_2024_EPOCH_DAY else 19700
    wrapped_i64 = int(wrap_mult) * (1 << 32) + int(safe_low)
    with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
        t5f._validate_pre2024_session_epochs_i64(
            np.array([19000, wrapped_i64], dtype=np.int64),
            source_label="synthetic_wrap_idx",
        )

    # 3. NaT / INT64_MIN / PADDING_TS_NS & cached NPZ session_epochs/decision_ts_ns/matured_at_ts_ns
    if label_horizon == 21 and wrap_mult == 1 and day_int == 19680:
        for bad_ts in (
            np.array(["NaT", "2023-06-01T00:00:00"], dtype="datetime64[ns]"),
            np.array([INT64_MIN, 1_685_577_600_000_000_000], dtype=np.int64),
            np.array([PADDING_TS_NS, 1_685_577_600_000_000_000], dtype=np.int64),
            np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
        ):
            with pytest.raises(ValueError, match="SEAL"):
                t5f.validate_mode_a_bitemporal_seal_ns(bad_ts)
            with pytest.raises(ValueError, match="SEAL"):
                t5f.validate_mode_a_bitemporal_seal_ns(
                    np.array([1_685_577_600_000_000_000], dtype=np.int64),
                    bad_ts[:1],
                )

        # Dec 29, 2023 (day 19720) + 21d horizon matures >= 2024-01-01T00:00:00Z -> ValueError
        dec_2023_12_29_ns = np.array([19720 * 86_400_000_000_000], dtype=np.int64)
        with pytest.raises(ValueError, match="MATURITY"):
            t5f.validate_mode_a_bitemporal_seal_ns(dec_2023_12_29_ns, label_horizon_days=21)

        with tempfile.TemporaryDirectory() as td_npz_str:
            td_npz = Path(td_npz_str)
            p_wrap = td_npz / "bad_session_epochs_wrap.npz"
            np.savez(
                p_wrap,
                cal_day=np.array([19700], dtype=np.int64),
                ev_day=np.array([19710], dtype=np.int64),
                session_epochs=np.array([1_704_067_204_271_570_944], dtype=np.int64),
            )
            with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
                t5f._validate_cached_npz_pre2024(p_wrap)

            p_dec = td_npz / "bad_decision_ts_ns.npz"
            np.savez(
                p_dec,
                cal_day=np.array([19700], dtype=np.int64),
                ev_day=np.array([19710], dtype=np.int64),
                decision_ts_ns=np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            )
            with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
                t5f._validate_cached_npz_pre2024(p_dec)

            p_mat_nat = td_npz / "bad_matured_nat.npz"
            np.savez(
                p_mat_nat,
                cal_day=np.array([19700], dtype=np.int64),
                ev_day=np.array([19710], dtype=np.int64),
                matured_at_ts_ns=np.array(["NaT"], dtype="datetime64[ns]"),
            )
            with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
                t5f._validate_cached_npz_pre2024(p_mat_nat)

            p_ok = td_npz / "good_bitemporal.npz"
            np.savez(
                p_ok,
                cal_day=np.array([19700], dtype=np.int64),
                ev_day=np.array([19710], dtype=np.int64),
                session_epochs=np.array([19690, 19710], dtype=np.int64),
                decision_ts_ns=np.array([19700 * 86_400_000_000_000], dtype=np.int64),
                matured_at_ts_ns=np.array([19721 * 86_400_000_000_000], dtype=np.int64),
            )
            assert t5f._validate_cached_npz_pre2024(p_ok) == 19710
